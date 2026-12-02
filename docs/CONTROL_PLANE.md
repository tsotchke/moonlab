# MoonLab control plane production deployment guide

> **Audience:** Operators deploying a MoonLab compute node behind a load
> balancer, in Kubernetes, or as a long-lived simulator daemon. Applies to
> Moonlab v1.4.0 (wire protocol v1.2 in `src/control/control_plane.h`).

## 1. Control plane architecture

The MoonLab control plane is a TCP server that accepts `moonlab-circuit` v1
text payloads and returns simulation results (`src/control/control_plane.h`,
`src/control/control_plane.c`). It embeds the dense state-vector simulator
backend (`src/applications/moonlab_qgtl_backend.c`) and the conditioned
quantum random number generator (QRNG) path
(`src/applications/moonlab_export.h`), uses a single line-delimited request
format with a compact RPC vocabulary, and supports plain TCP, TLS, and mutual
TLS (mTLS).

```
       client app                          moonlab control plane
       ----------                          ---------------------
                                          +----------------------+
   moonlab_control_submit_*  --tcp-->     | accept loop          |
                                          |   rate-limit (-408)  |
                                          |   max-concurrent (-409)
                                          |   tls handshake      |
                                          +----------------------+
                                                |
                                                v
                                          +----------------------+
                                          | per-connection       |
                                          | worker thread        |
                                          |   AUTH (HMAC-SHA3)   |
                                          |   verb dispatch      |
                                          |   simulator backend  |
                                          |   reply              |
                                          +----------------------+
```

## 2. Wire protocol

Every connection carries a sequence of length-prefixed, line-delimited
messages, with each verb completing in a single round trip on its own
connection.

### 2.1 Common header

The first line of every request from a client is

    <VERB>[ <args>]\n

where VERB is one of CIRCUIT, SHOTS, QRNG (wire v1.2+), HEALTH, METRICS,
AUTH, or CIRCUIT_AUTH (`src/control/control_plane.h`, `src/control/control_plane.c`).

Server responses begin with one of (`src/control/control_plane.h`):

    OK <n>\n        -- success; <n> body bytes follow (binary)
    OK\n            -- success; no body
    ERR <code> <msg>\n

### 2.2 Status codes

Defined in `src/control/control_plane.h` (and returned on the wire by `src/control/control_plane.c`):

| Code | Name                           | Meaning                                                             |
|------|--------------------------------|---------------------------------------------------------------------|
|    0 | `MOONLAB_CONTROL_OK`           | success                                                             |
| -401 | `MOONLAB_CONTROL_BAD_ARG`      | invalid argument or out-of-range request parameter                  |
| -402 | `MOONLAB_CONTROL_OOM`          | out of memory                                                       |
| -403 | `MOONLAB_CONTROL_IO_ERROR`     | socket-level I/O failure or socket timeout                          |
| -404 | `MOONLAB_CONTROL_PROTOCOL`     | malformed wire frame or unexpected response header                  |
| -405 | `MOONLAB_CONTROL_REJECTED`     | server rejected request (auth failure, refused verb, execute error) |
| -406 | `MOONLAB_CONTROL_TIMEOUT`      | timeout status code                                                 |
| -407 | `MOONLAB_CONTROL_TLS_ERROR`    | TLS handshake, certificate load, or verification failure            |
| -408 | `MOONLAB_CONTROL_RATE_LIMITED` | per-IP token bucket refused                                         |
| -409 | `MOONLAB_CONTROL_SERVER_BUSY`  | concurrent-connection cap hit                                       |

### 2.3 Verbs

```
CIRCUIT <body_len>\n               -- run circuit; body = moonlab-circuit v1 text
<body bytes>
            <- OK <num_doubles>\n<num_doubles * 8 bytes of LE doubles>

SHOTS <shots> <body_len> [seed=<hex64>]\n
                                     -- sample shots; optional exact uint64 seed
<body bytes>
            <- SAMPLES <num_outcomes> seed=<hex64>\n
               <num_outcomes * 8 bytes of LE uint64>

HEALTH\n                           -- liveness ping
            <- OK\n

METRICS\n                          -- Prometheus text exposition
            <- METRICS <num_bytes>\n<num_bytes of metrics text>

QRNG <nbytes>\n                    -- conditioned QRNG draw (wire v1.2+);
                                      1 <= nbytes <= 4096, no body
            <- QRNG <nbytes> caps=<hex16> requests=<u64> bell_passed=<u64>
               bell_performed=<u64> min_chsh=<float> avg_chsh=<float>\n
               <nbytes raw bytes>
               (one header line; wrapped here)

AUTH <hexdigest>\n                 -- HMAC-SHA3-256 of next request body
                                      under the shared secret

CIRCUIT_AUTH <body_len> <hexdigest>\n
<body bytes>
```

The optional seed token is exactly 16 hexadecimal digits and must encode a
non-zero uint64 (`src/control/control_plane.c`).  When the request omits it,
the server assigns a non-zero clock-based seed before execution.  In both forms
the response echoes the effective seed, and setting MOONLAB_CONTROL_LOG=1
records the same value (`src/control/control_plane.c`).  Replaying the same
canonical circuit, shot count, and seed produces byte-identical outcomes.

The release replay probe uses the canonical two-qubit Bell circuit and a fixed
non-zero seed (`tools/seeded_shots_replay_probe.c`).  Run the focused local
executable by building target seeded_shots_replay_probe and running the binary;
it emits one host-independent line containing the seed, shot count, and ordered
outcomes.  The two-host release gate is `scripts/run_seeded_shots_mesh_gate.sh`
(taking two host targets on the command line or via MOONLAB_SEEDED_SHOTS_TARGETS);
it requires a clean tree, stages only the HEAD archive in unique directories,
and records PASS/FAIL evidence after byte comparison in the seeded-shots JSONL
trace:

```text
scripts/icc_traces/moonlab_seeded_shots.jsonl
```

The integer field following the reply verb carries verb-specific units
(`src/control/control_plane.h`), where `OK <n>` specifies a count of doubles,
`SAMPLES <n>` specifies a count of `uint64` outcomes, and `METRICS <n>`
specifies a byte length.

The `CIRCUIT_AUTH` form is a single-shot variant that bundles authentication
and payload (`src/control/control_plane.c`); both forms compute the digest over
the raw body bytes.

### 2.4 QRNG (wire v1.2)

The `QRNG` verb returns conditioned random bytes from the server's release
QRNG path, `moonlab_qrng_bytes` (`src/applications/moonlab_export.h`),
combining hardware and OS entropy, continuous health tests, SHAKE256
conditioning, and a simulated-Bell epoch gate before delivery.

- **Request:** `QRNG` followed by `nbytes` and a newline, with `nbytes` in
  canonical decimal (no sign, no leading zero, and no trailing characters),
  bounded by `1 <= nbytes <= MOONLAB_CONTROL_MAX_QRNG_BYTES` (4096 in
  `src/control/control_plane.h`); larger draws must be requested in chunks. A
  malformed count returns `ERR -404`, and an out-of-range count returns
  `ERR -401` (`src/control/control_plane.c`).
- **Authentication:** Like `CIRCUIT`, when the server has a configured secret,
  the client precedes the verb with the HMAC-SHA3-256 `AUTH` header computed
  over the `QRNG` verb line (or with a tenant prefix,
  `src/control/control_plane.c`), such that the token covers the byte count.
- **Reply:** One header line of space-separated `key=value` status tokens,
  followed by exactly `nbytes` raw bytes (`src/control/control_plane.c`).
  `caps` is the 16-hex-digit capability bitset defined by
  `MOONLAB_QRNG_CAP_HARDWARE_OS_ENTROPY` through
  `MOONLAB_QRNG_CAP_FIPS140_VALIDATED` in `src/applications/moonlab_export.h`;
  `bell_passed` and `bell_performed` count the Bell epoch gates; `min_chsh`
  and `avg_chsh` report the simulated CHSH statistics; and `requests` counts
  conditioned draws in the server process. The snapshot is recorded after the
  draw, and clients must ignore unrecognized keys.
- **Fail-closed behavior:** If `moonlab_qrng_bytes` or
  `moonlab_qrng_get_status` (`src/applications/moonlab_export.h`) fails, the
  reply is `ERR -405 qrng unavailable` with no bytes transmitted, and
  `moonlab_control_qrng_failed_total` increments (`src/control/control_plane.c`).
  The server provides no fallback generator; any client-side fallback must be
  decided and labeled by the client.
- **Admission:** The admission hook (`moonlab_control_server_set_admission_hook`
  in `src/control/control_plane.h`) receives verb `"QRNG"`, `num_qubits = -1`,
  and the byte count in `num_shots`.
- **Confidentiality:** Plain TCP transmits the bytes in the clear
  (`src/control/control_plane.c`), so TLS or a private link is required when
  the draw must remain confidential. HMAC authenticates only the request.

A client health policy for sampling keys (`src/applications/moonlab_export.h`)
requires `caps` bits 0..4 (the release protections),
`bell_passed == bell_performed >= 1`, and `min_chsh > 2`. The release path
reports `0x3f` (bits 0..5, including `MOONLAB_QRNG_CAP_BELL_EPOCH_CERTIFIED`
once the first epoch has passed). Bits 6 and 7
(`MOONLAB_QRNG_CAP_DEVICE_INDEPENDENT_SOURCE` and
`MOONLAB_QRNG_CAP_FIPS140_VALIDATED`) are unclaimed and must not be required.

```c
uint8_t key[32];
moonlab_control_qrng_status_t st;
int rc = moonlab_control_request_qrng("10.77.77.1", 7071, secret, 32,
                                      key, sizeof key, &st);
```

```python
from moonlab.control_plane import request_qrng
data, status = request_qrng("10.77.77.1", 7071, 32, secret=secret)
```

An entropy-only daemon (see `docs/QRNG_SERVICE.md` for deployment, mTLS,
systemd, and Helm configuration) is launched as follows:

```
moonlab-control-server --host 10.77.77.1 --port 7071 \
    --secret-file ~/.config/moonlab/qrng.secret --allow-verbs QRNG \
    --rate-limit-rps 200 --rate-limit-burst 400 \
    --max-concurrent 32 --request-timeout 5
```

## 3. C API surface

```c
#include <quantumsim/control/control_plane.h>

moonlab_control_server_t *srv;
uint16_t port;
moonlab_control_server_open("0.0.0.0", 7070, &srv, &port);

/* Auth (optional but recommended). */
const uint8_t secret[] = {...};
moonlab_control_server_set_secret(srv, secret, sizeof secret);

/* TLS / mTLS (optional). */
moonlab_control_server_use_tls(srv, "cert.pem", "key.pem");
moonlab_control_server_require_client_cert(srv, "ca.pem");

/* Defensive caps. */
moonlab_control_server_set_rate_limit(srv,
    /*tokens_per_sec=*/  10,
    /*burst_capacity=*/ 20);
moonlab_control_server_set_request_timeout(srv, /*secs=*/ 30);
moonlab_control_server_set_max_concurrent(srv,  /*workers=*/ 64);

/* Serve N requests, or moonlab_control_server_shutdown() to exit. */
moonlab_control_server_run(srv, /*max_iters=*/ INT_MAX);

moonlab_control_server_close(srv);
```

Client-side helpers `moonlab_control_submit_circuit`,
`moonlab_control_submit_circuit_shots`,
`moonlab_control_submit_circuit_shots_seeded`, `moonlab_control_submit_health`,
`moonlab_control_submit_metrics`, `moonlab_control_submit_circuit_auth`,
`moonlab_control_submit_circuit_auth_tenant`,
`moonlab_control_submit_circuit_tls`, `moonlab_control_submit_circuit_mtls`,
and `moonlab_control_request_qrng` (wire v1.2), all return `MOONLAB_CONTROL_OK`
or a negative status code declared in `src/control/control_plane.h`.

## 4. Defensive layers

Each request flows through these checks in order (`src/control/control_plane.c`).
Failing any one short-circuits the request before it reaches a worker thread:

| Layer                  | Reject code | Configured by                                                                      | Metric (Prometheus)                              |
|------------------------|-------------|------------------------------------------------------------------------------------|--------------------------------------------------|
| TLS handshake          | --          | `moonlab_control_server_use_tls` / `moonlab_control_server_require_client_cert`    | moonlab_control_tls_handshake_failed_total       |
| Per-IP rate limit      | -408        | `moonlab_control_server_set_rate_limit`                                            | moonlab_control_rate_limited_total               |
| Concurrency ceiling    | -409        | `moonlab_control_server_set_max_concurrent`                                        | moonlab_control_max_concurrent_rejected_total    |
| Per-request timeout    | -403        | `moonlab_control_server_set_request_timeout`                                       | (returns -403 `MOONLAB_CONTROL_IO_ERROR`)        |
| HMAC authentication    | -405 / -404 | `moonlab_control_server_set_secret`                                                | (returns -405 `MOONLAB_CONTROL_REJECTED` or -404 `MOONLAB_CONTROL_PROTOCOL`) |

### 4.1 TLS handshake counter

The `moonlab_control_tls_handshake_failed_total` counter
(`src/control/control_plane.c`) tracks every connection that reaches
`SSL_accept` and fails due to conditions such as an invalid client certificate,
a protocol mismatch, or plain TCP traffic sent to a TLS-only port. A non-zero
rate after provisioning indicates misconfigured clients or a stale CA bundle.

### 4.2 Concurrency ceiling

When `max_concurrent` is positive (`src/control/control_plane.c`), the accept
loop tracks an atomic `active_workers` counter. If a new connection arrives
while `active_workers >= max_concurrent`, the server writes
`ERR -409 server busy` to the socket, closes it, and increments
`moonlab_control_max_concurrent_rejected_total`.

The ceiling bounds concurrent connections in flight rather than requests per
second, and should be paired with `moonlab_control_server_set_request_timeout`
(`src/control/control_plane.h`) so that a misbehaving client cannot hold a slot
indefinitely.

### 4.3 mTLS peer audit log

When `moonlab_control_server_require_client_cert`
(`src/control/control_plane.h`) is enabled and a client connects with a valid
certificate chain, the audit-log line records the peer Subject CN
(`src/control/control_plane.c`):

    [moonlab.control] verb=CIRCUIT n_qubits=2 body=47 shots=0 wall_ms=1.12 rc=0 peer_cn=worker-3.cluster.local

In JSON-format mode (`MOONLAB_CONTROL_LOG_FORMAT=json`,
`src/control/control_plane.c`), the field appears as
`"peer_cn":"worker-3.cluster.local"`. Connections that arrive without a client
certificate never reach the worker; the metric counters above capture the
rejection.

## 5. Metrics endpoint

As a TCP analog of `GET /`, a client connects to the control port and sends
`METRICS` followed by a newline (`src/control/control_plane.c`). The response
is Prometheus 0.0.4 text exposition, where the per-verb request counter carries
a `verb` label and defensive counters are unlabeled:

```
moonlab_control_requests_total{verb="CIRCUIT"}   Successful CIRCUIT requests
moonlab_control_requests_total{verb="SHOTS"}     Successful SHOTS requests
moonlab_control_requests_total{verb="HEALTH"}    HEALTH probes served
moonlab_control_requests_total{verb="METRICS"}   METRICS scrapes served
moonlab_control_requests_total{verb="QRNG"}      QRNG requests (wire v1.2)
moonlab_control_qrng_bytes_total                 QRNG bytes delivered
moonlab_control_qrng_failed_total                QRNG draws that failed closed
moonlab_control_rejected_total                   Requests rejected post-accept
moonlab_control_rate_limited_total               Connections refused by token bucket
moonlab_control_tls_handshake_failed_total       SSL_accept failures
moonlab_control_max_concurrent_rejected_total    Connections refused by concurrency cap
```

A typical scrape config:

```yaml
scrape_configs:
  - job_name: 'moonlab-control'
    static_configs:
      - targets: ['moonlab-0.cluster.local:7070']
    metrics_path: /
    metric_relabel_configs:
      - source_labels: [__name__]
        regex: 'moonlab_control_(.*)'
        action: keep
```

Because the MoonLab control plane uses a custom line protocol instead of HTTP,
Prometheus deployments that cannot scrape raw TCP should use the
`moonlab-control-exporter` sidecar (`tools/exporter/README.md`,
`tools/exporter/moonlab_control_exporter.py`) as a bridge.

## 6. Bindings

### 6.1 Python

```python
import os, signal
from moonlab.control_plane import ControlPlaneServer

with ControlPlaneServer(
    host="0.0.0.0", port=7070,
    secret=os.environ["MOONLAB_SECRET"].encode(),
    tls_cert="cert.pem", tls_key="key.pem",
    client_ca="ca.pem",
    rate_limit_rps=10, rate_limit_burst=20,
    request_timeout_secs=30,
    max_concurrent=64,
) as srv:
    # Entering the context manager spawns the runner thread automatically.
    signal.pause()
```

Runtime tuning (`bindings/python/moonlab/control_plane.py`):

```python
srv.set_max_concurrent(128)
srv.set_request_timeout(60)
srv.set_rate_limit(20, 40)
```

### 6.2 Rust

```rust
use moonlab::control_plane::ControlPlaneServer;

// ControlPlaneServer::open spawns the background runner thread immediately.
let srv = ControlPlaneServer::open("0.0.0.0", 7070)?;
srv.set_secret(&secret)?;
srv.use_tls("cert.pem", "key.pem")?;
srv.require_client_cert("ca.pem")?;
srv.set_rate_limit(10, 20)?;
srv.set_request_timeout(30)?;
srv.set_max_concurrent(64)?;
// ... serve until shutdown ...
srv.shutdown();
```

### 6.3 JavaScript / WASM

Browser deployments do not host control planes; accordingly, the JavaScript
binding provides only the client surface.

## 7. Operational runbook

### 7.1 Concurrency cap tuning

Start with `max_concurrent = number_of_simulator_cores * 2`
(`moonlab_control_server_set_max_concurrent` in `src/control/control_plane.h`).
Because each worker thread spends most of its time inside the simulator backend
(BLAS / OpenMP), doubling the core count gives the I/O path sufficient headroom
to keep BLAS saturated without thrashing. Monitoring
`moonlab_control_max_concurrent_rejected_total` (`src/control/control_plane.c`)
reveals client queueing through a steady non-zero rate, indicating that
operators should raise the cap or scale out.

### 7.2 Rate-limit tuning

The rate limiter is per-source-IP (`src/control/control_plane.c`, supporting
both IPv4 and IPv6 with dual-stack normalization). In deployments behind a load
balancer (LB) where every request appears to originate from the LB IP address,
disable rate limiting by calling
`moonlab_control_server_set_rate_limit(server, 0, 0)`
(`src/control/control_plane.h`) and enforce rate limits at the LB.

### 7.3 mTLS rollout

```
day -7   issue worker certs from internal CA; deploy to clients
day  0   moonlab_control_server_require_client_cert(srv, "internal-ca.pem")
day +1   check moonlab_control_tls_handshake_failed_total; any spike
         indicates a worker that didn't pick up its cert
```

The audit-log peer_cn field (`src/control/control_plane.c`) is the canonical
"which worker did this" record once mTLS is on; pipe stdout/stderr through your
aggregator and group by peer_cn.

### 7.4 Graceful shutdown

```c
moonlab_control_server_shutdown(srv);   /* writes to self-pipe */
/* wait for run() thread to return */
moonlab_control_server_close(srv);
```

The shutdown signal is async-signal-safe; call it from a SIGTERM
handler.

### 7.5 Debugging

```
# Tail-and-parse JSON request log
MOONLAB_CONTROL_LOG=1 MOONLAB_CONTROL_LOG_FORMAT=json ./moonlab-control-server \
  2>&1 | jq 'select(.rc != 0)'

# Watch the cap counter live
watch -n1 'printf "METRICS\n" | nc 127.0.0.1 7070 \
  | grep max_concurrent_rejected_total'
```

## 8. Versioning

The control-plane wire protocol is version 1.2
(`MOONLAB_CONTROL_PROTOCOL_VERSION_MAJOR` and
`MOONLAB_CONTROL_PROTOCOL_VERSION_MINOR` in `src/control/control_plane.h`,
released in Moonlab 1.3.0 following v1.1 in Moonlab 1.2.1). Version 1.1 adds
the optional `SHOTS` request seed and mandatory effective-seed metadata on the
`SAMPLES` response, and version 1.2 adds the `QRNG` verb. New verbs and status
codes are additive, and clients encountering an unknown `OK` header with
trailing bytes should treat those bytes as opaque and pass them through
(`src/control/control_plane.h`).
