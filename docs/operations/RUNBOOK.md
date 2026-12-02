# Moonlab Operations Runbook

> **Audience:** SREs operating a Moonlab Community Edition or Moonlab
> Commercial deployment. Each section specifies the operational
> commands, configuration files, and log diagnostics required for
> day-to-day administration.
>
> **Not in scope:** product overviews or feature summaries (see
> `README.md`), the public/private product boundary (see
> `COMMUNITY_EDITION.md`), and the wire protocol reference (see
> `docs/CONTROL_PLANE.md`).

## 1. Single-Node Deployment

Reference deployment uses the supplied `deploy/docker/docker-compose.yml` stack:

```bash
cd deploy/docker
docker compose up -d moonlab-control moonlab-exporter
docker compose logs -f moonlab-control
```

The stack in `deploy/docker/docker-compose.yml` brings up:

| Service        | Image                              | Port  | Purpose                              |
|----------------|------------------------------------|-------|--------------------------------------|
| moonlab-control | Dockerfile.control-plane (`deploy/docker/docker-compose.yml`) | 7070  | Accepts CIRCUIT / SHOTS / QRNG jobs |
| moonlab-exporter | Dockerfile.exporter (`deploy/docker/docker-compose.yml`) | 9090  | Prometheus scrape endpoint (METRICS) |
| prometheus | prom/prometheus | 9091 | Scrapes exporter port 9090, serves UI |
| moonlab-websocket-gateway | Dockerfile.gateway (`deploy/docker/docker-compose.yml`) | 8765  | Optional WebSocket front-end for browser clients |

Health-check the control plane from the host (`deploy/docker/docker-compose.yml`):

```bash
printf 'HEALTH\n' | nc 127.0.0.1 7070   # expect: OK alive
```

For Kubernetes deployment see `deploy/helm/moonlab/values.yaml` and `deploy/helm/moonlab/templates/control-plane.yaml`. The default values render a single-replica ClusterIP control plane with TLS and HMAC auth disabled until enabled via controlPlane.tls.enabled and controlPlane.auth.enabled in `deploy/helm/moonlab/values.yaml`.

## 2. Initial Configuration

The daemon (`tools/moonlab-control-server.c`) configures transport, TLS, HMAC authentication, and defensive limits via CLI flags (or `deploy/helm/moonlab/values.yaml` keys mapped in `deploy/helm/moonlab/templates/control-plane.yaml`):

```text
--secret-file PATH       raw-byte HMAC-SHA3-256 shared secret
--tls-cert PATH          /etc/moonlab/tls/tls.crt (PEM)
--tls-key PATH           /etc/moonlab/tls/tls.key (PEM)
--client-ca PATH         /etc/moonlab/tls/ca.crt (enables mTLS)
--max-concurrent N       bound on in-flight jobs (e.g. 32)
--rate-limit-rps N       per-source-IP rate ceiling (e.g. 20)
--rate-limit-burst N     per-source-IP burst capacity (e.g. 40)
--request-timeout SECS   per-request socket timeout (seconds, e.g. 30)
--log-format text|json   structured request log format
```

Environment variables read directly by `src/control/control_plane.c`:

```text
MOONLAB_CONTROL_LOG=1          enable structured request logging
MOONLAB_CONTROL_LOG_FORMAT     text or json (default: text)
MOONLAB_CONTROL_MAX_QUBITS     upper bound on circuit qubit count
```

Public moonlab does not enforce any tenant policy.  To accept the
`AUTH <tenant>:<hmac>` form (`src/control/control_plane.h`) and bill / quota per tenant per `COMMUNITY_EDITION.md`, run a
private overlay process that:

1. Links the shared library (`CMakeLists.txt` target `quantumsim`) and owns a
   moonlab_control_server_t instance (`src/control/control_plane.h`).
2. Calls `moonlab_control_server_set_admission_hook`
   to install a quota check (see Section 5).
3. Calls `moonlab_scheduler_set_completion_hook` (`src/distributed/scheduler.h`) to install
   a billing / audit consumer (see Section 6).

The Moonlab Commercial deployment includes such an overlay, whereas Community Edition operators implement their own (`examples/extensions/open_core_overlay_demo.c`).

## 3. HMAC Secret Rotation

The HMAC shared secret authenticates clients to the server (`moonlab_control_server_set_secret` in `src/control/control_plane.h`). Rotate quarterly or after any suspected leak:

1. Generate a fresh 32-byte secret on the operator workstation:
   ```bash
   openssl rand -hex 32 | tee new-secret.hex
   ```
2. Pre-stage the new secret on every server host (for example, through the secrets store backing the Kubernetes Secret referenced by controlPlane.auth.secretName in `deploy/helm/moonlab/values.yaml`).
3. Reload the control plane. Because the daemon reads `--secret-file` (`tools/moonlab-control-server.c`) at startup, perform a rolling restart of the replicas:
   ```bash
   kubectl rollout restart deployment/moonlab-control-plane
   ```
4. Distribute the new secret to client tenants out-of-band without committing it to the public repository, because the public-hygiene CI gate documented in [CI/CD pipelines](../CI_CD.md) and Section 11 rejects credential-shaped tokens.
5. After the cutover window, revoke the old secret.

There is **no on-the-wire renegotiation** of the secret (`src/control/control_plane.c`). Clients using the old secret receive ERR -405 bad token, the connection closes, and clients must reconnect with the new secret.

## 4. TLS Certificate Rotation

The control plane (`src/control/control_plane.c`, `tools/moonlab-control-server.c`) loads the certificate and private key via `moonlab_control_server_use_tls` at startup (only SIGINT and SIGTERM are caught for graceful shutdown in `tools/moonlab-control-server.c`).  In Kubernetes, `deploy/helm/moonlab/templates/control-plane.yaml` mounts the TLS Secret under /etc/moonlab/tls with tls.crt, tls.key, and optional ca.crt; operators using cert-manager can pair a Certificate resource with a rolling restart trigger on Secret rotation.

To rotate manually (`tools/moonlab-control-server.c`):

1. Place the new tls.crt and tls.key at the `--tls-cert` and `--tls-key` paths used by `tools/moonlab-control-server.c` (`moonlab_control_server_use_tls` in `src/control/control_plane.c`).
2. Restart the `moonlab-control-server` process or roll the Kubernetes Deployment:
   ```bash
   # Kubernetes rolling restart (after updating the TLS Secret):
   kubectl rollout restart deployment/moonlab-control-plane
   # Standalone host: stop (SIGTERM) and start moonlab-control-server with --tls-cert / --tls-key
   ```
3. Verify the new certificate is in effect:
   ```bash
   openssl s_client -connect controlplane:7070 -servername moonlab.example </dev/null \
       | openssl x509 -noout -dates
   ```

## 5. Per-Tenant Admission Hook Configuration (v1.0.3)

The admission hook gates every authenticated request before
dispatch.  Use it for:

- Per-tenant daily / monthly shot budgets.
- Per-tenant rate limits (beyond the per-IP one).
- Paid-tier qubit-count caps.
- Emergency tenant lockout.

C signature:

```c
int my_admission(const char *tenant_id,
                 const char *verb,
                 int         num_qubits,
                 int         num_shots,
                 void       *ctx);
// return 0 to allow; MOONLAB_CONTROL_RATE_LIMITED (-408) for over-quota;
//        MOONLAB_CONTROL_REJECTED  (-405) for tier-blocked / locked-out.

moonlab_control_server_set_admission_hook(server, my_admission, &state);
```

The hook fires after AUTH succeeds and the verb header is parsed
but **before** the circuit body is read, so refused jobs do not
consume bandwidth or simulator time.

Typical overlay structure (`src/control/control_plane.h`):

1. Look up tenant_id in a tenant table (database, in-memory cache,
   etcd, ...).
2. Compute remaining quota (shots this billing period minus the requested shot count).
3. If the quota is exceeded, return `MOONLAB_CONTROL_RATE_LIMITED` and log `tenant_id`, `verb`, `requested_shots`, and `budget_remaining`.
4. If the request is allowed, return 0 so that execution proceeds and fires the completion hook (Section 6) where the budget is debited.

**Common pitfalls:**

- A return value of 0 allows the request, whereas any non-zero value refuses it and is sent to the client as an ERR status line (`src/control/control_plane.c`).
- Because the hook executes on the worker thread, it must be thread-safe.
- A blocking hook stalls the worker, so network-backed tenant lookups should be cached aggressively.

### Python Overlay (v1.0.3)

```python
from moonlab.control_plane import ControlPlaneServer
from moonlab.token_bucket import TokenBucket
from moonlab.constants import MOONLAB_CONTROL_RATE_LIMITED, MOONLAB_CONTROL_REJECTED

# per-tenant buckets: refill 100 shots/sec, burst 1000.
buckets: dict[str, TokenBucket] = {}
locked_out = {"banned-tenant"}

def admission(tenant_id, verb, num_qubits, num_shots):
    if tenant_id is None:
        return MOONLAB_CONTROL_REJECTED   # require AUTH <tenant>:<hmac>
    if tenant_id in locked_out:
        return MOONLAB_CONTROL_REJECTED
    b = buckets.setdefault(tenant_id, TokenBucket(burst=1000, refill_per_sec=100))
    cost = num_shots if num_shots > 0 else 1
    if not b.take(cost):
        return MOONLAB_CONTROL_RATE_LIMITED
    return 0

with ControlPlaneServer(host="0.0.0.0", port=7070,
                        secret=open("/etc/moonlab/hmac.bin", "rb").read()) as srv:
    srv.set_admission_hook(admission)
    srv.run()
```

### Rust Overlay (v1.0.3)

```rust
use moonlab::admission_hook::{AdmissionDecision, AdmissionHook};
use moonlab::token_bucket::TokenBucket;
use std::collections::HashMap;
use std::sync::Mutex;

let buckets: Mutex<HashMap<String, TokenBucket>> = Mutex::new(HashMap::new());

let hook = AdmissionHook::new(move |req| {
    let Some(tid) = req.tenant_id() else {
        return AdmissionDecision::Refused(-405);  // require AUTH <tenant>:<hmac>
    };
    let mut tab = buckets.lock().unwrap();
    let bkt = tab.entry(tid.to_string())
        .or_insert_with(|| TokenBucket::new(1000, 100));
    let cost = if req.num_shots() > 0 { req.num_shots() as u64 } else { 1 };
    if bkt.take(cost) {
        AdmissionDecision::Admitted
    } else {
        AdmissionDecision::Refused(-408)  // MOONLAB_CONTROL_RATE_LIMITED
    }
});
// Caller manages the moonlab_control_server_t lifetime (see
// bindings/rust/moonlab/tests/admission_hook_e2e.rs for the
// full pattern) and installs the hook via `hook.install(server)?`.
```

Both snippets use the language-native [TokenBucket] port
(`bindings/python/moonlab/token_bucket.py`,
`bindings/rust/moonlab/src/token_bucket.rs`) so the overlay does
not need to call out to the C primitive across the FFI boundary
on every admission decision.

## 6. Completion Hook Configuration for Billing, Audit, and Dashboards

The completion hook fires after every **successful** scheduler run
(failed dispatches do not fire it):

```c
void my_completion(const moonlab_job_t          *job,
                   const moonlab_job_results_t  *results,
                   const char                   *backend_name,
                   void                         *ctx);

moonlab_scheduler_set_completion_hook(my_completion, &state);
```

Inside the hook:

```c
const char *tenant_id  = moonlab_scheduler_current_tenant_id();
const char *request_id = moonlab_scheduler_current_request_id();
const int   n_qubits   = results->num_qubits;
const int   n_shots    = results->total_shots;
```

- Use a worker queue inside the callback to hand off records to the billing, audit, or dashboard sinks without blocking the scheduler.
- Treat the hook as best-effort delivery by buffering to disk and forwarding records later if the sink is unavailable, because the scheduler does not retry hook failures.
- Because the completion hook is single-slot, install the overlay's hook at process start and do not swap it mid-run.

## 6.5 Client Integration Examples

Every binding exposes the tenant-form AUTH submission.  Each
example assumes the customer has been issued a shared HMAC secret
and a tenant_id by the operator.

### Python (`bindings/python/moonlab/control_plane.py`)

```python
from moonlab.control_plane import submit_circuit
from moonlab.qgtl import GateType, QgtlCircuit

c = (QgtlCircuit(num_qubits=2)
       .add_gate(GateType.H, target=0)
       .add_gate(GateType.CNOT, target=1, control=0))

probs = submit_circuit(
    "moonlab.example.com", 8443,
    c.serialize(),
    secret=b"<32-byte HMAC secret from operator>",
    tenant_id="acme-corp",
)
# probs == [0.5, 0.0, 0.0, 0.5]
```

### Rust (`bindings/rust/moonlab/src/control_plane.rs`)

```rust
use moonlab::control_plane::submit_circuit_auth_tenant;
use moonlab::qgtl::{GateType, QgtlCircuit};

let mut c = QgtlCircuit::new(2)?;
c.add_gate(GateType::H, 0, -1, &[])?;
c.add_gate(GateType::Cnot, 1, 0, &[])?;
let text = c.serialize()?;

let probs = submit_circuit_auth_tenant(
    "moonlab.example.com", 8443,
    &text,
    b"<32-byte HMAC secret from operator>",
    "acme-corp",
)?;
// probs == vec![0.5, 0.0, 0.0, 0.5]
```

### JavaScript / Node (`@tsotchkecorp/moonlab/control-plane`)

```typescript
import { submitCircuit } from '@tsotchkecorp/moonlab/control-plane';

const probs = await submitCircuit({
  host: 'moonlab.example.com', port: 8443,
  circuitText: bellCircuitText(),
  secret: Buffer.from('<32-byte HMAC secret from operator>'),
  tenantId: 'acme-corp',
});
// probs === [0.5, 0, 0, 0.5]
```

### Common Wire Format

```
AUTH acme-corp:<64-hex-HMAC-SHA3-256>\n
CIRCUIT <N>\n
<N bytes of moonlab-circuit-v1 text>
```

The HMAC is keyed on the operator-issued shared secret and computed
over the verb line including its trailing newline.  Tenant_id is
the identity claim; HMAC is the AUTHN check.  All three bindings
reject malformed tenant_ids client-side before connecting.

## 7. Prometheus Metrics Reference

The METRICS verb (`src/control/control_plane.h`) returns Prometheus text-format counters.  Scrape
from the `moonlab-control-exporter` sidecar (`tools/exporter/moonlab_control_exporter.py`) or directly:

```bash
printf 'METRICS\n' | nc 127.0.0.1 7070
```

Stable counters (`src/control/control_plane.c`):

| Metric                                          | Meaning                                                   |
|-------------------------------------------------|-----------------------------------------------------------|
| moonlab_control_requests_total{verb=...}        | Per-verb request counter (CIRCUIT, SHOTS, HEALTH, METRICS, QRNG)|
| moonlab_control_rejected_total                  | Requests refused (bad input, auth, execute failure)       |
| moonlab_control_rate_limited_total              | Requests refused by the per-IP token bucket               |
| moonlab_control_tls_handshake_failed_total      | TLS handshakes that failed in SSL_accept                  |
| moonlab_control_max_concurrent_rejected_total   | Connections refused by the bounded thread-pool ceiling    |
| moonlab_control_admission_refused_total         | Requests refused by the v1.0.3 admission hook (over-quota / tier-blocked / lockout) |
| moonlab_control_completion_hook_fires_total     | Successful runs whose completion hook executed; monitor alongside CIRCUIT/SHOTS to confirm that the billing pipeline keeps up |

Alerting suggestions (scraped from `tools/exporter/moonlab_control_exporter.py` / `src/control/control_plane.c`):

```promql
# Auth or request failures: check log lines tagged "bad token" / "missing AUTH"
rate(moonlab_control_rejected_total[5m]) > 1.0

# Concurrent cap hit: scale out replicas or raise --max-concurrent (controlPlane.maxConcurrent)
rate(moonlab_control_max_concurrent_rejected_total[5m]) > 0

# Client cert problems: correlate with the mTLS audit log
rate(moonlab_control_tls_handshake_failed_total[5m]) > 0.1

# Overlay admission policy refusing volume: inspect per-tenant quota dashboard
rate(moonlab_control_admission_refused_total[5m]) > 5

# Successful CIRCUIT submissions not firing completion hook
rate(moonlab_control_requests_total{verb="CIRCUIT"}[5m]) - rate(moonlab_control_completion_hook_fires_total[5m]) > 1
```

## 8. Common Error Diagnostics

### ERR -405 bad token

HMAC mismatch (`MOONLAB_CONTROL_REJECTED` in `src/control/control_plane.h`). Verify:

- The client is using the same secret as the server (`--secret-file` in `tools/moonlab-control-server.c`).
- The client sends the AUTH line before the CIRCUIT header line in that order (a TLS wrapper that buffers or coalesces writes can break the HMAC).
- The HMAC is computed over the **verb line including the trailing newline** rather than the body.

### ERR -405 missing AUTH

The server has a secret configured (`--secret-file` in `tools/moonlab-control-server.c`), whereas the client sent CIRCUIT or SHOTS without a preceding AUTH line. Either:

- The client was not upgraded; use `moonlab_control_submit_circuit_auth` (or `moonlab_control_submit_circuit_auth_tenant`) instead of `moonlab_control_submit_circuit` (`src/control/control_plane.h`).
- The server has `--secret-file` (or controlPlane.auth.enabled in `deploy/helm/moonlab/values.yaml`) configured in an environment that should run unauthenticated (such as development); omit `--secret-file` in `tools/moonlab-control-server.c` for unauthenticated mode.

### ERR -408 rate limited

Per-IP token bucket exhausted (`MOONLAB_CONTROL_RATE_LIMITED` in `src/control/control_plane.h`).  Look at
the rate-limited counter (`src/control/control_plane.c`) and the access log to find the
offending source.  Either:

- Raise `--rate-limit-rps` (`tools/moonlab-control-server.c` / controlPlane.rateLimitRps in `deploy/helm/moonlab/values.yaml`) if this is legitimate
  traffic.
- Add the source to an upstream allow-list and bypass the bucket
  for it.

### ERR -409 server busy

Concurrent-cap hit (`MOONLAB_CONTROL_SERVER_BUSY` in `src/control/control_plane.h`).  Either:

- Scale out replicas (preferred).
- Raise `--max-concurrent` (`tools/moonlab-control-server.c` / controlPlane.maxConcurrent in `deploy/helm/moonlab/values.yaml`); each in-flight job consumes
  roughly `2^N * 16` bytes of state-vector memory for an N-qubit
  dense run.  At 32 qubits that is 64 GiB per job, so the cap
  protects the host from OOM.

### ERR -405 tenant rejected

A v1.0.3+ admission hook (`moonlab_control_server_set_admission_hook` in `src/control/control_plane.h`) refused this tenant.  Logs on the overlay
side identify which check fired (quota, lockout, tier).  No
moonlab-side action; this is by design.

### Accepted Connections Without a Response

This symptom typically indicates that `--request-timeout` (`tools/moonlab-control-server.c` / controlPlane.requestTimeoutSec in `deploy/helm/moonlab/values.yaml`) has expired during a slow circuit-body upload. Check kernel logs (`dmesg`) and the access log for `TIMEOUT` lines, and increase `--request-timeout` in `tools/moonlab-control-server.c` (`moonlab_control_server_set_request_timeout` in `src/control/control_plane.h`) if clients legitimately upload large circuits slowly.

## 9. Capacity Planning

### Single-Host (Localhost / Loopback)

Re-measured 2026-05-21 against v1.0.5 on the moonlab smoke host (Apple M-series, 8-core arm64), via `benchmarks/control_plane_loadtest.c` (`control_plane_loadtest` target in `CMakeLists.txt`):

| Config                                         | Throughput     | P50    | P90    | P99    |
|------------------------------------------------|----------------|--------|--------|--------|
| 4 workers, Bell 2q, HMAC auth, no tenant       | 5 222 req/sec  | 0.73 ms| 1.17 ms| 1.54 ms|
| 16 workers, Bell 2q, HMAC + tenant_id          | 2 597 req/sec  | 6.06 ms| 6.93 ms| 12.2 ms|

The v1.0.3 baseline (4 674 / 2 577 req/sec) is preserved for historical reference. The +11% gain on the 4-worker configuration falls within measurement noise, because the v1.0.5 audit response modified the admission and completion counters and added the optional `audit_buffer` (`src/utils/audit_buffer.h`) primitive, neither of which runs in the default load test.

The server configuration in `benchmarks/control_plane_loadtest.c` (`tools/moonlab-control-server.c`) used `--max-concurrent 32 --rate-limit-rps 5000 --rate-limit-burst 10000`, with 0 errors in both runs. The tenant-form AUTH adds a few microseconds of HMAC and protocol parsing per request; at 16 concurrent clients on 8 cores, the worker pool is the binding constraint rather than AUTH overhead.

### Remote-Load Baseline (Public-Redacted)

Measured 2026-05-21 against v1.0.5 across a private validation network, with hostnames, IP addresses, DNS names, gateway routes, and network topology intentionally omitted from this public runbook. The client runner was `tools/fleet_loadtest.py` (standard-library Python requiring no Moonlab build on remote hosts), and the server configuration (`tools/moonlab-control-server.c`) used `--max-concurrent 64 --rate-limit-rps 20000 --rate-limit-burst 40000`.

| Scenario                              | Throughput  | P50      | Errors |
|---------------------------------------|-------------|----------|--------|
| single remote client, HMAC no tenant  |  19.6 req/s | 413 ms   | 0      |
| two remote clients, 128 workers total | ~300 req/s  | ~421 ms  | 84 / 2401 (3.5%) |
| single remote client, tenant auth     |  41.4 req/s | 399 ms   | 0      |

The per-request latency floor in this public-redacted run is about 400 ms (`tools/fleet_loadtest.py`). Throughput scales with worker count up to the server's `--max-concurrent` ceiling (`src/control/control_plane.c`), beyond which the concurrent-rejected counter tracks backpressure refusals. Errors at 128 concurrent workers against `--max-concurrent` 64 in `tools/moonlab-control-server.c` reflect expected backpressure rather than protocol failures; increasing `--max-concurrent` to 256 eliminates them.

Counters scraped after cross-host load on the v1.0.5 server (`src/control/control_plane.c`) preserve the round-1 partition invariant, in which the rejected counter tracks only bad-input, authentication, and execution failures, the admission-refused counter remains independent (0 in this run because no admission hook was installed), and max-concurrent rejections (9) reflect backpressure.

### Remote Load Reproduction

```bash
# On the server host:
build/moonlab-control-server --host 0.0.0.0 --port 17075 \
    --secret-file /tmp/fleet-secret.bin \
    --max-concurrent 256 --rate-limit-rps 20000 --rate-limit-burst 40000 &

# On any client host with python3.6+ (no moonlab build needed):
python3 tools/fleet_loadtest.py --host <server-ip> --port 17075 \
    --secret <ascii-secret> --workers 32 --duration 10 \
    [--tenant acme-corp]
```

Re-run on your host:

```bash
./moonlab-control-server --port 17071 \
    --secret-file /etc/moonlab/hmac.bin \
    --max-concurrent 32 --rate-limit-rps 5000 --rate-limit-burst 10000 &

./control_plane_loadtest --host 127.0.0.1 --port 17071 \
    --secret-file /etc/moonlab/hmac.bin \
    --tenant acme-corp --workers 16 --duration 5
```



Per-replica resource budget at `--max-concurrent 32` (`tools/moonlab-control-server.c`, `src/control/control_plane.c`):

- **Memory:** state-vector workloads dominate at high qubit counts (`src/control/control_plane.c`). Plan for `2^(worst-case-qubits) * 16` bytes multiplied by `max-concurrent`; for 32 qubits at 32 concurrent jobs, this budget reaches 2 TiB. Use `MOONLAB_CONTROL_MAX_QUBITS` (environment variable in `src/control/control_plane.c`) or admission-hook tier gating to bound per-tenant qubit count.
- **CPU:** the scheduler (`src/distributed/scheduler.h`) uses OpenMP fan-out with a default of 1 worker per job. Tune OpenMP threads for the underlying core count; each MPS or CA-MPS path is approximately single-threaded, whereas state-vector kernels vectorize.
- **Network:** results return as binary doubles (probabilities, `8 bytes * 2^qubits`) or shot outcomes (`8 bytes * num_shots`) per `src/control/control_plane.h`. Plan for ~10 MB/s per replica at typical workloads.

## 10. Backup and Disaster Recovery

Because the Moonlab runtime is stateless (`src/control/control_plane.h`), the Moonlab process itself holds no persistent state requiring backup. Durable operational data resides in:

- The overlay's billing and audit store (Section 6, `moonlab_scheduler_set_completion_hook`).
- The customer-facing tenant directory (Section 5, `moonlab_control_server_set_admission_hook`).
- The TLS certificate and HMAC secret (Sections 3 and 4, `deploy/helm/moonlab/values.yaml`).

Restoration procedures depend on the overlay implementation. Moonlab Commercial customers have an SLA-backed restore playbook, whereas Community Edition operators maintain their own.

## 11. Public-CI Hygiene Gate

The public-hygiene CI lane (documented in [CI/CD pipelines](../CI_CD.md)) enforces the following checks on every pull request:

1. Greps for proprietary-marker prefixes (PROPRIETARY and TSOTCHKE-INTERNAL comments) in the CI workflow (`docs/CI_CD.md`) and fails on match.
2. Greps for credential shapes (AWS / GitHub / OpenAI / JWT / PEM) and fails on match.

If a legitimate pull request triggers a match, apply the appropriate remediation:

- If the marker form was descriptive (for example, documentation quoting `"PROPRIETARY:"` verbatim), anchor the test pattern more narrowly or rephrase the documentation.
- If the credential shape was a test fixture (such as a JWT signed with a published example secret), add an explicit allowlist entry in the workflow.

Do not relax the patterns to make the test pass, because both gates exist to catch accidental leaks.

## Related Documentation

- `docs/CONTROL_PLANE.md`: protocol reference and status codes.
- `docs/STABLE_ABI.md`: C symbols that remain stable across the v1.x line.
- `docs/EXTENSION_SURFACES.md`: integration guide for overlay authors.
- `COMMUNITY_EDITION.md`: public and commercial product boundary.
- `examples/extensions/open_core_overlay_demo.c`: reference overlay code exercising all four extension surfaces.
