# Moonlab QRNG Entropy Service Deployment Note

> Audience: operators running Moonlab as a network quantum random number generator (QRNG) entropy source for model
> serving (sampling keys) or other consumers. Wire reference:
> `docs/CONTROL_PLANE.md` section 2.4 (QRNG verb, wire v1.2).

## 1. Daemon Operation

Launching `moonlab-control-server` (`tools/moonlab-control-server.c`) with `--allow-verbs QRNG`
runs the control-plane daemon with circuit execution disabled. The daemon handles the following
verbs (`src/control/control_plane.c`):

| Verb | Auth | Purpose |
|------|------|---------|
| QRNG nbytes | HMAC (and the TLS client cert, if mTLS is on) | 1..4096 conditioned bytes from `moonlab_qrng_bytes` (`src/applications/moonlab_export.h`), plus the live QRNG status |
| HEALTH | none (TLS handshake still applies) | liveness, OK alive |
| METRICS | none (TLS handshake still applies) | Prometheus text |
| CIRCUIT, SHOTS | refused after authentication with ERR -405 | not served by an entropy-only daemon |

The server fails closed (`src/control/control_plane.c`). If `moonlab_qrng_bytes`
or `moonlab_qrng_get_status` (`src/applications/moonlab_export.h`) reports an
error, the client receives `ERR -405 qrng unavailable` and no bytes, because the
server provides no fallback generator. A client may fall back to its own entropy
source, provided it records that fallback in its output.

The release QRNG path (`src/applications/moonlab_export.h`,
`src/applications/qrng.h`) combines hardware/OS entropy, continuous SP 800-90B
health tests, SHAKE256 conditioning, and a simulated-Bell Clauser-Horne-Shimony-Holt
(CHSH) plumbing gate; it is not a physical device-independent source and does not
claim `MOONLAB_QRNG_CAP_DEVICE_INDEPENDENT_SOURCE` or
`MOONLAB_QRNG_CAP_FIPS140_VALIDATED`. Experimental Pironio/Toeplitz and
entropy-accumulation-theorem (EAT) device-independent QRNG (DI-QRNG) research
primitives reside separately in `src/applications/qrng_di.h` and
`src/crypto/pqc_suite.h`.

Bind address, port, secret, and TLS material are configured through CLI flags in
`tools/moonlab-control-server.c` with no hardcoded host values, so the same
binary and service unit serve both a home staging link and a cloud host.

## 2. Build and Installation

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DQSIM_ENABLE_TLS=ON
cmake --build build --target quantumsim moonlab-control-server
cmake --install build --prefix ~/moonlab-qrng/install-<git-sha>
ln -sfn ~/moonlab-qrng/install-<git-sha> ~/moonlab-qrng/current
```

The installed daemon resolves libquantumsim via $ORIGIN/../lib on Linux and
@loader_path/../lib on macOS (`CMakeLists.txt`). Run `ctest -L control_plane`
before promoting an installation; the QRNG integration test is
`tests/integration/test_control_plane_qrng.c` (CTest target
integration_control_plane_qrng).

## 3. Secrets and Certificates

**HMAC secret.** Use 32 random bytes in a raw file with mode 600. The daemon
(`tools/moonlab-control-server.c`) reads the file as raw bytes, so a trailing
newline counts as part of the key.

```sh
install -d -m 700 ~/.config/moonlab
( umask 077; head -c 32 /dev/urandom > ~/.config/moonlab/qrng.secret )
```

Copy the file to each client with the same mode over SSH or a secret
manager, and never embed it in a configuration file or log. To rotate the secret,
write the new file on the server and on every client, then restart the daemon and
all clients, because clients read the secret at startup. Because the HMAC
(`moonlab_control_hmac_sha3_256` in `src/control/control_plane.h`) is computed
over the verb line (QRNG followed by nbytes and a newline), a token cannot
be replayed to request a different byte count. A captured request can still be
replayed for the same count, which consumes server capacity without revealing any of
the victim's bytes and is bounded by the rate limiter.

**TLS / mTLS (cloud hosts).** Plain TCP carries the bytes in the clear.
Anywhere outside a private point-to-point link, run TLS 1.3 with client
certificates (`moonlab_control_server_require_client_cert` in
`src/control/control_plane.h`), and keep HMAC enabled inside the TLS channel.

Python 3.13+ clients (`request_qrng` and `submit_circuit_tls` using
ssl.create_default_context in `bindings/python/moonlab/control_plane.py`)
verify with X509_STRICT, so the CA requires keyUsage and the leaf certificates require
an authority key identifier. The OpenSSL CLI recipe below
adds those X.509 extensions (passing `openssl verify -x509_strict`) for
certificates loaded via `moonlab_control_server_use_tls` and
`moonlab_control_server_require_client_cert` (`src/control/control_plane.c`),
matching the staging mTLS setup.

```sh
umask 077
cat > ca.ext <<'EOF'
basicConstraints=critical,CA:TRUE
keyUsage=critical,keyCertSign,cRLSign
subjectKeyIdentifier=hash
EOF
cat > server.ext <<'EOF'
basicConstraints=CA:FALSE
keyUsage=critical,digitalSignature
extendedKeyUsage=serverAuth
subjectKeyIdentifier=hash
authorityKeyIdentifier=keyid,issuer
subjectAltName=DNS:qrng.internal,IP:10.0.0.5
EOF
sed -e 's/serverAuth/clientAuth/' -e '/subjectAltName/d' server.ext > client.ext

ec() { openssl req -new -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes \
         -keyout "$1.key" -out "$1.csr" -subj "/CN=$2"; }
# Private CA; keep ca.key offline / in the secret manager.
ec ca moonlab-qrng-ca
openssl x509 -req -in ca.csr -signkey ca.key -out ca.crt -days 825 -extfile ca.ext
# Server cert; the SAN must match what clients dial (DNS name or IP).
ec server qrng.internal
openssl x509 -req -in server.csr -CA ca.crt -CAkey ca.key -CAcreateserial \
  -out server.crt -days 397 -extfile server.ext
# One client cert per consumer; the CN appears in the audit log as peer_cn.
ec lane-1 lane-1
openssl x509 -req -in lane-1.csr -CA ca.crt -CAkey ca.key -CAcreateserial \
  -out lane-1.crt -days 397 -extfile client.ext
openssl verify -x509_strict -CAfile ca.crt server.crt lane-1.crt
```

Pass `--tls-cert server.crt --tls-key server.key --client-ca ca.crt` to the
daemon (`tools/moonlab-control-server.c`). Clients require `ca.crt` to verify
the server, along with their own certificate and private key.

## 4. Service Execution

### 4.1 systemd Service (VM and Bare Metal)

`deploy/systemd/moonlab-qrng.service` defines a user unit, and
`deploy/systemd/qrng.env.example` holds all host-specific values.

```sh
install -Dm644 deploy/systemd/moonlab-qrng.service ~/.config/systemd/user/moonlab-qrng.service
install -Dm600 deploy/systemd/qrng.env.example     ~/.config/moonlab/qrng.env   # edit
systemctl --user daemon-reload
systemctl --user enable --now moonlab-qrng
loginctl enable-linger "$USER"
```

On a cloud host (`deploy/systemd/qrng.env.example` and
`deploy/systemd/moonlab-qrng.service`), set MOONLAB_QRNG_HOST to the
instance's private (VPC) address and MOONLAB_QRNG_TLS_ARGS to the three TLS
flags. Open the port only to the consumers' security group. The unit restarts
on failure and retries without limit, because a user manager cannot wait for
network-online and the bind address may appear late.

### 4.2 Container and Helm Deployment

The control-plane container image (`deploy/docker/docker-compose.yml`) packages
the same daemon from its Dockerfile:

```text
deploy/docker/Dockerfile.control-plane
```

With the Helm chart (`deploy/helm/moonlab/values.yaml` and
`deploy/helm/moonlab/templates/control-plane.yaml`), an entropy-only release
uses the following configuration:

```yaml
controlPlane:
  allowVerbs: "QRNG"
  rateLimitRps: 200
  rateLimitBurst: 400
  maxConcurrent: 32
  requestTimeoutSec: 5
  tls:
    enabled: true
    secretName: moonlab-qrng-tls     # tls.crt, tls.key, ca.crt
    requireClientCert: true
  auth:
    enabled: true
    secretName: moonlab-qrng-hmac    # hmac.bin (32 raw bytes)
exporter:
  enabled: false                     # the stock exporter scrapes plain TCP
```

Once TLS is enabled (`deploy/helm/moonlab/values.yaml`,
`deploy/helm/moonlab/templates/control-plane.yaml`), every connection must
complete the handshake, and with `controlPlane.tls.requireClientCert` enabled it
must also present a client certificate. This requirement applies to `HEALTH`,
`METRICS`, and the chart's `nc`-based probes. Therefore, on a TLS release, either
replace the probes with a TLS-capable exec probe (an image containing `openssl`
and a probe client certificate) or use a `tcpSocket` probe and accept that each
probe increments `moonlab_control_tls_handshake_failed_total`
(`src/control/control_plane.c`). When clients sit behind a Service or load
balancer, the per-IP limiter sees a single address, so size
`controlPlane.rateLimitRps` for the combined client load or enforce rate limiting
at the load balancer.

## 5. Health and Monitoring

Plain TCP:

```sh
printf 'HEALTH\n'  | nc -w 2 <host> <port>          # OK alive
printf 'METRICS\n' | nc -w 2 <host> <port> | tail -n +2
```

TLS / mTLS:

```sh
printf 'HEALTH\n' | openssl s_client -quiet -connect <host>:<port> \
  -CAfile ca.crt -cert probe.crt -key probe.key 2>/dev/null
```

Alert on these Prometheus metrics emitted by `src/control/control_plane.c`:

- moonlab_control_qrng_failed_total increasing: the QRNG path is refusing
  to deliver (health test or Bell gate). Clients are falling back.
- moonlab_control_rejected_total rate: auth failures, malformed requests,
  or refused verbs.
- moonlab_control_rate_limited_total and
  moonlab_control_max_concurrent_rejected_total: the limits are too tight for
  the client load.
- moonlab_control_tls_handshake_failed_total: bad or expired client
  certificates.

Every QRNG reply carries the status (caps, bell_passed/bell_performed,
min_chsh in `src/control/control_plane.h`), so clients check health per draw.
External consumer policies (such as ICC's MoonlabRemoteEntropy client policy)
require `MOONLAB_QRNG_CAP_HARDWARE_OS_ENTROPY` through
`MOONLAB_QRNG_CAP_THREAD_SAFE` (`src/applications/moonlab_export.h`, bits 0..4),
all Bell epochs passed, and CHSH > 2.

## 6. Latency Measurements

These figures measure a 32-byte draw from an external Python client
(MoonlabRemoteEntropy) on dadbox to old-donkey over a direct 1 GbE link,
200 draws per run across 3 runs (`src/control/control_plane.h`), with one TCP
connection per draw.

| Transport | p50 | p90 | p99 |
|-----------|-----|-----|-----|
| plain TCP + HMAC | 1.04 ms | 1.16-1.21 ms | 16.1-16.3 ms |
| mTLS 1.3 + HMAC (P-256) | 6.61 ms | 6.82-6.90 ms | 21.3-22.0 ms |

The p99 tail originates in the QRNG path. In-process
`moonlab_qrng_bytes` (`src/applications/moonlab_export.h`, 32-byte call) has a
p50 of 3 us, whereas approximately 6% of calls exceed 2 ms (p99 8 ms) during
periodic entropy and epoch work (`src/applications/qrng.h`). Because the protocol
uses one request per connection, mTLS adds approximately 5.5 ms for a full
handshake per draw. A consumer requiring lower latency can draw up to
`MOONLAB_CONTROL_MAX_QRNG_BYTES` (4096 bytes in `src/control/control_plane.h`)
at a time and slice the buffer locally.

## 7. Client Configuration (ICC Native Lanes)

```json
"entropy": {
  "source": "moonlab-remote",
  "host": "qrng.internal",
  "port": 7071,
  "secret_file": "~/.config/moonlab/qrng.secret",
  "timeout_s": 0.5,
  "tls": {"ca_file": "~/.config/moonlab/tls/ca.crt",
          "cert_file": "~/.config/moonlab/tls/lane-1.crt",
          "key_file": "~/.config/moonlab/tls/lane-1.key",
          "server_name": "qrng.internal"}
}
```

Omit tls only on a private point-to-point link.

## 8. Staging Instance

The home mesh runs a dev/staging instance on old-donkey using
`deploy/systemd/moonlab-qrng.service`, bound to 10.77.77.1:7071 on the direct
1 GbE link to dadbox. It uses plain TCP with HMAC, --allow-verbs QRNG
(`tools/moonlab-control-server.c`), 200 rps / burst 400, 32 concurrent, and a
5 s timeout. The secret is at ~/.config/moonlab/qrng.secret on both hosts. It
is not a production deployment.
mTLS was verified against the same build with a temporary instance on
10.77.77.1:7072 (`tools/moonlab-control-server.c`), which has since been
stopped. That run used the recipe in section 3. Its throwaway staging PKI is
in ~/moonlab-qrng/tls-staging/ on old-donkey; dadbox has the client cert and
CA.
