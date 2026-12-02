# Moonlab Fleet Deployment

> **Audience:** SREs deploying Moonlab Community Edition (or a private
> overlay built on it) across multiple hosts. This guide covers the
> multi-replica operational concerns outside the scope of the single-node
> `RUNBOOK.md`.
>
> **In scope:** N-replica control plane behind a load balancer,
> secret distribution to a fleet, image registry workflow,
> per-replica observability, fleet-wide rate-limit semantics, and
> rolling upgrades.
>
> **Not in scope:** the live-hardware (QGTL) path, live calibration
> scrapers, and per-tenant billing implementation, which reside in the
> private overlay that consumes the public hooks documented here.

## 1. Topology

A multi-node Moonlab deployment follows the architecture below:

```
                              +--------------------+
            tenants  ----->   | external load LB   |   (TLS-terminating)
                              +---------+----------+
                                        |
                  +---------------------+---------------------+
                  |                     |                     |
       +----------+------+    +---------+--------+   +--------+---------+
       |   control-plane |    |  control-plane   |   |  control-plane   |
       |    replica-0    |    |    replica-1     |   |    replica-2     |
       |    127:7070     |    |    127:7070      |   |    127:7070      |
       +-+--------+------+    +-+-------+--------+   +-+-------+--------+
         |        |             |       |              |       |
         | exporter sidecar     | exporter sidecar     | exporter sidecar
         |        |             |       |              |       |
         v        v             v       v              v       v
            Prometheus federation             (single aggregator)
                              |
                              v
                   +----------+---------+
                   | overlay services   |
                   | - billing meter    |   <-- consumes scheduler
                   | - audit log shard  |       completion hook
                   | - quota service    |   <-- backs admission hook
                   +--------------------+
```

Every control-plane replica operates independently and shares no state beyond what its backing overlay services hold. Because each control-plane instance is a stateless compute node, all tenant state resides in the overlay layer.

## 2. Container Image Build and Registry Workflow

The reference Dockerfile builds a self-contained binary against Debian 12 slim. From the repository root:

```bash
docker build -f deploy/docker/Dockerfile.control-plane \
             -t moonlab/control-plane:1.0.3 \
             --build-arg MOONLAB_VERSION=1.0.3 \
             .
docker build -f deploy/docker/Dockerfile.exporter \
             -t moonlab/control-exporter:1.0.3 \
             .
docker build -f deploy/docker/Dockerfile.gateway \
             -t moonlab/websocket-gateway:1.0.3 \
             .
```

Tag and push to your registry (replace with yours):

```bash
docker tag moonlab/control-plane:1.0.3 myregistry.example/moonlab/control-plane:1.0.3
docker push myregistry.example/moonlab/control-plane:1.0.3
# ... same for control-exporter and websocket-gateway
```

The Community Edition image carries no proprietary code; the CI
hygiene gate (see [CI/CD pipelines](../CI_CD.md) and `docs/operations/RUNBOOK.md`) blocks proprietary
markers from landing in the public source the image is built from.

Image SHA pinning is recommended for fleet upgrades:

```yaml
image:
  repository: myregistry.example/moonlab/control-plane
  tag:        "1.0.3"
  digest:     "sha256:..."
```

## 3. Secret Distribution

Every replica requires the following secrets:

| Secret                       | Where it lives in the image           | Rotated by              |
|------------------------------|---------------------------------------|-------------------------|
| `hmac.bin`                   | `/etc/moonlab/hmac.bin` (raw bytes)   | rotation procedure §4   |
| `tls.crt` + `tls.key`        | /etc/moonlab/server.crt and server.key | cert-manager / manual   |
| (optional) `clients-ca.crt`  | `/etc/moonlab/clients-ca.crt`         | client-CA rotation      |
| (optional) overlay creds     | overlay-defined                       | overlay-defined         |

In Kubernetes, these credentials are supplied through Secret objects:

```bash
kubectl create secret generic moonlab-hmac \
        --from-file=hmac.bin=/path/to/hmac.bin

kubectl create secret tls moonlab-tls \
        --cert=/path/to/server.crt \
        --key=/path/to/server.key

# Optional mTLS:
kubectl create secret generic moonlab-client-ca \
        --from-file=ca.crt=/path/to/clients-ca.crt
```

Reference the secrets in `deploy/helm/moonlab/values.yaml` (consumed by `deploy/helm/moonlab/templates/control-plane.yaml`):

```yaml
controlPlane:
  auth:
    enabled: true
    secretName: moonlab-hmac
  tls:
    enabled: true
    secretName: moonlab-tls
    requireClientCert: true                  # mTLS (Secret must contain ca.crt)
```

Rotate by replacing the Secret and triggering a rolling restart:

```bash
kubectl create secret generic moonlab-hmac --from-file=hmac.bin=/path/to/new.bin \
        --dry-run=client -o yaml | kubectl apply -f -
kubectl rollout restart deployment/moonlab-control-plane
kubectl rollout status  deployment/moonlab-control-plane
```

The old secret remains valid until the last old-image replica terminates (`src/control/control_plane.c`). Plan a 30-second overlap window for in-flight requests, because clients that reuse a stale secret receive `MOONLAB_CONTROL_REJECTED` (ERR -405) and must reconnect.

## 4. Per-Replica and Shared State

Moonlab v1.0.3 exposes the following stateful surfaces in the control plane (`src/control/control_plane.c`):

| Surface                   | Scope                             | Implication for fleet     |
|---------------------------|-----------------------------------|---------------------------|
| HMAC shared secret        | Per-replica copy of the same blob | Identical via Secret      |
| TLS server cert           | Per-replica copy                  | Identical via Secret      |
| Active worker counter     | Per-replica                       | Cap N applies per replica |
| Per-IP rate limiter       | Per-replica                       | See "Rate-Limit Scaling"  |
| Per-tenant admission      | Overlay-defined                   | Must consult shared store |
| Tenant identity (AUTH)    | Stateless on the moonlab side     | Free                      |
| Completion hook output    | Overlay-defined                   | Must forward to a shared sink |

### Rate-Limit Scaling

The per-IP token bucket (`src/utils/token_bucket.h`, `src/control/control_plane.c`) lives in process memory. With N replicas:

- Effective per-IP burst capacity = N * burst (`--rate-limit-burst` in `tools/moonlab-control-server.c` / Helm key controlPlane.rateLimitBurst in `deploy/helm/moonlab/values.yaml`).
- Effective per-IP refill rate = N * rate_rps (`--rate-limit-rps` in `tools/moonlab-control-server.c` / Helm key controlPlane.rateLimitRps in `deploy/helm/moonlab/values.yaml`).

This design allows a tenant's burst budget to scale with fleet size, which accommodates legitimate clients behind a load balancer. If a strict fleet-wide cap is required, install an admission hook (`moonlab_control_server_set_admission_hook` in `src/control/control_plane.h`, Section 5) backed by a shared store (such as Redis, etcd, or a billing service).

### Concurrency-Cap Scaling

The `--max-concurrent` flag in `tools/moonlab-control-server.c` (configured via Helm key controlPlane.maxConcurrent in `deploy/helm/moonlab/values.yaml` and `moonlab_control_server_set_max_concurrent` in `src/control/control_plane.h`) caps in-flight jobs per replica. With three replicas at `maxConcurrent=32`, the fleet handles 96 simultaneous jobs. Because memory usage on a single host is bounded by the replica cap rather than the fleet cap, consult `docs/operations/RUNBOOK.md` Section 9 for sizing.

## 5. Tenant Table and Admission Hook

The admission hook (`docs/EXTENSION_SURFACES.md` Section 6 and `docs/operations/RUNBOOK.md` Section 5) serves as the fleet-wide enforcement point. The hook executes per replica, and the overlay installs it via `moonlab_control_server_set_admission_hook` at daemon startup. Inside the hook, the overlay queries fleet-shared state:

```c
int my_admission(const char *tenant_id, const char *verb,
                 int n_qubits, int n_shots, void *ctx) {
    /* Shared store: Redis / etcd / billing API.  Cache for a few
     * seconds in process to bound the per-request latency. */
    tenant_quota_t q;
    if (fetch_tenant_quota_cached(tenant_id, &q) != 0)
        return MOONLAB_CONTROL_BAD_ARG;     /* unknown tenant */
    if (q.locked_out)
        return MOONLAB_CONTROL_REJECTED;
    if (q.shots_remaining < n_shots)
        return MOONLAB_CONTROL_RATE_LIMITED;
    return 0;
}
```

Distribute the shared store as a sidecar (Redis on the same node) or as a cluster service. Each replica connects to it independently, and the overlay is responsible for synchronizing concurrent decrements.

## 6. Observability

Every replica's Prometheus exporter emits the metrics enumerated in RUNBOOK Section 7. Federate to a central Prometheus instance:

```yaml
# central Prometheus prometheus.yml
scrape_configs:
  - job_name: moonlab-fleet
    metrics_path: /metrics
    static_configs:
      - targets:
        - moonlab-control-0.example:9090
        - moonlab-control-1.example:9090
        - moonlab-control-2.example:9090
```

Alternatively, configure `kubernetes_sd` for automatic target discovery.

### Fleet Alerts

Alerts built on the metrics exported by `tools/exporter/moonlab_control_exporter.py` and `src/control/control_plane.c`:

```promql
# Tenant misconfiguration / auth failures
sum(rate(moonlab_control_rejected_total[5m])) > 5

# Per-IP token bucket firing fleet-wide; raise controlPlane.rateLimitRps or scale out
sum(rate(moonlab_control_rate_limited_total[5m])) > 10

# Fleet at 80% saturation; add replicas before customers see ERR -409
avg(moonlab_control_active_workers) > 0.8 * max_concurrent
```

## 7. Rolling Upgrades

Because the control plane has no on-disk state to migrate (`src/control/control_plane.h`), a rolling upgrade uses the standard Kubernetes rollout (`deploy/helm/moonlab/templates/control-plane.yaml`):

```bash
# 1. Push the new image
docker push myregistry.example/moonlab/control-plane:1.0.4

# 2. Update the helm values
helm upgrade moonlab ./deploy/helm/moonlab \
     --set image.tag=1.0.4 \
     --wait

# 3. Watch the rollout
kubectl rollout status deployment/moonlab-control-plane
```

The default rolling strategy keeps `replicas - 1` instances serving while one instance restarts (`deploy/helm/moonlab/values.yaml`). In-flight requests on the restarting instance are held until the request timeout expires (`--request-timeout` in `tools/moonlab-control-server.c` / Helm key controlPlane.requestTimeoutSec in `deploy/helm/moonlab/values.yaml`, backed by `moonlab_control_server_set_request_timeout` in `src/control/control_plane.h`), after which the connection closes with `MOONLAB_CONTROL_IO_ERROR` (ERR -403). Tenants typically retry, and their next connection reaches a healthy replica.

For zero-cutoff upgrades, use a blue/green strategy by bringing up a parallel deployment of the new version, draining traffic from the previous deployment, and deleting the previous deployment once drained.

## 8. Post-Rollout Validation Procedure

After every rollout, run the following checks from a host that can reach the load balancer:

```bash
# 1. HEALTH probe (unauth, hits LB)
for i in $(seq 1 9); do
    printf 'HEALTH\n' | nc -w 1 lb.example.com 8443
done
# Expect 9x "OK alive" -- if any pod is unhealthy, traffic gets uneven.

# 2. Tenant smoke (requires the test helper from this repo)
./build/test_control_plane_tenant_smoke lb.example.com 8443 acme-corp

# 3. Metrics check
curl -s lb.example.com:9090/metrics | grep -E 'requests_total|rejected_total'
# CIRCUIT counter should be non-zero on every replica.
```

If any check fails, roll back:

```bash
helm rollback moonlab
```

## 9. Per-Host Capacity Benchmarks

Validated on the moonlab smoke host (Apple M-series, 8-core arm64, 2 GB free):

| Workload                        | Per-replica throughput  | Latency P99 |
|---------------------------------|-------------------------|-------------|
| Bell pair, 2 qubits             | ~1500 jobs/sec          | < 5 ms      |
| 16-qubit dense + 1024 shots     | ~25 jobs/sec            | ~40 ms      |
| 28-qubit dense + 64 shots       | ~1 job/sec              | ~1 s        |
| CA-MPS Heisenberg N=12 chi=64   | ~0.2 jobs/sec           | ~5 s        |

Multiply by replica count to estimate fleet throughput. These are floor numbers under a single workload, whereas mixed workloads bottleneck on memory at high qubit counts (see RUNBOOK §9).

## 10. Failure-Mode Reference

| Symptom on a replica          | Likely cause                              | First action                                  |
|------------------------------|-------------------------------------------|-----------------------------------------------|
| ERR -405 bad token spike     | HMAC drift between replicas               | Re-apply Secret, rolling restart              |
| ERR -409 server busy spike   | One replica's `--max-concurrent` saturated | Add replica, raise `controlPlane.maxConcurrent`, or shed load |
| TLS handshake failures        | Cert about to expire / drifted across LB  | Run cert-renew + rolling restart              |
| Replica missing from metrics  | Instance terminated while LB still routes to it | `kubectl describe pod ...` + `kubectl logs`   |
| Replica accepting but slow    | Worker thread oversubscribed              | Check active_workers metric (`src/control/control_plane.c`) |

## Related Documentation

- `docs/operations/RUNBOOK.md`: single-node operational runbook.
- `docs/CONTROL_PLANE.md`: wire protocol reference.
- `docs/EXTENSION_SURFACES.md`: overlay integration guide.
- `COMMUNITY_EDITION.md`: public and commercial product boundary.
- `deploy/helm/moonlab/values.yaml`: canonical Kubernetes configuration parameters.
