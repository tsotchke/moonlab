# Moonlab v1.2.1 production stack (Docker)

The Docker Compose stack runs the following services:

| Service             | Port | Role                                                |
|---------------------|------|------------------------------------------------------|
| `moonlab-control`   | 7070 | Control-plane daemon (line protocol over TCP)        |
| `moonlab-exporter`  | 9090 | HTTP `/metrics` Prometheus bridge                    |
| `prometheus`        | 9091 | Prometheus UI scraping the exporter                  |
| `moonlab-websocket-gateway` | 8765 | WebSocket bridge for browser clients       |

## Runtime-Verification Status (v1.2.1 Candidate)

The Dockerfiles and Compose YAML pass static inspection, although an
end-to-end boot on a Linux host has not yet been recorded in this
repository. The `moonlab-control-server` binary packaged in the image
has been smoke-tested natively (`HEALTH` and `METRICS` round-trip on
macOS arm64) and runs unchanged in the Debian-slim layer. Recording
multi-host cluster boot logs remains open release evidence work; until
that evidence is filed, the Compose stack should be treated as local
build-and-test infrastructure rather than a turnkey cloud distribution.

## Quickstart

```
docker compose -f deploy/docker/docker-compose.yml up --build
```

The initial boot builds three Moonlab images (the control plane in
Debian-slim, and the exporter and WebSocket gateway in python-slim) and
pulls Prometheus; subsequent boots reuse the cached images.

Verify the running stack with the following probes:

```
# HEALTH probe
printf 'HEALTH\n' | nc -w 1 127.0.0.1 7070
# -> OK alive

# METRICS via the line protocol directly
printf 'METRICS\n' | nc -w 1 127.0.0.1 7070 | head

# METRICS via Prometheus HTTP bridge
curl -s http://127.0.0.1:9090/metrics | head

# Prometheus UI
open http://127.0.0.1:9091
```

## Circuit Submission

The following Python example submits a 2-qubit Bell pair through the `moonlab` Python binding:

```python
from moonlab.qgtl   import QgtlCircuit, GateType
from moonlab.control_plane import submit_circuit

c = (QgtlCircuit(num_qubits=2)
     .add_gate(GateType.H,    target=0)
     .add_gate(GateType.CNOT, target=1, control=0))

probs = submit_circuit("127.0.0.1", 7070, c.serialize())
print(probs)   # [0.5, 0.0, 0.0, 0.5]
```

Equivalent calls exist for the Rust (`moonlab::control_plane::submit_circuit`)
and Node.js (`@tsotchkecorp/moonlab` `controlPlaneSubmitCircuit`)
bindings.

## Deployment Hardening

The default `CMD` in `Dockerfile.control-plane` already enables:

- dual-stack v4/v6 listener (`--host ::`)
- 64 in-flight workers cap (`--max-concurrent 64`)
- 60s per-request timeout (`--request-timeout 60`)
- 100 req/s rate limit per source IP with burst of 200 (`--rate-limit-rps 100`)

To enable TLS + mTLS in front of the control plane:

```yaml
# docker-compose.yml override
services:
  moonlab-control:
    volumes:
      - /etc/moonlab/tls:/etc/moonlab/tls:ro
      - /etc/moonlab/secret:/etc/moonlab/secret:ro
    command:
      - --host=::
      - --port=7070
      - --tls-cert=/etc/moonlab/tls/server.pem
      - --tls-key=/etc/moonlab/tls/server.key
      - --client-ca=/etc/moonlab/tls/ca.pem
      - --secret-file=/etc/moonlab/secret/hmac.bin
      - --max-concurrent=64
      - --request-timeout=60
      - --rate-limit-rps=100
      - --rate-limit-burst=200
```

Bind-mount the PEM bundle and HMAC secret from the host. The exporter
continues to communicate over plain TCP with `moonlab-control:7070`
inside the private bridge-isolated network. For external TLS scraping,
point a separate exporter at the host-exposed port and supply
`--tls-ca`, `--client-cert`, and `--client-key` (see
`tools/exporter/README.md`).

## Stack Cleanup

```
docker compose -f deploy/docker/docker-compose.yml down
docker rmi moonlab/control-plane:1.2.1 moonlab/control-exporter:1.2.1 \
  moonlab/websocket-gateway:1.2.1
```

## Architecture

```
   client --line proto--> :7070  moonlab-control (private network)
                                   |
                                   v line proto
                                 :7070
                              moonlab-exporter -- HTTP /metrics --> :9090
                                                       |
                                                       v
                                                  prometheus :9091
```

The control plane serves the Moonlab line protocol over raw TCP.
Because browsers and Prometheus require HTTP, the exporter sidecar
bridges the line protocol to HTTP `/metrics`, whereas native Python,
Rust, and Node clients connect over the line protocol directly.
