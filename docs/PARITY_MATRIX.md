# Cross-language parity matrix

Coverage of Moonlab capabilities across the four bindings on the v1.4.0 /
ABI 1.0.0 line.

| Symbol | Meaning |
|--------|---------|
| ✅     | Full parity with the C surface |
| ◐      | Partial (see footnote) |
| ✗      | Not exposed in this binding (intentional) |

## Quantum core

| Capability                              | C   | Python      | Rust              | JS                |
|-----------------------------------------|-----|-------------|-------------------|-------------------|
| State vector + gates (≤32 qubits)       | ✅  | `core.py` (zero-copy views) | `state.rs` (zero-copy `amplitudes_slice`) | `quantum-state.ts`|
| Circuit builder                         | ✅  | `core.py`   | `state.rs`        | `circuit.ts`      |
| Bell-pair primitive + CHSH + Mermin     | ✅  | `algorithms.py` | `bell.rs`     | `bell.ts`         |
| Grover search                           | ✅  | `algorithms.py` | `grover.rs`   | `grover.ts` / `moonlab-algorithms` |
| VQE + native autograd                   | ✅  | `algorithms.py` | `vqe.rs`      | `vqe.ts` / `moonlab-algorithms` |
| VQE ergonomics: UCCSD ansatz, QNG optimizer, string optimizers, hyperparams (since v1.2) | ✅ | `algorithms.py` | ✗ ¹⁸ | `vqe.ts` |
| QAOA                                    | ✅  | `algorithms.py` | `qaoa.rs`     | `qaoa.ts`         |
| Quantum annealing (Ising + full QUBO, ABI 0.8.0 + v2 ABI 0.9.0) | ✅ | `annealing.py` | `annealing.rs` | `annealing.ts` |
| Runtime capability introspection (`moonlab_get_runtime_capabilities`, ABI 0.9.0+) | ✅ | `core.py` | `lib.rs` | `moonlab_export_lean.c` (WASM-gated) |
| Noise channels (Kraus trajectory, `noise.h`) | ✅ | `noise.py` | `noise.rs`      | `noise.ts` ¹⁹     |
| Readout error + composite `noise_model_t` | ✅ | `noise.py`  | `noise.rs` ¹⁹     | `noise.ts` ¹⁹     |
| Clifford tableau backend                | ✅  | `clifford.py` | `clifford.rs`   | `clifford.ts`     |
| Pauli-frame batch sampler (`pauli_frame.h`, since v1.2) | ✅ | ✗ ²⁰ | ✗ ²⁰      | `pauli-frame.ts`  |
| Gate-fusion DAG                         | ✅  | `fusion.py` | `fusion.rs`       | `fusion.ts`       |
| Chemistry helpers (`Molecule`, STO-3G coefficients) | ✅ | `chemistry.py` | ✗    | ✗ ²¹              |
| Error mitigation (ZNE / PEC / readout calibration) | ✅ | `error_mitigation.py` | ✗ | ✗            |

## Tensor networks

| Capability                              | C   | Python      | Rust              | JS                |
|-----------------------------------------|-----|-------------|-------------------|-------------------|
| MPS state + SVD truncation              | ✅  | `tdvp.py`   | `tdvp.rs`         | `tensor-network.ts` ⁴ |
| Two-site adaptive TDVP (entropy-PID)    | ✅  | `tdvp.py`   | `tdvp.rs`         | `tdvp.ts`         |
| MPDO noise simulator                    | ✅  | `mpdo.py`   | `mpdo.rs`         | `mpdo.ts`         |
| DMRG (variational ground state)         | ✅  | `dmrg.py`   | `dmrg.rs`         | `tensor-network.ts` ¹ |
| CA-MPS (Clifford-assisted MPS)          | ✅  | `ca_mps.py` | `ca_mps.rs`       | `ca-mps.ts`       |
| CA-MPS variational-D (Clifford search)  | ✅  | `ca_mps.py` | `ca_mps.rs`       | `ca-mps.ts` ²     |
| CA-MPS Born-rule sampling (since v0.10) | ✅  | `ca_mps.py` | `ca_mps.rs`       | `ca-mps.ts` ³     |
| CA-PEPS 2D                              | ✅  | `ca_peps.py`| `ca_peps.rs`      | `ca-peps.ts`      |

## Quantum geometry + topology

| Capability                              | C   | Python      | Rust              | JS                |
|-----------------------------------------|-----|-------------|-------------------|-------------------|
| Berry curvature grid integrator         | ✅  | `topology.py` | `topology.rs`   | `topology.ts`     |
| Chern number (FHS + parallel-transport) | ✅  | `topology.py` | `topology.rs`   | `topology.ts`     |
| Real-space Bianco-Resta Chern marker    | ✅  | `topology.py` | `topology.rs`   | `topology.ts`     |
| Haldane / Kane-Mele / BHZ / Kitaev / Hofstadter models | ✅ | `topology.py` | `topology.rs` | `topology.ts` |
| Kane-Mele full Rashba (since v0.10)     | ◐ ¹⁴ | `topology.py` | `topology.rs`  | `topology.ts`     |
| Z_2 invariant (block-Chern + Wilson-loop, since v0.10) | ✅ | `topology.py` | `topology.rs` | `topology.ts` |
| Quasicrystal Chern mosaic (Bianco-Resta KPM, L=O(300)) | ✅  | `topology.py` | `topology.rs` ⁵ | ✗ ⁵             |

## Topological QC + QEC

| Capability                              | C   | Python      | Rust              | JS                |
|-----------------------------------------|-----|-------------|-------------------|-------------------|
| Surface code (rotated, d × d)           | ✅  | `surface_code.py` | `surface_code.rs` | `surface-code.ts`|
| Threshold sweep harness                 | ✅  | `surface_code.py` | `surface_code.rs` | `surface-code.ts`|
| Decoder zoo (GREEDY, MWPM-exact, SBNN, LIBIRREP_SS, PyMatching) | ✅ ¹⁵ | `decoder.py` | `decoder.rs` | `decoder.ts` |
| Union-find decoder (`uf_decoder.h`, since v1.2) | ✅ | ✗ ²⁰ | ✗ ²⁰            | `uf-decoder.ts`   |
| QGTL circuit ingestion                  | ✅  | `qgtl.py`   | `qgtl.rs`         | `qgtl.ts`         |
| libirrep QEC zoo bridge (opt-in)        | ✅ ⁶ | `libirrep_qec.py` | `libirrep_qec.rs` | `libirrep-qec.ts` |
| Z_2 1+1D lattice gauge theory           | ✅  | `ca_mps.py` | `z2_lgt.rs`      | `ca-mps.ts`       |

## Distributed + cloud

| Capability                              | C   | Python      | Rust              | JS                |
|-----------------------------------------|-----|-------------|-------------------|-------------------|
| Distributed scheduler MVP               | ✅  | `scheduler.py` | `scheduler.rs` | `scheduler.ts`    |
| MPI state-vector partitioning           | ✅ ⁷ | `distributed.py` ⁷ | ✗          | ✗ ⁷              |
| Control plane (line protocol)           | ✅  | `control_plane.py` | `control_plane.rs` | `control-plane.ts` ⁸ |
| Control plane TLS / mTLS                | ✅  | `control_plane.py` | `control_plane.rs` ⁹ | `control-plane.ts` ⁸ |
| Control plane HMAC-SHA3 auth            | ✅  | `control_plane.py` | `control_plane.rs` | `control-plane.ts` ⁸ |
| Control plane admission hook (since v1.0.3) | ✅ | `control_plane.py` | ✗ ⁹          | ✗                |
| Token-bucket rate limiter (`utils/token_bucket.h`) | ✅ | `token_bucket.py` | `token_bucket.rs` | ✗    |
| Audit buffer (`utils/audit_buffer.h`)   | ✅  | ✗          | ✗                | ✗                |
| Prometheus exporter sidecar             | ✅ ¹⁰| -          | -                 | -                 |
| WebSocket gateway (since v1.0)          | ✅ ¹¹| -          | -                 | -                 |
| Docker production stack                 | ✅ ¹²| -          | -                 | -                 |

## Differentiable physics + ML

| Capability                              | C   | Python      | Rust              | JS                |
|-----------------------------------------|-----|-------------|-------------------|-------------------|
| VQE exact gradient (`moonlab_vqe_gradient`, ABI 0.4.0 + opt-in setters ABI 0.9.0) | ✅ | ✗ | ✅ ¹⁶ | ✗ |
| Native reverse-mode autograd circuit (`differentiable.h`) | ✅ | `diff.py` / `torch_layer.py` | ✗ | ✗ |
| D11 Batched adjoint QNN & ML substrate (`quantum_ml_substrate.h`) | ✅ | `ml_substrate.py` / `torch_layer.py` | ✗ | ✗ |
| Feynman diagram rendering (ASCII/SVG/TikZ) | ✅ | `visualization/feynman.py` | `feynman.rs` | ✗    |
| QSVM / QuantumKernel / QuantumPCA       | ✅ (primitives) | `ml.py` | ✗       | ✗                |
| PyTorch quantum layer (native C adjoint + batched adjoint + Möttönen amplitude encoding) | ✅ (primitives) | `torch_layer.py` | ✗ | ✗ |
| WASM Grover + N-qubit VQE package       | -- | -- | --                | `@tsotchkecorp/moonlab-algorithms` ¹⁷ |
| Canvas2D / WebGL quantum visualizations | -- | -- | --                | `@tsotchkecorp/moonlab-viz`         |

## Crypto + RNG

| Capability                              | C   | Python      | Rust              | JS                |
|-----------------------------------------|-----|-------------|-------------------|-------------------|
| ML-KEM-512 / 768 / 1024 (FIPS 203)      | ✅  | `crypto.mlkem` | ✗             | ✗                |
| Conditioned hybrid RNG + assurance status | ✅  | `crypto.mlkem` | ✗           | ✗                |
| QRNG live status (`moonlab_qrng_get_status`, ABI 0.5.0) | ✅ | `crypto.mlkem.qrng_status()` | ✗ | ✗   |
| SHA3 / AES / DRBG primitives            | ✅  | ✗          | ✗                | ✗                |

## GPU + acceleration

| Capability                              | C   | Python      | Rust              | JS                |
|-----------------------------------------|-----|-------------|-------------------|-------------------|
| Apple Metal backend                     | ✅  | ✗          | ✗                | ✗                |
| Apple AMX (via Accelerate)              | ✅  | ✗          | ✗                | ✗                |
| WebGPU (browser + Deno)                 | ✅  | ✗          | ✗                | `webgpu.ts`       |
| CUDA / OpenCL / Vulkan / cuQuantum      | ◐ ¹³| ✗          | ✗                | ✗                |
| Eshkol fp64-on-Metal interop            | ✅  | ✗          | ✗                | ✗                |

## Footnotes

¹ All four bindings expose the v0.10.0 stable-ABI DMRG energy entries
(`moonlab_dmrg_tfim_energy`, `moonlab_dmrg_heisenberg_energy`). JS
additionally exposes `dmrgTFIMGroundState` from `tensor-network.ts`, which
returns the converged MPS handle plus a result struct via the internal
`_dmrg_tfim_ground_state` entry. Two-site DMRG with a caller-supplied MPO
remains C-only, requiring direct FFI invocation of `dmrg_ground_state`.

² All four bindings expose the variational-D Clifford search (`varDRun` in
`ca-mps.ts`, `ca_mps.var_d_run_v2` in Python, and `moonlab::ca_mps::var_d_run`
in Rust). The TypeScript layer marshals the `ca_mps_var_d_alt_config_t` and
`ca_mps_var_d_alt_result_t` structs into the WASM heap manually (with offsets
pinned in the source).

³ `moonlab_ca_mps_sample_z` reaches all four bindings (C, Python, Rust, and JS)
on the v1.0 line. JS calls `CaMps.sampleZ(numSamples, randomValues)` against
the rebuilt WASM blob, and the integration test in
`src/__tests__/ca-mps.integration.test.ts` checks Bell and GHZ_4 support.

⁴ JS binds the MPS state through `tensor-network.ts`, whereas the adaptive-bond
TDVP driver resides in the separate `tdvp.ts` module.

⁵ The Bianco-Resta Chern marker (`chern_kpm_*` API) is exposed in both C++ and
its Python and Rust bindings. The current ceiling on the sparse-stencil backend
is L = O(300) (~90 000 sites); the C-side
`tests/performance/bench_chern_mosaic_hq.c` harness drives this directly and
produces the canonical PRL-reproduction artifacts. Because no Python or Rust
driver currently re-implements the full PPM-emitting and manifest pipeline,
Rust is marked with this footnote. JS is `✗` because the `chern_kpm_*` symbols
are omitted from the WASM exports list.

⁶ The libirrep bridge requires `-DQSIM_ENABLE_LIBIRREP=ON` at build time.
Without it, the bridge entries return `MOONLAB_LIBIRREP_NOT_BUILT = -201`,
allowing callers to link and invoke the symbols unconditionally.

⁷ MPI state-vector partitioning requires `-DQSIM_ENABLE_MPI=ON` and an MPI
runtime (OpenMPI or MPICH). Python binds the full distributed surface through
`moonlab.distributed` (`DistributedContext`, `DistributedState`, gates,
collective measurement) since v1.2, launched under `mpirun` with an MPI-enabled
build; `is_mpi_available()` reports the build state and every entry raises
`MpiUnavailableError` otherwise. Rust and JS do not expose the MPI bridge
because neither runtime (multi-threaded tokio or V8 with the WASM sandbox)
co-hosts an MPI rank, and the WASM build has no MPI support.

⁸ The JS control-plane client is Node-only because browsers cannot open raw TCP
sockets, and the JS binding provides no server-hosting counterpart to its
client-side TLS, mTLS, and HMAC transport. Browser-side clients should use the
WebSocket gateway (see `deploy/docker/` or footnote ¹¹).

⁹ Rust binds the control-plane server's general lifecycle
(`ControlPlaneServer::run`, `shutdown`, `set_rate_limit`,
`set_request_timeout`, `set_max_concurrent`), client-side TLS and mTLS
submission (`submit_circuit_tls`, `submit_circuit_mtls`), and HMAC-SHA3
authentication (`hmac_sha3_256`, `submit_circuit_auth_tenant`). Server-side TLS
listener configuration (C's `moonlab_control_server_use_tls`) and the admission
hook (C's `moonlab_control_server_set_admission_hook`) are currently
Python-only (`ControlPlaneServer.use_tls()`, `.set_admission_hook()`), with
Rust server-side wrappers in progress.

¹⁰ `tools/exporter/moonlab_control_exporter.py` is a Python HTTP-bridge
sidecar, packaged as the Docker image `moonlab/control-exporter:0.10.0` (see
`deploy/docker/`).

¹¹ `tools/gateway/moonlab_websocket_gateway.py` (since v1.0) exposes the line
protocol over WebSocket so browsers can submit circuits, using the same Python
image in `deploy/docker/`.

¹² The compose stack in `deploy/docker/docker-compose.yml` builds and runs the
control plane, exporter, and Prometheus.

¹³ CUDA, OpenCL, Vulkan, and cuQuantum compile under their respective
`QSIM_ENABLE_*` opt-in flags, but none has a dedicated hosted-CI lane because
`.github/workflows/ci.yml`'s `unix-matrix` job builds only `linux-x64-lite`,
`linux-x64-mpi`, `linux-x64-asan`, `macos-arm64-lite`, and `macos-arm64-mpi`,
none of which sets a GPU `QSIM_ENABLE_*` flag. The native CUDA state-vector
backend (moonlab's native kernels) is validated out-of-band on a physical
Jetson Xavier via `scripts/run_mesh_release_smoke.sh` before every release;
`.github/workflows/ci-jetson.yml` is configured for the same purpose inside
GitHub Actions but is `workflow_dispatch`-only with no self-hosted runner
currently enrolled. OpenCL, Vulkan, and cuQuantum have compile coverage only
(through local or manual `QSIM_ENABLE_*` builds) and zero automated correctness
coverage in CI. Apple Metal builds and runs locally on macOS hosts and is not
part of hosted CI.

¹⁴ `qgt_z2_invariant_pfaffian` (since v0.10.0) computes the Z_2 invariant for
any 4-band, time-reversal-symmetric model where S_z is not conserved, including
non-zero Rashba coupling. However, the only Kane-Mele model constructor in the
header, `qgt_model_kane_mele`, rejects `lambda_r != 0` and returns NULL
(`qgt.h:587`), so full Rashba coupling is functional only for custom hand-built
`qgt_system_n_t` instances.

¹⁵ `decoder_bench.h` defines five dispatcher slots, of which
`MOONLAB_DECODER_GREEDY` and `MOONLAB_DECODER_MWPM_EXACT` are built-in, whereas
`MOONLAB_DECODER_SBNN`, `MOONLAB_DECODER_LIBIRREP_SS`, and
`MOONLAB_DECODER_PYMATCHING` require an external library and return
`MOONLAB_DECODER_NOT_BUILT` (-401) when it is not linked. No belief-propagation
(BP) decoder exists in the current tree. All four bindings expose the same
five-slot dispatcher uniformly, so the binding-parity mark (✅) holds
independent of which slots are built in a given configuration.

¹⁶ `moonlab_vqe_gradient`, `moonlab_vqe_set_allow_stochastic_gradient`, and
`moonlab_vqe_set_allow_approximate_gradient` are wired end-to-end in
`moonlab-sys` and exposed safely on `VqeSolver` (`gradient()`,
`set_allow_stochastic_gradient()`, `set_allow_approximate_gradient()`) in
`bindings/rust/moonlab/src/vqe.rs`.

¹⁷ `@tsotchkecorp/moonlab-algorithms` is a lean WASM package built on
`@tsotchkecorp/moonlab`. `Grover` executes oracle and diffusion iterations
natively inside WASM (`_grover_iteration` / `_grover_oracle` +
`_grover_diffusion`) with zero per-iteration statevector copies, and `VQE`
supports arbitrary N-qubit Pauli Hamiltonians and molecular presets (`H2`,
`LiH`, `H2O`) delegated directly to WASM `PauliHamiltonian` and `VqeSolver`.
It does not implement QAOA (use `QaoaSolver` from `@tsotchkecorp/moonlab`).

¹⁸ The v1.2 VQE ergonomics (`vqe_create_uccsd_ansatz`, `VQE_OPTIMIZER_QNG`,
`vqe_optimizer_set_hyperparams`, and string optimizer names) are bound in
Python (`VQE(ansatz='uccsd', optimizer='qng', learning_rate=..., ...)`) and JS
(`VqeSolver.create(h, { ansatz: 'uccsd', optimizer: 'qng', learningRate, beta1,
beta2, epsilon, qngRegularization, maxIterations, tolerance })`), whereas
Rust's `vqe.rs` currently constructs only the hardware-efficient ansatz with
the four legacy optimizers.

¹⁹ Every C noise channel takes the caller's uniform-[0, 1) draw as its trailing
argument. Python (`moonlab.noise`, seedable numpy Generator), Rust
(`moonlab::noise`, explicit `random_value` parameter), and JS (`noise.ts`,
optional trailing draw with a crypto-backed default) all pass it through
correctly. The composite `noise_model_t` + `noise_apply_model` device profile
and `noise_readout_error` are bound in Python (`DeviceNoiseModel`,
`ReadoutError`) and JS (`DeviceNoiseModel`, `readoutError`); Rust binds
`readout_error` without the composite `noise_model_t` surface.

²⁰ The v1.2 Pauli-frame batch sampler
(`pauli_frame_batch_sample_circuit` / `_sample_detectors`) and the union-find
decoder (`moonlab_uf_decoder_new` / `_decode_batch`) are bound in C and JS
(`pauli-frame.ts`, `uf-decoder.ts`; the WASM build compiles the scalar SIMD
fallback and single-threaded fan-out). The C-side benchmark drivers
(`benchmarks/dominance/fronts/f3_*.py`) call the native library directly over
ctypes, and no `moonlab.*` Python module or Rust wrapper exposes them yet.

²¹ Python's `moonlab.chemistry` (`Molecule`, `Hamiltonian`,
`h2_sto3g_pauli_coeffs`) and `moonlab.error_mitigation` (`ZNE`, `PEC`,
`MeasurementMitigation`) are Python-only conveniences over C entries. JS
exposes the underlying molecular Hamiltonians directly
(`PauliHamiltonian.h2 / .lih / .h2o`) without the geometry-driven `Molecule`
surface or the mitigation estimators.

## Current parity gaps

- **JS Node-only control-plane client:** Browsers must connect through the
  WebSocket gateway.
- **MPI bindings beyond Python:** MPI state-vector partitioning is exposed in C
  and Python (`moonlab.distributed`, launched under `mpirun`); Rust and JS do
  not co-host an MPI rank (see footnote ⁷).
- **Rust v1.2 additions:** UCCSD, QNG, optimizer hyperparameters (footnote ¹⁸),
  the composite `noise_model_t` profile (footnote ¹⁹), the Pauli-frame batch
  sampler, and the union-find decoder (footnote ²⁰) have no Rust wrappers yet.
- **Python Pauli-frame sampler and UF decoder:** Reachable from the dominance
  benchmark harness over raw ctypes, but not yet packaged as `moonlab.*`
  modules (footnote ²⁰).
- **Chemistry and error mitigation:** `moonlab.chemistry` and
  `moonlab.error_mitigation` are Python-only (footnote ²¹).
- **Crypto bindings in Rust and JS:** ML-KEM and the conditioned hybrid RNG are
  available through C and Python, and are not yet exposed by the Rust or
  JavaScript bindings. The control plane's HMAC-SHA3 authentication remains
  independent of these convenience APIs.
- **GPU backends in non-C bindings:** The Metal, CUDA, OpenCL, Vulkan,
  cuQuantum, and Eshkol kernels execute inside the C library; Python and Rust
  bindings invoke them implicitly whenever a simulator function selects the
  active backend, because backend selection is a C-side runtime decision.
- **Rust control-plane server TLS and admission hook:** Client-side TLS, mTLS,
  HMAC, and the general server lifecycle are wired in Rust, whereas server-side
  TLS listener configuration and the per-tenant admission hook are currently
  Python-only (see footnote ⁹), with Rust server-side wrappers in progress.
