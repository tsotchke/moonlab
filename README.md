# Moonlab Quantum Simulator

[![Version](https://img.shields.io/badge/version-1.4.0-blue)]() [![Bell Test](https://img.shields.io/badge/CHSH-violates%20classical-success)](https://en.wikipedia.org/wiki/CHSH_inequality) [![State Vector](https://img.shields.io/badge/State%20Vector-32%20qubits-blue)]() [![PQC](https://img.shields.io/badge/PQC-ML--KEM%20512%2F768%2F1024-brightgreen)]() [![Platform](https://img.shields.io/badge/Platform-macOS%20%7C%20Linux%20%7C%20Windows-lightgrey)]() [![Sanitizers](https://img.shields.io/badge/ASAN%20%2B%20UBSAN-clean-brightgreen)]()

> **Full-stack quantum simulation + quantum-safe cryptography: dense
> state vector (32 qubits), tensor networks, Clifford tableau,
> topological QC, chemistry / VQE with native autograd, error
> mitigation, a Bell-gated and SHAKE256-conditioned hybrid random-byte
> engine, and a FIPS 203 post-quantum KEM seeded by that engine.**

## Community And Commercial Use

This repository is the public **Moonlab Community Edition**. It remains a
useful MIT-licensed simulator/runtime for local use, research, education,
public integrations, and commercial embedding. Commercial Moonlab/QGTL products
should build around this public core with hosted execution, private provider
overlays, enterprise deployment, billing/audit hooks, support, and certified
packages.

See [COMMUNITY_EDITION.md](COMMUNITY_EDITION.md) for the public/private product
boundary.

## Current Release: v1.4.0 (2026-12-02)

Moonlab v1.4.0 freezes **Stable ABI 1.0.0** (`MOONLAB_ABI_VERSION_MAJOR=1`, `MOONLAB_ABI_VERSION_MINOR=0`, `MOONLAB_ABI_VERSION_PATCH=0` in `src/applications/moonlab_export.h`, matching `VERSION.txt`) with compile-time layout assertions and explicit Tier-1 versus Tier-2 public surface separation. The release introduces seven orthogonal C and GPU kernel families (K0 through K6), eleven domain and machine-learning suites (D1 through D11), double-double (`df64`) WebGPU WGSL gate kernels, control-plane QRNG wire v1.2, exact Sparse-Blossom minimum-weight perfect matching (MWPM) decoding, Rust borrowed state views, and Eshkol v1.4.0 quantum-consumer compatibility.

Cross-platform verification for v1.4.0 covers Linux x86-64 (GCC 15.2.0 `-Werror`, Clang-21 ASan+UBSan+LSan with `detect_leaks=1`, TSan, 14 libFuzzer targets, Emscripten WASM and WASM-MT), macOS ARM64 (Metal, TensorCore, WebGPU Metal Dawn `df64`, Node N-API, Rust workspace, and self-contained Darwin archive verification), NVIDIA RTX 3090 (`sm_86`) and Jetson AGX Xavier (`sm_72`) CUDA suites, and a two-host four-GPU NVIDIA A100-SXM4-40GB OpenMPI cluster running an exact 33-qubit (128 GiB) sharded statevector.

| v1.4.0 deliverable | Scope and verification |
|---|---|
| Frozen Stable ABI 1.0.0 | Layout assertions in `src/applications/moonlab_export.h`, Tier-1 production core vs Tier-2 frontier prototypes, and C/Python/Rust/JS/Eshkol parity |
| K0 through K6 and D1 through D11 | Non-dense router, sparse Pauli algebra, tensor-network frontier, open systems, qLDPC/MSC, OpenQASM 3/QIR/ZX/SABRE, TCAD/materials/chemistry/SciML, and native ML substrate |
| Exact Sparse-Blossom MWPM QEC | Native `src/qec/sparse_blossom.h` and `src/qec/dem_graph.h` with Stim circuit and detector-error-model interchange |
| WebGPU `df64` precision kernels | Double-double WGSL kernels verified on physical Metal Dawn (27 of 27 parity tests passing across three consecutive runs) |
| Multi-host GPU MPI sharding | Two-host, four-rank OpenMPI on four NVIDIA A100-SXM4-40GB GPUs (160 GiB VRAM), exact 33-qubit (128 GiB) sharded statevector in 88.82 s plus 12 of 12 GPU/MPI tests |
| Control-plane QRNG wire v1.2 | Authenticated `QRNG <nbytes>` verb (1 to 4096 bytes) with live Bell-epoch health headers, fail-closed `-405` behavior, and `--allow-verbs` filtering |
| Eshkol v1.4.0 compatibility | Nine quantum consumer probes (including QAOA and ZX Moonlab cross-checks) verified live against Moonlab v1.4.0 via `scripts/run_eshkol_v140_compat_gate.sh` |
| Release integrity and hardening | OpenMP small-dimension annealing guard, Python VQE/QAOA/clone leak fixes, QASM3 fuzzer parser hardening, 160 of 160 release contract tests, and zero-risk ICC production audit |

See [the v1.4.0 release notes](docs/release/v1.4.0-release-notes.md),
[stable ABI specification](docs/STABLE_ABI.md),
[current limitations](docs/CURRENT_LIMITATIONS.md),
[Windows guide](docs/WINDOWS.md), and
[full changelog](CHANGELOG.md#140---2026-12-02).

## v1.0 platform foundation

**Open-core extension surfaces.** Four runtime registries allow private overlays, sibling libraries (QGTL / libirrep / SbNN), and customer applications to register new behavior in a stock moonlab build without modifying its source:

| Surface | Capability |
|---|---|
| `moonlab_register_backend` | Registers new execution backends (live hardware, GPU cluster, alternative simulator), dispatched by name from `moonlab_job_set_backend`. |
| `moonlab_register_vendor_noise_profile` | Accepts device snapshots from live calibration scrapers; backends look profiles up by name at execution time. |
| `moonlab_register_decoder` | Registers custom QEC decoders in the same dispatcher as the five slots (`GREEDY`, `MWPM_EXACT`, `SBNN`, `LIBIRREP_SS`, `PYMATCHING`); only `GREEDY` and `MWPM_EXACT` are built-in, whereas the other three link an external library and return `MOONLAB_DECODER_NOT_BUILT` otherwise. |
| `moonlab_scheduler_set_completion_hook` | Installs a synchronous hook for billing meters, audit logs, and customer dashboards that fires after every successful run with `(num_qubits, total_shots, backend_name)`. |

The demo [`examples/extensions/open_core_overlay_demo.c`](examples/extensions/open_core_overlay_demo.c) exercises all four surfaces in one ctest-gated executable. Each registry is bound from Python, Rust, and JS (see `bindings/{python,rust,javascript}` for language-specific signatures). A public-CI hygiene check rejects any `PROPRIETARY:` or `TSOTCHKE-INTERNAL:` markers in the public moonlab tree.

**Multi-tenant productization (second wave).** The control plane speaks an `AUTH <tenant_id>:<hmac>` wire form, propagates the tenant identity through to the scheduler completion hook for billing attribution, and exposes a pre-dispatch admission hook that private overlays use for per-tenant quotas, paid-tier gating, and emergency lockouts. Five additional surfaces were added:

| Surface | Capability |
|---|---|
| `moonlab_control_submit_circuit_auth_tenant` | C / Python / Rust / JS client emits `AUTH <tenant>:<hmac>\n CIRCUIT <N>\n <body>`. |
| `moonlab_control_server_set_admission_hook` | Pre-dispatch refusal (`-405`/`-408`) on quotas, tier gates, and lockouts. Bound from Python and Rust. |
| `moonlab_scheduler_set_request_context` + getters | Propagates `tenant_id` and `request_id` into the scheduler thread-local so the completion hook can read both. |
| `moonlab_token_bucket_*` | Lock-free per-tenant rate-limit primitive for admission hooks, with native Python and Rust ports. |
| `docs/operations/{RUNBOOK,FLEET_DEPLOYMENT}.md` | [SRE runbook](docs/operations/RUNBOOK.md) and [fleet-rollout guide](docs/operations/FLEET_DEPLOYMENT.md); measured throughput 4674 req/sec Bell 2q HMAC at P99=1.92ms (single run, single host; see "Performance numbers" under Current limitations). |

The runnable Python overlay at [`examples/extensions/python_overlay_demo.py`](examples/extensions/python_overlay_demo.py) boots an HMAC-secured control plane with a per-tenant TokenBucket-backed admission hook, submits Bell circuits from three tenants, one banned tenant, and one over-quota tenant, and prints the resulting billing ledger.

## v0.7 highlights (2026-05-19)

**v0.7.0** introduces the distributed-scheduler MVP as the initial layer of moonlab's cloud-platform foundation. `moonlab_job_t` carries a circuit description, shot count, and worker fan-out; `moonlab_scheduler_run` splits the shots across N OpenMP workers in-process, with the same contract shaped to swap MPI, gRPC, or HTTP/2 as the transport in v0.7.1+. A 4-worker Bell circuit verified at 1024 shots produced 505 / 519 / 0 counts, confirming exact Bell correlation across workers. A schema-versioned JSON job specification (`moonlab/job/v0.7.0`) enables over-the-wire dispatch.

## v0.6 highlights (2026-05-19)

**v0.6.2** extends the CSS-code handle to 6 QEC families behind one opaque type, covering the surface code, toric code, 2D color codes (Steane and Hamming), IBM bivariate-bicycle qLDPC codes (the three Bravyi-Nature 627 "Gross" codes), and hypergraph-product CSS codes. Every instance is validated against its published [[n, k, d]] shape. The `SurfaceCode` JS, Python, and Rust bindings introduced in v0.5.12-14 become QEC-zoo dispatchers in v0.6.3, exposing eight code families through one binding.

**v0.6.1** extends the v0.6.0 bridge with two entry points. First, `moonlab_libirrep_heisenberg_sector_e0()` runs sector-resolved Heisenberg ground-state exact diagonalization (ED) on the orbit-representative basis (lattice -> space group -> rep table at fixed Sz -> full-reorth Lanczos with `irrep_heisenberg_apply_in_sector` as the matvec). At N = 24 kagome 4x2, the sector dimension is ~337k versus 16 777 216 in the full Hilbert space, making N > 14 ground-state ED tractable on a workstation without an `mpo_to_matrix` out-of-memory failure. Second, a CSS-code handle layer (`moonlab_libirrep_qec_t`) wraps libirrep's 18-module QEC zoo behind one opaque type.

**v0.6.0** opens the libirrep-integration arc. libirrep is a C library covering 18 QEC codes (toric, surface, color, bivariate bicycle, hypergraph and lifted product, honeycomb and CSS Floquet, 3D toric, X-cube fracton, HaPPY, single-shot, Bacon-Shor, Steane * Steane, BdG-skyrmion), representation-theory primitives (SO(3) / SU(2) / O(3) / SE(3)), and a verified spin-1/2 Heisenberg sector-ED stack. Previously Moonlab referenced it only via a static constant (`LIBIRREP_KAGOME12_E0 = -5.44487522` in the kagome tests, copied from libirrep's `PHYSICS_RESULTS.md`); this release establishes the first runtime link.

Build with `-DQSIM_ENABLE_LIBIRREP=ON`; detection tries `find_package(libirrep CONFIG)`, then `pkg-config libirrep`, then `-DQSIM_LIBIRREP_ROOT=<path>` or the `$LIBIRREP_ROOT` environment variable pointing at a source tree with `build/lib/liblibirrep.{a,dylib,so}`. When detected, `tests/unit/test_kagome_ed` re-derives the libirrep reference at runtime (live `irrep_lanczos_eigvals_reorth` on the `irrep_heisenberg_t` built from `irrep_lattice_build(KAGOME, 2, 2)`) and confirms agreement to machine precision (3.553e-15 disagreement with moonlab's MPO + zheev path). The option defaults to OFF; when disabled, the bridge compiles to stubs returning `MOONLAB_LIBIRREP_NOT_BUILT` and the test prints `(skipped)`.

Subsequent phases route `moonlab_surface_code_clifford_*` through `irrep_surface_*` and `irrep_css_code_t` in v0.6.1 to expose the remaining 17 codes behind the v0.5.12-14 JS / Python / Rust binding surface, add wrappers for the toric, color, BB, X-cube, Floquet, and HaPPY families in v0.6.2, and expose Clebsch-Gordan and reduction tables to the QGT and DMRG paths in v0.6.3+.

## v0.5 highlights (2026-05-19)

The v0.5 cycle establishes cross-language parity across all three language bindings, such that every algorithm class in Python has a working Rust analog and a working JavaScript / WebAssembly wrapper with end-to-end integration tests gated by CI.

- **WASM build resurrection (v0.5.0):** A silent `_Static_assert` break introduced in v0.2.4 had been failing the Emscripten build for ~12 days. `MOONLAB_MAX_QUBITS` is now adaptive (30 on wasm32, 32 on native 64-bit hosts), and the ABI-export module is split into a QRNG-free lean half that the WASM build includes, exposing `moonlab_qwz_chern`, `moonlab_abi_version`, and DMRG / CA-MPS / Z2-LGT shims to JS.
- **JS binding parity (v0.5.4 - v0.5.6):** Bell tests, Grover, VQE, QAOA, and topology are callable from `@tsotchkecorp/moonlab`. Hardware entropy backed by `crypto.getRandomValues()` via a WASM-only `hardware_entropy_wasm.c` shim unblocks every shot-noise-sampling C entry point. Eight topological-invariant helpers in `topology.ts` cover QWZ Chern (3 integrators), SSH winding, Kitaev BdG Z_2, Kane-Mele / BHZ Z_2, and Hofstadter sub-band Chern.
- **JS integration test gate (v0.5.1 + v0.5.3):** 141 vitest integration tests cover every TypeScript wrapper that previously had zero coverage; CI runs them after every WASM rebuild to prevent silent symbol-export regressions such as the v0.5.0 break.
- **Rust examples coverage (v0.5.7 + v0.5.8):** Coverage expanded from 3/14 to 14/14 modules with runnable `cargo run --example` demos producing textbook output, including CHSH = 2.82 on the Bell pair, H2 exact ground energy at -1.142 Ha, Mermin-Klyshko matching the GHZ ideal `2^((n-1)/2)` for n in 2..5, and triangle MaxCut at p=3 converging to a 100% approximation ratio.
- **Kane-Mele Rashba silent-correctness fix (v0.5.9):** The C-side `qgt_model_kane_mele` had been silently dropping the `lambda_r` parameter and returning the S_z-conserving Z_2 invariant when the caller passed non-zero Rashba. It now rejects `lambda_r != 0.0` instead of emitting incorrect physics; the full Pfaffian-based Rashba Z_2 remains on the v0.3.1 milestone list.
- **Rust build hygiene (v0.5.2):** 326 `unused-unsafe` warnings were eliminated by setting the crate-level `unsafe_code` lint to `allow`, matching `moonlab-sys` because the FFI surface is unsafe by construction.

Full version-by-version notes appear in [CHANGELOG.md](CHANGELOG.md#050---2026-05-19).

## v0.3.0 highlights (2026-05-08)

- **Matrix-product density operator (MPDO) noise simulator:** Polynomial-cost simulation of noisy circuits with named single-qubit channels (depolarizing, amplitude damping, phase damping, bit/phase/bit-phase flip), reaching ~100 qubits at single-qubit error rates of 1e-3 in quasi-1D layouts. See `src/quantum/noise_mpdo.{c,h}`.
- **n-band quantum geometric tensor (QGT) module:** Opaque-handle multi-band Bloch-Hamiltonian primitives and three Berry-grid Chern integrators (eigenvector FHS, parallel-transport, and gauge-free projector-trace), plus Z_2 invariants for 4-band time-reversal-symmetric and 1D BdG systems, cross-checked against the real-space Bianco-Resta `chern_marker` on QWZ.
- **New topological-band-structure model primitives:** Kane-Mele (4-band honeycomb QSH), BHZ (4-band square-lattice TI), Kitaev p-wave chain (1D BdG topological superconductor), and Harper-Hofstadter (q-band magnetic-flux lattice). Every model reproduces its analytical phase boundary exactly, and Hofstadter sub-band Chern numbers match the canonical TKNN values.
- **Critical Haldane fix:** The 2-band Haldane Hamiltonian had a next-nearest-neighbor antisymmetric sum that vanished at the Dirac points in its primitive-coordinate convention; restoring the canonical form reproduces the textbook `|M| < 3*sqrt(3)*|t2*sin(phi)|` boundary.

See [CHANGELOG.md](CHANGELOG.md#030---2026-05-08) for the full breakdown.

Moonlab v0.2.0 introduced an end-to-end quantum-simulation-to-PQC pipeline in which `moonlab_qrng_bytes` generates the seeds consumed by ML-KEM-512 / 768 / 1024 convenience wrappers through the stable ABI. The release path improves on the original v0.2 implementation by continuously health-testing hardware/OS entropy, rejecting failed simulated Bell epochs before delivery, and domain-separating and conditioning every request with SHAKE256. Alongside the cryptography work, v0.2 completes the Phase 1/2 items from the release plan (error mitigation via ZNE and PEC, POVM measurement, weak measurement, Mermin and Mermin-Klyshko Bell inequalities, quantum mutual information, composite and correlated noise channels, and DI-QRNG primitives), extends the native reverse-mode autograd with controlled rotations, and integrates it directly into the VQE driver. See [CHANGELOG.md](CHANGELOG.md) for the per-subsystem state.

> **v0.2.x note:** `hermitian_eigen_decomposition` in `src/utils/matrix_math.c` handles both real-symmetric and complex-Hermitian inputs (residual `||H v - λv|| < 1e-14` on the 2×2 smoke; consumed by the dense-ED path in `vqe_exact_ground_state_energy`). The earlier real-Givens limitation was fixed in v0.2.0; this note is retained for downstream code that may have copied the old workaround.

## Highlights

| Capability | Description |
|------------|-------------|
| **State Vector Engine** | Up to 32 qubits with AMX-aligned buffers and runtime-dispatched SIMD (AVX-512 / AVX2 / NEON / SVE and Apple Accelerate). |
| **Tensor Networks** | MPS, DMRG (2-site with subspace expansion), TDVP, MPO-2D, lattice-2D. Real-space topology via MPO Chebyshev-KPM: local Chern marker on generic 2D models matches dense reference to machine precision. |
| **Clifford-Assisted MPS** | Hybrid `\|psi> = D \|phi>` representation that stores the Clifford part as an O(n) tableau and only the non-Clifford residual as an MPS, yielding a 64× bond-dimension advantage and 13884× speedup over plain MPS on stabilizer circuits at n=12 (measured once, single host; not a portable guarantee). Variational-D ground-state search (`ca_mps_var_d.{c,h}`) alternates a greedy local-Clifford D-update with imaginary-time evolution on `\|phi>`; TFIM, XXZ, and kagome AFM oracles are provided in `examples/tensor_network/`. The CA-PEPS 2D scaffold (`ca_peps.{c,h}`) establishes the public API for v0.3. |
| **Gauge-Aware Warmstart** | Aaronson-Gottesman symplectic-Gauss-Jordan Clifford builder (`ca_mps_var_d_stab_warmstart.{c,h}`) takes any list of commuting Pauli generators on n qubits (LGT Gauss-law operators, surface/toric-code stabilizers, repetition-code stabilizers) and emits an O(n^2)-gate Clifford that places `\|0^n>` in the simultaneous +1 eigenspace. The first HEP application covers 1+1D Z2 lattice gauge theory (`src/applications/hep/lattice_z2_1d.{c,h}` and `examples/hep/z2_gauge_var_d.c`). |
| **Clifford Backend** | Aaronson–Gottesman tableau simulator with O(n) gates and O(n²) measurement; 3200-qubit GHZ plus all-qubits measurement runs in ~100 ms (measured once, single host). |
| **Chemistry / VQE** | Jordan-Wigner, UCCSD and hardware-efficient ansatz, H₂/LiH/H₂O Pauli Hamiltonians. Native reverse-mode autograd (CRX/CRY/CRZ and all standard rotations); `vqe_compute_gradient` uses the adjoint method for noise-free HEA paths (approximately 5× faster than parameter-shift on 12 parameters, with linear scaling to 100+ parameters; single-host measurement). |
| **Quantum Algorithms** | Grover, VQE, QAOA, QPE, CHSH, Mermin, and Mermin-Klyshko Bell tests, and Shor-ECDLP resource estimator (Gidney/Drake/Boneh 2026). |
| **Error Mitigation** | Zero-noise extrapolation (linear / Richardson / exponential) and probabilistic error cancellation (PEC) primitives. |
| **Measurement** | Projective, POVM (with Kraus-completeness verification), weak-Z measurement with tunable strength, partial, and non-collapsing expectations. |
| **Entanglement Metrics** | Von Neumann entropy, Rényi-α, concurrence, negativity, mutual information I(A:B), and Schmidt decomposition. |
| **Post-Quantum Cryptography** | FIPS 202 SHA-3 and SHAKE (all KATs pass), FIPS 203 ML-KEM 512 / 768 / 1024 with Fujisaki-Okamoto and implicit rejection, plus QRNG-sourced keygen and encapsulate wrappers. |
| **Quantum RNG** | Thread-safe conditioned hybrid RNG with continuously health-tested hardware/OS entropy, fail-closed simulated Bell epochs, SHAKE256 conditioning, live assurance status, plus Pironio-bound and Toeplitz research primitives. |
| **Noise Models** | Depolarizing, amplitude damping, phase damping, bit/phase-flip, thermal relaxation, composite, convex-mixture, and correlated two-qubit Pauli. |
| **GPU Acceleration** | Native CUDA state-vector backend (x86-64 NVIDIA and Jetson), Metal compute kernels on macOS (Hadamard / CNOT / probability reduction), and WebGPU backend scaffolding. |
| **Distributed State Vector** | Bounded MPI and CUDA sharding beyond 32 qubits: remote one/two-qubit gates, CNOT, and distributed X/Y expectations exchange fixed-size chunks, release-gated by an N=33 four-rank, two-host fleet proof. |
| **Multi-Language** | C core plus Python (ctypes), Rust, and JavaScript bindings; Python exposes quantum and cryptography primitives with 297 pytest test functions. |

## Table of Contents

- [Quick Start](#quick-start)
- [State Vector Simulation](#state-vector-simulation)
- [Tensor Network Methods](#tensor-network-methods)
- [Quantum Algorithms](#quantum-algorithms)
- [Topological Quantum Computing](#topological-quantum-computing)
- [Skyrmion Braiding](#skyrmion-braiding)
- [Quantum Chemistry](#quantum-chemistry)
- [Many-Body Localization](#many-body-localization)
- [Post-Quantum Cryptography](#post-quantum-cryptography)
- [Error Mitigation](#error-mitigation)
- [Additional Included Surfaces](#additional-included-surfaces)
- [Language Bindings](#language-bindings)
- [Performance](#performance)
- [Building](#building)
- [Documentation](#documentation)
- [Citation](#citation)

## Quick Start

MoonLab is published to the standard registries. The supported package-manager installations are:

```bash
# Homebrew tap (repository: https://github.com/tsotchke/homebrew-moonlab)
brew tap tsotchke/moonlab
brew trust tsotchke/moonlab
brew install tsotchke/moonlab/moonlab

# Self-contained Python wheel
pip install moonlab

# JavaScript/WebAssembly core
npm install @tsotchkecorp/moonlab

# Rust TUI (needs the Homebrew SDK installed above, or the native SDK archive, first)
cargo install moonlab-tui
```

Homebrew 6 requires trusting third-party taps before it loads their formulae, so `brew trust tsotchke/moonlab` must run once before the first installation; on Homebrew versions that predate the `trust` command, skip that step. Tap and trust are one-time commands. Formula updates are performed by the release workflow only after building and testing the formula from source.

```bash
# Build (CMake, the canonical path on 0.1.2+)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# Run the full test suite (~20s, long_evolution adds ~7min and is opt-in)
ctest --test-dir build -E long_evolution --output-on-failure

# Try an example
./build/bell_test_demo
```

Windows uses ClangCL because the simulator relies on C99 complex arithmetic.
The repository driver builds, tests, packages, and consumer-verifies either
native architecture:

```powershell
.\scripts\build_windows_artifact.ps1 `
  -Arch x64 `
  -BuildDir build-windows-x64 `
  -Output .\dist\moonlab-local-windows-x64.zip
```

See [docs/WINDOWS.md](docs/WINDOWS.md) for ARM64 and release-package usage.

Warnings-as-errors CI build (clean on macOS arm64):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DQSIM_WERROR=ON
cmake --build build -j
```

Sanitized build (AddressSanitizer + UndefinedBehaviorSanitizer):

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DQSIM_ENABLE_SANITIZERS=ON
cmake --build build-asan -j
ASAN_OPTIONS="detect_leaks=0:halt_on_error=1" \
UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1" \
  ctest --test-dir build-asan -E "long_evolution|python_bindings|rust_bindings|webgpu_unified" \
        --output-on-failure --timeout 300
```

Distributed (MPI) build:

```bash
brew install open-mpi          # macOS; apt-get install -y libopenmpi-dev on Ubuntu
cmake -S . -B build-mpi -DQSIM_ENABLE_MPI=ON
cmake --build build-mpi -j
ctest --test-dir build-mpi -E long_evolution     # mpirun -np 4 distributed_gates
```

The legacy Makefile path (`make all` / `make test`) remains available for a subset of targets, whereas the CMake build is the source of truth for CI, warnings discipline, sanitizer builds, installation, and all language bindings.

### Minimal Bell-State Example

```c
#include "quantum/state.h"
#include "quantum/gates.h"

int main(void) {
    // Create Bell state |Φ+⟩ = (|00⟩ + |11⟩)/√2
    quantum_state_t state;
    quantum_state_init(&state, 2);

    gate_hadamard(&state, 0);
    gate_cnot(&state, 0, 1);

    // Verify entanglement (subsystem A = qubit 0)
    int qubit_a = 0;
    double entropy = quantum_state_entanglement_entropy(&state, &qubit_a, 1);
    printf("Entanglement entropy: %.4f (max 1.0)\n", entropy);

    quantum_state_free(&state);
    return 0;
}
```

## State Vector Simulation

Full state vector representation for exact quantum simulation.

### Capabilities

- **32 Qubits**: 4.3 billion amplitude state space (68 GB on high-memory systems)
- **Universal Gates**: Pauli, Hadamard, Phase, Rotation, CNOT, Toffoli, QFT
- **Entanglement Metrics**: Von Neumann entropy, purity, fidelity, partial trace
- **Secure Measurements**: Cryptographic entropy from hardware RNG

### Memory Requirements

| Qubits | Amplitudes | Memory |
|--------|------------|--------|
| 20 | 1,048,576 | 16 MB |
| 24 | 16,777,216 | 256 MB |
| 28 | 268,435,456 | 4.3 GB |
| 32 | 4,294,967,296 | 68.7 GB |

## Tensor Network Methods

Polynomial-scaling simulation for systems beyond state vector limits.

### Matrix Product States (MPS)

```c
#include "algorithms/tensor_network/tn_state.h"
#include "algorithms/tensor_network/tn_gates.h"

// Create 100-qubit MPS with bond dimension 64
tn_state_config_t config = tn_state_config_create(64, 1e-10);
tn_mps_state_t* mps = tn_mps_create_zero(100, &config);

// Apply gates (automatic SVD truncation)
tn_apply_h(mps, 0);
tn_apply_cnot(mps, 0, 1);

// Measure expectation values
double magnetization = tn_expectation_z(mps, 50);
```

### DMRG Ground State

```c
#include "algorithms/tensor_network/dmrg.h"

// Heisenberg chain Hamiltonian as an MPO (100 sites, J=1, Delta=1)
mpo_t* hamiltonian = mpo_heisenberg_create(100, 1.0, 1.0, 0.0);

dmrg_config_t config = dmrg_config_default();
config.max_bond_dim = 128;
config.max_sweeps = 20;
config.energy_tol = 1e-10;

dmrg_result_t* result = dmrg_ground_state(mps, hamiltonian, &config);
printf("Ground state energy: %.10f\n", result->ground_energy);
dmrg_result_free(result);
```

### TDVP Time Evolution

```c
#include "algorithms/tensor_network/tdvp.h"

// Real-time dynamics: two-site TDVP by default (config.variant == TDVP_TWO_SITE)
tdvp_config_t tdvp_cfg = tdvp_config_default();
tdvp_cfg.dt = dt;

tdvp_engine_t* engine = tdvp_engine_create(mps, hamiltonian, &tdvp_cfg);
tdvp_evolve_to(engine, dt * num_steps, NULL);
tdvp_engine_free(engine);
```

### 2D Tensor Networks

```c
#include "algorithms/tensor_network/lattice_2d.h"
#include "algorithms/tensor_network/mpo_2d.h"

// Create 10x10 square lattice with open boundaries
lattice_2d_t* lattice = lattice_2d_create(10, 10, LATTICE_SQUARE, BC_OPEN);

// Apply 2D MPO Hamiltonian
hamiltonian_params_t params = hamiltonian_params_skyrmion_default();
params.J = J_coupling;
mpo_t* H = mpo_2d_create(lattice, &params);
```

### Clifford-Assisted MPS (CA-MPS)

Hybrid representation `|psi> = C |phi>` where `C` is a Clifford unitary
tracked by the Aaronson-Gottesman tableau and `|phi>` is an MPS.  Clifford
gates update only the tableau (O(n) bit ops); non-Clifford gates push
Pauli-string rotations into the MPS factor.  For stabilizer-state-like
circuits CA-MPS uses a bond dimension of 1 regardless of qubit count,
giving up to 64x bond-dim advantage + 13884x speedup over plain MPS at
n=12 (see `tests/performance/bench_ca_mps.c`).

```c
#include "algorithms/tensor_network/ca_mps.h"

// 12-qubit CA-MPS with max MPS bond dim 32
moonlab_ca_mps_t* s = moonlab_ca_mps_create(12, 32);

// Clifford gates: tableau-only, no MPS cost
for (uint32_t q = 0; q < 12; q++) moonlab_ca_mps_h(s, q);
moonlab_ca_mps_cnot(s, 0, 1);

// Non-Clifford: pushed into MPS factor via Pauli-string rotation MPO
moonlab_ca_mps_rz(s, 3, 0.7);

// Imaginary-time ground-state search (non-unitary primitive)
moonlab_ca_mps_imag_pauli_rotation(s, (uint8_t[]){3,3,0,0,0,0,0,0,0,0,0,0}, 0.01);
moonlab_ca_mps_normalize(s);

// Expectation value of an observable Pauli string
double _Complex e;
uint8_t p[12] = {3,0,0,0,0,0,0,0,0,0,0,0};  // Z_0
moonlab_ca_mps_expect_pauli(s, p, &e);
```

See `docs/research/ca_mps.md` for the full theory, gate-application rules,
and benchmark methodology.

### Variational-D (var-D) ground-state search

CA-MPS also supports ground-state search via `|psi_GS> ~ D|phi>`, where `D` is a Clifford basis transform chosen to absorb the stabilizer-rich entanglement of the target Hamiltonian and leave `|phi>` as a low-entanglement MPS. `moonlab_ca_mps_optimize_var_d_alternating` implements alternating optimization of greedy local-Clifford D-updates and imaginary-time `|phi>` evolution.

```c
#include "algorithms/tensor_network/ca_mps_var_d.h"

ca_mps_var_d_alt_config_t cfg = ca_mps_var_d_alt_config_default();
cfg.warmstart                 = CA_MPS_WARMSTART_DUAL_TFIM;  // H_all + CNOT chain
cfg.max_outer_iters           = 25;
cfg.imag_time_steps_per_outer = 4;
cfg.clifford_passes_per_outer = 8;
cfg.composite_2gate           = 1;  // 2-gate composite moves to escape local minima

ca_mps_var_d_alt_result_t res = {0};
moonlab_ca_mps_optimize_var_d_alternating(
    state, paulis, coeffs, num_terms, &cfg, &res);
// res.final_energy, res.final_phi_entropy, res.total_gates_added, ...
```

Warmstart options bias the greedy search toward productive Clifford basins:
- `IDENTITY`: D starts at I.
- `H_ALL`: product of H on every qubit.
- `DUAL_TFIM`: H_all followed by a CNOT chain (Kramers-Wannier dual basis).
- `FERRO_TFIM`: H followed by a CNOT chain (cat-state encoder).
- `STABILIZER_SUBGROUP`: gauge-aware warmstart (described below).

Validated workloads in `examples/tensor_network/` include 1D TFIM, 1D XXZ Heisenberg (`ca_mps_var_d_heisenberg.c`), kagome 12-site frustrated AFM (`ca_mps_var_d_kagome12.c`), and a comparison against plain DMRG (`ca_mps_var_d_vs_plain_dmrg.c`).

### Gauge-aware stabilizer-subgroup warmstart

For Hamiltonians whose physical sector is the +1 eigenspace of a
commuting set of Pauli generators (lattice gauge theory Gauss-law
operators, surface/toric/repetition-code stabilizers, any abelian
symmetry projector), the warmstart Clifford `D_S` can be built
exactly via Aaronson-Gottesman symplectic Gauss-Jordan.  `D_S|0^n>`
is then in the simultaneous +1 eigenspace of every generator and
the var-D loop only has to capture the residual non-stabilizer
dynamics on top.

```c
#include "algorithms/tensor_network/ca_mps_var_d_stab_warmstart.h"

// Generators g_0, ..., g_{k-1} as (k, n) row-major Pauli bytes
// (0=I, 1=X, 2=Y, 3=Z), pairwise commuting and independent.
moonlab_ca_mps_apply_stab_subgroup_warmstart(state, generators, k);
// state->D now stabilises the +1 eigenspace of every g_i.
```

The first HEP application models 1+1D Z2 lattice gauge theory: `src/applications/hep/lattice_z2_1d.{c,h}` builds the matter and gauge-link Pauli sum, `examples/hep/z2_gauge_var_d.c` runs the full var-D pipeline with the gauge-aware warmstart, and `docs/research/var_d_lattice_gauge_theory.md` gives the mathematical derivation.

### CA-PEPS (2D)

`src/algorithms/tensor_network/ca_peps.{c,h}` provides the 2D extension of CA-MPS via a row-major-MPS embedding over `Lx * Ly` qubits. Clifford gates (H, S, Sdag, X, Y, Z, CNOT, CZ) update the tableau in-place, whereas non-Clifford rotations and the T family push into the inner MPS factor as in CA-MPS. Validation in `tests/unit/test_ca_peps.c` (wired into ctest as `unit_ca_peps`) runs a mixed Clifford and rotation circuit on a 3x3 lattice through both `moonlab_ca_peps_*` and the equivalent CA-MPS linear index and checks that every Pauli-string expectation agrees to <1e-10.

## Quantum Algorithms

### Grover's Search

```c
#include "algorithms/grover.h"

grover_config_t config = {
    .num_qubits = num_qubits,
    .marked_state = marked_state,
    .use_optimal_iterations = 1
};
grover_result_t result = grover_search(&state, &config, entropy);
// O(√N) queries vs classical O(N)
```

### Variational Quantum Eigensolver (VQE)

```c
#include "algorithms/vqe.h"

vqe_ansatz_t* ansatz = vqe_create_hardware_efficient_ansatz(num_qubits, /*num_layers=*/2);
vqe_optimizer_t* optimizer = vqe_optimizer_create(VQE_OPTIMIZER_LBFGS);
vqe_solver_t* solver = vqe_solver_create(hamiltonian, ansatz, optimizer, entropy);

vqe_result_t result = vqe_solve(solver);
printf("Ground state energy: %.8f Ha\n", result.ground_state_energy);
```

Available optimizers include `VQE_OPTIMIZER_COBYLA`, `VQE_OPTIMIZER_LBFGS`, `VQE_OPTIMIZER_ADAM`, `VQE_OPTIMIZER_GRADIENT_DESCENT`, and `VQE_OPTIMIZER_QNG` (quantum natural gradient, which preconditions the parameter-shift gradient by the regularized Fubini-Study metric from `vqe_compute_qgt` and `vqe_natural_gradient_direction`).

### QAOA (Combinatorial Optimization)

```c
#include "algorithms/qaoa.h"

// MaxCut problem
ising_model_t* ising = ising_encode_maxcut(graph);
qaoa_solver_t* solver = qaoa_solver_create(ising, num_layers, entropy);
qaoa_result_t result = qaoa_solve(solver);
printf("Best energy: %.4f (bitstring 0x%llx)\n",
       result.best_energy, (unsigned long long)result.best_bitstring);
```

### Quantum Phase Estimation

```c
#include "algorithms/qpe.h"

qpe_result_t result = qpe_estimate_phase(unitary, eigenstate, precision_qubits, entropy);
double phase = result.estimated_phase;
```

### Bell Test Validation

```c
#include "algorithms/bell_tests.h"

/* CHSH on a Bell pair */
bell_test_result_t r = bell_test_chsh(&state, 0, 1, 10000, NULL, entropy);
printf("CHSH: %.4f (classical <= 2, quantum <= 2.828)\n", r.chsh_value);

/* Mermin polynomial on |GHZ_3>: classical <= 2, quantum max 4 */
bell_test_result_t m = bell_test_mermin_ghz(&ghz3, 0, 1, 2, 10000, entropy);
printf("Mermin |M|: %.4f\n", m.chsh_value);

/* Mermin-Klyshko M_N on |GHZ_N>, normalised so classical <= 1,
   quantum max 2^((N-1)/2). */
double mk = bell_test_mermin_klyshko(&ghz_n, N, 0, NULL);
```

## Topological Quantum Computing

Braiding implements a faithful unitary representation of the Artin braid group on the fusion-path basis. Every value below is asserted by `unit_topological`:

| Property | Measured |
|----------|----------|
| F/R symbol coherence (pentagon, both hexagons, F-unitarity) | ≤ 2.4e-15, all built-in models |
| Yang-Baxter σᵢσᵢ₊₁σᵢ = σᵢ₊₁σᵢσᵢ₊₁ | ≤ 9.0e-16, Fibonacci / Ising / SU(2)₃₋₅ |
| Far commutation σᵢσⱼ = σⱼσᵢ, \|i−j\| ≥ 2 | 0.0 exactly |
| Generator unitarity, σᵢσᵢ⁻¹ = I | ≤ 1.3e-15 |
| Ising single-qubit Clifford group by braiding | exact, order 24, error ≤ 4.0e-16 |
| Ising two-qubit Clifford group (dense 6-anyon encoding) | exact, order 11520, CNOT error 1.2e-15 |
| Fibonacci logical Z = σ₁⁵ | exact, 5.6e-16 |
| Fibonacci Solovay-Kitaev compilation | meets any ε ≥ 1e-11, measured on the returned word |

### Anyon Models

```c
#include "algorithms/topological/topological.h"

// Create Fibonacci anyon system
anyon_system_t* sys = anyon_system_fibonacci();

// F/R symbol tables, verified against pentagon + hexagon + unitarity.
// Returns the maximum coherence residual (~1e-15 for every built-in model).
double residual = anyon_verify_coherence(sys);

// Build a fusion tree over the external anyon charges. The state lives in the
// labelled fusion-path basis: tree->labels[p] holds the intermediate charge on
// every internal edge of path p.
fusion_tree_t* tree = fusion_tree_create(sys, charges, num_anyons, total_charge);

// Braid adjacent anyons (topological gate): exchanges the anyons at
// `position` and `position + 1`, applying the R-matrix phase of each path's
// own intermediate charge and the F-matrix basis change needed when the pair
// does not meet at a vertex of the tree.
braid_anyons(tree, /*position=*/i, /*clockwise=*/true);

// F-move on its own: change of fusion basis at a vertex, (a×b)×c ↔ a×(b×c).
apply_F_move(tree, /*vertex=*/1);

// Topological charge measurement, and braiding realised by measurement alone
// (Bonderson-Freedman-Nayak forced measurement): agrees with braid_anyons()
// to 0.0, no anyon transported.
double p = anyon_measure_pair_charge(tree, /*position=*/1, FIB_VACUUM);
anyon_forced_measurement_braid(tree, /*position=*/1, /*clockwise=*/true);
```

### Compiling gates into braid words

```c
// Ising: every single-qubit Clifford has an EXACT braid word (~1e-16).
double err;
braid_word_t *w = ising_compile_clifford(ising, target_2x2, &err);

// Ising, dense 6-anyon encoding: exact CNOT, and no leakage subspace exists.
braid_word_t *cnot = ising_compile_clifford2(ising, target_4x4, &err);

// Fibonacci: Solovay-Kitaev to a caller-chosen epsilon. The distance to the
// target is measured on the returned word, so the bound is a guarantee.
braid_word_t *h = fibonacci_compile_su2(fib, hadamard, 1e-10, &err);

// Fibonacci exact gates: R_z(m·π/5), m = 0..9, including the logical Z.
braid_word_t *z = fibonacci_exact_phase_gate(5);
```

### Supported Anyon Types

| Model | Anyons | Universal | Application |
|-------|--------|-----------|-------------|
| Fibonacci | τ, 1 | Yes | Universal TQC |
| Ising | σ, ψ, 1 | No (+ magic) | Majorana fermions |
| SU(2)_k | k+1 charges, 2j = 0..k | Varies | General TQC |

`anyon_system_su2k(2)` is the Ising model, whereas `anyon_system_su2k(3)` returns the four-charge SU(2)_3 theory rather than Fibonacci, which is its even-integer-spin subcategory and has its own constructor.

**Exact and approximate compilation.** Ising braiding generates a finite group (the Clifford group), so every Clifford gate is compiled exactly and T is reported unreachable rather than approximated. Fibonacci braiding generates a countable dense subgroup of PSU(2), so R_z(mπ/5) (including Z) is exact, whereas H, X, and T are provably unreachable by finite words because every Fibonacci braid word has the form `[[p, φ^{-1/2} r], [φ^{-1/2} s, t]]` with `p,r,s,t ∈ Q(ζ₅)` and each of the three targets contradicts that form (see [MATH.md](MATH.md#13-exact-realisability-of-fibonacci-braid-gates) for the proofs). Those three gates are compiled instead to any caller-requested ε.

### Surface Codes

```c
// Create distance-5 surface code
surface_code_t* code = surface_code_create(5);
surface_code_init_logical_zero(code);

// Measure stabilizers
surface_code_measure_X_stabilizers(code);
surface_code_measure_Z_stabilizers(code);

// Decode and correct errors (minimum-weight perfect matching)
qs_error_t status = surface_code_decode_correct(code);
```

A separate Clifford-tableau-backed variant (`surface_code_clifford_t`,
`surface_code_clifford_create(distance, rng_seed)`) simulates the same
protocol in O(n) per gate via the Aaronson-Gottesman tableau and scales
to distance 15+ where the dense `surface_code_t` above is capped near
distance 5 by state-vector memory.

### Toric Codes

```c
// Create toric code on a 6x6 torus
toric_code_t* toric = toric_code_create(6);
toric_code_init_ground_state(toric);

// Create an e-anyon pair via a Z-string between two vertices
toric_code_create_anyon_pair(toric, 'e', 0, 0, 3, 3);

// Braid the anyon pair around each other
toric_code_braid(toric, 0, 0, 3, 3);
```

### Topological Invariants

```c
// Compute topological entanglement entropy from an annulus split into
// three regions A, B, C (S_topo = S_A + S_B + S_C - S_AB - S_BC - S_AC + S_ABC)
double gamma = topological_entanglement_entropy(&state,
                                                  region_A, num_A,
                                                  region_B, num_B,
                                                  region_C, num_C);
// γ = log(D) where D is total quantum dimension
```

## Skyrmion Braiding

Magnetic skyrmion-based topological qubits using real-time dynamics.

### Theory

Skyrmions are topologically protected magnetic structures that can encode quantum information through their braiding. This implementation follows [Psaroudaki & Panagopoulos, Phys. Rev. Lett. 127, 067201 (2021)].

### Usage

```c
#include "algorithms/tensor_network/skyrmion_braiding.h"

// Initialize two skyrmions
skyrmion_t sk1 = { .x = 0.0, .y = 0.0, .charge = 1 };
skyrmion_t sk2 = { .x = 2.0, .y = 0.0, .charge = 1 };

// Define a circular path around the midpoint for one skyrmion to encircle the other
braid_path_t* path = braid_path_circular(/*center_x=*/1.0, /*center_y=*/0.0,
                                          /*radius=*/1.0, BRAID_COUNTERCLOCKWISE,
                                          /*num_segments=*/64, /*velocity=*/1.0);

// Encode a topological qubit in the skyrmion pair (bond_dim=32 MPS)
hamiltonian_params_t params = hamiltonian_params_skyrmion_default();
topo_qubit_t* qubit = topo_qubit_create(lattice, &params,
                                         sk1.x, sk1.y, sk2.x, sk2.y, 32);

// Perform braiding with TDVP time evolution
braid_config_t braid_cfg = braid_config_default();
braid_result_t* result = skyrmion_braid(qubit->mps, qubit->mpo, qubit->lat,
                                         path, &braid_cfg);

// Extract Berry phase (argument of the total accumulated phase)
printf("Berry phase: %.6f\n", carg(result->phase));
printf("Braid succeeded: %s\n", result->success ? "yes" : "no");
```

### Topological Gates

```c
// Apply topological gates via skyrmion braiding
topo_gate_apply(qubit, TOPO_GATE_BRAID, &braid_cfg);        // exp(i*pi/4*sigma)
topo_gate_apply(qubit, TOPO_GATE_DOUBLE_BRAID, &braid_cfg);  // i*sigma
```

## Quantum Chemistry

Molecular simulation with fermionic mappings.

### Jordan-Wigner Transformation

```c
#include "algorithms/chemistry/chemistry.h"

// Jordan-Wigner transform of the hopping term a†_p a_q
fermion_op_t ops[2] = {
    { .type = FERMION_CREATE,     .orbital = p },
    { .type = FERMION_ANNIHILATE, .orbital = q }
};
jw_operator_t hopping = jw_transform_product(ops, 2, num_orbitals);
// hopping.terms[i] is a Pauli string with a double _Complex coefficient
```

### UCCSD Ansatz

```c
// Build UCCSD configuration for molecular simulation
uccsd_config_t* config = uccsd_config_create(/*num_orbitals=*/2, /*num_electrons=*/2);

quantum_state_t state;
quantum_state_init(&state, config->num_orbitals);
hartree_fock_state(&state, config->num_electrons, config->num_orbitals);
uccsd_apply(&state, config);
```

### Molecular Hamiltonians

```c
// H2 molecule in minimal basis (STO-3G, Jordan-Wigner) as a ready-made
// Pauli Hamiltonian -- the direct path VQE consumes.
pauli_hamiltonian_t* H = vqe_create_h2_hamiltonian(bond_length);

vqe_ansatz_t* ansatz = vqe_create_hardware_efficient_ansatz(2, 2);
vqe_optimizer_t* optimizer = vqe_optimizer_create(VQE_OPTIMIZER_LBFGS);
vqe_solver_t* solver = vqe_solver_create(H, ansatz, optimizer, entropy);

vqe_result_t result = vqe_solve(solver);
printf("H2 energy: %.6f Ha\n", result.ground_state_energy);
```

The lower-level geometry path (`molecule_h2(bond_length)` -> `molecule_t*`
-> `molecular_hamiltonian_create` / `molecular_to_qubit_hamiltonian`) builds
the same Hamiltonian from Cartesian atom coordinates for callers who need
custom geometries rather than the pinned equilibrium bond length.

## Many-Body Localization

Disordered quantum systems and thermalization dynamics.

### Disordered Heisenberg Model

```c
#include "algorithms/mbl/mbl.h"

// Create XXZ Hamiltonian with strong disorder (MBL phase)
xxz_hamiltonian_t* H = xxz_hamiltonian_create(/*num_sites=*/16,
                                               /*J=*/1.0, /*delta=*/1.0,
                                               /*disorder_strength=*/5.0,
                                               /*periodic_bc=*/false,
                                               /*seed=*/42);

sparse_hamiltonian_t* sparse = xxz_build_sparse(H);
sparse_hamiltonian_diagonalize(sparse);
```

### Diagnostics

```c
// Level statistics (Poisson vs GOE)
level_statistics_t* stats = compute_level_statistics(sparse->eigenvalues,
                                                       sparse->dim,
                                                       /*filter_edges=*/0.1);
printf("<r> = %.4f\n", stats->mean_ratio);
// <r> ~ 0.39 (Poisson, MBL) vs <r> ~ 0.53 (GOE, thermal)

// Entanglement entropy dynamics for an 8-site subsystem
uint32_t subsystem[8] = {0, 1, 2, 3, 4, 5, 6, 7};
entropy_dynamics_t* dyn = simulate_entropy_dynamics(sparse, &initial_state,
                                                      subsystem, 8,
                                                      /*t_max=*/20.0,
                                                      /*num_steps=*/200);
```

## Post-Quantum Cryptography

Moonlab v0.2 provides a reference implementation of FIPS 202 (SHA-3, SHAKE) and FIPS 203 (ML-KEM, the NIST-standardized module-lattice-based KEM). Convenience wrappers obtain seeds from the health-tested, Bell-gated, SHAKE256-conditioned `moonlab_qrng_bytes` path, whereas regulated deployments can use the explicit-seed APIs with an approved DRBG at their validated module boundary. Available parameter sets are ML-KEM-512 (NIST Category 1), ML-KEM-768 (recommended default), and ML-KEM-1024 (Category 5).

```c
#include <applications/moonlab_export.h>

uint8_t ek[MOONLAB_MLKEM768_PUBLICKEYBYTES];
uint8_t dk[MOONLAB_MLKEM768_SECRETKEYBYTES];
uint8_t ct[MOONLAB_MLKEM768_CIPHERTEXTBYTES];
uint8_t K_alice[32], K_bob[32];

// Entropy is drawn from moonlab_qrng_bytes internally.
moonlab_mlkem768_keygen_qrng(ek, dk);
moonlab_mlkem768_encaps_qrng(ct, K_bob, ek);
moonlab_mlkem768_decaps(K_alice, ct, dk);
// K_alice == K_bob
```

Python:

```python
from moonlab.crypto import mlkem
ek, dk   = mlkem.keygen768_qrng()
ct, K_a  = mlkem.encaps768_qrng(ek)
K_b      = mlkem.decaps768(ct, dk)
assert K_a == K_b
```

All NIST FIPS 202 known-answer vectors pass byte-for-byte (SHA-3 224 / 256 / 384 / 512, SHAKE128, and SHAKE256 including split-squeeze). ML-KEM conformance is validated at two tiers: a self-regression KAT (12 SHA3-256 fingerprints of every artifact at fixed `(d, z, m)` seeds across all three parameter sets) and a NIST-seeded KAT that drives the in-tree AES-256 SP 800-90A CTR_DRBG from the published NIST `count=0` seed through KeyGen and Encaps. A FIPS 203 reviewer can hash the official PQCkemKAT `.rsp` artifacts with SHA3-256 and compare them to the pinned fingerprints to verify conformance.

**Security posture:** This reference implementation is constant-time on standard CPUs, is not FIPS-140-certified, and is not hardened for adversarial side-channel environments. It is suitable for education, integrating the QRNG source into a PQC workflow, and research on quantum-safe primitives; for FIPS-certified production cryptography, integrate with BoringSSL or OpenSSL EVP using the QRNG seed path.

See `examples/applications/pqc_qrng_demo.c` for a ~100-line end-to-end demonstration and `docs/security/pqc.md` for the threat model.

## Error Mitigation

The `src/mitigation/` subsystem implements zero-noise extrapolation (ZNE) and probabilistic error cancellation (PEC) for current-generation NISQ hardware:

```c
#include <mitigation/zne.h>

// Suppose fn(lambda, ctx) runs the circuit with noise scaled by lambda
// and returns the measured <O>.
double scales[] = { 1.0, 1.5, 2.0, 3.0 };
double sd = 0.0;
double E_mitigated = zne_mitigate(fn, ctx, scales, 4,
                                   ZNE_EXPONENTIAL, &sd);
```

Supported estimators are linear (OLS intercept fit), Richardson (exact Lagrange interpolation at `lambda = 0`, giving zero residual on polynomials of degree <= n-1), and exponential (fit `E = a + b exp(-c lambda)`, which recovers depolarized `<Z>` to 1e-13 in the integration test).

Probabilistic error cancellation primitives (`pec_one_norm_cost`, `pec_sample_index`, `pec_aggregate`) provide the Monte-Carlo machinery for caller-supplied quasi-probability decompositions of inverse noise channels.

## Additional Included Surfaces

Several additional modules are included in the repository:

- **`@tsotchkecorp/moonlab-algorithms`** (npm): a browser-friendly package built on `@tsotchkecorp/moonlab`'s WASM state vector. It provides a `Grover` class (WASM-backed amplitude amplification, up to 26 qubits) and an H2-only `VQE` class that runs a classical grid-search and refinement optimizer over a closed-form single-parameter H2 UCCSD ansatz without calling into the WASM state vector or implementing QAOA.
- **`@tsotchkecorp/moonlab-viz`** (npm): Canvas 2D and WebGL 3D quantum-state visualizations (`BlochSphere`, `AmplitudeBars`, `CircuitDiagram`) usable standalone, independent of the React and Vue framework bindings.
- **`moonlab.ml`** (Python): quantum feature maps (angle, amplitude, and IQP encoding), a `QuantumKernel` and `QSVM` classifier, and a `QuantumPCA` dimensionality reducer built on the state-vector primitives. Gradients do **not** flow back through these quantum operations because the state is evolved imperatively and results are detached; use `moonlab.torch_layer` for a trainable quantum layer.
- **`moonlab.torch_layer`** (Python): `QuantumLayer` and `QuantumConv1D` PyTorch modules trained via the exact parameter-shift rule (`ParameterShiftGradient`).
- **`moonlab.diff`** (Python): `DiffCircuit`, a native reverse-mode autograd circuit builder mirroring `src/algorithms/diff/differentiable.h`, providing adjoint gradients (`backward_pauli_sum`) without a PyTorch dependency.
- **`moonlab::feynman`** (Rust): `FeynmanDiagram` and `ParticleType` renderer emitting ASCII, SVG, and LaTeX/TikZ-Feynman diagrams for QFT processes (fermion, antifermion, photon, gluon, W, Z, Higgs, ghost, and graviton lines), independent of the quantum-simulation surface.
- **`examples/applications/qgt_qec_node.c`**: a physics example tying the quantum geometric tensor to topological error correction, demonstrating that on the Qi-Wu-Zhang Chern insulator the Fubini-Study metric divergence at the Dirac-node gap closing and the Chern-number jump share the same `epsilon^2 = 0` nilpotency as a surface-code stabilizer chain complex (`d1 . d2 = 0`).

## Language Bindings

### Python (with PyTorch Integration)

```python
import moonlab as ml
import torch
from moonlab.torch_layer import QuantumLayer

# Create quantum state
state = ml.QuantumState(4)
state.h(0).cnot(0, 1).cnot(1, 2).cnot(2, 3)

# PyTorch hybrid layer: parameterized quantum circuit as an nn.Module,
# trained via the exact parameter-shift rule (moonlab.torch_layer.ParameterShiftGradient)
model = torch.nn.Sequential(
    torch.nn.Linear(4, 8),
    QuantumLayer(num_qubits=8, depth=2),
    torch.nn.Linear(8, 2),
)

# Train with backpropagation
optimizer = torch.optim.Adam(model.parameters())
output = model(torch.randn(32, 4))
loss = output.sum()
loss.backward()  # quantum gradients computed automatically
```

`moonlab.torch_layer` also provides `QuantumConv1D`, a quantum kernel applied to sliding windows of a 1D input analogous to `nn.Conv1d`.

### VQE in Python

```python
from moonlab.algorithms import VQE

vqe = VQE(num_qubits=4, num_layers=2)
result = vqe.solve_h2(bond_distance=0.74)
print(f"Energy: {result['energy']:.8f} Ha")
# vqe.solve_lih(bond_distance=1.6) and vqe.solve_h2o() are also available
```

### Rust

```rust
use moonlab::QuantumState;

fn main() {
    let mut state = QuantumState::new(4).expect("allocate state");
    state.h(0).cnot(0, 1);

    let entropy = state.entanglement_entropy(&[0]).expect("entropy");
    println!("Entropy: {:.4}", entropy);
}
```

### JavaScript (React)

```jsx
import { useQuantumState, BlochSphere } from '@tsotchkecorp/moonlab-react';

function QuantumVisualizer() {
    const { amplitudes, applyGate, loading } = useQuantumState({ numQubits: 1 });

    if (loading) return <div>Loading...</div>;

    return (
        <div>
            <BlochSphere amplitudes={amplitudes} />
            <button onClick={() => applyGate('h', 0)}>
                Hadamard
            </button>
        </div>
    );
}
```

`useQuantumState` returns `{ state, loading, error, amplitudes, probabilities,
numQubits, initialize, reset, applyGate, measure, measureAll, refresh, dispose
}`; circuit state (add/undo/export gates) is a separate hook, `useCircuit`.

### Vue

```vue
<template>
    <div>
        <button @click="handleBellState">Create Bell State</button>
        <CircuitDiagram :circuit="circuit" />
    </div>
</template>

<script setup>
import { useQuantumState, useCircuit } from '@tsotchkecorp/moonlab-vue';

const { amplitudes, numQubits, applyGate } = useQuantumState({ numQubits: 2 });
const { circuit, addGate } = useCircuit({ numQubits: 2 });

const handleBellState = () => {
    applyGate('h', 0);
    applyGate('cnot', 0, 1);
    addGate('h', 0);
    addGate('cnot', 0, 1);
};
</script>
```

## Current limitations

The adversarial audit that produced this list resides in `docs/audits/adversarial-review-2026-04-19.md`.

- **Chern mosaic**: The full Bianco-Resta local marker `C(r) = -4 pi * Im Sum_orb <r, orb| P X Q Y P |r, orb>` runs end-to-end via the MPO pipeline on a QWZ 2D Chern insulator at L = 4 and reproduces the dense Schulz reference to machine precision (`|MPO - dense| = 0.0000` at a bulk site). Position operators use quantics-bit-weighted diagonal-sum MPOs, and the sparse-stencil renderer scales to L = 300 on a single core. Adaptive QTCI for non-monomial modulations remains future work, whereas the linear-in-coordinate case required by the Bianco-Resta formula is included.
- **CHSH / "Bell-verified" QRNG**: Prior to v0.2.0, `bell_test_chsh` silently overwrote the input state with `|Phi+>` before measuring, so every CHSH reading was 2.828 by fiat. In v0.2.0 and later, `moonlab_qrng_bytes` in `BELL_VERIFIED` mode runs its health check on a fresh `|Phi+>` temporary rather than on the QRNG's own evolving scratch state; the resulting CHSH value serves as a simulation-integrity check rather than a proof of quantum advantage in the emitted bytes.
- **MPI**: The `distributed_gates` ctest runs at `mpirun -np 4` and exercises H, CNOT, SWAP, Toffoli, and a full GHZ chain across the partition boundary (norm preservation and specific amplitude checks to 1e-10). Multi-node (>1 physical host) scaling, wall-clock comparisons against single-host baselines, and MPI backends other than OpenMPI remain untested in this baseline.
- **GPU backends other than Metal, CUDA, and Eshkol**: OpenCL and Vulkan compile cleanly and pass a local compile and discovery smoke (apt's `ocl-icd-loader` + PoCL for OpenCL; `vulkan-loader` + lavapipe for Vulkan), although hosted CI does not build with either backend enabled and no CI runner exercises them against a physical GPU, so the discovery smoke verifies backend selection and fallback only. The native CUDA state-vector path is validated out-of-band on Jetson and x86-64 NVIDIA fleet nodes at release time, whereas cuQuantum remains an optional, separately provisioned backend.
- **WebGPU / JS**: The CI `wasm-js-tests` job builds `moonlab.wasm` and the TS `@tsotchkecorp/moonlab` package, runs the full vitest unit and integration suites against the fresh module, and runs the WebGPU unified smoke. Because plain Node has no WebGPU runtime, the smoke verifies backend selection and fallback (`backend=none`) rather than physical GPU execution. The default C-only `ctest` run on a fresh clone without `-DQSIM_BUILD_JS_DIST=ON` produces no WebGPU coverage, avoiding a mandatory JS toolchain for C-only builds.
- **Platforms**: Hosted CI covers Linux x86-64 (plus Linux ARM64 in the Linux-compatibility matrix), macOS ARM64, Windows x64, and Windows ARM64. Because the Jetson CUDA workflow is manual-dispatch only with no self-hosted runner enrolled, Jetson CUDA coverage runs out-of-band via the release mesh smoke. Tagged releases additionally build Linux ARM64 and macOS Intel archives. Windows uses Visual Studio generators with ClangCL and runs a relocatable-package consumer smoke before upload.
- **Performance numbers**: Every headline multiplier was measured once on one host without standard deviation or cross-platform reproduction. Measure performance on target hardware using the benchmarks below rather than treating these figures as portable.

## Performance

Historically quoted numbers (GPU speedups, MPI scaling, and DMRG wall-clocks) pre-dated a reproducible harness exercising the full pipeline on a single host configuration and have been retired pending the benchmark work (Quantum Volume, CLOPS, XEB, and direct RB described in `docs/release/` and `MOONLAB_RELEASE_ROADMAP.md`).

Runnable micro-benchmarks are included:

```bash
./build/bench_state_operations          # dense SV gate throughput
./build/bench_tensor_networks           # MPS / DMRG micro-probes
./build/grover_parallel_benchmark       # Grover scaling across cores
./build/phase3_phase4_benchmark         # Metal kernel sanity
```

Use those to measure your own hardware. A comparative
regression harness against Qiskit-Aer / Qulacs / cuStateVec is
tracked for 0.2.

### Distributed (MPI)

State-vector sharding across MPI ranks is wired end-to-end in `src/distributed/`: `dist_gate_1q`, `dist_hadamard`, `dist_pauli_*`, and `dist_cnot` handle both local-partition and cross-partition gates with the required `MPI_Sendrecv` exchange. The `tests/integration/test_distributed_*` harnesses validate Bell and GHZ round-trips on `mpirun -np 2..4`. Cross-rank scaling above N = 32 qubits (exercising the `dist_*` buffer-size path fixed in v0.8.0) runs on development hosts but has not yet been published with a peer-host reproducible scaling table; this is tracked in the post-v1.0 scaling audit.

## Building

### Requirements

- **macOS**: 10.15+ on Intel; 11.0+ on Apple Silicon
- **Linux**: GCC 9+ with OpenMP
- **Windows**: Visual Studio 2022+ with CMake and the ClangCL toolset
- **Memory**: 8 GB minimum, 32 GB+ for large simulations

### Build Options

CMake is the canonical build system (`0.1.2+`). Useful options:

| Option | Default | Effect |
|---|---|---|
| `-DCMAKE_BUILD_TYPE=Release\|Debug\|RelWithDebInfo` | `Release` | Standard CMake build type |
| `-DQSIM_ENABLE_METAL=ON` | `ON` on macOS | Metal GPU backend |
| `-DQSIM_ENABLE_MPI=ON` | `OFF` | MPI distributed computing (OpenMPI) |
| `-DQSIM_ENABLE_OPENMP=ON` | `ON` | OpenMP multi-core |
| `-DQSIM_WERROR=ON` | `ON` | `-Werror` build with `-Wpedantic` / `-Wdeprecated-declarations` demoted (libomp + CLAPACK externalities) |
| `-DQSIM_ENABLE_SANITIZERS=ON` | `OFF` | AddressSanitizer + UndefinedBehaviorSanitizer |
| `-DQSIM_ENABLE_AVX512=ON` / `AVX2` / `NEON` / `SVE` | `ON` if available | SIMD path toggles |
| `-DQSIM_BUILD_TESTS=ON` | `ON` | CTest targets |
| `-DQSIM_BUILD_EXAMPLES=ON` | `ON` | `examples/` programs |
| `-DQSIM_BUILD_BENCHMARKS=ON` | `ON` | `benchmarks/` targets |

Legacy `make all` / `make test` still work for a subset of the surface.

### Dependencies

**Required**:
- C compiler (GCC/Clang on Unix; ClangCL on Windows)
- Threads implementation supplied by the platform toolchain

**Optional**:
- OpenMP (multi-core)
- Accelerate framework (macOS AMX)
- Metal (GPU, macOS)
- MPI (distributed)

**macOS OpenMP runtime:** Installed `libquantumsim.dylib` artifacts reference `@rpath/libomp.dylib` and carry only loader-relative rpath entries, so the consuming process decides which OpenMP runtime satisfies the reference. This prevents the duplicate-runtime abort (`OMP: Error #15`) when the host application already bundles its own `libomp` (conda, PyTorch, or a different LLVM).

The macOS release tarballs are self-contained and bundle `lib/libomp.dylib` next to `lib/libquantumsim.dylib`, so `@loader_path` resolves the reference on a machine without Homebrew. The bundled copy keeps the install name `@rpath/libomp.dylib`, which makes it safe to bundle because `dyld` satisfies an `@rpath` reference from the install name of an already-loaded image before searching any rpath; a process that already holds an OpenMP runtime with that install name reuses it and never maps a second one, in either load order, whereas a uniquified (delocate-style) name would defeat that deduplication. The bundled runtime is LLVM's, redistributed under Apache-2.0 WITH LLVM-exception, and its license text is located at `share/licenses/libomp/LICENSE.TXT`.

Other installation paths do not include the bundled copy (because `cmake --install` must not shadow a package manager's `libomp`), so a consumer building against a source installation either places `libomp.dylib` next to `libquantumsim.dylib`, adds `libomp`'s directory to its link rpath (`-Wl,-rpath,$(brew --prefix libomp)/lib`), or configures Moonlab with `-DQSIM_EXTRA_RPATH=/path/to/libomp/lib` to pin a directory into the installed artifact. The Homebrew formula pins `libomp`'s opt path this way, whereas build-tree binaries reference Homebrew `libomp` absolutely.

The macOS release tarballs also bundle the OpenSSL 3 runtime used by the TLS control plane as `lib/libssl.3.dylib` and `lib/libcrypto.3.dylib`, with loader-relative `@rpath` load commands and the license at `share/licenses/openssl/LICENSE.txt`. Plain CMake installations and the Homebrew formula continue to use the package manager's OpenSSL. The generic Debian packages are built and verified on Debian 12; install them on Debian/Ubuntu systems that provide the OpenSSL 3 (`libssl3` or `libssl3t64`) runtime.

Python release wheels currently advertise Python 3.9 through 3.12 only;
Python 3.13 and 3.14 are intentionally excluded until dedicated release
smoke lanes certify them.

## Documentation

Start with the [documentation index](docs/README.md). Current guides include:

- [Getting started](docs/getting-started.md)
- [Windows builds and packages](docs/WINDOWS.md)
- [CI/CD pipelines](docs/CI_CD.md)
- [Tutorials](docs/tutorials/README.md)
- [Stable C ABI](docs/STABLE_ABI.md)
- [Configuration options](docs/reference/configuration-options.md)
- [Architecture](ARCHITECTURE.md) and [platform specification](PLATFORM.md)

## Project Structure

```text
moonlab/
├── src/
│   ├── quantum/              # State vector engine
│   ├── algorithms/
│   │   ├── grover.c          # Grover's search
│   │   ├── vqe.c             # Variational eigensolver
│   │   ├── qaoa.c            # Quantum optimization
│   │   ├── qpe.c             # Phase estimation
│   │   ├── tensor_network/   # MPS, DMRG, TDVP, skyrmions
│   │   ├── topological/      # Anyons, surface codes
│   │   ├── chemistry/        # Jordan-Wigner, UCCSD
│   │   └── mbl/              # Many-body localization
│   ├── optimization/         # SIMD, Metal GPU, parallel
│   └── distributed/          # MPI communication
├── bindings/
│   ├── python/               # Python + PyTorch
│   ├── rust/                 # Rust FFI + TUI
│   └── javascript/           # React, Vue, WASM
├── examples/
│   ├── quantum/               # Grover search, GPU benchmarks
│   ├── applications/          # VQE (H2), QAOA (MaxCut), portfolio, QRNG/PQC, qgt_qec_node
│   ├── tensor_network/        # CA-MPS, CA-PEPS, DMRG spin chains, var-D
│   ├── topological/           # QGT models (Kane-Mele, BHZ, Hofstadter, Kitaev)
│   ├── cuda/                  # Native CUDA state-vector demos (QSIM_ENABLE_CUDA)
│   ├── distributed/           # MPI-sharded state vector
│   ├── hep/                   # Z2 lattice-gauge-theory var-D
│   └── extensions/            # Open-core plug-in surfaces (C + Python)
├── tests/                    # Test suite
└── docs/                     # Documentation
```

## Citation

If you use Moonlab in your research, please cite:

```bibtex
@software{tsotchke_moonlab_2026,
    author       = {tsotchke},
    title        = {{Moonlab}: A Quantum Computing Simulation Framework},
    year         = {2026},
    version      = {v1.4.0},
    url          = {https://github.com/tsotchke/moonlab},
    license      = {MIT},
    keywords     = {quantum computing, simulation, tensor networks,
                    Clifford-Assisted MPS, variational-D, lattice gauge
                    theory, Z2 LGT, gauge-aware warmstart,
                    topological quantum computing, DMRG, VQE, QAOA,
                    Chern insulators, quantum geometric tensor}
}
```

## References

**Foundational Textbooks and Reviews**:
- Nielsen, M.A. & Chuang, I.L. (2010). *Quantum Computation and Quantum Information*. Cambridge University Press.
- Preskill, J. (2018). Quantum computing in the NISQ era and beyond. *Quantum*, 2, 79.

**Quantum Algorithms**:
- Shor, P.W. (1994). Algorithms for quantum computation: discrete logarithms and factoring. *Proc. 35th FOCS*, 124-134.
- Grover, L.K. (1996). A fast quantum mechanical algorithm for database search. *Proc. 28th STOC*, 212-219.
- Peruzzo, A. et al. (2014). A variational eigenvalue solver on a photonic quantum processor. *Nat. Commun.* 5, 4213.
- Farhi, E., Goldstone, J., & Gutmann, S. (2014). A quantum approximate optimization algorithm. *arXiv:1411.4028*.
- Kitaev, A.Y. (1995). Quantum measurements and the Abelian stabilizer problem. *arXiv:quant-ph/9511026*.

**Tensor Networks**:
- White, S.R. (1992). Density matrix formulation for quantum renormalization groups. *Phys. Rev. Lett.* 69, 2863.
- Schollwöck, U. (2011). The density-matrix renormalization group in the age of matrix product states. *Ann. Phys.* 326, 96-192.
- Orús, R. (2014). A practical introduction to tensor networks. *Ann. Phys.* 349, 117-158.
- Vidal, G. (2003). Efficient classical simulation of slightly entangled quantum computations. *Phys. Rev. Lett.* 91, 147902.
- Haegeman, J. et al. (2016). Unifying time evolution and optimization with matrix product states. *Phys. Rev. B* 94, 165116.

**Topological Quantum Computing**:
- Kitaev, A. (2003). Fault-tolerant quantum computation by anyons. *Ann. Phys.* 303, 2-30.
- Nayak, C., Simon, S.H., Stern, A., Freedman, M., & Das Sarma, S. (2008). Non-Abelian anyons and topological quantum computation. *Rev. Mod. Phys.* 80, 1083.
- Fowler, A.G., Mariantoni, M., Martinis, J.M., & Cleland, A.N. (2012). Surface codes: Towards practical large-scale quantum computation. *Phys. Rev. A* 86, 032324.

**Skyrmion Physics**:
- Psaroudaki, C. & Panagopoulos, C. (2021). Skyrmion qubits: A new class of quantum logic elements. *Phys. Rev. Lett.* 127, 067201.

**Quantum Chemistry**:
- Jordan, P. & Wigner, E. (1928). Über das Paulische Äquivalenzverbot. *Z. Physik* 47, 631-651.
- McArdle, S., Endo, S., Aspuru-Guzik, A., Benjamin, S.C., & Yuan, X. (2020). Quantum computational chemistry. *Rev. Mod. Phys.* 92, 015003.

**Many-Body Localization**:
- Nandkishore, R. & Huse, D.A. (2015). Many-body localization and thermalization in quantum statistical mechanics. *Annu. Rev. Condens. Matter Phys.* 6, 15-38.
- Abanin, D.A., Altman, E., Bloch, I., & Serbyn, M. (2019). Colloquium: Many-body localization, thermalization, and entanglement. *Rev. Mod. Phys.* 91, 021001.

**Bell Tests and Foundations**:
- Bell, J.S. (1964). On the Einstein Podolsky Rosen paradox. *Physics Physique Физика* 1, 195-200.
- Clauser, J.F., Horne, M.A., Shimony, A., & Holt, R.A. (1969). Proposed experiment to test local hidden-variable theories. *Phys. Rev. Lett.* 23, 880.

**High-Performance Quantum Simulation**:
- Häner, T. & Steiger, D.S. (2017). 0.5 petabyte simulation of a 45-qubit quantum circuit. *Proc. SC17*, Article 33.

## License

MIT License. See [LICENSE](LICENSE) for details.
