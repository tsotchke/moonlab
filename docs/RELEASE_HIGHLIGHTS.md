# Release Highlights, v0.2 through v1.4.0 (2026-12-02)

This status record preserves the per-release narrative blocks carried at the top of the repository README. Each block describes the state of its own release; the authoritative version-by-version ledger is `CHANGELOG.md` at the repository root, the v1.4.0 release notes are in [release/v1.4.0-release-notes.md](release/v1.4.0-release-notes.md), and the current product description is in `README.md`.

## Release v1.4.0 (2026-12-02)

Moonlab v1.4.0 freezes Stable ABI 1.0.0 (`src/applications/moonlab_export.h`, matching `VERSION.txt`) with compile-time layout assertions and separates Tier-1 production C core APIs from Tier-2 frontier prototypes (kernel families K0 through K6 and domain/ML suites D1 through D11). The release adds exact Sparse-Blossom MWPM QEC decoding (`src/qec/sparse_blossom.h`), WebGPU double-double (`df64`) WGSL gate kernels verified on physical Metal Dawn (`27 of 27` tests), control-plane QRNG wire v1.2 (`QRNG <nbytes>` with live health headers and `--allow-verbs`), Rust borrowed state views, and Eshkol v1.4.0 consumer compatibility (`9 of 9` quantum probes). Multi-host GPU sharding was verified across two hosts with four NVIDIA A100-SXM4-40GB GPUs (160 GiB VRAM) up to an exact 33-qubit (128 GiB) sharded statevector in 88.82 s, alongside 185 of 185 CUDA CTests on RTX 3090 (`sm_86`), 188 of 188 Clang-21 ASan+UBSan+LSan tests (with `detect_leaks=1`), 10 of 10 TSan tests, 14 of 14 libFuzzer targets, and 241 of 241 Emscripten WASM and WASM-MT tests. See [v1.4.0 release notes](release/v1.4.0-release-notes.md) and `CHANGELOG.md`.

## Release v1.2.1 (2026-08-22)

Version 1.2.1 adds attributable seeded control-plane shots and a complete logical closed-system transverse-field quantum annealer. The annealer accepts Ising or full-matrix QUBO objectives, evolves the real statevector under linear, quadratic, or cosine schedules, and returns deterministic samples plus exact optimum, degeneracy, final problem gap, residual energy, and success probability. Control protocol v1.1 carries and returns the effective non-zero uint64 SHOTS seed so work can be attributed and replayed bit-for-bit.

The stable C ABI is **0.8.0**. ABI 0.7.0 added exact pointwise band geometry, VQE metric, Berry curvature, and natural-gradient one-shots; ABI 0.8.0 adds the Ising and QUBO annealing one-shots. Python, Rust, and JavaScript/WASM expose the same annealing and seeded-SHOTS contracts. This release also includes native Stim circuit and detector-error-model interchange, the Python QEC/Sinter bridge, verified Clifford decompositions, public-surface stability tiers, and exact noise-marginal regression coverage.

| 1.2.1 deliverable | Contract |
|---|---|
| Attributable remote SHOTS | Wire v1.1 seed assignment, echo verification, structured logs, local replay, protocol fuzzing, and exact two-host replay |
| Quantum annealing | Closed-system Ising/QUBO evolution, three schedules, first-/second-order formulas, deterministic samples, diagnostics, ABI 0.8.0, and binding parity |
| Stim ecosystem interop | Fail-closed `.stim` and detector-error-model import/export, Python QEC/Sinter adapters, and reference-tableau verification |
| Quantum geometry | Exact pointwise metric/curvature, VQE Berry curvature and natural gradient, custom ansatz support, and ABI 0.7.0 bindings |
| Release integrity | Stability-tag and ABI-count ratchets, relocatable native SDK checks, sanitizer/oracle/mesh evidence, and strict v1.2.1 certificate inputs |

See [the v1.2.1 release notes](release/v1.2.1-release-notes.md), [quantum annealing guide](QUANTUM_ANNEALING.md), [Windows guide](WINDOWS.md), and the full changelog (`CHANGELOG.md`).

## v1.2.1 development summary

The v1.2.1 line adds attributable seeded control-plane shots and complete closed-system transverse-field quantum annealing (`src/algorithms/quantum_annealing.h`). The annealer accepts Ising or full-matrix QUBO objectives, evolves the real statevector under linear, quadratic, or cosine schedules with second-order product-formula evolution, and returns deterministic samples plus exact optimum, degeneracy, final problem gap, residual energy, and success probability. C ABI 0.8.0 (`src/applications/moonlab_export.h` at the v1.2.1 pin) and the Python, Rust, and JavaScript/WASM bindings expose the same contract. See [the quantum annealing guide](QUANTUM_ANNEALING.md) and the complete release delta in [v1.2.1 release notes](release/v1.2.1-release-notes.md).

## v1.0 platform foundation

**Open-core extension surfaces.** Four runtime registries allow private overlays, sibling libraries (QGTL / libirrep / SbNN), and customer applications to register new behavior in a stock moonlab build without modifying its source:

| Surface | Capability |
|---|---|
| `moonlab_register_backend` | Registers new execution backends (live hardware, GPU cluster, alternative simulator), dispatched by name from `moonlab_job_set_backend`. |
| `moonlab_register_vendor_noise_profile` | Accepts device snapshots from live calibration scrapers; backends look profiles up by name at execution time. |
| `moonlab_register_decoder` | Registers custom QEC decoders in the same dispatcher as the five slots (`MOONLAB_DECODER_GREEDY`, `MOONLAB_DECODER_MWPM_EXACT`, `MOONLAB_DECODER_SBNN`, `MOONLAB_DECODER_LIBIRREP_SS`, `MOONLAB_DECODER_PYMATCHING` in `src/applications/decoder_bench.h`); only the greedy and exact MWPM slots are built-in, whereas the other three link an external library and return `MOONLAB_DECODER_NOT_BUILT` otherwise. |
| `moonlab_scheduler_set_completion_hook` | Installs a synchronous hook for billing meters, audit logs, and customer dashboards that fires after every successful run with `(num_qubits, total_shots, backend_name)`. |

The demo `examples/extensions/open_core_overlay_demo.c` exercises all four surfaces in one ctest-gated executable. Each registry is bound from Python, Rust, and JS (see `bindings/python/README.md`, `bindings/rust/moonlab/README.md`, and `bindings/javascript/README.md` for language-specific signatures). The public-CI hygiene gate (see [CI/CD pipelines](CI_CD.md) and `docs/operations/RUNBOOK.md`) rejects any proprietary or internal markers in the public moonlab tree.

**Multi-tenant productization (second wave).** The control plane (`src/control/control_plane.h`, `src/distributed/scheduler.h`) speaks an `AUTH <tenant_id>:<hmac>` wire form, propagates the tenant identity through to the scheduler completion hook for billing attribution, and exposes a pre-dispatch admission hook that private overlays use for per-tenant quotas, paid-tier gating, and emergency lockouts. Five additional surfaces were added:

| Surface | Capability |
|---|---|
| `moonlab_control_submit_circuit_auth_tenant` | C / Python / Rust / JS client emits `AUTH <tenant>:<hmac>\n CIRCUIT <N>\n <body>`. |
| `moonlab_control_server_set_admission_hook` | Pre-dispatch refusal (-405/-408) on quotas, tier gates, and lockouts. Bound from Python and Rust. |
| `moonlab_scheduler_set_request_context` + getters | Propagates `tenant_id` and `request_id` into the scheduler thread-local so the completion hook can read both. |
| `src/utils/token_bucket.h` | Lock-free per-tenant rate-limit primitive (`moonlab_token_bucket_init` / `moonlab_token_bucket_take`) for admission hooks, with native Python and Rust ports. |
| `docs/operations/RUNBOOK.md` and `docs/operations/FLEET_DEPLOYMENT.md` | SRE runbook and fleet-rollout guide; measured throughput 4674 req/sec Bell 2q HMAC at P99=1.92ms (single run, single host; see "Performance numbers" under Current limitations). |

The runnable Python overlay at `examples/extensions/python_overlay_demo.py` boots an HMAC-secured control plane with a per-tenant TokenBucket-backed admission hook, submits Bell circuits from three tenants, one banned tenant, and one over-quota tenant, and prints the resulting billing ledger.

## v0.7 highlights (2026-05-19)

**v0.7.0** introduces the distributed-scheduler MVP (`src/distributed/scheduler.h`) as the initial layer of moonlab's cloud-platform foundation. A job handle (`moonlab_job_create`, `moonlab_job_to_json`) carries a circuit description, shot count, and worker fan-out; `moonlab_scheduler_run` splits the shots across N OpenMP workers in-process, with the same contract shaped to swap MPI, gRPC, or HTTP/2 as the transport in v0.7.1+. A 4-worker Bell circuit verified at 1024 shots produced 505 / 519 / 0 counts, confirming exact Bell correlation across workers. A schema-versioned JSON job specification (`moonlab/job/v0.7.0`, emitted by `moonlab_job_to_json` in `src/distributed/scheduler.h`) enables over-the-wire dispatch.

## v0.6 highlights (2026-05-19)

**v0.6.2** extends the CSS-code handle (`src/integration/libirrep_bridge.h`) to 6 QEC families behind one opaque type, covering the surface code, toric code, 2D color codes (Steane and Hamming), IBM bivariate-bicycle qLDPC codes (the three Bravyi-Nature 627 "Gross" codes), and hypergraph-product CSS codes. Every instance is validated against its published [[n, k, d]] shape. The `SurfaceCode` JS, Python, and Rust bindings introduced in v0.5.12-14 become QEC-zoo dispatchers in v0.6.3, exposing eight code families through one binding.

**v0.6.1** extends the v0.6.0 bridge with two entry points. First, `moonlab_libirrep_heisenberg_sector_e0` (`src/integration/libirrep_bridge.h`) runs sector-resolved Heisenberg ground-state exact diagonalization (ED) on the orbit-representative basis (lattice -> space group -> rep table at fixed Sz -> full-reorth Lanczos with libirrep's sector matvec). At N = 24 kagome 4x2, the sector dimension is ~337k versus 16 777 216 in the full Hilbert space, making N > 14 ground-state ED tractable on a workstation without an `mpo_to_matrix` out-of-memory failure. Second, a CSS-code handle layer (`moonlab_libirrep_surface_code_new` in `src/integration/libirrep_bridge.h`) wraps libirrep's 18-module QEC zoo behind one opaque type.

**v0.6.0** opens the libirrep-integration arc (`src/integration/libirrep_bridge.h`). libirrep is a C library covering 18 QEC codes (toric, surface, color, bivariate bicycle, hypergraph and lifted product, honeycomb and CSS Floquet, 3D toric, X-cube fracton, HaPPY, single-shot, Bacon-Shor, Steane * Steane, BdG-skyrmion), representation-theory primitives (SO(3) / SU(2) / O(3) / SE(3)), and a verified spin-1/2 Heisenberg sector-ED stack. Previously Moonlab referenced it only via a static constant (`LIBIRREP_KAGOME12_E0` in `tests/unit/test_kagome_ed.c`, copied from libirrep's physics results); this release establishes the first runtime link.

In `CMakeLists.txt`, build with `-DQSIM_ENABLE_LIBIRREP=ON`; detection tries `find_package(libirrep CONFIG)`, then `pkg-config libirrep`, then `-DQSIM_LIBIRREP_ROOT=<path>` or the `$LIBIRREP_ROOT` environment variable pointing at a source tree with `build/lib/liblibirrep` (.a, .dylib, or .so). When detected, `tests/unit/test_kagome_ed.c` re-derives the libirrep reference at runtime (live libirrep Lanczos eigenvalues on the Heisenberg lattice model) and confirms agreement to machine precision (3.553e-15 disagreement with moonlab's MPO + zheev path). The option defaults to OFF; when disabled, the bridge compiles to stubs returning `MOONLAB_LIBIRREP_NOT_BUILT` and the test reports skipped.

**Historical note (v0.6.x plan):** The earlier v0.6.1 roadmap envisioned routing a `moonlab_surface_code_clifford_*` prefix through libirrep, whereas no `moonlab_surface_code_clifford_*` symbol exists in `src/`. Instead, QEC code factories live under `moonlab_libirrep_surface_code_new` and `moonlab_libirrep_qec_distance` in `src/integration/libirrep_bridge.h`, alongside the native Clifford tableau in `src/backends/clifford/clifford.h`.

## v0.5 highlights (2026-05-19)

The v0.5 cycle establishes cross-language parity across all three language bindings, such that every algorithm class in Python has a working Rust analog and a working JavaScript / WebAssembly wrapper with end-to-end integration tests gated by CI.

- **WASM build resurrection (v0.5.0):** A silent C11 static-assert break (`CMakeLists.txt`, `src/applications/moonlab_export.h`) introduced in v0.2.4 had been failing the Emscripten build for ~12 days. `MOONLAB_MAX_QUBITS` is now adaptive (30 on wasm32, 32 on native 64-bit hosts), and the ABI-export module is split into a QRNG-free lean half that the WASM build includes, exposing `moonlab_qwz_chern`, `moonlab_abi_version`, and DMRG / CA-MPS / Z2-LGT shims to JS.
- **JS binding parity (v0.5.4 - v0.5.6):** Bell tests, Grover, VQE, QAOA, and topology are callable from `@tsotchkecorp/moonlab`. Hardware entropy backed by Web Crypto `getRandomValues` via a WASM-only `src/compat/hardware_entropy_wasm.c` shim unblocks every shot-noise-sampling C entry point. Eight topological-invariant helpers in `bindings/javascript/packages/core/src/topology.ts` cover QWZ Chern (3 integrators), SSH winding, Kitaev BdG Z_2, Kane-Mele / BHZ Z_2, and Hofstadter sub-band Chern.
- **JS integration test gate (v0.5.1 + v0.5.3):** 141 vitest integration tests (`bindings/javascript/README.md`, [CI/CD pipelines](CI_CD.md)) cover every TypeScript wrapper that previously had zero coverage; CI runs them after every WASM rebuild to prevent silent symbol-export regressions such as the v0.5.0 break.
- **Rust examples coverage (v0.5.7 + v0.5.8):** Coverage expanded from 3/14 to 14/14 modules (`bindings/rust/moonlab/Cargo.toml`) with runnable `cargo run --example` demos producing textbook output, including CHSH = 2.828 (2*sqrt(2)) on the Bell pair (`tests/bell_test_demo.c`), H2 exact ground energy at -1.142 Ha, Mermin-Klyshko matching the GHZ ideal `2^((n-1)/2)` for n in 2..5, and triangle MaxCut at p=3 converging to a 100% approximation ratio.
- **Kane-Mele Rashba silent-correctness fix (v0.5.9):** The C-side `qgt_model_kane_mele` (`src/algorithms/quantum_geometry/qgt.c`) had been silently dropping the Rashba coupling parameter and returning the S_z-conserving Z_2 invariant when the caller passed non-zero Rashba. It now rejects nonzero Rashba coupling instead of emitting incorrect physics; the full Pfaffian-based Rashba Z_2 remains on the v0.3.1 milestone list.
- **Rust build hygiene (v0.5.2):** 326 unused-unsafe warnings were eliminated (`bindings/rust/moonlab/Cargo.toml`, `bindings/rust/moonlab/src/lib.rs`) by setting the crate-level unsafe-code lint to `allow`, matching `moonlab-sys` because the FFI surface is unsafe by construction.

Full version-by-version notes appear in `CHANGELOG.md`.

## v0.3.0 highlights (2026-05-08)

- **Matrix-product density operator (MPDO) noise simulator:** Polynomial-cost simulation of noisy circuits with named single-qubit channels (depolarizing, amplitude damping, phase damping, bit/phase/bit-phase flip), reaching ~100 qubits at single-qubit error rates of 1e-3 in quasi-1D layouts. See `src/quantum/noise_mpdo.h` and `src/quantum/noise_mpdo.c`.
- **n-band quantum geometric tensor (QGT) module:** Opaque-handle multi-band Bloch-Hamiltonian primitives and three Berry-grid Chern integrators (eigenvector FHS, parallel-transport, and gauge-free projector-trace), plus Z_2 invariants for 4-band time-reversal-symmetric and 1D BdG systems, cross-checked against the real-space Bianco-Resta marker (`src/algorithms/topology_realspace/chern_marker.h`) on QWZ.
- **New topological-band-structure model primitives:** Kane-Mele (4-band honeycomb QSH), BHZ (4-band square-lattice TI), Kitaev p-wave chain (1D BdG topological superconductor), and Harper-Hofstadter (q-band magnetic-flux lattice). Every model reproduces its analytical phase boundary exactly, and Hofstadter sub-band Chern numbers match the canonical TKNN values.
- **Critical Haldane fix:** The 2-band Haldane Hamiltonian (`src/algorithms/topological/topological.h`, `src/algorithms/quantum_geometry/qgt.h`) had a next-nearest-neighbor antisymmetric sum that vanished at the Dirac points in its primitive-coordinate convention; restoring the canonical form reproduces the textbook `|M| < 3*sqrt(3)*|t2*sin(phi)|` boundary.

See `CHANGELOG.md` for the full breakdown.

Moonlab v0.2.0 introduced an end-to-end quantum-simulation-to-PQC pipeline in which `moonlab_qrng_bytes` generates the seeds consumed by ML-KEM-512 / 768 / 1024 convenience wrappers through the stable ABI. The release path improves on the original v0.2 implementation by continuously health-testing hardware/OS entropy, rejecting failed simulated Bell epochs before delivery, and domain-separating and conditioning every request with SHAKE256. Alongside the cryptography work, v0.2 completes the Phase 1/2 items from the release plan (error mitigation via ZNE and PEC, POVM measurement, weak measurement, Mermin and Mermin-Klyshko Bell inequalities, quantum mutual information, composite and correlated noise channels, and DI-QRNG primitives), extends the native reverse-mode autograd with controlled rotations, and integrates it directly into the VQE driver. See `CHANGELOG.md` for the per-subsystem state.

> **v0.2.x note:** `hermitian_eigen_decomposition` in `src/utils/matrix_math.h` and `src/utils/matrix_math.c` handles both real-symmetric and complex-Hermitian inputs (residual `||H v - λv|| < 1e-14` on the 2×2 smoke; consumed by the dense-ED path in `vqe_exact_ground_state_energy`). The earlier real-Givens limitation in `src/utils/matrix_math.c` was fixed in v0.2.0; this note is retained for downstream code that may have copied the old workaround.
