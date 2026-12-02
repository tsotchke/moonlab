# Release highlights as carried in the README, v0.2 through v1.2.1 (status as of 2026-08-22; moved here 2026-10-03)

Status record. These are the per-release narrative blocks the repository README carried at the top until the
2026-10-03 documentation restructuring, moved here verbatim so that nothing stated there is lost. Each block
describes the state of its own release; the authoritative version-by-version ledger is `CHANGELOG.md` at the
repository root, the current release notes are [release/v1.2.1-release-notes.md](release/v1.2.1-release-notes.md),
and the current product description is the README.

## Current release: v1.2.1 (2026-08-22)

Version 1.2.1 adds attributable seeded control-plane shots and a complete
logical closed-system transverse-field quantum annealer. The annealer accepts
Ising or full-matrix QUBO objectives, evolves the real statevector under
linear, quadratic, or cosine schedules, and returns deterministic samples plus
exact optimum, degeneracy, final problem gap, residual energy, and success
probability. Control protocol v1.1 carries and returns the effective non-zero
uint64 SHOTS seed so work can be attributed and replayed bit-for-bit.

The stable C ABI is **0.8.0**. ABI 0.7.0 added exact pointwise band geometry,
VQE metric, Berry curvature, and natural-gradient one-shots; ABI 0.8.0 adds the
Ising and QUBO annealing one-shots. Python, Rust, and JavaScript/WASM expose the
same annealing and seeded-SHOTS contracts. This release also includes native
Stim circuit and detector-error-model interchange, the Python QEC/Sinter
bridge, verified Clifford decompositions, public-surface stability tiers, and
exact noise-marginal regression coverage.

| 1.2.1 deliverable | Contract |
|---|---|
| Attributable remote SHOTS | Wire v1.1 seed assignment, echo verification, structured logs, local replay, protocol fuzzing, and exact two-host replay |
| Quantum annealing | Closed-system Ising/QUBO evolution, three schedules, first-/second-order formulas, deterministic samples, diagnostics, ABI 0.8.0, and binding parity |
| Stim ecosystem interop | Fail-closed `.stim` and detector-error-model import/export, Python QEC/Sinter adapters, and reference-tableau verification |
| Quantum geometry | Exact pointwise metric/curvature, VQE Berry curvature and natural gradient, custom ansatz support, and ABI 0.7.0 bindings |
| Release integrity | Stability-tag and ABI-count ratchets, relocatable native SDK checks, sanitizer/oracle/mesh evidence, and strict v1.2.1 certificate inputs |

See [the v1.2.1 release notes](release/v1.2.1-release-notes.md),
[quantum annealing guide](QUANTUM_ANNEALING.md),
[Windows guide](WINDOWS.md), and
full changelog (`CHANGELOG.md`).

## Developing v1.2.1

The v1.2.1 line adds attributable seeded control-plane shots and complete
closed-system transverse-field quantum annealing (`src/algorithms/quantum_annealing.h`). The annealer accepts Ising
or full-matrix QUBO objectives, evolves the real statevector under linear,
quadratic, or cosine schedules with second-order product-formula evolution,
and returns deterministic samples plus exact optimum, degeneracy, final
problem gap, residual energy, and success probability. C ABI 0.8.0 (`src/applications/moonlab_export.h` at the v1.2.1 pin) and the
Python, Rust, and JavaScript/WASM bindings expose the same contract. See
[the quantum annealing guide](QUANTUM_ANNEALING.md).
The complete release delta is tracked in the
[v1.2.1 release notes](release/v1.2.1-release-notes.md).

## v1.0 platform foundation

**Open-core extension surfaces.**  Four runtime registries let private
overlays, sibling libraries (QGTL / libirrep / SbNN), and customer
applications plug new behavior into a stock moonlab build without
touching its source:

| Surface                                          | What it adds                                                                                                                  |
|--------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------|
| `moonlab_register_backend`                       | New execution backends (live hardware, GPU cluster, alternative simulator) -- dispatch by name from `moonlab_job_set_backend`. |
| `moonlab_register_vendor_noise_profile`          | Live calibration scrapers push device snapshots into the registry; backends look profiles up by name at execute time.          |
| `moonlab_register_decoder`                       | Custom QEC decoders join the same dispatcher as the five slots (`MOONLAB_DECODER_GREEDY`, `MOONLAB_DECODER_MWPM_EXACT`, `MOONLAB_DECODER_SBNN`, `MOONLAB_DECODER_LIBIRREP_SS`, `MOONLAB_DECODER_PYMATCHING` in `src/applications/decoder_bench.h`) -- only the greedy and exact MWPM slots are built-in; the other three link an external library and return `MOONLAB_DECODER_NOT_BUILT` otherwise. |
| `moonlab_scheduler_set_completion_hook`          | Synchronous hook for billing meters, audit logs, customer dashboards -- fires after every successful run with `(num_qubits, total_shots, backend_name)`. |

Demo `examples/extensions/open_core_overlay_demo.c` exercises all four
surfaces in one executable (ctest-gated).  Each registry is bound from
Python, Rust, and JS -- see `bindings/python/README.md`, `bindings/rust/moonlab/README.md`, and `bindings/javascript/README.md` for the
language-specific signatures.  The public-CI hygiene gate (see [CI/CD pipelines](CI_CD.md) and `docs/operations/RUNBOOK.md`) rejects any
proprietary or internal markers landing in the public
moonlab tree.

**Multi-tenant productization (second wave).**  The control plane (`src/control/control_plane.h`, `src/distributed/scheduler.h`)
now speaks an `AUTH <tenant_id>:<hmac>` wire form, propagates the
tenant identity through to the scheduler completion hook for
billing attribution, and exposes a pre-dispatch admission hook that
private overlays use for per-tenant quotas, paid-tier gating, and
emergency lockouts.  Five additional surfaces shipped:

| Surface                                              | What it adds                                                                                  |
|------------------------------------------------------|-----------------------------------------------------------------------------------------------|
| `moonlab_control_submit_circuit_auth_tenant`         | C / Python / Rust / JS client emits `AUTH <tenant>:<hmac>\n CIRCUIT <N>\n <body>`.            |
| `moonlab_control_server_set_admission_hook`          | Pre-dispatch refusal (-405/-408) on quotas, tier gates, lockouts.  Bound from Python + Rust. |
| `moonlab_scheduler_set_request_context` + getters    | Tenant_id + request_id flow into the scheduler thread-local; completion hook reads both.      |
| `src/utils/token_bucket.h`                           | Lock-free per-tenant rate-limit primitive (`moonlab_token_bucket_init` / `moonlab_token_bucket_take`) for admission hooks.  Native Python + Rust ports.    |
| `docs/operations/RUNBOOK.md` and `docs/operations/FLEET_DEPLOYMENT.md` | SRE runbook + fleet-rollout guide; measured throughput 4674 req/sec Bell 2q HMAC @ P99=1.92ms (single run, single host -- see "Performance numbers" under Current limitations). |

Runnable Python overlay at `examples/extensions/python_overlay_demo.py`
boots an HMAC-secured control plane with a per-tenant TokenBucket-backed
admission hook, submits Bell circuits from three tenants + one banned
tenant + one over-quota tenant, and prints the resulting billing ledger.

## New in v0.7 (2026-05-19)

**v0.7.0** ships the distributed-scheduler MVP (`src/distributed/scheduler.h`) -- the first piece
of moonlab's cloud-platform foundation.  A job handle (`moonlab_job_create`, `moonlab_job_to_json`) carries
a circuit description + shot count + worker fan-out;
`moonlab_scheduler_run` splits the shots across N OpenMP workers
in-process today, with the same contract shaped to swap MPI /
gRPC / HTTP/2 as the transport in v0.7.1+.  4-worker Bell circuit
verified at 1024 shots: 505 / 519 / 0 -- perfect Bell correlation
across workers.  Schema-versioned JSON job spec
(moonlab/job/v0.7.0, emitted by `moonlab_job_to_json` in `src/distributed/scheduler.h`) enables over-the-wire dispatch.

## New in v0.6 (2026-05-19)

**v0.6.2** extends the CSS-code handle (`src/integration/libirrep_bridge.h`) to 6 QEC families behind one
opaque type.  Surface code, toric, 2D color (Steane + Hamming),
IBM bivariate-bicycle qLDPC (the three Bravyi-Nature 627 "Gross"
codes), and hypergraph-product CSS codes.  Every instance is
validated against its published [[n, k, d]] shape.  The
`SurfaceCode` JS / Python / Rust bindings shipped in v0.5.12-14
become QEC-zoo dispatchers in v0.6.3 -- one binding, eight code
families.

**v0.6.1** extends the v0.6.0 bridge with two substantial entry
points.  First, `moonlab_libirrep_heisenberg_sector_e0` (`src/integration/libirrep_bridge.h`) runs
sector-resolved Heisenberg ground-state ED on the orbit-representative
basis: lattice -> space group -> rep table at fixed Sz -> full-reorth
Lanczos with libirrep's sector matvec.  At
N = 24 kagome 4x2 the sector dim is ~337k vs 16 777 216 full Hilbert,
making N > 14 ground-state ED a workstation problem instead of an
mpo_to_matrix OOM.  Second, a CSS-code handle layer
(`moonlab_libirrep_surface_code_new` in `src/integration/libirrep_bridge.h`) starts wrapping libirrep's 18-module QEC
zoo behind one opaque type.

**v0.6.0** opens the libirrep-integration arc (`src/integration/libirrep_bridge.h`).  libirrep is a
production-grade C library covering 18 QEC codes (toric, surface,
color, bivariate bicycle, hypergraph + lifted product, honeycomb +
CSS Floquet, 3D toric, X-cube fracton, HaPPY, single-shot,
Bacon-Shor, Steane * Steane, BdG-skyrmion), rep-theory primitives
(SO(3) / SU(2) / O(3) / SE(3)), and a verified spin-1/2 Heisenberg
sector-ED stack.  Moonlab has been treating it as a paper reference
(the `LIBIRREP_KAGOME12_E0` constant in `tests/unit/test_kagome_ed.c` is a number copied out of libirrep's physics results);
this release wires in the first real link.

In `CMakeLists.txt`, build with `-DQSIM_ENABLE_LIBIRREP=ON`; detection tries
`find_package(libirrep CONFIG)`, then `pkg-config libirrep`, then
`-DQSIM_LIBIRREP_ROOT=<path>` / `$LIBIRREP_ROOT` env-var pointing
at a source tree with build/lib/liblibirrep (.a, .dylib, or .so).  When
detected, `tests/unit/test_kagome_ed.c` re-derives the libirrep
reference at runtime (live libirrep Lanczos eigvals on the
Heisenberg lattice model) and confirms agreement to machine precision (3.553e-15
disagreement with moonlab's MPO + zheev path).  Default is OFF;
when off the bridge compiles to stubs returning
`MOONLAB_LIBIRREP_NOT_BUILT` and the test prints skipped.

Historical note (v0.6.x plan): the earlier v0.6.1 roadmap envisioned
routing a moonlab_surface_code_clifford_* prefix through libirrep;
in practice no moonlab_surface_code_clifford_* symbol exists in `src/`.
Instead, QEC code factories live under `moonlab_libirrep_surface_code_new`
and `moonlab_libirrep_qec_distance` in `src/integration/libirrep_bridge.h`,
alongside the native Clifford tableau in `src/backends/clifford/clifford.h`.

## New in v0.5 (2026-05-19)

The v0.5 cycle is a production-quality push across all three
language bindings: every algorithm class that exists in Python now
has a working Rust analog and a working JavaScript / WebAssembly
wrapper, with end-to-end integration tests gated by CI.

- **WASM build resurrection (v0.5.0)** — a silent C11 static-assert
  break (`CMakeLists.txt`, `src/applications/moonlab_export.h`) that landed in v0.2.4 had been quietly failing the
  emscripten build for ~12 days.  `MOONLAB_MAX_QUBITS` is now
  adaptive (30 on wasm32, 32 on native 64-bit hosts); the
  ABI-export module is split into a qrng-free lean half that the
  WASM build can include, surfacing `moonlab_qwz_chern` +
  `moonlab_abi_version` + DMRG / CA-MPS / Z2-LGT shims to JS.

- **JS binding parity (v0.5.4 - v0.5.6)** — Bell tests / Grover /
  VQE / QAOA / topology are all callable from
  `@tsotchkecorp/moonlab` now.  Hardware entropy backed by
  Web Crypto getRandomValues via a WASM-only
  `src/compat/hardware_entropy_wasm.c` shim unblocks every
  shot-noise-sampling C entry point.  Eight topological-invariant
  helpers in `bindings/javascript/packages/core/src/topology.ts` cover QWZ Chern (3 integrators), SSH
  winding, Kitaev BdG Z_2, Kane-Mele / BHZ Z_2, Hofstadter sub-band
  Chern.

- **JS integration test gate (v0.5.1 + v0.5.3)** — 141 vitest
  integration tests (`bindings/javascript/README.md`, [CI/CD pipelines](CI_CD.md)) cover every TS wrapper that previously had
  zero coverage; CI now runs them after every WASM rebuild, so
  the kind of silent symbol-export break that bit v0.5.0 cannot
  recur.

- **Rust examples coverage (v0.5.7 + v0.5.8)** — 3/14 -> 14/14
  modules (`bindings/rust/moonlab/Cargo.toml`) have a runnable `cargo run --example` demo with
  textbook-correct output: CHSH = 2.828 (2*sqrt(2)) on the Bell pair (`tests/bell_test_demo.c`), H2
  exact ground at -1.142 Ha, Mermin-Klyshko hits the GHZ ideal
  2^((n-1)/2) at every n in 2..5, triangle MaxCut at p=3
  converges to 100% approximation ratio, etc.

- **Kane-Mele Rashba silent-correctness fix (v0.5.9)** — the
  C-side `qgt_model_kane_mele` (`src/algorithms/quantum_geometry/qgt.c`) had been silently dropping the
  Rashba coupling parameter, returning the S_z-conserving Z_2
  invariant when the caller passed non-zero Rashba.  Now rejects
  nonzero Rashba coupling rather than emitting wrong physics; the full
  Pfaffian-based Rashba Z_2 stays on the v0.3.1 milestone list.

- **Rust build hygiene (v0.5.2)** — 326 unused-unsafe warnings
  collapsed to 0 (`bindings/rust/moonlab/Cargo.toml`, `bindings/rust/moonlab/src/lib.rs`) by setting the crate-level unsafe-code lint to
  allow (matching `moonlab-sys`; the FFI surface is unsafe by
  construction).

Full version-by-version notes in CHANGELOG.md (`CHANGELOG.md`).

## New in v0.3.0 (2026-05-08)

- **Matrix-product density operator (MPDO) noise simulator** — polynomial-
  cost simulation of noisy circuits with named single-qubit channels
  (depolarising, amplitude damping, phase damping, bit/phase/bit-phase
  flip).  Up to ~100 qubits at single-qubit error rates of 1e-3 in
  quasi-1D layouts.  See `src/quantum/noise_mpdo.h` and `src/quantum/noise_mpdo.c`.

- **n-band quantum geometric tensor (QGT) module** — opaque-handle
  multi-band Bloch-Hamiltonian primitives + three Berry-grid Chern
  integrators (eigvec FHS, parallel-transport, projector-trace,
  rigorously gauge-free).  Z_2 invariant for 4-band TR-symmetric and
  1D BdG systems.  Cross-checked against the existing real-space
  Bianco-Resta marker (`src/algorithms/topology_realspace/chern_marker.h`) on QWZ.

- **New topological-band-structure model primitives**: Kane-Mele
  (4-band honeycomb QSH), BHZ (4-band square-lattice TI), Kitaev
  p-wave chain (1D BdG topological superconductor), Harper-Hofstadter
  (q-band magnetic-flux lattice).  Every model reproduces its
  analytical phase boundary exactly.  Hofstadter sub-band Chern
  numbers match the canonical TKNN values.

- **Critical Haldane fix** — the existing 2-band Haldane Hamiltonian's (`src/algorithms/topological/topological.h`, `src/algorithms/quantum_geometry/qgt.h`)
  NNN antisymmetric sum vanished at the Dirac points in this
  primitive-coord convention; restored to the canonical form, which
  reproduces the textbook |M| < 3*sqrt(3)*|t2*sin(phi)| boundary.

See CHANGELOG.md (`CHANGELOG.md`) for the full
breakdown.

Moonlab v0.2.0 introduced an end-to-end quantum-simulation-to-PQC
pipeline: `moonlab_qrng_bytes` generates the seeds consumed by
ML-KEM-512 / 768 / 1024 convenience wrappers through the stable ABI.
The release path is now stronger than the original v0.2 implementation:
it continuously health-tests hardware/OS entropy, rejects failed simulated
Bell epochs before delivery, and domain-separates and conditions every
request with SHAKE256. Alongside the cryptography work, 0.2 closes the
Phase 1/2 "completeness" items from the release plan — error
mitigation (ZNE + PEC), POVM measurement, weak measurement, Mermin /
Mermin-Klyshko Bell inequalities, quantum mutual information,
composite and correlated noise channels, DI-QRNG primitives — and
extends the native reverse-mode autograd with controlled rotations
and integrates it directly into the VQE driver.  See
CHANGELOG.md (`CHANGELOG.md`) for the per-subsystem state.

> **v0.2.x note**: `hermitian_eigen_decomposition` in `src/utils/matrix_math.h` and `src/utils/matrix_math.c`
> now correctly handles both real-symmetric and complex-Hermitian inputs
> (residual ||H v − λv|| < 1e-14 on the 2×2 smoke; consumed by the
> dense-ED path in `vqe_exact_ground_state_energy`).  The earlier
> real-Givens limitation in `src/utils/matrix_math.c` was fixed in v0.2.0; the README warning is
> retained here as a deprecation note for downstream code that may
> have copied the old workaround.
