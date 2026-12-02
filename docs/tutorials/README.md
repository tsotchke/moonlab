# Moonlab tutorials

A curated set of self-contained walkthroughs covering the principal
subsystems of the Moonlab quantum simulator.  Each tutorial states
its prerequisites explicitly and pins every numerical claim to a
unit test or benchmark registered in the CMake test configuration (`CMakeLists.txt`;
for example, `tests/unit/test_mpdo_smoke.c`, `tests/unit/test_qgt_vs_chern_marker.c`,
and `tests/unit/test_tdvp_adaptive_tfim_ground.c`).

## Index

| # | Tutorial | Subject |
|---|---|---|
| 1 | [getting_started.md](getting_started.md) | Build configuration, first single-qubit program, Bell-pair preparation with CHSH verification. |
| 2 | [mpdo_noise.md](mpdo_noise.md) | Polynomial-cost noisy circuit simulation via the v0.3 matrix-product density-operator engine. |
| 3 | [topological_band_structure.md](topological_band_structure.md) | Chern and Z_2 invariants on the SSH, Qi-Wu-Zhang, Haldane, Kane-Mele, Bernevig-Hughes-Zhang, and Hofstadter models with the v0.3 quantum-geometric-tensor module. |
| 4 | [adaptive_bond_tdvp.md](adaptive_bond_tdvp.md) | Real- and imaginary-time evolution of MPS states with the v0.4 entropy-feedback PID bond-dimension controller; C, Python, and Rust worked examples. |
| 5 | [research_workflow.md](research_workflow.md) | End-to-end single-thread walkthrough across every binding: DMRG ground state (Python) -> TDVP MPS preparation (Rust) -> CA-MPS var-D (JS) -> topology sanity check (Python) -> vendor-noise pre-flight on IBM / Rigetti / IonQ (Python) -> cloud control-plane submission. |

## Conventions

- All examples target the C API; complete, compilable programs are
  available under examples/ in the source tree (enabled via
  `-DQSIM_BUILD_EXAMPLES=ON` in `CMakeLists.txt`).
  The Python and Rust bindings track the C API one minor release behind
  unless otherwise noted.
- Build commands assume an out-of-tree build directory (such as
  build/) at the repository root configured from `CMakeLists.txt`;
  adjust paths if a different layout is used.
- Windows commands and official ZIP-package consumption are documented in
  [`../WINDOWS.md`](../WINDOWS.md); native Windows requires ClangCL.
- Tutorials that give an analytical result also identify the unit
  test or benchmark that verifies the corresponding numerical
  output to a stated tolerance.  Local deviations beyond that
  tolerance should be reported as issues.

## See also

- [`../reference/README.md`](../reference/README.md): function-level API
  reference, organised one file per module (gates, error codes,
  configuration, QGT, MPDO, TDVP, and others).
- [`../research/README.md`](../research/README.md): design notes and
  method derivations covering CA-MPS variational-D, the quantum
  geometric tensor, adaptive-bond TDVP, and the Z_2 lattice gauge
  theory implementation.
- [`../../documents/index.md`](../../documents/index.md): top-level
  documentation entry point with the complete module map.
- [`../README.md`](../README.md): current documentation map for MoonLab 1.4.
