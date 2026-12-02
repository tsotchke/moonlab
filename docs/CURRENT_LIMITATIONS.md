# Current limitations (as stated for v1.2.1, 2026-08-22; moved from the README 2026-10-03)

Status record. Read this before judging the repository against its headline claims. The text below is the
"Current limitations" section the README carried through v1.2.1, moved here verbatim; the adversarial audit
that produced the list is [audits/adversarial-review-2026-04-19.md](audits/adversarial-review-2026-04-19.md).
Benchmark numbers quoted anywhere in this repository are single-host, single-run measurements unless the
benchmark document says otherwise ([benchmarks/reproducible-benchmarks.md](benchmarks/reproducible-benchmarks.md)).

- **Chern mosaic** (`src/algorithms/topology_realspace/mpo_kpm.h`, `src/algorithms/topology_realspace/chern_marker.h`): the full Bianco-Resta local marker
  C(r) = -4 pi * Im Sum_orb <r, orb| P X Q Y P |r, orb>
  now runs end-to-end via the MPO pipeline on a real QWZ 2D
  Chern insulator at L = 4 and reproduces the dense Schulz
  reference to machine precision (|MPO - dense| = 0.0000 at a
  bulk site).  Position operators are the quantics-bit-weighted
  diagonal-sum MPOs.  The sparse-stencil renderer scales to
  L = 300 single-core.  Adaptive QTCI for non-monomial
  modulations is still future work; the linear-in-coordinate
  case (what the Bianco-Resta formula actually uses) is shipped.
- **CHSH / "Bell-verified" QRNG**: prior to 0.2.0 the
  `bell_test_chsh` function (`src/algorithms/bell_tests.c`) silently overwrote the input state with
  |Phi+> before measuring, so every CHSH reading was 2.828 by
  fiat.  Fixed this release.  The `moonlab_qrng_bytes` (`src/applications/moonlab_export.h`)
  BELL_VERIFIED mode now runs its health check on a fresh |Phi+>
  temporary rather than on the QRNG's own evolving scratch state;
  treat the resulting CHSH number as a plumbing sanity check, not a
  proof of quantum advantage in the emitted bytes.
- **MPI**: `tests/unit/test_distributed_gates.c` (`src/distributed/distributed_gates.c`) runs at mpirun -np 4
  and exercises H, CNOT, SWAP, Toffoli, and a full GHZ chain
  across the partition boundary (norm preservation + specific
  amplitude checks to 1e-10).  What is **not** tested yet:
  multi-node (>1 physical host) scaling, wall-clock comparisons
  against single-host baselines, and any MPI backend other than
  OpenMPI.
- **GPU backends other than Metal, CUDA, and Eshkol**: OpenCL and Vulkan (`src/optimization/gpu/gpu_backend.h`, `CMakeLists.txt`)
  compile cleanly and pass a local compile + discovery smoke
  (apt's ocl-icd-loader + PoCL for OpenCL; vulkan-loader + lavapipe for
  Vulkan), but hosted CI does not currently build with either backend
  enabled and no CI runner exercises them against a real GPU -- the
  discovery smoke only verifies backend selection and fallback. The
  native CUDA state-vector path (`src/backends/cuda_statevec.h`) is validated out-of-band on Jetson and
  x86-64 NVIDIA fleet nodes at release time; cuQuantum remains an
  optional, separately provisioned backend.
- **WebGPU / JS**: the CI wasm-js-tests job (`bindings/javascript/README.md`) builds moonlab.wasm and the
  TS `@tsotchkecorp/moonlab` package, runs the full vitest unit +
  integration suites against the fresh module, and runs `webgpu_unified_smoke` (`CMakeLists.txt`).
  Plain node has no WebGPU runtime, so the smoke
  verifies backend selection + fallback (backend=none), not real GPU
  execution.  The default C-only ctest run (`CMakeLists.txt`) on a fresh clone without
  `-DQSIM_BUILD_JS_DIST=ON` produces no WebGPU coverage -- that is the
  trade-off for not requiring a JS toolchain just to build the library.
- **Platforms**: hosted CI (`docs/CI_CD.md`, `docs/WINDOWS.md`) covers Linux x86-64 (plus Linux ARM64 in the
  Linux-compatibility matrix), macOS ARM64, Windows x64, and Windows
  ARM64. The Jetson CUDA workflow is manual-dispatch only -- no
  self-hosted runner is currently enrolled -- so Jetson CUDA coverage
  happens out-of-band via the release mesh smoke. Tagged releases
  additionally build Linux ARM64 and macOS Intel archives. Windows uses
  Visual Studio generators with ClangCL and runs a relocatable-package
  consumer smoke before upload.
- **Performance numbers**: every headline multiplier was measured
  once on one host.  No stddev, no cross-platform reproduction.
  Use the benches below to measure your own hardware; do not
  quote the repository's numbers as portable.
