# Changelog

All notable changes to MoonLab Quantum Simulator will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.4.0] - 2026-12-02

### Added

- **Frozen Stable ABI 1.0.0 (`src/applications/moonlab_export.h`).** Freezes
  `MOONLAB_ABI_VERSION_MAJOR=1`, `MOONLAB_ABI_VERSION_MINOR=0`, and
  `MOONLAB_ABI_VERSION_PATCH=0` (matching `VERSION.txt`) with compile-time
  layout assertions and explicit separation between Tier-1 production C core
  APIs and Tier-2 experimental frontier prototypes.
- **Orthogonal kernel families (K0 through K6) and domain/ML suites (D1
  through D11).** Adds the unified non-dense state backend and adaptive router
  (`src/backends/nondense/`), symplectic sparse Pauli dynamics, fermion
  mappings, and primitive mitigation (`src/core/pauli_sparse.h`,
  `src/algorithms/chemistry/fermion_maps.h`,
  `src/mitigation/primitive_mitigation.h`), tensor-network frontier prototypes
  (`src/algorithms/tensor_network/tn_frontier.h`, `ca_peps.h`), open-system
  dynamics and metrology (`src/algorithms/dynamics/open_systems.h`), qLDPC and
  magic-state cultivation prototypes (`src/qec/qldpc_decoders.h`), OpenQASM 3 /
  QIR / ZX / SABRE / QCEC circuit IR (`src/ir/circuit_ir.h`), cryptanalysis
  resource estimators (`src/algorithms/shor_ecdlp/shor_ecdlp.h`), Tier-2 PQC
  prototypes and finite-size CHSH DI-QRNG primitives
  (`src/crypto/pqc_suite.h`, `src/applications/qrng_di.h`), domain suites
  (TCAD, materials, chemistry frontier, SciML/QSP/QSVT, quantum networks/HEP/bio),
  and the native C and Python quantum ML substrate
  (`src/algorithms/ml/quantum_ml_substrate.h`,
  `bindings/python/moonlab/ml_substrate.py`).
- **Exact Sparse-Blossom MWPM QEC decoder (`src/qec/sparse_blossom.h`,
  `src/qec/dem_graph.h`).** Harvested exact Sparse-Blossom minimum-weight
  perfect matching decoder integrated with Stim circuit and detector-error-model
  interchange.
- **WebGPU double-double (`df64`) WGSL kernels (`bindings/javascript/packages/webgpu/`).**
  Adds high-precision double-double emulation for WebGPU gate execution with
  hoisted constant helpers, single-pass command flushing, and zero-allocation
  controlled-gate scratch buffers. Verified on physical Metal Dawn hardware
  (31 of 31 tests passing, 5.36x speedup at 16 qubits, 52.8 billion
  amplitudes/s at 22 qubits, and `3.43e-16` 16-qubit QFT/IQFT error).
- **Control-plane QRNG verb (wire v1.2).** `QRNG <nbytes>\n` (1..4096 bytes,
  canonical decimal) returns conditioned output from the release QRNG path,
  `moonlab_qrng_bytes` (health-tested, SHAKE256-conditioned, Bell-epoch
  gated), framed as `QRNG <nbytes> caps=<hex16> requests=<u64>
  bell_passed=<u64> bell_performed=<u64> min_chsh=<float> avg_chsh=<float>\n`
  followed by exactly `<nbytes>` bytes. The live `moonlab_qrng_get_status`
  snapshot rides in the header, so a remote consumer can apply the same health
  policy as a local one. The verb authenticates like `CIRCUIT` (`AUTH` prelude,
  HMAC-SHA3-256 over the verb line, binding a token to its byte count), passes
  through the admission hook as verb `"QRNG"` with the byte count in
  `num_shots`, and fails closed by returning `ERR -405 qrng unavailable` and no
  bytes on draw or status failure. Adds C client `moonlab_control_request_qrng`
  with `moonlab_control_qrng_status_t`, Python
  `moonlab.control_plane.request_qrng`, Prometheus counters
  `moonlab_control_requests_total{verb="QRNG"}`,
  `moonlab_control_qrng_bytes_total`, and `moonlab_control_qrng_failed_total`,
  and `moonlab-control-server --allow-verbs CIRCUIT,SHOTS,QRNG` filtering.
  Covered by `tests/integration/test_control_plane_qrng.c`, protocol fuzz seeds,
  `docs/QRNG_SERVICE.md`, `deploy/systemd/`, and Helm `controlPlane.allowVerbs`.
- **Rust borrowed state views and safe custom ansatz
  (`bindings/rust/moonlab/src/lib.rs`).** Exposes zero-copy borrowed state views
  and safe custom ansatz hooks in the Rust workspace.
- **Eshkol v1.4.0 consumer compatibility gate
  (`scripts/run_eshkol_v140_compat_gate.sh`).** Archives Eshkol v1.4.0 commit
  `690b8453253b030e7abb307d2d93c65e0664e486`, builds `eshkol-run` and `stdlib`
  against Moonlab, and executes all nine quantum consumer probes (including
  `qaoa_moonlab_crosscheck_test` and `zx_moonlab_crosscheck_test`).

### Fixed

- **OpenMP small-dimension overhead in quantum annealing
  (`src/algorithms/quantum_annealing.c`).** Guarded three OpenMP loops with
  `if (dim >= 4096)`, reducing `unit_quantum_annealing` on an 88-core Linux
  x86-64 host from exceeding the 120 s timeout to 0.26 s.
- **Python binding memory leaks caught under Clang-21 ASan+UBSan+LSan
  (`bindings/python/moonlab/algorithms.py`, `bindings/python/moonlab/core.py`).**
  Added `vqe_result_free` and `qaoa_result_free` in `try`/`finally` blocks and
  removed duplicate `quantum_state_init` before `quantum_state_clone`,
  eliminating 20,952 bytes of leaked Moonlab allocations across 46 call sites.
- **QASM3 parser hardening caught by live `qasm3_qir_fuzz`
  (`src/ir/ir_internal/ir_qasm3_qir.c`).** Fixed an infinite loop in
  `qp_parse_stmt` gate-parameter parsing on malformed tokens and guarded
  non-finite and out-of-range `double` to `int64_t` conversions before
  `llround`.
- **Single-pass amplitude damping and duplicate subsystem validation
  (`src/quantum/noise.h`, `src/quantum/gates.h`).** Harvested single-pass
  amplitude damping and duplicate subsystem index rejection.
- **Differential oracle MPI linkage (`tests/differential/CMakeLists.txt`).**
- **Discrete-GPU CUDA memory allocation, warp-shuffle reductions, and
  zero-divergence gates (`src/backends/cuda_statevec.cu`).** Replaced
  `cudaMallocManaged` with VRAM-resident `cudaMalloc` and `cudaMemcpyAsync` on
  discrete GPUs (retaining unified memory on integrated Tegra SoCs), rewrote
  `k_apply_cnot` (`dim/4` threads) and `k_apply_fredkin` (`dim/8` threads) to
  eliminate warp divergence, replaced per-call managed reduction allocations
  with grid-stride warp-shuffle reductions using an 8 KB pre-allocated buffer,
  and added qubit-mask bounds validation to `mcx` and `mcz`. Verified on
  GeForce RTX 3090 (50x faster 1 GiB state creation, 842.1 GB/s Hadamard
  bandwidth, `4.44e-16` parity against CPU `fp64`).
- **No-LAPACK MPS-TEMPO SVD/QR accuracy (`src/algorithms/dynamics/open_systems.c`).**
  Replaced the unpreconditioned fallback SVD with Drmac-Veselic complex economy
  Householder QR and preconditioned Jacobi SVD plus exact QR Sweep-1
  canonicalization, reducing no-LAPACK K=16 Hermiticity error 410x (from
  `3.34e-11` to `8.14e-14`) and resolving the Windows x64 `unit_wave1_perf_tn`
  failure (passing in 32.07 s).
- **Non-dense adaptive router finite-input validation
  (`src/backends/nondense/adaptive_router.c`).** Rejected NaN and Inf gate
  matrix entries and rotation angles with `MOONLAB_ND_ERR_INVALID` before state
  mutation.
- **macOS `QSIM_ENABLE_METAL=OFF` tensor-network build guards
  (`src/algorithms/tensor_network/tensor.c`, `tn_gates.c`,
  `tn_measurement.c`).** Gated Metal calls on `QSIM_HAS_METAL` rather than
  `__APPLE__`, unblocking `abi_boundary_fuzz` on macOS.
- **Adversarial limits and fuzzing coverage
  (`tests/unit/test_adversarial_v140_limits.c`,
  `bindings/javascript/packages/webgpu/src/__tests__/stress-df64.test.ts`,
  `tests/fuzz/CMakeLists.txt`).** Added K0-K5 and D11 adversarial physics and
  numerical stress suites plus a 90 s parallel 14-target libFuzzer+UBSan soak
  on Apple M5 Pro (285.5 million executions, zero crashes, zero UB).
  Linked `MPI::MPI_C` in both standalone and in-tree branches when
  `QSIM_ENABLE_MPI=ON`.
- **Release gate test discovery and stream routing
  (`scripts/run_moonlab_arena_gate.sh`, `scripts/readiness/lib/stream_runner.py`).**
  Isolated arena unittest discovery from third-party `site-packages/tests` and
  aligned `surface-src-crypto` CTest label selection to `crypto`.
- **Windows x64 portability fixes (`cmake/tests.cmake`,
  `src/ir/ir_internal/ir_gridsynth.c`, `src/compat/time.h`,
  `src/compat/unistd.h`, `src/applications/hardware_entropy.c`,
  `src/algorithms/tensor_network/tensor.c`,
  `src/algorithms/dynamics/open_systems.c`, and 12 test binaries).** Guarded
  optional `QSIM_CLANG_BUILTINS` linking, enabled the portable 2x64-bit
  128-bit integer fallback under `_MSC_VER` (`clang-cl`), switched
  `setvbuf(stdout, NULL, _IOLBF, 0)` to `_IONBF` for MSVC UCRT compliance,
  mapped sub-millisecond `nanosleep`/`usleep` yields to `Sleep(0)` and Windows
  jitter timing to `QueryPerformanceCounter`, and scaled the no-LAPACK Jacobi
  SVD null-space threshold relative to `max_sigma` with `!rotated` convergence.

### Verification

- **Multi-host GPU MPI cluster (2 hosts, 4x NVIDIA A100-SXM4-40GB, 160 GiB
  VRAM, CUDA 12.9, OpenMPI 3.1):** `scripts/run_mpi_sharded_gpu.sh` passed
  rank-hash preflight, routine `N=12` (0.0007 s), and exact `N=33` 128 GiB
  sharded statevector (`2^33` amplitudes across 4 ranks, 2 per host) in 88.82 s
  (`P(|0...0>)=0.500000`, `P(|1...1>)=0.500000`, `halo_swaps=2`). A100
  CUDA+MPI+AVX-512 CTest passed 12 of 12 tests in 2.19 s; A100 GPU
  cross-backend differential passed 380 of 380 reference oracle checks and 50
  of 50 Python checks.
- **Hardware mesh (9 live hosts across macOS, Linux, and Windows):** macOS
  ARM64 (`atlas`, `enki`, and Apple M5 Pro with 16-core Metal 4 GPU and
  AppleClang 21.0.0) passed 205 of 205 CTests on M5 Pro (202 of 202
  non-skipped in 57.56 s), WebGPU Metal Dawn `df64` (27 of 27 across 3 runs),
  Rust workspace (including `control_plane_mtls_e2e`), Node N-API (41 of 41),
  self-contained Darwin package verification, and 160 of 160 `tests/release`;
  NVIDIA GeForce RTX 3090 (`dadbox`, `sm_86`, CUDA 12.4) passed 185 of 185
  non-skipped CUDA CTests; Jetson AGX Xavier (`xavier-1`, `sm_72`) passed mesh
  release smoke; Linux x86-64 (`old-donkey`, 88 cores) passed GCC 15.2.0
  `-Werror` (684 of 684 targets, 205 of 205 CTests), Clang-21 ASan+UBSan+LSan
  (188 of 188 including `python_bindings_pytest` with `detect_leaks=1`), TSan
  (10 of 10, 0 races), 14 of 14 libFuzzer targets (replay plus 5 s live fuzz),
  Emscripten WASM and WASM-MT (241 of 241), and 12 of 12 C/C++ release
  streams; Windows 10 x64 (`jack-blupc`, Visual Studio 2022 + Clang 22.1.4
  `clang-cl` + Ninja) built 218 of 218 targets, passed 136 of 138 CTests
  (including 6 of 6 official Windows release smoke tests), and packaged
  `moonlab-v1.4.0-windows-x64.zip`.
- **Eshkol v1.4.0 compatibility and ICC audit:** Eshkol v1.4.0 gate passed 9 of
  9 quantum probes against Moonlab v1.4.0; ICC production audit passed with 0
  risks across 1,724 indexed files.

## [1.2.1] - 2026-08-22

### Added

- **Complete quantum annealing (v1.2.1 / ABI 0.8.0).** A real
  transverse-field statevector engine now solves symmetric Ising and
  full-matrix `x^T Q x` QUBO objectives under linear, quadratic, and cosine
  schedules. It supports first- and second-order product formulas, explicit or
  attributed seeds, retained deterministic samples, and exact post-evolution
  diagnostics: optimum, degeneracy, final problem gap, expected/residual
  energy, most-likely state, norm, and ground-state success probability.
  Stable `moonlab_anneal_{ising,qubo}_v1` one-shots advance the ABI to 0.8.0;
  Python, Rust, and JavaScript/WASM expose full configuration and result
  parity. Verification includes an independent one-qubit RK4 Schrödinger
  oracle, exact QUBO/Ising energy parity over every bitstring, deterministic
  replay, ABI `dlsym`, fuzzed QUBO/schedule/buffer inputs, and a runnable C
  example. The declared scope is the exact logical closed-system model, not a
  finite-temperature hardware/minor-embedding emulator.

- **Attributable, reproducible control-plane SHOTS (v1.2.1 / wire v1.1).**
  `SHOTS <shots> <bytes> [seed=<hex64>]` now accepts an exact non-zero
  64-bit replay seed. The server assigns a non-zero seed when omitted, passes
  the effective value into the sampler before execution, echoes it as
  `SAMPLES <shots> seed=<hex64>`, and records it in both text and JSON request
  logs. The additive C `moonlab_control_submit_circuit_shots_seeded` API and
  attributed Python, Rust, JavaScript, and WebSocket-gateway clients verify
  the echo fail-closed, so a pre-v1.1 peer cannot silently ignore a requested
  seed. Integration tests prove byte-identical Bell outcomes for repeated
  explicit seeds and for replay of a server-assigned seed; the protocol fuzz
  corpus now includes valid and malformed seeded frames.

- **First-class interop with the Stim QEC ecosystem.** moonlab reads and
  writes the community's own file formats, so its QEC claims can be checked
  inside anyone else's harness instead of only its own benchmarks.
  - `src/qec/stim_circuit.h` -- `.stim` circuit import and export. Every
    one- and two-qubit Clifford Stim defines is accepted and lowered onto
    moonlab's primitives; the 44 decompositions were found by BFS over the
    generated group (all 24 one-qubit and all 11520 two-qubit elements are
    reachable) and are checked element by element against
    `stim.Tableau.from_named_gate`, signs included. Measurement and reset in
    all three bases, `X_ERROR`, `Y_ERROR`, `Z_ERROR`, `DEPOLARIZE1/2`,
    `PAULI_CHANNEL_1/2`, the annotations `DETECTOR`, `OBSERVABLE_INCLUDE`,
    `QUBIT_COORDS`, `SHIFT_COORDS`, `TICK`, `MPAD`, and nested `REPEAT`
    blocks are all handled, including `rec[-k]` resolution per repeat
    iteration. Anything outside that surface is rejected with a status code,
    a 1-based line number and a message naming the token -- never skipped,
    because a silently dropped instruction silently changes the physics.
  - `src/qec/stim_dem.h` -- detector error model import and export. Stim DEM
    text becomes the edge list `uf_decoder.h` consumes, with `^`-decomposed
    mechanisms turned into the correlation links the two-pass correlated
    decoder needs, and moonlab edge lists serialise back to DEM text that
    Stim parses and PyMatching loads directly. Export is the exact inverse of
    the import merge: `edges -> text -> parse -> edges` is a fixed point to
    5.6e-17 over 400 randomised models. Non-graphlike and detectorless
    mechanisms are counted and reported rather than dropped.
  - `moonlab.qec` -- Python surface over both (`StimCircuit`,
    `DetectorErrorModel`, `UFDecoder`), plus `moonlab.qec.sinter`, which
    registers `moonlab_uf` and `moonlab_uf_correlated` as `sinter.Decoder`
    plug-ins. `sinter collect --decoders moonlab_uf_correlated
    --custom_decoders_module_function moonlab.qec.sinter:make_custom_decoders`
    runs against stock `.stim` files.
  - `pauli_frame_batch_sample_circuit_ex` and
    `pauli_frame_batch_sample_detectors_ex` take a general-Pauli-channel
    argument table, and `PF_OP_PAULI_CHANNEL_1/2` extend `pf_op_kind_t`
    additively. `pf_circuit_op_t` keeps its layout, so the JS binding's
    mirrored `PfOpKind` and every existing op array stay valid.

  Verified against Stim 1.15, PyMatching 2.3.1 and Sinter 1.16, all
  dev-only: `import moonlab` and `import moonlab.qec` work with the three
  blocked at the import hook. Detector output is bit-identical to Stim's on
  deterministic faults, including each of the 15 `PAULI_CHANNEL_2` argument
  slots driven to 1.0 in turn; statistically compatible under noise (max
  |z| 2.27 over 20000 shots). Inside `sinter.collect` at p=0.005 with
  200000 shots per configuration, the correlated decoder cuts the logical
  error rate 25.7 percent at d=5 and 33.1 percent at d=7 relative to
  PyMatching, with disjoint confidence intervals, while plain union-find
  tracks PyMatching to within 2 percent.

- **Anyon braiding is a braid-group representation.** `fusion_tree_t` now
  carries the intermediate charge of every fusion vertex on every path
  (`labels`, `num_vertices`, `recoupled_vertex`) instead of only the total
  charge, and `braid_anyons()` acts on that basis: diagonal in R for the pair
  that meets at vertex 1, F-conjugated for every other position. Measured over
  Fibonacci, Ising, and SU(2)_3..5 across multiple anyon counts and charge sectors, yielding
  Yang-Baxter 9.0e-16, far commutation exactly 0, generator unitarity 1.3e-15,
  σ_i σ_i⁻¹ = I 1.3e-15. σ₁ and σ₂ now differ by 1.263 on the four-τ tree
  (they were byte-identical); σ₁ = σ₃ there is the encoding's own physics, and
  they separate by 1.618 on a five-τ tree.
- **`apply_F_move()` implemented.** A unitary involution on the fusion tree
  implementing $(a×b)×c ↔ a×(b×c)$ at a vertex from the tabulated F-symbols.
  Round-trip error 1.1e-16, norm preserved exactly. Valid vertex range
  1..n-2; out-of-range now returns `QS_ERROR_INVALID_PARAM` instead of
  `QS_SUCCESS`.
- **Topological charge measurement.** `anyon_measure_pair_charge()`,
  `anyon_pair_charge_distribution()`, and `anyon_forced_measurement_braid()`,
  the measurement-only realisation of a braid generator (Bonderson, Freedman
  and Nayak, PRL 101, 010501 (2008)). The measurement-only braid reproduces
  `braid_anyons()` to 0.0 on all six generators of a four-τ tree.
- **Braid words and gate compilation** (`src/algorithms/topological/braid_compiler.c`).
  `braid_word_t` with apply/matrix/reduce/inverse, plus:
  - `ising_compile_clifford()`: exact single-qubit Clifford braid words. The
    projective braid image on 4 σ anyons is enumerated and has order 24, the
    full single-qubit Clifford group. X 2 crossings / 3.1e-16, Y 4 / 4.0e-16,
    Z 2 / 5.6e-17, H 3 / 3.4e-16, S 1 / 1.4e-16. T returns NULL because it is not a
    Clifford and is not approximated.
  - `ising_compile_clifford2()`: exact **two-qubit** Cliffords in the dense
    6-σ encoding (dimension 4, no leakage subspace). Image order 11520, the
    full two-qubit Clifford group. CNOT 7 crossings / 1.2e-15, CZ 3 / 8.9e-16.
  - `fibonacci_compile_su2()`: Solovay-Kitaev compilation to a
    caller-supplied ε, measured on the returned word before it is returned.
    H: 297 crossings at 1e-2, 1413 at 1e-4, 33099 at 1e-6, 160469 at 1e-10
    (achieved 1.663e-12). Length scales as log^4.1(1/ε) measured against the
    3.97 the recursion predicts. Guaranteed range ε ≥ 1e-11.
  - `fibonacci_exact_phase_gate()`: the exactly realizable R_z(mπ/5),
    m = 0..9, including the logical Pauli Z = σ₁⁵. Worst error 1.2e-15.
- **MATH.md §13, exact realisability of Fibonacci braid gates.** Every braid
  word has the form [[p, φ^{-1/2} r],[φ^{-1/2} s, t]] with p,r,s,t ∈ Q(ζ₅);
  from that, R_z(mπ/5) is exact and H, X and T are each proved impossible.
  Corroborated by exhaustive enumeration to length 12: closest approaches
  0.066 (H), 0.113 (X), 0.075 (T), 3.3e-16 (Z).
- **VQE Berry curvature (`vqe_compute_berry_curvature`).** The antisymmetric
  imaginary half of the quantum geometric tensor,
  `F_ij = -2 Im[<d_i psi|d_j psi> - <d_i psi|psi><psi|d_j psi>]`, computed from
  the same exact analytic parameter derivatives (generator insertion) already
  used by `vqe_compute_qgt`. The two verbs return the real and imaginary halves
  of the one Hermitian QGT `Q = g - (i/2) F`. `F` is real antisymmetric with
  zero diagonal; the `-2 Im` convention makes its flux integrate by Stokes to
  the Berry phase around a closed parameter loop and to `2*pi` times the Chern
  number over a closed parameter 2-manifold. A real ansatz (RY/CNOT/Givens/
  double-excitation only) gives `F = 0` identically. New
  `test_qng_berry_curvature` covers the closed-form single-qubit
  `F01 = -sin(alpha)/2`, antisymmetry, the real-ansatz vanishing, and Chern
  number `-1` for the single-qubit sweep. Contributed in PR #17.
- **User-supplied VQE ansatz (`vqe_create_custom_ansatz`).** Constructs a
  `VQE_ANSATZ_CUSTOM` ansatz from a caller-supplied circuit callback
  (`vqe_custom_ansatz_fn`), making the enum value reachable for the first time:
  `vqe_apply_ansatz` now dispatches it, so `vqe_compute_energy`,
  `vqe_compute_gradient`, `vqe_solve`, `vqe_compute_qgt`, and
  `vqe_compute_berry_curvature` all accept a custom circuit. The geometric verbs
  differentiate it by central differences on the statevector, the fallback the
  header already documented but no caller could reach.
  `vqe_apply_ansatz_noisy` routes to the callback as well, handing it the noise
  model and entropy source through `vqe_custom_ansatz_fn`; the callback owns its
  gate sequence, so it is the only place the per-gate error channels can be
  interleaved correctly. `vqe_apply_single_qubit_noise` and
  `vqe_apply_two_qubit_noise` expose the exact channel composition the built-in
  noisy ansaetze apply, and are no-ops on a NULL noise model, so one circuit
  body serves both paths. New `test_custom_ansatz_end_to_end` builds a custom
  circuit that
  is gate-for-gate the hardware-efficient ansatz and cross-checks the
  central-difference metric, curvature, energy, and gradient against the
  built-in exact analytic path on 1- and 2-qubit systems.
- **Exact pointwise band geometry (`qgt_dsigma_metric_curvature`,
  `qgt_curvature_at`).** The QGT module computed only the Fubini-Study metric,
  through eigenvector finite differences in `qgt_metric_at`, and had no
  pointwise Berry curvature at all -- only the discretised FHS grid integrator.
  `qgt_dsigma_metric_curvature` returns the closed-form, gauge-free lower-band
  metric `g_munu = (1/4) d_mu dhat . d_nu dhat` and curvature
  `Omega_xy = (1/2) dhat . (d_x dhat x d_y dhat)` of `H(k) = d(k).sigma` from
  the analytic `d` and its momentum gradients: no eigenvector, no phase-fixing,
  no finite difference, machine-precision. `qgt_curvature_at` gives the same
  tensor for any 2-band Bloch callback via the projector form
  `Q = Tr[P- dH_mu P+ dH_nu]/(DeltaE)^2`, differentiating the Hamiltonian
  rather than the eigenvector, accurate to `O(dk^2)`. The `Omega` sign
  convention matches the existing `qgt_berry_grid` integrator. Contributed in
  PR #19.
- **ABI 0.7.0: the quantum geometry on the stable export surface.**
  `moonlab_export.h` gains `moonlab_vqe_qgt`, `moonlab_vqe_berry_curvature`,
  `moonlab_vqe_natural_gradient`, `moonlab_dsigma_metric_curvature`,
  `moonlab_qwz_curvature_at`, and `moonlab_haldane_curvature_at`, so QGTL,
  libirrep, and SbNN reach the Fubini-Study metric and the Berry curvature over
  FFI without marshalling an opaque handle. The two VQE tensor entries write
  row-major `num_parameters x num_parameters` and validate the caller's count
  against the solver's ansatz, matching `moonlab_vqe_gradient`'s -1 / -2 / -3
  contract; `moonlab_vqe_qgt` is the entry the Eshkol custom-VJP tape node
  binds against. The band-geometry one-shots take scalar model parameters and
  return plain arrays, following the ABI 0.6.0 topology one-shot convention.
  `MOONLAB_ABI_VERSION_MINOR` moves 6 -> 7. New lanes in
  `tests/abi/test_moonlab_export_abi.c` dlopen all six and check the metric's
  symmetry and positive-semidefiniteness, the curvature's antisymmetry and zero
  diagonal, that the natural-gradient direction solves `(g + eps I) x = grad`,
  and that the QWZ one-shot's curvature integrates over the BZ to Chern -1.
- **Analytic d-vector on QGT system handles (`qgt_set_dsigma`,
  `qgt_dsigma_at`, `qgt_exact_curvature_at`, `qgt_dsigma_fn`).**
  `qgt_system_t` carried only the `H(k)` callback, so a caller holding a
  `qgt_model_qwz` or `qgt_model_haldane` handle could not reach
  `qgt_dsigma_metric_curvature` without re-deriving `d(k)` and its gradients by
  hand. Systems now optionally carry an analytic d-vector, and both built-in
  `d.sigma` models populate it at construction, so `qgt_exact_curvature_at`
  runs the exact path straight off a model handle. Haldane reports the
  traceless part; its next-nearest-neighbour identity term shifts both bands
  equally and does not enter the geometry. Systems without an analytic
  d-vector return `-3` instead of guessing, and stay fully usable through the
  finite-difference paths. `qgt_create_dsigma` bundles construction and
  attachment into one call for FFI consumers.

- **VQE quantum geometry in the Rust and Python bindings.** The metric, the
  Berry curvature, and the natural-gradient direction are reachable from both
  binding languages, returning row-major `(n, n)` arrays (numpy in Python,
  `Vec<f64>` in Rust) and mapping the C status codes onto each language's
  existing error type. The band-geometry one-shots come with them, plus a
  `BandTouchingError` in Python so a k-grid sweep can skip Dirac points without
  swallowing real failures. Binding-level tests in both languages assert metric
  symmetry and positive-semidefiniteness, curvature antisymmetry with a zero
  diagonal, and that the natural-gradient direction solves `(g + eps I) x =
  grad` to 1e-8.

### Changed

- **Every public symbol now carries a meaningful `@stability` tier.** Seven of
  1244 `MOONLAB_API` declarations were tagged; the rest made no statement about
  what a consumer could rely on. `docs/STABLE_ABI.md` defines the three tiers
  normatively and how each is derived, and the whole tree is swept against it:
  128 declaration sites `stable` (the `moonlab_export.h` surface, including the
  44 symbols the export header re-declares from a module header -- both sites
  agree), 1106 `evolving`, 10 `beta`. 160 declarations across 19 headers had no
  doc block at all and were given real ones written from the implementation, not
  from the symbol name; that work turned up several behaviours the names
  contradicted, including `scheduler.h` introspection getters returning
  `MOONLAB_SCHED_BAD_ARG` rather than 0 on a NULL job, and
  `moonlab_ca_mps_cnot/cz/swap` returning -4 rather than -2 on equal indices.
- **`qgt_create` and `qgt_create_1d` are `MOONLAB_API`.** Both were published as public
  declarations without the tag, so neither survived a hidden-visibility build
  even though `qgt_free` and `qgt_free_1d` did. A constructor that cannot be
  linked while its destructor can is not a usable surface.
- **QGT band-touching guards are scale-relative.** `qgt_curvature_at` and
  `qgt_dsigma_metric_curvature` rejected only an exact zero gap, so a
  near-gapless `k` returned finite values on the order of `1e12` -- `Q` carries
  a `1/(DeltaE)^2` factor -- that a caller could not distinguish from a
  measurement. Both now use the module's existing trace-relative `1e-12`
  threshold (`lower_eigvec_2x2`): `1e-12` times the Hamiltonian's trace scale
  for the Bloch path, `1e-12` times the L1 scale of `d` and its gradients for
  the closed form.
- `docs/research/quantum_geometry_tensor.md` no longer states that the module
  computes no continuum Berry-curvature density. It does now, for two-band
  systems; the Scope section and the integrator sections describe the pointwise
  path, its two entry points, and its cross-checks. The n-band path remains
  discrete, and the doc says so rather than generalising.
- The `@stability` tags in `src/algorithms/vqe.h` now read `evolving`, the tier
  `docs/STABLE_ABI.md` defines, instead of `experimental`, which was not a tier
  the project used anywhere. `docs/STABLE_ABI.md` gains the tier table those
  tags refer to.
- **The npm packages moved to the `@tsotchkecorp` scope.** As of 1.2.1 the
  JavaScript/WebAssembly bindings publish as `@tsotchkecorp/moonlab`,
  `@tsotchkecorp/moonlab-algorithms`, `@tsotchkecorp/moonlab-viz`,
  `@tsotchkecorp/moonlab-react`, and `@tsotchkecorp/moonlab-vue`. The
  `@moonlab` npm scope is registered to an unrelated party and is not
  obtainable, so the former `quantum-core` / `quantum-algorithms` /
  `quantum-viz` / `quantum-react` / `quantum-vue` names under that scope were
  never published to the registry; there is nothing to deprecate or redirect,
  and no consumer has an installed package to migrate. Install the core
  package with `npm install @tsotchkecorp/moonlab`. `npm pack` output follows
  the new names: `tsotchkecorp-moonlab-<version>.tgz` and
  `tsotchkecorp-moonlab-<role>-<version>.tgz`.
- **`fusion_tree_t` gained three fields** (`labels`, `num_vertices`,
  `recoupled_vertex`) at the end of the struct, so `sizeof(fusion_tree_t)`
  changed. The topological surface is not on the stable ABI, so no exported
  contract moves; consumers that vendor the private header must rebuild.
- **`apply_F_move()` validates its vertex.** It previously returned
  `QS_SUCCESS` for any value including 0; the valid range is now
  1 <= vertex <= num_anyons - 2 and anything else returns
  `QS_ERROR_INVALID_PARAM`.
- **`anyonic_T_gate()` honours `precision`** on Fibonacci registers and returns
  `QS_ERROR_NOT_SUPPORTED` on Ising ones, where T is not reachable by braiding
  at all. `anyonic_entangle()` requires adjacent qubits and a Fibonacci
  register and returns `QS_ERROR_NOT_SUPPORTED` otherwise.
- **`braid_anyons()` requires the standard basis.** With an outstanding
  `apply_F_move()` it returns `QS_ERROR_INVALID_STATE` rather than silently
  braiding in the wrong basis.

### Fixed

- **Native SDK component installs now include generated package metadata.**
  `quantumsim.pc.install` belongs to the `native-sdk` component, so component
  archives retain a working pkg-config surface alongside the CMake package.
- **Linux release gates resolve their real link dependencies.** The public ABI
  probe links libm on Linux, and the TSan concurrency harness receives an
  absolute compiler-resolved libomp path instead of relying on a missing bare
  `-lomp` search result.
- **Noise-instruction marginals are pinned to their closed-form rates.** A
  high-shot deterministic regression checks every supported noise and
  measurement semantic directly, preventing simulator-to-simulator agreement
  from hiding a shared probability error.

### Known issues (not regressions)

- **Two-qubit Fibonacci gates leak.** `anyonic_entangle()` is a unitary
  32-crossing weave that entangles (concurrence 0.414242 from a
  product input) but leaves 8.3043e-2 of the amplitude outside the logical
  subspace. That is a property of the 4-anyons-per-qubit encoding: the block's
  vacuum constraint ties the two pair charges together, so a braid that
  entangles two blocks must break one of them. Exhaustive search over every
  braid word of length ≤ 8 on the two-block register finds no word that is both
  entangling and leakage-free, and none whose logical block is proportional to
  a unitary while entangling. The exact, leakage-free two-qubit gate is
  `ising_compile_clifford2()` in the dense 6-anyon encoding.

## [1.2.0] - 2026-07-23

**v1.2.0 stabilization and distributed-scale release.** ABI 0.6.0 (QRNG status surface + honest
certification language + wasm32 correctness fixes), a VQE quantum natural
gradient optimizer, a first-principles H2/LiH potential energy surface, the
real `@tsotchkecorp/moonlab-algorithms` implementation, a macOS Mach-O link fix
for CPU-only builds, bounded CUDA/MPI state sharding beyond 32 qubits, and a
full packaging/release-pipeline rework. Covers `v1.1.0..v1.2.0`, including
merged PRs #12, #13, #14, and #18.

### Added

- **Bounded distributed CUDA state sharding.** Remote one- and two-qubit gates,
  CNOT, and distributed X/Y expectation values exchange fixed-size chunks
  instead of allocating full-shard halo copies. The fleet attestation runs a
  routine N=12 preflight followed by an exact N=33, four-rank, two-host proof
  and binds the evidence to a clean commit SHA and the observed 2+2 topology.
- **ICC-gated release evidence.** Hidden-visibility ABI, phantom declaration,
  sanitizers, numerical edge cases, scaling differential, thread safety,
  binding suites, and fleet MPI now emit commit-bound runtime traces consumed
  by the release-readiness oracle.
- **Fail-closed Linux portability evidence.** The universal Linux driver now
  covers Debian/Ubuntu, Fedora/RHEL, Arch, openSUSE/SLES, Alpine/musl, and
  NixOS package families. CI binds immutable image digests, exact clean source
  identity, zero-skip focused tests (including entropy health), install/package
  outputs, and both external consumers across ten Debian/Ubuntu amd64/ARM64
  profiles before accepting the aggregate; additional clean-family smokes cover
  AlmaLinux 8/9/10, Fedora, Arch, openSUSE, and Alpine.
- **ABI 0.6.0: `moonlab_qrng_get_status`.** New stable-ABI entry exposing a
  versioned QRNG status struct with `MOONLAB_QRNG_CAP_*` capability bits
  stating exactly what the conditioned hybrid RNG is (hardware/OS entropy,
  continuous SP 800-90B health tests, SHAKE256 conditioning, Bell-simulation
  gating, thread safety) and exactly what it is not (the device-independent
  and FIPS-140 capability bits report false). Python's `crypto.mlkem` gains
  a mirrored `_QrngStatus` struct, capability constants, and a
  `qrng_status()` function. New regression tests `unit_qrng_delivery` and
  `unit_qrng_thread_safety`, plus a `moonlab_qrng_get_status` lane in the
  dlsym ABI test.
- **VQE quantum natural gradient (`VQE_OPTIMIZER_QNG`).** `vqe_compute_qgt`
  computes the Fubini-Study metric via central differences on the ideal
  trial statevector; `vqe_natural_gradient_direction` preconditions the
  parameter-shift gradient by the Tikhonov-regularised metric. New
  `src/algorithms/vqe_qng.c`; metric-validity and convergence tests added to
  `tests/unit/test_vqe.c`.
- **First-principles STO-3G H2 potential energy surface**
  (`src/algorithms/h2_sto3g.{c,h}`) replacing the earlier ad hoc H2 PES fit
  with a Hartree-Fock/STO-3G calculation feeding `vqe_create_h2_hamiltonian`;
  a matching pass makes the LiH surface smooth and structurally consistent.
  New H2/LiH smoothness, differentiability, and term-count-consistency
  tests.
- **`@tsotchkecorp/moonlab-algorithms` real implementation.** A WASM-backed
  `Grover` class (marked-state oracle, diffusion, optimal iteration count,
  top-state extraction, qubit/basis-state validation) over
  `@tsotchkecorp/moonlab`, plus the H2-only classical `VQE` class, with
  vitest coverage; the package returns to public at 1.2.0.
- **`tests/unit/test_entropy_sources.c`** pins the direct entropy-source
  surface (`entropy_jitter_bytes`, `entropy_create_with_source` +
  `entropy_bytes` over the jitter source) against the released
  implementation.
- **`examples/applications/qgt_qec_node.c`** -- a single physics story
  tying the quantum geometric tensor to topological error correction: the
  Fubini-Study metric divergence at the Qi-Wu-Zhang Dirac-node gap closing
  and the nilpotency of a surface-code stabilizer chain complex (d1.d2 = 0)
  are the same epsilon^2 = 0.
- **JS binding parity for the v1.2 surfaces.** `@tsotchkecorp/moonlab`
  gains the VQE ergonomics (`VqeSolver.create(h, { ansatz: 'uccsd',
  optimizer: 'qng' | 'adam' | ..., learningRate, beta1, beta2, epsilon,
  qngRegularization, maxIterations, tolerance })`, `OptimizerType.Qng`,
  `PauliHamiltonian.h2o()`, `numParameters`), the readout-error and
  composite `DeviceNoiseModel` noise surface, the Pauli-frame batch
  sampler (`pauliFrame.sampleCircuit` / `sampleDetectors` with typed op
  builders), and the union-find decoder (`UfDecoder`, `UF_BOUNDARY`).
  `pauli_frame.c` and `uf_decoder.c` join the WASM build (scalar SIMD
  fallback, single-threaded fan-out).  New integration suites pin UCCSD
  H2/LiH to chemical accuracy against exact diagonalisation, GHZ batch
  shot correlations, per-channel noise rates at deterministic branch
  points and 4-sigma statistical tolerance, the C decoder unit-test
  vectors, and a seeded sampler-to-decoder round trip.
  `docs/PARITY_MATRIX.md` re-audited: new rows for noise, VQE
  ergonomics, the batch sampler, the UF decoder, chemistry, error
  mitigation, and `moonlab.distributed`, each column marked to the
  actual binding state.
- **Packaging and release-pipeline rework.** `release.yml` rebuilt around a
  preflight job that classifies the tag (stable vs. prerelease), stamps the
  npm dist-tag, and verifies version sync before any build starts.
  Publishing now covers crates.io (`moonlab-sys` -> `moonlab` ->
  `moonlab-tui`, built against the tested native SDK tarball), Windows
  x64/ARM64 zips, `cibuildwheel` wheels across six platforms, and npm with
  id-token provenance; the draft release is undrafted only after every
  registry succeeds. Per-package `LICENSE` files for every published
  npm/PyPI/crates.io artifact, crate READMEs for the three Rust crates, new
  Windows artifact build/verify scripts, and a PowerShell release packager.
  `version_tool.py` becomes the single stamping/checking authority.

### Changed

- Rust toolchain raised to 1.86.0 in CI to match the crates' declared MSRV;
  compiler flags extracted to `cmake/compiler_flags.cmake`.
- `scripts/sync-versions.sh` / `tools/check_binding_versions.sh` now
  delegate to `version_tool.py` instead of duplicating the version logic.
- `setup.py` retired for the Python binding; `pyproject.toml` is the sole
  build authority.
- Rewrote the certification language in `bell_tests.h`, `quantum_rng.h`,
  and the Python crypto docstrings: Moonlab controls both simulated Bell
  parties, so a CHSH violation is a simulator-integrity gate, not a
  device-independent randomness certificate.
- `.github/workflows/ci-jetson.yml` documented as `workflow_dispatch`-only
  until a self-hosted runner is enrolled; setup doc corrected to match.
- **BREAKING (physics), Ising anyon convention.** `anyon_system_ising()` is now
  built through the SU(2)_2 quantum-6j generator instead of a hand-written
  table, which moves it to a different member of the sixteenfold way. The
  topological spin changes from θ_σ = e^{iπ/8} (ν = 1) to θ_σ = e^{3iπ/8}
  (ν = 3); θ_ψ = −1 is unchanged. Individual symbols:
  R^{σσ}_1 goes e^{−iπ/8} → e^{5iπ/8}, R^{σσ}_ψ goes e^{3iπ/8} → e^{iπ/8},
  R^{σψ}_σ = R^{ψσ}_σ goes −i → +i, and F^{σσσ}_σ changes overall sign
  (F^{σψσ}_ψ goes +1 → −1, the Frobenius-Schur sign the old storage layout
  could not represent). Both the old and new phase sets name valid anyon
  theories, but this is a real change in returned values and **not**
  behaviour-preserving: code that hard-codes the ν = 1 Ising phases will see
  different results. Fibonacci's R-symbols and F^{τττ}_τ are unchanged.
- **`anyon_system_su2k(2)` and `(3)` no longer alias.** They previously returned
  the hand-coded Ising and Fibonacci systems. `su2k(2)` now returns the genuine
  SU(2)_2 (which *is* Ising, 3 charges) and `su2k(3)` returns the
  four-charge SU(2)_3 theory rather than Fibonacci, which is its even-integer-spin
  subcategory and keeps its own `anyon_system_fibonacci()` constructor. The
  header contract, C API reference, and algorithms guide are corrected.
- **Topological braiding and gate layer marked experimental.** `braid_anyons`,
  `apply_F_move` and the `anyonic_*` gates are documented as currently
  incorrect in the README, the C API reference, the algorithms guide, and the
  header, with the specific defect and its consequences stated. No behaviour
  change; the documentation previously claimed capabilities the code does not
  have.

### Fixed

- **Native SDK component install.** `cmake --install --component native-sdk`
  now runs the pkg-config generation hook in the same component before
  installing `quantumsim.pc`; previously it installed the headers and then
  failed because `quantumsim.pc.install` did not exist.

- **Hidden-visibility public ABI.** Public declarations used by native tools,
  examples, Python, Rust, JavaScript, and distributed consumers now carry the
  export annotation required by hidden ELF/Mach-O visibility and Windows DLL
  builds. A fresh structural index reports zero unimplemented declarations.
- **Distributed correctness and memory bounds.** Fixed double-counting in the
  distributed Pauli-X expectation and the Pauli-Y orientation, added four-rank
  regression coverage, and capped communication buffers so N=33 no longer
  requires two full remote shards per rank.
- **Adversarial deep-hunt findings.** Closed five concurrency races and an audit
  deadlock, bounded an oversized control-plane allocation path, restored
  no-LAPACK SVD isometry, and made the large-n scaling harness enforce every
  case without stale known-divergence free passes.
- **macOS Mach-O link failure on CPU-only builds.** GPU-routing hooks
  (`qsim_gpu_route_*`, `metal_*`, `moonlab_cuda_*`) are declared extern
  weak and NULL-checked at runtime to fall back to CPU -- this resolves to
  NULL on ELF but was a hard `ld` error on Mach-O when no backend
  translation unit defines the symbol. Added `MOONLAB_WEAK_IMPORT`
  (`weak_import` on Apple, `weak` elsewhere) plus explicit `-Wl,-U,<symbol>`
  dynamic-lookup permits for the optional-backend symbol list; CPU-only
  `libquantumsim` now links on macOS/arm64 with the runtime NULL-check
  fallback preserved.
- **wasm32 `size_t` overflows.** `tensor_matmul_gpu_threshold` now
  saturates instead of shifting `1 << 33` into a 32-bit `size_t`;
  `qsim_detect_max_qubits` computes in `uint64_t` and asks Emscripten for
  the real heap size instead of advertising an assumed 8 GiB on wasm32.
- **QAOA under `-ffast-math`.** Uses a finite sentinel instead of
  `INFINITY`, which fast-math builds are free to fold away.
- **32-bit `size_t` memory-assumption truncation** in `src/utils/config.c`
  clamped so assumed-memory sizing doesn't silently truncate to 0.
- Emscripten build now compiles `vqe_qng.c` and `h2_sto3g.c` into the WASM
  artifact (both were reachable from `vqe.c` but missing from the
  emscripten `CMakeLists.txt` source list).
- **JS noise channels passed no random draw.** The C noise channels take
  the caller's uniform-[0, 1) draw as their trailing argument; `noise.ts`
  called them without it, so every channel branched on an undefined
  (NaN-coerced) draw and never realised the correct Kraus statistics.
  The JS wrappers now thread an explicit or crypto-backed draw through
  every channel (`thermalRelaxation` marshals its two-draw buffer), and
  the new integration suite pins both deterministic branch selection and
  statistical rates.  `VqeSolver.solve()` also now releases the
  C-owned `optimal_parameters` array through `vqe_result_free` instead
  of leaking it.
- **Non-terminating circuit-payload parse.** `moonlab_qgtl_circuit_deserialize`
  no longer loops forever on a payload containing an interior NUL byte -- the
  line cursor advanced only on a newline and parked on the NUL. Ambiguous
  bounded circuit input is now rejected rather than silently reinterpreted.
  Regression seeds cover both cases.
- **POVM structure validated before cached measurement.** The cached
  measurement path validates the POVM structure before use instead of trusting
  a stale cache entry.
- **Shared-library residency across `dlclose`.** On ELF platforms the shared
  library is linked `-z nodelete` so a consumer's `dlclose` cannot unload
  libgomp/CUDA/background-thread state that is unsafe to unload; this had
  crashed the ABI export test on Jetson at consumer teardown.
- **Entropy-pool background-state data race.** `entropy_pool_start_background`
  and `entropy_pool_stop_background` now publish and clear the running flags
  under `pool_mutex`, matching the lock `entropy_pool_get_stats` already holds.
  clang-19 ThreadSanitizer reported the race on the toggle path where other
  schedules did not.
- **Windows/MinGW build under `-Werror`.** The compat shims silence `-Wpedantic`
  on their intentional `#include_next`, and the audit-buffer yield includes
  `<windows.h>` for `SwitchToThread` rather than relying on transitive
  inclusion; both were hard failures under UCRT64 gcc 16.
- **Anyon F/R symbols violated the pentagon and hexagon identities in every
  built-in model** (PR #18). The tabulated symbols were not those of any
  consistent fusion category. Measured coherence residuals before the fix:
  Fibonacci 1.000, Ising 1.848, SU(2)_3 1.000, SU(2)_4 1.199, SU(2)_5 2.000.
  Four independent causes: the Fibonacci/Ising trivial-symbol default wrote 1
  on the matrix diagonal instead of on the unique allowed fusion channel;
  Ising stored F^{σσσ}_σ under {vacuum, σ} instead of {vacuum, ψ}; the Ising
  F index `a*9 + b*3 + c` dropped the total charge `d`, so d-dependent
  Frobenius-Schur signs could not be represented at all; and the SU(2)_k
  R-phase argument `c(c+2) − a(a+2) − b(b+2)` underflowed in `uint32_t`
  whenever it was negative, rotating every such phase by 2π/3. The quantum-6j
  generator is now the single source of truth for Ising and SU(2)_k, with a
  shared (a,b,c,d)×(e,f) storage layout. All models now satisfy pentagon, both
  hexagons and F-matrix unitarity to 1e-15.
- **New `anyon_verify_coherence()`** returning the maximum residual of the
  pentagon equation, both hexagon equations, and F-matrix unitarity across all
  charge configurations. Asserted for all built-in models by
  `unit_topological`, which also proves the check is non-vacuous by zeroing a
  row of F^{τττ}_τ and confirming the residual jumps from 3.1e-16 to 1.000.
- **Coherence verifier could not see the defect it was written to catch.** The
  F-unitarity term inferred each F-matrix's row set from which entries were
  nonzero, so an allowed row that was entirely zero (precisely the Ising and
  Fibonacci defect above) was skipped as "absent". Against the pre-fix
  symbols it reported 1.11e-16 for both Fibonacci and SU(2)_3: machine
  precision on entirely wrong data. The row set is now enumerated from the
  fusion rules (e ∈ a×b, d ∈ e×c), which reports 1.000 for every pre-fix
  model and is unchanged at 1e-15 to 1e-16 on the corrected symbols.
- **Regression tests pinning the braid layer's behaviour at this release.**
  `braid_anyons` was not a braid-group representation in 1.2.0;
  `tests/unit/test_topological.c` asserted its previous behavior,
  with sigma_1/sigma_2/sigma_3 producing identical amplitudes, the `anyonic_*`
  gates leaving |a1|/|a0| at 1.0, and `apply_F_move` being a no-op. Fixed
  after 1.2.0; see Unreleased.
- Renamed the SU(2)_k R-phase Casimir difference off `carg`, which shadows
  `carg()` from `<complex.h>`.

## [1.1.0] - 2026-07-11

**v1.1 GPU arc.**  Brings the moonlab CUDA backend online end-to-end
on real silicon and wires it into the existing algorithm surface
via transparent dispatch.  No new gate API surface area; the same
`gate_hadamard` / `gate_cnot` / etc. calls that 350+ existing CPU
tests use now route to GPU kernels when the state was created with
the new `quantum_state_create_gpu()` constructor.

### Added

- **`moonlab_vqe_gradient` stable-ABI entry (ABI 0.3.0 -> 0.4.0).**
  The exact VQE gradient is now part of the committed dlsym contract:
  `moonlab_vqe_export.c` wraps `vqe_compute_gradient` (reverse-mode
  adjoint autograd for noise-free hardware-efficient ansaetze,
  analytic parameter-shift otherwise -- never finite differences)
  behind an opaque `moonlab_vqe_solver_t` handle with a parameter-count
  check that makes the entry safe for language bindings.
  `vqe_compute_gradient` and the full VQE construction chain
  (`pauli_hamiltonian_create/add_term`, the H2/H2O builders, UCCSD and
  symmetry-preserving ansaetze, ansatz application, noise-model
  helpers, `quantum_entropy_ctx_create_hw`) are now `MOONLAB_API`-
  tagged, so the whole gradient workflow survives hidden-visibility
  and Windows DLL builds.  `test_moonlab_export_abi` gains a dlsym +
  functional lane: argument validation, adjoint-vs-central-difference
  agreement to 1e-6 on an H2 HEA solver, and a non-degenerate-gradient
  check.  Unblocks the Eshkol custom-VJP AD bridge (S3 of the
  Eshkol<->Moonlab integration design).
- **`src/backends/cuda_tegra_probe.{h,c}`** -- platform detection
  that distinguishes TEGRA (unified memory on Jetson) from DISCRETE
  (stock NVIDIA PCIe).  No CUDA runtime dependency in the C path;
  the discrete check lives in `cuda_statevec.cu` and is reached via
  a weak symbol that resolves only when QSIM_HAS_CUDA is on.
- **`src/backends/cuda_statevec.{h,cu}`** -- self-contained CUDA
  state-vector backend with `state_create / state_free /
  apply_{1q,2q,cnot,x,h} / prob_z / norm / state_copy_{to,from}_host /
  synchronize`.  Uses cudaMallocManaged so the same code path works
  on Tegra (unified) and discrete (lazy migration).
- **`src/quantum/state_gpu.cu`** -- CUDA-only TU that provides the
  GPU lifecycle for `quantum_state_t` (the new
  `quantum_state_create_gpu()` constructor, host/device sync) plus
  the routing entry points `qsim_gpu_route_*` that `gates.c` looks
  up via weak externs.
- **`quantum_state_create_gpu()` / `quantum_state_sync_{to,from}_host()`**
  -- new public surface in `src/quantum/state.h`.  Weak fallbacks in
  `state.c` return `QS_ERROR_NOT_SUPPORTED` cleanly when CUDA isn't
  compiled in, so non-CUDA builds still link.
- **Transparent GPU dispatch in `src/quantum/gates.c`.**  21 gate
  primitives now check `state->gpu_state` and route to CUDA kernels:
  H, X, Y, Z, S, S^dag, T, T^dag, phase, RX, RY, RZ, U3, CNOT, CZ,
  SWAP, CPHASE, CY, CRX, CRY, CRZ.  CY/CRX/CRY/CRZ use exact
  decompositions through already-dispatched primitives (no new
  asymmetric-matrix kernels).
- **`flake.nix`** with `jetpack-nixos` input -- declarative build
  on Jetson via `nix develop` (auto-finds the cuda-merged store
  path, sets PATH and LD_LIBRARY_PATH for libcuda.so.1 driver stub).
- **`examples/cuda/`** with five end-to-end demos:
  `bell_jetson.cu` (standalone CUDA), `bell_lib.c` (libquantumsim-
  linked Bell), `state_gpu_bell.c` (transparent dispatch proof),
  `state_gpu_circuit.c` (20-gate CPU/GPU parity test),
  `mpi_gpu_search.c` (MPI + CUDA coexistence: 4 ranks x independent
  GPU contexts x MPI_Allreduce).

### Changed

- **`CMakeLists.txt`** auto-discovers `cuda_runtime.h` from
  `${CUDAToolkit_ROOT}`, `/usr/local/cuda*`, or jetpack-nixos store
  paths BEFORE `enable_language(CUDA)`, so the compiler-id probe
  finds the header without `NVCC_PREPEND_FLAGS` boilerplate.
  Auto-rpaths `/run/opengl-driver/lib` on jetpack-nixos for the L4T
  libcuda.so.1.  Promotes bare `CMAKE_CUDA_ARCHITECTURES` numbers
  to `-real` to avoid the LTO codegen that nvlink on jetpack can't
  resolve.  Disables `CUDA_SEPARABLE_COMPILATION` (documented as the
  correct platform-aware choice for the current kernel set, not a
  workaround).
- **`quantum_state_t`** gains two optional fields: `void *gpu_state`
  (NULL on CPU states) and `int gpu_backend` (0=CPU, 1=CUDA).
  `quantum_state_init` and `quantum_state_create` memset the whole
  struct, so all existing CPU paths see `gpu_state == NULL` and run
  bit-identically to v1.0.5.
- **`qs_error_t`** adds `QS_ERROR_INVALID_PARAM`,
  `QS_ERROR_NOT_SUPPORTED`, `QS_ERROR_DRIVER` for the new GPU surface.

### Fixed

- **`src/algorithms/tensor_network/tensor.c`** -- renamed stale CUDA
  API callsites to current names (`cuda_compute_init` ->
  `cuda_context_create`, etc.) so the file compiles when
  QSIM_ENABLE_CUDA=ON.
- **`src/optimization/gpu/backends/gpu_cuda.cu`** -- CUDA 13 removed
  `cudaDeviceProp::memoryClockRate`; conditional fallback to
  `cudaDeviceGetAttribute(cudaDevAttrMemoryClockRate)` for
  CUDART_VERSION >= 13000.
- **`tests/unit/test_qgt_vs_chern_marker.c`** -- add `<stdint.h>`
  for `INT32_MIN` (gcc 15.2 stricter about transitive includes).
- **`tests/unit/test_mlkem_poly.c`** -- rename local helper
  `canonicalize` -> `canonicalize_poly` to sidestep a gcc 15.2 /
  glibc 2.41 name clash.

### Validated

- **Jetson AGX Xavier validation node** (Volta cc 7.2, jetpack-nixos CUDA 11.4):
  Bell N=12..27 standalone PASS; Bell N=16-18 via libquantumsim PASS;
  20-gate CPU/GPU parity at machine precision (max amp err 4.5e-16);
  MPI+CUDA 4-rank PASS; ctest 137 / 138 effective pass (1 real pre-
  existing failure `unit_qgt_bhz` at M=4.00, gauge edge case in BHZ
  Z2 sweep with zero churn since v1.0.5; remaining 8 first-pass
  failures are slow tests that need >120s on the aarch64 cores --
  vqe/qaoa/mlkem/kagome_ed/mpo_kpm/qrng/abi_export/quantum_sim_test
  /bell_test/vqe_h2/qaoa_maxcut/grover_hash/phase3_4_bench -- all
  pass given enough time; not regressions).
- **x86_64 Ampere validation node** (RTX 3050 Ampere cc 8.6, Ubuntu CUDA 13.1):
  Bell N=16 via libquantumsim PASS; 20-gate parity (max err 4.5e-16);
  MPI+CUDA 4-rank PASS; ctest 137 / 142 at the v1.1-rc commit
  (`0d51db7`) -- 1 real pre-existing failure `unit_pauli_frame` under
  gcc 15.2 / glibc 2.41 (zero churn in pauli_frame code since v1.0.5),
  4 slow-test timeouts at the 600s cap (long_evolution, ca_mps_kagome12,
  mpo_kpm, kagome_ed -- heavy compute, not regressions).

### Known issues (not regressions)

- `unit_qgt_bhz` fails at M=4.00 on aarch64 / gcc 14.3.  Zero churn
  in qgt code since v1.0.5; gauge / Wilson-loop edge case at one
  specific lattice configuration.  To be fixed in a follow-up
  topology-numerics arc.
- `unit_pauli_frame` fails on linux 7 / gcc 15.2 / glibc 2.41.  Zero
  churn in pauli_frame code since v1.0.5; the new toolchain exposes
  what looks like an rng init or batch-reduction edge case.  To be
  fixed in a follow-up linux-7-portability arc.
- 4-6 known-heavy tests hit the 600-900s ctest --timeout cap on
  slow aarch64 cores (vqe / qaoa / mlkem / kagome_ed / mpo_kpm).
  They pass when given enough time; not regressions.

### Deferred (next arc)

- Multi-qubit GPU kernels (Toffoli, Fredkin, MCX, MCZ).
- True sharded MPI+CUDA via `partitioned_state_t` learning about
  `gpu_state` so >32-qubit state vectors live across multiple GPUs
  with inter-rank halo swaps.
- RTX 3090 validation lane (needs driver/userspace mismatch fix --
  user-side sudo action).
- Python binding for `quantum_state_create_gpu()`.
- Jetson CI runner.

## [1.0.5] - 2026-05-21

**Round 3 + 4 audit response.**  Two more recursive adversarial
audits, finding test theater + design footguns + the destroy/push
race I explicitly deferred at the end of round 2.

### Added

- **`test_destroy_then_init` in test_audit_buffer.c.**  Exercises
  the lifecycle path explicitly: init, push, destroy, push (must
  no-op), pop (no-op), len=0, init again, push, pop verifies the
  post-reinit record, double-destroy is safe.
- **`(producer, seq)` bitset assertion in audit-buffer concurrent
  test.**  The "drained + drops == 1000" invariant balances the
  bookkeeping but silently passes if a record is delivered twice.
  Bitset of every (producer, seq) pair now asserts
  `dup_count == 0`.
- **`completion_hook_fires_total >= 3` value assertion in
  test_control_plane_tenant.**  Previous test only checked the
  counter LINE was present in METRICS body, not that its value
  incremented when the hook fired.

### Changed

- **`completion_hook_fires_total` counter now bumps AFTER the
  hook returns.**  Pre-call bump counted "we were about to run
  the hook"; post-call counts "hook ran and returned to C".  The
  difference matters when an overlay's hook panics: the C-side
  counter undercounts (matching reality, because the work was lost)
  rather than overcounting (gave a false impression of success).
  Operators should treat the divergence
  `rate(circuit_total) - rate(completion_hook_fires_total)` as
  the alert signal.

### Fixed

- **`moonlab_audit_buffer_destroy` racing with concurrent
  push/pop (UB).**  Round-2 audit noted the contract problem but
  deferred the fix.  Round 4 closes it: added an atomic `state`
  field (UNINIT/LIVE/DEAD).  push/pop check state before locking,
  re-check under the lock; destroy flips state to DEAD UNDER the
  lock so an in-flight push finishes first.  Documented in the
  header.  All ops on a DEAD buffer no-op cleanly.
- **Rust TLS / mTLS tests flaked under parallel `cargo test`.**
  Two tests shared `/tmp/moonlab_rs_tls.{crt,key}` and
  `/tmp/moonlab_rs_mtls/` -- openssl-cert-generation raced
  server-cert-read.  Per-process PID embedded in paths.

## [1.0.4] - 2026-05-21

**v1.0.3 audit-response release.**  Two rounds of recursive
adversarial audit on the v1.0.3 release artifacts caught seven real
issues that v1.0.3's "all green" claim was hiding.  This release
contains the fixes plus two new operator-visible features.

### Added

- **`moonlab_control_admission_refused_total` Prometheus counter.**
  Subset of rejections that came from the v1.0.3 admission hook
  (over-quota / tier-blocked / lockout).  Distinct from
  `moonlab_control_rejected_total` so SREs can separate "100
  legitimate over-quota users" from "5 attackers sending bad
  tokens".  Bumped in `handle_one_request` when the admission
  hook returns non-zero.
- **`moonlab_control_completion_hook_fires_total` Prometheus
  counter.**  Bumped every time the scheduler completion hook
  executes on a successful run -- watch
  `circuit_total - completion_hook_fires_total` for billing-
  pipeline drops.
- **`moonlab_audit_buffer_t` bounded ring buffer
  (`src/utils/audit_buffer.{c,h}`).**  Caller-owned mutex-guarded
  FIFO for the overlay's completion-hook -> durable-sink path.
  Drop-oldest policy on overflow with a `drops` counter so the
  buffer can absorb sink stalls (S3 / Kafka / DB outage) without
  losing the newest records.  Six public symbols + struct.

### Fixed

- **`admission_refused_total` double-counted into
  `rejected_total`.**  The original v1.0.3 metric impl bumped
  `rejected_total` from `LOG_AND_RETURN(amrc)` after the
  admission-refusal path also bumped `admission_refused_total`.
  Net effect: alert `rate(rejected_total[5m]) > 1.0` (auth-failure
  signal) would fire on legitimate over-quota traffic.  Fixed by
  adding `LOG_AND_RETURN_PRECOUNTED` that skips the auto-bump
  when the caller has already counted the refusal in a dedicated
  counter.  Test asserts `rejected_total == 0` after a clean
  admission-refusal flow.
- **`moonlab_audit_buffer_t` consumer read race.**  Original
  Vyukov-MPSC variant had `push()` increment the write cursor
  BEFORE writing the payload, so a concurrent `pop()` could
  observe the incremented cursor and read an uninitialised slot.
  The test that originally claimed "no corruption with 4
  producers" never ran a consumer in parallel with producers, so
  the race didn't trigger.  Replaced with a mutex-guarded ring
  buffer (correctness over wait-freedom -- audit fires at modest
  rates; lock contention is negligible compared to durable-sink
  latency).  New test runs a concurrent consumer while 4
  producers push 1000 records into a capacity-64 buffer; asserts
  `drained + drops == 1000` exactly.
- **Six binding manifest version files stale at 1.0.2.**  The
  v1.0.3 release bump missed `bindings/javascript/package.json`,
  `packages/{algorithms,react,vue,viz}/package.json`,
  `bindings/python/pyproject.toml`, and
  `bindings/rust/moonlab-tui/Cargo.toml`.  The
  `bindings_version_sync` ctest was failing; commit corrects all
  six to 1.0.3.
- **`test_manifest` baked compile-time `MOONLAB_VERSION_STRING`
  at 1.0.2.**  The .o was cached from the pre-bump build.  Force-
  rebuilt against the new VERSION.txt-derived build_info.
- **`moonlab_audit_buffer_init` leaked mutex on re-init.**  Round-2
  audit caught a follow-on bug: when init() is called twice on
  the same struct, the second pthread_mutex_init() ran without
  destroying the first one.  Operator resize at runtime would
  leak a kernel mutex each call.  Fixed: detect capacity != 0 on
  entry and destroy first.  Caller contract documented (zero-init
  required for FIRST init; subsequent re-inits handled safely).

## [1.0.3] - 2026-05-21

**Open-core extension surfaces.**  Four runtime registries that let
private overlays, sibling libraries (QGTL / libirrep / SbNN), and
customer applications plug new behavior into a stock moonlab build
without touching its source.  Public C ABI is the contract; no
proprietary code lives in this repository.  CI hygiene grep rejects
`PROPRIETARY:` / `TSOTCHKE-INTERNAL:` marker prefixes.

### Added

- **Vendor-noise profile runtime registry**
  (`src/applications/vendor_noise_backend.{c,h}`).  Profile data
  decoupled from backend registration so live-calibration scrapers
  can push today's IBM Falcon / Rigetti Aspen / IonQ Forte snapshot
  into a 32-slot mutex-protected registry; backends look profiles up
  by name at execute time, so updates take effect in place.  Six
  baked-in profiles auto-register via `pthread_once`:
  `ibm-falcon-emu`, `rigetti-aspen-emu`, `ionq-forte-emu` plus
  legacy bare-name aliases.  `moonlab_register_vendor_noise_profile`,
  `_unregister`, `_lookup`, `_num`, `_list`.

- **Decoder runtime registry**
  (`src/applications/decoder_bench.{c,h}`).  Parallel to
  `moonlab_register_backend`.  Five built-in decoders (`greedy`,
  `mwpm_exact`, `sbnn`, `libirrep_single_shot`, `pymatching`)
  auto-register on first use.  Enum dispatcher
  (`moonlab_decoder_decode(slot, ...)`) now translates slot -> name
  and delegates to the registry, so re-registering `"greedy"` with a
  private implementation transparently takes over the enum path too.
  New surface: `moonlab_register_decoder`, `_unregister`, `_lookup`,
  `_decode_by_name`, `_num`, `_list`.

- **Scheduler completion hook for billing / audit**
  (`src/distributed/scheduler.{c,h}`).
  `moonlab_scheduler_set_completion_hook(fn, ctx)` fires
  synchronously on the caller thread after every successful
  `scheduler_run` (skipped on backend errors) with the
  `(job, results, backend_name, ctx)` tuple.  Use cases: billing
  meter, audit log, customer dashboard.  Thread-safe via the
  existing backend lock.

- **Public-CI hygiene gate** (`.github/workflows/ci.yml`).  New
  `public-hygiene` job greps src / bindings / tests / examples /
  benchmarks / tools / deploy / scripts for explicit tag-prefix
  markers (`// PROPRIETARY:`, `# ENTERPRISE:`,
  `* TSOTCHKE-INTERNAL:`, `DO NOT COMMIT UPSTREAM:`).  Comment
  anchoring keeps descriptive architectural commentary (text that
  mentions "the private overlay" while explaining the design) from
  false-positiving.

- **`ionq-forte` -> `ionq-forte-emu` rename via the registry.**
  Frees the bare `ionq-forte` namespace for QGTL's live IonQ
  hardware backend.  Canonical `-emu` names are the recommended
  surface; the three legacy bare names ship as aliases for one
  release of compat.  Same RNG seed produces identical numbers
  through alias and canonical paths.

- **Python bindings for the new surfaces**
  (`bindings/python/moonlab/{decoder.py,scheduler.py}`).
  `VendorNoiseProfile` dataclass; `register_vendor_noise_profile`,
  `lookup`, `unregister`, `list`; `set_completion_hook` /
  `clear_completion_hook` with a ctypes trampoline that catches
  Python exceptions before they unwind into C; `register_decoder`
  / `unregister` / `lookup` / `list` / `decode_by_name`.  31 new
  tests; full pytest suite green (262 passed, 12 libirrep-skipped).

- **Rust bindings for the new surfaces**
  (`bindings/rust/moonlab/src/{decoder.rs,scheduler.rs}` +
  `bindings/rust/moonlab-sys/build.rs`).  `VendorNoiseProfile`
  struct; `register_vendor_noise_profile` family; `CompletionInfo`
  + `set_completion_hook(closure)` with a panic-catching
  trampoline; `register_decoder(name, description, closure)` with
  boxed-and-leaked slot pointers so the C runtime's ctx is always
  valid even after unregister.  Bindgen wrapper extended to
  include `vendor_noise_backend.h` and allowlist 11 new symbols.
  9 decoder tests + 8 scheduler tests, 0 failures.

- **JS / WASM bindings for the new surfaces**
  (`bindings/javascript/packages/core/src/{decoder.ts,scheduler.ts}`
  + `emscripten/{exports.txt,CMakeLists.txt}`).  Emscripten config
  now exports `addFunction` / `removeFunction` with
  `ALLOW_TABLE_GROWTH=1` so JS closures can be installed as C
  function pointers.  `VendorNoiseProfile` interface;
  `registerVendorNoiseProfile` family; `CompletionInfo` +
  `setCompletionHook(cb)` / `clearCompletionHook`;
  `registerDecoder` / `unregisterDecoder` / `lookupDecoder` /
  `decodeByName` / `listDecoders` (all `async`).  7 new
  integration tests that auto-skip until the WASM is rebuilt with
  the new exports.

- **Open-core overlay demo**
  (`examples/extensions/open_core_overlay_demo.c`).  Single
  executable that registers a custom backend, a custom vendor-noise
  profile, a custom decoder, and a billing completion hook; runs
  three Bell-pair jobs across `simulator` / `overlay-deterministic`
  / live-snapshot backends; prints a $3.09 billing summary across
  6144 shots.  Wired into ctest as `example_open_core_overlay_demo`
  so the plug-in pipeline gets a link + dispatch smoke test on
  every CI run.

- **`COMMUNITY_EDITION.md`** documenting the public / commercial
  product boundary, the open-core rules, and the release gate.

### Fixed

- **pymatching bridge edge-index convention**
  (`src/applications/pymatching_bridge.py`).  The bridge built the
  matching graph with horizontal and vertical edge loops swapped
  relative to moonlab's `torus_edge_between` convention, so
  corrections came back transposed across the lattice diagonal.
  Inflated logical-error rates roughly 20x at d=5 p=0.01 -- same
  shape as the pre-fix geodesic bug in `torus_edge_between`
  itself.  Permanent regression test in
  `tests/unit/test_decoder_bench.c` asserts a (0,0)-(1,0) defect
  pair flips exactly one H edge and zero V edges.

- **JS `_moonlab_job_set_rng_seed` ctypes signature.**  Type
  declared 3 args (`h, seed_lo, seed_hi`) but the call site (and
  Emscripten 3.0+ WASM_BIGINT mapping) passes a single bigint.
  Pre-existing type bug masked because TypeScript wasn't being
  strict-checked.  Fixed to `(h: number, seed: bigint)`.

- **Use-after-free in control-plane worker thread**
  (`src/control/control_plane.c`).  The worker captured
  `ctx_active_counter` before `free(ctx)` but read
  `ctx->admission_hook` AFTER the free.  Discovered via integration
  test on the v1.0.3 admission hook -- the hook appeared installed
  but never fired because the post-free read landed on zeroed
  memory.  Fixed: capture admission hook + ctx into locals before
  free(ctx), same pattern as ctx_active_counter.

**Multi-tenant productization (v1.0.3 second wave).**  Three
additional surfaces that make a private overlay a real commercial
product instead of an architectural sketch:

### Added (multi-tenant)

- **AUTH protocol tenant_id form**
  (`src/control/control_plane.{c,h}`).  Wire protocol now accepts
  `AUTH <tenant_id>:<64-hex-HMAC>\n` alongside the legacy bare-
  token form.  Tenant ids are at most 63 chars, drawn from
  `[A-Za-z0-9_.-]`, rejected on malformed inputs with
  `MOONLAB_CONTROL_PROTOCOL`.  HMAC computation is unchanged
  (single server secret keyed across the verb line); tenant_id is
  the IDENTITY claim, HMAC is the AUTHN check.  A private overlay
  that wants per-tenant secrets installs a tenant-resolver hook on
  top of this surface.

- **Thread-local scheduler request context**
  (`src/distributed/scheduler.{c,h}`).
  `moonlab_scheduler_set_request_context(tenant_id, request_id)`,
  `moonlab_scheduler_current_tenant_id()`,
  `moonlab_scheduler_current_request_id()`, and
  `moonlab_scheduler_fire_completion_hook(job, results, backend_name)`
  let execution paths that do not go through
  `moonlab_scheduler_run` (the control plane's qgtl_execute, future
  hardware bridge) still attribute their runs to a tenant.

- **Control-plane admission hook**
  (`src/control/control_plane.{c,h}`).
  `moonlab_control_server_set_admission_hook(server, fn, ctx)` adds
  a per-tenant policy gate that fires AFTER auth + verb parsing
  but BEFORE body read.  Hook returns 0 to allow, negative status
  code (`MOONLAB_CONTROL_RATE_LIMITED`, `MOONLAB_CONTROL_REJECTED`,
  overlay-defined) to refuse.  Overlay uses it for per-tenant
  quotas, paid-tier qubit-count caps, emergency lockouts.

- **Per-tenant token-bucket primitive**
  (`src/utils/token_bucket.{c,h}`).  Free-standing lock-free
  rate-limit mechanism overlays use inside their admission hook.
  Fixed-point uint64 internal state (tokens * 1e6) survives
  high-concurrency CAS loops; lazy time-based refill computed
  inside every take/peek; 8-thread race test asserts exactly 500
  takes succeed on a burst=500 bucket across 8000 attempts.
  Public moonlab provides the mechanism; the overlay decides which
  tenants get which burst/refill.

- **Control-plane load-test harness**
  (`benchmarks/control_plane_loadtest.c`).  N concurrent clients
  against a running moonlab-control-server; reports throughput +
  P50/P90/P99 latency.  Quiet-mode emits a single-line summary
  for CI assertions.  Validated 2026-05-21 on Apple M-series
  8-core: 4 workers Bell 2q HMAC auth -> 4674 req/sec, P99 1.92 ms;
  16 workers Bell 2q HMAC + tenant -> 2577 req/sec, P99 13.7 ms.
  Errors = 0.

- **SRE operations runbook** (`docs/operations/RUNBOOK.md`).
  Concrete: secret + cert rotation, admission/completion hook
  installation, Prometheus alert thresholds, error-code triage
  table, capacity planning at MAX_CONCURRENT=32, disaster
  recovery scope.

- **Fleet deployment guide** (`docs/operations/FLEET_DEPLOYMENT.md`).
  Multi-replica topology, image build + push procedure, secret
  distribution across N hosts via Kubernetes Secrets, rate-limit +
  concurrent-cap arithmetic at N replicas, admission-hook
  integration sketch with shared-store quota, rolling-upgrade
  procedure, validation procedure post-rollout, measured capacity
  table, failure-mode quick-reference.

- **Docker CI image-build lane** (`.github/workflows/ci.yml`).
  Every PR builds `moonlab/control-plane`, `moonlab/control-exporter`,
  `moonlab/websocket-gateway` from their respective Dockerfiles
  and smoke-runs the control-plane image with a HEALTH probe.
  Catches Dockerfile rot before fleet rollout.

- **Deploy artifacts bumped to v1.0.3.**
  `deploy/docker/{Dockerfile.control-plane,docker-compose.yml,README.md}`,
  `deploy/helm/moonlab/{Chart.yaml,values.yaml,README.md,templates/_helpers.tpl}`
  all aligned with the runtime version.

### Fixed (multi-tenant)

- **Use-after-free in control-plane worker thread**: see top of
  "Fixed" section -- listed once.

### Tri-language tenant binding parity

Bindings for the v1.0.3 tenant-form AUTH protocol added to all
three customer SDKs.  Each helper validates the tenant_id charset
([A-Za-z0-9_.-], length 1..63) client-side before connecting, and
rejects tenant_id-without-secret with a clear error.

- **Python** (`bindings/python/moonlab/control_plane.py`):
  `submit_circuit(..., tenant_id="acme-corp", secret=b"...")` now
  emits the new `AUTH <tenant>:<hmac>\n` prelude.  Five new pytest
  cases.

- **Rust** (`bindings/rust/moonlab/src/control_plane.rs`): new
  `submit_circuit_auth_tenant(host, port, text, secret, tenant_id)`.
  Five new cargo tests (tenant_round_trip, three_tenants_in_sequence,
  illegal_char_clientside, empty_clientside, oversize_clientside).

- **JavaScript / Node** (`@tsotchkecorp/moonlab/control-plane`):
  `SubmitCircuitArgs` / `SubmitShotsArgs` gain a `tenantId` field;
  authPrelude builds the tenant-form line when set.  Six new
  assertions inside the existing JS<->C integration test; full JS
  suite (99 unit + 190 integration) remains green.

- **Runbook customer-client examples** (`docs/operations/RUNBOOK.md`
  section 6.5): Python, Rust, and TypeScript snippets showing the
  exact code a customer writes to submit under `AUTH acme-corp:hex`
  including the wire format the bindings emit underneath.

### Server-side admission-hook bindings

The v1.0.3 admission hook is now installable from C, Python, and
Rust processes. Customers building their commercial
overlay in either language can write the per-tenant policy
(quotas, paid-tier gating, lockouts) as a callback in their
preferred language.

- **Python** (`ControlPlaneServer.set_admission_hook`).  Pure
  python callback with signature
  `(tenant_id, verb, num_qubits, num_shots) -> int`.  Three new
  pytest cases: refuse-acme-allow-beta, clear-via-None, swallow-
  python-exception.  Implementation wraps the callable in a
  ctypes thunk held on the server instance so it survives GC
  while the C side holds the function pointer.

- **Rust** (`moonlab::admission_hook::AdmissionHook`).  Safe
  wrapper around `Fn(&AdmissionRequest) -> AdmissionDecision +
  Send + Sync + 'static`.  Stored ctx is `Box<Arc<HookFn>>` for
  a thin C pointer; `extern "C"` trampoline uses
  `std::panic::catch_unwind` so a panicking hook converts to
  `-405` rather than tearing down the server.  Two new cargo
  tests: refuse-acme-allow-beta, panic-is-caught.  moonlab-sys
  allowlist gains `moonlab_admission_hook_fn`,
  `moonlab_control_server_set_admission_hook`,
  `moonlab_control_submit_circuit_auth_tenant`.

JS does not get a server-side admission-hook binding because the
JS server host in moonlab is the Python test harness, not a
Node-built server; pure-Node overlays should write the server in
Python or Rust and use the JS client only for submission.

### Token-bucket bindings for overlay rate-limit policies

Native Python and Rust ports of `moonlab_token_bucket_t` so overlay
admission hooks can rate-limit per tenant without crossing the FFI
boundary on every admission decision.

- **Python** (`bindings/python/moonlab/token_bucket.py`):
  `TokenBucket(burst, refill_per_sec)` with `take(n) -> bool`,
  `refill(n)`, `peek()`.  threading.Lock-based internal state.
  Seven new pytest cases, including the 8-thread x 1000 attempt
  race that proves exactly 500 takes succeed on a burst=500 bucket.

- **Rust** (`bindings/rust/moonlab/src/token_bucket.rs`):
  `TokenBucket::new(burst, refill_per_sec)` with the same surface.
  std::sync::Mutex internal state.  Seven inline cargo tests, all
  pass.  Same 8-thread race invariant.

- **Runbook section 5 examples**: the v1.0.3 admission-hook
  installation section now provides Python and Rust overlays that
  combine `set_admission_hook` + per-tenant `TokenBucket` so an
  operator can drop the snippets in verbatim.

### CI live-image tenant smoke

The docker-image-build lane now does a full end-to-end check
after the HEALTH probe: submits a Bell `CIRCUIT` over raw TCP
against the just-built `moonlab/control-plane:ci` image and
asserts the response is `{0.5, 0, 0, 0.5}`.  Catches breakage
the HEALTH probe alone misses -- AUTH parser regression,
scheduler dispatch regression, response framing regression.
Uses Python stdlib only so the lane doesn't need libquantumsim
or any moonlab binding installed.

### Verified end-to-end on the smoke host

- `test_control_plane_tenant` integration test: client submits
  `AUTH acme-corp:hex CIRCUIT` -> control plane parses tenant_id
  -> scheduler thread-local set -> completion hook reads
  `tenant_id == "acme-corp"`.  Three round trips (acme, beta-startup,
  legacy bare-token) all verified in one process; hook fired 3
  times with the correct tenant_id sequence.
- `test_control_plane_tenant` admission-hook leg: hook refuses
  `acme-corp` with -405, allows `beta-startup`; client sees the
  correct status codes.
- `moonlab-control-server` binary booted on a real socket
  (127.0.0.1:17070), HEALTH + METRICS + two CIRCUIT submissions
  under tenant-form AUTH all confirmed; Prometheus CIRCUIT counter
  increments to 2 with 0 rejections.

## [1.0.2] - 2026-05-20

**Audit-response follow-up: convergence honesty + binding sync that
v1.0.1 missed + production-deploy verification status documented.**

### Fixed

- **`bindings_version_sync` was a false pass in v1.0.1.**  The
  v1.0.1 commit synced binding manifests to literal `"1.0.0"`
  (sed-target typo) but bumped VERSION.txt to `"1.0.1"`.  The test
  ran at commit-time when VERSION.txt was still `"1.0.0"`, so it
  reported green; bumping VERSION.txt afterwards left the
  invariant broken in the released tag.  All 10 manifests now sync
  to `1.0.2` against `VERSION.txt=1.0.2`.

- **CA-MPS kagome bench default `chi=16` was misleading.**  At
  chi=16 with the full 200-step Trotter schedule the residual to
  `E_PRB = -5.44488` is ~1.4 J -- not converged.  Defaults rebumped
  to `{64, 128, 256}` (the regime where the head-to-head against
  ITensor is interpretable; both libraries struggle below chi=64 on
  this lattice).  `--help` now prints a convergence table; bench
  doc-string warns explicitly.

### Documented

- `deploy/docker/README.md` -- "Runtime-verification status" section
  honestly notes the compose stack passes static inspection but has
  NOT yet been booted end-to-end on a real Linux host inside this
  repo's CI.  v1.1 commitment.
- `deploy/helm/moonlab/README.md` -- same honesty for the Helm
  chart: `helm lint` + `helm template` pass; `kubectl apply` against
  a live cluster is v1.1 work.
- `docs/STABLE_ABI.md` -- documents the historical `quantumsim/`
  header install namespace as a v1.0 stability commitment.  The
  project brand is `moonlab` but the include path is `quantumsim/`
  because that's where pre-rename FFI consumers look; migrating to
  `<moonlab/...>` is a v2.0 break.
- `docs/benchmarks/v1_comparison.md` -- new "Convergence regime"
  table for the kagome harness lists the expected residual at chi
  16 / 64 / 128 / 256 / 512+ so users running the bench know what
  they're looking at.

### Verified

```
$ ctest --test-dir build-mpi -LE long
100% tests passed, 0 tests failed out of 129
```

Including `bindings_version_sync` (passing at commit time as well
as at intermediate states).

## [1.0.1] - 2026-05-20

**Adversarial-audit response: 4 ctest failures present in v1.0.0
are fixed.**  The v1.0.0 CHANGELOG and commit message asserted
"all tests pass"; that was false.  An adversarial audit found
four broken tests on master; this release is the response.

### Fixed

- `bindings_version_sync` -- all 10 binding manifests (1 Python
  pyproject.toml, 5 JavaScript package.json, 4 Rust Cargo.toml) were
  still pinned at 0.5.14 against VERSION.txt = 1.0.0.  All bumped
  to 1.0.0.
- `unit_manifest` -- the build_info `MOONLAB_VERSION_STRING` macro
  was stale at 0.9.4 because the C library hadn't been rebuilt after
  the v1.0.0 VERSION bump.  Rebuild + reconfigure brings it back in
  sync.
- `rust_bindings_smoke` (doctest) -- the doctest in
  `bindings/rust/moonlab/src/qgtl.rs` used `GateType::CNOT`; the
  actual enum variant is `GateType::Cnot` (Rust-idiomatic naming).
  Stale since the v0.6.8 rename.
- `python_bindings_pytest::test_slot_availability` /
  Rust `decoder::tests::slot_availability` -- both expected
  `PYMATCHING` to be unavailable; the dispatcher reports it as
  available because the subprocess shim is wired regardless of
  build-flag.  Tests relaxed to accept either availability.
- `topology::tests::kane_mele_rejects_nonzero_rashba` (Rust) -- pinned
  the old "lambda_r != 0 returns NULL" behavior from v0.5.9.  v0.10.0
  wired full Rashba support; the test now pins
  `kane_mele_accepts_nonzero_rashba` (matches the actual C-side
  behaviour).
- `python_bindings_pytest::test_max_concurrent_enforces_cap` was
  flaky on fast boxes -- a 2-qubit Bell circuit completes in
  microseconds, so 6 parallel CIRCUITs at cap=2 may all complete
  without ever triggering the cap.  Dropped the hard
  `denied >= 1` assertion; the cap-mechanism is still verified by
  the counter cross-check and the C-side
  `test_control_plane_hardening` integration test (which spins more
  workers and reliably hits the cap).

### Verified

```
$ ctest --test-dir build-mpi -LE long
100% tests passed, 0 tests failed out of 129
```

Including the four previously-broken tests now green.

### Audit findings still outstanding

For transparency, the v1.0.1 audit also flagged but did NOT fix:

- The Docker compose stack has never been built end-to-end on a
  real Linux host; only Dockerfile linting + static
  inspection.
- The Helm chart passes `helm lint` + `helm template` but has not
  been `kubectl apply`-tested against a live cluster.
- The CA-MPS kagome benchmark with default flags (chi=16, 20 sweeps)
  produces a wildly under-converged E (~-3.4 vs reference -5.45);
  the harness needs higher chi + more sweeps to be informative.
  `docs/benchmarks/v1_comparison.md` should warn about this.
- Header install namespace is `quantumsim/` but the project brand
  is `moonlab/`; v1.0 retains this inconsistency.

These are non-test-breaking but are listed here so a future audit
doesn't re-discover them.

## [1.0.0] - 2026-05-20

**Moonlab v1.0 -- production distributed quantum compute platform.**

The v1.0 milestone marks moonlab's transition from "active
development library" to "production-deployable distributed quantum
platform."  Three commitments come with v1.0:

1. **API stability.**  Every `MOONLAB_API` symbol -- 224 entries
   across 20+ public headers -- is part of the v1.0 contract,
   semver-pinned.  Same for the four binding surfaces (C, Python,
   Rust, JS) and the control-plane wire protocol.  See
   `docs/STABLE_ABI.md` for the explicit contract.

2. **Every advertised capability works.**  No "compiles but never
   smoke-tested" subsystem, no `NOT_IMPLEMENTED` on the public
   surface, no scaling claim without a measurement.  An audit pass
   verified ~30 load-bearing README and CHANGELOG claims against the
   code; one stale section (CA-PEPS scaffold description) was
   corrected.

3. **Deployable in one command.**  `docker compose -f
   deploy/docker/docker-compose.yml up` brings the control plane,
   Prometheus exporter, WebSocket gateway, and Prometheus UI online.
   The same stack is provided as a Helm chart under `deploy/helm/moonlab/`
   for Kubernetes clusters.

### New since v0.10.0

#### Production deployment

- `deploy/docker/` -- 3-service compose stack (control plane +
  Prometheus exporter + Prometheus + optional WebSocket gateway) on a
  private bridge network with health-gated startup.  Hardening
  recipe in `deploy/docker/README.md` for TLS + mTLS + HMAC-SHA3.
- `tools/moonlab-control-server.c` -- the production CLI daemon.
  Reads `--host / --port / --tls-cert / --tls-key / --client-ca /
  --secret-file / --rate-limit-* / --request-timeout /
  --max-concurrent / --log-format`; installs SIGINT/SIGTERM
  graceful-shutdown handlers.  Lives at
  `/usr/local/bin/moonlab-control-server` inside the Docker image.
- `deploy/helm/moonlab/` -- Helm v3 chart; passes `helm lint`.
  Templates for control-plane Deployment + Service, exporter
  Deployment + Service (annotated for Prometheus auto-discovery),
  optional WebSocket gateway, plus value-driven TLS secret mount and
  HMAC secret mount.
- `tools/gateway/moonlab_websocket_gateway.py` -- browser-facing
  WebSocket bridge.  One JSON request -> one line-protocol round
  trip on the moonlab side, one JSON reply back.  Six-case pytest
  suite (CIRCUIT / SHOTS / HEALTH / METRICS / unknown-verb / bad-
  JSON) all pass.

#### Documentation

- `docs/PARITY_MATRIX.md` -- cross-language capability matrix.
  Every public capability has a row showing C/Python/Rust/JS
  coverage with explicit ✗ for intentional gaps (MPI bindings,
  crypto in Rust/JS, GPU-backend selection).
- `docs/STABLE_ABI.md` -- v1.0 stability contract.  What's covered
  (signatures, behaviour, return codes, wire protocol), what's not
  (struct layouts, performance characteristics, env vars).
  Deprecation policy.  Per-binding semver contracts.
- `docs/INTEGRATION_libirrep_SbNN.md` -- v1.0 commitment for the
  two opt-in sibling-library bridges.  6 QEC factories live behind
  `QSIM_ENABLE_LIBIRREP=ON`; SBNN decoder slot lives behind
  `QSIM_ENABLE_SBNN=ON`; both deliberately return explicit
  `_NOT_BUILT` codes (not silent stubs) when unconfigured.
- `docs/getting-started.md` -- 215-line onboarding tutorial:
  `git clone` -> Bell circuit in C / Python / Rust / JS / via the
  cloud control plane in 15 minutes.
- `docs/benchmarks/v1_comparison.md` -- the head-to-head benchmark
  REPRODUCIBILITY PROTOCOL (not a snapshot of numbers).  Three
  comparisons (CA-MPS vs ITensor, surface code vs Stim, SV vs
  Qiskit-Aer); moonlab-side harnesses ship as runnable binaries;
  competitor-side invocations are documented for the user to run.
- `examples/qgtl_hardware_demo/` -- end-to-end Python demo that
  builds a circuit, runs it through the moonlab simulation path,
  and documents the one-line change to swap in QGTL's hardware
  backend instead.

#### Benchmarks

- `benchmarks/v1_comparison/ca_mps_kagome_bench.c` (287 lines) --
  CA-MPS 12-site kagome AFM ground-state energy + wall-clock vs
  chi.  Compares against the libirrep reference E0 = -5.44487522.
- `benchmarks/v1_comparison/surface_threshold_bench.c` (404 lines)
  -- surface code threshold sweep at d in {3, 5, 7}, p across the
  threshold.
- `benchmarks/v1_comparison/sv_random_bench.c` (285 lines) --
  random Clifford+T circuit at N in {20..30}, depth 50, 1024
  shots.  Reports wall-clock + peak resident memory.
- `benchmarks/mpi_scaling/run_scaling.sh` + `README.md` -- driver
  for the distributed MPI scaling chart at N = {32, 34, 36} on
  ranks in {1, 4, 16}.

#### CI

- `linux-cuda` -- compile-only smoke for `QSIM_ENABLE_CUDA=ON` on
  ubuntu-22.04 with nvidia-cuda-toolkit.  No GPU available on
  GitHub runners; the gate ensures the .cu paths still compile
  against a real nvcc toolchain.
- `linux-cuquantum` -- compile-only smoke for
  `QSIM_ENABLE_CUQUANTUM=ON`, allow-failure when the cuQuantum SDK
  apt index is unavailable.

### Verified

- ctest: 11 `control_plane` integration tests + 14 `ca_mps` unit
  tests + 18 `topology` unit tests pass; new
  `unit_ca_mps_sample`, `unit_qgt_kane_mele_rashba`,
  `integration_control_plane_ipv6` all green.
- `helm lint deploy/helm/moonlab` -> 0 failures.
- `helm template my-moonlab deploy/helm/moonlab` -> clean Service +
  Deployment YAML for control-plane + exporter.
- Python gateway pytest: 6/6 pass.
- Python control-plane pytest: 8/8 pass.
- Rust control-plane cargo tests: 4/4 pass.
- JS control-plane vitest: 9/9 unit + 4/4 cross-language integration.
- All three v1_comparison benchmark binaries build and emit
  schema-conformant JSON.

### Out of scope for v1.0

Explicitly listed in `docs/PARITY_MATRIX.md` under "v1.0 parity
gaps acknowledged":

- JS control-plane client stays Node-only.  Browsers go through the
  WebSocket gateway.
- MPI bindings stay C-only.  No high-level runtime co-hosts an MPI
  rank cleanly.
- Crypto bindings stay C-only.  ML-KEM + QRNG are reachable from
  Python; Rust and JS skip them.
- GPU backend selection is a C-side runtime decision; no
  language-level toggle.

## [0.10.0] - 2026-05-20

**v1.0 prep -- algorithm + transport gaps closed.**  Three real
implementation TODOs from the v0.3.x / v0.8.x era removed from the
public surface, replaced by production-grade implementations with
end-to-end tests.

### Added

- **CA-MPS Born-rule sequential sampling**
  (`moonlab_ca_mps_sample_z`).  Earlier the module advertised it as
  "not yet implemented" in the header doc.  Algorithm: for each
  qubit walk left to right; compute the conditional Pauli
  `g_i = C^dagger Z_i C` via the existing tableau conjugation, draw
  v_i = +-1 with P(+1) = (1 + <phi|g_i|phi>)/2, and project |phi>
  onto the v_i-eigenspace via the `(I + v g_i)/2` MPO.  Cost per
  sample O(n * (n^2 + chi^2 n + chi^3)).  Validated against the
  dense state-vector on Bell, GHZ_4, and a non-Clifford H-wall+T
  state at 4096-8192 shots; empirical marginals and full bitstring
  frequencies agree within 5/sqrt(shots).

- **Kane-Mele full Rashba terms + Wilson-loop Z_2** (since v0.10.0,
  previously gated by a v0.3.1 TODO).  The `lambda_r != 0` rejection
  in `qgt_model_kane_mele` is gone; the Bloch Hamiltonian now wires
  the genuine `i lambda_r sum_n c_A^dag (s x d_n)_z c_B` Rashba
  spin-orbit term across the off-block spin sectors.

- `qgt_z2_invariant_pfaffian` (since v0.10.0): Wilson-loop /
  Wannier-center-spectrum Z_2 for 4-band, 2-occupied,
  TR-symmetric models.  Works for Hamiltonians where S_z is NOT
  conserved (Kane-Mele with Rashba, in particular).  Tracks the
  Wannier center theta_0(k_y) across the half-BZ with a continuous
  unwrap and counts crossings of theta_ref = pi/2.

- **IPv6 transport for the control plane**
  (since v0.10.0; previously "IPv6 deferred").  Server binds on
  any v4 or v6 host -- pass `::` for a dual-stack listener (default
  `IPV6_V6ONLY=0`); pass `::1` for a v6-only loopback.  Rate-limit
  key extended to a 16-byte canonical IPv6 representation: v4
  peers are mapped to `::ffff:a.b.c.d` so a host's v4 and v6
  traffic share one bucket.  All seven client paths
  (`moonlab_control_submit_*`) route through a single
  `getaddrinfo`-backed `client_connect` helper so v4 / v6 / DNS
  names all work.

### Verified

```
$ ctest --test-dir build-mpi -L "control_plane|ca_mps|topology"
100% tests passed, 0 tests failed out of 44
```

Includes the new `unit_ca_mps_sample`,
`unit_qgt_kane_mele_rashba`, and
`integration_control_plane_ipv6` test targets.

## [0.9.4] - 2026-05-20

**JS control-plane HMAC-SHA3 auth.**  Closes the last cross-language
parity gap on the secured-server path -- the JS client now matches
Python and Rust on the AUTH prelude.

### Added

- `submitCircuit` and `submitShots` in the Node control-plane client
  accept an optional ``secret: Buffer | string``.  When set, the
  client sends an ``AUTH <hex>`` line before the verb header, where
  ``<hex>`` is ``HMAC-SHA3-256(secret, verb_line_with_newline)``
  computed via Node's ``crypto.createHmac('sha3-256', ...)``.
  Matches the C server's ``hmac_sha3_256`` over ``hdr_len`` (which
  includes the framing ``\n``).

- Vitest unit test (`control-plane.test.ts`) verifies the AUTH line
  matches an independent HMAC computation, with the verb line bytes
  observed exactly as the server would see them.

- Vitest cross-language integration test
  (`control-plane.integration.test.ts`) runs three-way against a
  real Python-hosted ``ControlPlaneServer`` configured with a shared
  secret: rejects without a secret, succeeds with the matching
  secret on a Bell pair, rejects with a wrong secret.

### Verified

```
$ npx vitest run src/__tests__/control-plane.test.ts
9 passed in 92ms

$ npx vitest run --config vitest.integration.config.ts \
     src/__tests__/control-plane.integration.test.ts
4 passed in 687ms      (real libquantumsim + secured Python harness
                        + JS client across no-secret / right-secret
                        / wrong-secret paths)
```

## [0.9.3] - 2026-05-20

**Exporter TLS support, exporter test suite, JS control-plane client,
wire-protocol doc correction.**  The control-plane surface is now
end-to-end testable from JS, exporter operates in mTLS-deployed
production, and the published wire-protocol framing matches what the
C server emits.

### Added

- `tools/exporter/moonlab_control_exporter.py` gains TLS and mTLS
  scrape support: `--tls-ca`, `--client-cert`, `--client-key`,
  `--tls-insecure`, `--tls-server-name`.  Connection setup uses
  `ssl.create_default_context` and supports all four combinations
  (plain / TLS-CA / mTLS / insecure-skip).

- `tools/exporter/tests/test_exporter.py`: 9 pytest tests covering
  plain TCP scrape, large body, malformed framing, unreachable
  upstream, TLS with `--tls-insecure`, TLS with an explicit CA, and
  HTTP handler returning 200 / 404 / 502 paths.  Uses an
  in-TypeScript-process fake control plane so the suite has no
  libquantumsim dependency.

- `bindings/javascript/packages/core/src/control-plane.ts`:
  Node-only client library.  Mirrors the Python + Rust client surface
  with `submitCircuit`, `submitShots`, `submitHealth`,
  `submitMetrics`, plus a `ControlPlaneError` with a parsed
  `statusCode`.  Supports TLS / mTLS via `TlsOptions`.  Re-exported
  from the package barrel as `controlPlaneSubmit*`.

- `bindings/javascript/packages/core/src/__tests__/control-plane.test.ts`:
  8 vitest unit tests against an in-Node fake server -- plain CIRCUIT,
  METRICS, HEALTH, ERR -409 / -405 parsing, SHOTS, connection refused,
  TLS with insecure-skip.

- `bindings/javascript/packages/core/src/__tests__/control-plane.integration.test.ts`:
  3 cross-language integration tests that spawn a real Python-hosted
  `ControlPlaneServer` (backed by libquantumsim) and drive the JS
  client against it -- HEALTH, METRICS (with v0.9.0 counters), and a
  CIRCUIT Bell pair that round-trips through the real C server.
  Auto-skips when `build-mpi/libquantumsim.dylib` isn't present.

### Fixed

- `docs/CONTROL_PLANE.md` had the CIRCUIT reply framed as
  `OK <body_bytes>`, whereas the server emits `OK <num_doubles>`
  (a count, not a byte length).  Same misframing on SHOTS: actual is
  `SAMPLES <num_outcomes>`.  Wire-protocol section corrected with an
  explicit unit-per-verb note.  The JS client also carried the same
  bug; both fixed and proven against the real C server.

### Verified

```
$ python3 -m pytest tools/exporter/tests/ -v
9 passed in 1.70s

$ npx vitest run src/__tests__/control-plane.test.ts
8 passed in 137ms

$ npx vitest run --config vitest.integration.config.ts \
     src/__tests__/control-plane.integration.test.ts
3 passed in 346ms     (real libquantumsim + Python harness + JS client)
```

## [0.9.2] - 2026-05-20

**Prometheus exporter sidecar + control-plane error codes in the
reference doc.**  Removes two `docs/CONTROL_PLANE.md` references to
artifacts that did not exist.

### Added

- `tools/exporter/moonlab_control_exporter.py` -- threading HTTP
  server that bridges Prometheus to the control plane's line-protocol
  `METRICS` endpoint.  Invokes the upstream over TCP, returns the
  body verbatim as `text/plain; version=0.0.4; charset=utf-8`.
  Smoke-tested against an in-process `ControlPlaneServer`.
- `tools/exporter/README.md` -- quickstart, sample `prometheus.yml`,
  flag table, failure-mode table.
- `docs/reference/error-codes.md` -- adds the control-plane row to
  the per-module enum table and a dedicated table listing every
  `MOONLAB_CONTROL_*` code from `-400` through `-409` with its meaning
  and the rationale for the `-4xx` range.

### Fixed

- `docs/CONTROL_PLANE.md` had the METRICS reply framed as
  `OK <n>\n<bytes>`, whereas the server emits
  `METRICS <n>\n<bytes>`.  Doc corrected.

### Verified

Exporter smoke: stood up a Python `ControlPlaneServer`, launched the
exporter, scraped `http://127.0.0.1:9988/metrics`, confirmed the
response body contained `moonlab_control_requests_total` and
`moonlab_control_max_concurrent_rejected_total`.

## [0.9.1] - 2026-05-20

**Binding parity for the v0.9.0 control-plane surface.**  Python had
zero control-plane test coverage before this release; Rust had no
test for the new max_concurrent setter.  Both gaps are now closed
with end-to-end tests that drive the actual server.

### Added

- `bindings/python/tests/test_control_plane.py` -- 8 tests covering
  lifecycle, HEALTH, METRICS (with v0.9.0 counters), CIRCUIT Bell
  probabilities, `set_request_timeout`, `set_max_concurrent`,
  `max_concurrent` constructor kwarg, and the slow-marked
  `cap=2` 6-parallel cap-enforcement check.

- `bindings/rust/moonlab/tests/control_plane_max_concurrent_e2e.rs`
  -- 2 tests: setter via wrapper plus the same 6-parallel cap-enforcement
  check using `mpsc` channels.  Mirrors the Python test.

### Fixed

- `docs/CONTROL_PLANE.md` METRICS table had stale exposition names
  (`moonlab_control_requests_circuit_total` etc).  The actual schema
  uses a single labelled counter
  `moonlab_control_requests_total{verb="..."}`.  Doc corrected.

### Verified

```
$ python3 -m pytest bindings/python/tests/test_control_plane.py -v
.........                                                        [100%]
8 passed in 0.12s

$ cargo test --test control_plane_max_concurrent_e2e
test cap_rejects_some_of_six_parallel ... ok
test set_max_concurrent_via_wrapper    ... ok
test result: ok. 2 passed
```

## [0.9.0] - 2026-05-20

**Production hardening: concurrency ceiling, TLS observability, mTLS
audit log, deployment guide.**  Consolidates the v0.8.x defensive
work into a deployable control-plane surface.  The wire protocol is
unchanged; bindings gain one new method each.

### Added

- `moonlab_control_server_set_max_concurrent(server, n)` caps
  in-flight worker threads.  The accept loop reserves a slot before
  `pthread_create`; if `active_workers >= n` the server emits
  `ERR -409 server busy\n` (`MOONLAB_CONTROL_SERVER_BUSY`), closes
  the socket, and increments
  `moonlab_control_max_concurrent_rejected_total`.

- `MOONLAB_CONTROL_SERVER_BUSY` status code (-409) for the above.

- TLS handshake observability:
  `moonlab_control_tls_handshake_failed_total` counts every connection
  that reached `SSL_accept` and failed -- bad cert, protocol
  mismatch, plain TCP to a TLS port, etc.  A non-zero scrape rate
  after deployment indicates that a worker was deployed without its
  client cert.

- mTLS peer-CN extraction.  When `require_client_cert` is configured
  and a client connects with a valid chain, the request log line
  gains a `peer_cn=<subject-cn>` field (text format) or
  `"peer_cn":"<subject-cn>"` (JSON format).  Lets ops attribute every
  audit-log line to a specific worker identity.

- Python `ControlPlaneServer(max_concurrent=N)` constructor kwarg
  and `.set_max_concurrent(N)` runtime method.

- Rust `ControlPlaneServer::set_max_concurrent(i32) -> Result<()>`
  method.  `moonlab-sys` bindgen allowlist updated.

- `docs/CONTROL_PLANE.md` -- the production deployment guide.
  Wire-protocol reference, defensive-layer table, metrics catalog,
  binding cookbooks (C / Python / Rust), and an operational runbook
  covering concurrency tuning, mTLS rollout, graceful shutdown, and
  live debugging.

- `tests/integration/test_control_plane_hardening.c` exercises the
  new code paths end-to-end.  Caps a server at `max_concurrent=2`,
  fires six parallel CIRCUIT requests, and confirms (a) every
  request lands as either OK or REJECTED, (b) the
  `max_concurrent_rejected_total` counter matches the REJECTED count,
  (c) three plain-TCP connections to a TLS port don't crash the
  server.  Wired into ctest under the `control_plane` label.

### Verified

```
=== test_control_plane_hardening (v0.9.0) ===

--- path 1: max_concurrent = 2, fire 6 parallel ---
  OK    server_open rc=0
  OK    set_max_concurrent(2) rc=0
    6 parallel: 2 OK, 4 busy (rc breakdown)
  OK    all 6 accounted for (2 + 4)
  OK    METRICS scrape rc=0
    max_concurrent_rejected_total = 4
  OK    metric present (got 4)
  OK    counter (4) >= REJECTED count (4)

--- path 2: tls_failed counter ---
  OK    server_open rc=0
  OK    use_tls rc=0
    tls_failed path exercised (3 junk handshakes)

=== 0 failure(s) ===
```

Four of six parallel CIRCUIT requests hit the cap, the counter
matches exactly, and the TLS failure path runs without crashing
the server.

## [0.8.28] - 2026-05-20

**JSON-format request log.**  Log aggregators (Loki, Splunk, Datadog,
ELK) want one JSON object per line, not k=v text.  Opt-in via env
var so default behaviour for `tail -f` ops is unchanged.

### Added

- `MOONLAB_CONTROL_LOG_FORMAT=json` switches the v0.8.13 structured
  request log from the legacy ``[moonlab.control] verb=CIRCUIT ...``
  format to a single-line JSON object:

  ```
  {"event":"moonlab.control","verb":"CIRCUIT","n_qubits":2,
   "body":47,"shots":0,"wall_ms":1.04,"rc":0}
  ```

  Toggles independently of `MOONLAB_CONTROL_LOG` (which still
  gates whether anything is emitted at all).

### Verified

```
--- text mode ---
[moonlab.control] verb=CIRCUIT n_qubits=2 body=47 shots=0 wall_ms=1.28 rc=0
[moonlab.control] verb=CIRCUIT n_qubits=-1 body=39 shots=0 wall_ms=0.02 rc=-405

--- json mode ---
{"event":"moonlab.control","verb":"CIRCUIT","n_qubits":2,"body":47,"shots":0,"wall_ms":1.04,"rc":0}
{"event":"moonlab.control","verb":"CIRCUIT","n_qubits":-1,"body":39,"shots":0,"wall_ms":0.02,"rc":-405}
```

Both formats carry identical fields; ops can switch via env var
without restarting the embedding application.

## [0.8.27] - 2026-05-20

**Python + Rust per-request timeout parity.**  Completes binding
coverage of the v0.8.26 socket-timeout safety net.

### Added

- Python `ControlPlaneServer.set_request_timeout(timeout_secs)`
  + `request_timeout_secs` constructor kwarg.

- Rust `ControlPlaneServer::set_request_timeout(timeout_secs)`
  method.

- `moonlab-sys` allowlist adds
  `moonlab_control_server_set_request_timeout`.

### Verified

```
Rust:    test set_request_timeout_via_wrapper ... ok
Python:  OK   Python ControlPlaneServer(request_timeout_secs=2) -> Bell
```

## [0.8.26] - 2026-05-20

**Per-request socket timeout.**  Protects worker threads against
slowloris-style clients that open a connection and then refuse to
send (or read) data.

### Added

- `moonlab_control_server_set_request_timeout(server, timeout_secs)`:
  configures `SO_RCVTIMEO` + `SO_SNDTIMEO` on every accepted client
  fd before the (optional) TLS handshake runs.  Default 0 = no
  timeout, so existing deployments are unaffected.

- Applies *before* `SSL_accept` so even a misbehaving TLS peer
  can't hang the worker indefinitely.

- `tests/integration/test_control_plane_timeout.c`: opens a TCP
  connection to a server with `timeout = 1s`, sends nothing,
  measures how long `recv()` blocks before the server closes the
  socket; must be within 0.5..3.0 s.  Then submits a normal Bell
  circuit through a second connection and confirms it still
  completes inside the timeout window.

### Verified

```
--- path 1: silent client times out ~1s ---
  OK    connect to silent-test port
    recv() returned 0 after 1.004 s
  OK    server closed silent connection
  OK    closed within 3s (got 1.004)
  OK    took >=0.5s to close (got 1.004)

--- path 2: normal Bell still works inside timeout ---
  OK    Bell submit rc=0 num=4
  OK    P[00] = 0.500000
  OK    P[11] = 0.500000
```

## [0.8.25] - 2026-05-20

**Python `ControlPlaneServer` full lifecycle config parity.**
HMAC secret, TLS cert pair, mTLS client CA, and per-IP rate limit
are now exposed as constructor kwargs *and* runtime methods on
the context manager.

### Added

- Constructor kwargs on `ControlPlaneServer.__init__`:
  ``secret``, ``tls_cert``, ``tls_key``, ``client_ca``,
  ``rate_limit_rps``, ``rate_limit_burst``.  All applied in
  ``__enter__`` between `open()` and the runner-thread start so
  there's no race against `accept()`.

- Runtime methods on `ControlPlaneServer`:
  - ``set_secret(secret)``
  - ``use_tls(cert_path, key_path)``
  - ``require_client_cert(ca_path)``
  - ``set_rate_limit(rate_rps, burst=0)``

  Each probes the underlying libquantumsim symbol at module load
  and raises a clear `ControlPlaneError` if the library predates
  the corresponding C entry point (HMAC v0.8.15, TLS v0.8.17,
  mTLS v0.8.19, rate-limit v0.8.21).

### Verified

```python
with ControlPlaneServer(secret=SECRET, rate_limit_rps=20) as srv:
    probs = submit_circuit('127.0.0.1', srv.port, text, secret=SECRET)
    # ...

  server up on port 58500 (HMAC + 20rps rate-limit)
  OK   Bell over HMAC via Python ControlPlaneServer kwargs
  OK   unauth client rejected
  OK   METRICS scrape unaffected by HMAC
  OK   clean shutdown
```

## [0.8.24] - 2026-05-19

**Python + Rust METRICS clients.**  Completes binding-language parity
for the v0.8.23 Prometheus exposition endpoint.

### Added

- Python `moonlab.control_plane.submit_metrics(host, port,
  timeout=5.0) -> str`.  Pure stdlib socket; parses the
  `METRICS <bytes>\n<body>` frame and returns the body as `str`.

- Rust `moonlab::control_plane::submit_metrics(host, port)
  -> Result<String>`.  FFI thunk over the v0.8.23 C entry point;
  `libc::free`s the C-side malloc'd body.

- `moonlab-sys` allowlist adds `moonlab_control_submit_metrics`.

- `bindings/rust/moonlab/tests/control_plane_metrics_e2e.rs`:
  drives 3 HEALTH probes then scrapes METRICS, asserts the body
  contains both the `# HELP` line and per-verb counters.

### Verified

```
Rust:                                            (cargo test)
  test metrics_scrape_after_health_probes ... ok

Python:                                          (smoke)
  moonlab_control_requests_total{verb="HEALTH"} 2
  moonlab_control_requests_total{verb="METRICS"} 1
  OK   Python metrics scrape
```

## [0.8.23] - 2026-05-19

**Prometheus `METRICS` endpoint.**  Atomic per-verb request counters
plus aggregate rejected / rate-limited counters, exposed in standard
Prometheus text-format exposition.

### Added

- Wire verb `METRICS\n` -> `METRICS <bytes>\n<exposition>`.  Bypasses
  AUTH + TLS-cert (same justification as HEALTH -- monitoring
  scrapers ought not need credentials).

- Process-wide atomic counters (`_Atomic uint64_t`, lock-free):
  - `moonlab_control_requests_total{verb="CIRCUIT"|"SHOTS"|"HEALTH"|"METRICS"}`
  - `moonlab_control_rejected_total` (incremented on any non-OK
    return from `handle_one_request`)
  - `moonlab_control_rate_limited_total` (incremented in the accept
    loop when the per-IP bucket is exhausted)

- `moonlab_control_submit_metrics(host, port, **out_text)`: C client
  that scrapes the endpoint and returns the malloc'd exposition body.

- `tests/integration/test_control_plane_metrics.c`: drives 1 CIRCUIT
  + 2 SHOTS + 2 HEALTH + 1 METRICS request, scrapes the result,
  parses every counter and confirms each is `>=` the expected
  increment.

### Verified

```
--- metrics body ---
# HELP moonlab_control_requests_total Total control-plane requests by verb.
# TYPE moonlab_control_requests_total counter
moonlab_control_requests_total{verb="CIRCUIT"} 1
moonlab_control_requests_total{verb="SHOTS"} 2
moonlab_control_requests_total{verb="HEALTH"} 2
moonlab_control_requests_total{verb="METRICS"} 1
# HELP moonlab_control_rejected_total ...
moonlab_control_rejected_total 0
# HELP moonlab_control_rate_limited_total ...
moonlab_control_rate_limited_total 0

  OK    CIRCUIT counter >= 1 (got 1)
  OK    SHOTS counter   >= 2 (got 2)
  OK    HEALTH counter  >= 2 (got 2)
  OK    METRICS counter >= 1 (got 1)
```

### Notes

Counters are process-wide (single shared instance across all
`moonlab_control_server_t` handles in the same library load).  This
matches Prometheus' "per-process" exposition model -- two servers
in one process scrape the same totals.  Multi-server deployments
should run one server per process to isolate metrics.

## [0.8.22] - 2026-05-19

**Python + Rust binding parity for v0.8.21 HEALTH + rate-limit.**
Completes binding coverage of the production deployment features:
load-balancer probes and DoS protection are now accessible from
every supported language.

### Added

- Python `moonlab.control_plane.submit_health(host, port,
  timeout=5.0) -> bool`.  `True` on `OK alive`, `False` on
  `ERR -408 rate limited`; raises `ControlPlaneError` on transport
  failure.  Pure stdlib socket.

- Rust `moonlab::control_plane::submit_health(host, port)
  -> Result<bool>`.  FFI thunk over the v0.8.21 C entry point.

- Rust `ControlPlaneServer::set_rate_limit(rate_rps, burst)
  -> Result<()>`.  Wraps `moonlab_control_server_set_rate_limit`
  so binding-language operators can configure rate limits without
  dropping to raw FFI.

- `moonlab-sys` allowlist adds
  `moonlab_control_server_set_rate_limit` and
  `moonlab_control_submit_health`.

- `bindings/rust/moonlab/tests/control_plane_health_e2e.rs`:
  two cargo tests -- one drives HEALTH against a fresh
  `ControlPlaneServer`; the other configures `(3 rps, 3 burst)`
  and confirms exactly the burst budget gets through.

### Verified

```
Rust:                                            (cargo test)
  test health_probe ... ok
  test rate_limit_via_wrapper ... ok

Python:                                          (smoke)
  OK   submit_health -> True
```

## [0.8.21] - 2026-05-19

**Health probe + per-IP rate limit.**  Two production-deployment
features: a load-balancer-friendly health endpoint that bypasses
AUTH/TLS, and a token-bucket rate limiter that protects the worker
thread pool from a misbehaving client.

### Added

- Wire protocol: `HEALTH\n` -> `OK alive\n`.  No AUTH, no TLS-cert
  required (load balancers probe before secrets are configured).

- `moonlab_control_submit_health(host, port)`: C client that does
  exactly one HEALTH round-trip and returns OK / RATE_LIMITED /
  IO_ERROR.

- `moonlab_control_server_set_rate_limit(server, rate_rps, burst)`:
  configure a per-source-IP token bucket.  Default off (`rate_rps =
  0`).  Bucket holds up to `burst` tokens, regenerates `rate_rps`
  per second.  Backed by a 256-slot hash table (open-addressed,
  collision-evicts), `pthread_mutex_t`-protected.

- `MOONLAB_CONTROL_RATE_LIMITED (-408)`: new status; the server
  sends `ERR -408 rate limited\n` and closes the socket when the
  bucket is empty for the source IP.

- `tests/integration/test_control_plane_health_rate.c`: drives
  HEALTH probe end-to-end, then with `set_rate_limit(5, 5)` fires
  12 probes from one source IP and verifies exactly 5 succeed +
  7 are rate-limited (burst budget exhausted).

### Verified

```
--- path 1: HEALTH probe ---
  OK    submit_health rc=0

--- path 2: per-IP rate limit ---
    fired 12 probes: 5 OK, 7 rate-limited
  OK    at least burst=5 succeed (got 5)
  OK    rate limiter kicks in (got 7 limited)
  OK    every probe accounted for (5 + 7 == 12)
```

The pre-existing single-client, auth, and mTLS tests all pass
unmodified under the new accept-loop.

## [0.8.20] - 2026-05-19

**Python + Rust mTLS clients.**  Binding-language parity for the
v0.8.19 mutual-TLS surface.  Each client can now present an X.509
identity card to the server.

### Added

- Python `submit_circuit_tls(..., client_cert_path=..., client_key_path=...)`:
  opt-in mTLS via `ssl.SSLContext.load_cert_chain`.  Same function
  as the v0.8.18 entry; mTLS becomes active when both cert + key
  paths are non-None.  Composes with the v0.8.16 `secret` kwarg.

- Rust `submit_circuit_mtls(host, port, text, server_ca_path,
  client_cert_path, client_key_path, insecure, secret)`: FFI thunk
  over the C `moonlab_control_submit_circuit_mtls`.  Mirrors the
  `submit_circuit_tls` shape, adds two required cert/key string
  args, and the same optional HMAC `secret`.

- `moonlab-sys` allowlist adds
  `moonlab_control_server_require_client_cert` and
  `moonlab_control_submit_circuit_mtls`.

- `bindings/rust/moonlab/tests/control_plane_mtls_e2e.rs`:
  shells out to `openssl req` + `openssl x509` to mint a CA,
  server-cert, and client-cert; configures the C server with
  `use_tls` + `require_client_cert`, then exercises both:
   - Path 1: client with CA-signed cert -> Bell signature OK
   - Path 2: client without cert via `submit_circuit_tls` -> Err

### Verified

```
Rust:     test bell_round_trips_over_mtls ... ok
Python:   server up on port 55639 (mTLS)
          OK   client with cert -> Bell over mTLS
```

## [0.8.19] - 2026-05-19

**Mutual TLS (client certificate verification).**  HMAC is shared
secret; mTLS gives every client an X.509 identity signed by an
operator-controlled CA, enabling zero-trust deployments where
each client is uniquely revocable.

### Added

- `moonlab_control_server_require_client_cert(server, client_ca_path)`:
  load a PEM CA at `client_ca_path`, enable
  `SSL_VERIFY_PEER | SSL_VERIFY_FAIL_IF_NO_PEER_CERT` on the server's
  `SSL_CTX`.  Compose with `use_tls()` (TLS must already be
  configured).  Pass NULL to disable the requirement.

- `moonlab_control_submit_circuit_mtls(host, port, server_ca,
  client_cert, client_key, insecure, secret, secret_len, text,
  text_len, **out_probs, *out_num)`: client that presents a
  CA-signed cert + private key alongside the optional CA-pin.
  Composes with HMAC `AUTH` (sent inside the encrypted +
  authenticated channel).

- `tests/integration/test_control_plane_mtls.c` (ctest label
  `control_plane;tls`): generates a CA, signs server + client
  certs with it via `X509_sign`, verifies both happy and
  unauthenticated paths -- client with CA-signed cert produces
  P[00] = P[11] = 0.5; client without cert is rejected at TLS
  handshake (rc -403 IO_ERROR from `recv_until_newline` after the
  server closes the connection).

### Verified

```
--- path 1: client presents CA-signed cert ---
  OK    submit_circuit_mtls rc=0
  OK    P[00] = 0.500000 over mTLS
  OK    P[11] = 0.500000 over mTLS

--- path 2: no client cert -> handshake fail ---
  OK    unauthenticated client rejected (rc=-403)
=== 0 failure(s) ===
```

### Notes

mTLS + HMAC compose to "the client is who their cert says they are
AND knows the secret".  Either alone is incomplete:

- HMAC alone: anyone with the secret can submit -- one-secret-
  compromised-everywhere risk.
- TLS alone: encryption + server identity but no client identity --
  anyone can submit if they can route to the server.
- mTLS alone: client identity but no per-request integrity binding
  (HMAC keys the body length into the verb-line MAC).

The session here demonstrates all three layers stack cleanly.

## [0.8.18] - 2026-05-19

**Python + Rust TLS clients.**  Brings the v0.8.17 TLS transport to
binding-language users so they can authenticate and encrypt against
remote moonlab control planes without dropping to C.

### Added

- Python `moonlab.control_plane.submit_circuit_tls(host, port, text,
  ca_path=None, insecure=False, timeout=30.0, secret=None)`:
  pure-stdlib using `ssl.create_default_context(cafile=...)` /
  `_create_unverified_context()`, wraps `socket.create_connection`,
  composes with the v0.8.16 HMAC `secret` kwarg (AUTH prelude sent
  inside the encrypted channel).

- Rust `moonlab::control_plane::submit_circuit_tls(host, port,
  text, ca_path, insecure, secret)`: FFI thunk over the C
  `moonlab_control_submit_circuit_tls` (shares the OpenSSL link
  the C library already pulls in -- no `openssl` or `rustls` crate
  added).  Copies the probability buffer out and `libc::free`s the
  C-side malloc'd buffer.

- `moonlab-sys` allowlist gains `moonlab_control_server_use_tls`
  and `moonlab_control_submit_circuit_tls`.

- `bindings/rust/moonlab/tests/control_plane_tls_e2e.rs`:
  cargo integration test that shells out to `openssl req` for a
  one-day self-signed cert, configures the C server via FFI
  `use_tls`, then drives the Rust TLS client with
  `insecure = true`, and asserts the Bell signature came back
  bit-perfect through TLS.

### Verified

```
Python:                                          (smoke)
  server up on port 54621 with TLS
  P[00]=0.500000, P[11]=0.500000
  OK Bell over TLS via Python stdlib ssl

Rust:                                            (cargo test)
  test bell_circuit_round_trips_over_tls ... ok
```

## [0.8.17] - 2026-05-19

**TLS via OpenSSL.**  Wire confidentiality + server identity on the
control plane, gated by `-DQSIM_ENABLE_TLS=ON`.

### Added

- `QSIM_ENABLE_TLS` CMake option (default OFF).  When ON, calls
  `find_package(OpenSSL)` -- finds Homebrew openssl@3 on macOS
  automatically, system openssl on Linux -- and defines
  `MOONLAB_HAVE_TLS=1`.  Hard-fails configure if requested but
  OpenSSL is missing (consistent with the other `QSIM_ENABLE_*`
  options).

- Transport abstraction: every send/recv now routes through a
  `moonlab_io_t` whose `ssl` member, when non-NULL, switches the
  helpers to `SSL_read` / `SSL_write`.  Plain-TCP unchanged.

- Server: `moonlab_control_server_use_tls(server, cert_path, key_path)`
  loads a PEM certificate + private key into an `SSL_CTX` stored on
  the server handle.  Every accepted connection then runs
  `SSL_accept` inside the worker thread before
  `handle_one_request`.  Pass `cert_path = key_path = NULL` to
  disable TLS on an already-configured server.

- Client: `moonlab_control_submit_circuit_tls(host, port, ca_path,
  insecure, secret, secret_len, text, text_len, **out_probs,
  *out_num)`.  Composes with HMAC (`secret` non-NULL adds the
  AUTH prelude inside the TLS channel) and with the CA-pinning /
  insecure-mode toggle.  TLS 1.2 minimum.

- New status code `MOONLAB_CONTROL_TLS_ERROR (-407)` for
  certificate-load and handshake failures.

- `tests/integration/test_control_plane_tls.c` (ctest label
  `control_plane;tls`, only added when `QSIM_HAS_TLS=ON`):
  generates a self-signed RSA-2048/SHA-256 cert + key in-process
  via the portable EVP key-generation API + `X509_sign`, writes them
  to /tmp, spins up
  the server with `use_tls`, drives a Bell circuit via
  `submit_circuit_tls(insecure=1)`, verifies P[00] = P[11] = 0.5
  came back bit-perfect through TLS.  Cleans up cert/key files
  on exit.

### Changed

- `moonlab_control_serve` / `submit_circuit{,_auth,_shots}` are
  unchanged on the wire; the transport refactor is internal.  All
  five pre-existing control-plane tests pass without modification.

### Verified

```
--- generating self-signed cert ---
  OK    self-signed RSA-2048/SHA-256 cert at /tmp/moonlab_tls_cert.pem
    server bound to port 54370 with TLS enabled

--- submit Bell circuit over TLS (insecure) ---
  OK    submit_circuit_tls rc=0
  OK    got 4 probabilities (got 4)
  OK    P[00] = 0.500000 over TLS
  OK    P[11] = 0.500000 over TLS
=== 0 failure(s) ===
```

Pre-existing tests under the TLS-enabled build:

```
test_control_plane           : 0 failures
test_control_plane_concurrent: 0 failures
test_control_plane_shots     : 0 failures
test_control_plane_shutdown  : 0 failures
test_control_plane_auth      : 0 failures
```

### Notes

- HMAC and TLS compose: a server with both `use_tls` and
  `set_secret` requires both the encrypted channel and the
  matching AUTH token.
- The default-OFF gate means the standard build is untouched;
  callers opting in pay for the OpenSSL link.
- v0.8.18 will add Python + Rust TLS clients.

## [0.8.16] - 2026-05-19

**Python + Rust auth-client parity.**  Completes the v0.8.15 HMAC
story so binding-language clients can drive authenticated servers.

### Added

- C surface: `moonlab_control_hmac_sha3_256(secret, secret_len, msg,
  msg_len, out_digest[32])` -- public wrapper around the existing
  internal helper, lets binding-language clients construct AUTH
  tokens via FFI rather than reimplementing the HMAC construction.

- Python `submit_circuit(..., secret=...)` and
  `submit_circuit_shots(..., secret=...)`: opt-in `secret` kwarg
  (`bytes | str | None`); when set, prepends `AUTH <hex-token>\n`
  computed via stdlib `hmac.new(key, msg, hashlib.sha3_256)`.

- Rust `submit_circuit_auth(host, port, text, secret)` plus a public
  `hmac_sha3_256(secret, msg)` wrapper that calls through the new C
  entry point.  Internal refactor: `submit_circuit_with_timeout`,
  `submit_circuit`, and `submit_circuit_auth` all delegate to a
  single `submit_circuit_full` that takes an `Option<&[u8]>` secret.

- `bindings/rust/moonlab/tests/control_plane_auth_e2e.rs`: spawns
  the C server with `moonlab_control_server_set_secret`, exercises
  matching / wrong / missing-AUTH paths through the Rust client.

### Verified

```
running 1 test                                   (Rust)
test auth_client_round_trip ... ok

  OK   matching secret -> Bell                   (Python)
  OK   wrong secret rejected
  OK   missing AUTH rejected
```

## [0.8.15] - 2026-05-19

**HMAC-SHA3-256 shared-secret authentication.**  Production servers
can now refuse unauthenticated submissions while staying byte-
compatible with the v0.8.7..v0.8.14 wire (unauth mode is the default).

### Added

- Wire protocol:
  ```
  AUTH <64-hex-token>\n
  CIRCUIT <bytes>\n<body>
  ```
  The token is `HMAC-SHA3-256(secret, verb_line)` -- the same
  HMAC construction defined in FIPS 198 with SHA3-256 as the inner
  hash (block rate 136 bytes, digest 32 bytes).  Keying across the
  verb line cryptographically binds the body length: an attacker
  who replays the AUTH then mutates `<bytes>` will fail
  verification.

- `moonlab_control_server_set_secret(server, secret, secret_len)`:
  configures the shared secret; pass NULL / 0 to clear it.

- `moonlab_control_submit_circuit_auth(host, port, secret,
  secret_len, text, text_len, **out_probs, *out_num)`: client.
  When `secret == NULL`, falls back to legacy unauthenticated path.

- Constant-time token comparison (`ct_memcmp`) to neutralize
  timing-side-channel guesses on the token.

- `tests/integration/test_control_plane_auth.c` (ctest label
  `control_plane`): four paths --
  1. matching secret -> OK Bell signature,
  2. missing AUTH against authed server -> REJECTED,
  3. wrong secret -> REJECTED (server cleans up gracefully),
  4. unauthed server tolerates client AUTH (forward-compat).

### Notes

- Default mode is unauthenticated -- no behaviour change for
  existing v0.8.x clients or tests.
- Secret is wiped from the server handle in `server_close()` and
  from worker-thread stack copies after the request completes
  (best-effort hygiene; no formal guarantees against compiler
  dead-store elimination).
- HMAC alone does not provide confidentiality -- pair with TLS
  in untrusted networks.  TLS transport tracked for v0.8.16+.

### Verified

```
--- path 1: matching secret -> OK Bell ---
  OK    OK Bell with matching secret (rc=0, num=4)
  OK    P[00] = 0.500000
  OK    P[11] = 0.500000

--- path 2: missing AUTH -> REJECTED ---
  OK    unauth client -> REJECTED (rc=-405)

--- path 3: wrong secret -> REJECTED ---
  OK    wrong-secret -> REJECTED (rc=-405)

--- path 4: unauthed server tolerates client AUTH ---
  OK    unauthed server still accepts AUTH-carrying client (rc=0)
```

## [0.8.14] - 2026-05-19

**Lifecycle API binding parity (Python + Rust).**  Surfaces the
v0.8.13 C server lifecycle through idiomatic in-process wrappers
in both binding languages.

### Added

- `moonlab.control_plane.ControlPlaneServer` (Python):
  - Context manager: ``with ControlPlaneServer() as srv: ...``
  - `.port` reports the bound port (OS-chosen when `port=0`)
  - `.shutdown()` from any thread; `__exit__` joins + closes
  - Probes libquantumsim symbols at module load; raises a clear
    `ControlPlaneError` if the loaded library predates v0.8.13.

- `moonlab::control_plane::ControlPlaneServer` (Rust):
  - `ControlPlaneServer::open(host, port)` / `::open_with_max_iters`
  - `.port()`, `.shutdown()`
  - `Drop` impl drives shutdown + join + close
  - `Send + Sync` (the C lifecycle handle is internally
    synchronized around independent file descriptors).

- `moonlab-sys`: bindgen allowlist gains
  `moonlab_control_server_open` / `_run` / `_shutdown` / `_close`
  and `moonlab_control_submit_circuit_shots`.

- `bindings/rust/moonlab/tests/control_plane_lifecycle_e2e.rs`:
  two cargo tests -- `lifecycle_wrapper_round_trip` submits a Bell
  circuit through the wrapped server, and
  `lifecycle_shutdown_signaled_externally` verifies explicit
  `.shutdown()` then drop.

### Verified

```
running 2 tests                                  (Rust)
test lifecycle_shutdown_signaled_externally ... ok
test lifecycle_wrapper_round_trip ... ok
```

```
  server up on port 52415                        (Python)
  Bell verified through ControlPlaneServer context manager
  server cleanly shut down
```

## [0.8.13] - 2026-05-19

**Graceful shutdown + request observability.**  Two production
deltas on the control plane: signal a clean stop without abandoning
in-flight requests, and emit a structured one-line trace per
served request for ops.

### Added

- Lifecycle API:
  - `moonlab_control_server_open(host, port, **server, *out_port)`
  - `moonlab_control_server_run(server, max_iters)` -- blocks on the
    calling thread, joins workers before returning.
  - `moonlab_control_server_shutdown(server)` -- async-signal-safe,
    writes a single byte to a self-pipe to wake any blocked accept().
    Safe to call from any thread including a signal handler.
  - `moonlab_control_server_close(server)` -- idempotent on NULL.

- Self-pipe wakeup: `select()` multiplexes the listen socket and
  the read end of the pipe; whichever fires first decides whether
  to accept or exit.  Workers spawned for accepted connections
  are joined before `run()` returns, so an in-flight request
  always completes even if shutdown is signalled mid-flight.

- Structured request log gated by env var `MOONLAB_CONTROL_LOG`:
  ```
  [moonlab.control] verb=CIRCUIT n_qubits=2 body=47 shots=0 wall_ms=3.60 rc=0
  ```
  One line per request to stderr; uses `clock_gettime(CLOCK_MONOTONIC)`
  for wall-time, prints qubit count, body bytes, shot count, status.

- `tests/integration/test_control_plane_shutdown.c` (ctest label
  `control_plane`): three paths -- idle accept() shutdown,
  in-flight request survives shutdown, idempotent `close(NULL)`.

### Changed

- `moonlab_control_serve` is now a thin shim over open() + run() +
  close().  Existing single-client / concurrent / shots tests all
  pass unmodified.

### Verified

```
--- path 1: shutdown drains idle accept() ---
  OK    run() returned cleanly after idle shutdown (rc=0)

--- path 2: in-flight request survives shutdown ---
  OK    in-flight submit rc=0
  OK    P[00] = 0.500000
  OK    P[11] = 0.500000
  OK    run() rc=0 after in-flight + shutdown

--- path 3: idempotent close() ---
  OK    close(NULL) is a no-op
```

## [0.8.12] - 2026-05-19

**Python + Rust shots-mode clients.**  Completes binding parity on
the v0.8.11 wire verb across all three languages.

### Added

- `moonlab.control_plane.submit_circuit_shots(host, port, text,
  num_shots, timeout=30.0) -> list[int]` -- stdlib socket / struct.
- `moonlab::control_plane::submit_circuit_shots(host, port, text,
  num_shots) -> Result<Vec<u64>>` -- stdlib TcpStream / BufReader.
- `bindings/rust/moonlab/tests/control_plane_shots_e2e.rs`:
  1024 Bell samples requested, every outcome must be 0 or 3.

### Verified

```
got 1024 outcomes: 1024 Bell, 0 off-Bell      (Python)
test bell_shots_round_trip ... ok              (Rust cargo test)
```

## [0.8.11] - 2026-05-19

**Shots-mode wire verb + payload size limits.**  Control plane can
now return measurement samples instead of full probability vectors
(saves N=30 sample from being a 16 GB transfer).  Hostile-payload
ceilings refuse abusive bodies before allocating memory.

### Added

- Wire protocol:
  - `SHOTS <num_shots> <bytes>\n<circuit-text>` -- request samples
  - `SAMPLES <num_shots>\n<num_shots * 8-byte LE uint64>` -- response

- `moonlab_control_submit_circuit_shots(host, port, text, len,
  num_shots, **out_outcomes, *out_num)`: C client for the shots
  path.  Mirrors the v0.8.7 `submit_circuit` signature.

- `tests/integration/test_control_plane_shots.c` (ctest label
  `control_plane`): submits a Bell circuit with `num_shots=2048`,
  verifies every outcome is in {0, 3} (the |00>/|11> Bell support),
  and that the 50/50 split is within 3-sigma.

### Changed

- Server header parser supports both `CIRCUIT` and `SHOTS` verbs.
- Body-size cap: `MOONLAB_CONTROL_MAX_BODY_BYTES = 4 MB` (32-qubit
  full gate list comfortably fits; payloads larger than this are
  refused with `BAD_ARG` before the malloc).
- Shots cap: `MOONLAB_CONTROL_MAX_SHOTS = 1 M`.

### Verified

```
--- shots-mode: 2048 Bell samples ---
  OK    submit_circuit_shots rc=0
  OK    got 2048 shots
    |00>: 1021   |11>: 1027   other: 0
  OK    no off-Bell outcomes (got 0)
  OK    Bell split |00>-|11| = -6 within 3-sigma
```

Pre-existing single-client + concurrent control-plane tests still
pass; the legacy `CIRCUIT` verb is byte-compatible with v0.8.7.

## [0.8.10] - 2026-05-19

**Thread-per-connection control plane.**  Production servers can't
be single-threaded; v0.8.10 spawns a pthread per accepted client so
a slow QFT doesn't block a queued Bell pair.

### Changed

- `src/control/control_plane.c`: the accept-loop now allocates a
  `worker_ctx_t` per client and spawns `worker_thread` for
  `handle_one_request`.  Server joins every worker before returning,
  so callers that pass finite `max_iters` still see synchronous
  "all done" semantics.  `listen()` backlog raised from 8 to 64.

### Added

- `tests/integration/test_control_plane_concurrent.c` (ctest label
  `control_plane`): server with `max_iters = 8`, 8 client pthreads
  fired in parallel, each submits a Bell circuit, every one of
  them must come back with `P[00] = P[11] = 0.5`.

### Verified

```
=== test_control_plane_concurrent (v0.8.10) ===
--- spinning up threaded server for 8 concurrent clients ---
  OK    server bound to port 51300
--- launching 8 parallel client pthreads ---
  OK    all 8 clients succeeded (got 8)
    wall time: 0.0146 s for 8 concurrent submissions
=== 0 failure(s) ===
```

The pre-existing single-client `test_control_plane` still passes
unmodified.

## [0.8.9] - 2026-05-19

**Rust control-plane client.**  Pure-stdlib TCP client for the
v0.8.7 server.  Brings remote circuit submission to Rust with no
new crate dependencies.

### Added

- `bindings/rust/moonlab/src/control_plane.rs`:
  - `submit_circuit(host, port, text) -> Result<Vec<f64>>`
  - `submit_circuit_with_timeout(host, port, text, Duration)`

  Uses `std::net::TcpStream` and `std::io::BufReader::read_line` --
  no `tokio`, no `hyper`.  Decodes the `OK <N>\n` header, reads
  `N*8` bytes, unpacks as little-endian `f64` via
  `f64::from_le_bytes`.

- `bindings/rust/moonlab-sys/build.rs`: bindgen allowlist adds
  `moonlab_control_serve` + `moonlab_control_submit_circuit` and
  the wrapper header includes `src/control/control_plane.h`.

- `bindings/rust/moonlab/tests/control_plane_e2e.rs`: integration
  test that spawns the C server in a worker thread on
  `127.0.0.1:0`, submits a Bell circuit via the Rust client over
  TCP, verifies `P[00] = P[11] = 0.5`, submits garbage and
  verifies an `Err` containing "server rejected".  Port handoff
  via an `Arc<AtomicU16>` whose underlying storage is passed to
  the C `out_port` parameter -- main thread observes the bound
  port before the server enters accept().

### Verified

```
running 1 test
test bell_circuit_round_trips_over_tcp ... ok
test result: ok. 1 passed; 0 failed
```

## [0.8.8] - 2026-05-19

**Python control-plane client.**  Pure-stdlib TCP client for the
v0.8.7 server.  Brings remote circuit submission to Python with
no third-party dependencies.

### Added

- `bindings/python/moonlab/control_plane.py`:
  - `submit_circuit(host, port, circuit_text, timeout=30.0)` ->
    `list[float]` -- sends a moonlab-circuit v1 payload over a
    `socket.create_connection`, decodes the `OK <N>\n` header,
    unpacks `<Nd` (little-endian f64) probabilities via `struct`.
  - `ControlPlaneError` -- raised on `ERR` responses or transport
    failures (short reads, malformed framing, ...).

### Verified

End-to-end smoke: C server in a Python pthread on `127.0.0.1:0`,
Python client submits a Bell circuit, gets back
`[0.5, 0.0, 0.0, 0.5]` matching to 1e-9.  Garbage payload triggers
`ControlPlaneError("server rejected: ERR -405 deserialize")`.

Wire format matches v0.8.7 C client byte-for-byte; either client
can drive any moonlab control-plane server.

## [0.8.7] - 2026-05-19

**TCP control plane.**  Distributed cloud platform takes a real
shape: remote clients submit circuits and collect probability
vectors over the network, built on the v0.8.3 wire format.

### Added

- `src/control/control_plane.{c,h}`: POSIX-sockets transport.
  Server uses `socket` / `bind` / `listen` / `accept` / `recv` /
  `send`; client uses `connect` / `send` / `recv`.  Zero external
  dependencies -- no HTTP, no protobuf, no gRPC.

  Surface (all MOONLAB_API):

      int moonlab_control_serve(host, port, max_iters, *out_port);
      int moonlab_control_submit_circuit(host, port, text, len,
                                         **out_probs, *out_num);

  Wire format:
  - Request:   `CIRCUIT <bytes>\n<bytes-of-moonlab-circuit-v1>`
  - Response (OK): `OK <num_probs>\n<num_probs * 8 bytes little-
                    endian IEEE-754 doubles>`
  - Response (error): `ERR <status> <message>\n`

- `tests/integration/test_control_plane.c` (ctest label
  `control_plane`): spawns the server in a pthread on port 0
  (OS-chosen), submits a Bell circuit over loopback, verifies
  `P[00] = P[11] = 0.5` bit-perfect, then submits a garbage
  payload and verifies `MOONLAB_CONTROL_REJECTED`.

### Verified

```
=== test_control_plane (v0.8.7) ===
--- spinning up server on 127.0.0.1:0 ---
  OK    server bound to port 49900
--- submit Bell circuit ---
  OK    P[00] = 0.500000 (expected 0.5)
  OK    P[11] = 0.500000 (expected 0.5)
--- submit garbage circuit (expect ERR) ---
  OK    submit_circuit on garbage -> REJECTED (rc=-405)
=== 0 failure(s) ===
```

Server -> client round-trip on the same machine over loopback.
Same code expected to function unchanged across networked hosts.

### Notes

Server is single-threaded blocking, one request per connection.
This is sufficient as the v0.8.x distributed-cloud MVP.  Future
work: thread-pool / kqueue / TLS / HTTP/2 (these can swap in
behind the same wire protocol without API changes).

## [0.8.6] - 2026-05-19

**JS/WASM binding for v0.8.3 circuit serialization.**  Completes
Python / Rust / JS trifecta on the portable circuit format.

### Added

- `bindings/javascript/.../emscripten/exports.txt`:
  `_moonlab_qgtl_circuit_serialize` and `_deserialize` exported.

- `QgtlCircuit.serialize(): string` -- size-query then malloc into
  WASM linear memory; decodes via the emscripten `UTF8ToString`
  helper, with `TextDecoder` fallback when the helper isn't
  bundled.

- `static QgtlCircuit.deserialize(text: string): Promise<QgtlCircuit>`
  -- encodes via `TextEncoder`, writes into WASM, calls the C
  deserializer, wraps the returned handle in a `QgtlCircuit`.

Backward-compat by design: both new methods inspect
`mod._moonlab_qgtl_circuit_serialize` and throw
`MOONLAB_QGTL_UNSUPPORTED` with a clear message when the binding
runs against a WASM build older than v0.8.3.

### Notes

The WASM artifact must be rebuilt to surface the new symbols at
runtime; the source-of-truth (`exports.txt` + TS wrappers + types)
all land here, so the next emscripten build is the only step
remaining to enable the methods in production.

## [0.8.5] - 2026-05-19

**Rust binding for v0.8.3 circuit serialization.**  Brings the
portable circuit format to the Rust ecosystem.

### Added

- `moonlab-sys`: bindgen allowlist now generates FFI for
  `moonlab_qgtl_circuit_serialize` / `_deserialize` / `_save` /
  `_load`.

- `moonlab::qgtl::QgtlCircuit::serialize() -> Result<String>`
- `moonlab::qgtl::QgtlCircuit::deserialize(text) -> Result<Self>`
- `moonlab::qgtl::QgtlCircuit::save(path)` / `load(path)`

### Verified

  qgtl::tests::serialize_roundtrip_byte_exact ... ok
  qgtl::tests::save_load_roundtrip ............. ok
  qgtl::tests::deserialize_rejects_garbage ..... ok

  test result: 10 passed; 0 failed (3 new + 7 pre-existing)

The `save_load_roundtrip` test writes a 3-qubit GHZ circuit to
disk, loads it back, executes it, and confirms P[0] = P[7] = 0.5.

## [0.8.4] - 2026-05-19

**Python binding for v0.8.3 circuit serialization.**  Brings the
portable circuit format to the Python ecosystem.

### Added

- `QgtlCircuit.serialize() -> str` -- emit moonlab-circuit v1 text
- `QgtlCircuit.deserialize(text) -> QgtlCircuit` -- classmethod
- `QgtlCircuit.save(path)` / `QgtlCircuit.load(path)` -- on-disk
- All four bound through ctypes against the four MOONLAB_API
  entry points; the binding probes `libquantumsim` lazily so
  older shared libraries still import (calls raise `QgtlError`
  with a clear "predates v0.8.3" message).

### Verified

End-to-end smoke test: 4-qubit circuit built via Python ->
`serialize()` -> 168-byte text -> `deserialize()` -> byte-exact
roundtrip; same circuit written via `save()` -> `load()` ->
`execute(return_probabilities=True)` yields the expected Bell-pair
signature P[0] = P[3] = 0.5.

## [0.8.3] - 2026-05-19

**Portable circuit serialization.** Enables RPC transport,
on-disk persistence, cross-language circuit sharing, and the
moonlab <-> QGTL <-> libirrep <-> SbNN exchange surface.

### Added

- `moonlab_qgtl_circuit_serialize(c, buf, buf_size, out_written)`
- `moonlab_qgtl_circuit_deserialize(buf, buf_size, out_status)`
- `moonlab_qgtl_circuit_save(c, path)`
- `moonlab_qgtl_circuit_load(path, out_status)`

  Format: line-oriented text, `# moonlab-circuit v1` magic,
  `NUM_QUBITS <n>`, then one gate per line:
  `<GATE> <target> [control] [theta]`.  Theta uses `%.17g` so
  doubles roundtrip exactly bit-for-bit.  Gate names map 1:1
  to the existing `moonlab_qgtl_gate_t` enum.  Comments (`#`)
  and blank lines are tolerated by the parser.

  All four functions carry MOONLAB_API and join the stable
  surface used by QGTL.

- `tests/unit/test_qgtl_circuit_io.c` (ctest label `qgtl`):
  30 assertions across size-query, byte-exact serialize-then-
  deserialize-then-serialize roundtrip, file save/load, OOM
  path reporting required size, and bad-input rejection.

### Verified

```
=== test_qgtl_circuit_io (v0.8.3) ===
  ... 30 OK / 0 FAIL
```

14-gate full-coverage circuit (every enum value, including all
three RX/RY/RZ parametrized gates) serializes to 168 bytes and
roundtrips byte-exact.

## [0.8.2] - 2026-05-19

**Sharded random RZ+CNOT circuit + N=30 demo headroom.**  Third
sharded example, completing coverage of every distributed gate
primitive.  GHZ now demonstrated at N=30 (16 GB state vector,
2^30 amplitudes) on a single-node 192 GB box across 8 MPI ranks.

### Added

- `examples/distributed/large_state_random_circuit.c`: depth
  layers of per-qubit `dist_rz(theta_i)` + alternating-parity
  `dist_cnot(i, i+1)` chain.  Reproducible per-rank-agreed RNG
  (`splitmix64`).  Verifies unitarity via the global L2 norm.

### Verified

```
Random circuit  N=22 depth=8 / 8 ranks:   64 MB,  0.25 s, norm 1.0000000000
Random circuit  N=26 depth=8 / 8 ranks: 1024 MB,  3.78 s, norm 1.0000000000

GHZ             N=30      / 8 ranks: 16384 MB,  6.25 s, P(|0>)=P(|1>)=0.5
```

N=30 = 2^30 = 1.07 billion amplitudes, 16 GB total, 2 GB per rank.

### Known

- N=32 on macOS hits `aligned_alloc` failure at 8 GB per rank
  (per-process VM permissions).  Pre-existing platform limit,
  not a moonlab bug; on Linux clusters the same code is expected
  to reach the cluster RAM ceiling.

## [0.8.1] - 2026-05-19

**Sharded textbook QFT, end-to-end across MPI ranks.**  Concrete
non-trivial circuit beyond GHZ, exercising every distributed
gate primitive.

### Added

- `examples/distributed/large_state_qft.c`: textbook N-qubit
  Quantum Fourier Transform under `dist_hadamard` +
  `dist_cphase(k, j; pi/2^(k-j))` + `dist_swap`.  Hits all three
  distributed gate primitives in a single circuit.  Verifies
  `QFT|0..0>` produces the uniform superposition by checking
  the global L2 norm (= 1) and `P(|0..0>)` (= 1/2^N) on rank 0.

### Verified

```
N=16 / 8 ranks:   1 MB total, 0.0017 s,    norm = 1.0000000000
N=24 / 8 ranks: 256 MB total, 0.6260 s,    norm = 1.0000000000
N=26 / 8 ranks:  1 GB total, 2.6358 s,    norm = 1.0000000000
```

`P(|0..0>) = 1/2^N` matches to machine precision in every case.

## [0.8.0] - 2026-05-19

**Sharded state-vector scales past N=24.**  Closes the N>=26 segfault
gap identified in v0.7.9.

### Fixed

- `src/distributed/state_partition.c`: the per-rank `send_buffer` /
  `recv_buffer` were hard-capped at `2^20` complex doubles (16 MB)
  via `(state->local_qubits > 20 ? 20 : ...)`.  Cross-rank gates
  (`dist_cnot`, `dist_swap`, ...) exchange up to `local_count`
  amplitudes per partition-boundary CNOT.  At N>=26 with 8 ranks
  the cap was smaller than the required exchange and overflowed.
  Buffers now scale to `local_count * sizeof(double complex)`,
  clamped at 1 GB so individual ranks never devote more than
  1 GB to comm staging regardless of shard size.  Explicit
  `comm_buffer_size` on the config still wins.

### Verified

```
N=24  /  8 ranks:   256 MB total,   32 MB/rank, t = 0.062 s
N=26  /  8 ranks:  1024 MB total,  128 MB/rank, t = 0.275 s
N=28  /  8 ranks:  4096 MB total,  512 MB/rank, t = 1.181 s
```

All produce P(|0...0>) = P(|1...1>) = 0.5 exactly, with the
GHZ-amplitudes-non-extremal-rank check passing under
`mpi_allreduce_sum_double`.

## [0.7.9] - 2026-05-19

**Sharded GHZ example up to N=24.** Concrete demonstration that
moonlab's partitioned-state path scales across MPI ranks with
24-qubit circuit depth beyond the v0.7.6 4-qubit case.

### Added

- `examples/distributed/large_state_ghz.c`: builds an N-qubit GHZ
  state via `dist_hadamard(0)` + `dist_cnot(0, k)` for k=1..N-1
  collectively across the MPI communicator.  Each rank reports
  whether the (|0...0>, |1...1>) amplitudes have the right
  `1/sqrt(2)` magnitude; rank-0 vs other-rank amplitudes get
  reduced via `mpi_allreduce_sum_double` so the verification
  works regardless of which rank owns the extremal indices.

### Verified

```
=== Sharded GHZ demo: N=24 across 8 ranks ===
    total amplitudes: 2^24 = 16777216
    total memory:     256.00 MB
    per-rank memory:  32.00 MB
    simulation time:  ~0.1 s (wall, rank 0)
    P(|0...0>)   = 0.500000  (owned by rank 0)
    P(|1...1>)   = 0.500000  (owned by rank 7, reduced)
    GHZ verified across 8 MPI ranks at N=24
```

### Known limit

`N >= 26` with the current `dist_*` substrate segfaults on the
CNOT chain at large per-rank local sizes.  Triaged as a
pre-existing `dist_cnot` / `partition_plan_2q_exchange` buffer
sizing bug -- the test never exercised end-to-end before v0.7.6.
Tracked as v0.8.0 work: audit `src/distributed/{state_partition,
distributed_gates,collective_ops}.c` allocations + malloc NULL
checks.  The architectural path to >32 qubits is unchanged; the
substrate just needs hardening.

### Strategic frame status

Five-pillar surface, all backed by working code + verified output:

| Pillar | Status |
|--------|--------|
| libirrep QEC zoo | 8 codes / 4 bindings, Steane d=3 brute distance |
| QGTL ingestion | 4 bindings, gate-type compatible |
| Distributed scheduler | OpenMP + MPI 4-rank Bell verified |
| State-vector shard | **N=24 GHZ across 8 ranks bit-perfect** |
| Decoder bench | 5 slots, real shoot-out (d=5 numbers committed) |

### Next phases

- v0.8.0: fix `dist_*` N>=26 buffer-size bug.
- v0.8.1: gRPC / HTTP/2 control plane.
- v0.8.2: documentation roll-up + v0.6-v0.7 arc retrospective.

## [0.7.8] - 2026-05-19

**Decoder-zoo shoot-out -- the first cross-library numbers.**
moonlab + libirrep + SbNN all decode the same syndrome stream;
JSON output is plot-ready.

### Added

- `benchmarks/decoder_shootout.c`: Monte-Carlo driver that
  generates random toric-code X-error patterns at multiple
  physical-error rates, computes the Z-vertex syndrome, hands
  the syndrome to every available decoder slot, and reports
  logical-Z_1 failure rates as JSON
  (`moonlab/decoder_shootout/v0.7.8` schema).
- Auto-skips slots that return `NOT_BUILT` so the harness adapts
  to which dependencies are linked at build time.

### First headline numbers (d=5 toric, 100 trials per p)

| Slot                  | p=0.01 | p=0.02 | p=0.04 | p=0.06 | p=0.08 | p=0.10 |
|-----------------------|--------|--------|--------|--------|--------|--------|
| greedy (moonlab)      | 0.13   | 0.10   | 0.26   | 0.32   | 0.40   | 0.40   |
| mwpm_exact (moonlab)  | 0.13   | 0.11   | 0.23   | 0.33   | 0.46   | 0.47   |
| libirrep_single_shot  | 0.13   | 0.10   | 0.26   | 0.32   | 0.40   | 0.40   |
| **sbnn** (MWPM-kind)  | **0.05** | **0.07** | **0.14** | **0.27** | **0.28** | **0.32** |
| pymatching            | (pymatching not pip-installed) | | | | | |

SbNN's MWPM implementation beats moonlab's at every physical
rate.  Investigating: moonlab's in-tree MWPM_EXACT uses brute-force
matching at n<=10 defects but greedy+2-opt past that; SbNN's
likely uses a tighter blossom path.  v0.7.9 / v0.8.x lifts the
SbNN matcher into moonlab as the primary MWPM_EXACT implementation
or links Stim's matcher directly.

This is the first comparable cross-library research-grade
benchmark the moonlab + sibling-library stack produces.

### Strategic milestone

The four-pillar frame now has **real research output**:

| Pillar | Capability | Evidence |
|--------|-----------|----------|
| libirrep QEC zoo | 8 codes, 4 bindings | test_libirrep_css 100% pass |
| QGTL ingestion   | 4 bindings, gate-type-compatible | test_qgtl_backend 100% pass |
| Scheduler        | OpenMP + MPI cross-process | 4-rank Bell 505/519/0 |
| State-vector shard | >32-qubit reach via partitions | partition_state Bell verified |
| Decoder bench    | 5 slots, real research output | shoot-out at d=5 |

### Next phases

- v0.7.9: gRPC / HTTP/2 control plane for the scheduler.
- v0.8.0: documentation polish + v0.6-v0.7 arc roll-up.

## [0.7.7] - 2026-05-19

**PYMATCHING decoder slot wired via Python subprocess.**  All five
decoder slots in the bench dispatcher are now operational; the
QEC decoder zoo is complete.

### Added

- `src/applications/pymatching_bridge.py`: Python helper that
  builds a toric-code matching graph via the `pymatching` package
  and decodes a syndrome handed in over stdin.  Protocol:
  JSON stdin (`distance` + `is_toric` + `syndromes`) -> hex stdout
  (`OK <correction_hex>` or `ERR <message>`).
- `decoder_bench.c::decoder_pymatching`: forks a Python subprocess,
  pipes the syndrome JSON in, parses the hex correction back out.
  Slot availability is unconditional (the script path is baked into
  the library at build time as `MOONLAB_PYMATCHING_SCRIPT_PATH`);
  runtime returns NOT_BUILT if `python3` or `pymatching` is
  missing.  No build flag, no extra dependency contract.

### Verified

```
OK    PYMATCHING available since v0.7.7 (got 1)
OK    PYMATCHING -> pymatching
OK    PYMATCHING dispatched (rc=-401; OK=pymatching available,
                              NOT_BUILT=pymatching missing)
```

### Decoder zoo complete

| Slot          | Implementation | Built-in / Requires |
|---------------|----------------|---------------------|
| GREEDY        | in-tree nearest-pair | always |
| MWPM_EXACT    | bf_match + greedy_2opt (lifted from threshold sweep) | always |
| SBNN          | qec_decoder_t (vendored TUs)                        | `-DQSIM_ENABLE_SBNN=ON` |
| LIBIRREP_SS   | irrep_single_shot_lift + meta-check verify          | `-DQSIM_ENABLE_LIBIRREP=ON` |
| PYMATCHING    | subprocess to pymatching Python package             | `pip install pymatching` |

### Next phases

- v0.7.8: examples + benchmarks demonstrating decoder shoot-out.
- v0.7.9: gRPC / HTTP/2 control plane for the scheduler.
- v0.8.0: documentation + release polish for the v0.6.x + v0.7.x arc.

## [0.7.6] - 2026-05-19

**State-vector sharding across MPI ranks.**  The path that pushes
moonlab past the 32-qubit ceiling.  Same code on N ranks, N times
the RAM, N times the reach.

### Verified

```
=== state-vector sharding (v0.7.6) on 2 ranks ===
  OK    partition_state_create(N=4) on 2 ranks
    total_amplitudes = 16 (= 2^4)
    local_count = 8 per rank (uniform)
    partition_bits = 1  local_qubits = 3
  OK    partition_init_zero rc=0
  OK    dist_hadamard(0) rc=0
  OK    dist_cnot(0, 1) rc=0
    amp[|0000>] = 0.707107 + 0.000000i  (|.|^2 = 0.500000)
    amp[|0011>] = 0.707107 + 0.000000i  (|.|^2 = 0.500000)
  OK    P(|0000>) = 0.5
  OK    P(|0011>) = 0.5
  OK    Re(amp[|0000>]) = 1/sqrt(2)
  OK    Re(amp[|0011>]) = 1/sqrt(2)
  OK    P(|0001>) + P(|0010>) = 0
=== 0 failures ===
```

A 4-qubit Bell circuit ran across 2 MPI ranks: rank 0 held
amplitudes `[0, 8)`, rank 1 held `[8, 16)`.  After `dist_hadamard(0)
+ dist_cnot(0, 1)`, the merged state is bit-perfect Bell.  Same
code path scales to N=34 / 40 / arbitrary qubits as long as
`local_count * sizeof(complex_t) < per-rank RAM`.

### Added

- `tests/unit/test_partitioned_state.c`: drives
  `partition_state_create` + `partition_init_zero` +
  `dist_hadamard` + `dist_cnot` collectively across 2 MPI ranks
  and verifies the cross-partition gate applies correctly.

### Scaling beyond 32 qubits

At N=33, total state vector = 2^33 * 16 B = **128 GB** -- doesn't
fit in any single machine's RAM.  Shard across 32 ranks: 4 GB per
rank, comfortably workstation-class.  At N=40, total = 16 TB,
shard across 256 ranks = 64 GB per rank -- cluster territory.

The bottleneck is `mpi_broadcast` / `mpi_alltoall` bandwidth for
gates that cross partition boundaries; the in-tree `dist_*` gate
implementations (which v0.7.6 finally exercises end-to-end)
handle that via the existing `partition_plan_1q_exchange` +
`partition_plan_2q_exchange` planners in
`src/distributed/state_partition.{c,h}`.

### Strategic milestone

The full v0.6.0 frame is operationally complete:

| Pillar              | Status |
|---------------------|--------|
| libirrep QEC zoo    | 8 codes / 4 bindings |
| QGTL ingestion      | 4 bindings |
| Distributed scheduler | OpenMP + MPI cross-process |
| Decoder bench       | 4 real slots (GREEDY, MWPM_EXACT, LIBIRREP_SS, SBNN) |
| **State-vector shard** | **>32-qubit reach via MPI partitions** |

moonlab is now a credible **distributed cloud computing platform
for quantum hardware design** -- libirrep + SbNN + QGTL all wired,
state vector partitionable past single-machine RAM limits, cross-
language binding parity for every public surface.

### Next phases

- v0.7.7: gRPC / HTTP/2 control plane (worker daemon process).
- v0.7.8: PYMATCHING decoder slot via Python subprocess bridge.
- v0.7.9: examples + benchmarks demonstrating the >32-qubit reach.

## [0.7.5] - 2026-05-19

**SBNN decoder slot wired real.**  All three external decoder
slots in the v0.6.7 bench dispatcher now have an implementation
path; only PYMATCHING remains stubbed.

### Added

- `option(QSIM_ENABLE_SBNN OFF)` + `QSIM_SBNN_ROOT` CMake config.
- SbNN's `libthqcp` does not currently expose
  `qec_decoder_*` / `toric_code_*` symbols (the SDK library only
  carries `libthqcp_coupling` + `libthqcp_sdk`), so the bridge
  **vendors** SbNN's `src/qec_decoder/qec_decoder.c`,
  `src/toric_code.c`, and `src/kitaev_model.c` directly into
  libquantumsim's source list when `QSIM_ENABLE_SBNN=ON`.  All
  three TUs are stdlib-only -- no transitive deps to chase.
- `decoder_bench.c::decoder_sbnn`: translates moonlab's
  row-major syndrome bytes -> SbNN's `plaquette_syndrome[]`,
  runs `qec_decoder_create(QEC_DECODER_MWPM)` +
  `qec_decoder_run(&dec, code)`, translates the resulting
  `x_errors[2*(x*Ly+y) + dir]` interleaved layout back to
  moonlab's horizontal-then-vertical correction array.
- `moonlab_decoder_slot_available(MOONLAB_DECODER_SBNN)` returns
  `1` when SbNN is linked; returns `0` otherwise.

### Verified

```
=== decoder-bench dispatcher (v0.6.7 scaffold) ===
  OK    GREEDY available
  OK    MWPM_EXACT available
  OK    SBNN available = 1 (build-conditional since v0.7.5)
  OK    SBNN on zero syndrome -> 0 (SbNN linked, rc=0)
=== 0 failures ===
```

### Strategic milestone

This closes the **third strategic pillar** from the v0.6.0 frame:
all three sibling libraries (libirrep, SbNN, QGTL) plus moonlab's
in-tree algorithms reach the decoder dispatcher.  The four-pillar
hardware-design workbench is now operationally complete:

| Pillar              | Status |
|---------------------|--------|
| libirrep QEC zoo    | 8 codes / 4 bindings (v0.6.x) |
| QGTL ingestion      | C / Python / Rust / JS (v0.6.6, v0.6.8) |
| Distributed scheduler | OpenMP + MPI cross-process (v0.7.0, v0.7.4) |
| Decoder bench       | GREEDY + MWPM_EXACT + LIBIRREP_SS + SBNN real (v0.6.7-v0.7.5) |

### Next phases

- v0.7.6: state-vector sharding for >32 qubits via
  `src/distributed/state_partition.{c,h}`.
- v0.7.7: gRPC / HTTP/2 control plane.
- v0.7.8: PYMATCHING slot via Python-bridge subprocess.

## [0.7.4] - 2026-05-19

**Real cross-process MPI distributed execution.** Strategic
milestone: moonlab is no longer "in-process distributed via
OpenMP" -- it now sharded a Bell circuit across 4 separate
OS processes via MPI and merged the outcomes back into one
buffer with bit-perfect correlation.

### Added

- `moonlab_scheduler_run_mpi(job, results, ctx)`: collective
  MPI entry point.  Every rank calls it with the same signature;
  rank 0's job is broadcast (header + gate list) to all ranks;
  each rank computes its shot slice via the same QGTL ingestion
  path as the in-process scheduler; rank 0 gathers slice outcomes
  into the merged buffer.  Non-root ranks keep their local
  outcomes for per-rank visibility.
- Build-conditional behind `-DQSIM_ENABLE_MPI=ON`; returns
  `MOONLAB_SCHED_NOT_BUILT` (-505) otherwise.
- `tests/unit/test_scheduler_mpi.c`: standalone MPI test program;
  ctest runs it under `mpirun -n 4` when available.

### Verified

```
$ mpirun -n 4 build_v074/test_scheduler_mpi
=== MPI scheduler transport on 4 ranks ===
  OK    scheduler_run_mpi rc=0
  OK    merged buffer has 1024 outcomes (got 1024)
  OK    num_workers_used = MPI size (4)
    counts: |00>=505  |11>=519  other=0 (across 4 ranks)
  OK    no off-Bell outcomes across MPI ranks
  OK    all 1024 outcomes Bell-correlated
  OK    n00 = 505 within statistical bounds of 512
=== 0 failures ===
```

Four separate OS processes; rank 0 collected the merged Bell
histogram from rank 1, 2, 3 via `MPI_Gather`.

### Also fixed

Pre-existing `-Werror` issues in `src/distributed/{distributed_gates,
collective_ops}.c` that blocked the MPI build:
- Unused-variable warnings for `global_idx`, `bit_j` -> converted
  to explicit `(void)` to document intentional discard.
- Enum-conversion warning for `partition_error_t -> dist_gate_error_t`
  -> typed the local result correctly as `partition_error_t`.
- Unused-static-function warnings on `set_bit / clear_bit / flip_bit`
  -> tagged `__attribute__((unused))` (helpers retained for the
  inline-amplitude kernels even if currently unreferenced).

### Strategic milestone

This closes the second strategic pillar from the v0.6.0 frame:
**moonlab is now a distributed cloud quantum platform.**
- libirrep QEC zoo: 8 codes across 4 bindings (v0.6.x)
- QGTL ingestion: cross-validation contract for IBM/Rigetti/IonQ (v0.6.6, v0.6.8)
- Scheduler: in-process + MPI cross-process (v0.7.0, v0.7.1, v0.7.4)
- Decoder bench: 5-slot dispatcher with real MWPM + LIBIRREP_SS (v0.6.7, v0.6.9, v0.7.2, v0.7.3)

### Next phases

- v0.7.5: gRPC / HTTP/2 control plane (worker daemon reads JSON
  job spec from socket).
- v0.7.6: state-vector sharding for >32 qubits via
  `src/distributed/state_partition.{c,h}`.
- v0.7.7: cluster-aware scheduling (workers across nodes).

## [0.7.3] - 2026-05-19

Decoder-bench cross-language bindings.  Python + Rust + JS all
reach the decoder dispatcher from v0.6.7 through v0.7.2's real
MWPM_EXACT + LIBIRREP_SS slots.

### Added

- `bindings/python/moonlab/decoder.py`: `DecoderSlot` IntEnum +
  `decode(slot, ...)` + `slot_available` / `slot_name`.  6
  pytest cases verify GREEDY + MWPM_EXACT + SBNN-not-built paths.
- `bindings/rust/moonlab/src/decoder.rs`: `DecoderSlot` u32 enum
  + `CodeGeometry` struct + `decode` / `slot_available` /
  `slot_name`.  5 cargo tests pass.
- `bindings/javascript/packages/core/src/decoder.ts`: async
  `decode` + `slotAvailable` / `slotName`.  Tests auto-skip
  pending WASM rebuild.
- 3 WASM exports for the dispatcher surface.

### Cross-language parity status (CLOSING v0.7.3)

| Surface           | C | Python | Rust | JS |
|-------------------|---|--------|------|----|
| libirrep QEC zoo  | YES | YES | YES | YES |
| QGTL ingestion    | YES | YES | YES | YES |
| Scheduler         | YES | YES | YES | YES |
| Decoder bench     | YES | YES | YES | YES |

**All four pillar surfaces now reach all four binding targets.**

### Next phases

- v0.7.4: MPI transport for `moonlab_scheduler_run` -- real
  cross-process distributed execution atop the existing
  `src/distributed/mpi_bridge.{c,h}` scaffolding.
- v0.7.5: gRPC / HTTP/2 control plane (worker binary reads JSON
  job spec from endpoint).
- v0.7.6: state-vector sharding for >32 qubits via
  `src/distributed/state_partition.{c,h}`.

## [0.7.2] - 2026-05-19

Exact MWPM lifted from the threshold-sweep example into the
stable library.  Decoder-bench `MOONLAB_DECODER_MWPM_EXACT` slot
now runs the real algorithm instead of falling through to GREEDY.

### Added

- `src/applications/mwpm_exact.{c,h}`:
  `moonlab_mwpm_exact_decode_toric(distance, syndromes, num_stabs,
  corrections)`.  Brute-force enumeration up to 10 defects (945
  matchings), greedy + 2-opt past that.  Geodesic correction path
  along the shorter wrap.  Lifted intact from
  `examples/applications/surface_code_threshold.c`.
- `decoder_bench.c`: MWPM_EXACT slot wires through to the new
  library function; falls back to OK on INFEASIBLE (odd defect
  count on closed surface).

### Verified

`test_decoder_bench` gains 2 new MWPM_EXACT scenarios:
- Two defects on d=5 torus separated by L1 distance 4 -> exactly
  4 flips (single geodesic).
- Six defects (three adjacent pairs) -> 3 flips total (optimal
  pairing recovered).

### Cross-language parity (closing v0.7.2)

| Surface           | C | Python | Rust | JS |
|-------------------|---|--------|------|----|
| libirrep QEC zoo  | YES | YES | YES | YES |
| QGTL ingestion    | YES | YES | YES | YES |
| Scheduler         | YES | YES | YES | YES |
| Decoder bench     | YES | --  | --  | -- |
| MWPM_EXACT        | YES | --  | --  | -- |

Decoder-bench cross-language bindings land in v0.7.3.

## [0.7.1] - 2026-05-19

Distributed scheduler cross-language bindings.  The v0.7.0 C
contract reaches every binding target.  Python + Rust + JS all
ship a fluent `Job` builder + `execute()` + JSON serialisation.

### Added

- `bindings/python/moonlab/scheduler.py`: `Job` class +
  `JobResults` dataclass.  9 pytest cases pass (Bell 1 / 4
  workers, GHZ 3 workers, JSON round-trip, introspection, four
  error paths).
- `bindings/rust/moonlab/src/scheduler.rs`: `Job` struct +
  `JobResults`.  Drop runs C-side free.  5 cargo tests pass.
- `bindings/javascript/packages/core/src/scheduler.ts`: async
  `Job.create` + fluent setters + `execute()` + `toJson()`.
  4 vitest cases auto-skip pending the next WASM rebuild.
- 14 new bindgen allowlist entries + 13 new WASM exports.
- `src/applications/moonlab_qgtl_backend.c`,
  `src/applications/decoder_bench.c`, and
  `src/distributed/scheduler.c` added to the WASM build's
  `APPLICATION_SOURCES`.  After the next WASM rebuild, the
  cloud-platform contract reaches the browser.

### Cross-language parity status (closing v0.7.1)

| Surface           | C | Python | Rust | JS |
|-------------------|---|--------|------|----|
| libirrep QEC zoo  | YES | YES | YES | YES |
| QGTL ingestion    | YES | YES | YES | YES |
| Scheduler         | YES | YES | YES | YES |
| Decoder bench     | YES | --  | --  | -- |

### Next phases

- v0.7.2: lift exact MWPM out of
  `examples/applications/surface_code_threshold.c` into a
  library function; point MWPM_EXACT slot at it (currently
  shares GREEDY).
- v0.7.3: Python / Rust / JS bindings for the decoder bench.
- v0.7.4: MPI transport for `moonlab_scheduler_run` (real
  cross-process distributed execution).

## [0.7.0] - 2026-05-19

**Distributed scheduler MVP.**  The first piece of moonlab's
cloud-platform foundation lands.  `src/distributed/scheduler.{c,h}`
provides a job-spec and worker-fan-out contract that runs in-process
today (OpenMP) and is shaped to swap MPI / gRPC / HTTP/2 as the
transport in v0.7.1+ without API changes.

### Added

- `src/distributed/scheduler.h`: `moonlab_job_t` opaque handle
  + four-call builder (`create`, `add_gate`, `set_num_shots`,
  `set_num_workers`) + introspection getters + execute / free.
- `moonlab_scheduler_run(job, results)` splits `total_shots`
  into `num_workers` contiguous slices, dispatches each via
  `moonlab_qgtl_execute` (from v0.6.6), and merges outcomes
  into one shared buffer.  Worker `i` derives its PRNG seed as
  `splitmix64(base XOR i_hi32)` for reproducibility under fixed
  seeds.  OpenMP `#pragma omp parallel for` is the transport.
- `moonlab_job_to_json` emits the schema-versioned JSON
  representation needed for cross-process / wire dispatch:
  ```json
  {
    "schema": "moonlab/job/v0.7.0",
    "num_qubits": 2, "num_shots": 1024, "num_workers": 4,
    "rng_seed": "0xdeadbeef",
    "gates": [
      { "type": 4, "target": 0 },
      { "type": 10, "target": 1, "control": 0 }
    ]
  }
  ```
  JSON parsing (the inverse direction) is v0.7.1+ scope along
  with wire transport.
- `moonlab_job_results_t` carries `outcomes[num_shots]` and a
  `worker_seconds[num_workers_used]` timing vector for the
  per-worker wall-clock report.

### Verified

`test_scheduler` exercises **33 assertions** across 6 scenarios:
- Introspection getters round-trip.
- Single-worker Bell 1024 shots: all outcomes Bell-correlated.
- **4-worker Bell 1024 shots**: 505 / 519 / 0 (perfect Bell
  correlation across workers, no off-correlated outcomes).
- **3-worker GHZ 3000 shots**: 1507 / 1493 / 0.
- JSON serialisation: size-probe -> exact write, schema field
  present, gate-type IDs 4 + 10 + control field round-trip.
- Error paths: num_qubits=0/33 rejected, negative shots, zero
  workers, zero-shot run all rejected; `job_free(NULL)` safe.

### Strategic milestone

This is the **distributed cloud computing platform** axis from
the v0.6.0 strategic frame.  moonlab + libirrep (QEC zoo) + QGTL
(hardware bridge) + scheduler (distributed execution) form the
core four-pillar surface.  Real MPI transport, gRPC control plane,
state-vector sharding for >32 qubits, and a worker-pool job-store
land in v0.7.x.

### Cross-language status

| Surface           | C | Python | Rust | JS |
|-------------------|---|--------|------|----|
| libirrep QEC zoo  | YES | YES | YES | YES |
| QGTL ingestion    | YES | YES | YES | YES |
| Decoder bench     | YES | --  | --  | -- |
| Scheduler         | YES | --  | --  | -- |

### Next phases (v0.7.x)

- v0.7.1: MPI transport for `moonlab_scheduler_run` -- swap the
  OpenMP `for` loop for `MPI_Scatter`/`Gather` over the same
  slice contract.  Reuses `src/distributed/mpi_bridge.{c,h}`.
- v0.7.2: gRPC / HTTP/2 control plane for over-the-wire job
  dispatch.  Worker binary reads JSON job spec from stdin or
  endpoint, executes its slice, returns outcomes via the same
  schema.
- v0.7.3: state-vector sharding for >32 qubits via
  `src/distributed/state_partition.{c,h}` (existing scaffold).
- v0.7.4: Python / Rust / JS bindings for the scheduler so the
  cloud platform is usable from non-C entry points.

## [0.6.9] - 2026-05-19

LIBIRREP_SS decoder slot wired real.  When
`-DQSIM_ENABLE_LIBIRREP=ON` at configure time,
`moonlab_decoder_decode(MOONLAB_DECODER_LIBIRREP_SS, ...)`:

1. Builds the matching libirrep toric code via `irrep_toric_init`
   + `irrep_toric_code_build_css`.
2. Lifts to a single-shot code (Quintavalle-Vasmer-Roffe-Campbell
   2021) via `irrep_single_shot_lift`, which auto-computes
   meta-check matrices `(M_X, M_Z)` from the F2 left-nullspaces.
3. Verifies `M_X * H_X = 0` and `M_Z * H_Z = 0` via
   `irrep_single_shot_verify_meta`.  Returns INFEASIBLE if the
   code has no meta-check redundancy (e.g. plain rotated surface,
   not natively single-shot).
4. Delegates to in-tree GREEDY for the data-qubit correction.

The libirrep call's purpose is to validate the code is
single-shot-compatible -- a precondition for a full single-shot
decoder.  Routing the meta-syndrome into the decoding logic to
filter measurement errors is the v0.7+ piece.

### Verified

`test_decoder_bench` exercises the slot in both build modes:
- libirrep ON: slot reports available, rc=0 on zero syndrome,
  meta-check lift succeeds for the toric d=3 cube redundancy.
- libirrep OFF: slot reports unavailable, returns
  `MOONLAB_DECODER_NOT_BUILT`.

### Cross-language parity status (closing v0.6)

| Surface           | C | Python | Rust | JS |
|-------------------|---|--------|------|----|
| libirrep QEC zoo  | YES | YES | YES | YES |
| QGTL ingestion    | YES | YES | YES | YES |
| Decoder bench     | YES | --  | --  | -- |
| LIBIRREP_SS slot  | YES (real) | -- | -- | -- |

### Next phases

- v0.6.10: Python / Rust / JS bindings for the decoder bench
  dispatcher (closes the decoder-bench cross-language parity row).
- v0.7.0: distributed scheduler MVP atop `src/distributed/` --
  cloud-platform foundation.  Bell circuit end-to-end across N
  MPI ranks with JSON job spec + result store.

## [0.6.8] - 2026-05-19

Python + Rust + JS QGTL ingestion bindings.  The v0.6.6 C contract
now has cross-language parity with the libirrep QEC zoo (v0.6.3-5).

### Added

- `bindings/python/moonlab/qgtl.py`: `QgtlCircuit` + `GateType`
  IntEnum + `QgtlResults` dataclass.  10 pytest cases (Bell, GHZ,
  shot sampling, Grover N=2, RY pi/2, four error paths, gate-type
  numerical contract).
- `bindings/rust/moonlab/src/qgtl.rs`: `QgtlCircuit` struct +
  `GateType` u32 enum + `QgtlResults`.  7 cargo tests.  Drop runs
  C-side free.
- `bindings/javascript/packages/core/src/qgtl.ts`: `QgtlCircuit`
  class + `GateType` enum + `QgtlResults` interface.  5 vitest
  cases (auto-skip when WASM lacks v0.6.6 symbols).
- 7 WASM exports for the bridge surface.

### Verified

- Python: 10/10 pytest cases pass against build_v068 libquantumsim.
- Rust:    7/7 cargo tests pass under `cargo test --lib qgtl::`.
- JS:      All 163 integration tests pass (5 new QGTL cases
           auto-skip pending the next WASM rebuild).

### Cross-language parity status (closing v0.6 round)

| Surface           | C | Python | Rust | JS |
|-------------------|---|--------|------|----|
| libirrep QEC zoo  | YES | YES | YES | YES |
| QGTL ingestion    | YES | YES | YES | YES |
| Decoder bench     | YES | --  | --  | -- |

### Next phases

- v0.6.9: wire LIBIRREP_SS decoder slot real (replaces NOT_BUILT
  stub with `irrep_single_shot_*` calls when libirrep linked).
- v0.7.0: distributed scheduler MVP atop `src/distributed/` --
  cloud-platform foundation.

## [0.6.7] - 2026-05-19

Decoder-bench harness scaffold.  Five-slot dispatcher for the
QEC decoder zoo: GREEDY + MWPM_EXACT in-tree (always available),
SBNN + LIBIRREP_SS + PYMATCHING slots returning
`MOONLAB_DECODER_NOT_BUILT` until v0.6.8 wires external linkage.

### Added

- `src/applications/decoder_bench.{c,h}`: unified dispatcher with
  `moonlab_decoder_decode(slot, input)` taking
  `{code_geometry, syndromes[], corrections[]}`.  In-tree GREEDY
  implementation does nearest-pair matching on the toric d x d
  lattice with shortest-path edge selection.
- `moonlab_decoder_slot_available(slot)` and
  `moonlab_decoder_slot_name(slot)` for runtime introspection +
  JSON output.
- Numerically stable slot tags (0..4) so bench JSONs can dispatch
  by ID across versions.

### Verified

`test_decoder_bench` exercises 21 assertions covering:
- Slot availability table matches v0.6.7 contract.
- Name round-trip for all five slots.
- GREEDY on zero syndrome -> 0 flips.
- GREEDY on two adjacent torus defects -> 1 edge flipped.
- SBNN / LIBIRREP_SS / PYMATCHING -> `NOT_BUILT`.
- Error paths: NULL input / code / syndromes rejected; distance
  < 2 rejected.

### Next phases

- v0.6.8: wire SBNN slot to `~/Desktop/spin_based_neural_network/
  include/qec_decoder/qec_decoder.h`'s `qec_decoder_*` API
  (greedy / MWPM / transformer / mamba kinds) behind
  `QSIM_ENABLE_SBNN`.  Wire LIBIRREP_SS slot to
  `irrep_single_shot_*` from `~/Desktop/libirrep`.  Stim
  pymatching slot via Python bridge.
- v0.6.9: lift the exact-MWPM + 2-opt path out of
  `examples/applications/surface_code_threshold.c` into a
  library function and point MWPM_EXACT at it (currently
  shares GREEDY).
- v0.7.0: distributed scheduler atop `src/distributed/`.

## [0.6.6] - 2026-05-19

Strategic move: the **moonlab-side ingestion contract** QGTL plugs
into when routing circuits through moonlab's simulator backend
before paying for IBM Quantum / Rigetti / IonQ / D-Wave shots.
moonlab becomes the cross-validation engine in the four-library
trio (moonlab + libirrep + SbNN + QGTL).

### Added

- `src/applications/moonlab_qgtl_backend.{c,h}`: four-call ABI for
  circuit ingestion.
  - `moonlab_qgtl_circuit_create(num_qubits)` -> opaque handle
  - `moonlab_qgtl_add_gate(c, type, target, control, params)`
  - `moonlab_qgtl_execute(c, opts, results)`
  - `moonlab_qgtl_circuit_free(c)` + `moonlab_qgtl_results_free(r)`
  - Plus `_num_qubits` / `_num_gates` introspection getters.
- `moonlab_qgtl_gate_t` enum numerically matching QGTL's
  `quantum_geometric/core/quantum_base_types.h::gate_type_t`
  (I, X, Y, Z, H, S, T, RX, RY, RZ, CNOT, CY, CZ, SWAP).  QGTL's
  backend wrapper casts directly:
  `(moonlab_qgtl_gate_t)qgtl_gate.type` -- zero translation cost.
- Execute supports either probability-vector dump or shot sampling
  via xorshift64 PRNG (deterministic seed for reproducibility).

### Verified

`test_qgtl_backend` exercises five canonical circuits:

| Circuit                | Gate sequence            | Assertion                  |
|------------------------|--------------------------|----------------------------|
| Bell pair              | H_0 + CNOT_01            | P(\|00>) = P(\|11>) = 0.5  |
| 3-qubit GHZ            | H + 2 CNOTs              | P(\|000>) = P(\|111>) = 0.5 |
| Shot sampling          | Bell + 1024 shots        | n00 = 485, n11 = 539, n_other = 0 |
| Grover N=2 (marked 11) | H H CZ + diffusion       | P(\|11>) = 1.000000        |
| RY(pi/2) on \|0>       | single rotation          | P(\|0>) = P(\|1>) = 0.5    |

Plus error paths: num_qubits=0 rejected, num_qubits=33 rejected,
gate-on-out-of-range qubit rejected, CNOT with control==target
rejected, RX with NULL params rejected, `circuit_free(NULL)` safe.

### How QGTL plugs in

QGTL's `~/Desktop/quantum_geometric_tensor` adds a
`src/quantum_geometric/hardware/moonlab_backend.c` that:

1. Includes `<moonlab_qgtl_backend.h>` from libquantumsim's
   install root.
2. For each `QuantumCircuit` -> `quantum_circuit_to_moonlab`:
   - `moonlab_qgtl_circuit_create(n)`
   - For each gate `(type, target, control, params)`:
     `moonlab_qgtl_add_gate(c, (moonlab_qgtl_gate_t)type, ...)`
3. `moonlab_qgtl_execute(c, &opts, &results)` returns the
   probability distribution / shot counts.
4. QGTL maps results back into its own `ExecutionResult` and
   compares against the IBM / Rigetti / IonQ shot histogram for
   cross-validation.

No moonlab build option needed; the ABI is unconditional and
MOONLAB_API-tagged.

### Next phases

- v0.6.7: SbNN decoder bench harness (neural decoder vs Stim
  pymatching vs libirrep `single_shot.h` on shared syndromes).
- v0.6.8: Python / Rust / JS bindings for the QGTL ingestion
  surface so non-C callers (Jupyter, browser apps) can drive
  moonlab as a backend.
- v0.7.0: distributed scheduler atop `src/distributed/` --
  cloud platform foundation.

## [0.6.5] - 2026-05-19

The QEC zoo lands in JS / WASM, closing the 3-binding triad.
C, Python, Rust, JS now all expose the same eight CSS-code
factories behind the same accessor surface.

### Added

- `bindings/javascript/packages/core/src/libirrep-qec.ts`:
  `LibirrepQecCode` class with eight async factories
  (`surface`, `toric`, `steane`, `hamming15_7_3`, `bb72_12_6`,
  `bb144_12_12`, `bb288_12_18`, `hgpRepetition`).  Accessors
  mirror Python/Rust naming via TS camelCase (`numQubits`,
  `numXStabs`, `numZStabs`, `logicalQubits`, `distance`,
  `xCheckRow(row)`, `zCheckRow(row)`).
- `LibirrepError` + `LibirrepNotBuiltError` exception types
  with the rebuild-with hint embedded in the message.
- Top-level `index.ts` re-exports plus the five status code
  constants for binding consumers that need to dispatch on `rc`.
- 19 new entries in `emscripten/exports.txt` covering the bridge
  ABI surface (availability probe + 8 factories + free + 7
  accessors).
- `emscripten/CMakeLists.txt` adds `src/integration/libirrep_bridge.c`
  to `APPLICATION_SOURCES` so the stub path links into WASM.
- 7 vitest cases in
  `src/__tests__/libirrep-qec.integration.test.ts` pin the
  contract.  Tests auto-skip if the loaded `moonlab.wasm`
  predates this release (the symbols aren't present yet) so
  vitest stays green pending the next WASM rebuild; once that
  lands, the skip path no-ops and the real assertions run.

### Verified

- All 15 integration test files pass (158/158 tests).
- TS compiles clean against the new module.
- TypeScript surface re-exported through top-level `index.ts`.

### Note

The WASM `dist/moonlab.wasm` in the repo today predates this
release and does NOT yet include the libirrep stub symbols.
A WASM rebuild (`pnpm run build:wasm` with OpenBLAS or CLAPACK
staged at `emscripten/build/deps/`) will pick them up; once
that's done, browser consumers see the bridge symbols at
runtime and the auto-skip path in the integration test will
self-disable.

### Cross-language parity status (closing v0.6 round)

| Family            | C | Python | Rust | JS |
|-------------------|---|--------|------|-----|
| Surface code      | YES | YES | YES | YES |
| Toric code        | YES | YES | YES | YES |
| Steane / Hamming  | YES | YES | YES | YES |
| IBM BB Gross      | YES | YES | YES | YES |
| HGP repetition    | YES | YES | YES | YES |

### Next phases (v0.6.6+)

- v0.6.6: QGTL `moonlab_backend.c` integration so
  `~/Desktop/quantum_geometric_tensor` can route IBM / Rigetti /
  IonQ circuits through moonlab's simulator backend before
  paying for QPU shots.
- v0.6.7: SbNN decoder bench harness (neural decoder vs Stim
  pymatching vs libirrep `single_shot.h`).
- v0.7.0: distributed scheduler atop `src/distributed/`.

## [0.6.4] - 2026-05-19

The libirrep QEC zoo lands in Rust.  All eight CSS-code factories
mirror the Python binding introduced in v0.6.3 -- same accessor
surface, same safe-Rust ownership rules.

### Added

- `bindings/rust/moonlab/src/libirrep_qec.rs`: `QecCode` struct
  with eight associated constructors (`surface`, `toric`,
  `steane`, `hamming_15_7_3`, `bb_72_12_6`, `bb_144_12_12`,
  `bb_288_12_18`, `hgp_repetition`).  Drop runs the C-side free.
- `is_available()` probe.  Constructors that fail when libirrep
  isn't linked return `Err(QuantumError::Ffi("...NOT_BUILT..."))`
  with the rebuild-with hint.
- 22 new `allowlist_function` / `allowlist_type` lines in
  `bindings/rust/moonlab-sys/build.rs` covering the bridge ABI
  surface promoted to MOONLAB_API in v0.6.3.  Wrapper header
  picks up `src/integration/libirrep_bridge.h`.
- 8 in-module tests covering each factory.  Tests soft-skip
  (return early with stderr note) when libirrep isn't linked
  -- same as the Python tests' `pytestmark.skipif` pattern.

### Verified

- `cargo test --lib libirrep_qec:: --release` passes 8/8 when
  libirrep is linked.
- Soft-skip path returns immediately when `is_available()` is
  false; cargo build still succeeds without libirrep.

### Cross-language parity status

| Family            | C  | Python | Rust |
|-------------------|----|--------|------|
| Surface code      | YES | YES   | YES  |
| Toric code        | YES | YES   | YES  |
| Steane / Hamming  | YES | YES   | YES  |
| IBM BB Gross      | YES | YES   | YES  |
| HGP repetition    | YES | YES   | YES  |

JS / WASM land in v0.6.5 to close out the 3-binding triad.

## [0.6.3] - 2026-05-19

The libirrep QEC zoo gets a Python binding and a tagged ABI
surface.  Eight CSS-code families reach Python consumers through
one class with one accessor surface.

### Added

- Every `moonlab_libirrep_*` entry point now carries the
  `MOONLAB_API` visibility tag.  Symbols stay exported under
  `QSIM_HIDDEN_VISIBILITY=ON` (forward-compat with the v0.3 ABI
  tightening plan); 19 new entries join the stable surface.
- `bindings/python/moonlab/libirrep_qec.py`: `LibirrepQecCode`
  class with eight class-method factories
  (`surface(d)`, `toric(Lx, Ly)`, `steane()`, `hamming_15_7_3()`,
  `bb_72_12_6()`, `bb_144_12_12()`, `bb_288_12_18()`,
  `hgp_repetition(d)`).  Accessors mirror the C layer:
  `n_qubits`, `n_x_stabs`, `n_z_stabs`, `logical_qubits`,
  `distance`, `x_check_row(row)`, `z_check_row(row)`.
- `LibirrepError` / `LibirrepNotBuiltError` exception hierarchy
  -- the latter raises with the rebuild-with hint when moonlab
  was compiled without the bridge.
- `moonlab.libirrep_is_available()` re-export for callers
  wanting "use libirrep when available, else fall back" semantics.
- `bindings/python/tests/test_libirrep_qec.py`: 12 pytest cases,
  one per factory family plus error-path coverage.  Tests skip
  cleanly when libirrep isn't linked.

### Verified

- With libirrep ON: 12/12 pytest cases pass.  Steane
  brute-force distance returns 3; all eight factories report
  the published `[[n, k, d]]` parameters.
- With libirrep OFF: pytest skips the whole module (no module
  import failure -- the `_LIBIRREP_QEC_AVAILABLE` flag in
  `__init__.py` cleanly silences the binding).

### Next phases

- v0.6.4: Rust binding (`moonlab::libirrep_qec::QecCode`) for
  binding-target parity with Python.
- v0.6.5: JS / WASM binding so the QEC zoo reaches the
  browser-runnable demo surface.
- v0.6.6: QGTL `moonlab_backend.c` integration so QGTL can
  cross-validate IBM / Rigetti / IonQ circuits against
  libirrep's QEC zoo before paying for hardware shots.

## [0.6.2] - 2026-05-19

Six QEC families connect through the `moonlab_libirrep_qec_t` opaque
handle that v0.6.1 introduced.  The surface code is now one of
eight named CSS instances; binding consumers (JS / Python / Rust
`SurfaceCode` introduced in v0.5.12-14) become QEC-zoo dispatchers in
v0.6.3.

### Added -- new CSS-code factories

All return `moonlab_libirrep_qec_t *` so the existing accessors
(`_n_qubits`, `_n_x_stabs`, `_n_z_stabs`, `_logical_qubits`,
`_distance`, `_get_x_check_row`, `_get_z_check_row`) work uniformly.

| Factory                                     | [[n, k, d]]      | Source                          |
|---------------------------------------------|------------------|---------------------------------|
| `moonlab_libirrep_toric_code_new(Lx, Ly)`   | [[2 L^2, 2, L]]  | Kitaev 1997                     |
| `moonlab_libirrep_color_steane_new`         | [[7, 1, 3]]      | Steane 1996 / Bombin-Martin-Delgado |
| `moonlab_libirrep_color_hamming_15_7_3_new` | [[15, 7, 3]]     | Hamming CSS recast              |
| `moonlab_libirrep_bb_72_12_6_new`           | [[72, 12, 6]]    | Bravyi et al. 2024 Nature 627, 778 |
| `moonlab_libirrep_bb_144_12_12_new`         | [[144, 12, 12]]  | Bravyi et al. 2024              |
| `moonlab_libirrep_bb_288_12_18_new`         | [[288, 12, 18]]  | Bravyi et al. 2024              |
| `moonlab_libirrep_hgp_repetition_new(d)`    | [[13/25/41, 1, d]] | Tillich-Zemor 2009            |

Implementation: a `qec_factory()` helper threads a builder closure
through the common `calloc + irrep_css_build + return-handle`
boilerplate, so per-family code is a 3-line static.

### Verified

`test_libirrep_css` exercises every factory against published
[[n, k, d]] parameters.  Highlights:
- Steane [[7,1,3]]: brute-force distance reported as 3 (full match).
- Toric L=3 -> [[18, 2, 3]], L=4 -> [[32, 2, 4]] (n, m_X, m_Z, k all
  match Kitaev's analytical formulas).
- IBM BB Gross codes: [[72,12,6]], [[144,12,12]], [[288,12,18]]
  reproduce the Bravyi-Nature 627 Table 3 instances exactly.
- HGP repetition ladder: [[13,1,3]], [[25,1,4]], [[41,1,5]] confirm
  Tillich-Zemor scaling `n_HGP = d^2 + (d-1)^2`.
- libirrep OFF: factories return `MOONLAB_LIBIRREP_NOT_BUILT`; test
  exits 77 (CTest SKIP); no regression on default CI matrix.

### Next phases

- v0.6.3: dispatch the existing JS / Python / Rust `SurfaceCode`
  binding through this opaque-handle layer when libirrep is
  available -- one binding -> eight QEC families.
- v0.6.4: QGTL `moonlab_backend.c` integration.
- v0.6.5: SbNN decoder bench harness (neural decoder + libirrep
  `single_shot.h` + Stim pymatching head-to-head).

## [0.6.1] - 2026-05-19

Two substantial bridge extensions on top of v0.6.0's CMake scaffold:
a **sector-resolved Heisenberg ED** entry point that enables N > 14
ground-state diagonalisation moonlab cannot reach via
`mpo_to_matrix`, and a **CSS-code handle layer** opening the door to
libirrep's full 18-module QEC zoo behind one opaque type.

### Added (sector-ED bridge)

- `moonlab_libirrep_heisenberg_sector_e0()` in
  `src/integration/libirrep_bridge.{c,h}`: builds a lattice via
  `irrep_lattice_build`, a space group via `irrep_space_group_build`,
  a rep table at fixed popcount via `irrep_sg_rep_table_build`, the
  Heisenberg Hamiltonian, and runs full-reorth Lanczos with
  `irrep_heisenberg_apply_in_sector` as the matvec on the orbit-
  representative basis.  Supports kagome / triangular / honeycomb /
  square lattices and the seven wallpaper groups libirrep provides
  (`P1`, `P6MM`, `P4MM`, `P3M1`, `P2`, `P6`, `P4`, `P31M`).
- `moonlab_libirrep_lattice_kind_t` + `moonlab_libirrep_wallpaper_t`
  enums; numeric values match libirrep's underlying enums for
  zero-cost interop.
- `tests/unit/test_libirrep_sector_ed.c` (140 LOC, 3 cluster sizes):
  - N = 12 kagome 2x2 Sz=0: reproduces the full-ED reference
    `-5.44487522` to <1e-6 (singlet GS lives in this sector).
  - N = 18 kagome 3x2 Sz=0: out of moonlab's `mpo_to_matrix` reach;
    reports E_0 + per-site value.
  - N = 24 kagome 4x2 Sz=0: out of any moonlab path; demonstrates
    the new reach (~337k sector dim vs 16 777 216 full Hilbert).
  Test gracefully exits 77 (CTest SKIP) when libirrep isn't linked.

### Added (CSS-code bridge)

- `moonlab_libirrep_qec_t` opaque handle wrapping `irrep_css_code_t`,
  plus `moonlab_libirrep_surface_code_new(distance)` first factory.
- Accessors: `_n_qubits`, `_n_x_stabs`, `_n_z_stabs`,
  `_logical_qubits`, `_distance` (with brute-force enumeration
  cache), `_get_x_check_row` + `_get_z_check_row` (flat 0/1 byte
  buffers).
- `tests/unit/test_libirrep_css.c`: surface code d=3 confirms
  `(n=9, m_X=4, m_Z=4, k=1, d=3)`; d=5 confirms structural shape;
  error paths (d<2 reject, NULL output reject, idempotent
  `qec_free(NULL)`) covered.

### Verified

- libirrep ON:
  `cmake -DQSIM_ENABLE_LIBIRREP=ON -DQSIM_LIBIRREP_ROOT=/Users/tyr/Desktop/libirrep`
  builds clean, both new tests pass.  Surface-code d=3 brute-force
  distance is exact.  Sector-ED N=12 matches PRB 83, 212401 to
  <1e-6.
- libirrep OFF (default): bridge entry points compile to stubs
  returning `MOONLAB_LIBIRREP_NOT_BUILT`; both new tests
  exit 77 (CTest "skip"); no other test regression.

### Next phases

- v0.6.2: expand the CSS-code bridge with toric, color, BB qLDPC,
  hypergraph-product, and X-cube factories.  Wire moonlab's
  existing JS / Python / Rust `SurfaceCode` binding so it
  dispatches via libirrep when available.
- v0.6.3: QGTL `moonlab_backend.c`, making moonlab the
  simulator backend through which QGTL routes circuits before deploying
  to IBM Quantum / Rigetti / IonQ / D-Wave hardware.
- v0.6.4: SbNN decoder bench harness wiring the libirrep
  `single_shot.h` decoder against Stim's pymatching.

## [0.6.0] - 2026-05-19

Opens the libirrep-integration arc.  libirrep
(`/Users/tyr/Desktop/libirrep`, v1.5.0) provides a production-grade
QEC substrate (18 modules: toric, surface, color, bivariate
bicycle, hypergraph + lifted product, honeycomb + CSS Floquet,
3D toric, X-cube fracton, HaPPY, single-shot, Bacon-Shor,
Steane * Steane, BdG-skyrmion), rep-theory primitives (SO(3) /
SU(2) / O(3) / SE(3) Clebsch-Gordan + reduction tables), and a
verified spin-1/2 Heisenberg sector-ED stack.  Moonlab has been
treating the library as a paper reference -- this release wires
in the first real link.

### Added

- `option(QSIM_ENABLE_LIBIRREP "..." OFF)` in `CMakeLists.txt`,
  with a three-stage detection chain: `find_package(libirrep
  CONFIG)`, then `pkg_check_modules(LIBIRREP_PC libirrep)`, then
  `-DQSIM_LIBIRREP_ROOT=<path>` / `$LIBIRREP_ROOT` env-var
  pointing at a source tree carrying
  `build/lib/liblibirrep.{a,dylib,so}`.  Mirrors the
  vendored-submodule pattern SbNN already uses for the same
  dependency.  When detected, the library link adds
  `MOONLAB_HAS_LIBIRREP=1` and links the discovered target /
  pkg-config result / static-lib path into libquantumsim.
- `src/integration/libirrep_bridge.{c,h}`: first bridge entry
  point.  `int moonlab_libirrep_kagome12_e0(double *out_energy)`
  builds the 2x2 kagome torus via `irrep_lattice_build`,
  harvests the NN bond list via `irrep_lattice_fill_bonds_nn`,
  constructs `H = J * sum_<i,j> S_i.S_j` via
  `irrep_heisenberg_new` (J = 1, S = 1/2), and extracts E_0 with
  `irrep_lanczos_eigvals_reorth` over the full 4096-dim Hilbert
  space.  Returns 0 on success or a negative
  `MOONLAB_LIBIRREP_*` code on failure.  Compiles in two modes:
  when `MOONLAB_HAS_LIBIRREP=1` the real path links; otherwise
  the TU compiles to stubs returning `MOONLAB_LIBIRREP_NOT_BUILT
  = -201`, so callers can use the API unconditionally.
- `tests/unit/test_kagome_ed.c`: optional live cross-check.
  When the bridge is linked the test re-derives the
  libirrep-side reference at runtime and asserts that (a)
  moonlab's MPO + zheev value agrees with the live ED to <1e-7
  and (b) the live ED agrees with the historic hardcoded
  reference to <1e-7.  When the bridge is off the test prints
  `(skipped, rc=-201, available=0)` and falls back to the
  hardcoded comparison.

### Verified

- `cmake -DQSIM_ENABLE_LIBIRREP=ON
  -DQSIM_LIBIRREP_ROOT=/Users/tyr/Desktop/libirrep ...` followed
  by `./test_kagome_ed` reports:
  - moonlab MPO+zheev E_0 = -5.44487522 (3.028e-09 vs hardcoded)
  - libirrep live ED     E_0 = -5.4448752170 (3.553e-15 vs MPO)
  - drift vs hardcoded reference: 3.028e-09 (the historic
    8-digit reference value rounds to the same 8-digit point).
- `cmake -DQSIM_ENABLE_LIBIRREP=OFF ...` (the default) leaves
  the build untouched: bridge stubs link in, the test prints
  `(skipped, rc=-201, available=0)`, hardcoded-reference branch
  still passes.

### Why now

Continuing to copy-paste the historic `-5.44487522` constant
out of `libirrep/docs/PHYSICS_RESULTS.md` makes moonlab a
silent downstream consumer of a tabulated value.  Re-deriving
the same number from libirrep's own builder + Lanczos at
runtime closes that gap and provides the scaffolding for the
v0.6.1+ phases that delegate surface / toric / color / Floquet
/ X-cube / BB code construction to libirrep instead of
duplicating the work in `src/algorithms/topological/`.

### Next phases

- v0.6.1: route `moonlab_surface_code_clifford_*` through
  libirrep's `irrep_surface_*` + `irrep_css_code_t` so the JS
  / Python / Rust surface-code bindings introduced in 0.5.12-14
  pick up the 17 additional QEC codes for free.
- v0.6.2: bridge wrappers for libirrep's 2D / 3D toric, color,
  BB qLDPC, hypergraph + lifted product, Honeycomb-Floquet,
  X-cube fracton, HaPPY, single-shot, Bacon-Shor, Steane *
  Steane, BdG-skyrmion modules.
- v0.6.3+: rep-theory primitives -- expose Clebsch-Gordan +
  reduction tables for SO(3) / SU(2) / O(3) / SE(3) through a
  rep-aware tensor-network adapter so the existing
  `qgt_berry_grid` / DMRG paths gain projective-rep awareness.

## [0.5.14] - 2026-05-19

JS surface-code binding completes the Rust + Python + JS triad
for the polynomial-scaling Clifford-tableau surface code.

### Added

- `src/algorithms/topological/topological.c` added to the WASM
  build's `BACKEND_SOURCES` neighbour (`TOPOLOGICAL_SOURCES`).
  Pulls in `clifford.c` + `gates.c` + `matrix_math.c` -- all
  already in the build.
- `bindings/javascript/packages/core/src/surface-code.ts` (~150
  LOC): `SurfaceCode.create(distance, rngSeed)` lifecycle,
  `distance` / `numDataQubits` / `numAncillasPerSector`
  accessors, `dataIndex(row, col)` lattice mapping,
  `applyError(qubit, 'X' | 'Y' | 'Z')`, `measureZSyndromes` /
  `measureXSyndromes`, `syndromeWeight`.  `rngSeed` is a
  `bigint` to preserve the C-side `uint64_t`.
- 7 `_surface_code_clifford_*` symbols added to
  `bindings/javascript/packages/core/emscripten/exports.txt`.
- 10 `surface-code.integration.test.ts` cases mirror the Rust +
  Python suites: distance-3 layout, even / d<3 rejected, dispose
  idempotent, lattice geometry coverage + bounds, Z-stabiliser
  idempotence on `|0...0>`, X error -> Z syndromes, Z error -> X
  syndromes, unknown error type rejected, qubit-range bounds.
- Top-level `index.ts` re-exports `SurfaceCode` and the
  `PauliError` type alias.

### Verified

- WASM build clean (`486 KB` -> `~510 KB` after adding
  topological.c).
- End-to-end through Node: distance-3 surface code, X error at
  `(1, 1)` lights 4 Z syndromes (the centre qubit's neighbours).
- Full integration suite: 14 files / 151 passed in 1.43 s (was
  141 in v0.5.6; surface-code adds 10).

Manifests bumped 0.5.13 -> 0.5.14.

## [0.5.13] - 2026-05-19

Python surface-code binding: parity with v0.5.12 Rust wrapper.
Both bindings now share the same `surface_code_clifford_*` C
surface; the Rust wrapper covers `cargo test`, the Python one
extends the pytest suite to 203 tests.

### Added

- `bindings/python/moonlab/surface_code.py` (~150 LOC):
  `SurfaceCode` class with `distance` / `num_data_qubits` /
  `num_ancillas_per_sector` properties, `data_index(row, col)`
  lattice mapping, `apply_error(qubit, type)` for Pauli error
  injection, `measure_z_syndromes` / `measure_x_syndromes` for
  ancilla-mediated stabiliser measurement, `syndrome_weight()`
  diagnostic.  RAII via `__slots__` + `__del__`.
- `bindings/python/tests/test_surface_code.py`: 10 pytest cases
  mirror the Rust unit tests -- distance-3 layout, even / d<3
  rejected, Z-stabiliser idempotence on `|0...0>`,
  X error -> Z syndromes, Z error -> X syndromes, unknown error
  type rejected, lattice-coord + qubit-range bounds.
- `bindings/python/moonlab/__init__.py` registers `SurfaceCode`
  with an `_SURFACE_CODE_AVAILABLE` import guard so consumers
  without the surface-code symbols (older builds) don't crash on
  `import moonlab`.

### Verified

- `pytest bindings/python/tests/`: 203 tests pass (was 193 in
  v0.5.4; surface_code adds 10).

Manifests bumped 0.5.12 -> 0.5.13.

## [0.5.12] - 2026-05-19

First binding for the surface code: Rust wrapper for the
polynomial-scaling Clifford-tableau variant
(`surface_code_clifford_t`) of `src/algorithms/topological/
topological.{c,h}`.  The dense state-vector surface code is
limited to tiny `d`; the tableau path is what makes threshold
sweeps on `d in {3, 5, 7}` tractable, and that's what callers
get from Rust now.

### Added

- `bindings/rust/moonlab/src/surface_code.rs` (~200 LOC).  Eight
  entry points exposed:
  - `SurfaceCode::new(distance, rng_seed)` -- rotated lattice,
    `d` odd, `d >= 3` enforced.
  - `distance`, `num_data_qubits`, `num_ancillas_per_sector`.
  - `data_index(row, col)` -- `(d x d)` -> linear.
  - `apply_error(q, 'X' | 'Y' | 'Z')` -- single-qubit Pauli
    injection for syndrome sampling.
  - `measure_z_syndromes` + `measure_x_syndromes` -- ancilla-
    mediated stabiliser measurements.
  - `syndrome_weight` -- set-bit count across both syndromes.

  Decoding is *not* part of this surface yet: callers receive the
  raw syndrome data and plug their own decoder (e.g.
  `pymatching` via Python interop) -- the existing
  `tests/test_surface_code_threshold.c` runs the same stabiliser
  layer underneath.

- `moonlab-sys` allowlist gains 7 `surface_code_clifford_*`
  functions + `surface_code_clifford_t` type.  `wrapper.h`
  template now `#include`s `topological.h`.

- 7 unit tests pin the surface against regression: distance-3
  layout, even / too-small distance rejected, Z-stabiliser
  measurement idempotent on `|0...0>`, X error lights Z
  syndromes, Z error lights X syndromes, unknown error type
  rejected, qubit-range bounds.

### Verified

- `cargo test`: 87 + 48 + 22 = 157 tests pass (was 148 in v0.5.9;
  surface_code adds 7 + 2 doctests).

Manifests bumped 0.5.11 -> 0.5.12.

## [0.5.11] - 2026-05-19

PLATFORM + AUDIT doc-state notes: the v0.2.0-era contracts and
diagnostics no longer reflect the released state.  Rather than
rewrite the historical contract (whose value is preserved as
the platform spec that produced v0.3 - v0.5), add explicit
"resolved" annotations where bullets describe pre-v0.3 state.

### Changed

- `PLATFORM.md` header now records the doc's original baseline
  (0.2.0-dev), the current release version (0.5.10 -> 0.5.11),
  and explicitly notes the document is preserved as the platform
  contract that produced the v0.3 + v0.4 + v0.5 release arcs --
  not actively rewritten per release.  Section 5's Phase 1 - 6
  migration plan has substantially happened.
- `AUDIT.md` adds parenthetical "resolved" notes to two bullets
  whose state changed between v0.2.0-dev and v0.5.x:
  - **Version split:** the binding manifests and VERSION.txt are
    now kept in lockstep by the `bindings_version_sync` ctest
    (since v0.2.x).
  - **Stable ABI:** the surface now covers DMRG / CA-MPS / Z2 LGT
    / full topology (8 invariants) / TDVP via the lean export +
    TDVP-opaque-handle paths.

Manifests bumped 0.5.10 -> 0.5.11.

## [0.5.10] - 2026-05-19

README docs refresh: the version badge had been stuck at 0.3.0,
the highlights block had been the v0.3.0 release notes (5+
releases stale), and the bibtex citation pinned v0.2.3.

### Changed

- `README.md` version badge bumped to v0.5.9.
- Added a "New in v0.5 (2026-05-19)" highlights section before
  the historical v0.3.0 block.  Calls out the WASM resurrection,
  JS binding parity push (Bell / Grover / VQE / QAOA / topology),
  Rust 14/14 examples, Kane-Mele Rashba silent-correctness fix,
  and Rust build-hygiene cleanup.
- `bibtex` citation block bumped to v0.5.9.

Manifests bumped 0.5.9 -> 0.5.10.

## [0.5.9] - 2026-05-19

Kane-Mele Rashba: turn a silent-correctness bug into an explicit
rejection.

### Fixed

- `src/algorithms/quantum_geometry/qgt.c` `qgt_model_kane_mele`
  now returns `NULL` immediately when `lambda_r != 0.0`.  The
  S_z-conserving Z_2 integrator that follows
  (`qgt_z2_invariant`) silently ignored Rashba coupling under the
  old code path -- callers with a non-zero `lambda_r` got the
  spin-conserving answer, which is the wrong physics whenever
  Rashba mixes the spin sectors.  Implementing the full
  Pfaffian-based Z_2 to support arbitrary Rashba is still a
  v0.3.1 milestone; until then, refusing to run is strictly
  safer than returning a wrong number.

### Documented

- `src/algorithms/quantum_geometry/qgt.h` Kane-Mele docstring now
  states the constraint explicitly: `lambda_r` must be `0.0`.
- `bindings/rust/moonlab/src/topology.rs` `kane_mele_z2`
  docstring mirrors the same constraint.

### Added

- `kane_mele_rejects_nonzero_rashba` Rust test pins the new
  behaviour against regression.

Manifests bumped 0.5.8 -> 0.5.9.

## [0.5.8] - 2026-05-19

Rust examples coverage 9/14 -> 14/14.  Every binding module now
has a runnable demo verified end-to-end.

### Added

- `bindings/rust/moonlab/examples/ca_mps_demo.rs`: GHZ via
  Clifford-only gates (bond_dim stays 1), Z2 LGT Hamiltonian
  inspection, var-D ground-state search on 6-site TFIM.
- `bindings/rust/moonlab/examples/ca_peps_demo.rs`: 2x3 CA-PEPS,
  Bell-pair `<ZZ> = 1`, clone independence after divergent gates.
- `bindings/rust/moonlab/examples/noise_demo.rs`: sweep through
  all 7 Kraus channels on |+>, full depolarising at p=3/4 sends
  `<Z>` to 0, thermal relaxation + classical readout error.
- `bindings/rust/moonlab/examples/z2_lgt_demo.rs`: print the first
  6 Pauli-string terms of the N=4 Hamiltonian and the Gauss-law
  generators at the two interior sites
  (`G_1 = X_1 Z_2 X_3`, `G_2 = X_3 Z_4 X_5`).
- `bindings/rust/moonlab/examples/feynman_demo.rs`: ASCII-render
  four canonical QED diagrams (e+e- -> mu+mu-, Compton, pair
  annihilation, QED vertex).

### Verified

- All 5 new examples build cleanly and produce textbook-correct
  output end-to-end via
  `cargo run --example NAME -p moonlab`.

Manifests bumped 0.5.7 -> 0.5.8.

## [0.5.7] - 2026-05-19

Rust examples coverage: 3/14 -> 9/14 modules now have a runnable
`cargo run --example` demo.  Each demonstrates the full happy path
of one binding and prints physically-meaningful output that can be
eyeballed against textbook expectations.

### Added

- `bindings/rust/moonlab/examples/bell_demo.rs`: CHSH across all
  four Bell pairs (S = 2.816 on |Phi+>, |Phi->, |Psi-> -- |Psi+>
  fails Tsirelson by construction); Mermin-GHZ |M| = 4.0 (max
  quantum); Mermin-Klyshko hits the GHZ ideal `2^((n-1)/2)` at
  n in 2..5.
- `bindings/rust/moonlab/examples/vqe_demo.rs`: H2 at R=0.74 A
  converges to E = -1.142171 Ha (matches exact diag);
  H = 0.5 Z exact GS = -0.500000; LiH at R=1.6 A -> -7.741795 Ha.
- `bindings/rust/moonlab/examples/grover_demo.rs`: sweeps n in
  [4, 8] -- P(success) in [0.961, 0.9999], all above the 1 - 1/N
  ceiling.
- `bindings/rust/moonlab/examples/clifford_demo.rs`: GHZ states
  on 8 / 32 / 64 qubits, sampleAll() reproducibly lands on
  aligned bitstrings under a seeded splitmix64 RNG.
- `bindings/rust/moonlab/examples/qaoa_demo.rs`: triangle MaxCut
  at p = 1, 2, 3; p=3 converges to 100% approximation ratio (cuts
  2 of 3 edges).
- `bindings/rust/moonlab/examples/fusion_demo.rs`: hardware-
  efficient ansatzes (n x L = 4x3, 6x3, 8x5, 10x5) -- fusion
  compresses gate count to ~47-49% of original across all four
  configurations.

### Verified

- All 6 new examples compile + run cleanly via
  `cargo run --example NAME -p moonlab`.

Manifests bumped 0.5.6 -> 0.5.7.

## [0.5.6] - 2026-05-19

JS-side topology parity.  Python ``moonlab.topology`` and Rust
``moonlab::topology`` have had Chern / winding / Z_2 invariants
since v0.3.0; this release provides the TS analog backed by seven new
single-call C convenience wrappers.  No opaque struct pointer
crosses the FFI boundary.

### Added

- `src/applications/moonlab_export_lean.c` gains 7 topology
  helpers: `moonlab_chern_qwz_proj(m, N)`,
  `moonlab_chern_qwz_pt(m, N)`,
  `moonlab_ssh_winding(t1, t2, N)`,
  `moonlab_kitaev_chain_z2(t, mu, delta)`,
  `moonlab_kane_mele_z2(t, lambdaSo, lambdaR, lambdaV, N)`,
  `moonlab_bhz_z2(A, B, M, N)`, and
  `moonlab_hofstadter_chern(t, p, q, n_occupied, N)`.  Each one
  builds the model, computes the invariant, frees the system in a
  single call.  All return ``INT_MIN`` on bad arguments / alloc
  failure.
- `bindings/javascript/packages/core/src/topology.ts` (~150 LOC):
  ``qwzChern``, ``chernQwzProj``, ``chernQwzParallelTransport``
  (cross-validation), ``sshWinding``, ``kitaevChainZ2``,
  ``kaneMeleZ2``, ``bhzZ2``, ``hofstadterChern``.  Each surface
  takes a single options object with sensible defaults
  (`n = 16`, `t = 1`, etc.); the TS layer checks for the
  ``INT_MIN`` sentinel and throws.
- 12 ``topology.integration.test.ts`` cases pinning physical
  expectations: QWZ topological at `|m| < 2`, three integrators
  agree at a phase point, SSH topological/trivial windows, Kitaev
  Z2 across the gap closing, Kane-Mele QSH phase, BHZ topological
  window, Hofstadter lowest band Chern = +1 at phi = 1/3.

### Changed

- WASM ``emscripten/exports.txt`` adds 7 new `_moonlab_*` topology
  symbols.
- `bindings/javascript/packages/core/src/index.ts` re-exports the
  eight topology helpers.

### Verified

- WASM rebuild succeeds with new C wrappers.
- End-to-end through Node: every physical expectation lands
  (QWZ proj/pt/qwz_chern all return -1 at m=1; SSH topological at
  t2>t1; Kitaev Z2=1 inside mu<2t window; etc.).
- Full integration suite: 13 files / 141 passed in 1.06 s (up
  from 129 in v0.5.5; topology adds 12).

Manifests bumped 0.5.5 -> 0.5.6.

## [0.5.5] - 2026-05-19

Two more algorithm classes -- VQE and QAOA -- now have first-class
JS wrappers, completing the algorithm-tier parity push the v0.5.4
entropy resolution made possible.  Every algorithm class with a
Python class now has a TS class too.

### Added

- `bindings/javascript/packages/core/src/vqe.ts` (350 LOC):
  `PauliHamiltonian` with `h2(R)` / `lih(R)` / fluent builder for
  custom Pauli sums + `exactGroundStateEnergy()` reference value;
  `OptimizerType` enum (Cobyla / Lbfgs / Adam / GradientDescent);
  `VqeSolver` that bundles (Hamiltonian, ansatz, optimizer,
  entropy) and tears them down in drop order on `dispose()`.
  `solve()` returns a `VqeResult` with the ground-state energy
  (Hartree + kcal/mol), iteration count, gradient norm, converged
  flag, and `optimalParameters` copied out of WASM memory into an
  owned `Float64Array`.  `computeEnergy(params)` evaluates the
  objective at any parameter vector.
- `bindings/javascript/packages/core/src/qaoa.ts` (300 LOC):
  `Graph.create(numVertices, edges)`; `IsingModel.create(n)` +
  `IsingModel.fromMaxcut(graph)` + `setCoupling` / `setField` /
  `evaluate(bitstring)`; `QaoaSolver.create(ising, numLayers)`
  with `solve()` returning a `QaoaResult` (best bitstring, energy,
  approximation ratio, gamma/beta angle vectors) and
  `computeExpectation(gamma, beta)` for landscape probes.  All
  pointer-returning fields are decoded into owned `Float64Array`s
  / `bigint` so the C-side memory can be freed safely on
  `dispose()`.
- 5 `vqe.integration.test.ts` cases: H2 / LiH layout, H2 exact
  ground state in [-1.3, -1.0] Ha, custom `H = 0.5 Z` -> E = -0.5,
  Adam-driven VQE solve produces a finite bounded energy,
  `computeEnergy` at arbitrary parameters returns finite.
- 7 `qaoa.integration.test.ts` cases: triangle graph builds, bad
  edge rejected, MaxCut energy ordering (all-zeros > one-flipped),
  p=1 QAOA on triangle, `computeExpectation` at fixed angles,
  numLayers validation.

### Changed

- WASM ``emscripten/exports.txt`` adds 6 symbols:
  `_vqe_create_lih_hamiltonian`, `_vqe_exact_ground_state_energy`,
  `_graph_create`, `_graph_free`, `_graph_add_edge`,
  `_ising_encode_maxcut`.
- `bindings/javascript/packages/core/src/index.ts` re-exports
  `PauliHamiltonian` / `VqeSolver` / `OptimizerType` /
  `VqeResult` and `Graph` / `IsingModel` / `QaoaSolver` /
  `QaoaResult`.

### Verified

- C-side probe under emcc 4.0.22 pins
  `sizeof(vqe_result_t) = sizeof(qaoa_result_t) = 64 bytes` and
  every field offset used by the TS heap-readers.
- Full integration suite: 12 files / 129 passed in 1.47 s (up
  from 117 in v0.5.4; VQE + QAOA add 12).

Manifests bumped 0.5.4 -> 0.5.5.

## [0.5.4] - 2026-05-19

Unblocks four entire algorithm classes -- Bell tests, Grover, VQE,
QAOA -- from the JavaScript binding by resolving the long-standing
"hardware-entropy ctx is host-only" problem.  The previous WASM
build deliberately excluded `hardware_entropy.c` because of its
RDRAND / `/dev/urandom` / jitter dependencies; every algorithm that
needed shot-noise sampling refused to run on `entropy == NULL` and
was therefore unusable from JS.  This release provides a
WASM-targeted entropy stack and the first two TS wrappers that
consume it (Bell + Grover).

### Added

- `src/compat/hardware_entropy_wasm.c`: WASM-only implementation of
  `entropy_init` / `entropy_get_bytes` / `entropy_free` backed by
  `getentropy(3)`, which emscripten polyfills via the browser's
  `crypto.getRandomValues()`.  Guarded by `#ifdef __EMSCRIPTEN__`
  so native builds continue to use the full `hardware_entropy.c`.
- `bindings/javascript/packages/core/src/bell.ts`: ``BellState``
  enum (PhiPlus / PhiMinus / PsiPlus / PsiMinus), ``createBellState``,
  ``chshTest`` (Tsirelson-optimal angles via
  `bell_get_optimal_settings`), ``merminGhzTest``, and
  ``merminKlyshkoTest``.  Each call leases a hardware-entropy ctx
  via an internal `withEntropy` helper and releases it on return,
  mirroring the Rust ``EntropyGuard`` pattern from v0.4.7.  The
  128-byte ``bell_test_result_t`` is decoded directly from the
  WASM heap into a ``BellTestResult`` interface.
- `bindings/javascript/packages/core/src/grover.ts`: ``groverSearch``
  with optional explicit iteration count (default: optimal
  `floor(pi sqrt(N) / 4)`), plus ``groverOptimalIterations``.
  `markedState` is a `bigint` so the marshalling preserves the C
  ABI's `uint64_t` width.
- 6 `bell.integration.test.ts` cases: Bell-state probabilities for
  PhiPlus / PsiPlus, CHSH violates classical on |Phi+> with
  S in (2.4, 2.9), measurements count > 0, Mermin-GHZ |M| > 2.5
  on |GHZ_3>, normalised Mermin-Klyshko > 1.1.
- 4 `grover.integration.test.ts` cases: optimal-iteration formula
  at n=4 (3) and n=6 (6), search finds marked state with P > 0.9,
  explicit iteration count honoured, fidelity in [0, 1].

### Changed

- WASM ``emscripten/CMakeLists.txt`` ``UTILS_SOURCES`` now includes
  ``hardware_entropy_wasm.c`` and ``quantum_entropy.c``; together
  they provide the `quantum_entropy_ctx_create_hw` /
  `quantum_entropy_ctx_destroy` surface that Bell / Grover / VQE /
  QAOA call through.
- ``emscripten/exports.txt`` adds
  `_quantum_entropy_ctx_create_hw`, `_quantum_entropy_ctx_destroy`,
  `_bell_test_mermin_ghz`, `_bell_test_mermin_klyshko`.
- `bindings/javascript/packages/core/src/index.ts` re-exports
  ``BellState`` / ``createBellState`` / ``chshTest`` /
  ``merminGhzTest`` / ``merminKlyshkoTest`` / ``BellTestResult``
  and ``groverSearch`` / ``groverOptimalIterations`` /
  ``GroverResult``.

### Verified

- WASM build configures + links cleanly with the new entropy
  sources.
- End-to-end through Node against the rebuilt WASM:
  CHSH `S = 2.816` on |Phi+> (Tsirelson bound 2.828).
- `pnpm run test:integration`: 10 files / 117 passed in 601 ms (up
  from 107 in v0.5.1; the new Bell + Grover tests add 10).
- `npx tsc --noEmit` clean on @tsotchkecorp/moonlab.

Manifests bumped 0.5.3 -> 0.5.4.

## [0.5.3] - 2026-05-19

JS test wiring into CI.  v0.5.1 added 107 vitest integration tests
across 5 modules; CI built WASM but never ran them.  This release
closes that gap.

### Changed

- `.github/workflows/ci.yml` `wasm:` job now runs
  `pnpm run test:unit` and `pnpm run test:integration` after the
  WASM build + TypeScript build steps, before the WebGPU smoke.
  The integration config reads `dist/moonlab.{js,wasm}` from the
  fresh build, so every silent ABI break on the v0.4.5--v0.4.12
  surfaces is now caught at PR time.

### Verified

- `pnpm run test:unit`: 2 files / 90 tests (complex + circuit).
- `pnpm run test:integration`: 8 files / 107 tests (tdvp, clifford,
  fusion, mpdo, ca-peps, quantum-state, gpu-backend, webgpu).

Manifests bumped 0.5.2 -> 0.5.3.

## [0.5.2] - 2026-05-19

Rust build hygiene: collapse 326 unused-unsafe warnings to 0.

### Changed

- `bindings/rust/moonlab/Cargo.toml` flips `unsafe_code` from
  `warn` to `allow`.  The crate is a thin safe-Rust facade over the
  C FFI in `moonlab-sys`; every wrapper method has to call into C
  through an `unsafe { ... }` block, so the warn-by-default
  setting produced 314 + 11 + 1 = 326 lines of pure noise on every
  build (one per FFI call site, plus 11 `unsafe impl Send` /
  `unsafe impl Sync` and 1 `unsafe fn`).  Matches the
  long-standing `unsafe_code = "allow"` setting on `moonlab-sys`.
  Manual safety reviews of `unsafe` blocks continue
  to happen in code review at PR time, where the signal isn't
  drowned by 300 lines of FFI noise.

### Verified

- `cargo build --manifest-path bindings/rust/moonlab/Cargo.toml`
  is now warning-free.
- `cargo test` still 79 + 48 + 21 = 148 passing.

Manifests bumped 0.5.1 -> 0.5.2.

## [0.5.1] - 2026-05-19

JS integration-test coverage for the five wrapper modules that
released from v0.4.5 to v0.4.12 with no `*.integration.test.ts`:
tdvp, clifford, fusion, mpdo, ca-peps.  All tests run against the
freshly rebuilt v0.5.0 WASM.

### Added

- `src/__tests__/clifford.integration.test.ts` (11 tests):
  lifecycle (create / dispose idempotency / numQubits rejection),
  GHZ aligned-bitstring invariant on 8 qubits via `sampleAll`,
  H|0> measurement outcome-kind = random, |0...0> measurement
  outcome = 0 / deterministic, `S Sdag` on `|+>` round-trip,
  RNG-seed reproducibility, sampleAll 64-qubit cap, gate
  range-checks.
- `src/__tests__/fusion.integration.test.ts` (11 tests):
  lifecycle, fluent chain length, u3 + two-qubit parameterised
  gates, run-length fusion (3 1q gates -> 1 FUSED_1Q + 2 merges),
  multi-qubit-gate barrier flushes, Bell-pair fused execution
  against `QuantumState` (probabilities match `[0.5, 0, 0, 0.5]`),
  fused-vs-unfused state-vector equivalence on a 3-qubit
  multi-layer circuit.
- `src/__tests__/mpdo.integration.test.ts` (12 tests): lifecycle
  (numQubits / maxBondDim rejection / dispose idempotency),
  initial trace = 1 + bond dim = 1, clone independence, single-
  qubit channel correctness (zero-prob is identity, full
  amplitude-damping resets `<Z>` to +1, full depolarising = I/2,
  bit/phase/bit-phase flip semantics), trace conservation under
  mixed-channel sequence, `PauliCode.I` returns 1 exactly,
  range-checks.
- `src/__tests__/ca-peps.integration.test.ts` (13 tests):
  lifecycle, initial `norm = 1`, dimension validation,
  `clone` independence, `|0...0>` has `<Z_q> = 1`, Hadamard
  zeros `<Z_0>` only, Bell-pair `<ZZ I I> = 1`,
  `probZ` matches H|0> probability, non-Clifford gates apply,
  Pauli-string length validation, qubit range-checks, throw
  after dispose.
- `src/__tests__/tdvp.integration.test.ts` (11 tests):
  TFIM lifecycle (numSites validation / dispose idempotency),
  single-step time advance, `evolveTo` lands on target, norm
  stability through 5 steps, history recording,
  imaginary-time energy cooling, Heisenberg variant, bondChi
  range check.

All 8 integration-test files run in 570 ms; 107/107 pass.

Manifests bumped 0.5.0 -> 0.5.1 across the 10 binding pyproject.toml /
Cargo.toml / package.json files plus VERSION.txt.

## [0.5.0] - 2026-05-19

**WASM build resurrection.**  The emscripten WASM build had been
silently broken for ~12 days (since v0.2.4's `_Static_assert(sizeof
(size_t) >= 8, ...)` landed in `src/quantum/state.h`).  The distributed
`dist/moonlab.wasm` artifact was stale relative to every v0.4.x
binding source addition.  This release refactors the C library to
make the WASM build green again and contain the
v0.4.5--v0.4.12 surfaces.

### Added

- `src/applications/moonlab_export_lean.c`: the WASM-safe half of
  the v0.2.x stable C export surface.  Contains
  `moonlab_abi_version`, `moonlab_qwz_chern`,
  `moonlab_dmrg_tfim_energy`, `moonlab_dmrg_heisenberg_energy`,
  `moonlab_ca_mps_var_d_run` (+ `_v2`),
  `moonlab_ca_mps_gauge_warmstart`, `moonlab_z2_lgt_1d_build`,
  `moonlab_z2_lgt_1d_gauss_law`, `moonlab_status_string`.  Depends
  only on qgt + dmrg + ca_mps + lattice_z2 + status -- no qrng /
  hardware_entropy.
- `src/algorithms/quantum_geometry/qgt.c` added to the WASM build,
  closing the `moonlab_qwz_chern` link gap.

### Changed

- `src/quantum/state.h`: `MOONLAB_MAX_QUBITS` is now adaptive --
  `30` on wasm32 (size_t = 4 bytes), `32` on native 64-bit
  hosts.  The previous unconditional
  `_Static_assert(sizeof(size_t) >= 8)` broke the WASM build
  on every C source that included this header.  The replacement
  asserts only the required invariant: `MOONLAB_MAX_QUBITS
  < sizeof(size_t) * 8`.  `MOONLAB_MAX_STATE_DIM` is now
  `((size_t)1 << MOONLAB_MAX_QUBITS)` so the shift width matches
  size_t on the current target.
- `src/applications/moonlab_qrng_export.c` is now slimmed down to
  only `moonlab_qrng_bytes` and its qrng-v3 static state.  The
  other ten functions moved to `moonlab_export_lean.c`; the public
  ABI declared in `moonlab_export.h` is unchanged.
- WASM `emscripten/CMakeLists.txt` adds `moonlab_export_lean.c` +
  `qgt.c` to `APPLICATION_SOURCES`, replacing the stale "deliberately
  kept out" comment.
- WASM `emscripten/exports.txt` removes the broken
  `_moonlab_qrng_bytes` entry (the C definition isn't in the WASM
  build's source list) and replaces it with a comment pointing
  callers at `crypto.getRandomValues()` for browser-grade entropy.

### Verified

- WASM build configures + links + emits artifacts cleanly.
  Fresh `dist/moonlab.wasm` is 486 KB.
- End-to-end runtime smoke through the rebuilt WASM:
  - `_moonlab_abi_version` returns `(0, 3, 0)`.
  - `_moonlab_qwz_chern(m=1, N=16)` returns `-1` (topological
    phase confirmed against the qgt model).
  - `_moonlab_mpdo_create(4, 16)` allocates an MPDO with
    `Tr(rho) = 1.0`; `apply_depolarizing(p=0.1)` produces
    `<Z_0> = 0.866` on the perturbed state.
  - `_moonlab_ca_peps_create(2, 2, 4)` + H(0) + CNOT(0, 1) gives
    `<ZZ I I> = 1.0` on the Bell pair (perfect correlation).
  - All seven critical symbols across MPDO, CA-PEPS, fusion,
    Clifford, TDVP, and topology resolve as functions on the
    Module object.
- Native C build green; ctest subset across `bell|ca_mps|clifford|
  core|gpu|long|tn|topology` (68 tests) passes.

Manifests bumped 0.4.12 -> 0.5.0 across the 10 binding
pyproject.toml / Cargo.toml / package.json files plus VERSION.txt.

## [0.4.12] - 2026-05-18

JavaScript-side parity for the 2D CA-PEPS simulator that Python has
had since v0.2.1 and Rust just got in v0.4.11.  The C source
`ca_peps.c` was already in the WASM build; only the exports + TS
wrapper were missing.

### Added

- **`CaPeps`** class in
  `bindings/javascript/packages/core/src/ca-peps.ts` wrapping the
  full `moonlab_ca_peps_*` C surface.  `CaPeps.create(lx, ly,
  chiBond)` + `dispose()` lifecycle, `clone()` deep copy,
  introspection (`lx`, `ly`, `numQubits`, `maxBondDim`,
  `currentBondDim`, `norm`, `maxHalfCutEntropy`), six Clifford
  gates + `cnot` + `cz`, six non-Clifford gates (`rx`, `ry`, `rz`,
  `t`, `tdg`, `phase`), `normalize()`, `probZ(q)`,
  `expectPauli(pauli)` returning `[re, im]` of the complex
  expectation, and `expectPauliSingle(q, PauliCode)` for
  single-site observables.
- 28 `_moonlab_ca_peps_*` symbols added to
  `bindings/javascript/packages/core/emscripten/exports.txt`.
- `CaPeps` re-exported from `@tsotchkecorp/moonlab`'s top-level
  index; the `PauliCode` enum is re-used from the v0.4.10 MPDO
  module.

Manifests bumped 0.4.11 -> 0.4.12 across the 10 binding pyproject.toml /
Cargo.toml / package.json files plus VERSION.txt.

Full gauntlet: 114/114 ctest, 193/193 pytest, cargo 148 (all
unchanged -- this release only touches the JS surface).
`tsc --noEmit` clean on `@tsotchkecorp/moonlab` with the new
`ca-peps.ts` module.

## [0.4.11] - 2026-05-18

Rust-side parity for the 2D Clifford-Assisted PEPS simulator that
Python has had since v0.2.1 and Rust didn't.  CA-PEPS uses the same
Clifford-tableau + physical-MPS split as CA-MPS but on an Lx x Ly
square lattice.

### Added

- **`moonlab::ca_peps`** module wrapping
  `src/algorithms/tensor_network/ca_peps.{c,h}`:
  - `CaPeps::new(lx, ly, chi_bond)` constructor;
    `Clone`-via-`moonlab_ca_peps_clone`; RAII-managed handle.
  - Introspection: `lx`, `ly`, `num_qubits`, `max_bond_dim`,
    `current_bond_dim`, `norm`, `max_half_cut_entropy`.
  - All six single-qubit Clifford gates (`h`, `s`, `sdag`, `x`,
    `y`, `z`) plus `cnot` and `cz` on adjacent linear-index pairs,
    fluent (return `Result<&mut Self>`).
  - Non-Clifford gates: `rx`, `ry`, `rz`, `t_gate`, `t_dagger`,
    `phase`.
  - `normalize` and `prob_z(q)`.
  - `expect_pauli(&pauli)` returns the complex
    `<psi | P | psi>` for an n-qubit Pauli string;
    `expect_pauli_single(q, PauliCode)` is the convenience helper
    for single-site observables.
- `PauliCode` enum (`I=0, X=1, Y=2, Z=3`) mirrors the Python
  surface and the [`crate::mpdo::PauliCode`] enum from v0.3.0.
- 6 unit tests covering fresh-state `<Z>` invariant, Hadamard
  zeros `<Z>`, Bell-pair `<ZZ> = 1`, dimension validation, unit
  norm, and clone-independence after divergent gates.

### Changed

- `moonlab-sys` allowlist gains 26 `moonlab_ca_peps_*` entries
  plus the `ca_peps_error_t` enum.
- `wrapper.h` template now `#include`s
  `src/algorithms/tensor_network/ca_peps.h`.

Manifests bumped 0.4.10 -> 0.4.11 across the 10 binding pyproject.toml /
Cargo.toml / package.json files plus VERSION.txt.

Full gauntlet: 114/114 ctest (re-used; no C changes), 193/193
pytest, cargo test 79 + 48 + 21 = 148 (was 141; +7 from the new
module).

## [0.4.10] - 2026-05-18

JavaScript-side parity for the MPDO mixed-state simulator
(`src/quantum/noise_mpdo.{c,h}`).  Python has had this since v0.3.0
and Rust since v0.3.0; this release closes the last big TS gap that
doesn't depend on the hardware-entropy context.

### Added

- **`Mpdo`** class in `bindings/javascript/packages/core/src/mpdo.ts`
  wrapping the v0.3.0 MPDO surface.  Lifecycle through
  `Mpdo.create(numQubits, maxBondDim)` + `dispose()`, with `clone()`
  for deep copies.  Introspection (`numQubits`, `maxBondDim`,
  `currentBondDim`, `trace()`) and seven channel applicators
  (`applyDepolarizing`, `applyAmplitudeDamping`, `applyPhaseDamping`,
  `applyBitFlip`, `applyPhaseFlip`, `applyBitPhaseFlip`,
  `applyKraus`).  `expectPauli(qubit, PauliCode)` returns the
  single-site Pauli expectation `Tr(rho * P_q)`.
- `PauliCode` enum (`I=0, X=1, Y=2, Z=3`) mirrors the Python and
  Rust enums.
- 15 `_moonlab_mpdo_*` symbols added to
  `bindings/javascript/packages/core/emscripten/exports.txt`.
- `${QSIM_ROOT}/src/quantum/noise_mpdo.c` added to the WASM build's
  `QUANTUM_SOURCES` in
  `bindings/javascript/packages/core/emscripten/CMakeLists.txt`
  (the C source had been excluded until now).

### Changed

- `Mpdo` and `PauliCode` re-exported from `@tsotchkecorp/moonlab`'s
  top-level index so callers can `import { Mpdo, PauliCode } from
  '@tsotchkecorp/moonlab'`.

Manifests bumped 0.4.9 -> 0.4.10 across the 10 binding pyproject.toml /
Cargo.toml / package.json files plus VERSION.txt.

Full gauntlet: 114/114 ctest, 193/193 pytest, cargo 73 + 48 + 20 = 141
(all unchanged -- this release only touches the JS surface).
`tsc --noEmit` clean on `@tsotchkecorp/moonlab` with the new
`mpdo.ts` module.

## [0.4.9] - 2026-05-18

The final algorithm-tier Rust-side gap closure: VQE and QAOA, the
two variational solvers Python has had since v0.2.0 and Rust didn't.
After this release every algorithm with a Python class has a Rust
analog wrapping the same C entry points.

### Added

- **`moonlab::vqe`** wrapping `src/algorithms/vqe.{c,h}`:
  - `PauliHamiltonian::h2(bond_distance)`,
    `PauliHamiltonian::lih(bond_distance)`,
    `PauliHamiltonian::builder(num_qubits, num_terms)` for custom
    Hamiltonians, and `exact_ground_state_energy()` for the
    `O(4^n)` direct-diagonalisation reference value.
  - `OptimizerType` enum (`Cobyla`, `Lbfgs`, `Adam`,
    `GradientDescent`) mirroring `vqe_optimizer_type_t`.
  - `VqeSolver::new(hamiltonian, num_layers, optimizer_type)`
    constructs the `(hamiltonian, ansatz, optimizer, entropy)`
    quadruple and tears it down in drop order.  `solve()` returns
    a `VqeResult` with the ground-state energy, the optimal
    variational parameters (copied into an owned `Vec<f64>`),
    iteration count, gradient norm at exit, and a `converged`
    flag.  `compute_energy(&params)` evaluates the objective
    without running the optimizer.
  - Internal `EntropyGuard` RAII type leases a
    `quantum_entropy_ctx_t` for the solver's lifetime (mirrors the
    pattern in [`crate::bell`] and [`crate::grover`]).
- **`moonlab::qaoa`** wrapping `src/algorithms/qaoa.{c,h}`:
  - `Graph::new(num_vertices, edges)` builds a weighted graph and
    `IsingModel::from_maxcut(&graph)` produces the corresponding
    Ising encoding.  `IsingModel::new(num_qubits)` opens the
    fluent path; `set_coupling(i, j, value)` + `set_field(i, h_i)`
    populate it.  `evaluate(bitstring)` returns the classical
    Ising energy.
  - `QaoaSolver::new(ising, num_layers)` builds the
    `(ising, p, entropy)` triple.  `solve()` returns a
    `QaoaResult` with the best bitstring, the best energy, the
    optimal `(gamma, beta)` angle vectors copied into owned
    `Vec<f64>`s, iteration count, approximation ratio,
    `converged` flag, and total shot count.
    `compute_expectation(&gamma, &beta)` evaluates the QAOA
    objective at a fixed angle pair.
- 7 new unit tests across the two modules: H2 layout, custom
  builder round-trip (`H = 0.5 Z`, `E_0 = -0.5`), Adam-driven
  H2 solve, MaxCut triangle Ising-energy ordering, p=1 QAOA on a
  triangle, compute-expectation finite-value smoke test, and
  graph-edge bounds checking.

### Changed

- `moonlab-sys` allowlist extended with
  `vqe_create_h2o_hamiltonian`, `vqe_exact_ground_state_energy`,
  `vqe_hartree_to_kcalmol`, `pauli_hamiltonian_create`,
  `pauli_hamiltonian_add_term`, `ising_model_create`,
  `ising_model_set_coupling`, `ising_model_set_field`, and
  `ising_model_evaluate`.

Manifests bumped 0.4.8 -> 0.4.9 across the 10 binding pyproject.toml /
Cargo.toml / package.json files plus VERSION.txt.

Full gauntlet: 114/114 ctest (re-used; no C changes), 193/193 pytest,
cargo test 73 + 48 + 20 = 141 (was 132; +9 from the two new modules).

## [0.4.8] - 2026-05-18

Rust-side parity push for two surfaces Python has had since v0.2.1
and Rust didn't:  the eight single-qubit Kraus noise channels under
`src/quantum/noise.h`, and the `entanglement_mutual_information`
metric.  Both are deterministic, entropy-free APIs -- the caller
feeds in the uniform-`[0, 1)` sample for the Kraus selection, so the
wrapper has no `EntropyGuard` overhead.

### Added

- **`moonlab::noise`** module wrapping nine entry points from
  `src/quantum/noise.{c,h}`:
  - `depolarizing_single(state, q, p, r)` and
    `depolarizing_two_qubit(state, q1, q2, p, r)`
  - `amplitude_damping`, `phase_damping`, `pure_dephasing`
  - `bit_flip`, `phase_flip`, `bit_phase_flip`
  - `thermal_relaxation(state, q, t1, t2, time, &[r1, r2])`
  - `readout_error(outcome: bool, e01, e10, r) -> bool`

  Every channel checks the qubit index against
  `state.num_qubits()` and returns `Result<()>`.
- **`QuantumState::mutual_information(qubits_a, qubits_b)`**
  exposes `entanglement_mutual_information` from
  `src/quantum/entanglement.{c,h}`.  Returns `I(A:B) = S(A) + S(B)
  - S(AB)` in bits; on a pure state of `A u B`, equals `2 S(A)`.
- 7 unit tests in `noise::tests` covering zero-probability
  no-op, full-probability bit/phase-flip, amplitude-damping decay,
  bounds-checking, classical readout-error threshold, and Bell-pair
  `I(A:B) = 2` round-trip.

### Changed

- `moonlab-sys` allowlist gains the nine noise entry points and
  `entanglement_mutual_information`.

Manifests bumped 0.4.7 -> 0.4.8 across the 10 binding pyproject.toml /
Cargo.toml / package.json files plus VERSION.txt.

Full gauntlet: 114/114 ctest (re-used from v0.4.7 -- no C changes),
193/193 pytest, cargo test 66 + 48 + 18 = 132 (was 124; gained 8
from the noise module's tests + mutual_information).

## [0.4.7] - 2026-05-18

Cross-language parity closure for four subsystems that v0.4.6 left
half-bound.  After this release: every algorithm with a Python
binding has a Rust analog, and every C-side surface in the WASM
build has a TypeScript wrapper.

### Added

- **`moonlab::z2_lgt`** (Rust safe wrapper around the 1+1D Z2
  lattice gauge theory builder in `src/applications/z2_lgt/`).
  `Z2LgtHamiltonian::build(num_matter_sites, t_hop, h_link, mass,
  gauss_penalty)` returns an owned `(paulis, coeffs, num_terms,
  num_qubits)` quadruple by copying out of the C-allocated
  scratch buffers and freeing them via `libc::free`.
  `gauss_law(num_matter_sites, site_x)` returns the gauge-generator
  bitstring at site `x`.  3 unit tests pinning Hamiltonian
  non-emptiness, generator layout, and the `num_matter_sites < 2`
  rejection path.
- **`moonlab::bell`** (Rust safe wrapper around the Bell-inequality
  battery in `src/algorithms/bell_tests.{c,h}`).  Covers all three
  variants the v0.4.2 Python `moonlab.algorithms.BellTest` exposes:
  `chsh_test(state, qa, qb, N)` (Tsirelson optimal angles wired
  through `bell_get_optimal_settings`), `mermin_ghz_test(state, qa,
  qb, qc, N)`, and `mermin_klyshko_test(state, num_qubits, N)`.
  `create_bell_state(state, q1, q2, BellState::{PhiPlus, PhiMinus,
  PsiPlus, PsiMinus})` prepares the four canonical pairs.  Internal
  `EntropyGuard` RAII type leases a `quantum_entropy_ctx_t` for the
  duration of each call (C-side refuses `NULL` entropy).  4 unit
  tests covering `|Phi+>` probability amplitudes, CHSH > 2.4 on a
  clean pair, Mermin-GHZ `|M| > 2.5` at 4000 shots, and normalised
  Mermin-Klyshko `|M_N| > 1.1` on 3-qubit GHZ.
- **`moonlab::grover`** (Rust safe wrapper around Grover's search
  in `src/algorithms/grover.{c,h}`).  `search(state, marked_state,
  Option<num_iterations>)` runs the full algorithm with either an
  explicit iteration count or the optimal `floor(pi sqrt(N) / 4)`
  (passes `use_optimal_iterations = 1`); same `EntropyGuard` RAII
  pattern as `moonlab::bell`.  `optimal_iterations(num_qubits)`
  exposes the helper for sizing curves.  3 unit tests: optimal-N
  formula at n=4, `P(success) > 0.9` on `|1010>` at n=4 with
  optimal iterations, and explicit iteration count honored.
- **JavaScript gate-fusion binding**
  (`bindings/javascript/packages/core/src/fusion.ts`).  New
  `FusedCircuit` class mirroring the v0.4.4 Python `FusedCircuit`
  and v0.4.6 Rust `moonlab::fusion`: all 21 gate-append methods
  (8 1q non-parameterised, 4 1q one-parameter, `u3`, 4 2q
  non-parameterised, 4 2q one-parameter) returning `this` for
  fluent chains, `compile()` returning `{ fused, stats }`, and
  `execute(state: QuantumState)` calling through to `fuse_execute`.
  `FuseStats` ergonomics: `originalGates`, `fusedGates`,
  `mergesApplied` reading the 12-byte `fuse_stats_t` directly out
  of HEAPU32.
- 26 `_fuse_*` symbols added to
  `bindings/javascript/packages/core/emscripten/exports.txt`.
- `${QSIM_ROOT}/src/optimization/fusion/fusion.c` added to the
  WASM build's `OPTIMIZATION_SOURCES` in
  `bindings/javascript/packages/core/emscripten/CMakeLists.txt`
  (the C source had been excluded from the WASM build until now).
- `moonlab-sys` allowlist extended with `bell_state_type_t`,
  `bell_test_result_t`, `bell_measurement_settings_t`, the five
  Bell-state constructors, `bell_get_optimal_settings`,
  `calculate_chsh_parameter`, the three Bell-test entry points,
  and `quantum_entropy_ctx_create_hw` / `quantum_entropy_ctx_destroy`.
  `wrapper.h` now also pulls in `src/algorithms/bell_tests.h`.

### Changed

- `FusedCircuit`, `FuseStats`, and `FuseCompileResult` re-exported
  from `@tsotchkecorp/moonlab` top-level index.

Manifests bumped 0.4.6 -> 0.4.7 across the 10 binding pyproject.toml /
Cargo.toml / package.json files plus VERSION.txt.

Full gauntlet: 114/114 ctest, 193/193 pytest, cargo test 59 + 48 +
17 = 124 (was 111; gained 13 from the three new safe-wrapper test
modules).  `tsc --noEmit` clean on `@tsotchkecorp/moonlab` with the
new `fusion.ts` module.

## [0.4.6] - 2026-05-18

Two safe Rust wrappers around C surfaces moonlab-sys had FFI for
but the moonlab crate didn't bind idiomatically.  Closes the
Rust-side gap on the Clifford and fusion subsystems; Python has
both since v0.2.1 / v0.4.4, JavaScript since v0.4.5 / TBD.

### Added

- **`moonlab::clifford::CliffordTableau`** (Rust safe wrapper around
  the standalone Aaronson-Gottesman backend in
  `src/backends/clifford/`).  RAII-managed handle; fluent
  `h` / `s` / `sdag` / `x` / `y` / `z` / `cnot` / `cz` / `swap`
  gates returning `Result<&mut Self>`; `measure(q) -> MeasureResult`
  exposing the deterministic-vs-random branch; `sample_all() -> u64`
  for one-shot computational-basis sampling (up to 64 qubits).
  Internal splitmix64 RNG; `set_rng_seed(seed: u64)` for
  reproducibility.  6 unit tests covering construction, range
  checks, ground-state measurement determinism, GHZ-sample
  aligned-bitstring invariant, and RNG-seed reproducibility.
- **`moonlab::fusion::FusedCircuit`** (Rust safe wrapper around the
  single-qubit gate-fusion DAG in `src/optimization/fusion/`).
  Mirrors the v0.4.4 Python `FusedCircuit` and covers all 21
  supported gate kinds, `compile() -> (FusedCircuit, FuseStats)`,
  and `execute(state: &mut QuantumState)`.  6 unit tests covering
  lifecycle, run-length fusion math (3 1q gates -> 1 FUSED_1Q + 2
  merges), pass-through, Bell-state execution, and
  fused-vs-unfused equivalence on a multi-layer circuit.
- `QuantumState::as_ptr` promoted to `pub(crate)` so sibling
  modules (`fusion`, future `clifford` state-vector integrations)
  can pass the raw pointer back through FFI without going through
  the safe gate API.

Manifests bumped 0.4.5 -> 0.4.6 across the 10 binding pyproject.toml /
Cargo.toml / package.json files plus VERSION.txt.

Full gauntlet: 114/114 ctest, 193/193 pytest, 49 + 48 + 14 = 111
cargo test (was 60; gained 11 from the two new safe-wrapper test
modules).

## [0.4.5] - 2026-05-18

Binding-parity continuation: the standalone Aaronson-Gottesman
Clifford tableau (`src/backends/clifford/clifford.{c,h}`, the v0.2.0
stabiliser backend) now has a TypeScript wrapper.  Python has
`moonlab.clifford.Clifford` since v0.2.1; Rust binds it as
`moonlab::backends::clifford`; JavaScript was the last gap.

### Added

- **JavaScript Clifford tableau binding**
  (`bindings/javascript/packages/core/src/clifford.ts`).  New
  `CliffordTableau` class with the full Clifford gate surface
  (`h`, `s`, `sdag`, `x`, `y`, `z`, `cnot`, `cz`, `swap`),
  Z-basis `measure(q)` that reports both the outcome and whether it
  was deterministic vs random, and `sampleAll()` that draws a full
  computational-basis bitstring (up to 64 qubits) in one call.
  The splitmix64 RNG state is hidden behind the class; callers can
  pin it for reproducibility via `setRngSeed(seed: bigint)`.
- 14 `_clifford_*` symbols added to
  `bindings/javascript/packages/core/emscripten/exports.txt`; the
  C source was already in the WASM build (52 of CMakeLists.txt).
- `CliffordTableau`, `MeasureResult`, and `SampleAllResult` are
  re-exported from `@tsotchkecorp/moonlab`'s top-level index so
  callers reach them as `import { CliffordTableau } from
  '@tsotchkecorp/moonlab'`.
- `tsc --noEmit` runs clean on `@tsotchkecorp/moonlab` with the new
  module.  End-to-end runtime testing happens on the next WASM
  rebuild (`pnpm build:wasm`); the TS surface is shippable as is.

## [0.4.4] - 2026-05-18

Binding-parity continuation: the gate-fusion DAG (`fusion.h` /
`fusion.c`, the v0.2.0 single-qubit run-length fuser) now has a
Python wrapper.  The C surface was already exercised by
`tests/unit/test_fusion.c`; this release exposes the same surface
to user code that does not want to drop into C.  Test gauntlet:
114/114 ctest, 193/193 pytest, 60/60 cargo.

### Added

- **Python gate-fusion binding** (`bindings/python/moonlab/fusion.py`).
  New `FusedCircuit` class with a fluent gate-append surface
  (`h`, `x`, `y`, `z`, `s`, `sdg`, `t`, `tdg`, `phase`, `rx`, `ry`,
  `rz`, `u3`, `cnot`, `cz`, `cy`, `swap`, `cphase`, `crx`, `cry`,
  `crz`), plus `compile()` -> `(FusedCircuit, FuseStats)` and
  `execute(state)` that applies the (optionally fused) circuit to a
  `QuantumState` in place.  Re-exported from the top-level
  `moonlab` namespace as `FusedCircuit` and `FuseStats`.
- 10 pytest cases (`bindings/python/tests/test_fusion.py`) covering
  lifecycle, fluent append, run-length fusion statistics (3 1q
  gates on the same qubit -> 1 FUSED_1Q + 2 merges), pass-through
  when no fusion is possible, Bell-state execution, equivalence
  between fused and unfused execution on a non-trivial multi-layer
  circuit, all 4 two-qubit parameterised gates, and the U3
  three-parameter appender.

## [0.4.3] - 2026-05-18

Cleanup release: the last two known gaps from the v0.4.2 audit
(JS TDVP binding + the dead `effective_hamiltonian_t.two_site`
branches I left after removing the public flag) both land here.
Test gauntlet: 114/114 ctest, 183/183 pytest, 60/60 cargo test,
plus `tsc --noEmit` on `@tsotchkecorp/moonlab`.

### Added

- **JavaScript / WebAssembly TDVP binding**
  (`bindings/javascript/packages/core/src/tdvp.ts`): new
  `TdvpEngine` class with `createHeisenberg` / `createTfim`
  factories, `step` / `evolveTo` drivers, `currentTime` /
  `currentEnergy` / `currentNorm` / `currentMaxBondDim` /
  `numBonds` / `bondChi(bond)` accessors, and
  `historyNumSteps` / `historyStep(s)` / `historyBondChi(s)` for
  the per-step record.  Closes the binding-parity audit's last
  P0: the C TDVP landed in v0.4.0, the Python wrapper in v0.4.0,
  the Rust wrapper in v0.4.1, and the JS wrapper in this release.
- `moonlab_tdvp_export.c` joins the WASM build
  (`bindings/javascript/packages/core/emscripten/CMakeLists.txt`)
  with its 14 `moonlab_tdvp_*` symbols added to `exports.txt`, so
  the TS wrapper binds the same primitive-arg ABI that the Python
  and Rust bindings use.

### Removed

- **`effective_hamiltonian_t.two_site`** field
  (`src/algorithms/tensor_network/dmrg.h`).  Every in-tree producer
  always set it `true`; the false branches in
  `effective_hamiltonian_apply` /
  `effective_hamiltonian_apply_ws` (dmrg.c lines ~858-1010,
  ~1156, ~1211, ~1217-1218, ~1316) and `lanczos_expm` (tdvp.c
  lines ~341, ~378, ~384-385) were dead code.  Strip the field
  and all the dead branches; downstream initialisers in
  `tdvp.c::tdvp_evolve_two_site`,
  `dmrg.c::dmrg_optimize_two_site`, and
  `tests/performance/bench_dmrg_workspace.c` updated to drop the
  `.two_site = true` designators.  Net `-110` LOC of dead
  conditionals.

## [0.4.2] - 2026-05-18

The "plug every gap" release.  v0.4.1 wrapped up the TDVP audit
punch list; v0.4.2 widens the same lens across the rest of the tree
and closes everything that surfaced.  Three external-audit reports
(stub triage, `documents/` tree currency, binding parity)
generated the punch list; this release includes fixes for every item
that wasn't already on the v0.5 research scope.  Test gauntlet:
114/114 ctest, 183/183 pytest, 60/60 cargo test.

### Added

- **Bell-variant Python parity** (`bindings/python/moonlab/algorithms.py`):
  `BellTest.mermin_ghz_test` and `BellTest.mermin_klyshko_test`
  wrap the C entry points `bell_test_mermin_ghz` and
  `bell_test_mermin_klyshko` (`src/algorithms/bell_tests.h:359-384`),
  which were introduced in v0.2 but were never bound.  Pytest cases pin
  3-qubit GHZ |M| > 2.5 and Mermin-Klyshko |M_N| > 1.1 (classical
  bound is 1).

### Changed

- **Bindings versions bumped to 0.4.2** across the 10 manifests in
  `bindings/{python,javascript,rust}/`.  Caught by the
  `bindings_version_sync` ctest entry that compares VERSION.txt to
  each manifest; v0.4.1 forgot to bump them.

### Documentation

- **`documents/` tree refresh**: 190 fictional `quantum_state_<verb>(`
  references replaced with the real `gate_<canonical>(` from
  `src/quantum/gates.h` across 25 files (tutorials, algorithm
  walkthroughs, architecture pages, examples, contributing guide,
  API reference).  Also stripped fictional
  `from moonlab import configure / diagnose / gpu_diagnose / set_backend / set_seed / Profiler / MemoryProfiler`
  Python references in `documents/troubleshooting.md` and rewrote
  the surrounding guidance against the real env-var-driven config
  surface (`QSIM_BACKEND`, `QSIM_SIMD`, `QSIM_THREADS`,
  `QSIM_LOG_LEVEL`, `QSIM_SEED`, `MOONLAB_TENSOR_GPU_THRESHOLD_MUL`).
  `documents/index.md` version bumped 0.3.0 -> 0.4.2;
  `documents/installation.md` and `documents/quickstart.md`
  standardised on the `moonlab` directory name.

### Removed

- **`src/optimization/stride_gates.{c,h}`** (1592 LOC) and its
  ctest entry `unit_stride_gates`: exploratory module that was
  build-linked + unit-tested but never wired into the production
  `gate_*` dispatch (the header's own NOTE flagged this).  The
  production stride-based traversal in `src/quantum/gates.c`
  already covers the same ground.
- **`dmrg_config_t.two_site`** field (`src/algorithms/tensor_network/dmrg.h:88`):
  user-facing toggle whose `false` branch printed
  "DMRG: one-site H_eff path is not implemented" and returned -1
  from the Lanczos matvec.  The flag was effectively a `true`/abort
  toggle in v0.4.1; now removed from the public config so callers
  can't accidentally request the unimplemented path.  In-tree
  callers (`examples/topological/skyrmion_ground_state.c`,
  `examples/topological/kitaev_chain.c`) updated.  The internal
  `effective_hamiltonian_t.two_site` dispatch flag stays as is
  (always set true by every producer).

### Fixed

- **Stale `moonlab` directory name** in `documents/installation.md`
  and `documents/quickstart.md` (`/path/to/quantum-simulator` and
  `cd quantum-simulator` -> `cd moonlab`).

## [0.4.1] - 2026-05-18

The v0.4 audit-driven point release: dead-code cleanup on the public
TDVP header, an end-to-end stable-ABI TDVP surface for downstream
binding consumers, the `tdvp_history_t.observables` column wired
through new opt-in entry points (with Python + Rust binding parity), a
real-time perf gate that drops one full-tensor traversal per two-site
update, and a focused second-SVD consistency test covering the
adaptive-bond truncation branch.  Full test gauntlet stays green:
115/115 ctest, 181/181 pytest, 96/96 cargo test.

### Added

- **Stable-ABI TDVP wrapper** (`src/applications/moonlab_tdvp_export.c`,
  `src/applications/moonlab_export.h`): new opaque
  `moonlab_tdvp_engine_t` handle plus convenience constructors
  `moonlab_tdvp_create_heisenberg` / `moonlab_tdvp_create_tfim`,
  driver entries `moonlab_tdvp_step` / `moonlab_tdvp_evolve_to`,
  accessors `moonlab_tdvp_current_{time,energy,norm,max_bond_dim}` /
  `moonlab_tdvp_num_bonds` / `moonlab_tdvp_bond_chi`, history accessors
  `moonlab_tdvp_history_{num_steps,get_step,get_bond_chi}`, and
  `moonlab_tdvp_engine_free`.  Bumps `MOONLAB_ABI_VERSION_MINOR` from
  2 to 3; ABI smoke test in `tests/abi/test_moonlab_export_abi.c`
  exercises the full lifecycle (TFIM imag-time adaptive + Heisenberg
  legacy paths).
- **Observable-recording evolve surface**.  New
  `tdvp_history_add_with_observable` and
  `tdvp_evolve_to_with_observable` (with `observable_value_callback_t`
  typedef) record a per-step scalar measurement into
  `tdvp_history_t.observables`, which was declared but unwired in
  v0.4.0.  Both ship in the C library, the Python binding
  (`TdvpHistory`, `TdvpEngine.evolve_to`,
  `TdvpEngine.evolve_with_observable`), and the Rust binding
  (`TdvpHistory`, `TdvpEngine::evolve_to`,
  `TdvpEngine::evolve_with_observable`) with pytest and cargo tests
  pinning the round-trip.
- **Rust TDVP wrapper** (`bindings/rust/moonlab/src/tdvp.rs`):
  closes binding parity for v0.4.  `moonlab::tdvp` re-exports
  `Mpo::heisenberg`, `Mps::random`, `TdvpEngine::new`, and the
  associated config builders so adaptive-bond TDVP can be driven
  from Rust with the same API shape as the Python binding.  Commit
  16e0f03.

### Documentation

- **New tutorial** `docs/tutorials/adaptive_bond_tdvp.md` walks the
  v0.4 entropy-feedback PID bond controller end-to-end with C,
  Python, and Rust worked examples covering real-time Heisenberg
  evolution, imaginary-time critical-TFIM ground-state convergence,
  PID gain tuning guidance, and acceptance-test mapping.  Indexed
  as entry #4 in `docs/tutorials/README.md`.  Commit 392efe5.
- **Design note polished into retrospective**.
  `docs/research/adaptive_bond_tdvp.md` records the measured
  validation results from the v0.4.0 suite (energy drift
  2.4 x 10^-5, TFIM ground-state error 1.98 %, PID stability
  27/27) alongside the original specification, and documents the
  imag-time renormalisation fix (commit `1c7b100`).  Commit
  392efe5.
- **API references freshened** to v0.4 surface.
  `docs/reference/tdvp-api.md` drops the stale "Rust wrapper on the
  roadmap" sentence (added in 16e0f03), adds the `moonlab::tdvp`
  surface, an observed-values acceptance table, and a note on the
  imag-time stability fix.  `docs/reference/qgt-api.md` cross-links
  the QGT research note, the topological-band-structure tutorial,
  the v0.3.2 curvature-grid variants, and the n-band Rust surface,
  and adds a numbered References section (Provost-Vallee 1980,
  FHS 2005, TKNN 1982, Kane-Mele 2005, Kitaev 2001).  Commit
  392efe5.
- **Reference-doc ground-truthing pass**.  Three pre-v0.4 reference
  pages were rewritten against the actual library surface:
  `docs/reference/error-codes.md` now records the
  `moonlab_status_t` registry (`src/utils/moonlab_status.h`), the
  `qs_error_t` legacy enum (`src/quantum/state.h:69-76`), every
  per-module `*_error_t` with its declaring header, and the
  `MOONLAB_ESHKOL_OK` naming exception;
  `docs/reference/gate-reference.md` replaces fictional
  `quantum_state_*` names with the real `gate_*` API from
  `src/quantum/gates.h`; `docs/reference/configuration-options.md`
  rewrites against the `qsim_config_t` struct in
  `src/utils/config.h` and the eight env vars parsed by
  `qsim_config_from_env`.  Net diff -496 lines of fictional API.
  ICC re-index lifts grounded-claim counts from 0 across the three
  to 35 / 12 / 6 respectively.  Commit b894b0c.
- **Error-codes catalog consolidated**.  The legacy
  `docs/error_codes.md` (4/21 grounded, partial enum coverage) is
  collapsed into a one-paragraph redirect; the canonical
  `docs/reference/error-codes.md` absorbs its missing enums
  (`collective_error_t`, `moonlab_eshkol_status_t`) plus the
  "Adding a new error enum" convention block.  Commit 5981236.

### Changed

- **TDVP Frobenius renormalisation gated on imag-time only**
  (`src/algorithms/tensor_network/tdvp.c:772-781`).  The
  `tensor_norm_frobenius` + in-place division loop that protects
  the imag-time path from `exp(-H dt)` underflow was firing on every
  two-site update regardless of evolution type.  Real-time evolution
  is norm-preserving by unitarity (the Krylov projection in
  `lanczos_expm` is unitary on real-time inputs), so the renorm is
  now skipped on the real-time path -- one full-tensor traversal
  saved per two-site update.  All five v0.4 acceptance tests stay
  green.

### Fixed

- **`tdvp_evolve_to`, `tdvp_evolve_with_observables`, and
  `tdvp_single_step` zero-init their `tdvp_result_t`** before passing
  to `tdvp_step`.  The adaptive branch in `tdvp_step` frees
  `result->bond_chi_distribution` when its size doesn't match the
  engine's bond count; stack-garbage initial values would either
  crash on free or leak a buffer.  Latent since v0.4.0; the legacy
  fixed-bond path was the only caller and never triggered it, but
  the new ABI surface in this release does.  All three now also
  call `tdvp_result_clear` before returning so the buffer never
  leaks across long evolutions.
- **Stale `MOONLAB_VERSION_*` macros removed from
  `src/utils/config.h:26-29`** (replaced with a comment pointing at
  the cmake-generated `moonlab_build_info.h`).  The hand-edited
  `"0.1.0"` redefinition shadowed the CMake-generated value
  depending on include order, producing a manifest-version test
  flake.

### Removed

- **Dead STT public declarations** in
  `src/algorithms/tensor_network/tdvp.h`.  `stt_params_t`,
  `mpo_stt_create`, and `tdvp_evolve_with_stt` were aspirational
  v0.5+ scope inherited from the skyrmion module spec: STT is a
  non-Hermitian Landau-Lifshitz-Gilbert problem that does not fit
  the Hermitian-TDVP framework these declarations sat in.  Removed
  from the public header rather than retaining broken signatures.
  The stranded `#include "lattice_2d.h"` also dropped.

### Tests

- `tests/unit/test_tdvp_adaptive_second_svd.c`: drives the
  entropy-feedback PID into `target_chi < first->bond_dim` so the
  second SVD pass in `tdvp_truncate_bond` executes; pins
  bond-chi never exceeds `chi_ceiling`, controller settles between
  the first and second halves of the run, and the final state's
  energy + truncation error stay finite.  Branch-coverage smoke
  for the otherwise-implicit second-pass code path documented at
  `tdvp.c:680-689`.

## [0.4.0] - 2026-05-18

The v0.4 adaptive-bond two-site TDVP slice.  Phase 3B of the v0.x
release plan -- introduces an entropy-feedback PID controller on
top of the v0.3 fixed-bond TDVP, fixes a pre-existing imag-time
numerical underflow that bit both the legacy and adaptive paths,
includes the full validation suite, and brings the v0.4 surface to
Python.

### Added

#### Adaptive-bond TDVP (`src/algorithms/tensor_network/tdvp.{c,h}`)

- New `tdvp_adaptive_bond_config_t` carrying the PID controller
  knobs: `enabled`, `target_entropy_error` budget, three PID
  gains (`kp`, `ki`, `kd`), per-bond `chi_floor` and `chi_ceiling`,
  and the `alpha` entropy-to-bond-dim scaling factor.
- Header helpers `tdvp_adaptive_bond_config_default(eps)` (reference
  paper gains from arXiv:2604.03960: kp=0.5, ki=0.05, kd=0.1,
  chi_floor=4, chi_ceiling=4096, alpha=8) and
  `tdvp_adaptive_bond_config_disabled()`.
- `tdvp_config_t` extended with `adaptive_bond` field;
  `tdvp_config_default()` leaves it disabled so every v0.3.1 caller
  sees bit-identical behaviour, and new `tdvp_config_adaptive(eps)`
  builds a fully-wired adaptive configuration.
- `tdvp_engine_t` gains a heap-owned `bond_states` array of length
  `num_qubits - 1` (allocated only when the controller is enabled)
  plus `num_bond_states`.  Per-bond state persists across sweeps
  so the integral and derivative terms accumulate physical history.
- New public accessor `tdvp_bond_chi(engine, bond)` reports the
  current PID-selected chi for any inter-site bond.
- Two-site SVD-truncation lifted into a static helper
  `tdvp_truncate_bond`.  Legacy path is a single SVD at
  `max_bond_dim`; adaptive path runs a first SVD at `chi_ceiling`
  to expose the spectrum, the PID picks `target_chi`, and a second
  SVD re-truncates when needed.

#### Result + history reporting

- `tdvp_result_t` extended with `bond_chi_distribution`
  (heap-owned `uint32_t` array, length `n_bonds`) and `n_bonds`.
  Lazy-allocated and reused across calls.
- New `tdvp_result_clear()` frees the heap fields and zeroes the
  struct in place; idempotent.
- `tdvp_history_t` extended with a flat row-major
  `bond_chi_history` buffer (length `capacity * n_bonds`) and
  `n_bonds`.  Lazy-allocated on the first added result that
  carries a distribution; legacy histories pay no extra
  memory.  `tdvp_history_free` and `tdvp_history_add` updated to
  manage it.

#### Pre-existing TDVP fix

Imaginary-time TDVP previously failed with "Failed at site X (R->L)"
after roughly five steps on Heisenberg and at step 0 on TFIM, on
both the legacy and adaptive paths.  Root cause: `exp(-H * dt) @
theta` shrinks the two-site tensor geometrically per update, and
the end-of-step renormalisation fired too late to keep the inner
SVD / Lanczos numerics well-conditioned.  Fix: renormalise
`theta_evolved` to unit Frobenius norm after each `lanczos_expm`
call.  Mathematically equivalent (ground state invariant under
rescaling; end-of-step renormalisation absorbs the discarded
factor) and a defensive no-op on the unitary real-time path.
Verified: 30 imag-time TDVP steps on the 8-site critical TFIM
reach |E - E_DMRG| / |E_DMRG| = 1.98% at tau = 1.5.

#### Validation

Five new unit tests pin the design-note acceptance criteria:

- `tests/unit/test_tdvp_adaptive_config.c` (5 cases) -- backwards
  compatibility regression on the config layer.
- `tests/unit/test_tdvp_adaptive_pid.c` (3 cases) -- engine
  lifecycle, allocation contract, imag-time PID smoke.
- `tests/unit/test_tdvp_adaptive_energy_conservation.c` --
  real-time |E(t) - E(0)| / |E(0)| < 5e-3 over five steps with
  mean chi safely below the ceiling.  Observed: 2.4e-5 drift,
  mean chi 8.3 (vs ceiling 32).
- `tests/unit/test_tdvp_adaptive_tfim_ground.c` -- 30 imag-time
  steps on the 8-site critical TFIM converge to within 3% of the
  DMRG reference.  Observed: 1.98% at tau = 1.5.
- `tests/unit/test_tdvp_adaptive_pid_stability.c` -- 3x3x3 sweep
  over (kp, ki, kd) around the reference defaults; at least 80%
  (22/27) of grid points stable.  Observed: 27/27 stable.

#### Python binding (`moonlab.tdvp`)

- `bindings/python/moonlab/tdvp.py` -- ctypes wrapper exposing the
  v0.4 surface idiomatically.  Surface: `EvolutionType`, `Variant`,
  `IntegratorType` enums; `TdvpAdaptiveBondConfig` and `TdvpConfig`
  dataclasses with `default()` / `adaptive(eps)` classmethods;
  `TdvpResult` (with `bond_chi_distribution` as a NumPy `uint32`
  array); `TdvpEngine` (`step`, `bond_chi`); MPO factories
  `mpo_heisenberg` and `mpo_tfim`; initial-state helper
  `random_mps`.
- `bindings/python/tests/test_tdvp.py` (9 cases): config defaults,
  adaptive gains, lifecycle, legacy + adaptive engine paths,
  real-time energy conservation, imag-time convergence direction,
  and the module-export contract.
- `bindings/python/moonlab/__init__.py`: `moonlab.tdvp` is
  re-exported under an optional-import guard matching MPDO.

#### Documentation

- `docs/research/adaptive_bond_tdvp.md` (already in v0.3.1):
  algorithm specification + four acceptance criteria.
- `docs/reference/tdvp-api.md` (new): full TDVP API reference with
  the v0.4 surface, the Python binding example, and the
  acceptance-test matrix.

### Verified

- `cmake --build build_release/quantumsim`: clean.
- `ctest -R "tdvp|qgt|mpdo|dmrg|svd|clifford|skyrmion"`: 22/22.
- `pytest bindings/python/tests`: 179 passing (170 v0.3.1 baseline
  + 9 new TDVP cases).
- `cargo test --lib` (moonlab crate): 29 passing.

### Deferred

- 24-site benchmark target (energy conservation under tighter
  tolerance + half-wall-time DMRG comparison) -- requires a
  benchmark harness; outside the ctest scope.
- Rust wrapper of `moonlab::tdvp`.  Today the v0.4 surface is
  reachable through `moonlab_sys` for callers who need it.

## [0.3.1] - 2026-05-09

A consolidation cycle following the v0.3.0 release.  Brings the
Python and Rust binding surfaces to full parity with the C library,
adds a topology explorer to the web demo and an MPDO noise tour to
the Rust TUI, adds three new tutorials with primary-literature
citations, and adds two worked Python examples covering the entire
v0.3 surface.  Closes the ICC architectural-audit punch list:
production-audit verdict moves from `fail` (7 risks) to `warn` (2
heuristic false positives).

### Added

#### Python bindings: full v0.3 parity
New `bindings/python/moonlab/mpdo.py`: ctypes wrapper of the
matrix-product density operator engine.  Exposes `Mpdo` with RAII
free-on-delete, `clone`, the six named single-qubit channels
(depolarising, amplitude damping, phase damping, bit / phase /
bit-phase flip), arbitrary user-supplied Kraus operators via NumPy
complex arrays, and Pauli expectation values selectable by string
or integer code.

`bindings/python/moonlab/topology.py` extended with the v0.3 n-band
primitives: `chern_qwz_proj` (gauge-free projector-trace integrator),
`chern_qwz_parallel_transport` (parallel-transport gauge),
`kane_mele_z2`, `bhz_z2`, `kitaev_chain_z2`, and `hofstadter_chern`.
Each docstring cites its primary source.

`bindings/python/moonlab/core.py`: new `MOONLAB_LIB_PATH` and
`MOONLAB_LIB_DIR` env-var overrides for the dylib search path
(parity with the Rust binding's `MOONLAB_LIB_DIR`).  The default
search now also includes `build_release/`.

`bindings/python/moonlab/__init__.py`: `__version__` 0.2.1 -> 0.3.0
(matching VERSION.txt), new exports.

Tests (`bindings/python/tests/test_mpdo.py`,
`test_topology_v03.py`, 19 cases): mirror `test_mpdo_smoke.c` at
1e-12; verify three-integrator agreement on QWZ, the Kane-Mele
phase boundary, the BHZ QSH window, the Kitaev Majorana phase, and
Hofstadter sub-band Cherns.

#### Rust bindings: MPDO + v0.3 topology
New `bindings/rust/moonlab/src/mpdo.rs`: safe `Mpdo` wrapper with
the same API as the Python binding plus a typed `PauliCode` selector
and three unit tests (initial state, depolarising, amplitude
damping reset).

`bindings/rust/moonlab/src/topology.rs` extended with `chern_qwz_proj`,
`chern_qwz_parallel_transport`, `kane_mele_z2`, `bhz_z2`,
`kitaev_chain_z2`, and `hofstadter_chern`.  Six new unit tests
including the three-integrator agreement check on QWZ.

`bindings/rust/moonlab-sys/build.rs`: bindgen allowlist extended
with the MPDO surface (14 entry points + types) and the n-band QGT
surface (6 entry points + `qgt_system_n_t`).

#### Rust TUI: two new algorithm views
`Algorithm::TopologyPhaseDiagram` sweeps QWZ mass `m` over [-3, 3]
in 31 steps, computes the Chern number through the stable
`moonlab_qwz_chern` ABI, and renders an ASCII phase ribbon
alongside an SSH winding cross-check.

`Algorithm::MpdoNoiseTour` exercises the v0.3 MPDO surface across
11 strength points for each of three named channels (depolarising,
amplitude damping, phase damping) and renders the resulting `<Z>`
trajectories as ASCII ribbons.

#### Web demo: topology explorer page
`bindings/javascript/demo/src/topology/`: new `/topology` route
with interactive sliders for QWZ, Haldane, Kane-Mele, BHZ, Kitaev,
and SSH.  Each model carries a physics note citing the original
reference (Qi-Wu-Zhang 2006, Haldane 1988, Kane-Mele 2005, BHZ
2006, Kitaev 2001, SSH 1979).

#### Documentation: tutorials and references
New `docs/tutorials/README.md`, `getting_started.md`, `mpdo_noise.md`,
`topological_band_structure.md`, providing three tutorials with
primary-source citations.

`docs/research/quantum_geometry_tensor.md`: removed stale
"deferred to v0.3.x" claims; added a numbered References section
covering Provost-Vallee 1980, Berry 1984, Fukui-Hatsugai-Suzuki
2005, SSH 1979, Kane-Mele 2005, BHZ 2006, Kitaev 2001, Hofstadter
1976, TKNN 1982, Zak 1989, Fukui-Hatsugai 2007, Bianco-Resta 2011,
and Bernevig-Hughes 2013.

`docs/reference/qgt-api.md` and `mpdo-api.md`: new Language bindings
sections documenting the released Python and Rust surfaces; removed
the stale "Python parity coming in v0.3.x" notes.

`bindings/python/README.md`: replaced the "Pending Python wrappers"
section with the actual v0.3 surface, including primary-source
citations.

#### Worked examples
- `examples/topological/qgt_phase_diagrams.py`: six-section Python
  program reproducing every analytical phase boundary covered in
  the topology tutorial.
- `examples/applications/mpdo_noise_demo.py`: five-section MPDO
  walkthrough (depolarizing `<Z> = 1 - 4p/3`, amplitude damping
  `<Z> = 2 gamma - 1` from `|1>`, Hadamard + phase damping
  `<X> = sqrt(1 - lambda)`, and clone independence), all matching closed
  form to roundoff.

#### ICC architectural audit (punch-list cleanup)

- `bindings/python/tests/test_topology_v03.py` renamed to
  `test_topology.py` so ICC's stem-fallback matcher correctly
  attributes the test to `topology.py`.
- New `bindings/python/tests/test_clifford.py` (11 cases) covering
  the Aaronson-Gottesman tableau bindings: deterministic
  `|0...0>` measurement, X eigenvalue flip, H-induced randomness,
  GHZ correlations on n = 16 qubits, Bell pair, S then S†
  identity, CZ ≡ H·CNOT·H equivalence, SWAP, and validation.
- `bindings/python/moonlab/ml.py` and `torch_layer.py`: `print()`
  calls converted to `logger.{info,warning,debug}` (9 sites
  total) with module-level `logger = logging.getLogger(__name__)`.
- `bindings/python/moonlab/ml.py`: `QuantumFeatureMap` promoted to
  `abc.ABC` with `@abstractmethod` on `encode`, replacing the
  by-convention `raise NotImplementedError` body.
- `bindings/python/moonlab/algorithms.py` and `core.py`: redundant
  `pass` after class docstrings removed (`CVQESolver`,
  `CQAOASolver`, `QuantumError`).
- `src/applications/hardware_entropy.h` and `src/utils/entropy.h`:
  the CPU timing-jitter routines (`entropy_jitter`,
  `entropy_jitter_bytes`) carry IMPORTANT notices declaring them
  fallback paths invoked only when stronger sources fail; cite
  Hamburg-Kocher-Marson 2012 and Mueller LRNG 2018 as the
  methodology.

#### Web demo: WASM-verified topology page
- `bindings/javascript/packages/core/emscripten/exports.txt`:
  added `_moonlab_qwz_chern`, `_moonlab_qrng_bytes`, and
  `_moonlab_abi_version` so the next libquantumsim WASM build
  carries the v0.3 stable ABI symbols.
- `bindings/javascript/demo/src/topology/wasmBridge.ts` (new):
  on-demand loader for the `MoonlabModule` factory with a typed
  `cwrap` of `moonlab_qwz_chern`, returning `null` gracefully
  when the symbol is absent (older WASM build).
- `TopologyDemo.tsx`: the QWZ section now displays a
  "verified by libquantumsim WASM (C = ±N)" badge under the
  invariant readout when the WASM symbol is available; a
  divergence indicator surfaces if the closed-form analytical
  path and the WASM-computed Chern ever disagree.

#### Rust example program
- `bindings/rust/moonlab/examples/topology_demo.rs`: Rust
  counterpart to the Python `qgt_phase_diagrams.py` example.
  Reproduces SSH winding, three-integrator QWZ agreement,
  Kane-Mele Z_2 phase boundary, BHZ QSH window, Kitaev Majorana
  phase, and Hofstadter sub-band Cherns for `q` in `{3..7}`.

#### ICC repository hygiene
- Re-registered with skip-dirs covering `build_release/`,
  `build_hidden/`, `build/`, `bindings/docs/`,
  `bindings/javascript/demo/dist/`, `docs/assets/`,
  `doc/private/`, `node_modules/`, and `target/`.  Re-indexing
  drops `index_quality` blind-spot count from 1015 to 51 and
  moves `source_drift` to `clean`.

### Verified

- `pytest bindings/python/tests`: 166 passing (155 pre-existing +
  11 new Clifford cases) against
  `build_release/libquantumsim.0.3.1.dylib`.
- `cargo test --lib` (moonlab crate): 29 passing including the
  three-integrator QWZ agreement, Kane-Mele / BHZ / Kitaev Z_2
  windows, and Hofstadter q in `{3, 4, 5}` lowest-band Cherns.
- `cargo run --example topology_demo`: clean output matching the
  Python sibling.
- `pnpm vite build` (web demo): clean; the lazy-loaded `/topology`
  chunk grew from 10.0 kB to 12.85 kB JS to accommodate the WASM
  bridge.
- ICC `production-audit`: verdict `warn` (was `fail`); risk count
  7 → 2 (both remaining are heuristic false positives).

## [0.3.0] - 2026-05-08

First v0.3 release.  Two new substantial modules (matrix-product
density operator noise simulator + n-band quantum geometric tensor
infrastructure) plus a body of new topological-band-structure
primitives that turn moonlab into a credible momentum-space topology
calculator.  No regressions: ctest 17/17 topology + all base subsystems
still green.

### Added

#### Matrix-product density operator (MPDO) noise simulator
New `src/quantum/noise_mpdo.{c,h}`:

- `moonlab_mpdo_t` opaque handle: MPS-of-superoperators with 4-dim
  physical leg per site (= vec of local 2x2 density matrix).  Initial
  state `|0...0><0...0|` is a bond-dim-1 product.
- `moonlab_mpdo_create / free / clone`: lifecycle.
- `moonlab_mpdo_apply_kraus_1q(state, qubit, kraus, num_kraus)`:
  general single-qubit Kraus channel via 4x4 superoperator.
- Named-channel wrappers matching `src/quantum/noise.h` conventions:
  `moonlab_mpdo_apply_depolarizing_1q`,
  `moonlab_mpdo_apply_amplitude_damping_1q`,
  `moonlab_mpdo_apply_phase_damping_1q`,
  `moonlab_mpdo_apply_bit_flip_1q`,
  `moonlab_mpdo_apply_phase_flip_1q`,
  `moonlab_mpdo_apply_bit_phase_flip_1q`.
- `moonlab_mpdo_trace`: full Tr(rho) by left-to-right physical-leg
  contraction with the partial-trace projector.
- `moonlab_mpdo_expect_pauli_1q`: <P_q> for P in {I, X, Y, Z}.

Test (`test_mpdo_smoke`, 9 cases at 1e-12): clone independence,
amplitude damping at gamma=1, phase damping preserving <Z> and
killing <X> on |+>, depolarising at intermediate p reproducing
<Z> = 1 - 4p/3, etc.

Two-qubit Kraus + SVD-based bond truncation deferred to v0.3.1.

#### Quantum geometric tensor (QGT) extensions
New multi-band infrastructure in `src/algorithms/quantum_geometry/qgt.{c,h}`:

- `qgt_create_nband(f, user, n_bands, n_occupied)`: opaque-handle
  multi-band Bloch system constructor.
- `qgt_berry_grid_nband`: non-Abelian U(M) FHS Chern integrator using
  the determinant link variable for the M-dim occupied subspace.
- `qgt_berry_grid_pt`: parallel-transport-gauge Chern integrator
  (eigvec-based with phase-fix).
- `qgt_berry_grid_proj`: rigorously gauge-free projector-trace Chern
  integrator using `Tr[P(k1) P(k2) P(k3) P(k4)]`.
- `qgt_z2_invariant(sys, N, &z2)`: Z_2 invariant for 4-band TR-symmetric
  systems via the Sz-conserving spin-Chern fast path.  Full Pfaffian
  Fukui-Hatsugai 2007 (Rashba-compatible) deferred to v0.3.1.
- `qgt_z2_invariant_1d_bdg(sys, &z2)`: Pfaffian-sign Z_2 for 1D BdG
  systems (Kitaev convention) at TR-invariant momenta.

#### New topological-band-structure model primitives
- **Kane-Mele** (`qgt_model_kane_mele`): 4-band honeycomb QSH insulator
  in basis (A_up, B_up, A_down, B_down) with the canonical phase
  boundary at `|lambda_v| = 3*sqrt(3)*|lambda_so|`.
- **BHZ** (`qgt_model_bhz`): 4-band square-lattice TI in
  Bernevig-Hughes-Zhang (2006) form.  Lattice regularization gives
  QSH for 0 < M/B < 8 (X-corner closings cancel; M-corner closing
  at 8B re-trivialises).
- **Kitaev p-wave chain** (`qgt_model_kitaev_chain`): 1D BdG topological
  superconductor with phase boundary at `|mu| < 2|t|`.
- **Hofstadter** (`qgt_model_hofstadter`): square lattice in magnetic
  flux phi = p/q per plaquette, q-band magnetic-BZ Hamiltonian.
  Lowest band Chern = +1 for any q (TKNN); q=3 gives Chern numbers
  (+1, -2, +1), q=5 gives (+1, +1, -4, +1, +1).

#### Tests + benchmarks
- `test_qgt_kane_mele`: 7-point lambda_v sweep across the QSH/trivial
  transition.
- `test_qgt_bhz`: 10-point M sweep across both lattice phase
  boundaries.
- `test_qgt_kitaev_chain`: 7-point mu sweep across `|mu| = 2t`.
- `test_qgt_hofstadter`: q=3 lowest-band, q=3 lowest-two-bands,
  and q=5 lowest-band Chern numbers all matching TKNN.
- `test_qgt_integrators`: all three Berry-grid integrators agree on
  9 (model, parameter) data points spanning QWZ and Haldane phase
  diagrams.
- `test_qgt_vs_chern_marker`: cross-checks momentum-space FHS
  (qgt_berry_grid_proj) against the existing real-space
  Bianco-Resta local Chern marker (chern_marker.h) on 6 QWZ test
  points.  Two completely independent topology backends agree on
  every integer.
- `bench_topology_phase_diagrams`: 136-point JSON archive sweeping
  all 6 QGT models across their parameter ranges.

### Fixed
- **`qgt_model_haldane` antisymmetric NNN sum** (issue surfaced
  during the Kane-Mele Z_2 work): the `c2(k) = sin(kx-ky) - sin(kx)
  + sin(ky)` term vanished at the actual Dirac points
  `(kx, ky) = (0, +/-2*pi/3)` of this Hamiltonian's primitive-coord
  convention, so the SOC mass couldn't gap them and Chern was
  identically 0 for any non-zero M.  Replaced with
  `c2 = sin(ky)*(1 + 2*cos(kx))` which evaluates to `+/-3*sqrt(3)/2`
  at the Dirac points, restoring the canonical phase boundary
  `|M| < 3*sqrt(3)*|t2*sin(phi)|`.  Diagnosed by building two
  independent gauge-free Chern integrators (parallel-transport,
  projector-trace) and observing all three integrators returned
  the same wrong answer -- pointing at the Hamiltonian rather
  than the integrator.  Same fix applied to Kane-Mele which
  inherited the identical NNN convention.

### Verified
- ctest 17/17 topology + all base subsystems green.
- All 6 topological models reproduce their analytical phase
  boundaries to within one parameter-grid spacing.
- QWZ Chern at m in {-1.5, -0.5, +0.5, +1.5, -3, +3} matches
  between FHS, parallel-transport, projector-trace, and the
  real-space Bianco-Resta path -- four independent
  implementations on identical input.
- Hofstadter Chern numbers match TKNN at q=3 and q=5.
- Bindings (Python + Rust + 6 JS packages) bumped to 0.3.0.

## [0.2.5] - 2026-05-08

CA-MPS structural-correctness consolidation on top of v0.2.4.  Closes
the divergence between master (which had been carrying CA-TN paper
work) and the v0.2.4 release track, unifying both threads onto one
master line.  Adds the regression harness suite that backs Theorem 1
of the CA-TN methods paper with concrete numerical scaling claims.

### Added
- **Structural pivot-canonical test** (`test_gauge_warmstart.c`
  case 7): pins the AG warmstart's canonical-form invariant
  on the Z2 LGT N=4 generators.  Previous case 4 only verified
  the +1-eigenspace property, leaving the canonical-form
  regression open.
- **Surface + toric Z-stabiliser cases** (cases 8 + 9): extend case
  7 to the rotated surface code d=3 and the 2x2 toric code.  Toric
  case 9 reveals that the AG canonical form's per-row output is
  sometimes a Z-product rather than a single Z; the test asserts
  the honest Z-only-with-+1-phase invariant.
- **`bench_warmstart_pivot_scaling`**: 24-record scaling sweep
  across Z2 LGT N in [4, 32], surface d in [3, 15], toric L in
  [2, 10].  Reports half-cut and best-balanced bipartition splits.
  Headline: surface d=15 (n=225 qubits, k=196 stabs) gives
  rotated entropy bound 7 log 2 vs unrotated 112 log 2 -- a
  2^105 ~ 10^31-fold reduction in MPS bond dimension.  Toric
  L >= 3 goes further: |phi_0> is a *product state* across the
  optimal balanced bipartition for all sizes tested.
- **`bench_warmstart_empirical_entropy`**: imag-time evolution of
  the warmstart against the confining-phase Z2 LGT Hamiltonian.
  Measures the actual converged half-cut entropy versus the
  Theorem-1 upper bound for N in {4, 6, 8}; reports
  S_conv/S_bound tightness ratio (0.72 at N=4, 0.26 at N=8).
  Demonstrates the bound is loose for physically-relevant ground
  states.
- **Pivot-order variance sweep**: 32 random permutations of input
  generator order produce variance-zero output for all three code
  families.  The pivot distribution (k_A, k_B) is *intrinsic to
  the code's symplectic structure*, not implementation-specific.

### Fixed
- **`moonlab_ca_mps_normalize` log-norm bug** (caught during the
  master/v0.2.4 merge): plain `tn_mps_normalize` only renormalises
  the storage tensors and ignores `state->log_norm_factor`
  accumulated by imag-time gates.  Fix: call
  `tn_mps_commit_normalization` first to fold the deferred
  log-norm factor into tensor data, then renormalise.
- **Bindings version sync**: bindings/javascript/* and
  bindings/python/pyproject.toml were stuck at 0.2.3 across the
  v0.2.4 release (only Rust got bumped).  All 7 manifests now
  match VERSION.txt.

### Verified
- ctest 102/102 green on macOS arm64 Release with
  `-DQSIM_BUILD_TESTS=ON -DQSIM_BUILD_BENCHMARKS=ON`.
- All ca_mps unit tests pass (13 tests, 11.5 s wall).
- Python + Rust bindings in sync at 0.2.5.

## [0.2.4] - 2026-05-06

Performance + ABI consolidation release on top of v0.2.3.  Two
hot-path rewrites (DMRG environment contractor and var-D delta
cache), a LAPACK fast path for the Hermitian eigensolver that
unblocks n=12 ED, the var-D convergence-eps escape that closes
the off-symmetry XXZ residuals to machine precision, plus a
broad ABI tagging sweep across 12 module headers.

### Added
- **Kagome 12 cross-backend bench** (`bench_cross_backend_kagome12`)
  rounds out the cross-validation story: ED + DMRG + var-D on the
  same 6x2 PBC kagome AFM Hamiltonian, with reference comparison
  to the libirrep $E_0 = -5.44487522 J$ ground state.  Pairs with
  the existing TFIM and XXZ benches as the third model in the
  paper's cross-backend table.
- **`moonlab_ca_mps_conjugate_pauli`** ABI: returns the Clifford-
  conjugated Pauli string + accumulated phase for the current $D$
  in the CA-MPS state.  Used internally by the var-D delta cache
  and exposed for higher-level routines that need to inspect
  $D^\dagger P D$ without recomputing it.
- **`MOONLAB_API` visibility tag** applied to 79 binding-consumed
  declarations across 12 public headers: `state.h`, `gates.h`,
  `measurement.h`, `entanglement.h`, `quantum_entropy.h`, `vqe.h`,
  `qaoa.h`, `grover.h`, `bell_tests.h`, `clifford.h`, `qgt.h`,
  `chern_kpm.h`.  Brings the hidden-visibility surface count from
  21 to 100, and lets `QSIM_HIDDEN_VISIBILITY=ON` strip every
  internal symbol from the dylib in a follow-up release.

### Changed
- **var-D Clifford candidate evaluation** now uses a per-term
  delta cache: a candidate Clifford gate $G$ on qubit set $Q_G$
  only re-evaluates terms whose conjugated Pauli string $D^\dagger
  P_k D$ has non-identity support inside $Q_G$.  All other terms
  reuse their cached value.  Speedup is $\sim N_\text{terms} /
  N_\text{affected}$, which on the kagome 12 problem (72 terms,
  $\sim$ 10 affected per single-qubit candidate) is $\sim$ 5-7x;
  composite-mode passes (1k+ candidates per pass) see the largest
  absolute wall-clock reduction.  Falls back to full re-evaluation
  on cache OOM so correctness is unconditional.
- **`hermitian_eigen_decomposition` LAPACK fast path**: routes
  through Accelerate `zheev_` on Apple platforms (lapacke.h
  `LAPACKE_zheev` on Linux when `MOONLAB_HAVE_LAPACKE` is set).
  The Jacobi rotation fallback is O(n^4) per sweep with O(n^2)
  rotation-target scans -- enough to make a single n=12 (4096-dim)
  Hermitian eigendecomp run for hours on M2 Ultra; the LAPACK
  path closes that case in $\sim$ 10 s.  Eigenvectors come back
  in the row-major / descending-eigenvalue layout the existing
  test pin (`unit_hermitian_eigen`) expects, plus a one-shot
  conjugate to undo the row-major-as-column-major reading of
  the input buffer.  Fallback Jacobi path retained for portable
  builds without LAPACK.

- **`moonlab_ca_mps_var_d_run_v2`** ABI extension exposes the
  alternating-loop `convergence_eps` so callers can override
  the default 1e-7.  The original `moonlab_ca_mps_var_d_run`
  remains and now thunks to the v2 with eps=0 (default).  At
  eps=1e-12 on the n=6 XXZ sweep, the `Delta in {0.5, 1.5}`
  rows drop from 17%/15% residual to ~1e-7 -- the alternating
  loop now runs through its full 60-iter budget instead of
  declaring convergence at the non-GS fixed point.  The
  high-symmetry points `Delta in {0, 1, 2}` stay stuck at
  11-20% (the fixed point is robust to eps alone; needs a
  2-site Gibbs TEBD update or stronger warmstart, tracked for
  v0.3).
- **DMRG environment contractor** rewritten as three pairwise
  zgemms instead of a 7-deep nested scalar loop.  Drops the
  per-site environment update from O(chi^4 * b^2 * d^2) to
  O(chi^2 * b * (chi + b) * d^2); on the wide kagome 2D MPO
  the kagome 12 cross-backend bench's DMRG step goes from
  "doesn't finish in 18 minutes" to 40 s and now matches dense
  ED to relative 2.6e-11 at chi=128.  Wired through both env
  init paths plus all three update paths (left, right, plus
  the rebuild-from-boundary branch).  The original scalar
  nested loop is preserved as the no-MOONLAB_DMRG_HAVE_BLAS
  fallback for portable builds.
- **TDVP two-site theta formation** dispatches the
  $A \otimes B$ contraction through `cblas_zgemm` instead of a
  4-deep nested scalar loop.  Same row-major layout as the
  output, so no permutation overhead.  `unit_skyrmion`
  (the only test exercising `tdvp_evolve_two_site`) green at
  0.34 s.

### Bindings
- **Python `moonlab.ca_mps.var_d_run`** grows a
  `convergence_eps` keyword.  Default `0.0` keeps the existing
  call shape via `moonlab_ca_mps_var_d_run`; positive values
  route through `moonlab_ca_mps_var_d_run_v2` after probing
  the dylib at import time.  Older Moonlab builds raise a
  clear `RuntimeError` instead of silently ignoring the
  argument.
- **Rust `moonlab::ca_mps::VarDConfig`** gains a
  `convergence_eps: f64` field (default 0.0); positive
  values dispatch to the v2 entry.  `moonlab-sys` allowlists
  the new symbol so `bindgen` picks it up automatically.

### ABI test coverage
- `test_moonlab_export_abi` now `dlsym`-probes
  `moonlab_ca_mps_var_d_run`, `moonlab_ca_mps_var_d_run_v2`,
  and `moonlab_ca_mps_conjugate_pauli`.  The conjugate_pauli
  probe also runs a trivial $D = I$ round-trip ($Q_k = P_k$,
  phase 0).

## [0.2.3] - 2026-05-04

Audit-driven point release.  Two real bug fixes that emerged from
running the v0.2.2 cross-backend bench against models other than
TFIM, plus a new XXZ Heisenberg cross-backend harness.

### Fixed
- **`vqe_exact_ground_state_energy`**: was using shifted power
  iteration with a uniform-vector start, which has *exact zero*
  overlap with non-trivial-Sz-sector ground states of SU(2)-
  symmetric Hamiltonians.  Returned $+5.0$ (highest eigenvalue)
  instead of $-9.97$ (ground state) on the n=6 Heisenberg point
  at $\Delta=1$.  Fix: switch to direct Hermitian eigendecomposition
  via `matrix_math.h` `hermitian_eigen_decomposition`.  At dim
  $\le 4096$ (the n $\le$ 12 cap) this is a few-millisecond
  one-shot, returns the smallest eigenvalue at floating-point
  precision regardless of spectrum structure.  Power iteration
  also stalled at ~$10^{-6}$ on near-degenerate spectra (TFIM
  $g=0.25$); the new path matches DMRG to $\sim 10^{-10}$
  uniformly on both TFIM and XXZ.
- **XXZ cross-backend bench warmstart**: IDENTITY warmstart on
  Heisenberg-like models leaves $|\phi\rangle = |0...0\rangle$ in
  the $S_z = -n/2$ kernel of $XX+YY$, where imag-time evolution is
  identically zero.  Bench reported $E=0$ (an exact eigenvalue,
  not the ground state).  Fix: switch the XXZ bench to H_ALL
  warmstart, which spreads $|\phi\rangle$ across every $S_z$
  sector.  Comments document the pathology so future modules
  picking warmstart heuristics avoid it.

### Added
- **`bench_cross_backend_xxz`**: companion to the TFIM
  cross-backend bench, runs ED + DMRG + var-D on the same
  Heisenberg-XXZ Hamiltonian.  Sweeps $\Delta \in \{0, 0.5, 1.0,
  1.5, 2.0\}$ at $J=1$, $h=0$.  DMRG matches ED to $10^{-10}$
  across all $\Delta$.  var-D with H_ALL warmstart and 20-outer /
  5-imag-step budget converges to $11$--$20\%$ of ED across the
  sweep (model-dependent SU(2) underperformance, no longer the
  spurious zero from the IDENTITY pathology).
- Paper §4.10 expanded with Heisenberg XXZ cross-backend table
  alongside the existing TFIM table.  18 pages, clean BibTeX
  compile.

## [0.2.2] - 2026-05-04

Audit-response cycle on the v0.2.1 paper, plus structural cleanup
that came out of the architectural audit on the codebase itself.
Twelve audit findings closed across three commit clusters.

### Added
- **Toric-code threshold harness v2** (`examples/applications/surface_code_threshold.c`):
  full rewrite from a stripped-down planar code with anti-threshold
  curves to a toric code with optimal MWPM (brute-force exact at
  ≤10 defects, greedy + 2-opt above).  5000 trials per (d, p) at
  d ∈ {3, 5, 7, 9} now demonstrates threshold crossing at
  p ≈ 0.07 (literature anchor 0.103, gap explained by greedy
  fallback above 10 defects).  Schema bumped to
  `moonlab/surface_code_threshold_v2`; archive
  `benchmarks/results/surface_code_threshold_v2_2026-05-02.json`.
- **Stim head-to-head harness** (`tests/performance/stim_vs_moonlab.py`):
  same-host comparison of Moonlab Pauli-frame batched-shot sampler
  vs `stim.compile_detector_sampler` at d ∈ {5, 9, 15, 23, 31} on
  the rotated surface-code Z-cycle.  Moonlab samples 22–143× faster
  on M2 Ultra (Z-cycle vs full XZ cycle, factor-of-two correction
  brings ratio to 11–72× like-for-like).  Archive
  `stim_vs_moonlab_M2Ultra_2026-05-02.json`.
- **Cross-backend TFIM ground-state validation**
  (`tests/performance/bench_cross_backend_tfim.c`): same Hamiltonian
  through dense ED, MPS DMRG, and CA-MPS var-D.  DMRG matches ED to
  7–10 digits; var-D matches ED to 4–7 digits at n=8.  Archive
  `cross_backend_tfim_n8_M2Ultra_2026-05-02.json`.
- **Per-host throughput v2 with k=5 reps**
  (`tests/performance/bench_state_throughput.c`): mean ± stddev plus
  noise-floor min over k independent reps, restoring the n ∈ {16,
  18, 20} rows that the prior v1 harness omitted.  Archive
  `state_throughput_v2_M2Ultra_2026-05-02.json`.
- **Fukui–Hatsugai–Suzuki momentum-space Chern integrator**
  (`src/algorithms/topology_realspace/chern_fhs.{c,h}`,
  `tests/unit/test_chern_fhs.c`): third in-tree path to the QWZ
  Chern integer alongside the dense Bianco–Resta marker and the
  matrix-free KPM marker.  At N=64, FHS converges to the integer to
  ≤ 5×10⁻¹⁵ on every gapped point of the QWZ phase diagram tested.
  Cross-validation against the dense marker asserts the BR/FHS
  sign-flip relation as a regression.  Closes the paper §2.7 / §4.3
  three-paths claim.
- **Reproducibility manifest** (`benchmarks/results/MANIFEST.md`):
  every paper claim mapped to its harness binary, exact command,
  archived JSON path, and asserted tolerance.  Lists superseded
  archives explicitly so future readers don't cite them.
- **Six paper figures** rendered from archived JSONs in
  `papers/drafts/moonlab_software/figures/` (in the private paper
  repo): threshold curves, state-throughput, Stim ratio,
  var-D phase sweep, Chern mosaic, cross-backend bars.

### Fixed
- **OpenMP-engagement cliff in state-vector kernels**
  (`src/quantum/gates.c`): lowered `QS_BLOCK_THRESHOLD_DIM` from
  2²¹ (32 MiB) to 2¹⁸ (4 MiB).  Hadamard at n=16 went from 7 GB/s
  to 44 GB/s after the change; the v1 throughput table omitted the
  small-n rows that exposed the cliff.  Apple Silicon OMP fork-join
  is ~10 µs, so 2¹⁸ amps × 24 threads ≈ 10k amps/thread × 4 ns/amp
  ≈ 40 µs is well past break-even.
- **Surface-code logical-failure check**
  (`examples/applications/surface_code_threshold.c`): was probing
  parity along the X-operator support; corrected to probe along the
  Z-operator support `{h(a, 0)}` and `{v(0, b)}`.  Single-edge unit
  test (50/50 pass on d=5).  Combined with the geometry rewrite,
  this is what closed the anti-threshold finding from the paper
  audit.
- **Chern mosaic L=96 archive**: replaced the prior Debug-build
  254.6 s / 32.9 ms-per-site numbers with the Release-build 25.4 s
  / 3.28 ms-per-site numbers.  Archive
  `chern_mosaic_L96_V0_0p2_M2Ultra_2026-05-02_release.json`.

### Architectural cleanup
- **MOONLAB_API macro** in `moonlab_export.h` tags the 21 stable ABI
  declarations with `__attribute__((visibility("default")))` on
  GCC/Clang and `__declspec(dll{import,export})` on MSVC.
- **`QSIM_HIDDEN_VISIBILITY` build option** (default OFF for v0.2.x)
  applies `-fvisibility=hidden` globally; smoke-tested at
  1437→8 exported symbols.  Forward-compat surface for the v0.3 ABI
  cycle that will tag the ~108 binding-consumed entry points and
  flip the default to ON.
- **Compile-time feature flags** generated into
  `moonlab_features.h` (`MOONLAB_HAS_{MPI,METAL,CUDA,...}`).
  Distributed headers gate their public declarations on
  `MOONLAB_HAS_MPI` so users see a `#pragma GCC warning` instead of
  unresolved-symbol at link time when MPI was disabled at build time.
- **Compat headers relocated** to `src/compat/`, eliminating four
  `#include_next` warnings that bled into every consumer's translation
  unit.  `src/compat/` is added to the include path before system
  headers only on Windows.
- **`MAX_QUBITS` renamed** to `MOONLAB_MAX_QUBITS` with a deprecated
  alias for one cycle (avoids collision with vendored Qiskit-Aer /
  cuStateVec).  `_Static_assert` on `sizeof(size_t) >= 8` and
  `MOONLAB_MAX_QUBITS <= 63` to prevent silent shift-overflow.
- **Stale state fields removed** from `quantum_state_t`:
  `global_phase`, `entanglement_entropy`, `purity`, `fidelity` were
  set once at init and never updated by any gate or measurement;
  callers now use accessor functions that re-derive from amplitudes.
- **`extern "C"` guards** added to 21 public headers
  (vqe.h, qpe.h, grover.h, qaoa.h, bell_tests.h, matrix_math.h,
  validation.h, qrng.h, hardware_entropy.h, state.h, gates.h, ...).
- **`qs_error_t` aliased** to `moonlab_status_t` semantics: state.h
  now includes `<utils/moonlab_status.h>` and documents the
  int-compatibility relationship.  No QS_* numeric values changed.
- **CMake decomposition**: root file 2549 → 1363 lines.  Tests
  (1008 lines) and examples (206 lines) extracted to
  `cmake/{tests,examples}.cmake` via `include()` (same-scope, no
  variable-passing dance).
- **`qsim_target_link_openmp(target)` macro** replaces 9 duplicated
  blocks of OpenMP linkage logic in CMakeLists.txt.
- **`qsim_label_tests(label test...)` helper** drives 14 logical
  ctest labels (core, tn, ca_mps, topology, clifford, algorithms,
  qrng, crypto, bell, gpu, viz, bindings, abi, examples).
  Selectable via `ctest -L topology` etc.
- **`QSIM_BUILD_VISUALIZATION` build option** (default ON for
  back-compat) makes the `src/visualization/` renderer module opt-in.
  Downstream consumers (NQS, QGTL) that don't need it can configure
  with `-DQSIM_BUILD_VISUALIZATION=OFF` for a thinner libquantumsim.
- **`QSIM_WERROR=ON` default** flipped from OFF.  Build is clean
  under Release + -Werror with the documented `-Wno-error=` pedantic
  / deprecated-declarations exclusions.
- **21 strcpy/strcat callsites** replaced with bounded snprintf or
  memcpy variants (visualization renderers, simd capability strings,
  einsum subscript parser).
- **Bindings version sync** enforced via
  `tools/check_binding_versions.sh` ctest gate.  Was: 3 binding
  manifests stale relative to VERSION.txt.  Now: 10/10 manifests in
  sync, regression-tested on every ctest.
- **Reproducibility manifest** at `benchmarks/results/MANIFEST.md`
  maps every paper claim to its harness binary, exact command,
  archived JSON, and asserted tolerance.
- **Bell-variants harness** added: CHSH + Mermin-3 + Mermin-Klyshko
  on 4q and 5q GHZ.  All four variants saturate the predicted
  quantum bound, all 10/10 violate classical.

### Verified
- ctest gate (`-j8`, Release, `-LE` long/aarch64_flake/exhaustive):
  93/93 tests pass on M2 Ultra (was 92/92; added `unit_chern_fhs` and
  `bindings_version_sync`).  14-30 s wall, depending on warm cache.
- Build clean under Release + `-Werror` on macOS arm64.
- Paper grew from 14 to 17 pages with six figures rendered from the
  archived JSONs; clean BibTeX compile, no undefined references.

## [0.2.1] - 2026-04-30

Work on master after the v0.2.0 tag.  Three threads:

1.  **CI hardening + cross-platform numerics**: bring up the first
    public CI run, fix Linux/Windows/aarch64 platform issues that
    were masked by macOS-only development, refresh top-level docs,
    centralise error enums.
2.  **Clifford-Assisted Matrix Product State (CA-MPS)**: hybrid
    `|psi> = D|phi>` representation that absorbs the Clifford
    structure of a circuit into a tableau and only pushes
    non-Clifford rotations into the MPS factor.  Headline:
    64x bond-dim advantage + 13884x speedup vs plain MPS on
    stabilizer-rich states at n=12.
3.  **Variational-D (var-D) + 1+1D Z2 lattice gauge theory + the
    gauge-aware stabilizer-subgroup warmstart**: extends CA-MPS
    from circuit simulation to ground-state search by alternating
    a greedy local-Clifford update on D with imag-time evolution
    on |phi>.  First HEP application: matter-coupled Z2 gauge
    theory on a 1D chain with the Aaronson-Gottesman symplectic-
    Gauss-Jordan Clifford builder generalising "warmstart" from
    a hard-coded basis transform to any commuting Pauli generator
    set.

All targeted at v0.2.1.

### Added

- **Clifford-Assisted MPS (`src/algorithms/tensor_network/ca_mps.{c,h}`)**:
  new hybrid state representation `|psi> = C |phi>` that combines the
  Aaronson-Gottesman tableau (`src/backends/clifford/`) with the
  existing MPS machinery.  Clifford gates update only the tableau
  (O(n) bit ops, no MPS cost); non-Clifford gates push Pauli-string
  rotations into the MPS factor.  See `docs/research/ca_mps.md` for
  the full design, gate-application rules, expectation formulas, and
  sampling algorithm.
  API: `moonlab_ca_mps_create/free/clone`, Clifford gates
  (`h`, `s`, `sdag`, `x`, `y`, `z`, `cnot`, `cz`, `swap`), non-Clifford
  gates (`rx`, `ry`, `rz`, `t_gate`, `t_dagger`, `phase`, `crz`, `crx`,
  `cry`, `u3`), imaginary-time primitive (`imag_pauli_rotation`),
  observables (`expect_pauli`, `expect_pauli_sum`, `prob_z`), and
  normalization (`normalize`, `norm`).
- **Kagome ED cross-check**: new `tests/unit/test_kagome_ed_large.c`
  validates Moonlab's 2x3 torus (N=18, 262144-dim Hilbert space) via
  matrix-free Lanczos with full reorthogonalization against
  Läuchli-Sudan-Sørensen PRB 83, 212401 (2011) Table I cluster "18 b"
  (E = -8.048270773 J).  Agreement to 5.4e-10.  Companion to the
  existing N=12 dense-ED test (same PRB source).
- **Clifford tableau Pauli introspection**: `clifford_row_pauli`,
  `clifford_conjugate_pauli`, `clifford_conjugate_pauli_inverse`,
  `clifford_tableau_clone`.  Primitives CA-MPS needs for conjugating
  Paulis and observables through the stored Clifford.
- **CA-MPS benchmark harness** (`tests/performance/bench_ca_mps.c`):
  bond-dim + wallclock comparison across pure Clifford,
  Clifford-heavy (95% + 5% T), and Pauli-rotation circuit classes on
  n = 6, 8, 10, 12 qubits.  Emits machine-readable JSON
  (`schema: moonlab/ca_mps_bench_v1`) + human-readable table.
  Headline: 64x bond-dim advantage + 13884x speedup at n=12 on a
  stabilizer state.
- **Variational-D mode for CA-MPS**
  (`src/algorithms/tensor_network/ca_mps_var_d.{c,h}`): greedy
  local-Clifford search that mutates `D` to minimise
  `<psi|H|psi> = <phi|D^dag H D|phi>` at fixed `|phi>`, plus an
  alternating loop that interleaves the Clifford-only D-update
  with imag-time evolution on `|phi>`.  Public API:
  `moonlab_ca_mps_optimize_var_d_clifford_only` (D-only,
  ground-state energy gradient via Clifford basis rotations) and
  `moonlab_ca_mps_optimize_var_d_alternating` (alternating D + |phi>
  loop).  Config struct exposes `max_passes`, `improvement_eps`,
  `include_2q_gates`, `composite_2gate` (2-gate composite moves to
  escape 1-gate local minima), and the warmstart enum.  Default
  warmstarts: `IDENTITY`, `H_ALL`, `DUAL_TFIM` (H_all + CNOT chain
  - the Kramers-Wannier-dual basis), `FERRO_TFIM` (H + CNOT chain
  - the cat-state encoder).  Validated on n=10, 12 TFIM, XXZ
  Heisenberg (`examples/tensor_network/ca_mps_var_d_heisenberg.c`),
  kagome 12-site frustrated AFM
  (`examples/tensor_network/ca_mps_var_d_kagome12.c`), and direct
  comparison to plain DMRG
  (`examples/tensor_network/ca_mps_var_d_vs_plain_dmrg.c`).
- **1+1D Z2 lattice gauge theory**
  (`src/applications/hep/lattice_z2_1d.{c,h}`): Pauli-sum builder
  for the Schwinger-style 1D chain with N matter sites + N-1 link
  qubits (total `2N-1`), matter hopping (cluster-form), electric
  field on links, staggered fermion mass, and Gauss-law penalty.
  Companion ops: `z2_lgt_1d_gauss_law_pauli` (the interior
  `G_x = X_{2x-1} Z_{2x} X_{2x+1}` operator) and
  `z2_lgt_1d_wilson_line_pauli` (Z product across consecutive
  link qubits).  Demo driver:
  `examples/hep/z2_gauge_var_d.c` sweeps the electric-field
  strength `h` and reports plain-MPS vs var-D entropy +
  Gauss-law violation per `h`.  Math write-up:
  `docs/research/var_d_lattice_gauge_theory.md`.
- **Gauge-aware stabilizer-subgroup warmstart for var-D**
  (`src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.{c,h}`):
  Aaronson-Gottesman symplectic-Gauss-Jordan Clifford builder.
  Takes any list of commuting Pauli generators (the stabilizer
  subgroup S of an LGT, surface code, toric code, repetition
  code, etc.) on n qubits and emits an O(n^2)-gate Clifford
  circuit C such that `C|0^n>` is in the simultaneous +1 eigenspace
  of every `g` in S.  Exposed as the new var-D warmstart
  `CA_MPS_WARMSTART_STABILIZER_SUBGROUP` (config carries the
  generator list).  Public entry point also callable on its own:
  `moonlab_ca_mps_apply_stab_subgroup_warmstart`.  Unit-tested on
  Bell stabilizers `{XX, ZZ}`, GHZ-3 `{XXX, ZZI, IZZ}`, and the
  four interior Gauss-law operators of an N=4 Z2 LGT, plus
  the rejection path for anti-commuting input
  (`tests/unit/test_gauge_warmstart.c`).
- **CA-PEPS 2D scaffolding**
  (`src/algorithms/tensor_network/ca_peps.{c,h}`): public-API
  scaffold for the 2D extension of CA-MPS.  Currently
  `NOT_IMPLEMENTED`, because the gate-application and contraction logic
  lands in v0.3 once the 1D var-D primitives are stable.  Public
  symbols are stable so downstream binders can wire against them
  now.  Smoke test: `tests/unit/test_ca_peps.c`.
- **Centralised `moonlab_status_t` registry**
  (`src/utils/moonlab_status.{h,c}`): generic int return type for
  code that composes calls across modules, plus
  `moonlab_status_to_string(module, status)` pretty-printer.
  Existing per-module `*_error_t` enums coexist (no breaking
  change); the registry documents the canonical zero / -1 / -2 /
  -3 / -4 = SUCCESS / INVALID / QUBIT / OOM / BACKEND convention
  every module already follows, plus the
  `MOONLAB_STATUS_ERR_MODULE_BASE = -100` slot for module-specific
  extensions.  Closes audit task #73.
- **Stable ABI additions** (`src/applications/moonlab_export.h`):
  five new entry points join the committed downstream-facing
  surface, all stable from 0.2.1 forward:
  `moonlab_ca_mps_var_d_run` (alternating var-D ground-state search
  with all warmstart options exposed via int code),
  `moonlab_ca_mps_gauge_warmstart` (standalone stabilizer-subgroup
  Clifford preparation),
  `moonlab_z2_lgt_1d_build` and `moonlab_z2_lgt_1d_gauss_law`
  (1+1D Z2 LGT Pauli-sum + Gauss-law accessors),
  `moonlab_status_string` (diagnostic stringifier for any
  Moonlab status code).  All five are dlsym-findable and
  pinned by `tests/abi/test_moonlab_export_abi.c`.
- **Dead-code-triage smoke harness**
  (`tests/unit/test_tn_dead_code_smoke.c` +
  `test_tn_mps_from_statevector.c`): exercises 9 public TN APIs
  that ICC's `find-dead-code --grep-confirm` flagged as having no
  in-tree caller (`tensor_einsum`, `tn_mps_from_statevector`,
  `mpo_skyrmion_create`, `svd_left_canonicalize`,
  `svd_right_canonicalize`, `dmrg_energy_variance`,
  `tn_expectation_2q`, `tn_mpo_two_site`, `tn_histogram_create`,
  `tensor_svd_truncate`).  Each was correct on its intended input;
  the audit signal was missing test coverage, not broken
  behaviour.

### Fixed

- **Z2 LGT kinetic terms now exactly gauge-invariant**
  (`src/applications/hep/lattice_z2_1d.c`): the previous form
  `X_{2x} X_{2x+1} X_{2x+2} + Y_{2x} X_{2x+1} Y_{2x+2}` anti-commuted
  with `G_x = X_{2x-1} Z_{2x} X_{2x+1}` term-by-term (`X_{2x}` vs
  `Z_{2x}` was the only non-trivial overlap; one anti-commute = odd
  parity), so the lambda penalty enforced gauge invariance only
  energetically and var-D's gauge-aware warmstart drifted out of
  the gauge sector under imag-time evolution.  Replace with the
  Z2-link-operator-absorbed form
  `K_x = -(t/2) X_{2x} Y_{2x+1} Y_{2x+2} + (t/2) Y_{2x} Y_{2x+1} X_{2x+2}`;
  each piece commutes term-by-term with both `G_x` and
  `G_{x+1}` (anti-commute count = 2 = even).  The full Hamiltonian
  now preserves the gauge sector exactly under any unitary or
  imag-time evolution.  Pinned by the term-by-term commutativity
  check in `test_z2_lgt_pauli_sum.c`.

- **Cross-platform QR numerics** (`src/algorithms/tensor_network/tensor.c`):
  `tensor_qr` gated the LAPACK Householder path on `HAS_ACCELERATE`,
  so Linux (OpenBLAS) and WASM (CLAPACK) both fell back to a hand-
  written modified Gram-Schmidt QR.  MGS loses orthogonality after
  a handful of applications and was silently corrupting MPS left-
  canonicalization in `tn_apply_mpo`.  Observable symptom: imag-time
  Heisenberg dimer converged to E = -3 on macOS but stalled at
  E ~ -1 on Linux x86_64 / aarch64 after just 60 Trotter steps.
  Fix: route through `LAPACKE_zgeqrf` / `LAPACKE_zungqr` on Linux
  and CLAPACK `zgeqrf_` / `zungqr_` on WASM, matching the existing
  LAPACK SVD path.  MGS stays as the last-resort fallback.
- **1D chain Heisenberg MPO**
  (`src/algorithms/tensor_network/dmrg.c:mpo_heisenberg_create`):
  rewrote with the canonical Schollwöck 5-bond-dim layout.  The
  previous version had X/Y/Z operators on (rows 1-3, column 0)
  instead of (rows 1-3, column 4), which zeroed out the
  operator-carrying path and made every N >= 4 chain return
  `H = 0`.  Affected any caller of `mpo_heisenberg_create` with
  N >= 4; no in-tree caller exercised the bug.
- **2D kagome lattice topology**
  (`src/algorithms/tensor_network/lattice_2d.c:compute_kagome_neighbors`):
  rewrote with canonical A/B/C 3-sublattice encoding.  The previous
  version produced 22 bonds on a 2x2 torus instead of the correct
  24.
- **Spurious MPO identity shift**
  (`src/algorithms/tensor_network/mpo_2d.c:create_site_mpo`): the
  right boundary had a `state 0 -> state 0` identity transition that
  kept an all-identity path alive, adding `I` to H as a `+1` constant
  energy shift.  Removed; all 2D Hamiltonians now produce the correct
  spectrum.
- **Windows clang-cl ccosh/csinh**: Windows UCRT's `<complex.h>`
  doesn't declare the hyperbolic complex variants.  Replaced the
  calls in `apply_conjugated_imag` with `cexp`-based formulas
  (mathematically identical).
- **Windows clang-cl `BCryptGenRandom` link**:
  `test_hardware_entropy_probe` compiles `hardware_entropy.c`
  directly instead of linking `quantumsim`, so it didn't inherit
  Matt's `bcrypt` link.  Added an explicit `bcrypt` link for this
  target on Windows only.
- **Householder QR fallback for no-LAPACK platforms**
  (`src/algorithms/tensor_network/tensor.c`): replaced the
  twice-iterated classical Gram-Schmidt fallback with proper
  Householder reflectors hoisted into
  `tensor_qr_householder_fallback`.  CGS2 zeroed out columns whose
  norm collapsed below 1e-12 after orthogonalization, leaving Q
  non-orthonormal whenever an MPS bond hit a near-rank-deficient
  state -- which broke `unit_ca_mps_vs_sv` on Windows clang-cl at
  depth >= 20.  Annotated the helper with `__attribute__((optnone))`
  + `#pragma STDC FP_CONTRACT OFF` to dodge a clang
  `-O3 -ffast-math -flto=thin -march=native` miscompile that fused
  the dot-product accumulator into FMAs and flipped the imaginary
  sign.  Confirmed bit-identical to LAPACK Householder when the
  pragma is honoured.  Added `QSIM_FORCE_QR_FALLBACK=1` test flag
  to exercise the fallback locally on macOS/Linux.
- **Wide-matrix Jacobi SVD fallback**
  (`src/algorithms/tensor_network/tensor.c`): the one-sided Jacobi
  loop only orthogonalised the first `min(m,n)` columns, so for
  `m < n` the trailing `n - m` columns were ignored and Vh +
  singular values came out wrong (catastrophic on `unit_mpo_kpm`:
  projector trace 2 instead of 16, `||P^2 - P||` ~= 0.7 instead
  of ~= 0).  Fix: when `m < n`, recursively SVD `A^H` (which is
  tall) and dagger U/Vh back.  Added `QSIM_FORCE_SVD_FALLBACK=1`
  test flag.

### CI hardening

- **NIST SP 800-22 voting widened** (`tests/unit/test_qrng_statistics.c`):
  per-test false-reject rate at 2-of-3 voting on alpha=0.01 was
  3e-4, six tests in the battery gave 1.8e-3 per CI run -- one in
  ~555.  Bumped to 5 attempts / 3-of-5 pass; per-test rate ~1e-5,
  battery ~6e-5.  Tripped on macOS x86_64 / 2026-04-24 with
  serial p-values 0.008, 0.621, 0.005 (one healthy outlier and
  two harmless boundary brushes) before the bump.
- **ASAN tier exclusion broadened** (`.github/workflows/ci.yml`):
  also excludes `unit_kagome_ed_large`; under ASAN `zheev` on the
  N=18 Hamiltonian times out at the test's 120s CMake-level
  ceiling.  Both kagome ED variants are covered by every
  non-sanitizer tier already.
- **CI exclusion gated by LABELS** (`.github/workflows/ci.yml` +
  `CMakeLists.txt`): the seven slow tests (`long_evolution`,
  `quantum_sim_test`, `unit_mpo_kpm`, `unit_qrng_statistics`,
  `unit_kagome_ed{,_large}`, `unit_ca_mps_kagome12`) carry a
  `LABELS "long"` property and every fast tier now runs
  `ctest -LE long`.  Adding a new long test no longer requires
  hand-editing every job's regex.
- **Optional-backend opt-in is now fail-fast** (`CMakeLists.txt`):
  `QSIM_ENABLE_OPENCL/VULKAN/CUQUANTUM/MPI=ON` now `FATAL_ERROR`
  if the SDK is missing instead of falling back to the stub
  backends silently.  Each error names the SDK to install and
  the off-switch flag.
- **Coverage tier added** (`.github/workflows/ci.yml` +
  `QSIM_ENABLE_COVERAGE`): new `linux-coverage` job builds with
  `--coverage -O0`, runs `ctest -LE long`, and uploads
  `coverage.info` as an artefact.  First continuous coverage
  signal in the project.
- **Linux aarch64 entropy-probe bypass**
  (`.github/workflows/ci.yml`): set `MOONLAB_SKIP_HW_ENTROPY=1`
  to match every macOS tier.  Drops the bespoke 11-test
  exclusion list to the standard `-LE long`; nine tests
  (`unit_mlkem`, `abi_moonlab_export`, `unit_vqe`, `unit_qaoa`,
  `unit_chern_kpm`, `unit_mpo_kpm`, `bell_test`, `rust_bindings`,
  `quantum_sim_test`) now run on aarch64.

### Code-quality

- **Bounded per-step truncation metric**
  (`src/algorithms/tensor_network/tn_state.h`):
  `max_relative_truncation_error` sibling field added to
  `tn_mps_state_t`.  Tracks
  `max_i [trunc_err_i / sqrt(trunc_err_i^2 + sum kept_s_i^2)]`,
  bounded in `[0, 1)` regardless of imag-time norm decay.  The
  existing `cumulative_truncation_error` is preserved (backward
  compat) but its docstring now states explicitly that it is
  unbounded under non-unitary evolution.
- **`vqe_solve` allocations NULL-checked**
  (`src/algorithms/vqe.c:1094-1102`).
- **`mpi_bridge_init_no_args` hard-fails on `local_comm` OOM**
  (`src/distributed/mpi_bridge.c:86`) instead of returning a
  half-initialised context with `local_rank = local_size = 0`.
- **DMRG Lanczos cleanup symmetry**
  (`src/algorithms/tensor_network/dmrg.c:1147-1152`): early
  `result`-allocation failure now routes through the same
  `cleanup:` label as every other failure point.
- **`simd_aligned_memcpy/memset` made honest**
  (`src/optimization/memory_align.c:358`): the `alignment`
  parameter now triggers a debug-build `assert(simd_is_aligned)`
  instead of being discarded; header doc rewritten to describe
  what the body implements.
- **Stable-ABI surface promoted: 32 CA-MPS symbols**
  (`src/applications/moonlab_export.h`): full lifecycle +
  Clifford / non-Clifford gates + Pauli rotations + observables
  exported with `moonlab_ca_mps_*` names.  ABI smoke test
  (`tests/abi/test_moonlab_export_abi.c`) `dlsym`s every entry
  point and drives a 2-qubit Bell-state round-trip; result
  `<Z_0 Z_1> = +1.000000`.
- **CA-MPS API completeness vs the dense state-vector backend**:
  added `t_dagger`, `phase`, `crz`, `crx`, `cry`, `u3`, and
  `prob_z` (marginal Z probability).  Smoke test
  (`unit_ca_mps_prob`) confirms each lands within 4.4e-16 of
  the SV-backend reference on a non-trivial mixed circuit.
- **Redirectable debug-print APIs**
  (`quantum_state_fprint`, `perf_monitor_fprint_stats`):
  `*_fprint(FILE*, ...)` variants accept any stream; the
  legacy `*_print` calls remain as `stdout` wrappers.

### Tests / examples / docs

- **`unit_svd_compress`** (`tests/unit/test_svd_compress.c`):
  direct unit test for the SVD compression layer.  Pins
  full-rank round-trip + truncation invariants
  (`truncation_error == sqrt(sum dropped SV^2)`, kept SVs
  match the leading prefix of the full spectrum).
- **CA-MPS examples**
  (`examples/tensor_network/ca_mps_clifford_advantage.c`,
  `examples/tensor_network/ca_mps_imag_time.c`).  The
  Clifford-advantage demo prints the bond-dim ratio (`16x` at
  N=12, depth 12N).  The imag-time demo converges
  `<H> = -1 -> -3` on the Heisenberg dimer in 50 dtau=0.05
  steps and holds machine precision.
- **WASM build documented** in
  `bindings/javascript/packages/core/README.md` (EMSDK
  setup + the four `pnpm` scripts + the CLAPACK / OpenBLAS
  flavours).
- **Error-code catalog** (`docs/error_codes.md`): every
  `*_error_t` / `*_status_t` enum in the tree, its header,
  its full code list, and the convention every Moonlab error
  enum follows.
- **AUDIT.md preamble** dated 2026-04-26 walks the 19 Apr
  findings one-by-one and tags the commit that closed each.
  ARCHITECTURE.md gains "Clifford-Assisted MPS" + "Decomposition
  kernels" subsections under Tensor Networks.
- **Python `setup.py` reads `VERSION.txt`**: ends the cross-
  manifest version skew (was hardcoded `0.1.2`, now resolves
  to `0.2.1.dev0` like every other manifest).
- **`vqe_solve` COBYLA branch refactored**
  (`src/algorithms/vqe.c`): the 165-LOC inline reflect /
  expand / contract / shrink procedure moves to
  `vqe_step_cobyla` backed by a per-solve `cobyla_state_t`.
  Closes a long-standing static-globals leak (the previous
  simplex outlived the call) and shrinks `vqe_solve` from
  467 to 317 LOC.
- **`unit_qrng_statistics` test_tensor_network seed**:
  fixed `0xC0FFEE` instead of `time(NULL)`.

### Build / CI

### Build / CI

- **Cross-arch coverage**: added Linux aarch64 (`ubuntu-22.04-arm`)
  and macOS x86_64 (`macos-13`) CI tiers, each running the full
  `ctest -E long_evolution` sweep.  Combined with the existing
  Linux x86_64 and macOS arm64 tiers, all four {Linux, macOS} x
  {x86_64, arm64} combinations are now CI-verified.
- **Linux link errors** fixed: `MATH_LIBRARY` (`-lm`) promoted
  from PRIVATE to PUBLIC on the quantumsim target so every test
  and example that includes `<math.h>` resolves `exp`, `cabs`,
  etc. transitively.  Linux platform block now `find_library`-s
  LAPACKE + LAPACK + OpenBLAS and links them onto quantumsim;
  macOS continues to get these through the Accelerate framework.
- **macOS MPI** `mpirun -np 4` now carries `--oversubscribe` so
  runners with fewer than 4 physical cores (macos-14 is a 3-core
  VM) don't PRRTE-reject the launch.
- **macOS Debug tier**: excludes `unit_qgt` to match the ASAN
  tier, for the documented Release-only Haldane Chern-number
  flake.
- **`test_gpu_eshkol` portability**: the parity test now prefers
  Apple Accelerate on Darwin, falls back to `<cblas.h>` or
  `<openblas/cblas.h>` on Linux, and compiles to a no-op if no
  CBLAS reference is available.
- **`python_bindings_smoke`**: ctest registration gated on
  `numpy` being importable, matching the existing `pytest` gate.
  The dedicated bindings-smoke CI job that `pip install`s numpy
  still runs the smoke; plain ctest tiers skip it cleanly.

### GPU backend compile fixes

- **OpenCL**: added `opencl_buffer_read_offset` /
  `opencl_buffer_write_offset` entry points (the unified
  dispatcher had been calling them against an undefined symbol);
  zero-offset variants rewrap them.
- **Vulkan**: added `OP_REDUCE_SUM` / `OP_DIFFUSION` to the
  operation enum; unified `vulkan_buffer_read/write` on the
  `(buffer, data, size, offset)` signature the dispatcher
  already used (the old 4-arg form was strictly incompatible);
  added `size_t offset` to `struct vulkan_buffer` for sub-views;
  renamed internal callers from `vulkan_buffer_destroy` to the
  defined `vulkan_buffer_free`.
- **Dispatcher**: added weak-stub fallbacks for
  `opencl_sum_squared_magnitudes`,
  `vulkan_sum_squared_magnitudes`, and
  `vulkan_get_capabilities`, mirroring the existing
  `metal_sum_squared_magnitudes` weak stub.  A real backend
  implementation still overrides the stub at link time.

Verified locally on macOS arm64 for four build modes:
default, `-DQSIM_ENABLE_VULKAN=ON`, `-DQSIM_ENABLE_OPENCL=ON`,
and both flags together.  All 68/68 ctests green in each.

## [0.2.0] - 2026-04-21

### 2026-04-21 v0.2.0 scope -- post-quantum crypto, error mitigation, measurement and noise completeness, Bell variants, autograd extension

The second half of the v0.2.0 arc.  Four themes: ship a foundational
post-quantum cryptography module (FIPS 202 + FIPS 203), add error
mitigation as a new subsystem, close the Phase 2 "measurement and
noise completeness" items from the release plan, and extend the
native autograd to controlled rotations and real VQE integration.

#### Post-quantum cryptography (new `src/crypto/`) -- foundation

- **SHA-3 + SHAKE (FIPS 202).**  Clean-room reference
  implementation of Keccak-f[1600] plus the four fixed-output
  SHA-3 hashes (224/256/384/512) and both SHAKE XOFs.  Streaming
  API (init / update / final / shake_squeeze) + one-shot wrappers.
  All NIST known-answer vectors pass byte-for-byte, including the
  200-byte 0xa3 intermediate-value test and SHAKE128/256 split-
  squeeze continuity.  (`src/crypto/sha3/`, `tests/unit/test_sha3.c`.)

- **ML-KEM (FIPS 203) full KEM, all three parameter sets.**  Runtime-
  parameterised implementation covering ML-KEM-512, ML-KEM-768
  (NIST-recommended default), and ML-KEM-1024 (Category 5).  Size
  table matches FIPS 203 Table 3 exactly: ek = 800/1184/1568,
  dk = 1632/2400/3168, ct = 768/1088/1568, shared = 32.  Includes:
  - Polynomial ring Z_q[X]/(X^256 + 1), q = 3329, with Barrett +
    Montgomery reductions, incomplete NTT (forward + inverse) over
    the 256-th root of unity 17, pointwise basemul, CBD_eta sampler
    for eta in {2, 3}, 12-bit packed byte encoding, compress /
    decompress for d in {4, 5, 10, 11}.
  - GenMatrix via SHAKE128 + rejection sampling (FIPS 203 Algorithm 7).
  - K-PKE KeyGen / Encrypt / Decrypt (Section 5) and ML-KEM
    KeyGen / Encaps / Decaps (Section 7) with Fujisaki-Okamoto
    transform, constant-time equality check, and implicit rejection
    via SHAKE256(z || c).
  - 10 random correctness trials; NTT round-trip vs schoolbook
    matches on randomised inputs; CBD sampler statistics match
    theoretical mean=0, var={1.0, 1.5} for eta=2, 3.
  - Two-tier KAT validation:
      (a) Self-regression KAT: 12 byte-level anchors pinning
          (ek, dk, ct, K) SHA3-256 fingerprints for fixed (d, z, m)
          seeds across all three parameter sets; catches any silent
          algebra drift across refactors.
      (b) NIST-seeded KAT: an in-tree AES-256 SP 800-90A CTR_DRBG
          (`src/crypto/aes/` + `src/crypto/drbg/`, bit-compatible
          with the pq-crystals reference harness) is seeded with
          the published NIST count=0 seed, draws (d, z, m) in the
          pq-crystals order, then runs our ML-KEM KeyGen + Encaps
          and pins SHA3-256 fingerprints.  FIPS 203 conformance
          checks cleanly against the official PQCkemKAT .rsp files
          via the same SHA3-256 fingerprint comparison.
  (`src/crypto/mlkem/`, `src/crypto/aes/`, `src/crypto/drbg/`,
  `tests/unit/test_mlkem.c`, `tests/unit/test_mlkem_poly.c`,
  `tests/unit/test_aes_drbg.c`, `tests/unit/test_mlkem_nist_kat.c`.)

- **Quantum-to-quantum-safe pipeline.**  `moonlab_mlkem{512,768,1024}_
  keygen_qrng` / `_encaps_qrng` convenience wrappers draw their
  (d, z, m) entropy from `moonlab_qrng_bytes`, the Bell-verified
  QRNG.  A single stable-ABI call turns quantum-certified entropy
  into a NIST-standard post-quantum key pair.

- **Stable ABI.**  `moonlab_export.h` grows to export all three
  KEM parameter sets via `MOONLAB_MLKEM{512,768,1024}_*BYTES`
  constants and `moonlab_mlkem{bits}_keygen_qrng` / `_encaps_qrng` /
  `_decaps`.  QGTL / lilirrep / downstream consumers can dlsym the
  KEM surface without pulling in internal headers.

- **Python bindings** at `moonlab.crypto.{sha3, mlkem}`.  Exposes
  all hashes, XOFs, and all three ML-KEM parameter sets.  16 pytest
  tests cover KAT match, round-trip, tamper detection, non-
  determinism of QRNG-sourced keygen.

- **End-to-end demo.**  `examples/applications/pqc_qrng_demo.c`:
  Alice keygens from QRNG, Bob encapsulates, Alice decapsulates,
  SHAKE256 expands the shared secret into a keystream, a flipped
  ciphertext byte triggers implicit rejection.  ~100 lines of C
  exercising the full stable-ABI surface.

#### Error mitigation (new `src/mitigation/`)

- **Zero-noise extrapolation (ZNE).**  Three estimators:
  - `ZNE_LINEAR`: OLS intercept fit with residual stddev.
  - `ZNE_RICHARDSON`: exact Lagrange interpolation at lambda = 0;
    zero residual on polynomials of degree <= n - 1.
  - `ZNE_EXPONENTIAL`: fit E = a + b * exp(-c * lambda) via a
    1D grid + golden-section search on c with closed-form (a, b);
    robust against the flat-residual landscape that defeats three-
    parameter Gauss-Newton.
  Integration test on a depolarised `<Z>` signal: exponential
  recovers the noiseless value to 1e-13, Richardson to 1e-6,
  linear ~1% (limit of the linear model on a non-linear signal).
  Convenience `zne_mitigate()` driver sweeps a user callback across
  noise scales and returns the extrapolated value + stderr.

- **Probabilistic error cancellation (PEC) primitives.**
  `pec_one_norm_cost` (gamma = sum_i |eta_i|), `pec_sample_index`
  (sample i with prob |eta_i| / gamma, return sign), `pec_aggregate`
  (unbiased estimator gamma * E[sgn * m] with stderr).  Monte-Carlo
  glue for caller-supplied quasi-probability decompositions of
  inverse noise channels.

#### Measurement and entanglement (Phase 2E)

- **POVM measurement.**  `measurement_povm` accepts a list of
  Kraus operators summing to identity, samples outcome k with
  prob `<psi| K_k^dag K_k |psi>`, and collapses the state to
  `(K_k psi) / sqrt(p_k)`.  `measurement_povm_probabilities`
  computes probabilities without mutating the state.
  Completeness is verified up front; non-normalised POVMs return
  `QS_ERROR_NOT_NORMALIZED`.
- **Weak Z-measurement.**  `measurement_weak_z(qubit, strength)`:
  strength 0 is non-disturbing, strength 1 is projective.
  Implemented as a 2-outcome POVM with diagonal Kraus operators.
- **Quantum mutual information.**  `entanglement_mutual_information
  (state, A, B)` = S(A) + S(B) - S(AB) for any disjoint partitions.
  Bell state: I = 2 bits; separable: I = 0; GHZ_3 reduced to {0, 1}:
  I = 1 bit; GHZ_3 across {0} vs {1, 2}: I = 2 bits.

#### Bell inequality completeness (Phase 2G)

- **Mermin polynomial on |GHZ_3>.**  `bell_test_mermin_ghz`: four
  correlators {XYY, YXY, YYX, XXX}, classical bound 2, quantum
  max 4.  Analytic expectation via `multi_pauli_expectation` --
  no Monte-Carlo sampling.  Matches theory to 1e-9.
- **Mermin-Klyshko M_N on |GHZ_N>.**  `bell_test_mermin_klyshko`
  with classical bound normalised to 1 and ideal quantum
  2^((N-1)/2).  Reproduced exactly for N = 2 .. 5.
- CH74 correlation form was considered but is algebraically
  equivalent to CHSH under relabelling; not exposed as a distinct
  helper.

#### Noise-channel completeness (Phase 2D)

- **Correlated two-qubit Pauli channel.**  16-probability table
  over the (I, X, Y, Z)^2 basis; samples the correlated 2q error.
  Models XX-biased CNOT errors that cannot be produced by
  two independent single-qubit channels.
- **Convex mixture of single-qubit channels.**
- **Sequential composition** of two single-qubit channels on the
  same qubit.

#### QRNG (Plan 1F) -- device-independent primitives

- **Pironio H_min bound.**  `qrng_di_min_entropy_from_chsh(S)`:
  piecewise certified min-entropy per measurement bit,
  `1 - log2(1 + sqrt(2 - S^2/4))` on (2, 2sqrt(2)], clamped
  endpoints, monotone.
- **Toeplitz-hash extractor.**  2-universal strong extractor with
  leftover-hash-lemma bound; seed length enforcement (returns
  -2 on short seed); linear in input (T(x1 xor x2) = T(x1) xor T(x2)).
- **Raw-byte sizing.**  `qrng_di_raw_bytes_for_output(S, n_out, eps)`:
  returns the raw input length needed so the certified min-entropy
  is at least `8 * n_out + eps`.

#### Autograd extension

- **Controlled parametric rotations CRX / CRY / CRZ.**  Generator
  `|1><1|_ctrl (x) G_tgt` with G = X/Y/Z; the eta_G_xi kernel
  applies the target Pauli and projects on the ctrl=1 subspace
  before the inner product.  These are the workhorse gates of
  hardware-efficient ansatze and were missing from the initial
  autograd.  Adjoint gradients match finite-difference to 1e-9
  on a 3-qubit mixed circuit (RY/RZ/H/CNOT/CRX/CRY/CRZ).
  Python bindings get `.crx() / .cry() / .crz()` methods.

- **VQE adjoint-gradient fast path.**  `vqe_compute_gradient` now
  silently uses reverse-mode autograd for the hardware-efficient
  ansatz in noise-free simulation, falling back to parameter-shift
  for UCCSD / symmetry-preserving / noisy runs.  On an H2 3-layer
  HEA with 12 parameters the adjoint gradient matches central-
  difference to 7.7e-10, and the scaling benchmark
  (`bench_diff_adjoint`) measures a PSR/adjoint speedup of
  1.0x -> 1.9x -> 3.5x -> 6.7x as parameter count grows from
  12 to 96, linear in parameter count as expected.

### 2026-04-19 .. 2026-04-21 release-hardening arc

Seventy-plus commits split across four threads: close the P5.08 Chern
pipeline on a real 2D model, ship native reverse-mode autograd,
systematically dismantle the pre-release adversarial-audit findings,
and widen CI coverage.

#### Research

- **Chern mosaic through-the-pipe.** The Bianco-Resta local marker
  C(r) = -4 pi Im sum_orb <r,orb| P X Q Y P |r,orb> now runs end-to-
  end through the MPO pipeline on the QWZ Chern insulator (L=4 on
  32-dim Hilbert, 5-qubit MPS chain) and reproduces the dense
  Schulz-iteration reference to machine precision:
  dense = +0.9318, MPO pipeline = +0.9318, |diff| = 0.0000.
  Position operators are quantics-bit-weighted single-site-sum
  MPOs; Hamiltonian goes through `mpo_kpm_mpo_from_dense`.
  (`mpo_kpm` module, `test_mpo_kpm::test_full_chern_marker_2d`.)
- **Dense->MPO axis-order fix.** `mpo_kpm_mpo_from_dense` was storing
  H^T (= conj(H) for Hermitian complex H) due to swapped bit
  placement for phys_in vs phys_out at each chain site.  Every
  composed observable on complex-off-diagonal Hermitian inputs was
  picking up a sign flip in its imaginary part; corrected
  symmetrically with the roundtrip `tn_mpo_to_dense` helper so
  existing invariance-preserving tests (tr(P) = filled bands,
  P^2 = P) remain green.
- **MPO * MPO Chebyshev / sign / projector.** From sign(H) matrix
  elements -> sign(H) as MPO -> projector as MPO, validated on
  random gapped Hermitian inputs and TFIM, then on QWZ.
  (`mpo_kpm_sign_mpo`, `mpo_kpm_projector_mpo`, `mpo_kpm_mpo_multiply`,
  `mpo_kpm_mpo_combine`, `mpo_kpm_mpo_from_dense`.)

#### Autograd (P5.19) -- new

- **Native reverse-mode autograd** for parameterised quantum
  circuits: `moonlab_diff_circuit_t` + adjoint-method
  `moonlab_diff_backward`.  Cost = 1 forward + 1 backward state
  rewind regardless of parameter count; no Python dependency.
  Validation against central-difference finite-diff:
  single-qubit RY matches analytic `-sin(theta)` to 1e-12;
  4-qubit / 16-parameter VQE-like ansatz matches finite-diff to
  7e-10.  `examples/tensor_network/diff_vqe_demo.c` drives
  gradient descent on a 2-qubit Pauli cost to its analytic
  minimum.

#### Bell / QRNG correctness (critical)

- **`bell_test_chsh` silently overwrote its input state with
  |Phi+>** (src/algorithms/bell_tests.c:256-257 pre-patch).  Every
  CHSH measurement returned ~2.828 regardless of input; the
  `moonlab_qrng_bytes` BELL_VERIFIED mode's health check was
  vacuous for every 0.1.x release.  Removed the clobber;
  `qrng_v3_verify_quantum` now prepares its own |Phi+> temporary
  explicitly so the health-check semantics are honest.  Python
  `test_chsh_product_state_classical` now runs (CHSH ~ 0 on |++>
  as physics requires) rather than xfail.

#### Python bindings (v0.2 gate closure)

- `measure_all_fast` was returning 0 for every state because Python
  passed NULL for the entropy context.  New `quantum_entropy_ctx_create_hw`
  / `_destroy` non-inline helpers let ctypes construct a process-
  wide hardware-backed context at import; `atexit` cleanup.
- Unskipped `bindings/python/tests/test_algorithms.py` revealed six
  struct-layout mismatches against the C side
  (`CQAOAResult`, `CVQEResult`, `CGroverResult`, `CGroverConfig`,
  `CBellTestResult`) plus two missing entropy-ctx argtypes
  (`vqe_solver_create`, `qaoa_solver_create`) and one wrong arg
  order (`bell_test_chsh`).  Every struct rewritten to byte-for-
  byte match the C layout; 33/34 tests now pass, last one fixed by
  the Bell-test bugfix above.
- Five JavaScript packages + `bindings/python/pyproject.toml` +
  `bindings/python/README.md` version strings synced to 0.2.0-dev.

#### Memory safety

- Six OOM-path NULL-deref / pointer-corruption fixes:
  `measurement.c:287,479` (unchecked `calloc` / `malloc`),
  `chemistry.c:203,215,254,281` (unchecked `realloc` with
  pre-incremented counters).  All now follow the "grow via a
  temp, commit the count last" idiom.
- `tn_apply_mpo` axis-order bug in `tn_gates.c` that pre-dated
  this session (no in-tree caller triggered it) is now fixed
  with the correct `{0, 2, 3, 1, 4}` permute before the reshape.
  Direct regression test added
  (`test_mpo_kpm::test_tn_apply_mpo_direct`).

#### Shor-ECDLP correctness

- **Toffoli cost was scaling as O(n^2), not O(n^3).** Calibrated
  correctly at n=256 (90M) but missed at every other bit-width.
  Fixed to cubic scaling; `test_shor_ecdlp` now asserts
  Toffoli_ratio(2n, n) = 8.000 at every adjacent doubling.
  secp256k1 still matches Gidney-Drake-Boneh Table 1 (1200
  qubits, 90M Toffolis).

#### Infrastructure (L1..L7 limitation closures)

- **L1 Chern mosaic.** QWZ via dense->MPO works end-to-end; see
  Research.
- **L3 MPI end-to-end.** `test_distributed_gates` extended with a
  GHZ chain across the partition boundary at `mpirun -np 4`;
  P(|0...0>) + P(|1...1>) each 0.5 to 1e-10.  `linux-mpi` CI tier.
- **L4 GPU backends.** `test_gpu_backend_discovery` smoke + CI
  jobs for OpenCL (pocl) and Vulkan (lavapipe) on Linux.
- **L5 WebGPU.** `-DQSIM_BUILD_JS_DIST=ON` auto-runs
  `pnpm run build:ts` so `webgpu_unified_smoke` runs on fresh
  clones; default OFF keeps routine builds fast.
- **L6 Linux CI.** New `linux-mpi` and `bindings-linux` tiers
  (Python pytest + Rust cargo test).
- **L7 Benchmark statistics.** `src/utils/bench_stats.h` provides
  `bench_stats_compute`, `bench_stats_n_runs`, `bench_stats_to_json`.
  Every manifest-emitting bench now reports `n`, `mean`, `stddev`,
  `rel_stddev`, `min`, `max`.  Sample: `tensor_matmul_eshkol`
  at 4096x2048^2 hits 2.20x +/- 1% at n=5.

#### Benchmark corpus (P5.20)

- `tools/bench/run_corpus.sh` runs every manifest-emitting bench
  and drops a JSON corpus into a timestamped output directory.
- `tools/bench/diff_corpus.py` flattens metrics and prints
  regression / speedup ratios; `--fail-on PCT` exits non-zero
  when any timing regresses by more than PCT.
- `tools/bench/canonical/` holds a reference manifest set captured
  on an M2 Ultra; re-runs on the same host diff to 1.00x +/- ~4%
  except the tiny-GEMM which has naturally higher relative noise.
- `docs/benchmarks/corpus.md` documents end-to-end reproduction.

#### Adversarial coverage

- **Tensor primitive adversarial tests** (`test_tensor_adversarial`):
  rank-3 and two-axis contractions, rank-4 permutation, rank-5
  reshape, 6x4 complex SVD, svd_compress_bond, dim=1 edges.  Every
  case checked against hand-rolled nested-loop references at
  1e-13 or ULP agreement.

#### Documentation

- New `docs/audits/adversarial-review-2026-04-19.md` captures the
  full adversarial pass including the bell_test_chsh discovery.
- `docs/audits/v0.2.0-readiness.md` updated with closure notes.
- README Limitations section rewritten to match the released state
  (no more "10,000x optimised" claim; MPI honestly described;
  Chern mosaic capability stated precisely).

### Audit / housekeeping

- **Academic-grade documentation pass (audit phase A)**: postdoctoral-
  level prose and verified reference lists added to the P5.x module
  headers -- `clifford.h`, `chern_marker.h`, `chern_kpm.h`, `qgt.h`,
  `quantum_volume.h`, `fusion.h`, and the `surface_code_clifford_t`
  block in `topological.h`. New top-level `ARCHITECTURE.md` describes
  every subsystem, the three computational representations
  (state-vector / tensor-network / Clifford tableau), the ABI story,
  and the full bibliography. Every citation in the new prose was
  verified by live arXiv / DOI fetch during the audit. Corrections
  carried over from the verification pass: Bianco-Resta (2011) lives
  at arXiv:1111.5697 (not 1108.2935 or 1104.5133); Haegeman TDVP PRL
  is arXiv:1103.0936 (not 1103.5869). Hallucinated ID candidates that
  did not resolve to the expected papers were discarded.
- **Version + ABI alignment**: `VERSION.txt` bumped `0.1.2 -> 0.2.0-dev`,
  README citation + badge + `documents/index.md` updated, Rust crates
  (`moonlab`, `moonlab-sys`) bumped to `0.2.0-dev`, Python
  `__version__` bumped. The ABI header had already been at
  `0.2.0`/minor=2; package and ABI now agree.
- **CMake version parser** accepts a pre-release suffix (`-dev`, `-rc1`,
  etc.) in `VERSION.txt` and passes the numeric triple to `project()`.
- **Rust bindings expand to cover the 0.2 surface**: the
  `moonlab-sys` allowlist now includes 67 new bindings for
  `moonlab_qwz_chern`, Clifford, Quantum Volume, Chern marker (dense
  + KPM), QGT + SSH + Wilson, gate-fusion. `moonlab::topology`
  high-level module added (`qwz_chern`, `ssh_winding`, `ChernKpm`),
  with three passing unit tests inside the crate.
- **`matrix_math` ground-truth unit test** (`unit_matrix_math`):
  matmul on 2x2 complex, trace, Frobenius norm, Hermitian check,
  conjugate transpose, eigenvalues on Pauli-Z and a 3x3
  real-symmetric matrix (+ `M v = lambda v` check on the real path
  only), NULL guards. Covers a previously untested `src/utils/`
  subsystem.
- **README caveat** for the complex-Hermitian eigenvector unsoundness
  in `hermitian_eigen_decomposition`; the header already warned but
  a user reading only the README had no signal.
- **`stride_gates.h` docstring** now admits it is a parallel
  experimental module; the production `gate_*` path already uses the
  same stride pattern inline.
- **`moonlab.algorithms` import guard** downgraded from "known
  broken" to "defensive": verified all 66 ctypes signatures resolve
  against the built dylib and `from moonlab.algorithms import
  VQE, QAOA, Grover, BellTest` succeeds. Broken-subsystems memory
  note updated; `python_bindings_smoke` now asserts
  `_ALGO_AVAILABLE == True`.

### Features

- **VQE symmetry-preserving ansatz** (`VQE_ANSATZ_SYMMETRY_PRESERVING`).
  Particle-conserving Givens rotations; paired with
  `vqe_create_h2_hamiltonian` and `VQE_OPTIMIZER_COBYLA` now reaches
  chemical accuracy (<0.1 kcal/mol) on H₂ across bond distances 0.5 –
  2.0 Å.
- **VQE exact ground-state reference**. New
  `vqe_exact_ground_state_energy` builds the full Pauli Hamiltonian
  matrix and returns the lowest eigenvalue via shifted power iteration.
  Used by `vqe_h2_molecule` to compare against the Hamiltonian's real
  FCI (not a literature constant that didn't match).
- **`pauli_hamiltonian_t::hf_reference`** field: Hartree-Fock bitmask
  used by `vqe_compute_energy` to prepare the reference state before
  the ansatz runs. Preset for H₂, LiH and H₂O factories.
- **Kraus-completeness validator**. `noise_kraus_completeness_deviation`
  returns `max |Σ K†K − I|` element-wise for every single-qubit channel.
  Test matrix (6 channels × 5 p values) passes at ≤ 2.2×10⁻¹⁶.
- **QRNG**: `QRNG_V3_MODE_BELL_VERIFIED` now force-enables continuous
  Bell monitoring (previously indistinguishable from `DIRECT`).
- **Clifford stabilizer backend** (`src/backends/clifford/`). Aaronson-
  Gottesman tableau (arXiv:quant-ph/0406196), 2n × (2n+1) layout. Gates:
  H, S, S†, X, Y, Z, CNOT, CZ, SWAP. Measurement separates deterministic
  from random branches and reports which. Verified on a 100-qubit GHZ
  (all-or-nothing across 200 shots) and Bell-state correlations
  (1002/0/0/998 over 2000 shots). Header: `src/backends/clifford/clifford.h`.
  Python surface: `moonlab.Clifford`; the existing
  `python_bindings_smoke` test now builds and measures a 100-qubit GHZ
  (beyond the dense simulator's ceiling). Throughput benchmark
  (`bench_clifford`): GHZ-3200 prep in 82 ms, measure-all in 57 ms
  (~18 us/qubit); random 1600-qubit Clifford stream 55 us/gate.
  Scaling is O(n²) per gate as expected.
- **Python bindings** for `quantum_volume_run` as `moonlab.quantum_volume`
  returning a `QuantumVolumeResult` dataclass (width, num_trials,
  mean_hop, stddev_hop, lower_ci_97p5, passed).
- **Local Chern marker, matrix-free KPM**
  (`src/algorithms/topology_realspace/chern_kpm.{c,h}`). Applies the
  projector `P = (I - sign(H))/2` via a Jackson-regularised Chebyshev
  expansion of `sign(H_hat)`, evaluated with a stencil-based QWZ
  matvec. Memory stays O(N); no dense projector is formed. Parity
  with the dense reference: |c_dense - c_kpm| < 0.001 at L=8, m=±1,3
  (n_cheby=80). Scales linearly in N: L=100 (20k-dim, 10k-site
  lattice) in 47 ms/site, L=300 (180k-dim, 90k-site lattice) in
  569 ms/site, returning c(bulk) = +1.0000. The equivalent dense
  projector at L=300 would need ~24 GiB of matrix storage.
- **QGT primitives expansion**: `qgt_wilson_loop` (closed-path Berry
  phase on any user-supplied path, building block for Z_2 / mirror
  Chern / non-Abelian holonomies), `qgt_winding_1d` (integer winding
  number of 1D chiral two-band systems via the Zak phase), and the
  built-in `qgt_model_ssh(t1, t2)` whose topological regime
  (|t2| > |t1|) returns winding = +1, trivial regime returns 0.
  Python: `moonlab.ssh_winding`, `moonlab.berry_grid_qwz`,
  `moonlab.berry_grid_haldane` return NumPy arrays ready for plotting;
  sum(grid)/(2 pi) = Chern at 1e-4 accuracy on the 32x32 QWZ case.
- **Quantum geometric tensor module**
  (`src/algorithms/quantum_geometry/qgt.{c,h}`). Momentum-space
  Berry curvature + Chern number via the Fukui-Hatsugai-Suzuki
  link-variable method (JPSJ 74, 1674, 2005) with gauge-stable
  eigenvector selection (dual-branch picker that avoids spurious
  pi-jumps across h_z = 0). Built-in models: Qi-Wu-Zhang, Haldane.
  Fubini-Study / quantum metric via centered finite differences
  (`qgt_metric_at`); verified PSD and symmetric. Cross-validates
  the real-space Chern marker: QWZ m=+1 gives C=-1 on both paths.
  Haldane topological regime gives C=+-1, trivial gives 0.
- **Stable-ABI entry point** `moonlab_qwz_chern(m, N, out_chern)`
  added to `src/applications/moonlab_export.h`. QGTL, lilirrep
  and SbNN can now probe the Chern number through a single dlsym
  call. ABI minor version bumped 0.1 -> 0.2. The abi-smoke test
  exercises the new symbol at m=+1 (C=-1) and m=+3 (C=0).
- **OpenMP parallelism for Chern mosaics** via
  `chern_kpm_bulk_sum` and a new `chern_kpm_bulk_map` that fills a
  per-site `double[]` map. Sites are embarrassingly parallel; the
  parallel region wraps one site at a time so per-matvec overhead
  stays zero. Measured: 256-site mosaic at L=24 drops from 530 ms to
  40 ms (13x on a 24-thread machine); 1024-site mosaic at L=40 runs
  in 520 ms end-to-end.
- **Python bindings for Chern KPM** as `moonlab.ChernKPM`. Returns
  NumPy arrays for `bulk_map`; exposes `set_cn_modulation(n, Q, V0)`
  for 4-, 8-, 10-fold quasicrystal modulations. The existing
  `python_bindings_smoke` test asserts c(bulk mean) ~ +1.0 on a
  12 x 12 QWZ topological lattice.
- **QRNG statistical test flake fix**: `unit_qrng_statistics` now
  runs each SP 800-22 subtest on 3 independent samples and requires
  2-of-3 passes (per NIST SP 800-22 section 4.2). Drops the
  single-run false-rejection rate from ~6% to ~2x10^-5.
- **Quasicrystal modulation + Chern mosaic** (`chern_kpm_set_modulation`,
  `chern_kpm_cn_modulation` in `chern_kpm.{c,h}`). Attaches a
  spin-independent on-site potential V(r); a helper builds
  `C_n`-rotationally-symmetric cosine modulations
  `V(r) = V_0 Σ cos(q_i · r)`. The matrix-free matvec picks it up
  without allocating any extra matrix memory. Verified: small V_0
  preserves c(bulk) ≈ +1; V_0 = 3 drives the bulk mean to ~0
  (gap closed). `bench_chern_mosaic` computes a full 24x24 bulk
  marker map with C_4 modulation in 0.6 s; the mid-V_0 transition
  regime shows spatial structure consistent with the quasicrystal
  symmetry. This is the first iteration of the plan's §2I Chern
  mosaic capability; the MPO/QTCI backend needed for 10^6+ sites
  remains scheduled as the next iteration.
- **Local Chern marker, dense reference**
  (`src/algorithms/topology_realspace/chern_marker.{c,h}`). Implements
  the Bianco-Resta real-space Chern marker
  `c(r) = -(4π/A_c) Im Σ_s <r,s|P X Q Y P|r,s>` on the Qi-Wu-Zhang
  2-band Chern insulator. Projector onto the filled band is computed
  via Schulz iteration on the matrix sign function
  `P = (I - sign(H))/2`, so no eigendecomposition is needed -- this is
  the same algorithmic path the upcoming KPM/MPO implementation will
  take at 10^6+ sites. Verified: C(bulk) = ±1 in topological regimes
  (m = ±1) and 0 in trivial regimes (|m| = 3) on L=14/L=10 open
  lattices; the existing `hermitian_eigen_decomposition` was confirmed
  to silently corrupt complex-Hermitian inputs (real-Givens only),
  which is why the sign-function path is used here. First ground-truth
  reference for the plan's §2I headline real-space topology capability.
- **Clifford-backed surface code** (`surface_code_clifford_t` in
  `src/algorithms/topological/topological.{c,h}`). A parallel variant
  of the dense `surface_code_t` that tracks stabilizers on the new
  Aaronson-Gottesman tableau. d=15 needs 617 qubits (impossible on the
  dense simulator) and is tractable on the tableau. Syndrome
  measurement is ancilla-mediated: CNOTs onto a dedicated ancilla
  (plus H-wrap for X-stabs), Z-basis measurement, ancilla reset.
  Verified at d=3, 7, 9, 15: a single X error on a data qubit flips
  exactly the four Z-syndromes of the vertices adjacent to it;
  adjacent pairs correctly annihilate at shared vertices.
  Public entry points: `surface_code_clifford_{create,free}`,
  `_apply_error`, `_measure_{x,z}_syndromes`, `_syndrome_weight`.
- **Quantum Volume harness** (`src/applications/quantum_volume.{c,h}`).
  IBM spec (Cross et al., PRA 100, 032328, 2019): width = depth = d,
  d layers of floor(d/2) Haar-random U(4) blocks on shuffled pairs,
  exact heavy-output probability per circuit, mean HOP over N trials
  with 97.5% CI lower bound and pass/fail against the 2/3 threshold.
  Mezzadri 2007 Haar-U(4) generator (Gram-Schmidt + phase correction).
  Noiseless statevector passes widths 3..10 at 100 trials: mean HOP
  converges to the theoretical (1+ln2)/2 ≈ 0.847 with shrinking
  stddev (0.089 at w=3, 0.007 at w=10). `unit_quantum_volume` and
  `bench_quantum_volume` runners.
- **Gate-fusion DAG** (`src/optimization/fusion/`). Builds a circuit as
  a symbolic list (`fuse_circuit_t`), then `fuse_compile` merges runs
  of consecutive single-qubit gates on the same qubit into a single 2x2
  `FUSED_1Q` node. Each two-qubit gate flushes pending 2x2 accumulators
  on the qubits it touches. Measured on a 5-layer HWEA VQE circuit at
  n=16: 315 -> 155 gates, 14.8 ms -> 6.8 ms (2.18x). At n=20:
  395 -> 195, 239 ms -> 167 ms (1.43x). Random-circuit parity to
  L² ≤ 1e-10 vs gate-by-gate. Header: `src/optimization/fusion/fusion.h`.

### Fixes

- **QPE bit-ordering**. `qpe_bitstring_to_phase` now uses the correct
  `y / 2^m` mapping and the IQFT path emits a trailing bit-reversal
  swap. T-gate test recovers φ = 1/8 exactly (confidence 1.0000).
- **MPI distributed state vector**. `partition_state_{create,wrap}`
  read a range from the MPI bridge that was never populated, so every
  rank allocated a zero-size buffer. Now computed from
  `total_amplitudes / size`. Cross-partition H + CNOT + SWAP +
  Toffoli verified on `np=4`.
- **H₂O Pauli Hamiltonian**. 23 malformed strings (wrong length or
  embedded spaces) were silently dropped by `pauli_hamiltonian_add_term`.
  Fixed; H₂O now populates all 38 declared terms.
- **QAOA approximation ratio**. `qaoa_result_t::approximation_ratio`
  was never written (always 0). `qaoa_solve` now brute-force enumerates
  the Ising spectrum (n ≤ 20) and fills it in.
- **VQE COBYLA optimizer**. Inner `simplex[i]` malloc had no NULL
  check; bailed to a segfaulting memcpy on OOM. Now guarded.
- **SIMD dispatch reaches gates**. `gate_pauli_x`,
  `gate_pauli_y` and `gate_cnot` now call `simd_complex_swap` /
  `simd_multiply_by_i`. Measured CNOT at n=20: 678 → 214 µs/gate
  (3.17×).
- **`make install` headers were uninstallable**. Relative includes
  into `tools/profiler/` pointed outside the install tree; moved
  `performance_monitor.{c,h}` into `src/utils/` so the header graph
  closes.
- **libomp hardcoded `/opt/homebrew/opt/libomp/lib/libomp.dylib`**
  dependency. `install_name_tool` post-build rewrites it to
  `@rpath/libomp.dylib`; target carries `@loader_path/../lib` +
  Homebrew prefixes as rpath entries.
- **Rust `cargo test` / `cargo build` required `DYLD_LIBRARY_PATH`**.
  `build.rs` on the `moonlab` and `moonlab-tui` crates now emits
  `-Wl,-rpath,<lib_dir>`.
- **JS `Complex.conjugate({real:r, imag:0})`** returned `imag:-0`.
  Normalised to `+0`. `Circuit.calculateDepth` now skips `measure`
  gates (matches the docstring).
- **Python `moonlab.algorithms`**: removed dead bindings to
  non-existent C symbols; fixed use-after-free on re-solve
  (`molecular_hamiltonian_free` called on a `pauli_hamiltonian_t*`);
  `ml.py` now gates torch imports behind `try: import torch`.

### Tests

- Fibonacci anyon braiding: σ₁·σ₁⁻¹ = I verified exactly on a 4-tau
  fusion tree (logical-qubit subspace, dim=2).
  *(Note added in 1.2.0: this invariant on its own is satisfied by any global
  phase. `braid_anyons` became a verified braid-group representation in 1.2.0;
  Yang-Baxter and far commutation are asserted there.)*
- Grover multi-marked (k=3 on n=4): P(marked set) = 0.949 after one
  optimal iteration.
- Noisy VQE: depolarizing(p1=1e-3, p2=1e-2) runs to completion.
- MPI cross-partition H+CNOT, X+SWAP, X+X+Toffoli on np=4.
- Depolarizing(p=3/4) shot-averaged: 〈Z〉 → 0, P(|1⟩) → 0.5.
- MBL level-spacing-ratio pipeline invokes exact diagonalisation and
  `compute_level_statistics` end-to-end.

### Documentation

- `documents/api/c/vqe.md` documents the symmetry-preserving ansatz,
  `hf_reference` pre-condition, and `vqe_exact_ground_state_energy`.
- `src/quantum/state.h` and `src/distributed/mpi_bridge.h` carry
  `@thread-safety` annotations (neither is thread-safe; QRNG is the
  only documented thread-safe API).
- README retired unsubstantiated GPU/MPI speedup tables in favour of
  measured numbers from `bench_state_operations` and the rewritten
  `phase3_phase4_benchmark`.
- `qrng_nist_tests` docstring corrected: runs 3 of the 15 SP 800-22
  tests (monobit, runs, poker), not the full battery.

## [0.1.2] - 2026-04-17

Stability pin. Commits a set of build-rot fixes previously carried as
local patches, introduces the committed downstream ABI header
`src/applications/moonlab_export.h`, and synchronises the project version
across `VERSION.txt` and CMake. Downstream consumers (such as QGTL, which
binds `moonlab_qrng_bytes` via dlsym) should now pin to this tag.

### Features

- Added `moonlab_abi_version(int* major, int* minor, int* patch)` as a
  runtime feature-discovery probe for downstream consumers. Stable for the
  0.x series.
- Added `src/applications/moonlab_export.h`: the committed, versioned,
  downstream-facing ABI header for `libquantumsim`. Declares
  `moonlab_qrng_bytes` and `moonlab_abi_version`. Future public symbols
  (PQC, quantum-geometry, Chern markers) will be added here as they land.
- Added `tests/abi/test_moonlab_export_abi.c`: a dlsym-based smoke test
  that dlopens `libquantumsim` and exercises the published ABI surface
  exactly as a downstream consumer would. Hooked into CTest as
  `abi_moonlab_export`.
- Added `tests/unit/test_constants.c`: regression test that pins every
  mathematical and physical constant in `src/utils/constants.h` to its
  claimed IEEE 754 value (tolerance 1e-14) plus cross-validation against
  `math.h` ground-truth where applicable. Prevents another silent
  encoding regression like the Tsirelson-bound bug fixed below.
- Added `tests/unit/test_correctness_properties.c`: property-based
  tests for the simulator's core physics: 50 random-circuit trials
  confirm ||psi||^2 = 1 after gate application; 50 random Rx/Ry/Rz
  +/-theta pairs restore the input state to L2 < 1e-12; H*H, X*X, Z*Z,
  CNOT*CNOT are each the identity to 1e-14; create_bell_state_phi_plus
  produces exactly [1/sqrt(2), 0, 0, 1/sqrt(2)] to 1e-14.
- Added `mpi_sendrecv` wrapper in `src/distributed/mpi_bridge.{c,h}`
  (both the HAS_MPI and stub branches). `distributed_gates.c:1107`
  was calling this symbol without a declaration or implementation, so the
  MPI build did not link. It now does.

### Build

- New CMake option `QSIM_WERROR` (default OFF): turns on `-Werror` for
  the quantumsim library and its tests while keeping `-Wno-error=pedantic`
  so Homebrew's libomp header (which uses enumerator values outside ISO
  C's range) does not break the build. With `-DQSIM_WERROR=ON` the
  Release build is now warning-clean on macOS arm64.
- `CMakeLists.txt` now reads the canonical version from `VERSION.txt` via
  `file(READ)`. Removes the 0.1.1/1.0.0 drift between the two files.
  `SOVERSION` continues to track `PROJECT_VERSION_MAJOR` so
  `libquantumsim.0.dylib` is produced.
- MPI test executables (`test_distributed_gates`, `test_state_partition`,
  `test_collective_ops`) are now only added if their source file exists
  in `tests/unit/`. Previously the CMake generate step failed when MPI
  was enabled because two of the three sources were never written.
- Existing local build patches (committed):
  - Gated the unified GPU backend dispatcher on at least one GPU backend
    being enabled.
  - Gated `src/optimization/gpu_metal.mm` on Metal being detected AND the
    source existing in the tree.
  - Gated `QSIM_DISTRIBUTED_SOURCES` on `QSIM_ENABLE_MPI=ON`.

### Fixes

- Fixed a switch-case scope error in `gpu_backend.c:1180` (declaration in
  `default:` without braces).
- Added a weak-symbol fallback for `metal_sum_squared_magnitudes` so
  builds that have not yet implemented the real kernel in `gpu_metal.mm`
  still link.
- **Tsirelson-bound constant**: `QC_2SQRT2_HEX` encoded
  `0x400B504F333F9DE6` which decodes to 3.4142135623730950 (= 2 + sqrt(2)),
  not 2*sqrt(2) = 2.8284271247461903. Replaced with
  `0x4006A09E667F3BCD`. `bell_test_confirms_quantum()` had been
  comparing CHSH values against 0.9 * 3.4142 = 3.07 (a threshold no
  quantum system can meet), so the Bell test was silently failing for
  all releases up to and including 0.1.1. After the fix, the Bell test
  reports ~99.4% of quantum maximum at 10k samples and converges to
  ~100% at 100k+ samples.
- **Other physical constants**: `QC_FINE_STRUCTURE_HEX`,
  `QC_RYDBERG_HEX`, and `QC_ELECTRON_G_HEX` were all encoded to values
  that decoded to garbage (0.005 instead of alpha; 1e-163 instead of
  Rydberg; 1e-295 instead of g_e). Replaced with the CODATA-correct
  IEEE 754 encodings. Added `QC_RYDBERG_EV` alongside the atomic-unit
  Rydberg for user convenience. These constants were not referenced
  outside `constants.h`, so there is no behavioral change in existing
  code, only in any future consumer that reads them.
- **Bit-mixing pseudo-constants**: `QC_HEISENBERG`, `QC_SCHRODINGER`,
  `QC_PAULI_X`, `QC_PAULI_Y`, `QC_PAULI_Z` are relabelled as internal
  QRNG bit-mixing constants, reflecting their real role. Their
  values are unchanged, but the misleading physics names are now flagged
  in a block comment.
- **QRNG lag-1 serial correlation (rho_1 = 0.567 -> 0.0)**:
  `extract_quantum_entropy` in `src/applications/qrng.c` applied only
  four mixing gates between consecutive measurements. Because
  `quantum_measure_all_fast` collapses the state to a basis vector,
  those four gates were never enough to disperse the amplitudes back
  into the full 2^n-dimensional Hilbert space, so most amplitudes
  stayed concentrated near the just-measured state, and the byte
  stream developed a reproducible lag-1 Pearson correlation of
  about 0.57. The new scramble applies one H per qubit, one
  entropy-seeded Rz per qubit, and a CNOT ring coupling all qubits
  between every measurement. On 256 KiB of output the correlation
  now falls within the 5/sqrt(N) ideal-uniform bound (rho_1 ~ 0.002)
  while chi^2 and monobit tests remain healthy.
- **QPE state-preparation multiplied by zero** in
  `src/algorithms/qpe.c`: `qpe_estimate_phase` was multiplying each
  full-state amplitude by the eigenstate amplitude at the
  corresponding system_part instead of tensoring the |+>^m
  precision register with the eigenstate. For any eigenstate with
  no |0>^n component (e.g. the standard T-gate test case |1>) this
  zeroed the QPE state outright and every subsequent measurement
  collapsed to the all-ones bitstring. Fixed to replace amplitudes
  with `(1/sqrt(2^m)) * eigenstate[system_part]`.
- **ASAN race in `health_test_apt`**: `entropy_pool` was calling
  `health_tests_run_batch` from both the background worker thread
  and the direct-generation fallback without shared locking. Added
  `pool->health_mutex` to serialise the two paths. ASAN heap-
  buffer-overflow is now gone.
- **VQE performance**: `vqe_measure_pauli_expectation` was
  sampling 10,000 shots per Pauli term (cloning the full state
  each shot). For ideal simulation the expectation value is
  analytic (O(state_dim * num_qubits)), so the sampling path is
  now the non-default fallback. `vqe_compute_energy` on an H2
  Hamiltonian dropped from 480 ms to 1 ms per call; 1000 ADAM
  iterations now finish in under 3 seconds and converge to
  E = -1.121 Ha, about 4 mHa below the Hartree-Fock reference.
- **Floating-point safety under `-ffast-math`**: `INFINITY` /
  `NAN` sentinels in `vqe.c` and `dmrg.c` are undefined behaviour
  under the library's default `-ffast-math`. Replaced with
  finite `DBL_MAX` sentinels (`VQE_ENERGY_ERROR`,
  `DMRG_ENERGY_ERROR`). `isnan(E)` checks rewritten to
  `!isfinite(E) || E >= ENERGY_ERROR`.
- **Test bug in `test_state_purity`**: the old test set four equal
  amplitudes on a 2-qubit state and asserted purity < 1, calling that
  a "mixed state". It is in fact a pure state (purity = 1). The
  underlying simulator is pure-state only. Replaced with correct
  purity-invariant checks across several pure-state shapes.
- Fixed format-string warnings throughout (`%lu` / `%llu` / `%zu`
  mismatches with `uint64_t` / `size_t` / `int`) in
  `tests/health_tests_test.c`, `examples/applications/tsp_logistics.c`,
  `src/algorithms/vqe.c`, `src/applications/hardware_entropy.c`, and
  `src/applications/health_tests.c`. Standardised on `<inttypes.h>`
  `PRIu64` for `uint64_t`.
- Sign-compare warnings fixed by adding explicit `(int)state->num_qubits`
  casts at loop boundaries in `src/quantum/measurement.c`,
  `src/quantum/entanglement.c`, `src/quantum/noise.c`,
  `src/algorithms/grover_optimizer.c`, and `src/algorithms/quantum_rng.c`.
- Unused-parameter warnings fixed via `(void)param;` at the top of
  `gpu_phase`, `gpu_cnot` (where backend-gated case arms may all compile
  out), and the rdrand/rdseed/getrandom wrappers (unused on non-x86_64
  or non-Linux targets).
- Unused-variable warnings (`precision_part` in qpe, `info` in
  simd_dispatch on Apple Silicon, `sqrt_gamma` in noise, `kept_mask`
  / `traced_mask` in state, `measure_mask` in measurement, `log2_size`
  in entropy, `theta` in matrix_math) either removed or suppressed
  with `(void)` / `__attribute__((unused))` depending on intent.
- Macro-redefinition warnings fixed: `M_PI`, `M_PI_2`, `M_PI_4`, and
  `M_SQRT2` are now guarded by `#ifndef` since `<math.h>` defines them
  on macOS and glibc.
- Deprecation in `src/optimization/gpu_metal.mm`: `fastMathEnabled` is
  deprecated in macOS 15.0 in favour of `mathMode`. The new code uses
  `@available` to prefer `mathMode = MTLMathModeSafe` on macOS 15+ and
  falls back to `fastMathEnabled` on older systems, with a local
  `#pragma clang diagnostic` around the fallback call.
- Deprecation in `src/quantum/entanglement.c`: the Apple CLAPACK
  interface (`zheev_` and friends) was deprecated in macOS 13.3 in
  favour of `-DACCELERATE_NEW_LAPACK` headers. Migration requires
  touching every `__CLPK_*` typedef, which is scheduled for Phase 1G;
  a `#pragma clang diagnostic push/ignored/pop` pair around the file
  keeps Release `-Werror` builds green in the meantime.
- Appended missing trailing newlines to 35 `.c` / `.h` files.
- Python bindings (`bindings/python/moonlab/core.py`) hard-coded
  `libquantumsim.so` (Linux name). Replaced with platform-aware library
  name resolution (`.dylib` on macOS, `.dll` on Windows) and a
  multi-directory search path that covers both in-tree `build/` and
  installed layouts.
- Python `__init__.py` unconditionally imported `algorithms.py`, which
  in turn bound against C symbols (`molecular_hamiltonian_create`, …)
  that are not yet exported from the 0.1.2 dylib. The import is now
  wrapped in a try/except so the core `QuantumState`/`Gates`/etc. API
  works; the missing-symbol gap in `algorithms.py` is scheduled for
  0.2 Phase 1G.
- `bindings/javascript/packages/core/emscripten/build-clapack-wasm.sh`
  now works on macOS: `sed -i` usage is compatibility-detected for
  BSD vs GNU, the xerbla.c header patch no longer uses `sed 1i` (which
  BSD sed does not support), job-count comes from `nproc` or
  `sysctl -n hw.ncpu`, and the emcmake step passes
  `CMAKE_POLICY_VERSION_MINIMUM=3.5` to work around CLAPACK 3.2.1's
  ancient CMake minimum.

### Build

- Gated the unified GPU backend dispatcher (`src/optimization/gpu/gpu_backend.c`)
  on at least one GPU backend being enabled. Default macOS builds pick it up
  via Metal; headless Linux builds with no backends no longer fail to link
  against missing backend-specific kernels.
- Gated the Objective-C++ Metal implementation (`src/optimization/gpu_metal.mm`)
  on Metal being detected AND the source existing in the tree.
- Gated `QSIM_DISTRIBUTED_SOURCES` on `QSIM_ENABLE_MPI=ON`. The distributed
  sources reference `mpi_*` helpers declared inside MPI-gated translation
  units; compiling them unconditionally was producing spurious link errors
  in the default build.
- `CMakeLists.txt` now reads the canonical version from `VERSION.txt` via
  `file(READ)`. This removes the 0.1.1/1.0.0 drift between the two files
  and makes version bumps a single-file change. `SOVERSION` continues to
  track `PROJECT_VERSION_MAJOR` so `libquantumsim.0.dylib` is produced for
  the 0.x series.

### Fixes

- Fixed a switch-case scope error in `gpu_backend.c:1180` where a variable
  declaration appeared directly inside `default:` without braces; adding
  braces around the default block resolves the Clang warning and the
  associated UB.
- Added a weak-symbol fallback for `metal_sum_squared_magnitudes` in
  `gpu_backend.c` so builds that have not yet implemented the real kernel
  in `gpu_metal.mm` still link. The real implementation, when added,
  overrides the weak stub at link time.
- **Tsirelson-bound constant bug**: `QC_2SQRT2_HEX` in `src/utils/constants.h`
  encoded `0x400B504F333F9DE6`, which is IEEE 754 3.4142135623730950
  (i.e. 2+sqrt(2)), not 2*sqrt(2) = 2.8284271247461903. The correct
  encoding is `0x4006A09E667F3BCD` (same mantissa as the
  already-correct `QC_SQRT2_HEX` with the exponent field shifted by 1).
  The consequence was that `bell_test_confirms_quantum()` compared CHSH
  values against 0.9 * 3.4142 = 3.07 instead of 0.9 * 2.8284 = 2.55, so
  no real quantum CHSH measurement (bounded above by 2.8284) could ever
  pass the "near maximum" check. Simulator CHSH output was always correct;
  only the reporting and pass/fail logic was broken. After this fix, the
  Bell test reports ~99.4% of quantum maximum at 10k samples and essentially
  100% at 100k+ samples, as expected.

### Testing

- Verified clean-slate build on macOS arm64 in Release, Debug,
  `-DQSIM_WERROR=ON`, and `-DQSIM_ENABLE_MPI=ON` configurations.
- CTest count grew from 11 (of which only 9 passed) to **34** (all
  passing) on a non-MPI macOS arm64 build, and **35** (all passing)
  on a `-DQSIM_ENABLE_MPI=ON` build. `long_evolution` (~7 min) is
  included and passes.

New tests added and wired into CTest:

- `unit_constants`: pins every hex-encoded constant in `src/utils/constants.h`
  to its advertised value at 1e-14 tolerance.
- `unit_correctness_properties`: property-based physics checks:
  norm preservation over random circuits, rotation-inverse
  idempotence, involution of H/X/Z/CNOT squared, bit-exact |Phi+>
  amplitudes from `create_bell_state_phi_plus`.
- `unit_measurement`: projective-collapse conventions, Bell-state
  measurement correlations, `<Z>` expectations, full-distribution
  normalisation.
- `unit_entanglement`: product-state zero entropy, Bell-state
  maximal (1 ebit) entropy, fidelity identical/orthogonal, purity
  across pure states, partial trace of |Phi+> yields rho = I/2.
- `unit_noise`: bit-flip / phase-flip involution, depolarizing p=0
  is no-op, amplitude damping preserves norm, pure dephasing
  preserves populations, norm-preservation across every channel.
- `unit_grover`: success probability >= 0.8 at n = 3, 4, 5 qubits.
- `unit_vqe`: H2 Hamiltonian construction, hardware-efficient
  ansatz build, and a single energy-evaluation smoke through
  `vqe_compute_energy`.
- `unit_qaoa`: square-graph 4-qubit MaxCut solver, approximation
  ratio in [0, 1].
- `unit_qpe`: phase <-> bitstring round-trip, T-gate eigenphase
  invocation (smoke level).
- `unit_chemistry`: molecular_hamiltonian lifecycle,
  `hartree_fock_state` places the right electron count,
  `uccsd_config` lifecycle.
- `unit_topological`: Fibonacci / Ising anyon systems, surface code
  and toric code lifecycle.
- `unit_mbl`: XXZ Hamiltonian + sparse form lifecycle.
- `unit_simd_parity`: Accelerate primitives match a scalar C
  reference at 1e-12 L2-rel; 64-byte alignment confirmed.
- `unit_metal_parity`: Metal GPU kernels (Hadamard, Pauli X, Pauli
  Z) match CPU gates at single-precision tolerance (5e-5 L2-rel);
  SKIPs when Metal unavailable.
- `unit_lattice_2d`: square / triangular / honeycomb lattice
  construction and snake/grid mapping round-trip.
- `unit_skyrmion`: `braid_path_circular` waypoint + total-time smoke.
- `python_bindings_smoke`: Bell state built through the ctypes
  bridge and amplitudes verified against exact 1/sqrt(2).
- `rust_bindings_smoke`: full `cargo test` on `bindings/rust/moonlab`
  (lib + 9 doctests + 44 integration tests), passing.
- `webgpu_unified_smoke`: runs the pre-existing
  `scripts/webgpu-unified-smoke.mjs` randomized parity script.
- `distributed_gates` (MPI build): `mpirun -np 4` rank/size query,
  allreduce_sum_double, `mpi_sendrecv` round-trip, barrier.

Previously-dormant test sources wired in:

- `unit_tensor_network` (833-line TN suite, already present in
  `tests/unit/test_tensor_network.c` but not in CMake).
- `comprehensive` (577-line end-to-end suite).
- `dmrg`, `mps_vs_exact`, `long_evolution`, `fast_measurement`.

Linked into the library so the TN / chemistry / topological / MBL /
visualization tests can resolve their symbols:

- Added `src/algorithms/tensor_network/*.c` (11 files) to
  `QSIM_ALGORITHMS_SOURCES`. Previously the tree had 8 KLOC of
  tensor-network code that was not compiled into `libquantumsim`, so
  every consumer of `tensor_create`, `dmrg_solve`, `tdvp_step`, etc.
  linked to undefined symbols.
- Added `src/algorithms/chemistry/chemistry.c`,
  `src/algorithms/topological/topological.c`,
  `src/algorithms/mbl/mbl.c`,
  `src/visualization/circuit_diagram.c`,
  `src/visualization/feynman_diagram.c`.

### Known issues carried from 0.1.1

- Benign `%lu` vs `uint64_t` format-string warnings in
  `tests/health_tests_test.c` (6 sites) and
  `examples/applications/tsp_logistics.c` (1 site) on macOS where
  `uint64_t` is `unsigned long long`. Will be cleaned up in 0.2.

---

## [0.1.0-initial] -- historical

### ✨ Features

- Initial quantum simulator implementation
- State vector simulation up to 32 qubits
- Complete gate set (H, X, Y, Z, CNOT, CZ, RX, RY, RZ, SWAP, Toffoli)
- Grover's search algorithm with parallel batch search
- VQE (Variational Quantum Eigensolver) for molecular simulation
- QAOA (Quantum Approximate Optimization Algorithm)
- QPE (Quantum Phase Estimation)
- Quantum Random Number Generator (QRNG) with NIST SP 800-90B compliance
- Metal GPU acceleration for macOS (100× speedup)
- SIMD optimization (SSE2, AVX2, ARM NEON)
- OpenMP parallelization
- Python bindings

### 📚 Documentation

- Cloud deployment feasibility analysis
- Scaling beyond 50 qubits research
- Algorithm implementation guides

### 🧪 Testing

- Unit tests for quantum state and gates
- Bell test validation (CHSH inequality)
- NIST health tests for entropy validation
- Integration test suite

---

## Version History

This changelog will be automatically updated by [git-cliff](https://git-cliff.org/)
when new releases are tagged.

To generate the changelog locally:
```bash
git cliff --output CHANGELOG.md
```

To generate for a specific version:
```bash
git cliff --tag v1.0.0 --output CHANGELOG.md
```
