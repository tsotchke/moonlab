# Moonlab Architecture

Moonlab's internal structure, public interfaces, and subsystem foundations are documented below for contributors and integrators of the sibling libraries QGTL, libirrep, and SbNN. Each subsystem summary includes a concise physics overview, and load-bearing algorithms cite their primary sources in the reference list at the end.

## 1. Design Philosophy

Moonlab (stable C ABI **0.9.0**) is organized as a **C core with language-level safe wrappers**. The C core serves as the source of truth, because every public capability is exercised by at least one C unit test before any binding is added, and the stable ABI surface (`src/applications/moonlab_export.h`) defines the promised contract to downstream consumers. Language bindings (Python, Rust, JavaScript) provide convenience layers around that core; they may lag the C surface but do not extend it.

The design enforces the following invariants:

1. **No claims without ground truth.** Every topological invariant is cross-validated across independent algorithmic paths (dense Schulz sign-function, matrix-free Chebyshev-KPM, momentum-space Fukui-Hatsugai-Suzuki link variables); every stabilizer correctness claim is tested against a small-qubit dense simulator; every Haar-random generator is checked against the expected Porter-Thomas heavy-output statistics.
2. **Opaque handles, flat arrays at the boundary.** Public C types are forward-declared structs that callers access exclusively through functions. Matrices cross the ABI as flat `double*` or `complex_t*` arrays in documented layout (row-major, orbital-fastest) without exposing internal Moonlab types at the binding site, allowing QGTL, libirrep, and SbNN to bind via `ctypes`, `bindgen`, or WASM without vendoring Moonlab internals.
3. **Tolerances live in tests, not in the library.** Library functions return exact values with explicit kind flags (random vs deterministic, fused vs singular) so callers and tests apply their own numerical tolerances rather than relying on silent rounding inside the library.

## 2. Physical-Dimensionality Stack

Moonlab implements its computational representations of a quantum state as distinct subsystems with separate entry points:

| Representation | Module | Capacity | Exact | Best for |
|---|---|---|---|---|
| Dense state vector | `src/quantum/` | n ≤ 32 | yes | small, generic circuits |
| Tensor network (MPS / MPO / TTN) | `src/algorithms/tensor_network/` | n ≈ 100 if weakly entangled | up to truncation | 1D / quasi-1D ground states, Trotter evolution |
| Clifford tableau | `src/backends/clifford/` | n ≳ 10⁴ | yes (Clifford only) | stabilizer circuits, QEC, Pauli-frame workloads |

Each representation targets a different problem class. User-facing gate application (`gate_h`, `gate_cnot`, ...) targets the dense representation, whereas the Clifford tableau is accessed through `src/backends/clifford/clifford.h` and tensor networks through `src/algorithms/tensor_network/tn_gates.h`. A unified dispatcher that selects the representation automatically from a circuit's gate set is planned for 0.3.

## 3. Directory Layout

```
src/
  quantum/          state-vector core (state_t, gates, measurement, entanglement, noise)
  backends/
    clifford/       Aaronson-Gottesman tableau (polynomial-time stabilizer sim)
  algorithms/
    grover.{c,h}    Grover search
    vqe.{c,h}       Variational quantum eigensolver (HEA, UCCSD, symmetry-preserving)
    qaoa.{c,h}      QAOA for Ising / MaxCut / TSP
    qpe.{c,h}       Quantum phase estimation
    chemistry/      Jordan-Wigner, UCCSD, H2 / LiH / H2O
    topological/    Fibonacci/Ising anyons, fusion trees, surface-code scaffold
    topology_realspace/
      chern_marker.{c,h}  dense Bianco-Resta local Chern marker
      chern_kpm.{c,h}     matrix-free Chebyshev-KPM marker (scales to L ~ 300)
    quantum_geometry/
      qgt.{c,h}     quantum geometric tensor, Berry, Wilson loop, SSH winding
    tensor_network/ MPS, MPO, DMRG, TDVP, CTMRG (partial), CA-MPS,
                    var-D ground-state search, CA-PEPS scaffold,
                    gauge-aware stabilizer-subgroup warmstart
    bell_tests.{c,h} CHSH / GHZ / Mermin
    mbl/            many-body localisation
  applications/
    moonlab_export.h   stable ABI surface (dlsym target)
    qrng.{c,h}         v3 quantum RNG (Bell-verified / Grover / direct)
    nist_sp800_22.c    15-test NIST statistical battery
    quantum_volume.{c,h}  IBM Quantum Volume harness
    hep/              HEP applications: 1+1D Z2 lattice gauge theory
  optimization/
    memory_align.{c,h} AMX-aligned allocation
    simd_*.{c,h}       AVX-512 / AVX2 / NEON / SVE kernels
    stride_gates.{c,h} experimental stride-based SIMD intrinsics (parallel track)
    fusion/
      fusion.{c,h}  gate-fusion DAG (single-qubit run merging)
    gpu/             backend scaffolding: Metal (functional), CUDA/OpenCL/Vulkan/WebGPU (declared)
  utils/
    matrix_math.{c,h}   linear algebra helpers; note complex-Hermitian eigvec
                         path is unsound and documented as such
    quantum_entropy.h   secure entropy handle
  distributed/       MPI bridge + partitioned state vector
  visualization/     circuit + Feynman-diagram rendering
bindings/
  python/ rust/ javascript/    language wrappers (see §5)
tests/
  unit/     per-module C tests
  integration/ cross-module flows
  abi/      dlsym-based stable-ABI probes
  performance/ micro-benchmarks (not in ctest by default)
```

## 4. Subsystem Summaries

### 4.1 State-vector core (`src/quantum/`)

The state-vector core stores a dense state vector `complex_t[2^n]` with alignment-aware allocation for AMX, AVX-512, NEON, and SVE runtime dispatch. Its gate set comprises the universal Clifford + T set extended with parameterized rotations, controlled rotations, QFT, IQFT, and Toffoli. Entanglement metrics (Rényi entropy, concurrence, negativity) reside in `src/quantum/entanglement.{c,h}`, and noise models (depolarizing, amplitude damping, phase damping, thermal, composite, correlated) reside in `noise.{c,h}` with a Kraus-completeness validator in the unit tests.

### 4.2 Clifford tableau (`src/backends/clifford/`)

The Clifford backend implements the Aaronson-Gottesman 2n×(2n+1) binary tableau (Aaronson & Gottesman 2004), requiring O(n²) memory, O(n) time per single-qubit gate or CNOT, and O(n²) time per measurement. It is exact on Clifford circuits and is verified at n = 100 (GHZ) as well as through a surface-code module at distances d = 7, 9, and 15 (`surface_code_clifford_t` in `src/algorithms/topological/`).

### 4.3 Real-space topology (`src/algorithms/topology_realspace/`)

The Bianco-Resta local Chern marker `c(r) = −(4π/A_uc) Im ⟨r| P X Q Y P |r⟩` has two implementations:
- `chern_marker.{c,h}`: dense reference using the Schulz iteration on the matrix sign function without diagonalization, avoiding the known complex-Hermitian eigenvector unsoundness of `hermitian_eigen_decomposition`, with a ceiling near L=20.
- `chern_kpm.{c,h}`: matrix-free Jackson-regularized Chebyshev expansion of the sign function applied to the three-projector-sandwich expression of the marker, reaching L=300 (90k sites) on a single core and parallelized across sites via OpenMP.

Both implementations cross-validate to ≤ 10⁻³ on the built-in Qi-Wu-Zhang model. Quasicrystal mosaics are supported via an on-site cosine modulation (`chern_kpm_cn_modulation`) following Antão et al. (2026).

### 4.4 Momentum-space topology (`src/algorithms/quantum_geometry/`)

This module implements the Fukui-Hatsugai-Suzuki discretized Chern number and Berry-curvature grid, the Fubini-Study metric via finite differences, Wilson loops on user-supplied 2D paths, and the 1D SSH winding number. Built-in models include QWZ, Haldane (honeycomb, Peierls phase), and SSH. The integer-quantized link-variable method is gauge-invariant and yields exact integers on 32×32 grids across the phase-diagram tests.

### 4.5 Quantum Volume (`src/applications/quantum_volume.{c,h}`)

The Quantum Volume module implements the IBM Quantum Volume protocol of Cross et al. (2019), using Haar-random SU(4) layers via the Mezzadri (2007) construction, Fisher-Yates permutations between layers, exact heavy-output probability (HOP) from the full state vector, and a normal-approximation confidence interval. Widths 3..10 pass with mean HOP converging to the Porter-Thomas asymptote `(1 + ln 2)/2 ≈ 0.847`.

### 4.6 Gate-fusion DAG (`src/optimization/fusion/`)

Single-qubit run-length fusion collapses consecutive 1Q gates on the same qubit into a single 2×2 matrix and flushes the accumulator when a 2Q gate touches that qubit. Single-host measurements on hardware-efficient VQE/QAOA layers show speedups of 2.18× at n=16 and 1.43× at n=20. Two-qubit block fusion and commutation-aware reordering are planned for 0.3.

### 4.7 Tensor networks (`src/algorithms/tensor_network/`)

The tensor-network module provides MPS and MPO data structures, 2-site DMRG with subspace expansion and noise decay, TDVP (Haegeman et al. 2011, 2016), 2D MPOs, square, triangular, and honeycomb lattice utilities, and skyrmion braiding primitives. Adaptive-bond TDVP, split-CTMRG, belief-propagation plus cluster contraction, and isoTNS are queued for 0.3.

#### Clifford-Assisted MPS (CA-MPS, `ca_mps.{c,h}`, since 0.2.1)

CA-MPS uses the hybrid state representation @f$\lvert\psi\rangle = D\lvert\phi\rangle@f$, combining the Aaronson-Gottesman tableau backend (`backends/clifford/`) with an MPS factor. Clifford gates update only the tableau (O(n) bit operations, no MPS cost), whereas non-Clifford gates push the Clifford-conjugated Pauli rotation into the MPS factor. On a random Clifford circuit at N=12 (`bench_ca_mps`, single-host measurement), CA-MPS achieves a 64x bond-dimension advantage and ~22 000x speedup over plain MPS. The full design, gate-application rules, expectation formulas, and the 2D extension (CA-PEPS, scaffolded in v0.2.1 with gate logic in v0.3) are documented in `docs/research/ca_mps.md`.

#### Variational-D ground-state search (`ca_mps_var_d.{c,h}`, since 0.2.1)

Variational-D extends CA-MPS from circuit simulation to ground-state search by alternating two updates:

1. **|phi>-update:** Imaginary-time Trotter sweep over the Pauli sum, with each non-Clifford rotation conjugated through @f$D@f$ before pushing into @f$\lvert\phi\rangle@f$.
2. **D-update:** Greedy local-Clifford search on @f$\langle\phi\rvert D^\dagger H D\lvert\phi\rangle@f$, evaluating single-qubit (`H`, `S`, `S^\dagger`) and optional two-qubit (`CNOT`, `CZ`, `SWAP`) candidates together with 2-gate composite moves to escape 1-gate local minima.

The warmstart enum (`ca_mps_warmstart_t`) initializes @f$D@f$ in a chosen basin: `IDENTITY`, `H_ALL`, `DUAL_TFIM` (H_all plus a CNOT chain, the Kramers-Wannier dual basis), `FERRO_TFIM` (cat-state encoder), and `STABILIZER_SUBGROUP` (gauge-aware, described below). Validated examples cover TFIM, XXZ Heisenberg, and the kagome 12-site frustrated antiferromagnet under `examples/tensor_network/ca_mps_var_d_*`.

#### Gauge-aware warmstart (`ca_mps_var_d_stab_warmstart.{c,h}`, since 0.2.1)

This module applies Aaronson-Gottesman symplectic-Gauss-Jordan elimination to a Pauli tableau. Given a list of commuting Pauli generators @f$\{g_0, \ldots, g_{k-1}\}@f$ on n qubits, it emits an O(n^2)-gate Clifford circuit @f$D_S@f$ in O(k * n^2) tableau operations such that @f$D_S\lvert 0^n\rangle@f$ lies in the simultaneous +1 eigenspace of every @f$g_i@f$. It backs var-D's `STABILIZER_SUBGROUP` warmstart and also serves as a standalone primitive for stabilizer-coded problems such as lattice gauge theory Gauss-law projectors and surface, toric, color, or repetition codes.

#### 1+1D Z2 lattice gauge theory (`src/applications/hep/lattice_z2_1d.{c,h}`, since 0.2.1)

This Pauli-sum builder constructs the Schwinger-style 1D chain on `2N - 1` qubits (N matter sites and N - 1 links), including cluster-form matter hopping, electric-field terms on links, staggered fermion mass, and the Gauss-law penalty @f$\lambda \sum_x (I - G_x)@f$. Companion operators are `z2_lgt_1d_gauss_law_pauli` (interior @f$G_x@f$) and `z2_lgt_1d_wilson_line_pauli`; see `examples/hep/z2_gauge_var_d.c` for a demonstration and `docs/research/var_d_lattice_gauge_theory.md` for the mathematical derivation.

#### CA-PEPS (`ca_peps.{c,h}`, scaffold since 0.2.1)

This module provides the public-API scaffold for the 2D extension of CA-MPS with stable symbols; gate-application and 2D contraction logic land in v0.3, and a smoke test resides in `tests/unit/test_ca_peps.c`.

#### Decomposition kernels (`tensor.c`)

`tensor_qr` and `tensor_svd` route through LAPACK on tier-1 platforms (Accelerate, OpenBLAS, CLAPACK). On the no-LAPACK fallback path (Windows clang-cl without OpenBLAS), `tensor_qr` executes an in-tree Householder QR and `tensor_svd` executes a one-sided Jacobi SVD; both match LAPACK to machine precision for every shape including m<n, as verified by `test_ca_mps_vs_sv` and `test_mpo_kpm` under `-DQSIM_FORCE_QR_FALLBACK=1` and `-DQSIM_FORCE_SVD_FALLBACK=1`.

### 4.8 Quantum RNG (`src/applications/qrng*`)

The v3 engine supports three modes: direct (quantum simulation of a Hadamard cascade), Grover-biased, and Bell-verified (a continuous CHSH monitor rejects epochs where the measured @f$S@f$ falls below threshold). The hardware-entropy layer (`hardware_entropy.c`) reads from RDSEED, `/dev/urandom`, or `SecRandomCopyBytes`. Output is post-processed through a Toeplitz extractor; a fast subset of NIST SP 800-22 runs in CI, and the full 15-test battery is available offline.

### 4.9 Stable ABI (`src/applications/moonlab_export.h`)

The stable export header defines the committed `dlsym` surface for downstream consumers and is versioned independently of the package (ABI 0.4.0 at package 1.1.0). Exported symbols are grouped by module:
- Core: `moonlab_abi_version` (feature probe), `moonlab_qrng_bytes`
- Topology: `moonlab_qwz_chern` (integer Chern of QWZ via FHS)
- ML-KEM (FIPS 203): keygen/encaps/decaps for 512/768/1024 and size macros
- Clifford-assisted MPS: `moonlab_ca_mps_*` lifecycle, gates, observables
- Variational-D: `moonlab_ca_mps_var_d_run`/`_v2`, gauge warmstart
- DMRG scalar drivers: `moonlab_dmrg_tfim_energy`, `_heisenberg_energy`
- Z2 LGT: `moonlab_z2_lgt_1d_build`, `_gauss_law`
- Adaptive-bond TDVP: `moonlab_tdvp_*` engine lifecycle and history
- VQE exact gradient (ABI 0.4.0): `moonlab_vqe_gradient` (adjoint or parameter-shift dispatch, without finite differences)
- Diagnostics: `moonlab_status_string`

Minor ABI-version bumps accompany new symbols, whereas existing symbols remain name-and-signature frozen across all 0.x releases and semantic changes are introduced under `_v2` suffixes. `tests/abi/test_moonlab_export_abi.c` opens the library with `dlopen` and functionally tests every entry in the same manner used by QGTL, libirrep, and SbNN.

## 5. Language Bindings

### 5.1 Python (`bindings/python/moonlab/`)

The Python binding uses pure `ctypes` against `libquantumsim.dylib/.so`. It provides `core` (`QuantumState`, `Gates`, `Measurement`, `QuantumError`), `algorithms` (`VQE`, `QAOA`, `Grover`, `BellTest`; a defensive import guard is retained, and the module imports cleanly on a full build), `clifford`, `benchmarks` (`quantum_volume`), `topology` (`ChernKPM`, `qwz_chern`, `berry_grid_qwz`, `berry_grid_haldane`, `ssh_winding`), and the experimental `ml` and `torch_layer` modules.

### 5.2 Rust (`bindings/rust/moonlab/` + `moonlab-sys/`)

`moonlab-sys` is the `bindgen` FFI crate, with an allowlist covering 218+ public C symbols including the 0.2 topology, Clifford, QV, and fusion surfaces. `moonlab` is the safe wrapper crate providing `QuantumState` with RAII and method chaining, `FeynmanDiagram`, and the `topology` module (`qwz_chern`, `ssh_winding`, `ChernKpm`).

### 5.3 JavaScript / WebGPU (`bindings/javascript/`)

The JavaScript binding provides a TypeScript API over an Emscripten WASM build of the C core (`QuantumState`, `Circuit`, and tensor-network helpers) together with WebGPU compute-backend scaffolding (Phase 3 of `webgpuplan.md` in progress). At this baseline, the 0.2 topology and Clifford surfaces are not yet exposed in JavaScript.

## 6. Build and Test Infrastructure

CMake drives the build and reads `VERSION.txt` at configure time; `VERSION.txt` accepts a pre-release suffix (`-dev`, `-rc1`) to keep Cargo, npm, and PyPI versions synchronized.

`ctest --test-dir build` runs the full regression suite (52 targets at the time of this writing, spanning unit tests, ABI smoke tests, language-binding smoke tests, and fast example runners). Slow benchmarks live in `tests/performance/` and are built without auto-registration so that CI remains under 10 minutes on a laptop.

The audit memory note (`memory/project_broken_subsystems_v012.md`) enumerates known unfixed issues in the tree and is updated alongside `CHANGELOG.md`.

## 7. References

### Stabilizer formalism & Clifford simulation

- S. Aaronson and D. Gottesman, "Improved simulation of stabilizer
  circuits", Phys. Rev. A 70, 052328 (2004), arXiv:quant-ph/0406196.
- D. Gottesman, "Stabilizer Codes and Quantum Error Correction",
  Caltech PhD thesis (1997), arXiv:quant-ph/9705052.
- D. Gottesman, "The Heisenberg Representation of Quantum Computers",
  arXiv:quant-ph/9807006.
- C. Gidney, "Stim: a fast stabilizer circuit simulator",
  Quantum 5, 497 (2021), arXiv:2103.02202.

### Surface code & fault tolerance

- A. Yu. Kitaev, "Fault-tolerant quantum computation by anyons",
  Ann. Phys. 303, 2 (2003), arXiv:quant-ph/9707021.
- A. G. Fowler, M. Mariantoni, J. M. Martinis and A. N. Cleland,
  "Surface codes: Towards practical large-scale quantum computation",
  Phys. Rev. A 86, 032324 (2012), arXiv:1208.0928.

### Topology (real-space & momentum-space)

- R. Bianco and R. Resta, "Mapping topological order in coordinate
  space", Phys. Rev. B 84, 241106(R) (2011), arXiv:1111.5697.
- T. V. C. Antão, Y. Sun, A. O. Fumega and J. L. Lado,
  "Tensor Network Method for Real-Space Topology in Quasicrystal
  Chern Mosaics", Phys. Rev. Lett. 136, 156601 (2026),
  doi:10.1103/hhdf-xpwg.
- T. Fukui, Y. Hatsugai and H. Suzuki, "Chern numbers in discretized
  Brillouin zone", J. Phys. Soc. Jpn. 74, 1674 (2005),
  arXiv:cond-mat/0503172.
- A. Weisse, G. Wellein, A. Alvermann and H. Fehske,
  "The kernel polynomial method", Rev. Mod. Phys. 78, 275 (2006),
  arXiv:cond-mat/0504627.
- N. J. Higham, "Functions of Matrices: Theory and Computation",
  SIAM (2008).

### Quantum geometry

- J. P. Provost and G. Vallee, "Riemannian structure on manifolds of
  quantum states", Commun. Math. Phys. 76, 289 (1980),
  doi:10.1007/BF02193559.
- M. V. Berry, "Quantal phase factors accompanying adiabatic changes",
  Proc. R. Soc. Lond. A 392, 45 (1984), doi:10.1098/rspa.1984.0023.
- J. Zak, "Berry's phase for energy bands in solids",
  Phys. Rev. Lett. 62, 2747 (1989),
  doi:10.1103/PhysRevLett.62.2747.

### Models

- F. D. M. Haldane, "Model for a quantum Hall effect without Landau
  levels", Phys. Rev. Lett. 61, 2015 (1988),
  doi:10.1103/PhysRevLett.61.2015.
- X.-L. Qi, Y.-S. Wu and S.-C. Zhang, "Topological quantization of
  the spin Hall effect", Phys. Rev. B 74, 085308 (2006),
  arXiv:cond-mat/0505308.
- W. P. Su, J. R. Schrieffer and A. J. Heeger, "Solitons in
  polyacetylene", Phys. Rev. Lett. 42, 1698 (1979),
  doi:10.1103/PhysRevLett.42.1698.
- A. Yu. Kitaev, "Unpaired Majorana fermions in quantum wires",
  Phys.-Usp. 44, 131 (2001), arXiv:cond-mat/0010440.

### Variational algorithms

- E. Farhi, J. Goldstone, S. Gutmann, "A Quantum Approximate
  Optimization Algorithm", arXiv:1411.4028 (2014).
- R. Cleve, A. Ekert, C. Macchiavello and M. Mosca, "Quantum
  algorithms revisited", Proc. R. Soc. Lond. A 454, 339 (1998),
  arXiv:quant-ph/9708016.

### Tensor networks

- J. Haegeman, J. I. Cirac, T. J. Osborne, I. Pižorn, H. Verschelde
  and F. Verstraete, "Time-dependent variational principle for
  quantum lattices", Phys. Rev. Lett. 107, 070601 (2011),
  arXiv:1103.0936.
- J. Haegeman, C. Lubich, I. Oseledets, B. Vandereycken and
  F. Verstraete, "Unifying time evolution and optimization with
  matrix product states", Phys. Rev. B 94, 165116 (2016),
  arXiv:1408.5056.

### Benchmarks

- A. W. Cross, L. S. Bishop, S. Sheldon, P. D. Nation and J. M.
  Gambetta, "Validating quantum computers using randomized model
  circuits", Phys. Rev. A 100, 032328 (2019), arXiv:1811.12926.
- F. Mezzadri, "How to generate random matrices from the classical
  compact groups", Notices of the AMS 54, 592 (2007),
  arXiv:math-ph/0609050.
- T. Häner and D. S. Steiger, "0.5 Petabyte Simulation of a 45-Qubit
  Quantum Circuit", SC17 (2017), arXiv:1704.01127.
- Y. Suzuki et al., "Qulacs: a fast and versatile quantum circuit
  simulator for research purpose", Quantum 5, 559 (2021),
  arXiv:2011.13524.

All references above were verified against live arXiv / DOI sources
during the 2026-04-18 audit. Future additions should carry the same
verification bar.
