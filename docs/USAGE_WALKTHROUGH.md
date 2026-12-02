# Moonlab Usage Walkthrough by Subsystem (C, Python, Rust, JavaScript)

This subsystem-by-subsystem walkthrough was carried in the repository README through v1.2.1 and moved here
on 2026-10-03 so the README remains a concise map. Every C API named in a code fence below is checked
against `src` by `scripts/check_docs_apis.sh`. Numbers quoted here are single-host measurements; see
[CURRENT_LIMITATIONS.md](CURRENT_LIMITATIONS.md). For release-by-release context, see [RELEASE_HIGHLIGHTS.md](RELEASE_HIGHLIGHTS.md).

## Contents

- [Capability highlights](#capability-highlights)
- [Quick start](#quick-start)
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
- [Project Structure](#project-structure)
- [References](#references)

## Capability highlights

| Capability | Description |
|------------|-------------|
| **State Vector Engine** | Up to 32 qubits with AMX-aligned buffers and runtime-dispatched SIMD (AVX-512 / AVX2 / NEON / SVE and Apple Accelerate). |
| **Tensor Networks** | MPS, DMRG (2-site with subspace expansion), TDVP, MPO-2D, and lattice-2D. Real-space topology via MPO Chebyshev-KPM computes the local Chern marker on generic 2D models to machine precision relative to a dense reference. |
| **Clifford-Assisted MPS** | Hybrid $|\psi\rangle = D|\phi\rangle$ representation (`src/algorithms/tensor_network/ca_mps.h`) that stores the Clifford part as an O(n) tableau and the non-Clifford residual as an MPS, yielding a 64× bond-dimension advantage and 13884× speedup over plain MPS on stabilizer circuits at n=12 (single-host measurement, not a portable guarantee). Variational-D ground-state search (`src/algorithms/tensor_network/ca_mps_var_d.h`) alternates a greedy local-Clifford D-update with imaginary-time evolution on $|\phi\rangle$, with TFIM/XXZ/kagome AFM oracles included in `examples/tensor_network/ca_mps_var_d_heisenberg.c`, `examples/tensor_network/ca_mps_var_d_kagome12.c`, and `examples/tensor_network/ca_mps_var_d_vs_plain_dmrg.c`. CA-PEPS (`src/algorithms/tensor_network/ca_peps.h`) implements a 1D row-major MPS wrapper over CA-MPS for square lattices rather than a native 2D PEPS tensor contraction. |
| **Gauge-Aware Warmstart** | Aaronson-Gottesman symplectic-Gauss-Jordan Clifford builder (`src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.h`) that takes any list of commuting Pauli generators on n qubits (LGT Gauss-law operators, surface/toric-code stabilizers, repetition-code stabilizers) and emits an $O(n^2)$-gate Clifford placing $|0^n\rangle$ in the simultaneous +1 eigenspace. The first high-energy physics (HEP) application is 1+1D Z2 lattice gauge theory (`src/applications/hep/lattice_z2_1d.h` and `examples/hep/z2_gauge_var_d.c`). |
| **Clifford Backend** | Aaronson-Gottesman tableau simulator with O(n) gates and O(n²) measurement, executing a 3200-qubit GHZ circuit and all-qubit measurement in ~100 ms (single-host measurement). |
| **Chemistry / VQE** | Jordan-Wigner, UCCSD and hardware-efficient ansatz, and H₂/LiH/H₂O Pauli Hamiltonians. Native reverse-mode autograd (CRX/CRY/CRZ and all standard rotations); `vqe_compute_gradient` uses the adjoint method for hardware-efficient ansatz (HEA) noise-free paths, achieving approximately 5× speedup over parameter-shift on 12 parameters with linear scaling beyond 100 parameters. |
| **Quantum Algorithms** | Grover, VQE, QAOA, QPE, CHSH, Mermin, and Mermin-Klyshko Bell tests, and Shor-ECDLP resource estimator (Gidney/Drake/Boneh 2026). |
| **Error Mitigation** | Zero-noise extrapolation (linear / Richardson / exponential) and probabilistic error cancellation (PEC) primitives. |
| **Measurement** | Projective, POVM (with Kraus-completeness verification), weak-Z measurement with tunable strength, partial, and non-collapsing expectations. |
| **Entanglement Metrics** | Von Neumann entropy, Rényi-α, concurrence, negativity, mutual information I(A:B), and Schmidt decomposition. |
| **Post-Quantum Cryptography** | FIPS 202 SHA-3 and SHAKE (all KATs pass), FIPS 203 ML-KEM 512 / 768 / 1024 with Fujisaki-Okamoto and implicit rejection, and QRNG-sourced keygen and encapsulate wrappers. |
| **Quantum RNG** | Thread-safe conditioned hybrid RNG combining continuously health-tested hardware/OS entropy, fail-closed simulated Bell epochs, SHAKE256 conditioning, live assurance status, and Pironio-bound and Toeplitz research primitives. |
| **Noise Models** | Depolarizing, amplitude damping, phase damping, bit/phase-flip, thermal relaxation, composite, convex-mixture, and correlated two-qubit Pauli channels. |
| **GPU Acceleration** | Native CUDA state-vector backend (x86-64 NVIDIA and Jetson), Metal compute kernels on macOS (Hadamard / CNOT / probability reduction), and a scaffolded WebGPU backend. |
| **Distributed State Vector** | Bounded MPI and CUDA sharding beyond 32 qubits in which remote one- and two-qubit gates, CNOT, and distributed X/Y expectations exchange fixed-size chunks, release-gated by an N=33 four-rank, two-host fleet proof. |
| **Multi-Language** | C core with Python (ctypes), Rust, and JavaScript bindings (`bindings/python/moonlab/core.py`, `bindings/rust/moonlab/src/lib.rs`, `bindings/javascript/packages/core/src/quantum-state.ts`). Python exposes quantum and cryptographic primitives with over 450 pytest test functions. |

## Quick start

MoonLab is published to the standard registries through the following package-manager
commands:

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

Homebrew 6 requires trusting third-party taps before it will load their
formulae, so running `brew trust tsotchke/moonlab` once before the first
installation is required; on Homebrew versions that predate the trust subcommand,
skip that step (`docs/getting-started.md`). Tap and trust are one-time
commands. Formula updates are performed by the release workflow only after
building and testing the formula from source.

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

See [docs/WINDOWS.md](WINDOWS.md) for ARM64 and release-package usage.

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

The legacy Makefile path (make all / make test) still works for a
subset of targets, but the `CMakeLists.txt` build is the source of truth for CI,
warnings discipline, sanitizer builds, installation, and all new language
bindings.

### Minimal Bell-State Program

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

The state-vector engine maintains the full complex amplitude array for exact quantum simulation.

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

Tensor-network methods provide polynomial-scaling simulation for systems beyond dense state-vector memory limits.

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

In the hybrid representation $|\psi\rangle = C|\phi\rangle$ (`src/algorithms/tensor_network/ca_mps.h`),
$C$ is a Clifford unitary tracked by the Aaronson-Gottesman tableau and
$|\phi\rangle$ is an MPS. Clifford gates update only the tableau (O(n) bit
operations), whereas non-Clifford gates push Pauli-string rotations into the MPS factor. For
stabilizer-state-like circuits, CA-MPS uses a bond dimension of 1 regardless of
qubit count, yielding up to 64x bond-dimension reduction and 13884x speedup over plain
MPS at n=12 in single-host measurements (see `tests/performance/bench_ca_mps.c`).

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

CA-MPS also serves as a ground-state-search representation of the form $|\psi_{\text{GS}}\rangle \approx D|\phi\rangle$,
where $D$ is a Clifford basis transform chosen to absorb the
stabilizer-rich entanglement of the target Hamiltonian, leaving $|\phi\rangle$
as a low-entanglement MPS. `moonlab_ca_mps_optimize_var_d_alternating`
(`src/algorithms/tensor_network/ca_mps_var_d.h`) implements this alternating
optimization, combining greedy local-Clifford D-updates with imaginary-time $|\phi\rangle$
evolution.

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

Warmstart options in `src/algorithms/tensor_network/ca_mps_var_d.h` bias the
greedy search toward known-productive Clifford basins:
- `CA_MPS_WARMSTART_IDENTITY`: D starts at I.
- `CA_MPS_WARMSTART_H_ALL`: product of H on every qubit.
- `CA_MPS_WARMSTART_DUAL_TFIM`: H_all followed by a CNOT chain (Kramers-Wannier dual basis).
- `CA_MPS_WARMSTART_FERRO_TFIM`: H followed by a CNOT chain (cat-state encoder).
- `CA_MPS_WARMSTART_STABILIZER_SUBGROUP`: gauge-aware stabilizer-subgroup warmstart (described below).

Validated workloads include 1D TFIM, 1D XXZ Heisenberg
(`examples/tensor_network/ca_mps_var_d_heisenberg.c`), kagome 12-site
frustrated AFM (`examples/tensor_network/ca_mps_var_d_kagome12.c`), and
comparison against plain DMRG (`examples/tensor_network/ca_mps_var_d_vs_plain_dmrg.c`).

### Gauge-aware stabilizer-subgroup warmstart

For Hamiltonians whose physical sector is the +1 eigenspace of a
commuting set of Pauli generators (lattice gauge theory Gauss-law
operators, surface/toric/repetition-code stabilizers, any abelian
symmetry projector), the warmstart Clifford $D_S$ can be built
exactly via Aaronson-Gottesman symplectic Gauss-Jordan
(`src/algorithms/tensor_network/ca_mps_var_d_stab_warmstart.h`).  $D_S|0^n\rangle$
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

The first HEP application targets 1+1D Z2 lattice gauge theory.
`src/applications/hep/lattice_z2_1d.h` and `src/applications/hep/lattice_z2_1d.c`
build the matter and gauge-link Pauli sum, and `examples/hep/z2_gauge_var_d.c` runs the
full var-D pipeline with the gauge-aware warmstart. The mathematical formulation is documented in
`docs/research/var_d_lattice_gauge_theory.md`.

### CA-PEPS (2D)

`src/algorithms/tensor_network/ca_peps.h` and
`src/algorithms/tensor_network/ca_peps.c` provide a 2D-indexed wrapper over
CA-MPS via a 1D row-major MPS embedding over $L_x \times L_y$ qubits (rather
than a native 4-index 2D PEPS tensor contraction).
Clifford gates (H, S, Sdag, X, Y, Z, CNOT, CZ) update the tableau
in place, whereas non-Clifford rotations and the T family push into the
inner MPS factor in the same manner as CA-MPS. Validation in
`tests/unit/test_ca_peps.c` (CTest target `unit_ca_peps`) runs a mixed Clifford
and rotation circuit on a 3x3 lattice through both `moonlab_ca_peps_create`
(via the CA-PEPS gate API in `src/algorithms/tensor_network/ca_peps.h`) and the
equivalent CA-MPS linear index, verifying that every Pauli-string
expectation agrees to within 1e-10.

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

Optimizers in `src/algorithms/vqe.h` include `VQE_OPTIMIZER_COBYLA`,
`VQE_OPTIMIZER_LBFGS`, `VQE_OPTIMIZER_ADAM`, `VQE_OPTIMIZER_GRADIENT_DESCENT`, and
`VQE_OPTIMIZER_QNG` (quantum natural gradient, which preconditions the
parameter-shift gradient by the regularized Fubini-Study metric from
`vqe_compute_qgt` and `vqe_natural_gradient_direction`).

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

Braiding implements a faithful unitary representation of the Artin braid group on the
fusion-path basis. Every property below is asserted by `unit_topological`:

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

`anyon_system_su2k` (`src/algorithms/topological/topological.h`) with $k = 2$
is the Ising model. Calling `anyon_system_su2k` with $k = 3$ returns the
four-charge SU(2)_3 model rather than Fibonacci; Fibonacci is its
even-integer-spin subcategory and has its own constructor
(`anyon_system_fibonacci`).

**Exact and approximate compilation.** Ising braiding generates a finite group
(the Clifford group), so every Clifford gate is compiled exactly, whereas T is reported
unreachable (`src/algorithms/topological/topological.h`).
Fibonacci braiding generates a countable dense subgroup of PSU(2), so
$R_z(m\pi/5)$ (including Z) is exact and H, X, and T provably are not, because every
Fibonacci braid word has the form
$\begin{bmatrix} p & \varphi^{-1/2} r \\ \varphi^{-1/2} s & t \end{bmatrix}$
with $p,r,s,t \in \mathbb{Q}(\zeta_5)$, and each of those three targets
contradicts that form. See `MATH.md` for the proofs. Those three gates are compiled
instead to any $\varepsilon$ requested by the caller.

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

A separate Clifford-tableau-backed variant (the surface_code_clifford_t handle
created by `surface_code_clifford_create` in `src/algorithms/topological/topological.h`)
simulates the same protocol in O(n) per gate via the Aaronson-Gottesman
tableau and scales to distance 15+ where the dense surface_code_t above is
capped near distance 5 by state-vector memory.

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

### Theory

Magnetic skyrmions are topologically protected structures that can encode quantum information through real-time braiding dynamics, following [Psaroudaki & Panagopoulos, Phys. Rev. Lett. 127, 067201 (2021)].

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

The lower-level geometry path (`molecule_h2` returning a molecule_t pointer
passed to `molecular_hamiltonian_create` and `molecular_to_qubit_hamiltonian`
in `src/algorithms/chemistry/chemistry.h`) builds the same Hamiltonian from
Cartesian atom coordinates for callers who need custom geometries rather than
the pinned equilibrium bond length.

## Many-Body Localization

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

Moonlab v0.2 includes a reference implementation of FIPS 202 (SHA-3,
SHAKE) and FIPS 203 (ML-KEM, the NIST-standardized
module-lattice-based key encapsulation mechanism). Convenience wrappers obtain seeds from the
health-tested, Bell-gated, SHAKE256-conditioned `moonlab_qrng_bytes` path.
Regulated deployments can instead use the explicit-seed APIs with an approved
DRBG at their validated module boundary. Three parameter sets are
available: ML-KEM-512 (NIST Category 1), ML-KEM-768 (recommended
default), and ML-KEM-1024 (Category 5).

```c
#include <moonlab/moonlab_export.h>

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

All NIST FIPS 202 known-answer vectors pass byte-for-byte (SHA-3 224 /
256 / 384 / 512, SHAKE128, SHAKE256 including split-squeeze). ML-KEM
conformance is validated at two tiers: a self-regression KAT (12
SHA3-256 fingerprints of every artifact at fixed (d, z, m) seeds,
across all three parameter sets) and a NIST-seeded KAT that drives
the in-tree AES-256 SP 800-90A CTR_DRBG from the published NIST
count=0 seed through KeyGen and Encaps. A FIPS 203 reviewer can hash
the official PQCkemKAT `.rsp` artifacts with SHA3-256 and compare them to
the pinned fingerprints, where a match establishes conformance.

**Security posture.** This reference implementation is constant-time
on standard CPUs, is not FIPS-140-certified, and is not hardened for
adversarial side-channel environments. It is suitable for learning,
for integrating the QRNG source into a PQC workflow, and for research
on quantum-safe primitives. For FIPS-certified production cryptography,
integrate with BoringSSL or OpenSSL EVP; the QRNG seed path still
applies.

See `examples/applications/pqc_qrng_demo.c` for a ~100-line
end-to-end demo and `docs/security/pqc.md` for the threat model.
Experimental Tier-2 prototypes in `src/crypto/pqc_suite.h`
(ML-DSA, SLH-DSA, FN-DSA, HQC) are not KAT-verified or FIPS-compliant and
must not be used in security-sensitive paths (unlike Tier-1 FIPS 202 and
FIPS 203 ML-KEM in `src/crypto/mlkem/mlkem.h`).

## Error Mitigation

The error-mitigation subsystem (`src/mitigation/zne.h` and
`src/mitigation/primitive_mitigation.h`) provides two standard
techniques for noisy intermediate-scale quantum (NISQ) circuits:

```c
#include <quantumsim/mitigation/zne.h>

// Suppose fn(lambda, ctx) runs the circuit with noise scaled by lambda
// and returns the measured <O>.
double scales[] = { 1.0, 1.5, 2.0, 3.0 };
double sd = 0.0;
double E_mitigated = zne_mitigate(fn, ctx, scales, 4,
                                   ZNE_EXPONENTIAL, &sd);
```

The ZNE module (`src/mitigation/zne.h`) provides linear (ordinary least-squares intercept fit),
Richardson (exact Lagrange interpolation at lambda = 0, with zero residual on
polynomials of degree <= n-1), and exponential (fitting $E = a + b \exp(-c \lambda)$,
which recovers depolarized $\langle Z\rangle$ to 1e-13 in the integration test) estimators.

Probabilistic error cancellation primitives (`pec_one_norm_cost`,
`pec_sample_index`, `pec_aggregate`) provide the Monte-Carlo
machinery for caller-supplied quasi-probability decompositions of
inverse noise channels.

## Additional Included Surfaces

The following modules are included in the repository without a dedicated walkthrough in the sections above:

- **`bindings/javascript/packages/algorithms/src/index.ts`** (npm
  `@tsotchkecorp/moonlab-algorithms`): a browser-friendly package built on
  the WASM state vector (`bindings/javascript/packages/core/src/quantum-state.ts`).
  It provides a `Grover` class (WASM-backed amplitude amplification, up to 26 qubits)
  and an H2-only `VQE` class that runs a classical grid-search and refinement
  optimizer over a closed-form single-parameter H2 UCCSD ansatz; it does
  not call into the WASM state vector and does not implement QAOA.
- **`bindings/javascript/packages/viz/src/index.ts`** (npm
  `@tsotchkecorp/moonlab-viz`): Canvas 2D and WebGL 3D quantum-state
  visualizations (`BlochSphere`, `AmplitudeBars`, `CircuitDiagram`) usable
  standalone, independent of the React/Vue framework bindings.
- **`bindings/python/moonlab/ml.py`** (Python): quantum feature maps (angle /
  amplitude / IQP encoding), a `QuantumKernel` and `QSVM` classifier, and a
  `QuantumPCA` dimensionality reducer built on the state-vector primitives.
  Gradients do **not** flow back through these quantum operations (the state is
  evolved imperatively and results are detached); use
  `bindings/python/moonlab/torch_layer.py` for a trainable quantum layer.
- **`bindings/python/moonlab/torch_layer.py`** (Python): `QuantumLayer` and
  `QuantumConv1D` PyTorch modules trained via the exact parameter-shift rule
  (`ParameterShiftGradient`), documented above under VQE/PyTorch.
- **`bindings/python/moonlab/diff.py`** (Python): `DiffCircuit`, a native
  reverse-mode autograd circuit builder mirroring
  `src/algorithms/diff/differentiable.h`, so Python callers obtain adjoint
  gradients (`backward_pauli_sum`) without a PyTorch dependency.
- **`bindings/rust/moonlab/src/feynman.rs`** (Rust): `FeynmanDiagram` and
  `ParticleType` renderer that emits ASCII, SVG, and LaTeX/TikZ-Feynman
  diagrams for QFT processes
  (fermion/antifermion/photon/gluon/W/Z/Higgs/ghost/graviton lines),
  independent of the quantum-simulation surface.
- **`examples/applications/qgt_qec_node.c`**: a demonstration connecting
  the quantum geometric tensor to topological error correction, showing that on
  the Qi-Wu-Zhang Chern insulator, the Fubini-Study metric divergence at
  the Dirac-node gap closing and the Chern-number jump share the same
  epsilon^2 = 0 nilpotency that makes a surface-code stabilizer chain
  complex (d1 . d2 = 0) well-defined.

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

`QuantumConv1D` (`bindings/python/moonlab/torch_layer.py`) is a quantum kernel
applied to sliding windows of a 1D input, the quantum analogue of PyTorch's
nn.Conv1d.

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

`useQuantumState` (`bindings/javascript/packages/react/src/index.ts`) returns
state, loading, error, amplitudes, probabilities, numQubits, initialize, reset,
applyGate, measure, measureAll, refresh, and dispose; circuit state
(add/undo/export gates) is a separate hook, `useCircuit`.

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


## Performance

The numbers historically quoted here (GPU speedups, MPI scaling, DMRG
wall-clocks) pre-date any reproducible harness that exercises the
full pipeline on a single host configuration, so they have been
retired in favor of the reproducible benchmark suites in
`docs/benchmarks/README.md` and `docs/release/README.md`.

The build includes the following runnable micro-benchmarks:

```bash
./build/bench_state_operations          # dense SV gate throughput
./build/bench_tensor_networks           # MPS / DMRG micro-probes
./build/grover_parallel_benchmark       # Grover scaling across cores
./build/phase3_phase4_benchmark         # Metal kernel sanity
```

Use those binaries to measure your own hardware. A comparative
regression harness against Qiskit-Aer / Qulacs / cuStateVec is
tracked for 0.2.

### Distributed (MPI)

State-vector sharding across MPI ranks is implemented in
`src/distributed/distributed_gates.h` and `src/distributed/distributed_gates.c`, where
`dist_gate_1q`, `dist_hadamard`, `dist_pauli_x`, `dist_pauli_y`,
`dist_pauli_z`, `dist_cnot`, and related routines handle both local-partition and
cross-partition gates with the required `MPI_Sendrecv` exchange. The
`tests/unit/test_distributed_gates.c` harness (CTest target
distributed_gates) validates Bell and GHZ round-trips on `mpirun -np 2..4`.
Cross-rank scaling above N = 32 qubits (which exercises the distributed
buffer-size path fixed in v0.8.0) runs on dev hosts; see
`docs/benchmarks/mpi_scaling.md` for the published multi-rank measurements.

## Building

### Requirements

- **macOS**: 10.15+ on Intel; 11.0+ on Apple Silicon
- **Linux**: GCC 9+ with OpenMP
- **Windows**: Visual Studio 2022+ with CMake and the ClangCL toolset
- **Memory**: 8 GB minimum, 32 GB+ for large simulations

### Build Options

`CMakeLists.txt` is the canonical build system (since 0.1.2). Useful options:

| Option | Default | Effect |
|---|---|---|
| `-DCMAKE_BUILD_TYPE=Release\|Debug\|RelWithDebInfo` | `Release` | Standard CMake build type |
| `-DQSIM_ENABLE_METAL=ON` | `ON` on macOS | Metal GPU backend |
| `-DQSIM_ENABLE_MPI=ON` | `OFF` | MPI distributed computing (OpenMPI) |
| `-DQSIM_ENABLE_OPENMP=ON` | `ON` | OpenMP multi-core |
| `-DQSIM_WERROR=ON` | `ON` | Treat warnings as errors with pedantic and deprecated-declaration warnings demoted (libomp + CLAPACK externalities, `CMakeLists.txt`) |
| `-DQSIM_ENABLE_SANITIZERS=ON` | `OFF` | AddressSanitizer + UndefinedBehaviorSanitizer |
| `-DQSIM_ENABLE_AVX512=ON` / `AVX2` / `NEON` / `SVE` | `ON` if available | SIMD path toggles |
| `-DQSIM_BUILD_TESTS=ON` | `ON` | CTest targets |
| `-DQSIM_BUILD_EXAMPLES=ON` | `ON` | Example programs under examples (`CMakeLists.txt`) |
| `-DQSIM_BUILD_BENCHMARKS=ON` | `ON` | Benchmark targets under benchmarks (`CMakeLists.txt`) |

Legacy Makefile targets (make all and make test) still work for a subset of
the surface (`CMakeLists.txt` is the primary build).

### Dependencies

**Required**:
- C compiler (GCC/Clang on Unix; ClangCL on Windows)
- Threads implementation supplied by the platform toolchain

**Optional**:
- OpenMP (multi-core)
- Accelerate framework (macOS AMX)
- Metal (GPU, macOS)
- MPI (distributed)

**macOS OpenMP runtime** (`CMakeLists.txt`): installed `libquantumsim.dylib`
artifacts reference `@rpath/libomp.dylib` and carry only loader-relative rpath
entries, so the consuming process decides which OpenMP runtime satisfies the
reference. This prevents the duplicate-runtime abort (OMP: Error #15) when the
host application already bundles its own libomp (conda, PyTorch, or a different
LLVM).

The macOS release tarballs are self-contained (`CMakeLists.txt`), bundling
`lib/libomp.dylib` next to `lib/libquantumsim.dylib` so `@loader_path` resolves the
reference on a machine without Homebrew. The bundled copy keeps the install
name `@rpath/libomp.dylib`, which allows safe redistribution because dyld satisfies
an `@rpath` reference from the install name of an already-loaded image before
searching any rpath; a process that already holds an OpenMP runtime with
that install name therefore reuses it and never maps a second one, in either load order.
A uniquified (delocate-style) name would defeat that deduplication. The bundled
runtime is LLVM's, redistributed under Apache-2.0 WITH LLVM-exception; its
license text is included at `share/licenses/libomp/LICENSE.TXT`.

Other installation paths do not receive the bundled copy (`CMakeLists.txt`), because
`cmake --install` must not shadow a package manager's libomp. A consumer building
against a source installation therefore either places `libomp.dylib` next to
`libquantumsim.dylib`, adds libomp's directory to their link rpath
(`-Wl,-rpath,$(brew --prefix libomp)/lib`), or configures Moonlab with
`-DQSIM_EXTRA_RPATH` (`CMakeLists.txt`) pointing to the libomp lib directory to
pin a directory into the installed artifact. The Homebrew formula pins libomp's
opt path this way; build-tree binaries reference Homebrew libomp absolutely
and require none of it.

## Project Structure

```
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
