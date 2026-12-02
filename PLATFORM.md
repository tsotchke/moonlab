# Moonlab Platform Specification

**Original baseline:** 0.2.0-dev.
**Current release version:** 1.4.0.
**Status:** Prescriptive design contract. Roadmap statements below that name v0.3 represent historical targets rather than current release claims; for the released surface, consult `docs/README.md`, `docs/release/v1.2.1-release-notes.md`, and `CHANGELOG.md`.
**Owner:** tsotchke

## Current v1.2 posture

| Contract area | Released state in 1.2.1 |
|---|---|
| Compute representations | Dense state vector, MPS/MPO/DMRG/TDVP, MPDO, Clifford tableau, CA-MPS/CA-PEPS |
| Hardware lowering | Runtime CPU SIMD, Apple Metal, native CUDA on Tegra/discrete NVIDIA, optional OpenCL/Vulkan/cuQuantum |
| Distribution | Relocatable CMake packages for Linux, macOS, and Windows x64/ARM64; Debian and language-package workflows |
| Stable integration | C ABI 0.8.0 with hidden-visibility-safe exports, seeded SHOTS wire v1.1, annealing and quantum-geometry one-shots, opaque handles, and Python/Rust/JavaScript/WASM parity |
| QEC ecosystem | Stim circuit and detector-error-model interchange, verified Clifford lowering, Python QEC/Sinter adapters, and exact noise-marginal regression |
| Scale and operations | Bounded CUDA/MPI sharding, scheduler/control plane on POSIX, Docker/Helm deployment surfaces |

The original migration plan is retained below to preserve the design rationale, and its phase labels do not override the current-state documents. Unlike `ARCHITECTURE.md` (descriptive) and `AUDIT.md` (diagnostic), this specification is prescriptive and establishes the criteria against which commits are evaluated.

## 0. Mission

Moonlab provides the simulator and estimator substrate for real-space and momentum-space topology, quantum geometry, open and driven quantum systems, quantum error correction, quantum hardware design, and cryptanalytic resource estimation. It serves as the computational backend for QGTL, SbNN, and related research software, supporting both academic publication and commercial service layers.

The research objective is a substrate on which a physicist can move from a new equation to a converged simulation result in hours at previously unreachable system sizes. The engineering objective is competitive measured performance across each simulation regime alongside dedicated support for real-space topology, adaptive state representation, and differentiable physics.

Moonlab is designed as a quantum high-performance computing (HPC) library. Every substrate targets vectorized CPU kernels, GPU offload where parallelism permits, distributed execution where problem size demands it, and measured roofline efficiency on hot paths. Substrate #7 (§2.7) lowers substrate operations onto hardware and grounds these performance commitments in measured results.

## 1. Design Commitments

Every design decision in the repository must serve at least one of the following commitments:

1. **New physics first.** A substrate choice that makes a new calculation possible outranks a substrate choice that makes an existing one 2× faster.
2. **Measured performance.** Every performance-adjacent PR must include a benchmark justifying its claim, with the resulting metric tracked on the CI dashboard. Performance is a first-class requirement at every substrate; a substrate is complete only when it has (a) vectorized CPU kernels with a measured peak-FLOPs fraction, (b) a GPU path wherever the work is parallel enough, (c) a distributed execution path where problem size demands it, and (d) CI-tracked roofline metrics.
3. **Peer-review-grade rigor.** Source docstrings avoid marketing language, unbacked speedup claims, and untested status labels. Every numerical tolerance in a test has a justification in `MATH.md`.
4. **Reference-traceable citations.** Every non-trivial algorithmic choice cites a verified primary reference with a DOI or arXiv identifier.
5. **Opaque handles, flat arrays at the boundary.** No internal Moonlab type crosses the ABI. QGTL, SbNN, and third-party consumers bind through `moonlab_export.h` or `ctypes` without vendoring Moonlab internals.
6. **Platform-level reproducibility.** Every run emits a manifest sufficient to rerun it bit-exactly.
7. **One source of numerical truth.** The library maintains one eigensolver, one SVD, one complex type, one RNG cascade, and one error-handling convention. Multiple implementations are permitted for performance, whereas multiple semantics are not.
8. **Substrate before surface.** When adding a new module is easier than fixing the underlying substrate, the substrate is fixed first.

## 2. The Seven Substrates

Every Moonlab capability builds on seven core substrates targeted for first-class status in the v0.3 architecture: six define what the library computes, and substrate #7 (§2.7) defines where and how the computation executes.

### 2.1 Hamiltonian algebra (substrate #1)

A typed symbolic operator algebra represents each Hamiltonian through a `moonlab_op_t` tree of primitive operators (qubit Pauli, bosonic creation/annihilation, fermionic creation/annihilation, position, momentum, projector) combined by sum, scalar product, tensor product, or commutator. Logical circuits, device pulses, molecular Hamiltonians, lattice-field Hamiltonians, Floquet drives, and dissipators all live in this algebra.

**API sketch:**

```c
moonlab_op_t* moonlab_op_pauli(const char* pauli_string, size_t n);
moonlab_op_t* moonlab_op_number(size_t mode);
moonlab_op_t* moonlab_op_fermion_c(size_t mode, int dagger);
moonlab_op_t* moonlab_op_add(moonlab_op_t* a, moonlab_op_t* b);
moonlab_op_t* moonlab_op_mul(double complex z, moonlab_op_t* a);
moonlab_op_t* moonlab_op_commutator(moonlab_op_t* a, moonlab_op_t* b);
int           moonlab_op_normalise(moonlab_op_t* a);
void          moonlab_op_free(moonlab_op_t* a);
```

**Status today:** fragmented. Pauli-strings in VQE, MPO in DMRG,
stencil matvec in Chern-KPM, hardcoded matrices in tensor. Migrating
these to the unified algebra is a v0.3 item.

### 2.2 Representation abstraction (substrate #2)

A `moonlab_state_t` represents one of the following state formats:

- `STATE_DENSE_SV`: dense state vector (current default; ≤ 32 qubits)
- `STATE_MPS`: matrix product state
- `STATE_MPDO`: matrix-product density operator (for noise)
- `STATE_CLIFFORD`: Aaronson-Gottesman tableau
- `STATE_FREE_FERMION`: Gaussian fermionic state (BdG covariance)
- `STATE_BOSONIC_FOCK`: truncated Fock-space CV
- `STATE_TREE`: tree tensor network
- `STATE_NEURAL`: parameterized neural-network ansatz (RBM, CNN, transformer, FermiNet-class)

The dispatcher selects per operator based on (a) operator class (Clifford, Gaussian, local, generic), (b) current representation, (c) entanglement forecast, and (d) caller hint. States can migrate between representations on demand: Clifford → SV via magic-state injection; SV → MPS via iterative SVD; MPS → Free-fermion when the Jordan-Wigner image becomes Gaussian. Automatic dispatch across representations is the primary architectural distinction of this substrate.

**Status today:** Each representation exists individually, whereas the unifying `moonlab_state_t` handle is targeted for v0.3.

### 2.3 Time-evolution integrator (substrate #3)

`moonlab_evolve(state, H, dt, method)` with `method` selecting:

| Method | When |
|---|---|
| Trotter (1st, 2nd, 4th order) | short-range H, small dt |
| Krylov / Lanczos exp | arbitrary H, moderate dim |
| TDVP (1-site, 2-site) | MPS + H as MPO |
| Commutator-Free Magnus (4th, 6th) | strongly time-dependent drive |
| Quantum trajectory (stochastic SE) | Lindblad, large Hilbert |
| Lindblad master equation | direct density-matrix evolution |
| MPDO dissipative | MPS + Lindblad |
| CV truncated Wigner | continuous variable, semiclassical |

Caller writes physics; substrate picks the integrator consistent
with the state representation and the Hamiltonian type.

**Status today:** TDVP exists; Trotter exists; Krylov is buried in
DMRG's Lanczos. Lindblad, Magnus, trajectory, MPDO, truncated
Wigner are all missing. v0.3 item.

### 2.4 Measurement and tomography (substrate #4)

This substrate covers projective and POVM measurement, weak measurement, shadow tomography, MPS tomography, neural-network tomography, process tomography, and randomized benchmarking under one API for forward (state → statistics) and inverse (statistics → state estimate) workflows.

**Status today:** Projective measurement and basic expectation values exist, whereas POVM, weak, shadow, NN tomography, and process tomography are targeted for v0.3.

### 2.5 Compiler / IR (substrate #5)

A three-tier intermediate representation spans:

- **Logical IR:** device-agnostic gates native to research code.
- **Physical IR:** hardware-topology-aware circuits with inserted SWAPs, respected connectivity, and noise-model annotations.
- **Pulse IR:** microwave, optical, or laser schedules on a specific device Hamiltonian produced by GRAPE, Krotov, or CFME optimization.

Passes include decomposition, fusion (existing), commutation-aware reordering, noise-aware routing, Pauli-frame tracking, magic-state distillation lowering, surface-code lowering, and T-count minimization. Back-ends target Moonlab native execution, OpenQASM 3, QIR (LLVM-IR for quantum), Qiskit circuits, and pulse JSON.

**Status today:** The simulator provides a gate API and a fusion DAG without a full IR; the compiler IR is targeted for v0.3-v0.4.

### 2.6 Resource-tracking context (substrate #6)

A thread-local context accumulates resource costs as computation proceeds (gate count, T-count, circuit depth, qubit count, code distance, logical error, wall-clock time, peak memory, energy where measurable, and monetary cost), threaded through library calls and returned as a structured record at the top of the call stack.

**Status today:** Partially available in ad-hoc fields (`qv_result_t`, `fuse_stats_t`, `shor_ecdlp_resources_t`); unification into a single context is targeted for v0.3.

### 2.7 Execution backend (substrate #7)

The execution backend lowers substrate operations (gates, matrix-vector products, SVDs, tensor contractions, and MPO/MPS expectations) onto hardware so that no higher substrate hardcodes a kernel.

The backend surface:

| Tier | Target | Primitives |
|---|---|---|
| CPU | x86_64 + AArch64 | runtime-dispatched SIMD (AVX-512 / AVX2 / NEON / SVE), Apple Accelerate (AMX), OpenMP across cores, cache-aware blocking, NUMA-aware allocation |
| GPU | Apple Metal + NVIDIA CUDA + cuQuantum / cuStateVec + AMD HIP + WebGPU for browsers | parallel gate kernels, batched 2-qubit fusion, on-device SVD / QR, tensor contraction, measurement sampling |
| Distributed | MPI + NCCL / UCX | partitioned state vector, cross-partition gate application, collective measurement, load-balanced TN contraction |
| Heterogeneous | auto-dispatch | CPU/GPU/distributed chosen per op based on problem size, locality, and available hardware; migration between tiers mid-run when the cost model says so |

The backend exposes a narrow, audited API that each substrate
consumes:

```c
/* Apply a 1- or 2-qubit gate to a state at a given representation. */
moonlab_backend_result_t moonlab_bk_apply_gate(
    moonlab_state_t*   state,
    const moonlab_gate_t* gate,
    const moonlab_bk_hints_t* hints);   /* optional: prefer GPU, etc. */

/* Low-level complex BLAS-3 (row- or column-major) with a dispatchable
 * backend. Wraps Accelerate / MKL / cuBLAS / rocBLAS; never reimplements. */
moonlab_backend_result_t moonlab_bk_gemm(
    moonlab_cplx_t alpha,
    const moonlab_buffer_t* A, const moonlab_buffer_t* B,
    moonlab_cplx_t beta,
    moonlab_buffer_t* C);

/* Tensor contraction (einsum-like); dispatches to cuTensorNet where
 * available, falls back to batched GEMM otherwise. */
moonlab_backend_result_t moonlab_bk_contract(
    const char* einsum_spec,
    const moonlab_tensor_t* const* operands, size_t n_operands,
    moonlab_tensor_t* out);
```

**Principles governing the backend:**

1. **External classical linear algebra.** BLAS, LAPACK, Eigen, cuBLAS, cuSPARSE, and cuTensorNet are consumed as dependencies rather than reimplemented; Moonlab focuses on quantum-structure-aware dispatch.
2. **Measured roofline efficiency.** Every hot kernel carries a measured peak-FLOPs or peak-bandwidth fraction on its target, with regressions tracked in CI.
3. **Production SIMD dispatch.** The `stride_gates` v0.2 kernels are wired into the dispatcher to replace the scalar loop in `gates.c`.
4. **First-class GPU execution.** Metal, CUDA, and WebGPU stand on equal footing with CPU execution, supporting state migration and consuming cuStateVec, cuTensorNet, and cuSOLVER where beneficial.
5. **Integrated distributed execution.** MPI partitioning is a representation selected by the dispatcher when problem size exceeds single-node capacity, with cross-partition gate application implemented as a backend primitive.
6. **Observable backend selection.** Every execution emits a log entry recording which tier ran each operation so users can pin, audit, and reproduce runs.

**Status today:** Partial across tiers, having advanced beyond the v0.2 baseline. CPU has a runtime SIMD dispatcher that the production gate path does not yet invoke (the `stride_gates.c` SIMD kernels exist but are not wired in). Metal's dense state-vector path provides single-qubit and oracle kernels only (no two-qubit gate on the raw state vector), whereas a separate Metal kernel set (`metal_mps_apply_gate_2q`, `metal_mps_contract_2site`, `metal_svd_truncate`, `metal_mps_expectation_z/zz`) executes two-qubit gates, 2-site contraction, and Jacobi-SVD truncation on the CA-MPS tensor-network path. Since v1.1.0, `quantum_state_create_gpu()` routes 21 one- and two-qubit primitives through the native CUDA backend on a single node (Tegra or discrete NVIDIA) using an explicit host/device synchronization contract (`quantum_state_sync_to_host()`). That CUDA path is validated on physical hardware out-of-band via `scripts/run_mesh_release_smoke.sh` over SSH on Jetson before each release, because GitHub's hosted CI has no GPU (`unix-matrix`, `windows-matrix`, `wasm`) and `.github/workflows/ci-jetson.yml` is `workflow_dispatch`-only with no runner enrolled. OpenCL, Vulkan, and cuQuantum compile under their `QSIM_ENABLE_*` flags but have no hosted CI lane coverage (see `docs/PARITY_MATRIX.md` footnote 13). MPI provides a partitioned state vector that passes a cross-partition smoke test without measured multi-host scaling, WebGPU is at Phase 3 of `webgpuplan.md`, and no kernel yet has a CI-tracked roofline measurement.

## 3. New-Physics Surface

Each target below names a physics calculation, its required substrates, and its acceptance criterion:

1. **Real-space topology at 10⁸ sites.** C_n-symmetric quasicrystal Chern mosaics on a π-flux lattice (Antão, Sun, Fumega, Lado 2026). Substrate: (2) MPS representation of the projector, (3) KPM time-evolution, (4) local Chern marker measurement. Success: Fig. 3 of the paper reproduced at 268 × 10⁶ sites in under 24 hours on a single workstation.
2. **Non-Hermitian topology.** Local topological invariants for PT-symmetric and dissipative lattice models (arXiv 2604.09725). Substrate: (1) non-Hermitian H in the algebra, (3) bi-orthogonal Lindblad / NH-Schroedinger evolution, (4) dual-QGT measurement. Success: reproduce the dual-QGT Chern marker of Dirac-node non-Hermitian topology on the honeycomb lattice.
3. **QGT as an optimizer primitive.** Natural-gradient VQE using the Fubini-Study metric as the preconditioner (Stokes-Izaac-Killoran-Carleo 2020). Substrate: (4) metric measurement, (3) parameter update. Success: ≥ 2× convergence-iteration reduction vs Adam on H₂, LiH, H₂O, and the transverse-field Ising model at its critical point.
4. **Adaptive-representation Hamiltonian evolution.** A state that begins as dense SV, auto-compresses to MPS when the entanglement bound is met, and auto-routes Clifford subcircuits through the tableau. Substrate: (2) entirely. Success: end-to-end Shor-30bit toy run at lower peak memory than any pure-representation path.
5. **Pulse-level device co-simulation.** Transmon-resonator Hamiltonian with crosstalk and realistic drive; GRAPE-optimized pulse sequence implementing a target two-qubit gate at measured 99.99 % fidelity on the simulator's noise model. Substrate: (1), (3) Lindblad + Magnus, (4) process tomography, (5) pulse IR.
6. **Device-aware fault-tolerant resource estimation.** Per-hardware physical-qubit count and wall-clock for a user-supplied logical circuit given a device JSON. Substrate: (5) lowering, (6) cost tracking. Used by QGTL for scheduling and by enterprises for migration planning. Success: ±30 % agreement with Gidney-Drake-Boneh 2026 on secp256k1 ECDLP (already demonstrated for aggregate numbers, with device-per-node refinement next).
7. **Differentiable quantum physics.** Every Moonlab output (energy, expectation, fidelity, Chern number, entanglement entropy) is exposed as a PyTorch tensor with `.backward()`, supporting gradient-based Hamiltonian learning, quantum control, and neural ansatz training. Substrate: (3), (4) with autograd hooks. Success: train a 4-qubit variational circuit to prepare a target state via end-to-end gradient descent from a Python loop that stays inside the simulator.
8. **Holographic / toy-AdS simulation.** HaPPY code, holographic error-correction codes, and bulk-boundary reconstruction at publishable system sizes. Substrate: (1), (2) tree tensor network, (4) reduced-density-matrix measurement.
9. **Distributed quantum-compute federation.** A physical-layer cost model for remote CNOTs across a quantum interconnect serving QGTL's scheduler. Substrate: (3) Lindblad + loss, (5) pulse IR + remote-gate compilation, (6) cost tracking.
10. **Logical/physical resource estimation for arbitrary ECDLP and factoring circuits.** Included in `src/algorithms/shor_ecdlp/`. Success: extend to Regev factoring, discrete-log on pairing-based curves, and lattice cryptanalysis.

## 4. Performance Commitments

Every number below is a measurable target that goes into the CI
benchmark dashboard. The claim is only made if the dashboard shows
the number holding within 10 % on the canonical workload.

| Regime | Workload | Target | Reference |
|---|---|---|---|
| Single-qubit gate, CPU SIMD | H on n=26 | ≤ 25 µs | Qulacs 20 µs |
| Two-qubit gate, CPU SIMD | CNOT on n=26 | ≤ 30 µs | Qulacs 28 µs |
| CPU kernel efficiency | H on n=24 | ≥ 50 % of peak bandwidth | roofline |
| Clifford random, tableau | GHZ-10000 | ≤ 10 ms | Stim ~0.4 ms (stretch: parity) |
| DMRG, 1D Heisenberg | L=100, χ=200, 5 sweeps | ≤ 10 s | ITensor ~4 s |
| MPS gate, typical | H @ 50 sites, χ=32 | ≤ 2 µs | ITensor ~1 µs |
| Gate fusion speedup | HWEA at n=20 | ≥ 1.5× vs unfused | (measured) |
| Quantum Volume heavy-output | QV-10 mean HOP | ≥ 0.83 | Porter-Thomas 0.847 |
| Chern-KPM bulk site | L=1024 (1M sites) | ≤ 2 s per site | (no published ref) |
| FHS Chern integer | N=32 grid, QWZ | `lround(c) == C` | (analytical) |
| GPU gate throughput, Metal | H on n=26 | ≤ 5 µs | stretch: cuStateVec ~1 µs |
| GPU gate throughput, CUDA | H on n=28 | ≤ 10 µs | cuStateVec 3-8 µs |
| MPI scaling | n=32 GHZ on np=16 | ≤ 2× single-node at n=28 | mpiQulacs |
| Roofline utilization | any hot kernel | ≥ 40 % of memory-bandwidth peak | measured |
| Reproducibility manifest | every run | emitted | (new) |
| Qulacs parity | 200 random circuits, n ≤ 16 | ‖Δψ‖ ≤ 1e-10 | (new) |
| Stim parity | 100 Clifford circuits | bit-exact | (new) |
| FCI parity | H₂, LiH, H₂O at equilibrium | ≤ 1 mHa | (new) |
| ITensor parity | DMRG on 1D Heisenberg | ground-state energy ≤ 1e-8 rel | (new) |

Every entry in this table is a CI dashboard item. A perf regression
opens an automatic issue; no PR that breaks a committed threshold
merges without a dedicated update to this section.

## 5. Migration Path

From v0.2.0-dev (today) to v0.3.0 (PLATFORM-compliant):

**Phase 1 (weeks 0-2)**: substrate #6 (resource context) unified;
AUDIT Tier 0 blockers fixed (Dockerfiles, SPDX, TN-bench slowdown
investigated, symbol allowlist).

**Phase 2 (weeks 2-5)**: AUDIT Tier 1 (Qulacs + Stim + OpenFermion
parity harnesses, reproducibility manifest, deterministic-seed mode,
pluggable logger, UQ on measurements). Publishable tier reached.

**Phase 3 (weeks 5-12)**: substrates #1 (Hamiltonian algebra) and
#3 (integrator) unified. Enables the non-Hermitian topology,
natural-gradient VQE, and differentiable-physics items.

**Phase 4 (weeks 12-20)**: substrates #2 (representation) and #5
(compiler IR). Adaptive dispatcher lands. Pulse-level simulation
becomes possible.

**Phase 5 (weeks 20-28)**: substrate #4 (measurement/tomography)
completes. MPO/QTCI Chern mosaic lands (10⁸ site target met).

**Phase 6 (weeks 28-36):** substrate #7 (execution backend) brought to first-class status. SIMD kernels are wired into the production gate path; Metal 2Q and measurement kernels, CUDA / cuQuantum integration, MPI scaling at 16 and 64 ranks, and WebGPU Phase 4 / Phase 5 are completed, with a CI roofline entry for each kernel.

v0.3 releases between phases; the v0.3.0 tag completes all seven substrates.

## 6. Publication Track

Papers enabled by v0.3:

1. *Moonlab: an open platform for real-space topology at 10⁸ sites.*
2. *Adaptive-representation state evolution for quantum simulation.*
3. *Non-Hermitian local topological invariants in open-system lattice models.*
4. *Natural-gradient VQE with the quantum geometric tensor.*
5. *Logical and physical resource estimation for elliptic-curve cryptanalysis* (material already in the `shor_ecdlp` module).
6. *Differentiable quantum physics: a unified autograd simulator.*

Papers enabled by v0.4 (hardware-design surface) cover pulse-level co-simulation, device-aware FT resource estimation, and federated quantum-compute cost models.

## 7. Commercial Track

The core library remains MIT-licensed, and everything in this specification belongs to the public platform. The commercial layer resides in a separate repository (`tsotchke/moonlab-enterprise` or similar) that wraps the platform with:

- Hosted SaaS (Tier 4 from AUDIT.md).
- Distributed scheduler (QGTL integration).
- Enterprise support tiers.
- Hardware-specific compilation targets (IBM, IonQ, Quantinuum, Google, Rigetti, Pasqal, QuEra).
- Migration-planning dashboards (PQC track, threat-timeline, per-enterprise device inventory).

The substrate-6 cost tracking that backs publishable resource estimates also serves as the billing surface for the SaaS.

## 8. Non-Goals

Moonlab explicitly excludes the following scopes:

- **Not a reimplementation of classical linear algebra.** BLAS, LAPACK, Eigen, cuBLAS, cuSPARSE, cuTensorNet, and FFTW live upstream and are consumed by Moonlab. This does not contradict the HPC objective; substrate #7 handles execution, while Moonlab's contribution sits on top of existing numerical libraries.
- **Not a symbolic CAS.** Moonlab's Hamiltonian algebra is a typed DSL for quantum operators rather than a general-purpose computer algebra system. Use SymPy or Mathematica upstream for symbolic manipulation without direct numerical consequence.
- **Not a circuit designer's IDE.** Circuit authoring is addressed by Qiskit and Cirq; Moonlab consumes circuits they produce and emits circuits they can execute.
- **Not a proof assistant.** Formal verification of quantum algorithms belongs to Lean or Coq.
- **Not a cryptographic attack tool aimed at third parties.** Cryptanalysis modules target user-owned keys, synthetic instances, and published challenges only. Resource estimation for arbitrary curves is a defensive tool for migration planning.

---

## Appendix A: Grading rubric

Every future PR is evaluated against four criteria:

1. Which of the seven substrates it builds on or extends.
2. Which of the ten new-physics targets it advances.
3. Which performance commitment it adds, removes, or updates, and whether a CI benchmark accompanies it.
4. Whether it preserves Design Commitments 1-8, or includes an explicit update to the Commitments section.

Pull requests that satisfy none of these four criteria are closed without merge.
