# MoonLab Platform Dominance Campaign

This ICC-led multi-phase engineering program targets measured, reproducible leadership across every intended MoonLab domain. Dominance on a front is defined by a head-to-head benchmark against that front's strongest incumbent, executed under the ICC runtime-evidence gate, in which MoonLab wins or ties on the front's defining metric on the record.

The governing principle is provable correctness through fingerprint-bound runtime evidence. Every dominance claim in this campaign must be backed by the ICC gate, and any claim the gate cannot verify is withheld from publication.

## Dominance definition and gating criteria

Each front follows a five-step protocol: (1) name the incumbent state-of-the-art (SOTA) tool, (2) fix the defining metric, (3) build a reproducible head-to-head benchmark harness, (4) bind the result to a clean source fingerprint through the ICC gate, and (5) publish the measured number. Parity denotes performance within measurement noise of the incumbent, whereas a lead denotes decisively stronger performance on the defining metric under equivalent correctness guarantees. A front is declared won only on the basis of a gate-bound benchmark.

## Phases

- **Phase 0 (Foundation, in progress):** The v1.2.0 completion campaign (`docs/release/v1.2.0-release-notes.md`, `CHANGELOG.md`) makes every documented surface operational across bindings and examples, advances the ABI from 0.6.0 to 0.7.0, rebinds full evidence, and brings ICC readiness to green. This phase is a prerequisite for all subsequent phases because benchmark leadership requires implemented, verifiable APIs.
- **Phase 1 (Measurement):** Build the dominance benchmark harness with one reproducible, ICC-bound head-to-head benchmark per front against its incumbent. This instrumentation defines and measures dominance before per-front optimization begins, ensuring that all subsequent claims are empirically grounded.
- **Phase 2+ (Per-front campaigns):** Advance each front to measured parity and then lead, in impact order, gated by its Phase 1 benchmark.

## Benchmark fronts

Each front maps to implemented product surfaces recorded in the ICC feature map.

| # | Front | Incumbent SOTA | Defining metric | MoonLab today | Gate |
|---|---|---|---|---|---|
| F1 | Dense state vector (1+multi GPU) | cuQuantum/cuStateVec, Qiskit Aer GPU | gate throughput, max qubits, time-to-solution | `src/optimization/simd_dispatch.h` (SIMD/AVX512/SVE, fusion), `src/backends/cuda_statevec.h` CUDA, N=33 MPI | competitive, not ahead |
| F2 | Tensor networks | quimb+cotengra, ITensor, TeNPy | contraction time, max bond dim, 2D system size | `tensor.c`/`dmrg.c`/`tn_measurement.c`, MPS/MPO/PEPS/TDVP, CA-MPS hybrid | strong, needs cotengra-class contraction |
| F3 | Clifford / stabilizer / QEC | Stim + PyMatching | Clifford qubit scale, decoder accuracy/speed, threshold | `src/backends/clifford` pauli-frame, surface codes, `libirrep_bridge` | present, must match Stim scale + best decoders |
| F4 | Open quantum systems | QuTiP | Lindblad/MPDO system size | noise channels, ZNE/PEC, MPDO | wedge via MPDO; needs full Lindblad |
| F5 | Variational / QML / autodiff | PennyLane, TFQ | gradient speed, expressibility, convergence | VQE/QAOA/autograd/QNG/UCCSD, SbNN sibling | strong base, needs GPU gradients |
| F6 | Chemistry | OpenFermion, Qiskit Nature, PySCF | molecule size, basis sets, chemical accuracy | first-principles STO-3G H2/LiH, `chemistry.c` | narrow, needs arbitrary molecules + mappings |
| F7 | Compilation / transpilation | tket, PyZX, Qiskit transpiler | gate/T-count reduction, routing quality | gate fusion | largest gap to platform |
| F8 | Hardware execution | Qiskit, Cirq, Braket, tket | vendor coverage, on-hardware fidelity | QGTL (IBM/Rigetti/D-Wave), maturing | bridge exists, needs depth |
| F9 | Post-quantum crypto + QRNG | liboqs, standalone RNGs | KAT coverage, throughput, honest characterization | ML-KEM FIPS 203, SHA-3, conditioned QRNG w/ SP 800-90B | already leads on characterization honesty |
| F10 | Correctness / provenance | (none provide this) | evidence-bound release, fingerprint binding | ICC runtime-evidence gate | categorical lead today; extend it |
| F11 | Portability / deployment | (fragmented) | platform matrix breadth | C core, WASM, Jetson, mesh, cloud | already leads breadth |

## Execution order and impact rationale

1. **F10 and F11 (existing lead):** Extend and defend these existing leads rather than diverting effort to catch-up work. Provable correctness and a compounding shared substrate are architectural properties that specialist incumbents cannot replicate without rebuilding their core stack.
2. **F2 (tensor networks):** Prioritize F2 first among contested fronts because it offers high scientific payoff in beyond-classical-supremacy simulation and compounds into F4, F6, and F3. A strong contraction engine improves multiple fronts simultaneously.
3. **F3 (QEC and decoders via libirrep):** Prioritize F3 next because the geometry and representation-theory correspondence (QGT <-> QEC node) enables a structurally new decoder design.
4. **F1 (multi-GPU and multi-node):** Benchmark head-to-head against cuQuantum on frontier hardware and publish the gate-bound results.
5. **F5, F6, and F4:** Execute these bounded, well-understood domains in alignment with the SbNN and chemistry sibling modules.
6. **F7 and F8:** Extend the simulator into a full execution platform through compilation and hardware integration.

## Standing rules

Enforced by the dominance harness (`benchmarks/dominance/README.md`, `benchmarks/dominance/run_dominance.py`):

- Every "beyond SOTA" statement must be gate-provable via `benchmarks/dominance/harness.py` and `scripts/moonlab_source_identity.py`, or it is not published.
- Benchmark openly against the named incumbent for each front (`benchmarks/dominance/README.md`), avoiding self-referential comparisons.
- Prefer improvements to the shared substrate over per-front point fixes so that a single advance lifts every front that consumes it.
- Do not use stubs, fixtures, or loosened tolerances to manufacture a benchmark win (`benchmarks/dominance/README.md`).
