# Paper outline for variational-D Clifford-augmented MPS

Working draft for the arXiv preprint covered by task #51 (`src/algorithms/tensor_network/ca_mps_var_d.c`, `examples/tensor_network/ca_mps_var_d_vs_plain_dmrg.c`). Committed benchmark result paths:

```text
benchmarks/results/ca_mps_oracle_proof_2026-04-28.json
benchmarks/results/ca_mps_var_d_vs_plain_dmrg_2026-04-29.json
benchmarks/results/ca_mps_var_d_v4_2026-04-29.json
benchmarks/results/ca_mps_disentangler_2026-04-29.json
benchmarks/results/ca_mps_var_d_chi_scan_2026-04-29.json
benchmarks/results/ca_mps_var_d_xxz_n6_2026-04-29.txt
benchmarks/results/ca_mps_var_d_kagome12_partial_2026-04-29.txt
```

## Title

**Variational-D Clifford-augmented matrix product states for stabilizer-adjacent ground states**

This narrower title reflects the negative result on the Heisenberg model in Section 5.3 (and `ca_mps.md` Section 6.4), which makes model dependence central to the paper's claim.

## Abstract (draft)

Clifford-augmented matrix product states (CA-MPS, `src/algorithms/tensor_network/ca_mps.h`) factorize a quantum state as $|\psi\rangle = D|\phi\rangle$, where $D$ is a Clifford unitary stored as an Aaronson-Gottesman tableau (`src/backends/clifford/clifford.h`) and $|\phi\rangle$ is a matrix product state (MPS, `src/algorithms/tensor_network/tn_state.h`). Fixed-$D$ CA-MPS performs well for stabilizer-rich circuits (`tests/performance/bench_ca_mps.c`), but offers no advantage over plain MPS on ground-state problems where the natural $D$ is unaligned with the target state's entanglement structure. We introduce variational-$D$ CA-MPS (`src/algorithms/tensor_network/ca_mps_var_d.c`), which alternates imaginary-time evolution on $|\phi\rangle$ with greedy local-Clifford search on $D$, optionally seeded with a model-specific basis-rotation warmstart (`src/algorithms/tensor_network/ca_mps_var_d.h`). On the 1D transverse-field Ising model (`examples/tensor_network/ca_mps_var_d_vs_plain_dmrg.c`), variational-$D$ matches plain Density Matrix Renormalization Group (DMRG) energy convergence within $0.7\%$ ($dE_{\text{rel}} < 0.7\%$ across $n = 6, 8$) while reducing the half-cut entanglement entropy of $|\phi\rangle$ by $5.3\times$ to $1515.5\times$ across the phase diagram, including the quantum critical point. The method is model-dependent (`examples/tensor_network/ca_mps_var_d_heisenberg.c`), because it does not reduce entropy at the $SU(2)$-symmetric XXZ Heisenberg point or in the gapless XXZ regime. We characterize the regimes in which variational-$D$ reduces entanglement and document its failure modes.

## 1. Introduction

- Tensor-network methods and the bond-dimension barrier (cite DMRG, MPS, and PEPS reviews)
- Separate tracking of Clifford-stabilizer structure (cite Bravyi-Smith-Smolin, Stim)
- Hybrid approaches combining extended-stabilizer formalism with CA-MPS (cite Qian et al. 2024)
- Contribution: a variational-D extension that searches for an effective Clifford transformation automatically instead of relying on a hand-supplied one

## 2. Background

### 2.1 MPS, DMRG, and half-cut entanglement
### 2.2 Clifford tableau formalism (one-paragraph review)
### 2.3 Fixed-D CA-MPS (cite Qian)

## 3. Variational-D CA-MPS

### 3.1 The state $|\psi\rangle = D|\phi\rangle$ and the bilinear cost $\langle\psi|H|\psi\rangle$

### 3.2 Alternating optimization
- $|\phi\rangle$-update: imaginary-time evolution under the conjugated Pauli sum
- $D$-update: greedy local-Clifford gate search at fixed $|\phi\rangle$
- Convergence proof (energy descent in both updates)

### 3.3 Warmstart catalog
- `IDENTITY` ($D = I$)
- `H_ALL` (basis rotation)
- `DUAL` (TFIM dual transformation: $H_{\text{all}}$ plus CNOT-chain)
- `FERRO` (cat-state encoder: $H_0$ plus CNOT-chain)

### 3.4 Composite-move extension
- Two-gate compositions to escape single-gate local minima
- Runtime cost analysis

## 4. Implementation

- Open-source C library (`src/algorithms/tensor_network/ca_mps_var_d.c` and `src/algorithms/tensor_network/ca_mps_var_d.h`)
- ABI-stable C exports for downstream integration (`src/applications/moonlab_export.h`, e.g., QGTL)
- Unit tests (`tests/unit/test_ca_mps_var_d.c`, `tests/unit/test_ca_mps_var_d_alt.c`, `tests/unit/test_ca_mps_var_d_composite.c`) and multi-warmstart benchmark harnesses (`examples/tensor_network/ca_mps_var_d_vs_plain_dmrg.c`)
- License: MIT

## 5. Results

### 5.1 TFIM phase sweep (Figure 1)
Table from `examples/tensor_network/ca_mps_var_d_vs_plain_dmrg.c` (committed JSON files `ca_mps_var_d_vs_plain_dmrg_2026-04-29.json` and `ca_mps_var_d_v4_2026-04-29.json`, listed in the artifact block above):
- 5 $g$ values $\times$ 2 $N$ values ($n = 6, 8$; no $n = 10$ entries appear in the committed TFIM var-D JSON)
- Plain DMRG $E$ vs var-D $E$ (energy convergence within $0.7\%$; $dE_{\text{rel}} \in [0.11\%, 0.65\%]$)
- $S_\psi$ vs $S_\phi$ (entropy reduction $5.3\times$ to $1515.5\times$ on $n = 6, 8$; earlier notes gave an approximate $4\times\text{--}1430\times$ summary)
- Entropy ratio bar chart with regime labels (`docs/research/figures/plot_var_d_entropy.py`)

### 5.2 Oracle proof and direct Clifford disentangler (post-DMRG)
- Oracle proof (`examples/tensor_network/ca_mps_oracle_proof.c`; `ca_mps_oracle_proof_2026-04-28.json` in the artifact block above) establishes $5\times\text{--}50\times$ entropy reduction across the TFIM phase diagram at $N = 8, 12$ under hand-supplied $H_{\text{all}}$ plus CNOT-chain.
- Post-DMRG disentangler (`examples/tensor_network/ca_mps_disentangler.c`; `ca_mps_disentangler_2026-04-29.json` in the artifact block above) matches the oracle-proof reduction ($6.5\times\text{--}50.8\times$ at $N = 6, 8$) and documents the $n = 10$ intermediate-bond truncation-blowup failure mode (gates $= 0$, ratio $1.0\times$).

### 5.3 XXZ Heisenberg (negative result)
- Demonstrates model dependence (`examples/tensor_network/ca_mps_var_d_heisenberg.c`, raw sweep in `benchmarks/results/ca_mps_var_d_xxz_n6_2026-04-29.txt`)
- $\Delta \le 1$: ratio $\approx 1.0$ (gapless $SU(2)$)
- $\Delta \ge 1.5$: ratio $4\text{--}5\times$ (Ising-anisotropy)

### 5.4 Kagome 12-site application (conditional on positive results)
### 5.5 Kagome 12-site requirements analysis (conditional on negative results; `examples/tensor_network/ca_mps_var_d_kagome12.c`, partial output in `benchmarks/results/ca_mps_var_d_kagome12_partial_2026-04-29.txt`)

## 6. Discussion

- **Regimes where variational-$D$ helps:** stabilizer-adjacent ground states (TFIM, surface code, Ising-anisotropy XXZ)
- **Failure regimes:** gapless $SU(2)$ models (Heisenberg point)
- **Extensions to broaden applicability:**
  - True 4-bond CA-PEPS for 2D (`src/algorithms/tensor_network/ca_peps.h` currently wraps a row-major 1D MPS)
  - Multi-gate composite search (`composite_2gate` in `src/algorithms/tensor_network/ca_mps_var_d.h`) for non-local Clifford basins

## 7. Conclusion

- Validated method for a specific class of stabilizer-adjacent ground-state problems (`src/algorithms/tensor_network/ca_mps_var_d.c`)
- Open-source library with an ABI-stable C interface for downstream integration (`src/applications/moonlab_export.h`)
- Explicit characterization of model-dependent failure regimes

## Appendices

### A. Convergence parameters used in each experiment
### B. Hardware and wallclock times
### C. Reproducibility commands and commit SHAs
### D. Composite-move algorithm pseudocode

## Reproducibility

- Repository: `https://github.com/tsotchke/quantum_simulator`
- Pinning commit SHA: record `git rev-parse HEAD` alongside the run manifest
- Reproduction (`CMakeLists.txt`, `examples/tensor_network/ca_mps_var_d_vs_plain_dmrg.c`):
  ```bash
  cmake -S . -B build -G Ninja -DQSIM_BUILD_EXAMPLES=ON
  cmake --build build --target example_ca_mps_var_d_vs_plain_dmrg
  ./build/example_ca_mps_var_d_vs_plain_dmrg
  ```
- Committed result files (`examples/tensor_network/ca_mps_var_d_vs_plain_dmrg.c` and siblings):

```text
benchmarks/results/ca_mps_var_d_vs_plain_dmrg_2026-04-29.json
benchmarks/results/ca_mps_var_d_v4_2026-04-29.json
benchmarks/results/ca_mps_oracle_proof_2026-04-28.json
benchmarks/results/ca_mps_disentangler_2026-04-29.json
benchmarks/results/ca_mps_var_d_chi_scan_2026-04-29.json
benchmarks/results/ca_mps_var_d_xxz_n6_2026-04-29.txt
benchmarks/results/ca_mps_var_d_kagome12_partial_2026-04-29.txt
```

---

**Status as of 2026-04-29:** The outline and abstract are drafted, and the results section is populated through Section 5.3 with measured numbers (`examples/tensor_network/ca_mps_var_d_vs_plain_dmrg.c`). The kagome study (Sections 5.4 and 5.5) currently has a partial single-warmstart run (`benchmarks/results/ca_mps_var_d_kagome12_partial_2026-04-29.txt`). Remaining tasks are to complete the kagome sweep, write the introduction and background sections, and generate the figures (`docs/research/figures/plot_var_d_entropy.py`), with an estimated 2–3 days required to reach an arXiv-ready draft.
