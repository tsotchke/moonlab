# Paper outline: variational-D Clifford-augmented MPS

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

(More candid than "for ground-state problems" — the §5.3 / `ca_mps.md` §6.4 negative result on Heisenberg makes the model-dependence load-bearing for the claim, and trying to hide it would invite reviewer pushback.)

## Abstract (draft)

Clifford-augmented matrix product states (CA-MPS, `src/algorithms/tensor_network/ca_mps.h`) factorize a state as $|\psi\rangle = D|\phi\rangle$ where $D$ is a Clifford unitary stored as an Aaronson-Gottesman tableau (`src/backends/clifford/clifford.h`) and $|\phi\rangle$ is an MPS (`src/algorithms/tensor_network/tn_state.h`). Existing fixed-$D$ CA-MPS works well for stabilizer-rich circuits (`tests/performance/bench_ca_mps.c`) but is no better than plain MPS on ground-state problems where the natural $D$ is unaligned with the target state's entanglement structure. We introduce variational-$D$ CA-MPS (`src/algorithms/tensor_network/ca_mps_var_d.c`): alternating imaginary-time evolution on $|\phi\rangle$ with greedy local-Clifford search on $D$, optionally seeded with a model-specific basis-rotation warmstart (`src/algorithms/tensor_network/ca_mps_var_d.h`). On the 1D transverse-field Ising model (`examples/tensor_network/ca_mps_var_d_vs_plain_dmrg.c`), variational-$D$ matches plain DMRG energy convergence within $0.7\%$ ($dE_{\text{rel}} < 0.7\%$ across $n = 6, 8$) while reducing $|\phi\rangle$'s half-cut entanglement entropy by $5.3\times$ to $1515.5\times$ across the phase diagram, including the quantum critical point. The method is genuinely model-dependent (`examples/tensor_network/ca_mps_var_d_heisenberg.c`): it does not reduce entropy on the $SU(2)$-symmetric XXZ Heisenberg point or in the gapless XXZ regime. We characterize the regimes where variational-$D$ helps and document the failure modes honestly.

## 1. Introduction

- TN methods + bond-dim wall (cite DMRG, MPS, PEPS reviews)
- Clifford-stabilizer structure can be tracked separately (cite
  Bravyi-Smith-Smolin, Stim)
- Combining the two: extended-stabilizer formalism, then CA-MPS
  (cite Qian et al. 2024)
- Our contribution: variational-D extension that *finds* the right
  Clifford rather than relying on a hand-supplied one

## 2. Background

### 2.1 MPS, DMRG, half-cut entanglement
### 2.2 Clifford tableau formalism (one-paragraph review)
### 2.3 Fixed-D CA-MPS (cite Qian)

## 3. Variational-D CA-MPS

### 3.1 The state |ψ⟩ = D|φ⟩ and the bilinear cost ⟨ψ|H|ψ⟩

### 3.2 Alternating optimization
- |φ⟩-update: imaginary-time evolution under conjugated Pauli sum
- D-update: greedy local-Clifford gate search at fixed |φ⟩
- Convergence proof (energy descent in both updates)

### 3.3 Warmstart catalog
- IDENTITY (D=I)
- H_ALL (basis rotation)
- DUAL (TFIM dual transformation: H_all + CNOT-chain)
- FERRO (cat-state encoder: H_0 + CNOT-chain)

### 3.4 Composite-move extension
- 2-gate compositions for escape from 1-gate local minima
- Runtime cost analysis

## 4. Implementation

- Open-source C library (`src/algorithms/tensor_network/ca_mps_var_d.c` and `src/algorithms/tensor_network/ca_mps_var_d.h`)
- ABI-stable C exports for downstream integration (`src/applications/moonlab_export.h`, e.g., QGTL)
- Unit tests (`tests/unit/test_ca_mps_var_d.c`, `tests/unit/test_ca_mps_var_d_alt.c`, `tests/unit/test_ca_mps_var_d_composite.c`) + multi-warmstart benchmark harnesses (`examples/tensor_network/ca_mps_var_d_vs_plain_dmrg.c`)
- License: MIT

## 5. Results

### 5.1 TFIM phase sweep (Figure 1)
Table from `examples/tensor_network/ca_mps_var_d_vs_plain_dmrg.c` (committed JSON files ca_mps_var_d_vs_plain_dmrg_2026-04-29.json and ca_mps_var_d_v4_2026-04-29.json, listed in the artifact block above):
- 5 $g$ values $\times$ 2 $N$ values ($n = 6, 8$; no $n = 10$ entries are in the committed TFIM var-D JSON)
- Plain DMRG $E$ vs var-D $E$ (energy convergence within $0.7\%$; $dE_{\text{rel}} \in [0.11\%, 0.65\%]$)
- $S_\psi$ vs $S_\phi$ (entropy reduction $5.3\times$ to $1515.5\times$ on $n = 6, 8$; earlier notes gave an approximate $4\times\text{--}1430\times$ summary)
- Entropy ratio bar chart with regime labels (`docs/research/figures/plot_var_d_entropy.py`)

### 5.2 Oracle proof and direct Clifford disentangler (post-DMRG)
- Oracle proof (`examples/tensor_network/ca_mps_oracle_proof.c`; ca_mps_oracle_proof_2026-04-28 JSON in artifact block above) establishes $5\times\text{--}50\times$ entropy reduction across the TFIM phase diagram at $N = 8, 12$ under hand-supplied $H_{\text{all}}$ + CNOT-chain.
- Post-DMRG disentangler (`examples/tensor_network/ca_mps_disentangler.c`; ca_mps_disentangler_2026-04-29 JSON in artifact block above) matches the oracle-proof reduction ($6.5\times\text{--}50.8\times$ at $N = 6, 8$) and documents the $n = 10$ intermediate-bond truncation-blowup failure mode (gates $= 0$, ratio $1.0\times$).

### 5.3 XXZ Heisenberg (negative result)
- Shows the method is model-dependent (`examples/tensor_network/ca_mps_var_d_heisenberg.c`, raw sweep in `benchmarks/results/ca_mps_var_d_xxz_n6_2026-04-29.txt`)
- $\Delta \le 1$: ratio $\approx 1.0$ (gapless $SU(2)$)
- $\Delta \ge 1.5$: ratio $4\text{--}5\times$ (Ising-anisotropy)

### 5.4 [If kagome results positive] kagome 12-site application
### 5.5 [If kagome results negative] discussion of what is needed (`examples/tensor_network/ca_mps_var_d_kagome12.c`, partial output in `benchmarks/results/ca_mps_var_d_kagome12_partial_2026-04-29.txt`)

## 6. Discussion

- When does variational-$D$ help?
  - Stabilizer-adjacent ground states (TFIM, surface code, Ising-anisotropy)
- When does it fail?
  - Gapless $SU(2)$ (Heisenberg point)
- What would extend the reach?
  - True 4-bond CA-PEPS for 2D (`src/algorithms/tensor_network/ca_peps.h` currently wraps a row-major 1D MPS)
  - Multi-gate composite search (composite_2gate in `src/algorithms/tensor_network/ca_mps_var_d.h`) for non-local Clifford basins

## 7. Conclusion

- Method is a real, validated tool for a specific class of ground-state problems (`src/algorithms/tensor_network/ca_mps_var_d.c`)
- Open-source library; downstream integration ABI-stable (`src/applications/moonlab_export.h`)
- Caveats honestly characterized

## Appendices

### A. Convergence parameters used in each experiment
### B. Hardware + wallclock times
### C. Reproducibility: exact commands + commit SHAs
### D. Composite-move algorithm pseudocode

## Reproducibility

- Repo: `https://github.com/tsotchke/quantum_simulator`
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

Status as of 2026-04-29: outline + abstract drafted, results section populated through 5.3 with shipped numbers (`examples/tensor_network/ca_mps_var_d_vs_plain_dmrg.c`), kagome (5.4/5.5) currently has a partial 1-warmstart run (`benchmarks/results/ca_mps_var_d_kagome12_partial_2026-04-29.txt`). Next steps are to run the kagome test to completion, write the introduction + background, and prepare the figures (`docs/research/figures/plot_var_d_entropy.py`). Estimated 2–3 days to convert to an arXiv-ready draft.
