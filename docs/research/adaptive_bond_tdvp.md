# Adaptive-bond two-site TDVP design note and retrospective

The entropy-feedback adaptive-bond two-site Time-Dependent Variational Principle (TDVP) integrator was introduced in v0.4.0 and remains part of the v1.4.0 codebase (`VERSION.txt`). This note specifies the algorithm, the API surface (`src/algorithms/tensor_network/tdvp.h`), and the physics-validation criteria, and records the measured numerical results from the v0.4.0 validation suite (`tests/unit/test_tdvp_adaptive_config.c`, `tests/unit/test_tdvp_adaptive_energy_conservation.c`, `tests/unit/test_tdvp_adaptive_tfim_ground.c`, and `tests/unit/test_tdvp_adaptive_pid_stability.c`).

The core implementation resides in `src/algorithms/tensor_network/tdvp.c` and `src/algorithms/tensor_network/tdvp.h`, with Python and Rust bindings in `bindings/python/moonlab/tdvp.py` and `bindings/rust/moonlab/src/tdvp.rs`. The user-facing tutorial is [`../tutorials/adaptive_bond_tdvp.md`](../tutorials/adaptive_bond_tdvp.md), and the API contract is [`../reference/tdvp-api.md`](../reference/tdvp-api.md).

## Motivation

The legacy two-site TDVP path in `src/algorithms/tensor_network/tdvp.c` and `src/algorithms/tensor_network/tdvp.h` (`tdvp_config_default`) accepts a fixed bond dimension `max_bond_dim` (default 128) and a singular-value decomposition (SVD) cutoff `svd_cutoff` (default 1e-10), passing both verbatim into the SVD compression after each two-site update. Although this fixed configuration suffices when the maximum entanglement of a simulation is known in advance, it degrades efficiency or accuracy when entanglement varies across the system:

- **Excessive cost:** a system that reaches only $\chi \approx 16$ in its high-entanglement region carries 128-wide tensors everywhere, incurring $O(\chi^3)$ cost on bonds that require a fraction of that capacity.
- **Uncontrolled truncation:** a system whose entanglement exceeds the cap is silently truncated; the caller observes only the integrated `truncation_error` reported in `tdvp_result_t` (`src/algorithms/tensor_network/tdvp.h`) and has no feedback channel to widen the cap mid-simulation.

The adaptive-bond integrator replaces the fixed cap with a proportional-integral-derivative (PID) entropy-feedback controller (`src/algorithms/tensor_network/tdvp.c`) that monitors the von Neumann entropy of the half-cut singular-value spectrum at each bond after each two-site update, compares it against a target accuracy budget, and adjusts the per-bond truncation threshold so the bond expands or contracts to satisfy the budget.

This design follows ArXiv:2604.03960 (entropy-feedback bond control for 2TDVP) and builds on dynamical-bond Density Matrix Renormalization Group (DMRG) and TDVP methods. The v0.4.0 implementation in `src/algorithms/tensor_network/tdvp.c` adopts the explicit PID parameterization in place of the older "double-and-trim" heuristic because the PID controller exhibits smoother behavior when entanglement entropy crosses gap-closing transitions.

## Algorithm

The controller inputs are configured via `tdvp_adaptive_bond_config_t` in `src/algorithms/tensor_network/tdvp.h` and `tdvp_config_adaptive`:

- `target_entropy_error` ($\epsilon_S$): target absolute error on the block entropy after truncation (typical value 1e-3).
- `kp`, `ki`, `kd`: PID gains, defaulting to `(0.5, 0.05, 0.1)` per the reference paper and validated by parameter sweep.
- `chi_floor`, `chi_ceiling`: hard bounds on the per-bond dimension, defaulting to `(4, 4096)`.

At each two-site update on bond $b$ (`src/algorithms/tensor_network/tdvp.c`), the integrator executes the following steps:

1. Compute the SVD $M = U \Sigma V^\dagger$ without truncation.
2. Form the normalized spectrum $\lambda_i = \sigma_i^2 / \sum_j \sigma_j^2$.
3. Compute the von Neumann entropy $S = -\sum_i \lambda_i \ln \lambda_i$.
4. Compute the truncated entropy obtained by retaining the first $\chi$ singular values, $S_\chi = -\sum_{i \le \chi} \lambda_i \ln \lambda_i / Z_\chi$, where $Z_\chi = \sum_{i \le \chi} \lambda_i$.
5. Define the error signal $e_b = S - S_\chi(\chi_b)$ at the bond's current working dimension $\chi_b$.
6. Update the per-bond PID state across TDVP sweeps:
   - $\text{integral}_b \leftarrow \text{integral}_b + e_b \, \Delta t$
   - $\text{derivative}_b \leftarrow (e_b - e_b^{\text{prev}}) / \Delta t$
   - $\Delta\chi = k_p e_b + k_i \, \text{integral}_b + k_d \, \text{derivative}_b$
7. Select $\chi_b^{\text{new}} = \text{clamp}(\text{round}(\chi_b + \alpha \, \Delta\chi / \epsilon_S), \chi_{\text{floor}}, \chi_{\text{ceiling}})$, where $\alpha$ converts an entropy excess into a bond-dimension increment (typical $\alpha = 8$).
8. Truncate the spectrum to $\chi_b^{\text{new}}$ via `svd_compress` (`src/algorithms/tensor_network/tdvp.c`), matching the fixed-bond truncation configuration `svd_compress_config_fixed` in `src/algorithms/tensor_network/svd_compress.h`.

The integrator maintains one `tdvp_bond_pid_state_t` (`src/algorithms/tensor_network/tdvp.h`, defined as `struct tdvp_bond_pid_state` in `src/algorithms/tensor_network/tdvp.c`) per inter-site bond, persisting its state across TDVP sweeps.

## API surface

The adaptive-bond configuration block in `tdvp_config_t` (`src/algorithms/tensor_network/tdvp.h`) is defined as follows:

```c
typedef struct {
    bool enabled;                /* false -> use legacy fixed cap */
    double target_entropy_error; /* eps_S */
    double kp, ki, kd;           /* PID gains */
    uint32_t chi_floor;
    uint32_t chi_ceiling;
    double alpha;                /* entropy -> bond-dim scaling */
} tdvp_adaptive_bond_config_t;
```

This configuration is embedded as an additional field in `tdvp_config_t`:

```c
typedef struct {
    /* ... existing fields ... */
    tdvp_adaptive_bond_config_t adaptive_bond;
} tdvp_config_t;
```

The default constructor `tdvp_config_default` (`src/algorithms/tensor_network/tdvp.h`) leaves `adaptive_bond.enabled` set to `false` so existing callers retain identical behavior. The helper `tdvp_config_adaptive` (`src/algorithms/tensor_network/tdvp.h`) returns a configuration with `adaptive_bond.enabled` set to `true` and the recommended PID gains:

```c
tdvp_config_t tdvp_config_adaptive(double target_entropy_error);
```

Result reporting includes a per-bond $\chi$ histogram:

```c
typedef struct {
    /* ... existing tdvp_result_t fields ... */
    uint32_t *bond_chi_distribution; /* length n_bonds */
    uint32_t  n_bonds;
} tdvp_result_t;
```

The caller owns the `bond_chi_distribution` buffer and must release it with `tdvp_result_clear` (`src/algorithms/tensor_network/tdvp.h`) before the result structure goes out of scope.

## Validation criteria and measured results

Each physics-validation criterion is covered by a CTest-scope unit test on an 8-site model (`tests/unit/test_tdvp_adaptive_config.c`, `tests/unit/test_tdvp_adaptive_energy_conservation.c`, `tests/unit/test_tdvp_adaptive_tfim_ground.c`, and `tests/unit/test_tdvp_adaptive_pid_stability.c`), calibrated to execute rapidly under CTest. The 24-site targets from the original design note remain outside the unit-test suite as future benchmark targets.

| # | Criterion | Test | Threshold | Observed |
|---|---|---|---|---|
| 1 | Legacy callers unchanged with `adaptive_bond.enabled = false` | `tests/unit/test_tdvp_adaptive_config.c` (5 cases) | bit-identical config | PASS |
| 2 | Real-time TDVP conserves energy under the controller | `tests/unit/test_tdvp_adaptive_energy_conservation.c` | `|E - E_0| / |E_0| < 5e-3` over 5 steps | **2.4 x 10^-5** |
| 3 | Imag-time TDVP converges to the DMRG ground state | `tests/unit/test_tdvp_adaptive_tfim_ground.c` | `|E - E_DMRG| / |E_DMRG| < 3%` after 30 steps on critical TFIM | **1.98%** at `tau = 1.5` |
| 4 | PID stable across `(kp, ki, kd)` sweep | `tests/unit/test_tdvp_adaptive_pid_stability.c` | >= 80% of `3 x 3 x 3` grid keeps `max_osc <= 4` | **27 / 27** (100%) |

Criterion (1) (`tests/unit/test_tdvp_adaptive_config.c`) verifies that the legacy fixed-bond path remains bit-identical when the controller is disabled. Criterion (2) (`tests/unit/test_tdvp_adaptive_energy_conservation.c`) follows from the symplectic structure of two-site TDVP under a time-independent Hamiltonian; because the PID controller changes only which singular values are retained after each two-site update without modifying the Hamiltonian or the integration step, energy drift must remain within the integrator's per-step $O(dt^3)$ error envelope. Criterion (3) (`tests/unit/test_tdvp_adaptive_tfim_ground.c`) verifies imaginary-time TDVP on the critical transverse-field Ising model (TFIM), confirming that the controller preserves projection onto the ground state. Criterion (4) (`tests/unit/test_tdvp_adaptive_pid_stability.c`) certifies controller stability across a broad gain window beyond the reference-paper defaults.

Developing the validation suite also exposed a pre-existing numerical bug in `src/algorithms/tensor_network/tdvp.c`. Earlier imaginary-time TDVP runs failed with `"Failed at site X (R->L)"` after roughly five steps on the Heisenberg model and immediately on TFIM, on both the legacy and adaptive paths. Each two-site $\exp(-H \, \Delta t) \theta$ update shrinks the local tensor by approximately $\exp(-E_{\max} \Delta t)$, and end-of-step renormalization occurred too late to keep the inner SVD and Lanczos routines well-conditioned. Commit `1c7b100` (`src/algorithms/tensor_network/tdvp.c`) resolved this by renormalizing `theta_evolved` to unit Frobenius norm after each `lanczos_expm` call, which is mathematically equivalent because the ground state is invariant under rescaling and acts as a defensive no-op on the norm-preserving real-time path.

## Implementation status

All milestones from the original design roadmap have been implemented:

1. Added the `tdvp_adaptive_bond_config_t` struct and the `tdvp_config_adaptive` helper in `src/algorithms/tensor_network/tdvp.h`.
2. Extracted the SVD compression call in `src/algorithms/tensor_network/tdvp.c` into the static helper `tdvp_truncate_bond(const tensor_t *mat, const tdvp_config_t *cfg, struct tdvp_bond_pid_state *bond_state)`.
3. Implemented the PID update (`tdvp_pid_select_chi`) inside `tdvp_truncate_bond` in `src/algorithms/tensor_network/tdvp.c`.
4. Allocated and persisted the per-bond `tdvp_bond_pid_state_t` array (`bond_states`) in `tdvp_engine_t` (`src/algorithms/tensor_network/tdvp.h`).
5. Wired `bond_chi_distribution` and `bond_chi_history` into `tdvp_result_t` and `tdvp_history_t` (`src/algorithms/tensor_network/tdvp.h`).
6. Added the four validation tests:
   - `tests/unit/test_tdvp_adaptive_config.c` (fixed-configuration parity)
   - `tests/unit/test_tdvp_adaptive_energy_conservation.c` (Heisenberg energy conservation)
   - `tests/unit/test_tdvp_adaptive_tfim_ground.c` (imaginary-time TFIM ground state)
   - `tests/unit/test_tdvp_adaptive_pid_stability.c` (PID gain sweep)
7. Documented the contract in [`../reference/tdvp-api.md`](../reference/tdvp-api.md) and added wrappers exposing `adaptive_bond` support in both `bindings/python/moonlab/tdvp.py` and `bindings/rust/moonlab/src/tdvp.rs`.

## References

[1] *Adaptive bond TDVP via entropy-feedback PID*, arXiv:2604.03960.
[2] J. Haegeman et al., "Unifying time evolution and optimization with matrix product states", Phys. Rev. B **94**, 165116 (2016). Two-site TDVP foundation.
[3] U. Schollwöck, "The density-matrix renormalization group in the age of matrix product states", Ann. Phys. **326**, 96 (2011). Standard reference for the entanglement entropy and truncation error duality used in the PID error signal.
