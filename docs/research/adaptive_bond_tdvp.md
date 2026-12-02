# Adaptive-bond two-site TDVP (design note + retrospective)

This document captures the entropy-feedback adaptive-bond two-site
TDVP integrator that originally shipped in v0.4.0 and remains part of
the current v1.4.0 codebase (`VERSION.txt`).  It serves two purposes:

1. *Specification* of the algorithm, the API surface
   (`src/algorithms/tensor_network/tdvp.h`), and the four
   physics-validation criteria the implementation must pass.
2. *Retrospective* recording the measured numerical results from
   the v0.4.0 validation suite (`tests/unit/test_tdvp_adaptive_config.c`,
   `tests/unit/test_tdvp_adaptive_energy_conservation.c`,
   `tests/unit/test_tdvp_adaptive_tfim_ground.c`,
   `tests/unit/test_tdvp_adaptive_pid_stability.c`), so the design note
   stays accurate as the codebase evolves.

The implementation lives in
`src/algorithms/tensor_network/tdvp.c` and
`src/algorithms/tensor_network/tdvp.h`.  Python and Rust
bindings live at `bindings/python/moonlab/tdvp.py` and
`bindings/rust/moonlab/src/tdvp.rs`.  The user-facing tutorial is
[`../tutorials/adaptive_bond_tdvp.md`](../tutorials/adaptive_bond_tdvp.md);
the API contract is
[`../reference/tdvp-api.md`](../reference/tdvp-api.md).

## Motivation

The legacy two-site TDVP path in
`src/algorithms/tensor_network/tdvp.c` and
`src/algorithms/tensor_network/tdvp.h` (`tdvp_config_default`) takes a
fixed bond dimension max_bond_dim (default 128) and an svd_cutoff
(default 1e-10).  Both are passed verbatim into the SVD compression that
follows each two-site update.  This works well when the user knows
the maximum entanglement the simulation will reach, but is wasteful
or inaccurate when entanglement grows or shrinks across the system:

- **Wasteful**: a system that only reaches $\chi \approx 16$ in its
  high-entanglement region carries 128-wide tensors everywhere,
  paying $O(\chi^3)$ cost on bonds that need a fraction of it.
- **Inaccurate**: a system whose entanglement exceeds the cap is
  silently truncated; the user sees only the integrated
  truncation_error reported in tdvp_result_t
  (`src/algorithms/tensor_network/tdvp.h`) and has no feedback channel
  to widen the cap mid-simulation.

The adaptive-bond approach replaces the fixed cap with an
*entropy-feedback PID controller* (`src/algorithms/tensor_network/tdvp.c`)
that monitors the von Neumann entropy of the half-cut singular-value
spectrum at each bond after each two-site update, compares it to a
target accuracy budget, and adjusts the per-bond truncation threshold so
the bond grows or contracts to meet the budget.

Reference: ArXiv:2604.03960 (entropy-feedback bond control for
2TDVP).  The algorithm has direct precedent in the dynamical-bond
DMRG / TDVP literature; the v0.4.0 implementation in
`src/algorithms/tensor_network/tdvp.c` adopts the explicit
PID parametrisation rather than the older "double-and-trim"
heuristic, because the PID has better behaviour when the entropy
crosses gap-closing transitions.

## Algorithm

Inputs (configured via tdvp_adaptive_bond_config_t in
`src/algorithms/tensor_network/tdvp.h` and `tdvp_config_adaptive`):

- target_entropy_error ($\epsilon_S$): target absolute error on the
  block entropy after truncation.  Typical value 1e-3.
- kp, ki, kd: PID gains.  Defaults (0.5, 0.05, 0.1) per reference,
  validated by sweep.
- chi_floor, chi_ceiling: hard bounds on the per-bond dimension.
  Defaults (4, 4096).

At each two-site update on bond $b$ (`src/algorithms/tensor_network/tdvp.c`):

1. Compute the SVD $M = U \Sigma V^\dagger$ with no truncation.
2. Form the spectrum $\lambda_i = \sigma_i^2 / \sum_j \sigma_j^2$.
3. Compute the von Neumann entropy
   $S = -\sum_i \lambda_i \ln \lambda_i$.
4. Compute the truncation entropy of keeping the first $\chi$ values:
   $S_\chi = -\sum_{i \le \chi} \lambda_i \ln \lambda_i / Z_\chi$
   where $Z_\chi = \sum_{i \le \chi} \lambda_i$.
5. Define the error signal $e_b = S - S_\chi(\chi_b)$ at the current
   bond's working dimension $\chi_b$.
6. Update the PID state across calls (per bond, integrating across
   TDVP sweeps):
   - $\text{integral}_b \leftarrow \text{integral}_b + e_b \, \Delta t$
   - $\text{derivative}_b \leftarrow (e_b - e_b^{\text{prev}}) / \Delta t$
   - $\Delta\chi = k_p e_b + k_i \, \text{integral}_b + k_d \, \text{derivative}_b$
7. Pick $\chi_b^{\text{new}} = \text{clamp}(\text{round}(\chi_b + \alpha \, \Delta\chi / \epsilon_S), \chi_{\text{floor}}, \chi_{\text{ceiling}})$
   where $\alpha$ translates an entropy excess into a bond-dimension
   increment (typical $\alpha = 8$).
8. Truncate the spectrum to $\chi_b^{\text{new}}$ via `svd_compress`
   (`src/algorithms/tensor_network/tdvp.c`), matching the fixed-bond
   truncation configuration `svd_compress_config_fixed` in
   `src/algorithms/tensor_network/svd_compress.h`.

The PID state is per-bond; the integrator carries one
tdvp_bond_pid_state_t (`src/algorithms/tensor_network/tdvp.h`, defined
as `struct tdvp_bond_pid_state` in `src/algorithms/tensor_network/tdvp.c`)
per inter-site bond, persisting across TDVP sweeps.

## API surface

New configuration block in tdvp_config_t (`src/algorithms/tensor_network/tdvp.h`):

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

Added field:

```c
typedef struct {
    /* ... existing fields ... */
    tdvp_adaptive_bond_config_t adaptive_bond;
} tdvp_config_t;
```

Default constructor `tdvp_config_default`
(`src/algorithms/tensor_network/tdvp.h`) leaves adaptive_bond.enabled
set to false so existing callers behave identically.  A new helper
`tdvp_config_adaptive` (`src/algorithms/tensor_network/tdvp.h`):

```c
tdvp_config_t tdvp_config_adaptive(double target_entropy_error);
```

returns a configuration with adaptive_bond.enabled set to true and the
recommended PID gains.

Result reporting gains a per-bond chi histogram:

```c
typedef struct {
    /* ... existing tdvp_result_t fields ... */
    uint32_t *bond_chi_distribution; /* length n_bonds */
    uint32_t  n_bonds;
} tdvp_result_t;
```

Caller owns the bond_chi_distribution buffer; free it with
`tdvp_result_clear` (`src/algorithms/tensor_network/tdvp.h`) before
the result struct goes out of scope.

## Validation criteria and measured results

Four physics-validation criteria.  Each ships with a CTest-scope
unit test covering an 8-site model (calibrated to run cheaply under
CTest: `tests/unit/test_tdvp_adaptive_config.c`,
`tests/unit/test_tdvp_adaptive_energy_conservation.c`,
`tests/unit/test_tdvp_adaptive_tfim_ground.c`, and
`tests/unit/test_tdvp_adaptive_pid_stability.c`); the design-note
24-site targets live outside the unit-test surface as future
benchmark targets.

| # | Criterion | Test | Threshold | Observed |
|---|---|---|---|---|
| 1 | Legacy callers unchanged with `adaptive_bond.enabled = false` | `tests/unit/test_tdvp_adaptive_config.c` (5 cases) | bit-identical config | PASS |
| 2 | Real-time TDVP conserves energy under the controller | `tests/unit/test_tdvp_adaptive_energy_conservation.c` | `|E - E_0| / |E_0| < 5e-3` over 5 steps | **2.4 x 10^-5** |
| 3 | Imag-time TDVP converges to the DMRG ground state | `tests/unit/test_tdvp_adaptive_tfim_ground.c` | `|E - E_DMRG| / |E_DMRG| < 3%` after 30 steps on critical TFIM | **1.98%** at `tau = 1.5` |
| 4 | PID stable across `(kp, ki, kd)` sweep | `tests/unit/test_tdvp_adaptive_pid_stability.c` | >= 80% of `3 x 3 x 3` grid keeps `max_osc <= 4` | **27 / 27** (100%) |

Criterion (1) is mathematical (`tests/unit/test_tdvp_adaptive_config.c`):
the legacy fixed-bond path must remain bit-identical when the
controller is disabled.  Criterion (2)
(`tests/unit/test_tdvp_adaptive_energy_conservation.c`) follows from the
symplectic structure of two-site TDVP under a time-independent
Hamiltonian -- the PID changes which singular values are kept after each
two-site update but does not modify the Hamiltonian or the integration
step, so energy drift must remain inside the integrator's per-step
$O(dt^3)$ error envelope.  Criterion (3)
(`tests/unit/test_tdvp_adaptive_tfim_ground.c`) tests the substantive
use case for imag-time TDVP: the controller must not break the
projection onto the ground state.  Criterion (4)
(`tests/unit/test_tdvp_adaptive_pid_stability.c`) certifies the
controller is well-behaved across a meaningful gain window, not just at
the reference-paper defaults.

The validation suite cost an additional pre-existing fix in
`src/algorithms/tensor_network/tdvp.c`.  Earlier imag-time TDVP failed
with "Failed at site X (R->L)" after roughly five steps on Heisenberg
and immediately on TFIM, on both the legacy and adaptive paths.  Root
cause: each two-site $\exp(-H \, \Delta t) \theta$ update shrinks the
local tensor by $\sim \exp(-E_{\max} \Delta t)$, and the end-of-step
renormalisation fired too late to keep the inner SVD / Lanczos
well-conditioned.  Fixed in commit 1c7b100 (`src/algorithms/tensor_network/tdvp.c`)
by renormalising theta_evolved to unit Frobenius norm after each
`lanczos_expm` call -- mathematically equivalent (ground state
invariant under rescaling) and a defensive no-op on the norm-preserving
real-time path.

## Implementation status (shipped roadmap)

All seven milestones from the original design roadmap have shipped:

1. Added the tdvp_adaptive_bond_config_t struct + the
   `tdvp_config_adaptive` helper in
   `src/algorithms/tensor_network/tdvp.h`.
2. Carved the SVD compression call in
   `src/algorithms/tensor_network/tdvp.c` into the static helper
   tdvp_truncate_bond(const tensor_t *mat, const tdvp_config_t *cfg,
   struct tdvp_bond_pid_state *bond_state).
3. Implemented the PID update (`tdvp_pid_select_chi`) inside
   tdvp_truncate_bond in `src/algorithms/tensor_network/tdvp.c`.
4. Allocated and persisted the per-bond tdvp_bond_pid_state_t array
   (bond_states) in tdvp_engine_t
   (`src/algorithms/tensor_network/tdvp.h`).
5. Wired bond_chi_distribution and bond_chi_history into tdvp_result_t
   and tdvp_history_t (`src/algorithms/tensor_network/tdvp.h`).
6. Added the four validation tests:
   - `tests/unit/test_tdvp_adaptive_config.c` — fixed-cfg parity
   - `tests/unit/test_tdvp_adaptive_energy_conservation.c` — Heisenberg
   - `tests/unit/test_tdvp_adaptive_tfim_ground.c` — imag-time
   - `tests/unit/test_tdvp_adaptive_pid_stability.c` — gain sweep
7. Documented the contract in
   [`../reference/tdvp-api.md`](../reference/tdvp-api.md) and shipped
   wrappers exposing adaptive_bond support in both
   `bindings/python/moonlab/tdvp.py` and
   `bindings/rust/moonlab/src/tdvp.rs`.

## References

[1] *Adaptive bond TDVP via entropy-feedback PID*, arXiv:2604.03960.
[2] J. Haegeman et al., "Unifying time evolution and optimization
    with matrix product states", Phys. Rev. B **94**, 165116 (2016).
    Two-site TDVP foundation.
[3] U. Schollwöck, "The density-matrix renormalization group in the
    age of matrix product states", Ann. Phys. **326**, 96 (2011).
    Standard reference for the entanglement entropy / truncation
    error duality used in the PID error signal.
