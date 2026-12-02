# Time-Dependent Variational Principle (TDVP) — API reference

`src/algorithms/tensor_network/tdvp.h` and
`src/algorithms/tensor_network/tdvp.c` implement a two-site TDVP
integrator for matrix-product states (`tdvp_step`, `tdvp_evolve_to`).
Real-time evolution in `src/algorithms/tensor_network/tdvp.h` is
symplectic on the MPS manifold and conserves energy for
time-independent Hamiltonians, while imaginary-time evolution projects
toward the ground state as the variational counterpart to DMRG in the
long imaginary-time limit.

`src/algorithms/tensor_network/tdvp.h` also provides an entropy-feedback
PID controller (`tdvp_config_adaptive`,
`tdvp_adaptive_bond_config_default`) on top of the fixed-bond path
(`tdvp_config_default`), selecting each bond's truncation threshold
individually to meet a target entropy-error budget.

References:

- [1] J. Haegeman, C. Lubich, I. Oseledets, B. Vandereycken, and
      F. Verstraete, "Unifying time evolution and optimization
      with matrix product states", *Phys. Rev. B* **94**, 165116
      (2016).  Two-site / projector variant implemented in
      `src/algorithms/tensor_network/tdvp.c`.
- [2] arXiv:2604.03960 — entropy-feedback bond control for two-site
      TDVP, implemented by `tdvp_config_adaptive` in
      `src/algorithms/tensor_network/tdvp.h`.
- [3] U. Schollwoeck, "The density-matrix renormalization group in
      the age of matrix product states", *Ann. Phys.* **326**, 96
      (2011).  Background for MPS / MPO conventions in
      `src/algorithms/tensor_network/tdvp.h`.

## Concepts

`tdvp_engine_create` in `src/algorithms/tensor_network/tdvp.h` binds a
variational MPS state (tn_mps_state_t) and a Hamiltonian MPO (mpo_t).
At each `tdvp_step` call, the integrator sweeps left-to-right and then
right-to-left, evolving adjacent site pairs under
$\exp(\pm i H_{\text{eff}}\,\mathrm{d}t)$ (real time) or
$\exp(-H_{\text{eff}}\,\mathrm{d}t)$ (imaginary time) via
`lanczos_expm` and truncating the resulting two-site tensor with an SVD
(`src/algorithms/tensor_network/tdvp.c`).

When enabled by `tdvp_config_adaptive`, each truncation in
`src/algorithms/tensor_network/tdvp.c` runs through a PID controller
that monitors the von Neumann entropy of the post-SVD spectrum and
adjusts per-bond dimension $\chi$ to keep $|S - S_\chi|$ near
target_entropy_error.  The controller state is stored as one
struct `tdvp_bond_pid_state` slot per inter-site bond, owned by the
engine created by `tdvp_engine_create` and persisted across `tdvp_step`
sweeps.

## Configuration

```c
typedef enum {
    TDVP_REAL_TIME,
    TDVP_IMAGINARY_TIME
} tdvp_evolution_type_t;

typedef enum {
    TDVP_ONE_SITE,
    TDVP_TWO_SITE
} tdvp_variant_t;

typedef enum {
    INTEGRATOR_LANCZOS,
    INTEGRATOR_RUNGE_KUTTA,
    INTEGRATOR_EXPOKIT
} integrator_type_t;
```

### Adaptive-bond controller (since v0.4)

```c
typedef struct {
    bool enabled;
    double target_entropy_error;
    double kp;
    double ki;
    double kd;
    uint32_t chi_floor;
    uint32_t chi_ceiling;
    double alpha;
} tdvp_adaptive_bond_config_t;

tdvp_adaptive_bond_config_t
tdvp_adaptive_bond_config_default(double target_entropy_error);
tdvp_adaptive_bond_config_t
tdvp_adaptive_bond_config_disabled(void);
```

`tdvp_adaptive_bond_config_default` in
`src/algorithms/tensor_network/tdvp.h` returns the reference-paper
gains (kp = 0.5, ki = 0.05, kd = 0.1, chi_floor = 4, chi_ceiling = 4096,
alpha = 8.0).  Use `tdvp_adaptive_bond_config_default` directly when
wiring adaptive TDVP into a new pipeline and tune gains afterwards if
a model has a different entanglement profile
(`src/algorithms/tensor_network/tdvp.h`).

### Top-level config

```c
typedef struct {
    tdvp_evolution_type_t evolution_type;
    tdvp_variant_t variant;
    integrator_type_t integrator;

    double dt;
    uint32_t max_bond_dim;
    double svd_cutoff;
    uint32_t lanczos_max_iter;
    double lanczos_tol;
    bool normalize;
    bool verbose;

    tdvp_adaptive_bond_config_t adaptive_bond;  /* since v0.4 */
} tdvp_config_t;

tdvp_config_t tdvp_config_default(void);
tdvp_config_t tdvp_config_adaptive(double target_entropy_error);
```

`tdvp_config_default` leaves the adaptive controller disabled, so legacy
callers see bit-identical behavior to the fixed-bond path
(`src/algorithms/tensor_network/tdvp.h`).  `tdvp_config_adaptive`
enables the PID controller at the reference gains and raises
max_bond_dim to chi_ceiling so the outer-bound safety cap still applies
(`src/algorithms/tensor_network/tdvp.h`).

## Result and history

```c
typedef struct {
    double time;
    double energy;
    double norm;
    double truncation_error;
    uint32_t max_bond_dim;
    double step_time;

    /* Since v0.4: per-bond chi snapshot from the adaptive
     * controller.  Heap-owned; length n_bonds = num_qubits - 1
     * when adaptive_bond.enabled, NULL otherwise. */
    uint32_t *bond_chi_distribution;
    uint32_t  n_bonds;
} tdvp_result_t;

void tdvp_result_clear(tdvp_result_t *result);
```

`tdvp_result_clear` frees bond_chi_distribution and zeroes the
tdvp_result_t struct in place (`src/algorithms/tensor_network/tdvp.h`).
`tdvp_result_clear` is idempotent and safe on a zero-initialised result,
and must be called before a stack-allocated tdvp_result_t goes out of
scope to prevent leaking the bond-chi buffer
(`src/algorithms/tensor_network/tdvp.h`).

```c
typedef struct {
    double *times;
    double *energies;
    double *norms;
    double *observables;
    uint32_t num_steps;
    uint32_t capacity;

    /* Since v0.4: row-major capacity * n_bonds buffer of per-bond
     * chi snapshots.  Entry (step, bond) lives at
     * step * n_bonds + bond.  NULL on the legacy path. */
    uint32_t *bond_chi_history;
    uint32_t  n_bonds;
} tdvp_history_t;

tdvp_history_t *tdvp_history_create(uint32_t initial_capacity);
void            tdvp_history_free(tdvp_history_t *hist);
void            tdvp_history_add(tdvp_history_t *hist,
                                 const tdvp_result_t *result);
```

`tdvp_history_add` lazy-allocates the chi history buffer on the first
added result that carries a distribution; legacy histories pay no extra
memory (`src/algorithms/tensor_network/tdvp.h`).

## Engine

```c
typedef struct {
    tn_mps_state_t *mps;
    mpo_t *mpo;
    dmrg_environments_t *env;
    tdvp_config_t config;
    double current_time;
    tdvp_bond_pid_state_t *bond_states;   /* since v0.4 */
    uint32_t num_bond_states;             /* since v0.4 */
} tdvp_engine_t;

tdvp_engine_t *tdvp_engine_create(tn_mps_state_t *mps,
                                   mpo_t *mpo,
                                   const tdvp_config_t *config);
void           tdvp_engine_free(tdvp_engine_t *engine);

int tdvp_step(tdvp_engine_t *engine, tdvp_result_t *result);
int tdvp_evolve_to(tdvp_engine_t *engine, double target_time,
                   tdvp_history_t *history);

uint32_t tdvp_bond_chi(const tdvp_engine_t *engine, uint32_t bond);
void     tdvp_set_dt(tdvp_engine_t *engine, double dt);
double   tdvp_get_time(const tdvp_engine_t *engine);
```

`tdvp_step` advances the state by one step dt; when adaptive bond
control is enabled the result's bond_chi_distribution is populated from
the engine bond states, and on the legacy path it remains NULL with
n_bonds equal to 0 (`src/algorithms/tensor_network/tdvp.h`).

`tdvp_bond_chi` reads the current PID-selected chi for a given
inter-site bond and returns 0 when the controller is disabled or the
bond index is out of range (`src/algorithms/tensor_network/tdvp.h`).

## Language bindings

### Python (moonlab.tdvp, since v0.4)

```python
from moonlab.tdvp import (
    TdvpConfig, TdvpEngine, EvolutionType,
    mpo_heisenberg, mpo_tfim, random_mps,
)

mpo = mpo_heisenberg(num_sites=8, J=1.0, Delta=1.0)
mps = random_mps(num_sites=8, chi_init=8, max_bond_dim=32)

config = TdvpConfig.adaptive(target_entropy_error=1e-3)
config.evolution_type = EvolutionType.IMAGINARY_TIME
config.dt = 0.05

engine = TdvpEngine(mps, mpo, config)
for step in range(30):
    result = engine.step()
    print(step, result.energy, result.bond_chi_distribution)
```

Python wrapper surface in `bindings/python/moonlab/tdvp.py`:

- Enums in `bindings/python/moonlab/tdvp.py`: EvolutionType, Variant,
  IntegratorType.
- Config classes in `bindings/python/moonlab/tdvp.py`:
  TdvpAdaptiveBondConfig and TdvpConfig with class methods default and
  adaptive.
- Result class in `bindings/python/moonlab/tdvp.py`: TdvpResult
  dataclass exposing bond_chi_distribution as a NumPy uint32 array.
- Engine class in `bindings/python/moonlab/tdvp.py`: TdvpEngine with
  step (returning TdvpResult) and bond_chi methods.
- Hamiltonian factories in `bindings/python/moonlab/tdvp.py`:
  mpo_heisenberg and mpo_tfim.
- Initial state helper in `bindings/python/moonlab/tdvp.py`: random_mps.

The Python bindings in `bindings/python/moonlab/tdvp.py` are exercised
by `bindings/python/tests/test_tdvp.py` (9 cases covering config
defaults, adaptive gains, lifecycle, legacy and adaptive engine paths,
real-time energy conservation, imaginary-time convergence, and module
exports).

### Rust (moonlab::tdvp, since v0.4.1-prep)

```rust
use moonlab::tdvp::{
    EvolutionType, Mpo, Mps, TdvpConfig, TdvpEngine,
};

let mpo = Mpo::heisenberg(8, 1.0, 1.0, 0.0)?;
let mps = Mps::random(8, /*chi_init=*/8, /*max_bond=*/32, 1e-12)?;

let mut config = TdvpConfig::adaptive(1e-3);
config.evolution_type = EvolutionType::ImaginaryTime;
config.dt = 0.05;

let mut engine = TdvpEngine::new(mps, mpo, config)?;
for _ in 0..30 {
    let result = engine.step()?;
    println!(
        "E = {:+.6}, chi = {:?}",
        result.energy, result.bond_chi_distribution
    );
}
```

Rust wrapper surface in `bindings/rust/moonlab/src/tdvp.rs`:

- Enums in `bindings/rust/moonlab/src/tdvp.rs`: EvolutionType
  (RealTime / ImaginaryTime), Variant (OneSite / TwoSite), and
  IntegratorType (Lanczos / RungeKutta / Expokit), laid out to match
  the C ABI in `src/algorithms/tensor_network/tdvp.h`.
- Config builders in `bindings/rust/moonlab/src/tdvp.rs`:
  TdvpAdaptiveBondConfig (reference and disabled factories) and
  TdvpConfig (default_legacy and adaptive builders).
- TdvpResult owned snapshot in `bindings/rust/moonlab/src/tdvp.rs`
  storing bond_chi_distribution as a u32 vector.
- RAII handles in `bindings/rust/moonlab/src/tdvp.rs`: Mpo::heisenberg,
  Mpo::tfim, and Mps::random.
- TdvpEngine in `bindings/rust/moonlab/src/tdvp.rs` wrapping
  `tdvp_engine_create`, `tdvp_step`, and `tdvp_bond_chi`.

The Rust binding in `bindings/rust/moonlab/src/tdvp.rs` is exercised
by five unit tests and by the worked example program at
`bindings/rust/moonlab/examples/tdvp_demo.rs`.

## Acceptance tests

The test suite mirrors the four criteria in
`docs/research/adaptive_bond_tdvp.md`, with threshold values from that
design note and observed v0.4.0 measurements pinned in
`tests/unit/test_tdvp_adaptive_config.c`,
`tests/unit/test_tdvp_adaptive_energy_conservation.c`,
`tests/unit/test_tdvp_adaptive_tfim_ground.c`, and
`tests/unit/test_tdvp_adaptive_pid_stability.c`.

| # | Criterion | Test | Threshold | Observed |
|---|---|---|---|---|
| 1 | Legacy callers unchanged with `adaptive_bond.enabled = false` | `tests/unit/test_tdvp_adaptive_config.c` (5 cases) | bit-identical | PASS |
| 2 | Real-time TDVP conserves energy under the controller | `tests/unit/test_tdvp_adaptive_energy_conservation.c` | `|E - E_0| / |E_0| < 5e-3` over 5 steps | **2.4 x 10^-5** |
| 3 | Imag-time TDVP converges to the DMRG ground state | `tests/unit/test_tdvp_adaptive_tfim_ground.c` | `|E - E_DMRG| / |E_DMRG| < 3%` after 30 steps | **1.98%** |
| 4 | PID stable across `(kp, ki, kd)` sweep | `tests/unit/test_tdvp_adaptive_pid_stability.c` | >= 80% of 3 x 3 x 3 grid keeps `max_osc <= 4` | **27 / 27** |

Cross-binding end-to-end coverage:

- `bindings/python/tests/test_tdvp.py` (9 cases).
- `bindings/rust/moonlab/src/tdvp.rs` (5 unit test cases).

## Implementation notes

### Imaginary-time stability fix (v0.4.0)

In `src/algorithms/tensor_network/tdvp.c`, each two-site
$\exp(-H\,\mathrm{d}t)\,\theta$ update during imaginary-time `tdvp_step`
shrinks the local tensor by $\sim \exp(-E_{\max}\,\mathrm{d}t)$, so
with $2(n-1)$ updates per step, waiting until the end of the step to
renormalize left inner `lanczos_expm` / SVD numerics poorly
conditioned.  The fix in `src/algorithms/tensor_network/tdvp.c`
renormalizes the evolved two-site tensor to unit Frobenius norm after
each `lanczos_expm` call, which preserves the ground state up to global
rescaling on the imaginary-time path and is a defensive no-op on the
unitary real-time path.

With per-update renormalization in `src/algorithms/tensor_network/tdvp.c`,
imaginary-time `tdvp_step` runs cleanly past 50 steps of Heisenberg (n=8)
and 30 steps of TFIM (g=1) under `tdvp_config_adaptive`, reaching the
convergence targets in `docs/research/adaptive_bond_tdvp.md`.

### Known caveat (`tdvp_evolve_with_observables`)

Note that `tdvp_evolve_with_observables` in
`src/algorithms/tensor_network/tdvp.c` mutates the caller's configured
dt on the final partial step; prefer `tdvp_evolve_to_with_observable` in
`src/algorithms/tensor_network/tdvp.h` for new code.

## See also

- `docs/research/adaptive_bond_tdvp.md` — design note and
  acceptance criteria for the v0.4 PID controller.
- `src/algorithms/tensor_network/dmrg.h` — DMRG and the MPS / MPO
  factories (`mpo_heisenberg_create`, `mpo_tfim_create`,
  `dmrg_init_random_mps`).
- `src/algorithms/tensor_network/svd_compress.h` — SVD compression
  primitive used by the truncation helper.
