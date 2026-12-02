# Matrix-Product Density Operator (MPDO) API Reference

`src/quantum/noise_mpdo.h` and `src/quantum/noise_mpdo.c` implement a
polynomial-cost noisy circuit simulator using the matrix-product
representation of the density matrix. The design targets local-noise
circuits in quasi-1D layouts up to ~100 qubits at single-qubit error
rates near 1e-3 (`src/quantum/noise_mpdo.h`).

In `src/quantum/noise_mpdo.h`, the module is at scaffold status (v0.3.0),
exposing lifecycle functions (`moonlab_mpdo_create`, `moonlab_mpdo_free`,
`moonlab_mpdo_clone`), introspection, single-site Pauli expectations
(`moonlab_mpdo_expect_pauli_1q`), and single-qubit Kraus channels
(`moonlab_mpdo_apply_kraus_1q`); two-qubit Kraus channels with singular
value decomposition (SVD) bond truncation are deferred.

## Concepts

`moonlab_mpdo_t` in `src/quantum/noise_mpdo.h` stores a noisy n-qubit
density matrix rho as a matrix-product state (MPS) of superoperators.
Each site tensor in `src/quantum/noise_mpdo.c` has a 4-dimensional
physical leg holding the vectorized local 2x2 density block:

```
vec(rho_i) = (rho_00, rho_01, rho_10, rho_11)
```

and a left/right virtual bond of dimension chi capturing site-site
correlations (`src/quantum/noise_mpdo.h`).  `moonlab_mpdo_apply_kraus_1q`
acts as a 4x4 superoperator on the physical leg in O(chi^2) time without
changing the bond dimension.  Two-qubit channels and two-qubit gates
requiring local SVD truncation are not yet implemented in
`src/quantum/noise_mpdo.h`.

The bond-dim cap is fixed at `moonlab_mpdo_create` time; truncation
during multi-site operations (when implemented) will not exceed it.

## Lifecycle

```c
typedef struct moonlab_mpdo_t moonlab_mpdo_t;

typedef enum {
    MPDO_SUCCESS    = 0,
    MPDO_ERR_INVALID = -1,
    MPDO_ERR_QUBIT   = -2,
    MPDO_ERR_OOM     = -3,
    MPDO_ERR_BACKEND = -4,
} mpdo_error_t;

moonlab_mpdo_t* moonlab_mpdo_create(uint32_t num_qubits,
                                     uint32_t max_bond_dim);
void            moonlab_mpdo_free(moonlab_mpdo_t* m);
moonlab_mpdo_t* moonlab_mpdo_clone(const moonlab_mpdo_t* m);
```

`moonlab_mpdo_create` initializes the state in the all-zero product state
$|0\ldots 0\rangle\langle 0\ldots 0|$ at bond dimension chi = 1.  A cap
of max_bond_dim = 32 is recommended in `src/quantum/noise_mpdo.h` for
~50-qubit local-noise circuits.

## Introspection

```c
uint32_t moonlab_mpdo_num_qubits(const moonlab_mpdo_t*);
uint32_t moonlab_mpdo_max_bond_dim(const moonlab_mpdo_t*);
uint32_t moonlab_mpdo_current_bond_dim(const moonlab_mpdo_t*);
double   moonlab_mpdo_trace(const moonlab_mpdo_t*);
```

`moonlab_mpdo_trace` computes $\mathrm{Tr}(\rho)$, which should equal 1 to
within roundoff for a completely positive trace-preserving (CPTP) evolved
state; deviations indicate truncation error or implementation bugs
(`src/quantum/noise_mpdo.h`).

## General Kraus channels

```c
typedef double _Complex mpdo_complex_t;

mpdo_error_t moonlab_mpdo_apply_kraus_1q(moonlab_mpdo_t* state,
                                          uint32_t qubit,
                                          const mpdo_complex_t* kraus,
                                          uint32_t num_kraus);
```

`moonlab_mpdo_apply_kraus_1q` takes Kraus operators stored as a flat
row-major array of shape num_kraus x 2 x 2 (`src/quantum/noise_mpdo.h`).
The applied superoperator channel is $\rho \mapsto \sum_a K_a \rho K_a^\dagger$
(`src/quantum/noise_mpdo.h`).  The caller must ensure completeness
$\sum_a K_a^\dagger K_a = I$, which can be checked numerically using
`noise_kraus_completeness_deviation` from `src/quantum/noise.h`.

## Named single-qubit channels

Each named helper in `src/quantum/noise_mpdo.h` builds the Kraus
representation using the parameter conventions from `src/quantum/noise.h`:

```c
mpdo_error_t moonlab_mpdo_apply_depolarizing_1q(moonlab_mpdo_t* state, uint32_t qubit, double p);
mpdo_error_t moonlab_mpdo_apply_amplitude_damping_1q(moonlab_mpdo_t* state, uint32_t qubit, double gamma);
mpdo_error_t moonlab_mpdo_apply_phase_damping_1q(moonlab_mpdo_t* state, uint32_t qubit, double lambda);
mpdo_error_t moonlab_mpdo_apply_bit_flip_1q(moonlab_mpdo_t* state, uint32_t qubit, double p);
mpdo_error_t moonlab_mpdo_apply_phase_flip_1q(moonlab_mpdo_t* state, uint32_t qubit, double p);
mpdo_error_t moonlab_mpdo_apply_bit_phase_flip_1q(moonlab_mpdo_t* state, uint32_t qubit, double p);
```

| channel | Kraus | physical effect |
|---|---|---|
| depolarizing | `(1-p) I + p/3 (X.X + Y.Y + Z.Z)` | `<Z> -> 1 - 4p/3` on `|0>` |
| amplitude_damping (T1) | `K_0 = diag(1, sqrt(1-gamma)), K_1 = sqrt(gamma) |0><1|` | gamma=1 resets to `|0>` |
| phase_damping (T2) | `K_0 = diag(1, sqrt(1-lambda)), K_1 = sqrt(lambda) |1><1|` | preserves `<Z>`, damps `<X>` and `<Y>` |
| bit_flip | `(1-p) I + p X` | `<Z> -> (1-2p) <Z>` |
| phase_flip | `(1-p) I + p Z` | `<X> -> (1-2p) <X>` |
| bit_phase_flip | `(1-p) I + p Y` | flips both `<X>` and `<Z>` |

## Observables

```c
mpdo_error_t moonlab_mpdo_expect_pauli_1q(const moonlab_mpdo_t* state,
                                           uint32_t qubit,
                                           uint8_t  pauli_code,
                                           double*  out_expval);
```

`moonlab_mpdo_expect_pauli_1q` accepts pauli_code in {0=I, 1=X, 2=Y, 3=Z}
and returns $\mathrm{Tr}(\rho P_q)$ as a real number in
`src/quantum/noise_mpdo.h`.

## Example

```c
#include "quantum/noise_mpdo.h"
#include <stdio.h>

int main(void) {
    moonlab_mpdo_t* m = moonlab_mpdo_create(/*qubits=*/3,
                                            /*max_bond=*/16);
    /* Apply X to qubit 1 then depolarising at p=0.4. */
    const mpdo_complex_t X[4] = { 0.0, 1.0, 1.0, 0.0 };
    moonlab_mpdo_apply_kraus_1q(m, 1, X, 1);
    moonlab_mpdo_apply_depolarizing_1q(m, 1, 0.4);

    double z = 0.0;
    moonlab_mpdo_expect_pauli_1q(m, 1, /*Z=*/3, &z);
    printf("<Z_1> = %.6f (expected -1 + 4*0.4/3 = -0.4667)\n", z);
    /* prints -0.4667 to machine precision */

    moonlab_mpdo_free(m);
    return 0;
}
```

## Language bindings

- **Python** (`bindings/python/moonlab/mpdo.py`): the Mpdo class wraps the
  single-qubit C surface (`moonlab_mpdo_apply_kraus_1q`, named channels,
  and `moonlab_mpdo_expect_pauli_1q`), validated by
  `bindings/python/tests/test_mpdo.py` (10 cases at 1e-12).
- **Rust** (`bindings/rust/moonlab/src/mpdo.rs`): the Mpdo struct exposes
  the same C surface in `src/quantum/noise_mpdo.h` with RAII handle
  management and unit tests in `bindings/rust/moonlab/src/mpdo.rs`.

## Roadmap

- Two-qubit Kraus channels with SVD-based bond truncation are planned for
  `src/quantum/noise_mpdo.h`.
- Wrappers for `noise_correlated_two_qubit_pauli` in `src/quantum/noise.h`
  are planned for `src/quantum/noise_mpdo.h`.
- A high-level noisy circuit runner driven by a calibrated noise model
  from `src/quantum/noise.h` is not yet implemented in
  `src/quantum/noise_mpdo.h`.

## See also

- `src/quantum/noise.h`: pure-state Kraus channel reference
  implementation; conventions match `src/quantum/noise_mpdo.h`, enabling
  small-system cross-checks.
- `tests/unit/test_mpdo_smoke.c`: nine-case smoke test at 1e-12.
- `docs/tutorials/mpdo_noise.md`: worked tutorial with primary-source
  citations.
- `docs/reference/qgt-api.md`: sister v0.3 module (quantum geometric
  tensor).
