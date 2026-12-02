# Sparse Pauli Algebra & Heisenberg SPD — API reference

`src/core/pauli_sparse.h` (include guard `MOONLAB_PAULI_SPARSE_H`) and
`src/core/pauli_sparse.c` implement K1 wide symplectic sparse Pauli
algebra up to `MOONLAB_PAULI_MAX_QUBITS` (1024) qubits and Heisenberg-picture
Sparse Pauli Dynamics (SPD) with certified L1 operator-norm truncation
bounds.

## Tier-2 status, visibility, and known defects

- **Engineering tier (Tier 2)**: `src/core/pauli_sparse.h` and
  `src/core/pauli_sparse.c` are classified as Tier-2 v1.4.0 frontier
  modules because of an open-addressing tombstone defect in
  `src/core/pauli_sparse.c`.
- **Tombstone rehash infinite-loop defect (commit 33115942)**: In
  `src/core/pauli_sparse.c`, `moonlab_pauli_sum_add` and
  `moonlab_pauli_sum_scale` replace cancelled terms with tombstones
  (states[slot] = 2) and decrement the live count without tracking a
  separate tombstone count, and `moonlab_pauli_sum_add` only invokes a
  rehash when the live count exceeds 60% of capacity.  Under repeated
  pruning or cancellation, tombstones can saturate every slot while the
  live count stays below the rehash threshold, causing the
  states[slot] != 0 probe loop in `moonlab_pauli_sum_add` and
  `moonlab_pauli_sum_get` to spin infinitely.
- **Shared-library visibility (`MOONLAB_API`)**: None of the
  declarations in `src/core/pauli_sparse.h` carry `MOONLAB_API`
  (`src/applications/moonlab_api.h`), so when Moonlab is compiled with
  hidden visibility (QSIM_HIDDEN_VISIBILITY=ON in `CMakeLists.txt`),
  `moonlab_pauli_sum_create` and all sibling symbols in
  `src/core/pauli_sparse.h` are hidden from shared-library consumers and
  available only via static linking or default-visibility builds.
- **Compiler intrinsics**: `moonlab_pauli_weight`,
  `moonlab_pauli_commutes`, and `moonlab_pauli_mul` in
  `src/core/pauli_sparse.c` call __builtin_popcountll directly.

## Constants and bit-packed representation

`src/core/pauli_sparse.h` packs each 1024-qubit Hermitian Pauli string
into two 16-word symplectic bit arrays (`MOONLAB_PAULI_MAX_QUBITS` =
1024, `MOONLAB_PAULI_WORDS` = 16).

| Symbol | Kind | Value / Definition | Purpose |
|--------|------|--------------------|---------|
| `MOONLAB_PAULI_SPARSE_H` | macro | include guard | Header guard for `src/core/pauli_sparse.h` |
| `MOONLAB_PAULI_MAX_QUBITS` | macro | `1024u` | Maximum supported qubit count |
| `MOONLAB_PAULI_WORDS` | macro | `MOONLAB_PAULI_MAX_QUBITS / 64u` (`16u`) | 64-bit word count per bitplane |
| `MOONLAB_P_I` | enum constant | `0` | Identity `(x=0, z=0)` in `enum moonlab_pauli_op` |
| `MOONLAB_P_X` | enum constant | `1` | Pauli X `(x=1, z=0)` in `enum moonlab_pauli_op` |
| `MOONLAB_P_Z` | enum constant | `2` | Pauli Z `(x=0, z=1)` in `enum moonlab_pauli_op` |
| `MOONLAB_P_Y` | enum constant | `3` | Pauli Y `(x=1, z=1)` in `enum moonlab_pauli_op` |

## Data structures

`src/core/pauli_sparse.h` declares enum `moonlab_pauli_op` and four
tagged structs (struct `moonlab_pauli_str`, struct `moonlab_pauli_term`,
struct `moonlab_pauli_sum`, and struct `moonlab_spd_config`):

```c
#include "core/pauli_sparse.h"

typedef enum moonlab_pauli_op {
    MOONLAB_P_I = 0,
    MOONLAB_P_X = 1,
    MOONLAB_P_Z = 2,
    MOONLAB_P_Y = 3
} moonlab_pauli_op_t;

typedef struct moonlab_pauli_str {
    uint64_t x[MOONLAB_PAULI_WORDS];
    uint64_t z[MOONLAB_PAULI_WORDS];
} moonlab_pauli_str_t;

typedef struct moonlab_pauli_term {
    moonlab_pauli_str_t key;
    double _Complex coeff;
} moonlab_pauli_term_t;

typedef struct moonlab_pauli_sum {
    size_t num_qubits;
    moonlab_pauli_str_t* keys;
    double _Complex* coeffs;
    uint8_t* states;
    size_t cap;
    size_t count;
    double trunc_l1_bound;
} moonlab_pauli_sum_t;

typedef struct moonlab_spd_config {
    size_t max_weight;
    size_t max_terms;
    double coeff_threshold;
} moonlab_spd_config_t;
```

| C Type | Underlying Tag | Role |
|--------|----------------|------|
| `moonlab_pauli_op_t` | `enum moonlab_pauli_op` | Single-qubit Pauli selector |
| `moonlab_pauli_str_t` | `struct moonlab_pauli_str` | 1024-qubit symplectic `(x, z)` bitstring |
| `moonlab_pauli_term_t` | `struct moonlab_pauli_term` | Exported `(key, coeff)` pair |
| `moonlab_pauli_sum_t` | `struct moonlab_pauli_sum` | Open-addressed sparse linear combination |
| `moonlab_spd_config_t` | `struct moonlab_spd_config` | Weight, term-cap, and coefficient truncation thresholds |

## Pauli string primitives

`src/core/pauli_sparse.h` defines seven bitwise primitives operating on
struct `moonlab_pauli_str`:

- `moonlab_pauli_identity`: zeroes all words of a struct `moonlab_pauli_str`
  to the identity string (`src/core/pauli_sparse.h`).
- `moonlab_pauli_set`: sets qubit q to an enum `moonlab_pauli_op` value
  when q is below `MOONLAB_PAULI_MAX_QUBITS` (`src/core/pauli_sparse.h`).
- `moonlab_pauli_get`: reads the enum `moonlab_pauli_op` factor on
  qubit q, returning identity when q is out of range
  (`src/core/pauli_sparse.h`).
- `moonlab_pauli_weight`: counts non-identity qubits across
  `MOONLAB_PAULI_WORDS` (`src/core/pauli_sparse.h`).
- `moonlab_pauli_is_diagonal`: returns true iff all x words are zero
  (`src/core/pauli_sparse.h`).
- `moonlab_pauli_commutes`: computes the symplectic inner product parity
  between two struct `moonlab_pauli_str` operands
  (`src/core/pauli_sparse.h`).
- `moonlab_pauli_mul`: computes the product of two
  struct `moonlab_pauli_str` operands and returns phase mod 4 in
  {0, 1, 2, 3} representing {+1, +i, -1, -i} (`src/core/pauli_sparse.h`).

```c
void moonlab_pauli_identity(moonlab_pauli_str_t* p);
void moonlab_pauli_set(moonlab_pauli_str_t* p, size_t q, moonlab_pauli_op_t op);
moonlab_pauli_op_t moonlab_pauli_get(const moonlab_pauli_str_t* p, size_t q);
size_t moonlab_pauli_weight(const moonlab_pauli_str_t* p);
bool moonlab_pauli_is_diagonal(const moonlab_pauli_str_t* p);
bool moonlab_pauli_commutes(const moonlab_pauli_str_t* a, const moonlab_pauli_str_t* b);
uint8_t moonlab_pauli_mul(const moonlab_pauli_str_t* a,
                          const moonlab_pauli_str_t* b,
                          moonlab_pauli_str_t* out);
```

## Sparse Pauli sum lifecycle and algebra

`src/core/pauli_sparse.h` provides nine lifecycle and algebraic
operations on struct `moonlab_pauli_sum`:

| Function | Purpose |
|----------|---------|
| `moonlab_pauli_sum_create` | Allocate a sparse sum for up to `MOONLAB_PAULI_MAX_QUBITS` qubits |
| `moonlab_pauli_sum_free` | Free internal buffers and handle (NULL-safe) |
| `moonlab_pauli_sum_clone` | Deep-copy live terms and `trunc_l1_bound` |
| `moonlab_pauli_sum_add` | Accumulate `coeff * P`, deleting entries below `1e-14` |
| `moonlab_pauli_sum_get` | Look up coefficient of a `struct moonlab_pauli_str` |
| `moonlab_pauli_sum_scale` | Multiply all live coefficients by a complex scalar |
| `moonlab_pauli_sum_mul` | Multiply two `struct moonlab_pauli_sum` operators dropping terms below `drop_tol` |
| `moonlab_pauli_sum_l1_norm` | Compute sum of absolute coefficient magnitudes |
| `moonlab_pauli_sum_export` | Copy live entries into a `struct moonlab_pauli_term` buffer |

```c
moonlab_pauli_sum_t* moonlab_pauli_sum_create(size_t num_qubits, size_t initial_cap);
void moonlab_pauli_sum_free(moonlab_pauli_sum_t* sum);
moonlab_pauli_sum_t* moonlab_pauli_sum_clone(const moonlab_pauli_sum_t* src);
int moonlab_pauli_sum_add(moonlab_pauli_sum_t* sum, const moonlab_pauli_str_t* p, double _Complex coeff);
double _Complex moonlab_pauli_sum_get(const moonlab_pauli_sum_t* sum, const moonlab_pauli_str_t* p);
int moonlab_pauli_sum_scale(moonlab_pauli_sum_t* sum, double _Complex factor);
moonlab_pauli_sum_t* moonlab_pauli_sum_mul(const moonlab_pauli_sum_t* a,
                                           const moonlab_pauli_sum_t* b,
                                           double drop_tol);
double moonlab_pauli_sum_l1_norm(const moonlab_pauli_sum_t* sum);
size_t moonlab_pauli_sum_export(const moonlab_pauli_sum_t* sum,
                                moonlab_pauli_term_t* out_terms,
                                size_t max_terms);
```

## Heisenberg Sparse Pauli Dynamics (SPD)

`src/core/pauli_sparse.h` evolves an observable struct `moonlab_pauli_sum`
in the Heisenberg picture ($O \mapsto U^\dagger O U$ and adjoint noise
$O \mapsto \mathcal{E}^\dagger(O)$), accumulating discarded L1
operator-norm weight into the sum's truncation bound field:

- `moonlab_spd_config_default`: populates a struct `moonlab_spd_config`
  with default truncation thresholds (`src/core/pauli_sparse.h`).
- `moonlab_spd_apply_h`, `moonlab_spd_apply_s`, `moonlab_spd_apply_sdg`,
  `moonlab_spd_apply_cnot`, `moonlab_spd_apply_cz`: exact Heisenberg
  Clifford conjugation on a struct `moonlab_pauli_sum` without branching
  (`src/core/pauli_sparse.h`).
- `moonlab_spd_apply_pauli_rot`: applies exact Pauli-rotation conjugation
  and prunes terms violating struct `moonlab_spd_config`, adding discarded
  coefficient magnitudes to the certified L1 truncation bound
  (`src/core/pauli_sparse.h`).
- `moonlab_spd_apply_depolarizing`, `moonlab_spd_apply_dephasing`,
  `moonlab_spd_apply_amplitude_damping`: apply single-qubit adjoint
  noise channels to a struct `moonlab_pauli_sum`
  (`src/core/pauli_sparse.h`).
- `moonlab_spd_expect_zero`: evaluates the exact expectation value in the
  all-zero computational basis state by summing coefficients of diagonal
  terms where `moonlab_pauli_is_diagonal` holds
  (`src/core/pauli_sparse.h`).
- `moonlab_spd_tfim_2d_quench`: executes a 1D/2D transverse-field Ising
  Trotter quench with optional depolarizing noise up to
  `MOONLAB_PAULI_MAX_QUBITS` qubits (`src/core/pauli_sparse.h`).

```c
void moonlab_spd_config_default(moonlab_spd_config_t* cfg);
int moonlab_spd_apply_h(moonlab_pauli_sum_t* sum, size_t q);
int moonlab_spd_apply_s(moonlab_pauli_sum_t* sum, size_t q);
int moonlab_spd_apply_sdg(moonlab_pauli_sum_t* sum, size_t q);
int moonlab_spd_apply_cnot(moonlab_pauli_sum_t* sum, size_t ctrl, size_t target);
int moonlab_spd_apply_cz(moonlab_pauli_sum_t* sum, size_t q0, size_t q1);
int moonlab_spd_apply_pauli_rot(moonlab_pauli_sum_t* sum,
                                const moonlab_pauli_str_t* generator,
                                double theta,
                                const moonlab_spd_config_t* cfg);
int moonlab_spd_apply_depolarizing(moonlab_pauli_sum_t* sum, size_t q, double p);
int moonlab_spd_apply_dephasing(moonlab_pauli_sum_t* sum, size_t q, double p);
int moonlab_spd_apply_amplitude_damping(moonlab_pauli_sum_t* sum, size_t q, double gamma);
double moonlab_spd_expect_zero(const moonlab_pauli_sum_t* sum);
int moonlab_spd_tfim_2d_quench(size_t rows, size_t cols,
                               double J, double h,
                               double dt, size_t trotter_steps,
                               double depol_p,
                               const moonlab_pauli_str_t* observable,
                               const moonlab_spd_config_t* cfg,
                               double* out_expectation,
                               double* out_trunc_bound,
                               size_t* out_final_terms);
```

## See also

- [Error codes](error-codes.md) — generic status convention in
  `src/utils/moonlab_status.h` (note `src/core/pauli_sparse.h` functions
  return 0 on success and -1 on invalid arguments or allocation failure).
- [MPDO API](mpdo-api.md) — Schrödinger-picture matrix-product density
  operator noise simulator in `src/quantum/noise_mpdo.h`.
- `src/core/pauli_sparse.h` and `src/core/pauli_sparse.c` — header and
  implementation sources.
