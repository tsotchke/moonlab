# Non-Dense, Clifford, and Pauli-Frame Backends API

Moonlab's K0 non-dense state-vector substrate is declared in [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h), and the stabilizer and Pauli-frame simulators are declared in [`src/backends/clifford/clifford.h`](../../src/backends/clifford/clifford.h) and [`src/backends/clifford/pauli_frame.h`](../../src/backends/clifford/pauli_frame.h). The K0 non-dense backends and [`src/backends/nondense/adaptive_router.c`](../../src/backends/nondense/adaptive_router.c) are Tier-2 prototypes with known scaling and ABI caveats, whereas `clifford_tableau_t` and `pauli_frame_t` are Tier-1 production C modules with documented domain bounds.

## Engineering Tiers and Known Limitations

| Module | Tier | Status and Verified Caveats (`33115942`) | Source |
|---|---|---|---|
| Non-dense K0 substrate | Tier 2 | Single-threaded scalar C across all five backends; lacks MSVC complex and popcount guards | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| Compressed OOC backend | Tier 2 | Unpacks full dense FP64 vector per gate, has no NVMe/mmap streaming, and truncates qubits >= 64 | [`src/backends/nondense/compressed_ooc.c`](../../src/backends/nondense/compressed_ooc.c) |
| LIMDD backend | Tier 2 | Single-qubit Pauli edge tags with O(V^2) linear unique-table scan and no compute-table cache | [`src/backends/nondense/limdd.c`](../../src/backends/nondense/limdd.c) |
| Adaptive router | Tier 2 | Resets cumulative L2 error telemetry on backend migration; dense path is scalar C | [`src/backends/nondense/adaptive_router.c`](../../src/backends/nondense/adaptive_router.c) |
| Sparse & sector backends | Tier 2 | Fixed 128-byte keys; sector backend uses O(N) rank/unrank loops per gate | [`src/backends/nondense/sparse_bitstring.c`](../../src/backends/nondense/sparse_bitstring.c) |
| Clifford tableau | Tier 1 | Production Aaronson-Gottesman tableau; `clifford_sample_all` safe domain is n < 64 qubits | [`src/backends/clifford/clifford.c`](../../src/backends/clifford/clifford.c) |
| Pauli-frame sampler | Tier 1 | Production Stim-style frame sampler; batch depolarizing and noisy measurement require 0 <= p < 1 | [`src/backends/clifford/pauli_frame.c`](../../src/backends/clifford/pauli_frame.c) |

In [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h), public `moonlab_nd_state_create` and gate declarations export via `MOONLAB_API`, while the internal backend factory hooks remain untagged for use by [`src/backends/nondense/adaptive_router.c`](../../src/backends/nondense/adaptive_router.c). Callers compiling with MSVC must note that [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) uses C99 complex values by value and GCC/Clang popcount intrinsics in `moonlab_bitvec_popcount` without MSVC compatibility shims.

In [`src/backends/nondense/compressed_ooc.c`](../../src/backends/nondense/compressed_ooc.c), the compressed backend allocates block-quantized storage up to 26 qubits, unpacks the full dense FP64 amplitude array on each gate, and reads only word zero of `moonlab_bitvec` in `moonlab_nd_set_basis` and `moonlab_nd_get_amplitude`. Meanwhile, [`src/backends/nondense/adaptive_router.c`](../../src/backends/nondense/adaptive_router.c) preserves migration counts in `moonlab_nd_telemetry`, but each newly instantiated target backend starts with zero accumulated L2 error.

In [`src/backends/clifford/clifford.c`](../../src/backends/clifford/clifford.c), `clifford_sample_all` packs all measurement outcomes into a single 64-bit integer, so circuits with 64 or more qubits must measure qubit-by-qubit via `clifford_measure`. In [`src/backends/clifford/pauli_frame.c`](../../src/backends/clifford/pauli_frame.c), `pauli_frame_batch_bit_flip` guards probabilities greater than or equal to one, whereas `pauli_frame_batch_depolarising`, `pauli_frame_batch_measure_z_noisy`, and the internal two-qubit depolarizing kernel assume probability strictly below one.

---

## K0 Non-Dense State Backend

Guarded by `MOONLAB_NONDENSE_STATE_BACKEND_H` in [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h), the K0 substrate unifies dense, sparse bitstring, symmetry-sector, local-invertible-map decision diagram (LIMDD), block-compressed, and adaptive storage behind the opaque `moonlab_nd_state` handle and the `moonlab_nd_vtable` dispatch table.

### Bitstring Capacity, Macros, and Enumerations

The maximum register width in [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) is configured via `MOONLAB_BITVEC_WORDS` and `MOONLAB_ND_MAX_QUBITS`.

| Symbol | Kind | Meaning | Header |
|---|---|---|---|
| `MOONLAB_NONDENSE_STATE_BACKEND_H` | Macro | Header include guard | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `MOONLAB_BITVEC_WORDS` | Macro | Word count (16) in `moonlab_bitvec` | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `MOONLAB_ND_MAX_QUBITS` | Macro | Maximum wide-bitstring qubits (1024) | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `MOONLAB_STATE_REP_DENSE` | Enum constant | Dense state-vector storage in `moonlab_state_rep` | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `MOONLAB_STATE_REP_SPARSE` | Enum constant | Sparse bitstring hash storage in `moonlab_state_rep` | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `MOONLAB_STATE_REP_SYMMETRY_SECTOR` | Enum constant | U(1)/spin-conserved combinadic storage in `moonlab_state_rep` | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `MOONLAB_STATE_REP_LIMDD` | Enum constant | Local Pauli LIM decision diagram in `moonlab_state_rep` | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `MOONLAB_STATE_REP_COMPRESSED` | Enum constant | Block-quantized 8/16-bit storage in `moonlab_state_rep` | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `MOONLAB_STATE_REP_ADAPTIVE` | Enum constant | Adaptive router starting sparse in `moonlab_state_rep` | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `MOONLAB_ND_OK` | Enum constant | Success status (0) in `moonlab_nd_status` | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `MOONLAB_ND_ERR_INVALID` | Enum constant | Invalid argument (-1) in `moonlab_nd_status` | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `MOONLAB_ND_ERR_OOM` | Enum constant | Allocation failure (-2) in `moonlab_nd_status` | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `MOONLAB_ND_ERR_QUBIT` | Enum constant | Out-of-range or duplicate qubit (-3) in `moonlab_nd_status` | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `MOONLAB_ND_ERR_SECTOR_VIOLATION` | Enum constant | Non-conserving gate in sector (-4) in `moonlab_nd_status` | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `MOONLAB_ND_ERR_CAPACITY` | Enum constant | Capacity limit exceeded (-5) in `moonlab_nd_status` | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `MOONLAB_ND_ERR_UNSUPPORTED` | Enum constant | Unsupported backend/op (-6) in `moonlab_nd_status` | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `MOONLAB_ND_PAULI_I` | Enum constant | Identity Pauli (0) in `moonlab_nd_pauli` | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `MOONLAB_ND_PAULI_X` | Enum constant | Pauli X (1) in `moonlab_nd_pauli` | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `MOONLAB_ND_PAULI_Y` | Enum constant | Pauli Y (2) in `moonlab_nd_pauli` | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `MOONLAB_ND_PAULI_Z` | Enum constant | Pauli Z (3) in `moonlab_nd_pauli` | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |

```c
typedef struct moonlab_bitvec {
    uint64_t words[MOONLAB_BITVEC_WORDS];
} moonlab_bitvec_t;

typedef enum moonlab_state_rep {
    MOONLAB_STATE_REP_DENSE = 0,
    MOONLAB_STATE_REP_SPARSE = 1,
    MOONLAB_STATE_REP_SYMMETRY_SECTOR = 2,
    MOONLAB_STATE_REP_LIMDD = 3,
    MOONLAB_STATE_REP_COMPRESSED = 4,
    MOONLAB_STATE_REP_ADAPTIVE = 5
} moonlab_state_rep_t;

typedef enum moonlab_nd_status {
    MOONLAB_ND_OK = 0,
    MOONLAB_ND_ERR_INVALID = -1,
    MOONLAB_ND_ERR_OOM = -2,
    MOONLAB_ND_ERR_QUBIT = -3,
    MOONLAB_ND_ERR_SECTOR_VIOLATION = -4,
    MOONLAB_ND_ERR_CAPACITY = -5,
    MOONLAB_ND_ERR_UNSUPPORTED = -6
} moonlab_nd_status_t;

typedef enum moonlab_nd_pauli {
    MOONLAB_ND_PAULI_I = 0,
    MOONLAB_ND_PAULI_X = 1,
    MOONLAB_ND_PAULI_Y = 2,
    MOONLAB_ND_PAULI_Z = 3
} moonlab_nd_pauli_t;
```

### Configuration, Telemetry, and Vtable Structs

Configuration, live metrics, and backend dispatch in [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) are defined by `moonlab_nd_config`, `moonlab_nd_telemetry`, `moonlab_nd_state`, and `moonlab_nd_vtable`.

| Tagged Type | Typedef Alias | Purpose | Header |
|---|---|---|---|
| `moonlab_bitvec` | `moonlab_bitvec_t` | Fixed 128-byte (1024-bit) computational basis key | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `moonlab_nd_config` | `moonlab_nd_config_t` | Pruning, deferred-gate, budget, and compression settings | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `moonlab_nd_telemetry` | `moonlab_nd_telemetry_t` | Active representation, entry count, bytes, error, and migrations | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `moonlab_nd_state` | `moonlab_nd_state_t` | Opaque state handle owning backend vtable and impl pointer | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |
| `moonlab_nd_vtable` | `moonlab_nd_vtable_t` | 15-pointer vtable for backend operations and sparse migration | [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) |

### Inline Bitvector Operations

The inline helpers in [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) manipulate 1024-bit `moonlab_bitvec` basis indices directly:

- `moonlab_bitvec_zero` clears all words of a `moonlab_bitvec` to zero.
- `moonlab_bitvec_from_u64` clears the `moonlab_bitvec` and writes a 64-bit integer into its lowest word.
- `moonlab_bitvec_get` returns the bit value at a specified qubit index in `moonlab_bitvec`.
- `moonlab_bitvec_set` sets or clears a target bit in `moonlab_bitvec`.
- `moonlab_bitvec_flip` toggles a target bit in `moonlab_bitvec`.
- `moonlab_bitvec_cmp` compares two `moonlab_bitvec` values lexicographically from most-significant word down.
- `moonlab_bitvec_eq` tests bitwise equality across all words of two `moonlab_bitvec` keys.
- `moonlab_bitvec_popcount` counts set bits across `moonlab_bitvec` words via compiler popcount intrinsics.
- `moonlab_bitvec_hash` computes a 64-bit splitmix hash over non-zero words of `moonlab_bitvec`.

```c
static inline void moonlab_bitvec_zero(moonlab_bitvec_t* b);
static inline void moonlab_bitvec_from_u64(moonlab_bitvec_t* b, uint64_t v);
static inline int moonlab_bitvec_get(const moonlab_bitvec_t* b, size_t q);
static inline void moonlab_bitvec_set(moonlab_bitvec_t* b, size_t q, int bit);
static inline void moonlab_bitvec_flip(moonlab_bitvec_t* b, size_t q);
static inline int moonlab_bitvec_cmp(const moonlab_bitvec_t* a, const moonlab_bitvec_t* b);
static inline bool moonlab_bitvec_eq(const moonlab_bitvec_t* a, const moonlab_bitvec_t* b);
static inline size_t moonlab_bitvec_popcount(const moonlab_bitvec_t* b);
static inline uint64_t moonlab_bitvec_hash(const moonlab_bitvec_t* b);
```

### Public Lifecycle, Gate, Measurement, and Migration API

All public K0 functions in [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) are implemented in [`src/backends/nondense/adaptive_router.c`](../../src/backends/nondense/adaptive_router.c) and verified by [`tests/unit/test_nondense_backends.c`](../../tests/unit/test_nondense_backends.c).

- `moonlab_nd_config_default` populates a `moonlab_nd_config` struct with default thresholds and a 512 MiB soft memory budget.
- `moonlab_nd_state_create` allocates a `moonlab_nd_state` handle for a chosen `moonlab_state_rep` backend.
- `moonlab_nd_state_create_sector` initializes a symmetry-sector `moonlab_nd_state` with automatic adaptive fallback to sparse on sector violation.
- `moonlab_nd_state_free` destroys the underlying backend implementation and frees `moonlab_nd_state`.
- `moonlab_nd_state_clone` deep-copies a `moonlab_nd_state` and its backend state.
- `moonlab_nd_set_basis` collapses the state onto a single `moonlab_bitvec` computational basis vector.
- `moonlab_nd_get_amplitude` queries the complex amplitude of a `moonlab_bitvec` basis state.
- `moonlab_nd_apply_1q` applies an arbitrary 2x2 unitary matrix to one qubit and triggers adaptive promotion checks.
- `moonlab_nd_apply_2q` applies an arbitrary 4x4 row-major unitary matrix to two qubits.
- `moonlab_nd_apply_x`, `moonlab_nd_apply_y`, `moonlab_nd_apply_z`, `moonlab_nd_apply_h`, `moonlab_nd_apply_s`, and `moonlab_nd_apply_t` apply standard single-qubit Clifford and T gates via `moonlab_nd_apply_1q`.
- `moonlab_nd_apply_rx`, `moonlab_nd_apply_ry`, and `moonlab_nd_apply_rz` apply single-qubit Pauli rotations via `moonlab_nd_apply_1q`.
- `moonlab_nd_apply_cnot`, `moonlab_nd_apply_cz`, `moonlab_nd_apply_swap`, and `moonlab_nd_apply_givens` apply standard two-qubit entangling and excitation-preserving gates via `moonlab_nd_apply_2q`.
- `moonlab_nd_apply_mcx` applies a multi-controlled X gate across arbitrary control lists.
- `moonlab_nd_flush` flushes any queued deferred gates in backends such as [`src/backends/nondense/sparse_bitstring.c`](../../src/backends/nondense/sparse_bitstring.c).
- `moonlab_nd_expectation_pauli` evaluates the real expectation value of a Pauli string specified by `moonlab_nd_pauli` operators and qubit indices.
- `moonlab_nd_norm_sq` computes the squared L2 norm of the current `moonlab_nd_state`.
- `moonlab_nd_inner_product` computes the complex overlap between two `moonlab_nd_state` instances via sparse export and amplitude lookup.
- `moonlab_nd_sample` draws Born-rule computational basis bitstrings into an output `moonlab_bitvec` buffer.
- `moonlab_nd_convert` explicitly migrates a `moonlab_nd_state` to another `moonlab_state_rep` target.
- `moonlab_nd_telemetry` populates `moonlab_nd_telemetry` with active entry counts, memory footprint, L2 error bound, and migration count.

```c
MOONLAB_API void moonlab_nd_config_default(moonlab_nd_config_t* out);
MOONLAB_API moonlab_nd_state_t* moonlab_nd_state_create(
    size_t num_qubits, moonlab_state_rep_t rep, const moonlab_nd_config_t* cfg);
MOONLAB_API moonlab_nd_state_t* moonlab_nd_state_create_sector(
    size_t num_qubits, size_t n_particles, bool spin_conserved,
    size_t n_up, size_t n_down, const moonlab_nd_config_t* cfg);
MOONLAB_API void moonlab_nd_state_free(moonlab_nd_state_t* state);
MOONLAB_API moonlab_nd_state_t* moonlab_nd_state_clone(const moonlab_nd_state_t* state);
MOONLAB_API moonlab_nd_status_t moonlab_nd_set_basis(
    moonlab_nd_state_t* state, const moonlab_bitvec_t* basis);
MOONLAB_API moonlab_nd_status_t moonlab_nd_get_amplitude(
    moonlab_nd_state_t* state, const moonlab_bitvec_t* basis, double _Complex* out);
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_1q(
    moonlab_nd_state_t* state, size_t q,
    double _Complex u00, double _Complex u01,
    double _Complex u10, double _Complex u11);
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_2q(
    moonlab_nd_state_t* state, size_t q0, size_t q1, const double _Complex u4[16]);
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_x(moonlab_nd_state_t* state, size_t q);
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_y(moonlab_nd_state_t* state, size_t q);
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_z(moonlab_nd_state_t* state, size_t q);
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_h(moonlab_nd_state_t* state, size_t q);
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_s(moonlab_nd_state_t* state, size_t q);
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_t(moonlab_nd_state_t* state, size_t q);
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_rx(moonlab_nd_state_t* state, size_t q, double theta);
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_ry(moonlab_nd_state_t* state, size_t q, double theta);
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_rz(moonlab_nd_state_t* state, size_t q, double theta);
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_cnot(moonlab_nd_state_t* state, size_t ctrl, size_t target);
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_cz(moonlab_nd_state_t* state, size_t q0, size_t q1);
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_swap(moonlab_nd_state_t* state, size_t q0, size_t q1);
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_givens(moonlab_nd_state_t* state, size_t q0, size_t q1, double theta);
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_mcx(
    moonlab_nd_state_t* state, const size_t* ctrls, size_t n_ctrls, size_t target);
MOONLAB_API moonlab_nd_status_t moonlab_nd_flush(moonlab_nd_state_t* state);
MOONLAB_API moonlab_nd_status_t moonlab_nd_expectation_pauli(
    moonlab_nd_state_t* state, const moonlab_nd_pauli_t* ops,
    const size_t* qubits, size_t n_ops, double* out_val);
MOONLAB_API moonlab_nd_status_t moonlab_nd_norm_sq(moonlab_nd_state_t* state, double* out_norm_sq);
MOONLAB_API moonlab_nd_status_t moonlab_nd_inner_product(
    moonlab_nd_state_t* a, moonlab_nd_state_t* b, double _Complex* out_inner);
MOONLAB_API moonlab_nd_status_t moonlab_nd_sample(
    moonlab_nd_state_t* state, size_t num_shots, uint64_t seed, moonlab_bitvec_t* out_shots);
MOONLAB_API moonlab_nd_status_t moonlab_nd_convert(
    moonlab_nd_state_t* state, moonlab_state_rep_t target_rep);
MOONLAB_API moonlab_nd_status_t moonlab_nd_telemetry(
    moonlab_nd_state_t* state, moonlab_nd_telemetry_t* out);
```

Internal factory hooks (`moonlab_nd_sparse_create_impl`, `moonlab_nd_sector_create_impl`, `moonlab_nd_limdd_create_impl`, `moonlab_nd_compressed_create_impl`, and `moonlab_nd_dense_create_impl`) are declared in [`src/backends/nondense/state_backend.h`](../../src/backends/nondense/state_backend.h) without `MOONLAB_API` for internal dispatch by [`src/backends/nondense/adaptive_router.c`](../../src/backends/nondense/adaptive_router.c).

---

## Clifford Tableau Simulator

Guarded by `MOONLAB_CLIFFORD_H` in [`src/backends/clifford/clifford.h`](../../src/backends/clifford/clifford.h) and implemented in [`src/backends/clifford/clifford.c`](../../src/backends/clifford/clifford.c), the Aaronson-Gottesman tableau stores destabilizer and stabilizer rows in `clifford_tableau_t`. Unit tests reside in [`tests/unit/test_clifford.c`](../../tests/unit/test_clifford.c), [`tests/unit/test_clifford_pauli_api.c`](../../tests/unit/test_clifford_pauli_api.c), and [`tests/unit/test_clifford_rowsum.c`](../../tests/unit/test_clifford_rowsum.c).

### Error Codes and Types

| Symbol | Kind | Meaning | Header |
|---|---|---|---|
| `MOONLAB_CLIFFORD_H` | Macro | Header include guard | [`src/backends/clifford/clifford.h`](../../src/backends/clifford/clifford.h) |
| `clifford_error_t` | Typedef enum | Return status type for Clifford operations | [`src/backends/clifford/clifford.h`](../../src/backends/clifford/clifford.h) |
| `CLIFFORD_SUCCESS` | Enum constant | Success return value (0) | [`src/backends/clifford/clifford.h`](../../src/backends/clifford/clifford.h) |
| `CLIFFORD_ERR_INVALID` | Enum constant | Invalid argument (-1) | [`src/backends/clifford/clifford.h`](../../src/backends/clifford/clifford.h) |
| `CLIFFORD_ERR_QUBIT` | Enum constant | Out-of-range or duplicate qubit index (-2) | [`src/backends/clifford/clifford.h`](../../src/backends/clifford/clifford.h) |
| `CLIFFORD_ERR_OOM` | Enum constant | Out-of-memory error (-3) | [`src/backends/clifford/clifford.h`](../../src/backends/clifford/clifford.h) |

### Tableau Lifecycle, Gates, Measurements, and Pauli Conjugation

Every function declared in [`src/backends/clifford/clifford.h`](../../src/backends/clifford/clifford.h) is exported with `MOONLAB_API`:

- `clifford_tableau_create`, `clifford_tableau_free`, `clifford_tableau_clone`, and `clifford_num_qubits` manage `clifford_tableau_t` allocation, deep copying, and qubit count queries.
- `clifford_h`, `clifford_s`, `clifford_s_dag`, `clifford_x`, `clifford_y`, and `clifford_z` apply single-qubit Clifford gates in linear row time.
- `clifford_cnot`, `clifford_cz`, and `clifford_swap` apply two-qubit Clifford gates across the tableau.
- `clifford_measure` performs Z-basis stabilizer measurement with deterministic or splitmix64 random collapse, while `clifford_sample_all` samples all qubits into a 64-bit word (safe for fewer than 64 qubits).
- `clifford_row_pauli`, `clifford_conjugate_pauli`, and `clifford_conjugate_pauli_inverse` inspect stabilizer/destabilizer rows and conjugate Pauli strings for Clifford-augmented MPS (CA-MPS) and Clifford-augmented PEPS (CA-PEPS) hybrid workflows.

```c
MOONLAB_API clifford_tableau_t* clifford_tableau_create(size_t num_qubits);
MOONLAB_API void clifford_tableau_free(clifford_tableau_t* t);
MOONLAB_API clifford_tableau_t* clifford_tableau_clone(const clifford_tableau_t* t);
MOONLAB_API size_t clifford_num_qubits(const clifford_tableau_t* t);

MOONLAB_API clifford_error_t clifford_h(clifford_tableau_t* t, size_t q);
MOONLAB_API clifford_error_t clifford_s(clifford_tableau_t* t, size_t q);
MOONLAB_API clifford_error_t clifford_s_dag(clifford_tableau_t* t, size_t q);
MOONLAB_API clifford_error_t clifford_x(clifford_tableau_t* t, size_t q);
MOONLAB_API clifford_error_t clifford_y(clifford_tableau_t* t, size_t q);
MOONLAB_API clifford_error_t clifford_z(clifford_tableau_t* t, size_t q);
MOONLAB_API clifford_error_t clifford_cnot(clifford_tableau_t* t, size_t control, size_t target);
MOONLAB_API clifford_error_t clifford_cz(clifford_tableau_t* t, size_t a, size_t b);
MOONLAB_API clifford_error_t clifford_swap(clifford_tableau_t* t, size_t a, size_t b);

MOONLAB_API clifford_error_t clifford_measure(clifford_tableau_t* t, size_t q,
                                              uint64_t* rng_state,
                                              int* outcome, int* outcome_kind);
MOONLAB_API clifford_error_t clifford_sample_all(clifford_tableau_t* t,
                                                 uint64_t* rng_state,
                                                 uint64_t* result);

MOONLAB_API clifford_error_t clifford_row_pauli(const clifford_tableau_t* t, size_t row,
                                                uint8_t* out_pauli, int* out_phase);
MOONLAB_API clifford_error_t clifford_conjugate_pauli(const clifford_tableau_t* t,
                                                      const uint8_t* in_pauli, int in_phase,
                                                      uint8_t* out_pauli, int* out_phase);
MOONLAB_API clifford_error_t clifford_conjugate_pauli_inverse(const clifford_tableau_t* t,
                                                              const uint8_t* in_pauli, int in_phase,
                                                              uint8_t* out_pauli, int* out_phase);
```

---

## Pauli-Frame Sampler

Guarded by `MOONLAB_PAULI_FRAME_H` in [`src/backends/clifford/pauli_frame.h`](../../src/backends/clifford/pauli_frame.h) and implemented in [`src/backends/clifford/pauli_frame.c`](../../src/backends/clifford/pauli_frame.c), the Pauli-frame engine tracks single-shot `pauli_frame_t` and SIMD-widened shot-bit-packed `pauli_frame_batch_t` error trajectories. Verification tests reside in [`tests/unit/test_pauli_frame.c`](../../tests/unit/test_pauli_frame.c).

### Single-Frame API

The single-shot API in [`src/backends/clifford/pauli_frame.h`](../../src/backends/clifford/pauli_frame.h) exposes `pauli_frame_create`, `pauli_frame_free`, `pauli_frame_clear`, `pauli_frame_num_qubits`, `pauli_frame_read`, Clifford propagation (`pauli_frame_h`, `pauli_frame_s`, `pauli_frame_s_dag`, `pauli_frame_x`, `pauli_frame_y`, `pauli_frame_z`, `pauli_frame_cnot`, `pauli_frame_cz`, `pauli_frame_swap`), error injection (`pauli_frame_inject_x`, `pauli_frame_inject_z`, `pauli_frame_inject_y`), and non-destructive readout (`pauli_frame_measure_z`, `pauli_frame_measure_x`).

### Batched-Shot and Circuit-Level Sampler API

Batched execution in [`src/backends/clifford/pauli_frame.h`](../../src/backends/clifford/pauli_frame.h) packs shots across 64-bit word planes in `pauli_frame_batch_t`, reporting SIMD ISA status via `pauli_frame_simd_backend` and `pauli_frame_simd_lanes`. The functions `pauli_frame_num_qubits`, `pauli_frame_s_dag`, `pauli_frame_x`, `pauli_frame_y`, `pauli_frame_z`, `pauli_frame_swap`, `pauli_frame_inject_y`, `pauli_frame_measure_z`, `pauli_frame_measure_x`, `pauli_frame_batch_num_shots`, `pauli_frame_batch_num_qubits`, `pauli_frame_batch_h`, `pauli_frame_batch_s`, `pauli_frame_batch_cz`, `pauli_frame_batch_swap`, and `pauli_frame_batch_reset_zero` lack `MOONLAB_API` in [`src/backends/clifford/pauli_frame.h`](../../src/backends/clifford/pauli_frame.h), whereas the circuit samplers carry `MOONLAB_API`.

```c
typedef enum {
    PF_OP_H = 0, PF_OP_S, PF_OP_S_DAG,
    PF_OP_X, PF_OP_Y, PF_OP_Z,
    PF_OP_CNOT, PF_OP_CZ, PF_OP_SWAP,
    PF_OP_RESET, PF_OP_MEASURE,
    PF_OP_X_ERROR, PF_OP_Z_ERROR, PF_OP_Y_ERROR,
    PF_OP_DEPOLARIZE1, PF_OP_DEPOLARIZE2, PF_OP_MEASURE_NOISY,
    PF_OP_PAULI_CHANNEL_1 = 17,
    PF_OP_PAULI_CHANNEL_2 = 18
} pf_op_kind_t;

typedef struct {
    uint8_t  kind;
    uint32_t q0;
    uint32_t q1;
    double   p;
} pf_circuit_op_t;

MOONLAB_API pauli_frame_batch_t* pauli_frame_batch_create(size_t num_qubits, size_t num_shots);
MOONLAB_API void pauli_frame_batch_free(pauli_frame_batch_t* b);
MOONLAB_API void pauli_frame_batch_cnot(pauli_frame_batch_t* b, size_t c, size_t t);
MOONLAB_API void pauli_frame_batch_depolarising(pauli_frame_batch_t* b, size_t q,
                                                double p, uint64_t* rng_state);
MOONLAB_API void pauli_frame_batch_bit_flip(pauli_frame_batch_t* b, size_t q,
                                            double p, uint64_t* rng_state);
MOONLAB_API void pauli_frame_batch_measure_z(const pauli_frame_batch_t* b, size_t q, uint8_t* out);
MOONLAB_API void pauli_frame_batch_measure_z_noisy(pauli_frame_batch_t* b, size_t q,
                                                   double p_flip, uint64_t* rng_state, uint8_t* out);
MOONLAB_API void pauli_frame_batch_clear(pauli_frame_batch_t* b);

MOONLAB_API size_t pauli_frame_circuit_num_measurements(const pf_circuit_op_t* ops, size_t num_ops);
MOONLAB_API long pauli_frame_batch_sample_circuit(
    size_t num_qubits, const pf_circuit_op_t* ops, size_t num_ops,
    size_t num_shots, uint64_t seed, int num_threads, uint8_t* out);
MOONLAB_API long pauli_frame_batch_sample_detectors(
    size_t num_qubits, const pf_circuit_op_t* ops, size_t num_ops,
    const size_t* det_offsets, const uint32_t* det_indices,
    size_t num_detectors, size_t num_shots, uint64_t seed, int num_threads, uint8_t* out);
MOONLAB_API long pauli_frame_batch_sample_circuit_ex(
    size_t num_qubits, const pf_circuit_op_t* ops, size_t num_ops,
    const double* chan_args, size_t num_chan_args,
    size_t num_shots, uint64_t seed, int num_threads, uint8_t* out);
MOONLAB_API long pauli_frame_batch_sample_detectors_ex(
    size_t num_qubits, const pf_circuit_op_t* ops, size_t num_ops,
    const double* chan_args, size_t num_chan_args,
    const size_t* det_offsets, const uint32_t* det_indices,
    size_t num_detectors, size_t num_shots, uint64_t seed, int num_threads, uint8_t* out);
MOONLAB_API const char* pauli_frame_simd_backend(void);
MOONLAB_API int pauli_frame_simd_lanes(void);
```

- `pauli_frame_batch_sample_circuit` and `pauli_frame_batch_sample_circuit_ex` sample measurement-major bit outcomes over independent OpenMP shot blocks.
- `pauli_frame_batch_sample_detectors` and `pauli_frame_batch_sample_detectors_ex` reduce compressed sparse row (CSR) detector parities inside each shot block without materializing the full measurement matrix.
- `pauli_frame_circuit_num_measurements` counts measurement instructions to size caller buffers before sampling.
