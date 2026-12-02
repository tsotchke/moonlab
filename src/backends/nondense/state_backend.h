/**
 * @file state_backend.h
 * @brief Moonlab K0 — Unified Non-Dense & Adaptive State-Vector Substrate.
 *
 * Implements the orthogonal storage architecture ("fragment the storage, not
 * the API"): Dense, Arbitrary-Width Sparse Bitstring (up to 1024 qubits with
 * deferred-Hadamard queuing and SWCS L2-bounded pruning), Exact Symmetry-Sector
 * (combinadic U(1)/spin-conserved compression), Pauli-LIM Decision Diagrams
 * (LIMDD), Error-Bounded Block-Compressed/Out-of-Core statevectors, and an
 * Adaptive Representation Router all share one opaque handle and vtable.
 *
 * @since v1.4.0 (ABI 1.0.0)
 * @stability stable
 */

#ifndef MOONLAB_NONDENSE_STATE_BACKEND_H
#define MOONLAB_NONDENSE_STATE_BACKEND_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#if !defined(__cplusplus) && (!defined(_MSC_VER) || defined(__clang__))
#include <complex.h>
#endif
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

#include "../../applications/moonlab_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Portable complex128 carrier: native C99 `double _Complex` under GCC/Clang C
 * (preserving byte-for-byte ABI and exact type compatibility with all C99 K0
 * implementations), and a layout-identical `{ double re; double im; }` struct
 * under MSVC C and C++17 where C99 `double _Complex` is unavailable. */
#if !defined(__cplusplus) && (!defined(_MSC_VER) || defined(__clang__))
typedef double _Complex moonlab_nd_complex_t;
#else
typedef struct { double re; double im; } moonlab_nd_complex_t;
#endif

#if defined(__cplusplus)
static_assert(sizeof(moonlab_nd_complex_t) == 2u * sizeof(double),
              "moonlab_nd_complex_t must be two contiguous IEEE-754 doubles");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(moonlab_nd_complex_t) == 2u * sizeof(double),
               "moonlab_nd_complex_t must be two contiguous IEEE-754 doubles");
#endif

/** Maximum qubits supported by K0 non-dense wide bitstrings (16 * 64 = 1024). */
#define MOONLAB_BITVEC_WORDS 16u
#define MOONLAB_ND_MAX_QUBITS (MOONLAB_BITVEC_WORDS * 64u)

/** Fixed-width 1024-bit computational basis index. */
typedef struct moonlab_bitvec {
    uint64_t words[MOONLAB_BITVEC_WORDS];
} moonlab_bitvec_t;

#if defined(__cplusplus)
static_assert(sizeof(moonlab_bitvec_t) == 128u, "ABI 1.0.0 lock: moonlab_bitvec_t must be 128 bytes");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(moonlab_bitvec_t) == 128u, "ABI 1.0.0 lock: moonlab_bitvec_t must be 128 bytes");
#endif

static inline void moonlab_bitvec_zero(moonlab_bitvec_t* b) {
    for (size_t i = 0; i < MOONLAB_BITVEC_WORDS; ++i) b->words[i] = 0ULL;
}

static inline void moonlab_bitvec_from_u64(moonlab_bitvec_t* b, uint64_t v) {
    moonlab_bitvec_zero(b);
    b->words[0] = v;
}

static inline int moonlab_bitvec_get(const moonlab_bitvec_t* b, size_t q) {
    return (int)((b->words[q >> 6] >> (q & 63u)) & 1ULL);
}

static inline void moonlab_bitvec_set(moonlab_bitvec_t* b, size_t q, int bit) {
    uint64_t mask = 1ULL << (q & 63u);
    if (bit) b->words[q >> 6] |= mask;
    else b->words[q >> 6] &= ~mask;
}

static inline void moonlab_bitvec_flip(moonlab_bitvec_t* b, size_t q) {
    b->words[q >> 6] ^= (1ULL << (q & 63u));
}

static inline int moonlab_bitvec_cmp(const moonlab_bitvec_t* a, const moonlab_bitvec_t* b) {
    for (size_t i = MOONLAB_BITVEC_WORDS; i-- > 0;) {
        if (a->words[i] < b->words[i]) return -1;
        if (a->words[i] > b->words[i]) return 1;
    }
    return 0;
}

static inline bool moonlab_bitvec_eq(const moonlab_bitvec_t* a, const moonlab_bitvec_t* b) {
    uint64_t diff = 0ULL;
    for (size_t i = 0; i < MOONLAB_BITVEC_WORDS; ++i) diff |= (a->words[i] ^ b->words[i]);
    return diff == 0ULL;
}

static inline size_t moonlab_popcount64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (size_t)__builtin_popcountll(x);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64))
    return (size_t)__popcnt64(x);
#elif defined(_MSC_VER) && defined(_M_ARM64)
    return (size_t)_CountOneBits64(x);
#else
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (size_t)((x * 0x0101010101010101ULL) >> 56);
#endif
}

static inline size_t moonlab_bitvec_popcount(const moonlab_bitvec_t* b) {
    size_t c = 0;
    for (size_t i = 0; i < MOONLAB_BITVEC_WORDS; ++i) {
        c += moonlab_popcount64(b->words[i]);
    }
    return c;
}

static inline uint64_t moonlab_bitvec_hash(const moonlab_bitvec_t* b) {
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < MOONLAB_BITVEC_WORDS; ++i) {
        uint64_t x = b->words[i];
        if (!x) continue;
        x ^= (uint64_t)i * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        h ^= x ^ (x >> 31);
        h *= 0x9E3779B97F4A7C15ULL;
    }
    return h;
}

/** Storage backend representation kinds. */
typedef enum moonlab_state_rep {
    MOONLAB_STATE_REP_DENSE = 0,
    MOONLAB_STATE_REP_SPARSE = 1,
    MOONLAB_STATE_REP_SYMMETRY_SECTOR = 2,
    MOONLAB_STATE_REP_LIMDD = 3,
    MOONLAB_STATE_REP_COMPRESSED = 4,
    MOONLAB_STATE_REP_ADAPTIVE = 5
} moonlab_state_rep_t;

/** Status codes for K0 non-dense state operations. */
typedef enum moonlab_nd_status {
    MOONLAB_ND_OK = 0,
    MOONLAB_ND_ERR_INVALID = -1,
    MOONLAB_ND_ERR_OOM = -2,
    MOONLAB_ND_ERR_QUBIT = -3,
    MOONLAB_ND_ERR_SECTOR_VIOLATION = -4,
    MOONLAB_ND_ERR_CAPACITY = -5,
    MOONLAB_ND_ERR_UNSUPPORTED = -6
} moonlab_nd_status_t;

/** Pauli operator tag for expectation evaluation. */
typedef enum moonlab_nd_pauli {
    MOONLAB_ND_PAULI_I = 0,
    MOONLAB_ND_PAULI_X = 1,
    MOONLAB_ND_PAULI_Y = 2,
    MOONLAB_ND_PAULI_Z = 3
} moonlab_nd_pauli_t;

/** Configuration for K0 state creation & adaptive routing. */
typedef struct moonlab_nd_config {
    uint32_t struct_size;
    uint32_t api_version;
    double prune_threshold;      /**< Amplitude magnitude below which sparse entries prune (default 1e-15). */
    size_t max_nnz;              /**< Optional cap on sparse entries (0 = unlimited). */
    bool renormalize_after_prune;/**< Renormalize state after SWCS L2 pruning. */
    bool enable_deferred_gates;  /**< Defer commuting/Hadamard gates in sparse backend. */
    size_t memory_budget_bytes;  /**< Adaptive router soft memory cap (default 512 MiB). */
    double max_l2_error;         /**< Adaptive router fidelity budget (default 1e-4). */
    uint8_t compress_bits;       /**< 16 (4x compression) or 8 (8x compression) for COMPRESSED backend. */
    size_t dense_promote_max_qubits; /**< Max qubits for automatic SPARSE->DENSE promotion (default 20). */
} moonlab_nd_config_t;

/** Live telemetry reported by any K0 state backend. */
typedef struct moonlab_nd_telemetry {
    moonlab_state_rep_t active_rep;
    size_t num_qubits;
    size_t active_entries;       /**< nnz (sparse), sector_dim (sector), node_count (LIMDD), or 2^n (dense/comp). */
    size_t memory_bytes;
    double cumulative_l2_error;  /**< Certified upper bound on L2 truncation/quantization error. */
    uint64_t migrations_count;   /**< Number of transparent Adaptive Router backend swaps. */
    size_t deferred_gates_queued;
    size_t particle_count;       /**< Active U(1) particle count (for SYMMETRY_SECTOR). */
} moonlab_nd_telemetry_t;

/** Opaque handle for any K0 statevector (dense, non-dense, or adaptive). */
typedef struct moonlab_nd_state moonlab_nd_state_t;

/** Internal backend vtable implemented by each storage engine. */
typedef struct moonlab_nd_vtable {
    moonlab_state_rep_t rep;
    void (*destroy)(void* impl);
    void* (*clone)(const void* impl);
    moonlab_nd_status_t (*set_basis)(void* impl, const moonlab_bitvec_t* basis);
    moonlab_nd_status_t (*get_amplitude)(void* impl, const moonlab_bitvec_t* basis, moonlab_nd_complex_t* out);
    moonlab_nd_status_t (*apply_1q)(void* impl, size_t q, moonlab_nd_complex_t u00, moonlab_nd_complex_t u01,
                                    moonlab_nd_complex_t u10, moonlab_nd_complex_t u11);
    moonlab_nd_status_t (*apply_2q)(void* impl, size_t q0, size_t q1, const moonlab_nd_complex_t u4[16]);
    moonlab_nd_status_t (*apply_mcx)(void* impl, const size_t* ctrls, size_t n_ctrls, size_t target);
    moonlab_nd_status_t (*flush)(void* impl);
    moonlab_nd_status_t (*expectation_pauli)(void* impl, const moonlab_nd_pauli_t* ops,
                                             const size_t* qubits, size_t n_ops, double* out_val);
    moonlab_nd_status_t (*norm_sq)(void* impl, double* out_norm_sq);
    moonlab_nd_status_t (*sample)(void* impl, size_t num_shots, uint64_t seed, moonlab_bitvec_t* out_shots);
    moonlab_nd_status_t (*telemetry)(void* impl, moonlab_nd_telemetry_t* out);
    /* Export/import callback interface for lossless/bounded backend migration. */
    moonlab_nd_status_t (*export_sparse)(void* impl, moonlab_bitvec_t** out_keys,
                                         moonlab_nd_complex_t** out_vals, size_t* out_nnz);
    moonlab_nd_status_t (*import_sparse)(void* impl, const moonlab_bitvec_t* keys,
                                         const moonlab_nd_complex_t* vals, size_t nnz);
} moonlab_nd_vtable_t;

#if defined(__cplusplus)
static_assert(sizeof(moonlab_nd_vtable_t) == sizeof(void*) * 15u, "ABI 1.0.0 lock: moonlab_nd_vtable_t layout pinned");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(moonlab_nd_vtable_t) == sizeof(void*) * 15u, "ABI 1.0.0 lock: moonlab_nd_vtable_t layout pinned");
#endif

/* ---- Public K0 API -------------------------------------------------- */

/** @stability beta */
MOONLAB_API void moonlab_nd_config_default(moonlab_nd_config_t* out);

/** @stability beta */
MOONLAB_API moonlab_nd_state_t* moonlab_nd_state_create(
    size_t num_qubits, moonlab_state_rep_t rep, const moonlab_nd_config_t* cfg);

/** @stability beta */
MOONLAB_API moonlab_nd_state_t* moonlab_nd_state_create_sector(
    size_t num_qubits, size_t n_particles, bool spin_conserved,
    size_t n_up, size_t n_down, const moonlab_nd_config_t* cfg);

/** @stability beta */
MOONLAB_API void moonlab_nd_state_free(moonlab_nd_state_t* state);
/** @stability beta */
MOONLAB_API moonlab_nd_state_t* moonlab_nd_state_clone(const moonlab_nd_state_t* state);

/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_set_basis(
    moonlab_nd_state_t* state, const moonlab_bitvec_t* basis);

/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_get_amplitude(
    moonlab_nd_state_t* state, const moonlab_bitvec_t* basis, moonlab_nd_complex_t* out);

/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_1q(
    moonlab_nd_state_t* state, size_t q,
    moonlab_nd_complex_t u00, moonlab_nd_complex_t u01,
    moonlab_nd_complex_t u10, moonlab_nd_complex_t u11);

/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_2q(
    moonlab_nd_state_t* state, size_t q0, size_t q1, const moonlab_nd_complex_t u4[16]);

/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_x(moonlab_nd_state_t* state, size_t q);
/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_y(moonlab_nd_state_t* state, size_t q);
/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_z(moonlab_nd_state_t* state, size_t q);
/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_h(moonlab_nd_state_t* state, size_t q);
/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_s(moonlab_nd_state_t* state, size_t q);
/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_t(moonlab_nd_state_t* state, size_t q);
/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_rx(moonlab_nd_state_t* state, size_t q, double theta);
/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_ry(moonlab_nd_state_t* state, size_t q, double theta);
/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_rz(moonlab_nd_state_t* state, size_t q, double theta);
/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_cnot(moonlab_nd_state_t* state, size_t ctrl, size_t target);
/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_cz(moonlab_nd_state_t* state, size_t q0, size_t q1);
/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_swap(moonlab_nd_state_t* state, size_t q0, size_t q1);
/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_givens(moonlab_nd_state_t* state, size_t q0, size_t q1, double theta);
/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_apply_mcx(
    moonlab_nd_state_t* state, const size_t* ctrls, size_t n_ctrls, size_t target);

/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_flush(moonlab_nd_state_t* state);

/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_expectation_pauli(
    moonlab_nd_state_t* state, const moonlab_nd_pauli_t* ops,
    const size_t* qubits, size_t n_ops, double* out_val);

/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_norm_sq(moonlab_nd_state_t* state, double* out_norm_sq);

/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_inner_product(
    moonlab_nd_state_t* a, moonlab_nd_state_t* b, moonlab_nd_complex_t* out_inner);

/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_sample(
    moonlab_nd_state_t* state, size_t num_shots, uint64_t seed, moonlab_bitvec_t* out_shots);

/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_convert(
    moonlab_nd_state_t* state, moonlab_state_rep_t target_rep);

/** @stability beta */
MOONLAB_API moonlab_nd_status_t moonlab_nd_telemetry(
    moonlab_nd_state_t* state, moonlab_nd_telemetry_t* out);

/* ---- Internal backend factory hooks (used by adaptive_router.c) ----- */
void* moonlab_nd_sparse_create_impl(size_t n, const moonlab_nd_config_t* cfg, const moonlab_nd_vtable_t** vt);
void* moonlab_nd_sector_create_impl(size_t n, size_t n_particles, bool spin_conserved,
                                    size_t n_up, size_t n_down, const moonlab_nd_config_t* cfg,
                                    const moonlab_nd_vtable_t** vt);
void* moonlab_nd_limdd_create_impl(size_t n, const moonlab_nd_config_t* cfg, const moonlab_nd_vtable_t** vt);
void* moonlab_nd_compressed_create_impl(size_t n, const moonlab_nd_config_t* cfg, const moonlab_nd_vtable_t** vt);
void* moonlab_nd_dense_create_impl(size_t n, const moonlab_nd_config_t* cfg, const moonlab_nd_vtable_t** vt);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_NONDENSE_STATE_BACKEND_H */
