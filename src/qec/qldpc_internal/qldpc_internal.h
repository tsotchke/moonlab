/**
 * @file qldpc_internal.h
 * @brief Internal modular declarations for K4 qLDPC bit-packed GF(2) algebra,
 *        algebraic code generators (BB, HGP, LP), BP-OSD-CS, BP-LSD, Relay-BP,
 *        and circuit-level Magic State Cultivation.
 */

#ifndef MOONLAB_QLDPC_INTERNAL_H
#define MOONLAB_QLDPC_INTERNAL_H

#include "../qldpc_decoders.h"
#include "../../applications/moonlab_api.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Portable 64-bit population count (GCC/Clang builtin, MSVC intrinsic, SWAR fallback) */
static inline uint32_t qldpc_popcount64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_popcountll(x);
#elif defined(_MSC_VER) && defined(_M_X64)
    return (uint32_t)__popcnt64(x);
#else
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (uint32_t)((x * 0x0101010101010101ULL) >> 56);
#endif
}

/* SplitMix64 deterministic PRNG helpers */
static inline uint64_t qldpc_rng_next(uint64_t* state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline double qldpc_rng_uniform(uint64_t* state) {
    return (double)(qldpc_rng_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

/* Bit-packed GF(2) matrix (rows x cols, row-major in 64-bit words) */
typedef struct qldpc_gf2_mat {
    size_t rows;
    size_t cols;
    size_t words_per_row;
    uint64_t* data;
} qldpc_gf2_mat_t;

static inline void qldpc_gf2_set(qldpc_gf2_mat_t* M, size_t r, size_t c) {
    M->data[r * M->words_per_row + (c >> 6)] |= (1ULL << (c & 63u));
}

static inline void qldpc_gf2_xor_bit(qldpc_gf2_mat_t* M, size_t r, size_t c) {
    M->data[r * M->words_per_row + (c >> 6)] ^= (1ULL << (c & 63u));
}

static inline uint8_t qldpc_gf2_get(const qldpc_gf2_mat_t* M, size_t r, size_t c) {
    return (uint8_t)((M->data[r * M->words_per_row + (c >> 6)] >> (c & 63u)) & 1ULL);
}

static inline void qldpc_gf2_row_xor(qldpc_gf2_mat_t* M, size_t dst_row, size_t src_row) {
    uint64_t* dst = M->data + dst_row * M->words_per_row;
    const uint64_t* src = M->data + src_row * M->words_per_row;
    for (size_t w = 0; w < M->words_per_row; ++w) {
        dst[w] ^= src[w];
    }
}

static inline void qldpc_gf2_row_swap(qldpc_gf2_mat_t* M, size_t r1, size_t r2) {
    if (r1 == r2) return;
    uint64_t* a = M->data + r1 * M->words_per_row;
    uint64_t* b = M->data + r2 * M->words_per_row;
    for (size_t w = 0; w < M->words_per_row; ++w) {
        uint64_t tmp = a[w];
        a[w] = b[w];
        b[w] = tmp;
    }
}

/* =========================================================================
 * Bit-Packed GF(2) Linear Algebra & Algebraic Code Generators
 * ========================================================================= */

/** @stability beta */
MOONLAB_API qldpc_gf2_mat_t* qldpc_gf2_create(size_t rows, size_t cols);
/** @stability beta */
MOONLAB_API void qldpc_gf2_free(qldpc_gf2_mat_t* M);
/** @stability beta */
MOONLAB_API qldpc_gf2_mat_t* qldpc_gf2_from_parity(const moonlab_parity_matrix_t* H);
/** @stability beta */
MOONLAB_API moonlab_parity_matrix_t* qldpc_parity_from_gf2(const qldpc_gf2_mat_t* M);

/** @brief Bit-packed syndrome s = H * e (mod 2) using word-level AND + popcount.
 * @stability beta
 */
MOONLAB_API int qldpc_gf2_syndrome(const moonlab_parity_matrix_t* H,
                                   const uint8_t* error_vec,
                                   uint8_t* out_syndrome);

/** @brief Compute GF(2) rank via bit-packed Gaussian elimination.
 * @stability beta
 */
MOONLAB_API size_t qldpc_gf2_rank(const moonlab_parity_matrix_t* H);

/** @brief Verify CSS commutation condition H_X * H_Z^T == 0 (mod 2) via bit-packed rows.
 * @stability beta
 */
MOONLAB_API bool qldpc_verify_css_commutation(const moonlab_parity_matrix_t* Hx,
                                              const moonlab_parity_matrix_t* Hz);

/** @brief Bit-packed GF(2) Gauss-Jordan RREF on an augmented matrix [A | b] (rhs at col = cols - 1).
 *  Fills piv_col[0..rank-1] and returns rank.
 * @stability beta
 */
MOONLAB_API size_t qldpc_gf2_rref(qldpc_gf2_mat_t* aug,
                                  size_t num_var_cols,
                                  size_t* piv_col,
                                  uint8_t* is_piv);

/** @brief Monomial shift (dx, dy) in F_2[x, y] / (x^l - 1, y^m - 1) for Bivariate Bicycle codes. */
typedef struct qldpc_bb_term {
    size_t dx;
    size_t dy;
} qldpc_bb_term_t;

/** @brief Build general Bivariate Bicycle CSS code (H_X = [A | B], H_Z = [B^T | A^T]).
 * @stability beta
 */
MOONLAB_API int qldpc_build_bivariate_bicycle(size_t l, size_t m,
                                              const qldpc_bb_term_t* a_terms, size_t n_a,
                                              const qldpc_bb_term_t* b_terms, size_t n_b,
                                              moonlab_parity_matrix_t** out_Hx,
                                              moonlab_parity_matrix_t** out_Hz);

/** @brief Built-in [[72, 12, 6]] Bivariate Bicycle code (both H_X and H_Z).
 * @stability beta
 */
MOONLAB_API int qldpc_parity_bb_72_12_6_css(moonlab_parity_matrix_t** out_Hx,
                                            moonlab_parity_matrix_t** out_Hz);

/** @brief Built-in [[144, 12, 12]] Gross Bivariate Bicycle code (l=12, m=6, A=x^3+y+y^2, B=y^3+x+x^2).
 * @stability beta
 */
MOONLAB_API int qldpc_parity_bb_144_12_12_css(moonlab_parity_matrix_t** out_Hx,
                                              moonlab_parity_matrix_t** out_Hz);

/** @brief Hypergraph Product (Tillich-Zemor) CSS code from classical H1, H2.
 * @stability beta
 */
MOONLAB_API int qldpc_build_hypergraph_product(const moonlab_parity_matrix_t* H1,
                                               const moonlab_parity_matrix_t* H2,
                                               moonlab_parity_matrix_t** out_Hx,
                                               moonlab_parity_matrix_t** out_Hz);

/** @brief Lifted Product (Panteleev-Kalachev) CSS code over F_2[C_L].
 *  shifts_A is (r_a x c_a) matrix of circulant shifts in [0, L) or -1 for zero block;
 *  shifts_B is (r_b x c_b) matrix of circulant shifts in [0, L) or -1 for zero block.
 * @stability beta
 */
MOONLAB_API int qldpc_build_lifted_product(size_t lift_L,
                                           size_t r_a, size_t c_a, const int* shifts_A,
                                           size_t r_b, size_t c_b, const int* shifts_B,
                                           moonlab_parity_matrix_t** out_Hx,
                                           moonlab_parity_matrix_t** out_Hz);

/* =========================================================================
 * BP, Bit-Packed OSD-CS, True BP-LSD, and True Relay-BP Decoders
 * ========================================================================= */

typedef struct qldpc_lsd_telemetry {
    size_t initial_clusters;
    size_t final_clusters;
    size_t cluster_merges;
    size_t max_cluster_checks;
    size_t max_cluster_vars;
    bool localized_solved;
} qldpc_lsd_telemetry_t;

typedef struct qldpc_relay_telemetry {
    size_t legs_run;
    size_t legs_converged;
    size_t distinct_solutions;
    size_t best_leg_index;
} qldpc_relay_telemetry_t;

bool qldpc_syndrome_matches(const moonlab_parity_matrix_t* H,
                            const uint8_t* corr,
                            const uint8_t* target_syn);

bool qldpc_run_min_sum_bp(const moonlab_parity_matrix_t* H,
                          const uint8_t* syn,
                          const double* prior_llr,
                          size_t max_iters,
                          double scale,
                          double damping,
                          bool serial_schedule,
                          uint8_t* out_hard,
                          double* out_post_llr,
                          size_t* out_iters);

bool qldpc_run_osd_bitpacked(const moonlab_parity_matrix_t* H,
                             const uint8_t* syn,
                             const double* post_llr,
                             const double* prior_llr,
                             size_t osd_order,
                             uint8_t* out_corr);

/** @stability beta */
MOONLAB_API bool qldpc_run_bp_lsd(const moonlab_parity_matrix_t* H,
                                  const uint8_t* syn,
                                  const double* prior_llr,
                                  size_t max_bp_iters,
                                  double min_sum_scale,
                                  uint8_t* out_corr,
                                  size_t* out_bp_iters,
                                  qldpc_lsd_telemetry_t* out_tel);

/** @stability beta */
MOONLAB_API bool qldpc_run_relay_bp(const moonlab_parity_matrix_t* H,
                                    const uint8_t* syn,
                                    const double* prior_llr,
                                    size_t max_bp_iters,
                                    double min_sum_scale,
                                    size_t num_legs,
                                    uint64_t seed,
                                    uint8_t* out_corr,
                                    size_t* out_total_iters,
                                    qldpc_relay_telemetry_t* out_tel);

bool qldpc_decode_erasure_bitpacked(const moonlab_parity_matrix_t* H,
                                    const uint8_t* syndrome,
                                    const uint8_t* erasure_mask,
                                    uint8_t* out_correction,
                                    size_t* out_weight);

/* =========================================================================
 * Circuit-Level Magic State Cultivation Simulator
 * ========================================================================= */

typedef struct qldpc_cultivation_telemetry {
    size_t num_data_qubits;
    size_t num_checks;
    size_t num_fault_locations;
    size_t direct_survived;
    size_t direct_logical_errors;
    size_t stratified_shots_total;
    bool css_commutes;
} qldpc_cultivation_telemetry_t;

/** @stability beta */
MOONLAB_API int qldpc_magic_state_cultivation_sim(size_t d_cultivate,
                                                  double physical_p,
                                                  size_t mc_trials,
                                                  uint64_t seed,
                                                  moonlab_cultivation_result_t* out,
                                                  qldpc_cultivation_telemetry_t* out_tel);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_QLDPC_INTERNAL_H */
