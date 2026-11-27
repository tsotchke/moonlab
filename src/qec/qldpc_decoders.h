/**
 * @file qldpc_decoders.h
 * @brief K4 General qLDPC Decoders (BP-OSD, BP-LSD, Relay-BP), Erasure Decoder,
 *        QGT-Geometric Reweighted Decoder, and Magic State Cultivation Simulator.
 *
 * @stability stable
 */

#ifndef MOONLAB_QLDPC_DECODERS_H
#define MOONLAB_QLDPC_DECODERS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../applications/moonlab_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Sparse GF(2) parity-check matrix H (m checks x n data qubits/faults) in CSR + CSC form. */
typedef struct moonlab_parity_matrix {
    size_t num_checks;
    size_t num_vars;
    size_t nnz;
    size_t* row_ptr;    /* Length num_checks + 1 */
    size_t* col_idx;    /* Length nnz */
    size_t* col_ptr;    /* Length num_vars + 1 */
    size_t* row_idx;    /* Length nnz */
} moonlab_parity_matrix_t;

typedef enum moonlab_qldpc_decoder_kind {
    MOONLAB_QLDPC_BP_ONLY = 0,
    MOONLAB_QLDPC_BP_OSD_0 = 1,
    MOONLAB_QLDPC_BP_OSD_CS = 2,
    MOONLAB_QLDPC_BP_LSD = 3,
    MOONLAB_QLDPC_RELAY_BP = 4,
    MOONLAB_QLDPC_ERASURE_PEEL_GE = 5,
    MOONLAB_QLDPC_QGT_GEOMETRIC = 6
} moonlab_qldpc_decoder_kind_t;

typedef struct moonlab_qldpc_decode_config {
    moonlab_qldpc_decoder_kind_t kind;
    size_t max_bp_iters;
    double min_sum_scale;        /* Normalized min-sum scaling alpha (default 0.75) */
    size_t osd_order;            /* Combination-sweep order (e.g. 2 for OSD-CS) */
    size_t relay_legs;           /* Number of randomized Relay-BP legs (default 5) */
    double qgt_curvature_gain;   /* Geometric metric/curvature LLR reweight gain */
    uint64_t seed;
} moonlab_qldpc_decode_config_t;

typedef struct moonlab_qldpc_decode_result {
    bool converged;              /* H * correction == syndrome (mod 2) */
    size_t bp_iters_used;
    size_t weight;               /* Hamming weight of decoded correction */
    double log_likelihood_cost;
} moonlab_qldpc_decode_result_t;

/* Parity matrix constructors */
/** @stability beta */
MOONLAB_API moonlab_parity_matrix_t* moonlab_parity_from_dense(size_t m, size_t n, const uint8_t* H_dense);
/** @stability beta */
MOONLAB_API void moonlab_parity_free(moonlab_parity_matrix_t* H);

/** @brief Built-in Steane [[7,1,3]] CSS parity check matrix H_X = H_Z (3 x 7). @stability beta */
MOONLAB_API moonlab_parity_matrix_t* moonlab_parity_steane_7_1_3(void);

/**
 * @brief Built-in Gross / Bivariate-Bicycle qLDPC code (e.g. [[72,12,6]]: l=6, m=6,
 *        A = x^3 + y + y^2, B = y^3 + x + x^2 -> H_X = [A | B] of size 36 x 72)!
 * @stability beta
 */
MOONLAB_API moonlab_parity_matrix_t* moonlab_parity_bivariate_bicycle_72_12_6(void);

/** @brief Compute exact syndrome s = H * e (mod 2). @stability beta */
MOONLAB_API int moonlab_parity_syndrome(const moonlab_parity_matrix_t* H,
                                        const uint8_t* error_vec,
                                        uint8_t* out_syndrome);

/** @stability beta */
MOONLAB_API void moonlab_qldpc_config_default(moonlab_qldpc_decode_config_t* cfg);

/**
 * @brief Decode syndrome s using BP-OSD / BP-LSD / Relay-BP / QGT-Geometric decoder!
 *
 * @param H                Parity-check matrix (m x n).
 * @param syndrome         Length-m binary syndrome vector.
 * @param prior_probs      Length-n per-variable error probabilities p_j in (0, 0.5).
 * @param qgt_metric_diag  Optional length-n Fubini-Study / Berry-curvature weights (used by QGT_GEOMETRIC).
 * @param cfg              Decoder configuration.
 * @param out_correction   Length-n decoded binary correction vector.
 * @param out_res          Decoding status & weight telemetry.
 * @stability beta
 */
MOONLAB_API int moonlab_qldpc_decode(const moonlab_parity_matrix_t* H,
                                     const uint8_t* syndrome,
                                     const double* prior_probs,
                                     const double* qgt_metric_diag,
                                     const moonlab_qldpc_decode_config_t* cfg,
                                     uint8_t* out_correction,
                                     moonlab_qldpc_decode_result_t* out_res);

/**
 * @brief Erasure-aware decoder (peeling + GF(2) Gaussian elimination restricted to
 *        known erasure support, correcting up to d - 1 erasures deterministically!).
 * @stability beta
 */
MOONLAB_API int moonlab_qldpc_decode_erasure(const moonlab_parity_matrix_t* H,
                                             const uint8_t* syndrome,
                                             const uint8_t* erasure_mask,
                                             uint8_t* out_correction,
                                             moonlab_qldpc_decode_result_t* out_res);

/* -------------------------------------------------------------------------
 * Magic State Cultivation Simulator (Gidney-Shutty-Jones 2024/2025)
 * ------------------------------------------------------------------------- */

typedef struct moonlab_cultivation_result {
    size_t code_distance;
    double physical_error_rate;
    double survival_probability;       /* Post-selection acceptance rate */
    double logical_t_infidelity;       /* Residual logical T-state error rate */
    double qubit_cycles_per_t_state;   /* Expected spacetime volume per cultivated |T> */
    double factory_15to1_qubit_cycles; /* Reference 15-to-1 distillation spacetime volume */
    double spacetime_speedup;          /* factory_15to1 / cultivation volume ratio */
} moonlab_cultivation_result_t;

/** @stability beta */
MOONLAB_API int moonlab_magic_state_cultivation_estimate(size_t d_cultivate,
                                                         double physical_p,
                                                         size_t mc_trials,
                                                         uint64_t seed,
                                                         moonlab_cultivation_result_t* out);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_QLDPC_DECODERS_H */
