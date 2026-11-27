/**
 * @file tt_lora_multicore.h
 * @brief Genuine Multi-Core Tensor-Train LoRA (TT-LoRA / MPO-Linear, d >= 3 cores):
 *        - Decomposes M x N weight update Delta W into d Tensor-Train cores
 *          G_k of shape (r_k, m_k, n_k, r_{k+1}) with r_0 = r_d = 1
 *        - Exact TT-SVD compression with certified Frobenius error bound
 *        - Matrix-free fast TT-vector forward contraction y = Delta W * x
 *        - Exact analytic reverse-mode per-core gradient backpropagation (dL/dx, dL/dG_k)
 */

#ifndef MOONLAB_TT_LORA_MULTICORE_H
#define MOONLAB_TT_LORA_MULTICORE_H

#include "../../applications/moonlab_api.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MOONLAB_TT_MAX_CORES 8u

typedef struct moonlab_tt_lora {
    size_t num_cores;                     /* d >= 3 */
    size_t m_dims[MOONLAB_TT_MAX_CORES];  /* Output mode sizes: prod m_k == M */
    size_t n_dims[MOONLAB_TT_MAX_CORES];  /* Input mode sizes:  prod n_k == N */
    size_t ranks[MOONLAB_TT_MAX_CORES + 1u]; /* r_0 = 1, r_1..r_{d-1}, r_d = 1 */
    size_t total_out_dim;                 /* M */
    size_t total_in_dim;                  /* N */
    size_t total_params;                  /* sum_k r_k * m_k * n_k * r_{k+1} */
    double* cores[MOONLAB_TT_MAX_CORES];  /* core[k] layout: [a][mk][nk][b] */
} moonlab_tt_lora_t;

/** @brief Allocate and deterministically initialize a d-core TT-LoRA adapter.
 * @stability beta
 */
MOONLAB_API moonlab_tt_lora_t* moonlab_tt_lora_create(size_t num_cores,
                                          const size_t* m_dims,
                                          const size_t* n_dims,
                                          const size_t* bond_ranks,
                                          uint64_t seed);

/** @stability beta */
MOONLAB_API void moonlab_tt_lora_free(moonlab_tt_lora_t* tt);

/**
 * @brief Exact TT-SVD compression of a dense M x N matrix W_dense into d >= 3 TT cores
 *        with maximum bond rank `max_rank` and relative truncation tolerance `rel_tol`.
 * @stability beta
 */
MOONLAB_API moonlab_tt_lora_t* moonlab_tt_lora_svd_compress(size_t num_cores,
                                                const size_t* m_dims,
                                                const size_t* n_dims,
                                                const double* W_dense,
                                                size_t max_rank,
                                                double rel_tol,
                                                double* out_rel_frob_err);

/** @brief Reconstruct full M x N matrix (for testing / verification only).
 * @stability beta
 */
MOONLAB_API int moonlab_tt_lora_to_dense(const moonlab_tt_lora_t* tt, double* W_out);

/**
 * @brief Fast matrix-free TT-vector forward contraction y = Delta W * x (batch_size vectors)
 *        without ever materializing the M x N matrix!
 * @stability beta
 */
MOONLAB_API int moonlab_tt_lora_forward(const moonlab_tt_lora_t* tt,
                            size_t batch_size,
                            const double* x,
                            double* y_out);

/**
 * @brief Exact analytic reverse-mode backpropagation through all d TT cores:
 *        computes y, dL/dx, and dL/dG_k for every core k = 0..d-1 without materializing W!
 *        `grad_cores_out[k]` must be preallocated to size r_k * m_k * n_k * r_{k+1} (or NULL).
 * @stability beta
 */
MOONLAB_API int moonlab_tt_lora_forward_backward(const moonlab_tt_lora_t* tt,
                                     size_t batch_size,
                                     const double* x,
                                     const double* grad_y,
                                     double* y_out,
                                     double* grad_x_out,
                                     double* const* grad_cores_out);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_TT_LORA_MULTICORE_H */
