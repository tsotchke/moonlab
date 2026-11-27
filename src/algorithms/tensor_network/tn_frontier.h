/**
 * @file tn_frontier.h
 * @brief K2 Tensor-Network Frontier Primitives:
 *        - Cotengra-class Hypergraph Contraction Path Planner + Dynamic Index Slicing
 *        - Purity-Preserving Open-System MPDO Truncation (Kraus/Choi PSD guarantee)
 *        - 2D iPEPS + CTMRG Environment Contraction Engine
 *        - Adaptive Quantics Tensor Cross Interpolation (QTCI) + O(N chi^2) Quadrature
 *
 * @stability stable
 */

#ifndef MOONLAB_TN_FRONTIER_H
#define MOONLAB_TN_FRONTIER_H

#include <complex.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../../applications/moonlab_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * 1. Cotengra-Class Hypergraph Contraction Path Planner + Dynamic Slicing
 * ------------------------------------------------------------------------- */

#define MOONLAB_TN_MAX_TENSORS  256u
#define MOONLAB_TN_MAX_INDICES  512u
#define MOONLAB_TN_MAX_RANK     16u

typedef struct moonlab_tn_hypergraph {
    size_t num_tensors;
    size_t num_indices;
    size_t index_dims[MOONLAB_TN_MAX_INDICES];
    size_t tensor_ranks[MOONLAB_TN_MAX_TENSORS];
    size_t tensor_indices[MOONLAB_TN_MAX_TENSORS][MOONLAB_TN_MAX_RANK];
    size_t output_rank;
    size_t output_indices[MOONLAB_TN_MAX_RANK];
} moonlab_tn_hypergraph_t;

typedef struct moonlab_tn_pair {
    size_t a;
    size_t b;
    double step_flops;
    size_t result_elements;
} moonlab_tn_pair_t;

typedef struct moonlab_tn_plan {
    size_t num_steps;
    moonlab_tn_pair_t* steps;        /* Length num_steps (num_tensors - 1) */
    size_t num_sliced;
    size_t* sliced_indices;          /* Dynamically sliced index IDs */
    double slice_factor;             /* Product of sliced index dimensions */
    double total_flops;              /* Total FLOPs including slices */
    double naive_linear_flops;       /* Baseline naive sequential FLOPs */
    size_t peak_elements;            /* Peak intermediate tensor elements per slice */
    size_t peak_bytes;               /* Peak bytes (16 bytes/complex128) */
} moonlab_tn_plan_t;

/** @stability beta */
MOONLAB_API int moonlab_tn_plan_contraction(const moonlab_tn_hypergraph_t* hg,
                                            size_t memory_limit_bytes,
                                            uint64_t seed,
                                            moonlab_tn_plan_t* out_plan);
/** @stability beta */
MOONLAB_API void moonlab_tn_plan_free(moonlab_tn_plan_t* plan);

/* -------------------------------------------------------------------------
 * 2. Purity-Preserving Open-System MPDO Truncation
 * ------------------------------------------------------------------------- */

typedef struct moonlab_mpdo_trunc_result {
    size_t kept_rank;
    double trace_norm_error;  /* Certified trace-distance upper bound */
    double min_eigenvalue;    /* Verified >= -1e-13 (strictly PSD) */
    double trace_value;       /* Verified == 1.0 */
} moonlab_mpdo_trunc_result_t;

/**
 * @brief Truncate a locally purified MPDO Kraus factor M (dim x kraus_rank)
 *        representing rho = M * M^\dagger to target_rank while strictly
 *        preserving complete positivity (PSD) and unit trace!
 * @stability beta
 */
MOONLAB_API int moonlab_mpdo_truncate_positive(size_t dim, size_t kraus_rank,
                                               const double _Complex* M_in,
                                               size_t target_rank,
                                               double _Complex* rho_out,
                                               moonlab_mpdo_trunc_result_t* out_info);

/* -------------------------------------------------------------------------
 * 3. 2D Infinite PEPS (iPEPS) + CTMRG Engine
 * ------------------------------------------------------------------------- */

typedef struct moonlab_ipeps {
    size_t D;           /* Bulk virtual bond dimension (e.g. 2 or 3) */
    size_t chi;         /* CTMRG environment bond dimension */
    double* A;          /* Real symmetric bulk tensor A[2][D][D][D][D] (s,u,r,d,l) */
    double* C;          /* Corner transfer matrix C[chi][chi] */
    double* T;          /* Edge transfer tensor T[chi][D*D][chi] */
} moonlab_ipeps_t;

/** @stability beta */
MOONLAB_API moonlab_ipeps_t* moonlab_ipeps_create(size_t D, size_t chi);
/** @stability beta */
MOONLAB_API void moonlab_ipeps_free(moonlab_ipeps_t* p);

/** @brief Initialize iPEPS to product state cos(theta/2)|0> + sin(theta/2)|1>. @stability beta */
MOONLAB_API void moonlab_ipeps_set_product(moonlab_ipeps_t* p, double theta);

/** @brief Run Simple-Update imaginary-time evolution for 2D TFIM H = -J sum Z_i Z_j - h sum X_i. @stability beta */
MOONLAB_API int moonlab_ipeps_simple_update_tfim(moonlab_ipeps_t* p, double J, double h,
                                                 double tau, size_t steps);

/** @brief Converge CTMRG environment (C, T) and evaluate thermodynamic-limit <Z>, <X>, and E/site. @stability beta */
MOONLAB_API int moonlab_ipeps_ctmrg_expect(moonlab_ipeps_t* p, double J, double h,
                                           size_t ctmrg_iters,
                                           double* out_mag_z, double* out_mag_x,
                                           double* out_energy_per_site);

/* -------------------------------------------------------------------------
 * 4. Adaptive Quantics Tensor Cross Interpolation (QTCI)
 * ------------------------------------------------------------------------- */

typedef double (*moonlab_qtci_fn_t)(double x, void* ctx);

typedef struct moonlab_qtci {
    size_t num_bits;     /* Grid size N = 2^num_bits on [x_min, x_max] */
    double x_min;
    double x_max;
    size_t* ranks;       /* Length num_bits + 1, ranks[0]=ranks[num_bits]=1 */
    double** cores;      /* cores[k] has shape [ranks[k]][2][ranks[k+1]] */
    size_t eval_count;   /* Exact number of function evaluations used */
    double max_pivot_err;
} moonlab_qtci_t;

/** @brief Build a Quantics Tensor Train (QTT) approximation of f(x) on [x_min, x_max] via adaptive cross interpolation. @stability beta */
MOONLAB_API moonlab_qtci_t* moonlab_qtci_build(moonlab_qtci_fn_t fn, void* ctx,
                                               double x_min, double x_max,
                                               size_t num_bits, size_t max_bond_dim,
                                               double tol);
/** @stability beta */
MOONLAB_API void moonlab_qtci_free(moonlab_qtci_t* q);

/** @brief Evaluate QTCI approximation at grid index idx in [0, 2^num_bits). @stability beta */
MOONLAB_API double moonlab_qtci_eval_index(const moonlab_qtci_t* q, uint64_t idx);

/** @brief Evaluate exact Riemann integral over [x_min, x_max] in O(num_bits * chi^2) time! @stability beta */
MOONLAB_API double moonlab_qtci_integrate(const moonlab_qtci_t* q);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_TN_FRONTIER_H */
