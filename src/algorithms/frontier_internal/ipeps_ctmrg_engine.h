/**
 * @file ipeps_ctmrg_engine.h
 * @brief Genuine 2x2 Bipartite 2-Site iPEPS Simple Update (Tensor Contraction + SVD + Bond Weights)
 *        and Directional Corner Transfer Matrix Renormalization Group (CTMRG) Engine.
 */

#ifndef MOONLAB_IPEPS_CTMRG_ENGINE_H
#define MOONLAB_IPEPS_CTMRG_ENGINE_H

#include "../../applications/moonlab_api.h"

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum moonlab_ipeps_model {
    MOONLAB_IPEPS_TFIM_2D = 0,       /* H = -J sum_<ij> Z_i Z_j - h sum_i X_i */
    MOONLAB_IPEPS_HEISENBERG_2D = 1  /* H = +J sum_<ij> (S_i^x S_j^x + S_i^y S_j^y + S_i^z S_j^z) (sublattice-rotated) */
} moonlab_ipeps_model_t;

typedef struct moonlab_ipeps_bipartite {
    size_t D;           /* Bulk virtual bond dimension (2..3) */
    size_t chi;         /* CTMRG environment bond dimension */
    double* A;          /* Sublattice A tensor [2][D][D][D][D] (s, u, r, d, l) */
    double* B;          /* Sublattice B tensor [2][D][D][D][D] (s, u, r, d, l) */
    double* lambda[4];  /* 4 bond weight vectors (length D): 0=u, 1=r, 2=d, 3=l from A */
    /* Directional CTMRG environments (4 corners C1..C4 and 4 edges T1..T4) */
    double* C[4];       /* Each [chi * chi] */
    double* T[4];       /* Each [chi * (D*D) * chi] */
} moonlab_ipeps_bipartite_t;

/** @stability beta */
MOONLAB_API moonlab_ipeps_bipartite_t* moonlab_ipeps_bp_create(size_t D, size_t chi);
/** @stability beta */
MOONLAB_API void moonlab_ipeps_bp_free(moonlab_ipeps_bipartite_t* p);

/** @brief Initialize bipartite iPEPS to product state (theta_a on A, theta_b on B).
 * @stability beta
 */
MOONLAB_API void moonlab_ipeps_bp_set_product(moonlab_ipeps_bipartite_t* p, double theta_a, double theta_b);

/**
 * @brief Genuine 2-site Simple Update imaginary-time evolution:
 *        For every bond direction e in {u, r, d, l}, absorbs environment weights lambda_{e'},
 *        contracts reduced 2-site tensor with exact 2-site Trotter gate exp(-tau * h_{ij}),
 *        runs thin SVD truncation to bond dimension D, updates lambda_e, and restores external weights!
 * @stability beta
 */
MOONLAB_API int moonlab_ipeps_bp_simple_update(moonlab_ipeps_bipartite_t* p,
                                   moonlab_ipeps_model_t model,
                                   double J, double h,
                                   double tau, size_t steps);

typedef struct moonlab_ipeps_ctmrg_obs {
    double mag_z_a;
    double mag_z_b;
    double mag_x_a;
    double bond_energy;     /* <h_{ij}> on a single nearest-neighbor bond */
    double energy_per_site; /* 2 * <h_{ij}> (for Heisenberg) or -2*J*<ZZ> - h*<X> (for TFIM) */
    double ctmrg_corner_diff;
} moonlab_ipeps_ctmrg_obs_t;

/** @brief Converge 4-corner/4-edge directional CTMRG via SVD projectors and measure observables.
 * @stability beta
 */
MOONLAB_API int moonlab_ipeps_bp_ctmrg_measure(moonlab_ipeps_bipartite_t* p,
                                   moonlab_ipeps_model_t model,
                                   double J, double h,
                                   size_t ctmrg_iters,
                                   moonlab_ipeps_ctmrg_obs_t* out);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_IPEPS_CTMRG_ENGINE_H */
