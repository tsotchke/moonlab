/**
 * @file dmft_ed_solver.h
 * @brief Internal D3 Strongly Correlated Materials Engines:
 *        - Multi-Bath / Multi-Orbital Exact Diagonalization (ED) DMFT Impurity Solver
 *          on Matsubara frequencies (plus fast Bethe IPT mode & 2D lattice k-sum)
 *        - Exact Fukui-Hatsugai-Suzuki (FHS) Discrete Berry Curvature & Chern Number
 *        - Lattice Hamiltonians: QWZ, Haldane Honeycomb, Kagome Flat-Band, Kitaev & TBG Moire
 */

#ifndef MOONLAB_DMFT_ED_SOLVER_H
#define MOONLAB_DMFT_ED_SOLVER_H

#include "../../applications/moonlab_api.h"
#include "../materials/materials_frontier.h"

#include <complex.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum moonlab_dmft_solver_mode {
    MOONLAB_DMFT_MODE_ED_BETHE = 0,   /* Multi-bath ED Anderson impurity + Bethe lattice */
    MOONLAB_DMFT_MODE_ED_SQUARE = 1,  /* Multi-bath ED Anderson impurity + 2D square k-sum */
    MOONLAB_DMFT_MODE_IPT_BETHE = 2   /* Fast analytic Bethe Iterated Perturbation Theory */
} moonlab_dmft_solver_mode_t;

typedef struct moonlab_dmft_ed_config {
    double hubbard_u;
    double hopping_t;
    double beta;
    size_t n_bath;              /* Number of discrete bath sites (2..4, default 3) */
    size_t n_matsubara;         /* Number of positive Matsubara frequencies */
    size_t max_iters;
    double mix_alpha;           /* Self-consistency mixing in (0, 1] */
    double conv_tol;
    moonlab_dmft_solver_mode_t mode;
} moonlab_dmft_ed_config_t;

typedef struct moonlab_dmft_ed_result {
    moonlab_dmft_result_t base;
    double bath_eps[4];
    double bath_v[4];
    double bath_fit_residual;
    double imp_occupancy;       /* <n_up + n_dn> on impurity (== 1.0 at half-filling) */
    double _Complex g_imp_w0;   /* Impurity Green's function at lowest Matsubara freq */
    double _Complex sigma_w0;   /* Self-energy at lowest Matsubara freq */
} moonlab_dmft_ed_result_t;

/** @stability beta */
MOONLAB_API int moonlab_dmft_ed_solve(const moonlab_dmft_ed_config_t* cfg,
                                      moonlab_dmft_ed_result_t* out);

/* 2-orbital Kanamori Anderson Impurity Model ED solver (U, U' = U - 2*J_H, J_H) */
typedef struct moonlab_dmft_multiorb_result {
    double quasiparticle_weight_z[2];
    double double_occ_intra;
    double spin_spin_corr;      /* <S_1z S_2z> Hund's coupling alignment */
    double self_consistency_err;
    size_t iters_used;
} moonlab_dmft_multiorb_result_t;

/** @stability beta */
MOONLAB_API int moonlab_dmft_ed_two_orbital_kanamori(double hubbard_u, double hund_jh,
                                         double hopping_t, double beta,
                                         size_t n_matsubara, size_t max_iters,
                                         moonlab_dmft_multiorb_result_t* out);

/* Lattice models & exact Fukui-Hatsugai-Suzuki (FHS) discrete Berry curvature / Chern number */
typedef enum moonlab_lattice_topo_model {
    MOONLAB_TOPO_QWZ = 0,         /* 2-band Qi-Wu-Zhang square Chern insulator */
    MOONLAB_TOPO_HALDANE = 1,     /* 2-band Haldane honeycomb model */
    MOONLAB_TOPO_KAGOME = 2,      /* 3-band Kagome lattice with staggered magnetic flux */
    MOONLAB_TOPO_TBG_MOIRE = 3    /* 4-band minimal Bistritzer-MacDonald moire flat-band model */
} moonlab_lattice_topo_model_t;

typedef struct moonlab_fhs_topo_result {
    double chern_number;          /* Exact quantized FHS integer Chern number of occupied band(s) */
    double integrated_metric;     /* Integrated quantum metric Tr[g(k)] / (2*pi) */
    double bandwidth;             /* Energy bandwidth of target band */
    double direct_gap;            /* Minimum direct gap to next band */
} moonlab_fhs_topo_result_t;

/** @stability beta */
MOONLAB_API int moonlab_materials_fhs_topology(moonlab_lattice_topo_model_t model,
                                   double param1, double param2,
                                   size_t nk_grid,
                                   moonlab_fhs_topo_result_t* out);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_DMFT_ED_SOLVER_H */
