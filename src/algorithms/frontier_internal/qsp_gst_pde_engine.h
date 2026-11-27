/**
 * @file qsp_gst_pde_engine.h
 * @brief Internal D5-D7 Engines:
 *        - Symmetric QSP / QSVT Exact Phase Angle Finder (Dong-Meng-Whaley-Lin Newton/LM)
 *        - Full Noisy-Counts Gate Set Tomography (LGST + Projected CPTP MLE + Diamond Bound)
 *        - Quantum PDE Solvers (Crank-Nicolson Advection-Diffusion, Split-Step Schrodinger, Burgers)
 */

#ifndef MOONLAB_QSP_GST_PDE_ENGINE_H
#define MOONLAB_QSP_GST_PDE_ENGINE_H

#include "../../applications/moonlab_api.h"
#include "../sciml/qsp_pde_verify.h"

#include <complex.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Real Symmetric QSP / QSVT Phase Finder
 * ========================================================================= */

typedef struct moonlab_qsp_phase_result {
    size_t degree;
    double max_poly_error;      /* max_{x in [-1,1]} |Re W_00(x; Phi) - P(x)| */
    size_t iterations;
    bool converged;
} moonlab_qsp_phase_result_t;

/**
 * @brief Find exact symmetric QSP phase angles Phi[0..degree] (phi_k = phi_{d-k}) such that
 *        Re(moonlab_qsp_eval_wx(x, Phi, degree)) == sum_{k=0}^degree cheb_coeffs[k] * T_k(x)
 *        for a real definite-parity polynomial with max_{|x|<=1} |P(x)| <= 1 - delta.
 * @stability beta
 */
MOONLAB_API int moonlab_qsp_find_symmetric_phases(size_t degree,
                                      const double* cheb_coeffs,
                                      size_t max_iters,
                                      double tol,
                                      double* out_phases,
                                      moonlab_qsp_phase_result_t* out_info);

/* =========================================================================
 * 2. Real Gate Set Tomography Strictly from Noisy Measurement Counts
 * ========================================================================= */

typedef struct moonlab_gst_counts_dataset {
    size_t shots_per_circuit;
    size_t id_counts[16];       /* Measured |0> counts for M_i * F_j (i,j in 0..3) */
    size_t gate_counts[16];     /* Measured |0> counts for M_i * G * F_j */
    size_t germ2_counts[16];    /* Optional: M_i * G^2 * F_j (zero if !has_germs) */
    size_t germ4_counts[16];    /* Optional: M_i * G^4 * F_j (zero if !has_germs) */
    bool has_germs;
} moonlab_gst_counts_dataset_t;

typedef struct moonlab_gst_mle_result {
    double ptm[16];             /* Reconstructed CPTP 4x4 Pauli Transfer Matrix */
    double min_choi_eigenvalue; /* Verified >= -1e-12 (strictly CP!) */
    double tp_violation;        /* max |R_{0,j} - delta_{0,j}| (strictly TP!) */
    double entanglement_fidelity;
    double diamond_lower_bound; /* 0.5 * ||rho_choi - rho_ideal||_1 */
    double diamond_upper_bound; /* ||rho_choi - rho_ideal||_1 */
    double neg_log_likelihood;
} moonlab_gst_mle_result_t;

/** @brief Black-box simulator generating finite-shot binomial GST counts (test harness only).
 * @stability beta
 */
MOONLAB_API int moonlab_gst_simulate_1q_counts(const double _Complex U_secret[4],
                                   double depol_noise,
                                   size_t shots_per_circuit,
                                   bool include_germs,
                                   uint64_t seed,
                                   moonlab_gst_counts_dataset_t* out_data);

/** @brief Pure probability-only LGST solver (NEVER accesses U_actual!).
 * @stability beta
 */
MOONLAB_API int moonlab_gst_lgst_from_probs(const double g_id[16], const double g_gate[16],
                                double out_ptm[16]);

/**
 * @brief Full Gate Set Tomography strictly from noisy measurement counts:
 *        LGST initialization -> Projected CPTP-Constrained MLE over fiducials + germs
 *        -> Choi PSD & TP certification + entanglement fidelity & diamond bounds.
 * @stability beta
 */
MOONLAB_API int moonlab_gst_reconstruct_from_counts(const moonlab_gst_counts_dataset_t* data,
                                        const double _Complex U_ideal[4],
                                        moonlab_gst_mle_result_t* out);

/* =========================================================================
 * 3. Real Quantum PDE Solvers (Crank-Nicolson, Split-Step Schrodinger, Burgers)
 * ========================================================================= */

/** @brief Periodic 1D Advection-Diffusion du/dt + c*du/dx = D*d^2u/dx^2 via Crank-Nicolson.
 * @stability beta
 */
MOONLAB_API int moonlab_pde_crank_nicolson_advdiff(size_t nx, double L, double vel_c, double diff_D,
                                       double t_end, size_t n_steps,
                                       const double* u_init, double* u_out);

/** @brief Periodic 1D Schrodinger i*dpsi/dt = (-0.5*d^2/dx^2 + V(x))*psi via Strang split-step Fourier.
 * @stability beta
 */
MOONLAB_API int moonlab_pde_splitstep_schrodinger(size_t nx, double L, const double* V_x,
                                      double t_end, size_t n_steps,
                                      const double _Complex* psi_init,
                                      double _Complex* psi_out);

/** @brief Periodic 1D Viscous Burgers du/dt + u*du/dx = nu*d^2u/dx^2 via RK4 spectral/FD scheme.
 * @stability beta
 */
MOONLAB_API int moonlab_pde_viscous_burgers_1d(size_t nx, double L, double nu,
                                   double t_end, size_t n_steps,
                                   const double* u_init, double* u_out);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_QSP_GST_PDE_ENGINE_H */
