/**
 * @file open_systems.h
 * @brief K3 Unified Open-System Dynamics, Pulse Optimal Control & Quantum Metrology:
 *        - GKSL Lindblad Master Equation + Steady State
 *        - Monte Carlo Wave Function (MCWF) Quantum Jump Trajectories
 *        - Non-Markovian HEOM (Hierarchical Equations of Motion) + TEMPO Process Tensor
 *        - GRAPE (Analytic Adjoint Gate Optimization) & Krotov State-Transfer Control
 *        - Exact SLD Quantum Fisher Information, Wineland Spin Squeezing, NV Magnetometry
 *
 * @stability stable
 */

#ifndef MOONLAB_OPEN_SYSTEMS_H
#define MOONLAB_OPEN_SYSTEMS_H

#include <complex.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../../applications/moonlab_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * 1. GKSL Lindblad Master Equation & MCWF Quantum Jump Unraveling
 * ------------------------------------------------------------------------- */

/** @stability beta */
MOONLAB_API int moonlab_lindblad_evolve(size_t dim,
                                        const double _Complex* H,
                                        const double _Complex* const* collapse_ops,
                                        size_t num_collapse,
                                        const double _Complex* rho_init,
                                        double dt, size_t num_steps,
                                        double _Complex* rho_out);

/** @stability beta */
MOONLAB_API int moonlab_mcwf_evolve(size_t dim,
                                    const double _Complex* H,
                                    const double _Complex* const* collapse_ops,
                                    size_t num_collapse,
                                    const double _Complex* psi_init,
                                    double dt, size_t num_steps,
                                    size_t num_trajectories, uint64_t seed,
                                    double _Complex* rho_avg_out);

/* -------------------------------------------------------------------------
 * 2. Non-Markovian Dynamics: HEOM & TEMPO Process Tensor
 * ------------------------------------------------------------------------- */

/**
 * @brief Single-exponential Drude-Lorentz HEOM solver:
 *        Bath correlation C(t) = (c_re + i*c_im) * exp(-gamma * t) coupled via operator Q.
 *        Evolves hierarchy of tier_depth+1 Auxiliary Density Operators (ADOs) via RK4!
 * @stability beta
 */
MOONLAB_API int moonlab_heom_evolve(size_t dim,
                                    const double _Complex* H_sys,
                                    const double _Complex* Q_couple,
                                    double c_re, double c_im, double gamma,
                                    size_t tier_depth,
                                    const double _Complex* rho_init,
                                    double dt, size_t num_steps,
                                    double _Complex* rho_out);

/**
 * @brief TEMPO finite-memory process-tensor solver for ohmic spin-boson dynamics:
 *        H_s = 0.5 * eps * Z + 0.5 * delta * X, coupling Q = 0.5 * Z,
 *        Ohmic spectral density J(w) = 2 * alpha * w * exp(-w / w_c) at inverse temp beta.
 * @stability beta
 */
MOONLAB_API int moonlab_tempo_spin_boson(double eps, double delta,
                                         double alpha, double w_c, double beta,
                                         double dt, size_t num_steps, size_t memory_steps,
                                         const double _Complex rho_init[4],
                                         double _Complex rho_out[4]);

/* -------------------------------------------------------------------------
 * 3. Pulse Optimal Control: GRAPE (Unitary) & Krotov (State Transfer)
 * ------------------------------------------------------------------------- */

typedef struct moonlab_grape_result {
    double final_fidelity;       /* |Tr(U_target^\dagger U)|^2 / d^2 */
    size_t iterations_used;
    double grad_norm;
} moonlab_grape_result_t;

/**
 * @brief GRAPE analytic adjoint pulse optimizer for piecewise-constant controls:
 *        H(t_j) = H_drift + sum_{k=0}^{num_controls-1} u[k * n_slices + j] * H_ctrl[k].
 *        Updates u_inout in place to maximize gate fidelity against U_target!
 * @stability beta
 */
MOONLAB_API int moonlab_grape_optimize(size_t dim,
                                       const double _Complex* H_drift,
                                       const double _Complex* const* H_ctrl,
                                       size_t num_controls,
                                       const double _Complex* U_target,
                                       size_t n_slices, double dt,
                                       size_t max_iters, double lr, double target_fidelity,
                                       double* u_inout,
                                       moonlab_grape_result_t* out_res);

/** @brief Compute exact analytic GRAPE gate fidelity & gradient dF/du[k,j] (for ICC verification!). @stability beta */
MOONLAB_API int moonlab_grape_eval_grad(size_t dim,
                                        const double _Complex* H_drift,
                                        const double _Complex* const* H_ctrl,
                                        size_t num_controls,
                                        const double _Complex* U_target,
                                        size_t n_slices, double dt,
                                        const double* u,
                                        double* out_fidelity,
                                        double* out_grad);

/** @brief Monotonically convergent Krotov pulse optimizer for pure state transfer |psi_0> -> |psi_target>. @stability beta */
MOONLAB_API int moonlab_krotov_optimize(size_t dim,
                                        const double _Complex* H_drift,
                                        const double _Complex* const* H_ctrl,
                                        size_t num_controls,
                                        const double _Complex* psi_init,
                                        const double _Complex* psi_target,
                                        size_t n_slices, double dt,
                                        size_t max_iters, double lambda_a,
                                        double* u_inout,
                                        double* out_fidelity);

/* -------------------------------------------------------------------------
 * 4. Quantum Metrology & Sensing (SLD QFI, Wineland Squeezing, NV Center)
 * ------------------------------------------------------------------------- */

/**
 * @brief Exact SLD Quantum Fisher Information F_Q(rho, G) for unitary encoding
 *        rho(theta) = exp(-i theta G) rho exp(+i theta G), plus Quantum Cramer-Rao Bound.
 * @stability beta
 */
MOONLAB_API int moonlab_qfi_density_matrix(size_t dim,
                                           const double _Complex* rho,
                                           const double _Complex* generator,
                                           double* out_qfi,
                                           double* out_qcrb_single_shot);

/** @brief Wineland metrological spin-squeezing parameter xi_R^2 = N * var_J_perp / |<J>|^2. @stability beta */
MOONLAB_API double moonlab_spin_squeezing_wineland(size_t num_spins, double mean_j_norm, double min_var_j_perp);

typedef struct moonlab_nv_sensitivity {
    double dc_ramsey_t_per_rt_hz;   /* DC Ramsey sensitivity (T / sqrt(Hz)) */
    double ac_cpmg_t_per_rt_hz;     /* AC CPMG dynamical-decoupling sensitivity (T / sqrt(Hz)) */
    double optimal_tau_dc_s;
    double optimal_tau_ac_s;
} moonlab_nv_sensitivity_t;

/** @brief NV-center diamond magnetometry sensitivity calculator (SI units). @stability beta */
MOONLAB_API int moonlab_nv_magnetometry_ramsey(double t2_star_s, double t2_echo_s,
                                               double contrast, double photons_per_shot,
                                               double overhead_s, size_t num_nv,
                                               moonlab_nv_sensitivity_t* out);

/** @brief General multi-pole HEOM evolution with optional Ishizaki-Tanimura terminator. @stability beta */
MOONLAB_API int moonlab_heom_multipole_evolve(size_t dim,
                                              const double _Complex* H_sys,
                                              const double _Complex* Q_couple,
                                              size_t num_poles,
                                              const double* c_re,
                                              const double* c_im,
                                              const double* gamma,
                                              double terminator_res,
                                              size_t tier_depth,
                                              const double _Complex* rho_init,
                                              double dt, size_t num_steps,
                                              double _Complex* rho_out);

/** @brief Compute Matsubara or Hu-Xu-Yan [N-1/N] Pade poles for Drude-Lorentz bath. @stability beta */
MOONLAB_API int moonlab_heom_drude_lorentz_poles(double lambda, double gamma_d, double beta,
                                                 size_t num_aux_poles, bool use_pade,
                                                 double* out_c_re, double* out_c_im,
                                                 double* out_gamma, double* out_terminator);

/** @brief Drude-Lorentz multi-pole HEOM evolution (Matsubara or Pade). @stability beta */
MOONLAB_API int moonlab_heom_drude_lorentz_evolve(size_t dim,
                                                  const double _Complex* H_sys,
                                                  const double _Complex* Q_couple,
                                                  double lambda, double gamma_d, double beta,
                                                  size_t num_aux_poles, bool use_pade,
                                                  size_t tier_depth,
                                                  const double _Complex* rho_init,
                                                  double dt, size_t num_steps,
                                                  double _Complex* rho_out);

/** @brief SVD-compressed MPS/MPO TEMPO spin-boson propagator supporting arbitrary memory depth K. @stability beta */
MOONLAB_API int moonlab_tempo_spin_boson_mps(double eps, double delta,
                                             double alpha, double w_c, double beta,
                                             double dt, size_t num_steps, size_t memory_steps,
                                             size_t max_bond_dim, double svd_cutoff,
                                             const double _Complex rho_init[4],
                                             double _Complex rho_out[4],
                                             size_t* out_max_chi_used);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_OPEN_SYSTEMS_H */
