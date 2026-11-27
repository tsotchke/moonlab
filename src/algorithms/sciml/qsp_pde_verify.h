/**
 * @file qsp_pde_verify.h
 * @brief D8 Scientific Computing, QSP/QSVT, Quantum PDE/CFD & Verification:
 *        - QSP / GQSP / QSVT SU(2) Signal Processing & Chebyshev Polynomial Evaluation
 *        - Carleman Linearization + Schrodingerisation 1D Nonlinear Burgers/Heat PDE Solver
 *        - Iterative Quantum Amplitude Estimation (IQAE) with Clopper-Pearson Confidence Bounds
 *        - Classical Shadows (Pauli Random-Basis Estimator with Median-of-Means)
 *        - Gate Set Tomography (GST) Process Matrix Reconstruction
 *
 * @stability evolving
 */

#ifndef MOONLAB_QSP_PDE_VERIFY_H
#define MOONLAB_QSP_PDE_VERIFY_H

#include <complex.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../../applications/moonlab_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 1. QSP / QSVT SU(2) Signal Processing & Phase-Factor Evaluation */
/**
 * @brief Evaluate QSP SU(2) sequence U_Phi(x) = e^{i phi_0 Z} prod_{k=1}^d [W(x) e^{i phi_k Z}]
 *        where W(x) = [[x, i*sqrt(1-x^2)], [i*sqrt(1-x^2), x]] (Wx convention).
 *        Returns P(x) = U_Phi(x)[0,0] (exact Chebyshev T_d(x) when all phi_k = 0!).
 * @stability beta
 */
MOONLAB_API double _Complex moonlab_qsp_eval_wx(double x, const double* phases, size_t degree);

/**
 * @brief Apply QSVT polynomial transformation P(A) to a Hermitian matrix A (||A|| <= 1)
 *        via exact spectral singular-value transformation using QSP phase angles!
 * @stability beta
 */
MOONLAB_API int moonlab_qsvt_apply_hermitian(size_t dim, const double* A_sym,
                                             const double* phases, size_t degree,
                                             double* out_PA);

/* 2. Carleman Linearization (1D Viscous Burgers) & Schrodingerisation (1D Heat/Advection) */
typedef struct moonlab_carleman_result {
    double final_u;
    double analytic_u;
    double abs_error;
    size_t carleman_dim;
} moonlab_carleman_result_t;

/** @brief Carleman linearization of nonlinear Riccati/Burgers ODE du/dt = -nu*u - alpha*u^2 to order K! @stability beta */
MOONLAB_API int moonlab_pde_carleman_burgers_ode(double u0, double nu, double alpha,
                                                 double t_end, size_t carleman_order,
                                                 moonlab_carleman_result_t* out);

/**
 * @brief Schrodingerisation (Jin-Liu-Yu PRL 2024) of 1D Heat PDE du/dt = D * d^2u/dx^2:
 *        Lifts non-unitary dissipative PDE into a unitary Schrodinger evolution in an auxiliary
 *        warped-phase coordinate p via Fourier transform and recovers exact u(x, t)!
 * @stability beta
 */
MOONLAB_API int moonlab_pde_schrodingerisation_heat_1d(size_t nx, double diff_D, double t_end,
                                                       const double* u_init, double* u_out);

/* 3. Iterative Quantum Amplitude Estimation (IQAE) */
typedef struct moonlab_iqae_result {
    double estimated_amp_sq; /* Estimated sin^2(theta) = a */
    double ci_low;
    double ci_high;
    size_t total_oracle_calls;
    size_t max_grover_power_k;
} moonlab_iqae_result_t;

/** @stability beta */
MOONLAB_API int moonlab_iqae_estimate(double true_prob_a, double eps_target, double alpha_conf,
                                      uint64_t seed, moonlab_iqae_result_t* out);

/* 4. Classical Shadows (Pauli Random-Basis + Median-of-Means) */
typedef struct moonlab_pauli_shadow_sample {
    uint8_t basis[16];   /* 0=X, 1=Y, 2=Z per qubit */
    uint8_t outcome[16]; /* 0 (+1 eig) or 1 (-1 eig) per qubit */
} moonlab_pauli_shadow_sample_t;

/** @brief Collect `num_snapshots` randomized Pauli shadow measurements from dense statevector psi (2^n). @stability beta */
MOONLAB_API int moonlab_shadows_collect_pauli(size_t num_qubits, const double _Complex* psi,
                                              size_t num_snapshots, uint64_t seed,
                                              moonlab_pauli_shadow_sample_t* out_samples);

/** @brief Predict <P> via median-of-means classical shadow estimator (ops: 0=I,1=X,2=Z,3=Y). @stability beta */
MOONLAB_API double moonlab_shadows_predict_pauli(size_t num_qubits,
                                                 const moonlab_pauli_shadow_sample_t* samples,
                                                 size_t num_snapshots, size_t num_groups,
                                                 const uint8_t* pauli_ops);

/* 5. Gate Set Tomography (GST) Linear-Inversion 1Q Process Recovery */
typedef struct moonlab_gst_result {
    double ptm[16];          /* Reconstructed 4x4 Pauli Transfer Matrix R_G */
    double process_fidelity; /* Tr(R_ideal^T R_est) / 4 */
    double diamond_est;
} moonlab_gst_result_t;

/** @brief Reconstruct 1Q gate PTM from tomographically complete IC prep/meas probabilities. @stability beta */
MOONLAB_API int moonlab_gst_reconstruct_1q(const double _Complex U_actual[4],
                                           const double _Complex U_ideal[4],
                                           double depol_noise,
                                           moonlab_gst_result_t* out);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_QSP_PDE_VERIFY_H */
