/**
 * @file primitive_mitigation.h
 * @brief K1 Primitive-Level Error Mitigation: PEC, PEA/ZNE, and Operator-Level TEM.
 *
 * @stability stable
 */

#ifndef MOONLAB_PRIMITIVE_MITIGATION_H
#define MOONLAB_PRIMITIVE_MITIGATION_H

#include "../core/pauli_sparse.h"
#include "../applications/moonlab_api.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Quasi-probability representation for inverse single-qubit depolarizing channel. */
typedef struct moonlab_pec_1q_qpd {
    double eta[4];       /* Coefficients for I, X, Y, Z (eta[0] > 1, eta[1..3] < 0) */
    double probs[4];     /* Sampling probabilities |eta_k| / gamma */
    int signs[4];        /* Sign of each term (+1 or -1) */
    double gamma;        /* 1-norm overhead sum_k |eta_k| = (1 + 0.5*p) / (1 - p) for depol p */
} moonlab_pec_1q_qpd_t;

/** @brief Compute exact quasi-probability decomposition of inverse 1Q depolarizing channel. @stability beta */
MOONLAB_API int moonlab_pec_decompose_depolarizing_1q(double p, moonlab_pec_1q_qpd_t* out);

/** @brief Compute exact quasi-probability decomposition of inverse 2Q depolarizing channel (16 Paulis). @stability beta */
MOONLAB_API int moonlab_pec_decompose_depolarizing_2q(double p, double out_eta[16], double* out_gamma);

/** @brief Total sampling overhead gamma_total = prod_k gamma_k and variance multiplier gamma^2. @stability beta */
MOONLAB_API double moonlab_pec_circuit_overhead(const double* gate_gammas, size_t num_gates);

/**
 * @brief Exact Richardson zero-noise extrapolation for distinct noise scale factors lambda[0..n-1].
 *        Also computes variance amplification sum_i |c_i|^2 (with Lagrange weights c_i).
 * @stability beta
 */
MOONLAB_API int moonlab_zne_richardson(const double* lambdas, const double* values, size_t n,
                                       double* out_extrapolated, double* out_var_factor);

/**
 * @brief Exponential zero-noise extrapolation fitting y(lambda) = a * exp(-b * lambda) + c
 *        (or pure exponential y = a * exp(-b * lambda) when n == 2).
 * @stability beta
 */
MOONLAB_API int moonlab_zne_exponential(const double* lambdas, const double* values, size_t n,
                                        double* out_extrapolated);

/**
 * @brief Probabilistic Error Amplification (PEA): given measured expectation at noise rate p,
 *        amplify noise cleanly to lambda*p via Pauli-channel insertion factor.
 * @stability beta
 */
MOONLAB_API double moonlab_pea_amplified_rate(double base_depol_p, double lambda);

/**
 * @brief Tensor / Operator-Level Error Mitigation (TEM) directly in Heisenberg SPD:
 *        applies exact inverse depolarizing map E^{-1\dagger}(P) = P / (1 - p) on active qubits!
 *        Accumulates the exact operator-norm amplification factor into *out_amplification.
 * @stability beta
 */
MOONLAB_API int moonlab_tem_invert_depolarizing_spd(moonlab_pauli_sum_t* sum, size_t q, double p,
                                                    double* out_amplification);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_PRIMITIVE_MITIGATION_H */
