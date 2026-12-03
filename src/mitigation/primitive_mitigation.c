/**
 * @file primitive_mitigation.c
 * @brief K1 Primitive-Level Error Mitigation: PEC, PEA/ZNE, and Operator-Level TEM.
 */

#include "primitive_mitigation.h"

#include <math.h>
#include <stdlib.h>

/* 1Q depolarizing channel: E(rho) = (1 - 3p/4)*rho + (p/4)*(X rho X + Y rho Y + Z rho Z)
 * which damps every non-identity Pauli by (1 - p).
 * Exact inverse channel: E^{-1}(rho) = eta_0 rho + eta_1 (X rho X + Y rho Y + Z rho Z)
 * where eta_0 - eta_1 = 1/(1 - p) and eta_0 + 3*eta_1 = 1:
 *   eta_0 = (1 - p/4) / (1 - p) = 1 + 3p / (4(1-p))
 *   eta_1 = -p / (4(1 - p))
 *   gamma = |eta_0| + 3*|eta_1| = (1 + p/2) / (1 - p)! */
int moonlab_pec_decompose_depolarizing_1q(double p, moonlab_pec_1q_qpd_t* out) {
    if (!out || !isfinite(p) || p < 0.0 || p >= 0.75) return -1;
    double denom = 1.0 - p;
    double eta0 = (1.0 - 0.25 * p) / denom;
    double eta1 = -0.25 * p / denom;
    double gamma = fabs(eta0) + 3.0 * fabs(eta1);
    out->eta[0] = eta0;
    out->eta[1] = out->eta[2] = out->eta[3] = eta1;
    out->gamma = gamma;
    for (int k = 0; k < 4; ++k) {
        out->probs[k] = fabs(out->eta[k]) / gamma;
        out->signs[k] = (out->eta[k] >= 0.0) ? 1 : -1;
    }
    return 0;
}

/* 2Q depolarizing channel: damps all 15 non-identity Paulis by (1 - p):
 * E(rho) = (1 - 15p/16) rho + (p/16) sum_{P != II} P rho P.
 * Exact inverse: eta_0 = (1 - p/16)/(1-p), eta_k = -p/(16*(1-p)) for k=1..15.
 * gamma = |eta_0| + 15*|eta_k| = (1 + 7p/8) / (1 - p). */
int moonlab_pec_decompose_depolarizing_2q(double p, double out_eta[16], double* out_gamma) {
    if (!out_eta || !isfinite(p) || p < 0.0 || p >= 0.9375) return -1;
    double denom = 1.0 - p;
    double eta0 = (1.0 - p / 16.0) / denom;
    double etak = -(p / 16.0) / denom;
    out_eta[0] = eta0;
    for (int k = 1; k < 16; ++k) out_eta[k] = etak;
    if (out_gamma) *out_gamma = fabs(eta0) + 15.0 * fabs(etak);
    return 0;
}

double moonlab_pec_circuit_overhead(const double* gate_gammas, size_t num_gates) {
    if (!gate_gammas || num_gates == 0u) return 1.0;
    double prod = 1.0;
    for (size_t i = 0; i < num_gates; ++i) prod *= gate_gammas[i];
    return prod;
}

int moonlab_zne_richardson(const double* lambdas, const double* values, size_t n,
                           double* out_extrapolated, double* out_var_factor) {
    if (!lambdas || !values || n == 0u || !out_extrapolated) return -1;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(lambdas[i]) || !isfinite(values[i])) return -1;
    }
    double est = 0.0;
    double vf = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double num = 1.0, den = 1.0;
        for (size_t j = 0; j < n; ++j) {
            if (j == i) continue;
            double diff = lambdas[i] - lambdas[j];
            if (fabs(diff) < 1e-14) return -1;
            num *= (0.0 - lambdas[j]);
            den *= diff;
        }
        double c_i = num / den;
        est += c_i * values[i];
        vf += c_i * c_i;
    }
    *out_extrapolated = est;
    if (out_var_factor) *out_var_factor = vf;
    return 0;
}

int moonlab_zne_exponential(const double* lambdas, const double* values, size_t n,
                            double* out_extrapolated) {
    if (!lambdas || !values || n < 2u || !out_extrapolated) return -1;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(lambdas[i]) || !isfinite(values[i])) return -1;
    }
    /* Log-linear OLS on positive values (or fallback to Richardson if sign flips). */
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    double sign = (values[0] >= 0.0) ? 1.0 : -1.0;
    for (size_t i = 0; i < n; ++i) {
        double v = sign * values[i];
        if (v <= 1e-15) {
            return moonlab_zne_richardson(lambdas, values, n, out_extrapolated, NULL);
        }
        double x = lambdas[i];
        double y = log(v);
        sx += x; sy += y; sxx += x * x; sxy += x * y;
    }
    double denom = (double)n * sxx - sx * sx;
    if (fabs(denom) < 1e-15) return -1;
    double slope = ((double)n * sxy - sx * sy) / denom;
    double intercept = (sy - slope * sx) / (double)n;
    *out_extrapolated = sign * exp(intercept);
    return 0;
}

double moonlab_pea_amplified_rate(double base_depol_p, double lambda) {
    if (base_depol_p <= 0.0 || lambda <= 0.0) return 0.0;
    if (base_depol_p >= 1.0) return 1.0;
    /* Match Pauli fidelity (1 - p_eff) = (1 - p)^lambda -> p_eff = 1 - (1 - p)^lambda */
    return 1.0 - pow(1.0 - base_depol_p, lambda);
}

int moonlab_tem_invert_depolarizing_spd(moonlab_pauli_sum_t* sum, size_t q, double p,
                                        double* out_amplification) {
    if (!sum || q >= sum->num_qubits || p < 0.0 || p >= 0.99) return -1;
    double inv = 1.0 / (1.0 - p);
    for (size_t i = 0; i < sum->cap; ++i) {
        if (sum->states[i] != 1u) continue;
        if (moonlab_pauli_get(&sum->keys[i], q) != MOONLAB_P_I) {
            sum->coeffs[i] *= inv;
        }
    }
    if (out_amplification) *out_amplification = inv;
    return 0;
}
