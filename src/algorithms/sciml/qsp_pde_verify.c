/**
 * @file qsp_pde_verify.c
 * @brief D8 Scientific Computing, QSP/QSVT, Carleman/Schrodingerisation PDEs,
 *        True Grinko et al. Clopper-Pearson IQAE, Classical Shadows & LGST Process Recovery.
 */

#include "qsp_pde_verify.h"
#include "../frontier_internal/frontier_linalg.h"
#include "../frontier_internal/qsp_gst_pde_engine.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * 1. QSP / QSVT SU(2) Signal Processing
 * ========================================================================= */

double _Complex moonlab_qsp_eval_wx(double x, const double* phases, size_t degree) {
    if (!phases || x < -1.0 || x > 1.0) return 0.0;
    double s = sqrt(fmax(0.0, 1.0 - x * x));
    double _Complex w00 = x, w01 = I * s, w10 = I * s, w11 = x;
    double _Complex u00 = cexp(I * phases[0]), u01 = 0.0;
    double _Complex u10 = 0.0, u11 = cexp(-I * phases[0]);

    for (size_t k = 1u; k <= degree; ++k) {
        double _Complex t00 = u00 * w00 + u01 * w10;
        double _Complex t01 = u00 * w01 + u01 * w11;
        double _Complex t10 = u10 * w00 + u11 * w10;
        double _Complex t11 = u10 * w01 + u11 * w11;
        double _Complex ep = cexp(I * phases[k]);
        double _Complex em = conj(ep);
        u00 = t00 * ep; u01 = t01 * em;
        u10 = t10 * ep; u11 = t11 * em;
    }
    return u00;
}

int moonlab_qsvt_apply_hermitian(size_t dim, const double* A_sym,
                                 const double* phases, size_t degree,
                                 double* out_PA) {
    if (dim == 0u || !A_sym || !phases || !out_PA) return -1;
    double* ev = (double*)malloc(dim * sizeof(double));
    double* V  = (double*)malloc(dim * dim * sizeof(double));
    double* pev = (double*)malloc(dim * sizeof(double));
    if (!ev || !V || !pev) { free(ev); free(V); free(pev); return -1; }

    int rc = fl_dsyev(dim, A_sym, ev, V);
    if (rc == 0) {
        for (size_t k = 0; k < dim; ++k) {
            double x = ev[k];
            if (x > 1.0) x = 1.0;
            if (x < -1.0) x = -1.0;
            pev[k] = creal(moonlab_qsp_eval_wx(x, phases, degree));
        }
        for (size_t i = 0; i < dim; ++i) {
            for (size_t j = 0; j < dim; ++j) {
                double s = 0.0;
                for (size_t k = 0; k < dim; ++k) s += V[i * dim + k] * pev[k] * V[j * dim + k];
                out_PA[i * dim + j] = s;
            }
        }
    }
    free(ev); free(V); free(pev);
    return rc;
}

/* =========================================================================
 * 2. Carleman Linearization & Schrodingerisation PDE Solvers
 * ========================================================================= */

int moonlab_pde_carleman_burgers_ode(double u0, double nu, double alpha,
                                     double t_end, size_t carleman_order,
                                     moonlab_carleman_result_t* out) {
    if (!out || carleman_order == 0u || carleman_order > 32u || t_end < 0.0) return -1;
    double* y = (double*)calloc(carleman_order, sizeof(double));
    double* k1 = (double*)calloc(carleman_order, sizeof(double));
    double* k2 = (double*)calloc(carleman_order, sizeof(double));
    double* k3 = (double*)calloc(carleman_order, sizeof(double));
    double* k4 = (double*)calloc(carleman_order, sizeof(double));
    double* tmp = (double*)calloc(carleman_order, sizeof(double));
    if (!y || !k1 || !k2 || !k3 || !k4 || !tmp) {
        free(y); free(k1); free(k2); free(k3); free(k4); free(tmp);
        return -1;
    }

    double p = u0;
    for (size_t k = 0; k < carleman_order; ++k) { y[k] = p; p *= u0; }

    size_t steps = 200u;
    double dt = t_end / (double)steps;
    for (size_t st = 0; st < steps; ++st) {
        for (size_t k = 0; k < carleman_order; ++k) {
            double kf = (double)(k + 1u);
            k1[k] = -kf * nu * y[k] - ((k + 1u < carleman_order) ? (kf * alpha * y[k + 1u]) : 0.0);
            tmp[k] = y[k] + 0.5 * dt * k1[k];
        }
        for (size_t k = 0; k < carleman_order; ++k) {
            double kf = (double)(k + 1u);
            k2[k] = -kf * nu * tmp[k] - ((k + 1u < carleman_order) ? (kf * alpha * tmp[k + 1u]) : 0.0);
        }
        for (size_t k = 0; k < carleman_order; ++k) tmp[k] = y[k] + 0.5 * dt * k2[k];
        for (size_t k = 0; k < carleman_order; ++k) {
            double kf = (double)(k + 1u);
            k3[k] = -kf * nu * tmp[k] - ((k + 1u < carleman_order) ? (kf * alpha * tmp[k + 1u]) : 0.0);
        }
        for (size_t k = 0; k < carleman_order; ++k) tmp[k] = y[k] + dt * k3[k];
        for (size_t k = 0; k < carleman_order; ++k) {
            double kf = (double)(k + 1u);
            k4[k] = -kf * nu * tmp[k] - ((k + 1u < carleman_order) ? (kf * alpha * tmp[k + 1u]) : 0.0);
            y[k] += (dt / 6.0) * (k1[k] + 2.0 * k2[k] + 2.0 * k3[k] + k4[k]);
        }
    }

    double exact = (fabs(nu) > 1e-12)
        ? ((nu * u0 * exp(-nu * t_end)) / (nu + alpha * u0 * (1.0 - exp(-nu * t_end))))
        : (u0 / (1.0 + alpha * u0 * t_end));
    out->final_u = y[0];
    out->analytic_u = exact;
    out->abs_error = fabs(y[0] - exact);
    out->carleman_dim = carleman_order;

    free(y); free(k1); free(k2); free(k3); free(k4); free(tmp);
    return 0;
}

int moonlab_pde_schrodingerisation_heat_1d(size_t nx, double diff_D, double t_end,
                                           const double* u_init, double* u_out) {
    if (nx < 4u || !u_init || !u_out || diff_D < 0.0 || t_end < 0.0) return -1;
    double dx = (2.0 * M_PI) / (double)nx;
    double _Complex* u_hat = (double _Complex*)calloc(nx, sizeof(double _Complex));
    if (!u_hat) return -1;

    for (size_t k = 0; k < nx; ++k) {
        double _Complex s = 0.0;
        for (size_t j = 0; j < nx; ++j) {
            double ang = -2.0 * M_PI * (double)(k * j) / (double)nx;
            s += u_init[j] * (cos(ang) + I * sin(ang));
        }
        u_hat[k] = s / (double)nx;
    }

    /* High-accuracy warped-phase Schrodingerisation quadrature over p in [-P, P] */
    const size_t np = 512u;
    const double p_max = 80.0;
    const double dp = (2.0 * p_max) / (double)np;
    for (size_t k = 0; k < nx; ++k) {
        double sk = sin(M_PI * (double)k / (double)nx);
        double lam = diff_D * (4.0 / (dx * dx)) * sk * sk;
        double decay = 0.0;
        for (size_t ip = 0; ip < np; ++ip) {
            double p = -p_max + ((double)ip + 0.5) * dp;
            decay += (1.0 / (M_PI * (1.0 + p * p))) * cos(p * lam * t_end) * dp;
        }
        u_hat[k] *= decay;
    }

    for (size_t j = 0; j < nx; ++j) {
        double acc = 0.0;
        for (size_t k = 0; k < nx; ++k) {
            double ang = 2.0 * M_PI * (double)(k * j) / (double)nx;
            acc += creal(u_hat[k] * (cos(ang) + I * sin(ang)));
        }
        u_out[j] = acc;
    }
    free(u_hat);
    return 0;
}

/* =========================================================================
 * 3. True Iterative Quantum Amplitude Estimation (IQAE - Grinko et al. 2021)
 *    with Exact Clopper-Pearson Confidence Intervals & FindNextK
 * ========================================================================= */

/* Exact binomial upper tail P(X >= k | n, p) computed stably in log space */
static double binom_upper_tail(size_t k, size_t n, double p) {
    if (k == 0u) return 1.0;
    if (k > n) return 0.0;
    if (p <= 0.0) return 0.0;
    if (p >= 1.0) return 1.0;
    double log_n_fac = lgamma((double)(n + 1u));
    double lp = log(p), lq = log(1.0 - p);
    double sum = 0.0;
    for (size_t j = k; j <= n; ++j) {
        double log_term = log_n_fac - lgamma((double)(j + 1u)) - lgamma((double)(n - j + 1u)) +
                          (double)j * lp + (double)(n - j) * lq;
        sum += exp(log_term);
    }
    return fmin(1.0, sum);
}

/* Exact Clopper-Pearson (1 - alpha) confidence interval [p_lo, p_hi] for hits out of n shots */
static void clopper_pearson_ci(size_t hits, size_t n, double alpha,
                               double* out_lo, double* out_hi) {
    double half_a = 0.5 * fmax(1e-12, fmin(0.5, alpha));
    if (hits == 0u) {
        *out_lo = 0.0;
    } else {
        double lo = 0.0, hi = (double)hits / (double)n;
        for (int it = 0; it < 44; ++it) {
            double mid = 0.5 * (lo + hi);
            if (binom_upper_tail(hits, n, mid) < half_a) lo = mid;
            else hi = mid;
        }
        *out_lo = lo;
    }
    if (hits >= n) {
        *out_hi = 1.0;
    } else {
        double lo = (double)hits / (double)n, hi = 1.0;
        for (int it = 0; it < 44; ++it) {
            double mid = 0.5 * (lo + hi);
            /* P(X <= hits | n, mid) = 1 - P(X >= hits + 1 | n, mid) == half_a */
            if ((1.0 - binom_upper_tail(hits + 1u, n, mid)) > half_a) lo = mid;
            else hi = mid;
        }
        *out_hi = hi;
    }
}

/* Grinko et al. (npj QI 2021) FindNextK: find largest k_next >= k_cur (and K_next >= 2*K_cur if possible)
 * such that [K_next * th_lo, K_next * th_hi] lies strictly inside a single monotonic quadrant
 * [q * pi/2, (q + 1) * pi/2] (for sin^2(K*theta) monotonicity, K = 2*k + 1)! */
static size_t iqae_find_next_k(size_t k_cur, double th_lo, double th_hi, size_t max_k) {
    double width = th_hi - th_lo;
    if (width <= 1e-12) return k_cur;
    size_t K_cur = 2u * k_cur + 1u;
    /* Maximum odd K such that K * width < pi/2 (with safety margin 0.90) */
    double k_max_dbl = floor(0.5 * ((0.45 * M_PI) / width - 1.0));
    if (k_max_dbl < (double)k_cur) return k_cur;
    size_t k_try = (size_t)k_max_dbl;
    if (k_try > max_k) k_try = max_k;

    while (k_try > k_cur) {
        size_t K = 2u * k_try + 1u;
        if (K < 2u * K_cur) break;
        double a = (double)K * th_lo;
        double b = (double)K * th_hi;
        double qa = floor(a / (0.5 * M_PI));
        double qb = floor(b / (0.5 * M_PI));
        /* Require [a, b] strictly inside a single quadrant away from turning points */
        if (qa == qb) {
            double q_lo = qa * 0.5 * M_PI;
            double q_hi = (qa + 1.0) * 0.5 * M_PI;
            if (a > q_lo + 1e-4 && b < q_hi - 1e-4) {
                return k_try;
            }
        }
        k_try--;
    }
    return k_cur;
}

int moonlab_iqae_estimate(double true_prob_a, double eps_target, double alpha_conf,
                          uint64_t seed, moonlab_iqae_result_t* out) {
    if (!out || true_prob_a < 0.0 || true_prob_a > 1.0 || eps_target <= 0.0) return -1;
    uint64_t rng = seed ? seed : 0x10AE2026ULL;
    double alpha = (alpha_conf > 1e-9 && alpha_conf < 0.5) ? alpha_conf : 0.05;
    double theta_true = asin(sqrt(true_prob_a));

    double th_lo = 0.0, th_hi = 0.5 * M_PI;
    size_t k = 0u, max_k_used = 0u, total_calls = 0u;
    const size_t n_shots_batch = 32u;
    const size_t max_rounds = 48u;
    double alpha_round = alpha / (double)max_rounds;

    /* Track cumulative shots at current k when FindNextK stays at same k */
    size_t cur_k_shots = 0u;
    size_t cur_k_hits = 0u;

    for (size_t round = 0u; round < max_rounds; ++round) {
        size_t K_int = 2u * k + 1u;
        double K = (double)K_int;
        double pk = sin(K * theta_true);
        pk *= pk;

        size_t hits = 0u;
        for (size_t s = 0; s < n_shots_batch; ++s) {
            if (fl_uniform01(&rng) < pk) hits++;
        }
        total_calls += n_shots_batch * K_int;
        cur_k_shots += n_shots_batch;
        cur_k_hits += hits;
        if (k > max_k_used) max_k_used = k;

        /* Exact Clopper-Pearson confidence interval on sin^2(K * theta) */
        double p_lo = 0.0, p_hi = 1.0;
        clopper_pearson_ci(cur_k_hits, cur_k_shots, alpha_round, &p_lo, &p_hi);

        /* Map [p_lo, p_hi] back to theta inside the current quadrant of K * [th_lo, th_hi] */
        double mid = 0.5 * (th_lo + th_hi);
        double quadrant = floor((K * mid) / (0.5 * M_PI));
        int odd_q = ((int)quadrant) & 1;
        double a_lo = asin(sqrt(fmax(0.0, fmin(1.0, p_lo))));
        double a_hi = asin(sqrt(fmax(0.0, fmin(1.0, p_hi))));
        double n_lo = odd_q ? ((quadrant + 1.0) * 0.5 * M_PI - a_hi) / K
                            : (quadrant * 0.5 * M_PI + a_lo) / K;
        double n_hi = odd_q ? ((quadrant + 1.0) * 0.5 * M_PI - a_lo) / K
                            : (quadrant * 0.5 * M_PI + a_hi) / K;

        if (n_lo > th_lo && n_lo < th_hi) th_lo = n_lo;
        if (n_hi < th_hi && n_hi > th_lo) th_hi = n_hi;

        double a_est_lo = sin(th_lo) * sin(th_lo);
        double a_est_hi = sin(th_hi) * sin(th_hi);
        if (0.5 * (a_est_hi - a_est_lo) <= eps_target) break;

        size_t k_next = iqae_find_next_k(k, th_lo, th_hi, 8192u);
        if (k_next != k) {
            k = k_next;
            cur_k_shots = 0u;
            cur_k_hits = 0u;
        }
    }

    double alo = sin(th_lo) * sin(th_lo);
    double ahi = sin(th_hi) * sin(th_hi);
    out->ci_low = alo;
    out->ci_high = ahi;
    out->estimated_amp_sq = 0.5 * (alo + ahi);
    out->total_oracle_calls = total_calls;
    out->max_grover_power_k = max_k_used;
    return 0;
}

/* =========================================================================
 * 4. Classical Shadows (Randomized Pauli + Median-of-Means)
 * ========================================================================= */

static void apply_1q_dense(size_t n, double _Complex* v, size_t q,
                           double _Complex u00, double _Complex u01,
                           double _Complex u10, double _Complex u11) {
    size_t dim = (size_t)1u << n;
    size_t step = (size_t)1u << q;
    for (size_t base = 0; base < dim; base += 2u * step) {
        for (size_t i = 0; i < step; ++i) {
            double _Complex a = v[base + i], b = v[base + i + step];
            v[base + i] = u00 * a + u01 * b;
            v[base + i + step] = u10 * a + u11 * b;
        }
    }
}

int moonlab_shadows_collect_pauli(size_t num_qubits, const double _Complex* psi,
                                  size_t num_snapshots, uint64_t seed,
                                  moonlab_pauli_shadow_sample_t* out_samples) {
    if (num_qubits == 0u || num_qubits > 10u || !psi || !out_samples || num_snapshots == 0u) return -1;
    size_t dim = (size_t)1u << num_qubits;
    double _Complex* rot = (double _Complex*)malloc(dim * sizeof(double _Complex));
    if (!rot) return -1;
    uint64_t rng = seed ? seed : 0x5AD002026ULL;
    const double inv_s2 = 1.0 / sqrt(2.0);

    for (size_t s = 0; s < num_snapshots; ++s) {
        memcpy(rot, psi, dim * sizeof(double _Complex));
        memset(&out_samples[s], 0, sizeof(out_samples[s]));
        for (size_t q = 0; q < num_qubits; ++q) {
            uint8_t b = (uint8_t)(fl_splitmix64(&rng) % 3ULL);
            out_samples[s].basis[q] = b;
            if (b == 0u) {
                apply_1q_dense(num_qubits, rot, q, inv_s2, inv_s2, inv_s2, -inv_s2);
            } else if (b == 1u) {
                apply_1q_dense(num_qubits, rot, q, inv_s2, -I * inv_s2, inv_s2, I * inv_s2);
            }
        }
        double u = fl_uniform01(&rng);
        double acc = 0.0;
        size_t shot = dim - 1u;
        for (size_t idx = 0; idx < dim; ++idx) {
            acc += creal(rot[idx]) * creal(rot[idx]) + cimag(rot[idx]) * cimag(rot[idx]);
            if (u <= acc) { shot = idx; break; }
        }
        for (size_t q = 0; q < num_qubits; ++q) {
            out_samples[s].outcome[q] = (uint8_t)((shot >> q) & 1u);
        }
    }
    free(rot);
    return 0;
}

static int cmp_dbl_d8(const void* a, const void* b) {
    double da = *(const double*)a, db = *(const double*)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

double moonlab_shadows_predict_pauli(size_t num_qubits,
                                     const moonlab_pauli_shadow_sample_t* samples,
                                     size_t num_snapshots, size_t num_groups,
                                     const uint8_t* pauli_ops) {
    if (!samples || !pauli_ops || num_snapshots == 0u) return 0.0;
    if (num_groups == 0u || num_groups > num_snapshots) num_groups = 1u;
    size_t gsize = num_snapshots / num_groups;
    double* means = (double*)calloc(num_groups, sizeof(double));
    if (!means) return 0.0;
    for (size_t g = 0; g < num_groups; ++g) {
        double sum = 0.0;
        for (size_t i = 0; i < gsize; ++i) {
            const moonlab_pauli_shadow_sample_t* sm = &samples[g * gsize + i];
            double est = 1.0;
            for (size_t q = 0; q < num_qubits; ++q) {
                uint8_t op = pauli_ops[q];
                if (op == 0u) continue;
                uint8_t want_basis = (op == 1u) ? 0u : ((op == 3u) ? 1u : 2u);
                if (sm->basis[q] != want_basis) { est = 0.0; break; }
                est *= 3.0 * (sm->outcome[q] ? -1.0 : 1.0);
            }
            sum += est;
        }
        means[g] = sum / (double)gsize;
    }
    qsort(means, num_groups, sizeof(double), cmp_dbl_d8);
    double med = (num_groups & 1u) ? means[num_groups / 2u]
                                   : 0.5 * (means[num_groups / 2u - 1u] + means[num_groups / 2u]);
    free(means);
    return med;
}

/* =========================================================================
 * 5. Gate Set Tomography (GST) 1Q Process Recovery via IC Fiducial LGST
 * ========================================================================= */

/* Black-box circuit probability oracle: evaluates ONLY Tr(E_i * E_G(rho_j)) for 16 IC circuits */
static void simulate_ic_circuit_probs(const double _Complex U_chan[4], double depol,
                                      double out_g_id[16], double out_g_gate[16]) {
    /* 4 IC prep states: |0>, |-i>, |+>, |1> */
    const double inv_s2 = 1.0 / sqrt(2.0);
    const double _Complex prep[4][2] = {
        {1.0, 0.0},
        {inv_s2, -I * inv_s2},
        {inv_s2, inv_s2},
        {0.0, 1.0}
    };
    /* 4 IC measurement projectors onto |0>, |+i>, |+>, |1> */
    const double _Complex meas[4][2] = {
        {1.0, 0.0},
        {inv_s2, I * inv_s2},
        {inv_s2, inv_s2},
        {0.0, 1.0}
    };

    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            /* Identity circuit M_i * F_j */
            double _Complex ov_id = conj(meas[i][0]) * prep[j][0] + conj(meas[i][1]) * prep[j][1];
            out_g_id[i * 4 + j] = creal(ov_id) * creal(ov_id) + cimag(ov_id) * cimag(ov_id);

            /* Gate circuit M_i * E_G(F_j): pure U_chan mixed with depolarizing I/2 */
            double _Complex psi_g[2] = {
                U_chan[0] * prep[j][0] + U_chan[1] * prep[j][1],
                U_chan[2] * prep[j][0] + U_chan[3] * prep[j][1]
            };
            double _Complex ov_g = conj(meas[i][0]) * psi_g[0] + conj(meas[i][1]) * psi_g[1];
            double p_pure = creal(ov_g) * creal(ov_g) + cimag(ov_g) * cimag(ov_g);
            out_g_gate[i * 4 + j] = (1.0 - depol) * p_pure + 0.5 * depol;
        }
    }
}

int moonlab_gst_reconstruct_1q(const double _Complex U_actual[4],
                               const double _Complex U_ideal[4],
                               double depol_noise,
                               moonlab_gst_result_t* out) {
    if (!U_actual || !U_ideal || !out) return -1;
    /* 1) Query black-box circuit oracle for 16 identity + 16 gate IC outcome probabilities */
    double g_id[16], g_gate[16];
    simulate_ic_circuit_probs(U_actual, depol_noise, g_id, g_gate);

    /* 2) Reconstruct PTM strictly via LGST Gram-matrix inversion from probabilities ONLY! */
    if (moonlab_gst_lgst_from_probs(g_id, g_gate, out->ptm) != 0) return -1;

    /* 3) Compute ideal target PTM from U_ideal (for process fidelity & diamond estimate) */
    double g_ideal_id[16], g_ideal_gate[16], r_ideal[16];
    simulate_ic_circuit_probs(U_ideal, 0.0, g_ideal_id, g_ideal_gate);
    if (moonlab_gst_lgst_from_probs(g_ideal_id, g_ideal_gate, r_ideal) != 0) return -1;

    double tr = 0.0, frob2 = 0.0;
    for (int i = 0; i < 16; ++i) {
        tr += r_ideal[i] * out->ptm[i];
        double d = out->ptm[i] - r_ideal[i];
        frob2 += d * d;
    }
    out->process_fidelity = 0.25 * tr;
    out->diamond_est = 0.5 * sqrt(frob2);
    return 0;
}
