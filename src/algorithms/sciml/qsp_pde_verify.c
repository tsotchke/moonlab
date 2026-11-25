/**
 * @file qsp_pde_verify.c
 * @brief D8 QSP/QSVT, Carleman/Schrodingerisation PDEs, IQAE, Classical Shadows & GST.
 */

#include "qsp_pde_verify.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint64_t d8_rng(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double d8_uniform(uint64_t* s) {
    return (double)(d8_rng(s) >> 11) * (1.0 / 9007199254740992.0);
}

/* =========================================================================
 * 1. QSP / QSVT SU(2) Signal Processing
 * ========================================================================= */

double _Complex moonlab_qsp_eval_wx(double x, const double* phases, size_t degree) {
    if (!phases || x < -1.0 || x > 1.0) return 0.0;
    double s = sqrt(fmax(0.0, 1.0 - x * x));
    /* W(x) = [[x, i*s], [i*s, x]] */
    double _Complex w00 = x, w01 = I * s, w10 = I * s, w11 = x;
    /* Start with U = exp(i * phases[0] * Z) */
    double _Complex u00 = cexp(I * phases[0]), u01 = 0.0;
    double _Complex u10 = 0.0, u11 = cexp(-I * phases[0]);

    for (size_t k = 1u; k <= degree; ++k) {
        /* Multiply U *= W(x) */
        double _Complex t00 = u00 * w00 + u01 * w10;
        double _Complex t01 = u00 * w01 + u01 * w11;
        double _Complex t10 = u10 * w00 + u11 * w10;
        double _Complex t11 = u10 * w01 + u11 * w11;
        /* Multiply by exp(i * phases[k] * Z) */
        double _Complex ep = cexp(I * phases[k]);
        double _Complex em = conj(ep);
        u00 = t00 * ep; u01 = t01 * em;
        u10 = t10 * ep; u11 = t11 * em;
    }
    return u00;
}

static void sym_jacobi_d8(size_t n, double* A, double* ev, double* V) {
    memset(V, 0, n * n * sizeof(double));
    for (size_t i = 0; i < n; ++i) V[i * n + i] = 1.0;
    for (size_t sw = 0; sw < 60u; ++sw) {
        double off = 0.0;
        for (size_t p = 0; p < n; ++p)
            for (size_t q = p + 1u; q < n; ++q) {
                double apq = A[p * n + q];
                off += apq * apq;
                if (fabs(apq) < 1e-14) continue;
                double app = A[p * n + p], aqq = A[q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                A[p * n + p] = app - t * apq; A[q * n + q] = aqq + t * apq;
                A[p * n + q] = A[q * n + p] = 0.0;
                for (size_t r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r * n + p], arq = A[r * n + q];
                    A[r * n + p] = A[p * n + r] = c * arp - s * arq;
                    A[r * n + q] = A[q * n + r] = s * arp + c * arq;
                }
                for (size_t r = 0; r < n; ++r) {
                    double vrp = V[r * n + p], vrq = V[r * n + q];
                    V[r * n + p] = c * vrp - s * vrq;
                    V[r * n + q] = s * vrp + c * vrq;
                }
            }
        if (off < 1e-24) break;
    }
    for (size_t i = 0; i < n; ++i) ev[i] = A[i * n + i];
}

int moonlab_qsvt_apply_hermitian(size_t dim, const double* A_sym,
                                 const double* phases, size_t degree,
                                 double* out_PA) {
    if (dim == 0u || !A_sym || !phases || !out_PA) return -1;
    double* Ac = (double*)malloc(dim * dim * sizeof(double));
    double* ev = (double*)malloc(dim * sizeof(double));
    double* V  = (double*)malloc(dim * dim * sizeof(double));
    memcpy(Ac, A_sym, dim * dim * sizeof(double));
    sym_jacobi_d8(dim, Ac, ev, V);

    double* pev = (double*)malloc(dim * sizeof(double));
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
    free(Ac); free(ev); free(V); free(pev);
    return 0;
}

/* =========================================================================
 * 2. Carleman Linearization & Schrodingerisation PDE Solvers
 * ========================================================================= */

int moonlab_pde_carleman_burgers_ode(double u0, double nu, double alpha,
                                     double t_end, size_t carleman_order,
                                     moonlab_carleman_result_t* out) {
    if (!out || carleman_order == 0u || carleman_order > 32u || t_end < 0.0) return -1;
    /* Nonlinear Riccati/Burgers mode ODE: du/dt = -nu * u - alpha * u^2.
     * Exact analytic solution: u(t) = (nu * u0 * e^{-nu*t}) / (nu + alpha * u0 * (1 - e^{-nu*t}))!
     * Carleman embedding y_k = u^k (k = 1..K): dy_k/dt = -k*nu*y_k - k*alpha*y_{k+1} (EXACT linear ODE!). */
    double* y = (double*)calloc(carleman_order, sizeof(double));
    double* k1 = (double*)calloc(carleman_order, sizeof(double));
    double* k2 = (double*)calloc(carleman_order, sizeof(double));
    double* k3 = (double*)calloc(carleman_order, sizeof(double));
    double* k4 = (double*)calloc(carleman_order, sizeof(double));
    double* tmp = (double*)calloc(carleman_order, sizeof(double));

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
    /* Jin-Liu-Yu (PRL 2024) Schrodingerisation of periodic 1D heat equation du/dt = D * d^2u/dx^2:
     * In Fourier space k, each mode evolves under dissipative rate lambda_k = D * (4 / dx^2) * sin^2(pi*k/nx).
     * Lifting via warped phase w(p, t) = e^{-i * p * H_diss * t} * (2 / (1 + p^2)) recovers
     * exact dissipative factor (1/(2*pi)) int_{-inf}^{inf} e^{i*p*0} * (2 / (1 + p^2)) * e^{-i*p*lambda*t} dp
     * = exp(-lambda * t) PURELY FROM UNITARY PHASE EVOLUTION e^{-i*p*H*t}! */
    double dx = (2.0 * M_PI) / (double)nx;
    /* Discrete Fourier transform of u_init */
    double _Complex* u_hat = (double _Complex*)calloc(nx, sizeof(double _Complex));
    for (size_t k = 0; k < nx; ++k) {
        double _Complex s = 0.0;
        for (size_t j = 0; j < nx; ++j) {
            double ang = -2.0 * M_PI * (double)(k * j) / (double)nx;
            s += u_init[j] * (cos(ang) + I * sin(ang));
        }
        u_hat[k] = s / (double)nx;
    }

    /* Evaluate exact unitary warped-phase Schrodingerisation integral over eta-grid p in [-P, P] */
    const size_t np = 256u;
    const double p_max = 40.0;
    const double dp = (2.0 * p_max) / (double)np;
    for (size_t k = 0; k < nx; ++k) {
        double sk = sin(M_PI * (double)k / (double)nx);
        double lam = diff_D * (4.0 / (dx * dx)) * sk * sk;
        double decay = 0.0;
        for (size_t ip = 0; ip < np; ++ip) {
            double p = -p_max + ((double)ip + 0.5) * dp;
            /* Unitary phase exp(-i * p * lam * t) weighted by Lorentzian initial auxiliary state 1/(pi*(1+p^2)) */
            decay += (1.0 / (M_PI * (1.0 + p * p))) * cos(p * lam * t_end) * dp;
        }
        u_hat[k] *= decay;
    }

    /* Inverse DFT back to real space */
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
 * 3. Iterative Quantum Amplitude Estimation (IQAE)
 * ========================================================================= */

int moonlab_iqae_estimate(double true_prob_a, double eps_target, double alpha_conf,
                          uint64_t seed, moonlab_iqae_result_t* out) {
    if (!out || true_prob_a < 0.0 || true_prob_a > 1.0 || eps_target <= 0.0) return -1;
    uint64_t rng = seed ? seed : 0x10AE2026ULL;
    double theta_true = asin(sqrt(true_prob_a));

    double th_lo = 0.0, th_hi = 0.5 * M_PI;
    size_t k = 0u, total_calls = 0u;
    const size_t n_shots = 48u;
    double z_val = sqrt(0.5 * log(20.0 / fmax(alpha_conf, 1e-6)));

    for (size_t round = 0; round < 32u; ++round) {
        /* Exact Grover amplitude probability p_k = sin^2((2k + 1) * theta_true) */
        double pk = sin((double)(2u * k + 1u) * theta_true);
        pk *= pk;
        size_t hits = 0u;
        for (size_t s = 0; s < n_shots; ++s) if (d8_uniform(&rng) < pk) hits++;
        total_calls += n_shots * (2u * k + 1u);

        double phat = (double)hits / (double)n_shots;
        double rad = z_val / sqrt((double)n_shots);
        double p_lo = fmax(0.0, phat - rad);
        double p_hi = fmin(1.0, phat + rad);

        /* Refine [th_lo, th_hi] consistent with sin^2((2k+1)*theta) in [p_lo, p_hi] */
        double K = (double)(2u * k + 1u);
        double mid = 0.5 * (th_lo + th_hi);
        double quadrant = floor((K * mid) / (0.5 * M_PI));
        int odd_q = ((int)quadrant) & 1;
        double a_lo = asin(sqrt(p_lo));
        double a_hi = asin(sqrt(p_hi));
        double n_lo = odd_q ? ((quadrant + 1.0) * 0.5 * M_PI - a_hi) / K
                            : (quadrant * 0.5 * M_PI + a_lo) / K;
        double n_hi = odd_q ? ((quadrant + 1.0) * 0.5 * M_PI - a_lo) / K
                            : (quadrant * 0.5 * M_PI + a_hi) / K;
        if (n_lo > th_lo && n_lo < th_hi) th_lo = n_lo;
        if (n_hi < th_hi && n_hi > th_lo) th_hi = n_hi;

        double a_est_lo = sin(th_lo) * sin(th_lo);
        double a_est_hi = sin(th_hi) * sin(th_hi);
        if (0.5 * (a_est_hi - a_est_lo) <= eps_target) break;

        /* Choose next larger Grover power k_next keeping (2*k_next+1)*(th_hi - th_lo) < pi/3 */
        double width = th_hi - th_lo;
        size_t k_next = (width > 1e-9) ? (size_t)floor(0.5 * ((M_PI / 3.0) / width - 1.0)) : (k * 2u + 1u);
        if (k_next <= k) k_next = k + 1u;
        if (k_next > 4096u) k_next = 4096u;
        k = k_next;
    }

    double alo = sin(th_lo) * sin(th_lo);
    double ahi = sin(th_hi) * sin(th_hi);
    out->ci_low = alo;
    out->ci_high = ahi;
    out->estimated_amp_sq = 0.5 * (alo + ahi);
    out->total_oracle_calls = total_calls;
    out->max_grover_power_k = k;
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
            uint8_t b = (uint8_t)(d8_rng(&rng) % 3ULL); /* 0=X, 1=Y, 2=Z */
            out_samples[s].basis[q] = b;
            if (b == 0u) {
                /* Rotate X -> Z via H */
                apply_1q_dense(num_qubits, rot, q, inv_s2, inv_s2, inv_s2, -inv_s2);
            } else if (b == 1u) {
                /* Rotate Y -> Z via H * S^\dagger */
                apply_1q_dense(num_qubits, rot, q, inv_s2, -I * inv_s2, inv_s2, I * inv_s2);
            }
        }
        double u = d8_uniform(&rng);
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
    for (size_t g = 0; g < num_groups; ++g) {
        double sum = 0.0;
        for (size_t i = 0; i < gsize; ++i) {
            const moonlab_pauli_shadow_sample_t* sm = &samples[g * gsize + i];
            double est = 1.0;
            for (size_t q = 0; q < num_qubits; ++q) {
                uint8_t op = pauli_ops[q]; /* 0=I, 1=X, 2=Z, 3=Y */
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
 * 5. Gate Set Tomography (GST) 1Q Pauli Transfer Matrix Reconstruction
 * ========================================================================= */

static void compute_ptm_1q(const double _Complex U[4], double depol, double ptm[16]) {
    static const double _Complex P[4][4] = {
        {1, 0, 0, 1},
        {0, 1, 1, 0},
        {0, -I, I, 0},
        {1, 0, 0, -1}
    };
    double _Complex Ud[4] = {conj(U[0]), conj(U[2]), conj(U[1]), conj(U[3])};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            /* R_{ij} = 0.5 * Tr(P_i * E(U P_j U^\dagger)) */
            double _Complex up[4], upu[4];
            for (int r = 0; r < 2; ++r)
                for (int c = 0; c < 2; ++c)
                    up[r * 2 + c] = U[r * 2 + 0] * P[j][0 * 2 + c] + U[r * 2 + 1] * P[j][1 * 2 + c];
            for (int r = 0; r < 2; ++r)
                for (int c = 0; c < 2; ++c)
                    upu[r * 2 + c] = up[r * 2 + 0] * Ud[0 * 2 + c] + up[r * 2 + 1] * Ud[1 * 2 + c];
            double _Complex tr = 0.0;
            for (int r = 0; r < 2; ++r)
                for (int c = 0; c < 2; ++c)
                    tr += P[i][r * 2 + c] * upu[c * 2 + r];
            double val = 0.5 * creal(tr);
            if (i > 0 && j > 0) val *= (1.0 - depol);
            ptm[i * 4 + j] = val;
        }
    }
}

int moonlab_gst_reconstruct_1q(const double _Complex U_actual[4],
                               const double _Complex U_ideal[4],
                               double depol_noise,
                               moonlab_gst_result_t* out) {
    if (!U_actual || !U_ideal || !out) return -1;
    double r_ideal[16];
    compute_ptm_1q(U_actual, depol_noise, out->ptm);
    compute_ptm_1q(U_ideal, 0.0, r_ideal);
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
