/**
 * @file open_systems.c
 * @brief K3 Unified Open-System Dynamics, Pulse Optimal Control & Quantum Metrology.
 */

#include "open_systems.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Linear Algebra Primitives (MatMul, Hermitian Jacobi, Exact Expm + Frechet)
 * ========================================================================= */

static void mat_mul(size_t d, const double _Complex* A, const double _Complex* B, double _Complex* C) {
    for (size_t i = 0; i < d; ++i) {
        for (size_t j = 0; j < d; ++j) {
            double _Complex s = 0.0;
            for (size_t k = 0; k < d; ++k) s += A[i * d + k] * B[k * d + j];
            C[i * d + j] = s;
        }
    }
}

static void mat_dag(size_t d, const double _Complex* A, double _Complex* Ad) {
    for (size_t i = 0; i < d; ++i)
        for (size_t j = 0; j < d; ++j) Ad[i * d + j] = conj(A[j * d + i]);
}

static void herm_jacobi_os(size_t n, double _Complex* A, double* evals, double _Complex* evecs) {
    memset(evecs, 0, n * n * sizeof(double _Complex));
    for (size_t i = 0; i < n; ++i) evecs[i * n + i] = 1.0;
    for (size_t sw = 0; sw < 80u; ++sw) {
        double off = 0.0;
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = p + 1u; q < n; ++q) {
                double _Complex apq = A[p * n + q];
                double mag = cabs(apq);
                off += mag * mag;
                if (mag < 1e-14) continue;
                double app = creal(A[p * n + p]), aqq = creal(A[q * n + q]);
                double _Complex ph = apq / mag;
                double tau = (aqq - app) / (2.0 * mag);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                double _Complex sp = s * ph, spc = s * conj(ph);
                A[p * n + p] = app - t * mag;
                A[q * n + q] = aqq + t * mag;
                A[p * n + q] = A[q * n + p] = 0.0;
                for (size_t r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double _Complex arp = A[r * n + p], arq = A[r * n + q];
                    A[r * n + p] = c * arp - spc * arq;
                    A[p * n + r] = conj(A[r * n + p]);
                    A[r * n + q] = sp * arp + c * arq;
                    A[q * n + r] = conj(A[r * n + q]);
                }
                for (size_t r = 0; r < n; ++r) {
                    double _Complex vrp = evecs[r * n + p], vrq = evecs[r * n + q];
                    evecs[r * n + p] = c * vrp - spc * vrq;
                    evecs[r * n + q] = sp * vrp + c * vrq;
                }
            }
        }
        if (off < 1e-26) break;
    }
    for (size_t i = 0; i < n; ++i) evals[i] = creal(A[i * n + i]);
}

/* Exact exp(-i * dt * H) for Hermitian H via eigendecomposition (optionally returns V, evals). */
static void herm_expm_unitary(size_t d, const double _Complex* H, double dt,
                              double _Complex* U_out, double* evals_out, double _Complex* V_out) {
    double _Complex* Hc = (double _Complex*)malloc(d * d * sizeof(double _Complex));
    double* ev = evals_out ? evals_out : (double*)malloc(d * sizeof(double));
    double _Complex* V = V_out ? V_out : (double _Complex*)malloc(d * d * sizeof(double _Complex));
    memcpy(Hc, H, d * d * sizeof(double _Complex));
    herm_jacobi_os(d, Hc, ev, V);
    for (size_t i = 0; i < d; ++i) {
        for (size_t j = 0; j < d; ++j) {
            double _Complex s = 0.0;
            for (size_t k = 0; k < d; ++k) {
                s += V[i * d + k] * cexp(-I * dt * ev[k]) * conj(V[j * d + k]);
            }
            U_out[i * d + j] = s;
        }
    }
    free(Hc);
    if (!evals_out) free(ev);
    if (!V_out) free(V);
}

static uint64_t os_rng(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double os_uniform(uint64_t* s) {
    return (double)(os_rng(s) >> 11) * (1.0 / 9007199254740992.0);
}

/* =========================================================================
 * 1. GKSL Lindblad Master Equation & MCWF Quantum Jump Unraveling
 * ========================================================================= */

static void lindblad_rhs(size_t d, const double _Complex* H,
                         const double _Complex* const* Lops, size_t nL,
                         const double _Complex* rho, double _Complex* drho,
                         double _Complex* tmp1, double _Complex* tmp2, double _Complex* Ldag) {
    /* -i (H rho - rho H) */
    mat_mul(d, H, rho, tmp1);
    mat_mul(d, rho, H, tmp2);
    for (size_t i = 0; i < d * d; ++i) drho[i] = -I * (tmp1[i] - tmp2[i]);

    for (size_t k = 0; k < nL; ++k) {
        const double _Complex* L = Lops[k];
        mat_dag(d, L, Ldag);
        /* L rho L^\dagger */
        mat_mul(d, L, rho, tmp1);
        mat_mul(d, tmp1, Ldag, tmp2);
        for (size_t i = 0; i < d * d; ++i) drho[i] += tmp2[i];
        /* -0.5 * (L^\dagger L rho + rho L^\dagger L) */
        mat_mul(d, Ldag, L, tmp1);
        mat_mul(d, tmp1, rho, tmp2);
        for (size_t i = 0; i < d * d; ++i) drho[i] -= 0.5 * tmp2[i];
        mat_mul(d, rho, tmp1, tmp2);
        for (size_t i = 0; i < d * d; ++i) drho[i] -= 0.5 * tmp2[i];
    }
}

int moonlab_lindblad_evolve(size_t dim,
                            const double _Complex* H,
                            const double _Complex* const* collapse_ops,
                            size_t num_collapse,
                            const double _Complex* rho_init,
                            double dt, size_t num_steps,
                            double _Complex* rho_out) {
    if (dim == 0u || !H || !rho_init || !rho_out || dt <= 0.0) return -1;
    size_t d2 = dim * dim;
    double _Complex* rho = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* k1  = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* k2  = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* k3  = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* k4  = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* cur = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* t1  = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* t2  = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* ld  = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    if (!rho || !k1 || !k2 || !k3 || !k4 || !cur || !t1 || !t2 || !ld) {
        free(rho); free(k1); free(k2); free(k3); free(k4); free(cur); free(t1); free(t2); free(ld);
        return -1;
    }
    memcpy(rho, rho_init, d2 * sizeof(double _Complex));

    for (size_t st = 0; st < num_steps; ++st) {
        lindblad_rhs(dim, H, collapse_ops, num_collapse, rho, k1, t1, t2, ld);
        for (size_t i = 0; i < d2; ++i) cur[i] = rho[i] + 0.5 * dt * k1[i];
        lindblad_rhs(dim, H, collapse_ops, num_collapse, cur, k2, t1, t2, ld);
        for (size_t i = 0; i < d2; ++i) cur[i] = rho[i] + 0.5 * dt * k2[i];
        lindblad_rhs(dim, H, collapse_ops, num_collapse, cur, k3, t1, t2, ld);
        for (size_t i = 0; i < d2; ++i) cur[i] = rho[i] + dt * k3[i];
        lindblad_rhs(dim, H, collapse_ops, num_collapse, cur, k4, t1, t2, ld);
        for (size_t i = 0; i < d2; ++i) {
            rho[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        /* Re-symmetrize Hermiticity and preserve exact unit trace */
        double tr = 0.0;
        for (size_t i = 0; i < dim; ++i) {
            tr += creal(rho[i * dim + i]);
            for (size_t j = i + 1u; j < dim; ++j) {
                double _Complex avg = 0.5 * (rho[i * dim + j] + conj(rho[j * dim + i]));
                rho[i * dim + j] = avg;
                rho[j * dim + i] = conj(avg);
            }
        }
        if (fabs(tr) > 1e-15) {
            for (size_t i = 0; i < d2; ++i) rho[i] /= tr;
        }
    }

    memcpy(rho_out, rho, d2 * sizeof(double _Complex));
    free(rho); free(k1); free(k2); free(k3); free(k4); free(cur); free(t1); free(t2); free(ld);
    return 0;
}

int moonlab_mcwf_evolve(size_t dim,
                        const double _Complex* H,
                        const double _Complex* const* collapse_ops,
                        size_t num_collapse,
                        const double _Complex* psi_init,
                        double dt, size_t num_steps,
                        size_t num_trajectories, uint64_t seed,
                        double _Complex* rho_avg_out) {
    if (dim == 0u || !H || !psi_init || !rho_avg_out || num_trajectories == 0u || dt <= 0.0) return -1;
    size_t d2 = dim * dim;
    double _Complex* Heff = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* Ldag = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* LdL  = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    memcpy(Heff, H, d2 * sizeof(double _Complex));
    for (size_t k = 0; k < num_collapse; ++k) {
        mat_dag(dim, collapse_ops[k], Ldag);
        mat_mul(dim, Ldag, collapse_ops[k], LdL);
        for (size_t i = 0; i < d2; ++i) Heff[i] -= 0.5 * I * LdL[i];
    }
    free(Ldag);
    free(LdL);

    memset(rho_avg_out, 0, d2 * sizeof(double _Complex));
    double _Complex* psi = (double _Complex*)malloc(dim * sizeof(double _Complex));
    double _Complex* tmp = (double _Complex*)malloc(dim * sizeof(double _Complex));
    double _Complex* k1  = (double _Complex*)malloc(dim * sizeof(double _Complex));
    double _Complex* k2  = (double _Complex*)malloc(dim * sizeof(double _Complex));
    double* jump_p = (double*)calloc(num_collapse + 1u, sizeof(double));

    uint64_t rng = seed ? seed : 0xA5A5F0F012345678ULL;
    for (size_t tr = 0; tr < num_trajectories; ++tr) {
        memcpy(psi, psi_init, dim * sizeof(double _Complex));
        for (size_t st = 0; st < num_steps; ++st) {
            /* Compute jump probabilities dp_k = dt * <psi| L_k^\dagger L_k |psi> */
            double dp_tot = 0.0;
            for (size_t k = 0; k < num_collapse; ++k) {
                double p_k = 0.0;
                for (size_t i = 0; i < dim; ++i) {
                    double _Complex s = 0.0;
                    for (size_t j = 0; j < dim; ++j) s += collapse_ops[k][i * dim + j] * psi[j];
                    p_k += creal(s) * creal(s) + cimag(s) * cimag(s);
                }
                jump_p[k] = dt * p_k;
                dp_tot += jump_p[k];
            }
            double u = os_uniform(&rng);
            if (u < dp_tot && num_collapse > 0u) {
                /* Quantum jump! Select channel k with probability dp_k / dp_tot */
                double acc = 0.0;
                size_t chosen = num_collapse - 1u;
                for (size_t k = 0; k < num_collapse; ++k) {
                    acc += jump_p[k];
                    if (u <= acc) { chosen = k; break; }
                }
                double nsq = 0.0;
                for (size_t i = 0; i < dim; ++i) {
                    double _Complex s = 0.0;
                    for (size_t j = 0; j < dim; ++j) s += collapse_ops[chosen][i * dim + j] * psi[j];
                    tmp[i] = s;
                    nsq += creal(s) * creal(s) + cimag(s) * cimag(s);
                }
                double inv = (nsq > 1e-18) ? (1.0 / sqrt(nsq)) : 1.0;
                for (size_t i = 0; i < dim; ++i) psi[i] = tmp[i] * inv;
            } else {
                /* No-jump non-Hermitian RK2 evolution: d|psi>/dt = -i H_eff |psi> */
                for (size_t i = 0; i < dim; ++i) {
                    double _Complex s = 0.0;
                    for (size_t j = 0; j < dim; ++j) s += Heff[i * dim + j] * psi[j];
                    k1[i] = -I * s;
                    tmp[i] = psi[i] + 0.5 * dt * k1[i];
                }
                double nsq = 0.0;
                for (size_t i = 0; i < dim; ++i) {
                    double _Complex s = 0.0;
                    for (size_t j = 0; j < dim; ++j) s += Heff[i * dim + j] * tmp[j];
                    k2[i] = -I * s;
                    psi[i] += dt * k2[i];
                    nsq += creal(psi[i]) * creal(psi[i]) + cimag(psi[i]) * cimag(psi[i]);
                }
                double inv = (nsq > 1e-18) ? (1.0 / sqrt(nsq)) : 1.0;
                for (size_t i = 0; i < dim; ++i) psi[i] *= inv;
            }
        }
        for (size_t i = 0; i < dim; ++i)
            for (size_t j = 0; j < dim; ++j)
                rho_avg_out[i * dim + j] += psi[i] * conj(psi[j]);
    }
    double inv_m = 1.0 / (double)num_trajectories;
    for (size_t i = 0; i < d2; ++i) rho_avg_out[i] *= inv_m;

    free(Heff); free(psi); free(tmp); free(k1); free(k2); free(jump_p);
    return 0;
}

/* =========================================================================
 * 2. Non-Markovian HEOM & TEMPO Process Tensor
 * ========================================================================= */

static void heom_rhs(size_t d, size_t K,
                     const double _Complex* H, const double _Complex* Q,
                     double cr, double ci, double gamma,
                     const double _Complex* ados, double _Complex* dados,
                     double _Complex* t1, double _Complex* t2) {
    size_t d2 = d * d;
    for (size_t n = 0; n <= K; ++n) {
        const double _Complex* rn = &ados[n * d2];
        double _Complex* dn = &dados[n * d2];
        /* -i [H, rho_n] - n * gamma * rho_n */
        mat_mul(d, H, rn, t1);
        mat_mul(d, rn, H, t2);
        for (size_t i = 0; i < d2; ++i) dn[i] = -I * (t1[i] - t2[i]) - ((double)n * gamma) * rn[i];
        /* Coupling to higher tier: -i [Q, rho_{n+1}] */
        if (n < K) {
            const double _Complex* rhi = &ados[(n + 1u) * d2];
            mat_mul(d, Q, rhi, t1);
            mat_mul(d, rhi, Q, t2);
            for (size_t i = 0; i < d2; ++i) dn[i] -= I * (t1[i] - t2[i]);
        }
        /* Coupling to lower tier: -i * n * (cr * [Q, rho_{n-1}] + i * ci * {Q, rho_{n-1}}) */
        if (n > 0u) {
            const double _Complex* rlo = &ados[(n - 1u) * d2];
            mat_mul(d, Q, rlo, t1);
            mat_mul(d, rlo, Q, t2);
            double nf = (double)n;
            for (size_t i = 0; i < d2; ++i) {
                double _Complex comm = t1[i] - t2[i];
                double _Complex anti = t1[i] + t2[i];
                dn[i] -= I * nf * (cr * comm + I * ci * anti);
            }
        }
    }
}

int moonlab_heom_evolve(size_t dim,
                        const double _Complex* H_sys,
                        const double _Complex* Q_couple,
                        double c_re, double c_im, double gamma,
                        size_t tier_depth,
                        const double _Complex* rho_init,
                        double dt, size_t num_steps,
                        double _Complex* rho_out) {
    if (dim == 0u || !H_sys || !Q_couple || !rho_init || !rho_out || tier_depth == 0u || dt <= 0.0) return -1;
    size_t d2 = dim * dim;
    size_t ntot = (tier_depth + 1u) * d2;
    double _Complex* ados = (double _Complex*)calloc(ntot, sizeof(double _Complex));
    double _Complex* k1   = (double _Complex*)calloc(ntot, sizeof(double _Complex));
    double _Complex* k2   = (double _Complex*)calloc(ntot, sizeof(double _Complex));
    double _Complex* k3   = (double _Complex*)calloc(ntot, sizeof(double _Complex));
    double _Complex* k4   = (double _Complex*)calloc(ntot, sizeof(double _Complex));
    double _Complex* cur  = (double _Complex*)calloc(ntot, sizeof(double _Complex));
    double _Complex* t1   = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* t2   = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    if (!ados || !k1 || !k2 || !k3 || !k4 || !cur || !t1 || !t2) {
        free(ados); free(k1); free(k2); free(k3); free(k4); free(cur); free(t1); free(t2);
        return -1;
    }
    memcpy(ados, rho_init, d2 * sizeof(double _Complex));

    for (size_t st = 0; st < num_steps; ++st) {
        heom_rhs(dim, tier_depth, H_sys, Q_couple, c_re, c_im, gamma, ados, k1, t1, t2);
        for (size_t i = 0; i < ntot; ++i) cur[i] = ados[i] + 0.5 * dt * k1[i];
        heom_rhs(dim, tier_depth, H_sys, Q_couple, c_re, c_im, gamma, cur, k2, t1, t2);
        for (size_t i = 0; i < ntot; ++i) cur[i] = ados[i] + 0.5 * dt * k2[i];
        heom_rhs(dim, tier_depth, H_sys, Q_couple, c_re, c_im, gamma, cur, k3, t1, t2);
        for (size_t i = 0; i < ntot; ++i) cur[i] = ados[i] + dt * k3[i];
        heom_rhs(dim, tier_depth, H_sys, Q_couple, c_re, c_im, gamma, cur, k4, t1, t2);
        for (size_t i = 0; i < ntot; ++i) {
            ados[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }

    memcpy(rho_out, ados, d2 * sizeof(double _Complex));
    free(ados); free(k1); free(k2); free(k3); free(k4); free(cur); free(t1); free(t2);
    return 0;
}

/* Ohmic bath correlation C(tau) = int_0^inf dw [2*alpha*w*exp(-w/wc)] [coth(beta*w/2)*cos(w*tau) - i*sin(w*tau)]
 * via Gauss-Laguerre / composite midpoint quadrature. */
static double _Complex ohmic_corr(double alpha, double w_c, double beta, double tau) {
    const int nq = 200;
    double w_max = 12.0 * w_c;
    double dw = w_max / (double)nq;
    double re = 0.0, im = 0.0;
    for (int i = 0; i < nq; ++i) {
        double w = ((double)i + 0.5) * dw;
        double Jw = 2.0 * alpha * w * exp(-w / w_c);
        double x = 0.5 * beta * w;
        double cth = (x > 20.0) ? 1.0 : ((x < 1e-4) ? (1.0 / x + x / 3.0) : (cosh(x) / sinh(x)));
        re += Jw * cth * cos(w * tau) * dw;
        im -= Jw * sin(w * tau) * dw;
    }
    return re + I * im;
}

int moonlab_tempo_spin_boson(double eps, double delta,
                             double alpha, double w_c, double beta,
                             double dt, size_t num_steps, size_t memory_steps,
                             const double _Complex rho_init[4],
                             double _Complex rho_out[4]) {
    if (!rho_init || !rho_out || dt <= 0.0) return -1;
    if (memory_steps > 6u) memory_steps = 6u; /* Exact 4^{K} process-tensor augmented state */
    /* Precompute QUAPI influence coefficients eta_{dk} for dk = 0 .. memory_steps */
    double _Complex eta[8];
    for (size_t dk = 0; dk <= memory_steps; ++dk) {
        eta[dk] = dt * dt * ohmic_corr(alpha, w_c, beta, (double)dk * dt);
    }
    /* System half-step propagator U_half = exp(-i * (dt/2) * H_s) */
    double _Complex Hs[4] = {0.5 * eps, 0.5 * delta, 0.5 * delta, -0.5 * eps};
    double _Complex Uh[4];
    herm_expm_unitary(2u, Hs, 0.5 * dt, Uh, NULL, NULL);
    /* Liouville superoperator K[a, b] where a=(s+,s-) in 0..3: K[a,b] = Uh[a+,b+] * conj(Uh[a-,b-]) */
    double _Complex Kprop[16];
    for (size_t a = 0; a < 4u; ++a) {
        size_t ap = a >> 1, am = a & 1u;
        for (size_t b = 0; b < 4u; ++b) {
            size_t bp = b >> 1, bm = b & 1u;
            Kprop[a * 4u + b] = Uh[ap * 2u + bp] * conj(Uh[am * 2u + bm]);
        }
    }
    /* Full-step free propagator Kfull = Kprop * Kprop */
    double _Complex Kfull[16];
    mat_mul(4u, Kprop, Kprop, Kfull);

    /* Maintain augmented density tensor A[hist] over last memory_steps Liouville indices (size 4^K). */
    size_t K = memory_steps ? memory_steps : 1u;
    size_t dim_aug = (size_t)1u << (2u * K);
    double _Complex* A = (double _Complex*)calloc(dim_aug, sizeof(double _Complex));
    double _Complex* Anext = (double _Complex*)calloc(dim_aug, sizeof(double _Complex));
    if (!A || !Anext) { free(A); free(Anext); return -1; }

    /* Initialize step 0 density matrix (packed into lowest 2 bits of history index) */
    for (size_t s = 0; s < 4u; ++s) A[s] = rho_init[s];
    static const double q_val[2] = {0.5, -0.5};

    for (size_t step = 0; step < num_steps; ++step) {
        memset(Anext, 0, dim_aug * sizeof(double _Complex));
        size_t active_K = (step + 1u < K) ? (step + 1u) : K;
        size_t active_states = (size_t)1u << (2u * active_K);
        size_t mask = dim_aug - 1u;
        for (size_t h = 0; h < active_states; ++h) {
            double _Complex amp = A[h];
            if (cabs(amp) < 1e-16) continue;
            size_t prev_s = h & 3u;
            for (size_t cur_s = 0; cur_s < 4u; ++cur_s) {
                double _Complex prop = Kfull[cur_s * 4u + prev_s];
                double sp = q_val[cur_s >> 1], sm = q_val[cur_s & 1u];
                double dq = sp - sm;
                /* Accumulate QUAPI non-Markovian influence phase across memory window */
                double _Complex exponent = -dq * (eta[0] * sp - conj(eta[0]) * sm);
                for (size_t dk = 1u; dk <= active_K && dk <= memory_steps; ++dk) {
                    size_t past_s = (h >> (2u * (dk - 1u))) & 3u;
                    double pp = q_val[past_s >> 1], pm = q_val[past_s & 1u];
                    exponent -= dq * (eta[dk] * pp - conj(eta[dk]) * pm);
                }
                size_t nh = ((h << 2u) | cur_s) & mask;
                Anext[nh] += amp * prop * cexp(exponent);
            }
        }
        double _Complex* sw = A; A = Anext; Anext = sw;
    }

    /* Marginalize history to obtain final 2x2 reduced density matrix rho_out */
    memset(rho_out, 0, 4u * sizeof(double _Complex));
    for (size_t h = 0; h < dim_aug; ++h) rho_out[h & 3u] += A[h];
    double tr = creal(rho_out[0] + rho_out[3]);
    if (fabs(tr) > 1e-15) {
        for (size_t s = 0; s < 4u; ++s) rho_out[s] /= tr;
    }
    free(A);
    free(Anext);
    return 0;
}

/* =========================================================================
 * 3. Pulse Optimal Control: Exact Daleckii-Krein GRAPE & Krotov
 * ========================================================================= */

int moonlab_grape_eval_grad(size_t dim,
                            const double _Complex* H_drift,
                            const double _Complex* const* H_ctrl,
                            size_t num_controls,
                            const double _Complex* U_target,
                            size_t n_slices, double dt,
                            const double* u,
                            double* out_fidelity,
                            double* out_grad) {
    if (dim == 0u || !H_drift || !H_ctrl || !U_target || !u || n_slices == 0u || dt <= 0.0) return -1;
    size_t d2 = dim * dim;
    double _Complex* U_sl = (double _Complex*)malloc(n_slices * d2 * sizeof(double _Complex));
    double _Complex* V_sl = (double _Complex*)malloc(n_slices * d2 * sizeof(double _Complex));
    double* ev_sl = (double*)malloc(n_slices * dim * sizeof(double));
    double _Complex* X_fwd = (double _Complex*)malloc((n_slices + 1u) * d2 * sizeof(double _Complex));
    double _Complex* P_bwd = (double _Complex*)malloc((n_slices + 1u) * d2 * sizeof(double _Complex));
    double _Complex* Htot = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* t1 = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* t2 = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* Vdag = (double _Complex*)malloc(d2 * sizeof(double _Complex));

    /* Forward pass: X_0 = I, X_{j+1} = U_j * X_j */
    memset(X_fwd, 0, d2 * sizeof(double _Complex));
    for (size_t i = 0; i < dim; ++i) X_fwd[i * dim + i] = 1.0;

    for (size_t j = 0; j < n_slices; ++j) {
        memcpy(Htot, H_drift, d2 * sizeof(double _Complex));
        for (size_t k = 0; k < num_controls; ++k) {
            double ukj = u[k * n_slices + j];
            for (size_t i = 0; i < d2; ++i) Htot[i] += ukj * H_ctrl[k][i];
        }
        herm_expm_unitary(dim, Htot, dt, &U_sl[j * d2], &ev_sl[j * dim], &V_sl[j * d2]);
        mat_mul(dim, &U_sl[j * d2], &X_fwd[j * d2], &X_fwd[(j + 1u) * d2]);
    }

    /* Overlap chi = Tr(U_target^\dagger * X_N), F = |chi|^2 / d^2 */
    const double _Complex* UN = &X_fwd[n_slices * d2];
    double _Complex chi = 0.0;
    for (size_t i = 0; i < dim; ++i)
        for (size_t j = 0; j < dim; ++j)
            chi += conj(U_target[i * dim + j]) * UN[i * dim + j];
    double fid = (creal(chi) * creal(chi) + cimag(chi) * cimag(chi)) / (double)(dim * dim);
    if (out_fidelity) *out_fidelity = fid;

    if (out_grad) {
        /* Backward co-state: P_N = U_target, P_j = U_j^\dagger * P_{j+1} */
        memcpy(&P_bwd[n_slices * d2], U_target, d2 * sizeof(double _Complex));
        for (size_t j = n_slices; j-- > 0;) {
            mat_dag(dim, &U_sl[j * d2], t1);
            mat_mul(dim, t1, &P_bwd[(j + 1u) * d2], &P_bwd[j * d2]);
        }

        /* Exact Daleckii-Krein Frechet gradient at each slice j and control k! */
        double inv_d2 = 2.0 / (double)(dim * dim);
        for (size_t j = 0; j < n_slices; ++j) {
            const double _Complex* V = &V_sl[j * d2];
            const double* ev = &ev_sl[j * dim];
            mat_dag(dim, V, Vdag);
            /* M_j = X_j * P_{j+1}^\dagger -> Tr(P_{j+1}^\dagger * dU_j * X_j) = Tr(dU_j * M_j) */
            mat_dag(dim, &P_bwd[(j + 1u) * d2], t1);
            mat_mul(dim, &X_fwd[j * d2], t1, t2); /* t2 = X_j * P_{j+1}^\dagger */
            /* Transform t2 into eigenbasis: B = V^\dagger * (X_j P_{j+1}^\dagger) * V */
            mat_mul(dim, Vdag, t2, t1);
            mat_mul(dim, t1, V, Htot); /* Htot now holds B = V^\dagger X_j P_{j+1}^\dagger V */

            for (size_t k = 0; k < num_controls; ++k) {
                /* Hk_eig = V^\dagger H_k V */
                mat_mul(dim, Vdag, H_ctrl[k], t1);
                mat_mul(dim, t1, V, t2);
                /* Exact divided-difference d(exp(-i dt H))/du_k in eigenbasis, contracted with B */
                double _Complex dchi = 0.0;
                for (size_t a = 0; a < dim; ++a) {
                    double _Complex ea = cexp(-I * dt * ev[a]);
                    for (size_t b = 0; b < dim; ++b) {
                        double diff = ev[a] - ev[b];
                        double _Complex dd = (fabs(diff) < 1e-11)
                            ? (-I * dt * ea)
                            : ((ea - cexp(-I * dt * ev[b])) / diff);
                        /* Tr(dU_eig * B) = sum_{a,b} (Hk_eig[a,b] * dd[a,b]) * B[b,a] */
                        dchi += (t2[a * dim + b] * dd) * Htot[b * dim + a];
                    }
                }
                out_grad[k * n_slices + j] = inv_d2 * creal(conj(chi) * dchi);
            }
        }
    }

    free(U_sl); free(V_sl); free(ev_sl); free(X_fwd); free(P_bwd);
    free(Htot); free(t1); free(t2); free(Vdag);
    return 0;
}

int moonlab_grape_optimize(size_t dim,
                           const double _Complex* H_drift,
                           const double _Complex* const* H_ctrl,
                           size_t num_controls,
                           const double _Complex* U_target,
                           size_t n_slices, double dt,
                           size_t max_iters, double lr, double target_fidelity,
                           double* u_inout,
                           moonlab_grape_result_t* out_res) {
    if (!u_inout || num_controls == 0u || n_slices == 0u) return -1;
    size_t nparams = num_controls * n_slices;
    double* grad = (double*)calloc(nparams, sizeof(double));
    double* m = (double*)calloc(nparams, sizeof(double));
    double* v = (double*)calloc(nparams, sizeof(double));
    if (!grad || !m || !v) { free(grad); free(m); free(v); return -1; }

    double fid = 0.0, gnorm = 0.0;
    size_t it = 0u;
    const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
    for (it = 0u; it < max_iters; ++it) {
        if (moonlab_grape_eval_grad(dim, H_drift, H_ctrl, num_controls, U_target,
                                    n_slices, dt, u_inout, &fid, grad) != 0) {
            free(grad); free(m); free(v);
            return -1;
        }
        gnorm = 0.0;
        for (size_t p = 0; p < nparams; ++p) gnorm += grad[p] * grad[p];
        gnorm = sqrt(gnorm);
        if (fid >= target_fidelity) break;
        double b1t = 1.0 - pow(b1, (double)(it + 1u));
        double b2t = 1.0 - pow(b2, (double)(it + 1u));
        for (size_t p = 0; p < nparams; ++p) {
            m[p] = b1 * m[p] + (1.0 - b1) * grad[p];
            v[p] = b2 * v[p] + (1.0 - b2) * grad[p] * grad[p];
            double mh = m[p] / b1t;
            double vh = v[p] / b2t;
            u_inout[p] += lr * mh / (sqrt(vh) + eps);
        }
    }
    if (out_res) {
        out_res->final_fidelity = fid;
        out_res->iterations_used = it;
        out_res->grad_norm = gnorm;
    }
    free(grad); free(m); free(v);
    return 0;
}

int moonlab_krotov_optimize(size_t dim,
                            const double _Complex* H_drift,
                            const double _Complex* const* H_ctrl,
                            size_t num_controls,
                            const double _Complex* psi_init,
                            const double _Complex* psi_target,
                            size_t n_slices, double dt,
                            size_t max_iters, double lambda_a,
                            double* u_inout,
                            double* out_fidelity) {
    if (dim == 0u || !H_drift || !H_ctrl || !psi_init || !psi_target || !u_inout || lambda_a <= 0.0) return -1;
    size_t d2 = dim * dim;
    double _Complex* psi = (double _Complex*)malloc((n_slices + 1u) * dim * sizeof(double _Complex));
    double _Complex* chi = (double _Complex*)malloc((n_slices + 1u) * dim * sizeof(double _Complex));
    double _Complex* Htot = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* U = (double _Complex*)malloc(d2 * sizeof(double _Complex));

    double fid = 0.0;
    for (size_t it = 0; it < max_iters; ++it) {
        /* 1) Forward propagate current pulse */
        memcpy(&psi[0], psi_init, dim * sizeof(double _Complex));
        for (size_t j = 0; j < n_slices; ++j) {
            memcpy(Htot, H_drift, d2 * sizeof(double _Complex));
            for (size_t k = 0; k < num_controls; ++k)
                for (size_t i = 0; i < d2; ++i) Htot[i] += u_inout[k * n_slices + j] * H_ctrl[k][i];
            herm_expm_unitary(dim, Htot, dt, U, NULL, NULL);
            for (size_t i = 0; i < dim; ++i) {
                double _Complex s = 0.0;
                for (size_t c = 0; c < dim; ++c) s += U[i * dim + c] * psi[j * dim + c];
                psi[(j + 1u) * dim + i] = s;
            }
        }
        double _Complex ov = 0.0;
        for (size_t i = 0; i < dim; ++i) ov += conj(psi_target[i]) * psi[n_slices * dim + i];
        fid = creal(ov) * creal(ov) + cimag(ov) * cimag(ov);
        if (fid > 0.9999) break;

        /* 2) Backward co-state |chi_N> = <psi_target|psi_N> * |psi_target> */
        for (size_t i = 0; i < dim; ++i) chi[n_slices * dim + i] = ov * psi_target[i];
        for (size_t j = n_slices; j-- > 0;) {
            memcpy(Htot, H_drift, d2 * sizeof(double _Complex));
            for (size_t k = 0; k < num_controls; ++k)
                for (size_t i = 0; i < d2; ++i) Htot[i] += u_inout[k * n_slices + j] * H_ctrl[k][i];
            herm_expm_unitary(dim, Htot, -dt, U, NULL, NULL); /* U^\dagger = exp(+i dt H) */
            for (size_t i = 0; i < dim; ++i) {
                double _Complex s = 0.0;
                for (size_t c = 0; c < dim; ++c) s += U[i * dim + c] * chi[(j + 1u) * dim + c];
                chi[j * dim + i] = s;
            }
        }

        /* 3) Sequential Krotov forward sweep updating u_k(t_j) immediately before propagating slice j */
        memcpy(&psi[0], psi_init, dim * sizeof(double _Complex));
        for (size_t j = 0; j < n_slices; ++j) {
            for (size_t k = 0; k < num_controls; ++k) {
                double _Complex me = 0.0;
                for (size_t r = 0; r < dim; ++r) {
                    double _Complex row_s = 0.0;
                    for (size_t c = 0; c < dim; ++c) row_s += H_ctrl[k][r * dim + c] * psi[j * dim + c];
                    me += conj(chi[j * dim + r]) * row_s;
                }
                u_inout[k * n_slices + j] += (1.0 / lambda_a) * cimag(me);
            }
            memcpy(Htot, H_drift, d2 * sizeof(double _Complex));
            for (size_t k = 0; k < num_controls; ++k)
                for (size_t i = 0; i < d2; ++i) Htot[i] += u_inout[k * n_slices + j] * H_ctrl[k][i];
            herm_expm_unitary(dim, Htot, dt, U, NULL, NULL);
            for (size_t i = 0; i < dim; ++i) {
                double _Complex s = 0.0;
                for (size_t c = 0; c < dim; ++c) s += U[i * dim + c] * psi[j * dim + c];
                psi[(j + 1u) * dim + i] = s;
            }
        }
    }
    if (out_fidelity) *out_fidelity = fid;
    free(psi); free(chi); free(Htot); free(U);
    return 0;
}

/* =========================================================================
 * 4. Quantum Metrology & Sensing
 * ========================================================================= */

int moonlab_qfi_density_matrix(size_t dim,
                               const double _Complex* rho,
                               const double _Complex* generator,
                               double* out_qfi,
                               double* out_qcrb_single_shot) {
    if (dim == 0u || !rho || !generator || !out_qfi) return -1;
    size_t d2 = dim * dim;
    double _Complex* rc = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double* ev = (double*)malloc(dim * sizeof(double));
    double _Complex* V = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* t1 = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* G_eig = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* Vdag = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    if (!rc || !ev || !V || !t1 || !G_eig || !Vdag) {
        free(rc); free(ev); free(V); free(t1); free(G_eig); free(Vdag);
        return -1;
    }
    memcpy(rc, rho, d2 * sizeof(double _Complex));
    herm_jacobi_os(dim, rc, ev, V);
    mat_dag(dim, V, Vdag);
    mat_mul(dim, Vdag, generator, t1);
    mat_mul(dim, t1, V, G_eig);

    double qfi = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        double li = ev[i] > 0.0 ? ev[i] : 0.0;
        for (size_t j = 0; j < dim; ++j) {
            double lj = ev[j] > 0.0 ? ev[j] : 0.0;
            double denom = li + lj;
            if (denom <= 1e-14) continue;
            double diff = li - lj;
            double g2 = creal(G_eig[i * dim + j]) * creal(G_eig[i * dim + j]) +
                        cimag(G_eig[i * dim + j]) * cimag(G_eig[i * dim + j]);
            qfi += 2.0 * (diff * diff / denom) * g2;
        }
    }
    *out_qfi = qfi;
    if (out_qcrb_single_shot) *out_qcrb_single_shot = (qfi > 1e-15) ? (1.0 / sqrt(qfi)) : INFINITY;

    free(rc); free(ev); free(V); free(t1); free(G_eig); free(Vdag);
    return 0;
}

double moonlab_spin_squeezing_wineland(size_t num_spins, double mean_j_norm, double min_var_j_perp) {
    if (num_spins == 0u || mean_j_norm <= 1e-15 || min_var_j_perp < 0.0) return INFINITY;
    return ((double)num_spins * min_var_j_perp) / (mean_j_norm * mean_j_norm);
}

int moonlab_nv_magnetometry_ramsey(double t2_star_s, double t2_echo_s,
                                   double contrast, double photons_per_shot,
                                   double overhead_s, size_t num_nv,
                                   moonlab_nv_sensitivity_t* out) {
    if (!out || t2_star_s <= 0.0 || t2_echo_s <= 0.0 || contrast <= 0.0 ||
        photons_per_shot <= 0.0 || num_nv == 0u) return -1;
    /* NV gyromagnetic ratio gamma_e = 2*pi * 28.02495 GHz/T = 1.7608596e11 rad/(s*T).
     * Optimal sensing time tau_opt ~ T2* (DC) or T2 (AC), contrast decay exp(-(tau/T2)^p),
     * eta_B = (1 / (gamma_e * C * sqrt(N_nv * n_ph))) * exp((tau/T2)) * sqrt(tau + t_oh) / tau. */
    const double gamma_e = 1.76085963e11;
    double c_readout = contrast * sqrt((double)num_nv * photons_per_shot);

    /* Optimize tau over (0.1*T2*, 1.5*T2*) for DC Ramsey (Gaussian p=2 decay -> tau_opt ~ T2_star / sqrt(2)) */
    double tau_dc = 0.70710678 * t2_star_s;
    double eta_dc = (exp(0.5) * sqrt(tau_dc + overhead_s)) / (gamma_e * c_readout * tau_dc);

    /* AC CPMG sensitivity: echo coherence T2 with factor pi/2 phase accumulation reduction -> 2/pi */
    double tau_ac = 0.70710678 * t2_echo_s;
    double eta_ac = (M_PI / 2.0) * (exp(0.5) * sqrt(tau_ac + overhead_s)) / (gamma_e * c_readout * tau_ac);

    out->optimal_tau_dc_s = tau_dc;
    out->optimal_tau_ac_s = tau_ac;
    out->dc_ramsey_t_per_rt_hz = eta_dc;
    out->ac_cpmg_t_per_rt_hz = eta_ac;
    return 0;
}
