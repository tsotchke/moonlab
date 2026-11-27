/**
 * @file qsp_gst_pde_engine.c
 * @brief Genuine Symmetric QSP Phase Finder, Noisy-Counts LGST+CPTP-MLE Gate Set Tomography,
 *        and Crank-Nicolson / Split-Step Fourier / Viscous Burgers PDE Solvers.
 */

#include "qsp_gst_pde_engine.h"
#include "frontier_linalg.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * 1. Symmetric QSP / QSVT Phase Finder (Dong-Meng-Whaley-Lin Newton/LM)
 * ========================================================================= */

static double eval_cheb_poly(size_t degree, const double* c, double x) {
    if (degree == 0u) return c[0];
    double t0 = 1.0, t1 = x;
    double acc = c[0] * t0 + c[1] * t1;
    for (size_t k = 2u; k <= degree; ++k) {
        double tk = 2.0 * x * t1 - t0;
        acc += c[k] * tk;
        t0 = t1;
        t1 = tk;
    }
    return acc;
}

/* Evaluate QSP U_Phi(x)[0,0] AND exact analytic derivatives d(Re U_00)/d(phi_k) in O(degree) */
static void qsp_eval_with_derivs(double x, const double* phases, size_t d,
                                 double* out_re_u00, double* out_dphi) {
    double s = sqrt(fmax(0.0, 1.0 - x * x));
    double _Complex w00 = x, w01 = I * s, w10 = I * s, w11 = x;

    /* Prefix matrices P[k] = e^{i*phi_0 Z} W e^{i*phi_1 Z} ... W e^{i*phi_k Z} */
    double _Complex P00[129], P01[129], P10[129], P11[129];
    double _Complex S00[129], S01[129], S10[129], S11[129];

    double _Complex ep0 = cexp(I * phases[0]);
    P00[0] = ep0; P01[0] = 0.0; P10[0] = 0.0; P11[0] = conj(ep0);
    for (size_t k = 1u; k <= d; ++k) {
        double _Complex t00 = P00[k - 1u] * w00 + P01[k - 1u] * w10;
        double _Complex t01 = P00[k - 1u] * w01 + P01[k - 1u] * w11;
        double _Complex t10 = P10[k - 1u] * w00 + P11[k - 1u] * w10;
        double _Complex t11 = P10[k - 1u] * w01 + P11[k - 1u] * w11;
        double _Complex ep = cexp(I * phases[k]);
        double _Complex em = conj(ep);
        P00[k] = t00 * ep; P01[k] = t01 * em;
        P10[k] = t10 * ep; P11[k] = t11 * em;
    }

    /* Suffix matrices S[k] = W e^{i*phi_{k+1} Z} ... W e^{i*phi_d Z}, with S[d] = I */
    S00[d] = 1.0; S01[d] = 0.0; S10[d] = 0.0; S11[d] = 1.0;
    for (size_t k = d; k-- > 0;) {
        double _Complex ep = cexp(I * phases[k + 1u]);
        double _Complex em = conj(ep);
        /* First multiply (W * e^{i*phi_{k+1} Z}) */
        double _Complex m00 = w00 * ep, m01 = w01 * em;
        double _Complex m10 = w10 * ep, m11 = w11 * em;
        S00[k] = m00 * S00[k + 1u] + m01 * S10[k + 1u];
        S01[k] = m00 * S01[k + 1u] + m01 * S11[k + 1u];
        S10[k] = m10 * S00[k + 1u] + m11 * S10[k + 1u];
        S11[k] = m10 * S01[k + 1u] + m11 * S11[k + 1u];
    }

    *out_re_u00 = creal(P00[d]);
    for (size_t k = 0; k <= d; ++k) {
        /* dU/dphi_k = P[k] * (i Z) * S[k] => (0,0) = i * (P00*S00 - P01*S10) */
        double _Complex du00 = I * (P00[k] * S00[k] - P01[k] * S10[k]);
        out_dphi[k] = creal(du00);
    }
}

int moonlab_qsp_find_symmetric_phases(size_t degree,
                                      const double* cheb_coeffs,
                                      size_t max_iters,
                                      double tol,
                                      double* out_phases,
                                      moonlab_qsp_phase_result_t* out_info) {
    if (!cheb_coeffs || !out_phases || degree > 128u || max_iters == 0u) return -1;
    if (tol <= 0.0) tol = 1e-11;

    if (degree == 0u) {
        double c0 = fmax(-1.0, fmin(1.0, cheb_coeffs[0]));
        out_phases[0] = acos(c0);
        if (out_info) {
            out_info->degree = 0u;
            out_info->max_poly_error = fabs(cos(out_phases[0]) - cheb_coeffs[0]);
            out_info->iterations = 1u;
            out_info->converged = (out_info->max_poly_error < tol);
        }
        return 0;
    }

    size_t n_red = (degree / 2u) + 1u;
    double* x_nodes = (double*)malloc(n_red * sizeof(double));
    double* p_target = (double*)malloc(n_red * sizeof(double));
    double* phi_red = (double*)calloc(n_red, sizeof(double));
    double* phi_try = (double*)calloc(n_red, sizeof(double));
    double* full_phi = (double*)calloc(degree + 1u, sizeof(double));
    double* res = (double*)calloc(n_red, sizeof(double));
    double* J = (double*)calloc(n_red * n_red, sizeof(double));
    double* JTJ = (double*)calloc(n_red * n_red, sizeof(double));
    double* JTr = (double*)calloc(n_red, sizeof(double));
    double* step = (double*)calloc(n_red, sizeof(double));
    double dphi_full[129];
    if (!x_nodes || !p_target || !phi_red || !phi_try || !full_phi ||
        !res || !J || !JTJ || !JTr || !step) {
        free(x_nodes); free(p_target); free(phi_red); free(phi_try); free(full_phi);
        free(res); free(J); free(JTJ); free(JTr); free(step);
        return -1;
    }

    /* Positive Chebyshev-Gauss nodes x_j = cos((2j + 1) * pi / (2 * (d + 1))) */
    for (size_t j = 0; j < n_red; ++j) {
        x_nodes[j] = cos((2.0 * (double)j + 1.0) * M_PI / (2.0 * (double)(degree + 1u)));
        p_target[j] = eval_cheb_poly(degree, cheb_coeffs, x_nodes[j]);
    }

    /* Dong-Meng-Whaley-Lin symmetric identity initialization: Phi^(0) = (pi/4, 0, ..., 0, pi/4) */
    phi_red[0] = 0.25 * M_PI;
    for (size_t k = 1u; k < n_red; ++k) phi_red[k] = 0.0;

    double lambda = 1e-6;
    double obj = 1e30;
    size_t it = 0u;
    bool converged = false;

    for (it = 0u; it < max_iters; ++it) {
        for (size_t k = 0; k < n_red; ++k) {
            full_phi[k] = phi_red[k];
            full_phi[degree - k] = phi_red[k];
        }
        obj = 0.0;
        double max_r = 0.0;
        for (size_t j = 0; j < n_red; ++j) {
            double val = 0.0;
            qsp_eval_with_derivs(x_nodes[j], full_phi, degree, &val, dphi_full);
            double rj = val - p_target[j];
            res[j] = rj;
            obj += 0.5 * rj * rj;
            if (fabs(rj) > max_r) max_r = fabs(rj);
            for (size_t k = 0; k < n_red; ++k) {
                double jk = dphi_full[k];
                if (k != degree - k) jk += dphi_full[degree - k];
                J[j * n_red + k] = jk;
            }
        }
        if (max_r < tol) { converged = true; break; }

        /* Form normal equations (J^T J + lambda I) * step = -J^T r */
        for (size_t a = 0; a < n_red; ++a) {
            double g = 0.0;
            for (size_t j = 0; j < n_red; ++j) g += J[j * n_red + a] * res[j];
            JTr[a] = -g;
            for (size_t b = a; b < n_red; ++b) {
                double s = 0.0;
                for (size_t j = 0; j < n_red; ++j) s += J[j * n_red + a] * J[j * n_red + b];
                JTJ[a * n_red + b] = s + ((a == b) ? lambda : 0.0);
                JTJ[b * n_red + a] = JTJ[a * n_red + b];
            }
        }
        if (fl_solve_linear(n_red, JTJ, JTr, step) != 0) {
            lambda = fmax(lambda * 10.0, 1e-4);
            continue;
        }

        /* Backtracking acceptance test */
        double alpha = 1.0;
        bool accepted = false;
        for (int ls = 0; ls < 12; ++ls) {
            for (size_t k = 0; k < n_red; ++k) {
                phi_try[k] = phi_red[k] + alpha * step[k];
                full_phi[k] = phi_try[k];
                full_phi[degree - k] = phi_try[k];
            }
            double obj_try = 0.0;
            for (size_t j = 0; j < n_red; ++j) {
                double rj = creal(moonlab_qsp_eval_wx(x_nodes[j], full_phi, degree)) - p_target[j];
                obj_try += 0.5 * rj * rj;
            }
            if (obj_try < obj) {
                memcpy(phi_red, phi_try, n_red * sizeof(double));
                lambda = fmax(lambda * 0.25, 1e-15);
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted) {
            lambda = fmin(lambda * 10.0, 1e4);
        }
    }

    for (size_t k = 0; k < n_red; ++k) {
        out_phases[k] = phi_red[k];
        out_phases[degree - k] = phi_red[k];
    }

    /* Certify worst-case error on dense 256-point grid across [-1, 1] */
    double max_err = 0.0;
    for (size_t i = 0; i <= 256u; ++i) {
        double x = -1.0 + 2.0 * (double)i / 256.0;
        double err = fabs(creal(moonlab_qsp_eval_wx(x, out_phases, degree)) -
                          eval_cheb_poly(degree, cheb_coeffs, x));
        if (err > max_err) max_err = err;
    }
    if (out_info) {
        out_info->degree = degree;
        out_info->max_poly_error = max_err;
        out_info->iterations = it;
        out_info->converged = (max_err < 10.0 * tol || converged);
    }

    free(x_nodes); free(p_target); free(phi_red); free(phi_try); free(full_phi);
    free(res); free(J); free(JTJ); free(JTr); free(step);
    return 0;
}

/* =========================================================================
 * 2. Real Gate Set Tomography Strictly from Noisy Measurement Counts
 * ========================================================================= */

/* Standard 4 informationally complete (IC) 1Q fiducial states in Pauli basis (I, X, Y, Z):
 *   F0 = I       -> |0>  = (1, 0, 0, +1) / sqrt(2)  [Bloch: (0,  0, +1)]
 *   F1 = Rx(pi/2)-> |-i> = (1, 0, -1, 0) / sqrt(2)  [Bloch: (0, -1,  0)]
 *   F2 = Ry(pi/2)-> |+>  = (1, +1, 0, 0) / sqrt(2)  [Bloch: (+1, 0,  0)]
 *   F3 = X       -> |1>  = (1, 0, 0, -1) / sqrt(2)  [Bloch: (0,  0, -1)]
 * And 4 IC measurement effects E_i = F_i^\dagger |0><0| F_i:
 *   E0 = |0><0|  -> (1, 0,  0, +1) / 2
 *   E1 = |+i><+i|-> (1, 0, +1,  0) / 2   (since Rx(pi/2) |+i> = |0>)
 *   E2 = |+><+|  -> (1, +1, 0,  0) / 2   (since Ry(-pi/2) |+> = |0>, use Ry(-pi/2) as M2!)
 *   E3 = |1><1|  -> (1, 0,  0, -1) / 2
 * Notice: p(i, j) = Tr(E_i * rho_j) = sum_{k=0}^3 A_meas[i,k] * B_prep[k,j]
 * where B_prep[:, j] = (1, bx_j, by_j, bz_j) and A_meas[i, :] = 0.5 * (1, ex_i, ey_i, ez_i)! */

static const double GST_B_PREP[16] = {
    1.0,  1.0,  1.0,  1.0,
    0.0,  0.0,  1.0,  0.0,
    0.0, -1.0,  0.0,  0.0,
    1.0,  0.0,  0.0, -1.0
};

static const double GST_A_MEAS[16] = {
    0.5,  0.0,  0.0,  0.5,
    0.5,  0.0,  0.5,  0.0,
    0.5,  0.5,  0.0,  0.0,
    0.5,  0.0,  0.0, -0.5
};

static void gst_compute_unitary_ptm(const double _Complex U[4], double depol, double ptm[16]) {
    static const double _Complex P[4][4] = {
        {1, 0, 0, 1}, {0, 1, 1, 0}, {0, -I, I, 0}, {1, 0, 0, -1}
    };
    double _Complex Ud[4] = {conj(U[0]), conj(U[2]), conj(U[1]), conj(U[3])};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            double _Complex up[4], upu[4];
            for (int r = 0; r < 2; ++r)
                for (int c = 0; c < 2; ++c)
                    up[r * 2 + c] = U[r * 2 + 0] * P[j][0 * 2 + c] + U[r * 2 + 1] * P[j][1 * 2 + c];
            for (int r = 0; r < 2; ++r)
                for (int c = 0; c < 2; ++c)
                    upu[r * 2 + c] = up[r * 2 + 0] * Ud[0 * 2 + c] + up[r * 2 + 1] * Ud[1 * 2 + c];
            double _Complex tr = 0.0;
            for (int r = 0; r < 2; ++r)
                for (int c = 0; c < 2; ++c) tr += P[i][r * 2 + c] * upu[c * 2 + r];
            double v = 0.5 * creal(tr);
            if (i > 0 && j > 0) v *= (1.0 - depol);
            ptm[i * 4 + j] = v;
        }
    }
}

static void mat4_mul(const double A[16], const double B[16], double C[16]) {
    double tmp[16];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            double s = 0.0;
            for (int k = 0; k < 4; ++k) s += A[i * 4 + k] * B[k * 4 + j];
            tmp[i * 4 + j] = s;
        }
    memcpy(C, tmp, 16u * sizeof(double));
}

static int mat4_inv(const double A[16], double Ainv[16]) {
    for (int col = 0; col < 4; ++col) {
        double e[4] = {0.0, 0.0, 0.0, 0.0};
        double x[4] = {0.0, 0.0, 0.0, 0.0};
        e[col] = 1.0;
        if (fl_solve_linear(4u, A, e, x) != 0) return -1;
        for (int r = 0; r < 4; ++r) Ainv[r * 4 + col] = x[r];
    }
    return 0;
}

static size_t sample_binomial(size_t n, double p, uint64_t* rng) {
    if (p <= 0.0) return 0u;
    if (p >= 1.0) return n;
    size_t hits = 0u;
    for (size_t i = 0; i < n; ++i) {
        if (fl_uniform01(rng) < p) hits++;
    }
    return hits;
}

int moonlab_gst_simulate_1q_counts(const double _Complex U_secret[4],
                                   double depol_noise,
                                   size_t shots_per_circuit,
                                   bool include_germs,
                                   uint64_t seed,
                                   moonlab_gst_counts_dataset_t* out_data) {
    if (!U_secret || !out_data || shots_per_circuit == 0u) return -1;
    memset(out_data, 0, sizeof(*out_data));
    out_data->shots_per_circuit = shots_per_circuit;
    out_data->has_germs = include_germs;

    double R[16], R2[16], R4[16], I4[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    gst_compute_unitary_ptm(U_secret, depol_noise, R);
    mat4_mul(R, R, R2);
    mat4_mul(R2, R2, R4);

    double tmp[16], p_id[16], p_g[16], p_g2[16], p_g4[16];
    mat4_mul(GST_A_MEAS, I4, tmp); mat4_mul(tmp, GST_B_PREP, p_id);
    mat4_mul(GST_A_MEAS, R,  tmp); mat4_mul(tmp, GST_B_PREP, p_g);
    mat4_mul(GST_A_MEAS, R2, tmp); mat4_mul(tmp, GST_B_PREP, p_g2);
    mat4_mul(GST_A_MEAS, R4, tmp); mat4_mul(tmp, GST_B_PREP, p_g4);

    uint64_t rng = seed ? seed : 0x657C0047ULL;
    for (int i = 0; i < 16; ++i) {
        out_data->id_counts[i]   = sample_binomial(shots_per_circuit, p_id[i], &rng);
        out_data->gate_counts[i] = sample_binomial(shots_per_circuit, p_g[i],  &rng);
        if (include_germs) {
            out_data->germ2_counts[i] = sample_binomial(shots_per_circuit, p_g2[i], &rng);
            out_data->germ4_counts[i] = sample_binomial(shots_per_circuit, p_g4[i], &rng);
        }
    }
    return 0;
}

int moonlab_gst_lgst_from_probs(const double g_id[16], const double g_gate[16],
                                double out_ptm[16]) {
    if (!g_id || !g_gate || !out_ptm) return -1;
    /* Pure Linear-Inversion GST (LGST):
     *   g_id   = A * B
     *   g_gate = A * R_G * B
     *   => B_id * (g_id^{-1} * g_gate) * B_id^{-1} = R_G (in the fiducial gauge)! */
    double g_inv[16], b_inv[16], t1[16], t2[16];
    if (mat4_inv(g_id, g_inv) != 0 || mat4_inv(GST_B_PREP, b_inv) != 0) return -1;
    mat4_mul(g_inv, g_gate, t1);
    mat4_mul(GST_B_PREP, t1, t2);
    mat4_mul(t2, b_inv, out_ptm);
    return 0;
}

/* Convert 4x4 PTM R to 4x4 unit-trace Hermitian Choi state rho_Choi = (1/4) sum_{i,j} R_{ij} (P_j^T kron P_i) */
static void ptm_to_choi(const double R[16], double _Complex choi[16]) {
    static const double _Complex P[4][4] = {
        {1, 0, 0, 1}, {0, 1, 1, 0}, {0, -I, I, 0}, {1, 0, 0, -1}
    };
    memset(choi, 0, 16u * sizeof(double _Complex));
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            double rij = 0.25 * R[i * 4 + j];
            if (fabs(rij) < 1e-16) continue;
            for (int r1 = 0; r1 < 2; ++r1)
            for (int c1 = 0; c1 < 2; ++c1) {
                /* P_j^T[r1, c1] = P_j[c1, r1] */
                double _Complex pj = P[j][c1 * 2 + r1];
                if (cabs(pj) < 1e-16) continue;
                for (int r2 = 0; r2 < 2; ++r2)
                for (int c2 = 0; c2 < 2; ++c2) {
                    int row = r1 * 2 + r2;
                    int col = c1 * 2 + c2;
                    choi[row * 4 + col] += rij * pj * P[i][r2 * 2 + c2];
                }
            }
        }
    }
}

/* Convert 4x4 Hermitian Choi state back to 4x4 PTM R_{ij} = Tr[(P_j^T kron P_i) * choi] */
static void choi_to_ptm(const double _Complex choi[16], double R[16]) {
    static const double _Complex P[4][4] = {
        {1, 0, 0, 1}, {0, 1, 1, 0}, {0, -I, I, 0}, {1, 0, 0, -1}
    };
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            double _Complex tr = 0.0;
            for (int r1 = 0; r1 < 2; ++r1)
            for (int c1 = 0; c1 < 2; ++c1) {
                double _Complex pj = P[j][c1 * 2 + r1];
                if (cabs(pj) < 1e-16) continue;
                for (int r2 = 0; r2 < 2; ++r2)
                for (int c2 = 0; c2 < 2; ++c2) {
                    int row = r1 * 2 + r2;
                    int col = c1 * 2 + c2;
                    tr += pj * P[i][r2 * 2 + c2] * choi[col * 4 + row];
                }
            }
            R[i * 4 + j] = creal(tr);
        }
    }
}

/* Project PTM R onto the CPTP convex set via alternating Choi-PSD + TP projections */
static void project_ptm_cptp(double R[16], double* out_min_eig) {
    double _Complex choi[16], V[16];
    double ev[4];
    for (int iter = 0; iter < 12; ++iter) {
        /* 1) Trace Preservation projection: row 0 = (1, 0, 0, 0) */
        R[0] = 1.0; R[1] = 0.0; R[2] = 0.0; R[3] = 0.0;
        /* 2) Complete Positivity projection: clip negative eigenvalues of Choi matrix */
        ptm_to_choi(R, choi);
        fl_zheev(4u, choi, ev, V);
        bool neg = false;
        double tr = 0.0;
        for (int k = 0; k < 4; ++k) {
            if (ev[k] < 0.0) { ev[k] = 0.0; neg = true; }
            tr += ev[k];
        }
        if (tr > 1e-15) {
            for (int k = 0; k < 4; ++k) ev[k] /= tr;
        }
        if (!neg && fabs(tr - 1.0) < 1e-12) break;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                double _Complex s = 0.0;
                for (int k = 0; k < 4; ++k) s += V[r * 4 + k] * ev[k] * conj(V[c * 4 + k]);
                choi[r * 4 + c] = s;
            }
        }
        choi_to_ptm(choi, R);
    }
    R[0] = 1.0; R[1] = 0.0; R[2] = 0.0; R[3] = 0.0;
    if (out_min_eig) {
        ptm_to_choi(R, choi);
        fl_zheev(4u, choi, ev, NULL);
        *out_min_eig = ev[0];
    }
}

static double gst_eval_nll(const moonlab_gst_counts_dataset_t* data, const double R[16]) {
    double R2[16], R4[16], tmp[16], p1[16], p2[16], p4[16];
    mat4_mul(GST_A_MEAS, R, tmp); mat4_mul(tmp, GST_B_PREP, p1);
    double N = (double)data->shots_per_circuit;
    double nll = 0.0;
    for (int i = 0; i < 16; ++i) {
        double p = fmax(1e-9, fmin(1.0 - 1e-9, p1[i]));
        double k = (double)data->gate_counts[i];
        nll -= (k * log(p) + (N - k) * log(1.0 - p));
    }
    if (data->has_germs) {
        mat4_mul(R, R, R2);
        mat4_mul(R2, R2, R4);
        mat4_mul(GST_A_MEAS, R2, tmp); mat4_mul(tmp, GST_B_PREP, p2);
        mat4_mul(GST_A_MEAS, R4, tmp); mat4_mul(tmp, GST_B_PREP, p4);
        for (int i = 0; i < 16; ++i) {
            double q2 = fmax(1e-9, fmin(1.0 - 1e-9, p2[i]));
            double k2 = (double)data->germ2_counts[i];
            nll -= (k2 * log(q2) + (N - k2) * log(1.0 - q2));
            double q4 = fmax(1e-9, fmin(1.0 - 1e-9, p4[i]));
            double k4 = (double)data->germ4_counts[i];
            nll -= (k4 * log(q4) + (N - k4) * log(1.0 - q4));
        }
    }
    return nll;
}

int moonlab_gst_reconstruct_from_counts(const moonlab_gst_counts_dataset_t* data,
                                        const double _Complex U_ideal[4],
                                        moonlab_gst_mle_result_t* out) {
    if (!data || !U_ideal || !out || data->shots_per_circuit == 0u) return -1;
    double inv_n = 1.0 / (double)data->shots_per_circuit;
    double g_id[16], g_gate[16];
    for (int i = 0; i < 16; ++i) {
        g_id[i]   = (double)data->id_counts[i] * inv_n;
        g_gate[i] = (double)data->gate_counts[i] * inv_n;
    }

    /* 1) LGST initial estimate strictly from empirical probabilities */
    double R[16];
    if (moonlab_gst_lgst_from_probs(g_id, g_gate, R) != 0) {
        /* Fallback to ideal starting point only if empirical Gram matrix is singular */
        gst_compute_unitary_ptm(U_ideal, 0.0, R);
    }
    double min_eig = 0.0;
    project_ptm_cptp(R, &min_eig);

    /* 2) Projected CPTP-Constrained MLE via gradient descent on negative log-likelihood */
    double nll = gst_eval_nll(data, R);
    double lr = 0.5 / (double)data->shots_per_circuit;
    double grad[16], R_try[16];
    for (int iter = 0; iter < 60; ++iter) {
        memset(grad, 0, sizeof(grad));
        const double eps = 1e-6;
        for (int idx = 4; idx < 16; ++idx) {
            double orig = R[idx];
            R[idx] = orig + eps;
            double fp = gst_eval_nll(data, R);
            R[idx] = orig - eps;
            double fm = gst_eval_nll(data, R);
            R[idx] = orig;
            grad[idx] = (fp - fm) / (2.0 * eps);
        }
        double gnorm2 = 0.0;
        for (int idx = 4; idx < 16; ++idx) gnorm2 += grad[idx] * grad[idx];
        if (sqrt(gnorm2) < 1e-7) break;

        bool improved = false;
        double step = lr;
        for (int ls = 0; ls < 10; ++ls) {
            memcpy(R_try, R, sizeof(R_try));
            for (int idx = 4; idx < 16; ++idx) R_try[idx] -= step * grad[idx];
            double tmp_eig = 0.0;
            project_ptm_cptp(R_try, &tmp_eig);
            double nll_try = gst_eval_nll(data, R_try);
            if (nll_try < nll - 1e-12) {
                memcpy(R, R_try, sizeof(R));
                nll = nll_try;
                min_eig = tmp_eig;
                lr = step * 1.3;
                improved = true;
                break;
            }
            step *= 0.5;
        }
        if (!improved) break;
    }

    /* 3) Compare CPTP PTM against ideal target gate via entanglement fidelity & Choi trace distance */
    double R_id[16];
    gst_compute_unitary_ptm(U_ideal, 0.0, R_id);
    double tr_fid = 0.0;
    for (int i = 0; i < 16; ++i) tr_fid += R_id[i] * R[i];

    double _Complex choi_est[16], choi_id[16], diff[16];
    ptm_to_choi(R, choi_est);
    ptm_to_choi(R_id, choi_id);
    for (int i = 0; i < 16; ++i) diff[i] = choi_est[i] - choi_id[i];
    double dev[4];
    fl_zheev(4u, diff, dev, NULL);
    double tr_dist = 0.0;
    for (int k = 0; k < 4; ++k) tr_dist += fabs(dev[k]);

    double tp_v = fabs(R[0] - 1.0);
    for (int j = 1; j < 4; ++j) if (fabs(R[j]) > tp_v) tp_v = fabs(R[j]);

    memcpy(out->ptm, R, 16u * sizeof(double));
    out->min_choi_eigenvalue = min_eig;
    out->tp_violation = tp_v;
    out->entanglement_fidelity = 0.25 * tr_fid;
    out->diamond_lower_bound = 0.5 * tr_dist;
    out->diamond_upper_bound = fmin(2.0, 2.0 * tr_dist);
    out->neg_log_likelihood = nll;
    return 0;
}

/* =========================================================================
 * 3. Real Quantum PDE Solvers (Crank-Nicolson, Split-Step Schrodinger, Burgers)
 * ========================================================================= */

/* Solve periodic cyclic tridiagonal system (diag=b, upper=c, lower=a, corners a0 and c_{n-1})
 * via Sherman-Morrison + Thomas algorithm in O(n)! */
static int solve_cyclic_tridiag(size_t n, double a, double b, double c,
                                const double* rhs, double* x_out) {
    double* diag = (double*)malloc(n * sizeof(double));
    double* u = (double*)calloc(n, sizeof(double));
    double* y = (double*)malloc(n * sizeof(double));
    double* z = (double*)malloc(n * sizeof(double));
    double* cp = (double*)malloc(n * sizeof(double));
    double* dp1 = (double*)malloc(n * sizeof(double));
    double* dp2 = (double*)malloc(n * sizeof(double));
    if (!diag || !u || !y || !z || !cp || !dp1 || !dp2) {
        free(diag); free(u); free(y); free(z); free(cp); free(dp1); free(dp2);
        return -1;
    }

    double gamma = -b;
    if (fabs(gamma) < 1e-12) gamma = 1.0;
    for (size_t i = 0; i < n; ++i) diag[i] = b;
    diag[0] -= gamma;
    diag[n - 1u] -= (a * c) / gamma;
    u[0] = gamma;
    u[n - 1u] = c;

    /* Solve M * y = rhs and M * z = u simultaneously via Thomas algorithm */
    cp[0] = c / diag[0];
    dp1[0] = rhs[0] / diag[0];
    dp2[0] = u[0] / diag[0];
    for (size_t i = 1u; i < n; ++i) {
        double m = diag[i] - a * cp[i - 1u];
        cp[i] = c / m;
        dp1[i] = (rhs[i] - a * dp1[i - 1u]) / m;
        dp2[i] = (u[i] - a * dp2[i - 1u]) / m;
    }
    y[n - 1u] = dp1[n - 1u];
    z[n - 1u] = dp2[n - 1u];
    for (size_t i = n - 1u; i-- > 0;) {
        y[i] = dp1[i] - cp[i] * y[i + 1u];
        z[i] = dp2[i] - cp[i] * z[i + 1u];
    }

    /* v = (1, 0, ..., 0, a / gamma) */
    double vy = y[0] + (a / gamma) * y[n - 1u];
    double vz = z[0] + (a / gamma) * z[n - 1u];
    double fac = vy / (1.0 + vz);
    for (size_t i = 0; i < n; ++i) x_out[i] = y[i] - fac * z[i];

    free(diag); free(u); free(y); free(z); free(cp); free(dp1); free(dp2);
    return 0;
}

int moonlab_pde_crank_nicolson_advdiff(size_t nx, double L, double vel_c, double diff_D,
                                       double t_end, size_t n_steps,
                                       const double* u_init, double* u_out) {
    if (nx < 4u || L <= 0.0 || diff_D < 0.0 || t_end < 0.0 || n_steps == 0u || !u_init || !u_out) {
        return -1;
    }
    double dx = L / (double)nx;
    double dt = t_end / (double)n_steps;
    double r_diff = 0.5 * diff_D * dt / (dx * dx);
    double r_adv  = 0.25 * vel_c * dt / dx;

    /* LHS tridiagonal: a_L u_{j-1}^{n+1} + b_L u_j^{n+1} + c_L u_{j+1}^{n+1}
     * RHS tridiagonal: a_R u_{j-1}^n     + b_R u_j^n     + c_R u_{j+1}^n */
    double a_L = -r_diff - r_adv;
    double b_L = 1.0 + 2.0 * r_diff;
    double c_L = -r_diff + r_adv;

    double a_R = r_diff + r_adv;
    double b_R = 1.0 - 2.0 * r_diff;
    double c_R = r_diff - r_adv;

    double* cur = (double*)malloc(nx * sizeof(double));
    double* rhs = (double*)malloc(nx * sizeof(double));
    if (!cur || !rhs) { free(cur); free(rhs); return -1; }
    memcpy(cur, u_init, nx * sizeof(double));

    for (size_t st = 0; st < n_steps; ++st) {
        for (size_t j = 0; j < nx; ++j) {
            size_t jm = (j == 0u) ? (nx - 1u) : (j - 1u);
            size_t jp = (j + 1u == nx) ? 0u : (j + 1u);
            rhs[j] = a_R * cur[jm] + b_R * cur[j] + c_R * cur[jp];
        }
        if (solve_cyclic_tridiag(nx, a_L, b_L, c_L, rhs, cur) != 0) {
            free(cur); free(rhs);
            return -1;
        }
    }
    memcpy(u_out, cur, nx * sizeof(double));
    free(cur); free(rhs);
    return 0;
}

/* Exact DFT / IDFT for Split-Step Fourier Schrodinger solver */
static void dft_1d(size_t n, const double _Complex* in, double _Complex* out, int dir) {
    double scale = (dir > 0) ? (1.0 / (double)n) : 1.0;
    double sign = (dir > 0) ? 1.0 : -1.0;
    for (size_t k = 0; k < n; ++k) {
        double _Complex s = 0.0;
        for (size_t j = 0; j < n; ++j) {
            double ang = sign * 2.0 * M_PI * (double)(k * j) / (double)n;
            s += in[j] * (cos(ang) + I * sin(ang));
        }
        out[k] = s * scale;
    }
}

int moonlab_pde_splitstep_schrodinger(size_t nx, double L, const double* V_x,
                                      double t_end, size_t n_steps,
                                      const double _Complex* psi_init,
                                      double _Complex* psi_out) {
    if (nx < 4u || L <= 0.0 || t_end < 0.0 || n_steps == 0u || !psi_init || !psi_out) return -1;
    double dt = t_end / (double)n_steps;

    double _Complex* psi = (double _Complex*)malloc(nx * sizeof(double _Complex));
    double _Complex* psi_k = (double _Complex*)malloc(nx * sizeof(double _Complex));
    double _Complex* phase_v_half = (double _Complex*)malloc(nx * sizeof(double _Complex));
    double _Complex* phase_k = (double _Complex*)malloc(nx * sizeof(double _Complex));
    if (!psi || !psi_k || !phase_v_half || !phase_k) {
        free(psi); free(psi_k); free(phase_v_half); free(phase_k);
        return -1;
    }
    memcpy(psi, psi_init, nx * sizeof(double _Complex));

    for (size_t j = 0; j < nx; ++j) {
        double vj = V_x ? V_x[j] : 0.0;
        phase_v_half[j] = cexp(-0.5 * I * vj * dt);
        int m = (j <= nx / 2u) ? (int)j : ((int)j - (int)nx);
        double kj = (2.0 * M_PI * (double)m) / L;
        phase_k[j] = cexp(-0.5 * I * kj * kj * dt);
    }

    /* Strang splitting: exp(-i V dt/2) * F^{-1} exp(-i k^2 dt / 2) F * exp(-i V dt/2) */
    for (size_t st = 0; st < n_steps; ++st) {
        for (size_t j = 0; j < nx; ++j) psi[j] *= phase_v_half[j];
        dft_1d(nx, psi, psi_k, -1);
        for (size_t k = 0; k < nx; ++k) psi_k[k] *= phase_k[k];
        dft_1d(nx, psi_k, psi, +1);
        for (size_t j = 0; j < nx; ++j) psi[j] *= phase_v_half[j];
    }

    memcpy(psi_out, psi, nx * sizeof(double _Complex));
    free(psi); free(psi_k); free(phase_v_half); free(phase_k);
    return 0;
}

static void burgers_rhs(size_t nx, double dx, double nu, const double* u, double* dudt) {
    double inv_2dx = 1.0 / (2.0 * dx);
    double inv_dx2 = 1.0 / (dx * dx);
    for (size_t j = 0; j < nx; ++j) {
        size_t jm = (j == 0u) ? (nx - 1u) : (j - 1u);
        size_t jp = (j + 1u == nx) ? 0u : (j + 1u);
        /* Conservative flux form: -d/dx(u^2 / 2) + nu * d^2u/dx^2 */
        double flux_diff = 0.5 * (u[jp] * u[jp] - u[jm] * u[jm]) * inv_2dx;
        double visc = nu * (u[jp] - 2.0 * u[j] + u[jm]) * inv_dx2;
        dudt[j] = -flux_diff + visc;
    }
}

int moonlab_pde_viscous_burgers_1d(size_t nx, double L, double nu,
                                   double t_end, size_t n_steps,
                                   const double* u_init, double* u_out) {
    if (nx < 4u || L <= 0.0 || nu < 0.0 || t_end < 0.0 || n_steps == 0u || !u_init || !u_out) return -1;
    double dx = L / (double)nx;
    double dt = t_end / (double)n_steps;
    double* u = (double*)malloc(nx * sizeof(double));
    double* k1 = (double*)malloc(nx * sizeof(double));
    double* k2 = (double*)malloc(nx * sizeof(double));
    double* k3 = (double*)malloc(nx * sizeof(double));
    double* k4 = (double*)malloc(nx * sizeof(double));
    double* tmp = (double*)malloc(nx * sizeof(double));
    if (!u || !k1 || !k2 || !k3 || !k4 || !tmp) {
        free(u); free(k1); free(k2); free(k3); free(k4); free(tmp);
        return -1;
    }
    memcpy(u, u_init, nx * sizeof(double));
    for (size_t st = 0; st < n_steps; ++st) {
        burgers_rhs(nx, dx, nu, u, k1);
        for (size_t j = 0; j < nx; ++j) tmp[j] = u[j] + 0.5 * dt * k1[j];
        burgers_rhs(nx, dx, nu, tmp, k2);
        for (size_t j = 0; j < nx; ++j) tmp[j] = u[j] + 0.5 * dt * k2[j];
        burgers_rhs(nx, dx, nu, tmp, k3);
        for (size_t j = 0; j < nx; ++j) tmp[j] = u[j] + dt * k3[j];
        burgers_rhs(nx, dx, nu, tmp, k4);
        for (size_t j = 0; j < nx; ++j) u[j] += (dt / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
    }
    memcpy(u_out, u, nx * sizeof(double));
    free(u); free(k1); free(k2); free(k3); free(k4); free(tmp);
    return 0;
}
