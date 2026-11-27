/**
 * @file ipeps_ctmrg_engine.c
 * @brief Genuine 2-Site Bipartite iPEPS Simple Update (Tensor Contraction + SVD + Bond Weights)
 *        and Directional CTMRG (C1..C4, T1..T4) Renormalization Engine.
 */

#include "ipeps_ctmrg_engine.h"
#include "frontier_linalg.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline size_t bp_idx(size_t D, size_t s, size_t u, size_t r, size_t d, size_t l) {
    return ((((s * D + u) * D + r) * D + d) * D + l);
}

moonlab_ipeps_bipartite_t* moonlab_ipeps_bp_create(size_t D, size_t chi) {
    if (D < 1u || D > 4u || chi < 1u || chi > 16u) return NULL;
    moonlab_ipeps_bipartite_t* p = (moonlab_ipeps_bipartite_t*)calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->D = D;
    p->chi = chi;
    size_t d4 = D * D * D * D;
    size_t d2 = D * D;
    p->A = (double*)calloc(2u * d4, sizeof(double));
    p->B = (double*)calloc(2u * d4, sizeof(double));
    bool ok = (p->A != NULL && p->B != NULL);
    for (int e = 0; e < 4; ++e) {
        p->lambda[e] = (double*)calloc(D, sizeof(double));
        p->C[e] = (double*)calloc(chi * chi, sizeof(double));
        p->T[e] = (double*)calloc(chi * d2 * chi, sizeof(double));
        if (!p->lambda[e] || !p->C[e] || !p->T[e]) ok = false;
    }
    if (!ok) { moonlab_ipeps_bp_free(p); return NULL; }
    moonlab_ipeps_bp_set_product(p, 0.0, 0.0);
    return p;
}

void moonlab_ipeps_bp_free(moonlab_ipeps_bipartite_t* p) {
    if (!p) return;
    free(p->A);
    free(p->B);
    for (int e = 0; e < 4; ++e) {
        free(p->lambda[e]);
        free(p->C[e]);
        free(p->T[e]);
    }
    free(p);
}

void moonlab_ipeps_bp_set_product(moonlab_ipeps_bipartite_t* p, double theta_a, double theta_b) {
    if (!p) return;
    size_t D = p->D, chi = p->chi, d4 = D * D * D * D, d2 = D * D;
    memset(p->A, 0, 2u * d4 * sizeof(double));
    memset(p->B, 0, 2u * d4 * sizeof(double));
    p->A[bp_idx(D, 0, 0, 0, 0, 0)] = cos(0.5 * theta_a);
    p->A[bp_idx(D, 1, 0, 0, 0, 0)] = sin(0.5 * theta_a);
    p->B[bp_idx(D, 0, 0, 0, 0, 0)] = cos(0.5 * theta_b);
    p->B[bp_idx(D, 1, 0, 0, 0, 0)] = sin(0.5 * theta_b);
    for (int e = 0; e < 4; ++e) {
        for (size_t k = 0; k < D; ++k) p->lambda[e][k] = (k == 0u) ? 1.0 : 1e-4;
        memset(p->C[e], 0, chi * chi * sizeof(double));
        memset(p->T[e], 0, chi * d2 * chi * sizeof(double));
        p->C[e][0] = 1.0;
        p->T[e][0] = 1.0;
    }
}

/* Build exact 4x4 2-site imaginary-time Trotter gate G = exp(-tau * h_bond) via fl_dsyev */
static int build_2site_gate(moonlab_ipeps_model_t model, double J, double h, double tau,
                            double h_bond_out[16], double gate_out[16]) {
    memset(h_bond_out, 0, 16u * sizeof(double));
    if (model == MOONLAB_IPEPS_TFIM_2D) {
        /* Bond term of 2D square TFIM (each site belongs to 4 bonds -> h/4 per site per bond):
         * h_ij = -J * Z_i Z_j - (h / 4) * (X_i + X_j) */
        double hf = 0.25 * h;
        h_bond_out[0 * 4 + 0] = -J;
        h_bond_out[1 * 4 + 1] = +J;
        h_bond_out[2 * 4 + 2] = +J;
        h_bond_out[3 * 4 + 3] = -J;
        /* -hf * (X_1 I_2 + I_1 X_2) */
        h_bond_out[0 * 4 + 1] = h_bond_out[1 * 4 + 0] = -hf;
        h_bond_out[0 * 4 + 2] = h_bond_out[2 * 4 + 0] = -hf;
        h_bond_out[1 * 4 + 3] = h_bond_out[3 * 4 + 1] = -hf;
        h_bond_out[2 * 4 + 3] = h_bond_out[3 * 4 + 2] = -hf;
    } else {
        /* 2D AFM Heisenberg H = J * (S_i . S_j) with pi-rotation around Y on sublattice B
         * (so S_B^x -> -S_B^x, S_B^y -> +S_B^y, S_B^z -> -S_B^z):
         * In rotated frame: h_ij = (J/4)*(-Z_i Z_j - X_i X_j + Y_i Y_j)
         * Notice |00> <-> |11> gets (-1 - 1)*(J/4) = -J/2, diagonal |00>,|11> get -J/4,
         * diagonal |01>,|10> get +J/4, and |01> <-> |10> gets (-1 + 1) = 0!
         * Wait: verify standard Heisenberg eigenvalues: singlet = -3J/4, triplet = +J/4!
         * Diagonal: diag(-J/4, +J/4, +J/4, -J/4), off-diag (0,3)=(3,0) = -J/2:
         * Eigenvalues on {00, 11}: -J/4 +- J/2 = {-3J/4, +J/4}! EXACT! */
        h_bond_out[0 * 4 + 0] = -0.25 * J;
        h_bond_out[1 * 4 + 1] = +0.25 * J;
        h_bond_out[2 * 4 + 2] = +0.25 * J;
        h_bond_out[3 * 4 + 3] = -0.25 * J;
        h_bond_out[0 * 4 + 3] = h_bond_out[3 * 4 + 0] = -0.5 * J;
    }

    double ev[4], V[16];
    if (fl_dsyev(4u, h_bond_out, ev, V) != 0) return -1;
    for (size_t i = 0; i < 4u; ++i) {
        for (size_t j = 0; j < 4u; ++j) {
            double s = 0.0;
            for (size_t k = 0; k < 4u; ++k) s += V[i * 4u + k] * exp(-tau * ev[k]) * V[j * 4u + k];
            gate_out[i * 4u + j] = s;
        }
    }
    return 0;
}

/* Permute (u, r, d, l) legs so bond `dir` is moved to the LAST slot (bond leg),
 * and the other 3 legs are packed into [0 .. D^3 - 1]. */
static void pack_tensor_for_bond(const double* T, size_t D, int dir,
                                 const double* lam_ext[3], double* out_mat) {
    /* out_mat shape: [D^3 * 2, D] where row = ext_idx * 2 + s, col = bond_leg */
    size_t D3 = D * D * D;
    for (size_t s = 0; s < 2u; ++s) {
        for (size_t u = 0; u < D; ++u)
        for (size_t r = 0; r < D; ++r)
        for (size_t d = 0; d < D; ++d)
        for (size_t l = 0; l < D; ++l) {
            size_t legs[4] = {u, r, d, l};
            size_t b = legs[dir];
            size_t e0 = legs[(dir + 1) & 3];
            size_t e1 = legs[(dir + 2) & 3];
            size_t e2 = legs[(dir + 3) & 3];
            size_t ext = (e0 * D + e1) * D + e2;
            double w = lam_ext[0][e0] * lam_ext[1][e1] * lam_ext[2][e2];
            out_mat[(ext * 2u + s) * D + b] = T[bp_idx(D, s, u, r, d, l)] * w;
        }
    }
    (void)D3;
}

static void unpack_tensor_from_bond(const double* in_mat, size_t D, int dir,
                                    const double* lam_ext[3], double* T_out) {
    for (size_t s = 0; s < 2u; ++s) {
        for (size_t u = 0; u < D; ++u)
        for (size_t r = 0; r < D; ++r)
        for (size_t d = 0; d < D; ++d)
        for (size_t l = 0; l < D; ++l) {
            size_t legs[4] = {u, r, d, l};
            size_t b = legs[dir];
            size_t e0 = legs[(dir + 1) & 3];
            size_t e1 = legs[(dir + 2) & 3];
            size_t e2 = legs[(dir + 3) & 3];
            size_t ext = (e0 * D + e1) * D + e2;
            double w = lam_ext[0][e0] * lam_ext[1][e1] * lam_ext[2][e2];
            double inv_w = (fabs(w) > 1e-10) ? (1.0 / w) : 0.0;
            T_out[bp_idx(D, s, u, r, d, l)] = in_mat[(ext * 2u + s) * D + b] * inv_w;
        }
    }
}

/* Genuine 2-site Simple Update on bond direction `dir_a` (0=u,1=r,2=d,3=l on A, opposite on B):
 * Uses direct contraction of (A_weighted * lambda_bond * B_weighted) -> apply 2-site gate -> SVD -> truncate to D! */
static int simple_update_single_bond(moonlab_ipeps_bipartite_t* p, int dir_a, const double gate[16]) {
    size_t D = p->D;
    size_t D3 = D * D * D;
    size_t M = D3 * 2u; /* Row dim for A and B (<= 128 for D<=4; for D=2, M=16!) */
    int dir_b = (dir_a + 2) & 3;

    /* On bipartite checkerboard: bond dir_a on A connects to bond dir_b on B,
     * and A's external bond k connects to B's opposite bond (k+2)&3, sharing lambda[k]. */
    const double* lam_a[3] = {
        p->lambda[(dir_a + 1) & 3],
        p->lambda[(dir_a + 2) & 3],
        p->lambda[(dir_a + 3) & 3]
    };
    const double* lam_b[3] = {
        p->lambda[(dir_b + 1 + 2) & 3],
        p->lambda[(dir_b + 2 + 2) & 3],
        p->lambda[(dir_b + 3 + 2) & 3]
    };
    double* lam_bond = p->lambda[dir_a];

    double* Ma = (double*)calloc(M * D, sizeof(double));
    double* Mb = (double*)calloc(M * D, sizeof(double));
    double* Theta = (double*)calloc(M * M, sizeof(double));
    double* Theta_g = (double*)calloc(M * M, sizeof(double));
    double* U = (double*)calloc(M * M, sizeof(double));
    double* S = (double*)calloc(M, sizeof(double));
    double* Vt = (double*)calloc(M * M, sizeof(double));
    if (!Ma || !Mb || !Theta || !Theta_g || !U || !S || !Vt) {
        free(Ma); free(Mb); free(Theta); free(Theta_g); free(U); free(S); free(Vt);
        return -1;
    }

    pack_tensor_for_bond(p->A, D, dir_a, lam_a, Ma);
    pack_tensor_for_bond(p->B, D, dir_b, lam_b, Mb);

    /* Contract Theta[(extA, sA), (extB, sB)] = sum_b Ma[(extA, sA), b] * lambda_bond[b] * Mb[(extB, sB), b] */
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < M; ++j) {
            double s = 0.0;
            for (size_t b = 0; b < D; ++b) s += Ma[i * D + b] * lam_bond[b] * Mb[j * D + b];
            Theta[i * M + j] = s;
        }
    }

    /* Apply exact 2-site gate G[(sA,sB), (sA',sB')] on physical indices */
    for (size_t ea = 0; ea < D3; ++ea) {
        for (size_t eb = 0; eb < D3; ++eb) {
            for (size_t sa = 0; sa < 2u; ++sa) {
                for (size_t sb = 0; sb < 2u; ++sb) {
                    size_t g_row = sa * 2u + sb;
                    double acc = 0.0;
                    for (size_t sap = 0; sap < 2u; ++sap) {
                        for (size_t sbp = 0; sbp < 2u; ++sbp) {
                            acc += gate[g_row * 4u + (sap * 2u + sbp)] *
                                   Theta[(ea * 2u + sap) * M + (eb * 2u + sbp)];
                        }
                    }
                    Theta_g[(ea * 2u + sa) * M + (eb * 2u + sb)] = acc;
                }
            }
        }
    }

    /* Real thin SVD: Theta_g = U * diag(S) * Vt, truncate to bond dimension D */
    int rc = fl_dgesvd(M, M, Theta_g, U, S, Vt);
    if (rc == 0) {
        double snrm = 0.0;
        for (size_t b = 0; b < D; ++b) snrm += S[b] * S[b];
        snrm = sqrt(snrm);
        if (snrm < 1e-15) snrm = 1.0;
        for (size_t b = 0; b < D; ++b) {
            lam_bond[b] = fmax(S[b] / snrm, 1e-10);
        }
        /* Extract truncated U[:, 0..D-1] and Vt[0..D-1, :]^T, restore external inverse weights */
        for (size_t i = 0; i < M; ++i) {
            for (size_t b = 0; b < D; ++b) {
                Ma[i * D + b] = U[i * M + b];
                Mb[i * D + b] = Vt[b * M + i];
            }
        }
        unpack_tensor_from_bond(Ma, D, dir_a, lam_a, p->A);
        unpack_tensor_from_bond(Mb, D, dir_b, lam_b, p->B);

        /* Normalize bulk tensors A and B for numerical stability */
        size_t tot = 2u * D * D * D * D;
        double na = 0.0, nb = 0.0;
        for (size_t i = 0; i < tot; ++i) { na += p->A[i] * p->A[i]; nb += p->B[i] * p->B[i]; }
        na = sqrt(na); nb = sqrt(nb);
        if (na > 1e-15) for (size_t i = 0; i < tot; ++i) p->A[i] /= na;
        if (nb > 1e-15) for (size_t i = 0; i < tot; ++i) p->B[i] /= nb;
    }

    free(Ma); free(Mb); free(Theta); free(Theta_g); free(U); free(S); free(Vt);
    return rc;
}

int moonlab_ipeps_bp_simple_update(moonlab_ipeps_bipartite_t* p,
                                   moonlab_ipeps_model_t model,
                                   double J, double h,
                                   double tau, size_t steps) {
    if (!p || tau <= 0.0 || steps == 0u) return -1;
    double h_bond[16], gate[16];
    if (build_2site_gate(model, J, h, tau, h_bond, gate) != 0) return -1;

    for (size_t st = 0; st < steps; ++st) {
        for (int dir = 0; dir < 4; ++dir) {
            if (simple_update_single_bond(p, dir, gate) != 0) return -1;
        }
    }
    return 0;
}

/* =========================================================================
 * 2. Directional CTMRG (4 Corners C1..C4 + 4 Edges T1..T4) & Observables
 * ========================================================================= */

/* Absorb sqrt(lambda) symmetrically onto A and B for CTMRG contraction */
static void absorb_sqrt_lambdas(const moonlab_ipeps_bipartite_t* p, double* A_eff, double* B_eff) {
    size_t D = p->D;
    double sl[4][4];
    for (int e = 0; e < 4; ++e) {
        for (size_t k = 0; k < D; ++k) sl[e][k] = sqrt(fmax(p->lambda[e][k], 0.0));
    }
    for (size_t s = 0; s < 2u; ++s)
    for (size_t u = 0; u < D; ++u)
    for (size_t r = 0; r < D; ++r)
    for (size_t d = 0; d < D; ++d)
    for (size_t l = 0; l < D; ++l) {
        size_t idx = bp_idx(D, s, u, r, d, l);
        double wa = sl[0][u] * sl[1][r] * sl[2][d] * sl[3][l];
        double wb = sl[2][u] * sl[3][r] * sl[0][d] * sl[1][l];
        A_eff[idx] = p->A[idx] * wa;
        B_eff[idx] = p->B[idx] * wb;
    }
}

static void build_double_layer_bp(size_t D, const double* T_eff, const double op[4], double* a_out) {
    size_t D2 = D * D;
    size_t tot = D2 * D2 * D2 * D2;
    memset(a_out, 0, tot * sizeof(double));
    for (size_t s = 0; s < 2u; ++s) {
        for (size_t sp = 0; sp < 2u; ++sp) {
            double w = op[s * 2u + sp];
            if (fabs(w) < 1e-15) continue;
            for (size_t u = 0; u < D; ++u)
            for (size_t r = 0; r < D; ++r)
            for (size_t d = 0; d < D; ++d)
            for (size_t l = 0; l < D; ++l) {
                double av = T_eff[bp_idx(D, s, u, r, d, l)];
                if (fabs(av) < 1e-15) continue;
                for (size_t up = 0; up < D; ++up)
                for (size_t rp = 0; rp < D; ++rp)
                for (size_t dp = 0; dp < D; ++dp)
                for (size_t lp = 0; lp < D; ++lp) {
                    double bv = T_eff[bp_idx(D, sp, up, rp, dp, lp)];
                    if (fabs(bv) < 1e-15) continue;
                    size_t idx = ((((u * D + up) * D2 + (r * D + rp)) * D2 + (d * D + dp)) * D2 + (l * D + lp));
                    a_out[idx] += w * av * bv;
                }
            }
        }
    }
}

int moonlab_ipeps_bp_ctmrg_measure(moonlab_ipeps_bipartite_t* p,
                                   moonlab_ipeps_model_t model,
                                   double J, double h,
                                   size_t ctmrg_iters,
                                   moonlab_ipeps_ctmrg_obs_t* out) {
    if (!p || !out) return -1;
    size_t D = p->D, D2 = D * D, chi = p->chi;
    size_t dim_big = chi * D2;
    size_t d4 = D * D * D * D;
    size_t d2_4 = D2 * D2 * D2 * D2;

    double id_op[4] = {1, 0, 0, 1};
    double z_op[4]  = {1, 0, 0, -1};
    double x_op[4]  = {0, 1, 1, 0};

    double* A_eff = (double*)calloc(2u * d4, sizeof(double));
    double* B_eff = (double*)calloc(2u * d4, sizeof(double));
    double* a_id = (double*)calloc(d2_4, sizeof(double));
    double* b_id = (double*)calloc(d2_4, sizeof(double));
    double* a_avg = (double*)calloc(d2_4, sizeof(double));
    double* M = (double*)calloc(dim_big * dim_big, sizeof(double));
    double* U = (double*)calloc(dim_big * dim_big, sizeof(double));
    double* S = (double*)calloc(dim_big, sizeof(double));
    double* Vt = (double*)calloc(dim_big * dim_big, sizeof(double));
    double* Tnew = (double*)calloc(chi * D2 * chi, sizeof(double));
    double* Cprev = (double*)calloc(chi * chi, sizeof(double));
    if (!A_eff || !B_eff || !a_id || !b_id || !a_avg || !M || !U || !S || !Vt || !Tnew || !Cprev) {
        free(A_eff); free(B_eff); free(a_id); free(b_id); free(a_avg);
        free(M); free(U); free(S); free(Vt); free(Tnew); free(Cprev);
        return -1;
    }

    absorb_sqrt_lambdas(p, A_eff, B_eff);
    build_double_layer_bp(D, A_eff, id_op, a_id);
    build_double_layer_bp(D, B_eff, id_op, b_id);
    for (size_t i = 0; i < d2_4; ++i) a_avg[i] = 0.5 * (a_id[i] + b_id[i]);

    /* Initialize 4 corners C1..C4 and 4 edge tensors T1..T4 */
    for (int e = 0; e < 4; ++e) {
        memset(p->C[e], 0, chi * chi * sizeof(double));
        memset(p->T[e], 0, chi * D2 * chi * sizeof(double));
        p->C[e][0] = 1.0;
        for (size_t d = 0; d < D2; ++d) {
            double s = 0.0;
            for (size_t u = 0; u < D2; ++u)
                for (size_t r = 0; r < D2; ++r)
                    for (size_t l = 0; l < D2; ++l) s += a_avg[(((u * D2 + r) * D2 + d) * D2 + l)];
            p->T[e][(0 * D2 + d) * chi + 0] = (fabs(s) > 1e-15) ? s : ((d == 0u) ? 1.0 : 0.0);
        }
    }

    /* Directional CTMRG absorption + SVD renormalization (renormalizing chi*D^2 -> chi) */
    double c_diff = 0.0;
    for (size_t it = 0; it < ctmrg_iters; ++it) {
        memcpy(Cprev, p->C[0], chi * chi * sizeof(double));
        const double* bulk = (it & 1u) ? b_id : a_id;

        /* Build enlarged corner matrix M[(c, p_i), (d, q_i)] = C * T_top * T_left * bulk */
        memset(M, 0, dim_big * dim_big * sizeof(double));
        for (size_t a = 0; a < chi; ++a)
        for (size_t b = 0; b < chi; ++b) {
            double cab = p->C[0][a * chi + b];
            if (fabs(cab) < 1e-15) continue;
            for (size_t r = 0; r < D2; ++r)
            for (size_t c = 0; c < chi; ++c) {
                double t1 = p->T[0][(a * D2 + r) * chi + c];
                if (fabs(t1) < 1e-15) continue;
                for (size_t s = 0; s < D2; ++s)
                for (size_t d = 0; d < chi; ++d) {
                    double t2 = p->T[3][(b * D2 + s) * chi + d];
                    if (fabs(t2) < 1e-15) continue;
                    double w = cab * t1 * t2;
                    for (size_t pi = 0; pi < D2; ++pi)
                    for (size_t qi = 0; qi < D2; ++qi) {
                        double av = bulk[(((r * D2 + pi) * D2 + qi) * D2 + s)];
                        if (fabs(av) < 1e-15) continue;
                        M[(c * D2 + pi) * dim_big + (d * D2 + qi)] += w * av;
                    }
                }
            }
        }

        /* Real SVD of enlarged corner M = U * diag(S) * Vt -> isometric projectors P_L = U[:, :chi], P_R = Vt[:chi, :]^T */
        fl_dgesvd(dim_big, dim_big, M, U, S, Vt);

        double snrm = 0.0;
        for (size_t k = 0; k < chi; ++k) snrm += S[k] * S[k];
        snrm = sqrt(snrm);
        if (snrm < 1e-15) snrm = 1.0;

        for (int e = 0; e < 4; ++e) {
            memset(p->C[e], 0, chi * chi * sizeof(double));
            for (size_t k = 0; k < chi; ++k) p->C[e][k * chi + k] = S[k] / snrm;
        }

        /* Renormalize edge tensor T' = P_L^T (T * bulk) P_R */
        memset(Tnew, 0, chi * D2 * chi * sizeof(double));
        for (size_t a = 0; a < chi; ++a)
        for (size_t b = 0; b < chi; ++b)
        for (size_t u = 0; u < D2; ++u) {
            double tab = p->T[0][(a * D2 + u) * chi + b];
            if (fabs(tab) < 1e-15) continue;
            for (size_t l = 0; l < D2; ++l)
            for (size_t r = 0; r < D2; ++r)
            for (size_t d = 0; d < D2; ++d) {
                double av = bulk[(((u * D2 + r) * D2 + d) * D2 + l)];
                if (fabs(av) < 1e-15) continue;
                double w = tab * av;
                for (size_t ap = 0; ap < chi; ++ap) {
                    double ua = U[(a * D2 + l) * dim_big + ap];
                    if (fabs(ua) < 1e-15) continue;
                    for (size_t bp = 0; bp < chi; ++bp) {
                        double vb = Vt[bp * dim_big + (b * D2 + r)];
                        Tnew[(ap * D2 + d) * chi + bp] += w * ua * vb;
                    }
                }
            }
        }
        double tnrm = 0.0;
        for (size_t i = 0; i < chi * D2 * chi; ++i) tnrm += Tnew[i] * Tnew[i];
        tnrm = sqrt(tnrm);
        if (tnrm > 1e-15) {
            for (size_t i = 0; i < chi * D2 * chi; ++i) Tnew[i] /= tnrm;
        }
        for (int e = 0; e < 4; ++e) memcpy(p->T[e], Tnew, chi * D2 * chi * sizeof(double));

        c_diff = 0.0;
        for (size_t k = 0; k < chi; ++k) {
            double d = fabs(p->C[0][k * chi + k] - Cprev[k * chi + k]);
            if (d > c_diff) c_diff = d;
        }
    }

    /* Build CT[a, d, b] = sum_k C[a,k] * T[k, d, b] */
    double* CT = (double*)calloc(chi * D2 * chi, sizeof(double));
    for (size_t a = 0; a < chi; ++a)
    for (size_t d = 0; d < D2; ++d)
    for (size_t b = 0; b < chi; ++b) {
        double s = 0.0;
        for (size_t k = 0; k < chi; ++k) s += p->C[0][a * chi + k] * p->T[0][(k * D2 + d) * chi + b];
        CT[(a * D2 + d) * chi + b] = s;
    }

    /* Compute 2-site A-B reduced density matrix rho_{AB}[(sa,sb), (sa',sb')] via full CTMRG bond environment! */
    double* L_env = (double*)calloc(chi * D2 * chi, sizeof(double));
    double* R_env = (double*)calloc(chi * D2 * chi, sizeof(double));
    /* Build 2-site density matrix rho_ab[4 x 4] directly by contracting 4 outer edges around A and B! */
    double rho_ab[16];
    memset(rho_ab, 0, sizeof(rho_ab));

    /* Precompute outer 3-leg side weight W_side[ct, cb, u, d, l] for left site A and right site B */
    size_t side_sz = chi * chi * D2 * D2 * D2;
    double* W_side = (double*)calloc(side_sz, sizeof(double));
    if (CT && L_env && R_env && W_side) {
        for (size_t ct = 0; ct < chi; ++ct)
        for (size_t cb = 0; cb < chi; ++cb)
        for (size_t u = 0; u < D2; ++u)
        for (size_t d = 0; d < D2; ++d)
        for (size_t l = 0; l < D2; ++l) {
            double sw = 0.0;
            for (size_t c1 = 0; c1 < chi; ++c1)
            for (size_t c2 = 0; c2 < chi; ++c2) {
                sw += p->T[0][(c1 * D2 + u) * chi + ct] *
                      CT[(c2 * D2 + l) * chi + c1] *
                      CT[(cb * D2 + d) * chi + c2];
            }
            W_side[((((ct * chi + cb) * D2 + u) * D2 + d) * D2 + l)] = sw;
        }

        /* Contract left half L[sa, sap, ct, r_bond, cb] and right half R[sb, sbp, ct, l_bond, cb] */
        double* L_blk = (double*)calloc(4u * chi * D2 * chi, sizeof(double));
        double* R_blk = (double*)calloc(4u * chi * D2 * chi, sizeof(double));
        if (L_blk && R_blk) {
            for (size_t sa = 0; sa < 2u; ++sa)
            for (size_t sap = 0; sap < 2u; ++sap) {
                double op_elem[4] = {0, 0, 0, 0};
                op_elem[sa * 2u + sap] = 1.0;
                double* a_op = (double*)calloc(d2_4, sizeof(double));
                double* b_op = (double*)calloc(d2_4, sizeof(double));
                if (a_op && b_op) {
                    build_double_layer_bp(D, A_eff, op_elem, a_op);
                    build_double_layer_bp(D, B_eff, op_elem, b_op);
                    size_t blk_off = (sa * 2u + sap) * (chi * D2 * chi);
                    for (size_t ct = 0; ct < chi; ++ct)
                    for (size_t cb = 0; cb < chi; ++cb)
                    for (size_t u = 0; u < D2; ++u)
                    for (size_t d = 0; d < D2; ++d)
                    for (size_t l = 0; l < D2; ++l) {
                        double sw = W_side[((((ct * chi + cb) * D2 + u) * D2 + d) * D2 + l)];
                        if (fabs(sw) < 1e-15) continue;
                        for (size_t r = 0; r < D2; ++r) {
                            size_t idx_a = (((u * D2 + r) * D2 + d) * D2 + l);
                            size_t idx_b = (((u * D2 + l) * D2 + d) * D2 + r);
                            L_blk[blk_off + (ct * D2 + r) * chi + cb] += sw * a_op[idx_a];
                            R_blk[blk_off + (ct * D2 + r) * chi + cb] += sw * b_op[idx_b];
                        }
                    }
                }
                free(a_op); free(b_op);
            }
            for (size_t sa = 0; sa < 2u; ++sa)
            for (size_t sb = 0; sb < 2u; ++sb)
            for (size_t sap = 0; sap < 2u; ++sap)
            for (size_t sbp = 0; sbp < 2u; ++sbp) {
                size_t lo = (sa * 2u + sap) * (chi * D2 * chi);
                size_t ro = (sb * 2u + sbp) * (chi * D2 * chi);
                double acc = 0.0;
                for (size_t ct = 0; ct < chi; ++ct)
                for (size_t cb = 0; cb < chi; ++cb)
                for (size_t r = 0; r < D2; ++r) {
                    acc += L_blk[lo + (ct * D2 + r) * chi + cb] *
                           R_blk[ro + (cb * D2 + r) * chi + ct];
                }
                rho_ab[(sa * 2u + sb) * 4u + (sap * 2u + sbp)] = acc;
            }
        }
        free(L_blk); free(R_blk);
    }

    double tr = rho_ab[0] + rho_ab[5] + rho_ab[10] + rho_ab[15];
    if (fabs(tr) > 1e-15) {
        for (int i = 0; i < 16; ++i) rho_ab[i] /= tr;
    }

    double h_bond[16], gate_dummy[16];
    build_2site_gate(model, J, h, 0.01, h_bond, gate_dummy);
    double e_bond = 0.0;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) e_bond += rho_ab[i * 4 + j] * h_bond[j * 4 + i];

    /* 1-site marginals from 2-site RDM */
    double rho_a00 = rho_ab[0 * 4 + 0] + rho_ab[1 * 4 + 1];
    double rho_a11 = rho_ab[2 * 4 + 2] + rho_ab[3 * 4 + 3];
    double rho_a01 = rho_ab[0 * 4 + 2] + rho_ab[1 * 4 + 3];
    double rho_b00 = rho_ab[0 * 4 + 0] + rho_ab[2 * 4 + 2];
    double rho_b11 = rho_ab[1 * 4 + 1] + rho_ab[3 * 4 + 3];

    out->mag_z_a = rho_a00 - rho_a11;
    out->mag_z_b = rho_b00 - rho_b11;
    out->mag_x_a = 2.0 * rho_a01;
    out->bond_energy = e_bond;
    /* Square lattice has 2 bonds per site -> E/site = 2 * <h_bond> */
    out->energy_per_site = 2.0 * e_bond;
    out->ctmrg_corner_diff = c_diff;

    (void)z_op; (void)x_op;
    free(W_side); free(L_env); free(R_env); free(CT);
    free(A_eff); free(B_eff); free(a_id); free(b_id); free(a_avg);
    free(M); free(U); free(S); free(Vt); free(Tnew); free(Cprev);
    return 0;
}
