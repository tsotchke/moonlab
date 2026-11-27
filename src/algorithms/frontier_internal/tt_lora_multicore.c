/**
 * @file tt_lora_multicore.c
 * @brief Genuine Multi-Core Tensor-Train LoRA (TT-LoRA, d >= 3 cores):
 *        TT-SVD compression, matrix-free forward contraction, and exact analytic per-core backprop.
 */

#include "tt_lora_multicore.h"
#include "frontier_linalg.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static inline size_t core_size(const moonlab_tt_lora_t* tt, size_t k) {
    return tt->ranks[k] * tt->m_dims[k] * tt->n_dims[k] * tt->ranks[k + 1u];
}

void moonlab_tt_lora_free(moonlab_tt_lora_t* tt) {
    if (!tt) return;
    for (size_t k = 0; k < tt->num_cores; ++k) free(tt->cores[k]);
    free(tt);
}

moonlab_tt_lora_t* moonlab_tt_lora_create(size_t num_cores,
                                          const size_t* m_dims,
                                          const size_t* n_dims,
                                          const size_t* bond_ranks,
                                          uint64_t seed) {
    if (num_cores < 2u || num_cores > MOONLAB_TT_MAX_CORES || !m_dims || !n_dims || !bond_ranks) {
        return NULL;
    }
    moonlab_tt_lora_t* tt = (moonlab_tt_lora_t*)calloc(1, sizeof(*tt));
    if (!tt) return NULL;
    tt->num_cores = num_cores;
    tt->total_out_dim = 1u;
    tt->total_in_dim = 1u;
    tt->ranks[0] = 1u;
    tt->ranks[num_cores] = 1u;
    for (size_t k = 0; k < num_cores; ++k) {
        if (m_dims[k] == 0u || n_dims[k] == 0u) { moonlab_tt_lora_free(tt); return NULL; }
        tt->m_dims[k] = m_dims[k];
        tt->n_dims[k] = n_dims[k];
        tt->total_out_dim *= m_dims[k];
        tt->total_in_dim *= n_dims[k];
        if (k + 1u < num_cores) {
            if (bond_ranks[k] == 0u) { moonlab_tt_lora_free(tt); return NULL; }
            tt->ranks[k + 1u] = bond_ranks[k];
        }
    }

    uint64_t rng = seed ? seed : 0x7710CA2026ULL;
    for (size_t k = 0; k < num_cores; ++k) {
        size_t sz = core_size(tt, k);
        tt->cores[k] = (double*)calloc(sz, sizeof(double));
        if (!tt->cores[k]) { moonlab_tt_lora_free(tt); return NULL; }
        double scale = 1.0 / sqrt((double)(tt->ranks[k] * tt->n_dims[k] * tt->ranks[k + 1u]));
        for (size_t i = 0; i < sz; ++i) tt->cores[k][i] = scale * fl_normal01(&rng);
        tt->total_params += sz;
    }
    return tt;
}

moonlab_tt_lora_t* moonlab_tt_lora_svd_compress(size_t num_cores,
                                                const size_t* m_dims,
                                                const size_t* n_dims,
                                                const double* W_dense,
                                                size_t max_rank,
                                                double rel_tol,
                                                double* out_rel_frob_err) {
    if (num_cores < 2u || num_cores > MOONLAB_TT_MAX_CORES || !m_dims || !n_dims ||
        !W_dense || max_rank == 0u) {
        return NULL;
    }

    moonlab_tt_lora_t* tt = (moonlab_tt_lora_t*)calloc(1, sizeof(*tt));
    if (!tt) return NULL;
    tt->num_cores = num_cores;
    tt->total_out_dim = 1u;
    tt->total_in_dim = 1u;
    size_t mn_dims[MOONLAB_TT_MAX_CORES];
    size_t total_elems = 1u;
    for (size_t k = 0; k < num_cores; ++k) {
        if (m_dims[k] == 0u || n_dims[k] == 0u) { moonlab_tt_lora_free(tt); return NULL; }
        tt->m_dims[k] = m_dims[k];
        tt->n_dims[k] = n_dims[k];
        mn_dims[k] = m_dims[k] * n_dims[k];
        tt->total_out_dim *= m_dims[k];
        tt->total_in_dim *= n_dims[k];
        total_elems *= mn_dims[k];
    }
    tt->ranks[0] = 1u;
    tt->ranks[num_cores] = 1u;

    /* Permute W_dense[m_0..m_{d-1}, n_0..n_{d-1}] into TT-matrix order [(m_0,n_0), ..., (m_{d-1},n_{d-1})] */
    double* cur = (double*)calloc(total_elems, sizeof(double));
    if (!cur) { moonlab_tt_lora_free(tt); return NULL; }

    size_t m_stride[MOONLAB_TT_MAX_CORES], n_stride[MOONLAB_TT_MAX_CORES], mn_stride[MOONLAB_TT_MAX_CORES];
    m_stride[num_cores - 1u] = 1u;
    n_stride[num_cores - 1u] = 1u;
    mn_stride[num_cores - 1u] = 1u;
    for (size_t k = num_cores - 1u; k-- > 0;) {
        m_stride[k] = m_stride[k + 1u] * m_dims[k + 1u];
        n_stride[k] = n_stride[k + 1u] * n_dims[k + 1u];
        mn_stride[k] = mn_stride[k + 1u] * mn_dims[k + 1u];
    }

    double w_norm2 = 0.0;
    for (size_t r = 0; r < tt->total_out_dim; ++r) {
        for (size_t c = 0; c < tt->total_in_dim; ++c) {
            size_t tt_idx = 0u;
            size_t rr = r, cc = c;
            for (size_t k = 0; k < num_cores; ++k) {
                size_t mk = rr / m_stride[k]; rr %= m_stride[k];
                size_t nk = cc / n_stride[k]; cc %= n_stride[k];
                tt_idx += (mk * n_dims[k] + nk) * mn_stride[k];
            }
            double val = W_dense[r * tt->total_in_dim + c];
            cur[tt_idx] = val;
            w_norm2 += val * val;
        }
    }
    double delta_step = (rel_tol > 0.0 && w_norm2 > 0.0)
                            ? (rel_tol * sqrt(w_norm2) / sqrt((double)(num_cores - 1u)))
                            : 0.0;

    /* Successive TT-SVD unfoldings k = 0 .. num_cores - 2 */
    size_t rem_cols = total_elems;
    for (size_t k = 0; k + 1u < num_cores; ++k) {
        size_t r_left = tt->ranks[k];
        size_t rows = r_left * mn_dims[k];
        rem_cols /= mn_dims[k];
        size_t cols = rem_cols;
        size_t sv_k = (rows < cols) ? rows : cols;

        double* U = (double*)calloc(rows * sv_k, sizeof(double));
        double* S = (double*)calloc(sv_k, sizeof(double));
        double* Vt = (double*)calloc(sv_k * cols, sizeof(double));
        if (!U || !S || !Vt || fl_dgesvd(rows, cols, cur, U, S, Vt) != 0) {
            free(U); free(S); free(Vt); free(cur);
            moonlab_tt_lora_free(tt);
            return NULL;
        }

        /* Choose truncated rank r_next <= min(max_rank, sv_k) respecting delta_step tail energy */
        size_t r_next = (sv_k < max_rank) ? sv_k : max_rank;
        if (delta_step > 0.0) {
            double tail2 = 0.0;
            size_t keep = sv_k;
            while (keep > 1u) {
                double sk = S[keep - 1u];
                if (tail2 + sk * sk <= delta_step * delta_step) {
                    tail2 += sk * sk;
                    keep--;
                } else {
                    break;
                }
            }
            if (keep < r_next) r_next = keep;
        }
        if (r_next == 0u) r_next = 1u;
        tt->ranks[k + 1u] = r_next;

        /* Core k: U[:, 0..r_next-1] has exact layout [a][mk][nk][b] */
        tt->cores[k] = (double*)calloc(rows * r_next, sizeof(double));
        double* nxt = (double*)calloc(r_next * cols, sizeof(double));
        if (!tt->cores[k] || !nxt) {
            free(nxt); free(U); free(S); free(Vt); free(cur);
            moonlab_tt_lora_free(tt);
            return NULL;
        }
        for (size_t i = 0; i < rows; ++i) {
            for (size_t b = 0; b < r_next; ++b) tt->cores[k][i * r_next + b] = U[i * sv_k + b];
        }
        for (size_t b = 0; b < r_next; ++b) {
            double sb = S[b];
            for (size_t j = 0; j < cols; ++j) nxt[b * cols + j] = sb * Vt[b * cols + j];
        }
        tt->total_params += rows * r_next;

        free(U); free(S); free(Vt); free(cur);
        cur = nxt;
    }

    /* Final core k = num_cores - 1 */
    size_t last = num_cores - 1u;
    size_t last_sz = tt->ranks[last] * mn_dims[last];
    tt->cores[last] = cur;
    tt->total_params += last_sz;

    if (out_rel_frob_err) {
        double* Wrec = (double*)calloc(tt->total_out_dim * tt->total_in_dim, sizeof(double));
        if (Wrec && moonlab_tt_lora_to_dense(tt, Wrec) == 0) {
            double err2 = 0.0;
            for (size_t i = 0; i < tt->total_out_dim * tt->total_in_dim; ++i) {
                double d = W_dense[i] - Wrec[i];
                err2 += d * d;
            }
            *out_rel_frob_err = (w_norm2 > 1e-24) ? sqrt(err2 / w_norm2) : sqrt(err2);
        } else {
            *out_rel_frob_err = 0.0;
        }
        free(Wrec);
    }
    return tt;
}

int moonlab_tt_lora_to_dense(const moonlab_tt_lora_t* tt, double* W_out) {
    if (!tt || !W_out) return -1;
    /* Apply fast TT-vector forward to each standard basis vector e_j -> column j of W_out */
    size_t M = tt->total_out_dim, N = tt->total_in_dim;
    double* e = (double*)calloc(N, sizeof(double));
    double* y = (double*)calloc(M, sizeof(double));
    if (!e || !y) { free(e); free(y); return -1; }
    for (size_t j = 0; j < N; ++j) {
        e[j] = 1.0;
        if (moonlab_tt_lora_forward(tt, 1u, e, y) != 0) { free(e); free(y); return -1; }
        for (size_t i = 0; i < M; ++i) W_out[i * N + j] = y[i];
        e[j] = 0.0;
    }
    free(e); free(y);
    return 0;
}

int moonlab_tt_lora_forward(const moonlab_tt_lora_t* tt,
                            size_t batch_size,
                            const double* x,
                            double* y_out) {
    return moonlab_tt_lora_forward_backward(tt, batch_size, x, NULL, y_out, NULL, NULL);
}

int moonlab_tt_lora_forward_backward(const moonlab_tt_lora_t* tt,
                                     size_t batch_size,
                                     const double* x,
                                     const double* grad_y,
                                     double* y_out,
                                     double* grad_x_out,
                                     double* const* grad_cores_out) {
    if (!tt || batch_size == 0u || !x || !y_out) return -1;
    size_t d = tt->num_cores;
    size_t M = tt->total_out_dim;
    size_t N = tt->total_in_dim;

    if (grad_y && grad_cores_out) {
        for (size_t k = 0; k < d; ++k) {
            if (grad_cores_out[k]) memset(grad_cores_out[k], 0, core_size(tt, k) * sizeof(double));
        }
    }
    if (grad_y && grad_x_out) {
        memset(grad_x_out, 0, batch_size * N * sizeof(double));
    }

    /* Precompute intermediate tensor dimensions along the contraction sweep */
    size_t m_left[MOONLAB_TT_MAX_CORES + 1u];
    size_t n_right[MOONLAB_TT_MAX_CORES + 1u];
    m_left[0] = 1u;
    for (size_t k = 0; k < d; ++k) m_left[k + 1u] = m_left[k] * tt->m_dims[k];
    n_right[d] = 1u;
    for (size_t k = d; k-- > 0;) n_right[k] = n_right[k + 1u] * tt->n_dims[k];

    /* Allocate forward activation buffers T[0..d] for exact reverse-mode backprop */
    double* T[MOONLAB_TT_MAX_CORES + 1u];
    memset(T, 0, sizeof(T));
    for (size_t k = 0; k <= d; ++k) {
        size_t sz = tt->ranks[k] * m_left[k] * n_right[k];
        T[k] = (double*)calloc(sz, sizeof(double));
        if (!T[k]) {
            for (size_t j = 0; j < k; ++j) free(T[j]);
            return -1;
        }
    }

    double* dT_cur = NULL;
    double* dT_prev = NULL;
    if (grad_y) {
        size_t max_sz = 1u;
        for (size_t k = 0; k <= d; ++k) {
            size_t sz = tt->ranks[k] * m_left[k] * n_right[k];
            if (sz > max_sz) max_sz = sz;
        }
        dT_cur = (double*)calloc(max_sz, sizeof(double));
        dT_prev = (double*)calloc(max_sz, sizeof(double));
        if (!dT_cur || !dT_prev) {
            free(dT_cur); free(dT_prev);
            for (size_t k = 0; k <= d; ++k) free(T[k]);
            return -1;
        }
    }

    for (size_t b_idx = 0; b_idx < batch_size; ++b_idx) {
        /* 1) Matrix-free TT forward sweep: T[0] = x_b -> ... -> T[d] = y_b */
        memcpy(T[0], &x[b_idx * N], N * sizeof(double));
        for (size_t k = 0; k < d; ++k) {
            size_t rL = tt->ranks[k], rR = tt->ranks[k + 1u];
            size_t mk_dim = tt->m_dims[k], nk_dim = tt->n_dims[k];
            size_t ml_dim = m_left[k], nr_dim = n_right[k + 1u];
            const double* G = tt->cores[k];
            const double* Tin = T[k];
            double* Tout = T[k + 1u];
            memset(Tout, 0, rR * ml_dim * mk_dim * nr_dim * sizeof(double));

            for (size_t a = 0; a < rL; ++a) {
                for (size_t ml = 0; ml < ml_dim; ++ml) {
                    for (size_t nk = 0; nk < nk_dim; ++nk) {
                        const double* t_row = &Tin[((a * ml_dim + ml) * nk_dim + nk) * nr_dim];
                        for (size_t mk = 0; mk < mk_dim; ++mk) {
                            const double* g_row = &G[((a * mk_dim + mk) * nk_dim + nk) * rR];
                            for (size_t b = 0; b < rR; ++b) {
                                double gval = g_row[b];
                                double* o_row = &Tout[((b * ml_dim + ml) * mk_dim + mk) * nr_dim];
                                for (size_t nr = 0; nr < nr_dim; ++nr) {
                                    o_row[nr] += gval * t_row[nr];
                                }
                            }
                        }
                    }
                }
            }
        }
        memcpy(&y_out[b_idx * M], T[d], M * sizeof(double));

        /* 2) Exact reverse-mode adjoint sweep k = d-1 .. 0 */
        if (!grad_y) continue;
        memcpy(dT_cur, &grad_y[b_idx * M], M * sizeof(double));
        for (size_t k = d; k-- > 0;) {
            size_t rL = tt->ranks[k], rR = tt->ranks[k + 1u];
            size_t mk_dim = tt->m_dims[k], nk_dim = tt->n_dims[k];
            size_t ml_dim = m_left[k], nr_dim = n_right[k + 1u];
            const double* G = tt->cores[k];
            const double* Tin = T[k];
            double* dG = (grad_cores_out && grad_cores_out[k]) ? grad_cores_out[k] : NULL;
            size_t prev_sz = rL * ml_dim * nk_dim * nr_dim;
            memset(dT_prev, 0, prev_sz * sizeof(double));

            for (size_t a = 0; a < rL; ++a) {
                for (size_t ml = 0; ml < ml_dim; ++ml) {
                    for (size_t nk = 0; nk < nk_dim; ++nk) {
                        const double* t_row = &Tin[((a * ml_dim + ml) * nk_dim + nk) * nr_dim];
                        double* dt_row = &dT_prev[((a * ml_dim + ml) * nk_dim + nk) * nr_dim];
                        for (size_t mk = 0; mk < mk_dim; ++mk) {
                            const double* g_row = &G[((a * mk_dim + mk) * nk_dim + nk) * rR];
                            double* dg_row = dG ? &dG[((a * mk_dim + mk) * nk_dim + nk) * rR] : NULL;
                            for (size_t b = 0; b < rR; ++b) {
                                const double* dy_row = &dT_cur[((b * ml_dim + ml) * mk_dim + mk) * nr_dim];
                                double gval = g_row[b];
                                double dg_acc = 0.0;
                                for (size_t nr = 0; nr < nr_dim; ++nr) {
                                    double dy = dy_row[nr];
                                    dg_acc += dy * t_row[nr];
                                    dt_row[nr] += gval * dy;
                                }
                                if (dg_row) dg_row[b] += dg_acc;
                            }
                        }
                    }
                }
            }
            memcpy(dT_cur, dT_prev, prev_sz * sizeof(double));
        }
        if (grad_x_out) memcpy(&grad_x_out[b_idx * N], dT_cur, N * sizeof(double));
    }

    free(dT_cur);
    free(dT_prev);
    for (size_t k = 0; k <= d; ++k) free(T[k]);
    return 0;
}
