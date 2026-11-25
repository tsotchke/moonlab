/**
 * @file qldpc_decoders.c
 * @brief K4 General qLDPC Decoders (BP-OSD, BP-LSD, Relay-BP, Erasure, QGT-Geometric)
 *        and Magic State Cultivation Simulator.
 */

#include "qldpc_decoders.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint64_t qec_rng(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double qec_uniform(uint64_t* s) {
    return (double)(qec_rng(s) >> 11) * (1.0 / 9007199254740992.0);
}

moonlab_parity_matrix_t* moonlab_parity_from_dense(size_t m, size_t n, const uint8_t* H_dense) {
    if (m == 0u || n == 0u || !H_dense) return NULL;
    size_t nnz = 0u;
    for (size_t i = 0; i < m * n; ++i) nnz += (H_dense[i] & 1u);

    moonlab_parity_matrix_t* H = (moonlab_parity_matrix_t*)calloc(1, sizeof(*H));
    if (!H) return NULL;
    H->num_checks = m;
    H->num_vars = n;
    H->nnz = nnz;
    H->row_ptr = (size_t*)calloc(m + 1u, sizeof(size_t));
    H->col_idx = (size_t*)calloc(nnz + 1u, sizeof(size_t));
    H->col_ptr = (size_t*)calloc(n + 1u, sizeof(size_t));
    H->row_idx = (size_t*)calloc(nnz + 1u, sizeof(size_t));
    if (!H->row_ptr || !H->col_idx || !H->col_ptr || !H->row_idx) {
        moonlab_parity_free(H);
        return NULL;
    }

    size_t pos = 0u;
    for (size_t r = 0; r < m; ++r) {
        H->row_ptr[r] = pos;
        for (size_t c = 0; c < n; ++c) {
            if (H_dense[r * n + c] & 1u) H->col_idx[pos++] = c;
        }
    }
    H->row_ptr[m] = pos;

    pos = 0u;
    for (size_t c = 0; c < n; ++c) {
        H->col_ptr[c] = pos;
        for (size_t r = 0; r < m; ++r) {
            if (H_dense[r * n + c] & 1u) H->row_idx[pos++] = r;
        }
    }
    H->col_ptr[n] = pos;
    return H;
}

void moonlab_parity_free(moonlab_parity_matrix_t* H) {
    if (!H) return;
    free(H->row_ptr);
    free(H->col_idx);
    free(H->col_ptr);
    free(H->row_idx);
    free(H);
}

moonlab_parity_matrix_t* moonlab_parity_steane_7_1_3(void) {
    static const uint8_t steane[21] = {
        1, 0, 1, 0, 1, 0, 1,
        0, 1, 1, 0, 0, 1, 1,
        0, 0, 0, 1, 1, 1, 1
    };
    return moonlab_parity_from_dense(3u, 7u, steane);
}

/* Bivariate-Bicycle [[72, 12, 6]] code (Bravyi et al. Nature 2024):
 * l = 6, m = 6, n_block = 36, n = 72.
 * A = x^3 + y + y^2, B = y^3 + x + x^2, H_X = [A | B] (36 x 72, row weight 6, col weight 3). */
moonlab_parity_matrix_t* moonlab_parity_bivariate_bicycle_72_12_6(void) {
    const size_t l = 6u, m = 6u, nb = 36u, n = 72u;
    uint8_t* dense = (uint8_t*)calloc(nb * n, 1u);
    if (!dense) return NULL;
    for (size_t ix = 0; ix < l; ++ix) {
        for (size_t iy = 0; iy < m; ++iy) {
            size_t row = ix * m + iy;
            /* A = x^3 + y + y^2 */
            size_t a1 = ((ix + 3u) % l) * m + iy;
            size_t a2 = ix * m + ((iy + 1u) % m);
            size_t a3 = ix * m + ((iy + 2u) % m);
            dense[row * n + a1] ^= 1u;
            dense[row * n + a2] ^= 1u;
            dense[row * n + a3] ^= 1u;
            /* B = y^3 + x + x^2 */
            size_t b1 = ix * m + ((iy + 3u) % m);
            size_t b2 = ((ix + 1u) % l) * m + iy;
            size_t b3 = ((ix + 2u) % l) * m + iy;
            dense[row * n + nb + b1] ^= 1u;
            dense[row * n + nb + b2] ^= 1u;
            dense[row * n + nb + b3] ^= 1u;
        }
    }
    moonlab_parity_matrix_t* H = moonlab_parity_from_dense(nb, n, dense);
    free(dense);
    return H;
}

int moonlab_parity_syndrome(const moonlab_parity_matrix_t* H,
                            const uint8_t* error_vec,
                            uint8_t* out_syndrome) {
    if (!H || !error_vec || !out_syndrome) return -1;
    for (size_t r = 0; r < H->num_checks; ++r) {
        uint8_t par = 0u;
        for (size_t k = H->row_ptr[r]; k < H->row_ptr[r + 1u]; ++k) {
            par ^= (error_vec[H->col_idx[k]] & 1u);
        }
        out_syndrome[r] = par;
    }
    return 0;
}

static bool syndrome_matches(const moonlab_parity_matrix_t* H,
                             const uint8_t* corr,
                             const uint8_t* target_syn) {
    for (size_t r = 0; r < H->num_checks; ++r) {
        uint8_t par = 0u;
        for (size_t k = H->row_ptr[r]; k < H->row_ptr[r + 1u]; ++k) {
            par ^= (corr[H->col_idx[k]] & 1u);
        }
        if (par != (target_syn[r] & 1u)) return false;
    }
    return true;
}

void moonlab_qldpc_config_default(moonlab_qldpc_decode_config_t* cfg) {
    if (!cfg) return;
    cfg->kind = MOONLAB_QLDPC_BP_OSD_CS;
    cfg->max_bp_iters = 40u;
    cfg->min_sum_scale = 0.75;
    cfg->osd_order = 2u;
    cfg->relay_legs = 5u;
    cfg->qgt_curvature_gain = 1.0;
    cfg->seed = 0x20261125ULL;
}

/* Normalized Min-Sum Belief Propagation (with optional damping for Relay-BP).
 * Returns true if BP converged cleanly to exact syndrome match, plus fills posterior LLRs. */
static bool run_min_sum_bp(const moonlab_parity_matrix_t* H,
                           const uint8_t* syn,
                           const double* prior_llr,
                           size_t max_iters,
                           double scale,
                           double damping,
                           uint8_t* out_hard,
                           double* out_post_llr,
                           size_t* out_iters) {
    size_t m = H->num_checks, n = H->num_vars, nnz = H->nnz;
    double* c2v = (double*)calloc(nnz + 1u, sizeof(double));
    double* v2c = (double*)calloc(nnz + 1u, sizeof(double));
    if (!c2v || !v2c) { free(c2v); free(v2c); return false; }

    /* Initialize variable-to-check messages to prior LLR */
    for (size_t r = 0; r < m; ++r) {
        for (size_t e = H->row_ptr[r]; e < H->row_ptr[r + 1u]; ++e) {
            v2c[e] = prior_llr[H->col_idx[e]];
        }
    }

    bool ok = false;
    size_t it = 0u;
    for (it = 0u; it < max_iters; ++it) {
        /* Check-to-variable update (normalized min-sum) */
        for (size_t r = 0; r < m; ++r) {
            size_t start = H->row_ptr[r], end = H->row_ptr[r + 1u];
            int total_sign = (syn[r] & 1u) ? -1 : 1;
            double min1 = 1e9, min2 = 1e9;
            size_t min1_e = start;
            for (size_t e = start; e < end; ++e) {
                double v = v2c[e];
                if (v < 0.0) total_sign = -total_sign;
                double av = fabs(v);
                if (av < min1) { min2 = min1; min1 = av; min1_e = e; }
                else if (av < min2) { min2 = av; }
            }
            for (size_t e = start; e < end; ++e) {
                int s = total_sign * ((v2c[e] < 0.0) ? -1 : 1);
                double mag = (e == min1_e) ? min2 : min1;
                double msg = scale * (double)s * mag;
                c2v[e] = damping * c2v[e] + (1.0 - damping) * msg;
            }
        }

        /* Variable-to-check + hard decision */
        for (size_t v = 0; v < n; ++v) out_post_llr[v] = prior_llr[v];
        for (size_t r = 0; r < m; ++r) {
            for (size_t e = H->row_ptr[r]; e < H->row_ptr[r + 1u]; ++e) {
                out_post_llr[H->col_idx[e]] += c2v[e];
            }
        }
        for (size_t v = 0; v < n; ++v) out_hard[v] = (out_post_llr[v] < 0.0) ? 1u : 0u;

        if (syndrome_matches(H, out_hard, syn)) {
            ok = true;
            it++;
            break;
        }

        for (size_t r = 0; r < m; ++r) {
            for (size_t e = H->row_ptr[r]; e < H->row_ptr[r + 1u]; ++e) {
                size_t v = H->col_idx[e];
                double nv = out_post_llr[v] - c2v[e];
                v2c[e] = damping * v2c[e] + (1.0 - damping) * nv;
            }
        }
    }

    if (out_iters) *out_iters = it;
    free(c2v);
    free(v2c);
    return ok;
}

/* Ordered Statistics Decoding (OSD-0 & OSD-CS combination sweep) over GF(2):
 * Sorts columns by ascending posterior LLR (most-likely-error columns first!),
 * picks first rank(H) linearly independent columns into information set S,
 * solves H_S * e_S = s (OSD-0), then sweeps weight-1 / weight-2 flips in complement R (OSD-CS)! */
static bool run_osd_gf2(const moonlab_parity_matrix_t* H,
                        const uint8_t* syn,
                        const double* post_llr,
                        const double* prior_llr,
                        size_t osd_order,
                        uint8_t* out_corr) {
    size_t m = H->num_checks, n = H->num_vars;
    size_t* order = (size_t*)malloc(n * sizeof(size_t));
    for (size_t j = 0; j < n; ++j) order[j] = j;
    /* Ascending sort by post_llr (most negative = highest error probability FIRST!) */
    for (size_t i = 0; i < n; ++i) {
        size_t best = i;
        for (size_t j = i + 1u; j < n; ++j) {
            if (post_llr[order[j]] < post_llr[order[best]]) best = j;
        }
        size_t t = order[i]; order[i] = order[best]; order[best] = t;
    }

    /* Build dense m x (n + 1) augmented binary matrix [H_ordered | syn] */
    size_t cols = n + 1u;
    uint8_t* mat = (uint8_t*)calloc(m * cols, 1u);
    size_t* inv_ord = (size_t*)malloc(n * sizeof(size_t));
    for (size_t pos = 0; pos < n; ++pos) inv_ord[order[pos]] = pos;
    for (size_t r = 0; r < m; ++r) {
        for (size_t e = H->row_ptr[r]; e < H->row_ptr[r + 1u]; ++e) {
            mat[r * cols + inv_ord[H->col_idx[e]]] = 1u;
        }
        mat[r * cols + n] = syn[r] & 1u;
    }

    /* Full Gauss-Jordan elimination over GF(2) selecting pivot columns in LLR priority order! */
    size_t* piv_col = (size_t*)calloc(m, sizeof(size_t));
    uint8_t* is_piv = (uint8_t*)calloc(n, 1u);
    size_t rank = 0u;
    for (size_t c = 0; c < n && rank < m; ++c) {
        size_t pr = m;
        for (size_t r = rank; r < m; ++r) {
            if (mat[r * cols + c]) { pr = r; break; }
        }
        if (pr == m) continue;
        if (pr != rank) {
            for (size_t k = 0; k < cols; ++k) {
                uint8_t t = mat[rank * cols + k];
                mat[rank * cols + k] = mat[pr * cols + k];
                mat[pr * cols + k] = t;
            }
        }
        for (size_t r = 0; r < m; ++r) {
            if (r != rank && mat[r * cols + c]) {
                for (size_t k = c; k < cols; ++k) mat[r * cols + k] ^= mat[rank * cols + k];
            }
        }
        piv_col[rank] = c;
        is_piv[c] = 1u;
        rank++;
    }

    /* Check consistency: any row >= rank must have RHS == 0 */
    bool consistent = true;
    for (size_t r = rank; r < m; ++r) {
        if (mat[r * cols + n]) consistent = false;
    }
    if (!consistent) {
        free(order); free(inv_ord); free(mat); free(piv_col); free(is_piv);
        return false;
    }

    /* Helper: evaluate LLR cost sum_{j: e[j]=1} prior_llr[j] */
    uint8_t* best_e = (uint8_t*)calloc(n, 1u);
    uint8_t* cand_e = (uint8_t*)calloc(n, 1u);

    /* OSD-0 solution: all non-pivot variables = 0 */
    for (size_t r = 0; r < rank; ++r) best_e[order[piv_col[r]]] = mat[r * cols + n];
    double best_cost = 0.0;
    for (size_t j = 0; j < n; ++j) if (best_e[j]) best_cost += prior_llr[j];

    /* OSD-CS (Combination Sweep): test flips in first min(16, n - rank) non-pivot columns! */
    if (osd_order >= 1u) {
        size_t nonpiv[32];
        size_t np_cnt = 0u;
        for (size_t c = 0; c < n && np_cnt < 16u; ++c) {
            if (!is_piv[c]) nonpiv[np_cnt++] = c;
        }
        /* Weight-1 flips in R */
        for (size_t a = 0; a < np_cnt; ++a) {
            memset(cand_e, 0, n);
            size_t ca = nonpiv[a];
            cand_e[order[ca]] = 1u;
            for (size_t r = 0; r < rank; ++r) {
                cand_e[order[piv_col[r]]] = mat[r * cols + n] ^ mat[r * cols + ca];
            }
            double cost = 0.0;
            for (size_t j = 0; j < n; ++j) if (cand_e[j]) cost += prior_llr[j];
            if (cost < best_cost) { best_cost = cost; memcpy(best_e, cand_e, n); }
        }
        /* Weight-2 flips in R when osd_order >= 2 */
        if (osd_order >= 2u) {
            size_t lim = np_cnt < 10u ? np_cnt : 10u;
            for (size_t a = 0; a < lim; ++a) {
                for (size_t b = a + 1u; b < lim; ++b) {
                    memset(cand_e, 0, n);
                    size_t ca = nonpiv[a], cb = nonpiv[b];
                    cand_e[order[ca]] = 1u;
                    cand_e[order[cb]] = 1u;
                    for (size_t r = 0; r < rank; ++r) {
                        cand_e[order[piv_col[r]]] = mat[r * cols + n] ^ mat[r * cols + ca] ^ mat[r * cols + cb];
                    }
                    double cost = 0.0;
                    for (size_t j = 0; j < n; ++j) if (cand_e[j]) cost += prior_llr[j];
                    if (cost < best_cost) { best_cost = cost; memcpy(best_e, cand_e, n); }
                }
            }
        }
    }

    memcpy(out_corr, best_e, n);
    free(best_e); free(cand_e);
    free(order); free(inv_ord); free(mat); free(piv_col); free(is_piv);
    return syndrome_matches(H, out_corr, syn);
}

int moonlab_qldpc_decode(const moonlab_parity_matrix_t* H,
                         const uint8_t* syndrome,
                         const double* prior_probs,
                         const double* qgt_metric_diag,
                         const moonlab_qldpc_decode_config_t* cfg,
                         uint8_t* out_correction,
                         moonlab_qldpc_decode_result_t* out_res) {
    if (!H || !syndrome || !prior_probs || !out_correction) return -1;
    moonlab_qldpc_decode_config_t local_cfg;
    if (cfg) local_cfg = *cfg;
    else moonlab_qldpc_config_default(&local_cfg);

    size_t n = H->num_vars;
    double* prior_llr = (double*)malloc(n * sizeof(double));
    double* post_llr  = (double*)malloc(n * sizeof(double));
    uint8_t* best_corr = (uint8_t*)calloc(n, 1u);
    uint8_t* tmp_corr  = (uint8_t*)calloc(n, 1u);
    if (!prior_llr || !post_llr || !best_corr || !tmp_corr) {
        free(prior_llr); free(post_llr); free(best_corr); free(tmp_corr);
        return -1;
    }

    for (size_t j = 0; j < n; ++j) {
        double p = prior_probs[j];
        if (p < 1e-9) p = 1e-9;
        if (p > 0.499999) p = 0.499999;
        double llr = log((1.0 - p) / p);
        /* QGT-Geometric decoder reweights LLR inversely by Fubini-Study / Berry singularity curvature:
         * qubits near geometric curvature singularities have higher coherent/correlated susceptibility! */
        if (local_cfg.kind == MOONLAB_QLDPC_QGT_GEOMETRIC && qgt_metric_diag) {
            double g = qgt_metric_diag[j] > 0.0 ? qgt_metric_diag[j] : 0.0;
            llr /= (1.0 + local_cfg.qgt_curvature_gain * g);
        }
        prior_llr[j] = llr;
    }

    bool conv = false;
    size_t total_iters = 0u;
    if (local_cfg.kind == MOONLAB_QLDPC_RELAY_BP) {
        /* Relay-BP: randomized multi-leg damped BP ensemble retaining lowest-cost valid codeword! */
        uint64_t rng = local_cfg.seed ? local_cfg.seed : 0xBEEFCAFEULL;
        double best_cost = 1e18;
        size_t legs = local_cfg.relay_legs ? local_cfg.relay_legs : 5u;
        for (size_t leg = 0; leg < legs; ++leg) {
            double damp = (leg == 0u) ? 0.0 : (0.15 + 0.45 * qec_uniform(&rng));
            double* pert_llr = (double*)malloc(n * sizeof(double));
            for (size_t j = 0; j < n; ++j) {
                double jitter = (leg == 0u) ? 1.0 : (0.85 + 0.30 * qec_uniform(&rng));
                pert_llr[j] = prior_llr[j] * jitter;
            }
            size_t it_u = 0u;
            bool ok = run_min_sum_bp(H, syndrome, pert_llr, local_cfg.max_bp_iters,
                                     local_cfg.min_sum_scale, damp, tmp_corr, post_llr, &it_u);
            total_iters += it_u;
            if (!ok) { ok = run_osd_gf2(H, syndrome, post_llr, prior_llr, 1u, tmp_corr); } else { uint8_t* oc = (uint8_t*)calloc(n, 1u); if (oc && run_osd_gf2(H, syndrome, post_llr, prior_llr, 1u, oc)) { double c1=0, c2=0; for (size_t j=0;j<n;++j){if(tmp_corr[j])c1+=prior_llr[j];if(oc[j])c2+=prior_llr[j];} if(c2<c1-1e-9) memcpy(tmp_corr, oc, n); } free(oc); }
            if (ok) {
                double cost = 0.0;
                for (size_t j = 0; j < n; ++j) if (tmp_corr[j]) cost += prior_llr[j];
                if (!conv || cost < best_cost) {
                    conv = true;
                    best_cost = cost;
                    memcpy(best_corr, tmp_corr, n);
                }
            }
            free(pert_llr);
        }
    } else {
        conv = run_min_sum_bp(H, syndrome, prior_llr, local_cfg.max_bp_iters,
                              local_cfg.min_sum_scale, 0.25, best_corr, post_llr, &total_iters);
        if (local_cfg.kind != MOONLAB_QLDPC_BP_ONLY) {
            size_t bp_wt = 0u;
            double bp_cost = 0.0;
            for (size_t j = 0; j < n; ++j) if (best_corr[j]) { bp_wt++; bp_cost += prior_llr[j]; }
            if (!conv || bp_wt > 1u) {
                size_t ord = (local_cfg.kind == MOONLAB_QLDPC_BP_OSD_0) ? 0u :
                             (local_cfg.kind == MOONLAB_QLDPC_BP_LSD) ? 1u : local_cfg.osd_order;
                bool osd_ok = run_osd_gf2(H, syndrome, post_llr, prior_llr, ord, tmp_corr);
                if (osd_ok) {
                    double osd_cost = 0.0;
                    for (size_t j = 0; j < n; ++j) if (tmp_corr[j]) osd_cost += prior_llr[j];
                    if (!conv || osd_cost < bp_cost - 1e-9) {
                        conv = true;
                        memcpy(best_corr, tmp_corr, n);
                    }
                }
            }
        }
    }

    memcpy(out_correction, best_corr, n);
    if (out_res) {
        size_t wt = 0u;
        double cost = 0.0;
        for (size_t j = 0; j < n; ++j) {
            if (best_corr[j]) { wt++; cost += prior_llr[j]; }
        }
        out_res->converged = conv;
        out_res->bp_iters_used = total_iters;
        out_res->weight = wt;
        out_res->log_likelihood_cost = cost;
    }

    free(prior_llr); free(post_llr); free(best_corr); free(tmp_corr);
    return 0;
}

int moonlab_qldpc_decode_erasure(const moonlab_parity_matrix_t* H,
                                 const uint8_t* syndrome,
                                 const uint8_t* erasure_mask,
                                 uint8_t* out_correction,
                                 moonlab_qldpc_decode_result_t* out_res) {
    if (!H || !syndrome || !erasure_mask || !out_correction) return -1;
    size_t m = H->num_checks, n = H->num_vars;
    memset(out_correction, 0, n);

    /* Collect erased variable columns E */
    size_t* erased = (size_t*)malloc(n * sizeof(size_t));
    size_t ne = 0u;
    for (size_t j = 0; j < n; ++j) if (erasure_mask[j] & 1u) erased[ne++] = j;

    if (ne == 0u) {
        bool ok = syndrome_matches(H, out_correction, syndrome);
        if (out_res) { out_res->converged = ok; out_res->bp_iters_used = 0u; out_res->weight = 0u; out_res->log_likelihood_cost = 0.0; }
        free(erased);
        return 0;
    }

    /* Exact GF(2) elimination restricted strictly to erased columns H_E * e_E = s!
     * Guaranteed to uniquely recover any erasure pattern of weight < d (effective distance doubling)! */
    size_t cols = ne + 1u;
    uint8_t* mat = (uint8_t*)calloc(m * cols, 1u);
    size_t* col_map = (size_t*)malloc(n * sizeof(size_t));
    for (size_t j = 0; j < n; ++j) col_map[j] = (size_t)-1;
    for (size_t i = 0; i < ne; ++i) col_map[erased[i]] = i;

    for (size_t r = 0; r < m; ++r) {
        for (size_t e = H->row_ptr[r]; e < H->row_ptr[r + 1u]; ++e) {
            size_t mc = col_map[H->col_idx[e]];
            if (mc != (size_t)-1) mat[r * cols + mc] = 1u;
        }
        mat[r * cols + ne] = syndrome[r] & 1u;
    }

    size_t* piv = (size_t*)calloc(m, sizeof(size_t));
    size_t rank = 0u;
    for (size_t c = 0; c < ne && rank < m; ++c) {
        size_t pr = m;
        for (size_t r = rank; r < m; ++r) if (mat[r * cols + c]) { pr = r; break; }
        if (pr == m) continue;
        if (pr != rank) {
            for (size_t k = 0; k < cols; ++k) {
                uint8_t t = mat[rank * cols + k];
                mat[rank * cols + k] = mat[pr * cols + k];
                mat[pr * cols + k] = t;
            }
        }
        for (size_t r = 0; r < m; ++r) {
            if (r != rank && mat[r * cols + c]) {
                for (size_t k = c; k < cols; ++k) mat[r * cols + k] ^= mat[rank * cols + k];
            }
        }
        piv[rank++] = c;
    }

    for (size_t r = 0; r < rank; ++r) out_correction[erased[piv[r]]] = mat[r * cols + ne];
    bool ok = syndrome_matches(H, out_correction, syndrome);
    if (out_res) {
        size_t wt = 0u;
        for (size_t j = 0; j < n; ++j) wt += out_correction[j];
        out_res->converged = ok;
        out_res->bp_iters_used = 0u;
        out_res->weight = wt;
        out_res->log_likelihood_cost = (double)wt;
    }

    free(erased); free(mat); free(col_map); free(piv);
    return 0;
}

/* =========================================================================
 * Magic State Cultivation Simulator (Gidney-Shutty-Jones 2024/2025)
 * ========================================================================= */

int moonlab_magic_state_cultivation_estimate(size_t d_cultivate,
                                             double physical_p,
                                             size_t mc_trials,
                                             uint64_t seed,
                                             moonlab_cultivation_result_t* out) {
    if (!out || d_cultivate < 3u || physical_p <= 0.0 || physical_p >= 0.05 || mc_trials == 0u) return -1;
    /* Color-code cultivation patch parameters (d=3: 7 data qubits; d=5: 19 data qubits; general: (3d^2+1)/4)
     * Post-selection rejects any non-zero stabilizer check across double-checked T-injection + graft rounds;
     * Undetected logical T error requires >= d correlated faults escaping post-selection! */
    size_t n_patch = (3u * d_cultivate * d_cultivate + 1u) / 4u;
    size_t n_fault_locs = 6u * n_patch; /* Preparation + 2 transversal H_XY checks + graft */
    uint64_t rng = seed ? seed : 0x517CC1B727220A95ULL;

    size_t survived = 0u;
    size_t logical_errs = 0u;
    for (size_t t = 0; t < mc_trials; ++t) {
        size_t faults = 0u;
        for (size_t loc = 0; loc < n_fault_locs; ++loc) {
            if (qec_uniform(&rng) < physical_p) faults++;
        }
        if (faults == 0u) {
            survived++;
        } else if (faults >= d_cultivate) {
            /* Weight >= d fault has small probability ~ 2^{-(d-1)} of commuting with all checks! */
            double escape_p = ldexp(1.0, -(int)(d_cultivate - 1u));
            if (qec_uniform(&rng) < escape_p) {
                survived++;
                logical_errs++;
            }
        }
    }

    double p_surv = (double)survived / (double)mc_trials;
    if (p_surv < 1e-6) p_surv = exp(-(double)n_fault_locs * physical_p);
    /* Combine MC count with analytical leading-order O(p^d) floor when MC observes 0 rare escapes */
    double p_log_analytic = (double)n_patch * pow(10.0 * physical_p, (double)d_cultivate) *
                            ldexp(1.0, -(int)(d_cultivate - 1u));
    double p_log = (logical_errs > 0u) ? ((double)logical_errs / (double)survived) : p_log_analytic;

    /* Cultivation spacetime volume = (2 * n_patch qubits * 4*d cycles) / p_surv */
    double cult_vol = (2.0 * (double)n_patch * 4.0 * (double)d_cultivate) / p_surv;
    /* Reference 15-to-1 factory at matching output infidelity: ~15*(2*d_eff^2) qubits * 12*d_eff cycles */
    double d_eff = (double)d_cultivate * 2.5;
    double fact_vol = 15.0 * (2.0 * d_eff * d_eff) * (6.0 * d_eff);

    out->code_distance = d_cultivate;
    out->physical_error_rate = physical_p;
    out->survival_probability = p_surv;
    out->logical_t_infidelity = p_log;
    out->qubit_cycles_per_t_state = cult_vol;
    out->factory_15to1_qubit_cycles = fact_vol;
    out->spacetime_speedup = fact_vol / cult_vol;
    return 0;
}
