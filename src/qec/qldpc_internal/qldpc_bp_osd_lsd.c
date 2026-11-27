/**
 * @file qldpc_bp_osd_lsd.c
 * @brief K4 qLDPC Decoders:
 *   - Serial/Flooding Normalized Min-Sum Belief Propagation
 *   - Bit-Packed GF(2) Ordered Statistics Decoding (OSD-0 & OSD-CS)
 *   - True Localized Statistics Decoding (BP-LSD, Hillmann et al. 2024)
 *   - True Disordered Memory-Strength Relay-BP (Muller et al. 2025)
 *   - Bit-Packed Erasure Decoding (Peeling + Restricted GF(2) Elimination)
 */

#include "qldpc_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

bool qldpc_syndrome_matches(const moonlab_parity_matrix_t* H,
                            const uint8_t* corr,
                            const uint8_t* target_syn) {
    if (!H || !corr || !target_syn) return false;
    for (size_t r = 0; r < H->num_checks; ++r) {
        uint8_t par = 0u;
        for (size_t k = H->row_ptr[r]; k < H->row_ptr[r + 1u]; ++k) {
            par ^= (corr[H->col_idx[k]] & 1u);
        }
        if (par != (target_syn[r] & 1u)) return false;
    }
    return true;
}

static double eval_llr_cost(size_t n, const uint8_t* e, const double* prior_llr) {
    double cost = 0.0;
    for (size_t j = 0; j < n; ++j) {
        if (e[j] & 1u) cost += prior_llr[j];
    }
    return cost;
}

static size_t eval_hamming_weight(size_t n, const uint8_t* e) {
    size_t w = 0u;
    for (size_t j = 0; j < n; ++j) w += (size_t)(e[j] & 1u);
    return w;
}

static void sort_indices_by_llr_asc(size_t n, const double* llr, size_t* order) {
    for (size_t j = 0; j < n; ++j) order[j] = j;
    /* Insertion sort for small/medium arrays, Shell sort for larger arrays */
    for (size_t gap = n / 2u; gap > 0u; gap /= 2u) {
        for (size_t i = gap; i < n; ++i) {
            size_t tmp = order[i];
            double key = llr[tmp];
            size_t j = i;
            while (j >= gap && llr[order[j - gap]] > key) {
                order[j] = order[j - gap];
                j -= gap;
            }
            order[j] = tmp;
        }
    }
}

/* =========================================================================
 * Normalized Min-Sum BP (Serial & Flooding Schedules with Damping)
 * ========================================================================= */

bool qldpc_run_min_sum_bp(const moonlab_parity_matrix_t* H,
                          const uint8_t* syn,
                          const double* prior_llr,
                          size_t max_iters,
                          double scale,
                          double damping,
                          bool serial_schedule,
                          uint8_t* out_hard,
                          double* out_post_llr,
                          size_t* out_iters) {
    size_t m = H->num_checks, n = H->num_vars, nnz = H->nnz;
    for (size_t v = 0; v < n; ++v) {
        out_post_llr[v] = prior_llr[v];
        out_hard[v] = (prior_llr[v] < 0.0) ? 1u : 0u;
    }
    if (qldpc_syndrome_matches(H, out_hard, syn)) {
        if (out_iters) *out_iters = 0u;
        return true;
    }
    if (max_iters == 0u) {
        if (out_iters) *out_iters = 0u;
        return false;
    }

    double* c2v = (double*)calloc(nnz + 1u, sizeof(double));
    double* v2c = (double*)calloc(nnz + 1u, sizeof(double));
    if (!c2v || !v2c) {
        free(c2v);
        free(v2c);
        if (out_iters) *out_iters = 0u;
        return false;
    }

    for (size_t r = 0; r < m; ++r) {
        for (size_t e = H->row_ptr[r]; e < H->row_ptr[r + 1u]; ++e) {
            v2c[e] = prior_llr[H->col_idx[e]];
        }
    }

    bool ok = false;
    size_t it = 0u;
    for (it = 0u; it < max_iters; ++it) {
        if (serial_schedule) {
            /* Serial / layered check-node schedule updates posteriors immediately */
            for (size_t r = 0; r < m; ++r) {
                size_t start = H->row_ptr[r], end = H->row_ptr[r + 1u];
                int total_sign = (syn[r] & 1u) ? -1 : 1;
                double min1 = 1e9, min2 = 1e9;
                size_t min1_e = start;
                for (size_t e = start; e < end; ++e) {
                    size_t v = H->col_idx[e];
                    double msg_v = out_post_llr[v] - c2v[e];
                    v2c[e] = damping * v2c[e] + (1.0 - damping) * msg_v;
                    if (v2c[e] < 0.0) total_sign = -total_sign;
                    double av = fabs(v2c[e]);
                    if (av < min1) { min2 = min1; min1 = av; min1_e = e; }
                    else if (av < min2) { min2 = av; }
                }
                for (size_t e = start; e < end; ++e) {
                    size_t v = H->col_idx[e];
                    int s = total_sign * ((v2c[e] < 0.0) ? -1 : 1);
                    double mag = (e == min1_e) ? min2 : min1;
                    double new_c2v = damping * c2v[e] + (1.0 - damping) * (scale * (double)s * mag);
                    out_post_llr[v] += (new_c2v - c2v[e]);
                    c2v[e] = new_c2v;
                }
            }
        } else {
            /* Flooding schedule */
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
            for (size_t v = 0; v < n; ++v) out_post_llr[v] = prior_llr[v];
            for (size_t r = 0; r < m; ++r) {
                for (size_t e = H->row_ptr[r]; e < H->row_ptr[r + 1u]; ++e) {
                    out_post_llr[H->col_idx[e]] += c2v[e];
                }
            }
            for (size_t r = 0; r < m; ++r) {
                for (size_t e = H->row_ptr[r]; e < H->row_ptr[r + 1u]; ++e) {
                    size_t v = H->col_idx[e];
                    double nv = out_post_llr[v] - c2v[e];
                    v2c[e] = damping * v2c[e] + (1.0 - damping) * nv;
                }
            }
        }

        for (size_t v = 0; v < n; ++v) {
            out_hard[v] = (out_post_llr[v] < 0.0) ? 1u : 0u;
        }
        if (qldpc_syndrome_matches(H, out_hard, syn)) {
            ok = true;
            it++;
            break;
        }
    }

    if (out_iters) *out_iters = it;
    free(c2v);
    free(v2c);
    return ok;
}

/* =========================================================================
 * Bit-Packed GF(2) Ordered Statistics Decoding (OSD-0 & OSD-CS)
 * ========================================================================= */

bool qldpc_run_osd_bitpacked(const moonlab_parity_matrix_t* H,
                             const uint8_t* syn,
                             const double* post_llr,
                             const double* prior_llr,
                             size_t osd_order,
                             uint8_t* out_corr) {
    size_t m = H->num_checks, n = H->num_vars;
    size_t* order = (size_t*)malloc(n * sizeof(size_t));
    size_t* inv_ord = (size_t*)malloc(n * sizeof(size_t));
    size_t* piv_col = (size_t*)calloc(m, sizeof(size_t));
    uint8_t* is_piv = (uint8_t*)calloc(n, 1u);
    qldpc_gf2_mat_t* aug = qldpc_gf2_create(m, n + 1u);
    if (!order || !inv_ord || !piv_col || !is_piv || !aug) {
        free(order); free(inv_ord); free(piv_col); free(is_piv); qldpc_gf2_free(aug);
        return false;
    }

    sort_indices_by_llr_asc(n, post_llr, order);
    for (size_t pos = 0; pos < n; ++pos) inv_ord[order[pos]] = pos;

    for (size_t r = 0; r < m; ++r) {
        for (size_t e = H->row_ptr[r]; e < H->row_ptr[r + 1u]; ++e) {
            qldpc_gf2_set(aug, r, inv_ord[H->col_idx[e]]);
        }
        if (syn[r] & 1u) qldpc_gf2_set(aug, r, n);
    }

    size_t rank = qldpc_gf2_rref(aug, n, piv_col, is_piv);

    bool consistent = true;
    for (size_t r = rank; r < m; ++r) {
        if (qldpc_gf2_get(aug, r, n)) {
            consistent = false;
            break;
        }
    }
    if (!consistent) {
        free(order); free(inv_ord); free(piv_col); free(is_piv); qldpc_gf2_free(aug);
        return false;
    }

    uint8_t* best_e = (uint8_t*)calloc(n, 1u);
    uint8_t* cand_e = (uint8_t*)calloc(n, 1u);
    uint8_t* rhs = (uint8_t*)calloc(rank + 1u, 1u);
    if (!best_e || !cand_e || !rhs) {
        free(best_e); free(cand_e); free(rhs);
        free(order); free(inv_ord); free(piv_col); free(is_piv); qldpc_gf2_free(aug);
        return false;
    }

    for (size_t r = 0; r < rank; ++r) {
        rhs[r] = qldpc_gf2_get(aug, r, n);
        best_e[order[piv_col[r]]] = rhs[r];
    }
    double best_cost = eval_llr_cost(n, best_e, prior_llr);

    if (osd_order >= 1u) {
        size_t nonpiv[32];
        size_t np_cnt = 0u;
        for (size_t c = 0; c < n && np_cnt < 32u; ++c) {
            if (!is_piv[c]) nonpiv[np_cnt++] = c;
        }

        /* Weight-1 combination sweep */
        for (size_t a = 0; a < np_cnt; ++a) {
            memset(cand_e, 0, n);
            size_t ca = nonpiv[a];
            cand_e[order[ca]] = 1u;
            for (size_t r = 0; r < rank; ++r) {
                cand_e[order[piv_col[r]]] = (uint8_t)(rhs[r] ^ qldpc_gf2_get(aug, r, ca));
            }
            double cost = eval_llr_cost(n, cand_e, prior_llr);
            if (cost < best_cost - 1e-12) {
                best_cost = cost;
                memcpy(best_e, cand_e, n);
            }
        }

        /* Weight-2 combination sweep */
        if (osd_order >= 2u) {
            size_t lim2 = np_cnt < 16u ? np_cnt : 16u;
            for (size_t a = 0; a < lim2; ++a) {
                size_t ca = nonpiv[a];
                for (size_t b = a + 1u; b < lim2; ++b) {
                    size_t cb = nonpiv[b];
                    memset(cand_e, 0, n);
                    cand_e[order[ca]] = 1u;
                    cand_e[order[cb]] = 1u;
                    for (size_t r = 0; r < rank; ++r) {
                        cand_e[order[piv_col[r]]] = (uint8_t)(
                            rhs[r] ^ qldpc_gf2_get(aug, r, ca) ^ qldpc_gf2_get(aug, r, cb));
                    }
                    double cost = eval_llr_cost(n, cand_e, prior_llr);
                    if (cost < best_cost - 1e-12) {
                        best_cost = cost;
                        memcpy(best_e, cand_e, n);
                    }
                }
            }
        }

        /* Weight-3 combination sweep when osd_order >= 3 */
        if (osd_order >= 3u) {
            size_t lim3 = np_cnt < 10u ? np_cnt : 10u;
            for (size_t a = 0; a < lim3; ++a) {
                size_t ca = nonpiv[a];
                for (size_t b = a + 1u; b < lim3; ++b) {
                    size_t cb = nonpiv[b];
                    for (size_t d = b + 1u; d < lim3; ++d) {
                        size_t cd = nonpiv[d];
                        memset(cand_e, 0, n);
                        cand_e[order[ca]] = 1u;
                        cand_e[order[cb]] = 1u;
                        cand_e[order[cd]] = 1u;
                        for (size_t r = 0; r < rank; ++r) {
                            cand_e[order[piv_col[r]]] = (uint8_t)(
                                rhs[r] ^ qldpc_gf2_get(aug, r, ca) ^
                                qldpc_gf2_get(aug, r, cb) ^ qldpc_gf2_get(aug, r, cd));
                        }
                        double cost = eval_llr_cost(n, cand_e, prior_llr);
                        if (cost < best_cost - 1e-12) {
                            best_cost = cost;
                            memcpy(best_e, cand_e, n);
                        }
                    }
                }
            }
        }
    }

    memcpy(out_corr, best_e, n);
    free(best_e); free(cand_e); free(rhs);
    free(order); free(inv_ord); free(piv_col); free(is_piv);
    qldpc_gf2_free(aug);
    return qldpc_syndrome_matches(H, out_corr, syn);
}

/* =========================================================================
 * True BP-LSD (Localized Statistics Decoding, Hillmann et al. 2024)
 * ========================================================================= */

static size_t lsd_uf_find(size_t* parent, size_t x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

typedef struct lsd_cluster {
    size_t* checks;
    size_t n_checks;
    size_t cap_checks;
    size_t* vars;
    size_t n_vars;
    size_t cap_vars;
    bool active;
    bool valid;
} lsd_cluster_t;

static void lsd_cluster_free(lsd_cluster_t* cl) {
    free(cl->checks);
    free(cl->vars);
    cl->checks = NULL;
    cl->vars = NULL;
    cl->n_checks = cl->cap_checks = 0u;
    cl->n_vars = cl->cap_vars = 0u;
}

static bool lsd_cluster_push_check(lsd_cluster_t* cl, size_t r) {
    if (cl->n_checks == cl->cap_checks) {
        size_t nc = cl->cap_checks ? cl->cap_checks * 2u : 8u;
        size_t* p = (size_t*)realloc(cl->checks, nc * sizeof(size_t));
        if (!p) return false;
        cl->checks = p;
        cl->cap_checks = nc;
    }
    cl->checks[cl->n_checks++] = r;
    return true;
}

static bool lsd_cluster_push_var(lsd_cluster_t* cl, size_t v) {
    if (cl->n_vars == cl->cap_vars) {
        size_t nc = cl->cap_vars ? cl->cap_vars * 2u : 8u;
        size_t* p = (size_t*)realloc(cl->vars, nc * sizeof(size_t));
        if (!p) return false;
        cl->vars = p;
        cl->cap_vars = nc;
    }
    cl->vars[cl->n_vars++] = v;
    return true;
}

/* Localized bit-packed PLU/GF(2) validity check + local OSD-1 solver on cluster submatrix H_C */
static bool lsd_cluster_check_and_solve(const moonlab_parity_matrix_t* H,
                                        const uint8_t* syn,
                                        const double* post_llr,
                                        const double* prior_llr,
                                        const lsd_cluster_t* cl,
                                        bool solve_out,
                                        uint8_t* global_corr) {
    size_t kc = cl->n_checks;
    size_t kv = cl->n_vars;
    if (kc == 0u) return true;
    if (kv == 0u) return false;

    /* Order cluster variables by ascending posterior LLR (most-likely errors as pivots) */
    size_t* v_ord = (size_t*)malloc(kv * sizeof(size_t));
    double* v_llr = (double*)malloc(kv * sizeof(double));
    size_t* piv_col = (size_t*)calloc(kc, sizeof(size_t));
    uint8_t* is_piv = (uint8_t*)calloc(kv, 1u);
    qldpc_gf2_mat_t* aug = qldpc_gf2_create(kc, kv + 1u);
    if (!v_ord || !v_llr || !piv_col || !is_piv || !aug) {
        free(v_ord); free(v_llr); free(piv_col); free(is_piv); qldpc_gf2_free(aug);
        return false;
    }

    for (size_t j = 0; j < kv; ++j) v_llr[j] = post_llr[cl->vars[j]];
    sort_indices_by_llr_asc(kv, v_llr, v_ord);

    /* Map global check/var indices into local cluster matrix coordinates */
    size_t m = H->num_checks;
    size_t* check_local = (size_t*)malloc(m * sizeof(size_t));
    if (!check_local) {
        free(v_ord); free(v_llr); free(piv_col); free(is_piv); qldpc_gf2_free(aug);
        return false;
    }
    for (size_t r = 0; r < m; ++r) check_local[r] = (size_t)-1;
    for (size_t lr = 0; lr < kc; ++lr) {
        size_t gr = cl->checks[lr];
        check_local[gr] = lr;
        if (syn[gr] & 1u) qldpc_gf2_set(aug, lr, kv);
    }

    for (size_t lc = 0; lc < kv; ++lc) {
        size_t gv = cl->vars[v_ord[lc]];
        for (size_t e = H->col_ptr[gv]; e < H->col_ptr[gv + 1u]; ++e) {
            size_t lr = check_local[H->row_idx[e]];
            if (lr != (size_t)-1) {
                qldpc_gf2_set(aug, lr, lc);
            }
        }
    }

    size_t rank = qldpc_gf2_rref(aug, kv, piv_col, is_piv);

    bool valid = true;
    for (size_t r = rank; r < kc; ++r) {
        if (qldpc_gf2_get(aug, r, kv)) {
            valid = false;
            break;
        }
    }

    if (valid && solve_out && global_corr) {
        uint8_t* best_local = (uint8_t*)calloc(kv, 1u);
        uint8_t* cand_local = (uint8_t*)calloc(kv, 1u);
        uint8_t* rhs = (uint8_t*)calloc(rank + 1u, 1u);
        if (best_local && cand_local && rhs) {
            for (size_t r = 0; r < rank; ++r) {
                rhs[r] = qldpc_gf2_get(aug, r, kv);
                best_local[piv_col[r]] = rhs[r];
            }
            double best_cost = 0.0;
            for (size_t lc = 0; lc < kv; ++lc) {
                if (best_local[lc]) best_cost += prior_llr[cl->vars[v_ord[lc]]];
            }
            /* Local OSD-1 refinement within the cluster nullspace */
            size_t tested = 0u;
            for (size_t c = 0; c < kv && tested < 16u; ++c) {
                if (is_piv[c]) continue;
                tested++;
                memset(cand_local, 0, kv);
                cand_local[c] = 1u;
                for (size_t r = 0; r < rank; ++r) {
                    cand_local[piv_col[r]] = (uint8_t)(rhs[r] ^ qldpc_gf2_get(aug, r, c));
                }
                double cost = 0.0;
                for (size_t lc = 0; lc < kv; ++lc) {
                    if (cand_local[lc]) cost += prior_llr[cl->vars[v_ord[lc]]];
                }
                if (cost < best_cost - 1e-12) {
                    best_cost = cost;
                    memcpy(best_local, cand_local, kv);
                }
            }
            for (size_t lc = 0; lc < kv; ++lc) {
                if (best_local[lc]) {
                    global_corr[cl->vars[v_ord[lc]]] = 1u;
                }
            }
        }
        free(best_local);
        free(cand_local);
        free(rhs);
    }

    free(check_local);
    free(v_ord); free(v_llr); free(piv_col); free(is_piv);
    qldpc_gf2_free(aug);
    return valid;
}

bool qldpc_run_bp_lsd(const moonlab_parity_matrix_t* H,
                      const uint8_t* syn,
                      const double* prior_llr,
                      size_t max_bp_iters,
                      double min_sum_scale,
                      uint8_t* out_corr,
                      size_t* out_bp_iters,
                      qldpc_lsd_telemetry_t* out_tel) {
    if (!H || !syn || !prior_llr || !out_corr) return false;
    size_t m = H->num_checks, n = H->num_vars;
    if (out_tel) memset(out_tel, 0, sizeof(*out_tel));
    memset(out_corr, 0, n);

    double* post_llr = (double*)malloc(n * sizeof(double));
    uint8_t* bp_hard = (uint8_t*)calloc(n, 1u);
    if (!post_llr || !bp_hard) {
        free(post_llr); free(bp_hard);
        return false;
    }

    size_t bp_it = 0u;
    bool bp_ok = qldpc_run_min_sum_bp(H, syn, prior_llr, max_bp_iters,
                                      min_sum_scale, 0.2, true,
                                      bp_hard, post_llr, &bp_it);
    if (out_bp_iters) *out_bp_iters = bp_it;

    /* Check if syndrome is identically zero */
    size_t violated = 0u;
    for (size_t r = 0; r < m; ++r) violated += (size_t)(syn[r] & 1u);
    if (violated == 0u) {
        free(post_llr); free(bp_hard);
        if (out_tel) out_tel->localized_solved = true;
        return true;
    }

    /* Seed one cluster per violated check node (Hillmann et al. 2024 BP-LSD) */
    size_t* uf_parent = (size_t*)malloc(m * sizeof(size_t));
    size_t* check_owner = (size_t*)malloc(m * sizeof(size_t));
    size_t* var_owner = (size_t*)malloc(n * sizeof(size_t));
    lsd_cluster_t* clusters = (lsd_cluster_t*)calloc(m, sizeof(lsd_cluster_t));
    if (!uf_parent || !check_owner || !var_owner || !clusters) {
        free(post_llr); free(bp_hard);
        free(uf_parent); free(check_owner); free(var_owner); free(clusters);
        return false;
    }

    for (size_t r = 0; r < m; ++r) {
        uf_parent[r] = r;
        check_owner[r] = (size_t)-1;
    }
    for (size_t v = 0; v < n; ++v) var_owner[v] = (size_t)-1;

    size_t init_clusters = 0u;
    for (size_t r = 0; r < m; ++r) {
        if (syn[r] & 1u) {
            check_owner[r] = r;
            lsd_cluster_push_check(&clusters[r], r);
            clusters[r].active = true;
            clusters[r].valid = false;
            init_clusters++;
        }
    }

    size_t merges = 0u;
    size_t max_steps = n + 1u;
    for (size_t step = 0; step < max_steps; ++step) {
        /* Count active clusters */
        size_t active_cnt = 0u;
        for (size_t r = 0; r < m; ++r) {
            if (check_owner[r] == r && clusters[r].active) active_cnt++;
        }
        if (active_cnt == 0u) break;

        bool any_grew = false;
        for (size_t r = 0; r < m; ++r) {
            if (check_owner[r] != r) continue;
            size_t root = lsd_uf_find(uf_parent, r);
            if (root != r || !clusters[root].active) continue;

            /* Find highest-error-probability (lowest posterior LLR) boundary variable adjacent to cluster */
            size_t best_v = (size_t)-1;
            double best_llr = 1e30;
            lsd_cluster_t* cl = &clusters[root];
            for (size_t i = 0; i < cl->n_checks; ++i) {
                size_t cr = cl->checks[i];
                for (size_t e = H->row_ptr[cr]; e < H->row_ptr[cr + 1u]; ++e) {
                    size_t v = H->col_idx[e];
                    if (var_owner[v] != (size_t)-1 &&
                        lsd_uf_find(uf_parent, var_owner[v]) == root) {
                        continue; /* already inside this cluster */
                    }
                    if (post_llr[v] < best_llr) {
                        best_llr = post_llr[v];
                        best_v = v;
                    }
                }
            }

            if (best_v == (size_t)-1) {
                cl->active = false;
                continue;
            }
            any_grew = true;

            /* Absorb best_v into cluster root; merge any touched clusters via Union-Find */
            if (var_owner[best_v] == (size_t)-1) {
                var_owner[best_v] = root;
                lsd_cluster_push_var(cl, best_v);
            } else {
                size_t other = lsd_uf_find(uf_parent, var_owner[best_v]);
                if (other != root) {
                    uf_parent[other] = root;
                    for (size_t i = 0; i < clusters[other].n_checks; ++i) {
                        size_t oc = clusters[other].checks[i];
                        check_owner[oc] = root;
                        lsd_cluster_push_check(cl, oc);
                    }
                    for (size_t i = 0; i < clusters[other].n_vars; ++i) {
                        size_t ov = clusters[other].vars[i];
                        var_owner[ov] = root;
                        lsd_cluster_push_var(cl, ov);
                    }
                    clusters[other].active = false;
                    clusters[other].valid = false;
                    clusters[other].n_checks = 0u;
                    clusters[other].n_vars = 0u;
                    merges++;
                }
            }

            /* Pull in all checks incident to best_v (merging touching clusters!) */
            for (size_t e = H->col_ptr[best_v]; e < H->col_ptr[best_v + 1u]; ++e) {
                size_t nr = H->row_idx[e];
                if (check_owner[nr] == (size_t)-1) {
                    check_owner[nr] = root;
                    lsd_cluster_push_check(cl, nr);
                } else {
                    size_t other = lsd_uf_find(uf_parent, check_owner[nr]);
                    if (other != root) {
                        uf_parent[other] = root;
                        for (size_t i = 0; i < clusters[other].n_checks; ++i) {
                            size_t oc = clusters[other].checks[i];
                            check_owner[oc] = root;
                            lsd_cluster_push_check(cl, oc);
                        }
                        for (size_t i = 0; i < clusters[other].n_vars; ++i) {
                            size_t ov = clusters[other].vars[i];
                            var_owner[ov] = root;
                            lsd_cluster_push_var(cl, ov);
                        }
                        clusters[other].active = false;
                        clusters[other].valid = false;
                        clusters[other].n_checks = 0u;
                        clusters[other].n_vars = 0u;
                        merges++;
                    }
                }
            }

            /* Localized GF(2) PLU/RREF validity check on cluster submatrix H_C */
            if (lsd_cluster_check_and_solve(H, syn, post_llr, prior_llr, cl, false, NULL)) {
                cl->valid = true;
                cl->active = false; /* Freeze valid cluster! */
            }
        }
        if (!any_grew) break;
    }

    /* Independently solve each valid local cluster and assemble global correction */
    size_t final_clusters = 0u, max_c = 0u, max_v = 0u;
    bool all_valid = true;
    for (size_t r = 0; r < m; ++r) {
        if (check_owner[r] == r && lsd_uf_find(uf_parent, r) == r && clusters[r].n_checks > 0u) {
            final_clusters++;
            if (clusters[r].n_checks > max_c) max_c = clusters[r].n_checks;
            if (clusters[r].n_vars > max_v) max_v = clusters[r].n_vars;
            bool ok_c = lsd_cluster_check_and_solve(H, syn, post_llr, prior_llr,
                                                    &clusters[r], true, out_corr);
            if (!ok_c) all_valid = false;
        }
    }

    bool lsd_ok = all_valid && qldpc_syndrome_matches(H, out_corr, syn);

    /* Compare with direct BP convergence if BP also succeeded; pick strictly lower LLR cost */
    if (bp_ok) {
        double bp_cost = eval_llr_cost(n, bp_hard, prior_llr);
        if (!lsd_ok || bp_cost < eval_llr_cost(n, out_corr, prior_llr) - 1e-12) {
            memcpy(out_corr, bp_hard, n);
            lsd_ok = true;
        }
    }

    /* Safety fallback to global bit-packed OSD-0 only if disconnected components stayed invalid */
    if (!lsd_ok) {
        lsd_ok = qldpc_run_osd_bitpacked(H, syn, post_llr, prior_llr, 0u, out_corr);
    }

    if (out_tel) {
        out_tel->initial_clusters = init_clusters;
        out_tel->final_clusters = final_clusters;
        out_tel->cluster_merges = merges;
        out_tel->max_cluster_checks = max_c;
        out_tel->max_cluster_vars = max_v;
        out_tel->localized_solved = all_valid;
    }

    for (size_t r = 0; r < m; ++r) lsd_cluster_free(&clusters[r]);
    free(clusters);
    free(uf_parent);
    free(check_owner);
    free(var_owner);
    free(post_llr);
    free(bp_hard);
    return lsd_ok;
}

/* =========================================================================
 * True Relay-BP (Disordered Memory-Strength BP, Muller et al. 2025)
 * ========================================================================= */

bool qldpc_run_relay_bp(const moonlab_parity_matrix_t* H,
                        const uint8_t* syn,
                        const double* prior_llr,
                        size_t max_bp_iters,
                        double min_sum_scale,
                        size_t num_legs,
                        uint64_t seed,
                        uint8_t* out_corr,
                        size_t* out_total_iters,
                        qldpc_relay_telemetry_t* out_tel) {
    if (!H || !syn || !prior_llr || !out_corr) return false;
    size_t m = H->num_checks, n = H->num_vars, nnz = H->nnz;
    size_t legs = num_legs > 0u ? num_legs : 5u;
    size_t iters_per_leg = max_bp_iters > 0u ? max_bp_iters : 40u;
    uint64_t rng = seed ? seed : 0xBEEFCAFE2025ULL;

    double* mem = (double*)malloc(n * sizeof(double));
    double* gamma = (double*)malloc(n * sizeof(double));
    double* inst_llr = (double*)malloc(n * sizeof(double));
    double* best_post = (double*)malloc(n * sizeof(double));
    double* c2v = (double*)calloc(nnz + 1u, sizeof(double));
    double* v2c = (double*)calloc(nnz + 1u, sizeof(double));
    uint8_t* cand = (uint8_t*)calloc(n, 1u);
    uint8_t* best_e = (uint8_t*)calloc(n, 1u);
    uint8_t* prev_sols = (uint8_t*)calloc(legs * n, 1u);
    if (!mem || !gamma || !inst_llr || !best_post || !c2v || !v2c || !cand || !best_e || !prev_sols) {
        free(mem); free(gamma); free(inst_llr); free(best_post);
        free(c2v); free(v2c); free(cand); free(best_e); free(prev_sols);
        return false;
    }

    for (size_t v = 0; v < n; ++v) {
        mem[v] = prior_llr[v];
        best_post[v] = prior_llr[v];
    }

    bool found_any = false;
    double best_cost = 1e30;
    size_t best_wt = n + 1u;
    size_t total_iters = 0u;
    size_t legs_conv = 0u;
    size_t distinct_sols = 0u;
    size_t best_leg_idx = 0u;

    /* Disordered memory strength range [gamma_min, gamma_max] with negative lower bound
     * (antiferromagnetic memory weights actively destabilize symmetric trapping sets!). */
    const double gamma_uniform = 0.55;
    const double gamma_min = -0.25;
    const double gamma_max = 0.85;

    for (size_t leg = 0; leg < legs; ++leg) {
        /* Configure per-variable memory strength gamma_i for this relay leg */
        if (leg == 0u) {
            for (size_t v = 0; v < n; ++v) {
                gamma[v] = gamma_uniform;
                mem[v] = prior_llr[v];
            }
        } else {
            /* Relay state from previous leg's posterior memory while resetting c2v messages */
            for (size_t v = 0; v < n; ++v) {
                gamma[v] = gamma_min + (gamma_max - gamma_min) * qldpc_rng_uniform(&rng);
                /* Blend relayed memory with prior to keep channel grounding */
                double relayed = 0.5 * mem[v] + 0.5 * prior_llr[v];
                if (relayed > 30.0) relayed = 30.0;
                if (relayed < -30.0) relayed = -30.0;
                mem[v] = relayed;
            }
        }

        memset(c2v, 0, (nnz + 1u) * sizeof(double));
        for (size_t r = 0; r < m; ++r) {
            for (size_t e = H->row_ptr[r]; e < H->row_ptr[r + 1u]; ++e) {
                v2c[e] = mem[H->col_idx[e]];
            }
        }

        bool leg_ok = false;
        for (size_t it = 0; it < iters_per_leg; ++it) {
            total_iters++;
            /* Check-to-variable normalized min-sum update */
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
                    c2v[e] = min_sum_scale * (double)s * mag;
                }
            }

            /* Compute instantaneous posterior LLR_i^(t) and update disordered memory m_i^(t):
             *   m_i^(t) = (1 - gamma_i) * m_i^(t-1) + gamma_i * LLR_i^(t) */
            for (size_t v = 0; v < n; ++v) inst_llr[v] = prior_llr[v];
            for (size_t r = 0; r < m; ++r) {
                for (size_t e = H->row_ptr[r]; e < H->row_ptr[r + 1u]; ++e) {
                    inst_llr[H->col_idx[e]] += c2v[e];
                }
            }
            for (size_t v = 0; v < n; ++v) {
                double updated = (1.0 - gamma[v]) * mem[v] + gamma[v] * inst_llr[v];
                if (updated > 50.0) updated = 50.0;
                if (updated < -50.0) updated = -50.0;
                mem[v] = updated;
                cand[v] = (mem[v] < 0.0) ? 1u : 0u;
            }

            bool match = qldpc_syndrome_matches(H, cand, syn);
            if (!match) {
                for (size_t v = 0; v < n; ++v) cand[v] = (inst_llr[v] < 0.0) ? 1u : 0u;
                match = qldpc_syndrome_matches(H, cand, syn);
            }

            if (match) {
                leg_ok = true;
                legs_conv++;
                bool is_new = true;
                for (size_t s_idx = 0; s_idx < distinct_sols; ++s_idx) {
                    if (memcmp(prev_sols + s_idx * n, cand, n) == 0) {
                        is_new = false;
                        break;
                    }
                }
                if (is_new && distinct_sols < legs) {
                    memcpy(prev_sols + distinct_sols * n, cand, n);
                    distinct_sols++;
                }
                double cost = eval_llr_cost(n, cand, prior_llr);
                size_t wt = eval_hamming_weight(n, cand);
                if (!found_any || cost < best_cost - 1e-12 ||
                    (fabs(cost - best_cost) <= 1e-12 && wt < best_wt)) {
                    found_any = true;
                    best_cost = cost;
                    best_wt = wt;
                    best_leg_idx = leg;
                    memcpy(best_e, cand, n);
                    memcpy(best_post, mem, n * sizeof(double));
                }
                break;
            }

            /* Propagate memory-blended variable-to-check messages */
            for (size_t r = 0; r < m; ++r) {
                for (size_t e = H->row_ptr[r]; e < H->row_ptr[r + 1u]; ++e) {
                    size_t v = H->col_idx[e];
                    v2c[e] = mem[v] - c2v[e];
                }
            }
        }

        if (!leg_ok && leg == 0u) {
            memcpy(best_post, mem, n * sizeof(double));
        }
    }

    /* If no relay leg directly converged on an extreme-weight syndrome, run bit-packed OSD-CS fallback */
    if (!found_any) {
        found_any = qldpc_run_osd_bitpacked(H, syn, best_post, prior_llr, 1u, best_e);
    }

    memcpy(out_corr, best_e, n);
    if (out_total_iters) *out_total_iters = total_iters;
    if (out_tel) {
        out_tel->legs_run = legs;
        out_tel->legs_converged = legs_conv;
        out_tel->distinct_solutions = distinct_sols;
        out_tel->best_leg_index = best_leg_idx;
    }

    free(mem); free(gamma); free(inst_llr); free(best_post);
    free(c2v); free(v2c); free(cand); free(best_e); free(prev_sols);
    return found_any;
}

/* =========================================================================
 * Bit-Packed Erasure Decoder (Peeling + Restricted GF(2) RREF)
 * ========================================================================= */

bool qldpc_decode_erasure_bitpacked(const moonlab_parity_matrix_t* H,
                                    const uint8_t* syndrome,
                                    const uint8_t* erasure_mask,
                                    uint8_t* out_correction,
                                    size_t* out_weight) {
    size_t m = H->num_checks, n = H->num_vars;
    memset(out_correction, 0, n);

    size_t* erased = (size_t*)malloc(n * sizeof(size_t));
    size_t* col_map = (size_t*)malloc(n * sizeof(size_t));
    uint8_t* rem_syn = (uint8_t*)malloc(m);
    uint8_t* active_e = (uint8_t*)calloc(n, 1u);
    if (!erased || !col_map || !rem_syn || !active_e) {
        free(erased); free(col_map); free(rem_syn); free(active_e);
        return false;
    }

    memcpy(rem_syn, syndrome, m);
    for (size_t j = 0; j < n; ++j) active_e[j] = erasure_mask[j] & 1u;

    /* Phase 1: Linear-time iterative peeling of degree-1 erased checks */
    bool peeled = true;
    while (peeled) {
        peeled = false;
        for (size_t r = 0; r < m; ++r) {
            size_t cnt = 0u, lone_v = 0u;
            for (size_t e = H->row_ptr[r]; e < H->row_ptr[r + 1u]; ++e) {
                size_t v = H->col_idx[e];
                if (active_e[v]) {
                    cnt++;
                    lone_v = v;
                    if (cnt > 1u) break;
                }
            }
            if (cnt == 1u) {
                uint8_t val = rem_syn[r] & 1u;
                out_correction[lone_v] = val;
                active_e[lone_v] = 0u;
                if (val) {
                    for (size_t e = H->col_ptr[lone_v]; e < H->col_ptr[lone_v + 1u]; ++e) {
                        rem_syn[H->row_idx[e]] ^= 1u;
                    }
                }
                peeled = true;
            }
        }
    }

    /* Phase 2: Bit-packed GF(2) elimination on remaining unpeeled erasure core */
    size_t ne = 0u;
    for (size_t j = 0; j < n; ++j) {
        col_map[j] = (size_t)-1;
        if (active_e[j]) {
            col_map[j] = ne;
            erased[ne++] = j;
        }
    }

    if (ne > 0u) {
        qldpc_gf2_mat_t* aug = qldpc_gf2_create(m, ne + 1u);
        size_t* piv = (size_t*)calloc(m, sizeof(size_t));
        if (aug && piv) {
            for (size_t r = 0; r < m; ++r) {
                for (size_t e = H->row_ptr[r]; e < H->row_ptr[r + 1u]; ++e) {
                    size_t mc = col_map[H->col_idx[e]];
                    if (mc != (size_t)-1) qldpc_gf2_set(aug, r, mc);
                }
                if (rem_syn[r] & 1u) qldpc_gf2_set(aug, r, ne);
            }
            size_t rank = qldpc_gf2_rref(aug, ne, piv, NULL);
            for (size_t r = 0; r < rank; ++r) {
                out_correction[erased[piv[r]]] = qldpc_gf2_get(aug, r, ne);
            }
        }
        qldpc_gf2_free(aug);
        free(piv);
    }

    bool ok = qldpc_syndrome_matches(H, out_correction, syndrome);
    if (out_weight) *out_weight = eval_hamming_weight(n, out_correction);

    free(erased); free(col_map); free(rem_syn); free(active_e);
    return ok;
}
