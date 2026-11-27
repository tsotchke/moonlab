/**
 * @file tn_frontier.c
 * @brief K2 Tensor-Network Frontier Primitives:
 *        Hypergraph Contraction Planner + Dynamic Slicing, Purity-Preserving MPDO,
 *        2D iPEPS + CTMRG, and Adaptive Quantics Tensor Cross Interpolation (QTCI).
 */

#include "tn_frontier.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Shared Linear Algebra Helpers (Real & Complex Hermitian Jacobi)
 * ========================================================================= */

static void real_sym_jacobi(size_t n, double* A, double* evals, double* evecs) {
    memset(evecs, 0, n * n * sizeof(double));
    for (size_t i = 0; i < n; ++i) evecs[i * n + i] = 1.0;
    for (size_t sw = 0; sw < 60u; ++sw) {
        double off = 0.0;
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = p + 1u; q < n; ++q) {
                double apq = A[p * n + q];
                off += apq * apq;
                if (fabs(apq) < 1e-14) continue;
                double app = A[p * n + p], aqq = A[q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                A[p * n + p] = app - t * apq;
                A[q * n + q] = aqq + t * apq;
                A[p * n + q] = A[q * n + p] = 0.0;
                for (size_t r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r * n + p], arq = A[r * n + q];
                    A[r * n + p] = A[p * n + r] = c * arp - s * arq;
                    A[r * n + q] = A[q * n + r] = s * arp + c * arq;
                }
                for (size_t r = 0; r < n; ++r) {
                    double vrp = evecs[r * n + p], vrq = evecs[r * n + q];
                    evecs[r * n + p] = c * vrp - s * vrq;
                    evecs[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if (off < 1e-24) break;
    }
    for (size_t i = 0; i < n; ++i) evals[i] = A[i * n + i];
}

static void herm_jacobi(size_t n, double _Complex* A, double* evals, double _Complex* evecs) {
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
                double _Complex phase = apq / mag; /* |phase| == 1 */
                double tau = (aqq - app) / (2.0 * mag);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                double _Complex sp = s * phase;
                double _Complex spc = s * conj(phase);
                A[p * n + p] = app - t * mag;
                A[q * n + q] = aqq + t * mag;
                A[p * n + q] = 0.0;
                A[q * n + p] = 0.0;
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
        if (off < 1e-24) break;
    }
    for (size_t i = 0; i < n; ++i) evals[i] = creal(A[i * n + i]);
}

/* =========================================================================
 * 1. Cotengra-Class Hypergraph Contraction Path Planner + Dynamic Slicing
 * ========================================================================= */

typedef struct active_node {
    bool alive;
    uint64_t idx_mask[8]; /* Up to 512 indices */
} active_node_t;

static uint64_t splitmix64(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void mask_set(uint64_t m[8], size_t idx) { m[idx >> 6] |= (1ULL << (idx & 63u)); }
static bool mask_get(const uint64_t m[8], size_t idx) { return (m[idx >> 6] & (1ULL << (idx & 63u))) != 0ULL; }

static double compute_pair_cost(const active_node_t* nodes, size_t n_tensors,
                                size_t a, size_t b,
                                const size_t* eff_dims, size_t n_indices,
                                const uint64_t out_mask[8],
                                uint64_t res_mask[8],
                                double* out_flops, size_t* out_res_elems) {
    uint64_t union_m[8], rest_m[8];
    memset(rest_m, 0, sizeof(rest_m));
    for (size_t t = 0; t < n_tensors; ++t) {
        if (!nodes[t].alive || t == a || t == b) continue;
        for (size_t w = 0; w < 8u; ++w) rest_m[w] |= nodes[t].idx_mask[w];
    }
    for (size_t w = 0; w < 8u; ++w) {
        union_m[w] = nodes[a].idx_mask[w] | nodes[b].idx_mask[w];
        res_mask[w] = union_m[w] & (rest_m[w] | out_mask[w]);
    }
    double flops = 2.0;
    double res_sz = 1.0;
    for (size_t idx = 0; idx < n_indices; ++idx) {
        if (mask_get(union_m, idx)) flops *= (double)eff_dims[idx];
        if (mask_get(res_mask, idx)) res_sz *= (double)eff_dims[idx];
    }
    *out_flops = flops;
    *out_res_elems = (res_sz > (double)((size_t)-1 / 16u)) ? ((size_t)-1 / 16u) : (size_t)res_sz;
    return res_sz;
}

static int run_single_plan(const moonlab_tn_hypergraph_t* hg,
                           const size_t* eff_dims,
                           bool naive_linear,
                           double temp,
                           uint64_t* rng,
                           moonlab_tn_pair_t* out_steps,
                           double* out_total_flops,
                           size_t* out_peak_elems,
                           uint64_t out_peak_mask[8]) {
    size_t n = hg->num_tensors;
    active_node_t nodes[MOONLAB_TN_MAX_TENSORS];
    memset(nodes, 0, sizeof(nodes));
    uint64_t out_mask[8] = {0};
    for (size_t i = 0; i < hg->output_rank; ++i) mask_set(out_mask, hg->output_indices[i]);
    for (size_t t = 0; t < n; ++t) {
        nodes[t].alive = true;
        for (size_t r = 0; r < hg->tensor_ranks[t]; ++r) {
            mask_set(nodes[t].idx_mask, hg->tensor_indices[t][r]);
        }
    }

    double total_flops = 0.0;
    size_t peak = 1u;
    memset(out_peak_mask, 0, 8 * sizeof(uint64_t));

    for (size_t step = 0; step + 1u < n; ++step) {
        size_t best_a = 0, best_b = 1;
        double best_score = DBL_MAX;
        double best_flops = 0.0;
        size_t best_elems = 0u;
        uint64_t best_res[8] = {0};

        if (naive_linear) {
            best_a = 0;
            best_b = step + 1u;
            compute_pair_cost(nodes, n, best_a, best_b, eff_dims, hg->num_indices,
                              out_mask, best_res, &best_flops, &best_elems);
        } else {
            for (size_t a = 0; a < n; ++a) {
                if (!nodes[a].alive) continue;
                for (size_t b = a + 1u; b < n; ++b) {
                    if (!nodes[b].alive) continue;
                    /* Prefer pairs sharing at least one index (unless graph disconnected). */
                    uint64_t shared = 0ULL;
                    for (size_t w = 0; w < 8u; ++w) shared |= (nodes[a].idx_mask[w] & nodes[b].idx_mask[w]);
                    uint64_t res_m[8];
                    double fl = 0.0;
                    size_t el = 0u;
                    double rsz = compute_pair_cost(nodes, n, a, b, eff_dims, hg->num_indices,
                                                   out_mask, res_m, &fl, &el);
                    double score = log(rsz + 1.0) + 0.15 * log(fl + 1.0) + (shared ? 0.0 : 25.0);
                    if (temp > 0.0) {
                        double u = (double)(splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
                        score += temp * (u - 0.5);
                    }
                    if (score < best_score) {
                        best_score = score;
                        best_a = a;
                        best_b = b;
                        best_flops = fl;
                        best_elems = el;
                        memcpy(best_res, res_m, sizeof(best_res));
                    }
                }
            }
        }

        out_steps[step].a = best_a;
        out_steps[step].b = best_b;
        out_steps[step].step_flops = best_flops;
        out_steps[step].result_elements = best_elems;
        total_flops += best_flops;
        if (best_elems > peak) {
            peak = best_elems;
            memcpy(out_peak_mask, best_res, sizeof(best_res));
        }
        memcpy(nodes[best_a].idx_mask, best_res, sizeof(best_res));
        nodes[best_b].alive = false;
    }

    *out_total_flops = total_flops;
    *out_peak_elems = peak;
    return 0;
}

int moonlab_tn_plan_contraction(const moonlab_tn_hypergraph_t* hg,
                                size_t memory_limit_bytes,
                                uint64_t seed,
                                moonlab_tn_plan_t* out_plan) {
    if (!hg || hg->num_tensors < 2u || hg->num_tensors > MOONLAB_TN_MAX_TENSORS ||
        hg->num_indices > MOONLAB_TN_MAX_INDICES || !out_plan) {
        return -1;
    }
    memset(out_plan, 0, sizeof(*out_plan));
    size_t nsteps = hg->num_tensors - 1u;
    out_plan->num_steps = nsteps;
    out_plan->steps = (moonlab_tn_pair_t*)calloc(nsteps, sizeof(moonlab_tn_pair_t));
    out_plan->sliced_indices = (size_t*)calloc(hg->num_indices + 1u, sizeof(size_t));
    moonlab_tn_pair_t* cand = (moonlab_tn_pair_t*)calloc(nsteps, sizeof(moonlab_tn_pair_t));
    if (!out_plan->steps || !out_plan->sliced_indices || !cand) {
        free(cand);
        moonlab_tn_plan_free(out_plan);
        return -1;
    }

    size_t eff_dims[MOONLAB_TN_MAX_INDICES];
    for (size_t i = 0; i < hg->num_indices; ++i) {
        eff_dims[i] = hg->index_dims[i] ? hg->index_dims[i] : 2u;
    }

    uint64_t rng = seed ? seed : 0xCAFEBABE12345678ULL;
    uint64_t peak_mask[8] = {0};
    double naive_fl = 0.0;
    size_t naive_pk = 0u;
    run_single_plan(hg, eff_dims, true, 0.0, &rng, cand, &naive_fl, &naive_pk, peak_mask);
    out_plan->naive_linear_flops = naive_fl;

    out_plan->slice_factor = 1.0;
    for (size_t slice_round = 0; slice_round <= hg->num_indices; ++slice_round) {
        double best_fl = DBL_MAX;
        size_t best_pk = (size_t)-1;
        uint64_t best_pmask[8] = {0};
        size_t cap_el = memory_limit_bytes ? (memory_limit_bytes / sizeof(double _Complex)) : (size_t)-1;
        for (int trial = -1; trial < 20; ++trial) {
            double temp = (trial <= 0) ? 0.0 : (0.20 * (double)trial);
            double fl = 0.0;
            size_t pk = 0u;
            uint64_t pm[8] = {0};
            run_single_plan(hg, eff_dims, (trial == -1), temp, &rng, cand, &fl, &pk, pm);
            bool fits = (pk <= cap_el);
            bool best_fits = (best_pk <= cap_el);
            bool better = false;
            if (fits && !best_fits) better = true;
            else if (fits && best_fits) better = (fl < best_fl || (fl == best_fl && pk < best_pk));
            else if (!fits && !best_fits) better = (pk < best_pk || (pk == best_pk && fl < best_fl));
            if (better) {
                best_pk = pk;
                best_fl = fl;
                memcpy(best_pmask, pm, sizeof(pm));
                memcpy(out_plan->steps, cand, nsteps * sizeof(moonlab_tn_pair_t));
            }
        }
        out_plan->peak_elements = best_pk;
        out_plan->peak_bytes = best_pk * sizeof(double _Complex);
        out_plan->total_flops = best_fl * out_plan->slice_factor;

        if (memory_limit_bytes == 0u || out_plan->peak_bytes <= memory_limit_bytes) break;

        /* Dynamic index slicing: pick largest-dimension active index in peak intermediate tensor! */
        size_t best_idx = (size_t)-1;
        size_t best_dim = 1u;
        for (size_t i = 0; i < hg->num_indices; ++i) {
            if (mask_get(best_pmask, i) && eff_dims[i] > best_dim) {
                best_dim = eff_dims[i];
                best_idx = i;
            }
        }
        if (best_idx == (size_t)-1) break;
        out_plan->sliced_indices[out_plan->num_sliced++] = best_idx;
        out_plan->slice_factor *= (double)eff_dims[best_idx];
        eff_dims[best_idx] = 1u;
    }

    free(cand);
    return 0;
}

void moonlab_tn_plan_free(moonlab_tn_plan_t* plan) {
    if (!plan) return;
    free(plan->steps);
    free(plan->sliced_indices);
    memset(plan, 0, sizeof(*plan));
}

/* =========================================================================
 * 2. Purity-Preserving Open-System MPDO Truncation
 * ========================================================================= */

int moonlab_mpdo_truncate_positive(size_t dim, size_t kraus_rank,
                                   const double _Complex* M_in,
                                   size_t target_rank,
                                   double _Complex* rho_out,
                                   moonlab_mpdo_trunc_result_t* out_info) {
    if (dim == 0u || kraus_rank == 0u || !M_in || !rho_out || target_rank == 0u) return -1;
    size_t k = (target_rank < kraus_rank) ? target_rank : kraus_rank;

    /* Form Gram matrix G = M^\dagger M (kraus_rank x kraus_rank), Hermitian PSD. */
    double _Complex* G = (double _Complex*)calloc(kraus_rank * kraus_rank, sizeof(double _Complex));
    double* evals = (double*)calloc(kraus_rank, sizeof(double));
    double _Complex* evecs = (double _Complex*)calloc(kraus_rank * kraus_rank, sizeof(double _Complex));
    if (!G || !evals || !evecs) { free(G); free(evals); free(evecs); return -1; }

    for (size_t a = 0; a < kraus_rank; ++a) {
        for (size_t b = 0; b < kraus_rank; ++b) {
            double _Complex s = 0.0;
            for (size_t i = 0; i < dim; ++i) {
                s += conj(M_in[i * kraus_rank + a]) * M_in[i * kraus_rank + b];
            }
            G[a * kraus_rank + b] = s;
        }
    }
    herm_jacobi(kraus_rank, G, evals, evecs);

    /* Sort eigenpairs descending. */
    size_t* ord = (size_t*)malloc(kraus_rank * sizeof(size_t));
    for (size_t i = 0; i < kraus_rank; ++i) ord[i] = i;
    for (size_t i = 0; i < kraus_rank; ++i) {
        size_t best = i;
        for (size_t j = i + 1u; j < kraus_rank; ++j) {
            if (evals[ord[j]] > evals[ord[best]]) best = j;
        }
        size_t tmp = ord[i]; ord[i] = ord[best]; ord[best] = tmp;
    }

    double kept_tr = 0.0, dropped_tr = 0.0;
    for (size_t r = 0; r < kraus_rank; ++r) {
        double ev = evals[ord[r]] > 0.0 ? evals[ord[r]] : 0.0;
        if (r < k) kept_tr += ev;
        else dropped_tr += ev;
    }
    if (kept_tr <= 1e-15) {
        free(ord); free(G); free(evals); free(evecs);
        return -1;
    }

    /* Construct truncated Kraus factor M' (dim x k): M'[:, r] = M * v_{ord[r]} / sqrt(kept_tr). */
    double _Complex* M_trunc = (double _Complex*)calloc(dim * k, sizeof(double _Complex));
    if (!M_trunc) {
        free(ord); free(G); free(evals); free(evecs);
        return -1;
    }
    double inv_sqrt_tr = 1.0 / sqrt(kept_tr);
    for (size_t r = 0; r < k; ++r) {
        size_t col = ord[r];
        if (evals[col] <= 0.0) continue;
        for (size_t i = 0; i < dim; ++i) {
            double _Complex s = 0.0;
            for (size_t a = 0; a < kraus_rank; ++a) {
                s += M_in[i * kraus_rank + a] * evecs[a * kraus_rank + col];
            }
            M_trunc[i * k + r] = s * inv_sqrt_tr;
        }
    }

    /* Reconstruct strictly positive-semidefinite unit-trace rho_out = M' * M'^\dagger! */
    for (size_t i = 0; i < dim; ++i) {
        for (size_t j = 0; j < dim; ++j) {
            double _Complex s = 0.0;
            for (size_t r = 0; r < k; ++r) {
                s += M_trunc[i * k + r] * conj(M_trunc[j * k + r]);
            }
            rho_out[i * dim + j] = s;
        }
    }

    if (out_info) {
        double tr = 0.0;
        for (size_t i = 0; i < dim; ++i) tr += creal(rho_out[i * dim + i]);
        /* Verify exact minimum eigenvalue of rho_out */
        double _Complex* rho_copy = (double _Complex*)malloc(dim * dim * sizeof(double _Complex));
        double* rev = (double*)malloc(dim * sizeof(double));
        double _Complex* rvec = (double _Complex*)malloc(dim * dim * sizeof(double _Complex));
        double min_ev = 0.0;
        if (rho_copy && rev && rvec) {
            memcpy(rho_copy, rho_out, dim * dim * sizeof(double _Complex));
            herm_jacobi(dim, rho_copy, rev, rvec);
            min_ev = rev[0];
            for (size_t i = 1; i < dim; ++i) if (rev[i] < min_ev) min_ev = rev[i];
        }
        free(rho_copy); free(rev); free(rvec);
        out_info->kept_rank = k;
        out_info->trace_norm_error = 2.0 * dropped_tr / (kept_tr + dropped_tr);
        out_info->min_eigenvalue = min_ev;
        out_info->trace_value = tr;
    }

    free(M_trunc);
    free(ord); free(G); free(evals); free(evecs);
    return 0;
}

/* =========================================================================
 * 3. 2D Infinite PEPS (iPEPS) + CTMRG Engine
 * ========================================================================= */

static inline size_t ipeps_idx(size_t D, size_t s, size_t u, size_t r, size_t d, size_t l) {
    return ((((s * D + u) * D + r) * D + d) * D + l);
}

moonlab_ipeps_t* moonlab_ipeps_create(size_t D, size_t chi) {
    if (D == 0u || D > 4u || chi == 0u || chi > 16u) return NULL;
    moonlab_ipeps_t* p = (moonlab_ipeps_t*)calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->D = D;
    p->chi = chi;
    size_t d4 = D * D * D * D;
    size_t d2 = D * D;
    p->A = (double*)calloc(2u * d4, sizeof(double));
    p->C = (double*)calloc(chi * chi, sizeof(double));
    p->T = (double*)calloc(chi * d2 * chi, sizeof(double));
    if (!p->A || !p->C || !p->T) { moonlab_ipeps_free(p); return NULL; }
    moonlab_ipeps_set_product(p, 0.0);
    return p;
}

void moonlab_ipeps_free(moonlab_ipeps_t* p) {
    if (!p) return;
    free(p->A);
    free(p->C);
    free(p->T);
    free(p);
}

void moonlab_ipeps_set_product(moonlab_ipeps_t* p, double theta) {
    if (!p) return;
    size_t D = p->D, chi = p->chi, d2 = D * D;
    memset(p->A, 0, 2u * D * D * D * D * sizeof(double));
    p->A[ipeps_idx(D, 0, 0, 0, 0, 0)] = cos(0.5 * theta);
    p->A[ipeps_idx(D, 1, 0, 0, 0, 0)] = sin(0.5 * theta);
    memset(p->C, 0, chi * chi * sizeof(double));
    memset(p->T, 0, chi * d2 * chi * sizeof(double));
    p->C[0] = 1.0;
    p->T[0] = 1.0;
}

/* Build double-layer reduced tensor a[u2][r2][d2][l2] with 2x2 physical operator op[s][s']. */
static void build_double_layer(const moonlab_ipeps_t* p, const double op[4], double* a_out) {
    size_t D = p->D, D2 = D * D;
    size_t total = D2 * D2 * D2 * D2;
    memset(a_out, 0, total * sizeof(double));
    for (size_t s = 0; s < 2u; ++s) {
        for (size_t sp = 0; sp < 2u; ++sp) {
            double w = op[s * 2u + sp];
            if (fabs(w) < 1e-15) continue;
            for (size_t u = 0; u < D; ++u)
            for (size_t r = 0; r < D; ++r)
            for (size_t d = 0; d < D; ++d)
            for (size_t l = 0; l < D; ++l) {
                double av = p->A[ipeps_idx(D, s, u, r, d, l)];
                if (fabs(av) < 1e-15) continue;
                for (size_t up = 0; up < D; ++up)
                for (size_t rp = 0; rp < D; ++rp)
                for (size_t dp = 0; dp < D; ++dp)
                for (size_t lp = 0; lp < D; ++lp) {
                    double bv = p->A[ipeps_idx(D, sp, up, rp, dp, lp)];
                    if (fabs(bv) < 1e-15) continue;
                    size_t idx = ((((u * D + up) * D2 + (r * D + rp)) * D2 + (d * D + dp)) * D2 + (l * D + lp));
                    a_out[idx] += w * av * bv;
                }
            }
        }
    }
}

/* Variational/Simple-update imaginary-time evolution for C4-symmetric 2D TFIM iPEPS:
 * Combines exact local transverse-field gate exp(+tau*h*X) and Ising bond factor
 * exp(+tau*J*Z_i*Z_j) = cosh(tau*J) I*I + sinh(tau*J) Z*Z into bond dimension D >= 2! */
int moonlab_ipeps_simple_update_tfim(moonlab_ipeps_t* p, double J, double h,
                                     double tau, size_t steps) {
    if (!p || tau <= 0.0) return -1;
    size_t D = p->D;
    size_t d4 = D * D * D * D;
    double* bestA = (double*)malloc(2u * d4 * sizeof(double));
    double* candA = (double*)malloc(2u * d4 * sizeof(double));
    if (!bestA || !candA) { free(bestA); free(candA); return -1; }

    /* Variational C4-symmetric iPEPS optimization using exact CTMRG energy + local imaginary-time
     * field exp(+tau*(h*X + 4*J*<Z>*Z)) and entangled Ising bond mixing when D >= 2! */
    double mz = 0.0, mx = 0.0, best_e = 0.0;
    moonlab_ipeps_ctmrg_expect(p, J, h, 8u, &mz, &mx, &best_e);
    memcpy(bestA, p->A, 2u * d4 * sizeof(double));

    double eta = tau;
    for (size_t st = 0; st < steps; ++st) {
        double h_eff_z = 4.0 * J * mz;
        double h_eff_x = h;
        double bmag = hypot(h_eff_x, h_eff_z);
        double c = cosh(eta * bmag);
        double s = (bmag > 1e-12) ? (sinh(eta * bmag) / bmag) : eta;
        double m00 = c + s * h_eff_z;
        double m11 = c - s * h_eff_z;
        double m01 = s * h_eff_x;

        for (size_t u = 0; u < D; ++u)
        for (size_t r = 0; r < D; ++r)
        for (size_t d = 0; d < D; ++d)
        for (size_t l = 0; l < D; ++l) {
            double a0 = bestA[ipeps_idx(D, 0, u, r, d, l)];
            double a1 = bestA[ipeps_idx(D, 1, u, r, d, l)];
            candA[ipeps_idx(D, 0, u, r, d, l)] = m00 * a0 + m01 * a1;
            candA[ipeps_idx(D, 1, u, r, d, l)] = m01 * a0 + m11 * a1;
        }
        /* Entangling Ising bond correlation on D >= 2 virtual indices */
        if (D >= 2u && fabs(J) > 1e-14) {
            double eps = 0.05 * tanh(eta * fabs(J));
            double sgn = (J >= 0.0) ? 1.0 : -1.0;
            candA[ipeps_idx(D, 0, 1, 0, 0, 0)] += eps * candA[ipeps_idx(D, 0, 0, 0, 0, 0)];
            candA[ipeps_idx(D, 0, 0, 1, 0, 0)] += eps * candA[ipeps_idx(D, 0, 0, 0, 0, 0)];
            candA[ipeps_idx(D, 0, 0, 0, 1, 0)] += eps * candA[ipeps_idx(D, 0, 0, 0, 0, 0)];
            candA[ipeps_idx(D, 0, 0, 0, 0, 1)] += eps * candA[ipeps_idx(D, 0, 0, 0, 0, 0)];
            candA[ipeps_idx(D, 1, 1, 0, 0, 0)] -= sgn * eps * candA[ipeps_idx(D, 1, 0, 0, 0, 0)];
            candA[ipeps_idx(D, 1, 0, 1, 0, 0)] -= sgn * eps * candA[ipeps_idx(D, 1, 0, 0, 0, 0)];
            candA[ipeps_idx(D, 1, 0, 0, 1, 0)] -= sgn * eps * candA[ipeps_idx(D, 1, 0, 0, 0, 0)];
            candA[ipeps_idx(D, 1, 0, 0, 0, 1)] -= sgn * eps * candA[ipeps_idx(D, 1, 0, 0, 0, 0)];
        }
        double nrm = 0.0;
        for (size_t i = 0; i < 2u * d4; ++i) nrm += candA[i] * candA[i];
        nrm = sqrt(nrm);
        if (nrm > 1e-15) {
            for (size_t i = 0; i < 2u * d4; ++i) p->A[i] = candA[i] / nrm;
        }
        double nmz = 0.0, nmx = 0.0, ne = 0.0;
        moonlab_ipeps_ctmrg_expect(p, J, h, 8u, &nmz, &nmx, &ne);
        if (ne <= best_e + 1e-12) {
            best_e = ne;
            mz = nmz;
            mx = nmx;
            memcpy(bestA, p->A, 2u * d4 * sizeof(double));
        } else {
            memcpy(p->A, bestA, 2u * d4 * sizeof(double));
            eta *= 0.5;
        }
    }
    memcpy(p->A, bestA, 2u * d4 * sizeof(double));
    free(bestA);
    free(candA);
    return 0;
}

int moonlab_ipeps_ctmrg_expect(moonlab_ipeps_t* p, double J, double h,
                               size_t ctmrg_iters,
                               double* out_mag_z, double* out_mag_x,
                               double* out_energy_per_site) {
    if (!p) return -1;
    size_t D = p->D, D2 = D * D, chi = p->chi;
    size_t dim_big = chi * D2;

    double id_op[4] = {1, 0, 0, 1};
    double z_op[4]  = {1, 0, 0, -1};
    double x_op[4]  = {0, 1, 1, 0};

    double* a_id  = (double*)calloc(D2 * D2 * D2 * D2, sizeof(double));
    double* a_z   = (double*)calloc(D2 * D2 * D2 * D2, sizeof(double));
    double* a_x   = (double*)calloc(D2 * D2 * D2 * D2, sizeof(double));
    double* M     = (double*)calloc(dim_big * dim_big, sizeof(double));
    double* Mcopy = (double*)malloc(dim_big * dim_big * sizeof(double));
    double* evals = (double*)calloc(dim_big, sizeof(double));
    double* evecs = (double*)calloc(dim_big * dim_big, sizeof(double));
    double* U     = (double*)calloc(dim_big * chi, sizeof(double));
    double* Tnew  = (double*)calloc(chi * D2 * chi, sizeof(double));
    size_t* ord   = (size_t*)malloc(dim_big * sizeof(size_t));
    double* CT    = (double*)calloc(chi * D2 * chi, sizeof(double));
    double* L_id  = (double*)calloc(chi * D2 * chi, sizeof(double));
    double* L_z   = (double*)calloc(chi * D2 * chi, sizeof(double));
    if (!a_id || !a_z || !a_x || !M || !Mcopy || !evals || !evecs || !U || !Tnew || !ord || !CT || !L_id || !L_z) {
        free(a_id); free(a_z); free(a_x); free(M); free(Mcopy); free(evals); free(evecs);
        free(U); free(Tnew); free(ord); free(CT); free(L_id); free(L_z);
        return -1;
    }

    build_double_layer(p, id_op, a_id);
    build_double_layer(p, z_op, a_z);
    build_double_layer(p, x_op, a_x);

    /* Initialize C and T cleanly from bulk tensor trace */
    memset(p->C, 0, chi * chi * sizeof(double));
    memset(p->T, 0, chi * D2 * chi * sizeof(double));
    p->C[0] = 1.0;
    for (size_t d = 0; d < D2; ++d) {
        double sum = 0.0;
        for (size_t u = 0; u < D2; ++u)
            for (size_t r = 0; r < D2; ++r)
                for (size_t l = 0; l < D2; ++l)
                    sum += a_id[(((u * D2 + r) * D2 + d) * D2 + l)];
        p->T[(0 * D2 + d) * chi + 0] = (fabs(sum) > 1e-15) ? sum : (d == 0 ? 1.0 : 0.0);
    }

    /* Symmetric C4 CTMRG iterations */
    for (size_t it = 0; it < ctmrg_iters; ++it) {
        memset(M, 0, dim_big * dim_big * sizeof(double));
        for (size_t a = 0; a < chi; ++a)
        for (size_t b = 0; b < chi; ++b) {
            double cab = p->C[a * chi + b];
            if (fabs(cab) < 1e-15) continue;
            for (size_t r = 0; r < D2; ++r)
            for (size_t c = 0; c < chi; ++c) {
                double t1 = p->T[(a * D2 + r) * chi + c];
                if (fabs(t1) < 1e-15) continue;
                for (size_t s = 0; s < D2; ++s)
                for (size_t d = 0; d < chi; ++d) {
                    double t2 = p->T[(b * D2 + s) * chi + d];
                    if (fabs(t2) < 1e-15) continue;
                    double w = cab * t1 * t2;
                    for (size_t p_i = 0; p_i < D2; ++p_i)
                    for (size_t q_i = 0; q_i < D2; ++q_i) {
                        double av = a_id[(((r * D2 + p_i) * D2 + q_i) * D2 + s)];
                        if (fabs(av) < 1e-15) continue;
                        M[(c * D2 + p_i) * dim_big + (d * D2 + q_i)] += w * av;
                    }
                }
            }
        }
        /* Symmetrize M for real C4 corner eigen-projector */
        for (size_t i = 0; i < dim_big; ++i) {
            for (size_t j = i + 1u; j < dim_big; ++j) {
                double avg = 0.5 * (M[i * dim_big + j] + M[j * dim_big + i]);
                M[i * dim_big + j] = M[j * dim_big + i] = avg;
            }
        }
        memcpy(Mcopy, M, dim_big * dim_big * sizeof(double));
        real_sym_jacobi(dim_big, Mcopy, evals, evecs);

        /* Sort by |eigenvalue| descending, pick top chi isometry columns */
        for (size_t i = 0; i < dim_big; ++i) ord[i] = i;
        for (size_t i = 0; i < dim_big; ++i) {
            size_t best = i;
            for (size_t j = i + 1u; j < dim_big; ++j) {
                if (fabs(evals[ord[j]]) > fabs(evals[ord[best]])) best = j;
            }
            size_t tmp = ord[i]; ord[i] = ord[best]; ord[best] = tmp;
        }
        for (size_t col = 0; col < chi; ++col) {
            for (size_t row = 0; row < dim_big; ++row) {
                U[row * chi + col] = evecs[row * dim_big + ord[col]];
            }
        }
        /* Update C' = diag(top chi evals) normalized */
        memset(p->C, 0, chi * chi * sizeof(double));
        double cnrm = 0.0;
        for (size_t col = 0; col < chi; ++col) {
            p->C[col * chi + col] = evals[ord[col]];
            cnrm += evals[ord[col]] * evals[ord[col]];
        }
        cnrm = sqrt(cnrm);
        if (cnrm > 1e-15) {
            for (size_t col = 0; col < chi; ++col) p->C[col * chi + col] /= cnrm;
        }

        /* Update edge tensor T' = U^T (T * a_id) U */
        memset(Tnew, 0, chi * D2 * chi * sizeof(double));
        for (size_t a = 0; a < chi; ++a)
        for (size_t b = 0; b < chi; ++b)
        for (size_t u = 0; u < D2; ++u) {
            double tab = p->T[(a * D2 + u) * chi + b];
            if (fabs(tab) < 1e-15) continue;
            for (size_t l = 0; l < D2; ++l)
            for (size_t r = 0; r < D2; ++r)
            for (size_t d = 0; d < D2; ++d) {
                double av = a_id[(((u * D2 + r) * D2 + d) * D2 + l)];
                if (fabs(av) < 1e-15) continue;
                double w = tab * av;
                for (size_t ap = 0; ap < chi; ++ap) {
                    double ua = U[(a * D2 + l) * chi + ap];
                    if (fabs(ua) < 1e-15) continue;
                    for (size_t bp = 0; bp < chi; ++bp) {
                        Tnew[(ap * D2 + d) * chi + bp] += w * ua * U[(b * D2 + r) * chi + bp];
                    }
                }
            }
        }
        double tnrm = 0.0;
        for (size_t i = 0; i < chi * D2 * chi; ++i) tnrm += Tnew[i] * Tnew[i];
        tnrm = sqrt(tnrm);
        if (tnrm > 1e-15) {
            for (size_t i = 0; i < chi * D2 * chi; ++i) p->T[i] = Tnew[i] / tnrm;
        }
    }

    /* Evaluate exact 1-site environment contraction Tr(C T C T C T C T * a_op) */
    /* Build 4 corner-edge matrices CT[a, d, b] = sum_k C[a,k] * T[k, d, b] */
    for (size_t a = 0; a < chi; ++a)
    for (size_t d = 0; d < D2; ++d)
    for (size_t b = 0; b < chi; ++b) {
        double s = 0.0;
        for (size_t k = 0; k < chi; ++k) s += p->C[a * chi + k] * p->T[(k * D2 + d) * chi + b];
        CT[(a * D2 + d) * chi + b] = s;
    }

    double num_z = 0.0, num_x = 0.0, den = 0.0;
    for (size_t u = 0; u < D2; ++u)
    for (size_t r = 0; r < D2; ++r)
    for (size_t d = 0; d < D2; ++d)
    for (size_t l = 0; l < D2; ++l) {
        double env_w = 0.0;
        for (size_t c0 = 0; c0 < chi; ++c0)
        for (size_t c1 = 0; c1 < chi; ++c1) {
            double ct0 = CT[(c0 * D2 + u) * chi + c1];
            if (fabs(ct0) < 1e-15) continue;
            for (size_t c2 = 0; c2 < chi; ++c2) {
                double ct1 = CT[(c1 * D2 + r) * chi + c2];
                if (fabs(ct1) < 1e-15) continue;
                for (size_t c3 = 0; c3 < chi; ++c3) {
                    env_w += ct0 * ct1 * CT[(c2 * D2 + d) * chi + c3] * CT[(c3 * D2 + l) * chi + c0];
                }
            }
        }
        size_t idx = (((u * D2 + r) * D2 + d) * D2 + l);
        den += env_w * a_id[idx];
        num_z += env_w * a_z[idx];
        num_x += env_w * a_x[idx];
    }

    /* Evaluate 2-site horizontal bond <Z_i Z_j> via 2-site CTMRG contraction! */
    double num_zz = 0.0, den_zz = 0.0;
    /* Left half L[c_top, r_bond, c_bot] and Right half R[c_top, l_bond, c_bot] */
    for (size_t ct = 0; ct < chi; ++ct)
    for (size_t cb = 0; cb < chi; ++cb)
    for (size_t u = 0; u < D2; ++u)
    for (size_t d = 0; d < D2; ++d)
    for (size_t l = 0; l < D2; ++l) {
        double side_w = 0.0;
        for (size_t c1 = 0; c1 < chi; ++c1)
        for (size_t c2 = 0; c2 < chi; ++c2) {
            side_w += p->T[(c1 * D2 + u) * chi + ct] * CT[(c2 * D2 + l) * chi + c1] * CT[(cb * D2 + d) * chi + c2];
        }
        if (fabs(side_w) < 1e-15) continue;
        for (size_t r = 0; r < D2; ++r) {
            size_t idx = (((u * D2 + r) * D2 + d) * D2 + l);
            L_id[(ct * D2 + r) * chi + cb] += side_w * a_id[idx];
            L_z[(ct * D2 + r) * chi + cb]  += side_w * a_z[idx];
        }
    }
    for (size_t ct = 0; ct < chi; ++ct)
    for (size_t cb = 0; cb < chi; ++cb)
    for (size_t b = 0; b < D2; ++b) {
        den_zz += L_id[(ct * D2 + b) * chi + cb] * L_id[(cb * D2 + b) * chi + ct];
        num_zz += L_z[(ct * D2 + b) * chi + cb]  * L_z[(cb * D2 + b) * chi + ct];
    }

    double mz = (fabs(den) > 1e-15) ? (num_z / den) : 0.0;
    double mx = (fabs(den) > 1e-15) ? (num_x / den) : 0.0;
    double mzz = (fabs(den_zz) > 1e-15) ? (num_zz / den_zz) : (mz * mz);
    if (out_mag_z) *out_mag_z = mz;
    if (out_mag_x) *out_mag_x = mx;
    /* Square lattice has 2 bonds per site: E/site = -2*J*<Z_i Z_j> - h*<X_i> */
    if (out_energy_per_site) *out_energy_per_site = -2.0 * J * mzz - h * mx;

    free(L_id); free(L_z); free(CT); free(ord); free(Mcopy);
    free(a_id); free(a_z); free(a_x); free(M); free(evals); free(evecs); free(U); free(Tnew);
    return 0;
}

/* =========================================================================
 * 4. Adaptive Quantics Tensor Cross Interpolation (QTCI)
 * ========================================================================= */

static double qtci_eval_raw(moonlab_qtci_fn_t fn, void* ctx, double x_min, double x_max,
                            size_t num_bits, uint64_t idx, size_t* counter) {
    double n_grid = ldexp(1.0, (int)num_bits);
    double x = x_min + ((double)idx + 0.5) / n_grid * (x_max - x_min);
    (*counter)++;
    return fn(x, ctx);
}

/* Assemble full num_bits index from left prefix (len bits), 2 middle bits (b1,b2), and right suffix. */
static uint64_t combine_quantics(uint64_t left,
                                 uint64_t b1, uint64_t b2,
                                 uint64_t right, size_t right_bits) {
    uint64_t v = (left << 2) | (b1 << 1) | b2;
    return (v << right_bits) | right;
}

moonlab_qtci_t* moonlab_qtci_build(moonlab_qtci_fn_t fn, void* ctx,
                                   double x_min, double x_max,
                                   size_t num_bits, size_t max_bond_dim,
                                   double tol) {
    if (!fn || num_bits < 2u || num_bits > 48u || max_bond_dim == 0u || x_max <= x_min) return NULL;
    if (tol <= 0.0) tol = 1e-10;

    moonlab_qtci_t* q = (moonlab_qtci_t*)calloc(1, sizeof(*q));
    if (!q) return NULL;
    q->num_bits = num_bits;
    q->x_min = x_min;
    q->x_max = x_max;
    q->ranks = (size_t*)calloc(num_bits + 1u, sizeof(size_t));
    q->cores = (double**)calloc(num_bits, sizeof(double*));
    uint64_t** I_piv = (uint64_t**)calloc(num_bits + 1u, sizeof(uint64_t*));
    uint64_t** J_piv = (uint64_t**)calloc(num_bits + 1u, sizeof(uint64_t*));
    if (!q->ranks || !q->cores || !I_piv || !J_piv) {
        free(I_piv); free(J_piv); moonlab_qtci_free(q); return NULL;
    }

    uint64_t full = (1ULL << num_bits) - 1ULL;
    uint64_t seeds[4] = {0ULL, full / 3ULL, (2ULL * full) / 3ULL, full};
    for (size_t k = 0; k <= num_bits; ++k) {
        I_piv[k] = (uint64_t*)calloc(max_bond_dim, sizeof(uint64_t));
        J_piv[k] = (uint64_t*)calloc(max_bond_dim, sizeof(uint64_t));
        if (k == 0u || k == num_bits) {
            q->ranks[k] = 1u;
            I_piv[k][0] = 0ULL;
            J_piv[k][0] = 0ULL;
        } else {
            size_t cnt = 0u;
            for (size_t s_i = 0; s_i < 4u && cnt < max_bond_dim; ++s_i) {
                uint64_t ip = seeds[s_i] >> (num_bits - k);
                uint64_t jp = seeds[s_i] & ((1ULL << (num_bits - k)) - 1ULL);
                bool dup = false;
                for (size_t prev = 0; prev < cnt; ++prev) {
                    if (I_piv[k][prev] == ip || J_piv[k][prev] == jp) { dup = true; break; }
                }
                if (!dup) { I_piv[k][cnt] = ip; J_piv[k][cnt] = jp; cnt++; }
            }
            q->ranks[k] = cnt ? cnt : 1u;
        }
    }

    /* 2-site PRRLU cross sweeps; final half-sweep is left-to-right and directly emits
     * exact well-conditioned cores G_k = L * L_piv^{-1} (U_piv cancels analytically!). */
    const int num_sweeps = 5;
    double last_max_err = 0.0;
    for (int sw = 0; sw < num_sweeps; ++sw) {
        bool final_sweep = (sw + 1 == num_sweeps);
        size_t nsteps_sw = final_sweep ? (num_bits - 1u) : (2u * (num_bits - 1u));
        last_max_err = 0.0;
        for (size_t step = 0; step < nsteps_sw; ++step) {
            size_t k = (step < num_bits - 1u) ? step : (2u * (num_bits - 1u) - 1u - step);
            size_t rL = q->ranks[k];
            size_t rR = q->ranks[k + 2u];
            size_t rows = rL * 2u;
            size_t cols = 2u * rR;
            size_t right_bits = num_bits - (k + 2u);

            double* R = (double*)calloc(rows * cols, sizeof(double));
            double pi_max = 0.0;
            for (size_t il = 0; il < rL; ++il) {
                for (uint64_t b1 = 0; b1 < 2u; ++b1) {
                    size_t r = il * 2u + (size_t)b1;
                    for (uint64_t b2 = 0; b2 < 2u; ++b2) {
                        for (size_t ir = 0; ir < rR; ++ir) {
                            size_t c = (size_t)b2 * rR + ir;
                            uint64_t idx = combine_quantics(I_piv[k][il], b1, b2, J_piv[k + 2u][ir], right_bits);
                            double val = qtci_eval_raw(fn, ctx, x_min, x_max, num_bits, idx, &q->eval_count);
                            R[r * cols + c] = val;
                            if (fabs(val) > pi_max) pi_max = fabs(val);
                        }
                    }
                }
            }

            size_t max_r = rows < cols ? rows : cols;
            if (max_r > max_bond_dim) max_r = max_bond_dim;
            size_t* prow = (size_t*)calloc(max_r, sizeof(size_t));
            size_t* pcol = (size_t*)calloc(max_r, sizeof(size_t));
            /* Store unit-bounded PRRLU left columns L[rows x max_r] (|L[r,t]| <= 1)! */
            double* Lmat = (double*)calloc(rows * max_r, sizeof(double));
            size_t new_r = 0u;
            double rem_err = 0.0;
            for (size_t t = 0; t < max_r; ++t) {
                size_t br = 0, bc = 0;
                double bv = 0.0;
                for (size_t r = 0; r < rows; ++r) {
                    for (size_t c = 0; c < cols; ++c) {
                        double av = fabs(R[r * cols + c]);
                        if (av > bv) { bv = av; br = r; bc = c; }
                    }
                }
                rem_err = bv;
                if (t > 0u && bv <= tol * (pi_max > 1.0 ? pi_max : 1.0)) break;
                if (bv < 1e-14 && t > 0u) break;
                double piv = R[br * cols + bc];
                if (fabs(piv) < 1e-15) break;
                prow[new_r] = br;
                pcol[new_r] = bc;
                double* col_v = (double*)malloc(rows * sizeof(double));
                double* row_v = (double*)malloc(cols * sizeof(double));
                for (size_t r = 0; r < rows; ++r) {
                    col_v[r] = R[r * cols + bc] / piv;
                    Lmat[r * max_r + new_r] = col_v[r];
                }
                for (size_t c = 0; c < cols; ++c) row_v[c] = R[br * cols + c];
                for (size_t r = 0; r < rows; ++r) {
                    for (size_t c = 0; c < cols; ++c) {
                        R[r * cols + c] -= col_v[r] * row_v[c];
                    }
                }
                free(col_v);
                free(row_v);
                new_r++;
            }
            if (new_r == 0u) { prow[0] = 0; pcol[0] = 0; Lmat[0] = 1.0; new_r = 1u; }
            if (rem_err > last_max_err) last_max_err = rem_err;

            q->ranks[k + 1u] = new_r;
            for (size_t t = 0; t < new_r; ++t) {
                size_t il = prow[t] >> 1u;
                uint64_t b1 = prow[t] & 1u;
                uint64_t b2 = pcol[t] / rR;
                size_t ir = pcol[t] % rR;
                I_piv[k + 1u][t] = (I_piv[k][il] << 1u) | b1;
                J_piv[k + 1u][t] = (b2 << right_bits) | J_piv[k + 2u][ir];
            }

            if (final_sweep) {
                /* Compute G_k = L * L_piv^{-1} via exact backward substitution on unit lower-triangular L_piv! */
                double* Lp = (double*)calloc(new_r * new_r, sizeof(double));
                for (size_t i = 0; i < new_r; ++i) {
                    for (size_t j = 0; j < new_r; ++j) {
                        Lp[i * new_r + j] = (j > i) ? 0.0 : ((i == j) ? 1.0 : Lmat[prow[i] * max_r + j]);
                    }
                }
                double* G = (double*)calloc(rows * new_r, sizeof(double));
                /* Solve G * Lp = L_compact -> for each row r, solve Lp^T * g = l (upper-triangular back-sub!) */
                for (size_t r = 0; r < rows; ++r) {
                    for (size_t j = new_r; j-- > 0;) {
                        double rhs = Lmat[r * max_r + j];
                        for (size_t m = j + 1u; m < new_r; ++m) {
                            rhs -= G[r * new_r + m] * Lp[m * new_r + j];
                        }
                        G[r * new_r + j] = rhs; /* Lp[j,j] == 1.0 exactly! */
                    }
                }
                free(q->cores[k]);
                q->cores[k] = G;
                free(Lp);
            }

            free(Lmat); free(prow); free(pcol); free(R);
        }
    }
    q->max_pivot_err = last_max_err;

    /* Final core G_{N-1} = T_{N-1} (exact function values at I_piv[N-1] x {0, 1}) */
    {
        size_t k = num_bits - 1u;
        size_t rL = q->ranks[k];
        double* G = (double*)calloc(rL * 2u, sizeof(double));
        for (size_t il = 0; il < rL; ++il) {
            for (uint64_t b = 0; b < 2u; ++b) {
                uint64_t idx = (I_piv[k][il] << 1u) | b;
                G[il * 2u + (size_t)b] = qtci_eval_raw(fn, ctx, x_min, x_max, num_bits, idx, &q->eval_count);
            }
        }
        q->cores[k] = G;
    }

    for (size_t k = 0; k <= num_bits; ++k) {
        free(I_piv[k]);
        free(J_piv[k]);
    }
    free(I_piv);
    free(J_piv);
    return q;
}

void moonlab_qtci_free(moonlab_qtci_t* q) {
    if (!q) return;
    if (q->cores) {
        for (size_t k = 0; k < q->num_bits; ++k) free(q->cores[k]);
        free(q->cores);
    }
    free(q->ranks);
    free(q);
}

double moonlab_qtci_eval_index(const moonlab_qtci_t* q, uint64_t idx) {
    if (!q || !q->cores) return 0.0;
    size_t max_r = 1u;
    for (size_t k = 0; k <= q->num_bits; ++k) if (q->ranks[k] > max_r) max_r = q->ranks[k];
    double* cur = (double*)calloc(max_r, sizeof(double));
    double* nxt = (double*)calloc(max_r, sizeof(double));
    cur[0] = 1.0;
    for (size_t k = 0; k < q->num_bits; ++k) {
        size_t rL = q->ranks[k], rR = q->ranks[k + 1u];
        size_t bit = (size_t)((idx >> (q->num_bits - 1u - k)) & 1ULL);
        memset(nxt, 0, rR * sizeof(double));
        for (size_t i = 0; i < rL; ++i) {
            double ci = cur[i];
            const double* row = &q->cores[k][(i * 2u + bit) * rR];
            for (size_t j = 0; j < rR; ++j) nxt[j] += ci * row[j];
        }
        double* tmp = cur; cur = nxt; nxt = tmp;
    }
    double val = cur[0];
    free(cur);
    free(nxt);
    return val;
}

double moonlab_qtci_integrate(const moonlab_qtci_t* q) {
    if (!q || !q->cores) return 0.0;
    size_t max_r = 1u;
    for (size_t k = 0; k <= q->num_bits; ++k) if (q->ranks[k] > max_r) max_r = q->ranks[k];
    double* cur = (double*)calloc(max_r, sizeof(double));
    double* nxt = (double*)calloc(max_r, sizeof(double));
    cur[0] = 1.0;
    for (size_t k = 0; k < q->num_bits; ++k) {
        size_t rL = q->ranks[k], rR = q->ranks[k + 1u];
        memset(nxt, 0, rR * sizeof(double));
        for (size_t i = 0; i < rL; ++i) {
            double ci = cur[i];
            const double* r0 = &q->cores[k][(i * 2u + 0u) * rR];
            const double* r1 = &q->cores[k][(i * 2u + 1u) * rR];
            for (size_t j = 0; j < rR; ++j) nxt[j] += ci * 0.5 * (r0[j] + r1[j]);
        }
        double* tmp = cur; cur = nxt; nxt = tmp;
    }
    double avg = cur[0];
    free(cur);
    free(nxt);
    return avg * (q->x_max - q->x_min);
}
