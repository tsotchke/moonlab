/**
 * @file qldpc_decoders.c
 * @brief K4 General qLDPC Decoders public API facade delegating to modular
 *        bit-packed GF(2), BP-OSD-CS, BP-LSD, Relay-BP, and circuit-level
 *        Magic State Cultivation implementations in src/qec/qldpc_internal/.
 */

#include "qldpc_decoders.h"
#include "qldpc_internal/qldpc_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

moonlab_parity_matrix_t* moonlab_parity_from_dense(size_t m, size_t n, const uint8_t* H_dense) {
    if (m == 0u || n == 0u || !H_dense) return NULL;
    qldpc_gf2_mat_t* M = qldpc_gf2_create(m, n);
    if (!M) return NULL;
    for (size_t r = 0; r < m; ++r) {
        for (size_t c = 0; c < n; ++c) {
            if (H_dense[r * n + c] & 1u) qldpc_gf2_set(M, r, c);
        }
    }
    moonlab_parity_matrix_t* H = qldpc_parity_from_gf2(M);
    qldpc_gf2_free(M);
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

moonlab_parity_matrix_t* moonlab_parity_bivariate_bicycle_72_12_6(void) {
    moonlab_parity_matrix_t* Hx = NULL;
    moonlab_parity_matrix_t* Hz = NULL;
    if (qldpc_parity_bb_72_12_6_css(&Hx, &Hz) != 0) return NULL;
    moonlab_parity_free(Hz);
    return Hx;
}

int moonlab_parity_syndrome(const moonlab_parity_matrix_t* H,
                            const uint8_t* error_vec,
                            uint8_t* out_syndrome) {
    return qldpc_gf2_syndrome(H, error_vec, out_syndrome);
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
    double* post_llr = (double*)malloc(n * sizeof(double));
    uint8_t* best_corr = (uint8_t*)calloc(n, 1u);
    uint8_t* tmp_corr = (uint8_t*)calloc(n, 1u);
    if (!prior_llr || !post_llr || !best_corr || !tmp_corr) {
        free(prior_llr); free(post_llr); free(best_corr); free(tmp_corr);
        return -1;
    }

    for (size_t j = 0; j < n; ++j) {
        double p = prior_probs[j];
        if (p < 1e-9) p = 1e-9;
        if (p > 0.499999) p = 0.499999;
        double llr = log((1.0 - p) / p);
        if (local_cfg.kind == MOONLAB_QLDPC_QGT_GEOMETRIC && qgt_metric_diag) {
            double g = qgt_metric_diag[j] > 0.0 ? qgt_metric_diag[j] : 0.0;
            llr /= (1.0 + local_cfg.qgt_curvature_gain * g);
        }
        prior_llr[j] = llr;
    }

    bool conv = false;
    size_t total_iters = 0u;

    switch (local_cfg.kind) {
        case MOONLAB_QLDPC_BP_LSD:
            conv = qldpc_run_bp_lsd(H, syndrome, prior_llr, local_cfg.max_bp_iters,
                                    local_cfg.min_sum_scale, best_corr, &total_iters, NULL);
            break;

        case MOONLAB_QLDPC_RELAY_BP:
            conv = qldpc_run_relay_bp(H, syndrome, prior_llr, local_cfg.max_bp_iters,
                                      local_cfg.min_sum_scale, local_cfg.relay_legs,
                                      local_cfg.seed, best_corr, &total_iters, NULL);
            break;

        case MOONLAB_QLDPC_BP_ONLY:
            conv = qldpc_run_min_sum_bp(H, syndrome, prior_llr, local_cfg.max_bp_iters,
                                        local_cfg.min_sum_scale, 0.2, true,
                                        best_corr, post_llr, &total_iters);
            break;

        case MOONLAB_QLDPC_BP_OSD_0:
        case MOONLAB_QLDPC_BP_OSD_CS:
        case MOONLAB_QLDPC_QGT_GEOMETRIC:
        case MOONLAB_QLDPC_ERASURE_PEEL_GE:
        default: {
            conv = qldpc_run_min_sum_bp(H, syndrome, prior_llr, local_cfg.max_bp_iters,
                                        local_cfg.min_sum_scale, 0.2, true,
                                        best_corr, post_llr, &total_iters);
            size_t bp_wt = 0u;
            double bp_cost = 0.0;
            for (size_t j = 0; j < n; ++j) {
                if (best_corr[j]) { bp_wt++; bp_cost += prior_llr[j]; }
            }
            if (!conv || bp_wt > 1u) {
                size_t ord = (local_cfg.kind == MOONLAB_QLDPC_BP_OSD_0) ? 0u : local_cfg.osd_order;
                bool osd_ok = qldpc_run_osd_bitpacked(H, syndrome, post_llr, prior_llr, ord, tmp_corr);
                if (osd_ok) {
                    double osd_cost = 0.0;
                    for (size_t j = 0; j < n; ++j) {
                        if (tmp_corr[j]) osd_cost += prior_llr[j];
                    }
                    if (!conv || osd_cost < bp_cost - 1e-9) {
                        conv = true;
                        memcpy(best_corr, tmp_corr, n);
                    }
                }
            }
            break;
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
    size_t wt = 0u;
    bool ok = qldpc_decode_erasure_bitpacked(H, syndrome, erasure_mask, out_correction, &wt);
    if (out_res) {
        out_res->converged = ok;
        out_res->bp_iters_used = 0u;
        out_res->weight = wt;
        out_res->log_likelihood_cost = (double)wt;
    }
    return 0;
}

int moonlab_magic_state_cultivation_estimate(size_t d_cultivate,
                                             double physical_p,
                                             size_t mc_trials,
                                             uint64_t seed,
                                             moonlab_cultivation_result_t* out) {
    return qldpc_magic_state_cultivation_sim(d_cultivate, physical_p, mc_trials, seed, out, NULL);
}
