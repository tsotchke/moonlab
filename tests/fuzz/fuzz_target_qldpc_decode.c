/**
 * @file    fuzz_target_qldpc_decode.c
 * @brief   Surface: K4 qLDPC decoders (BP-OSD, BP-LSD, Relay-BP, QGT-Geometric,
 *          Erasure peeling+GE) and Magic State Cultivation simulator.
 */

#include "fuzz_common.h"

#include "qec/qldpc_decoders.h"

#include <assert.h>
#include <stdlib.h>
#include <string.h>

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    const uint8_t *p   = data;
    const uint8_t *end = data + size;

    uint8_t mat_sel = fuzz_u8(&p, end);
    uint8_t dec_sel = fuzz_u8(&p, end);

    moonlab_parity_matrix_t *H = NULL;
    if ((mat_sel % 3u) == 0u) {
        H = moonlab_parity_steane_7_1_3();
    } else if ((mat_sel % 3u) == 1u) {
        H = moonlab_parity_bivariate_bicycle_72_12_6();
    } else {
        size_t m = 1u + (size_t)(fuzz_u8(&p, end) % 24u);
        size_t n = 1u + (size_t)(fuzz_u8(&p, end) % 48u);
        uint8_t *dense = (uint8_t *)calloc(m * n, 1u);
        if (dense) {
            for (size_t i = 0; i < m * n && p < end; i++) {
                dense[i] = fuzz_u8(&p, end) & 1u;
            }
            H = moonlab_parity_from_dense(m, n, dense);
            free(dense);
        }
    }
    if (!H) return 0;

    size_t m = H->num_checks;
    size_t n = H->num_vars;
    uint8_t *syndrome  = (uint8_t *)calloc(m, 1u);
    uint8_t *check_syn = (uint8_t *)calloc(m, 1u);
    uint8_t *err_vec   = (uint8_t *)calloc(n, 1u);
    uint8_t *out_corr  = (uint8_t *)calloc(n, 1u);
    uint8_t *erasures  = (uint8_t *)calloc(n, 1u);
    double  *priors    = (double *)calloc(n, sizeof(double));
    double  *qgt_diag  = (double *)calloc(n, sizeof(double));

    if (!syndrome || !check_syn || !err_vec || !out_corr || !erasures || !priors || !qgt_diag) {
        goto cleanup;
    }

    if (mat_sel & 0x80u) {
        /* Arbitrary binary syndrome. */
        for (size_t i = 0; i < m; i++) syndrome[i] = fuzz_u8(&p, end) & 1u;
    } else {
        /* Syndrome generated from an actual binary error vector e. */
        for (size_t j = 0; j < n; j++) err_vec[j] = (fuzz_u8(&p, end) % 7u == 0u) ? 1u : 0u;
        assert(moonlab_parity_syndrome(H, err_vec, syndrome) == 0);
    }

    for (size_t j = 0; j < n; j++) {
        uint8_t b = fuzz_u8(&p, end);
        priors[j]   = 1e-4 + ((double)b / 255.0) * 0.45;
        qgt_diag[j] = (double)(fuzz_u8(&p, end) % 100u) * 0.05;
        erasures[j] = (fuzz_u8(&p, end) % 5u == 0u) ? 1u : 0u;
    }

    moonlab_qldpc_decode_config_t cfg;
    moonlab_qldpc_config_default(&cfg);
    cfg.kind = (moonlab_qldpc_decoder_kind_t)(dec_sel % 7u);
    cfg.max_bp_iters = 1u + (size_t)(fuzz_u8(&p, end) % 40u);
    cfg.min_sum_scale = 0.25 + ((double)(fuzz_u8(&p, end) % 8u) * 0.1);
    cfg.osd_order = (size_t)(fuzz_u8(&p, end) % 4u); /* 0..3 */
    cfg.relay_legs = 1u + (size_t)(fuzz_u8(&p, end) % 6u); /* 1..6 */
    cfg.qgt_curvature_gain = (double)(fuzz_u8(&p, end) % 20u) * 0.25;
    cfg.seed = ((uint64_t)fuzz_u32(&p, end) << 32) | (uint64_t)fuzz_u32(&p, end);

    moonlab_qldpc_decode_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_qldpc_decode(H, syndrome, priors,
                             (dec_sel & 0x40u) ? qgt_diag : NULL,
                             &cfg, out_corr, &res) == 0) {
        if (res.converged) {
            assert(moonlab_parity_syndrome(H, out_corr, check_syn) == 0);
            assert(memcmp(check_syn, syndrome, m) == 0);
        }
    }

    /* Erasure decoder */
    memset(&res, 0, sizeof(res));
    if (moonlab_qldpc_decode_erasure(H, syndrome, erasures, out_corr, &res) == 0) {
        if (res.converged) {
            assert(moonlab_parity_syndrome(H, out_corr, check_syn) == 0);
            assert(memcmp(check_syn, syndrome, m) == 0);
        }
    }

    /* Magic state cultivation estimator */
    size_t d_cult = 3u + (size_t)(fuzz_u8(&p, end) % 9u); /* 3..11 */
    double phys_p = 1e-4 + ((double)(fuzz_u8(&p, end) % 49u) * 1e-3); /* < 0.05 */
    size_t trials = 1u + (size_t)(fuzz_u8(&p, end) % 64u);
    moonlab_cultivation_result_t cres;
    assert(moonlab_magic_state_cultivation_estimate(d_cult, phys_p, trials, cfg.seed, &cres) == 0);
    assert(moonlab_magic_state_cultivation_estimate(2u, phys_p, trials, cfg.seed, &cres) == -1);

cleanup:
    free(syndrome);
    free(check_syn);
    free(err_vec);
    free(out_corr);
    free(erasures);
    free(priors);
    free(qgt_diag);
    moonlab_parity_free(H);
    return 0;
}
