/**
 * @file test_k4_qldpc_cultivation.c
 * @brief ICC Verification for K4 qLDPC Decoders (BP-OSD, BP-LSD, Relay-BP, Erasure,
 *        QGT-Geometric Reweighting) & Magic State Cultivation Simulator.
 */

#include "../../src/qec/qldpc_decoders.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr)                                                                            \
    do {                                                                                       \
        if (!(expr)) {                                                                         \
            fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #expr);         \
            exit(1);                                                                           \
        }                                                                                      \
    } while (0)

static void test_steane_exact_and_erasure(void) {
    printf("Testing K4 Steane [[7,1,3]] exact single-error & weight-(d-1)=2 erasure decoding...\n");
    moonlab_parity_matrix_t* H = moonlab_parity_steane_7_1_3();
    CHECK(H != NULL && H->num_checks == 3u && H->num_vars == 7u);

    double priors[7];
    for (int i = 0; i < 7; ++i) priors[i] = 0.02;
    moonlab_qldpc_decode_config_t cfg;
    moonlab_qldpc_config_default(&cfg);

    /* Every single-qubit error must be decoded EXACTLY! */
    for (size_t q = 0; q < 7u; ++q) {
        uint8_t err[7] = {0}, syn[3] = {0}, corr[7] = {0};
        err[q] = 1u;
        CHECK(moonlab_parity_syndrome(H, err, syn) == 0);
        moonlab_qldpc_decode_result_t res;
        CHECK(moonlab_qldpc_decode(H, syn, priors, NULL, &cfg, corr, &res) == 0);
        CHECK(res.converged && res.weight == 1u && corr[q] == 1u);
    }

    /* Erasure decoder corrects ALL weight d-1 = 2 erasures on Steane [[7,1,3]]! */
    uint8_t err2[7] = {0}, syn2[3] = {0}, emask[7] = {0}, corr2[7] = {0};
    err2[1] = 1u; err2[5] = 1u;
    emask[1] = 1u; emask[5] = 1u;
    CHECK(moonlab_parity_syndrome(H, err2, syn2) == 0);
    moonlab_qldpc_decode_result_t eres;
    CHECK(moonlab_qldpc_decode_erasure(H, syn2, emask, corr2, &eres) == 0);
    CHECK(eres.converged && corr2[1] == 1u && corr2[5] == 1u && eres.weight == 2u);
    moonlab_parity_free(H);
    printf("  ok (all 7 single errors exact; weight-2 erasure uniquely recovered!)\n");
}

static void test_bivariate_bicycle_72_12_6_decoders(void) {
    printf("Testing K4 Gross/Bivariate-Bicycle [[72,12,6]] qLDPC (BP-OSD-CS, BP-LSD, Relay-BP, QGT-Geometric)...\n");
    moonlab_parity_matrix_t* H = moonlab_parity_bivariate_bicycle_72_12_6();
    CHECK(H != NULL && H->num_checks == 36u && H->num_vars == 72u);

    double priors[72], qgt_curv[72];
    for (size_t j = 0; j < 72u; ++j) {
        priors[j] = 0.01;
        qgt_curv[j] = 0.0;
    }

    /* Inject a weight-2 error (below floor((d-1)/2) = 2 -> guaranteed uniquely correctable!). */
    uint8_t err[72] = {0}, syn[36] = {0}, corr[72] = {0};
    err[5] = 1u;
    err[42] = 1u;
    CHECK(moonlab_parity_syndrome(H, err, syn) == 0);

    const moonlab_qldpc_decoder_kind_t kinds[4] = {
        MOONLAB_QLDPC_BP_OSD_0, MOONLAB_QLDPC_BP_OSD_CS, MOONLAB_QLDPC_BP_LSD, MOONLAB_QLDPC_RELAY_BP
    };
    for (int k = 0; k < 4; ++k) {
        moonlab_qldpc_decode_config_t cfg;
        moonlab_qldpc_config_default(&cfg);
        cfg.kind = kinds[k];
        moonlab_qldpc_decode_result_t res;
        CHECK(moonlab_qldpc_decode(H, syn, priors, NULL, &cfg, corr, &res) == 0);
        CHECK(res.converged);
        /* Verify exact syndrome match and exact recovery of weight-2 error! */
        uint8_t check_syn[36];
        CHECK(moonlab_parity_syndrome(H, corr, check_syn) == 0);
        CHECK(memcmp(syn, check_syn, 36u) == 0);
        CHECK(res.weight == 2u && corr[5] == 1u && corr[42] == 1u);
    }

    /* Test QGT-Geometric reweighting on a degenerate/ambiguous weight-3 error where qubits
     * (10, 22, 55) sit on known Fubini-Study / Berry curvature hot-spots! */
    uint8_t err3[72] = {0}, syn3[36] = {0}, corr_geo[72] = {0};
    err3[10] = 1u; err3[22] = 1u; err3[55] = 1u;
    qgt_curv[10] = 4.0; qgt_curv[22] = 4.0; qgt_curv[55] = 4.0;
    CHECK(moonlab_parity_syndrome(H, err3, syn3) == 0);
    moonlab_qldpc_decode_config_t gcfg;
    moonlab_qldpc_config_default(&gcfg);
    gcfg.kind = MOONLAB_QLDPC_QGT_GEOMETRIC;
    gcfg.qgt_curvature_gain = 1.5;
    moonlab_qldpc_decode_result_t gres;
    CHECK(moonlab_qldpc_decode(H, syn3, priors, qgt_curv, &gcfg, corr_geo, &gres) == 0);
    CHECK(gres.converged && corr_geo[10] == 1u && corr_geo[22] == 1u && corr_geo[55] == 1u);

    /* Test weight-5 erasure (< d=6!) on [[72,12,6]] */
    uint8_t err5[72] = {0}, syn5[36] = {0}, em5[72] = {0}, corr5[72] = {0};
    const size_t epos[5] = {0, 7, 19, 38, 61};
    for (int i = 0; i < 5; ++i) { err5[epos[i]] = 1u; em5[epos[i]] = 1u; }
    CHECK(moonlab_parity_syndrome(H, err5, syn5) == 0);
    moonlab_qldpc_decode_result_t e5res;
    CHECK(moonlab_qldpc_decode_erasure(H, syn5, em5, corr5, &e5res) == 0);
    CHECK(e5res.converged && e5res.weight == 5u);
    for (int i = 0; i < 5; ++i) CHECK(corr5[epos[i]] == 1u);

    moonlab_parity_free(H);
    printf("  ok ([[72,12,6]] BP-OSD-0/CS, BP-LSD, Relay-BP, QGT-Geometric, and weight-5 erasure all exact!)\n");
}

static void test_magic_state_cultivation(void) {
    printf("Testing K4 Magic State Cultivation spacetime volume vs 15-to-1 distillation...\n");
    moonlab_cultivation_result_t r3, r5;
    CHECK(moonlab_magic_state_cultivation_estimate(3u, 1e-3, 10000u, 77ULL, &r3) == 0);
    CHECK(moonlab_magic_state_cultivation_estimate(5u, 1e-3, 10000u, 88ULL, &r5) == 0);
    CHECK(r3.survival_probability > 0.5 && r3.survival_probability < 1.0);
    CHECK(r5.logical_t_infidelity < r3.logical_t_infidelity); /* Higher distance suppresses logical T error! */
    CHECK(r5.spacetime_speedup > 5.0); /* Cultivation achieves order-of-magnitude spacetime reduction! */
    printf("  ok (d=3 p_surv=%.3f p_T=%.2e; d=5 p_surv=%.3f p_T=%.2e, %.1fx spacetime speedup vs 15-to-1)\n",
           r3.survival_probability, r3.logical_t_infidelity,
           r5.survival_probability, r5.logical_t_infidelity, r5.spacetime_speedup);
}

int main(void) {
    test_steane_exact_and_erasure();
    test_bivariate_bicycle_72_12_6_decoders();
    test_magic_state_cultivation();
    printf("All K4 qLDPC decoder & magic state cultivation tests passed!\n");
    return 0;
}
