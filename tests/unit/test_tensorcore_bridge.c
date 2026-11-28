/**
 * @file  test_tensorcore_bridge.c
 * @brief Unit test for moonlab's TensorCore quantum substrate bridge.
 *
 * Exits 77 (CTest SKIP) when moonlab was compiled without
 * -DQSIM_ENABLE_TENSORCORE=ON.  When active, verifies:
 *   1. Version reporting and availability contract.
 *   2. Bell-state preparation via TensorCore gates matches moonlab's native
 *      gate_hadamard + gate_cnot amplitudes to fp32 precision (<1e-5).
 *   3. Single-qubit von Neumann entanglement entropy (0.0 for |00>, 1.0 for Bell).
 *   4. Born-rule overlap (1.0 identical, 0.0 orthogonal, 0.5 |+> vs |0>).
 *   5. Full quantum attention pipeline (Born scores -> softmax -> value apply).
 *   6. Reduced density-matrix partial trace (purity 1.0 -> 0.5 on Bell state).
 *   7. Single-qubit depolarizing Kraus channel (trace preserved, purity < 1.0).
 */

#include "../../src/integration/tensorcore_bridge.h"
#include "../../src/quantum/gates.h"
#include "../../src/quantum/state.h"

#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;

#define CHECK(cond, fmt, ...) do {                              \
    if (!(cond)) {                                              \
        fprintf(stderr, "  FAIL  " fmt "\n", ##__VA_ARGS__);    \
        failures++;                                             \
    } else {                                                    \
        fprintf(stdout, "  OK    " fmt "\n", ##__VA_ARGS__);    \
    }                                                           \
} while (0)

int main(void)
{
    if (!moonlab_tensorcore_available()) {
        fprintf(stdout, "SKIP: moonlab built without QSIM_ENABLE_TENSORCORE=ON\n");
        return 77;
    }

    const char *ver = moonlab_tensorcore_version();
    CHECK(ver != NULL && strcmp(ver, "not-built") != 0,
          "TensorCore linked version = %s", ver ? ver : "(null)");

    /* 1. Bell state parity vs native moonlab gates */
    quantum_state_t tc_bell = {0};
    quantum_state_t ref_bell = {0};
    CHECK(quantum_state_init(&tc_bell, 2) == QS_SUCCESS, "init tc_bell");
    CHECK(quantum_state_init(&ref_bell, 2) == QS_SUCCESS, "init ref_bell");

    const int q0[1] = {0};
    const int q01[2] = {0, 1};
    /* TC_GATE_H = 4, TC_GATE_CNOT = 10 */
    CHECK(moonlab_tensorcore_apply_gate(&tc_bell, 4, q0, NULL) == MOONLAB_TENSORCORE_OK,
          "TensorCore Hadamard on q0");
    CHECK(moonlab_tensorcore_apply_gate(&tc_bell, 10, q01, NULL) == MOONLAB_TENSORCORE_OK,
          "TensorCore CNOT q0->q1");

    gate_hadamard(&ref_bell, 0);
    gate_cnot(&ref_bell, 0, 1);

    double max_err = 0.0;
    for (size_t i = 0; i < tc_bell.state_dim; ++i) {
        const double err = cabs(tc_bell.amplitudes[i] - ref_bell.amplitudes[i]);
        if (err > max_err) max_err = err;
    }
    CHECK(max_err < 1e-5, "Bell state parity vs native moonlab (max_err=%.2e)", max_err);

    /* 2. Entanglement entropy */
    quantum_state_t prod = {0};
    CHECK(quantum_state_init(&prod, 2) == QS_SUCCESS, "init product state |00>");
    double ent_prod = -1.0;
    double ent_bell = -1.0;
    CHECK(moonlab_tensorcore_entanglement_entropy(&prod, 0, &ent_prod) == MOONLAB_TENSORCORE_OK,
          "entropy(|00>) ok");
    CHECK(moonlab_tensorcore_entanglement_entropy(&tc_bell, 0, &ent_bell) == MOONLAB_TENSORCORE_OK,
          "entropy(Bell) ok");
    CHECK(fabs(ent_prod) < 1e-4, "product state entropy ~ 0.0 (got %.6f)", ent_prod);
    CHECK(fabs(ent_bell - 1.0) < 1e-4, "Bell state entropy ~ 1.0 bit (got %.6f)", ent_bell);

    /* 3. Born-rule overlap & quantum attention */
    quantum_state_t st_11 = {0};
    CHECK(quantum_state_init(&st_11, 2) == QS_SUCCESS, "init |11>");
    const int q1[1] = {1};
    CHECK(moonlab_tensorcore_apply_gate(&st_11, 1 /* X */, q0, NULL) == MOONLAB_TENSORCORE_OK, "X q0");
    CHECK(moonlab_tensorcore_apply_gate(&st_11, 1 /* X */, q1, NULL) == MOONLAB_TENSORCORE_OK, "X q1");

    double ov_same = -1.0, ov_orth = -1.0, ov_bell = -1.0;
    CHECK(moonlab_tensorcore_born_overlap(&prod, &prod, &ov_same) == MOONLAB_TENSORCORE_OK, "overlap(|00>,|00>)");
    CHECK(moonlab_tensorcore_born_overlap(&prod, &st_11, &ov_orth) == MOONLAB_TENSORCORE_OK, "overlap(|00>,|11>)");
    CHECK(moonlab_tensorcore_born_overlap(&prod, &tc_bell, &ov_bell) == MOONLAB_TENSORCORE_OK, "overlap(|00>,Bell)");
    CHECK(fabs(ov_same - 1.0) < 1e-5, "identical overlap == 1.0 (got %.6f)", ov_same);
    CHECK(fabs(ov_orth) < 1e-5, "orthogonal overlap == 0.0 (got %.6f)", ov_orth);
    CHECK(fabs(ov_bell - 0.5) < 1e-5, "<00|Bell>^2 == 0.5 (got %.6f)", ov_bell);

    const quantum_state_t *queries[2] = { &prod, &st_11 };
    const quantum_state_t *keys[2]    = { &prod, &st_11 };
    const float values[4] = { 10.0f, 0.0f, 0.0f, 20.0f };
    float attn_out[4] = {0};
    CHECK(moonlab_tensorcore_quantum_attention(
              queries, 2, keys, 2, values, 2, 0.1f, attn_out) == MOONLAB_TENSORCORE_OK,
          "quantum attention pipeline");
    /* With T=0.1 and scores [1,0] / [0,1], softmax puts ~0.99995 weight on matching key. */
    CHECK(attn_out[0] > 9.99f && attn_out[1] < 0.01f,
          "query |00> attends to key |00> (out=[%.4f, %.4f])", attn_out[0], attn_out[1]);
    CHECK(attn_out[2] < 0.01f && attn_out[3] > 19.99f,
          "query |11> attends to key |11> (out=[%.4f, %.4f])", attn_out[2], attn_out[3]);

    /* 4. Reduced density matrix partial trace */
    double full_purity = 0.0, full_tr = 0.0;
    double red_purity = 0.0, red_tr = 0.0;
    CHECK(moonlab_tensorcore_density_purity_and_trace(&tc_bell, -1, &full_purity, &full_tr) == MOONLAB_TENSORCORE_OK,
          "full Bell density matrix");
    CHECK(moonlab_tensorcore_density_purity_and_trace(&tc_bell, 1, &red_purity, &red_tr) == MOONLAB_TENSORCORE_OK,
          "reduced Bell density matrix (trace out q1)");
    CHECK(fabs(full_purity - 1.0) < 1e-4 && fabs(full_tr - 1.0) < 1e-4,
          "full Bell purity=1.0, trace=1.0 (got %.6f, %.6f)", full_purity, full_tr);
    CHECK(fabs(red_purity - 0.5) < 1e-4 && fabs(red_tr - 1.0) < 1e-4,
          "reduced Bell purity=0.5, trace=1.0 (got %.6f, %.6f)", red_purity, red_tr);

    /* 5. Depolarizing Kraus channel on |00> qubit 0 (p = 0.4) */
    const float p = 0.4f;
    const float k0 = sqrtf(1.0f - 0.75f * p);
    const float k1 = sqrtf(0.25f * p);
    const float kraus[32] = {
        /* K0 = sqrt(1 - 3p/4) * I */
        k0, 0.0f, 0.0f, 0.0f,  0.0f, 0.0f, k0, 0.0f,
        /* K1 = sqrt(p/4) * X */
        0.0f, 0.0f, k1, 0.0f,  k1, 0.0f, 0.0f, 0.0f,
        /* K2 = sqrt(p/4) * Y */
        0.0f, 0.0f, 0.0f, -k1, 0.0f, k1, 0.0f, 0.0f,
        /* K3 = sqrt(p/4) * Z */
        k1, 0.0f, 0.0f, 0.0f,  0.0f, 0.0f, -k1, 0.0f,
    };
    double noisy_purity = 0.0, noisy_tr = 0.0;
    CHECK(moonlab_tensorcore_apply_kraus_1q(&prod, 0, kraus, 4, &noisy_purity, &noisy_tr) == MOONLAB_TENSORCORE_OK,
          "depolarizing Kraus channel on q0");
    CHECK(fabs(noisy_tr - 1.0) < 1e-4, "Kraus channel preserves trace=1.0 (got %.6f)", noisy_tr);
    CHECK(noisy_purity < 0.8f && noisy_purity > 0.5f,
          "Kraus channel reduces purity to mixed state (got %.6f)", noisy_purity);

    quantum_state_free(&tc_bell);
    quantum_state_free(&ref_bell);
    quantum_state_free(&prod);
    quantum_state_free(&st_11);

    fprintf(stdout, "\n=== TensorCore bridge test: %d failure(s) ===\n", failures);
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
