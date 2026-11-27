/**
 * @file test_wave1_p0_bugs.c
 * @brief Adversarial regression & differential test suite for Wave 1 P0 fixes.
 *
 * Covers:
 *  1. tn_frontier: iPEPS CTMRG with dim_big = chi * D^2 > 64 (D=3, chi=8 & 10)
 *  2. pauli_sparse: tombstone saturation (600+ insert/cancel cycles on cap=16)
 *  3. clifford (n=70 > 64) & pauli_frame edge probabilities (p <= 0, 0.5, 1, >1, NaN)
 *  4. distributed_gates local 2Q CNOT asymmetry (q1 < q2 and q1 > q2) vs CPU & K0
 *  5. nondense compressed_ooc high-word bitvec + zero-norm guard & router L2 persistence
 *  6. quantum_state_init & QRNG v3 repeated init/mode/bytes/free lifecycle
 */

#include "../../src/algorithms/tensor_network/tn_frontier.h"
#include "../../src/core/pauli_sparse.h"
#include "../../src/backends/clifford/clifford.h"
#include "../../src/backends/clifford/pauli_frame.h"
#include "../../src/backends/nondense/state_backend.h"
#include "../../src/quantum/state.h"
#include "../../src/quantum/gates.h"
#include "../../src/applications/qrng.h"

#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define CHECK(expr)                                                                            \
    do {                                                                                       \
        if (!(expr)) {                                                                         \
            fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #expr);         \
            exit(1);                                                                           \
        }                                                                                      \
    } while (0)

/* -------------------------------------------------------------------------
 * 1. tn_frontier: dim_big = chi * D^2 > 64 stack-overflow regression
 * ------------------------------------------------------------------------- */
static void test_tn_frontier_dim_big_over_64(void) {
    printf("Testing tn_frontier iPEPS CTMRG with dim_big > 64 (D=3, chi=8 and chi=10)...\n");

    const size_t chis[2] = {8u, 10u};
    for (size_t c = 0; c < 2u; ++c) {
        moonlab_ipeps_t* p = moonlab_ipeps_create(3u, chis[c]);
        CHECK(p != NULL);

        /* Product state |0>: <Z>=+1, <X>=0, E/site = -2*J*1^2 - h*0 = -2.0 */
        moonlab_ipeps_set_product(p, 0.0);
        double mz = 0.0, mx = 0.0, energy = 0.0;
        CHECK(moonlab_ipeps_ctmrg_expect(p, 1.0, 1.5, 4u, &mz, &mx, &energy) == 0);
        CHECK(isfinite(mz) && isfinite(mx) && isfinite(energy));
        CHECK(fabs(mz - 1.0) < 1e-6);
        CHECK(fabs(mx) < 1e-6);
        CHECK(fabs(energy - (-2.0)) < 1e-5);

        /* Product state |+>: <Z>=0, <X>=+1, E/site = -2*J*0 - h*1 = -1.5 */
        moonlab_ipeps_set_product(p, M_PI / 2.0);
        CHECK(moonlab_ipeps_ctmrg_expect(p, 1.0, 1.5, 4u, &mz, &mx, &energy) == 0);
        CHECK(isfinite(mz) && isfinite(mx) && isfinite(energy));
        CHECK(fabs(mz) < 1e-6);
        CHECK(fabs(mx - 1.0) < 1e-6);
        CHECK(fabs(energy - (-1.5)) < 1e-5);

        moonlab_ipeps_free(p);
    }

    printf("  ok (D=3, chi=8 => dim_big=72 and D=3, chi=10 => dim_big=90 exact)\n");
}

/* -------------------------------------------------------------------------
 * 2. pauli_sparse: tombstone-saturation infinite-loop regression
 * ------------------------------------------------------------------------- */
static void build_distinct_pauli(moonlab_pauli_str_t* p, uint32_t idx) {
    moonlab_pauli_identity(p);
    for (size_t q = 0; q < 16u; ++q) {
        uint32_t code = (idx >> (q % 10u)) & 3u;
        if ((idx & (1u << q)) != 0u) {
            moonlab_pauli_set(p, q, (code == 0u) ? MOONLAB_P_X
                                  : (code == 1u) ? MOONLAB_P_Y
                                  : (code == 2u) ? MOONLAB_P_Z
                                                 : MOONLAB_P_X);
        }
    }
}

static void test_pauli_sparse_tombstone_saturation(void) {
    printf("Testing pauli_sparse tombstone saturation (600 insert/cancel cycles on cap=16)...\n");

    moonlab_pauli_sum_t* sum = moonlab_pauli_sum_create(16u, 16u);
    CHECK(sum != NULL);

    for (uint32_t i = 1u; i <= 600u; ++i) {
        moonlab_pauli_str_t key;
        build_distinct_pauli(&key, i);

        CHECK(moonlab_pauli_sum_add(sum, &key, 1.0) == 0);
        double _Complex got = moonlab_pauli_sum_get(sum, &key);
        CHECK(cabs(got - 1.0) < 1e-12);

        /* Cancel entry -> creates a tombstone; old code hung once all 16 slots were tombstones */
        CHECK(moonlab_pauli_sum_add(sum, &key, -1.0) == 0);
        CHECK(sum->count == 0u);
    }

    /* Missing key lookup must terminate cleanly and return 0 */
    moonlab_pauli_str_t missing;
    moonlab_pauli_identity(&missing);
    moonlab_pauli_set(&missing, 0u, MOONLAB_P_Y);
    moonlab_pauli_set(&missing, 5u, MOONLAB_P_Z);
    CHECK(cabs(moonlab_pauli_sum_get(sum, &missing)) == 0.0);

    /* Fresh insert after 600 tombstones must work accurately */
    moonlab_pauli_str_t final_key;
    moonlab_pauli_identity(&final_key);
    moonlab_pauli_set(&final_key, 0u, MOONLAB_P_X);
    moonlab_pauli_set(&final_key, 3u, MOONLAB_P_Z);
    moonlab_pauli_set(&final_key, 7u, MOONLAB_P_Y);
    double _Complex expected = 2.5 - 1.25 * I;
    CHECK(moonlab_pauli_sum_add(sum, &final_key, expected) == 0);
    CHECK(sum->count == 1u);
    CHECK(cabs(moonlab_pauli_sum_get(sum, &final_key) - expected) < 1e-12);

    moonlab_pauli_sum_free(sum);
    printf("  ok (600 tombstone cycles completed cleanly)\n");
}

/* -------------------------------------------------------------------------
 * 3. clifford (n=70) & pauli_frame edge probabilities (p <= 0, 0.5, 1, >1, NaN)
 * ------------------------------------------------------------------------- */
static void test_clifford_70_qubits_and_pauli_frame_edge_probs(void) {
    printf("Testing Clifford n=70 guard & Pauli-frame edge probabilities...\n");

    /* 3a. 70-qubit GHZ state in Clifford tableau */
    clifford_tableau_t* t = clifford_tableau_create(70u);
    CHECK(t != NULL);
    CHECK(clifford_h(t, 0u) == CLIFFORD_SUCCESS);
    for (size_t q = 1u; q < 70u; ++q) {
        CHECK(clifford_cnot(t, 0u, q) == CLIFFORD_SUCCESS);
    }

    uint64_t rng = 0x123456789ABCDEF0ULL;
    uint64_t bits = 0xCAFEBABEULL;
    /* Must reject n > 64 without shift UB or collapsing the tableau */
    CHECK(clifford_sample_all(t, &rng, &bits) == CLIFFORD_ERR_INVALID);

    /* Tableau must still be an uncollapsed 70-qubit GHZ state */
    int out0 = -1, kind0 = -1;
    CHECK(clifford_measure(t, 0u, &rng, &out0, &kind0) == CLIFFORD_SUCCESS);
    CHECK(out0 == 0 || out0 == 1);
    CHECK(kind0 == 1); /* First measurement of GHZ is random */
    for (size_t q = 1u; q < 70u; ++q) {
        int out_q = -1, kind_q = -1;
        CHECK(clifford_measure(t, q, &rng, &out_q, &kind_q) == CLIFFORD_SUCCESS);
        CHECK(kind_q == 0); /* Subsequent qubits are deterministic */
        CHECK(out_q == out0);
    }
    clifford_tableau_free(t);

    /* 3b. Pauli-frame direct batch API edge probabilities */
    const size_t n_shots = 128u;
    pauli_frame_batch_t* batch = pauli_frame_batch_create(2u, n_shots);
    CHECK(batch != NULL);
    uint8_t out[128];

    const double zero_probs[3] = {-0.25, 0.0, (double)NAN};
    for (size_t i = 0; i < 3u; ++i) {
        pauli_frame_batch_clear(batch);
        pauli_frame_batch_depolarising(batch, 0u, zero_probs[i], &rng);
        pauli_frame_batch_bit_flip(batch, 0u, zero_probs[i], &rng);
        pauli_frame_batch_measure_z_noisy(batch, 0u, zero_probs[i], &rng, out);
        for (size_t s = 0; s < n_shots; ++s) {
            CHECK(out[s] == 0u);
        }
    }

    const double one_probs[2] = {1.0, 1.5};
    for (size_t i = 0; i < 2u; ++i) {
        /* bit_flip with p >= 1.0 flips every shot */
        pauli_frame_batch_clear(batch);
        pauli_frame_batch_bit_flip(batch, 0u, one_probs[i], &rng);
        pauli_frame_batch_measure_z(batch, 0u, out);
        for (size_t s = 0; s < n_shots; ++s) {
            CHECK(out[s] == 1u);
        }

        /* measure_z_noisy with p_flip >= 1.0 flips every shot from 0 -> 1 */
        pauli_frame_batch_clear(batch);
        pauli_frame_batch_measure_z_noisy(batch, 0u, one_probs[i], &rng, out);
        for (size_t s = 0; s < n_shots; ++s) {
            CHECK(out[s] == 1u);
        }

        /* depolarising with p >= 1.0 must not invoke float->uint64 UB; ~2/3 flip X */
        pauli_frame_batch_clear(batch);
        pauli_frame_batch_depolarising(batch, 0u, one_probs[i], &rng);
        pauli_frame_batch_measure_z(batch, 0u, out);
        size_t x_flips = 0u;
        for (size_t s = 0; s < n_shots; ++s) {
            CHECK(out[s] <= 1u);
            x_flips += out[s];
        }
        CHECK(x_flips > 40u && x_flips < 120u);
    }
    pauli_frame_batch_free(batch);

    /* 3c. Circuit batch sampler (geometric-skip loops) at p = 0.0, 0.5, 1.0, 1.5, NAN */
    const double test_ps[5] = {0.0, 0.5, 1.0, 1.5, (double)NAN};
    uint8_t meas2[256]; /* 2 measurements * 128 shots */

    for (size_t ip = 0; ip < 5u; ++ip) {
        double p = test_ps[ip];

        /* X_ERROR */
        pf_circuit_op_t ops_x[2] = {
            {PF_OP_X_ERROR, 0u, 0u, p},
            {PF_OP_MEASURE, 0u, 0u, 0.0}
        };
        CHECK(pauli_frame_batch_sample_circuit(1u, ops_x, 2u, n_shots, 101ULL + ip, 1, out) == 1L);
        size_t sum_x = 0u;
        for (size_t s = 0; s < n_shots; ++s) sum_x += out[s];
        if (isnan(p) || p <= 0.0) CHECK(sum_x == 0u);
        else if (p >= 1.0)        CHECK(sum_x == n_shots);
        else                      CHECK(sum_x > 25u && sum_x < 105u);

        /* Y_ERROR */
        pf_circuit_op_t ops_y[2] = {
            {PF_OP_Y_ERROR, 0u, 0u, p},
            {PF_OP_MEASURE, 0u, 0u, 0.0}
        };
        CHECK(pauli_frame_batch_sample_circuit(1u, ops_y, 2u, n_shots, 202ULL + ip, 1, out) == 1L);
        size_t sum_y = 0u;
        for (size_t s = 0; s < n_shots; ++s) sum_y += out[s];
        if (isnan(p) || p <= 0.0) CHECK(sum_y == 0u);
        else if (p >= 1.0)        CHECK(sum_y == n_shots);

        /* Z_ERROR (conjugate by H so Z flips Z-measurement) */
        pf_circuit_op_t ops_z[4] = {
            {PF_OP_H,       0u, 0u, 0.0},
            {PF_OP_Z_ERROR, 0u, 0u, p},
            {PF_OP_H,       0u, 0u, 0.0},
            {PF_OP_MEASURE, 0u, 0u, 0.0}
        };
        CHECK(pauli_frame_batch_sample_circuit(1u, ops_z, 4u, n_shots, 303ULL + ip, 1, out) == 1L);
        size_t sum_z = 0u;
        for (size_t s = 0; s < n_shots; ++s) sum_z += out[s];
        if (isnan(p) || p <= 0.0) CHECK(sum_z == 0u);
        else if (p >= 1.0)        CHECK(sum_z == n_shots);

        /* DEPOLARIZE1 */
        pf_circuit_op_t ops_d1[2] = {
            {PF_OP_DEPOLARIZE1, 0u, 0u, p},
            {PF_OP_MEASURE,     0u, 0u, 0.0}
        };
        CHECK(pauli_frame_batch_sample_circuit(1u, ops_d1, 2u, n_shots, 404ULL + ip, 1, out) == 1L);
        size_t sum_d1 = 0u;
        for (size_t s = 0; s < n_shots; ++s) sum_d1 += out[s];
        if (isnan(p) || p <= 0.0) CHECK(sum_d1 == 0u);
        else if (p >= 1.0)        CHECK(sum_d1 > 40u && sum_d1 < 120u);

        /* DEPOLARIZE2 (previously lacked p >= 1.0 guard -> log(0)/NaN/hang!) */
        pf_circuit_op_t ops_d2[3] = {
            {PF_OP_DEPOLARIZE2, 0u, 1u, p},
            {PF_OP_MEASURE,     0u, 0u, 0.0},
            {PF_OP_MEASURE,     1u, 0u, 0.0}
        };
        CHECK(pauli_frame_batch_sample_circuit(2u, ops_d2, 3u, n_shots, 505ULL + ip, 1, meas2) == 2L);
        size_t sum_q0 = 0u, sum_q1 = 0u;
        for (size_t s = 0; s < n_shots; ++s) {
            sum_q0 += meas2[s];
            sum_q1 += meas2[n_shots + s];
        }
        if (isnan(p) || p <= 0.0) {
            CHECK(sum_q0 == 0u && sum_q1 == 0u);
        } else if (p >= 1.0) {
            /* Uniform over 15 non-II two-qubit Paulis -> 8/15 chance of X or Y on each qubit */
            CHECK(sum_q0 > 25u && sum_q0 < 110u);
            CHECK(sum_q1 > 25u && sum_q1 < 110u);
        }

        /* MEASURE_NOISY */
        pf_circuit_op_t ops_mn[1] = {
            {PF_OP_MEASURE_NOISY, 0u, 0u, p}
        };
        CHECK(pauli_frame_batch_sample_circuit(1u, ops_mn, 1u, n_shots, 606ULL + ip, 1, out) == 1L);
        size_t sum_mn = 0u;
        for (size_t s = 0; s < n_shots; ++s) sum_mn += out[s];
        if (isnan(p) || p <= 0.0) CHECK(sum_mn == 0u);
        else if (p >= 1.0)        CHECK(sum_mn == n_shots);
    }

    printf("  ok (Clifford n=70 guarded & GHZ exact; all Pauli-frame channels safe at edge p)\n");
}

/* -------------------------------------------------------------------------
 * 4. Distributed local 2Q gate asymmetry (q1 < q2 and q1 > q2) vs CPU & K0
 * ------------------------------------------------------------------------- */
static void apply_local_2q_kernel_ref(
    double _Complex* amps,
    uint64_t n,
    uint32_t q1,
    uint32_t q2,
    const double _Complex m[16]
) {
    uint64_t stride1 = 1ULL << q1;
    uint64_t stride2 = 1ULL << q2;
    uint64_t mask = stride1 | stride2;

    for (uint64_t i = 0; i < n; ++i) {
        if ((i & mask) == 0ULL) {
            uint64_t i00 = i;
            uint64_t i01 = i | stride2;
            uint64_t i10 = i | stride1;
            uint64_t i11 = i | stride1 | stride2;

            double _Complex a00 = amps[i00];
            double _Complex a01 = amps[i01];
            double _Complex a10 = amps[i10];
            double _Complex a11 = amps[i11];

            amps[i00] = m[0]  * a00 + m[1]  * a01 + m[2]  * a10 + m[3]  * a11;
            amps[i01] = m[4]  * a00 + m[5]  * a01 + m[6]  * a10 + m[7]  * a11;
            amps[i10] = m[8]  * a00 + m[9]  * a01 + m[10] * a10 + m[11] * a11;
            amps[i11] = m[12] * a00 + m[13] * a01 + m[14] * a10 + m[15] * a11;
        }
    }
}

static void test_distributed_local_2q_asymmetry(void) {
    printf("Testing local 2Q asymmetric CNOT indexing (q1 < q2 and q1 > q2) vs CPU & K0...\n");

    const double _Complex cnot_mat[16] = {
        1, 0, 0, 0,
        0, 1, 0, 0,
        0, 0, 0, 1,
        0, 0, 1, 0
    };

    const uint32_t pairs[6][2] = {
        {0u, 1u}, {1u, 0u},
        {0u, 2u}, {2u, 0u},
        {1u, 2u}, {2u, 1u}
    };

    for (size_t k = 0; k < 6u; ++k) {
        uint32_t ctrl = pairs[k][0];
        uint32_t targ = pairs[k][1];

        /* Prepare identical non-trivial 3-qubit state in quantum_state_t and K0 DENSE */
        quantum_state_t cpu;
        CHECK(quantum_state_init(&cpu, 3u) == QS_SUCCESS);
        CHECK(gate_hadamard(&cpu, 0) == QS_SUCCESS);
        CHECK(gate_ry(&cpu, 1, 0.73) == QS_SUCCESS);
        CHECK(gate_rx(&cpu, 2, -0.41) == QS_SUCCESS);

        double _Complex local_amps[8];
        memcpy(local_amps, cpu.amplitudes, sizeof(local_amps));

        moonlab_nd_state_t* nd = moonlab_nd_state_create(3u, MOONLAB_STATE_REP_DENSE, NULL);
        CHECK(nd != NULL);
        CHECK(moonlab_nd_apply_h(nd, 0u) == MOONLAB_ND_OK);
        CHECK(moonlab_nd_apply_ry(nd, 1u, 0.73) == MOONLAB_ND_OK);
        CHECK(moonlab_nd_apply_rx(nd, 2u, -0.41) == MOONLAB_ND_OK);

        /* Apply CNOT(ctrl, targ) across all 3 engines */
        CHECK(gate_cnot(&cpu, (int)ctrl, (int)targ) == QS_SUCCESS);
        CHECK(moonlab_nd_apply_cnot(nd, (size_t)ctrl, (size_t)targ) == MOONLAB_ND_OK);
        apply_local_2q_kernel_ref(local_amps, 8ULL, ctrl, targ, cnot_mat);

        for (uint64_t idx = 0; idx < 8ULL; ++idx) {
            moonlab_bitvec_t bv;
            moonlab_bitvec_from_u64(&bv, idx);
            double _Complex a_nd = 0.0;
            CHECK(moonlab_nd_get_amplitude(nd, &bv, &a_nd) == MOONLAB_ND_OK);
            CHECK(cabs(cpu.amplitudes[idx] - local_amps[idx]) < 1e-12);
            CHECK(cabs(a_nd - local_amps[idx]) < 1e-12);
        }

        moonlab_nd_state_free(nd);
        quantum_state_free(&cpu);
    }

    printf("  ok (all 6 ordered CNOT pairs match CPU & K0 to <1e-12)\n");
}

/* -------------------------------------------------------------------------
 * 5. Non-dense compressed_ooc guards & adaptive_router cumulative_l2_error
 * ------------------------------------------------------------------------- */
static void test_nondense_compressed_ooc_and_router(void) {
    printf("Testing compressed_ooc bitvec/zero-norm guards & router L2 error persistence...\n");

    moonlab_nd_config_t cfg;
    moonlab_nd_config_default(&cfg);
    cfg.compress_bits = 8u; /* Exercise noticeable quantization L2 error */

    moonlab_nd_state_t* comp = moonlab_nd_state_create(4u, MOONLAB_STATE_REP_COMPRESSED, &cfg);
    moonlab_nd_state_t* dense = moonlab_nd_state_create(4u, MOONLAB_STATE_REP_DENSE, &cfg);
    CHECK(comp != NULL && dense != NULL);

    /* 5a. High-word bitvec (words[1] != 0) must NOT be silently truncated to words[0] */
    moonlab_bitvec_t high_bv;
    moonlab_bitvec_zero(&high_bv);
    high_bv.words[1] = 1ULL; /* Qubit 64 set, words[0] == 0 */

    CHECK(moonlab_nd_set_basis(comp, &high_bv) == MOONLAB_ND_ERR_QUBIT);
    CHECK(moonlab_nd_set_basis(dense, &high_bv) == MOONLAB_ND_ERR_QUBIT);

    double _Complex amp = 99.0;
    CHECK(moonlab_nd_get_amplitude(comp, &high_bv, &amp) == MOONLAB_ND_OK);
    CHECK(cabs(amp) == 0.0);
    amp = 99.0;
    CHECK(moonlab_nd_get_amplitude(dense, &high_bv, &amp) == MOONLAB_ND_OK);
    CHECK(cabs(amp) == 0.0);

    /* 5b. Zero-state / zero-norm sample guard */
    CHECK(moonlab_nd_apply_1q(comp, 0u, 0.0, 0.0, 0.0, 0.0) == MOONLAB_ND_OK);
    CHECK(moonlab_nd_apply_1q(dense, 0u, 0.0, 0.0, 0.0, 0.0) == MOONLAB_ND_OK);

    moonlab_bitvec_t shots[8];
    CHECK(moonlab_nd_sample(comp, 8u, 777ULL, shots) == MOONLAB_ND_ERR_INVALID);
    CHECK(moonlab_nd_sample(dense, 8u, 777ULL, shots) == MOONLAB_ND_ERR_INVALID);

    moonlab_nd_state_free(comp);
    moonlab_nd_state_free(dense);

    /* 5c. adaptive_router cumulative_l2_error persistence across migrations */
    moonlab_nd_state_t* s = moonlab_nd_state_create(4u, MOONLAB_STATE_REP_COMPRESSED, &cfg);
    CHECK(s != NULL);
    CHECK(moonlab_nd_apply_h(s, 0u) == MOONLAB_ND_OK);
    CHECK(moonlab_nd_apply_ry(s, 1u, 0.73) == MOONLAB_ND_OK);
    CHECK(moonlab_nd_apply_cnot(s, 0u, 2u) == MOONLAB_ND_OK);
    CHECK(moonlab_nd_apply_rx(s, 2u, -0.41) == MOONLAB_ND_OK);

    moonlab_nd_telemetry_t tel1;
    CHECK(moonlab_nd_telemetry(s, &tel1) == MOONLAB_ND_OK);
    CHECK(tel1.active_rep == MOONLAB_STATE_REP_COMPRESSED);
    CHECK(tel1.cumulative_l2_error > 0.0);

    /* Migrate COMPRESSED -> DENSE: cumulative_l2_error must NOT reset to 0.0 */
    CHECK(moonlab_nd_convert(s, MOONLAB_STATE_REP_DENSE) == MOONLAB_ND_OK);
    moonlab_nd_telemetry_t tel2;
    CHECK(moonlab_nd_telemetry(s, &tel2) == MOONLAB_ND_OK);
    CHECK(tel2.active_rep == MOONLAB_STATE_REP_DENSE);
    CHECK(tel2.migrations_count == 1u);
    CHECK(fabs(tel2.cumulative_l2_error - tel1.cumulative_l2_error) < 1e-15);

    /* Migrate DENSE -> SPARSE: cumulative_l2_error must still be preserved */
    CHECK(moonlab_nd_convert(s, MOONLAB_STATE_REP_SPARSE) == MOONLAB_ND_OK);
    moonlab_nd_telemetry_t tel3;
    CHECK(moonlab_nd_telemetry(s, &tel3) == MOONLAB_ND_OK);
    CHECK(tel3.active_rep == MOONLAB_STATE_REP_SPARSE);
    CHECK(tel3.migrations_count == 2u);
    CHECK(tel3.cumulative_l2_error >= tel1.cumulative_l2_error - 1e-15);

    /* Resetting to an exact computational basis state clears historical error */
    moonlab_bitvec_t zero_bv;
    moonlab_bitvec_zero(&zero_bv);
    CHECK(moonlab_nd_set_basis(s, &zero_bv) == MOONLAB_ND_OK);
    moonlab_nd_telemetry_t tel4;
    CHECK(moonlab_nd_telemetry(s, &tel4) == MOONLAB_ND_OK);
    CHECK(tel4.cumulative_l2_error == 0.0);

    moonlab_nd_state_free(s);
    printf("  ok (high-word guard, zero-norm guard, and L2 persistence verified)\n");
}

/* -------------------------------------------------------------------------
 * 6. quantum_state_init & QRNG v3 cleanup / repeated lifecycle
 * ------------------------------------------------------------------------- */
static void test_qrng_and_state_cleanup_lifecycle(void) {
    printf("Testing quantum_state_init error cleanup & QRNG v3 repeated lifecycle...\n");

    /* Invalid qubit counts must fail cleanly without leaks */
    quantum_state_t bad_state;
    memset(&bad_state, 0, sizeof(bad_state));
    CHECK(quantum_state_init(&bad_state, 0u) != QS_SUCCESS);
    CHECK(bad_state.amplitudes == NULL);
    CHECK(quantum_state_init(&bad_state, 100u) != QS_SUCCESS);
    CHECK(bad_state.amplitudes == NULL);

    /* Invalid QRNG config must null out caller's pointer */
    qrng_v3_config_t bad_cfg;
    qrng_v3_get_default_config(&bad_cfg);
    bad_cfg.num_qubits = 1u; /* Below MIN_QUBITS (4) */
    bad_cfg.enable_background_entropy = 0;
    qrng_v3_ctx_t* sentinel = (qrng_v3_ctx_t*)(uintptr_t)0x1;
    CHECK(qrng_v3_init_with_config(&sentinel, &bad_cfg) != QRNG_V3_SUCCESS);
    CHECK(sentinel == NULL);

    /* Repeated init / draw / mode switch / draw / free cycle */
    for (int iter = 0; iter < 5; ++iter) {
        qrng_v3_config_t cfg;
        qrng_v3_get_default_config(&cfg);
        cfg.num_qubits = 4u;
        cfg.mode = QRNG_V3_MODE_DIRECT;
        cfg.enable_background_entropy = 0;
        cfg.enable_bell_monitoring = 0;
        cfg.output_buffer_size = 64u;

        qrng_v3_ctx_t* ctx = NULL;
        CHECK(qrng_v3_init_with_config(&ctx, &cfg) == QRNG_V3_SUCCESS);
        CHECK(ctx != NULL);

        uint8_t buf1[32] = {0};
        uint8_t buf2[32] = {0};
        CHECK(qrng_v3_bytes(ctx, buf1, sizeof(buf1)) == QRNG_V3_SUCCESS);
        CHECK(qrng_v3_set_mode(ctx, QRNG_V3_MODE_DIRECT) == QRNG_V3_SUCCESS);
        CHECK(qrng_v3_bytes(ctx, buf2, sizeof(buf2)) == QRNG_V3_SUCCESS);

        /* Ensure bytes were actually generated (probability of 64 zero bytes is 2^-512) */
        int any_nonzero = 0;
        for (size_t i = 0; i < sizeof(buf1); ++i) {
            if (buf1[i] != 0u || buf2[i] != 0u) {
                any_nonzero = 1;
                break;
            }
        }
        CHECK(any_nonzero);

        qrng_v3_free(ctx);
    }

    printf("  ok (state error paths and 5x QRNG lifecycle clean)\n");
}

int main(void) {
    test_tn_frontier_dim_big_over_64();
    test_pauli_sparse_tombstone_saturation();
    test_clifford_70_qubits_and_pauli_frame_edge_probs();
    test_distributed_local_2q_asymmetry();
    test_nondense_compressed_ooc_and_router();
    test_qrng_and_state_cleanup_lifecycle();
    printf("All Wave 1 P0 bug regression & differential tests passed!\n");
    return 0;
}
