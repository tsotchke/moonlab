/**
 * @file test_nondense_backends.c
 * @brief Comprehensive ICC Differential & Scaling Verification for K0 Non-Dense Statevectors.
 */

#include "../../src/backends/nondense/state_backend.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(expr)                                                                            \
    do {                                                                                       \
        if (!(expr)) {                                                                         \
            fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #expr);         \
            exit(1);                                                                           \
        }                                                                                      \
    } while (0)

static void run_shared_circuit(moonlab_nd_state_t* s) {
    CHECK(moonlab_nd_apply_h(s, 0) == MOONLAB_ND_OK);
    CHECK(moonlab_nd_apply_ry(s, 1, 0.73) == MOONLAB_ND_OK);
    CHECK(moonlab_nd_apply_cnot(s, 0, 2) == MOONLAB_ND_OK);
    CHECK(moonlab_nd_apply_rx(s, 2, -0.41) == MOONLAB_ND_OK);
    CHECK(moonlab_nd_apply_cz(s, 1, 3) == MOONLAB_ND_OK);
    CHECK(moonlab_nd_apply_t(s, 0) == MOONLAB_ND_OK);
    CHECK(moonlab_nd_apply_givens(s, 2, 3, 0.55) == MOONLAB_ND_OK);
    const size_t ctrls[2] = {0, 1};
    CHECK(moonlab_nd_apply_mcx(s, ctrls, 2, 3) == MOONLAB_ND_OK);
}

static void test_cross_backend_differential_equivalence(void) {
    printf("Testing K0 cross-backend differential equivalence (Dense vs Sparse vs LIMDD vs Compressed vs Adaptive)...\n");
    const size_t n = 4;
    moonlab_nd_config_t cfg;
    moonlab_nd_config_default(&cfg);

    moonlab_nd_state_t* dense = moonlab_nd_state_create(n, MOONLAB_STATE_REP_DENSE, &cfg);
    moonlab_nd_state_t* sparse = moonlab_nd_state_create(n, MOONLAB_STATE_REP_SPARSE, &cfg);
    moonlab_nd_state_t* limdd = moonlab_nd_state_create(n, MOONLAB_STATE_REP_LIMDD, &cfg);
    moonlab_nd_state_t* comp = moonlab_nd_state_create(n, MOONLAB_STATE_REP_COMPRESSED, &cfg);
    moonlab_nd_state_t* adapt = moonlab_nd_state_create(n, MOONLAB_STATE_REP_ADAPTIVE, &cfg);
    CHECK(dense && sparse && limdd && comp && adapt);

    run_shared_circuit(dense);
    run_shared_circuit(sparse);
    run_shared_circuit(limdd);
    run_shared_circuit(comp);
    run_shared_circuit(adapt);

    /* Exact match across Dense, Sparse, LIMDD, Adaptive (< 1e-12) and certified L2 bound on Compressed! */
    moonlab_nd_telemetry_t comp_tel;
    CHECK(moonlab_nd_telemetry(comp, &comp_tel) == MOONLAB_ND_OK);
    CHECK(comp_tel.memory_bytes < (1u << n) * sizeof(double _Complex) + 64u);
    CHECK(comp_tel.cumulative_l2_error < 1e-2);

    double l2_comp_diff = 0.0;
    for (uint64_t m = 0; m < (1ULL << n); ++m) {
        moonlab_bitvec_t b;
        moonlab_bitvec_from_u64(&b, m);
        double _Complex ad, as, al, ac, aa;
        CHECK(moonlab_nd_get_amplitude(dense, &b, &ad) == MOONLAB_ND_OK);
        CHECK(moonlab_nd_get_amplitude(sparse, &b, &as) == MOONLAB_ND_OK);
        CHECK(moonlab_nd_get_amplitude(limdd, &b, &al) == MOONLAB_ND_OK);
        CHECK(moonlab_nd_get_amplitude(comp, &b, &ac) == MOONLAB_ND_OK);
        CHECK(moonlab_nd_get_amplitude(adapt, &b, &aa) == MOONLAB_ND_OK);
        CHECK(cabs(ad - as) < 1e-12);
        CHECK(cabs(ad - al) < 1e-12);
        CHECK(cabs(ad - aa) < 1e-12);
        double d = cabs(ad - ac);
        l2_comp_diff += d * d;
    }
    CHECK(sqrt(l2_comp_diff) <= comp_tel.cumulative_l2_error + 1e-10);

    /* Cross-check Pauli expectations <X0 Y1 Z2 Z3>. */
    const moonlab_nd_pauli_t ops[4] = {MOONLAB_ND_PAULI_X, MOONLAB_ND_PAULI_Y, MOONLAB_ND_PAULI_Z, MOONLAB_ND_PAULI_Z};
    const size_t qs[4] = {0, 1, 2, 3};
    double ed, es, el, ec, ea;
    CHECK(moonlab_nd_expectation_pauli(dense, ops, qs, 4, &ed) == MOONLAB_ND_OK);
    CHECK(moonlab_nd_expectation_pauli(sparse, ops, qs, 4, &es) == MOONLAB_ND_OK);
    CHECK(moonlab_nd_expectation_pauli(limdd, ops, qs, 4, &el) == MOONLAB_ND_OK);
    CHECK(moonlab_nd_expectation_pauli(comp, ops, qs, 4, &ec) == MOONLAB_ND_OK);
    CHECK(moonlab_nd_expectation_pauli(adapt, ops, qs, 4, &ea) == MOONLAB_ND_OK);
    CHECK(fabs(ed - es) < 1e-12);
    CHECK(fabs(ed - el) < 1e-12);
    CHECK(fabs(ed - ea) < 1e-12);
    CHECK(fabs(ed - ec) < 2.0 * comp_tel.cumulative_l2_error + 1e-6);

    moonlab_nd_state_free(dense);
    moonlab_nd_state_free(sparse);
    moonlab_nd_state_free(limdd);
    moonlab_nd_state_free(comp);
    moonlab_nd_state_free(adapt);
    printf("  ok (all 5 backends matched to <1e-12 exact / certified L2=%.2e compressed, actual L2=%.2e)\n",
           comp_tel.cumulative_l2_error, sqrt(l2_comp_diff));
}

static void test_512_qubit_sparse_and_deferred_hadamard(void) {
    printf("Testing K0 512-qubit Sparse GHZ, MCX arithmetic, and deferred-Hadamard cancellation...\n");
    moonlab_nd_config_t cfg;
    moonlab_nd_config_default(&cfg);
    moonlab_nd_state_t* s = moonlab_nd_state_create(512, MOONLAB_STATE_REP_SPARSE, &cfg);
    CHECK(s != NULL);

    /* Deferred H*H = I cancellation on 100 qubits without ever expanding nnz past 1! */
    for (size_t q = 0; q < 100; ++q) {
        CHECK(moonlab_nd_apply_h(s, q) == MOONLAB_ND_OK);
        CHECK(moonlab_nd_apply_h(s, q) == MOONLAB_ND_OK);
    }
    moonlab_nd_telemetry_t tel;
    CHECK(moonlab_nd_telemetry(s, &tel) == MOONLAB_ND_OK);
    CHECK(tel.active_entries == 1u && tel.deferred_gates_queued == 0u);

    /* Build a genuine 512-qubit GHZ state (|0...0> + |1...1>) / sqrt(2). */
    CHECK(moonlab_nd_apply_h(s, 0) == MOONLAB_ND_OK);
    for (size_t q = 0; q < 511; ++q) {
        CHECK(moonlab_nd_apply_cnot(s, q, q + 1) == MOONLAB_ND_OK);
    }
    /* Apply a 5-controlled Toffoli targeting qubit 511 (flips |1...1> -> |1...10> on bit 511). */
    const size_t ctrls[5] = {0, 64, 128, 256, 510};
    CHECK(moonlab_nd_apply_mcx(s, ctrls, 5, 511) == MOONLAB_ND_OK);

    CHECK(moonlab_nd_telemetry(s, &tel) == MOONLAB_ND_OK);
    CHECK(tel.num_qubits == 512u && tel.active_entries == 2u);

    double nsq = 0.0;
    CHECK(moonlab_nd_norm_sq(s, &nsq) == MOONLAB_ND_OK);
    CHECK(fabs(nsq - 1.0) < 1e-12);

    /* Verify <Z_0 Z_510> == +1.0, <Z_0 Z_511> == 0.0, and <Z_511> == +1.0 (MCX forces q511=0 on both branches)! */
    const moonlab_nd_pauli_t zz[2] = {MOONLAB_ND_PAULI_Z, MOONLAB_ND_PAULI_Z};
    const moonlab_nd_pauli_t z1[1] = {MOONLAB_ND_PAULI_Z};
    const size_t p_same[2] = {0, 510};
    const size_t p_flip[2] = {0, 511};
    const size_t q511[1] = {511};
    double e_same = 0.0, e_flip = 0.0, e_z511 = 0.0;
    CHECK(moonlab_nd_expectation_pauli(s, zz, p_same, 2, &e_same) == MOONLAB_ND_OK);
    CHECK(moonlab_nd_expectation_pauli(s, zz, p_flip, 2, &e_flip) == MOONLAB_ND_OK);
    CHECK(moonlab_nd_expectation_pauli(s, z1, q511, 1, &e_z511) == MOONLAB_ND_OK);
    CHECK(fabs(e_same - 1.0) < 1e-12);
    CHECK(fabs(e_flip - 0.0) < 1e-12);
    CHECK(fabs(e_z511 - 1.0) < 1e-12);

    moonlab_bitvec_t shots[64];
    CHECK(moonlab_nd_sample(s, 64, 4242, shots) == MOONLAB_ND_OK);
    for (size_t i = 0; i < 64; ++i) {
        CHECK(moonlab_bitvec_get(&shots[i], 0) == moonlab_bitvec_get(&shots[i], 510));
        CHECK(moonlab_bitvec_get(&shots[i], 511) == 0);
    }
    moonlab_nd_state_free(s);
    printf("  ok (512-qubit GHZ+MCX exact in %zu entries, %.1f KiB)\n",
           tel.active_entries, (double)tel.memory_bytes / 1024.0);
}

static void test_64_orbital_symmetry_sector_and_adaptive_migration(void) {
    printf("Testing K0 64-orbital exact U(1) symmetry sector (C(64,2)=2016 vs 2^64) + Adaptive migration...\n");
    moonlab_nd_state_t* sec = moonlab_nd_state_create_sector(64, 2, false, 0, 0, NULL);
    CHECK(sec != NULL);

    moonlab_nd_telemetry_t tel;
    CHECK(moonlab_nd_telemetry(sec, &tel) == MOONLAB_ND_OK);
    CHECK(tel.active_rep == MOONLAB_STATE_REP_SYMMETRY_SECTOR);
    CHECK(tel.active_entries == 2016u); /* Exact C(64, 2) instead of 1.84e19! */

    /* Apply particle-conserving Givens rotations + CZ across distant orbitals 0..63. */
    CHECK(moonlab_nd_apply_givens(sec, 1, 31, 0.65) == MOONLAB_ND_OK);
    CHECK(moonlab_nd_apply_givens(sec, 0, 63, -0.42) == MOONLAB_ND_OK);
    CHECK(moonlab_nd_apply_cz(sec, 31, 63) == MOONLAB_ND_OK);
    CHECK(moonlab_nd_telemetry(sec, &tel) == MOONLAB_ND_OK);
    CHECK(tel.active_rep == MOONLAB_STATE_REP_SYMMETRY_SECTOR);
    CHECK(tel.migrations_count == 0u);

    double nsq = 0.0;
    CHECK(moonlab_nd_norm_sq(sec, &nsq) == MOONLAB_ND_OK);
    CHECK(fabs(nsq - 1.0) < 1e-12);

    /* Sample shots and verify EVERY shot has exact Hamming weight == 2! */
    moonlab_bitvec_t shots[32];
    CHECK(moonlab_nd_sample(sec, 32, 999, shots) == MOONLAB_ND_OK);
    for (size_t i = 0; i < 32; ++i) {
        CHECK(moonlab_bitvec_popcount(&shots[i]) == 2u);
    }

    /* Now inject a sector-breaking Hadamard on qubit 10 -> Router transparently migrates to SPARSE! */
    CHECK(moonlab_nd_apply_h(sec, 10) == MOONLAB_ND_OK);
    CHECK(moonlab_nd_telemetry(sec, &tel) == MOONLAB_ND_OK);
    CHECK(tel.active_rep == MOONLAB_STATE_REP_SPARSE);
    CHECK(tel.migrations_count == 1u);
    CHECK(moonlab_nd_norm_sq(sec, &nsq) == MOONLAB_ND_OK);
    CHECK(fabs(nsq - 1.0) < 1e-12);

    moonlab_nd_state_free(sec);
    printf("  ok (64-orbital sector dim=2016 exact, migrated cleanly to SPARSE on H)\n");
}

static void test_128_qubit_limdd_ghz(void) {
    printf("Testing K0 128-qubit LIMDD GHZ state in O(N) nodes...\n");
    moonlab_nd_state_t* d = moonlab_nd_state_create(128, MOONLAB_STATE_REP_LIMDD, NULL);
    CHECK(d != NULL);
    CHECK(moonlab_nd_apply_h(d, 0) == MOONLAB_ND_OK);
    for (size_t q = 0; q < 127; ++q) {
        CHECK(moonlab_nd_apply_cnot(d, q, q + 1) == MOONLAB_ND_OK);
    }
    double nsq = 0.0;
    CHECK(moonlab_nd_norm_sq(d, &nsq) == MOONLAB_ND_OK);
    CHECK(fabs(nsq - 1.0) < 1e-12);

    const moonlab_nd_pauli_t zz[2] = {MOONLAB_ND_PAULI_Z, MOONLAB_ND_PAULI_Z};
    const size_t qs[2] = {0, 127};
    double ezz = 0.0;
    CHECK(moonlab_nd_expectation_pauli(d, zz, qs, 2, &ezz) == MOONLAB_ND_OK);
    CHECK(fabs(ezz - 1.0) < 1e-12);

    moonlab_nd_telemetry_t tel;
    CHECK(moonlab_nd_telemetry(d, &tel) == MOONLAB_ND_OK);
    CHECK(tel.active_entries < 4096u);
    moonlab_nd_state_free(d);
    printf("  ok (128-qubit LIMDD GHZ exact, %zu nodes)\n", tel.active_entries);
}

int main(void) {
    test_cross_backend_differential_equivalence();
    test_512_qubit_sparse_and_deferred_hadamard();
    test_64_orbital_symmetry_sector_and_adaptive_migration();
    test_128_qubit_limdd_ghz();
    printf("All K0 non-dense statevector tests passed!\n");
    return 0;
}
