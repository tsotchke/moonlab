/**
 * @file test_k5_ir_compiler_qre.c
 * @brief ICC Verification for K5 (OpenQASM 3 dynamic teleportation, round-trip QASM3->IR->ZX->IR->QASM3
 *        semantic invariant via QCEC, QIR LLVM IR, SABRE routing, FTQC QRE & D1 Cryptanalysis).
 */

#include "../../src/ir/circuit_ir.h"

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

static void test_qasm3_dynamic_teleportation(void) {
    printf("Testing K5 OpenQASM 3 parser + dynamic mid-circuit measurement quantum teleportation...\n");
    /* Teleport |psi> = Ry(0.85)|0> from q[0] -> q[2] using dynamic `if (c[k] == 1)` feed-forward! */
    const char* qasm =
        "OPENQASM 3.0;\n"
        "include \"stdgates.inc\";\n"
        "qubit[3] q;\n"
        "bit[2] c;\n"
        "ry(0.85) q[0];\n"
        "h q[1];\n"
        "cx q[1], q[2];\n"
        "cx q[0], q[1];\n"
        "h q[0];\n"
        "c[0] = measure q[0];\n"
        "c[1] = measure q[1];\n"
        "if (c[1] == 1) x q[2];\n"
        "if (c[0] == 1) z q[2];\n";

    moonlab_ir_circuit_t* c = moonlab_ir_parse_qasm3(qasm);
    CHECK(c != NULL && c->num_qubits == 3u && c->num_cbits == 2u && c->num_ops == 9u);

    /* Verify across 8 different RNG measurement branches that q[2] ALWAYS receives EXACT Ry(0.85)|0>!
     * Exact <Z_2> = cos(0.85), <X_2> = sin(0.85)! */
    const moonlab_nd_pauli_t zp[1] = {MOONLAB_ND_PAULI_Z};
    const moonlab_nd_pauli_t xp[1] = {MOONLAB_ND_PAULI_X};
    const size_t q2[1] = {2u};
    for (uint64_t seed = 101ULL; seed < 109ULL; ++seed) {
        moonlab_nd_state_t* st = moonlab_nd_state_create(3u, MOONLAB_STATE_REP_DENSE, NULL);
        uint8_t cbits[2] = {0};
        CHECK(moonlab_ir_execute_k0(c, st, cbits, seed) == 0);
        double ez = 0.0, ex = 0.0;
        CHECK(moonlab_nd_expectation_pauli(st, zp, q2, 1u, &ez) == MOONLAB_ND_OK);
        CHECK(moonlab_nd_expectation_pauli(st, xp, q2, 1u, &ex) == MOONLAB_ND_OK);
        CHECK(fabs(ez - cos(0.85)) < 1e-11);
        CHECK(fabs(ex - sin(0.85)) < 1e-11);
        moonlab_nd_state_free(st);
    }

    /* Emit QIR LLVM IR and verify valid adaptive profile declarations */
    char* qir = moonlab_ir_emit_qir(c, "teleport_demo");
    CHECK(qir != NULL);
    CHECK(strstr(qir, "define void @teleport_demo()") != NULL);
    CHECK(strstr(qir, "@__quantum__qis__cnot__body") != NULL);
    CHECK(strstr(qir, "@__quantum__qis__mz__body") != NULL);
    CHECK(strstr(qir, "\"adaptive_profile\"") != NULL);
    free(qir);
    moonlab_ir_free(c);
    printf("  ok (teleportation <Z2>=cos(0.85), <X2>=sin(0.85) exact on all 8 measurement branches + valid QIR)\n");
}

static void test_zx_roundtrip_qcec_and_sabre(void) {
    printf("Testing K5 ZX T-count optimization, round-trip QASM3->IR->ZX->IR->QASM3 QCEC & SABRE routing...\n");
    const char* qasm =
        "OPENQASM 3.0;\n"
        "include \"stdgates.inc\";\n"
        "qubit[4] q;\n"
        "h q[0];\n"
        "t q[0];\n"
        "cx q[0], q[1];\n"
        "t q[0];\n"         /* Commutes past CX control -> merges with previous T into S (-2 T gates)! */
        "h q[2];\n"
        "h q[2];\n"         /* Cancels to I! */
        "cx q[1], q[3];\n"
        "tdg q[1];\n"
        "t q[1];\n"         /* Cancels to I (-2 T gates)! */
        "cx q[0], q[3];\n"; /* Non-adjacent on line topology -> requires SABRE SWAPs! */

    moonlab_ir_circuit_t* orig = moonlab_ir_parse_qasm3(qasm);
    CHECK(orig != NULL);

    moonlab_opt_stats_t stats;
    moonlab_ir_circuit_t* opt = moonlab_ir_optimize_zx(orig, &stats);
    CHECK(opt != NULL);
    CHECK(stats.t_count_before == 4u && stats.t_count_after == 0u); /* Eliminated ALL 4 T gates! */
    CHECK(stats.ops_after < stats.ops_before);

    /* Round-trip invariant (Tsotchke-chan requirement): QASM3 -> IR -> ZX -> IR -> QASM3 -> IR == orig! */
    char* emitted = moonlab_ir_emit_qasm3(opt);
    CHECK(emitted != NULL);
    moonlab_ir_circuit_t* reparsed = moonlab_ir_parse_qasm3(emitted);
    CHECK(reparsed != NULL);
    bool eq = false;
    double pfid = 0.0;
    CHECK(moonlab_ir_check_equivalence(orig, reparsed, NULL, 1e-10, &eq, &pfid) == 0);
    CHECK(eq && fabs(pfid - 1.0) < 1e-11);

    /* Verify QCEC CATCHES an injected single-gate fault! */
    moonlab_ir_circuit_t* faulty = moonlab_ir_clone(reparsed);
    moonlab_ir_op_t fault_t = {.kind = MOONLAB_IR_T, .qubits = {0, 0, 0}, .num_qubits = 1u, .cond_cbit = -1};
    moonlab_ir_append(faulty, &fault_t);
    bool eq_fault = true;
    CHECK(moonlab_ir_check_equivalence(orig, faulty, NULL, 1e-6, &eq_fault, &pfid) == 0);
    CHECK(!eq_fault);

    /* SABRE routing onto 4-qubit linear chain 0-1-2-3 + QCEC equivalence under final layout! */
    size_t eu[3] = {0, 1, 2}, ev[3] = {1, 2, 3};
    moonlab_coupling_map_t line_map = {4u, eu, ev, 3u};
    moonlab_sabre_result_t sres;
    moonlab_ir_circuit_t* routed = moonlab_ir_route_sabre(opt, &line_map, 0.005, &sres);
    CHECK(routed != NULL && sres.swaps_inserted >= 1u);
    CHECK(sres.added_error_overhead > 0.0); /* SWAP error budget explicitly tracked! */
    bool eq_routed = false;
    CHECK(moonlab_ir_check_equivalence(orig, routed, sres.final_layout, 1e-10, &eq_routed, &pfid) == 0);
    CHECK(eq_routed);

    /* Gridsynth Rz synthesis resource check */
    moonlab_rz_synth_result_t rzr;
    CHECK(moonlab_ir_synthesize_rz_clifford_t(0.37, 1e-10, NULL, 0u, &rzr) == 0);
    CHECK(rzr.t_count >= 90u && rzr.t_count <= 120u);

    free(emitted);
    moonlab_ir_free(orig); moonlab_ir_free(opt); moonlab_ir_free(reparsed);
    moonlab_ir_free(faulty); moonlab_ir_free(routed);
    printf("  ok (ZX T-count 4->0, QASM3 round-trip QCEC F=1.000000, fault caught, SABRE %zu SWAPs QCEC-verified)\n",
           sres.swaps_inserted);
}

static void test_ftqc_qre_and_cryptanalysis(void) {
    printf("Testing K5+D1 FTQC Resource Estimator (Surface vs Cultivation vs qLDPC) & Cryptanalysis Suite...\n");
    const char* qasm =
        "OPENQASM 3.0;\nqubit[12] q;\n"
        "h q[0]; ccx q[0], q[1], q[2]; ccx q[2], q[3], q[4]; t q[5]; rz(0.23) q[6];\n";
    moonlab_ir_circuit_t* c = moonlab_ir_parse_qasm3(qasm);
    moonlab_ftqc_resource_est_t qre;
    CHECK(moonlab_qre_estimate_circuit(c, 1e-3, 1.0, 1e-3, &qre) == 0);
    CHECK(qre.toffoli_count == 2u && qre.t_count > 32u);
    CHECK(qre.phys_qubits_cultivation < qre.phys_qubits_surface_15to1);
    CHECK(qre.phys_qubits_qldpc < qre.phys_qubits_cultivation);
    moonlab_ir_free(c);

    moonlab_cryptanalysis_report_t rsa_shor, rsa_regev, ecdlp, aes256, bkz;
    CHECK(moonlab_cryptanalysis_estimate(MOONLAB_CRYPTO_SHOR_RSA, 2048u, 64.0, &rsa_shor) == 0);
    CHECK(moonlab_cryptanalysis_estimate(MOONLAB_CRYPTO_REGEV_RSA, 2048u, 64.0, &rsa_regev) == 0);
    CHECK(moonlab_cryptanalysis_estimate(MOONLAB_CRYPTO_SHOR_ECDLP, 256u, 64.0, &ecdlp) == 0);
    CHECK(moonlab_cryptanalysis_estimate(MOONLAB_CRYPTO_GROVER_AES, 256u, 64.0, &aes256) == 0);
    CHECK(moonlab_cryptanalysis_estimate(MOONLAB_CRYPTO_BKZ_CORE_SVP, 600u, 64.0, &bkz) == 0);
    /* Regev asymptotically reduces gate depth below Shor on RSA-2048! */
    CHECK(rsa_regev.log2_t_depth < rsa_shor.log2_t_depth);
    CHECK(ecdlp.logical_qubits < rsa_shor.logical_qubits);
    CHECK(aes256.post_quantum_bits > 150.0); /* MAXDEPTH=2^64 penalty keeps AES-256 well above 128-bit PQ! */
    CHECK(fabs(bkz.post_quantum_bits - 0.257 * 600.0) < 1e-9);
    printf("  ok (QRE phys: SC-15to1=%zu > Cult=%zu > qLDPC=%zu; RSA-2048 Shor 2^%.1f vs Regev depth 2^%.1f; AES-256 PQ=%.1f bits)\n",
           qre.phys_qubits_surface_15to1, qre.phys_qubits_cultivation, qre.phys_qubits_qldpc,
           rsa_shor.log2_t_depth, rsa_regev.log2_t_depth, aes256.post_quantum_bits);
}

int main(void) {
    test_qasm3_dynamic_teleportation();
    test_zx_roundtrip_qcec_and_sabre();
    test_ftqc_qre_and_cryptanalysis();
    printf("All K5 IR, compiler, QCEC, FTQC QRE & cryptanalysis tests passed!\n");
    return 0;
}
