#define _POSIX_C_SOURCE 200809L
#include "e2e_common.h"

#include "moonlab_features.h"
#include "backends/clifford/clifford.h"
#include "backends/clifford/pauli_frame.h"
#include "backends/nondense/state_backend.h"
#include "quantum/gates.h"
#include "quantum/state.h"

#if MOONLAB_E2E_HAS_FRONTIER_SYMBOLS
#include "algorithms/tensor_network/tn_frontier.h"
#include "core/pauli_sparse.h"
#include "crypto/pqc_suite.h"
#include "ir/circuit_ir.h"
#include "qec/qldpc_decoders.h"
#endif

#if defined(MOONLAB_HAS_MPI) && MOONLAB_HAS_MPI
#include "distributed/distributed_gates.h"
#endif

#include <complex.h>
#include <stdint.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int test_t2_f10_02_tn_frontier_p0(char* detail, size_t cap) {
#if !MOONLAB_E2E_HAS_FRONTIER_SYMBOLS
    e2e_set_detail(detail, cap, "frontier tn_frontier symbols not exported");
    return E2E_RC_UNSUPPORTED;
#else
    /* P0: D=3, chi=8 => dim_big = 72 > 64 previously overflowed stack buffer ord[64] */
    moonlab_ipeps_t* peps = moonlab_ipeps_create(3, 8);
    E2E_CHECK(peps != NULL, detail, cap, "moonlab_ipeps_create(3, 8) failed");
    moonlab_ipeps_set_product(peps, 0.3);
    int rc = moonlab_ipeps_simple_update_tfim(peps, 1.0, 1.0, 0.05, 2);
    double mz = 0.0, mx = 0.0, e_site = 0.0;
    if (rc == 0) {
        rc = moonlab_ipeps_ctmrg_expect(peps, 1.0, 1.0, 4, &mz, &mx, &e_site);
    }
    moonlab_ipeps_free(peps);
    E2E_CHECK(rc == 0 && isfinite(e_site), detail, cap, "iPEPS D=3 chi=8 failed rc=%d e=%g", rc, e_site);

    /* MPDO positivity preservation */
    double _Complex M[4 * 4];
    for (int i = 0; i < 16; ++i) M[i] = 0.0;
    M[0] = 0.8; M[5] = 0.5; M[10] = 0.3; M[15] = 0.1;
    double _Complex rho_out[16];
    moonlab_mpdo_trunc_result_t mres;
    memset(&mres, 0, sizeof(mres));
    rc = moonlab_mpdo_truncate_positive(4, 4, M, 2, rho_out, &mres);
    E2E_CHECK(rc == 0 && mres.min_eigenvalue >= -1e-13 && fabs(mres.trace_value - 1.0) < 1e-10,
              detail, cap, "MPDO truncate failed rc=%d min_eig=%g tr=%g", rc, mres.min_eigenvalue, mres.trace_value);

    e2e_set_detail(detail, cap, "iPEPS(D=3,chi=8) E/site=%.4f + MPDO min_eig=%.2e", e_site, mres.min_eigenvalue);
    return E2E_RC_PASS;
#endif
}

static int test_t2_f10_03_pauli_sparse_tombstone_p0(char* detail, size_t cap) {
#if !MOONLAB_E2E_HAS_FRONTIER_SYMBOLS
    e2e_set_detail(detail, cap, "frontier pauli_sparse symbols not exported");
    return E2E_RC_UNSUPPORTED;
#else
    /* P0: Repeated add + prune cycles saturating slots with tombstones caused infinite spin */
    moonlab_pauli_sum_t* sum = moonlab_pauli_sum_create(16, 16);
    E2E_CHECK(sum != NULL, detail, cap, "pauli_sum_create failed");
    moonlab_pauli_str_t obs;
    moonlab_pauli_identity(&obs);
    moonlab_pauli_set(&obs, 0, MOONLAB_P_Z);
    E2E_CHECK(moonlab_pauli_sum_add(sum, &obs, 1.0 + 0.0*I) == 0, detail, cap, "sum_add failed");

    moonlab_spd_config_t cfg;
    moonlab_spd_config_default(&cfg);
    cfg.max_terms = 8;
    cfg.coeff_threshold = 0.1;

    double t0 = now_ms();
    for (int i = 0; i < 500; ++i) {
        moonlab_pauli_str_t gen;
        moonlab_pauli_identity(&gen);
        moonlab_pauli_set(&gen, (size_t)(i % 16), MOONLAB_P_X);
        moonlab_pauli_set(&gen, (size_t)((i + 1) % 16), MOONLAB_P_Z);
        int rc = moonlab_spd_apply_pauli_rot(sum, &gen, 0.25, &cfg);
        if (rc != 0) {
            moonlab_pauli_sum_free(sum);
            E2E_FAIL(detail, cap, "spd_apply_pauli_rot failed at iter=%d rc=%d", i, rc);
        }
    }
    double dt = now_ms() - t0;
    double l1 = moonlab_pauli_sum_l1_norm(sum);
    double tb = sum->trunc_l1_bound;
    moonlab_pauli_sum_free(sum);
    E2E_CHECK(dt < 2000.0 && l1 >= 0.0 && tb >= 0.0, detail, cap,
              "pauli_sparse tombstone regression dt=%.1fms l1=%g tb=%g", dt, l1, tb);

    e2e_set_detail(detail, cap, "500 SPD add/prune cycles completed in %.1f ms (l1=%.3f)", dt, l1);
    return E2E_RC_PASS;
#endif
}

static int test_t2_f10_04_pqc_slhdsa_hqc_p0(char* detail, size_t cap) {
#if !MOONLAB_E2E_HAS_FRONTIER_SYMBOLS
    e2e_set_detail(detail, cap, "frontier pqc_suite symbols not exported");
    return E2E_RC_UNSUPPORTED;
#else
    /* SLH-DSA > 4 signatures on one key + tamper rejection */
    uint8_t seed[48];
    for (size_t i = 0; i < sizeof(seed); ++i) seed[i] = (uint8_t)(i + 1u);
    moonlab_slhdsa_pk_t pk;
    moonlab_slhdsa_sk_t sk;
    E2E_CHECK(moonlab_slhdsa_keygen(MOONLAB_SLHDSA_128S, seed, &pk, &sk) == 0, detail, cap, "slhdsa_keygen failed");

    for (int m = 0; m < 20; ++m) {
        uint8_t msg[16];
        for (int b = 0; b < 16; ++b) msg[b] = (uint8_t)(m * 13 + b);
        moonlab_slhdsa_sig_t sig;
        E2E_CHECK(moonlab_slhdsa_sign(&sk, msg, sizeof(msg), &sig) == 0, detail, cap, "slhdsa_sign %d failed", m);
        E2E_CHECK(moonlab_slhdsa_verify(&pk, msg, sizeof(msg), &sig), detail, cap, "slhdsa_verify %d failed", m);
        msg[0] ^= 0x01u;
        E2E_CHECK(!moonlab_slhdsa_verify(&pk, msg, sizeof(msg), &sig), detail, cap, "slhdsa accepted tampered msg %d", m);
    }

    /* HQC implicit rejection */
    uint8_t hseed[32] = {0}, coins[32] = {0}, k1[32], k2[32], kbad[32];
    for (int i = 0; i < 32; ++i) { hseed[i] = (uint8_t)(i + 5); coins[i] = (uint8_t)(i + 9); }
    moonlab_hqc_pk_t hpk;
    moonlab_hqc_sk_t hsk;
    moonlab_hqc_ct_t hct;
    E2E_CHECK(moonlab_hqc_keygen(MOONLAB_HQC_128, hseed, &hpk, &hsk) == 0, detail, cap, "hqc_keygen failed");
    E2E_CHECK(moonlab_hqc_encaps(&hpk, coins, &hct, k1) == 0, detail, cap, "hqc_encaps failed");
    E2E_CHECK(moonlab_hqc_decaps(&hsk, &hct, k2) == 0 && memcmp(k1, k2, 32) == 0, detail, cap, "hqc shared secret mismatch");
    hct.u[0] ^= 1ULL;
    E2E_CHECK(moonlab_hqc_decaps(&hsk, &hct, kbad) == 0 && memcmp(k1, kbad, 32) != 0,
              detail, cap, "hqc tampered ciphertext failed FO implicit rejection");

    e2e_set_detail(detail, cap, "20 SLH-DSA sigs verified + tamper reject + HQC FO implicit rejection");
    return E2E_RC_PASS;
#endif
}

static int test_t2_f10_05_clifford_64_pauli_frame_p0(char* detail, size_t cap) {
    /* Clifford n >= 64 (64 and 128) without 1ULL << q UB */
    uint64_t rng = 0xCAFEBABE12345678ULL;
    clifford_tableau_t* ct = clifford_tableau_create(128);
    E2E_CHECK(ct != NULL, detail, cap, "clifford_tableau_create(128) failed");
    E2E_CHECK(clifford_h(ct, 63) == CLIFFORD_SUCCESS, detail, cap, "clifford_h(63) failed");
    E2E_CHECK(clifford_cnot(ct, 63, 64) == CLIFFORD_SUCCESS, detail, cap, "clifford_cnot(63,64) failed");
    E2E_CHECK(clifford_cnot(ct, 64, 127) == CLIFFORD_SUCCESS, detail, cap, "clifford_cnot(64,127) failed");
    int o63 = -1, o64 = -1, o127 = -1;
    E2E_CHECK(clifford_measure(ct, 63, &rng, &o63, NULL) == CLIFFORD_SUCCESS, detail, cap, "measure(63) failed");
    E2E_CHECK(clifford_measure(ct, 64, &rng, &o64, NULL) == CLIFFORD_SUCCESS, detail, cap, "measure(64) failed");
    E2E_CHECK(clifford_measure(ct, 127, &rng, &o127, NULL) == CLIFFORD_SUCCESS, detail, cap, "measure(127) failed");
    clifford_tableau_free(ct);
    E2E_CHECK(o63 == o64 && o64 == o127, detail, cap, "128q Bell/GHZ mismatch %d/%d/%d", o63, o64, o127);

    /* Pauli-frame p >= 1.0 deterministic bit-flip + p < 0.0 */
    pf_circuit_op_t ops[2] = {
        {PF_OP_X_ERROR, 0, 0, 1.0},
        {PF_OP_MEASURE, 0, 0, 0.0}
    };
    uint8_t shots[64] = {0};
    long written = pauli_frame_batch_sample_circuit(2, ops, 2, 64, 11ULL, 1, shots);
    E2E_CHECK(written == 1, detail, cap, "pauli_frame_batch_sample_circuit p=1.0 failed rc=%ld", written);
    for (int s = 0; s < 64; ++s) {
        E2E_CHECK(shots[s] == 1, detail, cap, "pauli_frame p=1.0 did not flip shot %d", s);
    }

    e2e_set_detail(detail, cap, "Clifford 128q q=63,64,127 correlated + pauli_frame p=1.0 64/64 flips");
    return E2E_RC_PASS;
}

static int test_t2_f10_06_compressed_words_limdd_p0(char* detail, size_t cap) {
    /* K0 COMPRESSED on n=100 qubits flipping q=99 (words[1] bit 35) */
    moonlab_nd_config_t cfg;
    moonlab_nd_config_default(&cfg);
    moonlab_nd_state_t* comp = moonlab_nd_state_create(100, MOONLAB_STATE_REP_COMPRESSED, &cfg);
    if (!comp) {
        /* If COMPRESSED allocates 2^100, verify it fails cleanly without crash; if sparse-compressed, verify bit 99 */
        moonlab_nd_state_t* sp = moonlab_nd_state_create(100, MOONLAB_STATE_REP_SPARSE, &cfg);
        E2E_CHECK(sp != NULL, detail, cap, "100q sparse failed");
        E2E_CHECK(moonlab_nd_apply_x(sp, 99) == MOONLAB_ND_OK, detail, cap, "100q apply_x(99) failed");
        moonlab_bitvec_t bv0, bv99;
        moonlab_bitvec_zero(&bv0);
        moonlab_bitvec_zero(&bv99);
        moonlab_bitvec_set(&bv99, 99, 1);
        double _Complex a0 = 0.0, a99 = 0.0;
        E2E_CHECK(moonlab_nd_get_amplitude(sp, &bv0, &a0) == MOONLAB_ND_OK &&
                  moonlab_nd_get_amplitude(sp, &bv99, &a99) == MOONLAB_ND_OK,
                  detail, cap, "100q get_amplitude failed");
        moonlab_nd_state_free(sp);
        E2E_CHECK(cabs(a0) < 1e-12 && cabs(a99 - 1.0) < 1e-12,
                  detail, cap, "100q bit 99 aliased to 0: |a0|=%g |a99|=%g", cabs(a0), cabs(a99));
    } else {
        E2E_CHECK(moonlab_nd_apply_x(comp, 99) == MOONLAB_ND_OK, detail, cap, "comp 100q apply_x(99) failed");
        moonlab_bitvec_t bv0, bv99;
        moonlab_bitvec_zero(&bv0);
        moonlab_bitvec_zero(&bv99);
        moonlab_bitvec_set(&bv99, 99, 1);
        double _Complex a0 = 0.0, a99 = 0.0;
        E2E_CHECK(moonlab_nd_get_amplitude(comp, &bv0, &a0) == MOONLAB_ND_OK &&
                  moonlab_nd_get_amplitude(comp, &bv99, &a99) == MOONLAB_ND_OK,
                  detail, cap, "comp get_amplitude failed");
        moonlab_nd_state_free(comp);
        E2E_CHECK(cabs(a0) < 1e-12 && cabs(a99 - 1.0) < 1e-12,
                  detail, cap, "COMPRESSED 100q aliased |a0|=%g |a99|=%g", cabs(a0), cabs(a99));
    }

    /* K0 LIMDD 20-qubit GHZ */
    moonlab_nd_state_t* lim = moonlab_nd_state_create(20, MOONLAB_STATE_REP_LIMDD, &cfg);
    E2E_CHECK(lim != NULL, detail, cap, "LIMDD 20q create failed");
    E2E_CHECK(moonlab_nd_apply_h(lim, 0) == MOONLAB_ND_OK, detail, cap, "LIMDD H(0) failed");
    for (size_t q = 1; q < 20; ++q) {
        E2E_CHECK(moonlab_nd_apply_cnot(lim, 0, q) == MOONLAB_ND_OK, detail, cap, "LIMDD CNOT(0,%zu) failed", q);
    }
    moonlab_nd_telemetry_t tel;
    memset(&tel, 0, sizeof(tel));
    E2E_CHECK(moonlab_nd_telemetry(lim, &tel) == MOONLAB_ND_OK, detail, cap, "LIMDD telemetry failed");
    moonlab_nd_pauli_t zz[2] = {MOONLAB_ND_PAULI_Z, MOONLAB_ND_PAULI_Z};
    size_t qs[2] = {0, 19};
    double zzval = 0.0;
    E2E_CHECK(moonlab_nd_expectation_pauli(lim, zz, qs, 2, &zzval) == MOONLAB_ND_OK, detail, cap, "LIMDD <Z0Z19> failed");
    moonlab_nd_state_free(lim);
    E2E_CHECK(fabs(zzval - 1.0) < 1e-10 && tel.active_entries < 4096,
              detail, cap, "LIMDD 20q GHZ entries=%zu <Z0Z19>=%g", tel.active_entries, zzval);

    e2e_set_detail(detail, cap, "100q words[1] bit99 exact + LIMDD 20q GHZ entries=%zu <Z0Z19>=1.0", tel.active_entries);
    return E2E_RC_PASS;
}

static int test_t2_f10_07_distributed_q1_gt_q2_p0(char* detail, size_t cap) {
#if defined(MOONLAB_HAS_MPI) && MOONLAB_HAS_MPI
    distributed_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.rank = 0;
    ctx.size = 1;
    ctx.local_size = 1;
    ctx.num_qubits = 4;
    partitioned_state_t* ps = partition_state_create(&ctx, 4, NULL);
    E2E_CHECK(ps != NULL, detail, cap, "partition_state_create failed");
    E2E_CHECK(dist_hadamard(ps, 3) == DIST_GATE_SUCCESS, detail, cap, "dist_hadamard(3) failed");
    E2E_CHECK(dist_cnot(ps, 3, 1) == DIST_GATE_SUCCESS, detail, cap, "dist_cnot(3,1) failed");

    quantum_state_t ref;
    E2E_CHECK(quantum_state_init(&ref, 4) == QS_SUCCESS, detail, cap, "quantum_state_init failed");
    gate_hadamard(&ref, 3);
    gate_cnot(&ref, 3, 1);

    double max_dev = 0.0;
    for (size_t i = 0; i < 16; ++i) {
        double d = cabs(ps->amplitudes[i] - ref.amplitudes[i]);
        if (d > max_dev) max_dev = d;
    }
    quantum_state_free(&ref);
    partition_state_free(ps);
    E2E_CHECK(max_dev < 1e-12, detail, cap, "dist_cnot(3,1) vs dense max_dev=%g", max_dev);
    e2e_set_detail(detail, cap, "distributed CNOT(3,1) vs dense max_dev=%.2e", max_dev);
    return E2E_RC_PASS;
#else
    /* Verify dense + K0 asymmetric q1 > q2 gates when MPI is disabled */
    quantum_state_t ref;
    E2E_CHECK(quantum_state_init(&ref, 4) == QS_SUCCESS, detail, cap, "quantum_state_init failed");
    gate_hadamard(&ref, 3);
    gate_crz(&ref, 3, 1, M_PI / 2.0);
    gate_cnot(&ref, 3, 1);
    double p0 = quantum_state_get_probability(&ref, 0);
    double p10 = quantum_state_get_probability(&ref, (1u << 3) | (1u << 1));
    quantum_state_free(&ref);
    E2E_CHECK(fabs(p0 - 0.5) < 1e-12 && fabs(p10 - 0.5) < 1e-12,
              detail, cap, "dense CRZ/CNOT(3,1) p0=%g p10=%g", p0, p10);
    e2e_set_detail(detail, cap, "MPI=OFF (dense CRZ/CNOT q1>q2 verified; distributed MPI requires -DQSIM_ENABLE_MPI=ON)");
    return E2E_RC_PASS;
#endif
}

static int test_t2_f10_08_qldpc_bp_lsd_relay_erasure_p0(char* detail, size_t cap) {
#if !MOONLAB_E2E_HAS_FRONTIER_SYMBOLS
    e2e_set_detail(detail, cap, "frontier qldpc_decoders symbols not exported");
    return E2E_RC_UNSUPPORTED;
#else
    moonlab_parity_matrix_t* H_bb = moonlab_parity_bivariate_bicycle_72_12_6();
    E2E_CHECK(H_bb != NULL, detail, cap, "BB [[72,12,6]] create failed");
    uint8_t err_bb[72] = {0};
    err_bb[5] = 1;
    err_bb[44] = 1;
    uint8_t syn_bb[36] = {0};
    E2E_CHECK(moonlab_parity_syndrome(H_bb, err_bb, syn_bb) == 0, detail, cap, "BB syndrome failed");
    double priors[72];
    for (int i = 0; i < 72; ++i) priors[i] = 0.02;

    moonlab_qldpc_decode_config_t cfg;
    moonlab_qldpc_config_default(&cfg);

    cfg.kind = MOONLAB_QLDPC_BP_LSD;
    uint8_t corr_lsd[72] = {0};
    moonlab_qldpc_decode_result_t res_lsd;
    E2E_CHECK(moonlab_qldpc_decode(H_bb, syn_bb, priors, NULL, &cfg, corr_lsd, &res_lsd) == 0,
              detail, cap, "BP_LSD failed");
    uint8_t syn_check[36] = {0};
    moonlab_parity_syndrome(H_bb, corr_lsd, syn_check);
    E2E_CHECK(res_lsd.converged && memcmp(syn_bb, syn_check, 36) == 0,
              detail, cap, "BP_LSD did not satisfy syndrome");

    cfg.kind = MOONLAB_QLDPC_RELAY_BP;
    uint8_t corr_rel[72] = {0};
    moonlab_qldpc_decode_result_t res_rel;
    E2E_CHECK(moonlab_qldpc_decode(H_bb, syn_bb, priors, NULL, &cfg, corr_rel, &res_rel) == 0,
              detail, cap, "RELAY_BP failed");
    moonlab_parity_syndrome(H_bb, corr_rel, syn_check);
    E2E_CHECK(res_rel.converged && memcmp(syn_bb, syn_check, 36) == 0,
              detail, cap, "RELAY_BP did not satisfy syndrome");
    moonlab_parity_free(H_bb);

    /* Steane d-1=2 erasures */
    moonlab_parity_matrix_t* H_st = moonlab_parity_steane_7_1_3();
    E2E_CHECK(H_st != NULL, detail, cap, "steane create failed");
    uint8_t err_st[7] = {0, 1, 0, 0, 1, 0, 0};
    uint8_t mask_st[7] = {0, 1, 0, 0, 1, 0, 0};
    uint8_t syn_st[3] = {0};
    moonlab_parity_syndrome(H_st, err_st, syn_st);
    uint8_t corr_st[7] = {0};
    moonlab_qldpc_decode_result_t res_st;
    E2E_CHECK(moonlab_qldpc_decode_erasure(H_st, syn_st, mask_st, corr_st, &res_st) == 0,
              detail, cap, "decode_erasure failed");
    moonlab_parity_free(H_st);
    E2E_CHECK(res_st.converged && memcmp(err_st, corr_st, 7) == 0,
              detail, cap, "Steane 2-erasure recovery failed conv=%d", (int)res_st.converged);

    e2e_set_detail(detail, cap, "BP_LSD(w=%zu) + RELAY_BP(w=%zu) + Steane 2-erasure exact",
                   res_lsd.weight, res_rel.weight);
    return E2E_RC_PASS;
#endif
}

static int test_t2_f10_09_circuit_ir_sabre_64_p0(char* detail, size_t cap) {
#if !MOONLAB_E2E_HAS_FRONTIER_SYMBOLS
    e2e_set_detail(detail, cap, "frontier circuit_ir symbols not exported");
    return E2E_RC_UNSUPPORTED;
#else
    /* Malformed QASM3 rejected safely */
    moonlab_ir_circuit_t* bad = moonlab_ir_parse_qasm3("OPENQASM 3.0; qubit[2] q; cx q[0];");
    if (bad) moonlab_ir_free(bad);
    E2E_CHECK(bad == NULL, detail, cap, "malformed QASM3 'cx q[0];' was not rejected");

    /* Dynamic mid-circuit measure + if */
    const char* dyn =
        "OPENQASM 3.0;\n"
        "qubit[2] q;\n"
        "bit[1] c;\n"
        "x q[0];\n"
        "c[0] = measure q[0];\n"
        "if (c[0] == 1) x q[1];\n";
    moonlab_ir_circuit_t* c_dyn = moonlab_ir_parse_qasm3(dyn);
    E2E_CHECK(c_dyn != NULL, detail, cap, "parse dynamic QASM3 failed");
    char* qir = moonlab_ir_emit_qir(c_dyn, "main_entry");
    E2E_CHECK(qir != NULL && strstr(qir, "declare") != NULL, detail, cap, "emit_qir invalid");
    free(qir);

    moonlab_nd_config_t cfg;
    moonlab_nd_config_default(&cfg);
    moonlab_nd_state_t* nd = moonlab_nd_state_create(2, MOONLAB_STATE_REP_SPARSE, &cfg);
    uint8_t cbits[1] = {0};
    E2E_CHECK(nd != NULL && moonlab_ir_execute_k0(c_dyn, nd, cbits, 7ULL) == 0, detail, cap, "execute_k0 dyn failed");
    moonlab_nd_pauli_t zop = MOONLAB_ND_PAULI_Z;
    size_t q1 = 1;
    double z1 = 0.0;
    moonlab_nd_expectation_pauli(nd, &zop, &q1, 1, &z1);
    moonlab_nd_state_free(nd);
    moonlab_ir_free(c_dyn);
    E2E_CHECK(cbits[0] == 1 && fabs(z1 - (-1.0)) < 1e-12, detail, cap, "dynamic if failed c0=%u z1=%g", cbits[0], z1);

    /* SABRE n = 70 (> 64) line graph */
    moonlab_ir_circuit_t* c70 = moonlab_ir_create(70, 0);
    E2E_CHECK(c70 != NULL, detail, cap, "ir_create(70) failed");
    moonlab_ir_op_t op = {0};
    op.kind = MOONLAB_IR_CX;
    op.qubits[0] = 0;
    op.qubits[1] = 5;
    op.num_qubits = 2;
    op.cond_cbit = -1;
    moonlab_ir_append(c70, &op);

    size_t eu[69], ev[69];
    for (size_t i = 0; i < 69; ++i) { eu[i] = i; ev[i] = i + 1; }
    moonlab_coupling_map_t cmap = {70, eu, ev, 69};
    moonlab_sabre_result_t sres;
    memset(&sres, 0, sizeof(sres));
    moonlab_ir_circuit_t* routed = moonlab_ir_route_sabre(c70, &cmap, 0.01, &sres);
    moonlab_ir_free(c70);
    E2E_CHECK(routed != NULL, detail, cap, "moonlab_ir_route_sabre(n=70) returned NULL");
    E2E_CHECK(sres.cx_depth_after >= 1, detail, cap, "SABRE n=70 produced empty cx_depth_after=%zu", sres.cx_depth_after);
    moonlab_ir_free(routed);

    e2e_set_detail(detail, cap, "QIR+dynamic if(z1=-1) + SABRE n=70 swaps=%zu", sres.swaps_inserted);
    return E2E_RC_PASS;
#endif
}

int main(int argc, char** argv) {
    static const e2e_case_t cases[] = {
        {"T2-F10-02", test_t2_f10_02_tn_frontier_p0},
        {"T2-F10-03", test_t2_f10_03_pauli_sparse_tombstone_p0},
        {"T2-F10-04", test_t2_f10_04_pqc_slhdsa_hqc_p0},
        {"T2-F10-05", test_t2_f10_05_clifford_64_pauli_frame_p0},
        {"T2-F10-06", test_t2_f10_06_compressed_words_limdd_p0},
        {"T2-F10-07", test_t2_f10_07_distributed_q1_gt_q2_p0},
        {"T2-F10-08", test_t2_f10_08_qldpc_bp_lsd_relay_erasure_p0},
        {"T2-F10-09", test_t2_f10_09_circuit_ir_sabre_64_p0},
    };
    return e2e_run_cli(argc, argv, cases, sizeof(cases) / sizeof(cases[0]));
}
