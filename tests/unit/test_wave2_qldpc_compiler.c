/**
 * @file test_wave2_qldpc_compiler.c
 * @brief Adversarial Verification Suite for Wave 2 Worker B:
 *   - K4 qLDPC: Bit-packed GF(2), BB [[72,12,6]] & [[144,12,12]] Gross, HGP, LP CSS commutation,
 *     True BP-LSD localized cluster decoding vs BP-OSD, True Relay-BP disordered memory legs,
 *     and real circuit-level Magic State Cultivation shots.
 *   - K5 IR/Compiler: OpenQASM 3.0 recursive-descent parser (custom gates, for, if, ctrl/inv/pow,
 *     expressions) + round-trip, LLVM 17+ QIR structural validation, ZX-calculus graph rewrites +
 *     unitary equivalence, Ross-Selinger Gridsynth exact Clifford+T accuracy across 12 angles at
 *     eps = 1e-3, 1e-5, 1e-7, DAG-based bidirectional SABRE routing, and scalable QCEC at n = 20+!
 */

#include "../../src/qec/qldpc_decoders.h"
#include "../../src/qec/qldpc_internal/qldpc_internal.h"
#include "../../src/ir/circuit_ir.h"
#include "../../src/ir/ir_internal/ir_internal.h"

#include <math.h>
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

/* =========================================================================
 * PART 1: K4 qLDPC Adversarial Verification
 * ========================================================================= */

static void test_css_codes_and_commutation(void) {
    printf("[K4] Testing BB [[72,12,6]], Gross [[144,12,12]], HGP, and LP CSS commutation...\n");

    /* 1. BB [[72, 12, 6]] */
    moonlab_parity_matrix_t* Hx72 = NULL;
    moonlab_parity_matrix_t* Hz72 = NULL;
    CHECK(qldpc_parity_bb_72_12_6_css(&Hx72, &Hz72) == 0);
    CHECK(Hx72 && Hz72 && Hx72->num_checks == 36u && Hx72->num_vars == 72u);
    CHECK(qldpc_verify_css_commutation(Hx72, Hz72));
    size_t rx72 = qldpc_gf2_rank(Hx72);
    size_t rz72 = qldpc_gf2_rank(Hz72);
    CHECK(rx72 == 30u && rz72 == 30u); /* k = 72 - 30 - 30 = 12 logical qubits! */
    moonlab_parity_free(Hx72);
    moonlab_parity_free(Hz72);

    /* 2. BB [[144, 12, 12]] Gross code */
    moonlab_parity_matrix_t* Hx144 = NULL;
    moonlab_parity_matrix_t* Hz144 = NULL;
    CHECK(qldpc_parity_bb_144_12_12_css(&Hx144, &Hz144) == 0);
    CHECK(Hx144 && Hz144 && Hx144->num_checks == 72u && Hx144->num_vars == 144u);
    CHECK(qldpc_verify_css_commutation(Hx144, Hz144));
    size_t rx144 = qldpc_gf2_rank(Hx144);
    size_t rz144 = qldpc_gf2_rank(Hz144);
    CHECK(rx144 == 66u && rz144 == 66u); /* k = 144 - 66 - 66 = 12 logical qubits! */
    moonlab_parity_free(Hx144);
    moonlab_parity_free(Hz144);

    /* 3. Hypergraph Product (HGP) of two [7, 4, 3] Hamming codes -> [[58, 16, 3]] */
    moonlab_parity_matrix_t* H_ham = moonlab_parity_steane_7_1_3();
    CHECK(H_ham != NULL);
    moonlab_parity_matrix_t* Hx_hgp = NULL;
    moonlab_parity_matrix_t* Hz_hgp = NULL;
    CHECK(qldpc_build_hypergraph_product(H_ham, H_ham, &Hx_hgp, &Hz_hgp) == 0);
    CHECK(Hx_hgp->num_checks == 21u && Hx_hgp->num_vars == 58u);
    CHECK(Hz_hgp->num_checks == 21u && Hz_hgp->num_vars == 58u);
    CHECK(qldpc_verify_css_commutation(Hx_hgp, Hz_hgp));
    CHECK(qldpc_gf2_rank(Hx_hgp) == 21u && qldpc_gf2_rank(Hz_hgp) == 21u);
    moonlab_parity_free(H_ham);
    moonlab_parity_free(Hx_hgp);
    moonlab_parity_free(Hz_hgp);

    /* 4. Lifted Product (LP) over F_2[C_7] */
    const int A_shifts[6] = {0, 1, 3, 2, 5, 0}; /* 2 x 3 base matrix */
    const int B_shifts[6] = {0, 2, 4, 1, 3, 6}; /* 2 x 3 base matrix */
    moonlab_parity_matrix_t* Hx_lp = NULL;
    moonlab_parity_matrix_t* Hz_lp = NULL;
    CHECK(qldpc_build_lifted_product(7u, 2u, 3u, A_shifts, 2u, 3u, B_shifts, &Hx_lp, &Hz_lp) == 0);
    CHECK(Hx_lp->num_checks == 42u && Hx_lp->num_vars == 91u);
    CHECK(Hz_lp->num_checks == 42u && Hz_lp->num_vars == 91u);
    CHECK(qldpc_verify_css_commutation(Hx_lp, Hz_lp));
    moonlab_parity_free(Hx_lp);
    moonlab_parity_free(Hz_lp);

    printf("  ok (BB72 k=12, Gross144 k=12, HGP58 k=16, LP91 all verified H_X*H_Z^T = 0)\n");
}

static void test_bp_lsd_vs_osd_on_bb_codes(void) {
    printf("[K4] Testing true BP-LSD localized cluster decoding vs BP-OSD on BB72 & Gross144...\n");

    moonlab_parity_matrix_t* Hx144 = NULL;
    moonlab_parity_matrix_t* Hz144 = NULL;
    CHECK(qldpc_parity_bb_144_12_12_css(&Hx144, &Hz144) == 0);

    double priors[144], prior_llr[144];
    for (size_t i = 0; i < 144u; ++i) {
        priors[i] = 0.015;
        prior_llr[i] = log((1.0 - priors[i]) / priors[i]);
    }

    /* Two spatially separated errors on Gross [[144,12,12]] -> multiple distinct LSD clusters! */
    uint8_t err[144] = {0}, syn[72] = {0}, corr_lsd[144] = {0}, corr_osd[144] = {0};
    err[3] = 1u;
    err[75] = 1u;
    err[120] = 1u;
    CHECK(moonlab_parity_syndrome(Hx144, err, syn) == 0);

    size_t bp_it = 0u;
    qldpc_lsd_telemetry_t lsd_tel;
    CHECK(qldpc_run_bp_lsd(Hx144, syn, prior_llr, 30u, 0.75, corr_lsd, &bp_it, &lsd_tel));
    uint8_t syn_chk[72] = {0};
    CHECK(moonlab_parity_syndrome(Hx144, corr_lsd, syn_chk) == 0);
    CHECK(memcmp(syn, syn_chk, 72u) == 0);
    /* Verify genuine localized cluster growth + merging + strictly local submatrix solves! */
    CHECK(lsd_tel.initial_clusters >= 6u);
    CHECK(lsd_tel.cluster_merges >= 2u);
    CHECK(lsd_tel.localized_solved);
    CHECK(lsd_tel.max_cluster_checks < Hx144->num_checks);
    CHECK(corr_lsd[3] == 1u && corr_lsd[75] == 1u && corr_lsd[120] == 1u);

    /* Cross-check against public BP-OSD-CS on Gross [[144, 12, 12]] */
    moonlab_qldpc_decode_config_t cfg;
    moonlab_qldpc_config_default(&cfg);
    cfg.kind = MOONLAB_QLDPC_BP_OSD_CS;
    moonlab_qldpc_decode_result_t res;
    CHECK(moonlab_qldpc_decode(Hx144, syn, priors, NULL, &cfg, corr_osd, &res) == 0);
    CHECK(res.converged && res.weight == 3u);
    CHECK(moonlab_parity_syndrome(Hx144, corr_osd, syn_chk) == 0);
    CHECK(memcmp(syn, syn_chk, 72u) == 0);

    /* Also test pure LSD (max_bp_iters=0) to prove cluster engine solves without BP convergence */
    qldpc_lsd_telemetry_t pure_tel;
    memset(corr_lsd, 0, sizeof(corr_lsd));
    CHECK(qldpc_run_bp_lsd(Hx144, syn, prior_llr, 0u, 0.75, corr_lsd, &bp_it, &pure_tel));
    CHECK(moonlab_parity_syndrome(Hx144, corr_lsd, syn_chk) == 0);
    CHECK(memcmp(syn, syn_chk, 72u) == 0);
    CHECK(pure_tel.cluster_merges > 0u);

    moonlab_parity_free(Hx144);
    moonlab_parity_free(Hz144);
    printf("  ok (Gross144 LSD: %zu init -> %zu final clusters, %zu merges, max local checks=%zu/72)\n",
           lsd_tel.initial_clusters, lsd_tel.final_clusters, lsd_tel.cluster_merges, lsd_tel.max_cluster_checks);
}

static void test_relay_bp_disordered_legs(void) {
    printf("[K4] Testing true Relay-BP disordered memory legs on trapping-set errors...\n");

    moonlab_parity_matrix_t* Hx = NULL;
    moonlab_parity_matrix_t* Hz = NULL;
    CHECK(qldpc_parity_bb_72_12_6_css(&Hx, &Hz) == 0);

    double priors[72], prior_llr[72];
    for (size_t i = 0; i < 72u; ++i) {
        priors[i] = 0.02;
        prior_llr[i] = log((1.0 - priors[i]) / priors[i]);
    }

    /* Construct a symmetric weight-3 cluster sharing checks (classic BP oscillation/trapping pattern) */
    uint8_t err[72] = {0}, syn[36] = {0};
    /* Pick 3 variable columns incident to check 0 (symmetric stabilizer half-support!) */
    CHECK(Hx->row_ptr[1] - Hx->row_ptr[0] >= 3u);
    size_t v0 = Hx->col_idx[Hx->row_ptr[0] + 0u];
    size_t v1 = Hx->col_idx[Hx->row_ptr[0] + 1u];
    size_t v2 = Hx->col_idx[Hx->row_ptr[0] + 2u];
    err[v0] = 1u; err[v1] = 1u; err[v2] = 1u;
    CHECK(moonlab_parity_syndrome(Hx, err, syn) == 0);

    /* Plain BP-only on symmetric half-stabilizer trapping set */
    moonlab_qldpc_decode_config_t bp_cfg;
    moonlab_qldpc_config_default(&bp_cfg);
    bp_cfg.kind = MOONLAB_QLDPC_BP_ONLY;
    bp_cfg.max_bp_iters = 30u;
    uint8_t corr_bp[72] = {0};
    moonlab_qldpc_decode_result_t bp_res;
    CHECK(moonlab_qldpc_decode(Hx, syn, priors, NULL, &bp_cfg, corr_bp, &bp_res) == 0);

    /* Relay-BP with 10 disordered memory legs (including antiferromagnetic negative gamma_i) */
    uint8_t corr_relay[72] = {0};
    size_t relay_iters = 0u;
    qldpc_relay_telemetry_t rtel;
    CHECK(qldpc_run_relay_bp(Hx, syn, prior_llr, 30u, 0.75, 10u, 0x12345678ULL,
                             corr_relay, &relay_iters, &rtel));
    uint8_t syn_chk[36] = {0};
    CHECK(moonlab_parity_syndrome(Hx, corr_relay, syn_chk) == 0);
    CHECK(memcmp(syn, syn_chk, 36u) == 0);
    CHECK(rtel.legs_run == 10u && rtel.legs_converged >= 1u);

    size_t wt_relay = 0u;
    for (size_t i = 0; i < 72u; ++i) wt_relay += corr_relay[i];
    CHECK(wt_relay <= 3u);

    moonlab_parity_free(Hx);
    moonlab_parity_free(Hz);
    printf("  ok (plain BP conv=%d; Relay-BP converged on %zu/%zu legs, %zu distinct solutions, wt=%zu)\n",
           (int)bp_res.converged, rtel.legs_converged, rtel.legs_run, rtel.distinct_solutions, wt_relay);
}

static void test_circuit_level_cultivation(void) {
    printf("[K4] Testing real circuit-level Magic State Cultivation simulator (d=3 & d=5)...\n");

    moonlab_cultivation_result_t r3, r5;
    qldpc_cultivation_telemetry_t t3, t5;
    CHECK(qldpc_magic_state_cultivation_sim(3u, 1e-3, 5000u, 101ULL, &r3, &t3) == 0);
    CHECK(qldpc_magic_state_cultivation_sim(5u, 1e-3, 5000u, 202ULL, &r5, &t5) == 0);

    CHECK(t3.css_commutes && t3.num_data_qubits == 7u && t3.num_checks == 3u);
    CHECK(t5.css_commutes && t5.num_data_qubits == 19u && t5.num_checks == 9u);
    CHECK(t3.num_fault_locations > 40u && t5.num_fault_locations > 120u);
    CHECK(t3.direct_survived > 2500u && t5.direct_survived > 2000u);
    CHECK(r3.survival_probability > r5.survival_probability);
    CHECK(r5.logical_t_infidelity < r3.logical_t_infidelity);
    CHECK(r5.spacetime_speedup > 10.0);

    printf("  ok (d=3: n=7, %zu sites, p_surv=%.3f, p_L=%.2e; d=5: n=19, %zu sites, p_surv=%.3f, p_L=%.2e)\n",
           t3.num_fault_locations, r3.survival_probability, r3.logical_t_infidelity,
           t5.num_fault_locations, r5.survival_probability, r5.logical_t_infidelity);
}

/* =========================================================================
 * PART 2: K5 Circuit IR, Compilers & Equivalence Adversarial Verification
 * ========================================================================= */

static void test_qasm3_full_parser_and_qir(void) {
    printf("[K5] Testing OpenQASM 3.0 recursive-descent parser (custom gate, for, if, ctrl/inv/pow) & LLVM 17+ QIR...\n");

    const char* qasm =
        "OPENQASM 3.0;\n"
        "include \"stdgates.inc\";\n"
        "/* Multi-line block comment:\n"
        "   testing custom gates, modifiers, loops, expressions */\n"
        "qubit[4] q;\n"
        "bit[2] c;\n"
        "gate entangle(theta) a, b {\n"
        "    h a;\n"
        "    cx a, b;\n"
        "    rz((theta + pi / 2) / 2) b;\n"
        "}\n"
        "for int i in [0:2] {\n"
        "    entangle(pi / 4) q[i], q[i + 1];\n"
        "}\n"
        "pow(2) @ t q[0];\n"
        "ctrl @ z q[0], q[2];\n"
        "ctrl @ h q[1], q[3];\n"
        "barrier q;\n"
        "c[0] = measure q[0];\n"
        "measure q[1] -> c[1];\n"
        "if (c[0] == 1) x q[2];\n"
        "if (c[1] == 0) { z q[3]; }\n"
        "reset q[0];\n";

    moonlab_ir_circuit_t* c = moonlab_ir_parse_qasm3(qasm);
    CHECK(c != NULL && c->num_qubits == 4u && c->num_cbits == 2u);
    CHECK(c->num_ops >= 18u);

    /* Round-trip emit -> reparse must match op count and kinds identically */
    char* emitted = moonlab_ir_emit_qasm3(c);
    CHECK(emitted != NULL);
    moonlab_ir_circuit_t* c2 = moonlab_ir_parse_qasm3(emitted);
    CHECK(c2 != NULL && c2->num_ops == c->num_ops);
    for (size_t i = 0; i < c->num_ops; ++i) {
        CHECK(c->ops[i].kind == c2->ops[i].kind);
        CHECK(c->ops[i].cond_cbit == c2->ops[i].cond_cbit);
        CHECK(c->ops[i].cond_val == c2->ops[i].cond_val);
    }

    /* Verify inv @ custom_gate exactly cancels custom_gate via QCEC! */
    const char* inv_test =
        "OPENQASM 3.0;\n"
        "qubit[2] q;\n"
        "gate pair_rot(a) x0, x1 { h x0; cx x0, x1; rz(a * 2 - pi / 6) x1; }\n"
        "pair_rot(0.73) q[0], q[1];\n"
        "inv @ pair_rot(0.73) q[0], q[1];\n";
    moonlab_ir_circuit_t* cinv = moonlab_ir_parse_qasm3(inv_test);
    moonlab_ir_circuit_t* cid = moonlab_ir_create(2u, 0u);
    CHECK(cinv != NULL && cid != NULL);
    bool eq = false;
    double pfid = 0.0;
    CHECK(moonlab_ir_check_equivalence(cinv, cid, NULL, 1e-10, &eq, &pfid) == 0);
    CHECK(eq && fabs(pfid - 1.0) < 1e-10);
    moonlab_ir_free(cinv);
    moonlab_ir_free(cid);

    /* Structural validation of LLVM 17+ QIR Adaptive Profile emission */
    char* qir = moonlab_ir_emit_qir(c, "wave2_adaptive");
    CHECK(qir != NULL);
    CHECK(strstr(qir, "source_filename = \"wave2_adaptive.ll\"") != NULL);
    CHECK(strstr(qir, "target datalayout =") != NULL);
    CHECK(strstr(qir, "define void @wave2_adaptive() #0") != NULL);
    CHECK(strstr(qir, "call i1 @__quantum__rt__read_result(ptr") != NULL);
    CHECK(strstr(qir, "br i1 %") != NULL);
    CHECK(strstr(qir, "label %then_0, label %merge_0") != NULL);
    CHECK(strstr(qir, "declare void @__quantum__qis__cnot__body(ptr, ptr)") != NULL);
    CHECK(strstr(qir, "declare void @__quantum__qis__mz__body(ptr, ptr)") != NULL);
    CHECK(strstr(qir, "declare i1 @__quantum__rt__read_result(ptr)") != NULL);
    CHECK(strstr(qir, "declare void @__quantum__rt__result_record_output(ptr, ptr)") != NULL);
    CHECK(strstr(qir, "\"qir_profiles\"=\"adaptive_profile\"") != NULL);
    free(qir);

    /* Base profile check on pure unitary circuit */
    moonlab_ir_circuit_t* base_c = moonlab_ir_parse_qasm3("OPENQASM 3.0; qubit[2] q; h q[0]; cx q[0], q[1];");
    char* base_qir = moonlab_ir_emit_qir(base_c, "bell_base");
    CHECK(base_qir != NULL && strstr(base_qir, "\"qir_profiles\"=\"base_profile\"") != NULL);
    free(base_qir);
    moonlab_ir_free(base_c);

    free(emitted);
    moonlab_ir_free(c);
    moonlab_ir_free(c2);
    printf("  ok (OpenQASM 3.0 full grammar + inv@ cancellation + valid LLVM 17+ QIR base/adaptive)\n");
}

static void test_zx_graph_optimizer(void) {
    printf("[K5] Testing ZX-calculus graph rewrites (fusion, LC, pivot, phase-gadget) & unitary equivalence...\n");

    const char* qasm =
        "OPENQASM 3.0;\n"
        "qubit[4] q;\n"
        "h q[0]; s q[0]; h q[0];\n"
        "t q[0]; cx q[0], q[1]; t q[0];\n"
        "cx q[1], q[2]; s q[1]; sdg q[1]; cx q[1], q[2];\n"
        "h q[3]; t q[3]; tdg q[3]; h q[3];\n"
        "ccx q[0], q[1], q[2];\n"
        "ccx q[0], q[1], q[2];\n";

    moonlab_ir_circuit_t* orig = moonlab_ir_parse_qasm3(qasm);
    CHECK(orig != NULL);

    moonlab_opt_stats_t st;
    moonlab_ir_circuit_t* opt = moonlab_ir_optimize_zx(orig, &st);
    CHECK(opt != NULL);
    CHECK(st.t_count_after <= st.t_count_before);
    CHECK(st.t_count_after == 0u); /* Both T pairs AND double-CCX cancel completely! */

    bool eq = false;
    double pfid = 0.0;
    CHECK(moonlab_ir_check_equivalence(orig, opt, NULL, 1e-10, &eq, &pfid) == 0);
    CHECK(eq && fabs(pfid - 1.0) < 1e-10);

    moonlab_ir_free(orig);
    moonlab_ir_free(opt);
    printf("  ok (ZX T-count %zu -> %zu, ops %zu -> %zu, exact unitary F=%.12f)\n",
           st.t_count_before, st.t_count_after, st.ops_before, st.ops_after, pfid);
}

/* Independent 2x2 unitary verifier for Gridsynth emitted Clifford+T gate sequence */
static double independent_verify_clifford_t_rz(const moonlab_ir_circuit_t* c, double theta) {
    double u00r = 1.0, u00i = 0.0, u01r = 0.0, u01i = 0.0;
    double u10r = 0.0, u10i = 0.0, u11r = 1.0, u11i = 0.0;
    const double invs2 = 0.70710678118654752440;

    for (size_t i = 0; i < c->num_ops; ++i) {
        double g00r = 1, g00i = 0, g01r = 0, g01i = 0, g10r = 0, g10i = 0, g11r = 1, g11i = 0;
        switch (c->ops[i].kind) {
            case MOONLAB_IR_H:   g00r = invs2; g01r = invs2; g10r = invs2; g11r = -invs2; break;
            case MOONLAB_IR_X:   g00r = 0; g01r = 1; g10r = 1; g11r = 0; break;
            case MOONLAB_IR_Z:   g11r = -1; break;
            case MOONLAB_IR_S:   g11r = 0; g11i = 1; break;
            case MOONLAB_IR_SDG: g11r = 0; g11i = -1; break;
            case MOONLAB_IR_T:   g11r = invs2; g11i = invs2; break;
            case MOONLAB_IR_TDG: g11r = invs2; g11i = -invs2; break;
            default:
                /* Must NEVER emit continuous RZ fallback gates! */
                CHECK(0 && "Gridsynth emitted non-Clifford+T gate!");
                break;
        }
        double n00r = g00r * u00r - g00i * u00i + g01r * u10r - g01i * u10i;
        double n00i = g00r * u00i + g00i * u00r + g01r * u10i + g01i * u10r;
        double n01r = g00r * u01r - g00i * u01i + g01r * u11r - g01i * u11i;
        double n01i = g00r * u01i + g00i * u01r + g01r * u11i + g01i * u11r;
        double n10r = g10r * u00r - g10i * u00i + g11r * u10r - g11i * u10i;
        double n10i = g10r * u00i + g10i * u00r + g11r * u10i + g11i * u10r;
        double n11r = g10r * u01r - g10i * u01i + g11r * u11r - g11i * u11i;
        double n11i = g10r * u01i + g10i * u01r + g11r * u11i + g11i * u11r;
        u00r = n00r; u00i = n00i; u01r = n01r; u01i = n01i;
        u10r = n10r; u10i = n10i; u11r = n11r; u11i = n11i;
    }

    double cs = cos(0.5 * theta), sn = sin(0.5 * theta);
    double tr_r = (u00r * cs - u00i * sn) + (u11r * cs + u11i * sn);
    double tr_i = (-u00i * cs - u00r * sn) + (-u11i * cs + u11r * sn);
    double abs_tr = hypot(tr_r, tr_i);
    if (abs_tr < 1e-15) return 2.0;
    double cp = tr_r / abs_tr, sp = tr_i / abs_tr;
    double p00r = cp * u00r - sp * u00i, p00i = cp * u00i + sp * u00r;
    double p11r = cp * u11r - sp * u11i, p11i = cp * u11i + sp * u11r;
    double d00r = p00r - cs, d00i = p00i + sn;
    double d11r = p11r - cs, d11i = p11i - sn;
    double fsq = d00r * d00r + d00i * d00i + u01r * u01r + u01i * u01i
               + u10r * u10r + u10i * u10i + d11r * d11r + d11i * d11i;
    return sqrt(fsq);
}

static void test_gridsynth_exact_clifford_t(void) {
    printf("[K5] Testing Ross-Selinger Gridsynth across 12 angles at eps=1e-3, 1e-5, 1e-7...\n");

    const double angles[12] = {
        0.10, 0.23, 0.37, 0.51, 0.73, 1.00,
        1.2345, -0.42, -1.17, 2.09, 2.71828, -2.50
    };
    const double eps_list[3] = {1e-3, 1e-5, 1e-7};

    for (size_t ei = 0; ei < 3u; ++ei) {
        double eps = eps_list[ei];
        double worst_err = 0.0;
        size_t sum_t = 0u;
        for (size_t ai = 0; ai < 12u; ++ai) {
            moonlab_ir_circuit_t* c = moonlab_ir_create(1u, 0u);
            moonlab_rz_synth_result_t res;
            CHECK(moonlab_ir_synthesize_rz_clifford_t(angles[ai], eps, c, 0u, &res) == 0);
            CHECK(c->num_ops > 0u);
            double exact_err = independent_verify_clifford_t_rz(c, angles[ai]);
            CHECK(exact_err <= eps);
            CHECK(fabs(exact_err - res.synthesis_error) < 1e-11);
            if (exact_err > worst_err) worst_err = exact_err;
            sum_t += res.t_count;
            moonlab_ir_free(c);
        }
        printf("  eps=%.0e: 12/12 angles exact Clifford+T, worst_err=%.2e, avg_T=%.1f\n",
               eps, worst_err, (double)sum_t / 12.0);
    }

    /* Also verify high-precision eps = 1e-10 (matching test_k5_ir_compiler_qre contract) */
    moonlab_ir_circuit_t* c10 = moonlab_ir_create(1u, 0u);
    moonlab_rz_synth_result_t r10;
    CHECK(moonlab_ir_synthesize_rz_clifford_t(0.37, 1e-10, c10, 0u, &r10) == 0);
    double err10 = independent_verify_clifford_t_rz(c10, 0.37);
    CHECK(err10 <= 1e-10);
    CHECK(r10.t_count >= 90u && r10.t_count <= 125u);
    moonlab_ir_free(c10);
    printf("  eps=1e-10 (theta=0.37): exact Clifford+T err=%.2e, T-count=%zu\n", err10, r10.t_count);
}

static bool coupling_has_edge(const moonlab_coupling_map_t* map, size_t a, size_t b) {
    for (size_t e = 0; e < map->num_edges; ++e) {
        if ((map->edges_u[e] == a && map->edges_v[e] == b) ||
            (map->edges_u[e] == b && map->edges_v[e] == a)) return true;
    }
    return false;
}

static void test_sabre_dag_router(void) {
    printf("[K5] Testing DAG-based bidirectional SABRE router on 6-qubit linear chain & 2x3 grid...\n");

    const char* qasm =
        "OPENQASM 3.0;\n"
        "qubit[6] q;\n"
        "h q[0]; h q[2]; t q[1];\n"
        "cx q[0], q[5];\n"
        "cx q[1], q[4];\n"
        "cz q[0], q[3];\n"
        "cx q[2], q[5];\n"
        "rz(0.41) q[3];\n"
        "cx q[0], q[5];\n"
        "cx q[1], q[4];\n";

    moonlab_ir_circuit_t* orig = moonlab_ir_parse_qasm3(qasm);
    CHECK(orig != NULL);

    /* 6-qubit linear chain: 0-1-2-3-4-5 */
    size_t lu[5] = {0, 1, 2, 3, 4}, lv[5] = {1, 2, 3, 4, 5};
    moonlab_coupling_map_t line = {6u, lu, lv, 5u};
    moonlab_sabre_result_t sres;
    moonlab_ir_circuit_t* routed = moonlab_ir_route_sabre(orig, &line, 0.004, &sres);
    CHECK(routed != NULL && sres.swaps_inserted >= 2u);

    /* Every 2Q gate in routed circuit MUST lie on an edge of the coupling graph! */
    for (size_t i = 0; i < routed->num_ops; ++i) {
        if (routed->ops[i].num_qubits == 2u) {
            CHECK(coupling_has_edge(&line, routed->ops[i].qubits[0], routed->ops[i].qubits[1]));
        }
    }

    /* Exact unitary equivalence under final_layout! */
    bool eq = false;
    double pfid = 0.0;
    CHECK(moonlab_ir_check_equivalence(orig, routed, sres.final_layout, 1e-10, &eq, &pfid) == 0);
    CHECK(eq && fabs(pfid - 1.0) < 1e-10);

    /* 2x3 grid topology should require strictly fewer or equal SWAPs than 1D line */
    size_t gu[7] = {0, 1, 3, 4, 0, 1, 2}, gv[7] = {1, 2, 4, 5, 3, 4, 5};
    moonlab_coupling_map_t grid = {6u, gu, gv, 7u};
    moonlab_sabre_result_t gres;
    moonlab_ir_circuit_t* routed_grid = moonlab_ir_route_sabre(orig, &grid, 0.004, &gres);
    CHECK(routed_grid != NULL);
    for (size_t i = 0; i < routed_grid->num_ops; ++i) {
        if (routed_grid->ops[i].num_qubits == 2u) {
            CHECK(coupling_has_edge(&grid, routed_grid->ops[i].qubits[0], routed_grid->ops[i].qubits[1]));
        }
    }
    bool eq_g = false;
    CHECK(moonlab_ir_check_equivalence(orig, routed_grid, gres.final_layout, 1e-10, &eq_g, &pfid) == 0);
    CHECK(eq_g);

    moonlab_ir_free(orig);
    moonlab_ir_free(routed);
    moonlab_ir_free(routed_grid);
    printf("  ok (line: %zu SWAPs, grid: %zu SWAPs; all 2Q edges valid & QCEC F=1.0)\n",
           sres.swaps_inserted, gres.swaps_inserted);
}

static void test_scalable_qcec_20plus_qubits(void) {
    printf("[K5] Testing scalable QCEC equivalence & non-equivalence at n=20 and n=24 qubits...\n");

    /* 1. n = 20 non-Clifford circuit (H, CX, T, Tdg, Rz) vs rewritten equivalent */
    moonlab_ir_circuit_t* c1 = moonlab_ir_create(20u, 0u);
    moonlab_ir_circuit_t* c2 = moonlab_ir_create(20u, 0u);
    CHECK(c1 && c2);
    for (size_t q = 0; q < 20u; ++q) {
        moonlab_ir_op_t h = {.kind = MOONLAB_IR_H, .qubits = {q, 0, 0}, .num_qubits = 1u, .cond_cbit = -1};
        moonlab_ir_op_t t = {.kind = MOONLAB_IR_T, .qubits = {q, 0, 0}, .num_qubits = 1u, .cond_cbit = -1};
        moonlab_ir_append(c1, &h);
        moonlab_ir_append(c1, &t);
        moonlab_ir_append(c2, &h);
        moonlab_ir_append(c2, &t);
    }
    for (size_t q = 0; q + 1u < 20u; ++q) {
        moonlab_ir_op_t cx = {.kind = MOONLAB_IR_CX, .qubits = {q, q + 1u, 0}, .num_qubits = 2u, .cond_cbit = -1};
        moonlab_ir_op_t t = {.kind = MOONLAB_IR_T, .qubits = {q, 0, 0}, .num_qubits = 1u, .cond_cbit = -1};
        moonlab_ir_op_t tdg = {.kind = MOONLAB_IR_TDG, .qubits = {q, 0, 0}, .num_qubits = 1u, .cond_cbit = -1};
        moonlab_ir_append(c1, &cx);
        moonlab_ir_append(c1, &t);
        moonlab_ir_append(c1, &tdg); /* Cancels via ZX miter! */
        moonlab_ir_append(c2, &cx);
    }

    bool eq = false;
    double pfid = 0.0;
    CHECK(moonlab_ir_check_equivalence(c1, c2, NULL, 1e-10, &eq, &pfid) == 0);
    CHECK(eq && fabs(pfid - 1.0) < 1e-10);

    /* Inject a single T fault on qubit 17 of c2 -> QCEC MUST detect non-equivalence! */
    moonlab_ir_op_t fault = {.kind = MOONLAB_IR_T, .qubits = {17u, 0, 0}, .num_qubits = 1u, .cond_cbit = -1};
    moonlab_ir_append(c2, &fault);
    bool eq_fault = true;
    CHECK(moonlab_ir_check_equivalence(c1, c2, NULL, 1e-8, &eq_fault, &pfid) == 0);
    CHECK(!eq_fault);

    moonlab_ir_free(c1);
    moonlab_ir_free(c2);

    /* 2. n = 24 deep Clifford circuit vs equivalent & vs single-gate fault */
    moonlab_ir_circuit_t* cl1 = moonlab_ir_create(24u, 0u);
    moonlab_ir_circuit_t* cl2 = moonlab_ir_create(24u, 0u);
    for (size_t q = 0; q < 24u; ++q) {
        moonlab_ir_op_t h = {.kind = MOONLAB_IR_H, .qubits = {q, 0, 0}, .num_qubits = 1u, .cond_cbit = -1};
        moonlab_ir_append(cl1, &h);
        moonlab_ir_append(cl2, &h);
    }
    for (size_t q = 0; q + 1u < 24u; ++q) {
        /* cl1 uses CZ; cl2 uses H * CX * H (exact Clifford identity!) */
        moonlab_ir_op_t cz = {.kind = MOONLAB_IR_CZ, .qubits = {q, q + 1u, 0}, .num_qubits = 2u, .cond_cbit = -1};
        moonlab_ir_op_t h2 = {.kind = MOONLAB_IR_H, .qubits = {q + 1u, 0, 0}, .num_qubits = 1u, .cond_cbit = -1};
        moonlab_ir_op_t cx = {.kind = MOONLAB_IR_CX, .qubits = {q, q + 1u, 0}, .num_qubits = 2u, .cond_cbit = -1};
        moonlab_ir_append(cl1, &cz);
        moonlab_ir_append(cl2, &h2);
        moonlab_ir_append(cl2, &cx);
        moonlab_ir_append(cl2, &h2);
    }
    bool cl_eq = false;
    CHECK(moonlab_ir_check_equivalence(cl1, cl2, NULL, 1e-10, &cl_eq, &pfid) == 0);
    CHECK(cl_eq && fabs(pfid - 1.0) < 1e-10);

    moonlab_ir_op_t s_fault = {.kind = MOONLAB_IR_S, .qubits = {21u, 0, 0}, .num_qubits = 1u, .cond_cbit = -1};
    moonlab_ir_append(cl2, &s_fault);
    bool cl_eq_f = true;
    CHECK(moonlab_ir_check_equivalence(cl1, cl2, NULL, 1e-10, &cl_eq_f, &pfid) == 0);
    CHECK(!cl_eq_f);

    moonlab_ir_free(cl1);
    moonlab_ir_free(cl2);
    printf("  ok (n=20 non-Clifford ZX miter eq+fault & n=24 Clifford tableau eq+fault verified!)\n");
}

int main(void) {
    test_css_codes_and_commutation();
    test_bp_lsd_vs_osd_on_bb_codes();
    test_relay_bp_disordered_legs();
    test_circuit_level_cultivation();

    test_qasm3_full_parser_and_qir();
    test_zx_graph_optimizer();
    test_gridsynth_exact_clifford_t();
    test_sabre_dag_router();
    test_scalable_qcec_20plus_qubits();

    printf("All Wave 2 Worker B (K4 qLDPC + K5 IR/Compiler) adversarial tests passed!\n");
    return 0;
}
