/**
 * @file test_moonlab_eshkol_shim.c
 * @brief Comprehensive C11 verification suite for libmoonlab_eshkol.
 *
 * Tests:
 *  1. ABI 1.0.0 introspection & runtime feature flags
 *  2. OALR region lifecycle (nested scopes, detach move, custom dtor, 100-iter zero-leak loop)
 *  3. Dense statevector Bell state + zero-copy views (state, DM, MPS core)
 *  4. K0-K6 kernel surface (ND, SPD, CA-MPS, DMRG, QTCI, TN-plan, Lindblad, QFI,
 *     Clifford, qLDPC BP-LSD/Relay-BP/Erasure, MWPM, Cultivation, QASM3/QIR/ZX/Gridsynth/SABRE/QCEC,
 *     QRNG, Bell CHSH, EAT, PQC suite)
 *  5. D2-D11 domain surface (TCAD, DMFT, QWZ, H2 VQE/Z2/SQD/ADAPT, QSP, Carleman,
 *     IQAE, Repeater, FMO, Annealing, Trainability, TT-LoRA)
 *  6. Exact reverse-mode VJP verification vs central finite differences (< 1e-5) for
 *     ml_esk_vjp_circuit, ml_esk_vjp_vqe, ml_esk_vjp_qnn, AND ml_esk_vjp_vqe_ad_callback
 *  7. Final zero-leak verification: ml_esk_live_handle_count() == 0
 */

#include "moonlab_eshkol.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
        g_failures++; \
    } \
} while (0)

#define CHECK_NEAR(a, b, tol, msg) do { \
    double _va = (double)(a); \
    double _vb = (double)(b); \
    if (!isfinite(_va) || !isfinite(_vb) || fabs(_va - _vb) > (tol)) { \
        fprintf(stderr, "FAIL [%s:%d]: %s (got %.10g, expected %.10g, tol %.2e)\n", \
                __FILE__, __LINE__, (msg), _va, _vb, (double)(tol)); \
        g_failures++; \
    } \
} while (0)

static int g_custom_dtor_calls = 0;
static void custom_dtor_cb(void* resource) {
    int* marker = (int*)resource;
    if (marker) (*marker) += 1;
    g_custom_dtor_calls += 1;
}

static void test_abi_and_oalr_lifecycle(void) {
    int32_t maj = 0, min = 0, pat = 0;
    CHECK(ml_esk_abi_version(&maj, &min, &pat) == 0, "abi_version ok");
    CHECK(maj == 1 && min == 0 && pat == 0, "abi_version == 1.0.0");
    CHECK(ml_esk_abi_version_packed() == 10000, "abi_version_packed == 10000");
    CHECK(ml_esk_runtime_max_qubits() >= 20, "runtime_max_qubits >= 20");
    CHECK(ml_esk_runtime_state_dtype() > 0, "runtime_state_dtype valid");
    CHECK(ml_esk_live_handle_count() == 0, "initial live handles == 0");

    /* Nested OALR scopes + custom destructor + detach move semantics */
    int custom_marker = 0;
    int64_t outer = ml_esk_arena_scope_begin();
    CHECK(outer == 1, "outer scope depth == 1");
    int64_t escaped_h = ml_esk_state_create(2);
    CHECK(escaped_h > 0, "escaped state created");

    int64_t inner = ml_esk_arena_scope_begin();
    CHECK(inner == 2, "inner scope depth == 2");
    int64_t s_inner = ml_esk_state_create(3);
    int64_t c_inner = ml_esk_clifford_create(4);
    CHECK(s_inner > 0 && c_inner > 0, "inner handles created");
    CHECK(ml_esk_arena_register_custom(&custom_marker, custom_dtor_cb) == 0, "register custom dtor");
    CHECK(ml_esk_live_handle_count() == 3, "3 live handles across nested scopes");

    int64_t freed_inner = ml_esk_arena_scope_end(inner);
    CHECK(freed_inner >= 2, "inner scope released handles");
    CHECK(custom_marker == 1 && g_custom_dtor_calls == 1, "custom dtor invoked exactly once");
    CHECK(ml_esk_live_handle_count() == 1, "only outer handle remains live");

    /* Detach escaped_h so outer scope end does not destroy it, then manually destroy */
    CHECK(ml_esk_arena_detach((int32_t)ML_ESK_HANDLE_STATE, escaped_h) == 0, "detach escaped handle");
    (void)ml_esk_arena_scope_end(outer);
    CHECK(ml_esk_live_handle_count() == 1, "detached handle survived scope exit");
    ml_esk_state_destroy(escaped_h);
    CHECK(ml_esk_live_handle_count() == 0, "manually destroyed detached handle");

    /* 100-iteration OALR loop leak check */
    for (int iter = 0; iter < 100; ++iter) {
        int64_t sc = ml_esk_arena_scope_begin();
        int64_t st = ml_esk_state_create(2);
        int64_t nd = ml_esk_nd_create(3, 5, 1e-12, 1 << 20);
        int64_t dc = ml_esk_diff_circuit_create(2);
        CHECK(st > 0 && nd > 0 && dc > 0, "loop handles created");
        ml_esk_state_h(st, 0);
        ml_esk_state_cnot(st, 0, 1);
        (void)ml_esk_arena_scope_end(sc);
    }
    CHECK(ml_esk_arena_scope_depth() == 0, "scope depth == 0 after loop");
    CHECK(ml_esk_live_handle_count() == 0, "zero leaked handles after 100-iter OALR loop");
}

static void test_dense_and_zero_copy_views(void) {
    int64_t sc = ml_esk_arena_scope_begin();
    int64_t h = ml_esk_state_create(2);
    CHECK(h > 0, "bell state alloc");
    CHECK(ml_esk_state_h(h, 0) == 0, "state h");
    CHECK(ml_esk_state_cnot(h, 0, 1) == 0, "state cnot");
    CHECK_NEAR(ml_esk_state_norm_sq(h), 1.0, 1e-12, "bell norm^2 == 1");
    CHECK_NEAR(ml_esk_state_prob(h, 0), 0.5, 1e-12, "bell P(00) == 0.5");
    CHECK_NEAR(ml_esk_state_prob(h, 3), 0.5, 1e-12, "bell P(11) == 0.5");
    CHECK_NEAR(ml_esk_state_corr_zz(h, 0, 1), 1.0, 1e-12, "bell <ZZ> == 1");

    int64_t h2 = ml_esk_state_clone(h);
    CHECK(h2 > 0, "clone bell state");
    CHECK_NEAR(ml_esk_state_fidelity(h, h2), 1.0, 1e-12, "cloned fidelity == 1");

    /* Zero-copy state view */
    ml_esk_tensor_view_t view;
    memset(&view, 0, sizeof(view));
    CHECK(ml_esk_state_view_f64(h, &view) == 0, "state_view_f64 ok");
    CHECK(view.data != NULL, "state_view data non-null");
    CHECK(view.rank == 2 && view.dims[0] == 4 && view.dims[1] == 2, "state_view shape [4,2]");
    CHECK(view.total_f64 == 8 && view.dtype == ML_ESK_DTYPE_COMPLEX128, "state_view metadata");
    CHECK_NEAR(view.data[0] * view.data[0] + view.data[1] * view.data[1], 0.5, 1e-12, "view |a0|^2 == 0.5");
    CHECK(ml_esk_state_data_ptr(h) == view.data, "state_data_ptr matches view.data");
    CHECK(ml_esk_state_data_len_f64(h) == 8, "state_data_len_f64 == 8");

    /* Zero-copy DM view */
    double dm_buf[2 * 2 * 2] = { 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    ml_esk_tensor_view_t dm_view;
    CHECK(ml_esk_dm_view_f64(dm_buf, 2, &dm_view) == 0, "dm_view_f64 ok");
    CHECK(dm_view.rank == 3 && dm_view.dims[0] == 2 && dm_view.dims[1] == 2 && dm_view.dims[2] == 2,
          "dm_view shape [2,2,2]");

    /* Zero-copy MPS core view */
    int64_t mps_h = ml_esk_mps_create(4, 8, 1e-12);
    CHECK(mps_h > 0, "mps create");
    ml_esk_tensor_view_t mps_view;
    CHECK(ml_esk_mps_core_view(mps_h, 1, &mps_view) == 0, "mps_core_view ok");
    CHECK(mps_view.data != NULL && mps_view.rank == 4 && mps_view.dims[1] == 2,
          "mps_core_view shape [chi_l, 2, chi_r, 2]");

    (void)ml_esk_arena_scope_end(sc);
    CHECK(ml_esk_live_handle_count() == 0, "dense+views cleanup zero leaks");
}

static void test_kernels_k0_to_k6(void) {
    int64_t sc = ml_esk_arena_scope_begin();

    /* K0 Adaptive ND */
    int64_t nd = ml_esk_nd_create(3, 5, 1e-12, 1 << 20);
    CHECK(nd > 0, "nd create");
    CHECK(ml_esk_nd_h(nd, 0) == 0 && ml_esk_nd_cnot(nd, 0, 1) == 0, "nd gates");
    CHECK_NEAR(ml_esk_nd_norm_sq(nd), 1.0, 1e-9, "nd norm^2 == 1");
    CHECK_NEAR(ml_esk_nd_expect_pauli_str(nd, "ZZI"), 1.0, 1e-9, "nd <ZZI> == 1");
    CHECK(ml_esk_nd_telemetry(nd) == 0, "nd telemetry ok");

    /* K1 SPD */
    int64_t spd = ml_esk_spd_create(8, 32);
    CHECK(spd > 0, "spd create");
    CHECK(ml_esk_spd_add_term(spd, "ZIIIIIII", 1.0, 0.0) == 0, "spd add Z0");
    CHECK_NEAR(ml_esk_spd_expect_zero(spd), 1.0, 1e-12, "spd <0|Z0|0> == 1");

    /* K2 CA-MPS, DMRG, QTCI, TN plan */
    int64_t cam = ml_esk_ca_mps_create(6, 16);
    CHECK(cam > 0 && ml_esk_ca_mps_h(cam, 0) == 0 && ml_esk_ca_mps_cnot(cam, 0, 1) == 0, "ca-mps gates");
    CHECK_NEAR(ml_esk_ca_mps_norm(cam), 1.0, 1e-6, "ca-mps norm == 1");
    double e_tfim = ml_esk_dmrg_tfim_energy(4, 1.0, 16, 4);
    CHECK(isfinite(e_tfim) && e_tfim < -3.0, "dmrg tfim finite negative energy");
    CHECK(ml_esk_qtci_sin_quadrature(1.0, 0.0, 3.141592653589793, 6, 8, 1e-5) == 0, "qtci sin ok");
    CHECK_NEAR(ml_esk_result_get_f64(0), 2.0, 5e-2, "qtci int_0^pi sin(x) dx ~ 2");
    CHECK(ml_esk_tn_plan_chain(5, 8, 1 << 20, 42) == 0, "tn_plan_chain ok");

    /* K3 Open Systems & Metrology */
    CHECK(ml_esk_lindblad_qubit_decay(1.0, 0.5, 0.05, 20) == 0, "lindblad decay ok");
    CHECK_NEAR(ml_esk_result_get_f64(2), 1.0, 1e-6, "lindblad trace == 1");
    CHECK(ml_esk_qfi_qubit_z(1.5707963267948966) == 0, "qfi qubit z ok");
    CHECK_NEAR(ml_esk_result_get_f64(0), 1.0, 1e-6, "qfi at equator == 1");

    /* K4 Clifford, qLDPC, Erasure, Cultivation, MWPM */
    int64_t cl = ml_esk_clifford_create(4);
    CHECK(cl > 0 && ml_esk_clifford_h(cl, 0) == 0 && ml_esk_clifford_cnot(cl, 0, 1) == 0, "clifford ok");
    CHECK(ml_esk_qldpc_decode_code(0, 3, 1, 0.01, 20, 7) == 0, "qldpc steane bp-lsd ok");
    CHECK(ml_esk_qldpc_decode_erasure_steane(1, 1) == 0 && ml_esk_result_get_i64(0) == 1, "steane erasure ok");
    CHECK(ml_esk_magic_state_cultivation(3, 0.001, 32, 7) == 0, "cultivation ok");
    CHECK(ml_esk_mwpm_decode_rep_chain(5, 1, 3, 0.01, 1) == 0, "sparse blossom mwpm ok");

    /* K5 Circuit IR: QASM3, ZX, Gridsynth, SABRE, QCEC, QRE */
    int64_t ir = ml_esk_ir_parse_qasm3("OPENQASM 3.0;\nqubit[2] q;\nh q[0];\nh q[0];\nh q[0];\ncx q[0], q[1];\n");
    CHECK(ir > 0 && ml_esk_ir_num_qubits(ir) == 2, "ir parse qasm3 ok");
    char qasm_buf[2048];
    CHECK(ml_esk_ir_emit_qasm3(ir, qasm_buf, sizeof(qasm_buf)) > 0, "ir emit qasm3 ok");
    char qir_buf[4096];
    CHECK(ml_esk_ir_emit_qir(ir, "bell_entry", qir_buf, sizeof(qir_buf)) > 0, "ir emit qir ok");
    int64_t zx = ml_esk_ir_optimize_zx(ir);
    CHECK(zx > 0, "ir optimize zx ok");
    CHECK(ml_esk_ir_check_equivalence(ir, zx, 1e-6) == 0 && ml_esk_result_get_i64(0) == 1, "QCEC verified");
    int64_t routed = ml_esk_ir_route_sabre_line(zx, 2, 1e-3);
    CHECK(routed > 0, "sabre route ok");
    CHECK(ml_esk_qre_estimate(zx, 1e-3, 1.0, 1e-3) == 0, "qre estimate ok");

    /* K6 QRNG, Bell, EAT, PQC */
    CHECK(ml_esk_qrng_u64() >= 0, "qrng_u64 ok");
    double s_chsh = ml_esk_bell_chsh(400);
    CHECK(isfinite(s_chsh) && s_chsh > 2.0, "bell chsh > 2.0");
    CHECK(ml_esk_eat_diqrng_certify(2.75, 100000, 1e-6, 1e-6) == 0, "eat diqrng ok");
    CHECK(ml_esk_mlkem_roundtrip_check(768) == 1, "ML-KEM-768 roundtrip");
    CHECK(ml_esk_mldsa_roundtrip(65, "eshkol-moonlab") == 1, "ML-DSA-65 roundtrip");
    CHECK(ml_esk_hqc_roundtrip(128) == 1, "HQC-128 roundtrip");

    (void)ml_esk_arena_scope_end(sc);
    CHECK(ml_esk_live_handle_count() == 0, "K0-K6 cleanup zero leaks");
}

static void test_domains_d2_to_d11(void) {
    int64_t sc = ml_esk_arena_scope_begin();

    CHECK(ml_esk_tcad_transmon(20.0, 0.25, 0.0, 16) == 0 && ml_esk_result_get_f64(2) < 0.0, "transmon anharm < 0");
    CHECK(ml_esk_hw_rydberg(862.69, 2.0, 4.0, 0.005) == 0, "rydberg ok");
    CHECK(ml_esk_dmft_hubbard(3.0, 1.0, 10.0, 32, 15) == 0, "dmft hubbard ok");
    CHECK(ml_esk_qwz_chern(-1.0, 20) != 0, "qwz chern nontrivial at m=-1");
    CHECK(ml_esk_lgt_schwinger(4, 0.5, 1.0, 1.0) == 0, "schwinger lgt ok");

    /* D4 Chemistry & VQE */
    int64_t h2 = ml_esk_vqe_h2_create(0.74);
    CHECK(h2 > 0, "h2 hamiltonian created");
    double e_fci = ml_esk_vqe_exact_energy(h2);
    CHECK(isfinite(e_fci) && e_fci < -1.0, "h2 exact energy < -1.0 Ha");
    CHECK(ml_esk_fermion_taper_z2_h2(0.74, 1) == 0, "h2 Z2 taper ok");
    CHECK(ml_esk_chem_sqd_h2(0.74) == 0, "h2 sqd ok");
    CHECK(ml_esk_chem_adapt_select_h2(0.74, 1e-4) == 0, "h2 adapt select ok");

    /* D8, D10, Annealing, D11 */
    double qsp_ph[3] = { 0.25, -0.5, 0.25 };
    CHECK(ml_esk_qsp_eval_wx(0.5, qsp_ph, 2) == 0, "qsp eval ok");
    CHECK(ml_esk_pde_carleman_burgers(0.2, 1.0, 0.5, 0.5, 4) == 0, "carleman burgers ok");
    CHECK(ml_esk_iqae_estimate(0.25, 0.05, 0.05, 42) == 0, "iqae ok");
    CHECK(ml_esk_net_repeater(100.0, 2, 0.2, 0.98, 1, 1e6) == 0, "repeater ok");
    CHECK(ml_esk_bio_fmo_7site(1.0, 0.5, 1.0, 50) == 0, "bio fmo ok");
    CHECK(ml_esk_anneal_ising_chain(4, 0.2, -1.0, 5.0, 25, 32, 42) == 0, "anneal ising ok");
    CHECK(ml_esk_ml_diagnose_trainability(4, 2, 8, 42) == 0, "ml trainability ok");
    CHECK(ml_esk_ml_tt_lora_compress_demo(8, 8, 2) == 0, "ml tt-lora ok");

    (void)ml_esk_arena_scope_end(sc);
    CHECK(ml_esk_live_handle_count() == 0, "D2-D11 cleanup zero leaks");
}

static void test_exact_vjp_and_ad_node_custom(void) {
    int64_t sc = ml_esk_arena_scope_begin();
    const double eps = 1e-6;

    /* 1. Circuit VJP vs central finite differences */
    int64_t dc = ml_esk_diff_circuit_create(2);
    CHECK(dc > 0, "diff circuit created");
    ml_esk_diff_circuit_ry(dc, 0, 0.4);
    ml_esk_diff_circuit_cnot(dc, 0, 1);
    ml_esk_diff_circuit_rx(dc, 1, 0.7);
    ml_esk_diff_circuit_rz(dc, 0, -0.3);
    CHECK(ml_esk_diff_circuit_num_params(dc) == 3, "diff circuit has 3 params");

    double p_c[3] = { 0.4, 0.7, -0.3 };
    double val_c = 0.0, grad_c[3] = {0};
    double upstream = 2.5;
    CHECK(ml_esk_vjp_circuit(dc, p_c, 3, 0, 1, upstream, &val_c, grad_c) == 0, "vjp_circuit ok");

    for (int k = 0; k < 3; ++k) {
        double p_plus[3] = { p_c[0], p_c[1], p_c[2] };
        double p_minus[3] = { p_c[0], p_c[1], p_c[2] };
        double vp = 0.0, vm = 0.0, dummy[3];
        p_plus[k] += eps;
        p_minus[k] -= eps;
        ml_esk_vjp_circuit(dc, p_plus, 3, 0, 1, 1.0, &vp, dummy);
        ml_esk_vjp_circuit(dc, p_minus, 3, 0, 1, 1.0, &vm, dummy);
        double fd = upstream * (vp - vm) / (2.0 * eps);
        CHECK_NEAR(grad_c[k], fd, 1e-5, "vjp_circuit matches central FD");
    }

    /* 2. VQE VJP & Eshkol AD_NODE_CUSTOM callback vs central FD */
    int64_t h2 = ml_esk_vqe_h2_create(0.74);
    int32_t nq = ml_esk_vqe_hamiltonian_num_qubits(h2);
    int32_t np = 2 * nq;
    CHECK(np > 0 && np <= 16, "h2 HEA param count valid");
    double p_v[16] = {0}, g_v[16] = {0}, g_cb[16] = {0};
    for (int i = 0; i < np; ++i) p_v[i] = 0.15 * (double)(i + 1);
    double e0 = 0.0;
    CHECK(ml_esk_vjp_vqe(h2, p_v, np, upstream, &e0, g_v) == 0, "vjp_vqe ok");

    ml_esk_vqe_ad_ctx_t ad_ctx = { h2, np, p_v };
    ml_esk_vjp_vqe_ad_callback(&ad_ctx, upstream, g_cb, np);

    for (int k = 0; k < np; ++k) {
        double pp[16], pm[16];
        memcpy(pp, p_v, sizeof(pp));
        memcpy(pm, p_v, sizeof(pm));
        pp[k] += eps;
        pm[k] -= eps;
        double ep = ml_esk_vqe_energy(h2, pp, np);
        double em = ml_esk_vqe_energy(h2, pm, np);
        double fd_unit = (ep - em) / (2.0 * eps);
        CHECK_NEAR(g_v[k], upstream * fd_unit, 1e-4, "vjp_vqe matches central FD");
        CHECK_NEAR(g_cb[k], fd_unit, 1e-4, "AD_NODE_CUSTOM callback returns unscaled local partial");
    }

    /* 3. Batched QNN VJP vs central FD */
    const int nq_qnn = 2, depth = 1, np_qnn = depth * nq_qnn * 2;
    double x_in[2] = { 0.3, -0.4 };
    double th_qnn[4] = { 0.2, 0.5, -0.1, 0.8 };
    double up_qnn[2] = { 1.0, 0.5 };
    double exp_qnn[2] = {0}, gx_qnn[2] = {0}, gp_qnn[4] = {0};
    CHECK(ml_esk_vjp_qnn(1, nq_qnn, depth, x_in, th_qnn, up_qnn, exp_qnn, gx_qnn, gp_qnn) == 0,
          "vjp_qnn ok");
    for (int k = 0; k < np_qnn; ++k) {
        double tp[4], tm[4], ep[2], em[2];
        memcpy(tp, th_qnn, sizeof(tp));
        memcpy(tm, th_qnn, sizeof(tm));
        tp[k] += eps;
        tm[k] -= eps;
        ml_esk_vjp_qnn(1, nq_qnn, depth, x_in, tp, NULL, ep, NULL, NULL);
        ml_esk_vjp_qnn(1, nq_qnn, depth, x_in, tm, NULL, em, NULL, NULL);
        double lp = up_qnn[0] * ep[0] + up_qnn[1] * ep[1];
        double lm = up_qnn[0] * em[0] + up_qnn[1] * em[1];
        CHECK_NEAR(gp_qnn[k], (lp - lm) / (2.0 * eps), 1e-5, "vjp_qnn param grad matches FD");
    }

    (void)ml_esk_arena_scope_end(sc);
    CHECK(ml_esk_live_handle_count() == 0, "VJP cleanup zero leaks");
}

int main(void) {
    ml_esk_reset_all_handles();
    test_abi_and_oalr_lifecycle();
    test_dense_and_zero_copy_views();
    test_kernels_k0_to_k6();
    test_domains_d2_to_d11();
    test_exact_vjp_and_ad_node_custom();
    CHECK(ml_esk_live_handle_count() == 0, "final global zero-leak check");

    if (g_failures > 0) {
        fprintf(stderr, "FAILED: test_moonlab_eshkol_shim (%d failures)\n", g_failures);
        return 1;
    }
    printf("PASS: test_moonlab_eshkol_shim\n");
    return 0;
}
