#include "moonlab_eshkol_internal.h"

/* =========================================================================
 * 9. K5 — Circuit IR, ZX, Gridsynth, SABRE, QCEC, QRE & Cryptanalysis
 * ========================================================================= */

int64_t ml_esk_ir_create(int32_t num_qubits, int32_t num_cbits) {
    if (num_qubits <= 0 || num_cbits < 0) return -1;
    moonlab_ir_circuit_t* c = moonlab_ir_create((size_t)num_qubits, (size_t)num_cbits);
    if (!c) return -1;
    int64_t h = ml_esk_internal_alloc_circuit(c);
    if (h < 0) { moonlab_ir_free(c); return -1; }
    if (ml_esk_internal_scope_depth > 0) (void)ml_esk_arena_register_circuit(h);
    return h;
}

int64_t ml_esk_ir_parse_qasm3(const char* qasm_src) {
    if (!qasm_src) return -1;
    moonlab_ir_circuit_t* c = moonlab_ir_parse_qasm3(qasm_src);
    if (!c) { ml_esk_internal_set_error("ml_esk_ir_parse_qasm3: parse failed"); return -1; }
    int64_t h = ml_esk_internal_alloc_circuit(c);
    if (h < 0) { moonlab_ir_free(c); return -1; }
    if (ml_esk_internal_scope_depth > 0) (void)ml_esk_arena_register_circuit(h);
    return h;
}

void ml_esk_ir_destroy(int64_t h) {
    if (h < 1 || h >= ML_ESK_TABLE_CAP) return;
    if (ml_esk_internal_circuits[h]) { moonlab_ir_free(ml_esk_internal_circuits[h]); ml_esk_internal_circuits[h] = NULL; }
}

int32_t ml_esk_ir_num_qubits(int64_t h) {
    moonlab_ir_circuit_t* c = ml_esk_internal_get_circuit(h); return c ? (int32_t)c->num_qubits : -1;
}

int32_t ml_esk_ir_num_ops(int64_t h) {
    moonlab_ir_circuit_t* c = ml_esk_internal_get_circuit(h); return c ? (int32_t)c->num_ops : -1;
}

int32_t ml_esk_ir_append_gate(int64_t h, int32_t kind, int32_t q0, int32_t q1,
                              int32_t q2, double angle) {
    moonlab_ir_circuit_t* c = ml_esk_internal_get_circuit(h);
    if (!c || kind < 0 || kind > (int32_t)MOONLAB_IR_RESET) return -1;
    moonlab_ir_op_t op;
    memset(&op, 0, sizeof(op));
    op.kind = (moonlab_ir_op_kind_t)kind;
    op.angle = angle;
    op.cond_cbit = -1;
    if (kind == MOONLAB_IR_CCX) {
        op.qubits[0] = (size_t)q0; op.qubits[1] = (size_t)q1; op.qubits[2] = (size_t)q2;
        op.num_qubits = 3;
    } else if (kind == MOONLAB_IR_CX || kind == MOONLAB_IR_CZ || kind == MOONLAB_IR_SWAP) {
        op.qubits[0] = (size_t)q0; op.qubits[1] = (size_t)q1;
        op.num_qubits = 2;
    } else {
        op.qubits[0] = (size_t)q0;
        op.num_qubits = 1;
        if (kind == MOONLAB_IR_MEASURE) op.cbit = (size_t)(q1 >= 0 ? q1 : 0);
    }
    return (int32_t)moonlab_ir_append(c, &op);
}

int32_t ml_esk_ir_emit_qasm3(int64_t h, char* buf, int64_t buf_size) {
    moonlab_ir_circuit_t* c = ml_esk_internal_get_circuit(h);
    if (!c || !buf || buf_size <= 0) return -1;
    char* out = moonlab_ir_emit_qasm3(c);
    if (!out) return -1;
    size_t len = strlen(out);
    size_t copy = len < (size_t)(buf_size - 1) ? len : (size_t)(buf_size - 1);
    memcpy(buf, out, copy);
    buf[copy] = '\0';
    free(out);
    return (int32_t)copy;
}

int32_t ml_esk_ir_emit_qir(int64_t h, const char* entry_name, char* buf, int64_t buf_size) {
    moonlab_ir_circuit_t* c = ml_esk_internal_get_circuit(h);
    if (!c || !buf || buf_size <= 0) return -1;
    char* out = moonlab_ir_emit_qir(c, entry_name ? entry_name : "moonlab_entry");
    if (!out) return -1;
    size_t len = strlen(out);
    size_t copy = len < (size_t)(buf_size - 1) ? len : (size_t)(buf_size - 1);
    memcpy(buf, out, copy);
    buf[copy] = '\0';
    free(out);
    return (int32_t)copy;
}

int32_t ml_esk_ir_execute_k0(int64_t ir_handle, int64_t nd_handle, int64_t seed) {
    moonlab_ir_circuit_t* c = ml_esk_internal_get_circuit(ir_handle);
    moonlab_nd_state_t* s = ml_esk_internal_get_nd_state(nd_handle);
    if (!c || !s) return -1;
    uint8_t cbits[256] = {0};
    return (int32_t)moonlab_ir_execute_k0(c, s, cbits, (uint64_t)seed);
}

int64_t ml_esk_ir_optimize_zx(int64_t h) {
    moonlab_ir_circuit_t* c = ml_esk_internal_get_circuit(h);
    if (!c) return -1;
    moonlab_opt_stats_t stats;
    memset(&stats, 0, sizeof(stats));
    moonlab_ir_circuit_t* opt = moonlab_ir_optimize_zx(c, &stats);
    if (!opt) return -1;
    int64_t nh = ml_esk_internal_alloc_circuit(opt);
    if (nh < 0) { moonlab_ir_free(opt); return -1; }
    if (ml_esk_internal_scope_depth > 0) (void)ml_esk_arena_register_circuit(nh);
    ml_esk_internal_clear_results();
    ml_esk_internal_res_i64[0] = (int64_t)stats.ops_before;
    ml_esk_internal_res_i64[1] = (int64_t)stats.ops_after;
    ml_esk_internal_res_i64[2] = (int64_t)stats.t_count_before;
    ml_esk_internal_res_i64[3] = (int64_t)stats.t_count_after;
    ml_esk_internal_res_i64[4] = (int64_t)stats.cancellations;
    ml_esk_internal_res_count = 5;
    return nh;
}

int32_t ml_esk_ir_synthesize_rz(double theta, double eps, int64_t append_ir_handle, int32_t target_qubit) {
    moonlab_ir_circuit_t* c = (append_ir_handle > 0) ? ml_esk_internal_get_circuit(append_ir_handle) : NULL;
    moonlab_rz_synth_result_t res;
    memset(&res, 0, sizeof(res));
    int rc = moonlab_ir_synthesize_rz_clifford_t(theta, eps, c, (size_t)target_qubit, &res);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_i64[0] = (int64_t)res.t_count;
    ml_esk_internal_res_i64[1] = (int64_t)res.h_count;
    ml_esk_internal_res_f64[0] = res.synthesis_error;
    ml_esk_internal_res_count = 3;
    return 0;
}

int64_t ml_esk_ir_route_sabre_line(int64_t h, int32_t num_phys_qubits, double two_qubit_err_rate) {
    moonlab_ir_circuit_t* c = ml_esk_internal_get_circuit(h);
    if (!c || num_phys_qubits < (int32_t)c->num_qubits || num_phys_qubits > 64) return -1;
    size_t n_edges = (num_phys_qubits > 1) ? (size_t)(num_phys_qubits - 1) : 0u;
    size_t eu[64], ev[64];
    for (size_t i = 0; i < n_edges; ++i) { eu[i] = i; ev[i] = i + 1; }
    moonlab_coupling_map_t map;
    map.num_phys_qubits = (size_t)num_phys_qubits;
    map.edges_u = eu;
    map.edges_v = ev;
    map.num_edges = n_edges;

    moonlab_sabre_result_t res;
    memset(&res, 0, sizeof(res));
    moonlab_ir_circuit_t* routed = moonlab_ir_route_sabre(c, &map, two_qubit_err_rate, &res);
    if (!routed) return -1;
    int64_t nh = ml_esk_internal_alloc_circuit(routed);
    if (nh < 0) { moonlab_ir_free(routed); return -1; }
    if (ml_esk_internal_scope_depth > 0) (void)ml_esk_arena_register_circuit(nh);
    ml_esk_internal_clear_results();
    ml_esk_internal_res_i64[0] = (int64_t)res.swaps_inserted;
    ml_esk_internal_res_i64[1] = (int64_t)res.cx_depth_after;
    ml_esk_internal_res_f64[0] = res.added_error_overhead;
    ml_esk_internal_res_count = 3;
    return nh;
}

int32_t ml_esk_ir_check_equivalence(int64_t ha, int64_t hb, double tol) {
    moonlab_ir_circuit_t* ca = ml_esk_internal_get_circuit(ha);
    moonlab_ir_circuit_t* cb = ml_esk_internal_get_circuit(hb);
    if (!ca || !cb) return -1;
    bool eq = false;
    double fid = 0.0;
    int rc = moonlab_ir_check_equivalence(ca, cb, NULL, tol, &eq, &fid);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_i64[0] = eq ? 1 : 0;
    ml_esk_internal_res_f64[0] = fid;
    ml_esk_internal_res_count = 2;
    return 0;
}

int32_t ml_esk_qre_estimate(int64_t h, double phys_err, double cycle_us, double target_algo_err) {
    moonlab_ir_circuit_t* c = ml_esk_internal_get_circuit(h);
    if (!c) return -1;
    moonlab_ftqc_resource_est_t est;
    memset(&est, 0, sizeof(est));
    int rc = moonlab_qre_estimate_circuit(c, phys_err, cycle_us, target_algo_err, &est);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_i64[0] = (int64_t)est.logical_qubits;
    ml_esk_internal_res_i64[1] = (int64_t)est.t_count;
    ml_esk_internal_res_i64[2] = (int64_t)est.code_distance;
    ml_esk_internal_res_i64[3] = (int64_t)est.phys_qubits_surface_15to1;
    ml_esk_internal_res_i64[4] = (int64_t)est.phys_qubits_cultivation;
    ml_esk_internal_res_i64[5] = (int64_t)est.phys_qubits_qldpc;
    ml_esk_internal_res_f64[0] = est.runtime_sec_surface;
    ml_esk_internal_res_f64[1] = est.runtime_sec_cultivation;
    ml_esk_internal_res_count = 8;
    return 0;
}

int32_t ml_esk_cryptanalysis_estimate(int32_t target, int32_t param_bits, double maxdepth_log2) {
    moonlab_cryptanalysis_report_t rep;
    memset(&rep, 0, sizeof(rep));
    int rc = moonlab_cryptanalysis_estimate((moonlab_crypto_target_t)target,
                                            (size_t)param_bits, maxdepth_log2, &rep);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_i64[0] = (int64_t)rep.logical_qubits;
    ml_esk_internal_res_f64[0] = rep.log2_t_gates;
    ml_esk_internal_res_f64[1] = rep.phys_qubits_1e3;
    ml_esk_internal_res_f64[2] = rep.runtime_hours_1e3;
    ml_esk_internal_res_f64[3] = rep.post_quantum_bits;
    ml_esk_internal_res_count = 5;
    return 0;
}

