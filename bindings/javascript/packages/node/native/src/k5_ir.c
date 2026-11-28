#include "napi_helpers.h"
#include "handle_lock.h"
#include "ir/circuit_ir.h"
#include <math.h>

typedef struct {
    moonlab_ir_circuit_t* circuit;
    ml_handle_guard_t guard;
} ml_ir_wrap_t;

static void ml_ir_finalize(napi_env env, void* data, void* hint) {
    (void)env;
    (void)hint;
    ml_ir_wrap_t* w = (ml_ir_wrap_t*)data;
    if (!w) return;
    if (w->circuit && !w->guard.disposed) moonlab_ir_free(w->circuit);
    free(w);
}

static ml_ir_wrap_t* ml_unwrap_ir(napi_env env, napi_value v) {
    ml_ir_wrap_t* w = NULL;
    if (napi_unwrap(env, v, (void**)&w) != napi_ok || !w) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", "Invalid IrCircuit handle");
        return NULL;
    }
    return w;
}

static napi_value ml_create_ir_handle(napi_env env, moonlab_ir_circuit_t* c) {
    ml_ir_wrap_t* w = (ml_ir_wrap_t*)calloc(1, sizeof(ml_ir_wrap_t));
    if (!w) {
        moonlab_ir_free(c);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating IrCircuit wrapper");
        return NULL;
    }
    w->circuit = c;
    ml_guard_init(&w->guard);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    napi_wrap(env, obj, w, ml_ir_finalize, NULL, NULL);
    return obj;
}

static napi_value napi_ir_create(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t nq = 0, nc = 0;
    if (argc < 2 || !ml_get_u32(env, args[0], &nq) || !ml_get_u32(env, args[1], &nc)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (numQubits, numCbits)");
        return NULL;
    }
    moonlab_ir_circuit_t* c = moonlab_ir_create(nq, nc);
    if (!c) {
        napi_throw_error(env, "MOONLAB_ERR_K5", "moonlab_ir_create failed");
        return NULL;
    }
    return ml_create_ir_handle(env, c);
}

static napi_value napi_ir_dispose(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_ir_wrap_t* w = ml_unwrap_ir(env, args[0]);
    if (!w) return NULL;
    if (!w->guard.disposed) {
        w->guard.disposed = true;
        moonlab_ir_free(w->circuit);
        w->circuit = NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_ir_clone(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_ir_wrap_t* w = ml_unwrap_ir(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    moonlab_ir_circuit_t* c = moonlab_ir_clone(w->circuit);
    if (!c) {
        napi_throw_error(env, "MOONLAB_ERR_K5", "moonlab_ir_clone failed");
        return NULL;
    }
    return ml_create_ir_handle(env, c);
}

static napi_value napi_ir_append(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, op)");
        return NULL;
    }
    ml_ir_wrap_t* w = ml_unwrap_ir(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;

    napi_valuetype op_t = napi_undefined;
    bool is_op_arr = false;
    if (napi_typeof(env, args[1], &op_t) != napi_ok || op_t != napi_object ||
        (napi_is_array(env, args[1], &is_op_arr) == napi_ok && is_op_arr)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "op must be an object");
        return NULL;
    }

    moonlab_ir_op_t op;
    memset(&op, 0, sizeof(op));
    op.cond_cbit = -1;

    napi_value prop = NULL;
    bool has = false;
    uint32_t kind = 0;
    if (napi_get_named_property(env, args[1], "kind", &prop) != napi_ok || !ml_get_u32(env, prop, &kind)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "op.kind required");
        return NULL;
    }
    if (kind > MOONLAB_IR_RESET) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "op.kind out of range");
        return NULL;
    }
    op.kind = (moonlab_ir_op_kind_t)kind;

    uint32_t req_qubits = 1;
    if (op.kind == MOONLAB_IR_CCX) req_qubits = 3;
    else if (op.kind == MOONLAB_IR_CX || op.kind == MOONLAB_IR_CZ || op.kind == MOONLAB_IR_SWAP) req_qubits = 2;

    if (napi_get_named_property(env, args[1], "qubits", &prop) != napi_ok) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "op.qubits must be an Array");
        return NULL;
    }
    bool is_arr = false;
    if (napi_is_array(env, prop, &is_arr) != napi_ok || !is_arr) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "op.qubits must be an Array");
        return NULL;
    }
    uint32_t qlen = 0;
    if (napi_get_array_length(env, prop, &qlen) != napi_ok) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Failed to read op.qubits length");
        return NULL;
    }
    if (qlen != req_qubits) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "op.qubits length does not match gate arity");
        return NULL;
    }
    op.num_qubits = qlen;
    for (uint32_t i = 0; i < qlen; ++i) {
        napi_value qe = NULL;
        uint32_t qv = 0;
        if (napi_get_element(env, prop, i, &qe) != napi_ok || !ml_get_u32(env, qe, &qv)) {
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "op.qubits elements must be uint32");
            return NULL;
        }
        if ((size_t)qv >= w->circuit->num_qubits) {
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "op.qubits element out of bounds (< numQubits)");
            return NULL;
        }
        op.qubits[i] = qv;
    }
    if (req_qubits >= 2 && op.qubits[0] == op.qubits[1]) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Multi-qubit gate requires distinct qubit indices");
        return NULL;
    }
    if (req_qubits == 3 && (op.qubits[0] == op.qubits[2] || op.qubits[1] == op.qubits[2])) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Three-qubit gate requires distinct qubit indices");
        return NULL;
    }

    if (napi_has_named_property(env, args[1], "angle", &has) == napi_ok && has) {
        napi_get_named_property(env, args[1], "angle", &prop);
        if (!ml_is_null_or_undefined(env, prop)) {
            if (!ml_get_f64(env, prop, &op.angle)) {
                napi_throw_type_error(env, "MOONLAB_ERR_ARG", "op.angle must be a number");
                return NULL;
            }
            if (isnan(op.angle) || !isfinite(op.angle)) {
                napi_throw_range_error(env, "MOONLAB_ERR_ARG", "op.angle must be finite");
                return NULL;
            }
        }
    }
    if (napi_has_named_property(env, args[1], "cbit", &has) == napi_ok && has) {
        napi_get_named_property(env, args[1], "cbit", &prop);
        uint32_t cb = 0;
        if (!ml_is_null_or_undefined(env, prop)) {
            if (!ml_get_u32(env, prop, &cb)) {
                napi_throw_type_error(env, "MOONLAB_ERR_ARG", "op.cbit must be a uint32");
                return NULL;
            }
            op.cbit = cb;
        }
    }
    if (op.kind == MOONLAB_IR_MEASURE && op.cbit >= w->circuit->num_cbits) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "MEASURE op.cbit out of bounds (< numCbits)");
        return NULL;
    }
    if (napi_has_named_property(env, args[1], "condCbit", &has) == napi_ok && has) {
        napi_get_named_property(env, args[1], "condCbit", &prop);
        if (!ml_is_null_or_undefined(env, prop)) {
            if (!ml_get_i32(env, prop, &op.cond_cbit)) {
                napi_throw_type_error(env, "MOONLAB_ERR_ARG", "op.condCbit must be an int32");
                return NULL;
            }
            if (op.cond_cbit >= 0 && ((size_t)op.cond_cbit >= w->circuit->num_cbits || op.cond_cbit >= 256)) {
                napi_throw_range_error(env, "MOONLAB_ERR_ARG", "op.condCbit out of bounds");
                return NULL;
            }
        }
    }
    if (napi_has_named_property(env, args[1], "condVal", &has) == napi_ok && has) {
        napi_get_named_property(env, args[1], "condVal", &prop);
        if (!ml_is_null_or_undefined(env, prop) && !ml_get_i32(env, prop, &op.cond_val)) {
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "op.condVal must be an int32");
            return NULL;
        }
    }

    if (moonlab_ir_append(w->circuit, &op) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K5", "moonlab_ir_append failed");
        return NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_ir_info(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_ir_wrap_t* w = ml_unwrap_ir(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "numQubits", w->circuit->num_qubits);
    ml_set_prop_u64_num(env, obj, "numCbits", w->circuit->num_cbits);
    ml_set_prop_u64_num(env, obj, "numOps", w->circuit->num_ops);
    return obj;
}

static napi_value napi_ir_parse_qasm3(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "QASM3 source string required");
        return NULL;
    }
    char* src = ml_get_utf8_alloc(env, args[0], NULL);
    if (!src) return NULL;
    moonlab_ir_circuit_t* c = moonlab_ir_parse_qasm3(src);
    free(src);
    if (!c) {
        napi_throw_error(env, "MOONLAB_ERR_K5", "moonlab_ir_parse_qasm3 failed");
        return NULL;
    }
    return ml_create_ir_handle(env, c);
}

static napi_value napi_ir_emit_qasm3(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_ir_wrap_t* w = ml_unwrap_ir(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    char* s = moonlab_ir_emit_qasm3(w->circuit);
    if (!s) {
        napi_throw_error(env, "MOONLAB_ERR_K5", "moonlab_ir_emit_qasm3 failed");
        return NULL;
    }
    napi_value out = NULL;
    napi_create_string_utf8(env, s, NAPI_AUTO_LENGTH, &out);
    free(s);
    return out;
}

static napi_value napi_ir_emit_qir(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_ir_wrap_t* w = ml_unwrap_ir(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    char* entry_alloc = NULL;
    if (argc >= 2 && !ml_is_null_or_undefined(env, args[1])) {
        entry_alloc = ml_get_utf8_alloc(env, args[1], NULL);
        if (!entry_alloc) return NULL;
    }
    char* s = moonlab_ir_emit_qir(w->circuit, entry_alloc ? entry_alloc : "main");
    free(entry_alloc);
    if (!s) {
        napi_throw_error(env, "MOONLAB_ERR_K5", "moonlab_ir_emit_qir failed");
        return NULL;
    }
    napi_value out = NULL;
    napi_create_string_utf8(env, s, NAPI_AUTO_LENGTH, &out);
    free(s);
    return out;
}

static napi_value napi_ir_execute_k0(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (irHandle, ndHandle, seed?)");
        return NULL;
    }
    ml_ir_wrap_t* w = ml_unwrap_ir(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    moonlab_nd_state_t* nd = (moonlab_nd_state_t*)ml_k0_get_state(env, args[1], true);
    if (!nd) return NULL;
    uint64_t seed = 0;
    if (argc >= 3 && !ml_is_null_or_undefined(env, args[2])) ml_get_u64(env, args[2], &seed);
    uint8_t* cbits = w->circuit->num_cbits > 0 ? (uint8_t*)calloc(w->circuit->num_cbits, 1) : NULL;
    if (w->circuit->num_cbits > 0 && !cbits) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating IR cbits");
        return NULL;
    }
    if (moonlab_ir_execute_k0(w->circuit, nd, cbits, seed) != 0) {
        free(cbits);
        napi_throw_error(env, "MOONLAB_ERR_K5", "moonlab_ir_execute_k0 failed");
        return NULL;
    }
    napi_value out = ml_make_u8_array(env, cbits, w->circuit->num_cbits);
    free(cbits);
    return out;
}

static napi_value napi_ir_optimize_zx(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_ir_wrap_t* w = ml_unwrap_ir(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    moonlab_opt_stats_t stats;
    memset(&stats, 0, sizeof(stats));
    moonlab_ir_circuit_t* opt = moonlab_ir_optimize_zx(w->circuit, &stats);
    if (!opt) {
        napi_throw_error(env, "MOONLAB_ERR_K5", "moonlab_ir_optimize_zx failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "circuit", ml_create_ir_handle(env, opt));
    napi_value st = NULL;
    napi_create_object(env, &st);
    ml_set_prop_u64_num(env, st, "opsBefore", stats.ops_before);
    ml_set_prop_u64_num(env, st, "opsAfter", stats.ops_after);
    ml_set_prop_u64_num(env, st, "tCountBefore", stats.t_count_before);
    ml_set_prop_u64_num(env, st, "tCountAfter", stats.t_count_after);
    ml_set_prop_u64_num(env, st, "cancellations", stats.cancellations);
    ml_set_prop_u64_num(env, st, "phaseMerges", stats.phase_merges);
    ml_set_prop_val(env, obj, "stats", st);
    return obj;
}

static napi_value napi_ir_synthesize_rz(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double theta = 0.0, eps = 1e-6;
    uint32_t target_q = 0;
    if (argc < 4 || !ml_get_f64(env, args[0], &theta) || !ml_get_f64(env, args[1], &eps) ||
        !ml_get_u32(env, args[3], &target_q)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (theta, eps, irHandleOrNull, targetQubit)");
        return NULL;
    }
    moonlab_ir_circuit_t* append_to = NULL;
    if (!ml_is_null_or_undefined(env, args[2])) {
        ml_ir_wrap_t* w = ml_unwrap_ir(env, args[2]);
        if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;
        append_to = w->circuit;
        if ((size_t)target_q >= append_to->num_qubits) {
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "targetQubit out of bounds (< numQubits)");
            return NULL;
        }
    }
    moonlab_rz_synth_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_ir_synthesize_rz_clifford_t(theta, eps, append_to, target_q, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K5", "moonlab_ir_synthesize_rz_clifford_t failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "tCount", res.t_count);
    ml_set_prop_u64_num(env, obj, "hCount", res.h_count);
    ml_set_prop_f64(env, obj, "synthesisError", res.synthesis_error);
    return obj;
}

static napi_value napi_ir_route_sabre(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 5) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (irHandle, numPhys, edgesU, edgesV, twoQubitErrRate)");
        return NULL;
    }
    ml_ir_wrap_t* w = ml_unwrap_ir(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    uint32_t num_phys = 0;
    uint32_t* eu = NULL;
    uint32_t* ev = NULL;
    size_t ul = 0, vl = 0;
    double err_rate = 0.01;
    if (!ml_get_u32(env, args[1], &num_phys) ||
        !ml_get_typedarray_bytes(env, args[2], napi_uint32_array, (void**)&eu, &ul) ||
        !ml_get_typedarray_bytes(env, args[3], napi_uint32_array, (void**)&ev, &vl) ||
        !ml_get_f64(env, args[4], &err_rate) || ul != vl) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (irHandle, numPhys, edgesU, edgesV, twoQubitErrRate)");
        return NULL;
    }
    if (num_phys < 1 || num_phys > 64 || (size_t)num_phys < w->circuit->num_qubits) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "SABRE requires circuit.numQubits <= numPhys <= 64 and numPhys >= 1");
        return NULL;
    }
    if (isnan(err_rate) || err_rate < 0.0 || err_rate > 1.0) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "twoQubitErrRate must satisfy 0 <= errRate <= 1");
        return NULL;
    }
    for (size_t i = 0; i < ul; ++i) {
        if (eu[i] >= num_phys || ev[i] >= num_phys) {
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Coupling map edge endpoint out of bounds (< numPhys)");
            return NULL;
        }
    }
    for (size_t i = 0; i < w->circuit->num_ops; ++i) {
        const moonlab_ir_op_t* op = &w->circuit->ops[i];
        for (size_t q = 0; q < op->num_qubits && q < 3u; ++q) {
            if (op->qubits[q] >= w->circuit->num_qubits || op->qubits[q] >= (size_t)num_phys) {
                napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Circuit op qubit index out of bounds for SABRE routing");
                return NULL;
            }
        }
    }
    size_t* su = ul > 0 ? (size_t*)malloc(ul * sizeof(size_t)) : NULL;
    size_t* sv = ul > 0 ? (size_t*)malloc(ul * sizeof(size_t)) : NULL;
    if (ul > 0 && (!su || !sv)) {
        free(su);
        free(sv);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating SABRE coupling map");
        return NULL;
    }
    for (size_t i = 0; i < ul; ++i) {
        su[i] = eu[i];
        sv[i] = ev[i];
    }
    moonlab_coupling_map_t cmap = { num_phys, su, sv, ul };
    moonlab_sabre_result_t sres;
    memset(&sres, 0, sizeof(sres));
    moonlab_ir_circuit_t* routed = moonlab_ir_route_sabre(w->circuit, &cmap, err_rate, &sres);
    free(su);
    free(sv);
    if (!routed) {
        napi_throw_error(env, "MOONLAB_ERR_K5", "moonlab_ir_route_sabre failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "circuit", ml_create_ir_handle(env, routed));
    ml_set_prop_u64_num(env, obj, "swapsInserted", sres.swaps_inserted);
    ml_set_prop_u64_num(env, obj, "cxDepthAfter", sres.cx_depth_after);
    ml_set_prop_f64(env, obj, "addedErrorOverhead", sres.added_error_overhead);
    uint32_t layout_len = num_phys < 64 ? num_phys : 64;
    uint32_t layout[64];
    for (uint32_t i = 0; i < layout_len; ++i) layout[i] = (uint32_t)sres.final_layout[i];
    ml_set_prop_val(env, obj, "finalLayout", ml_make_u32_array(env, layout, layout_len));
    return obj;
}

static napi_value napi_ir_check_equivalence(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Two IrCircuit handles required");
        return NULL;
    }
    ml_ir_wrap_t* w1 = ml_unwrap_ir(env, args[0]);
    ml_ir_wrap_t* w2 = ml_unwrap_ir(env, args[1]);
    if (!w1 || !w2 || !ml_guard_check_sync_read(env, &w1->guard) || !ml_guard_check_sync_read(env, &w2->guard)) {
        return NULL;
    }
    if (w1->circuit->num_qubits == 0u || w1->circuit->num_qubits > 10u ||
        w1->circuit->num_qubits != w2->circuit->num_qubits) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Equivalence check requires matching numQubits in [1, 10]");
        return NULL;
    }
    double tol = 1e-10;
    if (argc >= 4 && !ml_is_null_or_undefined(env, args[3])) {
        if (!ml_get_f64(env, args[3], &tol)) {
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "tol must be a number");
            return NULL;
        }
        if (isnan(tol) || tol < 0.0) {
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "tol must be non-negative");
            return NULL;
        }
    }

    size_t* perm = NULL;
    if (argc >= 3 && !ml_is_null_or_undefined(env, args[2])) {
        uint32_t* p32 = NULL;
        size_t plen = 0;
        if (!ml_get_typedarray_bytes(env, args[2], napi_uint32_array, (void**)&p32, &plen)) {
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "perm must be Uint32Array");
            return NULL;
        }
        if (plen != w1->circuit->num_qubits) {
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "perm length must equal numQubits");
            return NULL;
        }
        uint64_t seen = 0ULL;
        perm = (size_t*)malloc(plen * sizeof(size_t));
        if (!perm) {
            napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating equivalence perm");
            return NULL;
        }
        for (size_t i = 0; i < plen; ++i) {
            if ((size_t)p32[i] >= w1->circuit->num_qubits) {
                free(perm);
                napi_throw_range_error(env, "MOONLAB_ERR_ARG", "perm element out of bounds (< numQubits)");
                return NULL;
            }
            uint64_t bit = UINT64_C(1) << p32[i];
            if (seen & bit) {
                free(perm);
                napi_throw_range_error(env, "MOONLAB_ERR_ARG", "perm must be a bijection (duplicate qubit index)");
                return NULL;
            }
            seen |= bit;
            perm[i] = p32[i];
        }
    }

    bool equiv = false;
    double fid = 0.0;
    int rc = moonlab_ir_check_equivalence(w1->circuit, w2->circuit, perm, tol, &equiv, &fid);
    free(perm);
    if (rc != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K5", "moonlab_ir_check_equivalence failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_bool(env, obj, "equivalent", equiv);
    ml_set_prop_f64(env, obj, "processFidelity", fid);
    return obj;
}

static napi_value napi_qre_estimate_circuit(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 4) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (irHandle, physicalErrorRate, cycleTimeUs, targetAlgoErr)");
        return NULL;
    }
    ml_ir_wrap_t* w = ml_unwrap_ir(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    double p_err = 0.0, cycle_us = 0.0, target_err = 0.0;
    if (!ml_get_f64(env, args[1], &p_err) || !ml_get_f64(env, args[2], &cycle_us) ||
        !ml_get_f64(env, args[3], &target_err)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (irHandle, physicalErrorRate, cycleTimeUs, targetAlgoErr)");
        return NULL;
    }
    moonlab_ftqc_resource_est_t est;
    memset(&est, 0, sizeof(est));
    if (moonlab_qre_estimate_circuit(w->circuit, p_err, cycle_us, target_err, &est) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K5", "moonlab_qre_estimate_circuit failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "logicalQubits", est.logical_qubits);
    ml_set_prop_u64_num(env, obj, "tCount", est.t_count);
    ml_set_prop_u64_num(env, obj, "toffoliCount", est.toffoli_count);
    ml_set_prop_u64_num(env, obj, "cliffordCount", est.clifford_count);
    ml_set_prop_u64_num(env, obj, "codeDistance", est.code_distance);
    ml_set_prop_u64_num(env, obj, "physQubitsSurface15to1", est.phys_qubits_surface_15to1);
    ml_set_prop_u64_num(env, obj, "physQubitsCultivation", est.phys_qubits_cultivation);
    ml_set_prop_u64_num(env, obj, "physQubitsQldpc", est.phys_qubits_qldpc);
    ml_set_prop_f64(env, obj, "runtimeSecSurface", est.runtime_sec_surface);
    ml_set_prop_f64(env, obj, "runtimeSecCultivation", est.runtime_sec_cultivation);
    return obj;
}

static napi_value napi_cryptanalysis_estimate(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t target = 0, param_bits = 0;
    double maxdepth = 0.0;
    if (argc < 3 || !ml_get_u32(env, args[0], &target) || !ml_get_u32(env, args[1], &param_bits) ||
        !ml_get_f64(env, args[2], &maxdepth)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (target, paramBits, maxdepthLog2)");
        return NULL;
    }
    moonlab_cryptanalysis_report_t rep;
    memset(&rep, 0, sizeof(rep));
    if (moonlab_cryptanalysis_estimate((moonlab_crypto_target_t)target, param_bits, maxdepth, &rep) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K5", "moonlab_cryptanalysis_estimate failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u32(env, obj, "target", (uint32_t)rep.target);
    ml_set_prop_u64_num(env, obj, "bitSecurityParam", rep.bit_security_param);
    ml_set_prop_u64_num(env, obj, "logicalQubits", rep.logical_qubits);
    ml_set_prop_f64(env, obj, "log2TGates", rep.log2_t_gates);
    ml_set_prop_f64(env, obj, "log2TDepth", rep.log2_t_depth);
    ml_set_prop_f64(env, obj, "physQubits1e3", rep.phys_qubits_1e3);
    ml_set_prop_f64(env, obj, "runtimeHours1e3", rep.runtime_hours_1e3);
    ml_set_prop_f64(env, obj, "postQuantumBits", rep.post_quantum_bits);
    return obj;
}

void ml_init_k5(napi_env env, napi_value exports) {
    napi_property_descriptor desc[] = {
        { "irCreate", NULL, napi_ir_create, NULL, NULL, NULL, napi_default, NULL },
        { "irDispose", NULL, napi_ir_dispose, NULL, NULL, NULL, napi_default, NULL },
        { "irClone", NULL, napi_ir_clone, NULL, NULL, NULL, napi_default, NULL },
        { "irAppend", NULL, napi_ir_append, NULL, NULL, NULL, napi_default, NULL },
        { "irInfo", NULL, napi_ir_info, NULL, NULL, NULL, napi_default, NULL },
        { "irParseQasm3", NULL, napi_ir_parse_qasm3, NULL, NULL, NULL, napi_default, NULL },
        { "irEmitQasm3", NULL, napi_ir_emit_qasm3, NULL, NULL, NULL, napi_default, NULL },
        { "irEmitQir", NULL, napi_ir_emit_qir, NULL, NULL, NULL, napi_default, NULL },
        { "irExecuteK0", NULL, napi_ir_execute_k0, NULL, NULL, NULL, napi_default, NULL },
        { "irOptimizeZx", NULL, napi_ir_optimize_zx, NULL, NULL, NULL, napi_default, NULL },
        { "irSynthesizeRz", NULL, napi_ir_synthesize_rz, NULL, NULL, NULL, napi_default, NULL },
        { "irRouteSabre", NULL, napi_ir_route_sabre, NULL, NULL, NULL, napi_default, NULL },
        { "irCheckEquivalence", NULL, napi_ir_check_equivalence, NULL, NULL, NULL, napi_default, NULL },
        { "qreEstimateCircuit", NULL, napi_qre_estimate_circuit, NULL, NULL, NULL, napi_default, NULL },
        { "cryptanalysisEstimate", NULL, napi_cryptanalysis_estimate, NULL, NULL, NULL, napi_default, NULL },
    };
    napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
}
