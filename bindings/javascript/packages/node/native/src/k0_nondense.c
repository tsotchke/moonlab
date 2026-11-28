#include "napi_helpers.h"
#include "handle_lock.h"
#include "backends/nondense/state_backend.h"

#include <math.h>
#include <stdio.h>

typedef struct ml_nd_wrap {
    moonlab_nd_state_t* state;
    ml_handle_guard_t guard;
    size_t num_qubits;
} ml_nd_wrap_t;

static void ml_nd_finalize(napi_env env, void* data, void* hint) {
    (void)env;
    (void)hint;
    ml_nd_wrap_t* w = (ml_nd_wrap_t*)data;
    if (!w) return;
    if (w->state && !w->guard.disposed) {
        moonlab_nd_state_free(w->state);
        w->state = NULL;
    }
    free(w);
}

static ml_nd_wrap_t* ml_unwrap_nd(napi_env env, napi_value v) {
    ml_nd_wrap_t* w = NULL;
    if (napi_unwrap(env, v, (void**)&w) != napi_ok || !w) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", "Invalid NonDenseState native handle");
        return NULL;
    }
    return w;
}

void* ml_k0_get_state(napi_env env, napi_value v, bool for_write) {
    ml_nd_wrap_t* w = ml_unwrap_nd(env, v);
    if (!w) return NULL;
    if (for_write) {
        if (!ml_guard_check_sync_write(env, &w->guard)) return NULL;
    } else {
        if (!ml_guard_check_sync_read(env, &w->guard)) return NULL;
    }
    return w->state;
}

static napi_value ml_create_nd_handle(napi_env env, moonlab_nd_state_t* st, size_t nq) {
    ml_nd_wrap_t* w = (ml_nd_wrap_t*)calloc(1, sizeof(ml_nd_wrap_t));
    if (!w) {
        moonlab_nd_state_free(st);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating NonDense wrapper");
        return NULL;
    }
    w->state = st;
    w->num_qubits = nq;
    ml_guard_init(&w->guard);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    napi_wrap(env, obj, w, ml_nd_finalize, NULL, NULL);
    return obj;
}

static bool extract_bitvec(napi_env env, napi_value v, moonlab_bitvec_t* out) {
    moonlab_bitvec_zero(out);
    napi_valuetype t;
    if (napi_typeof(env, v, &t) != napi_ok) return false;
    if (t == napi_bigint) {
        size_t wc = MOONLAB_BITVEC_WORDS;
        int sign_bit = 0;
        if (napi_get_value_bigint_words(env, v, &sign_bit, &wc, out->words) != napi_ok || sign_bit != 0) {
            return false;
        }
        return true;
    }
    if (t == napi_number) {
        uint64_t u = 0;
        if (!ml_get_u64(env, v, &u)) return false;
        out->words[0] = u;
        return true;
    }
    void* data = NULL;
    size_t len = 0;
    if (ml_get_typedarray_bytes(env, v, napi_biguint64_array, &data, &len)) {
        size_t copy = len < MOONLAB_BITVEC_WORDS ? len : MOONLAB_BITVEC_WORDS;
        memcpy(out->words, data, copy * sizeof(uint64_t));
        return true;
    }
    return false;
}

static void parse_nd_config(napi_env env, napi_value cfg_val, moonlab_nd_config_t* cfg) {
    moonlab_nd_config_default(cfg);
    if (ml_is_null_or_undefined(env, cfg_val)) return;
    napi_valuetype t;
    if (napi_typeof(env, cfg_val, &t) != napi_ok || t != napi_object) return;

    napi_value prop = NULL;
    bool has = false;
    if (napi_has_named_property(env, cfg_val, "pruneThreshold", &has) == napi_ok && has) {
        napi_get_named_property(env, cfg_val, "pruneThreshold", &prop);
        ml_get_f64(env, prop, &cfg->prune_threshold);
    }
    if (napi_has_named_property(env, cfg_val, "maxNnz", &has) == napi_ok && has) {
        napi_get_named_property(env, cfg_val, "maxNnz", &prop);
        uint64_t v = 0;
        if (ml_get_u64(env, prop, &v)) cfg->max_nnz = (size_t)v;
    }
    if (napi_has_named_property(env, cfg_val, "renormalizeAfterPrune", &has) == napi_ok && has) {
        napi_get_named_property(env, cfg_val, "renormalizeAfterPrune", &prop);
        ml_get_bool(env, prop, &cfg->renormalize_after_prune);
    }
    if (napi_has_named_property(env, cfg_val, "enableDeferredGates", &has) == napi_ok && has) {
        napi_get_named_property(env, cfg_val, "enableDeferredGates", &prop);
        ml_get_bool(env, prop, &cfg->enable_deferred_gates);
    }
    if (napi_has_named_property(env, cfg_val, "memoryBudgetBytes", &has) == napi_ok && has) {
        napi_get_named_property(env, cfg_val, "memoryBudgetBytes", &prop);
        uint64_t v = 0;
        if (ml_get_u64(env, prop, &v)) cfg->memory_budget_bytes = (size_t)v;
    }
    if (napi_has_named_property(env, cfg_val, "maxL2Error", &has) == napi_ok && has) {
        napi_get_named_property(env, cfg_val, "maxL2Error", &prop);
        ml_get_f64(env, prop, &cfg->max_l2_error);
    }
    if (napi_has_named_property(env, cfg_val, "compressBits", &has) == napi_ok && has) {
        napi_get_named_property(env, cfg_val, "compressBits", &prop);
        uint32_t v = 0;
        if (ml_get_u32(env, prop, &v)) cfg->compress_bits = (uint8_t)v;
    }
    if (napi_has_named_property(env, cfg_val, "densePromoteMaxQubits", &has) == napi_ok && has) {
        napi_get_named_property(env, cfg_val, "densePromoteMaxQubits", &prop);
        uint64_t v = 0;
        if (ml_get_u64(env, prop, &v)) cfg->dense_promote_max_qubits = (size_t)v;
    }
}

static napi_value napi_nd_create(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t nq = 0, rep = 0;
    if (argc < 2 || !ml_get_u32(env, args[0], &nq) || !ml_get_u32(env, args[1], &rep) ||
        nq < 1 || nq > MOONLAB_ND_MAX_QUBITS || rep > MOONLAB_STATE_REP_ADAPTIVE) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Invalid numQubits or StateRep");
        return NULL;
    }
    moonlab_nd_config_t cfg;
    parse_nd_config(env, argc >= 3 ? args[2] : NULL, &cfg);
    moonlab_nd_state_t* st = moonlab_nd_state_create((size_t)nq, (moonlab_state_rep_t)rep, &cfg);
    if (!st) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "moonlab_nd_state_create failed");
        return NULL;
    }
    return ml_create_nd_handle(env, st, nq);
}

static napi_value napi_nd_create_sector(napi_env env, napi_callback_info info) {
    size_t argc = 6;
    napi_value args[6];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t nq = 0, n_particles = 0, n_up = 0, n_down = 0;
    bool spin_conserved = false;
    if (argc < 5 || !ml_get_u32(env, args[0], &nq) || !ml_get_u32(env, args[1], &n_particles) ||
        !ml_get_bool(env, args[2], &spin_conserved) || !ml_get_u32(env, args[3], &n_up) ||
        !ml_get_u32(env, args[4], &n_down)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (numQubits, nParticles, spinConserved, nUp, nDown, config?)");
        return NULL;
    }
    moonlab_nd_config_t cfg;
    parse_nd_config(env, argc >= 6 ? args[5] : NULL, &cfg);
    moonlab_nd_state_t* st = moonlab_nd_state_create_sector(nq, n_particles, spin_conserved, n_up, n_down, &cfg);
    if (!st) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "moonlab_nd_state_create_sector failed");
        return NULL;
    }
    return ml_create_nd_handle(env, st, nq);
}

static napi_value napi_nd_dispose(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_nd_wrap_t* w = ml_unwrap_nd(env, args[0]);
    if (!w) return NULL;
    if (w->guard.disposed) {
        napi_value undef = NULL;
        napi_get_undefined(env, &undef);
        return undef;
    }
    if (!ml_guard_check_sync_write(env, &w->guard)) return NULL;
    w->guard.disposed = true;
    if (w->state) {
        moonlab_nd_state_free(w->state);
        w->state = NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_nd_clone(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_nd_wrap_t* w = ml_unwrap_nd(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    moonlab_nd_state_t* c = moonlab_nd_state_clone(w->state);
    if (!c) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "moonlab_nd_state_clone failed");
        return NULL;
    }
    return ml_create_nd_handle(env, c, w->num_qubits);
}

static napi_value napi_nd_set_basis(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, basisIndex)");
        return NULL;
    }
    ml_nd_wrap_t* w = ml_unwrap_nd(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;
    moonlab_bitvec_t bv;
    if (!extract_bitvec(env, args[1], &bv)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid basis index (number | bigint | BigUint64Array)");
        return NULL;
    }
    moonlab_nd_status_t st = moonlab_nd_set_basis(w->state, &bv);
    if (st != MOONLAB_ND_OK) {
        napi_throw_error(env, "MOONLAB_ERR_ND", "moonlab_nd_set_basis failed");
        return NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_nd_get_amplitude(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, basisIndex)");
        return NULL;
    }
    ml_nd_wrap_t* w = ml_unwrap_nd(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    moonlab_bitvec_t bv;
    if (!extract_bitvec(env, args[1], &bv)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid basis index");
        return NULL;
    }
    double _Complex amp = 0.0;
    moonlab_nd_status_t st = moonlab_nd_get_amplitude(w->state, &bv, &amp);
    if (st != MOONLAB_ND_OK) {
        napi_throw_error(env, "MOONLAB_ERR_ND", "moonlab_nd_get_amplitude failed");
        return NULL;
    }
    return ml_make_complex_obj(env, amp);
}

static bool validate_nd_batch_ops(
    const ml_batch_gate_op_t* ops, size_t num_ops, size_t nq,
    const int32_t* aux_ints, size_t aux_len,
    char* err_buf, size_t err_buf_len
) {
    for (size_t i = 0; i < num_ops; ++i) {
        const ml_batch_gate_op_t* op = &ops[i];
        switch (op->op) {
            case ML_BATCH_OP_X:
            case ML_BATCH_OP_Y:
            case ML_BATCH_OP_Z:
            case ML_BATCH_OP_H:
            case ML_BATCH_OP_S:
            case ML_BATCH_OP_T:
            case ML_BATCH_OP_RX:
            case ML_BATCH_OP_RY:
            case ML_BATCH_OP_RZ:
            case ML_BATCH_OP_SDG:
            case ML_BATCH_OP_TDG:
            case ML_BATCH_OP_PHASE:
            case ML_BATCH_OP_U3:
                if (op->q0 < 0 || (size_t)op->q0 >= nq) {
                    snprintf(err_buf, err_buf_len, "Invalid K0 1Q qubit %d at op %zu", op->q0, i);
                    return false;
                }
                break;
            case ML_BATCH_OP_CNOT:
            case ML_BATCH_OP_CZ:
            case ML_BATCH_OP_SWAP:
            case ML_BATCH_OP_GIVENS:
                if (op->q0 < 0 || op->q1 < 0 || (size_t)op->q0 >= nq || (size_t)op->q1 >= nq || op->q0 == op->q1) {
                    snprintf(err_buf, err_buf_len, "Invalid K0 2Q qubits (%d, %d) at op %zu", op->q0, op->q1, i);
                    return false;
                }
                break;
            case ML_BATCH_OP_MCX: {
                int32_t off = op->q0;
                int32_t len = op->q1;
                int32_t targ = op->q2;
                if (off < 0 || len <= 0 || !aux_ints || (size_t)off + (size_t)len > aux_len ||
                    targ < 0 || (size_t)targ >= nq) {
                    snprintf(err_buf, err_buf_len, "Invalid K0 MCX args at op %zu", i);
                    return false;
                }
                for (int32_t k = 0; k < len; ++k) {
                    if (aux_ints[off + k] < 0 || (size_t)aux_ints[off + k] >= nq || aux_ints[off + k] == targ) {
                        snprintf(err_buf, err_buf_len, "Invalid K0 MCX control at op %zu", i);
                        return false;
                    }
                }
                break;
            }
            case ML_BATCH_OP_BARRIER:
                break;
            default:
                snprintf(err_buf, err_buf_len, "Unsupported K0 batch opcode %u at op %zu", op->op, i);
                return false;
        }
    }
    return true;
}

static moonlab_nd_status_t execute_nd_batch_ops(
    moonlab_nd_state_t* st,
    const ml_batch_gate_op_t* ops, size_t num_ops,
    const int32_t* aux_ints, bool flush_after
) {
    moonlab_nd_status_t res = MOONLAB_ND_OK;
    for (size_t i = 0; i < num_ops; ++i) {
        const ml_batch_gate_op_t* op = &ops[i];
        switch (op->op) {
            case ML_BATCH_OP_X: res = moonlab_nd_apply_x(st, (size_t)op->q0); break;
            case ML_BATCH_OP_Y: res = moonlab_nd_apply_y(st, (size_t)op->q0); break;
            case ML_BATCH_OP_Z: res = moonlab_nd_apply_z(st, (size_t)op->q0); break;
            case ML_BATCH_OP_H: res = moonlab_nd_apply_h(st, (size_t)op->q0); break;
            case ML_BATCH_OP_S: res = moonlab_nd_apply_s(st, (size_t)op->q0); break;
            case ML_BATCH_OP_SDG:
                res = moonlab_nd_apply_1q(st, (size_t)op->q0, 1.0, 0.0, 0.0, -1.0 * I);
                break;
            case ML_BATCH_OP_T: res = moonlab_nd_apply_t(st, (size_t)op->q0); break;
            case ML_BATCH_OP_TDG: {
                double _Complex e = cos(-M_PI / 4.0) + sin(-M_PI / 4.0) * I;
                res = moonlab_nd_apply_1q(st, (size_t)op->q0, 1.0, 0.0, 0.0, e);
                break;
            }
            case ML_BATCH_OP_PHASE: {
                double _Complex e = cos(op->p0) + sin(op->p0) * I;
                res = moonlab_nd_apply_1q(st, (size_t)op->q0, 1.0, 0.0, 0.0, e);
                break;
            }
            case ML_BATCH_OP_RX: res = moonlab_nd_apply_rx(st, (size_t)op->q0, op->p0); break;
            case ML_BATCH_OP_RY: res = moonlab_nd_apply_ry(st, (size_t)op->q0, op->p0); break;
            case ML_BATCH_OP_RZ: res = moonlab_nd_apply_rz(st, (size_t)op->q0, op->p0); break;
            case ML_BATCH_OP_U3: {
                double th = op->p0, ph = op->p1, la = op->p2;
                double c = cos(th * 0.5), s = sin(th * 0.5);
                double _Complex u00 = c;
                double _Complex u01 = -s * (cos(la) + sin(la) * I);
                double _Complex u10 = s * (cos(ph) + sin(ph) * I);
                double _Complex u11 = c * (cos(ph + la) + sin(ph + la) * I);
                res = moonlab_nd_apply_1q(st, (size_t)op->q0, u00, u01, u10, u11);
                break;
            }
            case ML_BATCH_OP_CNOT: res = moonlab_nd_apply_cnot(st, (size_t)op->q0, (size_t)op->q1); break;
            case ML_BATCH_OP_CZ: res = moonlab_nd_apply_cz(st, (size_t)op->q0, (size_t)op->q1); break;
            case ML_BATCH_OP_SWAP: res = moonlab_nd_apply_swap(st, (size_t)op->q0, (size_t)op->q1); break;
            case ML_BATCH_OP_GIVENS: res = moonlab_nd_apply_givens(st, (size_t)op->q0, (size_t)op->q1, op->p0); break;
            case ML_BATCH_OP_MCX: {
                size_t len = (size_t)op->q1;
                size_t* ctrls = (size_t*)malloc(len * sizeof(size_t));
                if (!ctrls) return MOONLAB_ND_ERR_OOM;
                for (size_t k = 0; k < len; ++k) ctrls[k] = (size_t)aux_ints[op->q0 + k];
                res = moonlab_nd_apply_mcx(st, ctrls, len, (size_t)op->q2);
                free(ctrls);
                break;
            }
            case ML_BATCH_OP_BARRIER:
                res = MOONLAB_ND_OK;
                break;
            default:
                return MOONLAB_ND_ERR_UNSUPPORTED;
        }
        if (res != MOONLAB_ND_OK) return res;
    }
    if (flush_after) {
        res = moonlab_nd_flush(st);
    }
    return res;
}

static napi_value napi_nd_apply_gate_batch(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, opsUint8, auxInts?, flush?)");
        return NULL;
    }
    ml_nd_wrap_t* w = ml_unwrap_nd(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;

    void* ops_data = NULL;
    size_t ops_bytes = 0;
    if (!ml_get_typedarray_bytes(env, args[1], napi_uint8_array, &ops_data, &ops_bytes) ||
        (ops_bytes % sizeof(ml_batch_gate_op_t)) != 0u) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid K0 ops Uint8Array");
        return NULL;
    }

    int32_t* aux_ints = NULL;
    size_t aux_len = 0;
    if (argc >= 3 && !ml_is_null_or_undefined(env, args[2])) {
        if (!ml_get_typedarray_bytes(env, args[2], napi_int32_array, (void**)&aux_ints, &aux_len)) {
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "auxInts must be Int32Array");
            return NULL;
        }
    }

    bool flush_after = false;
    if (argc >= 4 && !ml_is_null_or_undefined(env, args[3])) {
        ml_get_bool(env, args[3], &flush_after);
    }

    const ml_batch_gate_op_t* ops = (const ml_batch_gate_op_t*)ops_data;
    size_t num_ops = ops_bytes / sizeof(ml_batch_gate_op_t);
    char err_buf[256];
    if (!validate_nd_batch_ops(ops, num_ops, w->num_qubits, aux_ints, aux_len, err_buf, sizeof(err_buf))) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", err_buf);
        return NULL;
    }

    moonlab_nd_status_t st = execute_nd_batch_ops(w->state, ops, num_ops, aux_ints, flush_after);
    if (st != MOONLAB_ND_OK) {
        napi_throw_error(env, "MOONLAB_ERR_ND", "K0 gate batch execution failed");
        return NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

typedef struct {
    napi_async_work work;
    napi_deferred deferred;
    napi_ref handle_ref;
    ml_nd_wrap_t* wrap;
    ml_batch_gate_op_t* ops;
    size_t num_ops;
    int32_t* aux_ints;
    bool flush_after;
    moonlab_nd_status_t result;
} nd_batch_async_ctx_t;

static void nd_batch_exec(napi_env env, void* data) {
    (void)env;
    nd_batch_async_ctx_t* ctx = (nd_batch_async_ctx_t*)data;
    ctx->result = execute_nd_batch_ops(ctx->wrap->state, ctx->ops, ctx->num_ops, ctx->aux_ints, ctx->flush_after);
}

static void nd_batch_complete(napi_env env, napi_status status, void* data) {
    nd_batch_async_ctx_t* ctx = (nd_batch_async_ctx_t*)data;
    ml_guard_end_async_write(env, &ctx->wrap->guard, ctx->handle_ref);
    if (status != napi_ok || ctx->result != MOONLAB_ND_OK) {
        napi_reject_deferred(env, ctx->deferred,
            ml_create_coded_error(env, "MOONLAB_ERR_ND", "Async K0 gate batch failed"));
    } else {
        napi_value undef = NULL;
        napi_get_undefined(env, &undef);
        napi_resolve_deferred(env, ctx->deferred, undef);
    }
    free(ctx->ops);
    free(ctx->aux_ints);
    napi_delete_async_work(env, ctx->work);
    free(ctx);
}

static napi_value napi_nd_apply_gate_batch_async(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_nd_wrap_t* w = ml_unwrap_nd(env, args[0]);
    if (!w) return NULL;

    napi_ref handle_ref = NULL;
    napi_value rejected = NULL;
    if (!ml_guard_begin_async_write(env, &w->guard, args[0], &handle_ref, &rejected)) {
        return rejected;
    }

    void* ops_data = NULL;
    size_t ops_bytes = 0;
    if (argc < 2 || !ml_get_typedarray_bytes(env, args[1], napi_uint8_array, &ops_data, &ops_bytes) ||
        (ops_bytes % sizeof(ml_batch_gate_op_t)) != 0u) {
        ml_guard_end_async_write(env, &w->guard, handle_ref);
        napi_deferred def;
        napi_value p;
        napi_create_promise(env, &def, &p);
        napi_reject_deferred(env, def, ml_create_coded_error(env, "MOONLAB_ERR_ARG", "Invalid K0 ops Uint8Array"));
        return p;
    }

    int32_t* aux_src = NULL;
    size_t aux_len = 0;
    if (argc >= 3 && !ml_is_null_or_undefined(env, args[2])) {
        if (!ml_get_typedarray_bytes(env, args[2], napi_int32_array, (void**)&aux_src, &aux_len)) {
            ml_guard_end_async_write(env, &w->guard, handle_ref);
            napi_deferred def;
            napi_value p;
            napi_create_promise(env, &def, &p);
            napi_reject_deferred(env, def, ml_create_coded_error(env, "MOONLAB_ERR_ARG", "Invalid auxInts"));
            return p;
        }
    }

    bool flush_after = false;
    if (argc >= 4 && !ml_is_null_or_undefined(env, args[3])) ml_get_bool(env, args[3], &flush_after);

    size_t num_ops = ops_bytes / sizeof(ml_batch_gate_op_t);
    char err_buf[256];
    if (!validate_nd_batch_ops((const ml_batch_gate_op_t*)ops_data, num_ops, w->num_qubits,
                               aux_src, aux_len, err_buf, sizeof(err_buf))) {
        ml_guard_end_async_write(env, &w->guard, handle_ref);
        napi_deferred def;
        napi_value p;
        napi_create_promise(env, &def, &p);
        napi_reject_deferred(env, def, ml_create_coded_error(env, "MOONLAB_ERR_ARG", err_buf));
        return p;
    }

    nd_batch_async_ctx_t* ctx = (nd_batch_async_ctx_t*)calloc(1, sizeof(nd_batch_async_ctx_t));
    if (!ctx) {
        ml_guard_end_async_write(env, &w->guard, handle_ref);
        napi_deferred def;
        napi_value p;
        napi_create_promise(env, &def, &p);
        napi_reject_deferred(env, def, ml_create_coded_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating K0 async context"));
        return p;
    }
    ctx->wrap = w;
    ctx->handle_ref = handle_ref;
    ctx->num_ops = num_ops;
    ctx->flush_after = flush_after;
    ctx->result = MOONLAB_ND_ERR_OOM;
    if (ops_bytes > 0) {
        ctx->ops = (ml_batch_gate_op_t*)malloc(ops_bytes);
        if (!ctx->ops) {
            free(ctx);
            ml_guard_end_async_write(env, &w->guard, handle_ref);
            napi_deferred def;
            napi_value p;
            napi_create_promise(env, &def, &p);
            napi_reject_deferred(env, def, ml_create_coded_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating K0 async ops"));
            return p;
        }
        memcpy(ctx->ops, ops_data, ops_bytes);
    }
    if (aux_len > 0 && aux_src) {
        ctx->aux_ints = (int32_t*)malloc(aux_len * sizeof(int32_t));
        if (!ctx->aux_ints) {
            free(ctx->ops);
            free(ctx);
            ml_guard_end_async_write(env, &w->guard, handle_ref);
            napi_deferred def;
            napi_value p;
            napi_create_promise(env, &def, &p);
            napi_reject_deferred(env, def, ml_create_coded_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating K0 async auxInts"));
            return p;
        }
        memcpy(ctx->aux_ints, aux_src, aux_len * sizeof(int32_t));
    }

    napi_value promise = NULL;
    napi_create_promise(env, &ctx->deferred, &promise);
    napi_value name = NULL;
    napi_create_string_utf8(env, "moonlab.ndApplyGateBatchAsync", NAPI_AUTO_LENGTH, &name);
    napi_create_async_work(env, NULL, name, nd_batch_exec, nd_batch_complete, ctx, &ctx->work);
    napi_queue_async_work(env, ctx->work);
    return promise;
}

static napi_value napi_nd_flush(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_nd_wrap_t* w = ml_unwrap_nd(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;
    if (moonlab_nd_flush(w->state) != MOONLAB_ND_OK) {
        napi_throw_error(env, "MOONLAB_ERR_ND", "moonlab_nd_flush failed");
        return NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_nd_expectation_pauli(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 3) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, Uint32Array qubits, Uint8Array paulis)");
        return NULL;
    }
    ml_nd_wrap_t* w = ml_unwrap_nd(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;

    uint32_t* qubits = NULL;
    uint8_t* paulis = NULL;
    size_t q_len = 0, p_len = 0;
    if (!ml_get_typedarray_bytes(env, args[1], napi_uint32_array, (void**)&qubits, &q_len) ||
        !ml_get_typedarray_bytes(env, args[2], napi_uint8_array, (void**)&paulis, &p_len) ||
        q_len != p_len) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, Uint32Array qubits, Uint8Array paulis)");
        return NULL;
    }

    size_t* sz_q = q_len > 0 ? (size_t*)malloc(q_len * sizeof(size_t)) : NULL;
    moonlab_nd_pauli_t* ops = q_len > 0 ? (moonlab_nd_pauli_t*)malloc(q_len * sizeof(moonlab_nd_pauli_t)) : NULL;
    if (q_len > 0 && (!sz_q || !ops)) {
        free(sz_q);
        free(ops);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating K0 Pauli arrays");
        return NULL;
    }
    for (size_t i = 0; i < q_len; ++i) {
        if (qubits[i] >= w->num_qubits || paulis[i] > 3u) {
            free(sz_q);
            free(ops);
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Invalid qubit or K0 Pauli code");
            return NULL;
        }
        sz_q[i] = (size_t)qubits[i];
        ops[i] = (moonlab_nd_pauli_t)paulis[i]; /* K0: 0=I, 1=X, 2=Y, 3=Z */
    }

    double val = 0.0;
    moonlab_nd_status_t st = moonlab_nd_expectation_pauli(w->state, ops, sz_q, q_len, &val);
    free(sz_q);
    free(ops);
    if (st != MOONLAB_ND_OK) {
        napi_throw_error(env, "MOONLAB_ERR_ND", "moonlab_nd_expectation_pauli failed");
        return NULL;
    }
    napi_value out = NULL;
    napi_create_double(env, val, &out);
    return out;
}

static napi_value napi_nd_expectation_pauli_batch(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 5) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid CSR Pauli batch arrays");
        return NULL;
    }
    ml_nd_wrap_t* w = ml_unwrap_nd(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;

    uint32_t* term_offsets = NULL;
    uint32_t* qubits = NULL;
    uint8_t* paulis = NULL;
    double* out_vals = NULL;
    size_t off_len = 0, q_len = 0, p_len = 0, out_len = 0;

    if (!ml_get_typedarray_bytes(env, args[1], napi_uint32_array, (void**)&term_offsets, &off_len) ||
        !ml_get_typedarray_bytes(env, args[2], napi_uint32_array, (void**)&qubits, &q_len) ||
        !ml_get_typedarray_bytes(env, args[3], napi_uint8_array, (void**)&paulis, &p_len) ||
        !ml_get_typedarray_bytes(env, args[4], napi_float64_array, (void**)&out_vals, &out_len) ||
        off_len < 1 || out_len != off_len - 1 || q_len != p_len) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid CSR Pauli batch arrays");
        return NULL;
    }

    size_t num_terms = off_len - 1;
    size_t max_term_len = 0;
    for (size_t t = 0; t < num_terms; ++t) {
        if (term_offsets[t + 1] < term_offsets[t] || term_offsets[t + 1] > q_len) {
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Invalid CSR termOffsets");
            return NULL;
        }
        size_t len = term_offsets[t + 1] - term_offsets[t];
        if (len > max_term_len) max_term_len = len;
    }

    moonlab_nd_flush(w->state);

    size_t* sz_q = max_term_len > 0 ? (size_t*)malloc(max_term_len * sizeof(size_t)) : NULL;
    moonlab_nd_pauli_t* ops = max_term_len > 0 ? (moonlab_nd_pauli_t*)malloc(max_term_len * sizeof(moonlab_nd_pauli_t)) : NULL;
    if (max_term_len > 0 && (!sz_q || !ops)) {
        free(sz_q);
        free(ops);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating K0 Pauli batch arrays");
        return NULL;
    }

    for (size_t t = 0; t < num_terms; ++t) {
        uint32_t start = term_offsets[t];
        uint32_t end = term_offsets[t + 1];
        size_t len = end - start;
        for (size_t k = 0; k < len; ++k) {
            if (qubits[start + k] >= w->num_qubits || paulis[start + k] > 3u) {
                free(sz_q);
                free(ops);
                napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Invalid qubit or Pauli code");
                return NULL;
            }
            sz_q[k] = (size_t)qubits[start + k];
            ops[k] = (moonlab_nd_pauli_t)paulis[start + k];
        }
        double val = 0.0;
        moonlab_nd_status_t st = moonlab_nd_expectation_pauli(w->state, ops, sz_q, len, &val);
        if (st != MOONLAB_ND_OK) {
            free(sz_q);
            free(ops);
            napi_throw_error(env, "MOONLAB_ERR_ND", "moonlab_nd_expectation_pauli failed in batch");
            return NULL;
        }
        out_vals[t] = val;
    }
    free(sz_q);
    free(ops);

    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_nd_norm_sq(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_nd_wrap_t* w = ml_unwrap_nd(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;
    double nsq = 0.0;
    if (moonlab_nd_norm_sq(w->state, &nsq) != MOONLAB_ND_OK) {
        napi_throw_error(env, "MOONLAB_ERR_ND", "moonlab_nd_norm_sq failed");
        return NULL;
    }
    napi_value out = NULL;
    napi_create_double(env, nsq, &out);
    return out;
}

static napi_value napi_nd_inner_product(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Two NonDenseState handles required");
        return NULL;
    }
    ml_nd_wrap_t* wa = ml_unwrap_nd(env, args[0]);
    ml_nd_wrap_t* wb = ml_unwrap_nd(env, args[1]);
    if (!wa || !wb || !ml_guard_check_sync_write(env, &wa->guard) || !ml_guard_check_sync_write(env, &wb->guard)) {
        return NULL;
    }
    double _Complex ip = 0.0;
    if (moonlab_nd_inner_product(wa->state, wb->state, &ip) != MOONLAB_ND_OK) {
        napi_throw_error(env, "MOONLAB_ERR_ND", "moonlab_nd_inner_product failed");
        return NULL;
    }
    return ml_make_complex_obj(env, ip);
}

static napi_value napi_nd_sample_batch(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 3) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, numShots, seed)");
        return NULL;
    }
    ml_nd_wrap_t* w = ml_unwrap_nd(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;
    uint32_t num_shots = 0;
    uint64_t seed = 0;
    if (!ml_get_u32(env, args[1], &num_shots) || !ml_get_u64(env, args[2], &seed)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, numShots, seed)");
        return NULL;
    }
    moonlab_bitvec_t* shots = num_shots > 0 ? (moonlab_bitvec_t*)calloc(num_shots, sizeof(moonlab_bitvec_t)) : NULL;
    if (num_shots > 0 && !shots) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating K0 sample buffer");
        return NULL;
    }
    if (num_shots > 0) {
        moonlab_nd_status_t st = moonlab_nd_sample(w->state, num_shots, seed, shots);
        if (st != MOONLAB_ND_OK) {
            free(shots);
            napi_throw_error(env, "MOONLAB_ERR_ND", "moonlab_nd_sample failed");
            return NULL;
        }
    }
    if (w->num_qubits <= 64u) {
        napi_value ab = NULL;
        void* dst = NULL;
        size_t bytes = (size_t)num_shots * sizeof(uint64_t);
        if (napi_create_arraybuffer(env, bytes, &dst, &ab) != napi_ok || (bytes > 0 && !dst)) {
            free(shots);
            ml_throw_err_if_none(env, "MOONLAB_ERR_OOM", "Failed to allocate K0 sample ArrayBuffer");
            return NULL;
        }
        uint64_t* u64 = (uint64_t*)dst;
        for (uint32_t i = 0; i < num_shots; ++i) u64[i] = shots[i].words[0];
        free(shots);
        napi_value ta = NULL;
        if (napi_create_typedarray(env, napi_biguint64_array, num_shots, ab, 0, &ta) != napi_ok) {
            ml_throw_err_if_none(env, "MOONLAB_ERR_NAPI", "Failed to create BigUint64Array");
            return NULL;
        }
        return ta;
    } else {
        size_t words_per_shot = (w->num_qubits + 63u) / 64u;
        size_t total_words = 0;
        size_t bytes = 0;
        if (!ml_mul_size((size_t)num_shots, words_per_shot, &total_words) ||
            !ml_mul_size(total_words, sizeof(uint64_t), &bytes)) {
            free(shots);
            napi_throw_range_error(env, "MOONLAB_ERR_OOM", "Sample buffer size overflow");
            return NULL;
        }
        napi_value ab = NULL;
        void* dst = NULL;
        if (napi_create_arraybuffer(env, bytes, &dst, &ab) != napi_ok || (bytes > 0 && !dst)) {
            free(shots);
            ml_throw_err_if_none(env, "MOONLAB_ERR_OOM", "Failed to allocate K0 sample ArrayBuffer");
            return NULL;
        }
        uint64_t* u64 = (uint64_t*)dst;
        for (uint32_t i = 0; i < num_shots; ++i) {
            memcpy(&u64[(size_t)i * words_per_shot], shots[i].words, words_per_shot * sizeof(uint64_t));
        }
        free(shots);
        napi_value ta = NULL;
        if (napi_create_typedarray(env, napi_biguint64_array, total_words, ab, 0, &ta) != napi_ok) {
            ml_throw_err_if_none(env, "MOONLAB_ERR_NAPI", "Failed to create BigUint64Array");
            return NULL;
        }
        return ta;
    }
}

static napi_value napi_nd_convert(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, targetRep)");
        return NULL;
    }
    ml_nd_wrap_t* w = ml_unwrap_nd(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;
    uint32_t rep = 0;
    if (!ml_get_u32(env, args[1], &rep) || rep > MOONLAB_STATE_REP_ADAPTIVE) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Invalid target StateRep");
        return NULL;
    }
    if (moonlab_nd_convert(w->state, (moonlab_state_rep_t)rep) != MOONLAB_ND_OK) {
        napi_throw_error(env, "MOONLAB_ERR_ND", "moonlab_nd_convert failed");
        return NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_nd_telemetry(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_nd_wrap_t* w = ml_unwrap_nd(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    moonlab_nd_telemetry_t tel;
    memset(&tel, 0, sizeof(tel));
    if (moonlab_nd_telemetry(w->state, &tel) != MOONLAB_ND_OK) {
        napi_throw_error(env, "MOONLAB_ERR_ND", "moonlab_nd_telemetry failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u32(env, obj, "activeRep", (uint32_t)tel.active_rep);
    ml_set_prop_u64_num(env, obj, "numQubits", tel.num_qubits);
    ml_set_prop_u64_num(env, obj, "activeEntries", tel.active_entries);
    ml_set_prop_u64_num(env, obj, "memoryBytes", tel.memory_bytes);
    ml_set_prop_f64(env, obj, "cumulativeL2Error", tel.cumulative_l2_error);
    ml_set_prop_u64_num(env, obj, "migrationsCount", tel.migrations_count);
    ml_set_prop_u64_num(env, obj, "deferredGatesQueued", tel.deferred_gates_queued);
    ml_set_prop_u64_num(env, obj, "particleCount", tel.particle_count);
    return obj;
}

void ml_init_k0(napi_env env, napi_value exports) {
    napi_property_descriptor desc[] = {
        { "ndCreate", NULL, napi_nd_create, NULL, NULL, NULL, napi_default, NULL },
        { "ndCreateSector", NULL, napi_nd_create_sector, NULL, NULL, NULL, napi_default, NULL },
        { "ndDispose", NULL, napi_nd_dispose, NULL, NULL, NULL, napi_default, NULL },
        { "ndClone", NULL, napi_nd_clone, NULL, NULL, NULL, napi_default, NULL },
        { "ndSetBasis", NULL, napi_nd_set_basis, NULL, NULL, NULL, napi_default, NULL },
        { "ndGetAmplitude", NULL, napi_nd_get_amplitude, NULL, NULL, NULL, napi_default, NULL },
        { "ndApplyGateBatch", NULL, napi_nd_apply_gate_batch, NULL, NULL, NULL, napi_default, NULL },
        { "ndApplyGateBatchAsync", NULL, napi_nd_apply_gate_batch_async, NULL, NULL, NULL, napi_default, NULL },
        { "ndFlush", NULL, napi_nd_flush, NULL, NULL, NULL, napi_default, NULL },
        { "ndExpectationPauli", NULL, napi_nd_expectation_pauli, NULL, NULL, NULL, napi_default, NULL },
        { "ndExpectationPauliBatch", NULL, napi_nd_expectation_pauli_batch, NULL, NULL, NULL, napi_default, NULL },
        { "ndNormSq", NULL, napi_nd_norm_sq, NULL, NULL, NULL, napi_default, NULL },
        { "ndInnerProduct", NULL, napi_nd_inner_product, NULL, NULL, NULL, napi_default, NULL },
        { "ndSampleBatch", NULL, napi_nd_sample_batch, NULL, NULL, NULL, napi_default, NULL },
        { "ndConvert", NULL, napi_nd_convert, NULL, NULL, NULL, napi_default, NULL },
        { "ndTelemetry", NULL, napi_nd_telemetry, NULL, NULL, NULL, napi_default, NULL },
    };
    napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
}
