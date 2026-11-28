#include "napi_helpers.h"
#include "handle_lock.h"
#include "quantum/state.h"
#include "quantum/gates.h"
#include "quantum/measurement.h"
#include "quantum/entanglement.h"
#include "quantum/noise.h"
#include "applications/moonlab_export.h"

#include <math.h>
#include <stdio.h>

typedef struct ml_dense_wrap {
    quantum_state_t* state;
    ml_handle_guard_t guard;
} ml_dense_wrap_t;

static void ml_dense_finalize(napi_env env, void* data, void* hint) {
    (void)env;
    (void)hint;
    ml_dense_wrap_t* w = (ml_dense_wrap_t*)data;
    if (!w) return;
    if (w->state && !w->guard.disposed) {
        quantum_state_destroy(w->state);
        w->state = NULL;
    }
    free(w);
}

static ml_dense_wrap_t* ml_unwrap_dense(napi_env env, napi_value v) {
    ml_dense_wrap_t* w = NULL;
    if (napi_unwrap(env, v, (void**)&w) != napi_ok || !w) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", "Invalid QuantumState native handle");
        return NULL;
    }
    return w;
}

void* ml_dense_get_state(napi_env env, napi_value v, bool for_write) {
    ml_dense_wrap_t* w = ml_unwrap_dense(env, v);
    if (!w) return NULL;
    if (for_write) {
        if (!ml_guard_check_sync_write(env, &w->guard)) return NULL;
    } else {
        if (!ml_guard_check_sync_read(env, &w->guard)) return NULL;
    }
    return w->state;
}

static napi_value ml_create_dense_handle(napi_env env, quantum_state_t* st) {
    ml_dense_wrap_t* w = (ml_dense_wrap_t*)calloc(1, sizeof(ml_dense_wrap_t));
    if (!w) {
        quantum_state_destroy(st);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating dense wrapper");
        return NULL;
    }
    w->state = st;
    ml_guard_init(&w->guard);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    napi_wrap(env, obj, w, ml_dense_finalize, NULL, NULL);
    return obj;
}

static const char* qs_err_str(qs_error_t err) {
    switch (err) {
        case QS_SUCCESS: return "QS_SUCCESS";
        case QS_ERROR_INVALID_QUBIT: return "QS_ERROR_INVALID_QUBIT";
        case QS_ERROR_INVALID_STATE: return "QS_ERROR_INVALID_STATE";
        case QS_ERROR_NOT_NORMALIZED: return "QS_ERROR_NOT_NORMALIZED";
        case QS_ERROR_OUT_OF_MEMORY: return "QS_ERROR_OUT_OF_MEMORY";
        case QS_ERROR_INVALID_DIMENSION: return "QS_ERROR_INVALID_DIMENSION";
        case QS_ERROR_INVALID_PARAM: return "QS_ERROR_INVALID_PARAM";
        case QS_ERROR_NOT_SUPPORTED: return "QS_ERROR_NOT_SUPPORTED";
        case QS_ERROR_DRIVER: return "QS_ERROR_DRIVER";
        default: return "QS_ERROR_UNKNOWN";
    }
}

static int validate_qubit(int32_t q, size_t nq) {
    return q >= 0 && (size_t)q < nq;
}

static bool validate_qubit_subset(const int32_t* qubits, size_t count, size_t nq, bool allow_full) {
    if (!qubits || count == 0u) return false;
    if (allow_full ? (count > nq) : (count >= nq)) return false;
    uint64_t seen = 0ULL;
    for (size_t i = 0; i < count; ++i) {
        int32_t q = qubits[i];
        if (q < 0 || (size_t)q >= nq) return false;
        if ((size_t)q < 64u) {
            uint64_t bit = UINT64_C(1) << (uint32_t)q;
            if (seen & bit) return false;
            seen |= bit;
        } else {
            for (size_t j = 0; j < i; ++j) {
                if (qubits[j] == q) return false;
            }
        }
    }
    return true;
}

static bool validate_batch_ops(
    const ml_batch_gate_op_t* ops, size_t num_ops, size_t nq,
    const int32_t* aux_ints, size_t aux_len, size_t num_cbits,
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
            case ML_BATCH_OP_SDG:
            case ML_BATCH_OP_T:
            case ML_BATCH_OP_TDG:
            case ML_BATCH_OP_PHASE:
            case ML_BATCH_OP_RX:
            case ML_BATCH_OP_RY:
            case ML_BATCH_OP_RZ:
            case ML_BATCH_OP_U3:
                if (!validate_qubit(op->q0, nq)) {
                    snprintf(err_buf, err_buf_len, "Invalid qubit %d at batch op %zu", op->q0, i);
                    return false;
                }
                break;
            case ML_BATCH_OP_CNOT:
            case ML_BATCH_OP_CZ:
            case ML_BATCH_OP_CY:
            case ML_BATCH_OP_SWAP:
            case ML_BATCH_OP_CPHASE:
            case ML_BATCH_OP_CRX:
            case ML_BATCH_OP_CRY:
            case ML_BATCH_OP_CRZ:
            case ML_BATCH_OP_GIVENS:
                if (!validate_qubit(op->q0, nq) || !validate_qubit(op->q1, nq) || op->q0 == op->q1) {
                    snprintf(err_buf, err_buf_len, "Invalid 2Q qubits (%d, %d) at batch op %zu", op->q0, op->q1, i);
                    return false;
                }
                break;
            case ML_BATCH_OP_TOFFOLI:
            case ML_BATCH_OP_FREDKIN:
                if (!validate_qubit(op->q0, nq) || !validate_qubit(op->q1, nq) || !validate_qubit(op->q2, nq) ||
                    op->q0 == op->q1 || op->q0 == op->q2 || op->q1 == op->q2) {
                    snprintf(err_buf, err_buf_len, "Invalid 3Q qubits (%d, %d, %d) at batch op %zu", op->q0, op->q1, op->q2, i);
                    return false;
                }
                break;
            case ML_BATCH_OP_BARRIER:
            case ML_BATCH_OP_RESET:
                break;
            case ML_BATCH_OP_QFT:
            case ML_BATCH_OP_IQFT: {
                int32_t off = op->q0;
                int32_t len = op->q1;
                if (off < 0 || len <= 0 || !aux_ints || (size_t)off + (size_t)len > aux_len) {
                    snprintf(err_buf, err_buf_len, "Invalid QFT/IQFT aux range at batch op %zu", i);
                    return false;
                }
                for (int32_t k = 0; k < len; ++k) {
                    if (!validate_qubit(aux_ints[off + k], nq)) {
                        snprintf(err_buf, err_buf_len, "Invalid QFT qubit at batch op %zu", i);
                        return false;
                    }
                }
                break;
            }
            case ML_BATCH_OP_MCX:
            case ML_BATCH_OP_MCZ: {
                int32_t off = op->q0;
                int32_t len = op->q1;
                int32_t targ = op->q2;
                if (off < 0 || len <= 0 || !aux_ints || (size_t)off + (size_t)len > aux_len || !validate_qubit(targ, nq)) {
                    snprintf(err_buf, err_buf_len, "Invalid MCX/MCZ aux range at batch op %zu", i);
                    return false;
                }
                for (int32_t k = 0; k < len; ++k) {
                    if (!validate_qubit(aux_ints[off + k], nq) || aux_ints[off + k] == targ) {
                        snprintf(err_buf, err_buf_len, "Invalid MCX/MCZ control qubit at batch op %zu", i);
                        return false;
                    }
                }
                break;
            }
            case ML_BATCH_OP_MEASURE:
                if (!validate_qubit(op->q0, nq)) {
                    snprintf(err_buf, err_buf_len, "Invalid MEASURE qubit %d at batch op %zu", op->q0, i);
                    return false;
                }
                if (op->q1 >= 0 && (size_t)op->q1 >= num_cbits) {
                    snprintf(err_buf, err_buf_len, "Invalid MEASURE cbit %d at batch op %zu", op->q1, i);
                    return false;
                }
                break;
            default:
                snprintf(err_buf, err_buf_len, "Unknown batch opcode %u at op %zu", op->op, i);
                return false;
        }
    }
    return true;
}

static qs_error_t execute_batch_ops(
    quantum_state_t* st,
    const ml_batch_gate_op_t* ops, size_t num_ops,
    const int32_t* aux_ints,
    uint8_t* cbits_out, size_t num_cbits,
    uint64_t seed
) {
    uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ULL;
    qs_error_t err = QS_SUCCESS;
    for (size_t i = 0; i < num_ops; ++i) {
        const ml_batch_gate_op_t* op = &ops[i];
        switch (op->op) {
            case ML_BATCH_OP_X: err = gate_pauli_x(st, op->q0); break;
            case ML_BATCH_OP_Y: err = gate_pauli_y(st, op->q0); break;
            case ML_BATCH_OP_Z: err = gate_pauli_z(st, op->q0); break;
            case ML_BATCH_OP_H: err = gate_hadamard(st, op->q0); break;
            case ML_BATCH_OP_S: err = gate_s(st, op->q0); break;
            case ML_BATCH_OP_SDG: err = gate_s_dagger(st, op->q0); break;
            case ML_BATCH_OP_T: err = gate_t(st, op->q0); break;
            case ML_BATCH_OP_TDG: err = gate_t_dagger(st, op->q0); break;
            case ML_BATCH_OP_PHASE: err = gate_phase(st, op->q0, op->p0); break;
            case ML_BATCH_OP_RX: err = gate_rx(st, op->q0, op->p0); break;
            case ML_BATCH_OP_RY: err = gate_ry(st, op->q0, op->p0); break;
            case ML_BATCH_OP_RZ: err = gate_rz(st, op->q0, op->p0); break;
            case ML_BATCH_OP_U3: err = gate_u3(st, op->q0, op->p0, op->p1, op->p2); break;
            case ML_BATCH_OP_CNOT: err = gate_cnot(st, op->q0, op->q1); break;
            case ML_BATCH_OP_CZ: err = gate_cz(st, op->q0, op->q1); break;
            case ML_BATCH_OP_CY: err = gate_cy(st, op->q0, op->q1); break;
            case ML_BATCH_OP_SWAP: err = gate_swap(st, op->q0, op->q1); break;
            case ML_BATCH_OP_CPHASE: err = gate_cphase(st, op->q0, op->q1, op->p0); break;
            case ML_BATCH_OP_CRX: err = gate_crx(st, op->q0, op->q1, op->p0); break;
            case ML_BATCH_OP_CRY: err = gate_cry(st, op->q0, op->q1, op->p0); break;
            case ML_BATCH_OP_CRZ: err = gate_crz(st, op->q0, op->q1, op->p0); break;
            case ML_BATCH_OP_GIVENS: {
                double c = cos(op->p0), sn = sin(op->p0);
                const complex_t u[4][4] = {
                    { 1.0, 0.0, 0.0, 0.0 },
                    { 0.0,   c, -sn, 0.0 },
                    { 0.0,  sn,   c, 0.0 },
                    { 0.0, 0.0, 0.0, 1.0 }
                };
                /* apply_two_qubit_gate(st, a, b, M) indexes |b a> (a is LSB),
                 * whereas moonlab_nd_apply_givens(s, q0, q1, th) indexes |q0 q1> (q1 is LSB).
                 * Passing (op->q1, op->q0) matches moonlab_nd_apply_givens identically. */
                err = apply_two_qubit_gate(st, op->q1, op->q0, u);
                break;
            }
            case ML_BATCH_OP_TOFFOLI: err = gate_toffoli(st, op->q0, op->q1, op->q2); break;
            case ML_BATCH_OP_FREDKIN: err = gate_fredkin(st, op->q0, op->q1, op->q2); break;
            case ML_BATCH_OP_BARRIER: err = QS_SUCCESS; break;
            case ML_BATCH_OP_QFT:
                err = gate_qft(st, &aux_ints[op->q0], (size_t)op->q1);
                break;
            case ML_BATCH_OP_IQFT:
                err = gate_iqft(st, &aux_ints[op->q0], (size_t)op->q1);
                break;
            case ML_BATCH_OP_MCX:
                err = gate_mcx(st, &aux_ints[op->q0], (size_t)op->q1, op->q2);
                break;
            case ML_BATCH_OP_MCZ:
                err = gate_mcz(st, &aux_ints[op->q0], (size_t)op->q1, op->q2);
                break;
            case ML_BATCH_OP_MEASURE: {
                double rv = op->p0;
                if (isnan(rv) || rv < 0.0 || rv >= 1.0) {
                    rv = ml_splitmix64_f64(&rng);
                }
                int outcome = measurement_single_qubit(st, op->q0, rv);
                if (outcome < 0) return QS_ERROR_INVALID_STATE;
                if (cbits_out && op->q1 >= 0 && (size_t)op->q1 < num_cbits) {
                    cbits_out[op->q1] = (uint8_t)outcome;
                }
                err = QS_SUCCESS;
                break;
            }
            case ML_BATCH_OP_RESET:
                quantum_state_reset(st);
                err = QS_SUCCESS;
                break;
            default:
                return QS_ERROR_INVALID_PARAM;
        }
        if (err != QS_SUCCESS) return err;
    }
    return QS_SUCCESS;
}

static void compute_pauli_expectations_dense(
    quantum_state_t* st,
    const uint32_t* term_offsets, size_t num_terms,
    const uint32_t* qubits, const uint8_t* paulis,
    double* out_vals
) {
    quantum_state_sync_to_host(st);
    const size_t dim = st->state_dim;
    const complex_t* amps = st->amplitudes;

    for (size_t t = 0; t < num_terms; ++t) {
        uint64_t x_mask = 0ULL;
        uint64_t z_mask = 0ULL;
        uint32_t y_count = 0u;
        uint32_t start = term_offsets[t];
        uint32_t end = term_offsets[t + 1u];
        for (uint32_t k = start; k < end; ++k) {
            uint64_t bit = UINT64_C(1) << qubits[k];
            uint8_t p = paulis[k];
            if (p == 1u) { /* X */
                x_mask ^= bit;
            } else if (p == 2u) { /* Y */
                x_mask ^= bit;
                z_mask ^= bit;
                y_count++;
            } else if (p == 3u) { /* Z */
                z_mask ^= bit;
            }
        }

        double acc = 0.0;
        if (x_mask == 0ULL) {
            for (size_t idx = 0; idx < dim; ++idx) {
                complex_t a = amps[idx];
                double p = creal(a) * creal(a) + cimag(a) * cimag(a);
                int sign = (__builtin_popcountll((unsigned long long)(idx & z_mask)) & 1) ? -1 : 1;
                acc += sign * p;
            }
        } else {
            complex_t i_pow = 1.0;
            switch (y_count & 3u) {
                case 0: i_pow = 1.0 + 0.0 * I; break;
                case 1: i_pow = 0.0 + 1.0 * I; break;
                case 2: i_pow = -1.0 + 0.0 * I; break;
                case 3: i_pow = 0.0 - 1.0 * I; break;
            }
            for (size_t idx = 0; idx < dim; ++idx) {
                size_t partner = idx ^ (size_t)x_mask;
                if (idx < partner) {
                    complex_t term = conj(amps[partner]) * amps[idx] * i_pow;
                    int sign = (__builtin_popcountll((unsigned long long)(idx & z_mask)) & 1) ? -1 : 1;
                    acc += 2.0 * sign * creal(term);
                }
            }
        }
        out_vals[t] = acc;
    }
}

/* ---- Dense lifecycle ---- */

static napi_value napi_dense_create(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    int32_t nq = 0;
    if (argc < 1 || !ml_get_i32(env, args[0], &nq) || nq < 1 || nq > MOONLAB_MAX_QUBITS) {
        napi_throw_range_error(env, "MOONLAB_ERR_QUBIT", "numQubits must be in [1, MOONLAB_MAX_QUBITS]");
        return NULL;
    }
    quantum_state_t* st = quantum_state_create(nq);
    if (!st) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Failed to allocate dense quantum state");
        return NULL;
    }
    return ml_create_dense_handle(env, st);
}

typedef struct {
    napi_async_work work;
    napi_deferred deferred;
    int32_t num_qubits;
    quantum_state_t* state;
} dense_create_async_ctx_t;

static void dense_create_exec(napi_env env, void* data) {
    (void)env;
    dense_create_async_ctx_t* ctx = (dense_create_async_ctx_t*)data;
    ctx->state = quantum_state_create(ctx->num_qubits);
}

static void dense_create_complete(napi_env env, napi_status status, void* data) {
    dense_create_async_ctx_t* ctx = (dense_create_async_ctx_t*)data;
    if (status != napi_ok || !ctx->state) {
        if (ctx->state) quantum_state_destroy(ctx->state);
        napi_reject_deferred(env, ctx->deferred,
            ml_create_coded_error(env, "MOONLAB_ERR_OOM", "Failed to allocate dense quantum state"));
    } else {
        ml_dense_wrap_t* w = (ml_dense_wrap_t*)calloc(1, sizeof(ml_dense_wrap_t));
        if (!w) {
            quantum_state_destroy(ctx->state);
            napi_reject_deferred(env, ctx->deferred,
                ml_create_coded_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating dense wrapper"));
        } else {
            w->state = ctx->state;
            ml_guard_init(&w->guard);
            napi_value obj = NULL;
            napi_create_object(env, &obj);
            napi_wrap(env, obj, w, ml_dense_finalize, NULL, NULL);
            napi_resolve_deferred(env, ctx->deferred, obj);
        }
    }
    napi_delete_async_work(env, ctx->work);
    free(ctx);
}

static napi_value napi_dense_create_async(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    int32_t nq = 0;
    if (argc < 1 || !ml_get_i32(env, args[0], &nq) || nq < 1 || nq > MOONLAB_MAX_QUBITS) {
        napi_throw_range_error(env, "MOONLAB_ERR_QUBIT", "numQubits must be in [1, MOONLAB_MAX_QUBITS]");
        return NULL;
    }
    dense_create_async_ctx_t* ctx = (dense_create_async_ctx_t*)calloc(1, sizeof(dense_create_async_ctx_t));
    if (!ctx) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating async context");
        return NULL;
    }
    ctx->num_qubits = nq;
    napi_value promise = NULL;
    napi_create_promise(env, &ctx->deferred, &promise);
    napi_value name = NULL;
    napi_create_string_utf8(env, "moonlab.denseCreateAsync", NAPI_AUTO_LENGTH, &name);
    napi_create_async_work(env, NULL, name, dense_create_exec, dense_create_complete, ctx, &ctx->work);
    napi_queue_async_work(env, ctx->work);
    return promise;
}

static napi_value napi_dense_dispose(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w) return NULL;
    if (w->guard.disposed) {
        napi_value undef = NULL;
        napi_get_undefined(env, &undef);
        return undef;
    }
    if (!ml_guard_check_sync_write(env, &w->guard)) return NULL;
    w->guard.disposed = true;
    if (w->state) {
        quantum_state_destroy(w->state);
        w->state = NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_dense_reset(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;
    quantum_state_reset(w->state);
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_dense_clone(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    quantum_state_t* dst = (quantum_state_t*)calloc(1, sizeof(quantum_state_t));
    if (!dst) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory cloning state");
        return NULL;
    }
    qs_error_t err = quantum_state_clone(dst, w->state);
    if (err != QS_SUCCESS) {
        free(dst);
        napi_throw_error(env, qs_err_str(err), "quantum_state_clone failed");
        return NULL;
    }
    return ml_create_dense_handle(env, dst);
}

static napi_value napi_dense_num_qubits(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    napi_value out = NULL;
    napi_create_uint32(env, (uint32_t)w->state->num_qubits, &out);
    return out;
}

static napi_value napi_dense_state_dim(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    napi_value out = NULL;
    napi_create_double(env, (double)w->state->state_dim, &out);
    return out;
}

static napi_value napi_dense_get_amplitude(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, basisIndex)");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    uint64_t idx = 0;
    if (!ml_get_u64(env, args[1], &idx) || idx >= w->state->state_dim) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Basis index out of bounds");
        return NULL;
    }
    quantum_state_sync_to_host(w->state);
    complex_t amp = quantum_state_get_amplitude(w->state, idx);
    return ml_make_complex_obj(env, amp);
}

static napi_value napi_dense_get_probability(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, basisIndex)");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    uint64_t idx = 0;
    if (!ml_get_u64(env, args[1], &idx) || idx >= w->state->state_dim) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Basis index out of bounds");
        return NULL;
    }
    quantum_state_sync_to_host(w->state);
    double prob = quantum_state_get_probability(w->state, idx);
    napi_value out = NULL;
    napi_create_double(env, prob, &out);
    return out;
}

static napi_value napi_dense_get_amplitudes_slice(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 3) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, offset, count)");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    uint64_t offset = 0, count = 0;
    if (!ml_get_u64(env, args[1], &offset) || !ml_get_u64(env, args[2], &count)) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", "offset and count required");
        return NULL;
    }
    if (offset > w->state->state_dim || count > w->state->state_dim - offset) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Slice range exceeds stateDim");
        return NULL;
    }
    if (count > (UINT64_C(1) << 26)) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Slice count exceeds 2^26 safe V8 limit");
        return NULL;
    }
    quantum_state_sync_to_host(w->state);
    return ml_make_f64_array(env, (const double*)(w->state->amplitudes + offset), (size_t)(count * 2u));
}

static napi_value napi_dense_set_amplitudes(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, Float64Array)");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;
    void* data = NULL;
    size_t len = 0;
    if (!ml_get_typedarray_bytes(env, args[1], napi_float64_array, &data, &len)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Float64Array required");
        return NULL;
    }
    if (len != w->state->state_dim * 2u) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Amplitudes array length must equal 2 * stateDim");
        return NULL;
    }
    if (w->state->amplitudes) {
        memcpy(w->state->amplitudes, data, w->state->state_dim * sizeof(complex_t));
        quantum_state_sync_from_host(w->state);
    } else {
        qs_error_t err = quantum_state_from_amplitudes(w->state, (const complex_t*)data, w->state->state_dim);
        if (err != QS_SUCCESS) {
            napi_throw_error(env, qs_err_str(err), "quantum_state_from_amplitudes failed");
            return NULL;
        }
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_dense_get_probabilities(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    if (w->state->num_qubits > 26u) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Full probability distribution disabled above 26 qubits; use getProbability(idx)");
        return NULL;
    }
    quantum_state_sync_to_host(w->state);
    napi_value ab = NULL;
    void* dst = NULL;
    size_t bytes = w->state->state_dim * sizeof(double);
    if (napi_create_arraybuffer(env, bytes, &dst, &ab) != napi_ok || (bytes > 0 && !dst)) {
        ml_throw_err_if_none(env, "MOONLAB_ERR_OOM", "Failed to allocate probability buffer");
        return NULL;
    }
    measurement_probability_distribution(w->state, (double*)dst);
    napi_value ta = NULL;
    if (napi_create_typedarray(env, napi_float64_array, w->state->state_dim, ab, 0, &ta) != napi_ok) {
        ml_throw_err_if_none(env, "MOONLAB_ERR_NAPI", "Failed to create probability Float64Array");
        return NULL;
    }
    return ta;
}

/* ---- Batched gate & circuit execution (sync + async) ---- */

static napi_value napi_dense_apply_gate_batch(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, opsUint8, auxInts?, cbitsOut?, seed?)");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;

    void* ops_data = NULL;
    size_t ops_bytes = 0;
    if (!ml_get_typedarray_bytes(env, args[1], napi_uint8_array, &ops_data, &ops_bytes) ||
        (ops_bytes % sizeof(ml_batch_gate_op_t)) != 0u) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "ops must be a Uint8Array with byteLength % 32 == 0");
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

    uint8_t* cbits_out = NULL;
    size_t num_cbits = 0;
    if (argc >= 4 && !ml_is_null_or_undefined(env, args[3])) {
        if (!ml_get_typedarray_bytes(env, args[3], napi_uint8_array, (void**)&cbits_out, &num_cbits)) {
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "cbitsOut must be Uint8Array");
            return NULL;
        }
    }

    uint64_t seed = 0;
    if (argc >= 5 && !ml_is_null_or_undefined(env, args[4])) {
        ml_get_u64(env, args[4], &seed);
    }

    const ml_batch_gate_op_t* ops = (const ml_batch_gate_op_t*)ops_data;
    size_t num_ops = ops_bytes / sizeof(ml_batch_gate_op_t);
    char err_buf[256];
    if (!validate_batch_ops(ops, num_ops, w->state->num_qubits, aux_ints, aux_len, num_cbits, err_buf, sizeof(err_buf))) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", err_buf);
        return NULL;
    }

    qs_error_t err = execute_batch_ops(w->state, ops, num_ops, aux_ints, cbits_out, num_cbits, seed);
    if (err != QS_SUCCESS) {
        napi_throw_error(env, qs_err_str(err), "Gate batch execution failed");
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
    ml_dense_wrap_t* wrap;
    ml_batch_gate_op_t* ops;
    size_t num_ops;
    int32_t* aux_ints;
    size_t aux_len;
    uint8_t* cbits_copy;
    size_t num_cbits;
    napi_ref cbits_ref;
    uint64_t seed;
    qs_error_t result;
} dense_batch_async_ctx_t;

static void dense_batch_exec(napi_env env, void* data) {
    (void)env;
    dense_batch_async_ctx_t* ctx = (dense_batch_async_ctx_t*)data;
    ctx->result = execute_batch_ops(
        ctx->wrap->state, ctx->ops, ctx->num_ops,
        ctx->aux_ints, ctx->cbits_copy, ctx->num_cbits, ctx->seed);
}

static void dense_batch_complete(napi_env env, napi_status status, void* data) {
    dense_batch_async_ctx_t* ctx = (dense_batch_async_ctx_t*)data;
    bool detached_cbits = false;
    if (status == napi_ok && ctx->result == QS_SUCCESS &&
        ctx->cbits_copy && ctx->cbits_ref && ctx->num_cbits > 0) {
        napi_value ta_val = NULL;
        napi_typedarray_type ta_type = napi_int8_array;
        size_t ta_len = 0;
        void* ta_data = NULL;
        if (napi_get_reference_value(env, ctx->cbits_ref, &ta_val) == napi_ok && ta_val &&
            napi_get_typedarray_info(env, ta_val, &ta_type, &ta_len, &ta_data, NULL, NULL) == napi_ok &&
            ta_type == napi_uint8_array && ta_data != NULL && ta_len >= ctx->num_cbits) {
            memcpy(ta_data, ctx->cbits_copy, ctx->num_cbits);
        } else {
            detached_cbits = true;
        }
    }
    if (ctx->cbits_ref) napi_delete_reference(env, ctx->cbits_ref);
    ml_guard_end_async_write(env, &ctx->wrap->guard, ctx->handle_ref);

    if (status != napi_ok || ctx->result != QS_SUCCESS || detached_cbits) {
        const char* code = detached_cbits
            ? "MOONLAB_ERR_DETACHED"
            : ((status != napi_ok) ? "MOONLAB_ERR_ASYNC" : qs_err_str(ctx->result));
        const char* msg = detached_cbits
            ? "cbitsOut ArrayBuffer was detached during async execution"
            : "Async gate batch execution failed";
        napi_reject_deferred(env, ctx->deferred, ml_create_coded_error(env, code, msg));
    } else {
        napi_value undef = NULL;
        napi_get_undefined(env, &undef);
        napi_resolve_deferred(env, ctx->deferred, undef);
    }

    free(ctx->ops);
    free(ctx->aux_ints);
    free(ctx->cbits_copy);
    napi_delete_async_work(env, ctx->work);
    free(ctx);
}

static napi_value napi_dense_apply_gate_batch_async(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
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
        napi_reject_deferred(env, def, ml_create_coded_error(env, "MOONLAB_ERR_ARG", "Invalid ops Uint8Array"));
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

    uint8_t* cbits_js = NULL;
    size_t num_cbits = 0;
    if (argc >= 4 && !ml_is_null_or_undefined(env, args[3])) {
        if (!ml_get_typedarray_bytes(env, args[3], napi_uint8_array, (void**)&cbits_js, &num_cbits)) {
            ml_guard_end_async_write(env, &w->guard, handle_ref);
            napi_deferred def;
            napi_value p;
            napi_create_promise(env, &def, &p);
            napi_reject_deferred(env, def, ml_create_coded_error(env, "MOONLAB_ERR_ARG", "Invalid cbitsOut"));
            return p;
        }
    }

    uint64_t seed = 0;
    if (argc >= 5 && !ml_is_null_or_undefined(env, args[4])) {
        ml_get_u64(env, args[4], &seed);
    }

    size_t num_ops = ops_bytes / sizeof(ml_batch_gate_op_t);
    char err_buf[256];
    if (!validate_batch_ops((const ml_batch_gate_op_t*)ops_data, num_ops, w->state->num_qubits,
                            aux_src, aux_len, num_cbits, err_buf, sizeof(err_buf))) {
        ml_guard_end_async_write(env, &w->guard, handle_ref);
        napi_deferred def;
        napi_value p;
        napi_create_promise(env, &def, &p);
        napi_reject_deferred(env, def, ml_create_coded_error(env, "MOONLAB_ERR_ARG", err_buf));
        return p;
    }

    dense_batch_async_ctx_t* ctx = (dense_batch_async_ctx_t*)calloc(1, sizeof(dense_batch_async_ctx_t));
    if (!ctx) {
        ml_guard_end_async_write(env, &w->guard, handle_ref);
        napi_deferred def;
        napi_value p;
        napi_create_promise(env, &def, &p);
        napi_reject_deferred(env, def, ml_create_coded_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating async batch context"));
        return p;
    }
    ctx->wrap = w;
    ctx->handle_ref = handle_ref;
    ctx->num_ops = num_ops;
    ctx->aux_len = aux_len;
    ctx->num_cbits = num_cbits;
    ctx->seed = seed;
    ctx->result = QS_ERROR_INVALID_STATE;
    if (ops_bytes > 0) {
        ctx->ops = (ml_batch_gate_op_t*)malloc(ops_bytes);
        if (!ctx->ops) {
            free(ctx);
            ml_guard_end_async_write(env, &w->guard, handle_ref);
            napi_deferred def;
            napi_value p;
            napi_create_promise(env, &def, &p);
            napi_reject_deferred(env, def, ml_create_coded_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating async ops"));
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
            napi_reject_deferred(env, def, ml_create_coded_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating async auxInts"));
            return p;
        }
        memcpy(ctx->aux_ints, aux_src, aux_len * sizeof(int32_t));
    }
    if (num_cbits > 0 && cbits_js) {
        ctx->cbits_copy = (uint8_t*)calloc(num_cbits, 1);
        if (!ctx->cbits_copy) {
            free(ctx->aux_ints);
            free(ctx->ops);
            free(ctx);
            ml_guard_end_async_write(env, &w->guard, handle_ref);
            napi_deferred def;
            napi_value p;
            napi_create_promise(env, &def, &p);
            napi_reject_deferred(env, def, ml_create_coded_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating async cbits"));
            return p;
        }
        napi_create_reference(env, args[3], 1, &ctx->cbits_ref);
    }

    napi_value promise = NULL;
    napi_create_promise(env, &ctx->deferred, &promise);
    napi_value name = NULL;
    napi_create_string_utf8(env, "moonlab.denseApplyGateBatchAsync", NAPI_AUTO_LENGTH, &name);
    napi_create_async_work(env, NULL, name, dense_batch_exec, dense_batch_complete, ctx, &ctx->work);
    napi_queue_async_work(env, ctx->work);
    return promise;
}

/* ---- Batched Pauli Expectation (sync + async) ---- */

static napi_value napi_dense_expectation_pauli_batch(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 5) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, Uint32Array, Uint32Array, Uint8Array, Float64Array)");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;

    uint32_t* term_offsets = NULL;
    uint32_t* qubits = NULL;
    uint8_t* paulis = NULL;
    double* out_vals = NULL;
    size_t off_len = 0, q_len = 0, p_len = 0, out_len = 0;

    if (!ml_get_typedarray_bytes(env, args[1], napi_uint32_array, (void**)&term_offsets, &off_len) ||
        !ml_get_typedarray_bytes(env, args[2], napi_uint32_array, (void**)&qubits, &q_len) ||
        !ml_get_typedarray_bytes(env, args[3], napi_uint8_array, (void**)&paulis, &p_len) ||
        !ml_get_typedarray_bytes(env, args[4], napi_float64_array, (void**)&out_vals, &out_len)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, Uint32Array, Uint32Array, Uint8Array, Float64Array)");
        return NULL;
    }

    if (off_len < 1 || out_len != off_len - 1 || q_len != p_len) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Mismatched CSR Pauli batch array lengths");
        return NULL;
    }

    size_t num_terms = off_len - 1;
    for (size_t t = 0; t <= num_terms; ++t) {
        if (term_offsets[t] > q_len || (t > 0 && term_offsets[t] < term_offsets[t - 1])) {
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Invalid CSR termOffsets");
            return NULL;
        }
    }
    for (size_t k = 0; k < q_len; ++k) {
        if (qubits[k] >= w->state->num_qubits || paulis[k] > 3u) {
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Invalid qubit or Pauli code in batch");
            return NULL;
        }
    }

    compute_pauli_expectations_dense(w->state, term_offsets, num_terms, qubits, paulis, out_vals);

    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

typedef struct {
    napi_async_work work;
    napi_deferred deferred;
    napi_ref handle_ref;
    napi_ref out_ref;
    ml_dense_wrap_t* wrap;
    uint32_t* term_offsets;
    uint32_t* qubits;
    uint8_t* paulis;
    size_t num_terms;
    double* out_copy;
} dense_exp_async_ctx_t;

static void dense_exp_exec(napi_env env, void* data) {
    (void)env;
    dense_exp_async_ctx_t* ctx = (dense_exp_async_ctx_t*)data;
    compute_pauli_expectations_dense(
        ctx->wrap->state, ctx->term_offsets, ctx->num_terms,
        ctx->qubits, ctx->paulis, ctx->out_copy);
}

static void dense_exp_complete(napi_env env, napi_status status, void* data) {
    dense_exp_async_ctx_t* ctx = (dense_exp_async_ctx_t*)data;
    bool detached_out = false;
    if (status == napi_ok && ctx->out_ref && ctx->out_copy && ctx->num_terms > 0) {
        napi_value ta_val = NULL;
        napi_typedarray_type ta_type = napi_int8_array;
        size_t ta_len = 0;
        void* ta_data = NULL;
        if (napi_get_reference_value(env, ctx->out_ref, &ta_val) == napi_ok && ta_val &&
            napi_get_typedarray_info(env, ta_val, &ta_type, &ta_len, &ta_data, NULL, NULL) == napi_ok &&
            ta_type == napi_float64_array && ta_data != NULL && ta_len >= ctx->num_terms) {
            memcpy(ta_data, ctx->out_copy, ctx->num_terms * sizeof(double));
        } else {
            detached_out = true;
        }
    }
    if (ctx->out_ref) napi_delete_reference(env, ctx->out_ref);
    ml_guard_end_async_read(env, &ctx->wrap->guard, ctx->handle_ref);
    if (status != napi_ok || detached_out) {
        const char* code = detached_out ? "MOONLAB_ERR_DETACHED" : "MOONLAB_ERR_ASYNC";
        const char* msg = detached_out
            ? "Output Float64Array ArrayBuffer was detached during async execution"
            : "Async expectationPauliBatch failed";
        napi_reject_deferred(env, ctx->deferred, ml_create_coded_error(env, code, msg));
    } else {
        napi_value undef = NULL;
        napi_get_undefined(env, &undef);
        napi_resolve_deferred(env, ctx->deferred, undef);
    }
    free(ctx->term_offsets);
    free(ctx->qubits);
    free(ctx->paulis);
    free(ctx->out_copy);
    napi_delete_async_work(env, ctx->work);
    free(ctx);
}

static napi_value napi_dense_expectation_pauli_batch_async(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w) return NULL;

    napi_ref handle_ref = NULL;
    napi_value rejected = NULL;
    if (!ml_guard_begin_async_read(env, &w->guard, args[0], &handle_ref, &rejected)) {
        return rejected;
    }

    uint32_t* term_offsets = NULL;
    uint32_t* qubits = NULL;
    uint8_t* paulis = NULL;
    double* out_vals = NULL;
    size_t off_len = 0, q_len = 0, p_len = 0, out_len = 0;

    if (argc < 5 ||
        !ml_get_typedarray_bytes(env, args[1], napi_uint32_array, (void**)&term_offsets, &off_len) ||
        !ml_get_typedarray_bytes(env, args[2], napi_uint32_array, (void**)&qubits, &q_len) ||
        !ml_get_typedarray_bytes(env, args[3], napi_uint8_array, (void**)&paulis, &p_len) ||
        !ml_get_typedarray_bytes(env, args[4], napi_float64_array, (void**)&out_vals, &out_len) ||
        off_len < 1 || out_len != off_len - 1 || q_len != p_len) {
        ml_guard_end_async_read(env, &w->guard, handle_ref);
        napi_deferred def;
        napi_value p;
        napi_create_promise(env, &def, &p);
        napi_reject_deferred(env, def, ml_create_coded_error(env, "MOONLAB_ERR_ARG", "Invalid CSR Pauli batch arrays"));
        return p;
    }

    size_t num_terms = off_len - 1;
    for (size_t t = 0; t <= num_terms; ++t) {
        if (term_offsets[t] > q_len || (t > 0 && term_offsets[t] < term_offsets[t - 1])) {
            ml_guard_end_async_read(env, &w->guard, handle_ref);
            napi_deferred def;
            napi_value p;
            napi_create_promise(env, &def, &p);
            napi_reject_deferred(env, def, ml_create_coded_error(env, "MOONLAB_ERR_ARG", "Invalid CSR termOffsets"));
            return p;
        }
    }
    for (size_t k = 0; k < q_len; ++k) {
        if (qubits[k] >= w->state->num_qubits || paulis[k] > 3u) {
            ml_guard_end_async_read(env, &w->guard, handle_ref);
            napi_deferred def;
            napi_value p;
            napi_create_promise(env, &def, &p);
            napi_reject_deferred(env, def, ml_create_coded_error(env, "MOONLAB_ERR_ARG", "Invalid qubit or Pauli code"));
            return p;
        }
    }

    dense_exp_async_ctx_t* ctx = (dense_exp_async_ctx_t*)calloc(1, sizeof(dense_exp_async_ctx_t));
    if (!ctx) {
        ml_guard_end_async_read(env, &w->guard, handle_ref);
        napi_deferred def;
        napi_value p;
        napi_create_promise(env, &def, &p);
        napi_reject_deferred(env, def, ml_create_coded_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating async expectation context"));
        return p;
    }
    ctx->wrap = w;
    ctx->handle_ref = handle_ref;
    ctx->num_terms = num_terms;
    ctx->term_offsets = (uint32_t*)malloc(off_len * sizeof(uint32_t));
    if (!ctx->term_offsets) {
        free(ctx);
        ml_guard_end_async_read(env, &w->guard, handle_ref);
        napi_deferred def;
        napi_value p;
        napi_create_promise(env, &def, &p);
        napi_reject_deferred(env, def, ml_create_coded_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating async termOffsets"));
        return p;
    }
    memcpy(ctx->term_offsets, term_offsets, off_len * sizeof(uint32_t));
    if (q_len > 0) {
        ctx->qubits = (uint32_t*)malloc(q_len * sizeof(uint32_t));
        ctx->paulis = (uint8_t*)malloc(q_len);
        if (!ctx->qubits || !ctx->paulis) {
            free(ctx->qubits);
            free(ctx->paulis);
            free(ctx->term_offsets);
            free(ctx);
            ml_guard_end_async_read(env, &w->guard, handle_ref);
            napi_deferred def;
            napi_value p;
            napi_create_promise(env, &def, &p);
            napi_reject_deferred(env, def, ml_create_coded_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating async Pauli arrays"));
            return p;
        }
        memcpy(ctx->qubits, qubits, q_len * sizeof(uint32_t));
        memcpy(ctx->paulis, paulis, q_len);
    }
    if (num_terms > 0) {
        ctx->out_copy = (double*)calloc(num_terms, sizeof(double));
        if (!ctx->out_copy) {
            free(ctx->qubits);
            free(ctx->paulis);
            free(ctx->term_offsets);
            free(ctx);
            ml_guard_end_async_read(env, &w->guard, handle_ref);
            napi_deferred def;
            napi_value p;
            napi_create_promise(env, &def, &p);
            napi_reject_deferred(env, def, ml_create_coded_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating async output buffer"));
            return p;
        }
        napi_create_reference(env, args[4], 1, &ctx->out_ref);
    }

    napi_value promise = NULL;
    napi_create_promise(env, &ctx->deferred, &promise);
    napi_value name = NULL;
    napi_create_string_utf8(env, "moonlab.denseExpectationPauliBatchAsync", NAPI_AUTO_LENGTH, &name);
    napi_create_async_work(env, NULL, name, dense_exp_exec, dense_exp_complete, ctx, &ctx->work);
    napi_queue_async_work(env, ctx->work);
    return promise;
}

/* ---- Batched Sampling ---- */

static napi_value napi_dense_sample_batch(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 5) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, numShots <= 2^31-1, seed, randomValuesOrNull, outBigUint64)");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;

    uint32_t num_shots = 0;
    uint64_t seed = 0;
    if (!ml_get_u32(env, args[1], &num_shots) || num_shots > (uint32_t)INT32_MAX ||
        !ml_get_u64(env, args[2], &seed)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, numShots <= 2^31-1, seed, randomValuesOrNull, outBigUint64)");
        return NULL;
    }

    uint64_t* out_ptr = NULL;
    size_t out_len = 0;
    if (!ml_get_typedarray_bytes(env, args[4], napi_biguint64_array, (void**)&out_ptr, &out_len) ||
        out_len < num_shots) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "out must be BigUint64Array of length >= numShots");
        return NULL;
    }

    if (num_shots == 0) {
        napi_value undef = NULL;
        napi_get_undefined(env, &undef);
        return undef;
    }

    double* temp_rng = NULL;
    const double* rng_ptr = NULL;
    if (!ml_is_null_or_undefined(env, args[3])) {
        size_t rlen = 0;
        if (!ml_get_typedarray_bytes(env, args[3], napi_float64_array, (void**)&rng_ptr, &rlen) ||
            rlen < num_shots) {
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "randomValues must be Float64Array of length >= numShots");
            return NULL;
        }
    } else {
        temp_rng = (double*)malloc((size_t)num_shots * sizeof(double));
        if (!temp_rng) {
            napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating RNG buffer");
            return NULL;
        }
        if (seed == 0ULL) {
            uint64_t raw_seed = 0ULL;
            if (moonlab_qrng_bytes((uint8_t*)&raw_seed, sizeof(raw_seed)) != 0 || raw_seed == 0ULL) {
                raw_seed = 0x517CC1B727220A95ULL;
            }
            seed = raw_seed;
        }
        uint64_t s = seed;
        for (uint32_t i = 0; i < num_shots; ++i) {
            temp_rng[i] = ml_splitmix64_f64(&s);
        }
        rng_ptr = temp_rng;
    }

    quantum_state_sync_to_host(w->state);
    measurement_sample(w->state, out_ptr, (int)num_shots, rng_ptr);
    free(temp_rng);

    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

/* ---- Scalar expectations, measurements, properties, entanglement, noise ---- */

static napi_value napi_dense_expectation_z(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, qubit)");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    int32_t q = 0;
    if (!ml_get_i32(env, args[1], &q) || !validate_qubit(q, w->state->num_qubits)) {
        napi_throw_range_error(env, "MOONLAB_ERR_QUBIT", "Invalid qubit index");
        return NULL;
    }
    quantum_state_sync_to_host(w->state);
    napi_value out = NULL;
    napi_create_double(env, measurement_expectation_z(w->state, q), &out);
    return out;
}

static napi_value napi_dense_expectation_x(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, qubit)");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    int32_t q = 0;
    if (!ml_get_i32(env, args[1], &q) || !validate_qubit(q, w->state->num_qubits)) {
        napi_throw_range_error(env, "MOONLAB_ERR_QUBIT", "Invalid qubit index");
        return NULL;
    }
    quantum_state_sync_to_host(w->state);
    napi_value out = NULL;
    napi_create_double(env, measurement_expectation_x(w->state, q), &out);
    return out;
}

static napi_value napi_dense_expectation_y(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, qubit)");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    int32_t q = 0;
    if (!ml_get_i32(env, args[1], &q) || !validate_qubit(q, w->state->num_qubits)) {
        napi_throw_range_error(env, "MOONLAB_ERR_QUBIT", "Invalid qubit index");
        return NULL;
    }
    quantum_state_sync_to_host(w->state);
    napi_value out = NULL;
    napi_create_double(env, measurement_expectation_y(w->state, q), &out);
    return out;
}

static napi_value napi_dense_correlation_zz(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 3) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, q1, q2)");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    int32_t q1 = 0, q2 = 0;
    if (!ml_get_i32(env, args[1], &q1) || !ml_get_i32(env, args[2], &q2) ||
        !validate_qubit(q1, w->state->num_qubits) || !validate_qubit(q2, w->state->num_qubits)) {
        napi_throw_range_error(env, "MOONLAB_ERR_QUBIT", "Invalid qubit index");
        return NULL;
    }
    quantum_state_sync_to_host(w->state);
    napi_value out = NULL;
    napi_create_double(env, measurement_correlation_zz(w->state, q1, q2), &out);
    return out;
}

static napi_value napi_dense_measure_qubit(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, qubit, randomValue?)");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;
    int32_t q = 0;
    if (!ml_get_i32(env, args[1], &q) || !validate_qubit(q, w->state->num_qubits)) {
        napi_throw_range_error(env, "MOONLAB_ERR_QUBIT", "Invalid qubit index");
        return NULL;
    }
    double rv = -1.0;
    if (argc >= 3 && !ml_is_null_or_undefined(env, args[2])) {
        if (!ml_get_f64(env, args[2], &rv)) {
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "randomValue must be a number");
            return NULL;
        }
        if (isnan(rv)) {
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "randomValue must not be NaN");
            return NULL;
        }
    }
    if (isnan(rv) || rv < 0.0 || rv >= 1.0) {
        uint64_t r = 0;
        if (moonlab_qrng_bytes((uint8_t*)&r, sizeof(r)) != 0) r = 0x123456789ABCDEF0ULL;
        rv = (double)(r >> 11) * (1.0 / 9007199254740992.0);
    }
    int outcome = measurement_single_qubit(w->state, q, rv);
    if (outcome < 0) {
        napi_throw_error(env, "MOONLAB_ERR_STATE", "measurement_single_qubit failed");
        return NULL;
    }
    napi_value out = NULL;
    napi_create_int32(env, outcome, &out);
    return out;
}

static napi_value napi_dense_measure_all(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;
    double rv = -1.0;
    if (argc >= 2 && !ml_is_null_or_undefined(env, args[1])) {
        if (!ml_get_f64(env, args[1], &rv)) {
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "randomValue must be a number");
            return NULL;
        }
        if (isnan(rv)) {
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "randomValue must not be NaN");
            return NULL;
        }
    }
    if (isnan(rv) || rv < 0.0 || rv >= 1.0) {
        uint64_t r = 0;
        if (moonlab_qrng_bytes((uint8_t*)&r, sizeof(r)) != 0) r = 0xFEDCBA9876543210ULL;
        rv = (double)(r >> 11) * (1.0 / 9007199254740992.0);
    }
    uint64_t outcome = measurement_all_qubits(w->state, rv);
    napi_value out = NULL;
    napi_create_bigint_uint64(env, outcome, &out);
    return out;
}

static napi_value napi_dense_fidelity(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Two QuantumState handles required");
        return NULL;
    }
    ml_dense_wrap_t* w1 = ml_unwrap_dense(env, args[0]);
    ml_dense_wrap_t* w2 = ml_unwrap_dense(env, args[1]);
    if (!w1 || !w2 || !ml_guard_check_sync_read(env, &w1->guard) || !ml_guard_check_sync_read(env, &w2->guard)) {
        return NULL;
    }
    quantum_state_sync_to_host(w1->state);
    quantum_state_sync_to_host(w2->state);
    napi_value out = NULL;
    napi_create_double(env, quantum_state_fidelity(w1->state, w2->state), &out);
    return out;
}

static napi_value napi_dense_purity(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    quantum_state_sync_to_host(w->state);
    napi_value out = NULL;
    napi_create_double(env, quantum_state_purity(w->state), &out);
    return out;
}

static napi_value napi_dense_entropy(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    quantum_state_sync_to_host(w->state);
    napi_value out = NULL;
    napi_create_double(env, quantum_state_entropy(w->state), &out);
    return out;
}

static napi_value napi_dense_entanglement_entropy(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, subsystemQubits Int32Array)");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    int32_t* sub = NULL;
    size_t sub_len = 0;
    if (!ml_get_typedarray_bytes(env, args[1], napi_int32_array, (void**)&sub, &sub_len)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "subsystemQubits Int32Array required");
        return NULL;
    }
    if (!validate_qubit_subset(sub, sub_len, w->state->num_qubits, false)) {
        napi_throw_range_error(env, "MOONLAB_ERR_QUBIT", "subsystemQubits must be non-empty, unique, in [0, numQubits), and < numQubits");
        return NULL;
    }
    quantum_state_sync_to_host(w->state);
    double s = quantum_state_entanglement_entropy(w->state, sub, sub_len);
    napi_value out = NULL;
    napi_create_double(env, s, &out);
    return out;
}

static napi_value napi_dense_concurrence(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    quantum_state_sync_to_host(w->state);
    napi_value out = NULL;
    napi_create_double(env, entanglement_concurrence_2qubit(w->state), &out);
    return out;
}

static napi_value napi_dense_negativity(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    quantum_state_sync_to_host(w->state);
    napi_value out = NULL;
    napi_create_double(env, entanglement_negativity_2qubit(w->state), &out);
    return out;
}

static napi_value napi_dense_mutual_information(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 3) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, qubitsA, qubitsB)");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    int32_t* qa = NULL;
    int32_t* qb = NULL;
    size_t na = 0, nb = 0;
    if (!ml_get_typedarray_bytes(env, args[1], napi_int32_array, (void**)&qa, &na) ||
        !ml_get_typedarray_bytes(env, args[2], napi_int32_array, (void**)&qb, &nb)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected Int32Array for qubitsA and qubitsB");
        return NULL;
    }
    size_t nq = w->state->num_qubits;
    if (!validate_qubit_subset(qa, na, nq, false) ||
        !validate_qubit_subset(qb, nb, nq, false) ||
        na + nb > nq) {
        napi_throw_range_error(env, "MOONLAB_ERR_QUBIT", "Invalid qubitsA or qubitsB partition");
        return NULL;
    }
    for (size_t i = 0; i < na; ++i) {
        for (size_t j = 0; j < nb; ++j) {
            if (qa[i] == qb[j]) {
                napi_throw_range_error(env, "MOONLAB_ERR_QUBIT", "qubitsA and qubitsB must be disjoint");
                return NULL;
            }
        }
    }
    quantum_state_sync_to_host(w->state);
    double mi = entanglement_mutual_information(w->state, qa, (int)na, qb, (int)nb);
    napi_value out = NULL;
    napi_create_double(env, mi, &out);
    return out;
}

static napi_value napi_dense_schmidt_rank(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, partitionA Int32Array, tolerance?)");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    int32_t* qa = NULL;
    size_t na = 0;
    double tol = 1e-12;
    if (!ml_get_typedarray_bytes(env, args[1], napi_int32_array, (void**)&qa, &na)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "partitionA Int32Array required");
        return NULL;
    }
    if (!validate_qubit_subset(qa, na, w->state->num_qubits, false)) {
        napi_throw_range_error(env, "MOONLAB_ERR_QUBIT", "partitionA must be non-empty, unique, in [0, numQubits), and < numQubits");
        return NULL;
    }
    if (argc >= 3 && !ml_is_null_or_undefined(env, args[2])) {
        if (!ml_get_f64(env, args[2], &tol)) {
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "tolerance must be a number");
            return NULL;
        }
        if (isnan(tol) || tol < 0.0) {
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "tolerance must be >= 0");
            return NULL;
        }
    }
    quantum_state_sync_to_host(w->state);
    int r = entanglement_schmidt_rank(w->state, qa, (int)na, tol);
    if (r < 0) {
        napi_throw_error(env, "MOONLAB_ERR_STATE", "entanglement_schmidt_rank failed");
        return NULL;
    }
    napi_value out = NULL;
    napi_create_int32(env, r, &out);
    return out;
}

static napi_value napi_dense_apply_noise(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 5) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, channelKind, qubit, param, randomValue)");
        return NULL;
    }
    ml_dense_wrap_t* w = ml_unwrap_dense(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;
    int32_t kind = 0, q = 0;
    double param = 0.0, rv = 0.0;
    if (!ml_get_i32(env, args[1], &kind) || !ml_get_i32(env, args[2], &q) ||
        !ml_get_f64(env, args[3], &param) || !ml_get_f64(env, args[4], &rv)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, channelKind, qubit, param, randomValue)");
        return NULL;
    }
    if (!validate_qubit(q, w->state->num_qubits)) {
        napi_throw_range_error(env, "MOONLAB_ERR_QUBIT", "Invalid qubit index");
        return NULL;
    }
    switch (kind) {
        case NOISE_CHANNEL_DEPOLARIZING: noise_depolarizing_single(w->state, q, param, rv); break;
        case NOISE_CHANNEL_AMPLITUDE_DAMPING: noise_amplitude_damping(w->state, q, param, rv); break;
        case NOISE_CHANNEL_PHASE_DAMPING: noise_phase_damping(w->state, q, param, rv); break;
        case NOISE_CHANNEL_BIT_FLIP: noise_bit_flip(w->state, q, param, rv); break;
        case NOISE_CHANNEL_PHASE_FLIP: noise_phase_flip(w->state, q, param, rv); break;
        case NOISE_CHANNEL_BIT_PHASE_FLIP: noise_bit_phase_flip(w->state, q, param, rv); break;
        default:
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Unknown noise channel kind");
            return NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_dense_noise_kraus_dev(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    int32_t kind = 0;
    double param = 0.0;
    if (argc < 2 || !ml_get_i32(env, args[0], &kind) || !ml_get_f64(env, args[1], &param)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (channelKind, param)");
        return NULL;
    }
    double dev = noise_kraus_completeness_deviation((noise_channel_id_t)kind, param);
    napi_value out = NULL;
    napi_create_double(env, dev, &out);
    return out;
}

void ml_init_dense(napi_env env, napi_value exports) {
    napi_property_descriptor desc[] = {
        { "denseCreate", NULL, napi_dense_create, NULL, NULL, NULL, napi_default, NULL },
        { "denseCreateAsync", NULL, napi_dense_create_async, NULL, NULL, NULL, napi_default, NULL },
        { "denseDispose", NULL, napi_dense_dispose, NULL, NULL, NULL, napi_default, NULL },
        { "denseReset", NULL, napi_dense_reset, NULL, NULL, NULL, napi_default, NULL },
        { "denseClone", NULL, napi_dense_clone, NULL, NULL, NULL, napi_default, NULL },
        { "denseNumQubits", NULL, napi_dense_num_qubits, NULL, NULL, NULL, napi_default, NULL },
        { "denseStateDim", NULL, napi_dense_state_dim, NULL, NULL, NULL, napi_default, NULL },
        { "denseGetAmplitude", NULL, napi_dense_get_amplitude, NULL, NULL, NULL, napi_default, NULL },
        { "denseGetProbability", NULL, napi_dense_get_probability, NULL, NULL, NULL, napi_default, NULL },
        { "denseGetAmplitudesSlice", NULL, napi_dense_get_amplitudes_slice, NULL, NULL, NULL, napi_default, NULL },
        { "denseSetAmplitudes", NULL, napi_dense_set_amplitudes, NULL, NULL, NULL, napi_default, NULL },
        { "denseGetProbabilities", NULL, napi_dense_get_probabilities, NULL, NULL, NULL, napi_default, NULL },
        { "denseApplyGateBatch", NULL, napi_dense_apply_gate_batch, NULL, NULL, NULL, napi_default, NULL },
        { "denseApplyGateBatchAsync", NULL, napi_dense_apply_gate_batch_async, NULL, NULL, NULL, napi_default, NULL },
        { "denseExecuteCircuit", NULL, napi_dense_apply_gate_batch, NULL, NULL, NULL, napi_default, NULL },
        { "denseExecuteCircuitAsync", NULL, napi_dense_apply_gate_batch_async, NULL, NULL, NULL, napi_default, NULL },
        { "denseExpectationPauliBatch", NULL, napi_dense_expectation_pauli_batch, NULL, NULL, NULL, napi_default, NULL },
        { "denseExpectationPauliBatchAsync", NULL, napi_dense_expectation_pauli_batch_async, NULL, NULL, NULL, napi_default, NULL },
        { "denseSampleBatch", NULL, napi_dense_sample_batch, NULL, NULL, NULL, napi_default, NULL },
        { "denseExpectationZ", NULL, napi_dense_expectation_z, NULL, NULL, NULL, napi_default, NULL },
        { "denseExpectationX", NULL, napi_dense_expectation_x, NULL, NULL, NULL, napi_default, NULL },
        { "denseExpectationY", NULL, napi_dense_expectation_y, NULL, NULL, NULL, napi_default, NULL },
        { "denseCorrelationZZ", NULL, napi_dense_correlation_zz, NULL, NULL, NULL, napi_default, NULL },
        { "denseMeasureQubit", NULL, napi_dense_measure_qubit, NULL, NULL, NULL, napi_default, NULL },
        { "denseMeasureAll", NULL, napi_dense_measure_all, NULL, NULL, NULL, napi_default, NULL },
        { "denseFidelity", NULL, napi_dense_fidelity, NULL, NULL, NULL, napi_default, NULL },
        { "densePurity", NULL, napi_dense_purity, NULL, NULL, NULL, napi_default, NULL },
        { "denseEntropy", NULL, napi_dense_entropy, NULL, NULL, NULL, napi_default, NULL },
        { "denseEntanglementEntropy", NULL, napi_dense_entanglement_entropy, NULL, NULL, NULL, napi_default, NULL },
        { "denseConcurrence", NULL, napi_dense_concurrence, NULL, NULL, NULL, napi_default, NULL },
        { "denseNegativity", NULL, napi_dense_negativity, NULL, NULL, NULL, napi_default, NULL },
        { "denseMutualInformation", NULL, napi_dense_mutual_information, NULL, NULL, NULL, napi_default, NULL },
        { "denseSchmidtRank", NULL, napi_dense_schmidt_rank, NULL, NULL, NULL, napi_default, NULL },
        { "denseApplyNoise", NULL, napi_dense_apply_noise, NULL, NULL, NULL, napi_default, NULL },
        { "noiseKrausCompletenessDeviation", NULL, napi_dense_noise_kraus_dev, NULL, NULL, NULL, napi_default, NULL },
    };
    napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
}
