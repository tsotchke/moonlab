#include "napi_helpers.h"
#include "handle_lock.h"
#include "core/pauli_sparse.h"
#include "algorithms/chemistry/fermion_maps.h"
#include "mitigation/primitive_mitigation.h"
#include "mitigation/zne.h"

typedef struct ml_psum_wrap {
    moonlab_pauli_sum_t* sum;
    ml_handle_guard_t guard;
} ml_psum_wrap_t;

static void ml_psum_finalize(napi_env env, void* data, void* hint) {
    (void)env;
    (void)hint;
    ml_psum_wrap_t* w = (ml_psum_wrap_t*)data;
    if (!w) return;
    if (w->sum && !w->guard.disposed) {
        moonlab_pauli_sum_free(w->sum);
        w->sum = NULL;
    }
    free(w);
}

static ml_psum_wrap_t* ml_unwrap_psum(napi_env env, napi_value v) {
    ml_psum_wrap_t* w = NULL;
    if (napi_unwrap(env, v, (void**)&w) != napi_ok || !w) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", "Invalid PauliSum native handle");
        return NULL;
    }
    return w;
}

const void* ml_k1_get_psum(napi_env env, napi_value v) {
    ml_psum_wrap_t* w = ml_unwrap_psum(env, v);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    return w->sum;
}

static napi_value ml_create_psum_handle(napi_env env, moonlab_pauli_sum_t* sum) {
    ml_psum_wrap_t* w = (ml_psum_wrap_t*)calloc(1, sizeof(ml_psum_wrap_t));
    if (!w) {
        moonlab_pauli_sum_free(sum);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating PauliSum wrapper");
        return NULL;
    }
    w->sum = sum;
    ml_guard_init(&w->guard);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    napi_wrap(env, obj, w, ml_psum_finalize, NULL, NULL);
    return obj;
}

/* Canonical JS Pauli: 0=I, 1=X, 2=Y, 3=Z
 * K1 pauli_sparse.h: 0=I, 1=X, 2=Z, 3=Y */
static inline moonlab_pauli_op_t canon_to_k1_pauli(uint8_t p) {
    switch (p) {
        case 1: return MOONLAB_P_X;
        case 2: return MOONLAB_P_Y;
        case 3: return MOONLAB_P_Z;
        default: return MOONLAB_P_I;
    }
}

static inline uint8_t k1_to_canon_pauli(moonlab_pauli_op_t p) {
    switch (p) {
        case MOONLAB_P_X: return 1u;
        case MOONLAB_P_Y: return 2u;
        case MOONLAB_P_Z: return 3u;
        default: return 0u;
    }
}

static bool extract_pauli_str_from_arrays(
    napi_env env, napi_value q_val, napi_value p_val,
    size_t max_qubits, moonlab_pauli_str_t* out
) {
    moonlab_pauli_identity(out);
    if (ml_is_null_or_undefined(env, q_val) || ml_is_null_or_undefined(env, p_val)) {
        return true;
    }
    uint32_t* qubits = NULL;
    uint8_t* paulis = NULL;
    size_t ql = 0, pl = 0;
    if (!ml_get_typedarray_bytes(env, q_val, napi_uint32_array, (void**)&qubits, &ql) ||
        !ml_get_typedarray_bytes(env, p_val, napi_uint8_array, (void**)&paulis, &pl) ||
        ql != pl) {
        return false;
    }
    for (size_t i = 0; i < ql; ++i) {
        if (qubits[i] >= max_qubits || qubits[i] >= MOONLAB_PAULI_MAX_QUBITS || paulis[i] > 3u) {
            return false;
        }
        moonlab_pauli_set(out, (size_t)qubits[i], canon_to_k1_pauli(paulis[i]));
    }
    return true;
}

static void parse_spd_config(napi_env env, napi_value v, moonlab_spd_config_t* cfg) {
    moonlab_spd_config_default(cfg);
    if (ml_is_null_or_undefined(env, v)) return;
    napi_valuetype t;
    if (napi_typeof(env, v, &t) != napi_ok || t != napi_object) return;
    napi_value prop = NULL;
    bool has = false;
    if (napi_has_named_property(env, v, "maxWeight", &has) == napi_ok && has) {
        napi_get_named_property(env, v, "maxWeight", &prop);
        uint64_t val = 0;
        if (ml_get_u64(env, prop, &val)) cfg->max_weight = (size_t)val;
    }
    if (napi_has_named_property(env, v, "maxTerms", &has) == napi_ok && has) {
        napi_get_named_property(env, v, "maxTerms", &prop);
        uint64_t val = 0;
        if (ml_get_u64(env, prop, &val)) cfg->max_terms = (size_t)val;
    }
    if (napi_has_named_property(env, v, "coeffThreshold", &has) == napi_ok && has) {
        napi_get_named_property(env, v, "coeffThreshold", &prop);
        ml_get_f64(env, prop, &cfg->coeff_threshold);
    }
}

static napi_value napi_pauli_sum_create(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t nq = 0, cap = 64;
    if (argc < 1 || !ml_get_u32(env, args[0], &nq) || nq < 1 || nq > MOONLAB_PAULI_MAX_QUBITS) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "numQubits must be in [1, 1024]");
        return NULL;
    }
    if (argc >= 2 && !ml_is_null_or_undefined(env, args[1])) {
        ml_get_u32(env, args[1], &cap);
        if (cap < 16) cap = 16;
    }
    moonlab_pauli_sum_t* sum = moonlab_pauli_sum_create((size_t)nq, (size_t)cap);
    if (!sum) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "moonlab_pauli_sum_create failed");
        return NULL;
    }
    return ml_create_psum_handle(env, sum);
}

static napi_value napi_pauli_sum_dispose(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_psum_wrap_t* w = ml_unwrap_psum(env, args[0]);
    if (!w) return NULL;
    if (w->guard.disposed) {
        napi_value undef = NULL;
        napi_get_undefined(env, &undef);
        return undef;
    }
    if (!ml_guard_check_sync_write(env, &w->guard)) return NULL;
    w->guard.disposed = true;
    if (w->sum) {
        moonlab_pauli_sum_free(w->sum);
        w->sum = NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_pauli_sum_clone(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_psum_wrap_t* w = ml_unwrap_psum(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    moonlab_pauli_sum_t* c = moonlab_pauli_sum_clone(w->sum);
    if (!c) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "moonlab_pauli_sum_clone failed");
        return NULL;
    }
    return ml_create_psum_handle(env, c);
}

static napi_value napi_pauli_sum_add(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 5) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, qubits, paulis, coeffReal, coeffImag)");
        return NULL;
    }
    ml_psum_wrap_t* w = ml_unwrap_psum(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;
    moonlab_pauli_str_t p;
    double re = 0.0, im = 0.0;
    if (!extract_pauli_str_from_arrays(env, args[1], args[2], w->sum->num_qubits, &p) ||
        !ml_get_f64(env, args[3], &re) || !ml_get_f64(env, args[4], &im)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, qubits, paulis, coeffReal, coeffImag)");
        return NULL;
    }
    if (moonlab_pauli_sum_add(w->sum, &p, re + im * I) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K1", "moonlab_pauli_sum_add failed");
        return NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_pauli_sum_get(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 3) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, qubits, paulis)");
        return NULL;
    }
    ml_psum_wrap_t* w = ml_unwrap_psum(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    moonlab_pauli_str_t p;
    if (!extract_pauli_str_from_arrays(env, args[1], args[2], w->sum->num_qubits, &p)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid Pauli string arguments");
        return NULL;
    }
    double _Complex c = moonlab_pauli_sum_get(w->sum, &p);
    return ml_make_complex_obj(env, c);
}

static napi_value napi_pauli_sum_scale(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 3) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, real, imag)");
        return NULL;
    }
    ml_psum_wrap_t* w = ml_unwrap_psum(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;
    double re = 0.0, im = 0.0;
    if (!ml_get_f64(env, args[1], &re) || !ml_get_f64(env, args[2], &im)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, real, imag)");
        return NULL;
    }
    moonlab_pauli_sum_scale(w->sum, re + im * I);
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_pauli_sum_mul(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Two PauliSum handles required");
        return NULL;
    }
    ml_psum_wrap_t* wa = ml_unwrap_psum(env, args[0]);
    ml_psum_wrap_t* wb = ml_unwrap_psum(env, args[1]);
    if (!wa || !wb || !ml_guard_check_sync_read(env, &wa->guard) || !ml_guard_check_sync_read(env, &wb->guard)) {
        return NULL;
    }
    double tol = 1e-15;
    if (argc >= 3 && !ml_is_null_or_undefined(env, args[2])) ml_get_f64(env, args[2], &tol);
    moonlab_pauli_sum_t* prod = moonlab_pauli_sum_mul(wa->sum, wb->sum, tol);
    if (!prod) {
        napi_throw_error(env, "MOONLAB_ERR_K1", "moonlab_pauli_sum_mul failed");
        return NULL;
    }
    return ml_create_psum_handle(env, prod);
}

static napi_value napi_pauli_sum_info(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_psum_wrap_t* w = ml_unwrap_psum(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "numQubits", w->sum->num_qubits);
    ml_set_prop_u64_num(env, obj, "numTerms", w->sum->count);
    ml_set_prop_f64(env, obj, "l1Norm", moonlab_pauli_sum_l1_norm(w->sum));
    ml_set_prop_f64(env, obj, "truncL1Bound", w->sum->trunc_l1_bound);
    return obj;
}

static napi_value napi_pauli_sum_export(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_psum_wrap_t* w = ml_unwrap_psum(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    uint32_t max_terms = (uint32_t)(w->sum->count > 0 ? w->sum->count : 1);
    if (argc >= 2 && !ml_is_null_or_undefined(env, args[1])) {
        if (!ml_get_u32(env, args[1], &max_terms)) {
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "maxTerms must be a uint32");
            return NULL;
        }
    }

    moonlab_pauli_term_t* terms = max_terms > 0
        ? (moonlab_pauli_term_t*)calloc(max_terms, sizeof(moonlab_pauli_term_t))
        : NULL;
    if (max_terms > 0 && !terms) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating exported terms");
        return NULL;
    }
    size_t n = max_terms > 0 ? moonlab_pauli_sum_export(w->sum, terms, max_terms) : 0u;

    napi_value arr = NULL;
    napi_create_array_with_length(env, n, &arr);
    for (size_t i = 0; i < n; ++i) {
        napi_value item = NULL;
        napi_create_object(env, &item);
        ml_set_prop_val(env, item, "coeff", ml_make_complex_obj(env, terms[i].coeff));
        /* Build sparse active qubit/pauli arrays in canonical encoding */
        size_t wt = moonlab_pauli_weight(&terms[i].key);
        uint32_t* qbuf = wt > 0 ? (uint32_t*)malloc(wt * sizeof(uint32_t)) : NULL;
        uint8_t* pbuf = wt > 0 ? (uint8_t*)malloc(wt) : NULL;
        if (wt > 0 && (!qbuf || !pbuf)) {
            free(qbuf);
            free(pbuf);
            free(terms);
            napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory exporting Pauli term");
            return NULL;
        }
        size_t pos = 0;
        for (size_t q = 0; q < w->sum->num_qubits && pos < wt; ++q) {
            moonlab_pauli_op_t op = moonlab_pauli_get(&terms[i].key, q);
            if (op != MOONLAB_P_I) {
                qbuf[pos] = (uint32_t)q;
                pbuf[pos] = k1_to_canon_pauli(op);
                pos++;
            }
        }
        ml_set_prop_val(env, item, "qubits", ml_make_u32_array(env, qbuf, pos));
        ml_set_prop_val(env, item, "paulis", ml_make_u8_array(env, pbuf, pos));
        free(qbuf);
        free(pbuf);
        napi_set_element(env, arr, (uint32_t)i, item);
    }
    free(terms);
    return arr;
}

static napi_value napi_spd_apply_gate(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 3) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, kind, q0, q1OrParam?)");
        return NULL;
    }
    ml_psum_wrap_t* w = ml_unwrap_psum(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;
    int32_t kind = 0;
    uint32_t q0 = 0, q1 = 0;
    if (!ml_get_i32(env, args[1], &kind) || !ml_get_u32(env, args[2], &q0)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, kind, q0, q1OrParam?)");
        return NULL;
    }
    int rc = -1;
    switch (kind) {
        case 0: rc = moonlab_spd_apply_h(w->sum, q0); break;
        case 1: rc = moonlab_spd_apply_s(w->sum, q0); break;
        case 2: rc = moonlab_spd_apply_sdg(w->sum, q0); break;
        case 3:
            if (argc < 4 || !ml_get_u32(env, args[3], &q1)) {
                napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Target qubit required for CNOT");
                return NULL;
            }
            rc = moonlab_spd_apply_cnot(w->sum, q0, q1);
            break;
        case 4:
            if (argc < 4 || !ml_get_u32(env, args[3], &q1)) {
                napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Target qubit required for CZ");
                return NULL;
            }
            rc = moonlab_spd_apply_cz(w->sum, q0, q1);
            break;
        case 5: {
            double p = 0.0;
            if (argc < 4 || !ml_get_f64(env, args[3], &p)) {
                napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Noise parameter p required");
                return NULL;
            }
            rc = moonlab_spd_apply_depolarizing(w->sum, q0, p);
            break;
        }
        case 6: {
            double p = 0.0;
            if (argc < 4 || !ml_get_f64(env, args[3], &p)) {
                napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Noise parameter p required");
                return NULL;
            }
            rc = moonlab_spd_apply_dephasing(w->sum, q0, p);
            break;
        }
        case 7: {
            double g = 0.0;
            if (argc < 4 || !ml_get_f64(env, args[3], &g)) {
                napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Damping parameter gamma required");
                return NULL;
            }
            rc = moonlab_spd_apply_amplitude_damping(w->sum, q0, g);
            break;
        }
        default:
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Unknown SPD gate/noise kind");
            return NULL;
    }
    if (rc != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K1", "SPD gate/noise failed");
        return NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_spd_apply_pauli_rot(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 4) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, qubits, paulis, theta, config?)");
        return NULL;
    }
    ml_psum_wrap_t* w = ml_unwrap_psum(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;
    moonlab_pauli_str_t gen;
    double theta = 0.0;
    if (!extract_pauli_str_from_arrays(env, args[1], args[2], w->sum->num_qubits, &gen) ||
        !ml_get_f64(env, args[3], &theta)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, qubits, paulis, theta, config?)");
        return NULL;
    }
    moonlab_spd_config_t cfg;
    parse_spd_config(env, argc >= 5 ? args[4] : NULL, &cfg);
    if (moonlab_spd_apply_pauli_rot(w->sum, &gen, theta, &cfg) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K1", "moonlab_spd_apply_pauli_rot failed");
        return NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_spd_expect_zero(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_psum_wrap_t* w = ml_unwrap_psum(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    napi_value out = NULL;
    napi_create_double(env, moonlab_spd_expect_zero(w->sum), &out);
    return out;
}

static napi_value napi_spd_tfim_2d_quench(napi_env env, napi_callback_info info) {
    size_t argc = 10;
    napi_value args[10];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t rows = 0, cols = 0, steps = 0;
    double J = 0, h = 0, dt = 0, depol_p = 0;
    if (argc < 9 || !ml_get_u32(env, args[0], &rows) || !ml_get_u32(env, args[1], &cols) ||
        !ml_get_f64(env, args[2], &J) || !ml_get_f64(env, args[3], &h) ||
        !ml_get_f64(env, args[4], &dt) || !ml_get_u32(env, args[5], &steps) ||
        !ml_get_f64(env, args[6], &depol_p)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid TFIM 2D quench arguments");
        return NULL;
    }
    moonlab_pauli_str_t obs;
    if (!extract_pauli_str_from_arrays(env, args[7], args[8], (size_t)rows * cols, &obs)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid observable Pauli string");
        return NULL;
    }
    moonlab_spd_config_t cfg;
    parse_spd_config(env, argc >= 10 ? args[9] : NULL, &cfg);

    double expectation = 0.0, trunc_bound = 0.0;
    size_t final_terms = 0;
    if (moonlab_spd_tfim_2d_quench(rows, cols, J, h, dt, steps, depol_p, &obs, &cfg,
                                   &expectation, &trunc_bound, &final_terms) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K1", "moonlab_spd_tfim_2d_quench failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "expectation", expectation);
    ml_set_prop_f64(env, obj, "truncBound", trunc_bound);
    ml_set_prop_u64_num(env, obj, "finalTerms", final_terms);
    return obj;
}

/* ---- Fermion Maps & ERI Compression ---- */

static napi_value napi_fermion_build_hamiltonian(napi_env env, napi_callback_info info) {
    size_t argc = 6;
    napi_value args[6];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t n_orb = 0, map_id = 0;
    double core_e = 0.0, drop_tol = 1e-12;
    double* h1 = NULL;
    double* h2 = NULL;
    size_t h1_len = 0, h2_len = 0;
    if (argc < 6 || !ml_get_u32(env, args[0], &n_orb) || !ml_get_f64(env, args[1], &core_e) ||
        !ml_get_typedarray_bytes(env, args[2], napi_float64_array, (void**)&h1, &h1_len) ||
        !ml_get_typedarray_bytes(env, args[3], napi_float64_array, (void**)&h2, &h2_len) ||
        !ml_get_u32(env, args[4], &map_id) || !ml_get_f64(env, args[5], &drop_tol)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (numSpinOrbitals, coreEnergy, h1, h2, map, dropTol)");
        return NULL;
    }
    size_t n2 = 0, n4 = 0;
    if (n_orb < 1 || !ml_mul_size((size_t)n_orb, (size_t)n_orb, &n2) || !ml_mul_size(n2, n2, &n4)) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "numSpinOrbitals out of range");
        return NULL;
    }
    if (h1_len < n2 || h2_len < n4) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "h1/h2 buffer size mismatch");
        return NULL;
    }
    moonlab_pauli_sum_t* sum = moonlab_fermion_build_hamiltonian(
        n_orb, core_e, h1, h2, (moonlab_fermion_map_t)map_id, drop_tol);
    if (!sum) {
        napi_throw_error(env, "MOONLAB_ERR_K1", "moonlab_fermion_build_hamiltonian failed");
        return NULL;
    }
    return ml_create_psum_handle(env, sum);
}

static napi_value napi_fermion_operator(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t n_orb = 0, idx = 0, map_id = 0;
    bool is_dag = false;
    if (argc < 4 || !ml_get_u32(env, args[0], &n_orb) || !ml_get_u32(env, args[1], &idx) ||
        !ml_get_bool(env, args[2], &is_dag) || !ml_get_u32(env, args[3], &map_id)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (numSpinOrbitals, orbitalIdx, isDag, map)");
        return NULL;
    }
    moonlab_pauli_sum_t* sum = moonlab_fermion_operator(n_orb, idx, is_dag, (moonlab_fermion_map_t)map_id);
    if (!sum) {
        napi_throw_error(env, "MOONLAB_ERR_K1", "moonlab_fermion_operator failed");
        return NULL;
    }
    return ml_create_psum_handle(env, sum);
}

static napi_value napi_fermion_taper_z2(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_psum_wrap_t* w = ml_unwrap_psum(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    int32_t* sector = NULL;
    size_t slen = 0;
    if (argc >= 2 && !ml_is_null_or_undefined(env, args[1])) {
        if (!ml_get_typedarray_bytes(env, args[1], napi_int32_array, (void**)&sector, &slen) ||
            slen < w->sum->num_qubits) {
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "sectorZEigs must be Int32Array of length >= numQubits");
            return NULL;
        }
    }
    uint64_t mask = 0ULL;
    size_t removed = 0;
    moonlab_pauli_sum_t* tapered = moonlab_fermion_taper_z2(w->sum, sector, &mask, &removed);
    if (!tapered) {
        napi_throw_error(env, "MOONLAB_ERR_K1", "moonlab_fermion_taper_z2 failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "hamiltonian", ml_create_psum_handle(env, tapered));
    napi_value mask_bi = NULL;
    napi_create_bigint_uint64(env, mask, &mask_bi);
    ml_set_prop_val(env, obj, "taperedMask", mask_bi);
    ml_set_prop_u64_num(env, obj, "numRemoved", removed);
    return obj;
}

static napi_value napi_eri_double_factorize(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t n_orb = 0;
    double* eri = NULL;
    size_t eri_len = 0;
    double tol = 1e-8;
    if (argc < 3 || !ml_get_u32(env, args[0], &n_orb) ||
        !ml_get_typedarray_bytes(env, args[1], napi_float64_array, (void**)&eri, &eri_len) ||
        !ml_get_f64(env, args[2], &tol)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (nOrb, eriChemist, tol)");
        return NULL;
    }
    size_t n2 = 0, expected = 0;
    if (n_orb < 1 || !ml_mul_size((size_t)n_orb, (size_t)n_orb, &n2) || !ml_mul_size(n2, n2, &expected)) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "nOrb must be >= 1 without overflow");
        return NULL;
    }
    if (eri_len < expected) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "eriChemist length < nOrb^4");
        return NULL;
    }
    moonlab_eri_df_t df;
    memset(&df, 0, sizeof(df));
    if (moonlab_eri_double_factorize(n_orb, eri, tol, &df) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K1", "moonlab_eri_double_factorize failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "nOrb", df.n_orb);
    ml_set_prop_u64_num(env, obj, "rankL", df.rank_L);
    ml_set_prop_u64_num(env, obj, "totalInnerRank", df.total_inner_rank);
    ml_set_prop_f64(env, obj, "frobeniusError", df.frobenius_error);
    ml_set_prop_val(env, obj, "eigenvalues", ml_make_f64_array(env, df.eigenvalues, df.rank_L));
    ml_set_prop_val(env, obj, "factors", ml_make_f64_array(env, df.factors, df.rank_L * df.n_orb * df.n_orb));
    moonlab_eri_df_free(&df);
    return obj;
}

static napi_value napi_eri_thc_compress(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t n_orb = 0, target_rank = 0;
    double* eri = NULL;
    size_t eri_len = 0;
    if (argc < 3 || !ml_get_u32(env, args[0], &n_orb) ||
        !ml_get_typedarray_bytes(env, args[1], napi_float64_array, (void**)&eri, &eri_len) ||
        !ml_get_u32(env, args[2], &target_rank)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (nOrb, eriChemist, targetRank)");
        return NULL;
    }
    size_t n2 = 0, expected = 0;
    if (n_orb < 1 || !ml_mul_size((size_t)n_orb, (size_t)n_orb, &n2) || !ml_mul_size(n2, n2, &expected)) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "nOrb must be >= 1 without overflow");
        return NULL;
    }
    if (eri_len < expected) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "eriChemist length < nOrb^4");
        return NULL;
    }
    moonlab_eri_thc_t thc;
    memset(&thc, 0, sizeof(thc));
    if (moonlab_eri_thc_compress(n_orb, eri, target_rank, &thc) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K1", "moonlab_eri_thc_compress failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "nOrb", thc.n_orb);
    ml_set_prop_u64_num(env, obj, "rankM", thc.rank_M);
    ml_set_prop_f64(env, obj, "frobeniusError", thc.frobenius_error);
    ml_set_prop_val(env, obj, "X", ml_make_f64_array(env, thc.X, thc.n_orb * thc.rank_M));
    ml_set_prop_val(env, obj, "Z", ml_make_f64_array(env, thc.Z, thc.rank_M * thc.rank_M));
    moonlab_eri_thc_free(&thc);
    return obj;
}

/* ---- Primitive Mitigation & ZNE ---- */

static napi_value napi_pec_decompose_1q(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double p = 0.0;
    if (argc < 1 || !ml_get_f64(env, args[0], &p)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "p required");
        return NULL;
    }
    moonlab_pec_1q_qpd_t qpd;
    if (moonlab_pec_decompose_depolarizing_1q(p, &qpd) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K1", "moonlab_pec_decompose_depolarizing_1q failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "eta", ml_make_f64_array(env, qpd.eta, 4));
    ml_set_prop_val(env, obj, "probs", ml_make_f64_array(env, qpd.probs, 4));
    napi_value signs = NULL;
    napi_create_array_with_length(env, 4, &signs);
    for (int i = 0; i < 4; ++i) {
        napi_value v = NULL;
        napi_create_int32(env, qpd.signs[i], &v);
        napi_set_element(env, signs, (uint32_t)i, v);
    }
    ml_set_prop_val(env, obj, "signs", signs);
    ml_set_prop_f64(env, obj, "gamma", qpd.gamma);
    return obj;
}

static napi_value napi_pec_decompose_2q(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double p = 0.0;
    if (argc < 1 || !ml_get_f64(env, args[0], &p)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "p required");
        return NULL;
    }
    double eta[16];
    double gamma = 0.0;
    if (moonlab_pec_decompose_depolarizing_2q(p, eta, &gamma) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K1", "moonlab_pec_decompose_depolarizing_2q failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "eta", ml_make_f64_array(env, eta, 16));
    ml_set_prop_f64(env, obj, "gamma", gamma);
    return obj;
}

static napi_value napi_pec_circuit_overhead(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double* gammas = NULL;
    size_t len = 0;
    if (argc < 1 || !ml_get_typedarray_bytes(env, args[0], napi_float64_array, (void**)&gammas, &len)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Float64Array required");
        return NULL;
    }
    napi_value out = NULL;
    napi_create_double(env, moonlab_pec_circuit_overhead(gammas, len), &out);
    return out;
}

static napi_value napi_zne_richardson(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double* lambdas = NULL;
    double* values = NULL;
    size_t n1 = 0, n2 = 0;
    if (argc < 2 ||
        !ml_get_typedarray_bytes(env, args[0], napi_float64_array, (void**)&lambdas, &n1) ||
        !ml_get_typedarray_bytes(env, args[1], napi_float64_array, (void**)&values, &n2) ||
        n1 != n2 || n1 < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected matching non-empty Float64Array lambdas, values");
        return NULL;
    }
    double extrap = 0.0, var_factor = 0.0;
    if (moonlab_zne_richardson(lambdas, values, n1, &extrap, &var_factor) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K1", "moonlab_zne_richardson failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "extrapolated", extrap);
    ml_set_prop_f64(env, obj, "varianceFactor", var_factor);
    return obj;
}

static napi_value napi_zne_exponential(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double* lambdas = NULL;
    double* values = NULL;
    size_t n1 = 0, n2 = 0;
    if (argc < 2 ||
        !ml_get_typedarray_bytes(env, args[0], napi_float64_array, (void**)&lambdas, &n1) ||
        !ml_get_typedarray_bytes(env, args[1], napi_float64_array, (void**)&values, &n2) ||
        n1 != n2 || n1 < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected matching Float64Array lambdas, values (len >= 2)");
        return NULL;
    }
    double extrap = 0.0;
    if (moonlab_zne_exponential(lambdas, values, n1, &extrap) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K1", "moonlab_zne_exponential failed");
        return NULL;
    }
    napi_value out = NULL;
    napi_create_double(env, extrap, &out);
    return out;
}

static napi_value napi_pea_amplified_rate(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double p = 0.0, lambda = 0.0;
    if (argc < 2 || !ml_get_f64(env, args[0], &p) || !ml_get_f64(env, args[1], &lambda)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (baseDepolP, lambda)");
        return NULL;
    }
    napi_value out = NULL;
    napi_create_double(env, moonlab_pea_amplified_rate(p, lambda), &out);
    return out;
}

static napi_value napi_tem_invert_depol_spd(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 3) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, qubit, p)");
        return NULL;
    }
    ml_psum_wrap_t* w = ml_unwrap_psum(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;
    uint32_t q = 0;
    double p = 0.0;
    if (!ml_get_u32(env, args[1], &q) || !ml_get_f64(env, args[2], &p)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, qubit, p)");
        return NULL;
    }
    double amp = 1.0;
    if (moonlab_tem_invert_depolarizing_spd(w->sum, q, p, &amp) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K1", "moonlab_tem_invert_depolarizing_spd failed");
        return NULL;
    }
    napi_value out = NULL;
    napi_create_double(env, amp, &out);
    return out;
}

static napi_value napi_zne_extrapolate(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double* scales = NULL;
    double* exps = NULL;
    size_t n1 = 0, n2 = 0;
    int32_t method = 0;
    if (argc < 3 ||
        !ml_get_typedarray_bytes(env, args[0], napi_float64_array, (void**)&scales, &n1) ||
        !ml_get_typedarray_bytes(env, args[1], napi_float64_array, (void**)&exps, &n2) ||
        !ml_get_i32(env, args[2], &method) || n1 != n2 || n1 < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (Float64Array scales, Float64Array expectations, method)");
        return NULL;
    }
    double stderr_val = 0.0;
    double val = zne_extrapolate(scales, exps, n1, (zne_method_t)method, &stderr_val);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "value", val);
    ml_set_prop_f64(env, obj, "stderr", stderr_val);
    return obj;
}

typedef struct {
    napi_env env;
    napi_value fn;
    bool failed;
} zne_cb_ctx_t;

static double zne_js_trampoline(double lambda, void* user) {
    zne_cb_ctx_t* ctx = (zne_cb_ctx_t*)user;
    if (ctx->failed) return 0.0;
    napi_value undef = NULL, arg = NULL, res = NULL;
    napi_get_undefined(ctx->env, &undef);
    napi_create_double(ctx->env, lambda, &arg);
    if (napi_call_function(ctx->env, undef, ctx->fn, 1, &arg, &res) != napi_ok) {
        ctx->failed = true;
        return 0.0;
    }
    double v = 0.0;
    if (!ml_get_f64(ctx->env, res, &v)) {
        ctx->failed = true;
        ml_throw_type_if_none(ctx->env, "MOONLAB_ERR_ARG", "ZNE callback must return a number");
        return 0.0;
    }
    return v;
}

static napi_value napi_zne_mitigate(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double* scales = NULL;
    size_t n = 0;
    int32_t method = 0;
    napi_valuetype ft = napi_undefined;
    if (argc < 3 || napi_typeof(env, args[0], &ft) != napi_ok || ft != napi_function ||
        !ml_get_typedarray_bytes(env, args[1], napi_float64_array, (void**)&scales, &n) ||
        !ml_get_i32(env, args[2], &method) || n < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (fn, Float64Array scales, method)");
        return NULL;
    }
    zne_cb_ctx_t ctx = { env, args[0], false };
    double stderr_val = 0.0;
    double val = zne_mitigate(zne_js_trampoline, &ctx, scales, n, (zne_method_t)method, &stderr_val);
    if (ctx.failed) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_K1", "ZNE callback failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "value", val);
    ml_set_prop_f64(env, obj, "stderr", stderr_val);
    return obj;
}

static napi_value napi_pec_one_norm_cost(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double* etas = NULL;
    size_t n = 0;
    if (argc < 1 || !ml_get_typedarray_bytes(env, args[0], napi_float64_array, (void**)&etas, &n)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Float64Array etas required");
        return NULL;
    }
    pec_quasi_prob_t qp = { n, etas };
    napi_value out = NULL;
    napi_create_double(env, pec_one_norm_cost(&qp), &out);
    return out;
}

static napi_value napi_pec_sample_index(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double* etas = NULL;
    size_t n = 0;
    double uniform = 0.0;
    if (argc < 2 || !ml_get_typedarray_bytes(env, args[0], napi_float64_array, (void**)&etas, &n) ||
        !ml_get_f64(env, args[1], &uniform)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (Float64Array etas, uniform)");
        return NULL;
    }
    pec_quasi_prob_t qp = { n, etas };
    size_t idx = 0;
    double sign = pec_sample_index(&qp, uniform, &idx);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "index", idx);
    ml_set_prop_f64(env, obj, "sign", sign);
    return obj;
}

static napi_value napi_pec_aggregate(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double* signs = NULL;
    double* meas = NULL;
    size_t n1 = 0, n2 = 0;
    double gamma = 0.0;
    if (argc < 3 ||
        !ml_get_typedarray_bytes(env, args[0], napi_float64_array, (void**)&signs, &n1) ||
        !ml_get_typedarray_bytes(env, args[1], napi_float64_array, (void**)&meas, &n2) ||
        !ml_get_f64(env, args[2], &gamma) || n1 != n2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (Float64Array signs, Float64Array measurements, gamma)");
        return NULL;
    }
    double stderr_val = 0.0;
    double val = pec_aggregate(signs, meas, n1, gamma, &stderr_val);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "value", val);
    ml_set_prop_f64(env, obj, "stderr", stderr_val);
    return obj;
}

void ml_init_k1(napi_env env, napi_value exports) {
    napi_property_descriptor desc[] = {
        { "pauliSumCreate", NULL, napi_pauli_sum_create, NULL, NULL, NULL, napi_default, NULL },
        { "pauliSumDispose", NULL, napi_pauli_sum_dispose, NULL, NULL, NULL, napi_default, NULL },
        { "pauliSumClone", NULL, napi_pauli_sum_clone, NULL, NULL, NULL, napi_default, NULL },
        { "pauliSumAdd", NULL, napi_pauli_sum_add, NULL, NULL, NULL, napi_default, NULL },
        { "pauliSumGet", NULL, napi_pauli_sum_get, NULL, NULL, NULL, napi_default, NULL },
        { "pauliSumScale", NULL, napi_pauli_sum_scale, NULL, NULL, NULL, napi_default, NULL },
        { "pauliSumMul", NULL, napi_pauli_sum_mul, NULL, NULL, NULL, napi_default, NULL },
        { "pauliSumInfo", NULL, napi_pauli_sum_info, NULL, NULL, NULL, napi_default, NULL },
        { "pauliSumExport", NULL, napi_pauli_sum_export, NULL, NULL, NULL, napi_default, NULL },
        { "spdApplyGate", NULL, napi_spd_apply_gate, NULL, NULL, NULL, napi_default, NULL },
        { "spdApplyPauliRot", NULL, napi_spd_apply_pauli_rot, NULL, NULL, NULL, napi_default, NULL },
        { "spdExpectZero", NULL, napi_spd_expect_zero, NULL, NULL, NULL, napi_default, NULL },
        { "spdTfim2dQuench", NULL, napi_spd_tfim_2d_quench, NULL, NULL, NULL, napi_default, NULL },
        { "fermionBuildHamiltonian", NULL, napi_fermion_build_hamiltonian, NULL, NULL, NULL, napi_default, NULL },
        { "fermionOperator", NULL, napi_fermion_operator, NULL, NULL, NULL, napi_default, NULL },
        { "fermionTaperZ2", NULL, napi_fermion_taper_z2, NULL, NULL, NULL, napi_default, NULL },
        { "eriDoubleFactorize", NULL, napi_eri_double_factorize, NULL, NULL, NULL, napi_default, NULL },
        { "eriThcCompress", NULL, napi_eri_thc_compress, NULL, NULL, NULL, napi_default, NULL },
        { "pecDecomposeDepolarizing1q", NULL, napi_pec_decompose_1q, NULL, NULL, NULL, napi_default, NULL },
        { "pecDecomposeDepolarizing2q", NULL, napi_pec_decompose_2q, NULL, NULL, NULL, napi_default, NULL },
        { "pecCircuitOverhead", NULL, napi_pec_circuit_overhead, NULL, NULL, NULL, napi_default, NULL },
        { "zneRichardson", NULL, napi_zne_richardson, NULL, NULL, NULL, napi_default, NULL },
        { "zneExponential", NULL, napi_zne_exponential, NULL, NULL, NULL, napi_default, NULL },
        { "peaAmplifiedRate", NULL, napi_pea_amplified_rate, NULL, NULL, NULL, napi_default, NULL },
        { "temInvertDepolarizingSpd", NULL, napi_tem_invert_depol_spd, NULL, NULL, NULL, napi_default, NULL },
        { "zneExtrapolate", NULL, napi_zne_extrapolate, NULL, NULL, NULL, napi_default, NULL },
        { "zneMitigate", NULL, napi_zne_mitigate, NULL, NULL, NULL, napi_default, NULL },
        { "pecOneNormCost", NULL, napi_pec_one_norm_cost, NULL, NULL, NULL, napi_default, NULL },
        { "pecSampleIndex", NULL, napi_pec_sample_index, NULL, NULL, NULL, napi_default, NULL },
        { "pecAggregate", NULL, napi_pec_aggregate, NULL, NULL, NULL, napi_default, NULL },
    };
    napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
}
