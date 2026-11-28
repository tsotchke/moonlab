#ifndef MOONLAB_NODE_NAPI_HELPERS_H
#define MOONLAB_NODE_NAPI_HELPERS_H

#include <node_api.h>
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <complex.h>

#define ML_NAPI_CHECK(env, call)                                                 \
    do {                                                                         \
        napi_status _st = (call);                                                \
        if (_st != napi_ok) {                                                    \
            const napi_extended_error_info* _info = NULL;                        \
            napi_get_last_error_info((env), &_info);                             \
            bool _pending = false;                                               \
            napi_is_exception_pending((env), &_pending);                         \
            if (!_pending) {                                                     \
                const char* _msg = (_info && _info->error_message)               \
                    ? _info->error_message : "N-API call failed";                \
                napi_throw_error((env), "MOONLAB_ERR_NAPI", _msg);               \
            }                                                                    \
            return NULL;                                                         \
        }                                                                        \
    } while (0)

/* 32-byte binary batched gate op shared by Dense & K0 */
typedef struct __attribute__((packed)) ml_batch_gate_op {
    uint8_t op;
    uint8_t flags;
    int16_t q0;
    int16_t q1;
    int16_t q2;
    double p0;
    double p1;
    double p2;
} ml_batch_gate_op_t;

_Static_assert(sizeof(ml_batch_gate_op_t) == 32u, "ml_batch_gate_op_t must be 32 bytes");

enum {
    ML_BATCH_OP_X       = 0,
    ML_BATCH_OP_Y       = 1,
    ML_BATCH_OP_Z       = 2,
    ML_BATCH_OP_H       = 3,
    ML_BATCH_OP_S       = 4,
    ML_BATCH_OP_SDG     = 5,
    ML_BATCH_OP_T       = 6,
    ML_BATCH_OP_TDG     = 7,
    ML_BATCH_OP_PHASE   = 8,
    ML_BATCH_OP_RX      = 9,
    ML_BATCH_OP_RY      = 10,
    ML_BATCH_OP_RZ      = 11,
    ML_BATCH_OP_U3      = 12,
    ML_BATCH_OP_CNOT    = 13,
    ML_BATCH_OP_CZ      = 14,
    ML_BATCH_OP_CY      = 15,
    ML_BATCH_OP_SWAP    = 16,
    ML_BATCH_OP_CPHASE  = 17,
    ML_BATCH_OP_CRX     = 18,
    ML_BATCH_OP_CRY     = 19,
    ML_BATCH_OP_CRZ     = 20,
    ML_BATCH_OP_TOFFOLI = 21,
    ML_BATCH_OP_FREDKIN = 22,
    ML_BATCH_OP_BARRIER = 23,
    ML_BATCH_OP_QFT     = 24,
    ML_BATCH_OP_IQFT    = 25,
    ML_BATCH_OP_MCX     = 26,
    ML_BATCH_OP_MCZ     = 27,
    ML_BATCH_OP_MEASURE = 28,
    ML_BATCH_OP_RESET   = 29,
    ML_BATCH_OP_GIVENS  = 30
};

static inline bool ml_is_null_or_undefined(napi_env env, napi_value v) {
    if (!v) return true;
    napi_valuetype t;
    if (napi_typeof(env, v, &t) != napi_ok) return true;
    return t == napi_null || t == napi_undefined;
}

static inline bool ml_get_i32(napi_env env, napi_value v, int32_t* out) {
    return napi_get_value_int32(env, v, out) == napi_ok;
}

static inline bool ml_get_u32(napi_env env, napi_value v, uint32_t* out) {
    return napi_get_value_uint32(env, v, out) == napi_ok;
}

static inline bool ml_get_i64(napi_env env, napi_value v, int64_t* out) {
    return napi_get_value_int64(env, v, out) == napi_ok;
}

static inline bool ml_get_u64(napi_env env, napi_value v, uint64_t* out) {
    napi_valuetype t;
    if (napi_typeof(env, v, &t) != napi_ok) return false;
    if (t == napi_bigint) {
        bool lossless = false;
        return napi_get_value_bigint_uint64(env, v, out, &lossless) == napi_ok;
    }
    int64_t tmp = 0;
    if (napi_get_value_int64(env, v, &tmp) != napi_ok || tmp < 0) return false;
    *out = (uint64_t)tmp;
    return true;
}

static inline bool ml_get_f64(napi_env env, napi_value v, double* out) {
    return napi_get_value_double(env, v, out) == napi_ok;
}

static inline bool ml_get_bool(napi_env env, napi_value v, bool* out) {
    return napi_get_value_bool(env, v, out) == napi_ok;
}

static inline bool ml_mul_size(size_t a, size_t b, size_t* out) {
    if (a != 0u && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static inline void ml_throw_type_if_none(napi_env env, const char* code, const char* msg) {
    bool pending = false;
    if (napi_is_exception_pending(env, &pending) != napi_ok || !pending) {
        napi_throw_type_error(env, code, msg);
    }
}

static inline void ml_throw_range_if_none(napi_env env, const char* code, const char* msg) {
    bool pending = false;
    if (napi_is_exception_pending(env, &pending) != napi_ok || !pending) {
        napi_throw_range_error(env, code, msg);
    }
}

static inline void ml_throw_err_if_none(napi_env env, const char* code, const char* msg) {
    bool pending = false;
    if (napi_is_exception_pending(env, &pending) != napi_ok || !pending) {
        napi_throw_error(env, code, msg);
    }
}

static inline char* ml_get_utf8_alloc(napi_env env, napi_value v, size_t* out_len) {
    size_t len = 0;
    if (napi_get_value_string_utf8(env, v, NULL, 0, &len) != napi_ok) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Expected a string");
        return NULL;
    }
    char* buf = (char*)malloc(len + 1u);
    if (!buf) {
        ml_throw_err_if_none(env, "MOONLAB_ERR_OOM", "Out of memory allocating string");
        return NULL;
    }
    size_t copied = 0;
    if (napi_get_value_string_utf8(env, v, buf, len + 1u, &copied) != napi_ok) {
        free(buf);
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Failed to decode UTF-8 string");
        return NULL;
    }
    buf[copied] = '\0';
    if (out_len) *out_len = copied;
    return buf;
}

static inline bool ml_get_typedarray_bytes(
    napi_env env, napi_value v, napi_typedarray_type expected_type,
    void** out_data, size_t* out_len
) {
    bool is_ta = false;
    if (napi_is_typedarray(env, v, &is_ta) != napi_ok || !is_ta) return false;
    napi_typedarray_type type;
    size_t len = 0;
    void* data = NULL;
    if (napi_get_typedarray_info(env, v, &type, &len, &data, NULL, NULL) != napi_ok) return false;
    if (type != expected_type) return false;
    if (out_data) *out_data = data;
    if (out_len) *out_len = len;
    return true;
}

static inline napi_value ml_make_complex_obj(napi_env env, double _Complex z) {
    napi_value obj = NULL;
    napi_value re = NULL;
    napi_value im = NULL;
    napi_create_object(env, &obj);
    napi_create_double(env, creal(z), &re);
    napi_create_double(env, cimag(z), &im);
    napi_set_named_property(env, obj, "real", re);
    napi_set_named_property(env, obj, "imag", im);
    return obj;
}

static inline napi_value ml_make_f64_array(napi_env env, const double* src, size_t len) {
    size_t bytes = 0;
    if (!ml_mul_size(len, sizeof(double), &bytes)) {
        ml_throw_err_if_none(env, "MOONLAB_ERR_OOM", "Float64Array size overflow");
        return NULL;
    }
    napi_value ab = NULL;
    void* dst = NULL;
    if (napi_create_arraybuffer(env, bytes, &dst, &ab) != napi_ok || (bytes > 0 && !dst)) {
        ml_throw_err_if_none(env, "MOONLAB_ERR_OOM", "Failed to allocate Float64Array");
        return NULL;
    }
    if (len > 0 && src && dst) memcpy(dst, src, bytes);
    napi_value ta = NULL;
    if (napi_create_typedarray(env, napi_float64_array, len, ab, 0, &ta) != napi_ok) {
        ml_throw_err_if_none(env, "MOONLAB_ERR_NAPI", "Failed to create Float64Array view");
        return NULL;
    }
    return ta;
}

static inline napi_value ml_make_u8_array(napi_env env, const uint8_t* src, size_t len) {
    napi_value ab = NULL;
    void* dst = NULL;
    if (napi_create_arraybuffer(env, len, &dst, &ab) != napi_ok || (len > 0 && !dst)) {
        ml_throw_err_if_none(env, "MOONLAB_ERR_OOM", "Failed to allocate Uint8Array");
        return NULL;
    }
    if (len > 0 && src && dst) memcpy(dst, src, len);
    napi_value ta = NULL;
    if (napi_create_typedarray(env, napi_uint8_array, len, ab, 0, &ta) != napi_ok) {
        ml_throw_err_if_none(env, "MOONLAB_ERR_NAPI", "Failed to create Uint8Array view");
        return NULL;
    }
    return ta;
}

static inline napi_value ml_make_u32_array(napi_env env, const uint32_t* src, size_t len) {
    size_t bytes = 0;
    if (!ml_mul_size(len, sizeof(uint32_t), &bytes)) {
        ml_throw_err_if_none(env, "MOONLAB_ERR_OOM", "Uint32Array size overflow");
        return NULL;
    }
    napi_value ab = NULL;
    void* dst = NULL;
    if (napi_create_arraybuffer(env, bytes, &dst, &ab) != napi_ok || (bytes > 0 && !dst)) {
        ml_throw_err_if_none(env, "MOONLAB_ERR_OOM", "Failed to allocate Uint32Array");
        return NULL;
    }
    if (len > 0 && src && dst) memcpy(dst, src, bytes);
    napi_value ta = NULL;
    if (napi_create_typedarray(env, napi_uint32_array, len, ab, 0, &ta) != napi_ok) {
        ml_throw_err_if_none(env, "MOONLAB_ERR_NAPI", "Failed to create Uint32Array view");
        return NULL;
    }
    return ta;
}

static inline napi_value ml_make_u64_bigint_array(napi_env env, const uint64_t* src, size_t len) {
    size_t bytes = 0;
    if (!ml_mul_size(len, sizeof(uint64_t), &bytes)) {
        ml_throw_err_if_none(env, "MOONLAB_ERR_OOM", "BigUint64Array size overflow");
        return NULL;
    }
    napi_value ab = NULL;
    void* dst = NULL;
    if (napi_create_arraybuffer(env, bytes, &dst, &ab) != napi_ok || (bytes > 0 && !dst)) {
        ml_throw_err_if_none(env, "MOONLAB_ERR_OOM", "Failed to allocate BigUint64Array");
        return NULL;
    }
    if (len > 0 && src && dst) memcpy(dst, src, bytes);
    napi_value ta = NULL;
    if (napi_create_typedarray(env, napi_biguint64_array, len, ab, 0, &ta) != napi_ok) {
        ml_throw_err_if_none(env, "MOONLAB_ERR_NAPI", "Failed to create BigUint64Array view");
        return NULL;
    }
    return ta;
}

static inline void ml_set_prop_f64(napi_env env, napi_value obj, const char* key, double v) {
    napi_value val = NULL;
    napi_create_double(env, v, &val);
    napi_set_named_property(env, obj, key, val);
}

static inline void ml_set_prop_i32(napi_env env, napi_value obj, const char* key, int32_t v) {
    napi_value val = NULL;
    napi_create_int32(env, v, &val);
    napi_set_named_property(env, obj, key, val);
}

static inline void ml_set_prop_u32(napi_env env, napi_value obj, const char* key, uint32_t v) {
    napi_value val = NULL;
    napi_create_uint32(env, v, &val);
    napi_set_named_property(env, obj, key, val);
}

static inline void ml_set_prop_u64_num(napi_env env, napi_value obj, const char* key, uint64_t v) {
    napi_value val = NULL;
    napi_create_double(env, (double)v, &val);
    napi_set_named_property(env, obj, key, val);
}

static inline void ml_set_prop_bool(napi_env env, napi_value obj, const char* key, bool v) {
    napi_value val = NULL;
    napi_get_boolean(env, v, &val);
    napi_set_named_property(env, obj, key, val);
}

static inline void ml_set_prop_str(napi_env env, napi_value obj, const char* key, const char* v) {
    napi_value val = NULL;
    napi_create_string_utf8(env, v ? v : "", NAPI_AUTO_LENGTH, &val);
    napi_set_named_property(env, obj, key, val);
}

static inline void ml_set_prop_val(napi_env env, napi_value obj, const char* key, napi_value v) {
    napi_set_named_property(env, obj, key, v);
}

static inline uint64_t ml_splitmix64(uint64_t* state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline double ml_splitmix64_f64(uint64_t* state) {
    uint64_t r = ml_splitmix64(state);
    return (double)(r >> 11) * (1.0 / 9007199254740992.0);
}

/* Cross-module unwrap helpers */
void* ml_dense_get_state(napi_env env, napi_value v, bool for_write);
void* ml_k0_get_state(napi_env env, napi_value v, bool for_write);
const void* ml_k1_get_psum(napi_env env, napi_value v);

/* Module registration hooks */
void ml_init_dense(napi_env env, napi_value exports);
void ml_init_k0(napi_env env, napi_value exports);
void ml_init_k1(napi_env env, napi_value exports);
void ml_init_k2(napi_env env, napi_value exports);
void ml_init_k3(napi_env env, napi_value exports);
void ml_init_k4(napi_env env, napi_value exports);
void ml_init_k5(napi_env env, napi_value exports);
void ml_init_k6(napi_env env, napi_value exports);
void ml_init_domains(napi_env env, napi_value exports);

#endif /* MOONLAB_NODE_NAPI_HELPERS_H */
