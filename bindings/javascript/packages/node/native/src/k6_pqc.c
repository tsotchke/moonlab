#include "napi_helpers.h"
#include "crypto/pqc_suite.h"
#include "crypto/mlkem/mlkem.h"
#include "applications/qrng_di.h"
#include "applications/moonlab_export.h"

/* ---- 1. ML-DSA ---- */
static napi_value napi_mldsa_keygen(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t level = 0;
    uint8_t* seed = NULL;
    size_t slen = 0;
    if (argc < 2 || !ml_get_u32(env, args[0], &level) ||
        !ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&seed, &slen) || slen < 32) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (level 44|65|87, seed Uint8Array(>=32))");
        return NULL;
    }
    moonlab_mldsa_pk_t* pk = (moonlab_mldsa_pk_t*)calloc(1, sizeof(moonlab_mldsa_pk_t));
    moonlab_mldsa_sk_t* sk = (moonlab_mldsa_sk_t*)calloc(1, sizeof(moonlab_mldsa_sk_t));
    if (!pk || !sk) {
        free(pk); free(sk);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating ML-DSA keys");
        return NULL;
    }
    int rc = moonlab_mldsa_keygen((moonlab_mldsa_level_t)level, seed, pk, sk);
    if (rc != 0) {
        free(pk); free(sk);
        napi_throw_error(env, "MOONLAB_ERR_K6", "moonlab_mldsa_keygen failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "publicKey", ml_make_u8_array(env, (const uint8_t*)pk, sizeof(*pk)));
    ml_set_prop_val(env, obj, "secretKey", ml_make_u8_array(env, (const uint8_t*)sk, sizeof(*sk)));
    free(pk); free(sk);
    return obj;
}

static napi_value napi_mldsa_sign(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint8_t* sk_buf = NULL;
    uint8_t* msg = NULL;
    size_t sk_len = 0, msg_len = 0;
    if (argc < 2 ||
        !ml_get_typedarray_bytes(env, args[0], napi_uint8_array, (void**)&sk_buf, &sk_len) ||
        !ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&msg, &msg_len) ||
        sk_len != sizeof(moonlab_mldsa_sk_t)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid ML-DSA secretKey or message");
        return NULL;
    }
    moonlab_mldsa_sig_t* sig = (moonlab_mldsa_sig_t*)calloc(1, sizeof(moonlab_mldsa_sig_t));
    if (!sig) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating ML-DSA signature");
        return NULL;
    }
    int rc = moonlab_mldsa_sign((const moonlab_mldsa_sk_t*)sk_buf, msg, msg_len, sig);
    if (rc != 0) {
        free(sig);
        napi_throw_error(env, "MOONLAB_ERR_K6", "moonlab_mldsa_sign failed");
        return NULL;
    }
    napi_value out = ml_make_u8_array(env, (const uint8_t*)sig, sizeof(*sig));
    free(sig);
    return out;
}

static napi_value napi_mldsa_verify(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint8_t* pk_buf = NULL;
    uint8_t* msg = NULL;
    uint8_t* sig_buf = NULL;
    size_t pk_len = 0, msg_len = 0, sig_len = 0;
    if (argc < 3 ||
        !ml_get_typedarray_bytes(env, args[0], napi_uint8_array, (void**)&pk_buf, &pk_len) ||
        !ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&msg, &msg_len) ||
        !ml_get_typedarray_bytes(env, args[2], napi_uint8_array, (void**)&sig_buf, &sig_len) ||
        pk_len != sizeof(moonlab_mldsa_pk_t) || sig_len != sizeof(moonlab_mldsa_sig_t)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid ML-DSA verify args");
        return NULL;
    }
    bool ok = moonlab_mldsa_verify((const moonlab_mldsa_pk_t*)pk_buf, msg, msg_len, (const moonlab_mldsa_sig_t*)sig_buf);
    napi_value out = NULL;
    napi_get_boolean(env, ok, &out);
    return out;
}

/* ---- 2. SLH-DSA ---- */
static napi_value napi_slhdsa_keygen(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t level = 0;
    uint8_t* seed = NULL;
    size_t slen = 0;
    if (argc < 2 || !ml_get_u32(env, args[0], &level) ||
        !ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&seed, &slen) || slen < 48) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (level 0|1|2, seed Uint8Array(>=48))");
        return NULL;
    }
    moonlab_slhdsa_pk_t* pk = (moonlab_slhdsa_pk_t*)calloc(1, sizeof(moonlab_slhdsa_pk_t));
    moonlab_slhdsa_sk_t* sk = (moonlab_slhdsa_sk_t*)calloc(1, sizeof(moonlab_slhdsa_sk_t));
    if (!pk || !sk) {
        free(pk); free(sk);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating SLH-DSA keys");
        return NULL;
    }
    int rc = moonlab_slhdsa_keygen((moonlab_slhdsa_level_t)level, seed, pk, sk);
    if (rc != 0) {
        free(pk); free(sk);
        napi_throw_error(env, "MOONLAB_ERR_K6", "moonlab_slhdsa_keygen failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "publicKey", ml_make_u8_array(env, (const uint8_t*)pk, sizeof(*pk)));
    ml_set_prop_val(env, obj, "secretKey", ml_make_u8_array(env, (const uint8_t*)sk, sizeof(*sk)));
    free(pk); free(sk);
    return obj;
}

static napi_value napi_slhdsa_sign(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint8_t* sk_buf = NULL;
    uint8_t* msg = NULL;
    size_t sk_len = 0, msg_len = 0;
    if (argc < 2 ||
        !ml_get_typedarray_bytes(env, args[0], napi_uint8_array, (void**)&sk_buf, &sk_len) ||
        !ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&msg, &msg_len) ||
        sk_len != sizeof(moonlab_slhdsa_sk_t)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid SLH-DSA secretKey or message");
        return NULL;
    }
    moonlab_slhdsa_sig_t* sig = (moonlab_slhdsa_sig_t*)calloc(1, sizeof(moonlab_slhdsa_sig_t));
    if (!sig) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating SLH-DSA signature");
        return NULL;
    }
    int rc = moonlab_slhdsa_sign((const moonlab_slhdsa_sk_t*)sk_buf, msg, msg_len, sig);
    if (rc != 0) {
        free(sig);
        napi_throw_error(env, "MOONLAB_ERR_K6", "moonlab_slhdsa_sign failed");
        return NULL;
    }
    napi_value out = ml_make_u8_array(env, (const uint8_t*)sig, sizeof(*sig));
    free(sig);
    return out;
}

static napi_value napi_slhdsa_verify(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint8_t* pk_buf = NULL;
    uint8_t* msg = NULL;
    uint8_t* sig_buf = NULL;
    size_t pk_len = 0, msg_len = 0, sig_len = 0;
    if (argc < 3 ||
        !ml_get_typedarray_bytes(env, args[0], napi_uint8_array, (void**)&pk_buf, &pk_len) ||
        !ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&msg, &msg_len) ||
        !ml_get_typedarray_bytes(env, args[2], napi_uint8_array, (void**)&sig_buf, &sig_len) ||
        pk_len != sizeof(moonlab_slhdsa_pk_t) || sig_len != sizeof(moonlab_slhdsa_sig_t)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid SLH-DSA verify args");
        return NULL;
    }
    bool ok = moonlab_slhdsa_verify((const moonlab_slhdsa_pk_t*)pk_buf, msg, msg_len, (const moonlab_slhdsa_sig_t*)sig_buf);
    napi_value out = NULL;
    napi_get_boolean(env, ok, &out);
    return out;
}

/* ---- 3. FN-DSA ---- */
static napi_value napi_fndsa_keygen(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t level = 0;
    uint8_t* seed = NULL;
    size_t slen = 0;
    if (argc < 2 || !ml_get_u32(env, args[0], &level) ||
        !ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&seed, &slen) || slen < 32) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (level 512|1024, seed Uint8Array(>=32))");
        return NULL;
    }
    moonlab_fndsa_pk_t* pk = (moonlab_fndsa_pk_t*)calloc(1, sizeof(moonlab_fndsa_pk_t));
    moonlab_fndsa_sk_t* sk = (moonlab_fndsa_sk_t*)calloc(1, sizeof(moonlab_fndsa_sk_t));
    if (!pk || !sk) {
        free(pk); free(sk);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating FN-DSA keys");
        return NULL;
    }
    int rc = moonlab_fndsa_keygen((moonlab_fndsa_level_t)level, seed, pk, sk);
    if (rc != 0) {
        free(pk); free(sk);
        napi_throw_error(env, "MOONLAB_ERR_K6", "moonlab_fndsa_keygen failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "publicKey", ml_make_u8_array(env, (const uint8_t*)pk, sizeof(*pk)));
    ml_set_prop_val(env, obj, "secretKey", ml_make_u8_array(env, (const uint8_t*)sk, sizeof(*sk)));
    free(pk); free(sk);
    return obj;
}

static napi_value napi_fndsa_sign(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint8_t* sk_buf = NULL;
    uint8_t* msg = NULL;
    size_t sk_len = 0, msg_len = 0;
    if (argc < 2 ||
        !ml_get_typedarray_bytes(env, args[0], napi_uint8_array, (void**)&sk_buf, &sk_len) ||
        !ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&msg, &msg_len) ||
        sk_len != sizeof(moonlab_fndsa_sk_t)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid FN-DSA secretKey or message");
        return NULL;
    }
    moonlab_fndsa_sig_t* sig = (moonlab_fndsa_sig_t*)calloc(1, sizeof(moonlab_fndsa_sig_t));
    if (!sig) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating FN-DSA signature");
        return NULL;
    }
    int rc = moonlab_fndsa_sign((const moonlab_fndsa_sk_t*)sk_buf, msg, msg_len, sig);
    if (rc != 0) {
        free(sig);
        napi_throw_error(env, "MOONLAB_ERR_K6", "moonlab_fndsa_sign failed");
        return NULL;
    }
    napi_value out = ml_make_u8_array(env, (const uint8_t*)sig, sizeof(*sig));
    free(sig);
    return out;
}

static napi_value napi_fndsa_verify(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint8_t* pk_buf = NULL;
    uint8_t* msg = NULL;
    uint8_t* sig_buf = NULL;
    size_t pk_len = 0, msg_len = 0, sig_len = 0;
    if (argc < 3 ||
        !ml_get_typedarray_bytes(env, args[0], napi_uint8_array, (void**)&pk_buf, &pk_len) ||
        !ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&msg, &msg_len) ||
        !ml_get_typedarray_bytes(env, args[2], napi_uint8_array, (void**)&sig_buf, &sig_len) ||
        pk_len != sizeof(moonlab_fndsa_pk_t) || sig_len != sizeof(moonlab_fndsa_sig_t)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid FN-DSA verify args");
        return NULL;
    }
    bool ok = moonlab_fndsa_verify((const moonlab_fndsa_pk_t*)pk_buf, msg, msg_len, (const moonlab_fndsa_sig_t*)sig_buf);
    napi_value out = NULL;
    napi_get_boolean(env, ok, &out);
    return out;
}

/* ---- 4. HQC ---- */
static napi_value napi_hqc_keygen(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t level = 0;
    uint8_t* seed = NULL;
    size_t slen = 0;
    if (argc < 2 || !ml_get_u32(env, args[0], &level) ||
        !ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&seed, &slen) || slen < 32) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (level 128|192|256, seed Uint8Array(>=32))");
        return NULL;
    }
    moonlab_hqc_pk_t* pk = (moonlab_hqc_pk_t*)calloc(1, sizeof(moonlab_hqc_pk_t));
    moonlab_hqc_sk_t* sk = (moonlab_hqc_sk_t*)calloc(1, sizeof(moonlab_hqc_sk_t));
    if (!pk || !sk) {
        free(pk); free(sk);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating HQC keys");
        return NULL;
    }
    int rc = moonlab_hqc_keygen((moonlab_hqc_level_t)level, seed, pk, sk);
    if (rc != 0) {
        free(pk); free(sk);
        napi_throw_error(env, "MOONLAB_ERR_K6", "moonlab_hqc_keygen failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "publicKey", ml_make_u8_array(env, (const uint8_t*)pk, sizeof(*pk)));
    ml_set_prop_val(env, obj, "secretKey", ml_make_u8_array(env, (const uint8_t*)sk, sizeof(*sk)));
    free(pk); free(sk);
    return obj;
}

static napi_value napi_hqc_encaps(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint8_t* pk_buf = NULL;
    uint8_t* coins = NULL;
    size_t pk_len = 0, clen = 0;
    if (argc < 2 ||
        !ml_get_typedarray_bytes(env, args[0], napi_uint8_array, (void**)&pk_buf, &pk_len) ||
        !ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&coins, &clen) ||
        pk_len != sizeof(moonlab_hqc_pk_t) || clen < 32) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid HQC publicKey or coins");
        return NULL;
    }
    moonlab_hqc_ct_t ct;
    uint8_t ss[32];
    if (moonlab_hqc_encaps((const moonlab_hqc_pk_t*)pk_buf, coins, &ct, ss) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K6", "moonlab_hqc_encaps failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "ciphertext", ml_make_u8_array(env, (const uint8_t*)&ct, sizeof(ct)));
    ml_set_prop_val(env, obj, "sharedSecret", ml_make_u8_array(env, ss, 32));
    return obj;
}

static napi_value napi_hqc_decaps(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint8_t* sk_buf = NULL;
    uint8_t* ct_buf = NULL;
    size_t sk_len = 0, ct_len = 0;
    if (argc < 2 ||
        !ml_get_typedarray_bytes(env, args[0], napi_uint8_array, (void**)&sk_buf, &sk_len) ||
        !ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&ct_buf, &ct_len) ||
        sk_len != sizeof(moonlab_hqc_sk_t) || ct_len != sizeof(moonlab_hqc_ct_t)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid HQC secretKey or ciphertext");
        return NULL;
    }
    uint8_t ss[32];
    if (moonlab_hqc_decaps((const moonlab_hqc_sk_t*)sk_buf, (const moonlab_hqc_ct_t*)ct_buf, ss) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K6", "moonlab_hqc_decaps failed");
        return NULL;
    }
    return ml_make_u8_array(env, ss, 32);
}

/* ---- 5. ML-KEM (FIPS 203: 512 / 768 / 1024) ---- */
static void mlkem_sizes(uint32_t level, size_t* ek, size_t* dk, size_t* ct) {
    if (level == 512) { *ek = MLKEM512_PUBLICKEYBYTES; *dk = MLKEM512_SECRETKEYBYTES; *ct = MLKEM512_CIPHERTEXTBYTES; }
    else if (level == 768) { *ek = MLKEM768_PUBLICKEYBYTES; *dk = MLKEM768_SECRETKEYBYTES; *ct = MLKEM768_CIPHERTEXTBYTES; }
    else { *ek = MLKEM1024_PUBLICKEYBYTES; *dk = MLKEM1024_SECRETKEYBYTES; *ct = MLKEM1024_CIPHERTEXTBYTES; }
}

static napi_value napi_mlkem_keygen(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t level = 0;
    if (argc < 1 || !ml_get_u32(env, args[0], &level) || (level != 512 && level != 768 && level != 1024)) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "ML-KEM level must be 512, 768, or 1024");
        return NULL;
    }
    size_t ek_sz = 0, dk_sz = 0, ct_sz = 0;
    mlkem_sizes(level, &ek_sz, &dk_sz, &ct_sz);
    uint8_t* ek = (uint8_t*)malloc(ek_sz);
    uint8_t* dk = (uint8_t*)malloc(dk_sz);
    if (!ek || !dk) {
        free(ek); free(dk);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating ML-KEM keys");
        return NULL;
    }

    if (argc >= 3 && !ml_is_null_or_undefined(env, args[1]) && !ml_is_null_or_undefined(env, args[2])) {
        uint8_t* d = NULL;
        uint8_t* z = NULL;
        size_t dl = 0, zl = 0;
        if (!ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&d, &dl) ||
            !ml_get_typedarray_bytes(env, args[2], napi_uint8_array, (void**)&z, &zl) || dl < 32 || zl < 32) {
            free(ek); free(dk);
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "d and z must be Uint8Array(>=32)");
            return NULL;
        }
        if (level == 512) moonlab_mlkem512_keygen(ek, dk, d, z);
        else if (level == 768) moonlab_mlkem768_keygen(ek, dk, d, z);
        else moonlab_mlkem1024_keygen(ek, dk, d, z);
    } else {
        int rc = 0;
        if (level == 512) rc = moonlab_mlkem512_keygen_qrng(ek, dk);
        else if (level == 768) rc = moonlab_mlkem768_keygen_qrng(ek, dk);
        else rc = moonlab_mlkem1024_keygen_qrng(ek, dk);
        if (rc != 0) {
            free(ek); free(dk);
            napi_throw_error(env, "MOONLAB_ERR_K6", "mlkem_keygen_qrng failed");
            return NULL;
        }
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "publicKey", ml_make_u8_array(env, ek, ek_sz));
    ml_set_prop_val(env, obj, "secretKey", ml_make_u8_array(env, dk, dk_sz));
    free(ek); free(dk);
    return obj;
}

static napi_value napi_mlkem_encaps(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t level = 0;
    uint8_t* ek = NULL;
    size_t ek_len = 0;
    if (argc < 2 || !ml_get_u32(env, args[0], &level) || (level != 512 && level != 768 && level != 1024) ||
        !ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&ek, &ek_len)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (level, ek, m?)");
        return NULL;
    }
    size_t ek_sz = 0, dk_sz = 0, ct_sz = 0;
    mlkem_sizes(level, &ek_sz, &dk_sz, &ct_sz);
    if (ek_len != ek_sz) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Invalid ML-KEM public key length");
        return NULL;
    }
    uint8_t* ct = (uint8_t*)malloc(ct_sz);
    if (!ct) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating ML-KEM ciphertext");
        return NULL;
    }
    uint8_t ss[32];
    if (argc >= 3 && !ml_is_null_or_undefined(env, args[2])) {
        uint8_t* m = NULL;
        size_t ml = 0;
        if (!ml_get_typedarray_bytes(env, args[2], napi_uint8_array, (void**)&m, &ml) || ml < 32) {
            free(ct);
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "m must be Uint8Array(>=32)");
            return NULL;
        }
        if (level == 512) moonlab_mlkem512_encaps(ct, ss, ek, m);
        else if (level == 768) moonlab_mlkem768_encaps(ct, ss, ek, m);
        else moonlab_mlkem1024_encaps(ct, ss, ek, m);
    } else {
        int rc = 0;
        if (level == 512) rc = moonlab_mlkem512_encaps_qrng(ct, ss, ek);
        else if (level == 768) rc = moonlab_mlkem768_encaps_qrng(ct, ss, ek);
        else rc = moonlab_mlkem1024_encaps_qrng(ct, ss, ek);
        if (rc != 0) {
            free(ct);
            napi_throw_error(env, "MOONLAB_ERR_K6", "mlkem_encaps_qrng failed");
            return NULL;
        }
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "ciphertext", ml_make_u8_array(env, ct, ct_sz));
    ml_set_prop_val(env, obj, "sharedSecret", ml_make_u8_array(env, ss, 32));
    free(ct);
    return obj;
}

static napi_value napi_mlkem_decaps(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t level = 0;
    uint8_t* ct = NULL;
    uint8_t* dk = NULL;
    size_t ct_len = 0, dk_len = 0;
    if (argc < 3 || !ml_get_u32(env, args[0], &level) || (level != 512 && level != 768 && level != 1024) ||
        !ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&ct, &ct_len) ||
        !ml_get_typedarray_bytes(env, args[2], napi_uint8_array, (void**)&dk, &dk_len)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (level, ciphertext, secretKey)");
        return NULL;
    }
    size_t ek_sz = 0, dk_sz = 0, ct_sz = 0;
    mlkem_sizes(level, &ek_sz, &dk_sz, &ct_sz);
    if (ct_len != ct_sz || dk_len != dk_sz) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Invalid ML-KEM ciphertext or secret key length");
        return NULL;
    }
    uint8_t ss[32];
    if (level == 512) moonlab_mlkem512_decaps(ss, ct, dk);
    else if (level == 768) moonlab_mlkem768_decaps(ss, ct, dk);
    else moonlab_mlkem1024_decaps(ss, ct, dk);
    return ml_make_u8_array(env, ss, 32);
}

static napi_value napi_mlkem_check_ek(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t level = 0;
    uint8_t* ek = NULL;
    size_t ek_len = 0;
    if (argc < 2 || !ml_get_u32(env, args[0], &level) ||
        !ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&ek, &ek_len)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (level, publicKey Uint8Array)");
        return NULL;
    }
    int ok = 0;
    if (level == 512 && ek_len == MLKEM512_PUBLICKEYBYTES) ok = moonlab_mlkem512_check_ek(ek);
    else if (level == 768 && ek_len == MLKEM768_PUBLICKEYBYTES) ok = moonlab_mlkem768_check_ek(ek);
    else if (level == 1024 && ek_len == MLKEM1024_PUBLICKEYBYTES) ok = moonlab_mlkem1024_check_ek(ek);
    napi_value out = NULL;
    napi_get_boolean(env, ok == 1, &out);
    return out;
}

static napi_value napi_mlkem_check_dk(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t level = 0;
    uint8_t* dk = NULL;
    size_t dk_len = 0;
    if (argc < 2 || !ml_get_u32(env, args[0], &level) ||
        !ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&dk, &dk_len)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (level, secretKey Uint8Array)");
        return NULL;
    }
    int ok = 0;
    if (level == 512 && dk_len == MLKEM512_SECRETKEYBYTES) ok = moonlab_mlkem512_check_dk(dk);
    else if (level == 768 && dk_len == MLKEM768_SECRETKEYBYTES) ok = moonlab_mlkem768_check_dk(dk);
    else if (level == 1024 && dk_len == MLKEM1024_SECRETKEYBYTES) ok = moonlab_mlkem1024_check_dk(dk);
    napi_value out = NULL;
    napi_get_boolean(env, ok == 1, &out);
    return out;
}

/* ---- 6. EAT DI-QRNG, Toeplitz & Conditioned QRNG ---- */
static napi_value napi_eat_diqrng_certify(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double chsh = 0.0, eps_s = 1e-6, eps_ea = 1e-6;
    uint64_t rounds = 0;
    if (argc < 4 || !ml_get_f64(env, args[0], &chsh) || !ml_get_u64(env, args[1], &rounds) ||
        !ml_get_f64(env, args[2], &eps_s) || !ml_get_f64(env, args[3], &eps_ea)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (chshS, numRounds, epsSmooth, epsEa)");
        return NULL;
    }
    moonlab_eat_diqrng_report_t rep;
    memset(&rep, 0, sizeof(rep));
    if (moonlab_eat_diqrng_certify(chsh, (size_t)rounds, eps_s, eps_ea, &rep) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K6", "moonlab_eat_diqrng_certify failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "chshValue", rep.chsh_value);
    ml_set_prop_u64_num(env, obj, "numRounds", rep.num_rounds);
    ml_set_prop_f64(env, obj, "asymptoticRatePerRound", rep.asymptotic_rate_per_round);
    ml_set_prop_f64(env, obj, "finiteSizePenaltyBits", rep.finite_size_penalty_bits);
    ml_set_prop_f64(env, obj, "certifiedMinEntropyBits", rep.certified_min_entropy_bits);
    ml_set_prop_f64(env, obj, "extractableBits", rep.extractable_bits);
    ml_set_prop_bool(env, obj, "bellViolated", rep.bell_violated);
    return obj;
}

static napi_value napi_qrng_probe_os_entropy(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t len = 0;
    if (argc < 1 || !ml_get_u32(env, args[0], &len) || len == 0) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "len must be > 0");
        return NULL;
    }
    uint8_t* buf = (uint8_t*)malloc(len);
    if (!buf) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating OS entropy buffer");
        return NULL;
    }
    double shannon = 0.0;
    if (moonlab_qrng_probe_os_entropy(buf, len, &shannon) != 0) {
        free(buf);
        napi_throw_error(env, "MOONLAB_ERR_K6", "moonlab_qrng_probe_os_entropy failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "bytes", ml_make_u8_array(env, buf, len));
    ml_set_prop_f64(env, obj, "shannonBitsPerByte", shannon);
    free(buf);
    return obj;
}

static napi_value napi_qrng_di_min_entropy(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double chsh = 0.0;
    if (argc < 1 || !ml_get_f64(env, args[0], &chsh)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "chshS number required");
        return NULL;
    }
    napi_value out = NULL;
    napi_create_double(env, qrng_di_min_entropy_from_chsh(chsh), &out);
    return out;
}

static napi_value napi_qrng_di_raw_bytes(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double chsh = 0.0;
    uint32_t n_out = 0, eps_bits = 32;
    if (argc < 3 || !ml_get_f64(env, args[0], &chsh) || !ml_get_u32(env, args[1], &n_out) ||
        !ml_get_u32(env, args[2], &eps_bits)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (chshS, numOutBytes, securityBits)");
        return NULL;
    }
    napi_value out = NULL;
    napi_create_double(env, (double)qrng_di_raw_bytes_for_output(chsh, n_out, eps_bits), &out);
    return out;
}

static napi_value napi_qrng_di_toeplitz_extract(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint8_t* raw = NULL;
    uint8_t* seed = NULL;
    size_t raw_len = 0, seed_len = 0;
    uint32_t n_out = 0;
    if (argc < 3 ||
        !ml_get_typedarray_bytes(env, args[0], napi_uint8_array, (void**)&raw, &raw_len) ||
        !ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&seed, &seed_len) ||
        !ml_get_u32(env, args[2], &n_out)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (raw Uint8Array, seed Uint8Array, nOut)");
        return NULL;
    }
    uint8_t* out = (uint8_t*)calloc((size_t)n_out + 1u, 1);
    if (!out) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating Toeplitz output");
        return NULL;
    }
    int rc = qrng_di_toeplitz_extract(raw, raw_len, seed, seed_len, out, n_out);
    if (rc != 0) {
        free(out);
        napi_throw_error(env, "MOONLAB_ERR_K6", "qrng_di_toeplitz_extract failed");
        return NULL;
    }
    napi_value res = ml_make_u8_array(env, out, n_out);
    free(out);
    return res;
}

static napi_value napi_qrng_bytes(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t size = 0;
    if (argc < 1 || !ml_get_u32(env, args[0], &size)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "size required");
        return NULL;
    }
    uint8_t* buf = size > 0 ? (uint8_t*)malloc(size) : NULL;
    if (size > 0 && !buf) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating QRNG bytes");
        return NULL;
    }
    if (size > 0 && moonlab_qrng_bytes(buf, size) != 0) {
        free(buf);
        napi_throw_error(env, "MOONLAB_ERR_K6", "moonlab_qrng_bytes failed");
        return NULL;
    }
    napi_value res = ml_make_u8_array(env, buf, size);
    free(buf);
    return res;
}

static napi_value napi_qrng_get_status(napi_env env, napi_callback_info info) {
    (void)info;
    moonlab_qrng_status_t st;
    memset(&st, 0, sizeof(st));
    st.struct_size = sizeof(st);
    st.api_version = 1;
    if (moonlab_qrng_get_status(&st) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K6", "moonlab_qrng_get_status failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    napi_value cap_bi = NULL;
    napi_create_bigint_uint64(env, st.capabilities, &cap_bi);
    ml_set_prop_val(env, obj, "capabilities", cap_bi);
    ml_set_prop_u64_num(env, obj, "conditionedRequests", st.conditioned_requests);
    ml_set_prop_u64_num(env, obj, "rawBytesGenerated", st.raw_bytes_generated);
    ml_set_prop_u64_num(env, obj, "bellTestsPerformed", st.bell_tests_performed);
    ml_set_prop_u64_num(env, obj, "bellTestsPassed", st.bell_tests_passed);
    ml_set_prop_f64(env, obj, "averageChsh", st.average_chsh);
    ml_set_prop_f64(env, obj, "minimumChsh", st.minimum_chsh);
    return obj;
}

void ml_init_k6(napi_env env, napi_value exports) {
    napi_property_descriptor desc[] = {
        { "mldsaKeygen", NULL, napi_mldsa_keygen, NULL, NULL, NULL, napi_default, NULL },
        { "mldsaSign", NULL, napi_mldsa_sign, NULL, NULL, NULL, napi_default, NULL },
        { "mldsaVerify", NULL, napi_mldsa_verify, NULL, NULL, NULL, napi_default, NULL },
        { "slhdsaKeygen", NULL, napi_slhdsa_keygen, NULL, NULL, NULL, napi_default, NULL },
        { "slhdsaSign", NULL, napi_slhdsa_sign, NULL, NULL, NULL, napi_default, NULL },
        { "slhdsaVerify", NULL, napi_slhdsa_verify, NULL, NULL, NULL, napi_default, NULL },
        { "fndsaKeygen", NULL, napi_fndsa_keygen, NULL, NULL, NULL, napi_default, NULL },
        { "fndsaSign", NULL, napi_fndsa_sign, NULL, NULL, NULL, napi_default, NULL },
        { "fndsaVerify", NULL, napi_fndsa_verify, NULL, NULL, NULL, napi_default, NULL },
        { "hqcKeygen", NULL, napi_hqc_keygen, NULL, NULL, NULL, napi_default, NULL },
        { "hqcEncaps", NULL, napi_hqc_encaps, NULL, NULL, NULL, napi_default, NULL },
        { "hqcDecaps", NULL, napi_hqc_decaps, NULL, NULL, NULL, napi_default, NULL },
        { "mlkemKeygen", NULL, napi_mlkem_keygen, NULL, NULL, NULL, napi_default, NULL },
        { "mlkemEncaps", NULL, napi_mlkem_encaps, NULL, NULL, NULL, napi_default, NULL },
        { "mlkemDecaps", NULL, napi_mlkem_decaps, NULL, NULL, NULL, napi_default, NULL },
        { "mlkemCheckEk", NULL, napi_mlkem_check_ek, NULL, NULL, NULL, napi_default, NULL },
        { "mlkemCheckDk", NULL, napi_mlkem_check_dk, NULL, NULL, NULL, napi_default, NULL },
        { "eatDiqrngCertify", NULL, napi_eat_diqrng_certify, NULL, NULL, NULL, napi_default, NULL },
        { "qrngProbeOsEntropy", NULL, napi_qrng_probe_os_entropy, NULL, NULL, NULL, napi_default, NULL },
        { "qrngDiMinEntropyFromChsh", NULL, napi_qrng_di_min_entropy, NULL, NULL, NULL, napi_default, NULL },
        { "qrngDiRawBytesForOutput", NULL, napi_qrng_di_raw_bytes, NULL, NULL, NULL, napi_default, NULL },
        { "qrngDiToeplitzExtract", NULL, napi_qrng_di_toeplitz_extract, NULL, NULL, NULL, napi_default, NULL },
        { "qrngBytes", NULL, napi_qrng_bytes, NULL, NULL, NULL, napi_default, NULL },
        { "qrngGetStatus", NULL, napi_qrng_get_status, NULL, NULL, NULL, napi_default, NULL },
    };
    napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
}
