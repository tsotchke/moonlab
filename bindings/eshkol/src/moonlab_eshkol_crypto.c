#include "moonlab_eshkol_internal.h"

/* =========================================================================
 * 10. K6 — PQC Suite & Bell-Certified QRNG
 * ========================================================================= */

int32_t ml_esk_qrng_bytes(uint8_t* buf, int64_t size) {
    if (size < 0) return -1;
    return (int32_t)moonlab_qrng_bytes(buf, (size_t)size);
}

int64_t ml_esk_qrng_u64(void) {
    uint64_t val = 0;
    if (moonlab_qrng_bytes((uint8_t*)&val, sizeof(val)) != 0) {
        ml_esk_internal_set_error("ml_esk_qrng_u64: QRNG failed");
        return -1;
    }
    return (int64_t)(val & 0x7FFFFFFFFFFFFFFFULL);
}

int32_t ml_esk_qrng_status(void) {
    moonlab_qrng_status_t st;
    memset(&st, 0, sizeof(st));
    int rc = moonlab_qrng_get_status(&st);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_i64[0] = (int64_t)st.capabilities;
    ml_esk_internal_res_i64[1] = (int64_t)st.conditioned_requests;
    ml_esk_internal_res_i64[2] = (int64_t)st.bell_tests_passed;
    ml_esk_internal_res_f64[0] = st.average_chsh;
    ml_esk_internal_res_count = 4;
    return 0;
}

double ml_esk_bell_chsh(int32_t num_trials) {
    if (num_trials < 4) return ml_nan();
    bell_test_config_t cfg = bell_test_default_config();
    cfg.num_trials = (int)num_trials;
    cfg.alice_angle_1 = 0.0;
    cfg.alice_angle_2 = M_PI * 0.5;
    cfg.bob_angle_1   = M_PI * 0.25;
    cfg.bob_angle_2   = -M_PI * 0.25;
    bell_test_results_t res;
    if (bell_test_run_chsh(&cfg, &res) != 0) return ml_nan();
    return res.S;
}

int32_t ml_esk_eat_diqrng_certify(double chsh_s, int64_t num_rounds,
                                  double eps_smooth, double eps_ea) {
    moonlab_eat_diqrng_report_t rep;
    memset(&rep, 0, sizeof(rep));
    int rc = moonlab_eat_diqrng_certify(chsh_s, (size_t)num_rounds, eps_smooth, eps_ea, &rep);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_i64[0] = rep.bell_violated ? 1 : 0;
    ml_esk_internal_res_f64[0] = rep.asymptotic_rate_per_round;
    ml_esk_internal_res_f64[1] = rep.finite_size_penalty_bits;
    ml_esk_internal_res_f64[2] = rep.certified_min_entropy_bits;
    ml_esk_internal_res_f64[3] = rep.extractable_bits;
    ml_esk_internal_res_count = 5;
    return 0;
}

int32_t ml_esk_mlkem_roundtrip_check(int32_t level) {
    uint8_t k1[32] = {0}, k2[32] = {0};
    if (level == 512) {
        uint8_t ek[MOONLAB_MLKEM512_PUBLICKEYBYTES], dk[MOONLAB_MLKEM512_SECRETKEYBYTES], ct[MOONLAB_MLKEM512_CIPHERTEXTBYTES];
        if (moonlab_mlkem512_keygen_qrng(ek, dk) != 0) return -1;
        if (moonlab_mlkem512_encaps_qrng(ct, k1, ek) != 0) return -2;
        moonlab_mlkem512_decaps(k2, ct, dk);
    } else if (level == 768) {
        uint8_t ek[MOONLAB_MLKEM768_PUBLICKEYBYTES], dk[MOONLAB_MLKEM768_SECRETKEYBYTES], ct[MOONLAB_MLKEM768_CIPHERTEXTBYTES];
        if (moonlab_mlkem768_keygen_qrng(ek, dk) != 0) return -1;
        if (moonlab_mlkem768_encaps_qrng(ct, k1, ek) != 0) return -2;
        moonlab_mlkem768_decaps(k2, ct, dk);
    } else if (level == 1024) {
        uint8_t ek[MOONLAB_MLKEM1024_PUBLICKEYBYTES], dk[MOONLAB_MLKEM1024_SECRETKEYBYTES], ct[MOONLAB_MLKEM1024_CIPHERTEXTBYTES];
        if (moonlab_mlkem1024_keygen_qrng(ek, dk) != 0) return -1;
        if (moonlab_mlkem1024_encaps_qrng(ct, k1, ek) != 0) return -2;
        moonlab_mlkem1024_decaps(k2, ct, dk);
    } else {
        return -3;
    }
    return (memcmp(k1, k2, 32) == 0) ? 1 : 0;
}

int32_t ml_esk_mldsa_roundtrip(int32_t level, const char* msg) {
    if (!msg) return -1;
    uint8_t seed[32];
    for (int i = 0; i < 32; ++i) seed[i] = (uint8_t)(0xA5u ^ (uint8_t)i);
    moonlab_mldsa_pk_t* pk = (moonlab_mldsa_pk_t*)calloc(1, sizeof(*pk));
    moonlab_mldsa_sk_t* sk = (moonlab_mldsa_sk_t*)calloc(1, sizeof(*sk));
    moonlab_mldsa_sig_t* sig = (moonlab_mldsa_sig_t*)calloc(1, sizeof(*sig));
    if (!pk || !sk || !sig) { free(pk); free(sk); free(sig); return -1; }
    int rc = moonlab_mldsa_keygen((moonlab_mldsa_level_t)level, seed, pk, sk);
    bool ok = false;
    if (rc == 0 && moonlab_mldsa_sign(sk, (const uint8_t*)msg, strlen(msg), sig) == 0) {
        ok = moonlab_mldsa_verify(pk, (const uint8_t*)msg, strlen(msg), sig);
    }
    free(pk); free(sk); free(sig);
    return (rc == 0) ? (ok ? 1 : 0) : rc;
}

int32_t ml_esk_slhdsa_roundtrip(int32_t level, const char* msg) {
    if (!msg) return -1;
    uint8_t seed[48];
    for (int i = 0; i < 48; ++i) seed[i] = (uint8_t)(0x3Cu + (uint8_t)i);
    moonlab_slhdsa_pk_t* pk = (moonlab_slhdsa_pk_t*)calloc(1, sizeof(*pk));
    moonlab_slhdsa_sk_t* sk = (moonlab_slhdsa_sk_t*)calloc(1, sizeof(*sk));
    moonlab_slhdsa_sig_t* sig = (moonlab_slhdsa_sig_t*)calloc(1, sizeof(*sig));
    if (!pk || !sk || !sig) { free(pk); free(sk); free(sig); return -1; }
    int rc = moonlab_slhdsa_keygen((moonlab_slhdsa_level_t)level, seed, pk, sk);
    bool ok = false;
    if (rc == 0 && moonlab_slhdsa_sign(sk, (const uint8_t*)msg, strlen(msg), sig) == 0) {
        ok = moonlab_slhdsa_verify(pk, (const uint8_t*)msg, strlen(msg), sig);
    }
    free(pk); free(sk); free(sig);
    return (rc == 0) ? (ok ? 1 : 0) : rc;
}

int32_t ml_esk_fndsa_roundtrip(int32_t level, const char* msg) {
    if (!msg) return -1;
    uint8_t seed[32];
    for (int i = 0; i < 32; ++i) seed[i] = (uint8_t)(0x5Au + (uint8_t)i);
    moonlab_fndsa_pk_t* pk = (moonlab_fndsa_pk_t*)calloc(1, sizeof(*pk));
    moonlab_fndsa_sk_t* sk = (moonlab_fndsa_sk_t*)calloc(1, sizeof(*sk));
    moonlab_fndsa_sig_t* sig = (moonlab_fndsa_sig_t*)calloc(1, sizeof(*sig));
    if (!pk || !sk || !sig) { free(pk); free(sk); free(sig); return -1; }
    int rc = moonlab_fndsa_keygen((moonlab_fndsa_level_t)level, seed, pk, sk);
    bool ok = false;
    if (rc == 0 && moonlab_fndsa_sign(sk, (const uint8_t*)msg, strlen(msg), sig) == 0) {
        ok = moonlab_fndsa_verify(pk, (const uint8_t*)msg, strlen(msg), sig);
    }
    free(pk); free(sk); free(sig);
    return (rc == 0) ? (ok ? 1 : 0) : rc;
}

int32_t ml_esk_hqc_roundtrip(int32_t level) {
    uint8_t seed[32], coins[32], ss1[32] = {0}, ss2[32] = {0};
    for (int i = 0; i < 32; ++i) { seed[i] = (uint8_t)(i + 1); coins[i] = (uint8_t)(255 - i); }
    moonlab_hqc_pk_t pk;
    moonlab_hqc_sk_t sk;
    moonlab_hqc_ct_t ct;
    memset(&pk, 0, sizeof(pk)); memset(&sk, 0, sizeof(sk)); memset(&ct, 0, sizeof(ct));
    int rc = moonlab_hqc_keygen((moonlab_hqc_level_t)level, seed, &pk, &sk);
    if (rc != 0) return rc;
    rc = moonlab_hqc_encaps(&pk, coins, &ct, ss1);
    if (rc != 0) return rc;
    rc = moonlab_hqc_decaps(&sk, &ct, ss2);
    if (rc != 0) return rc;
    return (memcmp(ss1, ss2, 32) == 0) ? 1 : 0;
}

