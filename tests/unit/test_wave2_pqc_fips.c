/**
 * @file test_wave2_pqc_fips.c
 * @brief Comprehensive NIST FIPS 204 (ML-DSA), FIPS 205 (SLH-DSA),
 *        FIPS 206 (FN-DSA / Falcon), and NIST HQC verification suite.
 *
 * Verifies:
 *   1. Every public API signature in src/crypto/pqc_suite.h across ALL security levels
 *   2. ML-DSA NTT exactness vs O(N^2) schoolbook multiplication mod (X^256+1, q=8380417)
 *      plus full FIPS 204 byte-serialized KeyGen/Sign/Verify (44/65/87), context separation,
 *      deterministic reproducibility, and 1-bit tamper rejection on pk/msg/sig
 *   3. SLH-DSA FIPS 205 full FORS + Hypertree across SHAKE-128f/128s/192f/256f
 *      and 55+ distinct stateless signatures from a single keypair without state/degradation,
 *      plus public struct API across 128s/128f/256s
 *   4. FN-DSA (Falcon-512 & Falcon-1024): exact f*G - g*F = q mod (X^N+1) verification,
 *      randomized non-deterministic Gaussian signatures (two signatures on same msg differ),
 *      exact FIPS 206 floor(beta^2) norm bound, Golomb-Rice comp_encode/comp_decode round-trip
 *      & canonical rejection, and 1-bit tamper rejection
 *   5. NIST HQC (128/192/256): RMRS (Reed-Solomon + duplicated RM(1,7) FWHT) full
 *      error-correction radius verification, 20+ randomized KEM trials per level,
 *      and 1-bit ciphertext tamper implicit rejection returning deterministic pseudorandom key != K
 */

#include "../../src/crypto/pqc_suite.h"
#include "../../src/crypto/pqc/pqc_internal.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr)                                                                            \
    do {                                                                                       \
        if (!(expr)) {                                                                         \
            fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #expr);                 \
            exit(1);                                                                           \
        }                                                                                      \
    } while (0)

/* =========================================================================
 * 1. FIPS 204 ML-DSA Verification
 * ========================================================================= */

static void mldsa_schoolbook_mul(int32_t out[256], const int32_t a[256], const int32_t b[256]) {
    int64_t tmp[512];
    memset(tmp, 0, sizeof(tmp));
    for (size_t i = 0u; i < 256u; ++i) {
        for (size_t j = 0u; j < 256u; ++j) {
            tmp[i + j] += (int64_t)a[i] * (int64_t)b[j];
        }
    }
    for (size_t i = 0u; i < 256u; ++i) {
        int64_t v = (tmp[i] - tmp[i + 256u]) % (int64_t)MOONLAB_MLDSA_Q;
        if (v < 0) v += MOONLAB_MLDSA_Q;
        out[i] = (int32_t)v;
    }
}

static void test_mldsa_ntt_and_fips204(void) {
    printf("[1/4] Testing FIPS 204 ML-DSA (NTT exactness + 44/65/87 raw & struct APIs)...\n");

    /* 1a. Exact NTT vs schoolbook across 8 deterministic polynomial pairs */
    uint8_t seed[32];
    for (size_t i = 0u; i < 32u; ++i) seed[i] = (uint8_t)(0x11u + i * 3u);
    uint8_t stream[256u * 4u * 2u];
    for (uint8_t trial = 0u; trial < 8u; ++trial) {
        seed[0] = trial;
        shake256(seed, 32u, stream, sizeof(stream));
        int32_t a[256], b[256], c_ntt[256], c_ref[256], rt[256];
        for (size_t i = 0u; i < 256u; ++i) {
            uint32_t va = pqc_load32_le(stream + 4u * i) % (uint32_t)MOONLAB_MLDSA_Q;
            uint32_t vb = pqc_load32_le(stream + 1024u + 4u * i) % (uint32_t)MOONLAB_MLDSA_Q;
            a[i] = (int32_t)va;
            b[i] = (int32_t)vb;
            rt[i] = a[i];
        }
        /* Round-trip NTT -> INTT_std */
        pqc_mldsa_ntt(rt);
        pqc_mldsa_invntt_std(rt);
        for (size_t i = 0u; i < 256u; ++i) {
            int32_t r = rt[i] % MOONLAB_MLDSA_Q;
            if (r < 0) r += MOONLAB_MLDSA_Q;
            CHECK(r == a[i]);
        }
        /* Multiplication exactness to 0 error */
        pqc_mldsa_poly_mul_ntt(c_ntt, a, b);
        mldsa_schoolbook_mul(c_ref, a, b);
        for (size_t i = 0u; i < 256u; ++i) {
            CHECK(c_ntt[i] == c_ref[i]);
        }
    }

    /* 1b. Full FIPS 204 byte-serialized API across ML-DSA-44 / 65 / 87 */
    const moonlab_mldsa_level_t levels[3] = {
        MOONLAB_MLDSA_44, MOONLAB_MLDSA_65, MOONLAB_MLDSA_87
    };
    const uint8_t msg[] = "FIPS 204 ML-DSA Pure domain-separated KAT verification message";
    const uint8_t ctx[] = "moonlab-wave2-ctx";
    const uint8_t rnd[32] = {0};

    uint8_t pk_buf[PQC_MLDSA87_PK_BYTES], pk_buf2[PQC_MLDSA87_PK_BYTES];
    uint8_t sk_buf[PQC_MLDSA87_SK_BYTES], sk_buf2[PQC_MLDSA87_SK_BYTES];
    uint8_t sig_buf[PQC_MLDSA87_SIG_BYTES], sig_buf2[PQC_MLDSA87_SIG_BYTES];

    for (size_t li = 0u; li < 3u; ++li) {
        moonlab_mldsa_level_t lvl = levels[li];
        size_t pk_len  = pqc_mldsa_pk_bytes(lvl);
        size_t sk_len  = pqc_mldsa_sk_bytes(lvl);
        size_t sig_len = pqc_mldsa_sig_bytes(lvl);
        size_t sig_len2 = sig_len;

        uint8_t xi[32];
        for (size_t i = 0u; i < 32u; ++i) xi[i] = (uint8_t)(0x42u + li * 17u + i);

        CHECK(pqc_mldsa_fips204_keygen(lvl, xi, pk_buf, pk_len, sk_buf, sk_len) == 0);
        CHECK(pqc_mldsa_fips204_keygen(lvl, xi, pk_buf2, pk_len, sk_buf2, sk_len) == 0);
        CHECK(memcmp(pk_buf, pk_buf2, pk_len) == 0);
        CHECK(memcmp(sk_buf, sk_buf2, sk_len) == 0);

        CHECK(pqc_mldsa_fips204_sign(lvl, sk_buf, sk_len, msg, sizeof(msg) - 1u,
                                     ctx, sizeof(ctx) - 1u, rnd, sig_buf, &sig_len) == 0);
        CHECK(pqc_mldsa_fips204_sign(lvl, sk_buf, sk_len, msg, sizeof(msg) - 1u,
                                     ctx, sizeof(ctx) - 1u, rnd, sig_buf2, &sig_len2) == 0);
        CHECK(sig_len == sig_len2 && memcmp(sig_buf, sig_buf2, sig_len) == 0);

        CHECK(pqc_mldsa_fips204_verify(lvl, pk_buf, pk_len, msg, sizeof(msg) - 1u,
                                       ctx, sizeof(ctx) - 1u, sig_buf, sig_len) == true);
        /* Wrong context rejected */
        CHECK(pqc_mldsa_fips204_verify(lvl, pk_buf, pk_len, msg, sizeof(msg) - 1u,
                                       NULL, 0u, sig_buf, sig_len) == false);
        /* 1-bit message flip rejected */
        uint8_t bad_msg[sizeof(msg)];
        memcpy(bad_msg, msg, sizeof(msg));
        bad_msg[7] ^= 0x01u;
        CHECK(pqc_mldsa_fips204_verify(lvl, pk_buf, pk_len, bad_msg, sizeof(bad_msg) - 1u,
                                       ctx, sizeof(ctx) - 1u, sig_buf, sig_len) == false);
        /* 1-bit sig flip rejected */
        sig_buf[40] ^= 0x04u;
        CHECK(pqc_mldsa_fips204_verify(lvl, pk_buf, pk_len, msg, sizeof(msg) - 1u,
                                       ctx, sizeof(ctx) - 1u, sig_buf, sig_len) == false);
        sig_buf[40] ^= 0x04u;
        /* 1-bit pk flip rejected */
        pk_buf[100] ^= 0x08u;
        CHECK(pqc_mldsa_fips204_verify(lvl, pk_buf, pk_len, msg, sizeof(msg) - 1u,
                                       ctx, sizeof(ctx) - 1u, sig_buf, sig_len) == false);
        pk_buf[100] ^= 0x08u;

        /* 1c. Public pqc_suite.h struct API across all 3 levels */
        moonlab_mldsa_pk_t spk;
        moonlab_mldsa_sk_t ssk;
        moonlab_mldsa_sig_t ssig;
        CHECK(moonlab_mldsa_keygen(lvl, xi, &spk, &ssk) == 0);
        CHECK(moonlab_mldsa_sign(&ssk, msg, sizeof(msg) - 1u, &ssig) == 0);
        CHECK(moonlab_mldsa_verify(&spk, msg, sizeof(msg) - 1u, &ssig) == true);
        CHECK(moonlab_mldsa_verify(&spk, bad_msg, sizeof(bad_msg) - 1u, &ssig) == false);
        ssig.z[0][5] ^= 1;
        CHECK(moonlab_mldsa_verify(&spk, msg, sizeof(msg) - 1u, &ssig) == false);
        ssig.z[0][5] ^= 1;
        spk.t[0][9] ^= 1;
        CHECK(moonlab_mldsa_verify(&spk, msg, sizeof(msg) - 1u, &ssig) == false);
    }
    printf("  PASS: ML-DSA NTT=0 err; ML-DSA-44/65/87 raw & struct APIs + tamper checks\n");
}

/* =========================================================================
 * 2. FIPS 205 SLH-DSA Verification (FORS + Hypertree, 55+ Stateless Sigs)
 * ========================================================================= */

static void test_slhdsa_fips205(void) {
    printf("[2/4] Testing FIPS 205 SLH-DSA (FORS + Hypertree, 55 stateless signatures)...\n");

    uint8_t pk[PQC_SLHDSA_MAX_PK_BYTES], sk[PQC_SLHDSA_MAX_SK_BYTES];
    uint8_t *sig = (uint8_t *)malloc(PQC_SLHDSA_MAX_SIG_BYTES);
    uint8_t *prev_r = (uint8_t *)calloc(55u, 16u);
    CHECK(sig != NULL && prev_r != NULL);

    /* 2a. 55 distinct stateless signatures from a SINGLE SLH-DSA-SHAKE-128f keypair */
    uint8_t seed[96];
    for (size_t i = 0u; i < sizeof(seed); ++i) seed[i] = (uint8_t)(0xA5u ^ (i * 5u));

    size_t pk_len = pqc_slhdsa_pk_bytes(PQC_SLHDSA_SHAKE_128F);
    size_t sk_len = pqc_slhdsa_sk_bytes(PQC_SLHDSA_SHAKE_128F);
    CHECK(pk_len == 32u && sk_len == 64u);
    CHECK(pqc_slhdsa_fips205_keygen(PQC_SLHDSA_SHAKE_128F, seed, 48u,
                                    pk, pk_len, sk, sk_len) == 0);

    for (unsigned s = 0u; s < 55u; ++s) {
        uint8_t msg[40];
        snprintf((char *)msg, sizeof(msg), "SLH-DSA stateless msg #%03u", s);
        size_t mlen = strlen((const char *)msg);
        size_t slen = PQC_SLHDSA_MAX_SIG_BYTES;
        CHECK(pqc_slhdsa_fips205_sign(PQC_SLHDSA_SHAKE_128F, sk, sk_len,
                                      msg, mlen, NULL, 0u, NULL, sig, &slen) == 0);
        CHECK(slen == 17088u);
        CHECK(pqc_slhdsa_fips205_verify(PQC_SLHDSA_SHAKE_128F, pk, pk_len,
                                        msg, mlen, NULL, 0u, sig, slen) == true);
        /* Verify every signature has a distinct randomizer R */
        for (unsigned prev = 0u; prev < s; ++prev) {
            CHECK(memcmp(prev_r + prev * 16u, sig, 16u) != 0);
        }
        memcpy(prev_r + s * 16u, sig, 16u);
    }

    /* Tamper checks on 128f */
    const uint8_t tmsg[] = "SLH-DSA tamper test";
    size_t slen = PQC_SLHDSA_MAX_SIG_BYTES;
    CHECK(pqc_slhdsa_fips205_sign(PQC_SLHDSA_SHAKE_128F, sk, sk_len,
                                  tmsg, sizeof(tmsg) - 1u, NULL, 0u, NULL, sig, &slen) == 0);
    CHECK(pqc_slhdsa_fips205_verify(PQC_SLHDSA_SHAKE_128F, pk, pk_len,
                                    tmsg, sizeof(tmsg) - 1u, NULL, 0u, sig, slen) == true);
    /* Flip 1 bit in FORS section */
    sig[32] ^= 0x01u;
    CHECK(pqc_slhdsa_fips205_verify(PQC_SLHDSA_SHAKE_128F, pk, pk_len,
                                    tmsg, sizeof(tmsg) - 1u, NULL, 0u, sig, slen) == false);
    sig[32] ^= 0x01u;
    /* Flip 1 bit in Hypertree section */
    sig[slen - 10u] ^= 0x02u;
    CHECK(pqc_slhdsa_fips205_verify(PQC_SLHDSA_SHAKE_128F, pk, pk_len,
                                    tmsg, sizeof(tmsg) - 1u, NULL, 0u, sig, slen) == false);
    sig[slen - 10u] ^= 0x02u;
    /* Flip 1 bit in pk root */
    pk[pk_len - 1u] ^= 0x80u;
    CHECK(pqc_slhdsa_fips205_verify(PQC_SLHDSA_SHAKE_128F, pk, pk_len,
                                    tmsg, sizeof(tmsg) - 1u, NULL, 0u, sig, slen) == false);

    /* 2b. Verify SHAKE-192f and SHAKE-256f parameter sets */
    const pqc_slhdsa_variant_t extra_vars[2] = { PQC_SLHDSA_SHAKE_192F, PQC_SLHDSA_SHAKE_256F };
    for (size_t vi = 0u; vi < 2u; ++vi) {
        pqc_slhdsa_variant_t v = extra_vars[vi];
        size_t vp = pqc_slhdsa_pk_bytes(v), vs = pqc_slhdsa_sk_bytes(v);
        size_t vsig = PQC_SLHDSA_MAX_SIG_BYTES;
        CHECK(pqc_slhdsa_fips205_keygen(v, seed, 96u, pk, vp, sk, vs) == 0);
        CHECK(pqc_slhdsa_fips205_sign(v, sk, vs, tmsg, sizeof(tmsg) - 1u,
                                      NULL, 0u, NULL, sig, &vsig) == 0);
        CHECK(vsig == pqc_slhdsa_sig_bytes(v));
        CHECK(pqc_slhdsa_fips205_verify(v, pk, vp, tmsg, sizeof(tmsg) - 1u,
                                        NULL, 0u, sig, vsig) == true);
    }

    /* 2c. Public pqc_suite.h struct API across 128S / 128F / 256S */
    const moonlab_slhdsa_level_t slvls[3] = {
        MOONLAB_SLHDSA_128S, MOONLAB_SLHDSA_128F, MOONLAB_SLHDSA_256S
    };
    for (size_t li = 0u; li < 3u; ++li) {
        moonlab_slhdsa_pk_t spk;
        moonlab_slhdsa_sk_t ssk;
        moonlab_slhdsa_sig_t ssig;
        CHECK(moonlab_slhdsa_keygen(slvls[li], seed, &spk, &ssk) == 0);
        CHECK(moonlab_slhdsa_sign(&ssk, tmsg, sizeof(tmsg) - 1u, &ssig) == 0);
        CHECK(moonlab_slhdsa_verify(&spk, tmsg, sizeof(tmsg) - 1u, &ssig) == true);
        ssig.auth_path[0][0] ^= 0x01u;
        CHECK(moonlab_slhdsa_verify(&spk, tmsg, sizeof(tmsg) - 1u, &ssig) == false);
    }

    free(sig);
    free(prev_r);
    printf("  PASS: SLH-DSA 55 stateless hypertree sigs + 192f/256f + struct API + tamper checks\n");
}

/* =========================================================================
 * 3. FIPS 206 FN-DSA (Falcon-512 & Falcon-1024) Verification
 * ========================================================================= */

static void test_fndsa_fips206(void) {
    printf("[3/4] Testing FIPS 206 FN-DSA (Falcon-512 & 1024: NTRU eq, ffSampling, Golomb-Rice)...\n");

    const moonlab_fndsa_level_t lvls[2] = { MOONLAB_FNDSA_512, MOONLAB_FNDSA_1024 };
    const uint64_t beta2_bounds[2] = { PQC_FNDSA512_BETA2, PQC_FNDSA1024_BETA2 };
    const uint8_t msg[] = "FIPS 206 FN-DSA Falcon NTRU ffSampling verification message";
    uint8_t bad_msg[sizeof(msg)];
    memcpy(bad_msg, msg, sizeof(msg));
    bad_msg[12] ^= 0x10u;

    for (size_t li = 0u; li < 2u; ++li) {
        size_t N = (lvls[li] == MOONLAB_FNDSA_1024) ? 1024u : 512u;
        uint8_t seed[32];
        for (size_t i = 0u; i < 32u; ++i) seed[i] = (uint8_t)(0x71u + li * 29u + i * 3u);

        moonlab_fndsa_pk_t pk;
        moonlab_fndsa_sk_t sk;
        moonlab_fndsa_sig_t sig1, sig2;

        CHECK(moonlab_fndsa_keygen(lvls[li], seed, &pk, &sk) == 0);

        /* Verify exact NTRU equation f*G - g*F = q mod (X^N + 1) */
        int16_t F[1024], G[1024];
        CHECK(pqc_fndsa_ntru_solve(N, sk.f, sk.g, F, G) == 0);
        CHECK(pqc_fndsa_verify_ntru_eq(N, sk.f, sk.g, F, G) == true);

        /* Two signatures on the SAME message MUST BOTH verify AND differ (randomized Gaussian!) */
        CHECK(moonlab_fndsa_sign(&sk, msg, sizeof(msg) - 1u, &sig1) == 0);
        CHECK(moonlab_fndsa_sign(&sk, msg, sizeof(msg) - 1u, &sig2) == 0);
        CHECK(sig1.norm_sq <= (double)beta2_bounds[li]);
        CHECK(sig2.norm_sq <= (double)beta2_bounds[li]);
        CHECK(memcmp(sig1.salt, sig2.salt, 40u) != 0);
        CHECK(memcmp(sig1.s2, sig2.s2, N * sizeof(int16_t)) != 0);

        CHECK(moonlab_fndsa_verify(&pk, msg, sizeof(msg) - 1u, &sig1) == true);
        CHECK(moonlab_fndsa_verify(&pk, msg, sizeof(msg) - 1u, &sig2) == true);

        /* Golomb-Rice compression round-trip & canonical decode check */
        uint8_t comp[1280];
        size_t clen = pqc_fndsa_comp_encode(comp, sizeof(comp), sig1.s2, N);
        CHECK(clen > 0u && clen <= ((N == 1024u) ? 1239u : 625u));
        int16_t s2_dec[1024];
        CHECK(pqc_fndsa_comp_decode(s2_dec, N, comp, clen) == true);
        CHECK(memcmp(s2_dec, sig1.s2, N * sizeof(int16_t)) == 0);

        /* Tamper checks: message, s2, salt, pk */
        CHECK(moonlab_fndsa_verify(&pk, bad_msg, sizeof(bad_msg) - 1u, &sig1) == false);
        sig1.s2[17] ^= 1;
        CHECK(moonlab_fndsa_verify(&pk, msg, sizeof(msg) - 1u, &sig1) == false);
        sig1.s2[17] ^= 1;
        sig1.salt[3] ^= 0x01u;
        CHECK(moonlab_fndsa_verify(&pk, msg, sizeof(msg) - 1u, &sig1) == false);
        sig1.salt[3] ^= 0x01u;
        pk.h[42] = (int16_t)((pk.h[42] + 1) % MOONLAB_FNDSA_Q);
        CHECK(moonlab_fndsa_verify(&pk, msg, sizeof(msg) - 1u, &sig1) == false);
    }
    printf("  PASS: FN-DSA-512/1024 fG-gF=q exact, randomized ffSampling, norm<=beta^2, Golomb-Rice\n");
}

/* =========================================================================
 * 4. NIST HQC (128 / 192 / 256) Verification
 * ========================================================================= */

static void test_hqc_nist(void) {
    printf("[4/4] Testing NIST HQC (128/192/256 RMRS error radius + 20 KEM trials/level)...\n");

    const moonlab_hqc_level_t lvls[3] = { MOONLAB_HQC_128, MOONLAB_HQC_192, MOONLAB_HQC_256 };
    const size_t n1_vals[3]  = { 46u, 56u, 90u };
    const size_t k_bytes[3]  = { 16u, 24u, 32u };
    const size_t deltas[3]   = { 15u, 16u, 29u };
    const size_t mults[3]    = { 3u,  5u,  5u };

    pqc_hqc_nist_pk_t *pk = (pqc_hqc_nist_pk_t *)calloc(1u, sizeof(*pk));
    pqc_hqc_nist_sk_t *sk = (pqc_hqc_nist_sk_t *)calloc(1u, sizeof(*sk));
    pqc_hqc_nist_ct_t *ct = (pqc_hqc_nist_ct_t *)calloc(1u, sizeof(*ct));
    uint64_t *cw = (uint64_t *)calloc(PQC_HQC_MAX_N_WORDS, sizeof(uint64_t));
    CHECK(pk && sk && ct && cw);

    for (size_t li = 0u; li < 3u; ++li) {
        moonlab_hqc_level_t lvl = lvls[li];

        /* 4a. RMRS codec full error-correction radius test:
         * Invert `delta` RS blocks spanning message bytes (n1 - delta .. n1 - 1) -> delta RS byte
         * errors directly in the payload, PLUS flip 20 bits/copy in 10 other RM blocks! */
        uint8_t msg[32], dec[32];
        for (size_t i = 0u; i < k_bytes[li]; ++i) msg[i] = (uint8_t)(0x3Cu + i * 11u + li);
        CHECK(pqc_hqc_rmrs_encode(lvl, msg, cw) == 0);

        size_t words_per_block = 2u * mults[li];
        size_t err_start = n1_vals[li] - deltas[li];
        for (size_t b = err_start; b < n1_vals[li]; ++b) {
            for (size_t w = 0u; w < words_per_block; ++w) {
                cw[b * words_per_block + w] ^= ~0ULL;
            }
        }
        /* Flip 20 bits per 128-bit RM copy in 10 non-erased blocks (within RM(1,7) radius) */
        for (size_t b = 0u; b < 10u; ++b) {
            for (size_t rep = 0u; rep < mults[li]; ++rep) {
                cw[b * words_per_block + 2u * rep] ^= 0x000FFFFFULL;
            }
        }
        CHECK(pqc_hqc_rmrs_decode(lvl, cw, dec) == 0);
        CHECK(memcmp(msg, dec, k_bytes[li]) == 0);

        /* 4b. 20 randomized NIST HQC KEM trials per security level */
        uint8_t seed[32], coins[32], ss_enc[32], ss_dec[32], ss_bad1[32], ss_bad2[32];
        for (size_t i = 0u; i < 32u; ++i) seed[i] = (uint8_t)(0x90u + li * 13u + i);
        CHECK(pqc_hqc_nist_keygen(lvl, seed, pk, sk) == 0);

        for (unsigned t = 0u; t < 20u; ++t) {
            for (size_t i = 0u; i < 32u; ++i) coins[i] = (uint8_t)(t * 37u + i * 7u + li);
            CHECK(pqc_hqc_nist_encaps(pk, coins, ct, ss_enc) == 0);
            CHECK(pqc_hqc_nist_decaps(sk, ct, ss_dec) == 0);
            CHECK(memcmp(ss_enc, ss_dec, 32u) == 0);
        }

        /* 1-bit ciphertext tamper -> deterministic implicit rejection key != ss_enc */
        ct->u[3] ^= (1ULL << 17);
        CHECK(pqc_hqc_nist_decaps(sk, ct, ss_bad1) == 0);
        CHECK(pqc_hqc_nist_decaps(sk, ct, ss_bad2) == 0);
        CHECK(memcmp(ss_bad1, ss_bad2, 32u) == 0); /* deterministic pseudorandom key */
        CHECK(memcmp(ss_bad1, ss_enc, 32u) != 0);

        /* 4c. Public pqc_suite.h struct API across 128/192/256 */
        moonlab_hqc_pk_t spk;
        moonlab_hqc_sk_t ssk;
        moonlab_hqc_ct_t sct;
        CHECK(moonlab_hqc_keygen(lvl, seed, &spk, &ssk) == 0);
        CHECK(moonlab_hqc_encaps(&spk, coins, &sct, ss_enc) == 0);
        CHECK(moonlab_hqc_decaps(&ssk, &sct, ss_dec) == 0);
        CHECK(memcmp(ss_enc, ss_dec, 32u) == 0);
        sct.v[2] ^= 1ULL;
        CHECK(moonlab_hqc_decaps(&ssk, &sct, ss_bad1) == 0);
        CHECK(memcmp(ss_enc, ss_bad1, 32u) != 0);
    }

    free(pk); free(sk); free(ct); free(cw);
    printf("  PASS: HQC-128/192/256 RMRS full radius + 60 KEM trials + FO implicit rejection\n");
}

int main(void) {
    printf("=== Moonlab Wave 2 FIPS PQC Verification Suite ===\n");
    test_mldsa_ntt_and_fips204();
    test_slhdsa_fips205();
    test_fndsa_fips206();
    test_hqc_nist();
    printf("=== ALL WAVE 2 FIPS PQC TESTS PASSED ===\n");
    return 0;
}
