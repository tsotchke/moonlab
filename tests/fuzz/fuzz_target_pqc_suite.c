/**
 * @file    fuzz_target_pqc_suite.c
 * @brief   Surface: K6 Post-Quantum Cryptography suite (ML-DSA, SLH-DSA,
 *          FN-DSA, and HQC) round-trip and malformed-input fuzzing.
 */

#include "fuzz_common.h"

#include "crypto/pqc_suite.h"

#include <assert.h>
#include <stdlib.h>
#include <string.h>

static void fuzz_mldsa(const uint8_t **p, const uint8_t *end, uint8_t mode)
{
    static const moonlab_mldsa_level_t levels[3] = {
        MOONLAB_MLDSA_44, MOONLAB_MLDSA_65, MOONLAB_MLDSA_87
    };
    moonlab_mldsa_level_t lvl = levels[fuzz_u8(p, end) % 3u];
    uint8_t seed[32];
    uint8_t msg[64];
    fuzz_fill(p, end, seed, sizeof(seed));
    size_t msg_len = (size_t)(fuzz_u8(p, end) % 65u);
    if (msg_len > 0u) fuzz_fill(p, end, msg, msg_len);

    moonlab_mldsa_pk_t  *pk  = (moonlab_mldsa_pk_t *)calloc(1, sizeof(*pk));
    moonlab_mldsa_sk_t  *sk  = (moonlab_mldsa_sk_t *)calloc(1, sizeof(*sk));
    moonlab_mldsa_sig_t *sig = (moonlab_mldsa_sig_t *)calloc(1, sizeof(*sig));
    if (!pk || !sk || !sig) goto out;

    if ((mode & 1u) == 0u) {
        if (moonlab_mldsa_keygen(lvl, seed, pk, sk) == 0 &&
            moonlab_mldsa_sign(sk, msg, msg_len, sig) == 0) {
            assert(moonlab_mldsa_verify(pk, msg, msg_len, sig));
            if (*p < end) {
                uint8_t m = fuzz_u8(p, end);
                sig->c_tilde[m % 32u] ^= (uint8_t)(1u + (m >> 4));
                (void)moonlab_mldsa_verify(pk, msg, msg_len, sig);
            }
        }
    } else {
        fuzz_fill(p, end, (uint8_t *)pk, sizeof(*pk));
        fuzz_fill(p, end, (uint8_t *)sig, sizeof(*sig));
        if ((mode & 2u) == 0u) {
            pk->level = lvl;
            sig->level = lvl;
        }
        (void)moonlab_mldsa_verify(pk, msg, msg_len, sig);
    }

out:
    free(pk);
    free(sk);
    free(sig);
}

static void fuzz_slhdsa(const uint8_t **p, const uint8_t *end, uint8_t mode)
{
    static const moonlab_slhdsa_level_t levels[3] = {
        MOONLAB_SLHDSA_128S, MOONLAB_SLHDSA_128F, MOONLAB_SLHDSA_256S
    };
    moonlab_slhdsa_level_t lvl = levels[fuzz_u8(p, end) % 3u];
    uint8_t seed[48];
    uint8_t msg[64];
    fuzz_fill(p, end, seed, sizeof(seed));
    size_t msg_len = (size_t)(fuzz_u8(p, end) % 65u);
    if (msg_len > 0u) fuzz_fill(p, end, msg, msg_len);

    moonlab_slhdsa_pk_t  *pk  = (moonlab_slhdsa_pk_t *)calloc(1, sizeof(*pk));
    moonlab_slhdsa_sk_t  *sk  = (moonlab_slhdsa_sk_t *)calloc(1, sizeof(*sk));
    moonlab_slhdsa_sig_t *sig = (moonlab_slhdsa_sig_t *)calloc(1, sizeof(*sig));
    if (!pk || !sk || !sig) goto out;

    if ((mode & 1u) == 0u) {
        if (moonlab_slhdsa_keygen(lvl, seed, pk, sk) == 0 &&
            moonlab_slhdsa_sign(sk, msg, msg_len, sig) == 0) {
            assert(moonlab_slhdsa_verify(pk, msg, msg_len, sig));
            if (*p < end) {
                uint8_t m = fuzz_u8(p, end);
                sig->opt_rand[m % MOONLAB_SLHDSA_MAX_N] ^= 0x01u;
                (void)moonlab_slhdsa_verify(pk, msg, msg_len, sig);
            }
        }
    } else {
        fuzz_fill(p, end, (uint8_t *)pk, sizeof(*pk));
        fuzz_fill(p, end, (uint8_t *)sig, sizeof(*sig));
        if ((mode & 2u) == 0u) {
            pk->level = lvl;
            sig->level = lvl;
        }
        (void)moonlab_slhdsa_verify(pk, msg, msg_len, sig);
    }

out:
    free(pk);
    free(sk);
    free(sig);
}

static void fuzz_fndsa(const uint8_t **p, const uint8_t *end, uint8_t mode)
{
    moonlab_fndsa_level_t lvl = (fuzz_u8(p, end) & 1u)
                                    ? MOONLAB_FNDSA_1024
                                    : MOONLAB_FNDSA_512;
    uint8_t seed[32];
    uint8_t msg[64];
    fuzz_fill(p, end, seed, sizeof(seed));
    size_t msg_len = (size_t)(fuzz_u8(p, end) % 65u);
    if (msg_len > 0u) fuzz_fill(p, end, msg, msg_len);

    moonlab_fndsa_pk_t  *pk  = (moonlab_fndsa_pk_t *)calloc(1, sizeof(*pk));
    moonlab_fndsa_sk_t  *sk  = (moonlab_fndsa_sk_t *)calloc(1, sizeof(*sk));
    moonlab_fndsa_sig_t *sig = (moonlab_fndsa_sig_t *)calloc(1, sizeof(*sig));
    if (!pk || !sk || !sig) goto out;

    if ((mode & 1u) == 0u) {
        if (moonlab_fndsa_keygen(lvl, seed, pk, sk) == 0 &&
            moonlab_fndsa_sign(sk, msg, msg_len, sig) == 0) {
            (void)moonlab_fndsa_verify(pk, msg, msg_len, sig);
            if (*p < end) {
                sig->salt[0] ^= fuzz_u8(p, end) | 1u;
                (void)moonlab_fndsa_verify(pk, msg, msg_len, sig);
            }
        }
    } else {
        fuzz_fill(p, end, (uint8_t *)pk, sizeof(*pk));
        fuzz_fill(p, end, (uint8_t *)sig, sizeof(*sig));
        if ((mode & 2u) == 0u) {
            pk->level = lvl;
            sig->level = lvl;
        }
        (void)moonlab_fndsa_verify(pk, msg, msg_len, sig);
    }

out:
    free(pk);
    free(sk);
    free(sig);
}

static void fuzz_hqc(const uint8_t **p, const uint8_t *end, uint8_t mode)
{
    static const moonlab_hqc_level_t levels[3] = {
        MOONLAB_HQC_128, MOONLAB_HQC_192, MOONLAB_HQC_256
    };
    moonlab_hqc_level_t lvl = levels[fuzz_u8(p, end) % 3u];
    uint8_t seed[32], coins[32], ss1[32], ss2[32];
    fuzz_fill(p, end, seed, sizeof(seed));
    fuzz_fill(p, end, coins, sizeof(coins));

    moonlab_hqc_pk_t *pk = (moonlab_hqc_pk_t *)calloc(1, sizeof(*pk));
    moonlab_hqc_sk_t *sk = (moonlab_hqc_sk_t *)calloc(1, sizeof(*sk));
    moonlab_hqc_ct_t *ct = (moonlab_hqc_ct_t *)calloc(1, sizeof(*ct));
    if (!pk || !sk || !ct) goto out;

    if ((mode & 1u) == 0u) {
        if (moonlab_hqc_keygen(lvl, seed, pk, sk) == 0 &&
            moonlab_hqc_encaps(pk, coins, ct, ss1) == 0) {
            if (moonlab_hqc_decaps(sk, ct, ss2) == 0) {
                assert(memcmp(ss1, ss2, 32u) == 0);
            }
            if (*p < end) {
                ct->d[0] ^= (uint8_t)(fuzz_u8(p, end) | 1u);
                (void)moonlab_hqc_decaps(sk, ct, ss2);
            }
        }
    } else {
        fuzz_fill(p, end, (uint8_t *)sk, sizeof(*sk));
        fuzz_fill(p, end, (uint8_t *)ct, sizeof(*ct));
        if ((mode & 2u) == 0u) {
            sk->pk.level = lvl;
        }
        (void)moonlab_hqc_decaps(sk, ct, ss2);
    }

out:
    free(pk);
    free(sk);
    free(ct);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    const uint8_t *p   = data;
    const uint8_t *end = data + size;

    uint8_t scheme = fuzz_u8(&p, end);
    uint8_t mode   = fuzz_u8(&p, end);

    switch (scheme % 4u) {
    case 0: fuzz_mldsa(&p, end, mode);  break;
    case 1: fuzz_slhdsa(&p, end, mode); break;
    case 2: fuzz_fndsa(&p, end, mode);  break;
    default: fuzz_hqc(&p, end, mode);   break;
    }
    return 0;
}
