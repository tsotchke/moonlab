/*
 * FIPS 204 ML-DSA raw KeyGen interoperability regression.
 *
 * Seeds and expected outputs are NIST ACVP-Server's ML-DSA-keyGen-FIPS204
 * vsId 42, tcId 1 (44), 26 (65), and 51 (87).  The expected byte strings are
 * represented by SHA-256 digests to keep this regression compact; lengths are
 * the FIPS 204 serialized sizes and the complete fixture is retained in the
 * release evidence store.
 */
#include "crypto/pqc/pqc_internal.h"
#include <openssl/sha.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    moonlab_mldsa_level_t level;
    const char *seed;
    const char *pk_sha256;
    const char *sk_sha256;
    size_t pk_len;
    size_t sk_len;
    int tcid;
} kat_t;

static int hexbyte(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

static int decode_seed(const char *hex, unsigned char out[32]) {
    for (size_t i = 0; i < 32; ++i) {
        int hi = hexbyte(hex[2 * i]), lo = hexbyte(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return 0;
        out[i] = (unsigned char)((hi << 4) | lo);
    }
    return hex[64] == '\0';
}

static int digest_matches(const unsigned char *buf, size_t len, const char *want) {
    unsigned char digest[SHA256_DIGEST_LENGTH];
    char got[SHA256_DIGEST_LENGTH * 2 + 1];
    static const char hex[] = "0123456789abcdef";
    SHA256(buf, len, digest);
    for (size_t i = 0; i < sizeof(digest); ++i) {
        got[2 * i] = hex[digest[i] >> 4];
        got[2 * i + 1] = hex[digest[i] & 15];
    }
    got[sizeof(got) - 1] = '\0';
    return strcmp(got, want) == 0;
}

int main(void) {
    static const kat_t kats[] = {
        {MOONLAB_MLDSA_44,
         "7194B13C95231010AFD2C909992BD2003BA6F437C3886BDBE3F6B867A14BA161",
         "838b88b6ac41e2c60698173e08ca173d0b0d2839205806e56a8a3d53195f3a03",
         "1c911d163cd0a5563e06f22403f7e16334fee17c2abb66f11ddf39ca6307ec58",
         1312, 2560, 1},
        {MOONLAB_MLDSA_65,
         "A991FD42B071D49C48AE3E75C647459E0DAAD1E1BA356A04801912D3294BCFF8",
         "b1a7d0d2f0d7a04b9d5ffccd9bd578864dab4a01cdd7f70a05cd1f4f0672e43a",
         "56c53ac82fbff7d81b7a8cfbbc73011ceccad677e16dc53f2ece66d49aa11edd",
         1952, 4032, 26},
        {MOONLAB_MLDSA_87,
         "A16F5B0796703E2D1A0140A35CBF36EFABE70E752BA59B6A9A0E9C4B05302F73",
         "33f49649f05ec2fc3b050007b18ade043bbc8d1c0ded03a269d540486daaa5f4",
         "c64e15742f27d7d8e2832f7d55a5c014f2c9536082f3a3181cfc6246908dd649",
         2592, 4896, 51},
    };
    unsigned char pk[PQC_MLDSA87_PK_BYTES], sk[PQC_MLDSA87_SK_BYTES], seed[32];
    for (size_t i = 0; i < sizeof(kats) / sizeof(kats[0]); ++i) {
        const kat_t *k = &kats[i];
        if (!decode_seed(k->seed, seed) ||
            pqc_mldsa_fips204_keygen(k->level, seed, pk, k->pk_len, sk, k->sk_len) != 0 ||
            !digest_matches(pk, k->pk_len, k->pk_sha256) ||
            !digest_matches(sk, k->sk_len, k->sk_sha256)) {
            fprintf(stderr, "ML-DSA ACVP mismatch: tcId %d (level %d)\n", k->tcid, k->level);
            return 1;
        }
        printf("PASS tcId %d ML-DSA-%d pk/sk exact (%zu/%zu bytes)\n",
               k->tcid, k->level, k->pk_len, k->sk_len);
    }
    return 0;
}
