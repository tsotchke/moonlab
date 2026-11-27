/* FIPS 204 raw KeyGen, ACVP vector set 42. Each digest is SHAKE256 of
 * the complete serialized public or secret key from expectedResults.json.
 * https://github.com/usnistgov/ACVP-Server/tree/master/gen-val/json-files/ML-DSA-keyGen-FIPS204
 */
#include "crypto/pqc/pqc_internal.h"
#include <stdio.h>
#include <string.h>

typedef struct {
    moonlab_mldsa_level_t level;
    const char *seed;
    const char *pk_digest;
    const char *sk_digest;
    size_t pk_len;
    size_t sk_len;
    int tcid;
} kat_t;

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

static int decode_hex32(const char *hex, unsigned char out[32]) {
    if (strlen(hex) != 64) return 0;
    for (size_t i = 0; i < 32; ++i) {
        int hi = hexval(hex[2 * i]);
        int lo = hexval(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return 0;
        out[i] = (unsigned char)((hi << 4) | lo);
    }
    return 1;
}

static int digest_matches(const unsigned char *buf, size_t len, const char *want) {
    unsigned char digest[32], expected[32];
    shake256(buf, len, digest, sizeof(digest));
    return decode_hex32(want, expected) && memcmp(digest, expected, sizeof(digest)) == 0;
}

int main(void) {
    static const kat_t kats[] = {
        {MOONLAB_MLDSA_44,
         "7194B13C95231010AFD2C909992BD2003BA6F437C3886BDBE3F6B867A14BA161",
         "0db3223594a1fce8db48c8f1793611a17fcc0006ffea26cf7094d8325037288f",
         "b2fce5a6c1c6a365206edc65522041459dbdcd23de698d5b8ba961043c1f1362",
         1312, 2560, 1},
        {MOONLAB_MLDSA_65,
         "A991FD42B071D49C48AE3E75C647459E0DAAD1E1BA356A04801912D3294BCFF8",
         "ec39b00c9031e14e972d23b06640342d1a78fa5df0ef12aa3236a50ac6e7bd8f",
         "f14376615a3b3efa6c46de868e2f7d2647f1a7289d10f3b31b6c888951297c92",
         1952, 4032, 26},
        {MOONLAB_MLDSA_87,
         "A16F5B0796703E2D1A0140A35CBF36EFABE70E752BA59B6A9A0E9C4B05302F73",
         "2674a8ff7151b493fb452daa920a5feb5ce5e8d70677735c0543aec2bb161c07",
         "5b4f8b439025a0f2b157351b7bc91eb28b17828726666509736916944db3ef9f",
         2592, 4896, 51},
    };
    unsigned char seed[32], pk[PQC_MLDSA87_PK_BYTES], sk[PQC_MLDSA87_SK_BYTES];
    for (size_t i = 0; i < sizeof(kats) / sizeof(kats[0]); ++i) {
        const kat_t *k = &kats[i];
        if (!decode_hex32(k->seed, seed) ||
            pqc_mldsa_fips204_keygen(k->level, seed, pk, k->pk_len, sk, k->sk_len) != 0 ||
            !digest_matches(pk, k->pk_len, k->pk_digest) || !digest_matches(sk, k->sk_len, k->sk_digest)) {
            fprintf(stderr, "ML-DSA ACVP digest mismatch at tcId %d\n", k->tcid);
            return 1;
        }
        printf("PASS ML-DSA KeyGen tcId %d\n", k->tcid);
    }
    return 0;
}
