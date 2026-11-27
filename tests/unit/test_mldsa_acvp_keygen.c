/* FIPS 204 ML-DSA raw KeyGen interoperability against NIST ACVP bytes.
 * Compares every serialized byte for all 75 cases without optional providers. */
#include "crypto/pqc/pqc_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

static char *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb"); char *buf; long n;
    if (!f || fseek(f, 0, SEEK_END) != 0 || (n = ftell(f)) < 0 || fseek(f, 0, SEEK_SET) != 0) {
        if (f) fclose(f); return NULL;
    }
    buf = (char *)malloc((size_t)n + 1u);
    if (!buf || fread(buf, 1u, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return NULL; }
    fclose(f); buf[n] = '\0'; *len = (size_t)n; return buf;
}

static const char *next_value(const char *cursor, const char *end, const char *key,
                              char *out, size_t out_cap) {
    char needle[32]; const char *p, *v, *q; size_t n;
    if (strlen(key) + 5u >= sizeof(needle)) return NULL;
    (void)snprintf(needle, sizeof(needle), "\"%s\": \"", key);
    p = strstr(cursor, needle); if (!p || p >= end) return NULL;
    v = p + strlen(needle); q = strchr(v, '"'); if (!q || q > end) return NULL;
    n = (size_t)(q - v); if (n + 1u > out_cap) return NULL;
    memcpy(out, v, n); out[n] = '\0'; return q + 1;
}

static int decode_hex(const char *hex, unsigned char *out, size_t out_len) {
    if (strlen(hex) != out_len * 2u) return 0;
    for (size_t i = 0; i < out_len; ++i) {
        int hi = hexval(hex[2u * i]), lo = hexval(hex[2u * i + 1u]);
        if (hi < 0 || lo < 0) return 0; out[i] = (unsigned char)((hi << 4) | lo);
    }
    return 1;
}

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : getenv("MOONLAB_ACVP_DIR");
    char pp[1024], ep[1024], seed_hex[65], *prompt, *expected;
    const char *pc, *ec;
    size_t pl, el; unsigned char seed[32], pk[PQC_MLDSA87_PK_BYTES], sk[PQC_MLDSA87_SK_BYTES];
    unsigned char exp_pk[PQC_MLDSA87_PK_BYTES], exp_sk[PQC_MLDSA87_SK_BYTES];
    if (!dir) dir = "/Volumes/Sukkah/neon-quantum-release-20261127-01a21e4e";
    (void)snprintf(pp, sizeof(pp), "%s/mldsa_prompt.json", dir);
    (void)snprintf(ep, sizeof(ep), "%s/mldsa_expected.json", dir);
    prompt = read_file(pp, &pl); expected = read_file(ep, &el);
    if (!prompt || !expected) { fprintf(stderr, "cannot read ACVP fixtures under %s\n", dir); free(prompt); free(expected); return 2; }
    pc = prompt; ec = expected;
    for (int tcid = 1; tcid <= 75; ++tcid) {
        char pk_hex[PQC_MLDSA87_PK_BYTES * 2u + 1u], sk_hex[PQC_MLDSA87_SK_BYTES * 2u + 1u];
        moonlab_mldsa_level_t level = tcid <= 25 ? MOONLAB_MLDSA_44 : tcid <= 50 ? MOONLAB_MLDSA_65 : MOONLAB_MLDSA_87;
        size_t pk_len = pqc_mldsa_pk_bytes(level), sk_len = pqc_mldsa_sk_bytes(level);
        pc = next_value(pc, prompt + pl, "seed", seed_hex, sizeof(seed_hex));
        ec = next_value(ec, expected + el, "pk", pk_hex, sizeof(pk_hex));
        ec = next_value(ec, expected + el, "sk", sk_hex, sizeof(sk_hex));
        if (!pc || !ec || !decode_hex(seed_hex, seed, sizeof(seed)) || !decode_hex(pk_hex, exp_pk, pk_len) ||
            !decode_hex(sk_hex, exp_sk, sk_len) || pqc_mldsa_fips204_keygen(level, seed, pk, pk_len, sk, sk_len) != 0 ||
            memcmp(pk, exp_pk, pk_len) != 0 || memcmp(sk, exp_sk, sk_len) != 0) {
            fprintf(stderr, "ML-DSA ACVP byte mismatch at tcId %d (level %d)\n", tcid, level); free(prompt); free(expected); return 1;
        }
    }
    printf("PASS: all 75 NIST ACVP ML-DSA FIPS204 keyGen cases byte-exact (44/65/87)\n");
    free(prompt); free(expected); return 0;
}
