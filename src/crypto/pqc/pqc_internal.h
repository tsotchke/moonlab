/**
 * @file pqc_internal.h
 * @brief Internal shared constant-time primitives, SHAKE/SHA-3 wrappers, and
 *        module interfaces for Moonlab's FIPS 204 / 205 / 206 & NIST HQC suite.
 *
 * Every primitive in this header is written to avoid secret-dependent branches,
 * secret-indexed memory lookups, and undefined behavior under ASan/UBSan.
 */

#ifndef MOONLAB_PQC_INTERNAL_H
#define MOONLAB_PQC_INTERNAL_H

#include "../pqc_suite.h"
#include "../sha3/sha3.h"
#include "../../utils/secure_memory.h"
#include "../../applications/moonlab_api.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Constant-Time Primitives (branchless, UBSan-clean)
 * ========================================================================= */

/** @brief Returns 1u if x != 0, else 0u, without branching. */
static inline uint32_t pqc_ct_is_nonzero_u32(uint32_t x) {
    return (x | (0u - x)) >> 31;
}

/** @brief Returns 0xFFFFFFFFu if cond != 0, else 0u. */
static inline uint32_t pqc_ct_mask_u32(uint32_t cond) {
    return 0u - pqc_ct_is_nonzero_u32(cond);
}

/** @brief Returns 0xFFFFFFFFFFFFFFFFULL if cond != 0, else 0ULL. */
static inline uint64_t pqc_ct_mask_u64(uint32_t cond) {
    return 0ULL - (uint64_t)pqc_ct_is_nonzero_u32(cond);
}

/** @brief Constant-time unsigned comparison: returns 1u if a < b, else 0u. */
static inline uint32_t pqc_ct_lt_u32(uint32_t a, uint32_t b) {
    return (uint32_t)(((uint64_t)a - (uint64_t)b) >> 63);
}

/** @brief Constant-time unsigned comparison: returns 1u if a <= b, else 0u. */
static inline uint32_t pqc_ct_le_u32(uint32_t a, uint32_t b) {
    return 1u ^ pqc_ct_lt_u32(b, a);
}

/** @brief Constant-time unsigned comparison: returns 1u if a >= b, else 0u. */
static inline uint32_t pqc_ct_ge_u32(uint32_t a, uint32_t b) {
    return 1u ^ pqc_ct_lt_u32(a, b);
}

/** @brief Constant-time |x| as uint32_t (no INT32_MIN overflow). */
static inline uint32_t pqc_ct_abs_i32(int32_t x) {
    uint32_t ux = (uint32_t)x;
    uint32_t sign = ux >> 31;
    uint32_t mask = 0u - sign;
    return (ux ^ mask) + sign;
}

/** @brief Constant-time select: returns b if cond != 0, else a. */
static inline int32_t pqc_ct_cmov_i32(int32_t a, int32_t b, uint32_t cond) {
    uint32_t mask = pqc_ct_mask_u32(cond);
    return (int32_t)(((uint32_t)a & ~mask) | ((uint32_t)b & mask));
}

/** @brief Constant-time select for uint32_t: returns b if cond != 0, else a. */
static inline uint32_t pqc_ct_cmov_u32(uint32_t a, uint32_t b, uint32_t cond) {
    uint32_t mask = pqc_ct_mask_u32(cond);
    return (a & ~mask) | (b & mask);
}

/** @brief Constant-time equality of byte arrays: returns 1 if equal, 0 otherwise. */
static inline int pqc_ct_eq(const void *a, const void *b, size_t len) {
    if (!a || !b) return 0;
    int diff = secure_memcmp(a, b, len);
    return (int)(1u ^ pqc_ct_is_nonzero_u32((uint32_t)(diff & 0xFF)));
}

/** @brief Constant-time conditional copy: dst[i] = cond ? src[i] : dst[i]. */
static inline void pqc_ct_cmov(uint8_t *dst, const uint8_t *src, size_t len, uint8_t cond) {
    uint8_t mask = (uint8_t)(0u - pqc_ct_is_nonzero_u32((uint32_t)cond));
    uint8_t nmask = (uint8_t)~mask;
    for (size_t i = 0; i < len; ++i) {
        dst[i] = (uint8_t)((dst[i] & nmask) | (src[i] & mask));
    }
}

/* =========================================================================
 * Big-Endian / Little-Endian Serialization Helpers
 * ========================================================================= */

static inline void pqc_store32_be(uint8_t out[4], uint32_t v) {
    out[0] = (uint8_t)(v >> 24);
    out[1] = (uint8_t)(v >> 16);
    out[2] = (uint8_t)(v >> 8);
    out[3] = (uint8_t)(v);
}

static inline void pqc_store64_be(uint8_t out[8], uint64_t v) {
    out[0] = (uint8_t)(v >> 56);
    out[1] = (uint8_t)(v >> 48);
    out[2] = (uint8_t)(v >> 40);
    out[3] = (uint8_t)(v >> 32);
    out[4] = (uint8_t)(v >> 24);
    out[5] = (uint8_t)(v >> 16);
    out[6] = (uint8_t)(v >> 8);
    out[7] = (uint8_t)(v);
}

static inline uint32_t pqc_load32_le(const uint8_t in[4]) {
    return ((uint32_t)in[0]) |
           ((uint32_t)in[1] << 8) |
           ((uint32_t)in[2] << 16) |
           ((uint32_t)in[3] << 24);
}

static inline uint64_t pqc_load64_le(const uint8_t in[8]) {
    return ((uint64_t)in[0]) |
           ((uint64_t)in[1] << 8) |
           ((uint64_t)in[2] << 16) |
           ((uint64_t)in[3] << 24) |
           ((uint64_t)in[4] << 32) |
           ((uint64_t)in[5] << 40) |
           ((uint64_t)in[6] << 48) |
           ((uint64_t)in[7] << 56);
}

static inline void pqc_store64_le(uint8_t out[8], uint64_t v) {
    out[0] = (uint8_t)(v);
    out[1] = (uint8_t)(v >> 8);
    out[2] = (uint8_t)(v >> 16);
    out[3] = (uint8_t)(v >> 24);
    out[4] = (uint8_t)(v >> 32);
    out[5] = (uint8_t)(v >> 40);
    out[6] = (uint8_t)(v >> 48);
    out[7] = (uint8_t)(v >> 56);
}

/** @brief Securely wipe a SHA3/SHAKE sponge context. */
static inline void pqc_sha3_wipe(sha3_ctx_t *ctx) {
    secure_memzero(ctx, sizeof(*ctx));
}

/* =========================================================================
 * Module 1: FIPS 204 ML-DSA (44 / 65 / 87)
 * ========================================================================= */

#define PQC_MLDSA44_PK_BYTES  1312u
#define PQC_MLDSA44_SK_BYTES  2560u
#define PQC_MLDSA44_SIG_BYTES 2420u

#define PQC_MLDSA65_PK_BYTES  1952u
#define PQC_MLDSA65_SK_BYTES  4032u
#define PQC_MLDSA65_SIG_BYTES 3309u

#define PQC_MLDSA87_PK_BYTES  2592u
#define PQC_MLDSA87_SK_BYTES  4896u
#define PQC_MLDSA87_SIG_BYTES 4627u

/** @stability beta */
MOONLAB_API void pqc_mldsa_ntt(int32_t a[256]);
/** @stability beta */
MOONLAB_API void pqc_mldsa_invntt_tomont(int32_t a[256]);
/** @stability beta */
MOONLAB_API void pqc_mldsa_invntt_std(int32_t a[256]);
/** @stability beta */
MOONLAB_API void pqc_mldsa_poly_pointwise_mont(int32_t c[256],
                                               const int32_t a[256],
                                               const int32_t b[256]);
/** @stability beta */
MOONLAB_API void pqc_mldsa_poly_mul_ntt(int32_t c[256],
                                        const int32_t a[256],
                                        const int32_t b[256]);

/** @stability beta */
MOONLAB_API size_t pqc_mldsa_pk_bytes(moonlab_mldsa_level_t level);
/** @stability beta */
MOONLAB_API size_t pqc_mldsa_sk_bytes(moonlab_mldsa_level_t level);
/** @stability beta */
MOONLAB_API size_t pqc_mldsa_sig_bytes(moonlab_mldsa_level_t level);

/** @stability beta */
MOONLAB_API int pqc_mldsa_fips204_keygen(moonlab_mldsa_level_t level,
                                         const uint8_t xi[32],
                                         uint8_t *pk, size_t pk_len,
                                         uint8_t *sk, size_t sk_len);
/** @stability beta */
MOONLAB_API int pqc_mldsa_fips204_sign(moonlab_mldsa_level_t level,
                                       const uint8_t *sk, size_t sk_len,
                                       const uint8_t *msg, size_t msg_len,
                                       const uint8_t *ctx, size_t ctx_len,
                                       const uint8_t rnd[32],
                                       uint8_t *sig, size_t *sig_len);
/** @stability beta */
MOONLAB_API bool pqc_mldsa_fips204_verify(moonlab_mldsa_level_t level,
                                          const uint8_t *pk, size_t pk_len,
                                          const uint8_t *msg, size_t msg_len,
                                          const uint8_t *ctx, size_t ctx_len,
                                          const uint8_t *sig, size_t sig_len);

int pqc_mldsa_struct_keygen(moonlab_mldsa_level_t level, const uint8_t seed[32],
                            moonlab_mldsa_pk_t *pk, moonlab_mldsa_sk_t *sk);
int pqc_mldsa_struct_sign(const moonlab_mldsa_sk_t *sk,
                          const uint8_t *msg, size_t msg_len,
                          moonlab_mldsa_sig_t *sig);
bool pqc_mldsa_struct_verify(const moonlab_mldsa_pk_t *pk,
                             const uint8_t *msg, size_t msg_len,
                             const moonlab_mldsa_sig_t *sig);

/* =========================================================================
 * Module 2: FIPS 205 SLH-DSA (SHAKE-128f/s, 192f/s, 256f/s)
 * ========================================================================= */

typedef enum pqc_slhdsa_variant {
    PQC_SLHDSA_SHAKE_128S = 0,
    PQC_SLHDSA_SHAKE_128F = 1,
    PQC_SLHDSA_SHAKE_192S = 2,
    PQC_SLHDSA_SHAKE_192F = 3,
    PQC_SLHDSA_SHAKE_256S = 4,
    PQC_SLHDSA_SHAKE_256F = 5
} pqc_slhdsa_variant_t;

#define PQC_SLHDSA_MAX_PK_BYTES  64u
#define PQC_SLHDSA_MAX_SK_BYTES  128u
#define PQC_SLHDSA_MAX_SIG_BYTES 49856u

/** @stability beta */
MOONLAB_API size_t pqc_slhdsa_pk_bytes(pqc_slhdsa_variant_t variant);
/** @stability beta */
MOONLAB_API size_t pqc_slhdsa_sk_bytes(pqc_slhdsa_variant_t variant);
/** @stability beta */
MOONLAB_API size_t pqc_slhdsa_sig_bytes(pqc_slhdsa_variant_t variant);

/** @stability beta */
MOONLAB_API int pqc_slhdsa_fips205_keygen(pqc_slhdsa_variant_t variant,
                                          const uint8_t *seed, size_t seed_len,
                                          uint8_t *pk, size_t pk_len,
                                          uint8_t *sk, size_t sk_len);
/** @stability beta */
MOONLAB_API int pqc_slhdsa_fips205_sign(pqc_slhdsa_variant_t variant,
                                        const uint8_t *sk, size_t sk_len,
                                        const uint8_t *msg, size_t msg_len,
                                        const uint8_t *ctx, size_t ctx_len,
                                        const uint8_t *addrnd,
                                        uint8_t *sig, size_t *sig_len);
/** @stability beta */
MOONLAB_API bool pqc_slhdsa_fips205_verify(pqc_slhdsa_variant_t variant,
                                           const uint8_t *pk, size_t pk_len,
                                           const uint8_t *msg, size_t msg_len,
                                           const uint8_t *ctx, size_t ctx_len,
                                           const uint8_t *sig, size_t sig_len);

int pqc_slhdsa_struct_keygen(moonlab_slhdsa_level_t level, const uint8_t seed[48],
                             moonlab_slhdsa_pk_t *pk, moonlab_slhdsa_sk_t *sk);
int pqc_slhdsa_struct_sign(const moonlab_slhdsa_sk_t *sk,
                           const uint8_t *msg, size_t msg_len,
                           moonlab_slhdsa_sig_t *sig);
bool pqc_slhdsa_struct_verify(const moonlab_slhdsa_pk_t *pk,
                              const uint8_t *msg, size_t msg_len,
                              const moonlab_slhdsa_sig_t *sig);

/* =========================================================================
 * Module 3: FIPS 206 FN-DSA (Falcon-512 / Falcon-1024)
 * ========================================================================= */

#define PQC_FNDSA512_SIG_MAX_BYTES  666u
#define PQC_FNDSA1024_SIG_MAX_BYTES 1280u
#define PQC_FNDSA512_BETA2          34034726ULL
#define PQC_FNDSA1024_BETA2         70265242ULL

/** @stability beta */
MOONLAB_API int pqc_fndsa_ntru_solve(size_t N, const int16_t *f, const int16_t *g,
                                     int16_t *F_out, int16_t *G_out);
/** @stability beta */
MOONLAB_API bool pqc_fndsa_verify_ntru_eq(size_t N,
                                          const int16_t *f, const int16_t *g,
                                          const int16_t *F, const int16_t *G);
void pqc_fndsa_fft(double *f, unsigned logn);
void pqc_fndsa_ifft(double *f, unsigned logn);
/** @stability beta */
MOONLAB_API size_t pqc_fndsa_comp_encode(uint8_t *out, size_t max_out_len,
                                         const int16_t *x, size_t N);
/** @stability beta */
MOONLAB_API bool pqc_fndsa_comp_decode(int16_t *x, size_t N,
                                       const uint8_t *in, size_t in_len);

int pqc_fndsa_struct_keygen(moonlab_fndsa_level_t level, const uint8_t seed[32],
                            moonlab_fndsa_pk_t *pk, moonlab_fndsa_sk_t *sk);
int pqc_fndsa_struct_sign(const moonlab_fndsa_sk_t *sk,
                          const uint8_t *msg, size_t msg_len,
                          moonlab_fndsa_sig_t *sig);
bool pqc_fndsa_struct_verify(const moonlab_fndsa_pk_t *pk,
                             const uint8_t *msg, size_t msg_len,
                             const moonlab_fndsa_sig_t *sig);

/* =========================================================================
 * Module 4: NIST HQC (128 / 192 / 256)
 * ========================================================================= */

#define PQC_HQC_MAX_N_WORDS 901u /* ceil(57637 / 64) */
#define PQC_HQC_MAX_K_BYTES 32u

typedef struct pqc_hqc_nist_pk {
    moonlab_hqc_level_t level;
    uint64_t h[PQC_HQC_MAX_N_WORDS];
    uint64_t s[PQC_HQC_MAX_N_WORDS];
} pqc_hqc_nist_pk_t;

typedef struct pqc_hqc_nist_sk {
    pqc_hqc_nist_pk_t pk;
    uint64_t x[PQC_HQC_MAX_N_WORDS];
    uint64_t y[PQC_HQC_MAX_N_WORDS];
    uint8_t sigma[PQC_HQC_MAX_K_BYTES];
} pqc_hqc_nist_sk_t;

typedef struct pqc_hqc_nist_ct {
    moonlab_hqc_level_t level;
    uint64_t u[PQC_HQC_MAX_N_WORDS];
    uint64_t v[PQC_HQC_MAX_N_WORDS];
    uint8_t salt[16];
} pqc_hqc_nist_ct_t;

/** @stability beta */
MOONLAB_API int pqc_hqc_rmrs_encode(moonlab_hqc_level_t level,
                                    const uint8_t *msg,
                                    uint64_t *cw_words);
/** @stability beta */
MOONLAB_API int pqc_hqc_rmrs_decode(moonlab_hqc_level_t level,
                                    const uint64_t *cw_words,
                                    uint8_t *msg_out);

/** @stability beta */
MOONLAB_API int pqc_hqc_nist_keygen(moonlab_hqc_level_t level,
                                    const uint8_t seed[32],
                                    pqc_hqc_nist_pk_t *pk,
                                    pqc_hqc_nist_sk_t *sk);
/** @stability beta */
MOONLAB_API int pqc_hqc_nist_encaps(const pqc_hqc_nist_pk_t *pk,
                                    const uint8_t coins[32],
                                    pqc_hqc_nist_ct_t *ct,
                                    uint8_t shared_secret[32]);
/** @stability beta */
MOONLAB_API int pqc_hqc_nist_decaps(const pqc_hqc_nist_sk_t *sk,
                                    const pqc_hqc_nist_ct_t *ct,
                                    uint8_t shared_secret[32]);

int pqc_hqc_struct_keygen(moonlab_hqc_level_t level, const uint8_t seed[32],
                          moonlab_hqc_pk_t *pk, moonlab_hqc_sk_t *sk);
int pqc_hqc_struct_encaps(const moonlab_hqc_pk_t *pk, const uint8_t coins[32],
                          moonlab_hqc_ct_t *ct, uint8_t shared_secret[32]);
int pqc_hqc_struct_decaps(const moonlab_hqc_sk_t *sk, const moonlab_hqc_ct_t *ct,
                          uint8_t shared_secret[32]);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_PQC_INTERNAL_H */
