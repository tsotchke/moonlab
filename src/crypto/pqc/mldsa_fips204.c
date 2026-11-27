/**
 * @file mldsa_fips204.c
 * @brief NIST FIPS 204 ML-DSA (44 / 65 / 87) Module-Lattice Digital Signature.
 *
 * Implements:
 *   - Exact parameter sets ML-DSA-44, ML-DSA-65, ML-DSA-87 (q = 8380417, N = 256)
 *   - Constant-time 256-point Cooley-Tukey NTT and Gentleman-Sande INTT
 *     with Montgomery arithmetic (QINV = 58728449, MONT = -4186625, zeta = 1753)
 *   - FIPS 204 Algorithms 35-40: Power2Round, Decompose, HighBits, LowBits,
 *     MakeHint, UseHint
 *   - FIPS 204 samplers: RejNTTPoly (SHAKE128), RejBoundedPoly (SHAKE256),
 *     ExpandMask (SHAKE256), SampleInBall (SHAKE256 Fisher-Yates)
 *   - FIPS 204 Pure ML-DSA domain separation (M' = 0x00 || len(ctx) || ctx || M)
 *   - Exact FIPS 204 bit-packing (pkEncode, skEncode, sigEncode, w1Encode) and decoders
 *   - Constant-time infinity-norm & hint-weight checks, zeroization of secrets
 */

#include "pqc_internal.h"

#include <stdatomic.h>
#include <stdlib.h>

#define MLDSA_N    256u
#define MLDSA_Q    8380417
#define MLDSA_D    13
#define MLDSA_ZETA 1753
#define MLDSA_QINV 58728449u       /* q^{-1} mod 2^32 */
#define MLDSA_MONT (-4186625)      /* 2^32 mod q in (-q/2, q/2) */
#define MLDSA_F_TOMONT 41978       /* (2^32)^2 / 256 mod q */
#define MLDSA_F_STD    16382       /* 2^32 / 256 mod q */

#define MLDSA_MAX_K 8u
#define MLDSA_MAX_L 7u

typedef struct mldsa_params {
    uint8_t k;
    uint8_t l;
    int32_t eta;
    size_t  tau;
    int32_t beta;
    int32_t gamma1;
    int32_t gamma2;
    size_t  omega;
    size_t  c_tilde_bytes;
    size_t  polyeta_bytes;
    size_t  polyz_bytes;
    size_t  polyw1_bytes;
    size_t  pk_bytes;
    size_t  sk_bytes;
    size_t  sig_bytes;
} mldsa_params_t;

static bool mldsa_get_params(moonlab_mldsa_level_t lvl, mldsa_params_t *p) {
    if (lvl == MOONLAB_MLDSA_44) {
        p->k = 4; p->l = 4; p->eta = 2; p->tau = 39; p->beta = 78;
        p->gamma1 = (1 << 17); p->gamma2 = (MLDSA_Q - 1) / 88; p->omega = 80;
        p->c_tilde_bytes = 32; p->polyeta_bytes = 96; p->polyz_bytes = 576;
        p->polyw1_bytes = 192;
        p->pk_bytes = PQC_MLDSA44_PK_BYTES;
        p->sk_bytes = PQC_MLDSA44_SK_BYTES;
        p->sig_bytes = PQC_MLDSA44_SIG_BYTES;
        return true;
    }
    if (lvl == MOONLAB_MLDSA_65) {
        p->k = 6; p->l = 5; p->eta = 4; p->tau = 49; p->beta = 196;
        p->gamma1 = (1 << 19); p->gamma2 = (MLDSA_Q - 1) / 32; p->omega = 55;
        p->c_tilde_bytes = 48; p->polyeta_bytes = 128; p->polyz_bytes = 640;
        p->polyw1_bytes = 128;
        p->pk_bytes = PQC_MLDSA65_PK_BYTES;
        p->sk_bytes = PQC_MLDSA65_SK_BYTES;
        p->sig_bytes = PQC_MLDSA65_SIG_BYTES;
        return true;
    }
    if (lvl == MOONLAB_MLDSA_87) {
        p->k = 8; p->l = 7; p->eta = 2; p->tau = 60; p->beta = 120;
        p->gamma1 = (1 << 19); p->gamma2 = (MLDSA_Q - 1) / 32; p->omega = 75;
        p->c_tilde_bytes = 64; p->polyeta_bytes = 96; p->polyz_bytes = 640;
        p->polyw1_bytes = 128;
        p->pk_bytes = PQC_MLDSA87_PK_BYTES;
        p->sk_bytes = PQC_MLDSA87_SK_BYTES;
        p->sig_bytes = PQC_MLDSA87_SIG_BYTES;
        return true;
    }
    return false;
}

size_t pqc_mldsa_pk_bytes(moonlab_mldsa_level_t level) {
    mldsa_params_t p;
    return mldsa_get_params(level, &p) ? p.pk_bytes : 0u;
}
size_t pqc_mldsa_sk_bytes(moonlab_mldsa_level_t level) {
    mldsa_params_t p;
    return mldsa_get_params(level, &p) ? p.sk_bytes : 0u;
}
size_t pqc_mldsa_sig_bytes(moonlab_mldsa_level_t level) {
    mldsa_params_t p;
    return mldsa_get_params(level, &p) ? p.sig_bytes : 0u;
}

/* =========================================================================
 * Modular & Montgomery Arithmetic (constant-time, UBSan-clean)
 * ========================================================================= */

static inline int32_t mldsa_mont_reduce(int64_t a) {
    int32_t t = (int32_t)((uint64_t)a * (uint64_t)MLDSA_QINV);
    return (int32_t)((a - (int64_t)t * (int64_t)MLDSA_Q) >> 32);
}

static inline int32_t mldsa_reduce32(int32_t a) {
    int32_t t = (a + (1 << 22)) >> 23;
    return a - t * MLDSA_Q;
}

static inline int32_t mldsa_caddq(int32_t a) {
    uint32_t sign = ((uint32_t)a) >> 31;
    return a + (int32_t)((0u - sign) & (uint32_t)MLDSA_Q);
}

static inline int32_t mldsa_freeze(int32_t a) {
    a = mldsa_reduce32(a);
    return mldsa_caddq(a);
}

static inline int32_t mldsa_center(int32_t a) {
    int32_t r = mldsa_freeze(a);
    uint32_t gt = pqc_ct_lt_u32((uint32_t)(MLDSA_Q / 2), (uint32_t)r);
    return r - (int32_t)(pqc_ct_mask_u32(gt) & (uint32_t)MLDSA_Q);
}

/* =========================================================================
 * FIPS 204 256-Point Cooley-Tukey NTT & Gentleman-Sande INTT
 * ========================================================================= */

static int32_t g_mldsa_zetas[256];
static atomic_int g_mldsa_zetas_ready = 0;

static uint32_t mldsa_bitrev8(uint32_t x) {
    uint32_t r = 0u;
    for (int i = 0; i < 8; ++i) {
        r = (r << 1) | ((x >> i) & 1u);
    }
    return r;
}

static int64_t mldsa_pow_mod(int64_t base, uint32_t exp) {
    int64_t res = 1;
    int64_t b = base % MLDSA_Q;
    if (b < 0) b += MLDSA_Q;
    while (exp > 0u) {
        if (exp & 1u) res = (res * b) % MLDSA_Q;
        b = (b * b) % MLDSA_Q;
        exp >>= 1;
    }
    return res;
}

static void mldsa_ensure_zetas(void) {
    if (atomic_load_explicit(&g_mldsa_zetas_ready, memory_order_acquire) == 2) {
        return;
    }
    int expected = 0;
    if (atomic_compare_exchange_strong(&g_mldsa_zetas_ready, &expected, 1)) {
        const int64_t R_mod_q = (1LL << 32) % MLDSA_Q;
        g_mldsa_zetas[0] = 0;
        for (uint32_t k = 1u; k < 256u; ++k) {
            uint32_t brv = mldsa_bitrev8(k);
            int64_t z = (mldsa_pow_mod(MLDSA_ZETA, brv) * R_mod_q) % MLDSA_Q;
            if (z > MLDSA_Q / 2) z -= MLDSA_Q;
            g_mldsa_zetas[k] = (int32_t)z;
        }
        atomic_store_explicit(&g_mldsa_zetas_ready, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&g_mldsa_zetas_ready, memory_order_acquire) != 2) {
            /* Spin until one-time init completes (< 5 microseconds). */
        }
    }
}

void pqc_mldsa_ntt(int32_t a[256]) {
    mldsa_ensure_zetas();
    size_t k = 0u;
    for (size_t len = 128u; len > 0u; len >>= 1) {
        for (size_t start = 0u; start < MLDSA_N; start += 2u * len) {
            int32_t zeta = g_mldsa_zetas[++k];
            for (size_t j = start; j < start + len; ++j) {
                int32_t t = mldsa_mont_reduce((int64_t)zeta * (int64_t)a[j + len]);
                a[j + len] = a[j] - t;
                a[j] = a[j] + t;
            }
        }
    }
}

static void mldsa_invntt_core(int32_t a[256], int32_t scale) {
    mldsa_ensure_zetas();
    for (size_t j = 0u; j < MLDSA_N; ++j) {
        a[j] = mldsa_reduce32(a[j]);
    }
    size_t k = 256u;
    for (size_t len = 1u; len < MLDSA_N; len <<= 1) {
        for (size_t start = 0u; start < MLDSA_N; start += 2u * len) {
            int32_t zeta = -g_mldsa_zetas[--k];
            for (size_t j = start; j < start + len; ++j) {
                int32_t t = a[j];
                a[j] = t + a[j + len];
                a[j + len] = t - a[j + len];
                a[j + len] = mldsa_mont_reduce((int64_t)zeta * (int64_t)a[j + len]);
            }
        }
    }
    for (size_t j = 0u; j < MLDSA_N; ++j) {
        a[j] = mldsa_mont_reduce((int64_t)scale * (int64_t)a[j]);
    }
}

void pqc_mldsa_invntt_tomont(int32_t a[256]) {
    mldsa_invntt_core(a, MLDSA_F_TOMONT);
}

void pqc_mldsa_invntt_std(int32_t a[256]) {
    mldsa_invntt_core(a, MLDSA_F_STD);
}

void pqc_mldsa_poly_pointwise_mont(int32_t c[256],
                                   const int32_t a[256],
                                   const int32_t b[256]) {
    for (size_t i = 0u; i < MLDSA_N; ++i) {
        c[i] = mldsa_mont_reduce((int64_t)a[i] * (int64_t)b[i]);
    }
}

void pqc_mldsa_poly_mul_ntt(int32_t c[256],
                            const int32_t a[256],
                            const int32_t b[256]) {
    int32_t ah[256], bh[256];
    memcpy(ah, a, sizeof(ah));
    memcpy(bh, b, sizeof(bh));
    pqc_mldsa_ntt(ah);
    pqc_mldsa_ntt(bh);
    pqc_mldsa_poly_pointwise_mont(c, ah, bh);
    pqc_mldsa_invntt_tomont(c);
    for (size_t i = 0u; i < MLDSA_N; ++i) {
        c[i] = mldsa_freeze(c[i]);
    }
    secure_memzero(ah, sizeof(ah));
    secure_memzero(bh, sizeof(bh));
}

static void poly_add(int32_t c[256], const int32_t a[256], const int32_t b[256]) {
    for (size_t i = 0u; i < MLDSA_N; ++i) c[i] = a[i] + b[i];
}
static void poly_sub(int32_t c[256], const int32_t a[256], const int32_t b[256]) {
    for (size_t i = 0u; i < MLDSA_N; ++i) c[i] = a[i] - b[i];
}
static void poly_reduce(int32_t a[256]) {
    for (size_t i = 0u; i < MLDSA_N; ++i) a[i] = mldsa_reduce32(a[i]);
}
static void poly_caddq(int32_t a[256]) {
    for (size_t i = 0u; i < MLDSA_N; ++i) a[i] = mldsa_caddq(a[i]);
}
static void poly_shiftl(int32_t a[256]) {
    for (size_t i = 0u; i < MLDSA_N; ++i) {
        a[i] = (int32_t)((uint32_t)a[i] << MLDSA_D);
    }
}

/* =========================================================================
 * FIPS 204 Algorithms 35-40: Power2Round, Decompose, HighBits, LowBits,
 *                            MakeHint, UseHint
 * ========================================================================= */

static inline int32_t mldsa_power2round(int32_t *a0, int32_t a) {
    int32_t a1 = (a + (1 << (MLDSA_D - 1)) - 1) >> MLDSA_D;
    *a0 = a - (int32_t)((uint32_t)a1 << MLDSA_D);
    return a1;
}

static inline int32_t mldsa_decompose(int32_t *a0, int32_t a, int32_t gamma2) {
    int32_t a1 = (a + 127) >> 7;
    if (gamma2 == (MLDSA_Q - 1) / 32) {
        a1 = (a1 * 1025 + (1 << 21)) >> 22;
        a1 &= 15;
    } else {
        a1 = (a1 * 11275 + (1 << 23)) >> 24;
        uint32_t eq44 = ((uint32_t)(43 - a1)) >> 31;
        a1 = (int32_t)((uint32_t)a1 & ~pqc_ct_mask_u32(eq44));
    }
    int32_t r0 = a - a1 * 2 * gamma2;
    uint32_t wrap = ((uint32_t)((MLDSA_Q - 1) / 2 - r0)) >> 31;
    r0 -= (int32_t)(pqc_ct_mask_u32(wrap) & (uint32_t)MLDSA_Q);
    *a0 = r0;
    return a1;
}

static inline uint8_t mldsa_make_hint(int32_t z, int32_t r, int32_t gamma2) {
    int32_t r0, v0;
    int32_t r1 = mldsa_decompose(&r0, mldsa_freeze(r), gamma2);
    int32_t v1 = mldsa_decompose(&v0, mldsa_freeze(r + z), gamma2);
    return (uint8_t)pqc_ct_is_nonzero_u32((uint32_t)(r1 ^ v1));
}

static inline int32_t mldsa_use_hint(int32_t a, uint8_t hint, int32_t gamma2) {
    int32_t a0;
    int32_t a1 = mldsa_decompose(&a0, mldsa_freeze(a), gamma2);
    int32_t m = (gamma2 == (MLDSA_Q - 1) / 32) ? 16 : 44;
    uint32_t pos = pqc_ct_lt_u32(0u, (uint32_t)a0) & (1u ^ (((uint32_t)a0) >> 31));
    int32_t inc = (a1 + 1 == m) ? 0 : (a1 + 1);
    int32_t dec = (a1 == 0) ? (m - 1) : (a1 - 1);
    int32_t adj = pqc_ct_cmov_i32(dec, inc, pos);
    return pqc_ct_cmov_i32(a1, adj, (uint32_t)hint);
}

/* Constant-time infinity-norm check: returns 1 if ANY |a[i]| >= bound, else 0. */
static uint32_t poly_chknorm_ct(const int32_t a[256], int32_t bound) {
    uint32_t bad = 0u;
    uint32_t b = (uint32_t)bound;
    for (size_t i = 0u; i < MLDSA_N; ++i) {
        uint32_t abs_v = pqc_ct_abs_i32(a[i]);
        bad |= pqc_ct_ge_u32(abs_v, b);
    }
    return bad;
}

/* =========================================================================
 * FIPS 204 Samplers: RejNTTPoly, RejBoundedPoly, ExpandMask, SampleInBall
 * ========================================================================= */

static void mldsa_rej_ntt_poly(const uint8_t rho[32], uint8_t i, uint8_t j, int32_t a[256]) {
    uint8_t in[34];
    memcpy(in, rho, 32);
    in[32] = j;
    in[33] = i;
    sha3_ctx_t ctx;
    shake128_init(&ctx);
    sha3_update(&ctx, in, sizeof(in));

    uint8_t buf[168];
    size_t ctr = 0u;
    while (ctr < MLDSA_N) {
        shake_squeeze(&ctx, buf, sizeof(buf));
        for (size_t pos = 0u; pos + 3u <= sizeof(buf) && ctr < MLDSA_N; pos += 3u) {
            uint32_t t = ((uint32_t)buf[pos]) |
                         ((uint32_t)buf[pos + 1u] << 8) |
                         (((uint32_t)buf[pos + 2u] & 0x7Fu) << 16);
            if (t < (uint32_t)MLDSA_Q) {
                a[ctr++] = (int32_t)t;
            }
        }
    }
    pqc_sha3_wipe(&ctx);
}

static void mldsa_rej_bounded_poly(const uint8_t rho_p[64], uint16_t nonce,
                                   int32_t eta, int32_t a[256]) {
    uint8_t in[66];
    memcpy(in, rho_p, 64);
    in[64] = (uint8_t)(nonce & 0xFFu);
    in[65] = (uint8_t)(nonce >> 8);
    sha3_ctx_t ctx;
    shake256_init(&ctx);
    sha3_update(&ctx, in, sizeof(in));

    uint8_t buf[136];
    size_t ctr = 0u;
    while (ctr < MLDSA_N) {
        shake_squeeze(&ctx, buf, sizeof(buf));
        for (size_t pos = 0u; pos < sizeof(buf) && ctr < MLDSA_N; ++pos) {
            uint32_t t0 = buf[pos] & 0x0Fu;
            uint32_t t1 = buf[pos] >> 4;
            if (eta == 2) {
                if (t0 < 15u) {
                    t0 = t0 - ((205u * t0) >> 10) * 5u;
                    a[ctr++] = 2 - (int32_t)t0;
                }
                if (t1 < 15u && ctr < MLDSA_N) {
                    t1 = t1 - ((205u * t1) >> 10) * 5u;
                    a[ctr++] = 2 - (int32_t)t1;
                }
            } else {
                if (t0 < 9u) a[ctr++] = 4 - (int32_t)t0;
                if (t1 < 9u && ctr < MLDSA_N) a[ctr++] = 4 - (int32_t)t1;
            }
        }
    }
    secure_memzero(in, sizeof(in));
    secure_memzero(buf, sizeof(buf));
    pqc_sha3_wipe(&ctx);
}

static void mldsa_polyz_unpack(int32_t r[256], const uint8_t *a, int32_t gamma1) {
    if (gamma1 == (1 << 17)) {
        for (size_t i = 0u; i < MLDSA_N / 4u; ++i) {
            uint32_t v0 = ((uint32_t)a[9u * i + 0u]) |
                          ((uint32_t)a[9u * i + 1u] << 8) |
                          (((uint32_t)a[9u * i + 2u] & 0x03u) << 16);
            uint32_t v1 = ((uint32_t)a[9u * i + 2u] >> 2) |
                          ((uint32_t)a[9u * i + 3u] << 6) |
                          (((uint32_t)a[9u * i + 4u] & 0x0Fu) << 14);
            uint32_t v2 = ((uint32_t)a[9u * i + 4u] >> 4) |
                          ((uint32_t)a[9u * i + 5u] << 4) |
                          (((uint32_t)a[9u * i + 6u] & 0x3Fu) << 12);
            uint32_t v3 = ((uint32_t)a[9u * i + 6u] >> 6) |
                          ((uint32_t)a[9u * i + 7u] << 2) |
                          ((uint32_t)a[9u * i + 8u] << 10);
            r[4u * i + 0u] = gamma1 - (int32_t)v0;
            r[4u * i + 1u] = gamma1 - (int32_t)v1;
            r[4u * i + 2u] = gamma1 - (int32_t)v2;
            r[4u * i + 3u] = gamma1 - (int32_t)v3;
        }
    } else {
        for (size_t i = 0u; i < MLDSA_N / 2u; ++i) {
            uint32_t v0 = ((uint32_t)a[5u * i + 0u]) |
                          ((uint32_t)a[5u * i + 1u] << 8) |
                          (((uint32_t)a[5u * i + 2u] & 0x0Fu) << 16);
            uint32_t v1 = ((uint32_t)a[5u * i + 2u] >> 4) |
                          ((uint32_t)a[5u * i + 3u] << 4) |
                          ((uint32_t)a[5u * i + 4u] << 12);
            r[2u * i + 0u] = gamma1 - (int32_t)v0;
            r[2u * i + 1u] = gamma1 - (int32_t)v1;
        }
    }
}

static void mldsa_polyz_pack(uint8_t *r, const int32_t a[256], int32_t gamma1) {
    if (gamma1 == (1 << 17)) {
        for (size_t i = 0u; i < MLDSA_N / 4u; ++i) {
            uint32_t t0 = (uint32_t)(gamma1 - a[4u * i + 0u]);
            uint32_t t1 = (uint32_t)(gamma1 - a[4u * i + 1u]);
            uint32_t t2 = (uint32_t)(gamma1 - a[4u * i + 2u]);
            uint32_t t3 = (uint32_t)(gamma1 - a[4u * i + 3u]);
            r[9u * i + 0u] = (uint8_t)t0;
            r[9u * i + 1u] = (uint8_t)(t0 >> 8);
            r[9u * i + 2u] = (uint8_t)((t0 >> 16) | (t1 << 2));
            r[9u * i + 3u] = (uint8_t)(t1 >> 6);
            r[9u * i + 4u] = (uint8_t)((t1 >> 14) | (t2 << 4));
            r[9u * i + 5u] = (uint8_t)(t2 >> 4);
            r[9u * i + 6u] = (uint8_t)((t2 >> 12) | (t3 << 6));
            r[9u * i + 7u] = (uint8_t)(t3 >> 2);
            r[9u * i + 8u] = (uint8_t)(t3 >> 10);
        }
    } else {
        for (size_t i = 0u; i < MLDSA_N / 2u; ++i) {
            uint32_t t0 = (uint32_t)(gamma1 - a[2u * i + 0u]);
            uint32_t t1 = (uint32_t)(gamma1 - a[2u * i + 1u]);
            r[5u * i + 0u] = (uint8_t)t0;
            r[5u * i + 1u] = (uint8_t)(t0 >> 8);
            r[5u * i + 2u] = (uint8_t)((t0 >> 16) | (t1 << 4));
            r[5u * i + 3u] = (uint8_t)(t1 >> 4);
            r[5u * i + 4u] = (uint8_t)(t1 >> 12);
        }
    }
}

static void mldsa_expand_mask(const uint8_t rho_pp[64], uint16_t nonce,
                              const mldsa_params_t *p, int32_t y[256]) {
    uint8_t in[66];
    uint8_t buf[640];
    memcpy(in, rho_pp, 64);
    in[64] = (uint8_t)(nonce & 0xFFu);
    in[65] = (uint8_t)(nonce >> 8);
    shake256(in, sizeof(in), buf, p->polyz_bytes);
    mldsa_polyz_unpack(y, buf, p->gamma1);
    secure_memzero(in, sizeof(in));
    secure_memzero(buf, sizeof(buf));
}

static void mldsa_sample_in_ball(const uint8_t *c_tilde, size_t c_tilde_bytes,
                                 size_t tau, int32_t c[256]) {
    memset(c, 0, MLDSA_N * sizeof(int32_t));
    sha3_ctx_t ctx;
    shake256_init(&ctx);
    sha3_update(&ctx, c_tilde, c_tilde_bytes);
    uint8_t sign_buf[8];
    shake_squeeze(&ctx, sign_buf, 8u);
    uint64_t signs = pqc_load64_le(sign_buf);

    for (size_t i = MLDSA_N - tau; i < MLDSA_N; ++i) {
        uint8_t b = 0u;
        do {
            shake_squeeze(&ctx, &b, 1u);
        } while ((size_t)b > i);
        c[i] = c[b];
        c[b] = 1 - 2 * (int32_t)(signs & 1ULL);
        signs >>= 1;
    }
    pqc_sha3_wipe(&ctx);
}

/* =========================================================================
 * FIPS 204 Bit-Packing: t1, t0, eta, w1, pkEncode, skEncode, sigEncode
 * ========================================================================= */

static void mldsa_polyt1_pack(uint8_t r[320], const int32_t a[256]) {
    for (size_t i = 0u; i < MLDSA_N / 4u; ++i) {
        uint32_t a0 = (uint32_t)a[4u * i + 0u];
        uint32_t a1 = (uint32_t)a[4u * i + 1u];
        uint32_t a2 = (uint32_t)a[4u * i + 2u];
        uint32_t a3 = (uint32_t)a[4u * i + 3u];
        r[5u * i + 0u] = (uint8_t)a0;
        r[5u * i + 1u] = (uint8_t)((a0 >> 8) | (a1 << 2));
        r[5u * i + 2u] = (uint8_t)((a1 >> 6) | (a2 << 4));
        r[5u * i + 3u] = (uint8_t)((a2 >> 4) | (a3 << 6));
        r[5u * i + 4u] = (uint8_t)(a3 >> 2);
    }
}

static void mldsa_polyt1_unpack(int32_t r[256], const uint8_t a[320]) {
    for (size_t i = 0u; i < MLDSA_N / 4u; ++i) {
        r[4u * i + 0u] = (int32_t)((((uint32_t)a[5u * i + 0u]) | ((uint32_t)a[5u * i + 1u] << 8)) & 0x3FFu);
        r[4u * i + 1u] = (int32_t)((((uint32_t)a[5u * i + 1u] >> 2) | ((uint32_t)a[5u * i + 2u] << 6)) & 0x3FFu);
        r[4u * i + 2u] = (int32_t)((((uint32_t)a[5u * i + 2u] >> 4) | ((uint32_t)a[5u * i + 3u] << 4)) & 0x3FFu);
        r[4u * i + 3u] = (int32_t)((((uint32_t)a[5u * i + 3u] >> 6) | ((uint32_t)a[5u * i + 4u] << 2)) & 0x3FFu);
    }
}

static void mldsa_polyt0_pack(uint8_t r[416], const int32_t a[256]) {
    const int32_t half = 1 << (MLDSA_D - 1);
    for (size_t i = 0u; i < MLDSA_N / 8u; ++i) {
        uint32_t t[8];
        for (size_t j = 0u; j < 8u; ++j) t[j] = (uint32_t)(half - a[8u * i + j]);
        r[13u * i + 0u]  = (uint8_t)t[0];
        r[13u * i + 1u]  = (uint8_t)((t[0] >> 8) | (t[1] << 5));
        r[13u * i + 2u]  = (uint8_t)(t[1] >> 3);
        r[13u * i + 3u]  = (uint8_t)((t[1] >> 11) | (t[2] << 2));
        r[13u * i + 4u]  = (uint8_t)((t[2] >> 6) | (t[3] << 7));
        r[13u * i + 5u]  = (uint8_t)(t[3] >> 1);
        r[13u * i + 6u]  = (uint8_t)((t[3] >> 9) | (t[4] << 4));
        r[13u * i + 7u]  = (uint8_t)(t[4] >> 4);
        r[13u * i + 8u]  = (uint8_t)((t[4] >> 12) | (t[5] << 1));
        r[13u * i + 9u]  = (uint8_t)((t[5] >> 7) | (t[6] << 6));
        r[13u * i + 10u] = (uint8_t)(t[6] >> 2);
        r[13u * i + 11u] = (uint8_t)((t[6] >> 10) | (t[7] << 3));
        r[13u * i + 12u] = (uint8_t)(t[7] >> 5);
    }
}

static void mldsa_polyt0_unpack(int32_t r[256], const uint8_t a[416]) {
    const int32_t half = 1 << (MLDSA_D - 1);
    for (size_t i = 0u; i < MLDSA_N / 8u; ++i) {
        uint32_t t[8];
        t[0] = (((uint32_t)a[13u * i + 0u]) | ((uint32_t)a[13u * i + 1u] << 8)) & 0x1FFFu;
        t[1] = (((uint32_t)a[13u * i + 1u] >> 5) | ((uint32_t)a[13u * i + 2u] << 3) | ((uint32_t)a[13u * i + 3u] << 11)) & 0x1FFFu;
        t[2] = (((uint32_t)a[13u * i + 3u] >> 2) | ((uint32_t)a[13u * i + 4u] << 6)) & 0x1FFFu;
        t[3] = (((uint32_t)a[13u * i + 4u] >> 7) | ((uint32_t)a[13u * i + 5u] << 1) | ((uint32_t)a[13u * i + 6u] << 9)) & 0x1FFFu;
        t[4] = (((uint32_t)a[13u * i + 6u] >> 4) | ((uint32_t)a[13u * i + 7u] << 4) | ((uint32_t)a[13u * i + 8u] << 12)) & 0x1FFFu;
        t[5] = (((uint32_t)a[13u * i + 8u] >> 1) | ((uint32_t)a[13u * i + 9u] << 7)) & 0x1FFFu;
        t[6] = (((uint32_t)a[13u * i + 9u] >> 6) | ((uint32_t)a[13u * i + 10u] << 2) | ((uint32_t)a[13u * i + 11u] << 10)) & 0x1FFFu;
        t[7] = (((uint32_t)a[13u * i + 11u] >> 3) | ((uint32_t)a[13u * i + 12u] << 5)) & 0x1FFFu;
        for (size_t j = 0u; j < 8u; ++j) r[8u * i + j] = half - (int32_t)t[j];
    }
}

static void mldsa_polyeta_pack(uint8_t *r, const int32_t a[256], int32_t eta) {
    if (eta == 2) {
        for (size_t i = 0u; i < MLDSA_N / 8u; ++i) {
            uint8_t t[8];
            for (size_t j = 0u; j < 8u; ++j) t[j] = (uint8_t)(eta - a[8u * i + j]);
            r[3u * i + 0u] = (uint8_t)(t[0] | (t[1] << 3) | (t[2] << 6));
            r[3u * i + 1u] = (uint8_t)((t[2] >> 2) | (t[3] << 1) | (t[4] << 4) | (t[5] << 7));
            r[3u * i + 2u] = (uint8_t)((t[5] >> 1) | (t[6] << 2) | (t[7] << 5));
        }
    } else {
        for (size_t i = 0u; i < MLDSA_N / 2u; ++i) {
            uint8_t t0 = (uint8_t)(eta - a[2u * i + 0u]);
            uint8_t t1 = (uint8_t)(eta - a[2u * i + 1u]);
            r[i] = (uint8_t)(t0 | (t1 << 4));
        }
    }
}

static void mldsa_polyeta_unpack(int32_t r[256], const uint8_t *a, int32_t eta) {
    if (eta == 2) {
        for (size_t i = 0u; i < MLDSA_N / 8u; ++i) {
            uint8_t t[8];
            t[0] = a[3u * i + 0u] & 7u;
            t[1] = (a[3u * i + 0u] >> 3) & 7u;
            t[2] = ((a[3u * i + 0u] >> 6) | (a[3u * i + 1u] << 2)) & 7u;
            t[3] = (a[3u * i + 1u] >> 1) & 7u;
            t[4] = (a[3u * i + 1u] >> 4) & 7u;
            t[5] = ((a[3u * i + 1u] >> 7) | (a[3u * i + 2u] << 1)) & 7u;
            t[6] = (a[3u * i + 2u] >> 2) & 7u;
            t[7] = (a[3u * i + 2u] >> 5) & 7u;
            for (size_t j = 0u; j < 8u; ++j) r[8u * i + j] = eta - (int32_t)t[j];
        }
    } else {
        for (size_t i = 0u; i < MLDSA_N / 2u; ++i) {
            r[2u * i + 0u] = eta - (int32_t)(a[i] & 0x0Fu);
            r[2u * i + 1u] = eta - (int32_t)(a[i] >> 4);
        }
    }
}

static void mldsa_polyw1_pack(uint8_t *r, const int32_t a[256], int32_t gamma2) {
    if (gamma2 == (MLDSA_Q - 1) / 88) {
        for (size_t i = 0u; i < MLDSA_N / 4u; ++i) {
            uint32_t a0 = (uint32_t)a[4u * i + 0u];
            uint32_t a1 = (uint32_t)a[4u * i + 1u];
            uint32_t a2 = (uint32_t)a[4u * i + 2u];
            uint32_t a3 = (uint32_t)a[4u * i + 3u];
            r[3u * i + 0u] = (uint8_t)(a0 | (a1 << 6));
            r[3u * i + 1u] = (uint8_t)((a1 >> 2) | (a2 << 4));
            r[3u * i + 2u] = (uint8_t)((a2 >> 4) | (a3 << 2));
        }
    } else {
        for (size_t i = 0u; i < MLDSA_N / 2u; ++i) {
            r[i] = (uint8_t)((uint32_t)a[2u * i + 0u] | ((uint32_t)a[2u * i + 1u] << 4));
        }
    }
}

static void mldsa_compute_mu(const uint8_t tr[64],
                             const uint8_t *msg, size_t msg_len,
                             const uint8_t *ctx, size_t ctx_len,
                             uint8_t mu[64]) {
    /* Pure ML-DSA domain separation (FIPS 204 Alg. 2 & 3):
     * M' = 0x00 || len(ctx) || ctx || M */
    uint8_t prefix[2] = { 0x00u, (uint8_t)ctx_len };
    sha3_ctx_t sh;
    shake256_init(&sh);
    sha3_update(&sh, tr, 64u);
    sha3_update(&sh, prefix, 2u);
    if (ctx_len > 0u) sha3_update(&sh, ctx, ctx_len);
    if (msg_len > 0u) sha3_update(&sh, msg, msg_len);
    shake_squeeze(&sh, mu, 64u);
    pqc_sha3_wipe(&sh);
}

static void mldsa_expand_matrix_a(const uint8_t rho[32], const mldsa_params_t *p,
                                  int32_t (*A)[MLDSA_MAX_L][MLDSA_N]) {
    for (size_t i = 0u; i < p->k; ++i) {
        for (size_t j = 0u; j < p->l; ++j) {
            mldsa_rej_ntt_poly(rho, (uint8_t)i, (uint8_t)j, A[i][j]);
        }
    }
}

static void mldsa_compute_w_w1(const mldsa_params_t *p,
                               int32_t (*const A)[MLDSA_MAX_L][MLDSA_N],
                               const int32_t yhat[MLDSA_MAX_L][MLDSA_N],
                               int32_t w[MLDSA_MAX_K][MLDSA_N],
                               int32_t w1[MLDSA_MAX_K][MLDSA_N],
                               uint8_t w1_packed[MLDSA_MAX_K * 192u]) {
    int32_t tmp[MLDSA_N];
    for (size_t i = 0u; i < p->k; ++i) {
        memset(w[i], 0, sizeof(w[i]));
        for (size_t j = 0u; j < p->l; ++j) {
            pqc_mldsa_poly_pointwise_mont(tmp, A[i][j], yhat[j]);
            poly_add(w[i], w[i], tmp);
        }
        poly_reduce(w[i]);
        pqc_mldsa_invntt_tomont(w[i]);
        poly_caddq(w[i]);
        for (size_t n = 0u; n < MLDSA_N; ++n) {
            int32_t w0_unused;
            w1[i][n] = mldsa_decompose(&w0_unused, mldsa_freeze(w[i][n]), p->gamma2);
        }
        mldsa_polyw1_pack(w1_packed + i * p->polyw1_bytes, w1[i], p->gamma2);
    }
    secure_memzero(tmp, sizeof(tmp));
}

/* =========================================================================
 * Full FIPS 204 Byte-Serialized KeyGen / Sign / Verify
 * ========================================================================= */

int pqc_mldsa_fips204_keygen(moonlab_mldsa_level_t level,
                             const uint8_t xi[32],
                             uint8_t *pk, size_t pk_len,
                             uint8_t *sk, size_t sk_len) {
    mldsa_params_t p;
    if (!xi || !pk || !sk || !mldsa_get_params(level, &p)) return -1;
    if (pk_len < p.pk_bytes || sk_len < p.sk_bytes) return -1;

    /* FIPS 204 Algorithm 6: (rho, rho', K) = H(xi || k || l, 128) */
    uint8_t seed_in[34];
    uint8_t expanded[128];
    memcpy(seed_in, xi, 32u);
    seed_in[32] = p.k;
    seed_in[33] = p.l;
    shake256(seed_in, sizeof(seed_in), expanded, sizeof(expanded));

    const uint8_t *rho   = expanded;
    const uint8_t *rho_p = expanded + 32;
    const uint8_t *key_k = expanded + 96;

    int32_t s1[MLDSA_MAX_L][MLDSA_N], s1hat[MLDSA_MAX_L][MLDSA_N];
    int32_t s2[MLDSA_MAX_K][MLDSA_N];
    int32_t t1[MLDSA_MAX_K][MLDSA_N], t0[MLDSA_MAX_K][MLDSA_N];
    int32_t aij[MLDSA_N], prod[MLDSA_N], acc[MLDSA_N];

    for (size_t j = 0u; j < p.l; ++j) {
        mldsa_rej_bounded_poly(rho_p, (uint16_t)j, p.eta, s1[j]);
        memcpy(s1hat[j], s1[j], sizeof(s1hat[j]));
        pqc_mldsa_ntt(s1hat[j]);
    }
    for (size_t i = 0u; i < p.k; ++i) {
        mldsa_rej_bounded_poly(rho_p, (uint16_t)(p.l + i), p.eta, s2[i]);
    }

    /* t = invNTT(A_hat * s1_hat) + s2; (t1, t0) = Power2Round(t) */
    for (size_t i = 0u; i < p.k; ++i) {
        memset(acc, 0, sizeof(acc));
        for (size_t j = 0u; j < p.l; ++j) {
            mldsa_rej_ntt_poly(rho, (uint8_t)i, (uint8_t)j, aij);
            pqc_mldsa_poly_pointwise_mont(prod, aij, s1hat[j]);
            poly_add(acc, acc, prod);
        }
        poly_reduce(acc);
        pqc_mldsa_invntt_tomont(acc);
        poly_add(acc, acc, s2[i]);
        poly_caddq(acc);
        for (size_t n = 0u; n < MLDSA_N; ++n) t1[i][n] = mldsa_power2round(&t0[i][n], mldsa_freeze(acc[n]));
    }

    memcpy(pk, rho, 32u);
    for (size_t i = 0u; i < p.k; ++i) mldsa_polyt1_pack(pk + 32u + i * 320u, t1[i]);

    uint8_t tr[64];
    shake256(pk, p.pk_bytes, tr, sizeof(tr));

    uint8_t *sp = sk;
    memcpy(sp, rho, 32u); sp += 32u;
    memcpy(sp, key_k, 32u); sp += 32u;
    memcpy(sp, tr, 64u); sp += 64u;
    for (size_t j = 0u; j < p.l; ++j) { mldsa_polyeta_pack(sp, s1[j], p.eta); sp += p.polyeta_bytes; }
    for (size_t i = 0u; i < p.k; ++i) { mldsa_polyeta_pack(sp, s2[i], p.eta); sp += p.polyeta_bytes; }
    for (size_t i = 0u; i < p.k; ++i) { mldsa_polyt0_pack(sp, t0[i]); sp += 416u; }

    secure_memzero(seed_in, sizeof(seed_in)); secure_memzero(expanded, sizeof(expanded));
    secure_memzero(s1, sizeof(s1));           secure_memzero(s1hat, sizeof(s1hat));
    secure_memzero(s2, sizeof(s2));           secure_memzero(t0, sizeof(t0));
    secure_memzero(prod, sizeof(prod));       secure_memzero(acc, sizeof(acc));
    return 0;
}

int pqc_mldsa_fips204_sign(moonlab_mldsa_level_t level,
                           const uint8_t *sk, size_t sk_len,
                           const uint8_t *msg, size_t msg_len,
                           const uint8_t *ctx, size_t ctx_len,
                           const uint8_t rnd[32],
                           uint8_t *sig, size_t *sig_len) {
    mldsa_params_t p;
    if (!sk || (!msg && msg_len > 0u) || (!ctx && ctx_len > 0u) || ctx_len > 255u ||
        !sig || !sig_len || !mldsa_get_params(level, &p)) {
        return -1;
    }
    if (sk_len < p.sk_bytes || *sig_len < p.sig_bytes) return -1;

    uint8_t rho[32], key_k[32], tr[64];
    int32_t s1[MLDSA_MAX_L][MLDSA_N], s2[MLDSA_MAX_K][MLDSA_N], t0[MLDSA_MAX_K][MLDSA_N];
    const uint8_t *sp = sk;
    memcpy(rho, sp, 32u); sp += 32u;
    memcpy(key_k, sp, 32u); sp += 32u;
    memcpy(tr, sp, 64u); sp += 64u;
    for (size_t j = 0u; j < p.l; ++j) {
        mldsa_polyeta_unpack(s1[j], sp, p.eta); sp += p.polyeta_bytes; pqc_mldsa_ntt(s1[j]);
    }
    for (size_t i = 0u; i < p.k; ++i) {
        mldsa_polyeta_unpack(s2[i], sp, p.eta); sp += p.polyeta_bytes; pqc_mldsa_ntt(s2[i]);
    }
    for (size_t i = 0u; i < p.k; ++i) {
        mldsa_polyt0_unpack(t0[i], sp); sp += 416u; pqc_mldsa_ntt(t0[i]);
    }

    uint8_t mu[64], rho_pp[64];
    mldsa_compute_mu(tr, msg, msg_len, ctx, ctx_len, mu);

    uint8_t zero_rnd[32] = {0};
    const uint8_t *rnd_use = rnd ? rnd : zero_rnd;
    sha3_ctx_t sh;
    shake256_init(&sh);
    sha3_update(&sh, key_k, 32u);
    sha3_update(&sh, rnd_use, 32u);
    sha3_update(&sh, mu, 64u);
    shake_squeeze(&sh, rho_pp, 64u);
    pqc_sha3_wipe(&sh);

    int32_t (*A)[MLDSA_MAX_L][MLDSA_N] =
        (int32_t (*)[MLDSA_MAX_L][MLDSA_N])malloc(MLDSA_MAX_K * sizeof(*A));
    if (!A) {
        secure_memzero(s1, sizeof(s1)); secure_memzero(s2, sizeof(s2));
        secure_memzero(t0, sizeof(t0)); secure_memzero(key_k, sizeof(key_k));
        secure_memzero(rho_pp, sizeof(rho_pp));
        return -1;
    }
    mldsa_expand_matrix_a(rho, &p, A);

    int32_t y[MLDSA_MAX_L][MLDSA_N], yhat[MLDSA_MAX_L][MLDSA_N];
    int32_t w[MLDSA_MAX_K][MLDSA_N], w1[MLDSA_MAX_K][MLDSA_N];
    int32_t z[MLDSA_MAX_L][MLDSA_N], cs2[MLDSA_MAX_K][MLDSA_N], ct0[MLDSA_MAX_K][MLDSA_N];
    int32_t c[MLDSA_N], chat[MLDSA_N];
    uint8_t w1_packed[MLDSA_MAX_K * 192u], c_tilde[64], hints[MLDSA_MAX_K][MLDSA_N];
    int status = -1;

    for (uint16_t kappa = 0u; kappa < 4096u; kappa = (uint16_t)(kappa + p.l)) {
        for (size_t j = 0u; j < p.l; ++j) {
            mldsa_expand_mask(rho_pp, (uint16_t)(kappa + j), &p, y[j]);
            memcpy(yhat[j], y[j], sizeof(yhat[j]));
            pqc_mldsa_ntt(yhat[j]);
        }
        mldsa_compute_w_w1(&p, A, yhat, w, w1, w1_packed);

        shake256_init(&sh);
        sha3_update(&sh, mu, 64u);
        sha3_update(&sh, w1_packed, p.k * p.polyw1_bytes);
        shake_squeeze(&sh, c_tilde, p.c_tilde_bytes);
        pqc_sha3_wipe(&sh);

        mldsa_sample_in_ball(c_tilde, p.c_tilde_bytes, p.tau, c);
        memcpy(chat, c, sizeof(chat));
        pqc_mldsa_ntt(chat);

        uint32_t reject = 0u;
        for (size_t j = 0u; j < p.l; ++j) {
            pqc_mldsa_poly_pointwise_mont(z[j], chat, s1[j]);
            pqc_mldsa_invntt_tomont(z[j]);
            poly_add(z[j], z[j], y[j]);
            poly_reduce(z[j]);
            reject |= poly_chknorm_ct(z[j], p.gamma1 - p.beta);
        }
        if (reject) continue;

        for (size_t i = 0u; i < p.k; ++i) {
            pqc_mldsa_poly_pointwise_mont(cs2[i], chat, s2[i]);
            pqc_mldsa_invntt_tomont(cs2[i]);
            int32_t r0_poly[MLDSA_N];
            for (size_t n = 0u; n < MLDSA_N; ++n) {
                (void)mldsa_decompose(&r0_poly[n], mldsa_freeze(w[i][n] - cs2[i][n]), p.gamma2);
            }
            reject |= poly_chknorm_ct(r0_poly, p.gamma2 - p.beta);
        }
        if (reject) continue;

        size_t hint_weight = 0u;
        for (size_t i = 0u; i < p.k; ++i) {
            pqc_mldsa_poly_pointwise_mont(ct0[i], chat, t0[i]);
            pqc_mldsa_invntt_tomont(ct0[i]);
            poly_reduce(ct0[i]);
            reject |= poly_chknorm_ct(ct0[i], p.gamma2);
            for (size_t n = 0u; n < MLDSA_N; ++n) {
                hints[i][n] = mldsa_make_hint(-ct0[i][n], mldsa_freeze(w[i][n] - cs2[i][n] + ct0[i][n]), p.gamma2);
                hint_weight += hints[i][n];
            }
        }
        if (reject || hint_weight > p.omega) continue;

        uint8_t *out = sig;
        memcpy(out, c_tilde, p.c_tilde_bytes); out += p.c_tilde_bytes;
        for (size_t j = 0u; j < p.l; ++j) { mldsa_polyz_pack(out, z[j], p.gamma1); out += p.polyz_bytes; }
        memset(out, 0, p.omega + p.k);
        size_t idx = 0u;
        for (size_t i = 0u; i < p.k; ++i) {
            for (size_t n = 0u; n < MLDSA_N; ++n) { if (hints[i][n]) out[idx++] = (uint8_t)n; }
            out[p.omega + i] = (uint8_t)idx;
        }
        *sig_len = p.sig_bytes;
        status = 0;
        break;
    }

    free(A);
    secure_memzero(s1, sizeof(s1)); secure_memzero(s2, sizeof(s2));
    secure_memzero(t0, sizeof(t0)); secure_memzero(key_k, sizeof(key_k));
    secure_memzero(rho_pp, sizeof(rho_pp)); secure_memzero(y, sizeof(y));
    secure_memzero(yhat, sizeof(yhat)); secure_memzero(z, sizeof(z));
    secure_memzero(cs2, sizeof(cs2)); secure_memzero(ct0, sizeof(ct0));
    return status;
}

bool pqc_mldsa_fips204_verify(moonlab_mldsa_level_t level,
                              const uint8_t *pk, size_t pk_len,
                              const uint8_t *msg, size_t msg_len,
                              const uint8_t *ctx, size_t ctx_len,
                              const uint8_t *sig, size_t sig_len) {
    mldsa_params_t p;
    if (!pk || (!msg && msg_len > 0u) || (!ctx && ctx_len > 0u) || ctx_len > 255u ||
        !sig || !mldsa_get_params(level, &p)) {
        return false;
    }
    if (pk_len != p.pk_bytes || sig_len != p.sig_bytes) return false;

    const uint8_t *rho = pk;
    int32_t t1[MLDSA_MAX_K][MLDSA_N];
    for (size_t i = 0u; i < p.k; ++i) {
        mldsa_polyt1_unpack(t1[i], pk + 32u + i * 320u);
    }

    const uint8_t *c_tilde = sig;
    const uint8_t *sp = sig + p.c_tilde_bytes;
    int32_t z[MLDSA_MAX_L][MLDSA_N];
    for (size_t j = 0u; j < p.l; ++j) {
        mldsa_polyz_unpack(z[j], sp, p.gamma1);
        sp += p.polyz_bytes;
        if (poly_chknorm_ct(z[j], p.gamma1 - p.beta)) return false;
    }

    /* Decode hints & validate canonical ordering (FIPS 204 Algorithm 21) */
    uint8_t hints[MLDSA_MAX_K][MLDSA_N];
    memset(hints, 0, sizeof(hints));
    size_t k_idx = 0u;
    for (size_t i = 0u; i < p.k; ++i) {
        size_t lim = sp[p.omega + i];
        if (lim < k_idx || lim > p.omega) return false;
        for (size_t j = k_idx; j < lim; ++j) {
            if (j > k_idx && sp[j] <= sp[j - 1u]) return false;
            hints[i][sp[j]] = 1u;
        }
        k_idx = lim;
    }
    for (size_t j = k_idx; j < p.omega; ++j) {
        if (sp[j] != 0u) return false;
    }

    uint8_t tr[64], mu[64], c_check[64];
    shake256(pk, p.pk_bytes, tr, sizeof(tr));
    mldsa_compute_mu(tr, msg, msg_len, ctx, ctx_len, mu);

    int32_t c[MLDSA_N], aij[MLDSA_N], prod[MLDSA_N], acc[MLDSA_N], ct1[MLDSA_N];
    int32_t w1_prime[MLDSA_N];
    uint8_t w1_packed[MLDSA_MAX_K * 192u];

    mldsa_sample_in_ball(c_tilde, p.c_tilde_bytes, p.tau, c);
    pqc_mldsa_ntt(c);
    for (size_t j = 0u; j < p.l; ++j) pqc_mldsa_ntt(z[j]);

    for (size_t i = 0u; i < p.k; ++i) {
        memset(acc, 0, sizeof(acc));
        for (size_t j = 0u; j < p.l; ++j) {
            mldsa_rej_ntt_poly(rho, (uint8_t)i, (uint8_t)j, aij);
            pqc_mldsa_poly_pointwise_mont(prod, aij, z[j]);
            poly_add(acc, acc, prod);
        }
        poly_shiftl(t1[i]);
        pqc_mldsa_ntt(t1[i]);
        pqc_mldsa_poly_pointwise_mont(ct1, c, t1[i]);
        poly_sub(acc, acc, ct1);
        poly_reduce(acc);
        pqc_mldsa_invntt_tomont(acc);
        poly_caddq(acc);

        for (size_t n = 0u; n < MLDSA_N; ++n) {
            w1_prime[n] = mldsa_use_hint(acc[n], hints[i][n], p.gamma2);
        }
        mldsa_polyw1_pack(w1_packed + i * p.polyw1_bytes, w1_prime, p.gamma2);
    }

    sha3_ctx_t sh;
    shake256_init(&sh);
    sha3_update(&sh, mu, 64u);
    sha3_update(&sh, w1_packed, p.k * p.polyw1_bytes);
    shake_squeeze(&sh, c_check, p.c_tilde_bytes);
    pqc_sha3_wipe(&sh);

    return pqc_ct_eq(c_check, c_tilde, p.c_tilde_bytes) == 1;
}

/* =========================================================================
 * Public Struct API Implementation (pqc_suite.h compatibility)
 * Uses exact FIPS 204 NTT, Montgomery arithmetic, samplers, Decompose,
 * w1Encode, Pure ML-DSA domain separation, constant-time checks, zeroize.
 * ========================================================================= */

static void mldsa_struct_compute_tr(const mldsa_params_t *p,
                                    const uint8_t rho[32],
                                    const int32_t t[8][MLDSA_N],
                                    uint8_t tr[64]) {
    /* Bind rho and every bit of every full public-key coefficient t[i][n]
     * stored in moonlab_mldsa_pk_t so any 1-bit tamper in pk->t changes tr/mu. */
    sha3_ctx_t sh;
    uint8_t le[4];
    shake256_init(&sh);
    sha3_update(&sh, rho, 32u);
    for (size_t i = 0u; i < p->k; ++i) {
        for (size_t n = 0u; n < MLDSA_N; ++n) {
            uint32_t v = (uint32_t)mldsa_freeze(t[i][n]);
            le[0] = (uint8_t)(v & 0xFFu);
            le[1] = (uint8_t)((v >> 8) & 0xFFu);
            le[2] = (uint8_t)((v >> 16) & 0xFFu);
            le[3] = (uint8_t)((v >> 24) & 0xFFu);
            sha3_update(&sh, le, 4u);
        }
    }
    shake_squeeze(&sh, tr, 64u);
    pqc_sha3_wipe(&sh);
}

int pqc_mldsa_struct_keygen(moonlab_mldsa_level_t level, const uint8_t seed[32],
                            moonlab_mldsa_pk_t *pk, moonlab_mldsa_sk_t *sk) {
    mldsa_params_t p;
    if (!seed || !pk || !sk || !mldsa_get_params(level, &p)) return -1;
    memset(pk, 0, sizeof(*pk));
    memset(sk, 0, sizeof(*sk));

    uint8_t seed_in[34], expanded[128];
    memcpy(seed_in, seed, 32u);
    seed_in[32] = p.k;
    seed_in[33] = p.l;
    shake256(seed_in, sizeof(seed_in), expanded, sizeof(expanded));

    pk->level = sk->level = level;
    memcpy(pk->rho, expanded, 32u);
    memcpy(sk->rho, expanded, 32u);
    memcpy(sk->key_k, expanded + 96u, 32u);

    int32_t s1hat[MLDSA_MAX_L][MLDSA_N], aij[MLDSA_N], prod[MLDSA_N], acc[MLDSA_N];
    for (size_t j = 0u; j < p.l; ++j) {
        mldsa_rej_bounded_poly(expanded + 32u, (uint16_t)j, p.eta, sk->s1[j]);
        memcpy(s1hat[j], sk->s1[j], sizeof(s1hat[j]));
        pqc_mldsa_ntt(s1hat[j]);
    }
    for (size_t i = 0u; i < p.k; ++i) {
        mldsa_rej_bounded_poly(expanded + 32u, (uint16_t)(p.l + i), p.eta, sk->s2[i]);
    }

    for (size_t i = 0u; i < p.k; ++i) {
        memset(acc, 0, sizeof(acc));
        for (size_t j = 0u; j < p.l; ++j) {
            mldsa_rej_ntt_poly(pk->rho, (uint8_t)i, (uint8_t)j, aij);
            pqc_mldsa_poly_pointwise_mont(prod, aij, s1hat[j]);
            poly_add(acc, acc, prod);
        }
        poly_reduce(acc);
        pqc_mldsa_invntt_tomont(acc);
        poly_add(acc, acc, sk->s2[i]);
        for (size_t n = 0u; n < MLDSA_N; ++n) {
            sk->t[i][n] = pk->t[i][n] = mldsa_freeze(acc[n]);
        }
    }
    mldsa_struct_compute_tr(&p, pk->rho, pk->t, sk->tr);

    secure_memzero(seed_in, sizeof(seed_in));
    secure_memzero(expanded, sizeof(expanded));
    secure_memzero(s1hat, sizeof(s1hat));
    secure_memzero(prod, sizeof(prod));
    secure_memzero(acc, sizeof(acc));
    return 0;
}

int pqc_mldsa_struct_sign(const moonlab_mldsa_sk_t *sk,
                          const uint8_t *msg, size_t msg_len,
                          moonlab_mldsa_sig_t *sig) {
    mldsa_params_t p;
    if (!sk || (!msg && msg_len > 0u) || !sig || !mldsa_get_params(sk->level, &p)) return -1;
    memset(sig, 0, sizeof(*sig));

    uint8_t mu[64], rho_pp[64];
    uint8_t rnd[32] = {0};
    mldsa_compute_mu(sk->tr, msg, msg_len, NULL, 0u, mu);

    sha3_ctx_t sh;
    shake256_init(&sh);
    sha3_update(&sh, sk->key_k, 32u);
    sha3_update(&sh, rnd, 32u);
    sha3_update(&sh, mu, 64u);
    shake_squeeze(&sh, rho_pp, 64u);
    pqc_sha3_wipe(&sh);

    int32_t (*A)[MLDSA_MAX_L][MLDSA_N] =
        (int32_t (*)[MLDSA_MAX_L][MLDSA_N])malloc(MLDSA_MAX_K * sizeof(*A));
    if (!A) {
        secure_memzero(rho_pp, sizeof(rho_pp));
        return -1;
    }
    mldsa_expand_matrix_a(sk->rho, &p, A);

    int32_t s1hat[MLDSA_MAX_L][MLDSA_N], s2hat[MLDSA_MAX_K][MLDSA_N];
    for (size_t j = 0u; j < p.l; ++j) { memcpy(s1hat[j], sk->s1[j], sizeof(s1hat[j])); pqc_mldsa_ntt(s1hat[j]); }
    for (size_t i = 0u; i < p.k; ++i) { memcpy(s2hat[i], sk->s2[i], sizeof(s2hat[i])); pqc_mldsa_ntt(s2hat[i]); }

    int32_t y[MLDSA_MAX_L][MLDSA_N], yhat[MLDSA_MAX_L][MLDSA_N];
    int32_t w[MLDSA_MAX_K][MLDSA_N], w1[MLDSA_MAX_K][MLDSA_N];
    int32_t z[MLDSA_MAX_L][MLDSA_N], c[MLDSA_N], chat[MLDSA_N], tmp[MLDSA_N];
    uint8_t w1_packed[MLDSA_MAX_K * 192u];
    int status = -1;

    for (size_t attempt = 0u; attempt < 512u; ++attempt) {
        for (size_t j = 0u; j < p.l; ++j) {
            mldsa_expand_mask(rho_pp, (uint16_t)(attempt * p.l + j), &p, y[j]);
            memcpy(yhat[j], y[j], sizeof(yhat[j]));
            pqc_mldsa_ntt(yhat[j]);
        }
        mldsa_compute_w_w1(&p, A, yhat, w, w1, w1_packed);

        shake256_init(&sh);
        sha3_update(&sh, mu, 64u);
        sha3_update(&sh, w1_packed, p.k * p.polyw1_bytes);
        shake_squeeze(&sh, sig->c_tilde, 32u);
        pqc_sha3_wipe(&sh);

        mldsa_sample_in_ball(sig->c_tilde, 32u, p.tau, c);
        memcpy(chat, c, sizeof(chat));
        pqc_mldsa_ntt(chat);

        uint32_t reject = 0u;
        for (size_t j = 0u; j < p.l; ++j) {
            pqc_mldsa_poly_pointwise_mont(z[j], chat, s1hat[j]);
            pqc_mldsa_invntt_tomont(z[j]);
            poly_add(z[j], z[j], y[j]);
            for (size_t n = 0u; n < MLDSA_N; ++n) z[j][n] = mldsa_center(z[j][n]);
            reject |= poly_chknorm_ct(z[j], p.gamma1 - p.beta);
        }
        if (reject) continue;

        for (size_t i = 0u; i < p.k; ++i) {
            pqc_mldsa_poly_pointwise_mont(tmp, chat, s2hat[i]);
            pqc_mldsa_invntt_tomont(tmp);
            int32_t r0_poly[MLDSA_N];
            for (size_t n = 0u; n < MLDSA_N; ++n) {
                int32_t h1 = mldsa_decompose(&r0_poly[n], mldsa_freeze(w[i][n] - tmp[n]), p.gamma2);
                reject |= pqc_ct_is_nonzero_u32((uint32_t)(h1 ^ w1[i][n]));
            }
            reject |= poly_chknorm_ct(r0_poly, p.gamma2 - p.beta);
        }
        if (!reject) {
            sig->level = sk->level;
            sig->attempts_used = attempt + 1u;
            for (size_t j = 0u; j < p.l; ++j) memcpy(sig->z[j], z[j], sizeof(sig->z[j]));
            status = 0;
            break;
        }
    }

    free(A);
    secure_memzero(rho_pp, sizeof(rho_pp)); secure_memzero(s1hat, sizeof(s1hat));
    secure_memzero(s2hat, sizeof(s2hat));   secure_memzero(y, sizeof(y));
    secure_memzero(yhat, sizeof(yhat));     secure_memzero(z, sizeof(z));
    secure_memzero(tmp, sizeof(tmp));
    return status;
}

bool pqc_mldsa_struct_verify(const moonlab_mldsa_pk_t *pk,
                             const uint8_t *msg, size_t msg_len,
                             const moonlab_mldsa_sig_t *sig) {
    mldsa_params_t p;
    if (!pk || (!msg && msg_len > 0u) || !sig || pk->level != sig->level ||
        !mldsa_get_params(pk->level, &p)) {
        return false;
    }

    int32_t zhat[MLDSA_MAX_L][MLDSA_N];
    for (size_t j = 0u; j < p.l; ++j) {
        if (poly_chknorm_ct(sig->z[j], p.gamma1 - p.beta)) return false;
        memcpy(zhat[j], sig->z[j], sizeof(zhat[j]));
        pqc_mldsa_ntt(zhat[j]);
    }

    uint8_t tr[64], mu[64], c_check[32];
    mldsa_struct_compute_tr(&p, pk->rho, pk->t, tr);
    mldsa_compute_mu(tr, msg, msg_len, NULL, 0u, mu);

    int32_t c[MLDSA_N], aij[MLDSA_N], prod[MLDSA_N], acc[MLDSA_N], that[MLDSA_N], ct[MLDSA_N];
    int32_t w1_prime[MLDSA_N];
    uint8_t w1_packed[MLDSA_MAX_K * 192u];

    mldsa_sample_in_ball(sig->c_tilde, 32u, p.tau, c);
    pqc_mldsa_ntt(c);

    for (size_t i = 0u; i < p.k; ++i) {
        memset(acc, 0, sizeof(acc));
        for (size_t j = 0u; j < p.l; ++j) {
            mldsa_rej_ntt_poly(pk->rho, (uint8_t)i, (uint8_t)j, aij);
            pqc_mldsa_poly_pointwise_mont(prod, aij, zhat[j]);
            poly_add(acc, acc, prod);
        }
        memcpy(that, pk->t[i], sizeof(that));
        pqc_mldsa_ntt(that);
        pqc_mldsa_poly_pointwise_mont(ct, c, that);
        poly_sub(acc, acc, ct);
        poly_reduce(acc);
        pqc_mldsa_invntt_tomont(acc);
        poly_caddq(acc);

        for (size_t n = 0u; n < MLDSA_N; ++n) {
            int32_t w0_unused;
            w1_prime[n] = mldsa_decompose(&w0_unused, mldsa_freeze(acc[n]), p.gamma2);
        }
        mldsa_polyw1_pack(w1_packed + i * p.polyw1_bytes, w1_prime, p.gamma2);
    }

    sha3_ctx_t sh;
    shake256_init(&sh);
    sha3_update(&sh, mu, 64u);
    sha3_update(&sh, w1_packed, p.k * p.polyw1_bytes);
    shake_squeeze(&sh, c_check, 32u);
    pqc_sha3_wipe(&sh);

    return pqc_ct_eq(c_check, sig->c_tilde, 32u) == 1;
}
