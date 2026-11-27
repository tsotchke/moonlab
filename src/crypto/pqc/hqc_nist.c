/**
 * @file hqc_nist.c
 * @brief NIST HQC (128 / 192 / 256) Code-Based KEM with Concatenated
 *        Reed-Solomon + Duplicated Reed-Muller RM(1, 7) Codec and HHK/FO Transform.
 *
 * Implements:
 *   - Exact NIST HQC Round-4/standardization parameters:
 *       HQC-128: n=17669, n1=46, n2=384 (3x128), k=16, delta=15, w=66,  wr=we=75
 *       HQC-192: n=35851, n1=56, n2=640 (5x128), k=24, delta=16, w=100, wr=we=114
 *       HQC-256: n=57637, n1=90, n2=640 (5x128), k=32, delta=29, w=131, wr=we=149
 *   - Constant-time carryless Karatsuba multiplication in F_2[X]/(X^n - 1)
 *   - Constant-time Sendrier/Fisher-Yates fixed-weight sampling with oblivious write
 *   - Constant-time GF(2^8) (poly 0x11D) Reed-Solomon encoder + Berlekamp-Massey /
 *     Chien search / Forney decoder
 *   - Soft-decision duplicated Reed-Muller RM(1, 7) encoder + Fast Walsh-Hadamard
 *     Transform (FWHT) constant-time decoder
 *   - Full Fujisaki-Okamoto / HHK implicit-rejection KEM via SHAKE256 & SHA3-512
 */

#include "pqc_internal.h"

#include <stdlib.h>

#define HQC_MAX_N1    90u
#define HQC_MAX_DELTA 29u
#define HQC_MAX_W     149u

typedef struct hqc_params {
    size_t n;       /* Cyclic ring degree */
    size_t n_words; /* ceil(n / 64) */
    size_t n1;      /* RS codeword bytes */
    size_t n2;      /* Duplicated RM(1,7) bits (384 or 640) */
    size_t mult;    /* RM duplication factor (3 or 5) */
    size_t k;       /* Message bytes (16, 24, 32) */
    size_t delta;   /* RS error-correction radius (15, 16, 29) */
    size_t w;       /* Secret key weight */
    size_t wr;      /* Randomness weight (r1, r2) */
    size_t we;      /* Error weight (e) */
} hqc_params_t;

static bool hqc_get_params(moonlab_hqc_level_t lvl, hqc_params_t *p) {
    if (lvl == MOONLAB_HQC_128) {
        p->n = 17669u; p->n_words = 277u; p->n1 = 46u; p->n2 = 384u; p->mult = 3u;
        p->k = 16u; p->delta = 15u; p->w = 66u; p->wr = 75u; p->we = 75u;
        return true;
    }
    if (lvl == MOONLAB_HQC_192) {
        p->n = 35851u; p->n_words = 561u; p->n1 = 56u; p->n2 = 640u; p->mult = 5u;
        p->k = 24u; p->delta = 16u; p->w = 100u; p->wr = 114u; p->we = 114u;
        return true;
    }
    if (lvl == MOONLAB_HQC_256) {
        p->n = 57637u; p->n_words = 901u; p->n1 = 90u; p->n2 = 640u; p->mult = 5u;
        p->k = 32u; p->delta = 29u; p->w = 131u; p->wr = 149u; p->we = 149u;
        return true;
    }
    return false;
}

/* =========================================================================
 * Constant-Time Carryless 64x64 -> 128-bit Multiplication & Karatsuba
 * ========================================================================= */

static inline void hqc_clmul64(uint64_t a, uint64_t b, uint64_t *lo, uint64_t *hi) {
    uint64_t rlo = a & (0ULL - (b & 1ULL));
    uint64_t rhi = 0ULL;
    for (unsigned i = 1u; i < 64u; ++i) {
        uint64_t m = 0ULL - ((b >> i) & 1ULL);
        rlo ^= (a << i) & m;
        rhi ^= (a >> (64u - i)) & m;
    }
    *lo = rlo;
    *hi = rhi;
}

static void hqc_poly_mul_schoolbook(uint64_t *out, const uint64_t *a,
                                    const uint64_t *b, size_t len) {
    memset(out, 0, 2u * len * sizeof(uint64_t));
    for (size_t i = 0u; i < len; ++i) {
        for (size_t j = 0u; j < len; ++j) {
            uint64_t lo, hi;
            hqc_clmul64(a[i], b[j], &lo, &hi);
            out[i + j]      ^= lo;
            out[i + j + 1u] ^= hi;
        }
    }
}

/* Recursive constant-time Karatsuba in F_2[X] on `len`-word polynomials.
 * `out` has 2*len words; `scratch` needs >= 6*len words. */
static void hqc_poly_mul_karatsuba(uint64_t *out, const uint64_t *a,
                                   const uint64_t *b, size_t len, uint64_t *scratch) {
    if (len <= 16u) {
        hqc_poly_mul_schoolbook(out, a, b, len);
        return;
    }
    size_t lo_len = len / 2u;
    size_t hi_len = len - lo_len; /* hi_len >= lo_len */

    uint64_t *a_sum = scratch;
    uint64_t *b_sum = a_sum + hi_len;
    uint64_t *p_mid = b_sum + hi_len;
    uint64_t *next_scratch = p_mid + 2u * hi_len;

    for (size_t i = 0u; i < lo_len; ++i) {
        a_sum[i] = a[i] ^ a[lo_len + i];
        b_sum[i] = b[i] ^ b[lo_len + i];
    }
    if (hi_len > lo_len) {
        a_sum[lo_len] = a[2u * lo_len];
        b_sum[lo_len] = b[2u * lo_len];
    }

    /* out[0 .. 2*lo_len-1] = a_lo * b_lo */
    hqc_poly_mul_karatsuba(out, a, b, lo_len, next_scratch);
    /* out[2*lo_len .. 2*len-1] = a_hi * b_hi */
    hqc_poly_mul_karatsuba(out + 2u * lo_len, a + lo_len, b + lo_len, hi_len, next_scratch);
    /* p_mid = (a_lo + a_hi) * (b_lo + b_hi) */
    hqc_poly_mul_karatsuba(p_mid, a_sum, b_sum, hi_len, next_scratch);

    /* p_mid ^= a_lo*b_lo ^ a_hi*b_hi */
    for (size_t i = 0u; i < 2u * lo_len; ++i) p_mid[i] ^= out[i];
    for (size_t i = 0u; i < 2u * hi_len; ++i) p_mid[i] ^= out[2u * lo_len + i];

    /* Add p_mid * X^{64 * lo_len} into out */
    for (size_t i = 0u; i < 2u * hi_len; ++i) {
        if (lo_len + i < 2u * len) out[lo_len + i] ^= p_mid[i];
    }
}

/* Constant-time cyclic multiplication in F_2[X]/(X^n - 1). */
static int hqc_vect_mul(uint64_t *out, const uint64_t *a, const uint64_t *b,
                        size_t n, size_t n_words) {
    uint64_t *prod = (uint64_t *)calloc(2u * n_words + 2u, sizeof(uint64_t));
    uint64_t *scratch = (uint64_t *)calloc(8u * n_words + 64u, sizeof(uint64_t));
    if (!prod || !scratch) {
        free(prod);
        free(scratch);
        return -1;
    }

    hqc_poly_mul_karatsuba(prod, a, b, n_words, scratch);

    size_t rem = n & 63u;
    if (rem == 0u) {
        for (size_t i = 0u; i < n_words; ++i) {
            out[i] = prod[i] ^ prod[i + n_words];
        }
    } else {
        for (size_t i = 0u; i < n_words; ++i) {
            uint64_t hi_w = (prod[i + n_words - 1u] >> rem) |
                            (prod[i + n_words] << (64u - rem));
            out[i] = prod[i] ^ hi_w;
        }
        out[n_words - 1u] &= (1ULL << rem) - 1ULL;
    }

    secure_memzero(prod, (2u * n_words + 2u) * sizeof(uint64_t));
    secure_memzero(scratch, (8u * n_words + 64u) * sizeof(uint64_t));
    free(prod);
    free(scratch);
    return 0;
}

static void hqc_mask_top_word(uint64_t *v, size_t n, size_t n_words) {
    size_t rem = n & 63u;
    if (rem != 0u) {
        v[n_words - 1u] &= (1ULL << rem) - 1ULL;
    }
}

/* =========================================================================
 * Constant-Time Fixed-Weight Sampling (Sendrier Fisher-Yates + Oblivious Write)
 * ========================================================================= */

static void hqc_sample_fixed_weight(const uint8_t *seed, size_t seed_len,
                                    uint8_t domain, size_t n, size_t n_words,
                                    size_t weight, uint64_t *out) {
    memset(out, 0, n_words * sizeof(uint64_t));
    uint8_t buf[HQC_MAX_W * 4u];
    uint32_t support[HQC_MAX_W];

    sha3_ctx_t ctx;
    shake256_init(&ctx);
    sha3_update(&ctx, seed, seed_len);
    sha3_update(&ctx, &domain, 1u);
    shake_squeeze(&ctx, buf, weight * 4u);
    pqc_sha3_wipe(&ctx);

    for (size_t i = 0u; i < weight; ++i) {
        uint32_t r = pqc_load32_le(buf + 4u * i);
        support[i] = (uint32_t)i + (uint32_t)(((uint64_t)r * (uint64_t)(n - i)) >> 32);
    }

    /* Constant-time collision resolution (Sendrier / NIST HQC) */
    for (size_t idx = weight; idx > 1u; --idx) {
        size_t i = idx - 2u;
        uint32_t found = 0u;
        for (size_t j = i + 1u; j < weight; ++j) {
            found |= (1u ^ pqc_ct_is_nonzero_u32(support[i] ^ support[j]));
        }
        support[i] = pqc_ct_cmov_u32(support[i], (uint32_t)i, found);
    }

    /* Constant-time oblivious bit placement (zero secret-indexed memory accesses) */
    for (size_t i = 0u; i < weight; ++i) {
        uint32_t w_idx = support[i] >> 6;
        uint64_t bit   = 1ULL << (support[i] & 63u);
        for (size_t w = 0u; w < n_words; ++w) {
            uint64_t eq = pqc_ct_mask_u64(1u ^ pqc_ct_is_nonzero_u32((uint32_t)w ^ w_idx));
            out[w] |= bit & eq;
        }
    }

    secure_memzero(buf, sizeof(buf));
    secure_memzero(support, sizeof(support));
}

/* =========================================================================
 * Constant-Time GF(2^8) Arithmetic (Primitive Polynomial 0x11D)
 * ========================================================================= */

static inline uint8_t hqc_gf_mul(uint8_t a, uint8_t b) {
    uint8_t r = 0u;
    for (int i = 0; i < 8; ++i) {
        uint8_t m = (uint8_t)(0u - ((b >> i) & 1u));
        r ^= (uint8_t)(a & m);
        uint8_t hi = (uint8_t)(0u - (a >> 7));
        a = (uint8_t)((a << 1) ^ (0x1Du & hi));
    }
    return r;
}

static uint8_t hqc_gf_inv(uint8_t a) {
    /* a^254 = a^2 * a^4 * a^8 * a^16 * a^32 * a^64 * a^128 (constant-time) */
    uint8_t a2   = hqc_gf_mul(a, a);
    uint8_t a4   = hqc_gf_mul(a2, a2);
    uint8_t a8   = hqc_gf_mul(a4, a4);
    uint8_t a16  = hqc_gf_mul(a8, a8);
    uint8_t a32  = hqc_gf_mul(a16, a16);
    uint8_t a64  = hqc_gf_mul(a32, a32);
    uint8_t a128 = hqc_gf_mul(a64, a64);
    uint8_t r = hqc_gf_mul(a2, a4);
    r = hqc_gf_mul(r, a8);
    r = hqc_gf_mul(r, a16);
    r = hqc_gf_mul(r, a32);
    r = hqc_gf_mul(r, a64);
    r = hqc_gf_mul(r, a128);
    return r;
}

/* =========================================================================
 * Reed-Solomon [n1, k, 2*delta + 1] Codec over GF(2^8)
 * ========================================================================= */

static void hqc_rs_gen_poly(size_t delta, uint8_t g[2u * HQC_MAX_DELTA + 1u]) {
    const size_t deg = 2u * delta;
    memset(g, 0, (deg + 1u));
    g[0] = 1u;
    uint8_t alpha_j = 2u; /* alpha = 2 */
    for (size_t j = 1u; j <= deg; ++j) {
        /* Multiply g(X) by (X + alpha^j) */
        for (size_t i = j; i >= 1u; --i) {
            g[i] = (uint8_t)(g[i - 1u] ^ hqc_gf_mul(g[i], alpha_j));
        }
        g[0] = hqc_gf_mul(g[0], alpha_j);
        alpha_j = hqc_gf_mul(alpha_j, 2u);
    }
}

static void hqc_rs_encode(const hqc_params_t *p, const uint8_t *msg, uint8_t *cw) {
    const size_t deg = 2u * p->delta;
    uint8_t g[2u * HQC_MAX_DELTA + 1u];
    hqc_rs_gen_poly(p->delta, g);

    memset(cw, 0, deg);
    memcpy(cw + deg, msg, p->k);

    /* Systematic LFSR division: rem = X^{2*delta} * msg(X) mod g(X) */
    for (size_t i = p->k; i > 0u; --i) {
        uint8_t fb = (uint8_t)(msg[i - 1u] ^ cw[deg - 1u]);
        for (size_t j = deg - 1u; j >= 1u; --j) {
            cw[j] = (uint8_t)(cw[j - 1u] ^ hqc_gf_mul(fb, g[j]));
        }
        cw[0] = hqc_gf_mul(fb, g[0]);
    }
}

static void hqc_rs_decode(const hqc_params_t *p, const uint8_t *rx_in, uint8_t *msg_out) {
    const size_t deg = 2u * p->delta;
    uint8_t rx[HQC_MAX_N1];
    memcpy(rx, rx_in, p->n1);

    /* 1. Compute 2*delta syndromes S_j = rx(alpha^j) for j = 1..2*delta */
    uint8_t S[2u * HQC_MAX_DELTA];
    uint8_t alpha_j = 2u;
    for (size_t j = 0u; j < deg; ++j) {
        uint8_t acc = 0u;
        for (size_t i = p->n1; i > 0u; --i) {
            acc = (uint8_t)(hqc_gf_mul(acc, alpha_j) ^ rx[i - 1u]);
        }
        S[j] = acc;
        alpha_j = hqc_gf_mul(alpha_j, 2u);
    }

    /* 2. Constant-time Berlekamp-Massey for error locator sigma(X) */
    uint8_t sigma[HQC_MAX_DELTA + 1u];
    uint8_t x_b[HQC_MAX_DELTA + 1u];
    uint8_t prev[HQC_MAX_DELTA + 1u];
    memset(sigma, 0, sizeof(sigma));
    memset(x_b, 0, sizeof(x_b));
    sigma[0] = 1u;
    x_b[1]   = 1u;
    uint32_t L = 0u;
    uint8_t b = 1u;

    for (size_t r = 0u; r < deg; ++r) {
        uint8_t d = S[r];
        size_t lim = (r < p->delta) ? r : p->delta;
        for (size_t i = 1u; i <= lim; ++i) {
            d ^= hqc_gf_mul(sigma[i], S[r - i]);
        }
        uint32_t d_nz = pqc_ct_is_nonzero_u32((uint32_t)d);
        uint32_t upd  = d_nz & pqc_ct_le_u32(2u * L, (uint32_t)r);
        uint8_t coef  = hqc_gf_mul(d, hqc_gf_inv(b));

        memcpy(prev, sigma, p->delta + 1u);
        for (size_t i = 0u; i <= p->delta; ++i) {
            sigma[i] ^= hqc_gf_mul(coef, x_b[i]);
        }

        L = pqc_ct_cmov_u32(L, (uint32_t)(r + 1u) - L, upd);
        b = (uint8_t)pqc_ct_cmov_u32((uint32_t)b, (uint32_t)d, upd);
        pqc_ct_cmov(x_b, prev, p->delta + 1u, (uint8_t)upd);

        for (size_t i = p->delta; i >= 1u; --i) {
            x_b[i] = x_b[i - 1u];
        }
        x_b[0] = 0u;
    }

    /* 3. Error evaluator polynomial Omega(X) = S(X) * sigma(X) mod X^{delta} */
    uint8_t omega[HQC_MAX_DELTA];
    for (size_t j = 0u; j < p->delta; ++j) {
        uint8_t acc = 0u;
        for (size_t i = 0u; i <= j; ++i) {
            acc ^= hqc_gf_mul(sigma[i], S[j - i]);
        }
        omega[j] = acc;
    }

    /* 4. Constant-time Chien search + Forney error correction over i = 0..n1-1 */
    const uint8_t alpha_inv = 0x8Eu; /* 2^{-1} mod 0x11D */
    uint8_t x = 1u; /* alpha^{-i} */
    for (size_t i = 0u; i < p->n1; ++i) {
        uint8_t x_pow  = 1u;
        uint8_t x_prev = 1u;
        uint8_t sig_val = 0u;
        uint8_t sig_der = 0u;
        for (size_t j = 0u; j <= p->delta; ++j) {
            sig_val ^= hqc_gf_mul(sigma[j], x_pow);
            if (j & 1u) {
                /* Formal derivative in char 2: sigma_j * X^{j-1} for odd j */
                sig_der ^= hqc_gf_mul(sigma[j], x_prev);
            }
            x_prev = x_pow;
            x_pow  = hqc_gf_mul(x_pow, x);
        }

        uint8_t om_val = 0u;
        x_pow = 1u;
        for (size_t j = 0u; j < p->delta; ++j) {
            om_val ^= hqc_gf_mul(omega[j], x_pow);
            x_pow = hqc_gf_mul(x_pow, x);
        }

        uint8_t is_root = (uint8_t)(1u ^ pqc_ct_is_nonzero_u32((uint32_t)sig_val));
        uint8_t err = hqc_gf_mul(om_val, hqc_gf_inv(sig_der));
        rx[i] ^= (uint8_t)(err & (uint8_t)(0u - is_root));

        x = hqc_gf_mul(x, alpha_inv);
    }

    memcpy(msg_out, rx + deg, p->k);
    secure_memzero(rx, sizeof(rx));
    secure_memzero(S, sizeof(S));
    secure_memzero(sigma, sizeof(sigma));
    secure_memzero(omega, sizeof(omega));
}

/* =========================================================================
 * Duplicated Reed-Muller RM(1, 7) Codec with Soft FWHT Decoding
 * ========================================================================= */

static inline uint32_t hqc_parity8(uint32_t v) {
    v ^= v >> 4;
    v ^= v >> 2;
    v ^= v >> 1;
    return v & 1u;
}

static void hqc_rm17_encode_byte(uint8_t byte, uint64_t cw[2]) {
    uint64_t w0 = 0ULL, w1 = 0ULL;
    uint32_t c0 = byte & 1u;
    uint32_t mask = (uint32_t)(byte >> 1);
    for (uint32_t x = 0u; x < 64u; ++x) {
        uint32_t b0 = c0 ^ hqc_parity8(mask & x);
        uint32_t b1 = c0 ^ hqc_parity8(mask & (x + 64u));
        w0 |= ((uint64_t)b0 << x);
        w1 |= ((uint64_t)b1 << x);
    }
    cw[0] = w0;
    cw[1] = w1;
}

static uint8_t hqc_rm17_decode_soft(const uint64_t *cw_words, size_t mult) {
    int32_t H[128];
    memset(H, 0, sizeof(H));

    /* Expand and sum duplicated copies: bit 0 -> +1, bit 1 -> -1 */
    for (size_t rep = 0u; rep < mult; ++rep) {
        uint64_t w0 = cw_words[2u * rep];
        uint64_t w1 = cw_words[2u * rep + 1u];
        for (size_t j = 0u; j < 64u; ++j) {
            int32_t b0 = (int32_t)((w0 >> j) & 1ULL);
            int32_t b1 = (int32_t)((w1 >> j) & 1ULL);
            H[j]       += 1 - 2 * b0;
            H[64u + j] += 1 - 2 * b1;
        }
    }

    /* 7-stage in-place Fast Walsh-Hadamard Transform */
    for (size_t step = 1u; step < 128u; step <<= 1) {
        for (size_t i = 0u; i < 128u; i += 2u * step) {
            for (size_t j = 0u; j < step; ++j) {
                int32_t a = H[i + j];
                int32_t b = H[i + j + step];
                H[i + j]        = a + b;
                H[i + j + step] = a - b;
            }
        }
    }

    /* Constant-time argmax |H[u]| */
    uint32_t best_abs = 0u;
    uint32_t best_u   = 0u;
    int32_t  best_val = 0;
    for (uint32_t u = 0u; u < 128u; ++u) {
        uint32_t a = pqc_ct_abs_i32(H[u]);
        uint32_t better = pqc_ct_lt_u32(best_abs, a);
        best_abs = pqc_ct_cmov_u32(best_abs, a, better);
        best_u   = pqc_ct_cmov_u32(best_u, u, better);
        best_val = pqc_ct_cmov_i32(best_val, H[u], better);
    }

    /* Negative peak means constant bit m_0 = 1 */
    uint32_t m0 = ((uint32_t)best_val) >> 31;
    secure_memzero(H, sizeof(H));
    return (uint8_t)((best_u << 1) | m0);
}

int pqc_hqc_rmrs_encode(moonlab_hqc_level_t level, const uint8_t *msg, uint64_t *cw_words) {
    hqc_params_t p;
    if (!msg || !cw_words || !hqc_get_params(level, &p)) return -1;
    memset(cw_words, 0, p.n_words * sizeof(uint64_t));

    uint8_t rs_cw[HQC_MAX_N1];
    hqc_rs_encode(&p, msg, rs_cw);

    const size_t words_per_byte = 2u * p.mult;
    for (size_t i = 0u; i < p.n1; ++i) {
        uint64_t rm[2];
        hqc_rm17_encode_byte(rs_cw[i], rm);
        for (size_t rep = 0u; rep < p.mult; ++rep) {
            cw_words[i * words_per_byte + 2u * rep]      = rm[0];
            cw_words[i * words_per_byte + 2u * rep + 1u] = rm[1];
        }
    }
    secure_memzero(rs_cw, sizeof(rs_cw));
    return 0;
}

int pqc_hqc_rmrs_decode(moonlab_hqc_level_t level, const uint64_t *cw_words, uint8_t *msg_out) {
    hqc_params_t p;
    if (!cw_words || !msg_out || !hqc_get_params(level, &p)) return -1;

    uint8_t rs_rx[HQC_MAX_N1];
    const size_t words_per_byte = 2u * p.mult;
    for (size_t i = 0u; i < p.n1; ++i) {
        rs_rx[i] = hqc_rm17_decode_soft(cw_words + i * words_per_byte, p.mult);
    }
    hqc_rs_decode(&p, rs_rx, msg_out);
    secure_memzero(rs_rx, sizeof(rs_rx));
    return 0;
}

/* =========================================================================
 * Full NIST HQC-128 / 192 / 256 KEM (HHK / Fujisaki-Okamoto Transform)
 * ========================================================================= */

static void hqc_nist_hash_pk(const pqc_hqc_nist_pk_t *pk, const hqc_params_t *p,
                             uint8_t pk_hash[32]) {
    sha3_ctx_t ctx;
    sha3_256_init(&ctx);
    uint8_t lvl = (uint8_t)(pk->level & 0xFF);
    sha3_update(&ctx, &lvl, 1u);
    sha3_update(&ctx, (const uint8_t *)pk->h, p->n_words * sizeof(uint64_t));
    sha3_update(&ctx, (const uint8_t *)pk->s, p->n_words * sizeof(uint64_t));
    sha3_final(&ctx, pk_hash);
    pqc_sha3_wipe(&ctx);
}

static int hqc_nist_pke_encrypt(const pqc_hqc_nist_pk_t *pk, const hqc_params_t *p,
                                const uint8_t *m, const uint8_t theta[64],
                                pqc_hqc_nist_ct_t *ct) {
    uint64_t *r1  = (uint64_t *)calloc(p->n_words, sizeof(uint64_t));
    uint64_t *r2  = (uint64_t *)calloc(p->n_words, sizeof(uint64_t));
    uint64_t *e   = (uint64_t *)calloc(p->n_words, sizeof(uint64_t));
    uint64_t *tmp = (uint64_t *)calloc(p->n_words, sizeof(uint64_t));
    uint64_t *cw  = (uint64_t *)calloc(p->n_words, sizeof(uint64_t));
    if (!r1 || !r2 || !e || !tmp || !cw) {
        free(r1); free(r2); free(e); free(tmp); free(cw);
        return -1;
    }

    hqc_sample_fixed_weight(theta, 64u, 0x20u, p->n, p->n_words, p->wr, r1);
    hqc_sample_fixed_weight(theta, 64u, 0x21u, p->n, p->n_words, p->wr, r2);
    hqc_sample_fixed_weight(theta, 64u, 0x22u, p->n, p->n_words, p->we, e);

    int rc = hqc_vect_mul(tmp, pk->h, r2, p->n, p->n_words);
    if (rc == 0) {
        for (size_t i = 0u; i < p->n_words; ++i) ct->u[i] = r1[i] ^ tmp[i];
        rc = hqc_vect_mul(tmp, pk->s, r2, p->n, p->n_words);
    }
    if (rc == 0) {
        pqc_hqc_rmrs_encode(pk->level, m, cw);
        const size_t v_words = (p->n1 * p->n2) / 64u;
        memset(ct->v, 0, PQC_HQC_MAX_N_WORDS * sizeof(uint64_t));
        for (size_t i = 0u; i < v_words; ++i) {
            ct->v[i] = cw[i] ^ tmp[i] ^ e[i];
        }
    }

    secure_memzero(r1,  p->n_words * sizeof(uint64_t));
    secure_memzero(r2,  p->n_words * sizeof(uint64_t));
    secure_memzero(e,   p->n_words * sizeof(uint64_t));
    secure_memzero(tmp, p->n_words * sizeof(uint64_t));
    secure_memzero(cw,  p->n_words * sizeof(uint64_t));
    free(r1); free(r2); free(e); free(tmp); free(cw);
    return rc;
}

static void hqc_nist_derive_key(const uint8_t *secret, size_t secret_len,
                                const pqc_hqc_nist_ct_t *ct, const hqc_params_t *p,
                                uint8_t domain, uint8_t key_out[32]) {
    uint8_t digest[64];
    const size_t v_words = (p->n1 * p->n2) / 64u;
    sha3_ctx_t ctx;
    sha3_512_init(&ctx);
    sha3_update(&ctx, &domain, 1u);
    sha3_update(&ctx, secret, secret_len);
    sha3_update(&ctx, (const uint8_t *)ct->u, p->n_words * sizeof(uint64_t));
    sha3_update(&ctx, (const uint8_t *)ct->v, v_words * sizeof(uint64_t));
    sha3_update(&ctx, ct->salt, sizeof(ct->salt));
    sha3_final(&ctx, digest);
    memcpy(key_out, digest, 32u);
    secure_memzero(digest, sizeof(digest));
    pqc_sha3_wipe(&ctx);
}

int pqc_hqc_nist_keygen(moonlab_hqc_level_t level, const uint8_t seed[32],
                        pqc_hqc_nist_pk_t *pk, pqc_hqc_nist_sk_t *sk) {
    hqc_params_t p;
    if (!seed || !pk || !sk || !hqc_get_params(level, &p)) return -1;
    memset(pk, 0, sizeof(*pk));
    memset(sk, 0, sizeof(*sk));
    pk->level = level;

    uint8_t in[33];
    memcpy(in, seed, 32u);
    in[32] = 0x01u;
    shake256(in, sizeof(in), (uint8_t *)pk->h, p.n_words * sizeof(uint64_t));
    hqc_mask_top_word(pk->h, p.n, p.n_words);

    in[32] = 0x02u;
    shake256(in, sizeof(in), sk->sigma, p.k);

    hqc_sample_fixed_weight(seed, 32u, 0x10u, p.n, p.n_words, p.w, sk->x);
    hqc_sample_fixed_weight(seed, 32u, 0x11u, p.n, p.n_words, p.w, sk->y);

    uint64_t *hy = (uint64_t *)calloc(p.n_words, sizeof(uint64_t));
    if (!hy) {
        secure_memzero(sk, sizeof(*sk));
        return -1;
    }
    int rc = hqc_vect_mul(hy, pk->h, sk->y, p.n, p.n_words);
    if (rc == 0) {
        for (size_t i = 0u; i < p.n_words; ++i) pk->s[i] = sk->x[i] ^ hy[i];
        sk->pk = *pk;
    }

    secure_memzero(hy, p.n_words * sizeof(uint64_t));
    secure_memzero(in, sizeof(in));
    free(hy);
    return rc;
}

int pqc_hqc_nist_encaps(const pqc_hqc_nist_pk_t *pk, const uint8_t coins[32],
                        pqc_hqc_nist_ct_t *ct, uint8_t shared_secret[32]) {
    hqc_params_t p;
    if (!pk || !coins || !ct || !shared_secret || !hqc_get_params(pk->level, &p)) return -1;
    memset(ct, 0, sizeof(*ct));
    ct->level = pk->level;

    uint8_t m[PQC_HQC_MAX_K_BYTES];
    uint8_t expanded[PQC_HQC_MAX_K_BYTES + 16u];
    shake256(coins, 32u, expanded, p.k + 16u);
    memcpy(m, expanded, p.k);
    memcpy(ct->salt, expanded + p.k, 16u);

    uint8_t pk_hash[32], theta[64];
    hqc_nist_hash_pk(pk, &p, pk_hash);

    sha3_ctx_t ctx;
    shake256_init(&ctx);
    sha3_update(&ctx, m, p.k);
    sha3_update(&ctx, pk_hash, 32u);
    sha3_update(&ctx, ct->salt, 16u);
    shake_squeeze(&ctx, theta, sizeof(theta));
    pqc_sha3_wipe(&ctx);

    int rc = hqc_nist_pke_encrypt(pk, &p, m, theta, ct);
    if (rc == 0) {
        hqc_nist_derive_key(m, p.k, ct, &p, 0x01u, shared_secret);
    }

    secure_memzero(m, sizeof(m));
    secure_memzero(expanded, sizeof(expanded));
    secure_memzero(theta, sizeof(theta));
    return rc;
}

int pqc_hqc_nist_decaps(const pqc_hqc_nist_sk_t *sk, const pqc_hqc_nist_ct_t *ct,
                        uint8_t shared_secret[32]) {
    hqc_params_t p;
    if (!sk || !ct || !shared_secret || sk->pk.level != ct->level ||
        !hqc_get_params(sk->pk.level, &p)) {
        return -1;
    }

    uint64_t *uy   = (uint64_t *)calloc(p.n_words, sizeof(uint64_t));
    uint64_t *diff = (uint64_t *)calloc(p.n_words, sizeof(uint64_t));
    pqc_hqc_nist_ct_t *ct_check = (pqc_hqc_nist_ct_t *)calloc(1u, sizeof(*ct_check));
    if (!uy || !diff || !ct_check) {
        free(uy); free(diff); free(ct_check);
        return -1;
    }

    int rc = hqc_vect_mul(uy, ct->u, sk->y, p.n, p.n_words);
    if (rc == 0) {
        const size_t v_words = (p.n1 * p.n2) / 64u;
        for (size_t i = 0u; i < v_words; ++i) diff[i] = ct->v[i] ^ uy[i];

        uint8_t m_dec[PQC_HQC_MAX_K_BYTES];
        pqc_hqc_rmrs_decode(sk->pk.level, diff, m_dec);

        uint8_t pk_hash[32], theta[64];
        hqc_nist_hash_pk(&sk->pk, &p, pk_hash);
        sha3_ctx_t ctx;
        shake256_init(&ctx);
        sha3_update(&ctx, m_dec, p.k);
        sha3_update(&ctx, pk_hash, 32u);
        sha3_update(&ctx, ct->salt, 16u);
        shake_squeeze(&ctx, theta, sizeof(theta));
        pqc_sha3_wipe(&ctx);

        ct_check->level = sk->pk.level;
        memcpy(ct_check->salt, ct->salt, 16u);
        rc = hqc_nist_pke_encrypt(&sk->pk, &p, m_dec, theta, ct_check);
        if (rc == 0) {
            int eq_u = pqc_ct_eq(ct->u, ct_check->u, p.n_words * sizeof(uint64_t));
            int eq_v = pqc_ct_eq(ct->v, ct_check->v, v_words * sizeof(uint64_t));
            uint8_t ok = (uint8_t)(eq_u & eq_v);

            uint8_t k_ok[32], k_rej[32];
            hqc_nist_derive_key(m_dec, p.k, ct, &p, 0x01u, k_ok);
            hqc_nist_derive_key(sk->sigma, p.k, ct, &p, 0x02u, k_rej);

            memcpy(shared_secret, k_rej, 32u);
            pqc_ct_cmov(shared_secret, k_ok, 32u, ok);

            secure_memzero(k_ok, sizeof(k_ok));
            secure_memzero(k_rej, sizeof(k_rej));
        }
        secure_memzero(m_dec, sizeof(m_dec));
        secure_memzero(theta, sizeof(theta));
    }

    secure_memzero(uy, p.n_words * sizeof(uint64_t));
    secure_memzero(diff, p.n_words * sizeof(uint64_t));
    secure_memzero(ct_check, sizeof(*ct_check));
    free(uy); free(diff); free(ct_check);
    return rc;
}

/* =========================================================================
 * Public Struct API Implementation (pqc_suite.h 1024-bit fixed-struct compat)
 * Uses constant-time CLMUL Karatsuba, constant-time fixed-weight sampling,
 * RM(1,7) soft FWHT codec (8 x 128-bit = 1024 bits), constant-time FO cmov.
 * ========================================================================= */

static void hqc_struct_encode_rm(const uint8_t m[8], uint64_t cw[MOONLAB_HQC_WORDS]) {
    for (size_t i = 0u; i < 8u; ++i) {
        hqc_rm17_encode_byte(m[i], &cw[2u * i]);
    }
}

static void hqc_struct_decode_rm(const uint64_t cw[MOONLAB_HQC_WORDS], uint8_t m_out[8]) {
    for (size_t i = 0u; i < 8u; ++i) {
        m_out[i] = hqc_rm17_decode_soft(&cw[2u * i], 1u);
    }
}

static int hqc_struct_pke_encrypt(const moonlab_hqc_pk_t *pk, const uint8_t m[8],
                                  const uint8_t theta[32], moonlab_hqc_ct_t *ct) {
    uint64_t r1[MOONLAB_HQC_WORDS], r2[MOONLAB_HQC_WORDS], e[MOONLAB_HQC_WORDS];
    uint64_t hr2[MOONLAB_HQC_WORDS], sr2[MOONLAB_HQC_WORDS], cw[MOONLAB_HQC_WORDS];
    hqc_sample_fixed_weight(theta, 32u, 0x20u, MOONLAB_HQC_BITS, MOONLAB_HQC_WORDS, 7u, r1);
    hqc_sample_fixed_weight(theta, 32u, 0x21u, MOONLAB_HQC_BITS, MOONLAB_HQC_WORDS, 7u, r2);
    hqc_sample_fixed_weight(theta, 32u, 0x22u, MOONLAB_HQC_BITS, MOONLAB_HQC_WORDS, 9u, e);

    int rc = hqc_vect_mul(hr2, pk->h, r2, MOONLAB_HQC_BITS, MOONLAB_HQC_WORDS);
    if (rc == 0) rc = hqc_vect_mul(sr2, pk->s, r2, MOONLAB_HQC_BITS, MOONLAB_HQC_WORDS);
    if (rc == 0) {
        hqc_struct_encode_rm(m, cw);
        for (size_t i = 0u; i < MOONLAB_HQC_WORDS; ++i) {
            ct->u[i] = r1[i] ^ hr2[i];
            ct->v[i] = cw[i] ^ sr2[i] ^ e[i];
        }
        sha3_256(m, 8u, ct->d);
    }

    secure_memzero(r1, sizeof(r1));
    secure_memzero(r2, sizeof(r2));
    secure_memzero(e, sizeof(e));
    secure_memzero(hr2, sizeof(hr2));
    secure_memzero(sr2, sizeof(sr2));
    secure_memzero(cw, sizeof(cw));
    return rc;
}

int pqc_hqc_struct_keygen(moonlab_hqc_level_t level, const uint8_t seed[32],
                          moonlab_hqc_pk_t *pk, moonlab_hqc_sk_t *sk) {
    if (!seed || !pk || !sk) return -1;
    if (level != MOONLAB_HQC_128 && level != MOONLAB_HQC_192 && level != MOONLAB_HQC_256) {
        return -1;
    }
    memset(pk, 0, sizeof(*pk));
    memset(sk, 0, sizeof(*sk));
    pk->level = level;

    uint8_t in[33];
    memcpy(in, seed, 32u);
    in[32] = 0x01u;
    shake256(in, sizeof(in), (uint8_t *)pk->h, sizeof(pk->h));
    in[32] = 0x02u;
    shake256(in, sizeof(in), sk->sigma, 32u);

    hqc_sample_fixed_weight(seed, 32u, 0x10u, MOONLAB_HQC_BITS, MOONLAB_HQC_WORDS, 7u, sk->x);
    hqc_sample_fixed_weight(seed, 32u, 0x11u, MOONLAB_HQC_BITS, MOONLAB_HQC_WORDS, 7u, sk->y);

    uint64_t hy[MOONLAB_HQC_WORDS];
    int rc = hqc_vect_mul(hy, pk->h, sk->y, MOONLAB_HQC_BITS, MOONLAB_HQC_WORDS);
    if (rc == 0) {
        for (size_t i = 0u; i < MOONLAB_HQC_WORDS; ++i) pk->s[i] = sk->x[i] ^ hy[i];
        sk->pk = *pk;
    }
    secure_memzero(hy, sizeof(hy));
    secure_memzero(in, sizeof(in));
    return rc;
}

int pqc_hqc_struct_encaps(const moonlab_hqc_pk_t *pk, const uint8_t coins[32],
                          moonlab_hqc_ct_t *ct, uint8_t shared_secret[32]) {
    if (!pk || !coins || !ct || !shared_secret) return -1;
    uint8_t m[8], theta[32];
    memcpy(m, coins, 8u);

    sha3_ctx_t ctx;
    shake256_init(&ctx);
    sha3_update(&ctx, m, 8u);
    sha3_update(&ctx, (const uint8_t *)pk->h, sizeof(pk->h));
    sha3_update(&ctx, (const uint8_t *)pk->s, sizeof(pk->s));
    shake_squeeze(&ctx, theta, sizeof(theta));
    pqc_sha3_wipe(&ctx);

    int rc = hqc_struct_pke_encrypt(pk, m, theta, ct);
    if (rc == 0) {
        uint8_t digest[64];
        sha3_512_init(&ctx);
        sha3_update(&ctx, m, 8u);
        sha3_update(&ctx, (const uint8_t *)ct->u, sizeof(ct->u));
        sha3_update(&ctx, (const uint8_t *)ct->v, sizeof(ct->v));
        sha3_update(&ctx, ct->d, 32u);
        sha3_final(&ctx, digest);
        memcpy(shared_secret, digest, 32u);
        secure_memzero(digest, sizeof(digest));
        pqc_sha3_wipe(&ctx);
    }

    secure_memzero(m, sizeof(m));
    secure_memzero(theta, sizeof(theta));
    return rc;
}

int pqc_hqc_struct_decaps(const moonlab_hqc_sk_t *sk, const moonlab_hqc_ct_t *ct,
                          uint8_t shared_secret[32]) {
    if (!sk || !ct || !shared_secret) return -1;
    uint64_t uy[MOONLAB_HQC_WORDS], diff[MOONLAB_HQC_WORDS];
    int rc = hqc_vect_mul(uy, ct->u, sk->y, MOONLAB_HQC_BITS, MOONLAB_HQC_WORDS);
    if (rc != 0) return rc;

    for (size_t i = 0u; i < MOONLAB_HQC_WORDS; ++i) diff[i] = ct->v[i] ^ uy[i];

    uint8_t m_dec[8], theta[32];
    hqc_struct_decode_rm(diff, m_dec);

    sha3_ctx_t ctx;
    shake256_init(&ctx);
    sha3_update(&ctx, m_dec, 8u);
    sha3_update(&ctx, (const uint8_t *)sk->pk.h, sizeof(sk->pk.h));
    sha3_update(&ctx, (const uint8_t *)sk->pk.s, sizeof(sk->pk.s));
    shake_squeeze(&ctx, theta, sizeof(theta));
    pqc_sha3_wipe(&ctx);

    moonlab_hqc_ct_t ct_check;
    rc = hqc_struct_pke_encrypt(&sk->pk, m_dec, theta, &ct_check);
    if (rc == 0) {
        int eq_u = pqc_ct_eq(ct->u, ct_check.u, sizeof(ct->u));
        int eq_v = pqc_ct_eq(ct->v, ct_check.v, sizeof(ct->v));
        int eq_d = pqc_ct_eq(ct->d, ct_check.d, sizeof(ct->d));
        uint8_t ok = (uint8_t)(eq_u & eq_v & eq_d);

        uint8_t k_ok[64], k_rej[64];
        sha3_512_init(&ctx);
        sha3_update(&ctx, m_dec, 8u);
        sha3_update(&ctx, (const uint8_t *)ct->u, sizeof(ct->u));
        sha3_update(&ctx, (const uint8_t *)ct->v, sizeof(ct->v));
        sha3_update(&ctx, ct->d, 32u);
        sha3_final(&ctx, k_ok);
        pqc_sha3_wipe(&ctx);

        sha3_512_init(&ctx);
        sha3_update(&ctx, sk->sigma, 32u);
        sha3_update(&ctx, (const uint8_t *)ct->u, sizeof(ct->u));
        sha3_update(&ctx, (const uint8_t *)ct->v, sizeof(ct->v));
        sha3_update(&ctx, ct->d, 32u);
        sha3_final(&ctx, k_rej);
        pqc_sha3_wipe(&ctx);

        memcpy(shared_secret, k_rej, 32u);
        pqc_ct_cmov(shared_secret, k_ok, 32u, ok);

        secure_memzero(k_ok, sizeof(k_ok));
        secure_memzero(k_rej, sizeof(k_rej));
    }

    secure_memzero(uy, sizeof(uy));
    secure_memzero(diff, sizeof(diff));
    secure_memzero(m_dec, sizeof(m_dec));
    secure_memzero(theta, sizeof(theta));
    secure_memzero(&ct_check, sizeof(ct_check));
    return rc;
}
