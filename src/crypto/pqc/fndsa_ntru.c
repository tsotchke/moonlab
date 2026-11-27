/**
 * @file fndsa_ntru.c
 * @brief Exact NTRU Equation Solver (f*G - g*F = q mod (X^N + 1)) for FIPS 206 FN-DSA.
 *
 * Implements:
 *   - Multi-precision signed BigInt arithmetic (base 2^30)
 *   - Binary extended GCD over Z for N = 1 base case
 *   - Recursive tower-of-fields field-norm descent (N -> N/2 -> ... -> 1)
 *   - Exact algebraic lifting (F(X) = F'(X^2)*g(-X), G(X) = G'(X^2)*f(-X))
 *   - Scaled split-complex FFT Babai size-reduction maintaining exact f*G - g*F = q
 *   - Exact int64 verification of f*G - g*F = q mod (X^N + 1)
 */

#include "pqc_internal.h"

#include <math.h>
#include <stdlib.h>

#define FN_Q     12289
#define FN_MAX_N 1024u
#define BI_BITS  30u
#define BI_BASE  (1u << BI_BITS)
#define BI_MASK  (BI_BASE - 1u)

typedef struct fn_bi {
    int sign;       /* 0 for zero, +1 for positive, -1 for negative */
    size_t len;     /* active limbs <= cap */
    size_t cap;
    uint32_t *d;
} fn_bi_t;

static void bi_init(fn_bi_t *a, uint32_t *buf, size_t cap) {
    a->sign = 0; a->len = 0u; a->cap = cap; a->d = buf;
    memset(buf, 0, cap * sizeof(uint32_t));
}

static void bi_norm(fn_bi_t *a) {
    while (a->len > 0u && a->d[a->len - 1u] == 0u) a->len--;
    if (a->len == 0u) a->sign = 0;
}

static void bi_set_i64(fn_bi_t *a, int64_t v) {
    memset(a->d, 0, a->cap * sizeof(uint32_t));
    if (v == 0) { a->sign = 0; a->len = 0u; return; }
    uint64_t uv = (v < 0) ? (uint64_t)(-(v + 1)) + 1ULL : (uint64_t)v;
    a->sign = (v < 0) ? -1 : 1;
    a->len = 0u;
    while (uv > 0ULL && a->len < a->cap) {
        a->d[a->len++] = (uint32_t)(uv & BI_MASK);
        uv >>= BI_BITS;
    }
}

static void bi_copy(fn_bi_t *dst, const fn_bi_t *src) {
    dst->sign = src->sign;
    dst->len = (src->len <= dst->cap) ? src->len : dst->cap;
    if (dst->len > 0u) memcpy(dst->d, src->d, dst->len * sizeof(uint32_t));
    if (dst->len < dst->cap) memset(dst->d + dst->len, 0, (dst->cap - dst->len) * sizeof(uint32_t));
    bi_norm(dst);
}

static int bi_cmp_abs(const fn_bi_t *a, const fn_bi_t *b) {
    if (a->len != b->len) return (a->len > b->len) ? 1 : -1;
    for (size_t i = a->len; i > 0u; --i) {
        if (a->d[i - 1u] != b->d[i - 1u]) return (a->d[i - 1u] > b->d[i - 1u]) ? 1 : -1;
    }
    return 0;
}

static size_t bi_bitlen(const fn_bi_t *a) {
    if (a->len == 0u) return 0u;
    uint32_t top = a->d[a->len - 1u];
    size_t bits = (a->len - 1u) * BI_BITS;
    while (top > 0u) { bits++; top >>= 1; }
    return bits;
}

static double bi_to_scaled_double(const fn_bi_t *a, size_t rshift) {
    if (a->sign == 0 || a->len == 0u) return 0.0;
    size_t limb_start = rshift / BI_BITS;
    if (limb_start >= a->len) return 0.0;
    size_t top_i = a->len - 1u;
    size_t count = (a->len - limb_start < 4u) ? (a->len - limb_start) : 4u;
    size_t low_i = (top_i + 1u > count) ? (top_i + 1u - count) : 0u;
    double val = 0.0;
    for (size_t i = top_i + 1u; i > low_i; --i) {
        val = val * (double)BI_BASE + (double)a->d[i - 1u];
    }
    val = ldexp(val, (int)(low_i * BI_BITS) - (int)rshift);
    return (a->sign < 0) ? -val : val;
}

static void bi_add_abs(fn_bi_t *dst, const fn_bi_t *a, const fn_bi_t *b) {
    size_t n = (a->len > b->len) ? a->len : b->len;
    uint32_t carry = 0u;
    for (size_t i = 0u; i < n && i < dst->cap; ++i) {
        uint32_t av = (i < a->len) ? a->d[i] : 0u;
        uint32_t bv = (i < b->len) ? b->d[i] : 0u;
        uint32_t s = av + bv + carry;
        dst->d[i] = s & BI_MASK;
        carry = s >> BI_BITS;
    }
    if (carry && n < dst->cap) dst->d[n++] = carry;
    dst->len = (n <= dst->cap) ? n : dst->cap;
    bi_norm(dst);
}

static void bi_sub_abs(fn_bi_t *dst, const fn_bi_t *a, const fn_bi_t *b) {
    uint32_t borrow = 0u;
    for (size_t i = 0u; i < a->len && i < dst->cap; ++i) {
        uint32_t av = a->d[i];
        uint32_t bv = (i < b->len) ? b->d[i] : 0u;
        uint32_t diff = av - bv - borrow;
        if (av < bv + borrow) {
            diff += BI_BASE;
            borrow = 1u;
        } else {
            borrow = 0u;
        }
        dst->d[i] = diff & BI_MASK;
    }
    dst->len = (a->len <= dst->cap) ? a->len : dst->cap;
    bi_norm(dst);
}

static void bi_add_signed(fn_bi_t *dst, const fn_bi_t *a, const fn_bi_t *b, int b_sign_mul) {
    int bs = b->sign * b_sign_mul;
    if (bs == 0) { if (dst != a) bi_copy(dst, a); return; }
    if (a->sign == 0) {
        if (dst != b) bi_copy(dst, b);
        dst->sign = bs;
        return;
    }
    if (a->sign == bs) {
        int s = a->sign;
        bi_add_abs(dst, a, b);
        if (dst->len > 0u) dst->sign = s;
    } else {
        int cmp = bi_cmp_abs(a, b);
        if (cmp == 0) {
            dst->sign = 0; dst->len = 0u;
        } else if (cmp > 0) {
            int s = a->sign;
            bi_sub_abs(dst, a, b);
            dst->sign = s;
        } else {
            bi_sub_abs(dst, b, a);
            dst->sign = bs;
        }
    }
}

static void bi_shr1(fn_bi_t *a) {
    if (a->len == 0u) return;
    uint32_t carry = 0u;
    for (size_t i = a->len; i > 0u; --i) {
        uint32_t v = a->d[i - 1u];
        a->d[i - 1u] = (v >> 1) | (carry << (BI_BITS - 1u));
        carry = v & 1u;
    }
    bi_norm(a);
}

static void bi_mul_u32(fn_bi_t *a, uint32_t k) {
    if (a->sign == 0 || k == 0u) { a->sign = 0; a->len = 0u; return; }
    uint64_t carry = 0ULL;
    for (size_t i = 0u; i < a->len; ++i) {
        uint64_t prod = (uint64_t)a->d[i] * (uint64_t)k + carry;
        a->d[i] = (uint32_t)(prod & BI_MASK);
        carry = prod >> BI_BITS;
    }
    if (carry && a->len < a->cap) a->d[a->len++] = (uint32_t)carry;
    bi_norm(a);
}

static void bi_mul_accum(fn_bi_t *dst, const fn_bi_t *a, const fn_bi_t *b,
                         int sign_mul, uint32_t *tmp_limbs, size_t tmp_cap) {
    if (a->sign == 0 || b->sign == 0 || sign_mul == 0) return;
    fn_bi_t prod;
    bi_init(&prod, tmp_limbs, tmp_cap);
    size_t plen = a->len + b->len;
    if (plen > tmp_cap) plen = tmp_cap;
    for (size_t i = 0u; i < a->len; ++i) {
        uint64_t ai = a->d[i];
        uint64_t carry = 0ULL;
        for (size_t j = 0u; j < b->len && (i + j) < tmp_cap; ++j) {
            uint64_t cur = (uint64_t)prod.d[i + j] + ai * (uint64_t)b->d[j] + carry;
            prod.d[i + j] = (uint32_t)(cur & BI_MASK);
            carry = cur >> BI_BITS;
        }
        if (i + b->len < tmp_cap) {
            uint64_t cur = (uint64_t)prod.d[i + b->len] + carry;
            prod.d[i + b->len] = (uint32_t)(cur & BI_MASK);
        }
    }
    prod.len = plen;
    prod.sign = a->sign * b->sign;
    bi_norm(&prod);
    bi_add_signed(dst, dst, &prod, sign_mul);
}

static void bi_sub_mul_i32_shifted(fn_bi_t *dst, const fn_bi_t *a, int32_t k,
                                   size_t shift, uint32_t *tmp_limbs, size_t tmp_cap) {
    if (a->sign == 0 || k == 0) return;
    uint32_t uk = pqc_ct_abs_i32(k);
    int ks = (k < 0) ? -1 : 1;
    fn_bi_t term;
    bi_init(&term, tmp_limbs, tmp_cap);

    size_t wshift = shift / BI_BITS;
    unsigned bshift = (unsigned)(shift % BI_BITS);
    uint64_t carry = 0ULL;
    uint32_t prev_hi = 0u;
    size_t out_i = wshift;
    for (size_t i = 0u; i < a->len && out_i < tmp_cap; ++i, ++out_i) {
        uint64_t prod = (uint64_t)a->d[i] * (uint64_t)uk + carry;
        uint32_t limb = (uint32_t)(prod & BI_MASK);
        carry = prod >> BI_BITS;
        uint32_t shifted = ((limb << bshift) & BI_MASK) | prev_hi;
        prev_hi = (bshift > 0u) ? (limb >> (BI_BITS - bshift)) : 0u;
        term.d[out_i] = shifted;
    }
    while ((carry > 0ULL || prev_hi > 0u) && out_i < tmp_cap) {
        uint32_t limb = (uint32_t)(carry & BI_MASK);
        carry >>= BI_BITS;
        term.d[out_i++] = ((limb << bshift) & BI_MASK) | prev_hi;
        prev_hi = (bshift > 0u) ? (limb >> (BI_BITS - bshift)) : 0u;
    }
    term.len = out_i;
    term.sign = a->sign * ks;
    bi_norm(&term);
    bi_add_signed(dst, dst, &term, -1);
}

/* Binary extended GCD on positive BigInts a, b: finds u, v with u*a + v*b = 1. */
static bool bi_gcd_ext(const fn_bi_t *a, const fn_bi_t *b, fn_bi_t *u_out, fn_bi_t *v_out) {
    if (a->sign <= 0 || b->sign <= 0 || a->len == 0u || b->len == 0u) return false;
    if (((a->d[0] | b->d[0]) & 1u) == 0u) return false;

    size_t cap = ((a->len > b->len) ? a->len : b->len) + 4u;
    uint32_t *pool = (uint32_t *)calloc(6u * cap, sizeof(uint32_t));
    if (!pool) return false;

    fn_bi_t r1, r2, u1, v1, u2, v2;
    bi_init(&r1, pool + 0u * cap, cap); bi_init(&r2, pool + 1u * cap, cap);
    bi_init(&u1, pool + 2u * cap, cap); bi_init(&v1, pool + 3u * cap, cap);
    bi_init(&u2, pool + 4u * cap, cap); bi_init(&v2, pool + 5u * cap, cap);

    bi_copy(&r1, a); bi_set_i64(&u1, 1); bi_set_i64(&v1, 0);
    bi_copy(&r2, b); bi_set_i64(&u2, 0); bi_set_i64(&v2, 1);

    while (r1.len > 0u && r2.len > 0u) {
        while (r1.len > 0u && (r1.d[0] & 1u) == 0u) {
            bi_shr1(&r1);
            if (((u1.len > 0u ? u1.d[0] : 0u) | (v1.len > 0u ? v1.d[0] : 0u)) & 1u) {
                if (u1.sign >= 0) { bi_add_signed(&u1, &u1, b, -1); bi_add_signed(&v1, &v1, a, +1); }
                else              { bi_add_signed(&u1, &u1, b, +1); bi_add_signed(&v1, &v1, a, -1); }
            }
            bi_shr1(&u1); bi_shr1(&v1);
        }
        while (r2.len > 0u && (r2.d[0] & 1u) == 0u) {
            bi_shr1(&r2);
            if (((u2.len > 0u ? u2.d[0] : 0u) | (v2.len > 0u ? v2.d[0] : 0u)) & 1u) {
                if (u2.sign >= 0) { bi_add_signed(&u2, &u2, b, -1); bi_add_signed(&v2, &v2, a, +1); }
                else              { bi_add_signed(&u2, &u2, b, +1); bi_add_signed(&v2, &v2, a, -1); }
            }
            bi_shr1(&u2); bi_shr1(&v2);
        }
        if (bi_cmp_abs(&r1, &r2) >= 0) {
            bi_sub_abs(&r1, &r1, &r2);
            bi_add_signed(&u1, &u1, &u2, -1);
            bi_add_signed(&v1, &v1, &v2, -1);
        } else {
            bi_sub_abs(&r2, &r2, &r1);
            bi_add_signed(&u2, &u2, &u1, -1);
            bi_add_signed(&v2, &v2, &v1, -1);
        }
    }

    const fn_bi_t *g_res = (r1.len > 0u) ? &r1 : &r2;
    const fn_bi_t *u_res = (r1.len > 0u) ? &u1 : &u2;
    const fn_bi_t *v_res = (r1.len > 0u) ? &v1 : &v2;
    bool ok = (g_res->sign == 1 && g_res->len == 1u && g_res->d[0] == 1u);
    if (ok) { bi_copy(u_out, u_res); bi_copy(v_out, v_res); }

    secure_memzero(pool, 6u * cap * sizeof(uint32_t));
    free(pool);
    return ok;
}

static size_t fn_max_poly_bits(const fn_bi_t *a, const fn_bi_t *b, size_t n) {
    size_t mb = 0u;
    for (size_t i = 0u; i < n; ++i) {
        size_t ba = bi_bitlen(&a[i]), bb = bi_bitlen(&b[i]);
        if (ba > mb) mb = ba;
        if (bb > mb) mb = bb;
    }
    return mb;
}

static void fn_bi_field_norm(fn_bi_t *out, const fn_bi_t *a, size_t n,
                             uint32_t *tmp_limbs, size_t tmp_cap) {
    size_t hn = n >> 1;
    for (size_t i = 0u; i < hn; ++i) { out[i].sign = 0; out[i].len = 0u; }
    for (size_t i = 0u; i < hn; ++i) {
        for (size_t j = 0u; j < hn; ++j) {
            size_t idx = i + j;
            int sgn = 1;
            if (idx >= hn) { idx -= hn; sgn = -1; }
            bi_mul_accum(&out[idx], &a[2u * i], &a[2u * j], sgn, tmp_limbs, tmp_cap);
        }
    }
    for (size_t i = 0u; i < hn; ++i) {
        for (size_t j = 0u; j < hn; ++j) {
            size_t idx = i + j + 1u;
            int sgn = -1;
            if (idx >= hn) { idx -= hn; sgn = 1; }
            bi_mul_accum(&out[idx], &a[2u * i + 1u], &a[2u * j + 1u], sgn, tmp_limbs, tmp_cap);
        }
    }
}

static void fn_bi_lift(fn_bi_t *out, const fn_bi_t *src_half, const fn_bi_t *mul,
                       size_t n, uint32_t *tmp_limbs, size_t tmp_cap) {
    size_t hn = n >> 1;
    for (size_t i = 0u; i < n; ++i) { out[i].sign = 0; out[i].len = 0u; }
    for (size_t i = 0u; i < hn; ++i) {
        if (src_half[i].sign == 0) continue;
        size_t p_even = 2u * i;
        for (size_t j = 0u; j < n; ++j) {
            if (mul[j].sign == 0) continue;
            int neg_x = (j & 1u) ? -1 : 1;
            size_t idx = p_even + j;
            int wrap = 1;
            if (idx >= n) { idx -= n; wrap = -1; }
            bi_mul_accum(&out[idx], &src_half[i], &mul[j], neg_x * wrap, tmp_limbs, tmp_cap);
        }
    }
}

static void fn_babai_reduce(unsigned logn, const fn_bi_t *f, const fn_bi_t *g,
                            fn_bi_t *F, fn_bi_t *G, uint32_t *tmp_limbs, size_t tmp_cap) {
    size_t n = (size_t)1u << logn;
    double fd[FN_MAX_N], gd[FN_MAX_N], Fd[FN_MAX_N], Gd[FN_MAX_N], kd[FN_MAX_N];
    int32_t k_int[FN_MAX_N];

    size_t sf = fn_max_poly_bits(f, g, n);
    size_t scale_fg = (sf > 50u) ? (sf - 50u) : 0u;
    for (size_t i = 0u; i < n; ++i) {
        fd[i] = bi_to_scaled_double(&f[i], scale_fg);
        gd[i] = bi_to_scaled_double(&g[i], scale_fg);
    }
    pqc_fndsa_fft(fd, logn);
    pqc_fndsa_fft(gd, logn);

    size_t prev_sFG = (size_t)-1;
    unsigned stalls = 0u;
    for (unsigned iter = 0u; iter < 512u; ++iter) {
        size_t sFG = fn_max_poly_bits(F, G, n);
        size_t scale_FG = (sFG > 50u) ? (sFG - 50u) : 0u;
        for (size_t i = 0u; i < n; ++i) {
            Fd[i] = bi_to_scaled_double(&F[i], scale_FG);
            Gd[i] = bi_to_scaled_double(&G[i], scale_FG);
        }
        pqc_fndsa_fft(Fd, logn);
        pqc_fndsa_fft(Gd, logn);

        if (logn == 0u) {
            double den = fd[0] * fd[0] + gd[0] * gd[0];
            if (den <= 0.0) break;
            kd[0] = (Fd[0] * fd[0] + Gd[0] * gd[0]) / den;
        } else {
            size_t hn = n >> 1;
            for (size_t u = 0u; u < hn; ++u) {
                double fr = fd[u], fi = fd[u + hn], gr = gd[u], gi = gd[u + hn];
                double Fr = Fd[u], Fi = Fd[u + hn], Gr = Gd[u], Gi = Gd[u + hn];
                double den = (fr * fr + fi * fi) + (gr * gr + gi * gi);
                if (den <= 0.0) { kd[u] = 0.0; kd[u + hn] = 0.0; continue; }
                kd[u]      = ((Fr * fr + Fi * fi) + (Gr * gr + Gi * gi)) / den;
                kd[u + hn] = ((Fi * fr - Fr * fi) + (Gi * gr - Gr * gi)) / den;
            }
            pqc_fndsa_ifft(kd, logn);
        }

        int diff_shift = (int)scale_FG - (int)scale_fg;
        double max_abs = 0.0;
        for (size_t i = 0u; i < n; ++i) {
            double v = fabs(kd[i]);
            if (v > max_abs) max_abs = v;
        }
        if (max_abs == 0.0) break;

        int k_bits = (max_abs >= 1.0) ? (ilogb(max_abs) + 1) : 0;
        int tot_bits = diff_shift + k_bits;
        size_t k_shift = (tot_bits > 26) ? (size_t)(tot_bits - 26) : 0u;
        int adj = diff_shift - (int)k_shift;

        bool any_nz = false;
        for (size_t i = 0u; i < n; ++i) {
            double scaled = ldexp(kd[i], adj);
            if (scaled > 1e9) scaled = 1e9;
            if (scaled < -1e9) scaled = -1e9;
            k_int[i] = (int32_t)llround(scaled);
            if (k_int[i] != 0) any_nz = true;
        }
        if (!any_nz) break;

        for (size_t i = 0u; i < n; ++i) {
            int32_t ki = k_int[i];
            if (ki == 0) continue;
            for (size_t j = 0u; j < n; ++j) {
                size_t idx = i + j;
                int32_t kval = ki;
                if (idx >= n) { idx -= n; kval = -kval; }
                bi_sub_mul_i32_shifted(&F[idx], &f[j], kval, k_shift, tmp_limbs, tmp_cap);
                bi_sub_mul_i32_shifted(&G[idx], &g[j], kval, k_shift, tmp_limbs, tmp_cap);
            }
        }
        size_t new_sFG = fn_max_poly_bits(F, G, n);
        if (k_shift == 0u) {
            if (new_sFG >= prev_sFG) { if (++stalls >= 4u) break; }
            else { stalls = 0u; }
        } else {
            stalls = 0u;
        }
        prev_sFG = new_sFG;
    }
}

static bool fn_ntru_solve_rec(unsigned logn, unsigned top_logn,
                              const fn_bi_t *f, const fn_bi_t *g,
                              fn_bi_t *F, fn_bi_t *G) {
    if (logn == 0u) {
        if (!bi_gcd_ext(&f[0], &g[0], &G[0], &F[0])) return false;
        bi_mul_u32(&G[0], (uint32_t)FN_Q);
        bi_mul_u32(&F[0], (uint32_t)FN_Q);
        F[0].sign = -F[0].sign;
        return true;
    }

    size_t n  = (size_t)1u << logn;
    size_t hn = n >> 1;
    size_t ratio = (size_t)1u << (top_logn - (logn - 1u));
    size_t child_cap = (28u * ratio + 256u) / BI_BITS + 8u;
    size_t tmp_cap   = 2u * child_cap + 8u;

    fn_bi_t *cf = (fn_bi_t *)calloc(4u * hn, sizeof(fn_bi_t));
    uint32_t *pool = (uint32_t *)calloc(4u * hn * child_cap + tmp_cap, sizeof(uint32_t));
    if (!cf || !pool) { free(cf); free(pool); return false; }

    fn_bi_t *cg = cf + hn, *cF = cg + hn, *cG = cF + hn;
    uint32_t *tmp_limbs = pool + 4u * hn * child_cap;
    for (size_t i = 0u; i < hn; ++i) {
        bi_init(&cf[i], pool + (0u * hn + i) * child_cap, child_cap);
        bi_init(&cg[i], pool + (1u * hn + i) * child_cap, child_cap);
        bi_init(&cF[i], pool + (2u * hn + i) * child_cap, child_cap);
        bi_init(&cG[i], pool + (3u * hn + i) * child_cap, child_cap);
    }

    fn_bi_field_norm(cf, f, n, tmp_limbs, tmp_cap);
    fn_bi_field_norm(cg, g, n, tmp_limbs, tmp_cap);

    bool ok = fn_ntru_solve_rec(logn - 1u, top_logn, cf, cg, cF, cG);
    if (ok) {
        fn_bi_lift(F, cF, g, n, tmp_limbs, tmp_cap);
        fn_bi_lift(G, cG, f, n, tmp_limbs, tmp_cap);
        fn_babai_reduce(logn, f, g, F, G, tmp_limbs, tmp_cap);
    }

    secure_memzero(pool, (4u * hn * child_cap + tmp_cap) * sizeof(uint32_t));
    free(cf);
    free(pool);
    return ok;
}

bool pqc_fndsa_verify_ntru_eq(size_t N,
                              const int16_t *f, const int16_t *g,
                              const int16_t *F, const int16_t *G) {
    if ((N != 512u && N != 1024u) || !f || !g || !F || !G) return false;
    int64_t acc[FN_MAX_N];
    memset(acc, 0, N * sizeof(int64_t));
    for (size_t i = 0u; i < N; ++i) {
        int64_t fi = f[i], gi = g[i];
        for (size_t j = 0u; j < N; ++j) {
            size_t idx = i + j;
            int64_t term = fi * (int64_t)G[j] - gi * (int64_t)F[j];
            if (idx >= N) acc[idx - N] -= term;
            else          acc[idx]     += term;
        }
    }
    if (acc[0] != (int64_t)FN_Q) return false;
    for (size_t i = 1u; i < N; ++i) {
        if (acc[i] != 0) return false;
    }
    return true;
}

int pqc_fndsa_ntru_solve(size_t N, const int16_t *f_in, const int16_t *g_in,
                         int16_t *F_out, int16_t *G_out) {
    if ((N != 512u && N != 1024u) || !f_in || !g_in || !F_out || !G_out) return -1;
    unsigned logn = (N == 1024u) ? 10u : 9u;
    const size_t top_cap = 16u;

    fn_bi_t *polys = (fn_bi_t *)calloc(4u * N, sizeof(fn_bi_t));
    uint32_t *pool = (uint32_t *)calloc(4u * N * top_cap, sizeof(uint32_t));
    if (!polys || !pool) { free(polys); free(pool); return -1; }

    fn_bi_t *f = polys, *g = f + N, *F = g + N, *G = F + N;
    for (size_t i = 0u; i < N; ++i) {
        bi_init(&f[i], pool + (0u * N + i) * top_cap, top_cap);
        bi_init(&g[i], pool + (1u * N + i) * top_cap, top_cap);
        bi_init(&F[i], pool + (2u * N + i) * top_cap, top_cap);
        bi_init(&G[i], pool + (3u * N + i) * top_cap, top_cap);
        bi_set_i64(&f[i], (int64_t)f_in[i]);
        bi_set_i64(&g[i], (int64_t)g_in[i]);
    }

    int rc = -1;
    if (fn_ntru_solve_rec(logn, logn, f, g, F, G)) {
        bool range_ok = true;
        for (size_t i = 0u; i < N; ++i) {
            if (F[i].len > 1u || G[i].len > 1u) { range_ok = false; break; }
            int64_t fv = (F[i].len == 1u) ? (int64_t)F[i].d[0] * F[i].sign : 0;
            int64_t gv = (G[i].len == 1u) ? (int64_t)G[i].d[0] * G[i].sign : 0;
            if (fv < -127 || fv > 127 || gv < -127 || gv > 127) { range_ok = false; break; }
            F_out[i] = (int16_t)fv;
            G_out[i] = (int16_t)gv;
        }
        if (range_ok && pqc_fndsa_verify_ntru_eq(N, f_in, g_in, F_out, G_out)) {
            rc = 0;
        }
    }

    secure_memzero(pool, 4u * N * top_cap * sizeof(uint32_t));
    free(polys);
    free(pool);
    return rc;
}
