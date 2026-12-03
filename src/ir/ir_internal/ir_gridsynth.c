/**
 * @file ir_gridsynth.c
 * @brief Real Ross-Selinger Gridsynth Rz(theta) -> Exact Clifford+T Synthesizer (arXiv:1403.2975).
 *
 * Implements:
 *   1. Portable 128-bit integer arithmetic (native __int128 on GCC/Clang, 2x64-bit fallback on MSVC)
 *   2. Portable 106-bit double-double arithmetic for high-precision 4D LLL lattice reduction
 *   3. Exact Z[omega] (omega = e^{i*pi/4}) and Z[sqrt(2)] ring operations + Euclidean GCD
 *   4. 4D LLL + Fincke-Pohst candidate enumeration in the Ross-Selinger epsilon-crescent
 *   5. Norm-equation solver t^dagger * t = 2^k - |u|^2 via Miller-Rabin + Z[omega] GCD
 *   6. Exact Giles-Selinger / Kliuchnikov-Maslov-Mosca decomposition into {H, S, T} gates
 *   7. Direct 2x2 unitary matrix verification of min_phi ||U_synth - e^{i*phi} Rz(theta)||_F <= eps
 */

#include "ir_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Portable 128-bit Signed/Unsigned Integer Arithmetic
 * ========================================================================= */

#if defined(__SIZEOF_INT128__) && !defined(_MSC_VER)
typedef __uint128_t gs_u128_t;
typedef __int128_t  gs_i128_t;

static inline gs_u128_t u128_from_u64(uint64_t x) { return (gs_u128_t)x; }
static inline gs_i128_t i128_from_i64(int64_t x)  { return (gs_i128_t)x; }
static inline uint64_t  u128_lo(gs_u128_t x)      { return (uint64_t)x; }
static inline uint64_t  u128_hi(gs_u128_t x)      { return (uint64_t)(x >> 64); }
static inline bool      u128_is_zero(gs_u128_t x) { return x == 0; }
static inline bool      u128_is_one(gs_u128_t x)  { return x == 1; }
static inline int       u128_cmp(gs_u128_t a, gs_u128_t b) { return (a < b) ? -1 : (a > b ? 1 : 0); }
static inline gs_u128_t u128_add(gs_u128_t a, gs_u128_t b) { return a + b; }
static inline gs_u128_t u128_sub(gs_u128_t a, gs_u128_t b) { return a - b; }
static inline gs_u128_t u128_mul(gs_u128_t a, gs_u128_t b) { return a * b; }
static inline gs_u128_t u128_div(gs_u128_t a, gs_u128_t b) { return a / b; }
static inline gs_u128_t u128_mod(gs_u128_t a, gs_u128_t b) { return a % b; }
static inline gs_u128_t u128_shr1(gs_u128_t a)             { return a >> 1; }
static inline gs_i128_t i128_add(gs_i128_t a, gs_i128_t b) { return a + b; }
static inline gs_i128_t i128_sub(gs_i128_t a, gs_i128_t b) { return a - b; }
static inline gs_i128_t i128_neg(gs_i128_t a)              { return -a; }
static inline gs_i128_t i128_mul(gs_i128_t a, gs_i128_t b) { return a * b; }
static inline bool      i128_is_neg(gs_i128_t a)           { return a < 0; }
static inline bool      i128_is_zero(gs_i128_t a)          { return a == 0; }
static inline gs_u128_t i128_abs(gs_i128_t a)              { return a < 0 ? (gs_u128_t)(-a) : (gs_u128_t)a; }
static inline int64_t   i128_to_i64(gs_i128_t a)           { return (int64_t)a; }
static inline gs_i128_t i128_from_u128(gs_u128_t x)        { return (gs_i128_t)x; }
#else
typedef struct { uint64_t lo, hi; } gs_u128_t;
typedef struct { uint64_t lo; int64_t hi; } gs_i128_t;

static inline gs_u128_t u128_from_u64(uint64_t x) { return (gs_u128_t){x, 0ULL}; }
static inline gs_i128_t i128_from_i64(int64_t x)  { return (gs_i128_t){(uint64_t)x, x < 0 ? -1LL : 0LL}; }
static inline uint64_t  u128_lo(gs_u128_t x)      { return x.lo; }
static inline uint64_t  u128_hi(gs_u128_t x)      { return x.hi; }
static inline bool      u128_is_zero(gs_u128_t x) { return x.lo == 0ULL && x.hi == 0ULL; }
static inline bool      u128_is_one(gs_u128_t x)  { return x.lo == 1ULL && x.hi == 0ULL; }
static inline int u128_cmp(gs_u128_t a, gs_u128_t b) {
    if (a.hi != b.hi) return a.hi < b.hi ? -1 : 1;
    if (a.lo != b.lo) return a.lo < b.lo ? -1 : 1;
    return 0;
}
static inline gs_u128_t u128_add(gs_u128_t a, gs_u128_t b) {
    gs_u128_t r; r.lo = a.lo + b.lo; r.hi = a.hi + b.hi + (r.lo < a.lo ? 1ULL : 0ULL); return r;
}
static inline gs_u128_t u128_sub(gs_u128_t a, gs_u128_t b) {
    gs_u128_t r; r.lo = a.lo - b.lo; r.hi = a.hi - b.hi - (a.lo < b.lo ? 1ULL : 0ULL); return r;
}
static inline gs_u128_t u128_shr1(gs_u128_t a) {
    return (gs_u128_t){(a.lo >> 1) | (a.hi << 63), a.hi >> 1};
}
static inline gs_u128_t u128_mul(gs_u128_t a, gs_u128_t b) {
    uint64_t a0 = a.lo & 0xFFFFFFFFULL, a1 = a.lo >> 32;
    uint64_t b0 = b.lo & 0xFFFFFFFFULL, b1 = b.lo >> 32;
    uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    uint64_t lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32) + a.lo * b.hi + a.hi * b.lo;
    return (gs_u128_t){lo, hi};
}
static void u128_divmod(gs_u128_t a, gs_u128_t b, gs_u128_t* q_out, gs_u128_t* r_out) {
    gs_u128_t q = {0, 0}, r = {0, 0};
    for (int i = 127; i >= 0; --i) {
        r.hi = (r.hi << 1) | (r.lo >> 63);
        r.lo = (r.lo << 1) | ((i >= 64) ? ((a.hi >> (i - 64)) & 1ULL) : ((a.lo >> i) & 1ULL));
        if (u128_cmp(r, b) >= 0) {
            r = u128_sub(r, b);
            if (i >= 64) q.hi |= (1ULL << (i - 64));
            else q.lo |= (1ULL << i);
        }
    }
    if (q_out) *q_out = q;
    if (r_out) *r_out = r;
}
static inline gs_u128_t u128_div(gs_u128_t a, gs_u128_t b) { gs_u128_t q; u128_divmod(a, b, &q, NULL); return q; }
static inline gs_u128_t u128_mod(gs_u128_t a, gs_u128_t b) { gs_u128_t r; u128_divmod(a, b, NULL, &r); return r; }
static inline bool i128_is_neg(gs_i128_t a) { return a.hi < 0; }
static inline bool i128_is_zero(gs_i128_t a) { return a.lo == 0ULL && a.hi == 0LL; }
static inline gs_i128_t i128_add(gs_i128_t a, gs_i128_t b) {
    gs_u128_t r = u128_add((gs_u128_t){a.lo, (uint64_t)a.hi}, (gs_u128_t){b.lo, (uint64_t)b.hi});
    return (gs_i128_t){r.lo, (int64_t)r.hi};
}
static inline gs_i128_t i128_sub(gs_i128_t a, gs_i128_t b) {
    gs_u128_t r = u128_sub((gs_u128_t){a.lo, (uint64_t)a.hi}, (gs_u128_t){b.lo, (uint64_t)b.hi});
    return (gs_i128_t){r.lo, (int64_t)r.hi};
}
static inline gs_i128_t i128_neg(gs_i128_t a) {
    return i128_sub((gs_i128_t){0, 0}, a);
}
static inline gs_u128_t i128_abs(gs_i128_t a) {
    if (a.hi < 0) a = i128_neg(a);
    return (gs_u128_t){a.lo, (uint64_t)a.hi};
}
static inline gs_i128_t i128_from_u128(gs_u128_t x) { return (gs_i128_t){x.lo, (int64_t)x.hi}; }
static inline gs_i128_t i128_mul(gs_i128_t a, gs_i128_t b) {
    bool neg = (a.hi < 0) ^ (b.hi < 0);
    gs_u128_t p = u128_mul(i128_abs(a), i128_abs(b));
    gs_i128_t res = i128_from_u128(p);
    return neg ? i128_neg(res) : res;
}
static inline int64_t i128_to_i64(gs_i128_t a) { return (int64_t)a.lo; }
#endif

static gs_u128_t u128_mulmod(gs_u128_t a, gs_u128_t b, gs_u128_t mod) {
    a = u128_mod(a, mod);
    b = u128_mod(b, mod);
    gs_u128_t res = u128_from_u64(0ULL);
    while (!u128_is_zero(b)) {
        if (u128_lo(b) & 1ULL) {
            gs_u128_t diff = u128_sub(mod, a);
            if (u128_cmp(res, diff) >= 0) res = u128_sub(res, diff);
            else res = u128_add(res, a);
        }
        gs_u128_t diff = u128_sub(mod, a);
        if (u128_cmp(a, diff) >= 0) a = u128_sub(a, diff);
        else a = u128_add(a, a);
        b = u128_shr1(b);
    }
    return res;
}

static gs_u128_t u128_powmod(gs_u128_t base, gs_u128_t exp, gs_u128_t mod) {
    gs_u128_t res = u128_from_u64(1ULL);
    base = u128_mod(base, mod);
    while (!u128_is_zero(exp)) {
        if (u128_lo(exp) & 1ULL) res = u128_mulmod(res, base, mod);
        base = u128_mulmod(base, base, mod);
        exp = u128_shr1(exp);
    }
    return res;
}

static bool u128_is_probable_prime(gs_u128_t n) {
    if (u128_cmp(n, u128_from_u64(2ULL)) < 0) return false;
    static const uint64_t witnesses[12] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (int i = 0; i < 12; ++i) {
        gs_u128_t w = u128_from_u64(witnesses[i]);
        if (u128_cmp(n, w) == 0) return true;
        if (u128_is_zero(u128_mod(n, w))) return false;
    }
    gs_u128_t n1 = u128_sub(n, u128_from_u64(1ULL));
    gs_u128_t d = n1;
    int s = 0;
    while ((u128_lo(d) & 1ULL) == 0ULL) { d = u128_shr1(d); s++; }
    for (int i = 0; i < 12; ++i) {
        gs_u128_t a = u128_from_u64(witnesses[i]);
        if (u128_cmp(a, n1) >= 0) continue;
        gs_u128_t x = u128_powmod(a, d, n);
        if (u128_is_one(x) || u128_cmp(x, n1) == 0) continue;
        bool composite = true;
        for (int r = 1; r < s; ++r) {
            x = u128_mulmod(x, x, n);
            if (u128_cmp(x, n1) == 0) { composite = false; break; }
        }
        if (composite) return false;
    }
    return true;
}

/* =========================================================================
 * Portable 106-bit Double-Double Arithmetic (for High-Precision 4D LLL)
 * ========================================================================= */

typedef struct { double hi, lo; } dd_t;

static inline dd_t dd_make(double hi, double lo) { return (dd_t){hi, lo}; }
static inline dd_t dd_from_d(double x) { return (dd_t){x, 0.0}; }

static inline dd_t dd_two_sum(double a, double b) {
    double s = a + b;
    double v = s - a;
    double e = (a - (s - v)) + (b - v);
    return (dd_t){s, e};
}

static inline dd_t dd_quick_two_sum(double a, double b) {
    double s = a + b;
    double e = b - (s - a);
    return (dd_t){s, e};
}

static inline dd_t dd_two_prod(double a, double b) {
    double p = a * b;
    double e = fma(a, b, -p);
    return (dd_t){p, e};
}

static inline dd_t dd_add(dd_t a, dd_t b) {
    dd_t s = dd_two_sum(a.hi, b.hi);
    dd_t t = dd_two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = dd_quick_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return dd_quick_two_sum(s.hi, s.lo);
}

static inline dd_t dd_sub(dd_t a, dd_t b) {
    return dd_add(a, dd_make(-b.hi, -b.lo));
}

static inline dd_t dd_mul(dd_t a, dd_t b) {
    dd_t p = dd_two_prod(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return dd_quick_two_sum(p.hi, p.lo);
}

static inline dd_t dd_div(dd_t a, dd_t b) {
    double q1 = a.hi / b.hi;
    dd_t r = dd_sub(a, dd_mul(b, dd_from_d(q1)));
    double q2 = r.hi / b.hi;
    r = dd_sub(r, dd_mul(b, dd_from_d(q2)));
    double q3 = r.hi / b.hi;
    dd_t s = dd_quick_two_sum(q1, q2);
    return dd_add(s, dd_from_d(q3));
}

static inline dd_t dd_sqrt2(void) {
    return dd_make(1.41421356237309514547e+00, -9.6672933134529132e-17);
}

static inline dd_t dd_inv_sqrt2(void) {
    return dd_make(7.07106781186547572737e-01, -4.8336466567264566e-17);
}

static inline double dd_to_d(dd_t a) { return a.hi + a.lo; }

/* 106-bit double-double cos(x) and sin(x) for |x| <= pi/8 (~0.393):
 * 10 Taylor terms give < 1e-31 error, preventing 53-bit cos^2+sin^2 drift
 * from falsely rejecting candidates when eps^2/4 ~ 2.5e-21 (eps = 1e-10). */
static void dd_sincos_small(double x_in, dd_t* out_c, dd_t* out_s) {
    dd_t x = dd_from_d(x_in);
    dd_t x2 = dd_mul(x, x);
    dd_t neg_x2 = dd_make(-x2.hi, -x2.lo);

    dd_t c_sum = dd_from_d(1.0);
    dd_t c_term = dd_from_d(1.0);
    for (int n = 1; n <= 12; ++n) {
        double denom = (double)(2 * n - 1) * (double)(2 * n);
        c_term = dd_div(dd_mul(c_term, neg_x2), dd_from_d(denom));
        c_sum = dd_add(c_sum, c_term);
    }

    dd_t s_sum = x;
    dd_t s_term = x;
    for (int n = 1; n <= 12; ++n) {
        double denom = (double)(2 * n) * (double)(2 * n + 1);
        s_term = dd_div(dd_mul(s_term, neg_x2), dd_from_d(denom));
        s_sum = dd_add(s_sum, s_term);
    }
    *out_c = c_sum;
    *out_s = s_sum;
}

/* =========================================================================
 * Exact Ring Arithmetic in Z[omega] (omega = e^{i*pi/4}) and Z[sqrt(2)]
 * ========================================================================= */

typedef struct { gs_i128_t a, b, c, d; } zw_t;
typedef struct { gs_i128_t a, b; } z2_t; /* a + b*sqrt(2) */

static inline zw_t zw_from_i64(int64_t a, int64_t b, int64_t c, int64_t d) {
    return (zw_t){i128_from_i64(a), i128_from_i64(b), i128_from_i64(c), i128_from_i64(d)};
}

static inline bool zw_is_zero(zw_t u) {
    return i128_is_zero(u.a) && i128_is_zero(u.b) && i128_is_zero(u.c) && i128_is_zero(u.d);
}

static inline zw_t zw_add(zw_t u, zw_t v) {
    return (zw_t){i128_add(u.a, v.a), i128_add(u.b, v.b), i128_add(u.c, v.c), i128_add(u.d, v.d)};
}

static inline zw_t zw_sub(zw_t u, zw_t v) {
    return (zw_t){i128_sub(u.a, v.a), i128_sub(u.b, v.b), i128_sub(u.c, v.c), i128_sub(u.d, v.d)};
}

static inline zw_t zw_mul(zw_t u, zw_t v) {
    zw_t r;
    r.a = i128_sub(i128_sub(i128_sub(i128_mul(u.a, v.a), i128_mul(u.b, v.d)), i128_mul(u.c, v.c)), i128_mul(u.d, v.b));
    r.b = i128_sub(i128_sub(i128_add(i128_mul(u.a, v.b), i128_mul(u.b, v.a)), i128_mul(u.c, v.d)), i128_mul(u.d, v.c));
    r.c = i128_sub(i128_add(i128_add(i128_mul(u.a, v.c), i128_mul(u.b, v.b)), i128_mul(u.c, v.a)), i128_mul(u.d, v.d));
    r.d = i128_add(i128_add(i128_add(i128_mul(u.a, v.d), i128_mul(u.b, v.c)), i128_mul(u.c, v.b)), i128_mul(u.d, v.a));
    return r;
}

static inline zw_t zw_conj(zw_t u) {
    return (zw_t){u.a, i128_neg(u.d), i128_neg(u.c), i128_neg(u.b)};
}

static inline zw_t zw_mul_wpow(zw_t u, int m) {
    m %= 8; if (m < 0) m += 8;
    for (int i = 0; i < m; ++i) {
        zw_t next = {i128_neg(u.d), u.a, u.b, u.c};
        u = next;
    }
    return u;
}

static inline z2_t zw_norm_z2(zw_t u) {
    gs_i128_t a = i128_add(i128_add(i128_mul(u.a, u.a), i128_mul(u.b, u.b)),
                           i128_add(i128_mul(u.c, u.c), i128_mul(u.d, u.d)));
    gs_i128_t b = i128_sub(i128_add(i128_add(i128_mul(u.a, u.b), i128_mul(u.b, u.c)),
                                    i128_mul(u.c, u.d)),
                           i128_mul(u.d, u.a));
    return (z2_t){a, b};
}

static inline gs_i128_t z2_norm_int(z2_t x) {
    gs_i128_t a2 = i128_mul(x.a, x.a);
    gs_i128_t b2 = i128_mul(x.b, x.b);
    return i128_sub(a2, i128_add(b2, b2));
}

static bool z2_is_positive(z2_t x) {
    bool an = i128_is_neg(x.a), bn = i128_is_neg(x.b);
    bool az = i128_is_zero(x.a), bz = i128_is_zero(x.b);
    if (az && bz) return false;
    if (!an && !bn) return true;
    if (an && bn) return false;
    gs_u128_t a2 = u128_mul(i128_abs(x.a), i128_abs(x.a));
    gs_u128_t b2 = u128_mul(i128_abs(x.b), i128_abs(x.b));
    gs_u128_t two_b2 = u128_add(b2, b2);
    return !an ? (u128_cmp(a2, two_b2) > 0) : (u128_cmp(two_b2, a2) > 0);
}

static inline bool z2_is_totally_positive(z2_t x) {
    return z2_is_positive(x) && z2_is_positive((z2_t){x.a, i128_neg(x.b)});
}

static inline zw_t z2_to_zw(z2_t x) {
    /* a + b*sqrt(2) = a + b*(w - w^3) */
    return (zw_t){x.a, x.b, i128_from_i64(0), i128_neg(x.b)};
}

static gs_i128_t i128_round_div(gs_i128_t num, gs_u128_t den) {
    bool neg = i128_is_neg(num);
    gs_u128_t anum = i128_abs(num);
    gs_u128_t half = u128_shr1(den);
    gs_u128_t q = u128_div(u128_add(anum, half), den);
    gs_i128_t sq = i128_from_u128(q);
    return neg ? i128_neg(sq) : sq;
}

/* Exact Euclidean GCD in Z[omega] (norm-Euclidean domain!) */
static zw_t zw_gcd(zw_t x, zw_t y) {
    for (int iter = 0; iter < 512 && !zw_is_zero(y); ++iter) {
        z2_t ny = zw_norm_z2(y);
        gs_u128_t den = i128_abs(z2_norm_int(ny));
        if (u128_is_zero(den)) break;
        /* x / y = (x * conj(y) * galois_conj(ny)) / N(ny) */
        zw_t num = zw_mul(zw_mul(x, zw_conj(y)), z2_to_zw((z2_t){ny.a, i128_neg(ny.b)}));
        zw_t q = {
            i128_round_div(num.a, den),
            i128_round_div(num.b, den),
            i128_round_div(num.c, den),
            i128_round_div(num.d, den)
        };
        zw_t rem = zw_sub(x, zw_mul(q, y));
        x = y;
        y = rem;
    }
    return x;
}

static double i128_to_double(gs_i128_t x) {
    bool neg = i128_is_neg(x);
    gs_u128_t a = i128_abs(x);
    double v = (double)u128_hi(a) * 18446744073709551616.0 + (double)u128_lo(a);
    return neg ? -v : v;
}

static dd_t dd_from_i128(gs_i128_t x) {
    bool neg = i128_is_neg(x);
    gs_u128_t a = i128_abs(x);
    uint64_t hi = u128_hi(a);
    uint64_t lo = u128_lo(a);
    /* Split 128-bit unsigned into three 43-bit chunks exact in double */
    double p2_64 = 18446744073709551616.0;
    double lo_hi = (double)(lo >> 32) * 4294967296.0;
    double lo_lo = (double)(lo & 0xFFFFFFFFULL);
    dd_t v = dd_add(dd_mul(dd_from_d((double)hi), dd_from_d(p2_64)),
                    dd_add(dd_from_d(lo_hi), dd_from_d(lo_lo)));
    return neg ? dd_make(-v.hi, -v.lo) : v;
}

static gs_i128_t dd_round_to_i128(dd_t x) {
    bool neg = (x.hi < 0.0) || (x.hi == 0.0 && x.lo < 0.0);
    if (neg) x = dd_make(-x.hi, -x.lo);
    x = dd_add(x, dd_from_d(0.5));
    double p2_64 = 18446744073709551616.0;
    double hi_d = floor(x.hi / p2_64);
    dd_t rem = dd_sub(x, dd_mul(dd_from_d(hi_d), dd_from_d(p2_64)));
    double lo_d = floor(dd_to_d(rem));
    if (lo_d < 0.0) { hi_d -= 1.0; lo_d += p2_64; }
    if (lo_d >= p2_64) { hi_d += 1.0; lo_d -= p2_64; }
    uint64_t hi = (hi_d > 0.0) ? (uint64_t)hi_d : 0ULL;
    uint64_t lo = (lo_d > 0.0) ? (uint64_t)lo_d : 0ULL;
    gs_u128_t mag = u128_add(u128_mul(u128_from_u64(hi), u128_add(u128_mul(u128_from_u64(1ULL << 32), u128_from_u64(1ULL << 32)), u128_from_u64(0ULL))), u128_from_u64(lo));
    gs_i128_t res = i128_from_u128(mag);
    return neg ? i128_neg(res) : res;
}

/* Balance a Z[omega] factor by unit powers of lambda = 1 + sqrt(2) so |tau| ~ |tau^*| */
static zw_t zw_unit_balance(zw_t tau) {
    const zw_t lam = zw_from_i64(1, 1, 0, -1);
    const zw_t lam_inv = zw_from_i64(-1, 1, 0, -1);
    for (int step = 0; step < 64; ++step) {
        z2_t n = zw_norm_z2(tau);
        double na = i128_to_double(n.a);
        double nb = i128_to_double(n.b);
        double real_n = na + nb * 1.4142135623730951;
        double gal_n = na - nb * 1.4142135623730951;
        if (real_n > gal_n * 5.82842712474619) tau = zw_mul(tau, lam_inv);
        else if (gal_n > real_n * 5.82842712474619) tau = zw_mul(tau, lam);
        else break;
    }
    return tau;
}

/* Divide xi in Z[sqrt(2)] by a unit power lambda^{2j} = (3 + 2*sqrt(2))^j to match norm of t */
static bool zw_adjust_unit_for_norm(zw_t* t_io, z2_t target_xi) {
    const zw_t lam = zw_from_i64(1, 1, 0, -1);
    const zw_t lam_inv = zw_from_i64(-1, 1, 0, -1);
    zw_t cur = *t_io;
    double dt = i128_to_double(target_xi.a) + i128_to_double(target_xi.b) * 1.4142135623730951;
    for (int step = 0; step < 120; ++step) {
        z2_t n = zw_norm_z2(cur);
        if (i128_is_zero(i128_sub(n.a, target_xi.a)) && i128_is_zero(i128_sub(n.b, target_xi.b))) {
            *t_io = cur;
            return true;
        }
        double dn = i128_to_double(n.a) + i128_to_double(n.b) * 1.4142135623730951;
        if (dn < dt) cur = zw_mul(cur, lam);
        else cur = zw_mul(cur, lam_inv);
    }
    return false;
}

/* Integer floor(sqrt(n)) for 128-bit unsigned integers */
static gs_u128_t u128_isqrt(gs_u128_t n) {
    if (u128_is_zero(n)) return u128_from_u64(0ULL);
    double approx = sqrt((double)u128_hi(n) * 18446744073709551616.0 + (double)u128_lo(n));
    uint64_t x0 = (approx >= 18446744073709551615.0) ? 0xFFFFFFFFFFFFFFFFULL : (uint64_t)approx;
    if (x0 == 0ULL) x0 = 1ULL;
    gs_u128_t x = u128_from_u64(x0);
    for (int i = 0; i < 8; ++i) {
        gs_u128_t q = u128_div(n, x);
        gs_u128_t next = u128_shr1(u128_add(x, q));
        if (u128_cmp(next, x) == 0) break;
        x = next;
    }
    while (u128_cmp(u128_mul(x, x), n) > 0) x = u128_sub(x, u128_from_u64(1ULL));
    while (u128_cmp(u128_mul(u128_add(x, u128_from_u64(1ULL)), u128_add(x, u128_from_u64(1ULL))), n) <= 0) {
        x = u128_add(x, u128_from_u64(1ULL));
    }
    return x;
}

/* Cornacchia's algorithm: given prime p == 1 (mod 4) and r with r^2 == -1 (mod p),
 * returns Gaussian integer gamma = x + i*y with x^2 + y^2 = p and 0 < x, y < sqrt(p).
 * Avoids p^4 overflow in zw_gcd when p ~ 2^50..2^60 (eps = 1e-10). */
static bool cornacchia_gaussian_factor(gs_u128_t p, gs_u128_t r, zw_t* out_gamma) {
    gs_u128_t half_p = u128_shr1(p);
    if (u128_cmp(r, half_p) > 0) r = u128_sub(p, r);
    gs_u128_t lim = u128_isqrt(p);
    gs_u128_t a = p, b = r;
    while (u128_cmp(b, lim) > 0) {
        gs_u128_t t = u128_mod(a, b);
        a = b;
        b = t;
    }
    gs_u128_t x = b;
    gs_u128_t x2 = u128_mul(x, x);
    if (u128_cmp(x2, p) > 0) return false;
    gs_u128_t rem = u128_sub(p, x2);
    gs_u128_t y = u128_isqrt(rem);
    if (u128_cmp(u128_mul(y, y), rem) != 0) return false;
    *out_gamma = (zw_t){i128_from_u128(x), i128_from_i64(0), i128_from_u128(y), i128_from_i64(0)};
    return true;
}

/* Balance a Z[sqrt(2)] element by unit powers of lambda^2 = 3 + 2*sqrt(2) so |a| ~ sqrt(2)*|b| */
static z2_t z2_unit_balance(z2_t x) {
    for (int step = 0; step < 64; ++step) {
        double a = i128_to_double(x.a), b = i128_to_double(x.b);
        double real_v = fabs(a + b * 1.4142135623730951);
        double gal_v  = fabs(a - b * 1.4142135623730951);
        if (real_v > gal_v * 5.82842712474619) {
            /* Multiply by 3 - 2*sqrt(2) */
            gs_i128_t na = i128_sub(i128_mul(x.a, i128_from_i64(3)), i128_mul(x.b, i128_from_i64(4)));
            gs_i128_t nb = i128_sub(i128_mul(x.b, i128_from_i64(3)), i128_mul(x.a, i128_from_i64(2)));
            x.a = na; x.b = nb;
        } else if (gal_v > real_v * 5.82842712474619) {
            /* Multiply by 3 + 2*sqrt(2) */
            gs_i128_t na = i128_add(i128_mul(x.a, i128_from_i64(3)), i128_mul(x.b, i128_from_i64(4)));
            gs_i128_t nb = i128_add(i128_mul(x.b, i128_from_i64(3)), i128_mul(x.a, i128_from_i64(2)));
            x.a = na; x.b = nb;
        } else {
            break;
        }
    }
    return x;
}

static bool find_sqrt_minus1_mod_p(gs_u128_t p, gs_u128_t* out_r) {
    gs_u128_t p1 = u128_sub(p, u128_from_u64(1ULL));
    gs_u128_t exp = u128_shr1(u128_shr1(p1)); /* (p - 1) / 4 */
    for (uint64_t a = 2ULL; a < 100ULL; ++a) {
        gs_u128_t r = u128_powmod(u128_from_u64(a), exp, p);
        if (u128_cmp(u128_mulmod(r, r, p), p1) == 0) {
            *out_r = r;
            return true;
        }
    }
    return false;
}

/* Solve t^dagger * t = xi in Z[omega] when xi is easy-solvable (Ross-Selinger Section 5) */
static bool solve_norm_equation(z2_t xi, zw_t* out_t) {
    if (!z2_is_totally_positive(xi)) return false;
    gs_i128_t n_signed = z2_norm_int(xi);
    if (i128_is_neg(n_signed) || i128_is_zero(n_signed)) return false;

    z2_t rem = xi;
    zw_t acc = zw_from_i64(1, 0, 0, 0);
    const zw_t delta = zw_from_i64(1, 1, 0, 0); /* |1+w|^2 = 2 + sqrt(2) */

    /* Extract all factors of 2 via (2 + sqrt(2)) = |1 + w|^2 */
    while ((u128_lo(i128_abs(rem.a)) & 1ULL) == 0ULL) {
        gs_i128_t half_a = i128_round_div(rem.a, u128_from_u64(2ULL));
        z2_t next = {i128_sub(rem.a, rem.b), i128_sub(rem.b, half_a)};
        rem = next;
        acc = zw_mul(acc, delta);
    }

    gs_u128_t N = i128_abs(z2_norm_int(rem));

    /* Trial divide small odd primes < 128 to handle smooth cofactors cleanly */
    static const uint64_t small_p[30] = {
        3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53,
        59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127
    };
    for (int i = 0; i < 30 && !u128_is_one(N); ++i) {
        uint64_t q = small_p[i];
        gs_u128_t uq = u128_from_u64(q);
        if (!u128_is_zero(u128_mod(N, uq))) continue;

        uint64_t mod8 = q & 7ULL;
        if (mod8 == 7ULL) {
            /* Inert in Z[omega] over Z[sqrt(2)]: skip unless q^2 divides both rem.a and rem.b */
            int exp_q = 0;
            while (u128_is_zero(u128_mod(N, uq))) { N = u128_div(N, uq); exp_q++; }
            if (exp_q & 1) return false;
            return false; /* Keep fast path focused on splitting primes */
        } else if (mod8 == 3ULL || mod8 == 5ULL) {
            /* Inert in Z[sqrt(2)], splits in Z[omega]: q must divide rem.a and rem.b */
            gs_u128_t q2 = u128_from_u64(q * q);
            while (u128_is_zero(u128_mod(N, q2))) {
                if (!u128_is_zero(u128_mod(i128_abs(rem.a), uq)) ||
                    !u128_is_zero(u128_mod(i128_abs(rem.b), uq))) return false;
                rem.a = i128_round_div(rem.a, uq);
                rem.b = i128_round_div(rem.b, uq);
                N = u128_div(N, q2);
                /* Factor q in Z[i] (q==5 mod 8) or Z[sqrt(-2)] (q==3 mod 8) */
                zw_t fq = zw_from_i64(0, 0, 0, 0);
                if (mod8 == 5ULL) {
                    for (int64_t x = 1; x * x < (int64_t)q; ++x) {
                        int64_t y2 = (int64_t)q - x * x;
                        int64_t y = (int64_t)llround(sqrt((double)y2));
                        if (y * y == y2) { fq = zw_from_i64(x, 0, y, 0); break; }
                    }
                } else {
                    for (int64_t y = 1; 2 * y * y < (int64_t)q; ++y) {
                        int64_t x2 = (int64_t)q - 2 * y * y;
                        int64_t x = (int64_t)llround(sqrt((double)x2));
                        if (x * x == x2) { fq = zw_from_i64(x, y, 0, y); break; }
                    }
                }
                if (zw_is_zero(fq)) return false;
                acc = zw_mul(acc, fq);
            }
            if (u128_is_zero(u128_mod(N, uq))) return false;
        } else {
            /* q == 1 (mod 8): splits completely in Z[omega] */
            gs_u128_t r;
            zw_t gamma;
            if (!find_sqrt_minus1_mod_p(uq, &r) || !cornacchia_gaussian_factor(uq, r, &gamma)) return false;
            while (u128_is_zero(u128_mod(N, uq))) {
                z2_t rem_bal = z2_unit_balance(rem);
                zw_t tau = zw_unit_balance(zw_gcd(z2_to_zw(rem_bal), gamma));
                z2_t nt = zw_norm_z2(tau);
                gs_u128_t nnt = i128_abs(z2_norm_int(nt));
                if (u128_cmp(nnt, uq) != 0) return false;
                /* Divide rem by nt in Z[sqrt(2)]: rem * galois_conj(nt) / q */
                gs_i128_t num_a = i128_sub(i128_mul(rem.a, nt.a), i128_add(i128_mul(rem.b, nt.b), i128_mul(rem.b, nt.b)));
                gs_i128_t num_b = i128_sub(i128_mul(rem.b, nt.a), i128_mul(rem.a, nt.b));
                if (!u128_is_zero(u128_mod(i128_abs(num_a), uq)) ||
                    !u128_is_zero(u128_mod(i128_abs(num_b), uq))) return false;
                rem.a = i128_round_div(num_a, uq);
                rem.b = i128_round_div(num_b, uq);
                N = u128_div(N, uq);
                acc = zw_unit_balance(zw_mul(acc, tau));
            }
        }
    }

    /* Remaining cofactor N must be 1 or a probable prime P == 1 (mod 8) */
    if (!u128_is_one(N)) {
        if ((u128_lo(N) & 7ULL) != 1ULL) return false;
        if (!u128_is_probable_prime(N)) return false;
        gs_u128_t r;
        zw_t gamma;
        if (!find_sqrt_minus1_mod_p(N, &r) || !cornacchia_gaussian_factor(N, r, &gamma)) return false;
        z2_t rem_bal = z2_unit_balance(rem);
        zw_t tau = zw_unit_balance(zw_gcd(z2_to_zw(rem_bal), gamma));
        z2_t nt = zw_norm_z2(tau);
        if (u128_cmp(i128_abs(z2_norm_int(nt)), N) != 0) return false;
        acc = zw_unit_balance(zw_mul(acc, tau));
    }

    if (!zw_adjust_unit_for_norm(&acc, xi)) return false;
    /* Final self-certifying check: |acc|^2 == xi identically */
    z2_t check = zw_norm_z2(acc);
    if (!i128_is_zero(i128_sub(check.a, xi.a)) || !i128_is_zero(i128_sub(check.b, xi.b))) {
        return false;
    }
    *out_t = acc;
    return true;
}

/* =========================================================================
 * Exact Giles-Selinger / KMM Decomposition of (u, t, k) -> {H, S, T}
 * ========================================================================= */

static inline bool zw_div_sqrt2(zw_t u, zw_t* out) {
    uint64_t a0 = u128_lo(i128_abs(u.a)) & 1ULL;
    uint64_t b0 = u128_lo(i128_abs(u.b)) & 1ULL;
    uint64_t c0 = u128_lo(i128_abs(u.c)) & 1ULL;
    uint64_t d0 = u128_lo(i128_abs(u.d)) & 1ULL;
    if (a0 != c0 || b0 != d0) return false;
    if (out) {
        gs_u128_t two = u128_from_u64(2ULL);
        out->a = i128_round_div(i128_sub(u.b, u.d), two);
        out->b = i128_round_div(i128_add(u.a, u.c), two);
        out->c = i128_round_div(i128_add(u.b, u.d), two);
        out->d = i128_round_div(i128_sub(u.c, u.a), two);
    }
    return true;
}

static inline bool zw_div_2(zw_t u, zw_t* out) {
    if ((u128_lo(i128_abs(u.a)) & 1ULL) || (u128_lo(i128_abs(u.b)) & 1ULL) ||
        (u128_lo(i128_abs(u.c)) & 1ULL) || (u128_lo(i128_abs(u.d)) & 1ULL)) return false;
    if (out) {
        gs_u128_t two = u128_from_u64(2ULL);
        out->a = i128_round_div(u.a, two);
        out->b = i128_round_div(u.b, two);
        out->c = i128_round_div(u.c, two);
        out->d = i128_round_div(u.d, two);
    }
    return true;
}

typedef struct gs_gate_list {
    moonlab_ir_op_kind_t ops[1024];
    size_t len;
} gs_gate_list_t;

static void gs_push_zpow(gs_gate_list_t* gl, int m) {
    m %= 8; if (m < 0) m += 8;
    if (m & 4) { if (gl->len < 1024u) gl->ops[gl->len++] = MOONLAB_IR_Z; }
    if (m & 2) { if (gl->len < 1024u) gl->ops[gl->len++] = MOONLAB_IR_S; }
    if (m & 1) { if (gl->len < 1024u) gl->ops[gl->len++] = MOONLAB_IR_T; }
}

static int zw_unit_wpow(zw_t u) {
    for (int m = 0; m < 8; ++m) {
        zw_t w = zw_mul_wpow(zw_from_i64(1, 0, 0, 0), m);
        if (i128_is_zero(i128_sub(u.a, w.a)) && i128_is_zero(i128_sub(u.b, w.b)) &&
            i128_is_zero(i128_sub(u.c, w.c)) && i128_is_zero(i128_sub(u.d, w.d))) {
            return m;
        }
    }
    return -1;
}

/* Decompose U = 2^{-k/2} * [[u, -t^*], [t, u^*]] into exact {H, X, Z, S, T} sequence in circuit order */
static bool exact_decompose_zw(zw_t u, zw_t t, int k, gs_gate_list_t* out_fwd) {
    /* Track full 2x2 matrix M = [[u, v], [t, w]] / sqrt(2)^k so determinant phase stays exact */
    zw_t v = zw_sub(zw_from_i64(0, 0, 0, 0), zw_conj(t));
    zw_t w = zw_conj(u);

    gs_gate_list_t left_factors; /* Stored in left-to-right product order: U = G_0 G_1 ... G_{r-1} C_end */
    left_factors.len = 0u;

    int guard = 0;
    while (k > 0 && guard++ < 400) {
        zw_t u2, t2, v2, w2;
        if (zw_div_sqrt2(u, &u2) && zw_div_sqrt2(t, &t2) &&
            zw_div_sqrt2(v, &v2) && zw_div_sqrt2(w, &w2)) {
            u = u2; t = t2; v = v2; w = w2;
            k--;
            continue;
        }

        /* Exact KMM / Giles-Selinger step selection (arXiv:1206.5236 Theorem 1):
         * 1. Depth-1: find m in 0..3 where H * T^{-m} divides by 2 (reduces k by 1 immediately)
         * 2. Depth-2: find m1 where H * T^{-m1} divides by sqrt(2) AND admits a depth-1 div2 m2
         * 3. Depth-3: find m1 -> m2 (div sqrt2) -> m3 (div 2) so k strictly decreases without cycling */
        int chosen_m = -1;
        bool full_div2 = false;
        for (int m = 0; m < 4; ++m) {
            zw_t tm = zw_mul_wpow(t, -m);
            zw_t sum_u = zw_add(u, tm);
            zw_t diff_u = zw_sub(u, tm);
            if (zw_div_2(sum_u, NULL) && zw_div_2(diff_u, NULL)) {
                chosen_m = m;
                full_div2 = true;
                break;
            }
        }
        if (chosen_m < 0) {
            for (int m1 = 0; m1 < 4 && chosen_m < 0; ++m1) {
                zw_t tm1 = zw_mul_wpow(t, -m1);
                zw_t u1, t1;
                if (!zw_div_sqrt2(zw_add(u, tm1), &u1) || !zw_div_sqrt2(zw_sub(u, tm1), &t1)) continue;
                for (int m2 = 0; m2 < 4; ++m2) {
                    zw_t tm2 = zw_mul_wpow(t1, -m2);
                    if (zw_div_2(zw_add(u1, tm2), NULL) && zw_div_2(zw_sub(u1, tm2), NULL)) {
                        chosen_m = m1;
                        break;
                    }
                }
            }
        }
        if (chosen_m < 0) {
            for (int m1 = 0; m1 < 4 && chosen_m < 0; ++m1) {
                zw_t tm1 = zw_mul_wpow(t, -m1);
                zw_t u1, t1;
                if (!zw_div_sqrt2(zw_add(u, tm1), &u1) || !zw_div_sqrt2(zw_sub(u, tm1), &t1)) continue;
                for (int m2 = 0; m2 < 4 && chosen_m < 0; ++m2) {
                    zw_t tm2 = zw_mul_wpow(t1, -m2);
                    zw_t u2, t2;
                    if (!zw_div_sqrt2(zw_add(u1, tm2), &u2) || !zw_div_sqrt2(zw_sub(u1, tm2), &t2)) continue;
                    for (int m3 = 0; m3 < 4; ++m3) {
                        zw_t tm3 = zw_mul_wpow(t2, -m3);
                        if (zw_div_2(zw_add(u2, tm3), NULL) && zw_div_2(zw_sub(u2, tm3), NULL)) {
                            chosen_m = m1;
                            break;
                        }
                    }
                }
            }
        }
        if (chosen_m < 0) return false;

        /* Left-multiply M by H * T^{-chosen_m}:
         *   row0' = (row0 + w^{-m} * row1) / sqrt(2)
         *   row1' = (row0 - w^{-m} * row1) / sqrt(2)
         * Record G = T^{chosen_m} * H in left_factors! */
        zw_t tm = zw_mul_wpow(t, -chosen_m);
        zw_t wm = zw_mul_wpow(w, -chosen_m);
        zw_t nu = zw_add(u, tm), nt = zw_sub(u, tm);
        zw_t nv = zw_add(v, wm), nw = zw_sub(v, wm);
        if (full_div2) {
            if (!zw_div_2(nu, &u) || !zw_div_2(nt, &t) ||
                !zw_div_2(nv, &v) || !zw_div_2(nw, &w)) return false;
            k--;
        } else {
            if (!zw_div_sqrt2(nu, &u) || !zw_div_sqrt2(nt, &t) ||
                !zw_div_sqrt2(nv, &v) || !zw_div_sqrt2(nw, &w)) return false;
        }
        /* Push T^{chosen_m} then H onto left_factors (matrix product order) */
        gs_push_zpow(&left_factors, chosen_m);
        if (left_factors.len < 1024u) left_factors.ops[left_factors.len++] = MOONLAB_IR_H;
    }

    if (k != 0) return false;

    /* Base case k = 0: M is either diag(w^p, w^q) or anti-diag(w^p, w^q) */
    gs_gate_list_t end_gates;
    end_gates.len = 0u;
    if (zw_is_zero(t) && zw_is_zero(v)) {
        int pu = zw_unit_wpow(u), pw = zw_unit_wpow(w);
        if (pu < 0 || pw < 0) return false;
        /* diag(w^pu, w^pw) = w^pu * diag(1, w^{pw - pu}) = T^{pw - pu} (up to global phase) */
        gs_push_zpow(&end_gates, pw - pu);
    } else if (zw_is_zero(u) && zw_is_zero(w)) {
        int pt = zw_unit_wpow(t), pv = zw_unit_wpow(v);
        if (pt < 0 || pv < 0) return false;
        /* [[0, w^pv], [w^pt, 0]] = w^pv * diag(1, w^{pt - pv}) * X */
        gs_push_zpow(&end_gates, pt - pv);
        if (end_gates.len < 1024u) end_gates.ops[end_gates.len++] = MOONLAB_IR_X;
    } else {
        return false;
    }

    /* Convert matrix-product order (left_factors * end_gates) into circuit execution order (reversed!) */
    out_fwd->len = 0u;
    for (size_t i = end_gates.len; i-- > 0u;) {
        if (out_fwd->len < 1024u) out_fwd->ops[out_fwd->len++] = end_gates.ops[i];
    }
    for (size_t i = left_factors.len; i-- > 0u;) {
        if (out_fwd->len < 1024u) out_fwd->ops[out_fwd->len++] = left_factors.ops[i];
    }
    return true;
}

/* =========================================================================
 * 4D Double-Double LLL + Fincke-Pohst Candidate Enumeration
 * ========================================================================= */

typedef struct gs_lll_ctx {
    dd_t B[4][4];       /* Columns B[col][row] of reduced basis */
    gs_i128_t U[4][4];  /* Exact 128-bit unimodular transform: Z[w] coords = u0 + U^T * k */
    dd_t Bstar[4][4];   /* Gram-Schmidt orthogonalized columns */
    dd_t mu[4][4];      /* Gram-Schmidt coefficients mu[i][j] (i > j) */
    dd_t Bnorm2[4];     /* Squared norms of Bstar[i] */
} gs_lll_ctx_t;

static dd_t dd_dot4(const dd_t a[4], const dd_t b[4]) {
    dd_t s = dd_mul(a[0], b[0]);
    s = dd_add(s, dd_mul(a[1], b[1]));
    s = dd_add(s, dd_mul(a[2], b[2]));
    return dd_add(s, dd_mul(a[3], b[3]));
}

static void gs_lll_gram_schmidt(gs_lll_ctx_t* L) {
    for (int i = 0; i < 4; ++i) {
        for (int r = 0; r < 4; ++r) L->Bstar[i][r] = L->B[i][r];
        for (int j = 0; j < i; ++j) {
            dd_t num = dd_dot4(L->B[i], L->Bstar[j]);
            L->mu[i][j] = dd_div(num, L->Bnorm2[j]);
            for (int r = 0; r < 4; ++r) {
                L->Bstar[i][r] = dd_sub(L->Bstar[i][r], dd_mul(L->mu[i][j], L->Bstar[j][r]));
            }
        }
        L->Bnorm2[i] = dd_dot4(L->Bstar[i], L->Bstar[i]);
    }
}

static void gs_lll_reduce(gs_lll_ctx_t* L) {
    gs_lll_gram_schmidt(L);
    int k = 1;
    int guard = 0;
    while (k < 4 && guard++ < 512) {
        for (int j = k - 1; j >= 0; --j) {
            gs_i128_t qi = dd_round_to_i128(L->mu[k][j]);
            if (!i128_is_zero(qi)) {
                dd_t qdd = dd_from_i128(qi);
                for (int r = 0; r < 4; ++r) {
                    L->B[k][r] = dd_sub(L->B[k][r], dd_mul(qdd, L->B[j][r]));
                    L->U[k][r] = i128_sub(L->U[k][r], i128_mul(qi, L->U[j][r]));
                }
                gs_lll_gram_schmidt(L);
            }
        }
        dd_t lhs = dd_add(L->Bnorm2[k], dd_mul(dd_mul(L->mu[k][k - 1], L->mu[k][k - 1]), L->Bnorm2[k - 1]));
        dd_t rhs = dd_mul(dd_from_d(0.99), L->Bnorm2[k - 1]);
        if (dd_to_d(lhs) < dd_to_d(rhs)) {
            for (int r = 0; r < 4; ++r) {
                dd_t tb = L->B[k][r]; L->B[k][r] = L->B[k - 1][r]; L->B[k - 1][r] = tb;
                gs_i128_t tu = L->U[k][r]; L->U[k][r] = L->U[k - 1][r]; L->U[k - 1][r] = tu;
            }
            gs_lll_gram_schmidt(L);
            k = (k > 1) ? (k - 1) : 1;
        } else {
            k++;
        }
    }
}

typedef struct gs_search_state {
    const gs_lll_ctx_t* L;
    dd_t target_gs[4];  /* Shifted target center in Gram-Schmidt basis Bstar */
    gs_i128_t u0[4];    /* Origin lattice shift u0 in Z[omega] */
    double radius2;
    int k_exp;
    dd_t dR;
    dd_t dc;
    dd_t ds;
    double eps;
    gs_i128_t coeff[4];
    size_t candidates_checked;
    size_t max_candidates;
    bool found;
    zw_t found_u;
    zw_t found_t;
} gs_search_state_t;

static void gs_test_candidate(gs_search_state_t* S) {
    S->candidates_checked++;
    /* Reconstruct exact Z[omega] coordinates (a, b, c, d) = u0 + U^T * coeff in 128-bit */
    gs_i128_t abcd[4];
    for (int r = 0; r < 4; ++r) {
        abcd[r] = S->u0[r];
        for (int i = 0; i < 4; ++i) {
            abcd[r] = i128_add(abcd[r], i128_mul(S->L->U[i][r], S->coeff[i]));
        }
    }
    zw_t u = {abcd[0], abcd[1], abcd[2], abcd[3]};
    z2_t nu = zw_norm_z2(u);

    /* Exact 2^k - |u|^2 in Z[sqrt(2)] */
    gs_u128_t two_k = u128_from_u64(1ULL);
    for (int s = 0; s < S->k_exp; ++s) two_k = u128_add(two_k, two_k);
    z2_t xi = {i128_sub(i128_from_u128(two_k), nu.a), i128_neg(nu.b)};
    if (!z2_is_totally_positive(xi)) return;

    /* High-precision Frobenius accuracy check: 1 - Re(u * e^{i*theta/2}) / R <= eps^2 / 4 */
    dd_t invs2 = dd_inv_sqrt2();
    dd_t ux = dd_div(dd_add(dd_from_i128(abcd[0]), dd_mul(dd_from_i128(i128_sub(abcd[1], abcd[3])), invs2)), S->dR);
    dd_t uy = dd_div(dd_add(dd_from_i128(abcd[2]), dd_mul(dd_from_i128(i128_add(abcd[1], abcd[3])), invs2)), S->dR);
    dd_t dot = dd_sub(dd_mul(ux, S->dc), dd_mul(uy, S->ds));
    double one_minus_re = dd_to_d(dd_sub(dd_from_d(1.0), dot));
    if (one_minus_re > 0.245 * S->eps * S->eps) return;

    zw_t t;
    if (solve_norm_equation(xi, &t)) {
        S->found = true;
        S->found_u = u;
        S->found_t = t;
    }
}

static void gs_enum_rec(gs_search_state_t* S, int level, double partial_dist2) {
    if (S->found || S->candidates_checked >= S->max_candidates) return;
    dd_t center = S->target_gs[level];
    for (int i = level + 1; i < 4; ++i) {
        center = dd_sub(center, dd_mul(dd_from_i128(S->coeff[i]), S->L->mu[i][level]));
    }
    double norm2 = dd_to_d(S->L->Bnorm2[level]);
    if (norm2 <= 1e-30) return;
    double rem = S->radius2 - partial_dist2;
    if (rem < 0.0) return;
    double span = sqrt(rem / norm2);
    gs_i128_t c0 = dd_round_to_i128(center);
    double frac = dd_to_d(dd_sub(center, dd_from_i128(c0)));
    int64_t max_off = (int64_t)ceil(span + 1.0);
    if (max_off > 32) max_off = 32;

    for (int64_t step = 0; step <= 2 * max_off && !S->found; ++step) {
        int64_t off = (step == 0) ? 0 : ((step & 1) ? ((step + 1) / 2) : -(step / 2));
        if (off < -max_off || off > max_off) continue;
        double diff = (double)off - frac;
        double nd = partial_dist2 + diff * diff * norm2;
        if (nd > S->radius2) continue;
        S->coeff[level] = i128_add(c0, i128_from_i64(off));
        if (level == 0) {
            gs_test_candidate(S);
        } else {
            gs_enum_rec(S, level - 1, nd);
        }
    }
}

/* Verify synthesized 2x2 unitary against Rz(theta) and return exact phase-invariant Frobenius error */
static double verify_synth_error(const gs_gate_list_t* gl, double theta, size_t* out_t, size_t* out_h) {
    /* 2x2 complex matrix U stored as (re, im) */
    double u00r = 1.0, u00i = 0.0, u01r = 0.0, u01i = 0.0;
    double u10r = 0.0, u10i = 0.0, u11r = 1.0, u11i = 0.0;
    const double invs2 = 0.70710678118654752440;
    size_t tc = 0u, hc = 0u;

    for (size_t i = 0; i < gl->len; ++i) {
        double g00r = 1, g00i = 0, g01r = 0, g01i = 0, g10r = 0, g10i = 0, g11r = 1, g11i = 0;
        switch (gl->ops[i]) {
            case MOONLAB_IR_H:
                hc++;
                g00r = invs2; g01r = invs2; g10r = invs2; g11r = -invs2; break;
            case MOONLAB_IR_X:
                g00r = 0; g01r = 1; g10r = 1; g11r = 0; break;
            case MOONLAB_IR_Z:
                g11r = -1; break;
            case MOONLAB_IR_S:
                g11r = 0; g11i = 1; break;
            case MOONLAB_IR_SDG:
                g11r = 0; g11i = -1; break;
            case MOONLAB_IR_T:
                tc++; g11r = invs2; g11i = invs2; break;
            case MOONLAB_IR_TDG:
                tc++; g11r = invs2; g11i = -invs2; break;
            default: break;
        }
        /* Left-multiply U <- G * U (circuit order: first gate applied first) */
        double n00r = g00r * u00r - g00i * u00i + g01r * u10r - g01i * u10i;
        double n00i = g00r * u00i + g00i * u00r + g01r * u10i + g01i * u10r;
        double n01r = g00r * u01r - g00i * u01i + g01r * u11r - g01i * u11i;
        double n01i = g00r * u01i + g00i * u01r + g01r * u11i + g01i * u11r;
        double n10r = g10r * u00r - g10i * u00i + g11r * u10r - g11i * u10i;
        double n10i = g10r * u00i + g10i * u00r + g11r * u10i + g11i * u10r;
        double n11r = g10r * u01r - g10i * u01i + g11r * u11r - g11i * u11i;
        double n11i = g10r * u01i + g10i * u01r + g11r * u11i + g11i * u11r;
        u00r = n00r; u00i = n00i; u01r = n01r; u01i = n01i;
        u10r = n10r; u10i = n10i; u11r = n11r; u11i = n11i;
    }

    if (out_t) *out_t = tc;
    if (out_h) *out_h = hc;

    /* Cancellation-free phase-invariant Frobenius norm:
     *   phi = arg(Tr(U^dagger * Rz(theta))), then ||e^{i*phi} U - Rz(theta)||_F */
    double c = cos(0.5 * theta), s = sin(0.5 * theta);
    double tr_r = (u00r * c - u00i * s) + (u11r * c + u11i * s);
    double tr_i = (-u00i * c - u00r * s) + (-u11i * c + u11r * s);
    double abs_tr = hypot(tr_r, tr_i);
    if (abs_tr < 1e-15) return 2.0;
    double cp = tr_r / abs_tr, sp = tr_i / abs_tr;
    double p00r = cp * u00r - sp * u00i, p00i = cp * u00i + sp * u00r;
    double p11r = cp * u11r - sp * u11i, p11i = cp * u11i + sp * u11r;
    double d00r = p00r - c, d00i = p00i + s;
    double d11r = p11r - c, d11i = p11i - s;
    double fsq = d00r * d00r + d00i * d00i + u01r * u01r + u01i * u01i
               + u10r * u10r + u10i * u10i + d11r * d11r + d11i * d11i;
    return sqrt(fsq);
}

int ir_gridsynth_rz_impl(double theta, double eps,
                         moonlab_ir_circuit_t* append_to,
                         size_t target_qubit,
                         moonlab_rz_synth_result_t* out_res) {
    if (!isfinite(theta) || !isfinite(eps) || eps <= 0.0 || !out_res) return -1;
    if (append_to && target_qubit >= append_to->num_qubits) return -1;
    double a = ir_wrap_angle(theta);

    /* Exact Clifford+T multiples of pi/4 */
    double q = a / (M_PI / 4.0);
    double rq = round(q);
    double rem_angle = a - rq * (M_PI / 4.0);
    if (fabs(rem_angle) <= eps * 0.5) {
        int m = ((int)llround(rq)) % 8;
        if (m < 0) m += 8;
        gs_gate_list_t gl;
        gl.len = 0u;
        gs_push_zpow(&gl, m);
        size_t tc = 0u, hc = 0u;
        double err = verify_synth_error(&gl, a, &tc, &hc);
        if (append_to) {
            for (size_t i = 0; i < gl.len; ++i) {
                moonlab_ir_op_t op = {.kind = gl.ops[i], .qubits = {target_qubit, 0, 0},
                                      .num_qubits = 1u, .cond_cbit = -1};
                moonlab_ir_append(append_to, &op);
            }
        }
        out_res->t_count = tc;
        out_res->h_count = hc;
        out_res->synthesis_error = err;
        return 0;
    }

    /* Reduce angle modulo pi/4 into [-pi/8, pi/8] and track trailing Clifford+T rotation */
    int trail_m = ((int)llround(rq)) % 8;
    if (trail_m < 0) trail_m += 8;
    double theta_red = rem_angle;

    /* Use exact Frobenius crescent eps_eff = 0.99 * eps: Re(u * e^{i*theta/2}) >= 1 - eps^2/4 */
    double eps_eff = eps * 0.99;
    if (eps_eff < 1e-11) eps_eff = 1e-11;

    /* Minimum exponent k where 2^{2k} * eps^3 >= 1 -> k_start ~ 1.5 * log2(1 / eps_eff) */
    int k_start = (int)floor(1.5 * log2(1.0 / eps_eff)) - 1;
    if (k_start < 2) k_start = 2;
    int k_max = k_start + 22;
    if (k_max > 60) k_max = 60;

    dd_t dc, ds;
    dd_sincos_small(0.5 * theta_red, &dc, &ds);
    dd_t invs2 = dd_inv_sqrt2();

    const dd_t rx[4] = {dd_from_d(1.0), invs2, dd_from_d(0.0), dd_make(-invs2.hi, -invs2.lo)};
    const dd_t ry[4] = {dd_from_d(0.0), invs2, dd_from_d(1.0), invs2};
    const dd_t gx[4] = {dd_from_d(1.0), dd_make(-invs2.hi, -invs2.lo), dd_from_d(0.0), invs2};
    const dd_t gy[4] = {dd_from_d(0.0), dd_make(-invs2.hi, -invs2.lo), dd_from_d(1.0), dd_make(-invs2.hi, -invs2.lo)};

    gs_gate_list_t best_gl;
    best_gl.len = 0u;
    bool synthesized = false;

    for (int k = k_start; k <= k_max && !synthesized; ++k) {
        dd_t dR = (k & 1) ? dd_mul(dd_from_d(ldexp(1.0, k / 2)), dd_sqrt2())
                          : dd_from_d(ldexp(1.0, k / 2));
        dd_t de = dd_from_d(eps_eff);
        dd_t de2 = dd_mul(de, de);
        /* Half-widths of the 4D target box around crescent center R*(1 - eps^2/8) */
        dd_t h0 = dd_mul(dd_mul(dR, de2), dd_from_d(0.125));
        dd_t h1 = dd_mul(dR, dd_mul(de, dd_from_d(0.75)));
        dd_t h2 = dR;
        dd_t h3 = dR;

        gs_lll_ctx_t L;
        memset(&L, 0, sizeof(L));
        dd_t B_orig[4][4];
        for (int col = 0; col < 4; ++col) {
            dd_t par = dd_sub(dd_mul(rx[col], dc), dd_mul(ry[col], ds));
            dd_t prp = dd_add(dd_mul(rx[col], ds), dd_mul(ry[col], dc));
            B_orig[col][0] = dd_div(par, h0);
            B_orig[col][1] = dd_div(prp, h1);
            B_orig[col][2] = dd_div(gx[col], h2);
            B_orig[col][3] = dd_div(gy[col], h3);
            for (int r = 0; r < 4; ++r) L.B[col][r] = B_orig[col][r];
            L.U[col][col] = i128_from_i64(1);
        }

        gs_lll_reduce(&L);

        /* Shift origin to nearby integer lattice point u0 = (round(R*cos_h), 0, round(-R*sin_h), 0)
         * to keep target_gs coefficients well within bounded dynamic range even at eps = 1e-10! */
        gs_i128_t u0[4] = {
            dd_round_to_i128(dd_mul(dR, dc)),
            i128_from_i64(0),
            dd_round_to_i128(dd_mul(dR, dd_make(-ds.hi, -ds.lo))),
            i128_from_i64(0)
        };

        dd_t tvec[4];
        tvec[0] = dd_div(dd_mul(dR, dd_sub(dd_from_d(1.0), dd_mul(de2, dd_from_d(0.125)))), h0);
        tvec[1] = dd_from_d(0.0);
        tvec[2] = dd_from_d(0.0);
        tvec[3] = dd_from_d(0.0);
        for (int col = 0; col < 4; ++col) {
            dd_t uc = dd_from_i128(u0[col]);
            for (int r = 0; r < 4; ++r) {
                tvec[r] = dd_sub(tvec[r], dd_mul(B_orig[col][r], uc));
            }
        }

        gs_search_state_t S;
        memset(&S, 0, sizeof(S));
        S.L = &L;
        for (int i = 0; i < 4; ++i) {
            S.target_gs[i] = dd_div(dd_dot4(tvec, L.Bstar[i]), L.Bnorm2[i]);
            S.u0[i] = u0[i];
        }
        S.radius2 = 4.5;
        S.k_exp = k;
        S.dR = dR;
        S.dc = dc;
        S.ds = ds;
        S.eps = eps;
        S.max_candidates = 1600u;

        gs_enum_rec(&S, 3, 0.0);
        if (S.found) {
            gs_gate_list_t gl;
            if (exact_decompose_zw(S.found_u, S.found_t, k, &gl)) {
                /* Append trailing exact pi/4 Clifford+T rotation */
                gs_push_zpow(&gl, trail_m);
                size_t tc = 0u, hc = 0u;
                double err = verify_synth_error(&gl, a, &tc, &hc);
                if (err <= eps) {
                    best_gl = gl;
                    out_res->t_count = tc;
                    out_res->h_count = hc;
                    out_res->synthesis_error = err;
                    synthesized = true;
                }
            }
        }
    }

    if (!synthesized) return -1;

    if (append_to) {
        for (size_t i = 0; i < best_gl.len; ++i) {
            moonlab_ir_op_t op = {.kind = best_gl.ops[i], .qubits = {target_qubit, 0, 0},
                                  .num_qubits = 1u, .cond_cbit = -1};
            moonlab_ir_append(append_to, &op);
        }
    }
    return 0;
}
