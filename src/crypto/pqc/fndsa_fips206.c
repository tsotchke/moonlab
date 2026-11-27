/**
 * @file fndsa_fips206.c
 * @brief NIST FIPS 206 FN-DSA (Falcon-512 / Falcon-1024) Compact NTRU Lattice Signatures.
 *
 * Implements:
 *   - Exact parameters: q = 12289, N in {512, 1024}, Z_q[X]/(X^N + 1),
 *     floor(beta^2) = 34034726 (N=512) and 70265242 (N=1024)
 *   - O(N log N) negacyclic NTT / INTT over Z_12289 (Cooley-Tukey / Gentleman-Sande)
 *   - Split-complex FFT representation + ffLDL Falcon tree decomposition
 *   - Fast Fourier Discrete Gaussian Sampling (ffSampling + SamplerZ + BaseSampler
 *     + BerExp) seeded by SHAKE256
 *   - Gram-Schmidt orthogonalized norm check (<= 1.17 * sqrt(q))
 *   - HashToPoint (SHAKE256 rejection sampling < 61445 mod 12289)
 *   - Canonical Golomb-Rice signature compression (comp_encode / comp_decode)
 *
 * The exact tower-of-fields NTRU equation solver lives in fndsa_ntru.c.
 */

#include "pqc_internal.h"

#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define FN_Q          12289
#define FN_MAX_N      1024u
#define FN_SIGMA_MAX  1.8205
#define FN_LN2        0.693147180559945309417232121458176568
#define FN_INV_2SMAX2 (0.5 / (FN_SIGMA_MAX * FN_SIGMA_MAX))

/* =========================================================================
 * Precomputed Tables: Z_12289 NTT Roots & Complex FFT Roots (One-Time Init)
 * ========================================================================= */

static int32_t g_fn_gm512[512],  g_fn_igm512[512];
static int32_t g_fn_gm1024[1024], g_fn_igm1024[1024];
static double  g_fft_re[1024], g_fft_im[1024];
static double  g_base_rcdt[19];
static atomic_int g_fn_tables_ready = 0;

static inline int32_t fn_modq(int32_t a) {
    int32_t r = a % FN_Q;
    uint32_t neg = ((uint32_t)r) >> 31;
    return r + (int32_t)((0u - neg) & (uint32_t)FN_Q);
}

static inline int16_t fn_center(int32_t a) {
    int32_t r = fn_modq(a);
    uint32_t gt = pqc_ct_lt_u32((uint32_t)(FN_Q / 2), (uint32_t)r);
    return (int16_t)(r - (int32_t)(pqc_ct_mask_u32(gt) & (uint32_t)FN_Q));
}

static int32_t fn_pow_mod(int32_t base, uint32_t exp) {
    int64_t res = 1;
    int64_t b = fn_modq(base);
    while (exp > 0u) {
        if (exp & 1u) res = (res * b) % FN_Q;
        b = (b * b) % FN_Q;
        exp >>= 1;
    }
    return (int32_t)res;
}

static uint32_t fn_bitrev(uint32_t x, unsigned bits) {
    uint32_t r = 0u;
    for (unsigned i = 0u; i < bits; ++i) r = (r << 1) | ((x >> i) & 1u);
    return r;
}

static void fn_ensure_tables(void) {
    if (atomic_load_explicit(&g_fn_tables_ready, memory_order_acquire) == 2) return;
    int expected = 0;
    if (atomic_compare_exchange_strong(&g_fn_tables_ready, &expected, 1)) {
        int32_t psi512  = fn_pow_mod(11, 12u);
        int32_t psi1024 = fn_pow_mod(11, 6u);
        for (uint32_t k = 0u; k < 512u; ++k) {
            int32_t z = fn_pow_mod(psi512, fn_bitrev(k, 9u));
            g_fn_gm512[k]  = z;
            g_fn_igm512[k] = fn_pow_mod(z, (uint32_t)(FN_Q - 2));
        }
        for (uint32_t k = 0u; k < 1024u; ++k) {
            int32_t z = fn_pow_mod(psi1024, fn_bitrev(k, 10u));
            g_fn_gm1024[k]  = z;
            g_fn_igm1024[k] = fn_pow_mod(z, (uint32_t)(FN_Q - 2));
        }
        /* Falcon split-complex FFT root table: the implicit first split (X^{n/2} = +i)
         * places real/imag parts in [0..hn-1] and [hn..n-1]. Stage k (m = 2^k, k = 1..9)
         * then splits X^2 = exp(i*theta) recursively, giving exact roots
         * g_fft[m + i] = exp(i * pi * (4*bitrev(i, k-1) + 1) / (2*m)):
         *   m=2: exp(i*pi/4); m=4: exp(i*pi/8), exp(i*5*pi/8); ... */
        g_fft_re[0] = 1.0; g_fft_im[0] = 0.0;
        g_fft_re[1] = 1.0; g_fft_im[1] = 0.0;
        for (unsigned k = 1u; k <= 9u; ++k) {
            uint32_t m = 1u << k;
            uint32_t hm = m >> 1;
            for (uint32_t i = 0u; i < hm; ++i) {
                uint32_t br = (k > 1u) ? fn_bitrev(i, k - 1u) : 0u;
                double ang = M_PI * (double)(4u * br + 1u) / (double)(2u * m);
                g_fft_re[m + i] = cos(ang);
                g_fft_im[m + i] = sin(ang);
            }
        }
        double w[19], total = 0.0;
        for (int k = 0; k < 19; ++k) {
            double wk = exp(-(double)(k * k) * FN_INV_2SMAX2);
            if (k == 0) wk *= 0.5;
            w[k] = wk;
            total += wk;
        }
        double rem = total;
        for (int k = 0; k < 19; ++k) {
            rem -= w[k];
            g_base_rcdt[k] = (rem > 0.0) ? (rem / total) : 0.0;
        }
        atomic_store_explicit(&g_fn_tables_ready, 2, memory_order_release);
    } else {
        while (atomic_load_explicit(&g_fn_tables_ready, memory_order_acquire) != 2) {
        }
    }
}

/* =========================================================================
 * O(N log N) Negacyclic NTT / INTT over Z_12289
 * ========================================================================= */

static void fn_ntt_forward(size_t N, int32_t *a) {
    fn_ensure_tables();
    const int32_t *gm = (N == 1024u) ? g_fn_gm1024 : g_fn_gm512;
    size_t t = N;
    for (size_t m = 1u; m < N; m <<= 1) {
        size_t ht = t >> 1;
        for (size_t i = 0u, j1 = 0u; i < m; ++i, j1 += t) {
            int32_t s = gm[m + i];
            for (size_t j = j1; j < j1 + ht; ++j) {
                int32_t u = a[j];
                int32_t v = (int32_t)(((int64_t)a[j + ht] * s) % FN_Q);
                a[j]      = fn_modq(u + v);
                a[j + ht] = fn_modq(u - v);
            }
        }
        t = ht;
    }
}

static void fn_ntt_inverse(size_t N, int32_t *a) {
    fn_ensure_tables();
    const int32_t *igm = (N == 1024u) ? g_fn_igm1024 : g_fn_igm512;
    size_t t = 1u;
    for (size_t m = N; m > 1u; m >>= 1) {
        size_t hm = m >> 1;
        size_t dt = t << 1;
        for (size_t i = 0u, j1 = 0u; i < hm; ++i, j1 += dt) {
            int32_t s = igm[hm + i];
            for (size_t j = j1; j < j1 + t; ++j) {
                int32_t u = a[j];
                int32_t v = a[j + t];
                a[j]     = fn_modq(u + v);
                a[j + t] = (int32_t)(((int64_t)fn_modq(u - v) * s) % FN_Q);
            }
        }
        t = dt;
    }
    int32_t inv_n = fn_pow_mod((int32_t)N, (uint32_t)(FN_Q - 2));
    for (size_t i = 0u; i < N; ++i) {
        a[i] = (int32_t)(((int64_t)a[i] * inv_n) % FN_Q);
    }
}

/* =========================================================================
 * Split-Complex FFT / IFFT / Split / Merge over R[X]/(X^n + 1)
 * ========================================================================= */

void pqc_fndsa_fft(double *f, unsigned logn) {
    if (logn <= 1u) return;
    fn_ensure_tables();
    size_t n = (size_t)1u << logn;
    size_t hn = n >> 1;
    size_t t = hn;
    for (unsigned u = 1u; u < logn; ++u) {
        size_t ht = t >> 1;
        size_t hm = (size_t)1u << (u - 1u);
        size_t m  = hm << 1;
        for (size_t i = 0u, j1 = 0u; i < hm; ++i, j1 += t) {
            double s_re = g_fft_re[m + i];
            double s_im = g_fft_im[m + i];
            for (size_t j = j1; j < j1 + ht; ++j) {
                double x_re = f[j],      x_im = f[j + hn];
                double y_re = f[j + ht], y_im = f[j + ht + hn];
                double sy_re = y_re * s_re - y_im * s_im;
                double sy_im = y_re * s_im + y_im * s_re;
                f[j]           = x_re + sy_re;
                f[j + hn]      = x_im + sy_im;
                f[j + ht]      = x_re - sy_re;
                f[j + ht + hn] = x_im - sy_im;
            }
        }
        t = ht;
    }
}

void pqc_fndsa_ifft(double *f, unsigned logn) {
    if (logn <= 1u) return;
    fn_ensure_tables();
    size_t n = (size_t)1u << logn;
    size_t hn = n >> 1;
    size_t t = 1u;
    for (unsigned u = logn; u > 1u; --u) {
        size_t hm = (size_t)1u << (u - 2u);
        size_t m  = hm << 1;
        size_t dt = t << 1;
        for (size_t i = 0u, j1 = 0u; i < hm; ++i, j1 += dt) {
            double s_re =  g_fft_re[m + i];
            double s_im = -g_fft_im[m + i];
            for (size_t j = j1; j < j1 + t; ++j) {
                double x_re = f[j],     x_im = f[j + hn];
                double y_re = f[j + t], y_im = f[j + t + hn];
                double d_re = x_re - y_re, d_im = x_im - y_im;
                f[j]          = x_re + y_re;
                f[j + hn]     = x_im + y_im;
                f[j + t]      = d_re * s_re - d_im * s_im;
                f[j + t + hn] = d_re * s_im + d_im * s_re;
            }
        }
        t = dt;
    }
    double scale = 1.0 / (double)hn;
    for (size_t i = 0u; i < n; ++i) f[i] *= scale;
}

static void fn_poly_split_fft(double *f0, double *f1, const double *f, unsigned logn) {
    if (logn == 1u) { f0[0] = f[0]; f1[0] = f[1]; return; }
    fn_ensure_tables();
    size_t n = (size_t)1u << logn, hn = n >> 1, qn = hn >> 1;
    for (size_t u = 0u; u < qn; ++u) {
        double a_re = f[2u * u],      a_im = f[2u * u + hn];
        double b_re = f[2u * u + 1u], b_im = f[2u * u + 1u + hn];
        double s_re = g_fft_re[hn + u], s_im = -g_fft_im[hn + u];
        f0[u]      = 0.5 * (a_re + b_re);
        f0[u + qn] = 0.5 * (a_im + b_im);
        double d_re = 0.5 * (a_re - b_re), d_im = 0.5 * (a_im - b_im);
        f1[u]      = d_re * s_re - d_im * s_im;
        f1[u + qn] = d_re * s_im + d_im * s_re;
    }
}

static void fn_poly_merge_fft(double *f, const double *f0, const double *f1, unsigned logn) {
    if (logn == 1u) { f[0] = f0[0]; f[1] = f1[0]; return; }
    fn_ensure_tables();
    size_t n = (size_t)1u << logn, hn = n >> 1, qn = hn >> 1;
    for (size_t u = 0u; u < qn; ++u) {
        double a_re = f0[u], a_im = f0[u + qn];
        double b_re = f1[u], b_im = f1[u + qn];
        double s_re = g_fft_re[hn + u], s_im = g_fft_im[hn + u];
        double sb_re = b_re * s_re - b_im * s_im;
        double sb_im = b_re * s_im + b_im * s_re;
        f[2u * u]           = a_re + sb_re;
        f[2u * u + hn]      = a_im + sb_im;
        f[2u * u + 1u]      = a_re - sb_re;
        f[2u * u + 1u + hn] = a_im - sb_im;
    }
}

static void fn_poly_mul_fft(double *a, const double *b, unsigned logn) {
    if (logn == 0u) { a[0] *= b[0]; return; }
    size_t hn = (size_t)1u << (logn - 1u);
    for (size_t u = 0u; u < hn; ++u) {
        double ar = a[u], ai = a[u + hn], br = b[u], bi = b[u + hn];
        a[u]      = ar * br - ai * bi;
        a[u + hn] = ar * bi + ai * br;
    }
}

/* =========================================================================
 * Falcon ffLDL Tree & Fast Fourier Discrete Gaussian Sampling (ffSampling)
 * ========================================================================= */

typedef struct fn_prng {
    sha3_ctx_t shake;
    uint8_t buf[136];
    size_t ptr;
} fn_prng_t;

static void fn_prng_init(fn_prng_t *rng, const uint8_t *seed, size_t seed_len) {
    shake256_init(&rng->shake);
    sha3_update(&rng->shake, seed, seed_len);
    rng->ptr = sizeof(rng->buf);
}

static uint64_t fn_prng_u64(fn_prng_t *rng) {
    if (rng->ptr + 8u > sizeof(rng->buf)) {
        shake_squeeze(&rng->shake, rng->buf, sizeof(rng->buf));
        rng->ptr = 0u;
    }
    uint64_t v = pqc_load64_le(rng->buf + rng->ptr);
    rng->ptr += 8u;
    return v;
}

static double fn_exp_neg_unit(double r) {
    static const double INV_FACT[14] = {
        1.0, 1.0, 0.5, 0.16666666666666666667, 0.04166666666666666667,
        0.00833333333333333333, 0.00138888888888888889, 0.00019841269841269841,
        0.00002480158730158730, 0.00000275573192239859, 0.00000027557319223986,
        0.00000002505210838544, 0.00000000208767569879, 0.00000000016059043837
    };
    double acc = INV_FACT[13];
    for (int k = 12; k >= 0; --k) acc = INV_FACT[k] - r * acc;
    return acc;
}

static int fn_ber_exp(fn_prng_t *rng, double x, double ccs) {
    if (x < 0.0) x = 0.0;
    int s = (int)floor(x / FN_LN2);
    if (s > 63) return 0;
    double r = x - (double)s * FN_LN2;
    double p = ldexp(ccs * fn_exp_neg_unit(r), -s);
    double u = (double)(fn_prng_u64(rng) >> 11) * (1.0 / 9007199254740992.0);
    return (u < p) ? 1 : 0;
}

static int fn_base_sampler(fn_prng_t *rng) {
    fn_ensure_tables();
    double u = (double)(fn_prng_u64(rng) >> 11) * (1.0 / 9007199254740992.0);
    uint32_t z0 = 0u;
    for (int k = 0; k < 18; ++k) z0 += (u < g_base_rcdt[k]) ? 1u : 0u;
    return (int)z0;
}

static int64_t fn_sampler_z(fn_prng_t *rng, double mu, double sigma, double sigma_min) {
    double fmu = floor(mu), r = mu - fmu;
    double ccs = sigma_min / sigma;
    if (ccs > 1.0) ccs = 1.0;
    double inv_2s2 = 0.5 / (sigma * sigma);

    for (unsigned guard = 0u; guard < 10000u; ++guard) {
        int z0 = fn_base_sampler(rng);
        int b  = (int)(fn_prng_u64(rng) & 1ULL);
        int z  = b + (2 * b - 1) * z0;
        double d = (double)z - r;
        double x = d * d * inv_2s2 - (double)(z0 * z0) * FN_INV_2SMAX2;
        if (fn_ber_exp(rng, x, ccs)) return (int64_t)fmu + (int64_t)z;
    }
    return (int64_t)llround(mu);
}

static size_t fn_ffldl_tree_size(unsigned logn) {
    return ((size_t)1u << logn) * (size_t)(logn + 1u);
}

static void fn_ffldl_build(double *tree, const double *g00, const double *g01,
                           const double *g11, unsigned logn, double sigma, double *tmp) {
    size_t n = (size_t)1u << logn;
    if (logn == 0u) { tree[0] = sigma / sqrt(g00[0]); return; }
    size_t hn = n >> 1;
    double *l10 = tree, *d11 = tmp, *sub_tmp = tmp + n;

    for (size_t u = 0u; u < hn; ++u) {
        double a = g00[u], br = g01[u], bi = g01[u + hn];
        double lr = br / a, li = -bi / a;
        l10[u] = lr; l10[u + hn] = li;
        d11[u] = g11[u] - (lr * lr + li * li) * a;
        d11[u + hn] = 0.0;
    }

    double *d00_0 = sub_tmp, *d00_1 = d00_0 + hn;
    double *d11_0 = d00_1 + hn, *d11_1 = d11_0 + hn, *next_tmp = d11_1 + hn;
    fn_poly_split_fft(d00_0, d00_1, g00, logn);
    fn_poly_split_fft(d11_0, d11_1, d11, logn);

    size_t child_sz = fn_ffldl_tree_size(logn - 1u);
    fn_ffldl_build(tree + n, d00_0, d00_1, d00_0, logn - 1u, sigma, next_tmp);
    fn_ffldl_build(tree + n + child_sz, d11_0, d11_1, d11_0, logn - 1u, sigma, next_tmp);
}

static void fn_ffsampling(double *z0, double *z1, const double *tree,
                          const double *t0, const double *t1,
                          unsigned logn, double sigma_min,
                          fn_prng_t *rng, double *tmp) {
    if (logn == 0u) {
        double leaf_sigma = tree[0];
        z0[0] = (double)fn_sampler_z(rng, t0[0], leaf_sigma, sigma_min);
        z1[0] = (double)fn_sampler_z(rng, t1[0], leaf_sigma, sigma_min);
        return;
    }
    size_t n = (size_t)1u << logn, hn = n >> 1;
    size_t child_sz = fn_ffldl_tree_size(logn - 1u);
    const double *l10 = tree, *left = tree + n, *right = left + child_sz;

    double *a0 = tmp, *a1 = a0 + hn, *b0 = a1 + hn, *b1 = b0 + hn;
    double *tb = b1 + hn, *next_tmp = tb + n;

    fn_poly_split_fft(a0, a1, t1, logn);
    fn_ffsampling(b0, b1, right, a0, a1, logn - 1u, sigma_min, rng, next_tmp);
    fn_poly_merge_fft(z1, b0, b1, logn);

    for (size_t i = 0u; i < n; ++i) tb[i] = t1[i] - z1[i];
    fn_poly_mul_fft(tb, l10, logn);
    for (size_t i = 0u; i < n; ++i) tb[i] += t0[i];

    fn_poly_split_fft(a0, a1, tb, logn);
    fn_ffsampling(b0, b1, left, a0, a1, logn - 1u, sigma_min, rng, next_tmp);
    fn_poly_merge_fft(z0, b0, b1, logn);
}

/* =========================================================================
 * HashToPoint & Canonical Golomb-Rice Signature Compression (FIPS 206)
 * ========================================================================= */

static void fn_hash_to_point(size_t N, const uint8_t salt[40],
                             const uint8_t *msg, size_t msg_len, int32_t *c) {
    sha3_ctx_t ctx;
    shake256_init(&ctx);
    sha3_update(&ctx, salt, 40u);
    if (msg_len > 0u) sha3_update(&ctx, msg, msg_len);
    uint8_t b[2];
    size_t i = 0u;
    while (i < N) {
        shake_squeeze(&ctx, b, 2u);
        uint32_t t = ((uint32_t)b[0] << 8) | (uint32_t)b[1];
        if (t < 61445u) c[i++] = (int32_t)(t % FN_Q);
    }
    pqc_sha3_wipe(&ctx);
}

size_t pqc_fndsa_comp_encode(uint8_t *out, size_t max_out_len,
                             const int16_t *x, size_t N) {
    if (!out || !x || (N != 512u && N != 1024u)) return 0u;
    for (size_t i = 0u; i < N; ++i) {
        if (x[i] < -2047 || x[i] > 2047) return 0u;
    }
    uint32_t acc = 0u;
    unsigned acc_len = 0u;
    size_t v = 0u;

    for (size_t i = 0u; i < N; ++i) {
        acc <<= 1;
        int32_t t = x[i];
        if (t < 0) { t = -t; acc |= 1u; }
        uint32_t w = (uint32_t)t;
        acc = (acc << 7) | (w & 0x7Fu);
        acc_len += 8u;
        w >>= 7;
        while (acc_len >= 8u) {
            acc_len -= 8u;
            if (v >= max_out_len) return 0u;
            out[v++] = (uint8_t)(acc >> acc_len);
        }
        for (uint32_t q = 0u; q < w; ++q) {
            acc <<= 1; acc_len++;
            if (acc_len == 8u) {
                acc_len = 0u;
                if (v >= max_out_len) return 0u;
                out[v++] = (uint8_t)acc;
            }
        }
        acc = (acc << 1) | 1u; acc_len++;
        if (acc_len == 8u) {
            acc_len = 0u;
            if (v >= max_out_len) return 0u;
            out[v++] = (uint8_t)acc;
        }
    }
    if (acc_len > 0u) {
        if (v >= max_out_len) return 0u;
        out[v++] = (uint8_t)(acc << (8u - acc_len));
    }
    return v;
}

bool pqc_fndsa_comp_decode(int16_t *x, size_t N,
                           const uint8_t *in, size_t in_len) {
    if (!x || !in || (N != 512u && N != 1024u)) return false;
    uint32_t acc = 0u;
    unsigned acc_len = 0u;
    size_t v = 0u;

    for (size_t i = 0u; i < N; ++i) {
        if (v >= in_len) return false;
        acc = (acc << 8) | (uint32_t)in[v++];
        uint32_t b = acc >> acc_len;
        uint32_t s = (b >> 7) & 1u, m = b & 0x7Fu;
        for (;;) {
            if (acc_len == 0u) {
                if (v >= in_len) return false;
                acc = (acc << 8) | (uint32_t)in[v++];
                acc_len = 8u;
            }
            acc_len--;
            if (((acc >> acc_len) & 1u) != 0u) break;
            m += 128u;
            if (m > 2047u) return false;
        }
        if (s && m == 0u) return false;
        x[i] = s ? (int16_t)(-(int32_t)m) : (int16_t)m;
    }
    if (acc_len > 0u && (acc & ((1u << acc_len) - 1u)) != 0u) return false;
    while (v < in_len) { if (in[v++] != 0u) return false; }
    return true;
}

/* =========================================================================
 * Public Struct API Implementation (FIPS 206 Falcon-512 / Falcon-1024)
 * ========================================================================= */

static atomic_uint_fast64_t g_fndsa_sign_counter = 0;

static void fn_sample_fg_poly(fn_prng_t *rng, size_t N, double sigma_fg, int16_t *poly) {
    double inv_2s2 = 0.5 / (sigma_fg * sigma_fg);
    int bound = (int)ceil(6.0 * sigma_fg);
    int span = 2 * bound + 1;
    for (size_t i = 0u; i < N; ++i) {
        for (;;) {
            int cand = (int)(fn_prng_u64(rng) % (uint64_t)span) - bound;
            double p = exp(-(double)(cand * cand) * inv_2s2);
            double u = (double)(fn_prng_u64(rng) >> 11) * (1.0 / 9007199254740992.0);
            if (u < p) { poly[i] = (int16_t)cand; break; }
        }
    }
}

static bool fn_check_gs_norm(size_t N, unsigned logn, const int16_t *f, const int16_t *g) {
    const double bnorm_max = 1.17 * 1.17 * (double)FN_Q;
    double n1 = 0.0, fd[FN_MAX_N], gd[FN_MAX_N];
    for (size_t i = 0u; i < N; ++i) {
        fd[i] = (double)f[i]; gd[i] = (double)g[i];
        n1 += fd[i] * fd[i] + gd[i] * gd[i];
    }
    if (n1 > bnorm_max) return false;
    pqc_fndsa_fft(fd, logn);
    pqc_fndsa_fft(gd, logn);
    size_t hn = N >> 1;
    double n2 = 0.0;
    for (size_t u = 0u; u < hn; ++u) {
        double mag2 = fd[u] * fd[u] + fd[u + hn] * fd[u + hn] +
                      gd[u] * gd[u] + gd[u + hn] * gd[u + hn];
        if (mag2 < 1e-9) return false;
        n2 += ((double)FN_Q * (double)FN_Q) / mag2;
    }
    return (2.0 * n2) / (double)N <= bnorm_max;
}

int pqc_fndsa_struct_keygen(moonlab_fndsa_level_t level, const uint8_t seed[32],
                            moonlab_fndsa_pk_t *pk, moonlab_fndsa_sk_t *sk) {
    if (!seed || !pk || !sk) return -1;
    if (level != MOONLAB_FNDSA_512 && level != MOONLAB_FNDSA_1024) return -1;
    size_t N = (level == MOONLAB_FNDSA_1024) ? 1024u : 512u;
    unsigned logn = (N == 1024u) ? 10u : 9u;
    double sigma_fg = 1.17 * sqrt((double)FN_Q / (2.0 * (double)N));

    memset(pk, 0, sizeof(*pk));
    memset(sk, 0, sizeof(*sk));
    pk->level = sk->level = level;
    memcpy(sk->seed, seed, 32u);

    fn_prng_t rng;
    uint8_t kg_seed[36];
    memcpy(kg_seed, seed, 32u);
    kg_seed[32] = (uint8_t)(N & 0xFFu); kg_seed[33] = (uint8_t)(N >> 8);
    kg_seed[34] = 0x46u;                kg_seed[35] = 0x4Eu;
    fn_prng_init(&rng, kg_seed, sizeof(kg_seed));

    int16_t f[FN_MAX_N], g[FN_MAX_N], F[FN_MAX_N], G[FN_MAX_N];
    int32_t f_ntt[FN_MAX_N], g_ntt[FN_MAX_N], h_ntt[FN_MAX_N];
    int status = -1;

    for (unsigned attempt = 0u; attempt < 256u; ++attempt) {
        fn_sample_fg_poly(&rng, N, sigma_fg, f);
        fn_sample_fg_poly(&rng, N, sigma_fg, g);

        int32_t f_sum = 0, g_sum = 0;
        for (size_t i = 0u; i < N; ++i) { f_sum += f[i]; g_sum += g[i]; }
        if (((f_sum | g_sum) & 1) == 0) continue;
        if (!fn_check_gs_norm(N, logn, f, g)) continue;

        for (size_t i = 0u; i < N; ++i) { f_ntt[i] = fn_modq(f[i]); g_ntt[i] = fn_modq(g[i]); }
        fn_ntt_forward(N, f_ntt);
        bool inv_ok = true;
        for (size_t i = 0u; i < N; ++i) { if (f_ntt[i] == 0) { inv_ok = false; break; } }
        if (!inv_ok) continue;

        if (pqc_fndsa_ntru_solve(N, f, g, F, G) != 0) continue;

        fn_ntt_forward(N, g_ntt);
        for (size_t i = 0u; i < N; ++i) {
            int32_t fi = fn_pow_mod(f_ntt[i], (uint32_t)(FN_Q - 2));
            h_ntt[i] = (int32_t)(((int64_t)g_ntt[i] * fi) % FN_Q);
        }
        fn_ntt_inverse(N, h_ntt);

        for (size_t i = 0u; i < N; ++i) {
            sk->f[i] = f[i]; sk->g[i] = g[i];
            pk->h[i] = sk->h[i] = (int16_t)h_ntt[i];
        }
        status = 0;
        break;
    }

    secure_memzero(kg_seed, sizeof(kg_seed)); secure_memzero(&rng, sizeof(rng));
    secure_memzero(f, sizeof(f)); secure_memzero(g, sizeof(g));
    secure_memzero(F, sizeof(F)); secure_memzero(G, sizeof(G));
    secure_memzero(f_ntt, sizeof(f_ntt)); secure_memzero(g_ntt, sizeof(g_ntt));
    return status;
}

int pqc_fndsa_struct_sign(const moonlab_fndsa_sk_t *sk,
                          const uint8_t *msg, size_t msg_len,
                          moonlab_fndsa_sig_t *sig) {
    if (!sk || (!msg && msg_len > 0u) || !sig) return -1;
    if (sk->level != MOONLAB_FNDSA_512 && sk->level != MOONLAB_FNDSA_1024) return -1;

    size_t N = (sk->level == MOONLAB_FNDSA_1024) ? 1024u : 512u;
    unsigned logn = (N == 1024u) ? 10u : 9u;
    double sigma     = (N == 1024u) ? 168.38857144654395 : 165.7366171829776;
    double sigma_min = (N == 1024u) ? 1.298280334344292  : 1.2778336969128337;
    uint64_t beta2   = (N == 1024u) ? PQC_FNDSA1024_BETA2 : PQC_FNDSA512_BETA2;

    memset(sig, 0, sizeof(*sig));
    sig->level = sk->level;

    int16_t F[FN_MAX_N], G[FN_MAX_N];
    if (pqc_fndsa_ntru_solve(N, sk->f, sk->g, F, G) != 0) {
        secure_memzero(F, sizeof(F)); secure_memzero(G, sizeof(G));
        return -1;
    }

    uint8_t os_ent[40];
    if (moonlab_qrng_probe_os_entropy(os_ent, sizeof(os_ent), NULL) != 0) {
        memset(os_ent, 0x5Au, sizeof(os_ent));
    }
    uint64_t ctr = atomic_fetch_add(&g_fndsa_sign_counter, 1u);
    uint8_t ctr_bytes[8], salt_and_seed[88];
    pqc_store64_le(ctr_bytes, ctr);

    sha3_ctx_t sh;
    shake256_init(&sh);
    sha3_update(&sh, os_ent, sizeof(os_ent));
    sha3_update(&sh, sk->seed, 32u);
    sha3_update(&sh, ctr_bytes, sizeof(ctr_bytes));
    if (msg_len > 0u) sha3_update(&sh, msg, msg_len);
    shake_squeeze(&sh, salt_and_seed, sizeof(salt_and_seed));
    pqc_sha3_wipe(&sh);

    memcpy(sig->salt, salt_and_seed, 40u);
    fn_prng_t rng;
    fn_prng_init(&rng, salt_and_seed + 40u, 48u);

    int32_t c_modq[FN_MAX_N];
    fn_hash_to_point(N, sig->salt, msg, msg_len, c_modq);

    double b00[FN_MAX_N], b01[FN_MAX_N], b10[FN_MAX_N], b11[FN_MAX_N];
    double g00[FN_MAX_N], g01[FN_MAX_N], g11[FN_MAX_N];
    for (size_t i = 0u; i < N; ++i) {
        b00[i] =  (double)sk->g[i]; b01[i] = -(double)sk->f[i];
        b10[i] =  (double)G[i];     b11[i] = -(double)F[i];
    }
    pqc_fndsa_fft(b00, logn); pqc_fndsa_fft(b01, logn);
    pqc_fndsa_fft(b10, logn); pqc_fndsa_fft(b11, logn);

    size_t hn = N >> 1;
    for (size_t u = 0u; u < hn; ++u) {
        double a0r = b00[u], a0i = b00[u + hn], a1r = b01[u], a1i = b01[u + hn];
        double c0r = b10[u], c0i = b10[u + hn], c1r = b11[u], c1i = b11[u + hn];
        g00[u] = (a0r * a0r + a0i * a0i) + (a1r * a1r + a1i * a1i); g00[u + hn] = 0.0;
        g11[u] = (c0r * c0r + c0i * c0i) + (c1r * c1r + c1i * c1i); g11[u + hn] = 0.0;
        g01[u]      = (a0r * c0r + a0i * c0i) + (a1r * c1r + a1i * c1i);
        g01[u + hn] = (a0i * c0r - a0r * c0i) + (a1i * c1r - a1r * c1i);
    }

    size_t tree_sz = fn_ffldl_tree_size(logn);
    double *tree = (double *)malloc(tree_sz * sizeof(double));
    double *work = (double *)malloc(16u * N * sizeof(double));
    if (!tree || !work) {
        free(tree); free(work);
        secure_memzero(F, sizeof(F)); secure_memzero(G, sizeof(G));
        return -1;
    }
    fn_ffldl_build(tree, g00, g01, g11, logn, sigma, work);

    double c_fft[FN_MAX_N], t0[FN_MAX_N], t1[FN_MAX_N];
    for (size_t i = 0u; i < N; ++i) c_fft[i] = (double)c_modq[i];
    pqc_fndsa_fft(c_fft, logn);
    const double inv_q = 1.0 / (double)FN_Q;
    memcpy(t0, c_fft, N * sizeof(double)); fn_poly_mul_fft(t0, b11, logn);
    memcpy(t1, c_fft, N * sizeof(double)); fn_poly_mul_fft(t1, b01, logn);
    for (size_t i = 0u; i < N; ++i) { t0[i] *= inv_q; t1[i] *= -inv_q; }

    double z0[FN_MAX_N], z1[FN_MAX_N], s1_fft[FN_MAX_N], s2_fft[FN_MAX_N];
    int status = -1;
    for (unsigned attempt = 0u; attempt < 64u; ++attempt) {
        fn_ffsampling(z0, z1, tree, t0, t1, logn, sigma_min, &rng, work);
        double d0[FN_MAX_N], d1[FN_MAX_N], p0[FN_MAX_N], p1[FN_MAX_N];
        for (size_t i = 0u; i < N; ++i) { d0[i] = t0[i] - z0[i]; d1[i] = t1[i] - z1[i]; }

        memcpy(p0, d0, N * sizeof(double)); fn_poly_mul_fft(p0, b00, logn);
        memcpy(p1, d1, N * sizeof(double)); fn_poly_mul_fft(p1, b10, logn);
        for (size_t i = 0u; i < N; ++i) s1_fft[i] = p0[i] + p1[i];

        memcpy(p0, d0, N * sizeof(double)); fn_poly_mul_fft(p0, b01, logn);
        memcpy(p1, d1, N * sizeof(double)); fn_poly_mul_fft(p1, b11, logn);
        for (size_t i = 0u; i < N; ++i) s2_fft[i] = p0[i] + p1[i];

        pqc_fndsa_ifft(s1_fft, logn);
        pqc_fndsa_ifft(s2_fft, logn);

        uint64_t norm_sq = 0ULL;
        bool s2_range = true;
        for (size_t i = 0u; i < N; ++i) {
            int64_t s1i = llround(s1_fft[i]), s2i = llround(s2_fft[i]);
            if (s2i < -2047 || s2i > 2047) { s2_range = false; break; }
            sig->s2[i] = (int16_t)s2i;
            norm_sq += (uint64_t)(s1i * s1i) + (uint64_t)(s2i * s2i);
        }
        if (s2_range && norm_sq <= beta2) { sig->norm_sq = (double)norm_sq; status = 0; break; }
    }

    secure_memzero(tree, tree_sz * sizeof(double));
    secure_memzero(work, 16u * N * sizeof(double));
    free(tree); free(work);
    secure_memzero(F, sizeof(F)); secure_memzero(G, sizeof(G));
    secure_memzero(b00, sizeof(b00)); secure_memzero(b01, sizeof(b01));
    secure_memzero(b10, sizeof(b10)); secure_memzero(b11, sizeof(b11));
    secure_memzero(os_ent, sizeof(os_ent));
    secure_memzero(salt_and_seed, sizeof(salt_and_seed));
    secure_memzero(&rng, sizeof(rng));
    return status;
}

bool pqc_fndsa_struct_verify(const moonlab_fndsa_pk_t *pk,
                             const uint8_t *msg, size_t msg_len,
                             const moonlab_fndsa_sig_t *sig) {
    if (!pk || (!msg && msg_len > 0u) || !sig || pk->level != sig->level) return false;
    if (pk->level != MOONLAB_FNDSA_512 && pk->level != MOONLAB_FNDSA_1024) return false;

    size_t N = (pk->level == MOONLAB_FNDSA_1024) ? 1024u : 512u;
    uint64_t beta2 = (N == 1024u) ? PQC_FNDSA1024_BETA2 : PQC_FNDSA512_BETA2;

    int32_t c[FN_MAX_N], s2_ntt[FN_MAX_N], h_ntt[FN_MAX_N];
    fn_hash_to_point(N, sig->salt, msg, msg_len, c);

    for (size_t i = 0u; i < N; ++i) {
        if (sig->s2[i] < -2047 || sig->s2[i] > 2047) return false;
        s2_ntt[i] = fn_modq(sig->s2[i]);
        h_ntt[i]  = fn_modq(pk->h[i]);
    }
    fn_ntt_forward(N, s2_ntt);
    fn_ntt_forward(N, h_ntt);
    for (size_t i = 0u; i < N; ++i) {
        s2_ntt[i] = (int32_t)(((int64_t)s2_ntt[i] * h_ntt[i]) % FN_Q);
    }
    fn_ntt_inverse(N, s2_ntt);

    uint64_t norm_sq = 0ULL;
    for (size_t i = 0u; i < N; ++i) {
        int32_t s1i = (int32_t)fn_center(c[i] - s2_ntt[i]);
        int32_t s2i = (int32_t)sig->s2[i];
        norm_sq += (uint64_t)((int64_t)s1i * s1i) + (uint64_t)((int64_t)s2i * s2i);
    }
    return norm_sq <= beta2;
}
