/**
 * @file compressed_ooc.c
 * @brief K0 Error-Bounded Block-Compressed & Dense Statevector Backends.
 *
 * COMPRESSED backend stores amplitudes in 64-element blocks sharing an FP64
 * block scale with signed 16-bit (4x compression) or 8-bit (8x compression)
 * quantized real/imag mantissas, certifying exact per-gate L2 quantization
 * error. Also provides the clean Dense K0 adapter sharing the same vtable.
 */

#include "state_backend.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define COMP_BLOCK_SIZE 64u

typedef struct comp_impl {
    size_t n;
    size_t dim;
    size_t num_blocks;
    uint8_t bits; /* 16 or 8 */
    double* scales;
    int16_t* q16_re;
    int16_t* q16_im;
    int8_t* q8_re;
    int8_t* q8_im;
    double cumulative_l2_error;
} comp_impl_t;

typedef struct dense_impl {
    size_t n;
    size_t dim;
    double _Complex* amps;
} dense_impl_t;

static uint64_t sm64(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline double _Complex comp_read_at(const comp_impl_t* c, size_t idx) {
    double sc = c->scales[idx / COMP_BLOCK_SIZE];
    if (sc == 0.0) return 0.0;
    if (c->bits == 8u) {
        return ((double)c->q8_re[idx] * (sc / 127.0)) + ((double)c->q8_im[idx] * (sc / 127.0)) * I;
    }
    return ((double)c->q16_re[idx] * (sc / 32767.0)) + ((double)c->q16_im[idx] * (sc / 32767.0)) * I;
}

static double comp_pack_from_dense(comp_impl_t* c, const double _Complex* src) {
    double err_sq = 0.0;
    double qmax = (c->bits == 8u) ? 127.0 : 32767.0;
    for (size_t blk = 0; blk < c->num_blocks; ++blk) {
        size_t start = blk * COMP_BLOCK_SIZE;
        size_t end = start + COMP_BLOCK_SIZE;
        if (end > c->dim) end = c->dim;
        double max_abs = 0.0;
        for (size_t i = start; i < end; ++i) {
            double ar = fabs(creal(src[i])), ai = fabs(cimag(src[i]));
            if (ar > max_abs) max_abs = ar;
            if (ai > max_abs) max_abs = ai;
        }
        c->scales[blk] = max_abs;
        double inv = (max_abs > 0.0) ? (qmax / max_abs) : 0.0;
        double fwd = (max_abs > 0.0) ? (max_abs / qmax) : 0.0;
        for (size_t i = start; i < end; ++i) {
            double re = creal(src[i]), im = cimag(src[i]);
            long qr = lround(re * inv);
            long qi = lround(im * inv);
            if (c->bits == 8u) {
                if (qr > 127) qr = 127; else if (qr < -127) qr = -127;
                if (qi > 127) qi = 127; else if (qi < -127) qi = -127;
                c->q8_re[i] = (int8_t)qr;
                c->q8_im[i] = (int8_t)qi;
            } else {
                if (qr > 32767) qr = 32767; else if (qr < -32767) qr = -32767;
                if (qi > 32767) qi = 32767; else if (qi < -32767) qi = -32767;
                c->q16_re[i] = (int16_t)qr;
                c->q16_im[i] = (int16_t)qi;
            }
            double dr = re - (double)qr * fwd;
            double di = im - (double)qi * fwd;
            err_sq += dr * dr + di * di;
        }
    }
    return sqrt(err_sq);
}

static double _Complex* comp_unpack_to_dense(const comp_impl_t* c) {
    double _Complex* buf = (double _Complex*)malloc(c->dim * sizeof(double _Complex));
    if (!buf) return NULL;
    for (size_t i = 0; i < c->dim; ++i) buf[i] = comp_read_at(c, i);
    return buf;
}

static void dense_apply_1q_raw(double _Complex* a, size_t dim, size_t q,
                               double _Complex u00, double _Complex u01,
                               double _Complex u10, double _Complex u11) {
    size_t bit = (size_t)1u << q;
    for (size_t i = 0; i < dim; i += (bit << 1)) {
        for (size_t j = 0; j < bit; ++j) {
            size_t i0 = i + j;
            size_t i1 = i0 + bit;
            double _Complex a0 = a[i0], a1 = a[i1];
            a[i0] = u00 * a0 + u01 * a1;
            a[i1] = u10 * a0 + u11 * a1;
        }
    }
}

static void dense_apply_2q_raw(double _Complex* a, size_t dim, size_t q0, size_t q1,
                               const double _Complex u4[16]) {
    size_t m0 = (size_t)1u << q0;
    size_t m1 = (size_t)1u << q1;
    for (size_t i = 0; i < dim; ++i) {
        if ((i & m0) || (i & m1)) continue;
        size_t idx[4] = { i, i | m1, i | m0, i | m0 | m1 };
        double _Complex v[4] = { a[idx[0]], a[idx[1]], a[idx[2]], a[idx[3]] };
        for (size_t r = 0; r < 4u; ++r) {
            a[idx[r]] = u4[r * 4u + 0] * v[0] + u4[r * 4u + 1] * v[1] +
                        u4[r * 4u + 2] * v[2] + u4[r * 4u + 3] * v[3];
        }
    }
}

static void dense_apply_mcx_raw(double _Complex* a, size_t dim,
                                const size_t* ctrls, size_t n_ctrls, size_t target) {
    size_t cmask = 0;
    for (size_t c = 0; c < n_ctrls; ++c) cmask |= ((size_t)1u << ctrls[c]);
    size_t tmask = (size_t)1u << target;
    for (size_t i = 0; i < dim; ++i) {
        if ((i & cmask) == cmask && !(i & tmask)) {
            double _Complex tmp = a[i];
            a[i] = a[i | tmask];
            a[i | tmask] = tmp;
        }
    }
}

/* ---- COMPRESSED vtable ---------------------------------------------- */

static void comp_destroy(void* impl) {
    comp_impl_t* c = (comp_impl_t*)impl;
    if (!c) return;
    free(c->scales); free(c->q16_re); free(c->q16_im); free(c->q8_re); free(c->q8_im);
    free(c);
}

static void* comp_clone(const void* impl) {
    const comp_impl_t* c = (const comp_impl_t*)impl;
    comp_impl_t* k = (comp_impl_t*)calloc(1, sizeof(comp_impl_t));
    if (!k) return NULL;
    *k = *c;
    k->scales = (double*)malloc(c->num_blocks * sizeof(double));
    if (!k->scales) { free(k); return NULL; }
    memcpy(k->scales, c->scales, c->num_blocks * sizeof(double));
    if (c->bits == 8u) {
        k->q8_re = (int8_t*)malloc(c->dim); k->q8_im = (int8_t*)malloc(c->dim);
        if (!k->q8_re || !k->q8_im) { comp_destroy(k); return NULL; }
        memcpy(k->q8_re, c->q8_re, c->dim); memcpy(k->q8_im, c->q8_im, c->dim);
    } else {
        k->q16_re = (int16_t*)malloc(c->dim * 2u); k->q16_im = (int16_t*)malloc(c->dim * 2u);
        if (!k->q16_re || !k->q16_im) { comp_destroy(k); return NULL; }
        memcpy(k->q16_re, c->q16_re, c->dim * 2u); memcpy(k->q16_im, c->q16_im, c->dim * 2u);
    }
    return k;
}

static inline bool bitvec_fits_u64(const moonlab_bitvec_t* b) {
    uint64_t hi = 0ULL;
    for (size_t w = 1u; w < MOONLAB_BITVEC_WORDS; ++w) {
        hi |= b->words[w];
    }
    return hi == 0ULL;
}

static moonlab_nd_status_t comp_set_basis(void* impl, const moonlab_bitvec_t* basis) {
    comp_impl_t* c = (comp_impl_t*)impl;
    if (!bitvec_fits_u64(basis) || basis->words[0] >= c->dim) return MOONLAB_ND_ERR_QUBIT;
    memset(c->scales, 0, c->num_blocks * sizeof(double));
    if (c->bits == 8u) { memset(c->q8_re, 0, c->dim); memset(c->q8_im, 0, c->dim); }
    else { memset(c->q16_re, 0, c->dim * 2u); memset(c->q16_im, 0, c->dim * 2u); }
    size_t idx = (size_t)basis->words[0];
    c->scales[idx / COMP_BLOCK_SIZE] = 1.0;
    if (c->bits == 8u) c->q8_re[idx] = 127; else c->q16_re[idx] = 32767;
    c->cumulative_l2_error = 0.0;
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t comp_get_amplitude(void* impl, const moonlab_bitvec_t* basis, double _Complex* out) {
    const comp_impl_t* c = (const comp_impl_t*)impl;
    if (!bitvec_fits_u64(basis) || basis->words[0] >= c->dim) { *out = 0.0; return MOONLAB_ND_OK; }
    *out = comp_read_at(c, (size_t)basis->words[0]);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t comp_apply_1q(void* impl, size_t q, double _Complex u00, double _Complex u01,
                                         double _Complex u10, double _Complex u11) {
    comp_impl_t* c = (comp_impl_t*)impl;
    if (q >= c->n) return MOONLAB_ND_ERR_QUBIT;
    double _Complex* buf = comp_unpack_to_dense(c);
    if (!buf) return MOONLAB_ND_ERR_OOM;
    dense_apply_1q_raw(buf, c->dim, q, u00, u01, u10, u11);
    c->cumulative_l2_error += comp_pack_from_dense(c, buf);
    free(buf);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t comp_apply_2q(void* impl, size_t q0, size_t q1, const double _Complex u4[16]) {
    comp_impl_t* c = (comp_impl_t*)impl;
    if (q0 >= c->n || q1 >= c->n || q0 == q1) return MOONLAB_ND_ERR_QUBIT;
    double _Complex* buf = comp_unpack_to_dense(c);
    if (!buf) return MOONLAB_ND_ERR_OOM;
    dense_apply_2q_raw(buf, c->dim, q0, q1, u4);
    c->cumulative_l2_error += comp_pack_from_dense(c, buf);
    free(buf);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t comp_apply_mcx(void* impl, const size_t* ctrls, size_t n_ctrls, size_t target) {
    comp_impl_t* c = (comp_impl_t*)impl;
    if (target >= c->n) return MOONLAB_ND_ERR_QUBIT;
    for (size_t i = 0; i < n_ctrls; ++i) if (ctrls[i] >= c->n) return MOONLAB_ND_ERR_QUBIT;
    double _Complex* buf = comp_unpack_to_dense(c);
    if (!buf) return MOONLAB_ND_ERR_OOM;
    dense_apply_mcx_raw(buf, c->dim, ctrls, n_ctrls, target);
    c->cumulative_l2_error += comp_pack_from_dense(c, buf);
    free(buf);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t comp_flush(void* impl) { (void)impl; return MOONLAB_ND_OK; }

static moonlab_nd_status_t comp_expectation_pauli(void* impl, const moonlab_nd_pauli_t* ops,
                                                  const size_t* qubits, size_t n_ops, double* out_val) {
    const comp_impl_t* c = (const comp_impl_t*)impl;
    double _Complex acc = 0.0;
    for (size_t i = 0; i < c->dim; ++i) {
        double _Complex a = comp_read_at(c, i);
        if (cabs(a) == 0.0) continue;
        size_t k = i;
        double _Complex ph = 1.0;
        for (size_t j = 0; j < n_ops; ++j) {
            size_t q = qubits[j];
            if (q >= c->n) return MOONLAB_ND_ERR_QUBIT;
            int bit = (int)((k >> q) & 1u);
            switch (ops[j]) {
                case MOONLAB_ND_PAULI_I: break;
                case MOONLAB_ND_PAULI_Z: if (bit) ph = -ph; break;
                case MOONLAB_ND_PAULI_X: k ^= ((size_t)1u << q); break;
                case MOONLAB_ND_PAULI_Y: k ^= ((size_t)1u << q); ph *= (bit ? -I : I); break;
            }
        }
        acc += conj(comp_read_at(c, k)) * ph * a;
    }
    *out_val = creal(acc);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t comp_norm_sq(void* impl, double* out_norm_sq) {
    const comp_impl_t* c = (const comp_impl_t*)impl;
    double sum = 0.0;
    for (size_t i = 0; i < c->dim; ++i) {
        double _Complex a = comp_read_at(c, i);
        sum += creal(a) * creal(a) + cimag(a) * cimag(a);
    }
    *out_norm_sq = sum;
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t comp_sample(void* impl, size_t num_shots, uint64_t seed, moonlab_bitvec_t* out_shots) {
    const comp_impl_t* c = (const comp_impl_t*)impl;
    if (num_shots == 0u) return MOONLAB_ND_OK;
    double* cdf = (double*)malloc(c->dim * sizeof(double));
    if (!cdf) return MOONLAB_ND_ERR_OOM;
    double total = 0.0;
    for (size_t i = 0; i < c->dim; ++i) {
        double _Complex a = comp_read_at(c, i);
        total += creal(a) * creal(a) + cimag(a) * cimag(a);
        cdf[i] = total;
    }
    if (!(total > 0.0) || !isfinite(total)) {
        free(cdf);
        return MOONLAB_ND_ERR_INVALID;
    }
    uint64_t rng = seed ? seed : 0x517CC1B727220A95ULL;
    for (size_t s = 0; s < num_shots; ++s) {
        double u = ((double)(sm64(&rng) >> 11) * (1.0 / 9007199254740992.0)) * total;
        size_t lo = 0, hi = c->dim - 1u;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2u;
            if (cdf[mid] < u) lo = mid + 1u; else hi = mid;
        }
        moonlab_bitvec_from_u64(&out_shots[s], (uint64_t)lo);
    }
    free(cdf);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t comp_telemetry(void* impl, moonlab_nd_telemetry_t* out) {
    const comp_impl_t* c = (const comp_impl_t*)impl;
    memset(out, 0, sizeof(*out));
    out->active_rep = MOONLAB_STATE_REP_COMPRESSED;
    out->num_qubits = c->n;
    out->active_entries = c->dim;
    out->memory_bytes = c->num_blocks * sizeof(double) + c->dim * (c->bits == 8u ? 2u : 4u);
    out->cumulative_l2_error = c->cumulative_l2_error;
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t comp_export(void* impl, moonlab_bitvec_t** out_keys, double _Complex** out_vals, size_t* out_nnz) {
    const comp_impl_t* c = (const comp_impl_t*)impl;
    size_t nnz = 0;
    for (size_t i = 0; i < c->dim; ++i) if (cabs(comp_read_at(c, i)) > 1e-15) nnz++;
    moonlab_bitvec_t* keys = (moonlab_bitvec_t*)malloc((nnz ? nnz : 1u) * sizeof(moonlab_bitvec_t));
    double _Complex* vals = (double _Complex*)malloc((nnz ? nnz : 1u) * sizeof(double _Complex));
    if (!keys || !vals) { free(keys); free(vals); return MOONLAB_ND_ERR_OOM; }
    size_t k = 0;
    for (size_t i = 0; i < c->dim; ++i) {
        double _Complex a = comp_read_at(c, i);
        if (cabs(a) <= 1e-15) continue;
        moonlab_bitvec_from_u64(&keys[k], (uint64_t)i);
        vals[k++] = a;
    }
    *out_keys = keys; *out_vals = vals; *out_nnz = k;
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t comp_import(void* impl, const moonlab_bitvec_t* keys, const double _Complex* vals, size_t nnz) {
    comp_impl_t* c = (comp_impl_t*)impl;
    double _Complex* buf = (double _Complex*)calloc(c->dim, sizeof(double _Complex));
    if (!buf) return MOONLAB_ND_ERR_OOM;
    for (size_t i = 0; i < nnz; ++i) {
        if (bitvec_fits_u64(&keys[i]) && keys[i].words[0] < c->dim) buf[keys[i].words[0]] += vals[i];
    }
    c->cumulative_l2_error += comp_pack_from_dense(c, buf);
    free(buf);
    return MOONLAB_ND_OK;
}

static const moonlab_nd_vtable_t g_comp_vt = {
    .rep = MOONLAB_STATE_REP_COMPRESSED,
    .destroy = comp_destroy, .clone = comp_clone, .set_basis = comp_set_basis,
    .get_amplitude = comp_get_amplitude, .apply_1q = comp_apply_1q, .apply_2q = comp_apply_2q,
    .apply_mcx = comp_apply_mcx, .flush = comp_flush, .expectation_pauli = comp_expectation_pauli,
    .norm_sq = comp_norm_sq, .sample = comp_sample, .telemetry = comp_telemetry,
    .export_sparse = comp_export, .import_sparse = comp_import,
};

void* moonlab_nd_compressed_create_impl(size_t n, const moonlab_nd_config_t* cfg, const moonlab_nd_vtable_t** vt) {
    if (n == 0 || n > 26u) return NULL;
    comp_impl_t* c = (comp_impl_t*)calloc(1, sizeof(comp_impl_t));
    if (!c) return NULL;
    c->n = n;
    c->dim = (size_t)1u << n;
    c->num_blocks = (c->dim + COMP_BLOCK_SIZE - 1u) / COMP_BLOCK_SIZE;
    c->bits = (cfg && cfg->compress_bits == 8u) ? 8u : 16u;
    c->scales = (double*)calloc(c->num_blocks, sizeof(double));
    if (!c->scales) { free(c); return NULL; }
    if (c->bits == 8u) {
        c->q8_re = (int8_t*)calloc(c->dim, 1u);
        c->q8_im = (int8_t*)calloc(c->dim, 1u);
        if (!c->q8_re || !c->q8_im) { comp_destroy(c); return NULL; }
        c->scales[0] = 1.0; c->q8_re[0] = 127;
    } else {
        c->q16_re = (int16_t*)calloc(c->dim, 2u);
        c->q16_im = (int16_t*)calloc(c->dim, 2u);
        if (!c->q16_re || !c->q16_im) { comp_destroy(c); return NULL; }
        c->scales[0] = 1.0; c->q16_re[0] = 32767;
    }
    *vt = &g_comp_vt;
    return c;
}

/* ---- DENSE K0 vtable ------------------------------------------------ */

static void dense_destroy(void* impl) {
    dense_impl_t* d = (dense_impl_t*)impl;
    if (!d) return;
    free(d->amps);
    free(d);
}

static void* dense_clone(const void* impl) {
    const dense_impl_t* d = (const dense_impl_t*)impl;
    dense_impl_t* c = (dense_impl_t*)malloc(sizeof(dense_impl_t));
    if (!c) return NULL;
    *c = *d;
    c->amps = (double _Complex*)malloc(d->dim * sizeof(double _Complex));
    if (!c->amps) { free(c); return NULL; }
    memcpy(c->amps, d->amps, d->dim * sizeof(double _Complex));
    return c;
}

static moonlab_nd_status_t dense_set_basis(void* impl, const moonlab_bitvec_t* basis) {
    dense_impl_t* d = (dense_impl_t*)impl;
    if (!bitvec_fits_u64(basis) || basis->words[0] >= d->dim) return MOONLAB_ND_ERR_QUBIT;
    memset(d->amps, 0, d->dim * sizeof(double _Complex));
    d->amps[basis->words[0]] = 1.0 + 0.0 * I;
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t dense_get_amplitude(void* impl, const moonlab_bitvec_t* basis, double _Complex* out) {
    const dense_impl_t* d = (const dense_impl_t*)impl;
    *out = (bitvec_fits_u64(basis) && basis->words[0] < d->dim) ? d->amps[basis->words[0]] : 0.0;
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t dense_apply_1q(void* impl, size_t q, double _Complex u00, double _Complex u01,
                                          double _Complex u10, double _Complex u11) {
    dense_impl_t* d = (dense_impl_t*)impl;
    if (q >= d->n) return MOONLAB_ND_ERR_QUBIT;
    dense_apply_1q_raw(d->amps, d->dim, q, u00, u01, u10, u11);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t dense_apply_2q(void* impl, size_t q0, size_t q1, const double _Complex u4[16]) {
    dense_impl_t* d = (dense_impl_t*)impl;
    if (q0 >= d->n || q1 >= d->n || q0 == q1) return MOONLAB_ND_ERR_QUBIT;
    dense_apply_2q_raw(d->amps, d->dim, q0, q1, u4);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t dense_apply_mcx(void* impl, const size_t* ctrls, size_t n_ctrls, size_t target) {
    dense_impl_t* d = (dense_impl_t*)impl;
    if (target >= d->n) return MOONLAB_ND_ERR_QUBIT;
    for (size_t i = 0; i < n_ctrls; ++i) if (ctrls[i] >= d->n) return MOONLAB_ND_ERR_QUBIT;
    dense_apply_mcx_raw(d->amps, d->dim, ctrls, n_ctrls, target);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t dense_flush(void* impl) { (void)impl; return MOONLAB_ND_OK; }

static moonlab_nd_status_t dense_expectation_pauli(void* impl, const moonlab_nd_pauli_t* ops,
                                                   const size_t* qubits, size_t n_ops, double* out_val) {
    const dense_impl_t* d = (const dense_impl_t*)impl;
    double _Complex acc = 0.0;
    for (size_t i = 0; i < d->dim; ++i) {
        double _Complex a = d->amps[i];
        if (cabs(a) == 0.0) continue;
        size_t k = i;
        double _Complex ph = 1.0;
        for (size_t j = 0; j < n_ops; ++j) {
            size_t q = qubits[j];
            if (q >= d->n) return MOONLAB_ND_ERR_QUBIT;
            int bit = (int)((k >> q) & 1u);
            switch (ops[j]) {
                case MOONLAB_ND_PAULI_I: break;
                case MOONLAB_ND_PAULI_Z: if (bit) ph = -ph; break;
                case MOONLAB_ND_PAULI_X: k ^= ((size_t)1u << q); break;
                case MOONLAB_ND_PAULI_Y: k ^= ((size_t)1u << q); ph *= (bit ? -I : I); break;
            }
        }
        acc += conj(d->amps[k]) * ph * a;
    }
    *out_val = creal(acc);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t dense_norm_sq(void* impl, double* out_norm_sq) {
    const dense_impl_t* d = (const dense_impl_t*)impl;
    double sum = 0.0;
    for (size_t i = 0; i < d->dim; ++i) sum += creal(d->amps[i])*creal(d->amps[i]) + cimag(d->amps[i])*cimag(d->amps[i]);
    *out_norm_sq = sum;
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t dense_sample(void* impl, size_t num_shots, uint64_t seed, moonlab_bitvec_t* out_shots) {
    const dense_impl_t* d = (const dense_impl_t*)impl;
    if (num_shots == 0u) return MOONLAB_ND_OK;
    double* cdf = (double*)malloc(d->dim * sizeof(double));
    if (!cdf) return MOONLAB_ND_ERR_OOM;
    double total = 0.0;
    for (size_t i = 0; i < d->dim; ++i) {
        total += creal(d->amps[i])*creal(d->amps[i]) + cimag(d->amps[i])*cimag(d->amps[i]);
        cdf[i] = total;
    }
    if (!(total > 0.0) || !isfinite(total)) {
        free(cdf);
        return MOONLAB_ND_ERR_INVALID;
    }
    uint64_t rng = seed ? seed : 0x517CC1B727220A95ULL;
    for (size_t s = 0; s < num_shots; ++s) {
        double u = ((double)(sm64(&rng) >> 11) * (1.0 / 9007199254740992.0)) * total;
        size_t lo = 0, hi = d->dim - 1u;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2u;
            if (cdf[mid] < u) lo = mid + 1u; else hi = mid;
        }
        moonlab_bitvec_from_u64(&out_shots[s], (uint64_t)lo);
    }
    free(cdf);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t dense_telemetry(void* impl, moonlab_nd_telemetry_t* out) {
    const dense_impl_t* d = (const dense_impl_t*)impl;
    memset(out, 0, sizeof(*out));
    out->active_rep = MOONLAB_STATE_REP_DENSE;
    out->num_qubits = d->n;
    out->active_entries = d->dim;
    out->memory_bytes = d->dim * sizeof(double _Complex);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t dense_export(void* impl, moonlab_bitvec_t** out_keys, double _Complex** out_vals, size_t* out_nnz) {
    const dense_impl_t* d = (const dense_impl_t*)impl;
    size_t nnz = 0;
    for (size_t i = 0; i < d->dim; ++i) if (cabs(d->amps[i]) > 1e-15) nnz++;
    moonlab_bitvec_t* keys = (moonlab_bitvec_t*)malloc((nnz ? nnz : 1u) * sizeof(moonlab_bitvec_t));
    double _Complex* vals = (double _Complex*)malloc((nnz ? nnz : 1u) * sizeof(double _Complex));
    if (!keys || !vals) { free(keys); free(vals); return MOONLAB_ND_ERR_OOM; }
    size_t k = 0;
    for (size_t i = 0; i < d->dim; ++i) {
        if (cabs(d->amps[i]) <= 1e-15) continue;
        moonlab_bitvec_from_u64(&keys[k], (uint64_t)i);
        vals[k++] = d->amps[i];
    }
    *out_keys = keys; *out_vals = vals; *out_nnz = k;
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t dense_import(void* impl, const moonlab_bitvec_t* keys, const double _Complex* vals, size_t nnz) {
    dense_impl_t* d = (dense_impl_t*)impl;
    memset(d->amps, 0, d->dim * sizeof(double _Complex));
    for (size_t i = 0; i < nnz; ++i) {
        if (bitvec_fits_u64(&keys[i]) && keys[i].words[0] < d->dim) d->amps[keys[i].words[0]] += vals[i];
    }
    return MOONLAB_ND_OK;
}

static const moonlab_nd_vtable_t g_dense_vt = {
    .rep = MOONLAB_STATE_REP_DENSE,
    .destroy = dense_destroy, .clone = dense_clone, .set_basis = dense_set_basis,
    .get_amplitude = dense_get_amplitude, .apply_1q = dense_apply_1q, .apply_2q = dense_apply_2q,
    .apply_mcx = dense_apply_mcx, .flush = dense_flush, .expectation_pauli = dense_expectation_pauli,
    .norm_sq = dense_norm_sq, .sample = dense_sample, .telemetry = dense_telemetry,
    .export_sparse = dense_export, .import_sparse = dense_import,
};

void* moonlab_nd_dense_create_impl(size_t n, const moonlab_nd_config_t* cfg, const moonlab_nd_vtable_t** vt) {
    (void)cfg;
    if (n == 0 || n > 26u) return NULL;
    dense_impl_t* d = (dense_impl_t*)calloc(1, sizeof(dense_impl_t));
    if (!d) return NULL;
    d->n = n;
    d->dim = (size_t)1u << n;
    d->amps = (double _Complex*)calloc(d->dim, sizeof(double _Complex));
    if (!d->amps) { free(d); return NULL; }
    d->amps[0] = 1.0 + 0.0 * I;
    *vt = &g_dense_vt;
    return d;
}
