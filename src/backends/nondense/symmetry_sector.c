/**
 * @file symmetry_sector.c
 * @brief K0 Exact Symmetry-Sector-Indexed Statevector Backend.
 *
 * Compresses 2^N Hilbert space into exact U(1) fixed particle-number
 * C(N, N_e) or spin-conserved C(N/2, N_up) * C(N/2, N_down) sectors using
 * combinadic ranking/unranking bijections — zero approximation error!
 * Returns MOONLAB_ND_ERR_SECTOR_VIOLATION on any gate that leaves the
 * conserved sector so the Adaptive Router transparently promotes to SPARSE.
 */

#include "state_backend.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define SECTOR_MAX_N 64u

typedef struct sector_impl {
    size_t n;
    size_t n_particles;
    bool spin_conserved;
    size_t n_up;
    size_t n_down;
    size_t dim;
    size_t dim_up;
    size_t dim_down;
    uint64_t binom[SECTOR_MAX_N + 1u][SECTOR_MAX_N + 1u];
    double _Complex* amps;
} sector_impl_t;

static uint64_t sm64(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void build_binom(uint64_t b[SECTOR_MAX_N + 1u][SECTOR_MAX_N + 1u], size_t max_n) {
    memset(b, 0, sizeof(uint64_t) * (SECTOR_MAX_N + 1u) * (SECTOR_MAX_N + 1u));
    for (size_t i = 0; i <= max_n; ++i) {
        b[i][0] = 1ULL;
        for (size_t j = 1; j <= i; ++j) {
            uint64_t v = b[i - 1u][j - 1u] + b[i - 1u][j];
            /* Clamp on overflow to UINT64_MAX so caller detects oversize sector. */
            b[i][j] = (v < b[i - 1u][j]) ? UINT64_MAX : v;
        }
    }
}

/* Combinadic rank of bitmask m with popcount(m) == k within [0, C(n, k)). */
static size_t comb_rank(const sector_impl_t* s, uint64_t mask, size_t n_bits, size_t k) {
    size_t rank = 0;
    size_t seen = 0;
    for (size_t bit = 0; bit < n_bits && seen < k; ++bit) {
        if ((mask >> bit) & 1ULL) {
            seen++;
            rank += (size_t)s->binom[bit][seen];
        }
    }
    return rank;
}

/* Inverse combinadic unrank: returns bitmask with k set bits for index rank. */
static uint64_t comb_unrank(const sector_impl_t* s, size_t rank, size_t n_bits, size_t k) {
    uint64_t mask = 0ULL;
    size_t rem = rank;
    size_t j = k;
    for (size_t bit = n_bits; bit-- > 0 && j > 0;) {
        uint64_t c = s->binom[bit][j];
        if (rem >= c) {
            rem -= (size_t)c;
            mask |= (1ULL << bit);
            j--;
        }
    }
    return mask;
}

static bool sector_rank(const sector_impl_t* s, const moonlab_bitvec_t* b, size_t* out_idx) {
    for (size_t w = 1; w < MOONLAB_BITVEC_WORDS; ++w) {
        if (b->words[w] != 0ULL) return false;
    }
    uint64_t m = b->words[0];
    if (s->n < 64u && (m >> s->n) != 0ULL) return false;

    if (!s->spin_conserved) {
        if ((size_t)__builtin_popcountll(m) != s->n_particles) return false;
        *out_idx = comb_rank(s, m, s->n, s->n_particles);
        return true;
    } else {
        size_t half = s->n / 2u;
        uint64_t half_mask = (half == 64u) ? ~0ULL : ((1ULL << half) - 1ULL);
        uint64_t up = m & half_mask;
        uint64_t dn = (m >> half) & half_mask;
        if ((size_t)__builtin_popcountll(up) != s->n_up ||
            (size_t)__builtin_popcountll(dn) != s->n_down) {
            return false;
        }
        size_t ru = comb_rank(s, up, half, s->n_up);
        size_t rd = comb_rank(s, dn, half, s->n_down);
        *out_idx = ru * s->dim_down + rd;
        return true;
    }
}

static void sector_unrank(const sector_impl_t* s, size_t idx, moonlab_bitvec_t* out_b) {
    moonlab_bitvec_zero(out_b);
    if (!s->spin_conserved) {
        out_b->words[0] = comb_unrank(s, idx, s->n, s->n_particles);
    } else {
        size_t half = s->n / 2u;
        size_t ru = idx / s->dim_down;
        size_t rd = idx % s->dim_down;
        uint64_t up = comb_unrank(s, ru, half, s->n_up);
        uint64_t dn = comb_unrank(s, rd, half, s->n_down);
        out_b->words[0] = up | (dn << half);
    }
}

static void sector_destroy(void* impl) {
    sector_impl_t* s = (sector_impl_t*)impl;
    if (!s) return;
    free(s->amps);
    free(s);
}

static void* sector_clone(const void* impl) {
    const sector_impl_t* s = (const sector_impl_t*)impl;
    sector_impl_t* c = (sector_impl_t*)malloc(sizeof(sector_impl_t));
    if (!c) return NULL;
    *c = *s;
    c->amps = (double _Complex*)malloc(s->dim * sizeof(double _Complex));
    if (!c->amps) { free(c); return NULL; }
    memcpy(c->amps, s->amps, s->dim * sizeof(double _Complex));
    return c;
}

static moonlab_nd_status_t sector_set_basis(void* impl, const moonlab_bitvec_t* basis) {
    sector_impl_t* s = (sector_impl_t*)impl;
    size_t idx = 0;
    if (!sector_rank(s, basis, &idx)) return MOONLAB_ND_ERR_SECTOR_VIOLATION;
    memset(s->amps, 0, s->dim * sizeof(double _Complex));
    s->amps[idx] = 1.0 + 0.0 * I;
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t sector_get_amplitude(void* impl, const moonlab_bitvec_t* basis, double _Complex* out) {
    sector_impl_t* s = (sector_impl_t*)impl;
    size_t idx = 0;
    if (!sector_rank(s, basis, &idx)) {
        *out = 0.0;
        return MOONLAB_ND_OK;
    }
    *out = s->amps[idx];
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t sector_apply_1q(
    void* impl, size_t q,
    double _Complex u00, double _Complex u01,
    double _Complex u10, double _Complex u11) {
    sector_impl_t* s = (sector_impl_t*)impl;
    if (q >= s->n) return MOONLAB_ND_ERR_QUBIT;
    /* Only diagonal 1Q gates conserve Hamming weight / particle number! */
    if (cabs(u01) > 1e-14 || cabs(u10) > 1e-14) {
        return MOONLAB_ND_ERR_SECTOR_VIOLATION;
    }
    for (size_t idx = 0; idx < s->dim; ++idx) {
        if (cabs(s->amps[idx]) == 0.0) continue;
        moonlab_bitvec_t b;
        sector_unrank(s, idx, &b);
        int bit = moonlab_bitvec_get(&b, q);
        s->amps[idx] *= (bit ? u11 : u00);
    }
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t sector_apply_2q(
    void* impl, size_t q0, size_t q1, const double _Complex u4[16]) {
    sector_impl_t* s = (sector_impl_t*)impl;
    if (q0 >= s->n || q1 >= s->n || q0 == q1) return MOONLAB_ND_ERR_QUBIT;

    /* Particle-number conserving 2Q gate: block-diagonal in {00}, {01,10}, {11}. */
    static const size_t forbidden[][2] = {
        {0,1},{0,2},{0,3}, {1,0},{1,3}, {2,0},{2,3}, {3,0},{3,1},{3,2}
    };
    for (size_t f = 0; f < sizeof(forbidden)/sizeof(forbidden[0]); ++f) {
        if (cabs(u4[forbidden[f][0] * 4u + forbidden[f][1]]) > 1e-14) {
            return MOONLAB_ND_ERR_SECTOR_VIOLATION;
        }
    }
    /* If spin_conserved and q0, q1 are in opposite spin blocks, off-diagonal {01,10} violates spin Sz! */
    if (s->spin_conserved && ((q0 < s->n / 2u) != (q1 < s->n / 2u))) {
        if (cabs(u4[1 * 4u + 2]) > 1e-14 || cabs(u4[2 * 4u + 1]) > 1e-14) {
            return MOONLAB_ND_ERR_SECTOR_VIOLATION;
        }
    }

    double _Complex* next = (double _Complex*)calloc(s->dim, sizeof(double _Complex));
    if (!next) return MOONLAB_ND_ERR_OOM;

    for (size_t idx = 0; idx < s->dim; ++idx) {
        double _Complex a = s->amps[idx];
        if (cabs(a) == 0.0) continue;
        moonlab_bitvec_t b;
        sector_unrank(s, idx, &b);
        int b0 = moonlab_bitvec_get(&b, q0);
        int b1 = moonlab_bitvec_get(&b, q1);
        if (b0 == 0 && b1 == 0) {
            next[idx] += u4[0] * a;
        } else if (b0 == 1 && b1 == 1) {
            next[idx] += u4[15] * a;
        } else if (b0 == 0 && b1 == 1) {
            next[idx] += u4[1 * 4u + 1] * a;
            if (cabs(u4[2 * 4u + 1]) > 0.0) {
                moonlab_bitvec_set(&b, q0, 1);
                moonlab_bitvec_set(&b, q1, 0);
                size_t dst = 0;
                if (sector_rank(s, &b, &dst)) next[dst] += u4[2 * 4u + 1] * a;
            }
        } else { /* b0 == 1 && b1 == 0 */
            next[idx] += u4[2 * 4u + 2] * a;
            if (cabs(u4[1 * 4u + 2]) > 0.0) {
                moonlab_bitvec_set(&b, q0, 0);
                moonlab_bitvec_set(&b, q1, 1);
                size_t dst = 0;
                if (sector_rank(s, &b, &dst)) next[dst] += u4[1 * 4u + 2] * a;
            }
        }
    }
    free(s->amps);
    s->amps = next;
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t sector_apply_mcx(
    void* impl, const size_t* ctrls, size_t n_ctrls, size_t target) {
    (void)impl; (void)ctrls; (void)n_ctrls; (void)target;
    return MOONLAB_ND_ERR_SECTOR_VIOLATION;
}

static moonlab_nd_status_t sector_flush(void* impl) {
    (void)impl;
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t sector_expectation_pauli(
    void* impl, const moonlab_nd_pauli_t* ops,
    const size_t* qubits, size_t n_ops, double* out_val) {
    sector_impl_t* s = (sector_impl_t*)impl;
    double _Complex acc = 0.0;
    for (size_t idx = 0; idx < s->dim; ++idx) {
        double _Complex a = s->amps[idx];
        if (cabs(a) == 0.0) continue;
        moonlab_bitvec_t k;
        sector_unrank(s, idx, &k);
        double _Complex phase = 1.0;
        for (size_t j = 0; j < n_ops; ++j) {
            size_t q = qubits[j];
            if (q >= s->n) return MOONLAB_ND_ERR_QUBIT;
            int bit = moonlab_bitvec_get(&k, q);
            switch (ops[j]) {
                case MOONLAB_ND_PAULI_I: break;
                case MOONLAB_ND_PAULI_Z: if (bit) phase = -phase; break;
                case MOONLAB_ND_PAULI_X: moonlab_bitvec_flip(&k, q); break;
                case MOONLAB_ND_PAULI_Y:
                    moonlab_bitvec_flip(&k, q);
                    phase *= (bit ? (-1.0 * I) : (1.0 * I));
                    break;
            }
        }
        size_t dst = 0;
        if (sector_rank(s, &k, &dst)) {
            acc += conj(s->amps[dst]) * phase * a;
        }
    }
    *out_val = creal(acc);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t sector_norm_sq(void* impl, double* out_norm_sq) {
    sector_impl_t* s = (sector_impl_t*)impl;
    double sum = 0.0;
    for (size_t i = 0; i < s->dim; ++i) {
        double re = creal(s->amps[i]), im = cimag(s->amps[i]);
        sum += re * re + im * im;
    }
    *out_norm_sq = sum;
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t sector_sample(
    void* impl, size_t num_shots, uint64_t seed, moonlab_bitvec_t* out_shots) {
    sector_impl_t* s = (sector_impl_t*)impl;
    double* cdf = (double*)malloc(s->dim * sizeof(double));
    if (!cdf) return MOONLAB_ND_ERR_OOM;
    double total = 0.0;
    for (size_t i = 0; i < s->dim; ++i) {
        double re = creal(s->amps[i]), im = cimag(s->amps[i]);
        total += re * re + im * im;
        cdf[i] = total;
    }
    if (total <= 0.0) { free(cdf); return MOONLAB_ND_ERR_INVALID; }
    uint64_t rng = seed ? seed : 0x517CC1B727220A95ULL;
    for (size_t k = 0; k < num_shots; ++k) {
        double u = ((double)(sm64(&rng) >> 11) * (1.0 / 9007199254740992.0)) * total;
        size_t lo = 0, hi = s->dim - 1u;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2u;
            if (cdf[mid] < u) lo = mid + 1u;
            else hi = mid;
        }
        sector_unrank(s, lo, &out_shots[k]);
    }
    free(cdf);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t sector_telemetry(void* impl, moonlab_nd_telemetry_t* out) {
    sector_impl_t* s = (sector_impl_t*)impl;
    memset(out, 0, sizeof(*out));
    out->active_rep = MOONLAB_STATE_REP_SYMMETRY_SECTOR;
    out->num_qubits = s->n;
    out->active_entries = s->dim;
    out->memory_bytes = s->dim * sizeof(double _Complex);
    out->particle_count = s->n_particles;
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t sector_export(
    void* impl, moonlab_bitvec_t** out_keys, double _Complex** out_vals, size_t* out_nnz) {
    sector_impl_t* s = (sector_impl_t*)impl;
    size_t nnz = 0;
    for (size_t i = 0; i < s->dim; ++i) {
        if (cabs(s->amps[i]) > 1e-15) nnz++;
    }
    moonlab_bitvec_t* keys = (moonlab_bitvec_t*)malloc((nnz ? nnz : 1u) * sizeof(moonlab_bitvec_t));
    double _Complex* vals = (double _Complex*)malloc((nnz ? nnz : 1u) * sizeof(double _Complex));
    if (!keys || !vals) { free(keys); free(vals); return MOONLAB_ND_ERR_OOM; }
    size_t k = 0;
    for (size_t i = 0; i < s->dim; ++i) {
        if (cabs(s->amps[i]) <= 1e-15) continue;
        sector_unrank(s, i, &keys[k]);
        vals[k] = s->amps[i];
        k++;
    }
    *out_keys = keys;
    *out_vals = vals;
    *out_nnz = k;
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t sector_import(
    void* impl, const moonlab_bitvec_t* keys, const double _Complex* vals, size_t nnz) {
    sector_impl_t* s = (sector_impl_t*)impl;
    memset(s->amps, 0, s->dim * sizeof(double _Complex));
    for (size_t i = 0; i < nnz; ++i) {
        if (cabs(vals[i]) <= 1e-15) continue;
        size_t idx = 0;
        if (!sector_rank(s, &keys[i], &idx)) return MOONLAB_ND_ERR_SECTOR_VIOLATION;
        s->amps[idx] += vals[i];
    }
    return MOONLAB_ND_OK;
}

static const moonlab_nd_vtable_t g_sector_vt = {
    .rep = MOONLAB_STATE_REP_SYMMETRY_SECTOR,
    .destroy = sector_destroy,
    .clone = sector_clone,
    .set_basis = sector_set_basis,
    .get_amplitude = sector_get_amplitude,
    .apply_1q = sector_apply_1q,
    .apply_2q = sector_apply_2q,
    .apply_mcx = sector_apply_mcx,
    .flush = sector_flush,
    .expectation_pauli = sector_expectation_pauli,
    .norm_sq = sector_norm_sq,
    .sample = sector_sample,
    .telemetry = sector_telemetry,
    .export_sparse = sector_export,
    .import_sparse = sector_import,
};

void* moonlab_nd_sector_create_impl(
    size_t n, size_t n_particles, bool spin_conserved,
    size_t n_up, size_t n_down, const moonlab_nd_config_t* cfg,
    const moonlab_nd_vtable_t** vt) {
    (void)cfg;
    if (n == 0 || n > SECTOR_MAX_N || n_particles > n) return NULL;
    if (spin_conserved && ((n & 1u) != 0 || n_up + n_down != n_particles ||
                           n_up > n / 2u || n_down > n / 2u)) {
        return NULL;
    }
    sector_impl_t* s = (sector_impl_t*)calloc(1, sizeof(sector_impl_t));
    if (!s) return NULL;
    s->n = n;
    s->n_particles = n_particles;
    s->spin_conserved = spin_conserved;
    s->n_up = n_up;
    s->n_down = n_down;
    build_binom(s->binom, n);

    uint64_t dim64 = 0;
    if (!spin_conserved) {
        dim64 = s->binom[n][n_particles];
    } else {
        uint64_t du = s->binom[n / 2u][n_up];
        uint64_t dd = s->binom[n / 2u][n_down];
        if (du == UINT64_MAX || dd == UINT64_MAX || (dd > 0 && du > UINT64_MAX / dd)) {
            free(s);
            return NULL;
        }
        s->dim_up = (size_t)du;
        s->dim_down = (size_t)dd;
        dim64 = du * dd;
    }
    if (dim64 == 0 || dim64 > (1ULL << 26)) { free(s); return NULL; }
    s->dim = (size_t)dim64;
    s->amps = (double _Complex*)calloc(s->dim, sizeof(double _Complex));
    if (!s->amps) { free(s); return NULL; }
    /* Initialize to canonical Hartree-Fock lowest-index occupied state (idx 0). */
    s->amps[0] = 1.0 + 0.0 * I;
    *vt = &g_sector_vt;
    return s;
}
