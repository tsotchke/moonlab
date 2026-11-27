/**
 * @file pauli_sparse.c
 * @brief K1 Wide Symplectic Sparse Pauli Algebra & Heisenberg Sparse Pauli Dynamics (SPD).
 */

#include "pauli_sparse.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define PAULI_ZERO_EPS 1e-14

typedef struct pauli_sum_internal {
    moonlab_pauli_sum_t pub;
    size_t tombstones;
} pauli_sum_internal_t;

static uint64_t hash_pauli(const moonlab_pauli_str_t* p) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t w = 0; w < MOONLAB_PAULI_WORDS; ++w) {
        uint64_t x = p->x[w];
        uint64_t z = p->z[w];
        if ((x | z) == 0ULL) continue;
        h ^= (x ^ (w * 0x9E3779B97F4A7C15ULL));
        h *= 0x100000001B3ULL;
        h ^= (z ^ ((w + 17u) * 0xBF58476D1CE4E5B9ULL));
        h *= 0x100000001B3ULL;
    }
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33;
    return h;
}

static bool pauli_eq(const moonlab_pauli_str_t* a, const moonlab_pauli_str_t* b) {
    return memcmp(a, b, sizeof(*a)) == 0;
}

void moonlab_pauli_identity(moonlab_pauli_str_t* p) {
    memset(p, 0, sizeof(*p));
}

void moonlab_pauli_set(moonlab_pauli_str_t* p, size_t q, moonlab_pauli_op_t op) {
    if (q >= MOONLAB_PAULI_MAX_QUBITS) return;
    size_t w = q >> 6;
    uint64_t m = 1ULL << (q & 63u);
    if (op == MOONLAB_P_X || op == MOONLAB_P_Y) p->x[w] |= m;
    else p->x[w] &= ~m;
    if (op == MOONLAB_P_Z || op == MOONLAB_P_Y) p->z[w] |= m;
    else p->z[w] &= ~m;
}

moonlab_pauli_op_t moonlab_pauli_get(const moonlab_pauli_str_t* p, size_t q) {
    if (q >= MOONLAB_PAULI_MAX_QUBITS) return MOONLAB_P_I;
    size_t w = q >> 6;
    uint64_t bit = q & 63u;
    unsigned x = (unsigned)((p->x[w] >> bit) & 1ULL);
    unsigned z = (unsigned)((p->z[w] >> bit) & 1ULL);
    return (moonlab_pauli_op_t)(x | (z << 1));
}

size_t moonlab_pauli_weight(const moonlab_pauli_str_t* p) {
    size_t wt = 0u;
    for (size_t w = 0; w < MOONLAB_PAULI_WORDS; ++w) {
        wt += (size_t)__builtin_popcountll(p->x[w] | p->z[w]);
    }
    return wt;
}

bool moonlab_pauli_is_diagonal(const moonlab_pauli_str_t* p) {
    uint64_t any_x = 0ULL;
    for (size_t w = 0; w < MOONLAB_PAULI_WORDS; ++w) any_x |= p->x[w];
    return any_x == 0ULL;
}

bool moonlab_pauli_commutes(const moonlab_pauli_str_t* a, const moonlab_pauli_str_t* b) {
    unsigned parity = 0u;
    for (size_t w = 0; w < MOONLAB_PAULI_WORDS; ++w) {
        uint64_t symp = (a->x[w] & b->z[w]) ^ (a->z[w] & b->x[w]);
        parity ^= (unsigned)(__builtin_popcountll(symp) & 1);
    }
    return parity == 0u;
}

uint8_t moonlab_pauli_mul(const moonlab_pauli_str_t* a,
                          const moonlab_pauli_str_t* b,
                          moonlab_pauli_str_t* out) {
    unsigned pos_i = 0u;
    unsigned neg_i = 0u;
    for (size_t w = 0; w < MOONLAB_PAULI_WORDS; ++w) {
        uint64_t x1 = a->x[w], z1 = a->z[w];
        uint64_t x2 = b->x[w], z2 = b->z[w];
        out->x[w] = x1 ^ x2;
        out->z[w] = z1 ^ z2;
        uint64_t pi = (x1 & ~z1 & x2 & z2) | (x1 & z1 & ~x2 & z2) | (~x1 & z1 & x2 & ~z2);
        uint64_t ni = (x1 & z1 & x2 & ~z2) | (~x1 & z1 & x2 & z2) | (x1 & ~z1 & ~x2 & z2);
        pos_i += (unsigned)__builtin_popcountll(pi);
        neg_i += (unsigned)__builtin_popcountll(ni);
    }
    return (uint8_t)((pos_i + 3u * neg_i) & 3u);
}

static size_t next_pow2(size_t v) {
    size_t p = 16u;
    while (p < v) p <<= 1u;
    return p;
}

static int sum_rehash(moonlab_pauli_sum_t* sum, size_t new_cap) {
    new_cap = next_pow2(new_cap);
    moonlab_pauli_str_t* nk = (moonlab_pauli_str_t*)calloc(new_cap, sizeof(*nk));
    double _Complex* nc = (double _Complex*)calloc(new_cap, sizeof(*nc));
    uint8_t* ns = (uint8_t*)calloc(new_cap, sizeof(*ns));
    if (!nk || !nc || !ns) {
        free(nk); free(nc); free(ns);
        return -1;
    }
    size_t mask = new_cap - 1u;
    size_t cnt = 0u;
    for (size_t i = 0; i < sum->cap; ++i) {
        if (sum->states[i] != 1u || cabs(sum->coeffs[i]) < PAULI_ZERO_EPS) continue;
        size_t slot = (size_t)(hash_pauli(&sum->keys[i]) & mask);
        while (ns[slot] == 1u) slot = (slot + 1u) & mask;
        nk[slot] = sum->keys[i];
        nc[slot] = sum->coeffs[i];
        ns[slot] = 1u;
        cnt++;
    }
    free(sum->keys);
    free(sum->coeffs);
    free(sum->states);
    sum->keys = nk;
    sum->coeffs = nc;
    sum->states = ns;
    sum->cap = new_cap;
    sum->count = cnt;
    ((pauli_sum_internal_t*)sum)->tombstones = 0u;
    return 0;
}

moonlab_pauli_sum_t* moonlab_pauli_sum_create(size_t num_qubits, size_t initial_cap) {
    if (num_qubits == 0u || num_qubits > MOONLAB_PAULI_MAX_QUBITS) return NULL;
    pauli_sum_internal_t* is = (pauli_sum_internal_t*)calloc(1, sizeof(*is));
    if (!is) return NULL;
    moonlab_pauli_sum_t* s = &is->pub;
    s->num_qubits = num_qubits;
    size_t cap = next_pow2(initial_cap < 16u ? 16u : initial_cap);
    s->keys = (moonlab_pauli_str_t*)calloc(cap, sizeof(*s->keys));
    s->coeffs = (double _Complex*)calloc(cap, sizeof(*s->coeffs));
    s->states = (uint8_t*)calloc(cap, sizeof(*s->states));
    if (!s->keys || !s->coeffs || !s->states) {
        moonlab_pauli_sum_free(s);
        return NULL;
    }
    s->cap = cap;
    is->tombstones = 0u;
    return s;
}

void moonlab_pauli_sum_free(moonlab_pauli_sum_t* sum) {
    if (!sum) return;
    free(sum->keys);
    free(sum->coeffs);
    free(sum->states);
    free(sum);
}

moonlab_pauli_sum_t* moonlab_pauli_sum_clone(const moonlab_pauli_sum_t* src) {
    if (!src) return NULL;
    moonlab_pauli_sum_t* dst = moonlab_pauli_sum_create(src->num_qubits, src->cap);
    if (!dst) return NULL;
    dst->trunc_l1_bound = src->trunc_l1_bound;
    for (size_t i = 0; i < src->cap; ++i) {
        if (src->states[i] == 1u && cabs(src->coeffs[i]) >= PAULI_ZERO_EPS) {
            if (moonlab_pauli_sum_add(dst, &src->keys[i], src->coeffs[i]) != 0) {
                moonlab_pauli_sum_free(dst);
                return NULL;
            }
        }
    }
    return dst;
}

int moonlab_pauli_sum_add(moonlab_pauli_sum_t* sum, const moonlab_pauli_str_t* p, double _Complex coeff) {
    if (!sum || !p) return -1;
    if (cabs(coeff) < PAULI_ZERO_EPS) return 0;
    pauli_sum_internal_t* isum = (pauli_sum_internal_t*)sum;
    if ((sum->count + isum->tombstones + 1u) * 10u >= sum->cap * 6u) {
        size_t target_cap = ((sum->count + 1u) * 10u >= sum->cap * 6u) ? (sum->cap * 2u) : sum->cap;
        if (sum_rehash(sum, target_cap) != 0) return -1;
    }
    size_t mask = sum->cap - 1u;
    size_t slot = (size_t)(hash_pauli(p) & mask);
    size_t first_tomb = sum->cap;
    size_t step = 0u;
    for (; step < sum->cap && sum->states[slot] != 0u; ++step) {
        if (sum->states[slot] == 1u && pauli_eq(&sum->keys[slot], p)) {
            sum->coeffs[slot] += coeff;
            if (cabs(sum->coeffs[slot]) < PAULI_ZERO_EPS) {
                sum->coeffs[slot] = 0.0;
                sum->states[slot] = 2u;
                sum->count--;
                isum->tombstones++;
            }
            return 0;
        }
        if (sum->states[slot] == 2u && first_tomb == sum->cap) first_tomb = slot;
        slot = (slot + 1u) & mask;
    }
    if (step == sum->cap && first_tomb == sum->cap) {
        if (sum_rehash(sum, sum->cap * 2u) != 0) return -1;
        mask = sum->cap - 1u;
        slot = (size_t)(hash_pauli(p) & mask);
        for (step = 0u; step < sum->cap && sum->states[slot] != 0u; ++step) {
            slot = (slot + 1u) & mask;
        }
        if (step == sum->cap) return -1;
    }
    size_t dst = (first_tomb != sum->cap) ? first_tomb : slot;
    if (sum->states[dst] == 2u && isum->tombstones > 0u) {
        isum->tombstones--;
    }
    sum->keys[dst] = *p;
    sum->coeffs[dst] = coeff;
    sum->states[dst] = 1u;
    sum->count++;
    return 0;
}

double _Complex moonlab_pauli_sum_get(const moonlab_pauli_sum_t* sum, const moonlab_pauli_str_t* p) {
    if (!sum || !p || sum->cap == 0u) return 0.0;
    size_t mask = sum->cap - 1u;
    size_t slot = (size_t)(hash_pauli(p) & mask);
    for (size_t step = 0u; step < sum->cap && sum->states[slot] != 0u; ++step) {
        if (sum->states[slot] == 1u && pauli_eq(&sum->keys[slot], p)) {
            return sum->coeffs[slot];
        }
        slot = (slot + 1u) & mask;
    }
    return 0.0;
}

int moonlab_pauli_sum_scale(moonlab_pauli_sum_t* sum, double _Complex factor) {
    if (!sum) return -1;
    pauli_sum_internal_t* isum = (pauli_sum_internal_t*)sum;
    for (size_t i = 0; i < sum->cap; ++i) {
        if (sum->states[i] == 1u) {
            sum->coeffs[i] *= factor;
            if (cabs(sum->coeffs[i]) < PAULI_ZERO_EPS) {
                sum->coeffs[i] = 0.0;
                sum->states[i] = 2u;
                sum->count--;
                isum->tombstones++;
            }
        }
    }
    return 0;
}

moonlab_pauli_sum_t* moonlab_pauli_sum_mul(const moonlab_pauli_sum_t* a,
                                           const moonlab_pauli_sum_t* b,
                                           double drop_tol) {
    if (!a || !b || a->num_qubits != b->num_qubits) return NULL;
    static const double _Complex phase_tbl[4] = {1.0, 1.0 * I, -1.0, -1.0 * I};
    moonlab_pauli_sum_t* out = moonlab_pauli_sum_create(a->num_qubits, a->count + b->count + 16u);
    if (!out) return NULL;
    for (size_t i = 0; i < a->cap; ++i) {
        if (a->states[i] != 1u) continue;
        for (size_t j = 0; j < b->cap; ++j) {
            if (b->states[j] != 1u) continue;
            moonlab_pauli_str_t prod;
            uint8_t ph = moonlab_pauli_mul(&a->keys[i], &b->keys[j], &prod);
            double _Complex c = a->coeffs[i] * b->coeffs[j] * phase_tbl[ph];
            if (cabs(c) < drop_tol) continue;
            if (moonlab_pauli_sum_add(out, &prod, c) != 0) {
                moonlab_pauli_sum_free(out);
                return NULL;
            }
        }
    }
    return out;
}

double moonlab_pauli_sum_l1_norm(const moonlab_pauli_sum_t* sum) {
    if (!sum) return 0.0;
    double acc = 0.0;
    for (size_t i = 0; i < sum->cap; ++i) {
        if (sum->states[i] == 1u) acc += cabs(sum->coeffs[i]);
    }
    return acc;
}

size_t moonlab_pauli_sum_export(const moonlab_pauli_sum_t* sum,
                                moonlab_pauli_term_t* out_terms,
                                size_t max_terms) {
    if (!sum) return 0u;
    size_t n = 0u;
    for (size_t i = 0; i < sum->cap; ++i) {
        if (sum->states[i] == 1u && cabs(sum->coeffs[i]) >= PAULI_ZERO_EPS) {
            if (out_terms && n < max_terms) {
                out_terms[n].key = sum->keys[i];
                out_terms[n].coeff = sum->coeffs[i];
            }
            n++;
        }
    }
    return n;
}

void moonlab_spd_config_default(moonlab_spd_config_t* cfg) {
    if (!cfg) return;
    cfg->max_weight = 8u;
    cfg->max_terms = 65536u;
    cfg->coeff_threshold = 1e-6;
}

static int spd_replace_table(moonlab_pauli_sum_t* dst, moonlab_pauli_sum_t* src) {
    free(dst->keys);
    free(dst->coeffs);
    free(dst->states);
    dst->keys = src->keys;
    dst->coeffs = src->coeffs;
    dst->states = src->states;
    dst->cap = src->cap;
    dst->count = src->count;
    dst->trunc_l1_bound += src->trunc_l1_bound;
    ((pauli_sum_internal_t*)dst)->tombstones = ((pauli_sum_internal_t*)src)->tombstones;
    free(src);
    return 0;
}

int moonlab_spd_apply_h(moonlab_pauli_sum_t* sum, size_t q) {
    if (!sum || q >= sum->num_qubits) return -1;
    moonlab_pauli_sum_t* next = moonlab_pauli_sum_create(sum->num_qubits, sum->cap);
    if (!next) return -1;
    for (size_t i = 0; i < sum->cap; ++i) {
        if (sum->states[i] != 1u) continue;
        moonlab_pauli_str_t k = sum->keys[i];
        double _Complex c = sum->coeffs[i];
        moonlab_pauli_op_t op = moonlab_pauli_get(&k, q);
        if (op == MOONLAB_P_X) moonlab_pauli_set(&k, q, MOONLAB_P_Z);
        else if (op == MOONLAB_P_Z) moonlab_pauli_set(&k, q, MOONLAB_P_X);
        else if (op == MOONLAB_P_Y) c = -c;
        moonlab_pauli_sum_add(next, &k, c);
    }
    return spd_replace_table(sum, next);
}

static int spd_apply_s_impl(moonlab_pauli_sum_t* sum, size_t q, bool dagger) {
    if (!sum || q >= sum->num_qubits) return -1;
    moonlab_pauli_sum_t* next = moonlab_pauli_sum_create(sum->num_qubits, sum->cap);
    if (!next) return -1;
    /* S^\dagger X S = -Y, S^\dagger Y S = +X; S X S^\dagger = +Y, S Y S^\dagger = -X */
    for (size_t i = 0; i < sum->cap; ++i) {
        if (sum->states[i] != 1u) continue;
        moonlab_pauli_str_t k = sum->keys[i];
        double _Complex c = sum->coeffs[i];
        moonlab_pauli_op_t op = moonlab_pauli_get(&k, q);
        if (op == MOONLAB_P_X) {
            moonlab_pauli_set(&k, q, MOONLAB_P_Y);
            if (!dagger) c = -c;
        } else if (op == MOONLAB_P_Y) {
            moonlab_pauli_set(&k, q, MOONLAB_P_X);
            if (dagger) c = -c;
        }
        moonlab_pauli_sum_add(next, &k, c);
    }
    return spd_replace_table(sum, next);
}

int moonlab_spd_apply_s(moonlab_pauli_sum_t* sum, size_t q) { return spd_apply_s_impl(sum, q, false); }
int moonlab_spd_apply_sdg(moonlab_pauli_sum_t* sum, size_t q) { return spd_apply_s_impl(sum, q, true); }

int moonlab_spd_apply_cnot(moonlab_pauli_sum_t* sum, size_t ctrl, size_t target) {
    if (!sum || ctrl >= sum->num_qubits || target >= sum->num_qubits || ctrl == target) return -1;
    moonlab_pauli_sum_t* next = moonlab_pauli_sum_create(sum->num_qubits, sum->cap);
    if (!next) return -1;
    size_t wc = ctrl >> 6, wt = target >> 6;
    uint64_t mc = 1ULL << (ctrl & 63u), mt = 1ULL << (target & 63u);
    for (size_t i = 0; i < sum->cap; ++i) {
        if (sum->states[i] != 1u) continue;
        moonlab_pauli_str_t k = sum->keys[i];
        double _Complex c = sum->coeffs[i];
        int xc = (k.x[wc] & mc) != 0ULL;
        int zc = (k.z[wc] & mc) != 0ULL;
        int xt = (k.x[wt] & mt) != 0ULL;
        int zt = (k.z[wt] & mt) != 0ULL;
        if (xc && zt && !(zc ^ xt)) c = -c;
        if (xc) k.x[wt] ^= mt;
        if (zt) k.z[wc] ^= mc;
        moonlab_pauli_sum_add(next, &k, c);
    }
    return spd_replace_table(sum, next);
}

int moonlab_spd_apply_cz(moonlab_pauli_sum_t* sum, size_t q0, size_t q1) {
    if (!sum || q0 >= sum->num_qubits || q1 >= sum->num_qubits || q0 == q1) return -1;
    moonlab_pauli_sum_t* next = moonlab_pauli_sum_create(sum->num_qubits, sum->cap);
    if (!next) return -1;
    size_t w0 = q0 >> 6, w1 = q1 >> 6;
    uint64_t m0 = 1ULL << (q0 & 63u), m1 = 1ULL << (q1 & 63u);
    for (size_t i = 0; i < sum->cap; ++i) {
        if (sum->states[i] != 1u) continue;
        moonlab_pauli_str_t k = sum->keys[i];
        double _Complex c = sum->coeffs[i];
        int x0 = (k.x[w0] & m0) != 0ULL;
        int z0 = (k.z[w0] & m0) != 0ULL;
        int x1 = (k.x[w1] & m1) != 0ULL;
        int z1 = (k.z[w1] & m1) != 0ULL;
        if (x0 && x1 && (z0 ^ z1)) c = -c;
        if (x1) k.z[w0] ^= m0;
        if (x0) k.z[w1] ^= m1;
        moonlab_pauli_sum_add(next, &k, c);
    }
    return spd_replace_table(sum, next);
}

typedef struct idx_mag {
    size_t idx;
    double mag;
} idx_mag_t;

static int cmp_idx_mag_desc(const void* a, const void* b) {
    double ma = ((const idx_mag_t*)a)->mag;
    double mb = ((const idx_mag_t*)b)->mag;
    return (ma < mb) ? 1 : ((ma > mb) ? -1 : 0);
}

static int spd_prune(moonlab_pauli_sum_t* sum, const moonlab_spd_config_t* cfg) {
    if (!cfg) return 0;
    pauli_sum_internal_t* isum = (pauli_sum_internal_t*)sum;
    for (size_t i = 0; i < sum->cap; ++i) {
        if (sum->states[i] != 1u) continue;
        double mag = cabs(sum->coeffs[i]);
        bool drop = false;
        if (cfg->coeff_threshold > 0.0 && mag < cfg->coeff_threshold) drop = true;
        if (!drop && cfg->max_weight > 0u && moonlab_pauli_weight(&sum->keys[i]) > cfg->max_weight) drop = true;
        if (drop) {
            sum->trunc_l1_bound += mag;
            sum->coeffs[i] = 0.0;
            sum->states[i] = 2u;
            sum->count--;
            isum->tombstones++;
        }
    }
    if (cfg->max_terms > 0u && sum->count > cfg->max_terms) {
        idx_mag_t* arr = (idx_mag_t*)malloc(sum->count * sizeof(*arr));
        if (!arr) return -1;
        size_t n = 0u;
        for (size_t i = 0; i < sum->cap; ++i) {
            if (sum->states[i] == 1u) {
                arr[n].idx = i;
                arr[n].mag = cabs(sum->coeffs[i]);
                n++;
            }
        }
        qsort(arr, n, sizeof(*arr), cmp_idx_mag_desc);
        for (size_t k = cfg->max_terms; k < n; ++k) {
            size_t slot = arr[k].idx;
            sum->trunc_l1_bound += arr[k].mag;
            sum->coeffs[slot] = 0.0;
            sum->states[slot] = 2u;
            sum->count--;
            isum->tombstones++;
        }
        free(arr);
    }
    return 0;
}

int moonlab_spd_apply_pauli_rot(moonlab_pauli_sum_t* sum,
                                const moonlab_pauli_str_t* generator,
                                double theta,
                                const moonlab_spd_config_t* cfg) {
    if (!sum || !generator) return -1;
    if (fabs(theta) < 1e-15) return 0;
    double cth = cos(theta);
    double sth = sin(theta);
    moonlab_pauli_sum_t* next = moonlab_pauli_sum_create(sum->num_qubits, sum->cap);
    if (!next) return -1;

    for (size_t i = 0; i < sum->cap; ++i) {
        if (sum->states[i] != 1u) continue;
        const moonlab_pauli_str_t* p = &sum->keys[i];
        double _Complex coeff = sum->coeffs[i];
        if (moonlab_pauli_commutes(generator, p)) {
            if (moonlab_pauli_sum_add(next, p, coeff) != 0) { moonlab_pauli_sum_free(next); return -1; }
        } else {
            /* e^{+i theta/2 G} P e^{-i theta/2 G} = cos(theta) P + i sin(theta) G*P */
            if (moonlab_pauli_sum_add(next, p, coeff * cth) != 0) { moonlab_pauli_sum_free(next); return -1; }
            moonlab_pauli_str_t gp;
            uint8_t ph = moonlab_pauli_mul(generator, p, &gp);
            /* ph is 1 (+i) or 3 (-i) since {G, P} = 0 -> i * (+i) = -1, i * (-i) = +1 */
            double sign = (ph == 1u) ? -1.0 : 1.0;
            double _Complex new_c = coeff * (sign * sth);
            if (cfg && cfg->max_weight > 0u && moonlab_pauli_weight(&gp) > cfg->max_weight) {
                next->trunc_l1_bound += cabs(new_c);
            } else {
                if (moonlab_pauli_sum_add(next, &gp, new_c) != 0) { moonlab_pauli_sum_free(next); return -1; }
            }
        }
    }
    spd_replace_table(sum, next);
    return spd_prune(sum, cfg);
}

int moonlab_spd_apply_depolarizing(moonlab_pauli_sum_t* sum, size_t q, double p) {
    if (!sum || q >= sum->num_qubits || p < 0.0 || p > 1.0) return -1;
    pauli_sum_internal_t* isum = (pauli_sum_internal_t*)sum;
    double scale = 1.0 - p;
    for (size_t i = 0; i < sum->cap; ++i) {
        if (sum->states[i] != 1u) continue;
        if (moonlab_pauli_get(&sum->keys[i], q) != MOONLAB_P_I) {
            sum->coeffs[i] *= scale;
            if (cabs(sum->coeffs[i]) < PAULI_ZERO_EPS) {
                sum->coeffs[i] = 0.0;
                sum->states[i] = 2u;
                sum->count--;
                isum->tombstones++;
            }
        }
    }
    return 0;
}

int moonlab_spd_apply_dephasing(moonlab_pauli_sum_t* sum, size_t q, double p) {
    if (!sum || q >= sum->num_qubits || p < 0.0 || p > 1.0) return -1;
    pauli_sum_internal_t* isum = (pauli_sum_internal_t*)sum;
    double scale = 1.0 - 2.0 * p;
    for (size_t i = 0; i < sum->cap; ++i) {
        if (sum->states[i] != 1u) continue;
        moonlab_pauli_op_t op = moonlab_pauli_get(&sum->keys[i], q);
        if (op == MOONLAB_P_X || op == MOONLAB_P_Y) {
            sum->coeffs[i] *= scale;
            if (cabs(sum->coeffs[i]) < PAULI_ZERO_EPS) {
                sum->coeffs[i] = 0.0;
                sum->states[i] = 2u;
                sum->count--;
                isum->tombstones++;
            }
        }
    }
    return 0;
}

int moonlab_spd_apply_amplitude_damping(moonlab_pauli_sum_t* sum, size_t q, double gamma) {
    if (!sum || q >= sum->num_qubits || gamma < 0.0 || gamma > 1.0) return -1;
    double s_xy = sqrt(1.0 - gamma);
    double s_z = 1.0 - gamma;
    moonlab_pauli_sum_t* next = moonlab_pauli_sum_create(sum->num_qubits, sum->cap);
    if (!next) return -1;
    /* Adjoint channel: E^\dagger(X)=sqrt(1-g)X, E^\dagger(Y)=sqrt(1-g)Y, E^\dagger(Z)=(1-g)Z + g*I */
    for (size_t i = 0; i < sum->cap; ++i) {
        if (sum->states[i] != 1u) continue;
        moonlab_pauli_str_t k = sum->keys[i];
        double _Complex c = sum->coeffs[i];
        moonlab_pauli_op_t op = moonlab_pauli_get(&k, q);
        if (op == MOONLAB_P_I) {
            moonlab_pauli_sum_add(next, &k, c);
        } else if (op == MOONLAB_P_X || op == MOONLAB_P_Y) {
            moonlab_pauli_sum_add(next, &k, c * s_xy);
        } else {
            moonlab_pauli_sum_add(next, &k, c * s_z);
            moonlab_pauli_set(&k, q, MOONLAB_P_I);
            moonlab_pauli_sum_add(next, &k, c * gamma);
        }
    }
    return spd_replace_table(sum, next);
}

double moonlab_spd_expect_zero(const moonlab_pauli_sum_t* sum) {
    if (!sum) return 0.0;
    double acc = 0.0;
    for (size_t i = 0; i < sum->cap; ++i) {
        if (sum->states[i] == 1u && moonlab_pauli_is_diagonal(&sum->keys[i])) {
            acc += creal(sum->coeffs[i]);
        }
    }
    return acc;
}

int moonlab_spd_tfim_2d_quench(size_t rows, size_t cols,
                               double J, double h,
                               double dt, size_t trotter_steps,
                               double depol_p,
                               const moonlab_pauli_str_t* observable,
                               const moonlab_spd_config_t* cfg,
                               double* out_expectation,
                               double* out_trunc_bound,
                               size_t* out_final_terms) {
    size_t n = rows * cols;
    if (n == 0u || n > MOONLAB_PAULI_MAX_QUBITS || !observable || !out_expectation) return -1;
    moonlab_pauli_sum_t* obs = moonlab_pauli_sum_create(n, 256u);
    if (!obs) return -1;
    moonlab_pauli_sum_add(obs, observable, 1.0);

    /* Forward Trotter step U_step = [prod_i R_x(-2*h*dt)] * [prod_<i,j> R_zz(-2*J*dt)]
     * In Heisenberg SPD, apply gates in reverse order for each step! */
    for (size_t step = 0; step < trotter_steps; ++step) {
        if (depol_p > 0.0) {
            for (size_t q = 0; q < n; ++q) {
                moonlab_spd_apply_depolarizing(obs, q, depol_p);
            }
        }
        /* Reverse of Rx layer */
        for (size_t q = n; q-- > 0;) {
            moonlab_pauli_str_t gx;
            moonlab_pauli_identity(&gx);
            moonlab_pauli_set(&gx, q, MOONLAB_P_X);
            if (moonlab_spd_apply_pauli_rot(obs, &gx, -2.0 * h * dt, cfg) != 0) {
                moonlab_pauli_sum_free(obs);
                return -1;
            }
        }
        /* Reverse of ZZ interaction layer (horizontal + vertical nearest neighbors) */
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c) {
                size_t u = r * cols + c;
                if (c + 1u < cols) {
                    moonlab_pauli_str_t gzz;
                    moonlab_pauli_identity(&gzz);
                    moonlab_pauli_set(&gzz, u, MOONLAB_P_Z);
                    moonlab_pauli_set(&gzz, u + 1u, MOONLAB_P_Z);
                    if (moonlab_spd_apply_pauli_rot(obs, &gzz, -2.0 * J * dt, cfg) != 0) {
                        moonlab_pauli_sum_free(obs);
                        return -1;
                    }
                }
                if (r + 1u < rows) {
                    moonlab_pauli_str_t gzz;
                    moonlab_pauli_identity(&gzz);
                    moonlab_pauli_set(&gzz, u, MOONLAB_P_Z);
                    moonlab_pauli_set(&gzz, u + cols, MOONLAB_P_Z);
                    if (moonlab_spd_apply_pauli_rot(obs, &gzz, -2.0 * J * dt, cfg) != 0) {
                        moonlab_pauli_sum_free(obs);
                        return -1;
                    }
                }
            }
        }
    }

    *out_expectation = moonlab_spd_expect_zero(obs);
    if (out_trunc_bound) *out_trunc_bound = obs->trunc_l1_bound;
    if (out_final_terms) *out_final_terms = obs->count;
    moonlab_pauli_sum_free(obs);
    return 0;
}
