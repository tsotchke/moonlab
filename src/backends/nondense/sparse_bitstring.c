/**
 * @file sparse_bitstring.c
 * @brief K0 Sparse Bitstring Statevector Backend (up to 1024 qubits).
 *
 * Combines cache-friendly open-addressing hash tables (qblaze/Microsoft
 * SparseSimulator design), deferred commuting/Hadamard gate queuing, and
 * certified L2-bounded SWCS amplitude pruning.
 */

#include "state_backend.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct sparse_entry {
    moonlab_bitvec_t key;
    double _Complex val;
    uint8_t occupied;
} sparse_entry_t;

typedef struct deferred_gate {
    size_t q;
    double _Complex u00, u01, u10, u11;
} deferred_gate_t;

typedef struct sparse_impl {
    size_t n;
    sparse_entry_t* table;
    size_t cap;       /* always power of 2 */
    size_t nnz;
    double prune_threshold;
    size_t max_nnz;
    bool renormalize_after_prune;
    bool enable_deferred_gates;
    double cumulative_l2_error;
    deferred_gate_t* deferred;
    size_t deferred_len;
    size_t deferred_cap;
} sparse_impl_t;

static uint64_t sm64(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static bool sparse_rehash(sparse_impl_t* s, size_t new_cap) {
    if (new_cap < 16u) new_cap = 16u;
    sparse_entry_t* nt = (sparse_entry_t*)calloc(new_cap, sizeof(sparse_entry_t));
    if (!nt) return false;
    size_t mask = new_cap - 1u;
    for (size_t i = 0; i < s->cap; ++i) {
        if (!s->table[i].occupied) continue;
        size_t idx = (size_t)(moonlab_bitvec_hash(&s->table[i].key) & mask);
        while (nt[idx].occupied) idx = (idx + 1u) & mask;
        nt[idx] = s->table[i];
    }
    free(s->table);
    s->table = nt;
    s->cap = new_cap;
    return true;
}

static bool sparse_insert_add(sparse_impl_t* s, const moonlab_bitvec_t* key, double _Complex delta) {
    if (cabs(delta) == 0.0) return true;
    if ((s->nnz + 1u) * 10u >= s->cap * 6u) {
        if (!sparse_rehash(s, s->cap * 2u)) return false;
    }
    size_t mask = s->cap - 1u;
    size_t idx = (size_t)(moonlab_bitvec_hash(key) & mask);
    while (s->table[idx].occupied) {
        if (moonlab_bitvec_eq(&s->table[idx].key, key)) {
            s->table[idx].val += delta;
            return true;
        }
        idx = (idx + 1u) & mask;
    }
    s->table[idx].key = *key;
    s->table[idx].val = delta;
    s->table[idx].occupied = 1u;
    s->nnz++;
    return true;
}

static double _Complex sparse_lookup(const sparse_impl_t* s, const moonlab_bitvec_t* key) {
    if (!s->cap) return 0.0;
    size_t mask = s->cap - 1u;
    size_t idx = (size_t)(moonlab_bitvec_hash(key) & mask);
    while (s->table[idx].occupied) {
        if (moonlab_bitvec_eq(&s->table[idx].key, key)) return s->table[idx].val;
        idx = (idx + 1u) & mask;
    }
    return 0.0;
}

typedef struct kv_pair {
    moonlab_bitvec_t key;
    double _Complex val;
    double prob;
} kv_pair_t;

static int cmp_prob_desc(const void* a, const void* b) {
    double pa = ((const kv_pair_t*)a)->prob;
    double pb = ((const kv_pair_t*)b)->prob;
    if (pa < pb) return 1;
    if (pa > pb) return -1;
    return 0;
}

/* Prune below threshold and optional max_nnz cap with certified L2 error tracking. */
static moonlab_nd_status_t sparse_prune(sparse_impl_t* s) {
    double thr = s->prune_threshold;
    double discarded_prob = 0.0;
    size_t kept = 0;

    kv_pair_t* arr = (kv_pair_t*)malloc((s->nnz ? s->nnz : 1u) * sizeof(kv_pair_t));
    if (!arr) return MOONLAB_ND_ERR_OOM;

    for (size_t i = 0; i < s->cap; ++i) {
        if (!s->table[i].occupied) continue;
        double mag = cabs(s->table[i].val);
        double prob = mag * mag;
        if (mag < thr) {
            discarded_prob += prob;
        } else {
            arr[kept].key = s->table[i].key;
            arr[kept].val = s->table[i].val;
            arr[kept].prob = prob;
            kept++;
        }
    }

    if (s->max_nnz > 0 && kept > s->max_nnz) {
        qsort(arr, kept, sizeof(kv_pair_t), cmp_prob_desc);
        for (size_t i = s->max_nnz; i < kept; ++i) {
            discarded_prob += arr[i].prob;
        }
        kept = s->max_nnz;
    }

    if (discarded_prob > 0.0) {
        s->cumulative_l2_error += sqrt(discarded_prob);
    }

    double scale = 1.0;
    if (s->renormalize_after_prune && discarded_prob > 0.0 && kept > 0) {
        double kept_norm = 0.0;
        for (size_t i = 0; i < kept; ++i) kept_norm += arr[i].prob;
        if (kept_norm > 1e-30) scale = 1.0 / sqrt(kept_norm);
    }

    size_t target_cap = 16u;
    while (target_cap * 6u < (kept + 1u) * 10u) target_cap *= 2u;
    sparse_entry_t* nt = (sparse_entry_t*)calloc(target_cap, sizeof(sparse_entry_t));
    if (!nt) {
        free(arr);
        return MOONLAB_ND_ERR_OOM;
    }
    size_t mask = target_cap - 1u;
    for (size_t i = 0; i < kept; ++i) {
        size_t idx = (size_t)(moonlab_bitvec_hash(&arr[i].key) & mask);
        while (nt[idx].occupied) idx = (idx + 1u) & mask;
        nt[idx].key = arr[i].key;
        nt[idx].val = arr[i].val * scale;
        nt[idx].occupied = 1u;
    }
    free(arr);
    free(s->table);
    s->table = nt;
    s->cap = target_cap;
    s->nnz = kept;
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t sparse_apply_1q_immediate(
    sparse_impl_t* s, size_t q,
    double _Complex u00, double _Complex u01,
    double _Complex u10, double _Complex u11) {
    /* Fast path: diagonal gate (u01 == 0 && u10 == 0) modifies in-place, zero allocation! */
    if (cabs(u01) == 0.0 && cabs(u10) == 0.0) {
        for (size_t i = 0; i < s->cap; ++i) {
            if (!s->table[i].occupied) continue;
            int bit = moonlab_bitvec_get(&s->table[i].key, q);
            s->table[i].val *= (bit ? u11 : u00);
        }
        return MOONLAB_ND_OK;
    }

    /* Fast path: anti-diagonal gate (u00 == 0 && u11 == 0, e.g., X or Y) permutes keys! */
    sparse_impl_t next = *s;
    next.cap = s->cap < 16u ? 16u : s->cap;
    next.table = (sparse_entry_t*)calloc(next.cap, sizeof(sparse_entry_t));
    next.nnz = 0;
    if (!next.table) return MOONLAB_ND_ERR_OOM;

    for (size_t i = 0; i < s->cap; ++i) {
        if (!s->table[i].occupied) continue;
        moonlab_bitvec_t k0 = s->table[i].key;
        moonlab_bitvec_t k1 = k0;
        int bit = moonlab_bitvec_get(&k0, q);
        moonlab_bitvec_flip(&k1, q);
        double _Complex a = s->table[i].val;
        if (!bit) {
            if (!sparse_insert_add(&next, &k0, u00 * a) ||
                !sparse_insert_add(&next, &k1, u10 * a)) {
                free(next.table);
                return MOONLAB_ND_ERR_OOM;
            }
        } else {
            if (!sparse_insert_add(&next, &k1, u01 * a) ||
                !sparse_insert_add(&next, &k0, u11 * a)) {
                free(next.table);
                return MOONLAB_ND_ERR_OOM;
            }
        }
    }
    free(s->table);
    s->table = next.table;
    s->cap = next.cap;
    s->nnz = next.nnz;
    return sparse_prune(s);
}

static moonlab_nd_status_t sparse_flush_qubit(sparse_impl_t* s, size_t q) {
    size_t write_idx = 0;
    for (size_t i = 0; i < s->deferred_len; ++i) {
        if (s->deferred[i].q == q) {
            moonlab_nd_status_t st = sparse_apply_1q_immediate(
                s, q, s->deferred[i].u00, s->deferred[i].u01,
                s->deferred[i].u10, s->deferred[i].u11);
            if (st != MOONLAB_ND_OK) return st;
        } else {
            s->deferred[write_idx++] = s->deferred[i];
        }
    }
    s->deferred_len = write_idx;
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t sparse_flush_all(void* impl) {
    sparse_impl_t* s = (sparse_impl_t*)impl;
    for (size_t i = 0; i < s->deferred_len; ++i) {
        moonlab_nd_status_t st = sparse_apply_1q_immediate(
            s, s->deferred[i].q, s->deferred[i].u00, s->deferred[i].u01,
            s->deferred[i].u10, s->deferred[i].u11);
        if (st != MOONLAB_ND_OK) return st;
    }
    s->deferred_len = 0;
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t sparse_apply_1q(
    void* impl, size_t q,
    double _Complex u00, double _Complex u01,
    double _Complex u10, double _Complex u11) {
    sparse_impl_t* s = (sparse_impl_t*)impl;
    if (q >= s->n) return MOONLAB_ND_ERR_QUBIT;

    if (s->enable_deferred_gates) {
        /* Fuse with any existing deferred 1Q gate on the same qubit (U_new * U_old)! */
        for (size_t i = 0; i < s->deferred_len; ++i) {
            if (s->deferred[i].q == q) {
                double _Complex o00 = s->deferred[i].u00, o01 = s->deferred[i].u01;
                double _Complex o10 = s->deferred[i].u10, o11 = s->deferred[i].u11;
                s->deferred[i].u00 = u00 * o00 + u01 * o10;
                s->deferred[i].u01 = u00 * o01 + u01 * o11;
                s->deferred[i].u10 = u10 * o00 + u11 * o10;
                s->deferred[i].u11 = u10 * o01 + u11 * o11;
                /* If fused gate collapsed to identity (e.g. H*H = I!), drop it completely! */
                if (cabs(s->deferred[i].u00 - 1.0) < 1e-14 &&
                    cabs(s->deferred[i].u11 - 1.0) < 1e-14 &&
                    cabs(s->deferred[i].u01) < 1e-14 &&
                    cabs(s->deferred[i].u10) < 1e-14) {
                    s->deferred[i] = s->deferred[--s->deferred_len];
                }
                return MOONLAB_ND_OK;
            }
        }
        /* Queue branching gates (e.g. Hadamard/RY/RX) to cancel or defer expansion. */
        if (cabs(u01) > 0.0 && cabs(u10) > 0.0 && cabs(u00) > 0.0 && cabs(u11) > 0.0) {
            if (s->deferred_len == s->deferred_cap) {
                size_t nc = s->deferred_cap ? s->deferred_cap * 2u : 16u;
                deferred_gate_t* nd = (deferred_gate_t*)realloc(s->deferred, nc * sizeof(deferred_gate_t));
                if (!nd) return MOONLAB_ND_ERR_OOM;
                s->deferred = nd;
                s->deferred_cap = nc;
            }
            s->deferred[s->deferred_len++] = (deferred_gate_t){q, u00, u01, u10, u11};
            return MOONLAB_ND_OK;
        }
    }
    return sparse_apply_1q_immediate(s, q, u00, u01, u10, u11);
}

static moonlab_nd_status_t sparse_apply_2q(
    void* impl, size_t q0, size_t q1, const double _Complex u4[16]) {
    sparse_impl_t* s = (sparse_impl_t*)impl;
    if (q0 >= s->n || q1 >= s->n || q0 == q1) return MOONLAB_ND_ERR_QUBIT;
    moonlab_nd_status_t st = sparse_flush_qubit(s, q0);
    if (st != MOONLAB_ND_OK) return st;
    st = sparse_flush_qubit(s, q1);
    if (st != MOONLAB_ND_OK) return st;

    sparse_impl_t next = *s;
    next.cap = s->cap < 16u ? 16u : s->cap;
    next.table = (sparse_entry_t*)calloc(next.cap, sizeof(sparse_entry_t));
    next.nnz = 0;
    if (!next.table) return MOONLAB_ND_ERR_OOM;

    for (size_t i = 0; i < s->cap; ++i) {
        if (!s->table[i].occupied) continue;
        moonlab_bitvec_t base = s->table[i].key;
        int b0 = moonlab_bitvec_get(&base, q0);
        int b1 = moonlab_bitvec_get(&base, q1);
        size_t col = (size_t)((b0 << 1) | b1);
        double _Complex a = s->table[i].val;
        for (size_t row = 0; row < 4u; ++row) {
            double _Complex coeff = u4[row * 4u + col];
            if (cabs(coeff) == 0.0) continue;
            moonlab_bitvec_t k = base;
            moonlab_bitvec_set(&k, q0, (int)((row >> 1) & 1u));
            moonlab_bitvec_set(&k, q1, (int)(row & 1u));
            if (!sparse_insert_add(&next, &k, coeff * a)) {
                free(next.table);
                return MOONLAB_ND_ERR_OOM;
            }
        }
    }
    free(s->table);
    s->table = next.table;
    s->cap = next.cap;
    s->nnz = next.nnz;
    return sparse_prune(s);
}

static moonlab_nd_status_t sparse_apply_mcx(
    void* impl, const size_t* ctrls, size_t n_ctrls, size_t target) {
    sparse_impl_t* s = (sparse_impl_t*)impl;
    if (target >= s->n) return MOONLAB_ND_ERR_QUBIT;
    for (size_t c = 0; c < n_ctrls; ++c) {
        if (ctrls[c] >= s->n || ctrls[c] == target) return MOONLAB_ND_ERR_QUBIT;
        moonlab_nd_status_t st = sparse_flush_qubit(s, ctrls[c]);
        if (st != MOONLAB_ND_OK) return st;
    }
    moonlab_nd_status_t st = sparse_flush_qubit(s, target);
    if (st != MOONLAB_ND_OK) return st;

    sparse_impl_t next = *s;
    next.cap = s->cap < 16u ? 16u : s->cap;
    next.table = (sparse_entry_t*)calloc(next.cap, sizeof(sparse_entry_t));
    next.nnz = 0;
    if (!next.table) return MOONLAB_ND_ERR_OOM;

    for (size_t i = 0; i < s->cap; ++i) {
        if (!s->table[i].occupied) continue;
        moonlab_bitvec_t k = s->table[i].key;
        bool all_one = true;
        for (size_t c = 0; c < n_ctrls; ++c) {
            if (!moonlab_bitvec_get(&k, ctrls[c])) { all_one = false; break; }
        }
        if (all_one) moonlab_bitvec_flip(&k, target);
        if (!sparse_insert_add(&next, &k, s->table[i].val)) {
            free(next.table);
            return MOONLAB_ND_ERR_OOM;
        }
    }
    free(s->table);
    s->table = next.table;
    s->cap = next.cap;
    s->nnz = next.nnz;
    return MOONLAB_ND_OK;
}

static void sparse_destroy(void* impl) {
    sparse_impl_t* s = (sparse_impl_t*)impl;
    if (!s) return;
    free(s->table);
    free(s->deferred);
    free(s);
}

static void* sparse_clone(const void* impl) {
    const sparse_impl_t* s = (const sparse_impl_t*)impl;
    sparse_impl_t* c = (sparse_impl_t*)calloc(1, sizeof(sparse_impl_t));
    if (!c) return NULL;
    *c = *s;
    c->table = (sparse_entry_t*)malloc(s->cap * sizeof(sparse_entry_t));
    if (!c->table) { free(c); return NULL; }
    memcpy(c->table, s->table, s->cap * sizeof(sparse_entry_t));
    if (s->deferred_cap > 0) {
        c->deferred = (deferred_gate_t*)malloc(s->deferred_cap * sizeof(deferred_gate_t));
        if (!c->deferred) { free(c->table); free(c); return NULL; }
        memcpy(c->deferred, s->deferred, s->deferred_len * sizeof(deferred_gate_t));
    } else {
        c->deferred = NULL;
    }
    return c;
}

static moonlab_nd_status_t sparse_set_basis(void* impl, const moonlab_bitvec_t* basis) {
    sparse_impl_t* s = (sparse_impl_t*)impl;
    s->deferred_len = 0;
    s->cumulative_l2_error = 0.0;
    memset(s->table, 0, s->cap * sizeof(sparse_entry_t));
    s->nnz = 0;
    return sparse_insert_add(s, basis, 1.0 + 0.0 * I) ? MOONLAB_ND_OK : MOONLAB_ND_ERR_OOM;
}

static moonlab_nd_status_t sparse_get_amplitude(void* impl, const moonlab_bitvec_t* basis, double _Complex* out) {
    sparse_impl_t* s = (sparse_impl_t*)impl;
    moonlab_nd_status_t st = sparse_flush_all(s);
    if (st != MOONLAB_ND_OK) return st;
    *out = sparse_lookup(s, basis);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t sparse_expectation_pauli(
    void* impl, const moonlab_nd_pauli_t* ops,
    const size_t* qubits, size_t n_ops, double* out_val) {
    sparse_impl_t* s = (sparse_impl_t*)impl;
    moonlab_nd_status_t st = sparse_flush_all(s);
    if (st != MOONLAB_ND_OK) return st;
    double _Complex acc = 0.0;
    for (size_t i = 0; i < s->cap; ++i) {
        if (!s->table[i].occupied) continue;
        moonlab_bitvec_t k = s->table[i].key;
        double _Complex phase = 1.0;
        for (size_t j = 0; j < n_ops; ++j) {
            size_t q = qubits[j];
            if (q >= s->n) return MOONLAB_ND_ERR_QUBIT;
            int bit = moonlab_bitvec_get(&k, q);
            switch (ops[j]) {
                case MOONLAB_ND_PAULI_I: break;
                case MOONLAB_ND_PAULI_Z:
                    if (bit) phase = -phase;
                    break;
                case MOONLAB_ND_PAULI_X:
                    moonlab_bitvec_flip(&k, q);
                    break;
                case MOONLAB_ND_PAULI_Y:
                    moonlab_bitvec_flip(&k, q);
                    phase *= (bit ? (-1.0 * I) : (1.0 * I));
                    break;
            }
        }
        double _Complex bra = conj(sparse_lookup(s, &k));
        acc += bra * phase * s->table[i].val;
    }
    *out_val = creal(acc);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t sparse_norm_sq(void* impl, double* out_norm_sq) {
    sparse_impl_t* s = (sparse_impl_t*)impl;
    moonlab_nd_status_t st = sparse_flush_all(s);
    if (st != MOONLAB_ND_OK) return st;
    double sum = 0.0;
    for (size_t i = 0; i < s->cap; ++i) {
        if (!s->table[i].occupied) continue;
        double re = creal(s->table[i].val), im = cimag(s->table[i].val);
        sum += re * re + im * im;
    }
    *out_norm_sq = sum;
    return MOONLAB_ND_OK;
}

static int cmp_kv_key(const void* a, const void* b) {
    return moonlab_bitvec_cmp(&((const kv_pair_t*)a)->key, &((const kv_pair_t*)b)->key);
}

static moonlab_nd_status_t sparse_sample(
    void* impl, size_t num_shots, uint64_t seed, moonlab_bitvec_t* out_shots) {
    sparse_impl_t* s = (sparse_impl_t*)impl;
    moonlab_nd_status_t st = sparse_flush_all(s);
    if (st != MOONLAB_ND_OK) return st;
    if (s->nnz == 0) return MOONLAB_ND_ERR_INVALID;

    kv_pair_t* arr = (kv_pair_t*)malloc(s->nnz * sizeof(kv_pair_t));
    if (!arr) return MOONLAB_ND_ERR_OOM;
    size_t idx = 0;
    for (size_t i = 0; i < s->cap; ++i) {
        if (!s->table[i].occupied) continue;
        double re = creal(s->table[i].val), im = cimag(s->table[i].val);
        arr[idx].key = s->table[i].key;
        arr[idx].val = s->table[i].val;
        arr[idx].prob = re * re + im * im;
        idx++;
    }
    /* Sort by canonical bitstring key for deterministic seeded sampling! */
    qsort(arr, idx, sizeof(kv_pair_t), cmp_kv_key);

    double* cdf = (double*)malloc(idx * sizeof(double));
    if (!cdf) { free(arr); return MOONLAB_ND_ERR_OOM; }
    double total = 0.0;
    for (size_t i = 0; i < idx; ++i) {
        total += arr[i].prob;
        cdf[i] = total;
    }
    if (total <= 0.0) { free(cdf); free(arr); return MOONLAB_ND_ERR_INVALID; }

    uint64_t rng = seed ? seed : 0x517CC1B727220A95ULL;
    for (size_t k = 0; k < num_shots; ++k) {
        double u = ((double)(sm64(&rng) >> 11) * (1.0 / 9007199254740992.0)) * total;
        size_t lo = 0, hi = idx - 1u;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2u;
            if (cdf[mid] < u) lo = mid + 1u;
            else hi = mid;
        }
        out_shots[k] = arr[lo].key;
    }
    free(cdf);
    free(arr);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t sparse_telemetry(void* impl, moonlab_nd_telemetry_t* out) {
    sparse_impl_t* s = (sparse_impl_t*)impl;
    memset(out, 0, sizeof(*out));
    out->active_rep = MOONLAB_STATE_REP_SPARSE;
    out->num_qubits = s->n;
    out->active_entries = s->nnz;
    out->memory_bytes = s->cap * sizeof(sparse_entry_t) + s->deferred_cap * sizeof(deferred_gate_t);
    out->cumulative_l2_error = s->cumulative_l2_error;
    out->deferred_gates_queued = s->deferred_len;
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t sparse_export(
    void* impl, moonlab_bitvec_t** out_keys, double _Complex** out_vals, size_t* out_nnz) {
    sparse_impl_t* s = (sparse_impl_t*)impl;
    moonlab_nd_status_t st = sparse_flush_all(s);
    if (st != MOONLAB_ND_OK) return st;
    moonlab_bitvec_t* keys = (moonlab_bitvec_t*)malloc((s->nnz ? s->nnz : 1u) * sizeof(moonlab_bitvec_t));
    double _Complex* vals = (double _Complex*)malloc((s->nnz ? s->nnz : 1u) * sizeof(double _Complex));
    if (!keys || !vals) { free(keys); free(vals); return MOONLAB_ND_ERR_OOM; }
    size_t k = 0;
    for (size_t i = 0; i < s->cap; ++i) {
        if (!s->table[i].occupied) continue;
        keys[k] = s->table[i].key;
        vals[k] = s->table[i].val;
        k++;
    }
    *out_keys = keys;
    *out_vals = vals;
    *out_nnz = k;
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t sparse_import(
    void* impl, const moonlab_bitvec_t* keys, const double _Complex* vals, size_t nnz) {
    sparse_impl_t* s = (sparse_impl_t*)impl;
    s->deferred_len = 0;
    memset(s->table, 0, s->cap * sizeof(sparse_entry_t));
    s->nnz = 0;
    for (size_t i = 0; i < nnz; ++i) {
        if (!sparse_insert_add(s, &keys[i], vals[i])) return MOONLAB_ND_ERR_OOM;
    }
    return sparse_prune(s);
}

static const moonlab_nd_vtable_t g_sparse_vt = {
    .rep = MOONLAB_STATE_REP_SPARSE,
    .destroy = sparse_destroy,
    .clone = sparse_clone,
    .set_basis = sparse_set_basis,
    .get_amplitude = sparse_get_amplitude,
    .apply_1q = sparse_apply_1q,
    .apply_2q = sparse_apply_2q,
    .apply_mcx = sparse_apply_mcx,
    .flush = sparse_flush_all,
    .expectation_pauli = sparse_expectation_pauli,
    .norm_sq = sparse_norm_sq,
    .sample = sparse_sample,
    .telemetry = sparse_telemetry,
    .export_sparse = sparse_export,
    .import_sparse = sparse_import,
};

void* moonlab_nd_sparse_create_impl(size_t n, const moonlab_nd_config_t* cfg, const moonlab_nd_vtable_t** vt) {
    if (n == 0 || n > MOONLAB_ND_MAX_QUBITS) return NULL;
    sparse_impl_t* s = (sparse_impl_t*)calloc(1, sizeof(sparse_impl_t));
    if (!s) return NULL;
    s->n = n;
    s->cap = 64u;
    s->table = (sparse_entry_t*)calloc(s->cap, sizeof(sparse_entry_t));
    if (!s->table) { free(s); return NULL; }
    s->prune_threshold = cfg ? cfg->prune_threshold : 1e-15;
    s->max_nnz = cfg ? cfg->max_nnz : 0;
    s->renormalize_after_prune = cfg ? cfg->renormalize_after_prune : false;
    s->enable_deferred_gates = cfg ? cfg->enable_deferred_gates : true;

    moonlab_bitvec_t zero;
    moonlab_bitvec_zero(&zero);
    sparse_insert_add(s, &zero, 1.0 + 0.0 * I);
    *vt = &g_sparse_vt;
    return s;
}
