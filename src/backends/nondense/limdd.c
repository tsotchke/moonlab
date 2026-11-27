/**
 * @file limdd.c
 * @brief K0 Pauli-LIM Decision Diagram (LIMDD) Statevector Backend.
 *
 * Canonical binary decision diagram with complex edge weights and local
 * invertible Pauli isomorphism tags (I, X, Z, Y) on edges, unifying standard
 * QMDD/DDSIM canonical compression with local Pauli equivalence so product,
 * GHZ, W, and Clifford-structured states stay O(N) nodes up to 256+ qubits.
 *
 * Uses an open-addressed hash unique table (O(1) amortized node lookup with
 * load-factor resizing and tombstone cleanup) and a bounded/resizable hash
 * compute table (memoization cache for add, 1Q gates, restrict, flip, and
 * inner products) to eliminate O(V^2) and O(2^n) blowups.
 */

#include "state_backend.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define LIMDD_ZERO_NODE     0u
#define LIMDD_ONE_NODE      1u
#define LIMDD_EPS           1e-13
#define LIMDD_EQ_TOL        1e-12

#define LIMDD_UT_EMPTY      0u
#define LIMDD_UT_TOMBSTONE  1u
#define LIMDD_UT_INIT_CAP   512u

#define LIMDD_CT_INIT_CAP   4096u
#define LIMDD_CT_MAX_CAP    262144u

enum limdd_ct_op {
    LIMDD_CT_NONE     = 0u,
    LIMDD_CT_ADD      = 1u,
    LIMDD_CT_1Q       = 2u,
    LIMDD_CT_RESTRICT = 3u,
    LIMDD_CT_FLIP     = 4u,
    LIMDD_CT_INNER    = 5u
};

/* Local Pauli LIM tag on an edge: P in {I=0, X=1, Z=2, Y=3} applied to the
 * immediate child qubit (and propagated lazily when descending). */
typedef struct limdd_edge {
    uint32_t node;
    double _Complex weight;
    uint8_t lim_pauli; /* 0=I, 1=X (swaps lo/hi), 2=Z (negates hi), 3=Y (i*X*Z) */
} limdd_edge_t;

typedef struct limdd_node {
    uint16_t level;    /* qubit index (n-1 at root down to 0 at bottom) */
    limdd_edge_t lo;
    limdd_edge_t hi;
    double norm_sq;    /* cached subtree norm^2 for O(N) exact Born sampling */
    uint8_t norm_valid;
} limdd_node_t;

typedef struct limdd_ct_entry {
    uint64_t gen;
    uint64_t op_tag;
    uint32_t a_node;
    uint32_t b_node;
    uint16_t lvl;
    uint8_t a_pauli;
    uint8_t b_pauli;
    uint8_t op;
    double _Complex ratio;
    limdd_edge_t res_edge;
    double _Complex res_val;
} limdd_ct_entry_t;

typedef struct limdd_impl {
    size_t n;
    limdd_node_t* nodes;
    size_t node_count;
    size_t node_cap;
    limdd_edge_t root;

    /* Open-addressed hash unique table storing node IDs (>= 2). */
    uint32_t* ut_slots;
    size_t ut_cap;
    size_t ut_count;
    size_t ut_tombstones;

    /* Bounded/resizable direct-mapped compute table (memoization cache). */
    limdd_ct_entry_t* ct_entries;
    size_t ct_cap;
    uint64_t ct_gen;
    uint64_t op_seq;

    /* Adaptive GC threshold to avoid quadratic GC thrashing. */
    size_t gc_threshold;
} limdd_impl_t;

static inline uint64_t mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static uint64_t sm64(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    return mix64(z);
}

static limdd_edge_t edge_zero(void) {
    return (limdd_edge_t){LIMDD_ZERO_NODE, 0.0 + 0.0 * I, 0u};
}

static limdd_edge_t edge_one(double _Complex w) {
    if (cabs(w) < LIMDD_EPS) return edge_zero();
    return (limdd_edge_t){LIMDD_ONE_NODE, w, 0u};
}

/* Compose two single-qubit Pauli tags: (p_outer * p_inner) = phase * p_out. */
static void compose_pauli(uint8_t outer, uint8_t inner, uint8_t* out_p, double _Complex* out_phase) {
    /* Table: I=0, X=1, Z=2, Y=3 (with Y = i*X*Z -> XZ=-iY, ZX=+iY, XY=iZ, YX=-iZ, YZ=iX, ZY=-iX) */
    static const uint8_t prod[4][4] = {
        {0, 1, 2, 3},
        {1, 0, 3, 2},
        {2, 3, 0, 1},
        {3, 2, 1, 0}
    };
    *out_p = prod[outer][inner];
    if (outer == 0 || inner == 0 || outer == inner) { *out_phase = 1.0; return; }
    if ((outer == 1 && inner == 3) || (outer == 3 && inner == 2) || (outer == 2 && inner == 1)) {
        *out_phase = 1.0 * I;
    } else {
        *out_phase = -1.0 * I;
    }
}

static limdd_edge_t edge_scale(limdd_edge_t e, double _Complex s) {
    e.weight *= s;
    if (cabs(e.weight) < LIMDD_EPS || e.node == LIMDD_ZERO_NODE) return edge_zero();
    return e;
}

/* Expand an edge one level, applying its local Pauli LIM tag to lo/hi children. */
static void edge_children(const limdd_impl_t* d, limdd_edge_t e,
                          limdd_edge_t* out_lo, limdd_edge_t* out_hi) {
    if (e.node == LIMDD_ZERO_NODE || cabs(e.weight) < LIMDD_EPS) {
        *out_lo = edge_zero();
        *out_hi = edge_zero();
        return;
    }
    if (e.node == LIMDD_ONE_NODE) {
        *out_lo = e;
        *out_hi = edge_zero();
        return;
    }
    const limdd_node_t* nd = &d->nodes[e.node];
    limdd_edge_t lo = edge_scale(nd->lo, e.weight);
    limdd_edge_t hi = edge_scale(nd->hi, e.weight);
    switch (e.lim_pauli) {
        case 0u: *out_lo = lo; *out_hi = hi; break;
        case 1u: *out_lo = hi; *out_hi = lo; break; /* X swaps lo/hi */
        case 2u: *out_lo = lo; *out_hi = edge_scale(hi, -1.0); break; /* Z negates hi */
        case 3u: *out_lo = edge_scale(hi, -1.0 * I); *out_hi = edge_scale(lo, 1.0 * I); break; /* Y */
        default: *out_lo = lo; *out_hi = hi; break;
    }
}

static bool edge_approx_eq(limdd_edge_t a, limdd_edge_t b) {
    if (a.node == LIMDD_ZERO_NODE && b.node == LIMDD_ZERO_NODE) return true;
    return a.node == b.node && a.lim_pauli == b.lim_pauli && cabs(a.weight - b.weight) < LIMDD_EQ_TOL;
}

/* =========================================================================
 * Open-Addressed Hash Unique Table (O(1) Canonical Node Deduplication)
 * ========================================================================= */

/* Quantize a double onto a 1e-9 grid (1000x coarser than LIMDD_EQ_TOL=1e-12).
 * When a value sits near a half-grid boundary (|frac| > 0.45), also emit the
 * adjacent bucket so two values within 1e-12 are guaranteed to share a probe. */
static void quantize_double_neighbors(double x, int64_t out_q[2], int* out_n) {
    if (fabs(x) < LIMDD_EPS) {
        out_q[0] = 0;
        *out_n = 1;
        return;
    }
    if (fabs(x) < 1e8) {
        double u = x * 1e9;
        double r = floor(u + 0.5);
        int64_t q = (int64_t)r;
        out_q[0] = q;
        double frac = u - r;
        if (frac > 0.45) {
            out_q[1] = q + 1;
            *out_n = 2;
        } else if (frac < -0.45) {
            out_q[1] = q - 1;
            *out_n = 2;
        } else {
            *out_n = 1;
        }
    } else {
        int exp = 0;
        double m = frexp(x, &exp);
        double u = m * 1e9;
        double r = floor(u + 0.5);
        int64_t q = ((int64_t)(exp + 2048) << 40) ^ (int64_t)r;
        out_q[0] = q;
        *out_n = 1;
    }
}

static int64_t quantize_double_primary(double x) {
    int64_t q[2];
    int n = 0;
    quantize_double_neighbors(x, q, &n);
    return q[0];
}

static uint64_t ut_hash_key(uint16_t level,
                            uint32_t lo_node, uint8_t lo_pauli,
                            uint32_t hi_node, uint8_t hi_pauli,
                            int64_t qre, int64_t qim) {
    uint64_t h = (uint64_t)level * 0x9E3779B97F4A7C15ULL;
    h ^= mix64(((uint64_t)lo_node << 8) | lo_pauli);
    h = mix64(h ^ (((uint64_t)hi_node << 8) | hi_pauli));
    h = mix64(h ^ (uint64_t)qre);
    h = mix64(h ^ ((uint64_t)qim * 0xBF58476D1CE4E5B9ULL));
    return h;
}

static void ut_clear(limdd_impl_t* d) {
    if (d->ut_slots && d->ut_cap > 0u) {
        memset(d->ut_slots, 0, d->ut_cap * sizeof(uint32_t));
    }
    d->ut_count = 0u;
    d->ut_tombstones = 0u;
}

static bool ut_insert_raw(uint32_t* slots, size_t cap, const limdd_node_t* nodes,
                          uint32_t id, size_t* count_inout, size_t* tomb_inout) {
    const limdd_node_t* nd = &nodes[id];
    int64_t qre = (nd->hi.node == LIMDD_ZERO_NODE) ? 0 : quantize_double_primary(creal(nd->hi.weight));
    int64_t qim = (nd->hi.node == LIMDD_ZERO_NODE) ? 0 : quantize_double_primary(cimag(nd->hi.weight));
    uint64_t h = ut_hash_key(nd->level,
                             nd->lo.node, nd->lo.lim_pauli,
                             nd->hi.node, nd->hi.lim_pauli,
                             qre, qim);
    size_t mask = cap - 1u;
    size_t idx = (size_t)(h & mask);
    for (size_t probe = 0u; probe < cap; ++probe) {
        uint32_t cur = slots[idx];
        if (cur == LIMDD_UT_EMPTY || cur == LIMDD_UT_TOMBSTONE) {
            if (cur == LIMDD_UT_TOMBSTONE && tomb_inout && *tomb_inout > 0u) {
                (*tomb_inout)--;
            }
            slots[idx] = id;
            if (count_inout) (*count_inout)++;
            return true;
        }
        idx = (idx + 1u) & mask;
    }
    return false;
}

static bool ut_rehash(limdd_impl_t* d, size_t new_cap) {
    uint32_t* ns = (uint32_t*)calloc(new_cap, sizeof(uint32_t));
    if (!ns) return false;
    size_t new_count = 0u;
    size_t new_tomb = 0u;
    for (size_t i = 2u; i < d->node_count; ++i) {
        ut_insert_raw(ns, new_cap, d->nodes, (uint32_t)i, &new_count, &new_tomb);
    }
    free(d->ut_slots);
    d->ut_slots = ns;
    d->ut_cap = new_cap;
    d->ut_count = new_count;
    d->ut_tombstones = 0u;
    return true;
}

static bool ut_rebuild(limdd_impl_t* d) {
    size_t needed = LIMDD_UT_INIT_CAP;
    while (needed < 2u * d->node_count + 64u) needed <<= 1u;
    if (d->ut_cap == needed && d->ut_slots) {
        ut_clear(d);
        for (size_t i = 2u; i < d->node_count; ++i) {
            ut_insert_raw(d->ut_slots, d->ut_cap, d->nodes, (uint32_t)i,
                          &d->ut_count, &d->ut_tombstones);
        }
        return true;
    }
    return ut_rehash(d, needed);
}

static uint32_t ut_lookup(const limdd_impl_t* d, uint16_t level,
                          limdd_edge_t lo, limdd_edge_t hi) {
    if (!d->ut_slots || d->ut_cap == 0u) return LIMDD_UT_EMPTY;
    int64_t qre[2], qim[2];
    int nre = 1, nim = 1;
    if (hi.node == LIMDD_ZERO_NODE) {
        qre[0] = 0;
        qim[0] = 0;
    } else {
        quantize_double_neighbors(creal(hi.weight), qre, &nre);
        quantize_double_neighbors(cimag(hi.weight), qim, &nim);
    }
    size_t mask = d->ut_cap - 1u;
    for (int ir = 0; ir < nre; ++ir) {
        for (int ii = 0; ii < nim; ++ii) {
            uint64_t h = ut_hash_key(level,
                                     lo.node, lo.lim_pauli,
                                     hi.node, hi.lim_pauli,
                                     qre[ir], qim[ii]);
            size_t idx = (size_t)(h & mask);
            for (size_t probe = 0u; probe < d->ut_cap; ++probe) {
                uint32_t slot = d->ut_slots[idx];
                if (slot == LIMDD_UT_EMPTY) break;
                if (slot >= 2u) {
                    const limdd_node_t* nd = &d->nodes[slot];
                    if (nd->level == level &&
                        edge_approx_eq(nd->lo, lo) &&
                        edge_approx_eq(nd->hi, hi)) {
                        return slot;
                    }
                }
                idx = (idx + 1u) & mask;
            }
        }
    }
    return LIMDD_UT_EMPTY;
}

static void ut_insert(limdd_impl_t* d, uint32_t id) {
    if (!d->ut_slots || d->ut_cap == 0u) return;
    if (2u * (d->ut_count + d->ut_tombstones + 1u) > d->ut_cap) {
        size_t next_cap = (2u * (d->ut_count + 1u) > d->ut_cap) ? (d->ut_cap * 2u) : d->ut_cap;
        if (!ut_rehash(d, next_cap)) return;
        return; /* ut_rehash already inserted node id since node_count was incremented */
    }
    ut_insert_raw(d->ut_slots, d->ut_cap, d->nodes, id, &d->ut_count, &d->ut_tombstones);
}

/* =========================================================================
 * Bounded/Resizable Hash Compute Table (Memoization Cache)
 * ========================================================================= */

static void ct_clear(limdd_impl_t* d) {
    d->ct_gen++;
    if (d->ct_gen == 0u) {
        if (d->ct_entries && d->ct_cap > 0u) {
            memset(d->ct_entries, 0, d->ct_cap * sizeof(limdd_ct_entry_t));
        }
        d->ct_gen = 1u;
    }
}

static void ct_maybe_grow(limdd_impl_t* d) {
    if (d->ct_cap >= LIMDD_CT_MAX_CAP) return;
    if (d->node_count * 4u <= d->ct_cap) return;
    size_t new_cap = d->ct_cap ? d->ct_cap * 2u : LIMDD_CT_INIT_CAP;
    if (new_cap > LIMDD_CT_MAX_CAP) new_cap = LIMDD_CT_MAX_CAP;
    limdd_ct_entry_t* ne = (limdd_ct_entry_t*)calloc(new_cap, sizeof(limdd_ct_entry_t));
    if (!ne) return;
    free(d->ct_entries);
    d->ct_entries = ne;
    d->ct_cap = new_cap;
    d->ct_gen = 1u;
}

static inline size_t ct_slot(const limdd_impl_t* d, uint8_t op, uint64_t op_tag,
                             uint32_t a_node, uint8_t a_pauli,
                             uint32_t b_node, uint8_t b_pauli,
                             uint16_t lvl, int64_t qre, int64_t qim) {
    uint64_t h = ((uint64_t)op << 56) ^ ((uint64_t)lvl << 40) ^ op_tag;
    h = mix64(h ^ (((uint64_t)a_node << 8) | a_pauli));
    h = mix64(h ^ (((uint64_t)b_node << 8) | b_pauli));
    if (op == LIMDD_CT_ADD) {
        h = mix64(h ^ (uint64_t)qre);
        h = mix64(h ^ ((uint64_t)qim * 0x9E3779B97F4A7C15ULL));
    }
    return (size_t)(h & (d->ct_cap - 1u));
}

/* =========================================================================
 * Canonical Node Construction & Recursive Operations
 * ========================================================================= */

/* Canonicalize (level, lo, hi) with weight normalization + LIM canonicalization + unique table lookup. */
static limdd_edge_t make_node(limdd_impl_t* d, uint16_t level, limdd_edge_t lo, limdd_edge_t hi) {
    if (cabs(lo.weight) < LIMDD_EPS) lo = edge_zero();
    if (cabs(hi.weight) < LIMDD_EPS) hi = edge_zero();
    if (lo.node == LIMDD_ZERO_NODE && hi.node == LIMDD_ZERO_NODE) return edge_zero();

    /* LIM canonicalization: prefer non-zero lo branch via X-tag when lo==0,
     * and normalize weight by first non-zero branch's weight. */
    uint8_t lim_tag = 0u;
    double _Complex norm_w;
    if (lo.node == LIMDD_ZERO_NODE) {
        lim_tag = 1u; /* X swaps (hi, 0) back to (0, hi) */
        lo = hi;
        hi = edge_zero();
    }
    norm_w = lo.weight;
    lo.weight = 1.0 + 0.0 * I;
    if (hi.node != LIMDD_ZERO_NODE) {
        hi.weight /= norm_w;
        /* Canonicalize sign via Z-tag if hi.weight is real negative and lo/hi match structurally. */
        if (creal(hi.weight) < -LIMDD_EPS && fabs(cimag(hi.weight)) < LIMDD_EPS &&
            lo.node == hi.node && lo.lim_pauli == hi.lim_pauli && fabs(creal(hi.weight) + 1.0) < 1e-12) {
            hi.weight = 1.0 + 0.0 * I;
            uint8_t np = 0; double _Complex ph = 1.0;
            compose_pauli(lim_tag, 2u, &np, &ph);
            lim_tag = np;
            norm_w *= ph;
        }
    }

    /* O(1) hash unique-table deduplication. */
    uint32_t existing = ut_lookup(d, level, lo, hi);
    if (existing >= 2u) {
        return (limdd_edge_t){existing, norm_w, lim_tag};
    }

    if (d->node_count == d->node_cap) {
        size_t nc = d->node_cap ? d->node_cap * 2u : 256u;
        limdd_node_t* nn = (limdd_node_t*)realloc(d->nodes, nc * sizeof(limdd_node_t));
        if (!nn) return edge_zero();
        d->nodes = nn;
        d->node_cap = nc;
    }
    uint32_t id = (uint32_t)d->node_count++;
    d->nodes[id].level = level;
    d->nodes[id].lo = lo;
    d->nodes[id].hi = hi;
    d->nodes[id].norm_sq = 0.0;
    d->nodes[id].norm_valid = 0u;
    ut_insert(d, id);
    return (limdd_edge_t){id, norm_w, lim_tag};
}

/* Linear combination a + b at qubit level `lvl` (memoized). */
static limdd_edge_t limdd_add(limdd_impl_t* d, limdd_edge_t a, limdd_edge_t b, int lvl) {
    if (a.node == LIMDD_ZERO_NODE || cabs(a.weight) < LIMDD_EPS) return b;
    if (b.node == LIMDD_ZERO_NODE || cabs(b.weight) < LIMDD_EPS) return a;
    if (a.node == b.node && a.lim_pauli == b.lim_pauli) {
        a.weight += b.weight;
        if (cabs(a.weight) < LIMDD_EPS) return edge_zero();
        return a;
    }
    if (lvl < 0) return edge_one(a.weight + b.weight);

    /* Commutativity canonicalization: order by (node, lim_pauli). */
    if (a.node > b.node || (a.node == b.node && a.lim_pauli > b.lim_pauli)) {
        limdd_edge_t tmp = a; a = b; b = tmp;
    }

    double _Complex scale = a.weight;
    double _Complex ratio = b.weight / scale;
    limdd_edge_t a_u = {a.node, 1.0 + 0.0 * I, a.lim_pauli};
    limdd_edge_t b_u = {b.node, ratio, b.lim_pauli};

    int64_t qre = quantize_double_primary(creal(ratio));
    int64_t qim = quantize_double_primary(cimag(ratio));
    size_t slot = 0u;
    if (d->ct_entries && d->ct_cap > 0u) {
        slot = ct_slot(d, LIMDD_CT_ADD, 0u,
                       a_u.node, a_u.lim_pauli,
                       b_u.node, b_u.lim_pauli,
                       (uint16_t)lvl, qre, qim);
        const limdd_ct_entry_t* ce = &d->ct_entries[slot];
        if (ce->gen == d->ct_gen && ce->op == LIMDD_CT_ADD &&
            ce->lvl == (uint16_t)lvl &&
            ce->a_node == a_u.node && ce->a_pauli == a_u.lim_pauli &&
            ce->b_node == b_u.node && ce->b_pauli == b_u.lim_pauli &&
            cabs(ce->ratio - ratio) < 1e-13) {
            return edge_scale(ce->res_edge, scale);
        }
    }

    limdd_edge_t alo, ahi, blo, bhi;
    edge_children(d, a_u, &alo, &ahi);
    edge_children(d, b_u, &blo, &bhi);
    limdd_edge_t nlo = limdd_add(d, alo, blo, lvl - 1);
    limdd_edge_t nhi = limdd_add(d, ahi, bhi, lvl - 1);
    limdd_edge_t res = make_node(d, (uint16_t)lvl, nlo, nhi);

    if (d->ct_entries && d->ct_cap > 0u) {
        limdd_ct_entry_t* ce = &d->ct_entries[slot];
        ce->gen = d->ct_gen;
        ce->op = LIMDD_CT_ADD;
        ce->op_tag = 0u;
        ce->lvl = (uint16_t)lvl;
        ce->a_node = a_u.node;
        ce->a_pauli = a_u.lim_pauli;
        ce->b_node = b_u.node;
        ce->b_pauli = b_u.lim_pauli;
        ce->ratio = ratio;
        ce->res_edge = res;
    }

    return edge_scale(res, scale);
}

static limdd_edge_t limdd_apply_1q_rec(
    limdd_impl_t* d, limdd_edge_t e, int lvl, size_t target,
    double _Complex u00, double _Complex u01,
    double _Complex u10, double _Complex u11,
    uint64_t op_tag) {
    if (e.node == LIMDD_ZERO_NODE || cabs(e.weight) < LIMDD_EPS) return edge_zero();

    double _Complex scale = e.weight;
    limdd_edge_t e_u = {e.node, 1.0 + 0.0 * I, e.lim_pauli};

    size_t slot = 0u;
    if (d->ct_entries && d->ct_cap > 0u) {
        slot = ct_slot(d, LIMDD_CT_1Q, op_tag,
                       e_u.node, e_u.lim_pauli, 0u, 0u,
                       (uint16_t)lvl, 0, 0);
        const limdd_ct_entry_t* ce = &d->ct_entries[slot];
        if (ce->gen == d->ct_gen && ce->op == LIMDD_CT_1Q &&
            ce->op_tag == op_tag && ce->lvl == (uint16_t)lvl &&
            ce->a_node == e_u.node && ce->a_pauli == e_u.lim_pauli) {
            return edge_scale(ce->res_edge, scale);
        }
    }

    limdd_edge_t lo, hi;
    edge_children(d, e_u, &lo, &hi);
    limdd_edge_t res;
    if ((size_t)lvl == target) {
        limdd_edge_t nlo = limdd_add(d, edge_scale(lo, u00), edge_scale(hi, u01), lvl - 1);
        limdd_edge_t nhi = limdd_add(d, edge_scale(lo, u10), edge_scale(hi, u11), lvl - 1);
        res = make_node(d, (uint16_t)lvl, nlo, nhi);
    } else {
        limdd_edge_t nlo = limdd_apply_1q_rec(d, lo, lvl - 1, target, u00, u01, u10, u11, op_tag);
        limdd_edge_t nhi = limdd_apply_1q_rec(d, hi, lvl - 1, target, u00, u01, u10, u11, op_tag);
        res = make_node(d, (uint16_t)lvl, nlo, nhi);
    }

    if (d->ct_entries && d->ct_cap > 0u) {
        limdd_ct_entry_t* ce = &d->ct_entries[slot];
        ce->gen = d->ct_gen;
        ce->op = LIMDD_CT_1Q;
        ce->op_tag = op_tag;
        ce->lvl = (uint16_t)lvl;
        ce->a_node = e_u.node;
        ce->a_pauli = e_u.lim_pauli;
        ce->b_node = 0u;
        ce->b_pauli = 0u;
        ce->res_edge = res;
    }

    return edge_scale(res, scale);
}

/* Extract sub-edge conditioned on qubit `q == val` (memoized). */
static limdd_edge_t limdd_restrict(limdd_impl_t* d, limdd_edge_t e, int lvl, size_t q, int val) {
    if (e.node == LIMDD_ZERO_NODE || cabs(e.weight) < LIMDD_EPS) return edge_zero();
    if (lvl < 0) return e;

    double _Complex scale = e.weight;
    limdd_edge_t e_u = {e.node, 1.0 + 0.0 * I, e.lim_pauli};
    uint64_t op_tag = ((uint64_t)q << 1) | (uint64_t)(val ? 1u : 0u);

    size_t slot = 0u;
    if (d->ct_entries && d->ct_cap > 0u) {
        slot = ct_slot(d, LIMDD_CT_RESTRICT, op_tag,
                       e_u.node, e_u.lim_pauli, 0u, 0u,
                       (uint16_t)lvl, 0, 0);
        const limdd_ct_entry_t* ce = &d->ct_entries[slot];
        if (ce->gen == d->ct_gen && ce->op == LIMDD_CT_RESTRICT &&
            ce->op_tag == op_tag && ce->lvl == (uint16_t)lvl &&
            ce->a_node == e_u.node && ce->a_pauli == e_u.lim_pauli) {
            return edge_scale(ce->res_edge, scale);
        }
    }

    limdd_edge_t lo, hi;
    edge_children(d, e_u, &lo, &hi);
    limdd_edge_t res;
    if ((size_t)lvl == q) {
        res = val ? make_node(d, (uint16_t)lvl, edge_zero(), hi)
                  : make_node(d, (uint16_t)lvl, lo, edge_zero());
    } else {
        res = make_node(d, (uint16_t)lvl,
                        limdd_restrict(d, lo, lvl - 1, q, val),
                        limdd_restrict(d, hi, lvl - 1, q, val));
    }

    if (d->ct_entries && d->ct_cap > 0u) {
        limdd_ct_entry_t* ce = &d->ct_entries[slot];
        ce->gen = d->ct_gen;
        ce->op = LIMDD_CT_RESTRICT;
        ce->op_tag = op_tag;
        ce->lvl = (uint16_t)lvl;
        ce->a_node = e_u.node;
        ce->a_pauli = e_u.lim_pauli;
        ce->b_node = 0u;
        ce->b_pauli = 0u;
        ce->res_edge = res;
    }

    return edge_scale(res, scale);
}

static limdd_edge_t limdd_flip_qubit(limdd_impl_t* d, limdd_edge_t e, int lvl, size_t q) {
    if (e.node == LIMDD_ZERO_NODE || cabs(e.weight) < LIMDD_EPS) return edge_zero();
    if ((size_t)lvl == q) {
        uint8_t np = 0; double _Complex ph = 1.0;
        compose_pauli(1u, e.lim_pauli, &np, &ph);
        e.lim_pauli = np;
        e.weight *= ph;
        return e;
    }

    double _Complex scale = e.weight;
    limdd_edge_t e_u = {e.node, 1.0 + 0.0 * I, e.lim_pauli};
    uint64_t op_tag = (uint64_t)q;

    size_t slot = 0u;
    if (d->ct_entries && d->ct_cap > 0u) {
        slot = ct_slot(d, LIMDD_CT_FLIP, op_tag,
                       e_u.node, e_u.lim_pauli, 0u, 0u,
                       (uint16_t)lvl, 0, 0);
        const limdd_ct_entry_t* ce = &d->ct_entries[slot];
        if (ce->gen == d->ct_gen && ce->op == LIMDD_CT_FLIP &&
            ce->op_tag == op_tag && ce->lvl == (uint16_t)lvl &&
            ce->a_node == e_u.node && ce->a_pauli == e_u.lim_pauli) {
            return edge_scale(ce->res_edge, scale);
        }
    }

    limdd_edge_t lo, hi;
    edge_children(d, e_u, &lo, &hi);
    limdd_edge_t res = make_node(d, (uint16_t)lvl,
                                 limdd_flip_qubit(d, lo, lvl - 1, q),
                                 limdd_flip_qubit(d, hi, lvl - 1, q));

    if (d->ct_entries && d->ct_cap > 0u) {
        limdd_ct_entry_t* ce = &d->ct_entries[slot];
        ce->gen = d->ct_gen;
        ce->op = LIMDD_CT_FLIP;
        ce->op_tag = op_tag;
        ce->lvl = (uint16_t)lvl;
        ce->a_node = e_u.node;
        ce->a_pauli = e_u.lim_pauli;
        ce->b_node = 0u;
        ce->b_pauli = 0u;
        ce->res_edge = res;
    }

    return edge_scale(res, scale);
}

static limdd_edge_t limdd_set_basis_rec(limdd_impl_t* d, const moonlab_bitvec_t* b, int lvl) {
    if (lvl < 0) return edge_one(1.0 + 0.0 * I);
    limdd_edge_t child = limdd_set_basis_rec(d, b, lvl - 1);
    int bit = moonlab_bitvec_get(b, (size_t)lvl);
    return bit ? make_node(d, (uint16_t)lvl, edge_zero(), child)
               : make_node(d, (uint16_t)lvl, child, edge_zero());
}

static double limdd_edge_norm_sq(limdd_impl_t* d, limdd_edge_t e) {
    if (e.node == LIMDD_ZERO_NODE || cabs(e.weight) < LIMDD_EPS) return 0.0;
    double w2 = creal(e.weight) * creal(e.weight) + cimag(e.weight) * cimag(e.weight);
    if (e.node == LIMDD_ONE_NODE) return w2;
    limdd_node_t* nd = &d->nodes[e.node];
    if (!nd->norm_valid) {
        /* Local Pauli tags are unitary, so subtree norm^2 is invariant under lim_pauli! */
        nd->norm_sq = limdd_edge_norm_sq(d, nd->lo) + limdd_edge_norm_sq(d, nd->hi);
        nd->norm_valid = 1u;
    }
    return w2 * nd->norm_sq;
}

static void limdd_destroy(void* impl) {
    limdd_impl_t* d = (limdd_impl_t*)impl;
    if (!d) return;
    free(d->ut_slots);
    free(d->ct_entries);
    free(d->nodes);
    free(d);
}

static void* limdd_clone(const void* impl) {
    const limdd_impl_t* d = (const limdd_impl_t*)impl;
    limdd_impl_t* c = (limdd_impl_t*)calloc(1, sizeof(limdd_impl_t));
    if (!c) return NULL;
    *c = *d;
    c->nodes = (limdd_node_t*)malloc(d->node_cap * sizeof(limdd_node_t));
    c->ut_slots = (uint32_t*)malloc(d->ut_cap * sizeof(uint32_t));
    c->ct_entries = (limdd_ct_entry_t*)calloc(d->ct_cap, sizeof(limdd_ct_entry_t));
    if (!c->nodes || !c->ut_slots || !c->ct_entries) {
        free(c->nodes);
        free(c->ut_slots);
        free(c->ct_entries);
        free(c);
        return NULL;
    }
    memcpy(c->nodes, d->nodes, d->node_count * sizeof(limdd_node_t));
    memcpy(c->ut_slots, d->ut_slots, d->ut_cap * sizeof(uint32_t));
    c->ct_gen = 1u;
    return c;
}

static moonlab_nd_status_t limdd_set_basis(void* impl, const moonlab_bitvec_t* basis) {
    limdd_impl_t* d = (limdd_impl_t*)impl;
    d->node_count = 2u;
    ut_clear(d);
    ct_clear(d);
    d->root = limdd_set_basis_rec(d, basis, (int)d->n - 1);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t limdd_get_amplitude(void* impl, const moonlab_bitvec_t* basis, double _Complex* out) {
    const limdd_impl_t* d = (const limdd_impl_t*)impl;
    limdd_edge_t cur = d->root;
    for (int lvl = (int)d->n - 1; lvl >= 0; --lvl) {
        if (cur.node == LIMDD_ZERO_NODE || cabs(cur.weight) < LIMDD_EPS) {
            *out = 0.0;
            return MOONLAB_ND_OK;
        }
        limdd_edge_t lo, hi;
        edge_children(d, cur, &lo, &hi);
        cur = moonlab_bitvec_get(basis, (size_t)lvl) ? hi : lo;
    }
    *out = (cur.node == LIMDD_ONE_NODE) ? cur.weight : 0.0;
    return MOONLAB_ND_OK;
}

static void limdd_mark_rec(const limdd_impl_t* d, uint32_t node, uint8_t* mark) {
    if (node < 2u || node >= d->node_count || mark[node]) return;
    mark[node] = 1u;
    limdd_mark_rec(d, d->nodes[node].lo.node, mark);
    limdd_mark_rec(d, d->nodes[node].hi.node, mark);
}

static size_t limdd_count_reachable(const limdd_impl_t* d) {
    uint8_t* mark = (uint8_t*)calloc(d->node_count, 1u);
    if (!mark) return d->node_count;
    limdd_mark_rec(d, d->root.node, mark);
    size_t cnt = 2u;
    for (size_t i = 2u; i < d->node_count; ++i) cnt += mark[i];
    free(mark);
    return cnt;
}

static void limdd_gc(limdd_impl_t* d) {
    if (d->node_count <= 2u) return;
    uint8_t* mark = (uint8_t*)calloc(d->node_count, 1u);
    uint32_t* remap = (uint32_t*)calloc(d->node_count, sizeof(uint32_t));
    if (!mark || !remap) { free(mark); free(remap); return; }
    limdd_mark_rec(d, d->root.node, mark);
    remap[0] = 0u;
    remap[1] = 1u;
    uint32_t next_id = 2u;
    for (size_t i = 2u; i < d->node_count; ++i) {
        if (mark[i]) remap[i] = next_id++;
    }
    if (next_id != d->node_count) {
        for (size_t i = 2u; i < d->node_count; ++i) {
            if (!mark[i]) continue;
            limdd_node_t nd = d->nodes[i];
            nd.lo.node = remap[nd.lo.node];
            nd.hi.node = remap[nd.hi.node];
            d->nodes[remap[i]] = nd;
        }
        d->root.node = remap[d->root.node];
        d->node_count = next_id;
        ut_rebuild(d);
        ct_clear(d);
    }
    ct_maybe_grow(d);
    size_t min_thresh = 4u * d->n + 256u;
    size_t next_thresh = d->node_count * 2u;
    d->gc_threshold = (next_thresh > min_thresh) ? next_thresh : min_thresh;
    free(mark);
    free(remap);
}

static moonlab_nd_status_t limdd_apply_1q(
    void* impl, size_t q,
    double _Complex u00, double _Complex u01,
    double _Complex u10, double _Complex u11) {
    limdd_impl_t* d = (limdd_impl_t*)impl;
    if (q >= d->n) return MOONLAB_ND_ERR_QUBIT;
    uint64_t op_tag = ++d->op_seq;
    d->root = limdd_apply_1q_rec(d, d->root, (int)d->n - 1, q, u00, u01, u10, u11, op_tag);
    if (d->node_count > d->gc_threshold) limdd_gc(d);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t limdd_apply_2q(
    void* impl, size_t q0, size_t q1, const double _Complex u4[16]) {
    limdd_impl_t* d = (limdd_impl_t*)impl;
    if (q0 >= d->n || q1 >= d->n || q0 == q1) return MOONLAB_ND_ERR_QUBIT;
    int top = (int)d->n - 1;
    /* Partition state into 4 orthogonal sectors on (q0, q1). */
    limdd_edge_t sec[4];
    for (int b0 = 0; b0 < 2; ++b0) {
        limdd_edge_t r0 = limdd_restrict(d, d->root, top, q0, b0);
        for (int b1 = 0; b1 < 2; ++b1) {
            sec[(b0 << 1) | b1] = limdd_restrict(d, r0, top, q1, b1);
        }
    }
    limdd_edge_t acc = edge_zero();
    for (size_t row = 0; row < 4u; ++row) {
        int dst0 = (int)((row >> 1) & 1u);
        int dst1 = (int)(row & 1u);
        for (size_t col = 0; col < 4u; ++col) {
            double _Complex coeff = u4[row * 4u + col];
            if (cabs(coeff) < LIMDD_EPS || sec[col].node == LIMDD_ZERO_NODE) continue;
            int src0 = (int)((col >> 1) & 1u);
            int src1 = (int)(col & 1u);
            limdd_edge_t term = edge_scale(sec[col], coeff);
            if (src0 != dst0) term = limdd_flip_qubit(d, term, top, q0);
            if (src1 != dst1) term = limdd_flip_qubit(d, term, top, q1);
            acc = limdd_add(d, acc, term, top);
        }
    }
    d->root = acc;
    if (d->node_count > d->gc_threshold) limdd_gc(d);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t limdd_apply_mcx(
    void* impl, const size_t* ctrls, size_t n_ctrls, size_t target) {
    limdd_impl_t* d = (limdd_impl_t*)impl;
    if (target >= d->n) return MOONLAB_ND_ERR_QUBIT;
    int top = (int)d->n - 1;
    limdd_edge_t active = d->root;
    for (size_t c = 0; c < n_ctrls; ++c) {
        if (ctrls[c] >= d->n || ctrls[c] == target) return MOONLAB_ND_ERR_QUBIT;
        active = limdd_restrict(d, active, top, ctrls[c], 1);
    }
    if (active.node == LIMDD_ZERO_NODE) return MOONLAB_ND_OK;
    limdd_edge_t flipped = limdd_flip_qubit(d, active, top, target);
    limdd_edge_t delta = limdd_add(d, flipped, edge_scale(active, -1.0), top);
    d->root = limdd_add(d, d->root, delta, top);
    if (d->node_count > d->gc_threshold) limdd_gc(d);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t limdd_flush(void* impl) {
    limdd_gc((limdd_impl_t*)impl);
    return MOONLAB_ND_OK;
}

/* Memoized inner product <bra | ket> factoring out edge weights for O(|V1|*|V2|). */
static double _Complex limdd_inner_rec(limdd_impl_t* d, limdd_edge_t bra, limdd_edge_t ket, int lvl) {
    if (bra.node == LIMDD_ZERO_NODE || ket.node == LIMDD_ZERO_NODE) return 0.0;
    if (cabs(bra.weight) < LIMDD_EPS || cabs(ket.weight) < LIMDD_EPS) return 0.0;
    if (lvl < 0) return conj(bra.weight) * ket.weight;

    double _Complex scale = conj(bra.weight) * ket.weight;
    if (bra.node == ket.node && bra.lim_pauli == ket.lim_pauli) {
        limdd_edge_t unit_e = {bra.node, 1.0 + 0.0 * I, bra.lim_pauli};
        return scale * limdd_edge_norm_sq(d, unit_e);
    }

    limdd_edge_t bra_u = {bra.node, 1.0 + 0.0 * I, bra.lim_pauli};
    limdd_edge_t ket_u = {ket.node, 1.0 + 0.0 * I, ket.lim_pauli};

    size_t slot = 0u;
    if (d->ct_entries && d->ct_cap > 0u) {
        slot = ct_slot(d, LIMDD_CT_INNER, 0u,
                       bra_u.node, bra_u.lim_pauli,
                       ket_u.node, ket_u.lim_pauli,
                       (uint16_t)lvl, 0, 0);
        const limdd_ct_entry_t* ce = &d->ct_entries[slot];
        if (ce->gen == d->ct_gen && ce->op == LIMDD_CT_INNER &&
            ce->lvl == (uint16_t)lvl &&
            ce->a_node == bra_u.node && ce->a_pauli == bra_u.lim_pauli &&
            ce->b_node == ket_u.node && ce->b_pauli == ket_u.lim_pauli) {
            return scale * ce->res_val;
        }
    }

    limdd_edge_t blo, bhi, klo, khi;
    edge_children(d, bra_u, &blo, &bhi);
    edge_children(d, ket_u, &klo, &khi);
    double _Complex val = limdd_inner_rec(d, blo, klo, lvl - 1)
                        + limdd_inner_rec(d, bhi, khi, lvl - 1);

    if (d->ct_entries && d->ct_cap > 0u) {
        limdd_ct_entry_t* ce = &d->ct_entries[slot];
        ce->gen = d->ct_gen;
        ce->op = LIMDD_CT_INNER;
        ce->op_tag = 0u;
        ce->lvl = (uint16_t)lvl;
        ce->a_node = bra_u.node;
        ce->a_pauli = bra_u.lim_pauli;
        ce->b_node = ket_u.node;
        ce->b_pauli = ket_u.lim_pauli;
        ce->res_val = val;
    }

    return scale * val;
}

static moonlab_nd_status_t limdd_expectation_pauli(
    void* impl, const moonlab_nd_pauli_t* ops,
    const size_t* qubits, size_t n_ops, double* out_val) {
    limdd_impl_t* d = (limdd_impl_t*)impl;
    limdd_edge_t orig = d->root;
    limdd_edge_t pket = orig;
    int top = (int)d->n - 1;
    for (size_t i = 0; i < n_ops; ++i) {
        if (qubits[i] >= d->n) return MOONLAB_ND_ERR_QUBIT;
        uint64_t op_tag = ++d->op_seq;
        switch (ops[i]) {
            case MOONLAB_ND_PAULI_I: break;
            case MOONLAB_ND_PAULI_X: pket = limdd_apply_1q_rec(d, pket, top, qubits[i], 0, 1, 1, 0, op_tag); break;
            case MOONLAB_ND_PAULI_Y: pket = limdd_apply_1q_rec(d, pket, top, qubits[i], 0, -I, I, 0, op_tag); break;
            case MOONLAB_ND_PAULI_Z: pket = limdd_apply_1q_rec(d, pket, top, qubits[i], 1, 0, 0, -1, op_tag); break;
        }
    }
    *out_val = creal(limdd_inner_rec(d, orig, pket, top));
    if (d->node_count > d->gc_threshold) limdd_gc(d);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t limdd_norm_sq(void* impl, double* out_norm_sq) {
    limdd_impl_t* d = (limdd_impl_t*)impl;
    *out_norm_sq = limdd_edge_norm_sq(d, d->root);
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t limdd_sample(
    void* impl, size_t num_shots, uint64_t seed, moonlab_bitvec_t* out_shots) {
    limdd_impl_t* d = (limdd_impl_t*)impl;
    double total = limdd_edge_norm_sq(d, d->root);
    if (total <= 0.0) return MOONLAB_ND_ERR_INVALID;
    uint64_t rng = seed ? seed : 0x517CC1B727220A95ULL;
    for (size_t s = 0; s < num_shots; ++s) {
        moonlab_bitvec_t b;
        moonlab_bitvec_zero(&b);
        limdd_edge_t cur = d->root;
        for (int lvl = (int)d->n - 1; lvl >= 0; --lvl) {
            limdd_edge_t lo, hi;
            edge_children(d, cur, &lo, &hi);
            double p0 = limdd_edge_norm_sq(d, lo);
            double p1 = limdd_edge_norm_sq(d, hi);
            double u = ((double)(sm64(&rng) >> 11) * (1.0 / 9007199254740992.0)) * (p0 + p1);
            if (u < p0) {
                cur = lo;
            } else {
                moonlab_bitvec_set(&b, (size_t)lvl, 1);
                cur = hi;
            }
        }
        out_shots[s] = b;
    }
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t limdd_telemetry(void* impl, moonlab_nd_telemetry_t* out) {
    limdd_impl_t* d = (limdd_impl_t*)impl;
    memset(out, 0, sizeof(*out));
    out->active_rep = MOONLAB_STATE_REP_LIMDD;
    out->num_qubits = d->n;
    out->active_entries = limdd_count_reachable(d);
    out->memory_bytes = d->node_cap * sizeof(limdd_node_t)
                      + d->ut_cap * sizeof(uint32_t)
                      + d->ct_cap * sizeof(limdd_ct_entry_t);
    return MOONLAB_ND_OK;
}

typedef struct export_buf {
    moonlab_bitvec_t* keys;
    double _Complex* vals;
    size_t len;
    size_t cap;
    bool oom;
} export_buf_t;

static void limdd_export_rec(const limdd_impl_t* d, limdd_edge_t e, int lvl,
                             moonlab_bitvec_t cur_key, export_buf_t* buf) {
    if (buf->oom || e.node == LIMDD_ZERO_NODE || cabs(e.weight) < LIMDD_EPS) return;
    if (lvl < 0) {
        if (buf->len == buf->cap) {
            size_t nc = buf->cap ? buf->cap * 2u : 64u;
            moonlab_bitvec_t* nk = (moonlab_bitvec_t*)realloc(buf->keys, nc * sizeof(moonlab_bitvec_t));
            double _Complex* nv = (double _Complex*)realloc(buf->vals, nc * sizeof(double _Complex));
            if (!nk || !nv) {
                if (nk) buf->keys = nk;
                if (nv) buf->vals = nv;
                buf->oom = true;
                return;
            }
            buf->keys = nk; buf->vals = nv; buf->cap = nc;
        }
        buf->keys[buf->len] = cur_key;
        buf->vals[buf->len] = e.weight;
        buf->len++;
        return;
    }
    limdd_edge_t lo, hi;
    edge_children(d, e, &lo, &hi);
    moonlab_bitvec_set(&cur_key, (size_t)lvl, 0);
    limdd_export_rec(d, lo, lvl - 1, cur_key, buf);
    moonlab_bitvec_set(&cur_key, (size_t)lvl, 1);
    limdd_export_rec(d, hi, lvl - 1, cur_key, buf);
}

static moonlab_nd_status_t limdd_export(
    void* impl, moonlab_bitvec_t** out_keys, double _Complex** out_vals, size_t* out_nnz) {
    const limdd_impl_t* d = (const limdd_impl_t*)impl;
    export_buf_t buf = {NULL, NULL, 0, 0, false};
    moonlab_bitvec_t k;
    moonlab_bitvec_zero(&k);
    limdd_export_rec(d, d->root, (int)d->n - 1, k, &buf);
    if (buf.oom) { free(buf.keys); free(buf.vals); return MOONLAB_ND_ERR_OOM; }
    *out_keys = buf.keys;
    *out_vals = buf.vals;
    *out_nnz = buf.len;
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t limdd_import(
    void* impl, const moonlab_bitvec_t* keys, const double _Complex* vals, size_t nnz) {
    limdd_impl_t* d = (limdd_impl_t*)impl;
    d->node_count = 2u;
    ut_clear(d);
    ct_clear(d);
    limdd_edge_t acc = edge_zero();
    int top = (int)d->n - 1;
    for (size_t i = 0; i < nnz; ++i) {
        if (cabs(vals[i]) < LIMDD_EPS) continue;
        limdd_edge_t b = edge_scale(limdd_set_basis_rec(d, &keys[i], top), vals[i]);
        acc = limdd_add(d, acc, b, top);
    }
    d->root = acc;
    return MOONLAB_ND_OK;
}

static const moonlab_nd_vtable_t g_limdd_vt = {
    .rep = MOONLAB_STATE_REP_LIMDD,
    .destroy = limdd_destroy,
    .clone = limdd_clone,
    .set_basis = limdd_set_basis,
    .get_amplitude = limdd_get_amplitude,
    .apply_1q = limdd_apply_1q,
    .apply_2q = limdd_apply_2q,
    .apply_mcx = limdd_apply_mcx,
    .flush = limdd_flush,
    .expectation_pauli = limdd_expectation_pauli,
    .norm_sq = limdd_norm_sq,
    .sample = limdd_sample,
    .telemetry = limdd_telemetry,
    .export_sparse = limdd_export,
    .import_sparse = limdd_import,
};

void* moonlab_nd_limdd_create_impl(size_t n, const moonlab_nd_config_t* cfg, const moonlab_nd_vtable_t** vt) {
    (void)cfg;
    if (n == 0 || n > MOONLAB_ND_MAX_QUBITS) return NULL;
    limdd_impl_t* d = (limdd_impl_t*)calloc(1, sizeof(limdd_impl_t));
    if (!d) return NULL;
    d->n = n;
    d->node_cap = 256u;
    d->nodes = (limdd_node_t*)calloc(d->node_cap, sizeof(limdd_node_t));
    d->ut_cap = LIMDD_UT_INIT_CAP;
    d->ut_slots = (uint32_t*)calloc(d->ut_cap, sizeof(uint32_t));
    d->ct_cap = LIMDD_CT_INIT_CAP;
    d->ct_entries = (limdd_ct_entry_t*)calloc(d->ct_cap, sizeof(limdd_ct_entry_t));
    if (!d->nodes || !d->ut_slots || !d->ct_entries) {
        free(d->nodes);
        free(d->ut_slots);
        free(d->ct_entries);
        free(d);
        return NULL;
    }
    d->node_count = 2u; /* 0 = ZERO terminal, 1 = ONE terminal */
    d->ct_gen = 1u;
    d->op_seq = 0u;
    d->gc_threshold = 4u * n + 256u;
    if (d->gc_threshold < 512u) d->gc_threshold = 512u;

    moonlab_bitvec_t zero;
    moonlab_bitvec_zero(&zero);
    d->root = limdd_set_basis_rec(d, &zero, (int)n - 1);
    *vt = &g_limdd_vt;
    return d;
}
