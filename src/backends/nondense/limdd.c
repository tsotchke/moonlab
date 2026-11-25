/**
 * @file limdd.c
 * @brief K0 Pauli-LIM Decision Diagram (LIMDD) Statevector Backend.
 *
 * Canonical binary decision diagram with complex edge weights and local
 * invertible Pauli isomorphism tags (I, X, Z, Y) on edges, unifying standard
 * QMDD/DDSIM canonical compression with local Pauli equivalence so product,
 * GHZ, W, and Clifford-structured states stay O(N) nodes up to 256+ qubits.
 */

#include "state_backend.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define LIMDD_ZERO_NODE  0u
#define LIMDD_ONE_NODE   1u
#define LIMDD_EPS        1e-13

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

typedef struct limdd_impl {
    size_t n;
    limdd_node_t* nodes;
    size_t node_count;
    size_t node_cap;
    limdd_edge_t root;
} limdd_impl_t;

static uint64_t sm64(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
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
    return a.node == b.node && a.lim_pauli == b.lim_pauli && cabs(a.weight - b.weight) < 1e-12;
}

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

    /* Deduplicate against existing nodes at same level (linear scan bounded by table size). */
    for (size_t i = 2u; i < d->node_count; ++i) {
        if (d->nodes[i].level == level &&
            edge_approx_eq(d->nodes[i].lo, lo) &&
            edge_approx_eq(d->nodes[i].hi, hi)) {
            return (limdd_edge_t){(uint32_t)i, norm_w, lim_tag};
        }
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
    return (limdd_edge_t){id, norm_w, lim_tag};
}

/* Linear combination a + b at qubit level `lvl`. */
static limdd_edge_t limdd_add(limdd_impl_t* d, limdd_edge_t a, limdd_edge_t b, int lvl) {
    if (a.node == LIMDD_ZERO_NODE || cabs(a.weight) < LIMDD_EPS) return b;
    if (b.node == LIMDD_ZERO_NODE || cabs(b.weight) < LIMDD_EPS) return a;
    if (a.node == b.node && a.lim_pauli == b.lim_pauli) {
        return edge_scale(a, 1.0 + b.weight / a.weight);
    }
    if (lvl < 0) return edge_one(a.weight + b.weight);
    limdd_edge_t alo, ahi, blo, bhi;
    edge_children(d, a, &alo, &ahi);
    edge_children(d, b, &blo, &bhi);
    limdd_edge_t nlo = limdd_add(d, alo, blo, lvl - 1);
    limdd_edge_t nhi = limdd_add(d, ahi, bhi, lvl - 1);
    return make_node(d, (uint16_t)lvl, nlo, nhi);
}

static limdd_edge_t limdd_apply_1q_rec(
    limdd_impl_t* d, limdd_edge_t e, int lvl, size_t target,
    double _Complex u00, double _Complex u01,
    double _Complex u10, double _Complex u11) {
    if (e.node == LIMDD_ZERO_NODE || cabs(e.weight) < LIMDD_EPS) return edge_zero();
    limdd_edge_t lo, hi;
    edge_children(d, e, &lo, &hi);
    if ((size_t)lvl == target) {
        limdd_edge_t nlo = limdd_add(d, edge_scale(lo, u00), edge_scale(hi, u01), lvl - 1);
        limdd_edge_t nhi = limdd_add(d, edge_scale(lo, u10), edge_scale(hi, u11), lvl - 1);
        return make_node(d, (uint16_t)lvl, nlo, nhi);
    }
    limdd_edge_t nlo = limdd_apply_1q_rec(d, lo, lvl - 1, target, u00, u01, u10, u11);
    limdd_edge_t nhi = limdd_apply_1q_rec(d, hi, lvl - 1, target, u00, u01, u10, u11);
    return make_node(d, (uint16_t)lvl, nlo, nhi);
}

/* Extract the 4 sub-edges conditioned on (q_hi, q_lo) for an arbitrary 2Q gate. */
static limdd_edge_t limdd_restrict(limdd_impl_t* d, limdd_edge_t e, int lvl, size_t q, int val) {
    if (e.node == LIMDD_ZERO_NODE || cabs(e.weight) < LIMDD_EPS) return edge_zero();
    if (lvl < 0) return e;
    limdd_edge_t lo, hi;
    edge_children(d, e, &lo, &hi);
    if ((size_t)lvl == q) {
        return val ? make_node(d, (uint16_t)lvl, edge_zero(), hi)
                   : make_node(d, (uint16_t)lvl, lo, edge_zero());
    }
    return make_node(d, (uint16_t)lvl,
                     limdd_restrict(d, lo, lvl - 1, q, val),
                     limdd_restrict(d, hi, lvl - 1, q, val));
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
    limdd_edge_t lo, hi;
    edge_children(d, e, &lo, &hi);
    return make_node(d, (uint16_t)lvl,
                     limdd_flip_qubit(d, lo, lvl - 1, q),
                     limdd_flip_qubit(d, hi, lvl - 1, q));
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
    free(d->nodes);
    free(d);
}

static void* limdd_clone(const void* impl) {
    const limdd_impl_t* d = (const limdd_impl_t*)impl;
    limdd_impl_t* c = (limdd_impl_t*)malloc(sizeof(limdd_impl_t));
    if (!c) return NULL;
    *c = *d;
    c->nodes = (limdd_node_t*)malloc(d->node_cap * sizeof(limdd_node_t));
    if (!c->nodes) { free(c); return NULL; }
    memcpy(c->nodes, d->nodes, d->node_count * sizeof(limdd_node_t));
    return c;
}

static moonlab_nd_status_t limdd_set_basis(void* impl, const moonlab_bitvec_t* basis) {
    limdd_impl_t* d = (limdd_impl_t*)impl;
    d->node_count = 2u;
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
    if (next_id == d->node_count) { free(mark); free(remap); return; }
    for (size_t i = 2u; i < d->node_count; ++i) {
        if (!mark[i]) continue;
        limdd_node_t nd = d->nodes[i];
        nd.lo.node = remap[nd.lo.node];
        nd.hi.node = remap[nd.hi.node];
        d->nodes[remap[i]] = nd;
    }
    d->root.node = remap[d->root.node];
    d->node_count = next_id;
    free(mark);
    free(remap);
}

static moonlab_nd_status_t limdd_apply_1q(
    void* impl, size_t q,
    double _Complex u00, double _Complex u01,
    double _Complex u10, double _Complex u11) {
    limdd_impl_t* d = (limdd_impl_t*)impl;
    if (q >= d->n) return MOONLAB_ND_ERR_QUBIT;
    d->root = limdd_apply_1q_rec(d, d->root, (int)d->n - 1, q, u00, u01, u10, u11);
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
    if (d->node_count > 4u * d->n + 256u) limdd_gc(d);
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
    return MOONLAB_ND_OK;
}

static moonlab_nd_status_t limdd_flush(void* impl) {
    limdd_gc((limdd_impl_t*)impl);
    return MOONLAB_ND_OK;
}

static double _Complex limdd_inner_rec(const limdd_impl_t* d, limdd_edge_t bra, limdd_edge_t ket, int lvl) {
    if (bra.node == LIMDD_ZERO_NODE || ket.node == LIMDD_ZERO_NODE) return 0.0;
    if (lvl < 0) return conj(bra.weight) * ket.weight;
    limdd_edge_t blo, bhi, klo, khi;
    edge_children(d, bra, &blo, &bhi);
    edge_children(d, ket, &klo, &khi);
    return limdd_inner_rec(d, blo, klo, lvl - 1) + limdd_inner_rec(d, bhi, khi, lvl - 1);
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
        switch (ops[i]) {
            case MOONLAB_ND_PAULI_I: break;
            case MOONLAB_ND_PAULI_X: pket = limdd_apply_1q_rec(d, pket, top, qubits[i], 0, 1, 1, 0); break;
            case MOONLAB_ND_PAULI_Y: pket = limdd_apply_1q_rec(d, pket, top, qubits[i], 0, -I, I, 0); break;
            case MOONLAB_ND_PAULI_Z: pket = limdd_apply_1q_rec(d, pket, top, qubits[i], 1, 0, 0, -1); break;
        }
    }
    *out_val = creal(limdd_inner_rec(d, orig, pket, top));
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
    out->memory_bytes = d->node_cap * sizeof(limdd_node_t);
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
            if (!nk || !nv) { buf->oom = true; return; }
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
    if (!d->nodes) { free(d); return NULL; }
    d->node_count = 2u; /* 0 = ZERO terminal, 1 = ONE terminal */
    moonlab_bitvec_t zero;
    moonlab_bitvec_zero(&zero);
    d->root = limdd_set_basis_rec(d, &zero, (int)n - 1);
    *vt = &g_limdd_vt;
    return d;
}
