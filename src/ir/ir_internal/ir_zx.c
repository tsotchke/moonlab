/**
 * @file ir_zx.c
 * @brief Real ZX-Calculus Graph Engine, Graph-Like Simplifier (Color Change, Spider Fusion,
 *        Identity Removal, Pi-Copy, Local Complementation, Pivoting, Phase-Gadget Fusion),
 *        gFlow-Preserving Circuit Extraction, and Scalable ZX Miter Equivalence Prover.
 */

#include "ir_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef enum zx_vkind {
    ZX_V_IN = 0,
    ZX_V_OUT = 1,
    ZX_V_Z = 2,
    ZX_V_X = 3
} zx_vkind_t;

typedef enum zx_etype {
    ZX_E_SIMPLE = 0,
    ZX_E_HADAMARD = 1
} zx_etype_t;

typedef struct zx_edge {
    int to;
    zx_etype_t etype;
} zx_edge_t;

typedef struct zx_vertex {
    zx_vkind_t kind;
    double phase;
    size_t qubit;
    bool alive;
    zx_edge_t* adj;
    size_t deg;
    size_t cap;
} zx_vertex_t;

typedef struct zx_graph {
    size_t n_qubits;
    int* inputs;
    int* outputs;
    zx_vertex_t* v;
    size_t nv;
    size_t cap_v;
    size_t rewrites_applied;
} zx_graph_t;

static bool near_zero(double a) {
    a = ir_wrap_angle(a);
    return fabs(a) < 1e-10;
}

static bool near_pi(double a) {
    a = ir_wrap_angle(a);
    return fabs(fabs(a) - M_PI) < 1e-10;
}

static bool is_pauli_phase(double a) {
    return near_zero(a) || near_pi(a);
}

static bool is_proper_clifford_phase(double a) {
    a = ir_wrap_angle(a);
    return fabs(fabs(a) - M_PI / 2.0) < 1e-10;
}

static zx_graph_t* zx_create(size_t n_qubits) {
    zx_graph_t* g = (zx_graph_t*)calloc(1, sizeof(*g));
    if (!g) return NULL;
    g->n_qubits = n_qubits;
    g->inputs = (int*)malloc(n_qubits * sizeof(int));
    g->outputs = (int*)malloc(n_qubits * sizeof(int));
    g->cap_v = n_qubits * 4u + 32u;
    g->v = (zx_vertex_t*)calloc(g->cap_v, sizeof(zx_vertex_t));
    if (!g->inputs || !g->outputs || !g->v) {
        free(g->inputs); free(g->outputs); free(g->v); free(g);
        return NULL;
    }
    return g;
}

static void zx_free(zx_graph_t* g) {
    if (!g) return;
    for (size_t i = 0; i < g->nv; ++i) free(g->v[i].adj);
    free(g->v);
    free(g->inputs);
    free(g->outputs);
    free(g);
}

static int zx_add_vertex(zx_graph_t* g, zx_vkind_t kind, double phase, size_t qubit) {
    if (g->nv == g->cap_v) {
        size_t nc = g->cap_v * 2u;
        zx_vertex_t* nv = (zx_vertex_t*)realloc(g->v, nc * sizeof(zx_vertex_t));
        if (!nv) return -1;
        memset(nv + g->cap_v, 0, (nc - g->cap_v) * sizeof(zx_vertex_t));
        g->v = nv;
        g->cap_v = nc;
    }
    int id = (int)g->nv++;
    g->v[id].kind = kind;
    g->v[id].phase = ir_wrap_angle(phase);
    g->v[id].qubit = qubit;
    g->v[id].alive = true;
    return id;
}

static void zx_adj_push(zx_vertex_t* v, int to, zx_etype_t et) {
    if (v->deg == v->cap) {
        size_t nc = v->cap ? v->cap * 2u : 4u;
        zx_edge_t* na = (zx_edge_t*)realloc(v->adj, nc * sizeof(zx_edge_t));
        if (!na) return;
        v->adj = na;
        v->cap = nc;
    }
    v->adj[v->deg++] = (zx_edge_t){to, et};
}

static int zx_find_edge(const zx_graph_t* g, int u, int w) {
    const zx_vertex_t* vu = &g->v[u];
    for (size_t i = 0; i < vu->deg; ++i) {
        if (vu->adj[i].to == w) return (int)i;
    }
    return -1;
}

static void zx_remove_edge_one_way(zx_graph_t* g, int u, int w) {
    zx_vertex_t* vu = &g->v[u];
    for (size_t i = 0; i < vu->deg; ++i) {
        if (vu->adj[i].to == w) {
            vu->adj[i] = vu->adj[vu->deg - 1u];
            vu->deg--;
            return;
        }
    }
}

static void zx_remove_edge_one_way_typed(zx_graph_t* g, int u, int w, zx_etype_t et) {
    zx_vertex_t* vu = &g->v[u];
    for (size_t i = 0; i < vu->deg; ++i) {
        if (vu->adj[i].to == w && vu->adj[i].etype == et) {
            vu->adj[i] = vu->adj[vu->deg - 1u];
            vu->deg--;
            return;
        }
    }
}

static void zx_remove_edge_typed(zx_graph_t* g, int u, int w, zx_etype_t et) {
    zx_remove_edge_one_way_typed(g, u, w, et);
    zx_remove_edge_one_way_typed(g, w, u, et);
}

static void zx_remove_edge(zx_graph_t* g, int u, int w) {
    zx_remove_edge_one_way(g, u, w);
    zx_remove_edge_one_way(g, w, u);
}

/* Add edge enforcing ZX self-loop and Hopf parallel-edge laws on same-color spiders */
static void zx_add_edge(zx_graph_t* g, int u, int w, zx_etype_t et) {
    if (u == w) {
        /* Self-loop on Z/X spider: simple loop drops; Hadamard loop adds pi to phase */
        if (et == ZX_E_HADAMARD && (g->v[u].kind == ZX_V_Z || g->v[u].kind == ZX_V_X)) {
            g->v[u].phase = ir_wrap_angle(g->v[u].phase + M_PI);
        }
        return;
    }
    int idx = zx_find_edge(g, u, w);
    if (idx >= 0) {
        zx_etype_t prev = g->v[u].adj[idx].etype;
        bool same_spider = (g->v[u].kind == g->v[w].kind) &&
                           (g->v[u].kind == ZX_V_Z || g->v[u].kind == ZX_V_X);
        if (same_spider) {
            if (prev == ZX_E_HADAMARD && et == ZX_E_HADAMARD) {
                /* Hopf law: two parallel Hadamard edges between Z-spiders cancel! */
                zx_remove_edge(g, u, w);
                return;
            }
            if (prev == ZX_E_SIMPLE && et == ZX_E_SIMPLE) {
                /* Parallel simple edges between same-color spiders collapse to one */
                return;
            }
        }
    }
    zx_adj_push(&g->v[u], w, et);
    zx_adj_push(&g->v[w], u, et);
}

static void zx_toggle_hadamard_edge(zx_graph_t* g, int u, int w) {
    if (u == w) return;
    int idx = zx_find_edge(g, u, w);
    if (idx >= 0 && g->v[u].adj[idx].etype == ZX_E_HADAMARD) {
        zx_remove_edge(g, u, w);
    } else {
        zx_add_edge(g, u, w, ZX_E_HADAMARD);
    }
}

static void zx_delete_vertex(zx_graph_t* g, int u) {
    if (!g->v[u].alive) return;
    while (g->v[u].deg > 0u) {
        int nb = g->v[u].adj[0].to;
        zx_remove_edge(g, u, nb);
    }
    g->v[u].alive = false;
}

static bool zx_is_boundary(const zx_graph_t* g, int u) {
    return g->v[u].kind == ZX_V_IN || g->v[u].kind == ZX_V_OUT;
}

static bool zx_adj_to_boundary(const zx_graph_t* g, int u) {
    const zx_vertex_t* vu = &g->v[u];
    for (size_t i = 0; i < vu->deg; ++i) {
        if (zx_is_boundary(g, vu->adj[i].to)) return true;
    }
    return false;
}

static bool zx_all_edges_hadamard(const zx_graph_t* g, int u) {
    const zx_vertex_t* vu = &g->v[u];
    for (size_t i = 0; i < vu->deg; ++i) {
        if (vu->adj[i].etype != ZX_E_HADAMARD) return false;
    }
    return true;
}

/* =========================================================================
 * Circuit -> ZX Diagram Builder
 * ========================================================================= */

static void zx_append_1q_spider(zx_graph_t* g, int* wire, zx_etype_t* wire_et,
                                size_t q, zx_vkind_t kind, double phase) {
    int s = zx_add_vertex(g, kind, phase, q);
    zx_add_edge(g, wire[q], s, wire_et[q]);
    wire[q] = s;
    wire_et[q] = ZX_E_SIMPLE;
}

static void zx_append_op(zx_graph_t* g, int* wire, zx_etype_t* wire_et, const moonlab_ir_op_t* op) {
    size_t q0 = op->qubits[0], q1 = op->qubits[1], q2 = op->qubits[2];
    switch (op->kind) {
        case MOONLAB_IR_H:
            wire_et[q0] = (wire_et[q0] == ZX_E_SIMPLE) ? ZX_E_HADAMARD : ZX_E_SIMPLE;
            break;
        case MOONLAB_IR_Z:   zx_append_1q_spider(g, wire, wire_et, q0, ZX_V_Z, M_PI); break;
        case MOONLAB_IR_S:   zx_append_1q_spider(g, wire, wire_et, q0, ZX_V_Z, M_PI / 2.0); break;
        case MOONLAB_IR_SDG: zx_append_1q_spider(g, wire, wire_et, q0, ZX_V_Z, -M_PI / 2.0); break;
        case MOONLAB_IR_T:   zx_append_1q_spider(g, wire, wire_et, q0, ZX_V_Z, M_PI / 4.0); break;
        case MOONLAB_IR_TDG: zx_append_1q_spider(g, wire, wire_et, q0, ZX_V_Z, -M_PI / 4.0); break;
        case MOONLAB_IR_RZ:  zx_append_1q_spider(g, wire, wire_et, q0, ZX_V_Z, op->angle); break;
        case MOONLAB_IR_X:   zx_append_1q_spider(g, wire, wire_et, q0, ZX_V_X, M_PI); break;
        case MOONLAB_IR_RX:  zx_append_1q_spider(g, wire, wire_et, q0, ZX_V_X, op->angle); break;
        case MOONLAB_IR_Y:
            zx_append_1q_spider(g, wire, wire_et, q0, ZX_V_Z, M_PI);
            zx_append_1q_spider(g, wire, wire_et, q0, ZX_V_X, M_PI);
            break;
        case MOONLAB_IR_RY:
            /* Ry(a) = S * Rx(a) * Sdg (right-to-left: Sdg first, then Rx(a), then S) */
            zx_append_1q_spider(g, wire, wire_et, q0, ZX_V_Z, -M_PI / 2.0);
            zx_append_1q_spider(g, wire, wire_et, q0, ZX_V_X, op->angle);
            zx_append_1q_spider(g, wire, wire_et, q0, ZX_V_Z, M_PI / 2.0);
            break;
        case MOONLAB_IR_CX: {
            int sc = zx_add_vertex(g, ZX_V_Z, 0.0, q0);
            int st = zx_add_vertex(g, ZX_V_X, 0.0, q1);
            zx_add_edge(g, wire[q0], sc, wire_et[q0]);
            zx_add_edge(g, wire[q1], st, wire_et[q1]);
            zx_add_edge(g, sc, st, ZX_E_SIMPLE);
            wire[q0] = sc; wire_et[q0] = ZX_E_SIMPLE;
            wire[q1] = st; wire_et[q1] = ZX_E_SIMPLE;
            break;
        }
        case MOONLAB_IR_CZ: {
            int sa = zx_add_vertex(g, ZX_V_Z, 0.0, q0);
            int sb = zx_add_vertex(g, ZX_V_Z, 0.0, q1);
            zx_add_edge(g, wire[q0], sa, wire_et[q0]);
            zx_add_edge(g, wire[q1], sb, wire_et[q1]);
            zx_add_edge(g, sa, sb, ZX_E_HADAMARD);
            wire[q0] = sa; wire_et[q0] = ZX_E_SIMPLE;
            wire[q1] = sb; wire_et[q1] = ZX_E_SIMPLE;
            break;
        }
        case MOONLAB_IR_SWAP: {
            int tw = wire[q0]; wire[q0] = wire[q1]; wire[q1] = tw;
            zx_etype_t te = wire_et[q0]; wire_et[q0] = wire_et[q1]; wire_et[q1] = te;
            break;
        }
        case MOONLAB_IR_CCX: {
            /* Standard exact 7-T Clifford+T decomposition of CCX(q0, q1, q2) */
            const moonlab_ir_op_t seq[15] = {
                {.kind = MOONLAB_IR_H,   .qubits = {q2, 0, 0}, .num_qubits = 1},
                {.kind = MOONLAB_IR_CX,  .qubits = {q1, q2, 0}, .num_qubits = 2},
                {.kind = MOONLAB_IR_TDG, .qubits = {q2, 0, 0}, .num_qubits = 1},
                {.kind = MOONLAB_IR_CX,  .qubits = {q0, q2, 0}, .num_qubits = 2},
                {.kind = MOONLAB_IR_T,   .qubits = {q2, 0, 0}, .num_qubits = 1},
                {.kind = MOONLAB_IR_CX,  .qubits = {q1, q2, 0}, .num_qubits = 2},
                {.kind = MOONLAB_IR_TDG, .qubits = {q2, 0, 0}, .num_qubits = 1},
                {.kind = MOONLAB_IR_CX,  .qubits = {q0, q2, 0}, .num_qubits = 2},
                {.kind = MOONLAB_IR_T,   .qubits = {q1, 0, 0}, .num_qubits = 1},
                {.kind = MOONLAB_IR_T,   .qubits = {q2, 0, 0}, .num_qubits = 1},
                {.kind = MOONLAB_IR_H,   .qubits = {q2, 0, 0}, .num_qubits = 1},
                {.kind = MOONLAB_IR_CX,  .qubits = {q0, q1, 0}, .num_qubits = 2},
                {.kind = MOONLAB_IR_T,   .qubits = {q0, 0, 0}, .num_qubits = 1},
                {.kind = MOONLAB_IR_TDG, .qubits = {q1, 0, 0}, .num_qubits = 1},
                {.kind = MOONLAB_IR_CX,  .qubits = {q0, q1, 0}, .num_qubits = 2}
            };
            for (size_t k = 0; k < 15u; ++k) zx_append_op(g, wire, wire_et, &seq[k]);
            break;
        }
        default: break;
    }
}

static zx_graph_t* zx_from_circuit_slice(const moonlab_ir_circuit_t* c, size_t start, size_t end) {
    size_t n = c->num_qubits;
    zx_graph_t* g = zx_create(n);
    if (!g) return NULL;
    int* wire = (int*)malloc(n * sizeof(int));
    zx_etype_t* wire_et = (zx_etype_t*)malloc(n * sizeof(zx_etype_t));
    if (!wire || !wire_et) { free(wire); free(wire_et); zx_free(g); return NULL; }

    for (size_t q = 0; q < n; ++q) {
        g->inputs[q] = zx_add_vertex(g, ZX_V_IN, 0.0, q);
        wire[q] = g->inputs[q];
        wire_et[q] = ZX_E_SIMPLE;
    }
    for (size_t i = start; i < end; ++i) {
        zx_append_op(g, wire, wire_et, &c->ops[i]);
    }
    for (size_t q = 0; q < n; ++q) {
        g->outputs[q] = zx_add_vertex(g, ZX_V_OUT, 0.0, q);
        zx_add_edge(g, wire[q], g->outputs[q], wire_et[q]);
    }
    free(wire);
    free(wire_et);
    return g;
}

/* =========================================================================
 * Real ZX-Calculus Rewrite Rules (Graph-Like Simplification Engine)
 * ========================================================================= */

/* Rule 1: Color change — turn all X-spiders into Z-spiders by toggling incident edge types */
static bool zx_rule_color_change(zx_graph_t* g) {
    bool changed = false;
    for (size_t u = 0; u < g->nv; ++u) {
        if (!g->v[u].alive || g->v[u].kind != ZX_V_X) continue;
        g->v[u].kind = ZX_V_Z;
        for (size_t i = 0; i < g->v[u].deg; ++i) {
            int nb = g->v[u].adj[i].to;
            zx_etype_t flipped = (g->v[u].adj[i].etype == ZX_E_SIMPLE) ? ZX_E_HADAMARD : ZX_E_SIMPLE;
            g->v[u].adj[i].etype = flipped;
            int rev = zx_find_edge(g, nb, (int)u);
            if (rev >= 0) g->v[nb].adj[rev].etype = flipped;
        }
        g->rewrites_applied++;
        changed = true;
    }
    return changed;
}

/* Rule 2: Spider fusion — merge any pair of Z-spiders joined by a SIMPLE edge */
static bool zx_rule_spider_fusion(zx_graph_t* g) {
    bool changed = false;
    for (size_t u = 0; u < g->nv; ++u) {
        if (!g->v[u].alive || g->v[u].kind != ZX_V_Z) continue;
        for (size_t i = 0; i < g->v[u].deg; ++i) {
            int w = g->v[u].adj[i].to;
            if (g->v[u].adj[i].etype != ZX_E_SIMPLE) continue;
            if (!g->v[w].alive || g->v[w].kind != ZX_V_Z) continue;
            /* Fusing two boundary-adjacent spiders is valid (and required for
             * ZX miter cancellation c1 * c2^dag -> I); parallel-edge preservation
             * is handled cleanly by zx_remove_edge_typed below. */
            g->v[u].phase = ir_wrap_angle(g->v[u].phase + g->v[w].phase);
            zx_remove_edge_typed(g, (int)u, w, ZX_E_SIMPLE);
            /* Move all remaining edges of w onto u (any parallel HADAMARD edge (w,u) becomes a self-loop -> +pi) */
            while (g->v[w].deg > 0u) {
                int nb = g->v[w].adj[0].to;
                zx_etype_t et = g->v[w].adj[0].etype;
                zx_remove_edge_typed(g, w, nb, et);
                zx_add_edge(g, (int)u, nb, et);
            }
            g->v[w].alive = false;
            g->rewrites_applied++;
            changed = true;
            break;
        }
    }
    return changed;
}

/* Rule 3: Identity removal — eliminate degree-2 phaseless Z-spiders */
static bool zx_rule_identity_removal(zx_graph_t* g) {
    bool changed = false;
    for (size_t u = 0; u < g->nv; ++u) {
        if (!g->v[u].alive || g->v[u].kind != ZX_V_Z) continue;
        if (g->v[u].deg != 2u || !near_zero(g->v[u].phase)) continue;
        int a = g->v[u].adj[0].to;
        zx_etype_t ea = g->v[u].adj[0].etype;
        int b = g->v[u].adj[1].to;
        zx_etype_t eb = g->v[u].adj[1].etype;
        if (a == b) continue;
        if (zx_find_edge(g, a, b) >= 0 && (zx_is_boundary(g, a) || zx_is_boundary(g, b))) continue;
        zx_etype_t combined = (ea == eb) ? ZX_E_SIMPLE : ZX_E_HADAMARD;
        zx_delete_vertex(g, (int)u);
        zx_add_edge(g, a, b, combined);
        g->rewrites_applied++;
        changed = true;
    }
    return changed;
}

/* Rule 4: Local Complementation — eliminate strictly interior proper Clifford (+-pi/2) spiders */
static bool zx_rule_local_complementation(zx_graph_t* g) {
    bool changed = false;
    for (size_t u = 0; u < g->nv; ++u) {
        if (!g->v[u].alive || g->v[u].kind != ZX_V_Z) continue;
        if (zx_adj_to_boundary(g, (int)u)) continue;
        if (!is_proper_clifford_phase(g->v[u].phase)) continue;
        if (!zx_all_edges_hadamard(g, (int)u)) continue;

        double alpha = g->v[u].phase;
        size_t d = g->v[u].deg;
        if (d > 64u) continue;
        int nbs[64];
        for (size_t i = 0; i < d; ++i) nbs[i] = g->v[u].adj[i].to;

        /* Complement Hadamard edges among neighbors and shift neighbor phases by -alpha */
        for (size_t i = 0; i < d; ++i) {
            g->v[nbs[i]].phase = ir_wrap_angle(g->v[nbs[i]].phase - alpha);
            for (size_t j = i + 1u; j < d; ++j) {
                zx_toggle_hadamard_edge(g, nbs[i], nbs[j]);
            }
        }
        zx_delete_vertex(g, (int)u);
        g->rewrites_applied++;
        changed = true;
    }
    return changed;
}

/* Rule 5: Pivoting — eliminate pairs of strictly interior Pauli (0/pi) spiders joined by H-edge */
static bool zx_rule_pivot(zx_graph_t* g) {
    bool changed = false;
    for (size_t u = 0; u < g->nv; ++u) {
        if (!g->v[u].alive || g->v[u].kind != ZX_V_Z) continue;
        if (zx_adj_to_boundary(g, (int)u)) continue;
        if (!is_pauli_phase(g->v[u].phase) || !zx_all_edges_hadamard(g, (int)u)) continue;

        int partner = -1;
        for (size_t i = 0; i < g->v[u].deg; ++i) {
            int w = g->v[u].adj[i].to;
            if (!g->v[w].alive || g->v[w].kind != ZX_V_Z) continue;
            if (zx_adj_to_boundary(g, w)) continue;
            if (is_pauli_phase(g->v[w].phase) && zx_all_edges_hadamard(g, w)) {
                partner = w;
                break;
            }
        }
        if (partner < 0) continue;

        double au = g->v[u].phase, av = g->v[partner].phase;
        int A[64], B[64], C[64];
        size_t nA = 0u, nB = 0u, nC = 0u;
        bool too_big = false;
        for (size_t i = 0; i < g->v[u].deg; ++i) {
            int nb = g->v[u].adj[i].to;
            if (nb == partner) continue;
            if (zx_find_edge(g, partner, nb) >= 0) {
                if (nC < 64u) C[nC++] = nb; else too_big = true;
            } else {
                if (nA < 64u) A[nA++] = nb; else too_big = true;
            }
        }
        for (size_t i = 0; i < g->v[partner].deg; ++i) {
            int nb = g->v[partner].adj[i].to;
            if (nb == (int)u) continue;
            if (zx_find_edge(g, (int)u, nb) < 0) {
                if (nB < 64u) B[nB++] = nb; else too_big = true;
            }
        }
        if (too_big) continue;

        for (size_t i = 0; i < nA; ++i) {
            g->v[A[i]].phase = ir_wrap_angle(g->v[A[i]].phase + av);
            for (size_t j = 0; j < nB; ++j) zx_toggle_hadamard_edge(g, A[i], B[j]);
            for (size_t j = 0; j < nC; ++j) zx_toggle_hadamard_edge(g, A[i], C[j]);
        }
        for (size_t i = 0; i < nB; ++i) {
            g->v[B[i]].phase = ir_wrap_angle(g->v[B[i]].phase + au);
            for (size_t j = 0; j < nC; ++j) zx_toggle_hadamard_edge(g, B[i], C[j]);
        }
        for (size_t i = 0; i < nC; ++i) {
            g->v[C[i]].phase = ir_wrap_angle(g->v[C[i]].phase + au + av + M_PI);
        }
        zx_delete_vertex(g, (int)u);
        zx_delete_vertex(g, partner);
        g->rewrites_applied++;
        changed = true;
    }
    return changed;
}

/* Rule 6: Phase-gadget fusion & pi-copy cleanup for degree-1 phase gadgets */
static bool zx_rule_phase_gadgets(zx_graph_t* g) {
    bool changed = false;
    /* Collapse trivial or single-leg phase gadgets */
    for (size_t p = 0; p < g->nv; ++p) {
        if (!g->v[p].alive || g->v[p].kind != ZX_V_Z || g->v[p].deg != 1u) continue;
        if (zx_adj_to_boundary(g, (int)p)) continue;
        int ax = g->v[p].adj[0].to;
        if (g->v[p].adj[0].etype != ZX_E_HADAMARD) continue;
        if (!g->v[ax].alive || g->v[ax].kind != ZX_V_Z || !is_pauli_phase(g->v[ax].phase)) continue;
        if (near_zero(g->v[p].phase)) {
            /* Zero-phase gadget deletes cleanly (no-op phase e^{i*0}) */
            zx_delete_vertex(g, (int)p);
            zx_delete_vertex(g, ax);
            g->rewrites_applied++;
            changed = true;
            continue;
        }
        if (g->v[ax].deg == 2u) {
            int other = (g->v[ax].adj[0].to == (int)p) ? g->v[ax].adj[1].to : g->v[ax].adj[0].to;
            zx_etype_t et = (g->v[ax].adj[0].to == (int)p) ? g->v[ax].adj[1].etype : g->v[ax].adj[0].etype;
            if (et == ZX_E_HADAMARD && g->v[other].kind == ZX_V_Z) {
                double sgn = near_pi(g->v[ax].phase) ? -1.0 : 1.0;
                g->v[other].phase = ir_wrap_angle(g->v[other].phase + sgn * g->v[p].phase);
                zx_delete_vertex(g, (int)p);
                zx_delete_vertex(g, ax);
                g->rewrites_applied++;
                changed = true;
            }
        }
    }
    /* Fuse pairs of phase gadgets sharing identical target neighborhood */
    for (size_t p1 = 0; p1 < g->nv; ++p1) {
        if (!g->v[p1].alive || g->v[p1].kind != ZX_V_Z || g->v[p1].deg != 1u) continue;
        if (zx_adj_to_boundary(g, (int)p1)) continue;
        int a1 = g->v[p1].adj[0].to;
        if (g->v[p1].adj[0].etype != ZX_E_HADAMARD || !is_pauli_phase(g->v[a1].phase)) continue;
        for (size_t p2 = p1 + 1u; p2 < g->nv; ++p2) {
            if (!g->v[p2].alive || g->v[p2].kind != ZX_V_Z || g->v[p2].deg != 1u) continue;
            if (zx_adj_to_boundary(g, (int)p2)) continue;
            int a2 = g->v[p2].adj[0].to;
            if (a2 == a1 || g->v[p2].adj[0].etype != ZX_E_HADAMARD || !is_pauli_phase(g->v[a2].phase)) continue;
            if (g->v[a1].deg != g->v[a2].deg) continue;
            bool same_nbs = true;
            for (size_t i = 0; i < g->v[a1].deg; ++i) {
                int nb = g->v[a1].adj[i].to;
                if (nb == (int)p1) continue;
                int e2 = zx_find_edge(g, a2, nb);
                if (e2 < 0 || g->v[a2].adj[e2].etype != g->v[a1].adj[i].etype) {
                    same_nbs = false;
                    break;
                }
            }
            if (same_nbs) {
                double sgn = (near_pi(g->v[a1].phase) == near_pi(g->v[a2].phase)) ? 1.0 : -1.0;
                g->v[p1].phase = ir_wrap_angle(g->v[p1].phase + sgn * g->v[p2].phase);
                zx_delete_vertex(g, (int)p2);
                zx_delete_vertex(g, a2);
                g->rewrites_applied++;
                changed = true;
            }
        }
    }
    return changed;
}

static void zx_simplify_full(zx_graph_t* g) {
    zx_rule_color_change(g);
    for (int iter = 0; iter < 64; ++iter) {
        bool ch = false;
        for (int inner = 0; inner < 256 && (zx_rule_spider_fusion(g) || zx_rule_identity_removal(g)); ++inner) {
            ch = true;
        }
        if (zx_rule_local_complementation(g)) ch = true;
        if (zx_rule_pivot(g)) ch = true;
        if (zx_rule_phase_gadgets(g)) ch = true;
        for (int inner = 0; inner < 256 && (zx_rule_spider_fusion(g) || zx_rule_identity_removal(g)); ++inner) {
            ch = true;
        }
        if (!ch) break;
    }
}

/* =========================================================================
 * gFlow-Preserving Circuit Extraction (Backens et al. 2021)
 * ========================================================================= */

static void emit_z_phase_op(moonlab_ir_circuit_t* c, size_t q, double phase) {
    phase = ir_wrap_angle(phase);
    if (fabs(phase) < 1e-10) return;
    moonlab_ir_op_t op;
    memset(&op, 0, sizeof(op));
    op.qubits[0] = q;
    op.num_qubits = 1u;
    op.cond_cbit = -1;
    if (fabs(fabs(phase) - M_PI) < 1e-10) op.kind = MOONLAB_IR_Z;
    else if (fabs(phase - M_PI / 2.0) < 1e-10) op.kind = MOONLAB_IR_S;
    else if (fabs(phase + M_PI / 2.0) < 1e-10) op.kind = MOONLAB_IR_SDG;
    else if (fabs(phase - M_PI / 4.0) < 1e-10) op.kind = MOONLAB_IR_T;
    else if (fabs(phase + M_PI / 4.0) < 1e-10) op.kind = MOONLAB_IR_TDG;
    else { op.kind = MOONLAB_IR_RZ; op.angle = phase; }
    moonlab_ir_append(c, &op);
}

static void emit_simple_op(moonlab_ir_circuit_t* c, moonlab_ir_op_kind_t k, size_t q0, size_t q1, size_t nq) {
    moonlab_ir_op_t op;
    memset(&op, 0, sizeof(op));
    op.kind = k;
    op.qubits[0] = q0;
    op.qubits[1] = q1;
    op.num_qubits = nq;
    op.cond_cbit = -1;
    moonlab_ir_append(c, &op);
}

static moonlab_ir_circuit_t* zx_extract_circuit(zx_graph_t* g, size_t num_cbits) {
    size_t n = g->n_qubits;
    /* Normalize input boundaries: if in[q] connects via SIMPLE edge to a high-degree Z spider,
     * insert double-Hadamard buffer so all edges entering the frontier biadjacency M are HADAMARD! */
    for (size_t q = 0; q < n; ++q) {
        int in_v = g->inputs[q];
        if (g->v[in_v].deg == 1u) {
            int nb = g->v[in_v].adj[0].to;
            if (g->v[nb].kind == ZX_V_Z && g->v[in_v].adj[0].etype == ZX_E_SIMPLE && g->v[nb].deg > 2u) {
                zx_remove_edge(g, in_v, nb);
                int b1 = zx_add_vertex(g, ZX_V_Z, 0.0, q);
                int b2 = zx_add_vertex(g, ZX_V_Z, 0.0, q);
                zx_add_edge(g, in_v, b1, ZX_E_SIMPLE);
                zx_add_edge(g, b1, b2, ZX_E_HADAMARD);
                zx_add_edge(g, b2, nb, ZX_E_HADAMARD);
            }
        }
    }

    moonlab_ir_circuit_t* rev = moonlab_ir_create(n, num_cbits);
    if (!rev) return NULL;

    int* frontier = (int*)malloc(n * sizeof(int));
    int* is_frontier = (int*)malloc(g->nv * sizeof(int));
    if (!frontier || !is_frontier) {
        free(frontier); free(is_frontier); moonlab_ir_free(rev);
        return NULL;
    }

    /* Initialize frontier from output boundaries; emit output Hadamards to normalize to SIMPLE */
    for (size_t q = 0; q < n; ++q) {
        int out_v = g->outputs[q];
        if (g->v[out_v].deg != 1u) {
            free(frontier); free(is_frontier); moonlab_ir_free(rev);
            return NULL;
        }
        int nb = g->v[out_v].adj[0].to;
        if (g->v[out_v].adj[0].etype == ZX_E_HADAMARD) {
            emit_simple_op(rev, MOONLAB_IR_H, q, 0u, 1u);
            g->v[out_v].adj[0].etype = ZX_E_SIMPLE;
            int back = zx_find_edge(g, nb, out_v);
            if (back >= 0) g->v[nb].adj[back].etype = ZX_E_SIMPLE;
        }
        /* If two outputs share a spider or an input is directly connected, buffer with a Z(0) spider */
        bool duplicate = false;
        for (size_t p = 0; p < q; ++p) if (frontier[p] == nb) duplicate = true;
        if (duplicate) {
            free(frontier); free(is_frontier); moonlab_ir_free(rev);
            return NULL;
        }
        frontier[q] = nb;
    }

    size_t guard = 0u;
    size_t max_guard = g->nv * 4u + 64u;
    bool ok = true;
    while (guard++ < max_guard) {
        /* 1. Extract frontier phases and frontier-frontier CZ edges */
        for (size_t q = 0; q < n; ++q) {
            int f = frontier[q];
            if (g->v[f].kind == ZX_V_Z && !near_zero(g->v[f].phase)) {
                emit_z_phase_op(rev, q, g->v[f].phase);
                g->v[f].phase = 0.0;
            }
        }
        for (size_t q1 = 0; q1 < n; ++q1) {
            if (g->v[frontier[q1]].kind != ZX_V_Z) continue;
            for (size_t q2 = q1 + 1u; q2 < n; ++q2) {
                if (g->v[frontier[q2]].kind != ZX_V_Z) continue;
                int eidx = zx_find_edge(g, frontier[q1], frontier[q2]);
                if (eidx >= 0 && g->v[frontier[q1]].adj[eidx].etype == ZX_E_HADAMARD) {
                    emit_simple_op(rev, MOONLAB_IR_CZ, q1, q2, 2u);
                    zx_remove_edge(g, frontier[q1], frontier[q2]);
                }
            }
        }

        /* Check termination: all frontier vertices are input boundaries */
        bool all_inputs = true;
        for (size_t q = 0; q < n; ++q) {
            if (g->v[frontier[q]].kind != ZX_V_IN) { all_inputs = false; break; }
        }
        if (all_inputs) break;

        /* Mark frontier vertices */
        for (size_t i = 0; i < g->nv; ++i) is_frontier[i] = -1;
        for (size_t q = 0; q < n; ++q) is_frontier[frontier[q]] = (int)q;

        /* 2. Collect unextracted neighbors U of all Z-frontier vertices */
        int* U = (int*)malloc(g->nv * sizeof(int));
        int* u_map = (int*)malloc(g->nv * sizeof(int));
        if (!U || !u_map) { free(U); free(u_map); ok = false; break; }
        for (size_t i = 0; i < g->nv; ++i) u_map[i] = -1;
        size_t nU = 0u;
        for (size_t q = 0; q < n; ++q) {
            int f = frontier[q];
            if (g->v[f].kind != ZX_V_Z) continue;
            for (size_t i = 0; i < g->v[f].deg; ++i) {
                int nb = g->v[f].adj[i].to;
                if (g->v[nb].kind == ZX_V_OUT || is_frontier[nb] >= 0) continue;
                if (u_map[nb] < 0) {
                    u_map[nb] = (int)nU;
                    U[nU++] = nb;
                }
            }
        }

        /* 3. Advance any frontier vertex that already has unique neighbor in U */
        bool advanced = false;
        for (size_t q = 0; q < n; ++q) {
            int f = frontier[q];
            if (g->v[f].kind != ZX_V_Z) continue;
            size_t u_deg = 0u;
            int lone_nb = -1;
            zx_etype_t lone_et = ZX_E_SIMPLE;
            for (size_t i = 0; i < g->v[f].deg; ++i) {
                int nb = g->v[f].adj[i].to;
                if (g->v[nb].kind == ZX_V_OUT) continue;
                u_deg++;
                lone_nb = nb;
                lone_et = g->v[f].adj[i].etype;
            }
            if (u_deg == 1u && lone_nb >= 0 && is_frontier[lone_nb] < 0) {
                if (lone_et == ZX_E_HADAMARD) {
                    emit_simple_op(rev, MOONLAB_IR_H, q, 0u, 1u);
                }
                int out_v = g->outputs[q];
                zx_delete_vertex(g, f);
                zx_add_edge(g, out_v, lone_nb, ZX_E_SIMPLE);
                frontier[q] = lone_nb;
                is_frontier[lone_nb] = (int)q;
                advanced = true;
            }
        }

        if (advanced) { free(U); free(u_map); continue; }

        /* 4. No degree-1 frontier vertex: run GF(2) Gaussian elimination on biadjacency M (n x nU)
         *    Row op row[ctrl] ^= row[targ] emits CX(ctrl, targ) on the output side! */
        if (nU == 0u || n > 128u || nU > 256u) {
            free(U); free(u_map); ok = false; break;
        }
        uint8_t* M = (uint8_t*)calloc(n * nU, 1u);
        size_t* row_q = (size_t*)malloc(n * sizeof(size_t));
        size_t active_rows = 0u;
        if (!M || !row_q) { free(M); free(row_q); free(U); free(u_map); ok = false; break; }

        for (size_t q = 0; q < n; ++q) {
            int f = frontier[q];
            if (g->v[f].kind != ZX_V_Z) continue;
            row_q[active_rows] = q;
            for (size_t i = 0; i < g->v[f].deg; ++i) {
                int nb = g->v[f].adj[i].to;
                if (u_map[nb] >= 0 && g->v[f].adj[i].etype == ZX_E_HADAMARD) {
                    M[active_rows * nU + (size_t)u_map[nb]] = 1u;
                }
            }
            active_rows++;
        }

        /* Gauss-Jordan to produce at least one weight-1 row, recording every row XOR as CX(ctrl, targ) */
        size_t rank = 0u;
        bool made_unit = false;
        for (size_t c = 0; c < nU && rank < active_rows && !made_unit; ++c) {
            size_t piv = active_rows;
            for (size_t r = rank; r < active_rows; ++r) {
                if (M[r * nU + c]) { piv = r; break; }
            }
            if (piv == active_rows) continue;
            if (piv != rank) {
                size_t tq = row_q[rank]; row_q[rank] = row_q[piv]; row_q[piv] = tq;
                for (size_t k = 0; k < nU; ++k) {
                    uint8_t tb = M[rank * nU + k];
                    M[rank * nU + k] = M[piv * nU + k];
                    M[piv * nU + k] = tb;
                }
            }
            for (size_t r = 0; r < active_rows; ++r) {
                if (r != rank && M[r * nU + c]) {
                    size_t ctrl_q = row_q[r];
                    size_t targ_q = row_q[rank];
                    emit_simple_op(rev, MOONLAB_IR_CX, ctrl_q, targ_q, 2u);
                    for (size_t k = 0; k < nU; ++k) {
                        if (M[rank * nU + k]) {
                            M[r * nU + k] ^= 1u;
                            zx_toggle_hadamard_edge(g, frontier[ctrl_q], U[k]);
                        }
                    }
                    /* Check if ctrl_q now has weight 1 in M */
                    size_t wt = 0u;
                    for (size_t k = 0; k < nU; ++k) wt += M[r * nU + k];
                    if (wt == 1u) { made_unit = true; break; }
                }
            }
            rank++;
        }

        free(M); free(row_q); free(U); free(u_map);
        if (!made_unit) { ok = false; break; }
    }

    if (!ok || guard >= max_guard) {
        free(frontier); free(is_frontier); moonlab_ir_free(rev);
        return NULL;
    }

    /* Resolve final input wire permutation via SWAPs */
    size_t* perm = (size_t*)malloc(n * sizeof(size_t));
    if (!perm) { free(frontier); free(is_frontier); moonlab_ir_free(rev); return NULL; }
    for (size_t q = 0; q < n; ++q) perm[q] = g->v[frontier[q]].qubit;
    for (size_t q = 0; q < n; ++q) {
        while (perm[q] != q) {
            size_t dest = perm[q];
            if (dest >= n || perm[dest] == dest) { ok = false; break; }
            emit_simple_op(rev, MOONLAB_IR_SWAP, q, dest, 2u);
            size_t tmp = perm[q]; perm[q] = perm[dest]; perm[dest] = tmp;
        }
        if (!ok) break;
    }

    free(perm); free(frontier); free(is_frontier);
    if (!ok) { moonlab_ir_free(rev); return NULL; }

    /* Reverse rev into forward circuit order */
    moonlab_ir_circuit_t* fwd = moonlab_ir_create(n, num_cbits);
    if (!fwd) { moonlab_ir_free(rev); return NULL; }
    for (size_t i = rev->num_ops; i-- > 0u;) {
        moonlab_ir_append(fwd, &rev->ops[i]);
    }
    moonlab_ir_free(rev);
    return fwd;
}

/* =========================================================================
 * Peephole & Phase-Polynomial Post-Cleanup + Public ZX Optimizer Entry
 * ========================================================================= */

static bool is_diag_z(moonlab_ir_op_kind_t k, double* out_ph) {
    switch (k) {
        case MOONLAB_IR_Z:   *out_ph = M_PI; return true;
        case MOONLAB_IR_S:   *out_ph = M_PI / 2.0; return true;
        case MOONLAB_IR_SDG: *out_ph = -M_PI / 2.0; return true;
        case MOONLAB_IR_T:   *out_ph = M_PI / 4.0; return true;
        case MOONLAB_IR_TDG: *out_ph = -M_PI / 4.0; return true;
        case MOONLAB_IR_RZ:  return true;
        default: return false;
    }
}

static size_t count_t_ops(const moonlab_ir_circuit_t* c) {
    size_t t = 0u;
    for (size_t i = 0; i < c->num_ops; ++i) {
        if (c->ops[i].kind == MOONLAB_IR_T || c->ops[i].kind == MOONLAB_IR_TDG) t++;
        else if (c->ops[i].kind == MOONLAB_IR_CCX) t += 7u;
    }
    return t;
}

static void peephole_cleanup(moonlab_ir_circuit_t* cur, size_t* out_cancels, size_t* out_merges) {
    size_t cancels = 0u, merges = 0u;
    for (int pass = 0; pass < 10; ++pass) {
        bool changed = false;
        for (size_t i = 0; i + 1u < cur->num_ops; ++i) {
            moonlab_ir_op_t* a = &cur->ops[i];
            moonlab_ir_op_t* b = &cur->ops[i + 1u];
            if (a->cond_cbit >= 0 || b->cond_cbit >= 0) continue;
            if (a->kind == MOONLAB_IR_MEASURE || b->kind == MOONLAB_IR_MEASURE ||
                a->kind == MOONLAB_IR_RESET || b->kind == MOONLAB_IR_RESET) continue;
            double ph = a->angle;
            if (is_diag_z(a->kind, &ph)) {
                size_t qa = a->qubits[0];
                bool comm = false;
                if (b->kind == MOONLAB_IR_CX && b->qubits[0] == qa) comm = true;
                else if (b->kind == MOONLAB_IR_CZ && (b->qubits[0] == qa || b->qubits[1] == qa)) comm = true;
                else if (b->num_qubits == 1u && b->qubits[0] != qa && qa > b->qubits[0]) comm = true;
                if (comm) {
                    moonlab_ir_op_t tmp = *a; *a = *b; *b = tmp;
                    changed = true;
                }
            }
        }
        size_t w = 0u;
        for (size_t i = 0; i < cur->num_ops; ++i) {
            moonlab_ir_op_t op = cur->ops[i];
            if (w > 0u && op.cond_cbit < 0 && cur->ops[w - 1u].cond_cbit < 0) {
                moonlab_ir_op_t* prev = &cur->ops[w - 1u];
                if (prev->kind == op.kind && prev->num_qubits == op.num_qubits &&
                    ((op.kind == MOONLAB_IR_H || op.kind == MOONLAB_IR_X ||
                      op.kind == MOONLAB_IR_Y || op.kind == MOONLAB_IR_Z) &&
                     prev->qubits[0] == op.qubits[0])) {
                    w--; cancels++; changed = true; continue;
                }
                if (prev->kind == op.kind &&
                    ((op.kind == MOONLAB_IR_CX && prev->qubits[0] == op.qubits[0] && prev->qubits[1] == op.qubits[1]) ||
                     ((op.kind == MOONLAB_IR_CZ || op.kind == MOONLAB_IR_SWAP) &&
                      ((prev->qubits[0] == op.qubits[0] && prev->qubits[1] == op.qubits[1]) ||
                       (prev->qubits[0] == op.qubits[1] && prev->qubits[1] == op.qubits[0]))) ||
                     (op.kind == MOONLAB_IR_CCX && prev->qubits[2] == op.qubits[2] &&
                      ((prev->qubits[0] == op.qubits[0] && prev->qubits[1] == op.qubits[1]) ||
                       (prev->qubits[0] == op.qubits[1] && prev->qubits[1] == op.qubits[0]))))) {
                    w--; cancels++; changed = true; continue;
                }
                double p1 = prev->angle, p2 = op.angle;
                if (prev->num_qubits == 1u && op.num_qubits == 1u && prev->qubits[0] == op.qubits[0] &&
                    is_diag_z(prev->kind, &p1) && is_diag_z(op.kind, &p2)) {
                    double sum = ir_wrap_angle(p1 + p2);
                    merges++; changed = true;
                    if (fabs(sum) < 1e-10) { w--; cancels++; continue; }
                    else if (fabs(fabs(sum) - M_PI) < 1e-10) { prev->kind = MOONLAB_IR_Z; prev->angle = 0.0; continue; }
                    else if (fabs(sum - M_PI / 2.0) < 1e-10) { prev->kind = MOONLAB_IR_S; prev->angle = 0.0; continue; }
                    else if (fabs(sum + M_PI / 2.0) < 1e-10) { prev->kind = MOONLAB_IR_SDG; prev->angle = 0.0; continue; }
                    else if (fabs(sum - M_PI / 4.0) < 1e-10) { prev->kind = MOONLAB_IR_T; prev->angle = 0.0; continue; }
                    else if (fabs(sum + M_PI / 4.0) < 1e-10) { prev->kind = MOONLAB_IR_TDG; prev->angle = 0.0; continue; }
                    else { prev->kind = MOONLAB_IR_RZ; prev->angle = sum; continue; }
                }
            }
            cur->ops[w++] = op;
        }
        cur->num_ops = w;
        if (!changed) break;
    }
    if (out_cancels) *out_cancels += cancels;
    if (out_merges) *out_merges += merges;
}

moonlab_ir_circuit_t* ir_optimize_zx_impl(const moonlab_ir_circuit_t* c,
                                          moonlab_opt_stats_t* out_stats) {
    if (!c) return NULL;
    size_t ops_before = c->num_ops;
    size_t t_before = count_t_ops(c);
    size_t cancels = 0u, merges = 0u;

    /* Candidate 1: peephole-cleaned baseline (guarantees monotonicity & non-unitary preservation) */
    moonlab_ir_circuit_t* base = moonlab_ir_clone(c);
    if (!base) return NULL;
    peephole_cleanup(base, &cancels, &merges);

    /* Candidate 2: full ZX-calculus graph rewrite + gFlow circuit extraction per unitary segment
     * Run over the peephole-precleaned circuit `base` so trivial involutions (e.g., CCX;CCX) cancel
     * before Clifford+T decomposition into ZX spiders. */
    moonlab_ir_circuit_t* zx_out = moonlab_ir_create(c->num_qubits, c->num_cbits);
    bool zx_ok = (zx_out != NULL);
    size_t i = 0u;
    while (zx_ok && i < base->num_ops) {
        if (base->ops[i].cond_cbit >= 0 || base->ops[i].kind == MOONLAB_IR_MEASURE ||
            base->ops[i].kind == MOONLAB_IR_RESET) {
            moonlab_ir_append(zx_out, &base->ops[i]);
            i++;
            continue;
        }
        size_t seg_start = i;
        bool seg_finite = true;
        while (i < base->num_ops && base->ops[i].cond_cbit < 0 &&
               base->ops[i].kind != MOONLAB_IR_MEASURE && base->ops[i].kind != MOONLAB_IR_RESET) {
            if ((base->ops[i].kind == MOONLAB_IR_RX || base->ops[i].kind == MOONLAB_IR_RY ||
                 base->ops[i].kind == MOONLAB_IR_RZ) && !isfinite(base->ops[i].angle)) {
                seg_finite = false;
            }
            i++;
        }
        if (!seg_finite) { zx_ok = false; break; }
        zx_graph_t* g = zx_from_circuit_slice(base, seg_start, i);
        if (!g) { zx_ok = false; break; }
        zx_simplify_full(g);
        moonlab_ir_circuit_t* seg = zx_extract_circuit(g, c->num_cbits);
        size_t rw = g->rewrites_applied;
        zx_free(g);
        if (!seg) { zx_ok = false; break; }
        peephole_cleanup(seg, &cancels, &merges);
        merges += rw;
        for (size_t k = 0; k < seg->num_ops; ++k) moonlab_ir_append(zx_out, &seg->ops[k]);
        moonlab_ir_free(seg);
    }

    moonlab_ir_circuit_t* chosen = base;
    if (zx_ok) {
        size_t t_zx = count_t_ops(zx_out);
        size_t t_base = count_t_ops(base);
        /* Choose ZX-extracted circuit whenever it achieves <= T-count (strictly fewer T-gates, or
         * equal T-count with <= total ops — guarantees T-count NEVER increases!). */
        if (t_zx < t_base || (t_zx == t_base && zx_out->num_ops <= base->num_ops)) {
            chosen = zx_out;
            moonlab_ir_free(base);
        } else {
            moonlab_ir_free(zx_out);
        }
    } else {
        moonlab_ir_free(zx_out);
    }

    if (out_stats) {
        out_stats->ops_before = ops_before;
        out_stats->ops_after = chosen->num_ops;
        out_stats->t_count_before = t_before;
        out_stats->t_count_after = count_t_ops(chosen);
        out_stats->cancellations = cancels;
        out_stats->phase_merges = merges;
    }
    return chosen;
}

/* =========================================================================
 * Scalable ZX Miter Equivalence Prover (C2^dagger * P * C1 == I)
 * ========================================================================= */

static moonlab_ir_op_t invert_ir_op(const moonlab_ir_op_t* op) {
    moonlab_ir_op_t inv = *op;
    switch (inv.kind) {
        case MOONLAB_IR_S:   inv.kind = MOONLAB_IR_SDG; break;
        case MOONLAB_IR_SDG: inv.kind = MOONLAB_IR_S; break;
        case MOONLAB_IR_T:   inv.kind = MOONLAB_IR_TDG; break;
        case MOONLAB_IR_TDG: inv.kind = MOONLAB_IR_T; break;
        case MOONLAB_IR_RX:
        case MOONLAB_IR_RY:
        case MOONLAB_IR_RZ:  inv.angle = -inv.angle; break;
        default: break;
    }
    return inv;
}

ir_zx_miter_status_t ir_zx_check_miter(const moonlab_ir_circuit_t* c1,
                                       const moonlab_ir_circuit_t* c2,
                                       const size_t* perm_c2_to_c1,
                                       double tol) {
    (void)tol;
    if (!c1 || !c2 || c1->num_qubits != c2->num_qubits) return IR_ZX_MITER_NOT_EQUIVALENT;
    size_t n = c1->num_qubits;

    /* Reject non-unitary circuits from pure ZX miter */
    for (size_t i = 0; i < c1->num_ops; ++i) {
        if (c1->ops[i].cond_cbit >= 0 || c1->ops[i].kind == MOONLAB_IR_MEASURE ||
            c1->ops[i].kind == MOONLAB_IR_RESET) return IR_ZX_MITER_INCONCLUSIVE;
    }
    for (size_t i = 0; i < c2->num_ops; ++i) {
        if (c2->ops[i].cond_cbit >= 0 || c2->ops[i].kind == MOONLAB_IR_MEASURE ||
            c2->ops[i].kind == MOONLAB_IR_RESET) return IR_ZX_MITER_INCONCLUSIVE;
    }

    /* Build miter circuit M = C2^dagger * P * C1 where P maps c1's output qubit q -> perm[q] */
    zx_graph_t* g = zx_create(n);
    if (!g) return IR_ZX_MITER_INCONCLUSIVE;
    int* wire = (int*)malloc(n * sizeof(int));
    zx_etype_t* wire_et = (zx_etype_t*)malloc(n * sizeof(zx_etype_t));
    if (!wire || !wire_et) { free(wire); free(wire_et); zx_free(g); return IR_ZX_MITER_INCONCLUSIVE; }

    for (size_t q = 0; q < n; ++q) {
        g->inputs[q] = zx_add_vertex(g, ZX_V_IN, 0.0, q);
        wire[q] = g->inputs[q];
        wire_et[q] = ZX_E_SIMPLE;
    }

    /* Apply C1 */
    for (size_t i = 0; i < c1->num_ops; ++i) {
        zx_append_op(g, wire, wire_et, &c1->ops[i]);
    }

    /* Apply output qubit permutation: c1's logical qubit q lives on c2's physical wire perm[q] */
    if (perm_c2_to_c1) {
        int* nw = (int*)malloc(n * sizeof(int));
        zx_etype_t* net = (zx_etype_t*)malloc(n * sizeof(zx_etype_t));
        if (!nw || !net) {
            free(nw); free(net); free(wire); free(wire_et); zx_free(g);
            return IR_ZX_MITER_INCONCLUSIVE;
        }
        for (size_t q = 0; q < n; ++q) {
            size_t p = perm_c2_to_c1[q];
            if (p >= n) {
                free(nw); free(net); free(wire); free(wire_et); zx_free(g);
                return IR_ZX_MITER_INCONCLUSIVE;
            }
            nw[p] = wire[q];
            net[p] = wire_et[q];
        }
        memcpy(wire, nw, n * sizeof(int));
        memcpy(wire_et, net, n * sizeof(zx_etype_t));
        free(nw);
        free(net);
    }

    /* Apply C2^dagger (reversed and inverted ops of C2) */
    for (size_t i = c2->num_ops; i-- > 0u;) {
        moonlab_ir_op_t inv = invert_ir_op(&c2->ops[i]);
        zx_append_op(g, wire, wire_et, &inv);
    }

    for (size_t q = 0; q < n; ++q) {
        g->outputs[q] = zx_add_vertex(g, ZX_V_OUT, 0.0, q);
        zx_add_edge(g, wire[q], g->outputs[q], wire_et[q]);
    }
    free(wire);
    free(wire_et);

    zx_simplify_full(g);

    /* Check if the simplified ZX miter reduced cleanly to pure identity wires in[q] --SIMPLE-- out[q] */
    bool is_identity = true;
    for (size_t q = 0; q < n; ++q) {
        int in_v = g->inputs[q];
        int out_v = g->outputs[q];
        if (g->v[in_v].deg != 1u || g->v[in_v].adj[0].to != out_v ||
            g->v[in_v].adj[0].etype != ZX_E_SIMPLE) {
            is_identity = false;
            break;
        }
    }
    if (is_identity) {
        /* Also ensure zero surviving interior spiders with non-zero phases */
        for (size_t u = 0; u < g->nv; ++u) {
            if (g->v[u].alive && !zx_is_boundary(g, (int)u)) {
                is_identity = false;
                break;
            }
        }
    }

    zx_free(g);
    return is_identity ? IR_ZX_MITER_EQUIVALENT : IR_ZX_MITER_INCONCLUSIVE;
}
