/**
 * @file ir_sabre_qcec.c
 * @brief Real DAG-Based Bidirectional SABRE Hardware Router (Li et al. ASPLOS 2019)
 *        and Scalable Multi-Strategy Quantum Circuit Equivalence Checker (QCEC).
 */

#include "ir_internal.h"
#include "../../backends/clifford/clifford.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Real DAG-Based Bidirectional SABRE Router
 * ========================================================================= */

typedef struct sabre_dag {
    size_t n_ops;
    size_t n_qubits;
    size_t* pred_count;
    size_t* succ_head;
    size_t* succ_next;
    size_t* succ_to;
    size_t n_edges;
} sabre_dag_t;

static sabre_dag_t* sabre_dag_build(const moonlab_ir_circuit_t* c, bool reverse) {
    size_t m = c->num_ops;
    size_t n = c->num_qubits;
    sabre_dag_t* d = (sabre_dag_t*)calloc(1, sizeof(*d));
    if (!d) return NULL;
    d->n_ops = m;
    d->n_qubits = n;
    size_t max_edges = m * 3u + 1u;
    d->pred_count = (size_t*)calloc(m + 1u, sizeof(size_t));
    d->succ_head = (size_t*)malloc((m + 1u) * sizeof(size_t));
    d->succ_next = (size_t*)malloc(max_edges * sizeof(size_t));
    d->succ_to = (size_t*)malloc(max_edges * sizeof(size_t));
    size_t* last_on_q = (size_t*)malloc(n * sizeof(size_t));
    if (!d->pred_count || !d->succ_head || !d->succ_next || !d->succ_to || !last_on_q) {
        free(last_on_q);
        free(d->pred_count); free(d->succ_head); free(d->succ_next); free(d->succ_to); free(d);
        return NULL;
    }

    for (size_t i = 0; i < m; ++i) d->succ_head[i] = (size_t)-1;
    for (size_t q = 0; q < n; ++q) last_on_q[q] = (size_t)-1;

    for (size_t step = 0; step < m; ++step) {
        size_t idx = reverse ? (m - 1u - step) : step;
        const moonlab_ir_op_t* op = &c->ops[idx];
        for (size_t qi = 0; qi < op->num_qubits && qi < 3u; ++qi) {
            size_t q = op->qubits[qi];
            if (q >= n) continue;
            size_t prev = last_on_q[q];
            if (prev != (size_t)-1 && prev != idx) {
                /* Avoid duplicate edge between the same pair of multi-qubit ops */
                bool dup = false;
                for (size_t e = d->succ_head[prev]; e != (size_t)-1; e = d->succ_next[e]) {
                    if (d->succ_to[e] == idx) { dup = true; break; }
                }
                if (!dup && d->n_edges < max_edges) {
                    size_t eid = d->n_edges++;
                    d->succ_to[eid] = idx;
                    d->succ_next[eid] = d->succ_head[prev];
                    d->succ_head[prev] = eid;
                    d->pred_count[idx]++;
                }
            }
            last_on_q[q] = idx;
        }
    }

    free(last_on_q);
    return d;
}

static void sabre_dag_free(sabre_dag_t* d) {
    if (!d) return;
    free(d->pred_count);
    free(d->succ_head);
    free(d->succ_next);
    free(d->succ_to);
    free(d);
}

static void compute_apsp(const moonlab_coupling_map_t* map, int dist[64][64]) {
    size_t P = map->num_phys_qubits;
    for (size_t i = 0; i < P; ++i)
        for (size_t j = 0; j < P; ++j)
            dist[i][j] = (i == j) ? 0 : 10000;
    for (size_t e = 0; e < map->num_edges; ++e) {
        size_t u = map->edges_u[e], v = map->edges_v[e];
        if (u < P && v < P) { dist[u][v] = 1; dist[v][u] = 1; }
    }
    for (size_t k = 0; k < P; ++k)
        for (size_t i = 0; i < P; ++i)
            for (size_t j = 0; j < P; ++j)
                if (dist[i][k] + dist[k][j] < dist[i][j])
                    dist[i][j] = dist[i][k] + dist[k][j];
}

static bool sabre_gate_executable(const moonlab_ir_op_t* op, const size_t l2p[64], const int dist[64][64]) {
    if (op->num_qubits <= 1u) return true;
    if (op->num_qubits == 2u) {
        return dist[l2p[op->qubits[0]]][l2p[op->qubits[1]]] <= 1;
    }
    /* 3Q gate (CCX): require pairwise connectivity between (q0,q2) and (q1,q2) */
    return dist[l2p[op->qubits[0]]][l2p[op->qubits[2]]] <= 1 &&
           dist[l2p[op->qubits[1]]][l2p[op->qubits[2]]] <= 1;
}

static double sabre_gate_dist(const moonlab_ir_op_t* op, const size_t l2p[64], const int dist[64][64]) {
    if (op->num_qubits == 2u) return (double)dist[l2p[op->qubits[0]]][l2p[op->qubits[1]]];
    if (op->num_qubits == 3u) {
        return (double)(dist[l2p[op->qubits[0]]][l2p[op->qubits[2]]] +
                        dist[l2p[op->qubits[1]]][l2p[op->qubits[2]]]);
    }
    return 0.0;
}

/* Single DAG-based SABRE routing pass (forward or backward) starting from init_l2p */
static size_t sabre_run_pass(const moonlab_ir_circuit_t* c,
                             const moonlab_coupling_map_t* map,
                             const int dist[64][64],
                             bool reverse,
                             const size_t init_l2p[64],
                             size_t out_l2p[64],
                             moonlab_ir_circuit_t* emit_out) {
    size_t P = map->num_phys_qubits;
    size_t m = c->num_ops;
    size_t l2p[64], p2l[64];
    for (size_t i = 0; i < P; ++i) { l2p[i] = init_l2p[i]; p2l[init_l2p[i]] = i; }

    if (m == 0u) {
        memcpy(out_l2p, l2p, 64u * sizeof(size_t));
        return 0u;
    }

    sabre_dag_t* dag = sabre_dag_build(c, reverse);
    if (!dag) {
        memcpy(out_l2p, l2p, 64u * sizeof(size_t));
        return 0u;
    }

    size_t* indeg = (size_t*)malloc(m * sizeof(size_t));
    size_t* front = (size_t*)malloc(m * sizeof(size_t));
    uint8_t* in_ext = (uint8_t*)calloc(m, 1u);
    size_t* ext_set = (size_t*)malloc(m * sizeof(size_t));
    size_t* bfs_q = (size_t*)malloc(m * sizeof(size_t));
    if (!indeg || !front || !in_ext || !ext_set || !bfs_q) {
        free(indeg); free(front); free(in_ext); free(ext_set); free(bfs_q);
        sabre_dag_free(dag);
        memcpy(out_l2p, l2p, 64u * sizeof(size_t));
        return 0u;
    }

    memcpy(indeg, dag->pred_count, m * sizeof(size_t));
    size_t f_len = 0u;
    for (size_t i = 0; i < m; ++i) {
        if (indeg[i] == 0u) front[f_len++] = i;
    }

    double decay[64];
    for (size_t i = 0; i < P; ++i) decay[i] = 1.0;

    size_t swaps = 0u;
    size_t step_since_reset = 0u;
    const double W_EXT = 0.5;
    const size_t E_MAX = 20u;

    size_t guard = 0u;
    while (f_len > 0u && guard++ < (m + 1u) * P * 4u) {
        /* 1. Greedily execute all ready gates in front layer F */
        bool progressed = true;
        while (progressed) {
            progressed = false;
            size_t write_idx = 0u;
            for (size_t fi = 0; fi < f_len; ++fi) {
                size_t g = front[fi];
                const moonlab_ir_op_t* op = &c->ops[g];
                if (sabre_gate_executable(op, l2p, dist)) {
                    if (emit_out) {
                        moonlab_ir_op_t mapped = *op;
                        for (size_t qi = 0; qi < mapped.num_qubits && qi < 3u; ++qi) {
                            mapped.qubits[qi] = l2p[mapped.qubits[qi]];
                        }
                        moonlab_ir_append(emit_out, &mapped);
                    }
                    for (size_t e = dag->succ_head[g]; e != (size_t)-1; e = dag->succ_next[e]) {
                        size_t s = dag->succ_to[e];
                        if (indeg[s] > 0u && --indeg[s] == 0u) {
                            front[f_len++] = s;
                        }
                    }
                    progressed = true;
                } else {
                    front[write_idx++] = g;
                }
            }
            f_len = write_idx;
        }
        if (f_len == 0u) break;

        /* 2. Build lookahead extended set E via BFS from front layer F */
        size_t e_len = 0u, q_head = 0u, q_tail = 0u;
        for (size_t fi = 0; fi < f_len; ++fi) {
            size_t g = front[fi];
            for (size_t e = dag->succ_head[g]; e != (size_t)-1; e = dag->succ_next[e]) {
                size_t s = dag->succ_to[e];
                if (!in_ext[s]) { in_ext[s] = 1u; bfs_q[q_tail++] = s; }
            }
        }
        while (q_head < q_tail && e_len < E_MAX) {
            size_t g = bfs_q[q_head++];
            if (c->ops[g].num_qubits >= 2u) ext_set[e_len++] = g;
            for (size_t e = dag->succ_head[g]; e != (size_t)-1; e = dag->succ_next[e]) {
                size_t s = dag->succ_to[e];
                if (!in_ext[s] && q_tail < m) { in_ext[s] = 1u; bfs_q[q_tail++] = s; }
            }
        }
        for (size_t qi = 0; qi < q_tail; ++qi) in_ext[bfs_q[qi]] = 0u;

        /* 3. Mark physical qubits active in F */
        uint8_t active_p[64] = {0};
        for (size_t fi = 0; fi < f_len; ++fi) {
            const moonlab_ir_op_t* op = &c->ops[front[fi]];
            for (size_t qi = 0; qi < op->num_qubits && qi < 3u; ++qi) {
                active_p[l2p[op->qubits[qi]]] = 1u;
            }
        }

        /* 4. Score all candidate SWAPs touching F using exact SABRE heuristic H(swap) */
        size_t best_u = map->edges_u[0], best_v = map->edges_v[0];
        double best_H = 1e30;
        for (size_t ei = 0; ei < map->num_edges; ++ei) {
            size_t u = map->edges_u[ei], v = map->edges_v[ei];
            if (u >= P || v >= P || (!active_p[u] && !active_p[v])) continue;

            /* Tentatively swap u <-> v */
            size_t lu = p2l[u], lv = p2l[v];
            l2p[lu] = v; l2p[lv] = u;

            double sum_F = 0.0;
            for (size_t fi = 0; fi < f_len; ++fi) {
                sum_F += sabre_gate_dist(&c->ops[front[fi]], l2p, dist);
            }
            double sum_E = 0.0;
            for (size_t xi = 0; xi < e_len; ++xi) {
                sum_E += sabre_gate_dist(&c->ops[ext_set[xi]], l2p, dist);
            }
            double max_dec = decay[u] > decay[v] ? decay[u] : decay[v];
            double H = max_dec * ((sum_F / (double)f_len) +
                                  (e_len > 0u ? (W_EXT * sum_E / (double)e_len) : 0.0));

            /* Revert tentative swap */
            l2p[lu] = u; l2p[lv] = v;

            if (H < best_H - 1e-12) {
                best_H = H;
                best_u = u;
                best_v = v;
            }
        }

        /* 5. Commit best SWAP(best_u, best_v) and update layout + decay */
        if (emit_out) {
            moonlab_ir_op_t sw = {.kind = MOONLAB_IR_SWAP, .qubits = {best_u, best_v, 0u},
                                  .num_qubits = 2u, .cond_cbit = -1};
            moonlab_ir_append(emit_out, &sw);
        }
        size_t lu = p2l[best_u], lv = p2l[best_v];
        p2l[best_u] = lv; p2l[best_v] = lu;
        l2p[lu] = best_v; l2p[lv] = best_u;
        decay[best_u] += 0.001;
        decay[best_v] += 0.001;
        swaps++;
        if (++step_since_reset >= 5u) {
            for (size_t i = 0; i < P; ++i) decay[i] = 1.0;
            step_since_reset = 0u;
        }
    }

    memcpy(out_l2p, l2p, 64u * sizeof(size_t));
    free(indeg); free(front); free(in_ext); free(ext_set); free(bfs_q);
    sabre_dag_free(dag);
    return swaps;
}

/* Emit a minimal greedy token-swapping network moving identity -> target_l2p along coupling edges */
static size_t emit_layout_prep_swaps(const moonlab_coupling_map_t* map,
                                     const int dist[64][64],
                                     const size_t target_l2p[64],
                                     moonlab_ir_circuit_t* out) {
    size_t P = map->num_phys_qubits;
    size_t l2p[64], p2l[64];
    for (size_t i = 0; i < P; ++i) { l2p[i] = i; p2l[i] = i; }

    size_t swaps = 0u;
    for (size_t guard = 0; guard < P * P * 2u; ++guard) {
        size_t cur_dist = 0u;
        for (size_t l = 0; l < P; ++l) cur_dist += (size_t)dist[l2p[l]][target_l2p[l]];
        if (cur_dist == 0u) break;

        size_t best_u = 0u, best_v = 0u;
        int best_gain = -1000000;
        for (size_t ei = 0; ei < map->num_edges; ++ei) {
            size_t u = map->edges_u[ei], v = map->edges_v[ei];
            if (u >= P || v >= P) continue;
            size_t lu = p2l[u], lv = p2l[v];
            int before = dist[u][target_l2p[lu]] + dist[v][target_l2p[lv]];
            int after = dist[v][target_l2p[lu]] + dist[u][target_l2p[lv]];
            int gain = before - after;
            if (gain > best_gain) { best_gain = gain; best_u = u; best_v = v; }
        }
        if (best_gain <= 0) {
            /* Break cycle: find first misplaced logical qubit and step it one edge closer */
            bool moved = false;
            for (size_t l = 0; l < P && !moved; ++l) {
                if (l2p[l] == target_l2p[l]) continue;
                size_t u = l2p[l];
                for (size_t ei = 0; ei < map->num_edges; ++ei) {
                    size_t a = map->edges_u[ei], b = map->edges_v[ei];
                    size_t nb = (a == u) ? b : ((b == u) ? a : P);
                    if (nb < P && dist[nb][target_l2p[l]] < dist[u][target_l2p[l]]) {
                        best_u = u; best_v = nb; moved = true; break;
                    }
                }
            }
            if (!moved) break;
        }
        if (out) {
            moonlab_ir_op_t sw = {.kind = MOONLAB_IR_SWAP, .qubits = {best_u, best_v, 0u},
                                  .num_qubits = 2u, .cond_cbit = -1};
            moonlab_ir_append(out, &sw);
        }
        size_t lu = p2l[best_u], lv = p2l[best_v];
        p2l[best_u] = lv; p2l[best_v] = lu;
        l2p[lu] = best_v; l2p[lv] = best_u;
        swaps++;
    }
    return swaps;
}

static size_t compute_cx_depth(const moonlab_ir_circuit_t* c) {
    size_t depth_q[64] = {0};
    size_t max_d = 0u;
    for (size_t i = 0; i < c->num_ops; ++i) {
        const moonlab_ir_op_t* op = &c->ops[i];
        size_t d = 0u;
        for (size_t qi = 0; qi < op->num_qubits && qi < 3u; ++qi) {
            if (op->qubits[qi] < 64u && depth_q[op->qubits[qi]] > d) d = depth_q[op->qubits[qi]];
        }
        size_t inc = (op->kind == MOONLAB_IR_SWAP) ? 3u : 1u;
        d += inc;
        for (size_t qi = 0; qi < op->num_qubits && qi < 3u; ++qi) {
            if (op->qubits[qi] < 64u) depth_q[op->qubits[qi]] = d;
        }
        if (d > max_d) max_d = d;
    }
    return max_d;
}

moonlab_ir_circuit_t* ir_route_sabre_impl(const moonlab_ir_circuit_t* c,
                                          const moonlab_coupling_map_t* map,
                                          double two_qubit_err_rate,
                                          moonlab_sabre_result_t* out_res) {
    if (!c || !map || map->num_phys_qubits < c->num_qubits || map->num_phys_qubits > 64u ||
        map->num_edges == 0u || !map->edges_u || !map->edges_v) return NULL;
    size_t P = map->num_phys_qubits;
    int dist[64][64];
    compute_apsp(map, dist);

    /* Reject disconnected components if any multi-qubit gate requires routing across them */
    for (size_t i = 0; i < c->num_ops; ++i) {
        const moonlab_ir_op_t* op = &c->ops[i];
        if (op->num_qubits == 2u) {
            if (op->qubits[0] >= P || op->qubits[1] >= P ||
                dist[op->qubits[0]][op->qubits[1]] >= 10000) return NULL;
        } else if (op->num_qubits == 3u) {
            if (op->qubits[0] >= P || op->qubits[1] >= P || op->qubits[2] >= P ||
                dist[op->qubits[0]][op->qubits[2]] >= 10000 ||
                dist[op->qubits[1]][op->qubits[2]] >= 10000) return NULL;
        }
    }

    size_t id_layout[64], fwd1_layout[64], opt_init_layout[64], final_A[64], final_B[64];
    for (size_t i = 0; i < 64u; ++i) id_layout[i] = i;

    /* Bidirectional SABRE layout search: Forward -> Backward -> Forward */
    sabre_run_pass(c, map, dist, false, id_layout, fwd1_layout, NULL);
    sabre_run_pass(c, map, dist, true, fwd1_layout, opt_init_layout, NULL);

    /* Candidate A: Direct DAG-SABRE forward pass from identity layout */
    moonlab_ir_circuit_t* circ_A = moonlab_ir_create(P, c->num_cbits);
    if (!circ_A) return NULL;
    size_t swaps_A = sabre_run_pass(c, map, dist, false, id_layout, final_A, circ_A);

    /* Candidate B: Initial layout prep (id -> opt_init) + DAG-SABRE forward pass from opt_init.
     * Prepending id -> opt_init guarantees exact input-basis equivalence U_routed = P_final * U_orig! */
    moonlab_ir_circuit_t* circ_B = moonlab_ir_create(P, c->num_cbits);
    size_t swaps_B = swaps_A + 1u;
    if (circ_B) {
        size_t prep_sw = emit_layout_prep_swaps(map, dist, opt_init_layout, circ_B);
        size_t body_sw = sabre_run_pass(c, map, dist, false, opt_init_layout, final_B, circ_B);
        swaps_B = prep_sw + body_sw;
    }

    moonlab_ir_circuit_t* chosen = circ_A;
    size_t chosen_swaps = swaps_A;
    const size_t* chosen_final = final_A;
    if (circ_B && swaps_B < swaps_A) {
        chosen = circ_B;
        chosen_swaps = swaps_B;
        chosen_final = final_B;
        moonlab_ir_free(circ_A);
    } else {
        moonlab_ir_free(circ_B);
    }

    if (out_res) {
        memset(out_res, 0, sizeof(*out_res));
        out_res->swaps_inserted = chosen_swaps;
        out_res->cx_depth_after = compute_cx_depth(chosen);
        double p = (two_qubit_err_rate > 0.0 && two_qubit_err_rate < 1.0) ? two_qubit_err_rate : 0.0;
        out_res->added_error_overhead = 1.0 - pow(1.0 - p, 3.0 * (double)chosen_swaps);
        for (size_t i = 0; i < c->num_qubits; ++i) out_res->final_layout[i] = chosen_final[i];
    }
    return chosen;
}

/* =========================================================================
 * Scalable Multi-Strategy Quantum Circuit Equivalence Checker (QCEC)
 *   Strategy 1: Exact Aaronson-Gottesman Clifford Tableau Equivalence (O(n^2 |C|), n=100+)
 *   Strategy 2: Scalable ZX-Calculus Miter Reduction (C2^dagger P C1 -> I, n=50+)
 *   Strategy 3: Randomized Fast Stabilizer / Sparse Probe Falsifier (arbitrary n)
 *   Strategy 4: Exact Dense Statevector Trace Fidelity (n <= 12)
 * ========================================================================= */

static bool is_pure_clifford_circuit(const moonlab_ir_circuit_t* c) {
    for (size_t i = 0; i < c->num_ops; ++i) {
        if (c->ops[i].cond_cbit >= 0) return false;
        switch (c->ops[i].kind) {
            case MOONLAB_IR_H:
            case MOONLAB_IR_X:
            case MOONLAB_IR_Y:
            case MOONLAB_IR_Z:
            case MOONLAB_IR_S:
            case MOONLAB_IR_SDG:
            case MOONLAB_IR_CX:
            case MOONLAB_IR_CZ:
            case MOONLAB_IR_SWAP:
                break;
            default:
                return false;
        }
    }
    return true;
}

static bool apply_clifford_circuit(clifford_tableau_t* tab, const moonlab_ir_circuit_t* c) {
    for (size_t i = 0; i < c->num_ops; ++i) {
        const moonlab_ir_op_t* op = &c->ops[i];
        clifford_error_t err = CLIFFORD_SUCCESS;
        switch (op->kind) {
            case MOONLAB_IR_H:    err = clifford_h(tab, op->qubits[0]); break;
            case MOONLAB_IR_X:    err = clifford_x(tab, op->qubits[0]); break;
            case MOONLAB_IR_Y:    err = clifford_y(tab, op->qubits[0]); break;
            case MOONLAB_IR_Z:    err = clifford_z(tab, op->qubits[0]); break;
            case MOONLAB_IR_S:    err = clifford_s(tab, op->qubits[0]); break;
            case MOONLAB_IR_SDG:  err = clifford_s_dag(tab, op->qubits[0]); break;
            case MOONLAB_IR_CX:   err = clifford_cnot(tab, op->qubits[0], op->qubits[1]); break;
            case MOONLAB_IR_CZ:   err = clifford_cz(tab, op->qubits[0], op->qubits[1]); break;
            case MOONLAB_IR_SWAP: err = clifford_swap(tab, op->qubits[0], op->qubits[1]); break;
            default: return false;
        }
        if (err != CLIFFORD_SUCCESS) return false;
    }
    return true;
}

/* Exact O(n^2 |C|) Heisenberg-picture Clifford equivalence check for arbitrary n! */
static bool check_clifford_exact(const moonlab_ir_circuit_t* c1,
                                 const moonlab_ir_circuit_t* c2,
                                 const size_t* perm_c2_to_c1,
                                 bool* out_eq) {
    size_t n = c1->num_qubits;
    clifford_tableau_t* t1 = clifford_tableau_create(n);
    clifford_tableau_t* t2 = clifford_tableau_create(n);
    uint8_t* p1 = (uint8_t*)malloc(n);
    uint8_t* p2 = (uint8_t*)malloc(n);
    if (!t1 || !t2 || !p1 || !p2) {
        clifford_tableau_free(t1); clifford_tableau_free(t2); free(p1); free(p2);
        return false;
    }

    bool ok = apply_clifford_circuit(t1, c1) && apply_clifford_circuit(t2, c2);
    if (!ok) {
        clifford_tableau_free(t1); clifford_tableau_free(t2); free(p1); free(p2);
        return false;
    }

    /* Compare all 2n Heisenberg generators: destabilizers U X_q U^dag and stabilizers U Z_q U^dag */
    bool eq = true;
    for (size_t row = 0; row < 2u * n && eq; ++row) {
        int ph1 = 0, ph2 = 0;
        if (clifford_row_pauli(t1, row, p1, &ph1) != CLIFFORD_SUCCESS ||
            clifford_row_pauli(t2, row, p2, &ph2) != CLIFFORD_SUCCESS) {
            eq = false; break;
        }
        if (ph1 != ph2) { eq = false; break; }
        for (size_t q = 0; q < n; ++q) {
            size_t q2 = perm_c2_to_c1 ? perm_c2_to_c1[q] : q;
            if (q2 >= n || p1[q] != p2[q2]) { eq = false; break; }
        }
    }

    clifford_tableau_free(t1); clifford_tableau_free(t2); free(p1); free(p2);
    *out_eq = eq;
    return true;
}

/* Fast randomized sparse-state falsifier for large n > 12 (catches non-equivalence in O(poly(n))!) */
static bool randomized_sparse_probe_falsifies(const moonlab_ir_circuit_t* c1,
                                              const moonlab_ir_circuit_t* c2,
                                              const size_t* perm_c2_to_c1,
                                              double tol) {
    size_t n = c1->num_qubits;
    moonlab_nd_config_t cfg;
    moonlab_nd_config_default(&cfg);
    cfg.max_nnz = 8192u;
    cfg.prune_threshold = 1e-12;
    cfg.renormalize_after_prune = false;

    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (uint64_t)n;
    const size_t num_probes = 6u;
    double _Complex ref_phase = 0.0;
    bool has_ref_phase = false;

    for (size_t p = 0; p < num_probes; ++p) {
        moonlab_nd_state_t* s1 = moonlab_nd_state_create(n, MOONLAB_STATE_REP_SPARSE, &cfg);
        moonlab_nd_state_t* s2 = moonlab_nd_state_create(n, MOONLAB_STATE_REP_SPARSE, &cfg);
        if (!s1 || !s2) { moonlab_nd_state_free(s1); moonlab_nd_state_free(s2); return false; }

        /* Prepare random computational basis input |b> */
        moonlab_bitvec_t bv;
        moonlab_bitvec_zero(&bv);
        for (size_t q = 0; q < n; ++q) {
            rng = (rng ^ (rng >> 30)) * 0xBF58476D1CE4E5B9ULL + 0x9E3779B97F4A7C15ULL;
            if (p > 0u && (rng & 1ULL)) moonlab_bitvec_set(&bv, q, 1);
        }
        moonlab_nd_set_basis(s1, &bv);
        moonlab_nd_set_basis(s2, &bv);

        int r1 = moonlab_ir_execute_k0(c1, s1, NULL, 1ULL);
        int r2 = moonlab_ir_execute_k0(c2, s2, NULL, 1ULL);
        if (r1 != 0 || r2 != 0) {
            /* Sparse cap hit on deeply entangling non-Clifford circuit: inconclusive, not falsified */
            moonlab_nd_state_free(s1); moonlab_nd_state_free(s2);
            return false;
        }

        /* Compare single-qubit <Z_q> and <X_q> expectations across all n qubits! */
        for (size_t q = 0; q < n; ++q) {
            size_t q2 = perm_c2_to_c1 ? perm_c2_to_c1[q] : q;
            const moonlab_nd_pauli_t zp[1] = {MOONLAB_ND_PAULI_Z};
            const moonlab_nd_pauli_t xp[1] = {MOONLAB_ND_PAULI_X};
            const size_t qa1[1] = {q}, qa2[1] = {q2};
            double ez1 = 0.0, ez2 = 0.0, ex1 = 0.0, ex2 = 0.0;
            if (moonlab_nd_expectation_pauli(s1, zp, qa1, 1u, &ez1) == MOONLAB_ND_OK &&
                moonlab_nd_expectation_pauli(s2, zp, qa2, 1u, &ez2) == MOONLAB_ND_OK) {
                if (fabs(ez1 - ez2) > fmax(tol, 1e-6)) {
                    moonlab_nd_state_free(s1); moonlab_nd_state_free(s2);
                    return true; /* Proved NOT equivalent! */
                }
            }
            if (moonlab_nd_expectation_pauli(s1, xp, qa1, 1u, &ex1) == MOONLAB_ND_OK &&
                moonlab_nd_expectation_pauli(s2, xp, qa2, 1u, &ex2) == MOONLAB_ND_OK) {
                if (fabs(ex1 - ex2) > fmax(tol, 1e-6)) {
                    moonlab_nd_state_free(s1); moonlab_nd_state_free(s2);
                    return true; /* Proved NOT equivalent! */
                }
            }
        }

        /* Also check relative phase consistency across basis probes (catches pure diagonal Z/T/Rz faults!) */
        if (!perm_c2_to_c1) {
            double _Complex ip = 0.0;
            if (moonlab_nd_inner_product(s1, s2, &ip) == MOONLAB_ND_OK) {
                double mag = cabs(ip);
                if (fabs(1.0 - mag) > fmax(tol, 1e-6)) {
                    moonlab_nd_state_free(s1); moonlab_nd_state_free(s2);
                    return true;
                }
                if (!has_ref_phase) { ref_phase = ip; has_ref_phase = true; }
                else if (cabs(ip - ref_phase) > fmax(sqrt(tol), 1e-5)) {
                    moonlab_nd_state_free(s1); moonlab_nd_state_free(s2);
                    return true; /* Different relative phases on two basis states! */
                }
            }
        }

        moonlab_nd_state_free(s1);
        moonlab_nd_state_free(s2);
    }
    return false;
}

/* Fast exact statevector simulator for n <= 12 avoiding per-column K0 allocations */
static void apply_circuit_sv(const moonlab_ir_circuit_t* c, double _Complex* sv, size_t n) {
    size_t dim = (size_t)1u << n;
    const double invs2 = 0.70710678118654752440;
    for (size_t i = 0; i < c->num_ops; ++i) {
        const moonlab_ir_op_t* op = &c->ops[i];
        size_t q0 = op->qubits[0], q1 = op->qubits[1], q2 = op->qubits[2];
        size_t m0 = (size_t)1u << q0;
        switch (op->kind) {
            case MOONLAB_IR_H:
                for (size_t k = 0; k < dim; ++k) if (!(k & m0)) {
                    double _Complex a = sv[k], b = sv[k | m0];
                    sv[k] = (a + b) * invs2; sv[k | m0] = (a - b) * invs2;
                }
                break;
            case MOONLAB_IR_X:
                for (size_t k = 0; k < dim; ++k) if (!(k & m0)) {
                    double _Complex t = sv[k]; sv[k] = sv[k | m0]; sv[k | m0] = t;
                }
                break;
            case MOONLAB_IR_Y:
                for (size_t k = 0; k < dim; ++k) if (!(k & m0)) {
                    double _Complex a = sv[k], b = sv[k | m0];
                    sv[k] = -I * b; sv[k | m0] = I * a;
                }
                break;
            case MOONLAB_IR_Z:
                for (size_t k = 0; k < dim; ++k) if (k & m0) sv[k] = -sv[k];
                break;
            case MOONLAB_IR_S:
                for (size_t k = 0; k < dim; ++k) if (k & m0) sv[k] *= I;
                break;
            case MOONLAB_IR_SDG:
                for (size_t k = 0; k < dim; ++k) if (k & m0) sv[k] *= -I;
                break;
            case MOONLAB_IR_T: {
                double _Complex ph = invs2 + I * invs2;
                for (size_t k = 0; k < dim; ++k) if (k & m0) sv[k] *= ph;
                break;
            }
            case MOONLAB_IR_TDG: {
                double _Complex ph = invs2 - I * invs2;
                for (size_t k = 0; k < dim; ++k) if (k & m0) sv[k] *= ph;
                break;
            }
            case MOONLAB_IR_RX: {
                double cs = cos(0.5 * op->angle), sn = sin(0.5 * op->angle);
                for (size_t k = 0; k < dim; ++k) if (!(k & m0)) {
                    double _Complex a = sv[k], b = sv[k | m0];
                    sv[k] = cs * a - I * sn * b;
                    sv[k | m0] = -I * sn * a + cs * b;
                }
                break;
            }
            case MOONLAB_IR_RY: {
                double cs = cos(0.5 * op->angle), sn = sin(0.5 * op->angle);
                for (size_t k = 0; k < dim; ++k) if (!(k & m0)) {
                    double _Complex a = sv[k], b = sv[k | m0];
                    sv[k] = cs * a - sn * b;
                    sv[k | m0] = sn * a + cs * b;
                }
                break;
            }
            case MOONLAB_IR_RZ: {
                double _Complex p0 = cos(0.5 * op->angle) - I * sin(0.5 * op->angle);
                double _Complex p1 = conj(p0);
                for (size_t k = 0; k < dim; ++k) sv[k] *= (k & m0) ? p1 : p0;
                break;
            }
            case MOONLAB_IR_CX: {
                size_t m1 = (size_t)1u << q1;
                for (size_t k = 0; k < dim; ++k) if ((k & m0) && !(k & m1)) {
                    double _Complex t = sv[k]; sv[k] = sv[k | m1]; sv[k | m1] = t;
                }
                break;
            }
            case MOONLAB_IR_CZ: {
                size_t m1 = (size_t)1u << q1;
                for (size_t k = 0; k < dim; ++k) if ((k & m0) && (k & m1)) sv[k] = -sv[k];
                break;
            }
            case MOONLAB_IR_SWAP: {
                size_t m1 = (size_t)1u << q1;
                for (size_t k = 0; k < dim; ++k) if ((k & m0) && !(k & m1)) {
                    size_t j = (k ^ m0) | m1;
                    double _Complex t = sv[k]; sv[k] = sv[j]; sv[j] = t;
                }
                break;
            }
            case MOONLAB_IR_CCX: {
                size_t m1 = (size_t)1u << q1, m2 = (size_t)1u << q2;
                for (size_t k = 0; k < dim; ++k) if ((k & m0) && (k & m1) && !(k & m2)) {
                    double _Complex t = sv[k]; sv[k] = sv[k | m2]; sv[k | m2] = t;
                }
                break;
            }
            default: break;
        }
    }
}

int ir_check_equivalence_impl(const moonlab_ir_circuit_t* c1,
                              const moonlab_ir_circuit_t* c2,
                              const size_t* perm_c2_to_c1,
                              double tol,
                              bool* out_equivalent,
                              double* out_process_fidelity) {
    if (!c1 || !c2 || c1->num_qubits != c2->num_qubits || !out_equivalent) return -1;
    size_t n = c1->num_qubits;
    if (perm_c2_to_c1) {
        bool* seen = (bool*)calloc(n ? n : 1u, sizeof(bool));
        if (!seen) return -1;
        for (size_t q = 0; q < n; ++q) {
            size_t p = perm_c2_to_c1[q];
            if (p >= n || seen[p]) { free(seen); return -1; }
            seen[p] = true;
        }
        free(seen);
    }

    /* Strategy 1: Exact Clifford Tableau Equivalence (O(n^2 |C|), handles n = 100+ exactly!) */
    if (is_pure_clifford_circuit(c1) && is_pure_clifford_circuit(c2)) {
        bool clif_eq = false;
        if (check_clifford_exact(c1, c2, perm_c2_to_c1, &clif_eq)) {
            *out_equivalent = clif_eq;
            if (out_process_fidelity) *out_process_fidelity = clif_eq ? 1.0 : 0.0;
            return 0;
        }
    }

    /* Strategy 2: Scalable ZX-Calculus Miter Reduction (C2^dag * P * C1 == I, handles n = 50+!) */
    ir_zx_miter_status_t mstat = ir_zx_check_miter(c1, c2, perm_c2_to_c1, tol);
    if (mstat == IR_ZX_MITER_EQUIVALENT) {
        *out_equivalent = true;
        if (out_process_fidelity) *out_process_fidelity = 1.0;
        return 0;
    }

    /* Strategy 3: For n <= 12, exact fast statevector process fidelity |Tr(U1^dag P U2)|^2 / 4^n */
    if (n <= 12u) {
        size_t dim = (size_t)1u << n;
        double _Complex* sv1 = (double _Complex*)malloc(dim * sizeof(double _Complex));
        double _Complex* sv2 = (double _Complex*)malloc(dim * sizeof(double _Complex));
        size_t* perm_idx = perm_c2_to_c1 ? (size_t*)malloc(dim * sizeof(size_t)) : NULL;
        if (!sv1 || !sv2 || (perm_c2_to_c1 && !perm_idx)) {
            free(sv1); free(sv2); free(perm_idx);
            return -1;
        }
        if (perm_c2_to_c1) {
            for (size_t row = 0; row < dim; ++row) {
                size_t p = 0u;
                for (size_t q = 0; q < n; ++q) {
                    if ((row >> q) & 1u) p |= ((size_t)1u << perm_c2_to_c1[q]);
                }
                perm_idx[row] = p;
            }
        }
        double _Complex tr = 0.0;
        for (size_t col = 0; col < dim; ++col) {
            memset(sv1, 0, dim * sizeof(double _Complex));
            memset(sv2, 0, dim * sizeof(double _Complex));
            sv1[col] = 1.0;
            sv2[col] = 1.0;
            apply_circuit_sv(c1, sv1, n);
            apply_circuit_sv(c2, sv2, n);
            for (size_t row = 0; row < dim; ++row) {
                size_t r2 = perm_idx ? perm_idx[row] : row;
                tr += conj(sv1[row]) * sv2[r2];
            }
        }
        free(sv1); free(sv2); free(perm_idx);
        double pfid = (creal(tr) * creal(tr) + cimag(tr) * cimag(tr)) / (double)(dim * dim);
        if (out_process_fidelity) *out_process_fidelity = pfid;
        *out_equivalent = (fabs(1.0 - pfid) <= tol);
        return 0;
    }

    /* Strategy 4: Large n > 12 (ZX miter did not reduce to identity) -> randomized sparse probe falsifier */
    bool falsified = randomized_sparse_probe_falsifies(c1, c2, perm_c2_to_c1, tol);
    if (falsified) {
        *out_equivalent = false;
        if (out_process_fidelity) *out_process_fidelity = 0.0;
        return 0;
    }
    /* Conservative fail-closed result when ZX miter was inconclusive for non-Clifford n > 12 */
    *out_equivalent = false;
    if (out_process_fidelity) *out_process_fidelity = 0.0;
    return 0;
}
