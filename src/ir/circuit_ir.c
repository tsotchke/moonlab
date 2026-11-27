/**
 * @file circuit_ir.c
 * @brief K5 OpenQASM 3, QIR LLVM Emitter, ZX Optimizer, Ross-Selinger Gridsynth,
 *        SABRE Router, QCEC Equivalence Checker, FTQC QRE & Quantum Cryptanalysis (D1).
 *
 * Thin public API facade delegating modular K5 implementations to src/ir/ir_internal/.
 */

#include "circuit_ir.h"
#include "ir_internal/ir_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint64_t ir_rng(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

moonlab_ir_circuit_t* moonlab_ir_create(size_t num_qubits, size_t num_cbits) {
    if (num_qubits == 0u || num_qubits > MOONLAB_ND_MAX_QUBITS) return NULL;
    moonlab_ir_circuit_t* c = (moonlab_ir_circuit_t*)calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->num_qubits = num_qubits;
    c->num_cbits = num_cbits;
    c->cap_ops = 32u;
    c->ops = (moonlab_ir_op_t*)calloc(c->cap_ops, sizeof(moonlab_ir_op_t));
    if (!c->ops) { free(c); return NULL; }
    return c;
}

void moonlab_ir_free(moonlab_ir_circuit_t* c) {
    if (!c) return;
    free(c->ops);
    free(c);
}

moonlab_ir_circuit_t* moonlab_ir_clone(const moonlab_ir_circuit_t* c) {
    if (!c) return NULL;
    moonlab_ir_circuit_t* out = moonlab_ir_create(c->num_qubits, c->num_cbits);
    if (!out) return NULL;
    for (size_t i = 0; i < c->num_ops; ++i) {
        if (moonlab_ir_append(out, &c->ops[i]) != 0) { moonlab_ir_free(out); return NULL; }
    }
    return out;
}

int moonlab_ir_append(moonlab_ir_circuit_t* c, const moonlab_ir_op_t* op) {
    if (!c || !op) return -1;
    if (c->num_ops == c->cap_ops) {
        size_t nc = c->cap_ops ? c->cap_ops * 2u : 32u;
        moonlab_ir_op_t* no = (moonlab_ir_op_t*)realloc(c->ops, nc * sizeof(*no));
        if (!no) return -1;
        c->ops = no;
        c->cap_ops = nc;
    }
    c->ops[c->num_ops++] = *op;
    return 0;
}

/* =========================================================================
 * Delegated K5 Subsystems (src/ir/ir_internal/)
 * ========================================================================= */

moonlab_ir_circuit_t* moonlab_ir_parse_qasm3(const char* qasm_src) {
    return ir_parse_qasm3_impl(qasm_src);
}

char* moonlab_ir_emit_qasm3(const moonlab_ir_circuit_t* c) {
    return ir_emit_qasm3_impl(c);
}

char* moonlab_ir_emit_qir(const moonlab_ir_circuit_t* c, const char* entry_name) {
    return ir_emit_qir_impl(c, entry_name);
}

moonlab_ir_circuit_t* moonlab_ir_optimize_zx(const moonlab_ir_circuit_t* c,
                                             moonlab_opt_stats_t* out_stats) {
    return ir_optimize_zx_impl(c, out_stats);
}

int moonlab_ir_synthesize_rz_clifford_t(double theta, double eps,
                                        moonlab_ir_circuit_t* append_to,
                                        size_t target_qubit,
                                        moonlab_rz_synth_result_t* out_res) {
    return ir_gridsynth_rz_impl(theta, eps, append_to, target_qubit, out_res);
}

moonlab_ir_circuit_t* moonlab_ir_route_sabre(const moonlab_ir_circuit_t* c,
                                             const moonlab_coupling_map_t* map,
                                             double two_qubit_err_rate,
                                             moonlab_sabre_result_t* out_res) {
    return ir_route_sabre_impl(c, map, two_qubit_err_rate, out_res);
}

int moonlab_ir_check_equivalence(const moonlab_ir_circuit_t* c1,
                                 const moonlab_ir_circuit_t* c2,
                                 const size_t* perm_c2_to_c1,
                                 double tol,
                                 bool* out_equivalent,
                                 double* out_process_fidelity) {
    return ir_check_equivalence_impl(c1, c2, perm_c2_to_c1, tol, out_equivalent, out_process_fidelity);
}

/* =========================================================================
 * K0 Execution (Including Dynamic Mid-Circuit Measurement & Classical If)
 * ========================================================================= */

static int projective_measure_k0(moonlab_nd_state_t* st, size_t q, uint64_t* rng, uint8_t* out_bit) {
    const moonlab_nd_pauli_t zop[1] = {MOONLAB_ND_PAULI_Z};
    const size_t qs[1] = {q};
    double ez = 0.0;
    if (moonlab_nd_expectation_pauli(st, zop, qs, 1u, &ez) != MOONLAB_ND_OK) return -1;
    double p1 = 0.5 * (1.0 - ez);
    if (p1 < 0.0) p1 = 0.0;
    if (p1 > 1.0) p1 = 1.0;
    double u = (double)(ir_rng(rng) >> 11) * (1.0 / 9007199254740992.0);
    uint8_t outcome = (u < p1) ? 1u : 0u;
    double prob = outcome ? p1 : (1.0 - p1);
    if (prob < 1e-14) { outcome ^= 1u; prob = 1.0 - prob; }
    double inv_sqrt_p = 1.0 / sqrt(prob);
    if (outcome == 0u) {
        if (moonlab_nd_apply_1q(st, q, inv_sqrt_p, 0.0, 0.0, 0.0) != MOONLAB_ND_OK) return -1;
    } else {
        if (moonlab_nd_apply_1q(st, q, 0.0, 0.0, 0.0, inv_sqrt_p) != MOONLAB_ND_OK) return -1;
    }
    *out_bit = outcome;
    return 0;
}

int moonlab_ir_execute_k0(const moonlab_ir_circuit_t* c,
                          moonlab_nd_state_t* state,
                          uint8_t* cbits_out,
                          uint64_t seed) {
    if (!c || !state) return -1;
    uint8_t cbits[256] = {0};
    uint64_t rng = seed ? seed : 0xCAFE2026ULL;
    for (size_t i = 0; i < c->num_ops; ++i) {
        const moonlab_ir_op_t* op = &c->ops[i];
        if (op->cond_cbit >= 0 && op->cond_cbit < 256) {
            if ((int)cbits[op->cond_cbit] != op->cond_val) continue;
        }
        moonlab_nd_status_t st = MOONLAB_ND_OK;
        switch (op->kind) {
            case MOONLAB_IR_H:    st = moonlab_nd_apply_h(state, op->qubits[0]); break;
            case MOONLAB_IR_X:    st = moonlab_nd_apply_x(state, op->qubits[0]); break;
            case MOONLAB_IR_Y:    st = moonlab_nd_apply_1q(state, op->qubits[0], 0.0, -1.0 * I, 1.0 * I, 0.0); break;
            case MOONLAB_IR_Z:    st = moonlab_nd_apply_z(state, op->qubits[0]); break;
            case MOONLAB_IR_S:    st = moonlab_nd_apply_s(state, op->qubits[0]); break;
            case MOONLAB_IR_SDG:  st = moonlab_nd_apply_1q(state, op->qubits[0], 1.0, 0.0, 0.0, -1.0 * I); break;
            case MOONLAB_IR_T:    st = moonlab_nd_apply_t(state, op->qubits[0]); break;
            case MOONLAB_IR_TDG:  st = moonlab_nd_apply_1q(state, op->qubits[0], 1.0, 0.0, 0.0, cexp(-I * M_PI / 4.0)); break;
            case MOONLAB_IR_RX:   st = moonlab_nd_apply_rx(state, op->qubits[0], op->angle); break;
            case MOONLAB_IR_RY:   st = moonlab_nd_apply_ry(state, op->qubits[0], op->angle); break;
            case MOONLAB_IR_RZ:   st = moonlab_nd_apply_rz(state, op->qubits[0], op->angle); break;
            case MOONLAB_IR_CX:   st = moonlab_nd_apply_cnot(state, op->qubits[0], op->qubits[1]); break;
            case MOONLAB_IR_CZ:   st = moonlab_nd_apply_cz(state, op->qubits[0], op->qubits[1]); break;
            case MOONLAB_IR_SWAP: {
                static const double _Complex sw[16] = {1,0,0,0, 0,0,1,0, 0,1,0,0, 0,0,0,1};
                st = moonlab_nd_apply_2q(state, op->qubits[0], op->qubits[1], sw);
                break;
            }
            case MOONLAB_IR_CCX: {
                const size_t ctrls[2] = {op->qubits[0], op->qubits[1]};
                st = moonlab_nd_apply_mcx(state, ctrls, 2u, op->qubits[2]);
                break;
            }
            case MOONLAB_IR_MEASURE: {
                uint8_t bit = 0u;
                if (projective_measure_k0(state, op->qubits[0], &rng, &bit) != 0) return -1;
                if (op->cbit < 256u) cbits[op->cbit] = bit;
                break;
            }
            case MOONLAB_IR_RESET: {
                uint8_t bit = 0u;
                if (projective_measure_k0(state, op->qubits[0], &rng, &bit) != 0) return -1;
                if (bit == 1u) st = moonlab_nd_apply_x(state, op->qubits[0]);
                break;
            }
        }
        if (st != MOONLAB_ND_OK) return -1;
    }
    if (cbits_out && c->num_cbits > 0u) {
        size_t lim = c->num_cbits < 256u ? c->num_cbits : 256u;
        memcpy(cbits_out, cbits, lim);
    }
    return 0;
}

/* =========================================================================
 * FTQC Resource Estimator & Quantum Cryptanalysis Suite (K5 + D1)
 * ========================================================================= */

int moonlab_qre_estimate_circuit(const moonlab_ir_circuit_t* c,
                                 double physical_error_rate,
                                 double cycle_time_us,
                                 double target_algo_err,
                                 moonlab_ftqc_resource_est_t* out) {
    if (!c || !out || physical_error_rate <= 0.0 || physical_error_rate >= 0.01) return -1;
    size_t t_cnt = 0u, tof_cnt = 0u, clif_cnt = 0u;
    for (size_t i = 0; i < c->num_ops; ++i) {
        switch (c->ops[i].kind) {
            case MOONLAB_IR_T:
            case MOONLAB_IR_TDG: t_cnt++; break;
            case MOONLAB_IR_CCX: tof_cnt++; t_cnt += 4u; break;
            case MOONLAB_IR_RX:
            case MOONLAB_IR_RY:
            case MOONLAB_IR_RZ:  t_cnt += 32u; break;
            default:             clif_cnt++; break;
        }
    }
    double p_thresh = 0.01;
    double n_ops = (double)(t_cnt + clif_cnt + 1u);
    double p_log_needed = target_algo_err / (n_ops * (double)c->num_qubits);
    size_t d = 3u;
    while (d < 61u && 0.1 * pow(physical_error_rate / p_thresh, 0.5 * (double)(d + 1u)) > p_log_needed) {
        d += 2u;
    }
    size_t phys_per_log_sc = 2u * d * d;
    size_t data_phys_sc = c->num_qubits * phys_per_log_sc;
    size_t factory_15to1 = 15u * phys_per_log_sc;
    size_t factory_cult = 2u * ((3u * d * d + 1u) / 4u) * 2u;
    size_t blocks_qldpc = (c->num_qubits + 11u) / 12u;
    size_t phys_qldpc = blocks_qldpc * 288u + factory_cult;

    out->logical_qubits = c->num_qubits;
    out->t_count = t_cnt;
    out->toffoli_count = tof_cnt;
    out->clifford_count = clif_cnt;
    out->code_distance = d;
    out->phys_qubits_surface_15to1 = data_phys_sc + factory_15to1;
    out->phys_qubits_cultivation = data_phys_sc + factory_cult;
    out->phys_qubits_qldpc = phys_qldpc;
    out->runtime_sec_surface = (double)(t_cnt + 1u) * (double)(6u * d) * (cycle_time_us * 1e-6);
    out->runtime_sec_cultivation = (double)(t_cnt + 1u) * (double)(3u * d) * (cycle_time_us * 1e-6);
    return 0;
}

int moonlab_cryptanalysis_estimate(moonlab_crypto_target_t target,
                                   size_t param_bits,
                                   double maxdepth_log2,
                                   moonlab_cryptanalysis_report_t* out) {
    if (!out || param_bits == 0u) return -1;
    memset(out, 0, sizeof(*out));
    out->target = target;
    out->bit_security_param = param_bits;
    double n = (double)param_bits;

    switch (target) {
        case MOONLAB_CRYPTO_SHOR_RSA: {
            double toff = 0.3 * n * n * n / log2(n + 2.0);
            out->logical_qubits = 3u * param_bits + 2u;
            out->log2_t_gates = log2(4.0 * toff);
            out->log2_t_depth = log2(toff);
            out->phys_qubits_1e3 = (double)out->logical_qubits * 2.0 * 27.0 * 27.0 + 4.0e6;
            out->runtime_hours_1e3 = (toff * 27e-6) / 3600.0;
            out->post_quantum_bits = out->log2_t_gates;
            break;
        }
        case MOONLAB_CRYPTO_REGEV_RSA: {
            double gates_per_run = 64.0 * pow(n, 1.5) * log2(n + 2.0);
            double total_gates = gates_per_run * sqrt(n);
            out->logical_qubits = (size_t)(12.0 * pow(n, 1.5));
            out->log2_t_gates = log2(4.0 * total_gates);
            out->log2_t_depth = log2(gates_per_run);
            out->phys_qubits_1e3 = (double)out->logical_qubits * 2.0 * 25.0 * 25.0;
            out->runtime_hours_1e3 = (total_gates * 25e-6) / 3600.0;
            out->post_quantum_bits = out->log2_t_gates;
            break;
        }
        case MOONLAB_CRYPTO_SHOR_ECDLP: {
            double toff = 448.0 * n * n * n;
            out->logical_qubits = 9u * param_bits + 2u;
            out->log2_t_gates = log2(4.0 * toff);
            out->log2_t_depth = log2(toff);
            out->phys_qubits_1e3 = (double)out->logical_qubits * 2.0 * 25.0 * 25.0;
            out->runtime_hours_1e3 = (toff * 25e-6) / 3600.0;
            out->post_quantum_bits = out->log2_t_gates;
            break;
        }
        case MOONLAB_CRYPTO_GROVER_AES: {
            double oracle_t_depth = (param_bits <= 128u) ? 10.0 : ((param_bits <= 192u) ? 10.5 : 11.0);
            double oracle_t_gates = (param_bits <= 128u) ? 19.5 : ((param_bits <= 192u) ? 20.0 : 20.5);
            double ideal_iters_log2 = 0.5 * n;
            double maxd = (maxdepth_log2 > oracle_t_depth) ? maxdepth_log2 : 64.0;
            double parallel_log2 = fmax(0.0, 2.0 * (ideal_iters_log2 + oracle_t_depth - maxd));
            out->logical_qubits = (param_bits <= 128u) ? 2953u : ((param_bits <= 192u) ? 4449u : 6681u);
            out->log2_t_depth = fmin(ideal_iters_log2 + oracle_t_depth, maxd);
            out->log2_t_gates = oracle_t_gates + ideal_iters_log2 + 0.5 * parallel_log2;
            out->phys_qubits_1e3 = (double)out->logical_qubits * 2000.0 * pow(2.0, fmin(parallel_log2, 40.0));
            out->runtime_hours_1e3 = pow(2.0, fmin(out->log2_t_depth, 80.0)) * 1e-6 / 3600.0;
            out->post_quantum_bits = out->log2_t_gates;
            break;
        }
        case MOONLAB_CRYPTO_GROVER_SHA: {
            double ideal_log2 = 0.5 * n;
            out->logical_qubits = 2400u;
            out->log2_t_depth = fmin(ideal_log2 + 17.0, maxdepth_log2 > 0.0 ? maxdepth_log2 : 64.0);
            out->log2_t_gates = ideal_log2 + 20.0;
            out->post_quantum_bits = out->log2_t_gates;
            break;
        }
        case MOONLAB_CRYPTO_BKZ_CORE_SVP: {
            out->logical_qubits = (size_t)(0.5 * n * log2(n + 2.0));
            out->log2_t_gates = 0.257 * n;
            out->log2_t_depth = 0.257 * n;
            out->post_quantum_bits = 0.257 * n;
            break;
        }
    }
    return 0;
}
