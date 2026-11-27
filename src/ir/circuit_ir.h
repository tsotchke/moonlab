/**
 * @file circuit_ir.h
 * @brief K5 OpenQASM 3 Parser/Emitter, QIR LLVM Emitter, ZX/Phase-Poly Optimizer,
 *        Clifford+T Synthesizer, SABRE Router, QCEC Equivalence Checker, and
 *        FTQC Resource Estimator & Quantum Cryptanalysis Suite (D1).
 *
 * @stability stable
 */

#ifndef MOONLAB_CIRCUIT_IR_H
#define MOONLAB_CIRCUIT_IR_H

#include "../backends/nondense/state_backend.h"
#include "../applications/moonlab_api.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum moonlab_ir_op_kind {
    MOONLAB_IR_H = 0,
    MOONLAB_IR_X,
    MOONLAB_IR_Y,
    MOONLAB_IR_Z,
    MOONLAB_IR_S,
    MOONLAB_IR_SDG,
    MOONLAB_IR_T,
    MOONLAB_IR_TDG,
    MOONLAB_IR_RX,
    MOONLAB_IR_RY,
    MOONLAB_IR_RZ,
    MOONLAB_IR_CX,
    MOONLAB_IR_CZ,
    MOONLAB_IR_SWAP,
    MOONLAB_IR_CCX,
    MOONLAB_IR_MEASURE,
    MOONLAB_IR_RESET
} moonlab_ir_op_kind_t;

typedef struct moonlab_ir_op {
    moonlab_ir_op_kind_t kind;
    size_t qubits[3];
    size_t num_qubits;
    double angle;
    size_t cbit;         /* Target classical bit for MEASURE */
    int cond_cbit;       /* >= 0 if guarded by `if (c[cond_cbit] == cond_val)` */
    int cond_val;
} moonlab_ir_op_t;

typedef struct moonlab_ir_circuit {
    size_t num_qubits;
    size_t num_cbits;
    moonlab_ir_op_t* ops;
    size_t num_ops;
    size_t cap_ops;
} moonlab_ir_circuit_t;

/* Lifecycle & construction */
/** @stability beta */
MOONLAB_API moonlab_ir_circuit_t* moonlab_ir_create(size_t num_qubits, size_t num_cbits);
/** @stability beta */
MOONLAB_API void moonlab_ir_free(moonlab_ir_circuit_t* c);
/** @stability beta */
MOONLAB_API moonlab_ir_circuit_t* moonlab_ir_clone(const moonlab_ir_circuit_t* c);
/** @stability beta */
MOONLAB_API int moonlab_ir_append(moonlab_ir_circuit_t* c, const moonlab_ir_op_t* op);

/* OpenQASM 3 & QIR LLVM IR translation */
/** @stability beta */
MOONLAB_API moonlab_ir_circuit_t* moonlab_ir_parse_qasm3(const char* qasm_src);
/** @stability beta */
MOONLAB_API char* moonlab_ir_emit_qasm3(const moonlab_ir_circuit_t* c);
/** @stability beta */
MOONLAB_API char* moonlab_ir_emit_qir(const moonlab_ir_circuit_t* c, const char* entry_name);

/* Execution on K0 (including dynamic mid-circuit measure/reset/classical if) */
/** @stability beta */
MOONLAB_API int moonlab_ir_execute_k0(const moonlab_ir_circuit_t* c,
                                      moonlab_nd_state_t* state,
                                      uint8_t* cbits_out,
                                      uint64_t seed);

/* ZX / Phase-Polynomial T-Count & Clifford Optimizer */
typedef struct moonlab_opt_stats {
    size_t ops_before;
    size_t ops_after;
    size_t t_count_before;
    size_t t_count_after;
    size_t cancellations;
    size_t phase_merges;
} moonlab_opt_stats_t;

/** @stability beta */
MOONLAB_API moonlab_ir_circuit_t* moonlab_ir_optimize_zx(const moonlab_ir_circuit_t* c,
                                                         moonlab_opt_stats_t* out_stats);

/* Gridsynth-class Rz(theta) -> Clifford+T synthesis & resource metric */
typedef struct moonlab_rz_synth_result {
    size_t t_count;
    size_t h_count;
    double synthesis_error;
} moonlab_rz_synth_result_t;

/** @stability beta */
MOONLAB_API int moonlab_ir_synthesize_rz_clifford_t(double theta, double eps,
                                                    moonlab_ir_circuit_t* append_to,
                                                    size_t target_qubit,
                                                    moonlab_rz_synth_result_t* out_res);

/* SABRE Hardware-Topology SWAP Router */
typedef struct moonlab_coupling_map {
    size_t num_phys_qubits;
    size_t* edges_u;
    size_t* edges_v;
    size_t num_edges;
} moonlab_coupling_map_t;

typedef struct moonlab_sabre_result {
    size_t swaps_inserted;
    size_t cx_depth_after;
    double added_error_overhead; /* 1 - (1 - p_2q)^(3 * swaps_inserted) */
    size_t final_layout[64];     /* logical -> physical mapping */
} moonlab_sabre_result_t;

/** @stability beta */
MOONLAB_API moonlab_ir_circuit_t* moonlab_ir_route_sabre(const moonlab_ir_circuit_t* c,
                                                         const moonlab_coupling_map_t* map,
                                                         double two_qubit_err_rate,
                                                         moonlab_sabre_result_t* out_res);

/* Formal Circuit Equivalence Checker (QCEC) with optional qubit permutation */
/** @stability beta */
MOONLAB_API int moonlab_ir_check_equivalence(const moonlab_ir_circuit_t* c1,
                                             const moonlab_ir_circuit_t* c2,
                                             const size_t* perm_c2_to_c1,
                                             double tol,
                                             bool* out_equivalent,
                                             double* out_process_fidelity);

/* FTQC Resource Estimator & Quantum Cryptanalysis (K5 + D1) */
typedef struct moonlab_ftqc_resource_est {
    size_t logical_qubits;
    size_t t_count;
    size_t toffoli_count;
    size_t clifford_count;
    size_t code_distance;
    size_t phys_qubits_surface_15to1;
    size_t phys_qubits_cultivation;
    size_t phys_qubits_qldpc;
    double runtime_sec_surface;
    double runtime_sec_cultivation;
} moonlab_ftqc_resource_est_t;

/** @stability beta */
MOONLAB_API int moonlab_qre_estimate_circuit(const moonlab_ir_circuit_t* c,
                                             double physical_error_rate,
                                             double cycle_time_us,
                                             double target_algo_err,
                                             moonlab_ftqc_resource_est_t* out);

typedef enum moonlab_crypto_target {
    MOONLAB_CRYPTO_SHOR_RSA = 0,
    MOONLAB_CRYPTO_REGEV_RSA = 1,
    MOONLAB_CRYPTO_SHOR_ECDLP = 2,
    MOONLAB_CRYPTO_GROVER_AES = 3,
    MOONLAB_CRYPTO_GROVER_SHA = 4,
    MOONLAB_CRYPTO_BKZ_CORE_SVP = 5
} moonlab_crypto_target_t;

typedef struct moonlab_cryptanalysis_report {
    moonlab_crypto_target_t target;
    size_t bit_security_param;     /* e.g. 2048 for RSA-2048, 256 for P-256/AES-256, beta for BKZ */
    size_t logical_qubits;
    double log2_t_gates;           /* log2(total T gates) */
    double log2_t_depth;           /* log2(T depth under MAXDEPTH) */
    double phys_qubits_1e3;        /* Physical qubits at p=1e-3 */
    double runtime_hours_1e3;      /* Estimated hours at p=1e-3, 1us surface-code cycle */
    double post_quantum_bits;      /* Effective quantum bit-security level */
} moonlab_cryptanalysis_report_t;

/** @stability beta */
MOONLAB_API int moonlab_cryptanalysis_estimate(moonlab_crypto_target_t target,
                                               size_t param_bits,
                                               double maxdepth_log2,
                                               moonlab_cryptanalysis_report_t* out);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_CIRCUIT_IR_H */
