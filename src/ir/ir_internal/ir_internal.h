/**
 * @file ir_internal.h
 * @brief Internal modular declarations for K5 OpenQASM 3 parser/emitter, LLVM 17+ QIR emitter,
 *        ZX-calculus graph engine/simplifier/extractor, Ross-Selinger Gridsynth Clifford+T
 *        synthesizer, DAG-based bidirectional SABRE router, and scalable QCEC checker.
 */

#ifndef MOONLAB_IR_INTERNAL_H
#define MOONLAB_IR_INTERNAL_H

#include "../circuit_ir.h"
#include "../../applications/moonlab_api.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#ifdef __cplusplus
extern "C" {
#endif

static inline double ir_wrap_angle(double a) {
    while (a > M_PI) a -= 2.0 * M_PI;
    while (a <= -M_PI) a += 2.0 * M_PI;
    return a;
}

/* OpenQASM 3.0 recursive-descent parser & emitter + LLVM 17+ QIR emitter */
moonlab_ir_circuit_t* ir_parse_qasm3_impl(const char* qasm_src);
char* ir_emit_qasm3_impl(const moonlab_ir_circuit_t* c);
char* ir_emit_qir_impl(const moonlab_ir_circuit_t* c, const char* entry_name);

/* ZX-Calculus graph engine, simplifier, gFlow extractor & miter equivalence */
moonlab_ir_circuit_t* ir_optimize_zx_impl(const moonlab_ir_circuit_t* c,
                                          moonlab_opt_stats_t* out_stats);

typedef enum ir_zx_miter_status {
    IR_ZX_MITER_EQUIVALENT = 1,
    IR_ZX_MITER_NOT_EQUIVALENT = -1,
    IR_ZX_MITER_INCONCLUSIVE = 0
} ir_zx_miter_status_t;

/** @stability beta */
MOONLAB_API ir_zx_miter_status_t ir_zx_check_miter(const moonlab_ir_circuit_t* c1,
                                                   const moonlab_ir_circuit_t* c2,
                                                   const size_t* perm_c2_to_c1,
                                                   double tol);

/* Ross-Selinger Gridsynth Rz(theta) -> exact Clifford+T synthesizer */
int ir_gridsynth_rz_impl(double theta, double eps,
                         moonlab_ir_circuit_t* append_to,
                         size_t target_qubit,
                         moonlab_rz_synth_result_t* out_res);

/* DAG-based bidirectional SABRE router */
moonlab_ir_circuit_t* ir_route_sabre_impl(const moonlab_ir_circuit_t* c,
                                          const moonlab_coupling_map_t* map,
                                          double two_qubit_err_rate,
                                          moonlab_sabre_result_t* out_res);

/* Scalable multi-strategy QCEC equivalence checker */
int ir_check_equivalence_impl(const moonlab_ir_circuit_t* c1,
                              const moonlab_ir_circuit_t* c2,
                              const size_t* perm_c2_to_c1,
                              double tol,
                              bool* out_equivalent,
                              double* out_process_fidelity);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_IR_INTERNAL_H */
