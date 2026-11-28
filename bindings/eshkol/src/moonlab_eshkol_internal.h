/* Private state shared by the Moonlab Eshkol binding modules. */
#ifndef MOONLAB_ESHKOL_INTERNAL_H
#define MOONLAB_ESHKOL_INTERNAL_H

#define ML_ESK_ERR_BUF_SIZE 512
#define ML_ESK_RESULT_SLOTS 32
#define ML_ESK_VJP_MAX_PARAMS 1024
#define ML_ESK_TABLE_CAP 512

#include "moonlab_eshkol.h"

#include "applications/moonlab_export.h"
#include "applications/bell_test.h"
#include "applications/chip_fab_tcad.h"
#include "applications/network_hep_bio.h"
#include "quantum/state.h"
#include "quantum/gates.h"
#include "quantum/measurement.h"
#include "utils/quantum_entropy.h"
#include "backends/nondense/state_backend.h"
#include "backends/clifford/clifford.h"
#include "core/pauli_sparse.h"
#include "algorithms/tensor_network/tn_state.h"
#include "algorithms/tensor_network/tn_frontier.h"
#include "algorithms/dynamics/open_systems.h"
#include "algorithms/materials/materials_frontier.h"
#include "algorithms/chemistry/fermion_maps.h"
#include "algorithms/chemistry/chemistry_frontier.h"
#include "algorithms/sciml/qsp_pde_verify.h"
#include "algorithms/ml/quantum_ml_substrate.h"
#include "algorithms/vqe.h"
#include "algorithms/diff/differentiable.h"
#include "qec/qldpc_decoders.h"
#include "qec/mwpm_decoder.h"
#include "ir/circuit_ir.h"
#include "crypto/pqc_suite.h"

#include <complex.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
  #define ML_ESK_TLS __declspec(thread)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__STDC_NO_THREADS__)
  #define ML_ESK_TLS _Thread_local
#else
  #define ML_ESK_TLS __thread
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline double _Complex ml_cmplx(double re, double im) {
    union {
        double _Complex z;
        double parts[2];
    } u;
    u.parts[0] = re;
    u.parts[1] = im;
    return u.z;
}

static inline double ml_nan(void) {
    volatile double zero = 0.0;
    return zero / zero;
}

void ml_esk_internal_set_error(const char *msg);
void ml_esk_internal_clear_results(void);
extern ML_ESK_TLS char ml_esk_internal_last_error[ML_ESK_ERR_BUF_SIZE];
extern quantum_state_t *ml_esk_internal_states[ML_ESK_TABLE_CAP];
extern moonlab_nd_state_t *ml_esk_internal_nd_states[ML_ESK_TABLE_CAP];
extern moonlab_ca_mps_t *ml_esk_internal_ca_mps[ML_ESK_TABLE_CAP];
extern moonlab_tdvp_engine_t *ml_esk_internal_tdvp[ML_ESK_TABLE_CAP];
extern moonlab_ir_circuit_t *ml_esk_internal_circuits[ML_ESK_TABLE_CAP];
extern pauli_hamiltonian_t *ml_esk_internal_hamiltonians[ML_ESK_TABLE_CAP];
extern moonlab_pauli_sum_t *ml_esk_internal_pauli_sums[ML_ESK_TABLE_CAP];
extern moonlab_diff_circuit_t *ml_esk_internal_diff_circuits[ML_ESK_TABLE_CAP];
extern clifford_tableau_t *ml_esk_internal_cliffords[ML_ESK_TABLE_CAP];
extern tn_mps_state_t *ml_esk_internal_mps[ML_ESK_TABLE_CAP];
quantum_entropy_ctx_t *ml_esk_internal_ensure_entropy(void);
int64_t ml_esk_internal_alloc_state(quantum_state_t *);
quantum_state_t *ml_esk_internal_get_state(int64_t);
int64_t ml_esk_internal_alloc_nd_state(moonlab_nd_state_t *);
moonlab_nd_state_t *ml_esk_internal_get_nd_state(int64_t);
int64_t ml_esk_internal_alloc_ca_mps(moonlab_ca_mps_t *);
moonlab_ca_mps_t *ml_esk_internal_get_ca_mps(int64_t);
int64_t ml_esk_internal_alloc_tdvp(moonlab_tdvp_engine_t *);
moonlab_tdvp_engine_t *ml_esk_internal_get_tdvp(int64_t);
int64_t ml_esk_internal_alloc_circuit(moonlab_ir_circuit_t *);
moonlab_ir_circuit_t *ml_esk_internal_get_circuit(int64_t);
int64_t ml_esk_internal_alloc_hamiltonian(pauli_hamiltonian_t *);
pauli_hamiltonian_t *ml_esk_internal_get_hamiltonian(int64_t);
int64_t ml_esk_internal_alloc_pauli_sum(moonlab_pauli_sum_t *);
moonlab_pauli_sum_t *ml_esk_internal_get_pauli_sum(int64_t);
int64_t ml_esk_internal_alloc_diff_circuit(moonlab_diff_circuit_t *);
moonlab_diff_circuit_t *ml_esk_internal_get_diff_circuit(int64_t);
int64_t ml_esk_internal_alloc_clifford(clifford_tableau_t *);
clifford_tableau_t *ml_esk_internal_get_clifford(int64_t);
int64_t ml_esk_internal_alloc_mps(tn_mps_state_t *);
tn_mps_state_t *ml_esk_internal_get_mps(int64_t);
int ml_esk_internal_parse_pauli_str_k1(const char *, moonlab_pauli_str_t *);
extern ML_ESK_TLS double ml_esk_internal_vjp_params[ML_ESK_VJP_MAX_PARAMS];
extern ML_ESK_TLS double ml_esk_internal_vjp_grads[ML_ESK_VJP_MAX_PARAMS];
extern ML_ESK_TLS int32_t ml_esk_internal_vjp_n_params;
extern ML_ESK_TLS double ml_esk_internal_res_f64[ML_ESK_RESULT_SLOTS];
extern ML_ESK_TLS int64_t ml_esk_internal_res_i64[ML_ESK_RESULT_SLOTS];
extern ML_ESK_TLS int32_t ml_esk_internal_res_count;
extern ML_ESK_TLS int64_t ml_esk_internal_scope_depth;

#endif
