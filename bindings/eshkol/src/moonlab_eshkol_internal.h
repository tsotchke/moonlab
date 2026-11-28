#ifndef MOONLAB_ESHKOL_INTERNAL_H
#define MOONLAB_ESHKOL_INTERNAL_H
#define ML_ESK_ERR_BUF_SIZE 512
#define ML_ESK_RESULT_SLOTS 32
#define ML_ESK_VJP_MAX_PARAMS 1024
#define ML_ESK_TABLE_CAP 512

/**
 * @file moonlab_eshkol_shim.c
 * @brief Flat, OALR-arena-friendly, zero-copy C shim bridging Eshkol to Moonlab ABI 1.0.0.
 *
 * Wraps Moonlab's full v1.4.0 kernel & frontier-domain surface:
 *   - Dense statevector + GPU sync + universal gates + measurement + entanglement
 *   - K0 Non-Dense & Adaptive Router (Sparse, Symmetry-Sector, LIMDD, Compressed-OOC)
 *   - K1 Wide Symplectic Sparse Pauli Dynamics (SPD up to 1024 qubits)
 *   - K2 Tensor Networks (MPS, CA-MPS, DMRG, adaptive TDVP, iPEPS+CTMRG, QTCI, Planner)
 *   - K3 Open Systems (Lindblad, HEOM, TEMPO), GRAPE optimal control & QFI/NV metrology
 *   - K4 QEC (Clifford tableau, qLDPC BP-OSD/BP-LSD/Relay-BP/Erasure, MWPM/Sparse-Blossom, Cultivation)
 *   - K5 Circuit IR (OpenQASM 3, QIR, ZX optimizer, Gridsynth, SABRE, QCEC, FTQC QRE/Cryptanalysis)
 *   - K6 PQC Suite (ML-KEM, ML-DSA, SLH-DSA, FN-DSA, HQC) & Bell/EAT-certified QRNG
 *   - D2-D11 Domains (TCAD, DMFT/Flatband/LGT/Topology, Chemistry/Z2-Tapering/SQD/SKQD/ADAPT,
 *                     QSP/PDE/IQAE/Shadows/GST, Repeaters/QKD/HEP/Bio, Annealing v2, ML/TT-LoRA)
 *   - Exact reverse-mode VJP (`ml_esk_vjp_circuit`, `ml_esk_vjp_vqe`, `ml_esk_vjp_qnn`)
 *     directly compatible with Eshkol's `AD_NODE_CUSTOM` reverse-mode autodiff tape.
 *
 * Copyright (c) 2024-2026 tsotchke. Licensed under the MIT License.
 */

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
  #include <windows.h>
  #define ML_ESK_TLS __declspec(thread)
  static SRWLOCK g_table_lock = SRWLOCK_INIT;
  static inline void table_lock(void)   { AcquireSRWLockExclusive(&g_table_lock); }
  static inline void table_unlock(void) { ReleaseSRWLockExclusive(&g_table_lock); }
#else
  #include <pthread.h>
  #if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__STDC_NO_THREADS__)
    #define ML_ESK_TLS _Thread_local
  #else
    #define ML_ESK_TLS __thread
  #endif
  static pthread_mutex_t g_table_lock = PTHREAD_MUTEX_INITIALIZER;
  static inline void table_lock(void)   { pthread_mutex_lock(&g_table_lock); }
  static inline void table_unlock(void) { pthread_mutex_unlock(&g_table_lock); }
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


extern void set_error(const char *msg);
extern void clear_results(void);
extern ML_ESK_TLS char g_last_error[ML_ESK_ERR_BUF_SIZE];
extern quantum_entropy_ctx_t *g_entropy;
extern quantum_state_t *g_states[ML_ESK_TABLE_CAP];
extern moonlab_nd_state_t *g_nd_states[ML_ESK_TABLE_CAP];
extern moonlab_ca_mps_t *g_ca_mps[ML_ESK_TABLE_CAP];
extern moonlab_tdvp_engine_t *g_tdvp[ML_ESK_TABLE_CAP];
extern moonlab_ir_circuit_t *g_circuits[ML_ESK_TABLE_CAP];
extern pauli_hamiltonian_t *g_hamiltonians[ML_ESK_TABLE_CAP];
extern moonlab_pauli_sum_t *g_pauli_sums[ML_ESK_TABLE_CAP];
extern moonlab_diff_circuit_t *g_diff_circuits[ML_ESK_TABLE_CAP];
extern clifford_tableau_t *g_cliffords[ML_ESK_TABLE_CAP];
extern tn_mps_state_t *g_mps[ML_ESK_TABLE_CAP];
extern uint64_t g_handle_gen[12][ML_ESK_TABLE_CAP];
extern quantum_entropy_ctx_t *ensure_entropy(void);
extern void table_lock(void);
extern void table_unlock(void);
extern int64_t alloc_state(quantum_state_t *);
extern quantum_state_t *get_state(int64_t);
extern int64_t alloc_nd_state(moonlab_nd_state_t *);
extern moonlab_nd_state_t *get_nd_state(int64_t);
extern int64_t alloc_ca_mps(moonlab_ca_mps_t *);
extern moonlab_ca_mps_t *get_ca_mps(int64_t);
extern int64_t alloc_tdvp(moonlab_tdvp_engine_t *);
extern moonlab_tdvp_engine_t *get_tdvp(int64_t);
extern int64_t alloc_circuit(moonlab_ir_circuit_t *);
extern moonlab_ir_circuit_t *get_circuit(int64_t);
extern int64_t alloc_hamiltonian(pauli_hamiltonian_t *);
extern pauli_hamiltonian_t *get_hamiltonian(int64_t);
extern int64_t alloc_pauli_sum(moonlab_pauli_sum_t *);
extern moonlab_pauli_sum_t *get_pauli_sum(int64_t);
extern int64_t alloc_diff_circuit(moonlab_diff_circuit_t *);
extern moonlab_diff_circuit_t *get_diff_circuit(int64_t);
extern int64_t alloc_clifford(clifford_tableau_t *);
extern clifford_tableau_t *get_clifford(int64_t);
extern int64_t alloc_mps(tn_mps_state_t *);
extern tn_mps_state_t *get_mps(int64_t);
extern int parse_pauli_str_k1(const char *, moonlab_pauli_str_t *);
extern ML_ESK_TLS double g_vjp_params[ML_ESK_VJP_MAX_PARAMS];
extern ML_ESK_TLS double g_vjp_grads[ML_ESK_VJP_MAX_PARAMS];
extern ML_ESK_TLS int32_t g_vjp_n_params;
extern ML_ESK_TLS double g_res_f64[ML_ESK_RESULT_SLOTS];
extern ML_ESK_TLS int64_t g_res_i64[ML_ESK_RESULT_SLOTS];
extern ML_ESK_TLS int32_t g_res_count;
extern ML_ESK_TLS int64_t g_scope_depth;

#endif
