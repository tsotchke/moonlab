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
  void table_lock(void)   { AcquireSRWLockExclusive(&g_table_lock); }
  void table_unlock(void) { ReleaseSRWLockExclusive(&g_table_lock); }
#else
  #include <pthread.h>
  #if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__STDC_NO_THREADS__)
    #define ML_ESK_TLS _Thread_local
  #else
    #define ML_ESK_TLS __thread
  #endif
  static pthread_mutex_t g_table_lock = PTHREAD_MUTEX_INITIALIZER;
  void table_lock(void)   { pthread_mutex_lock(&g_table_lock); }
  void table_unlock(void) { pthread_mutex_unlock(&g_table_lock); }
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

double _Complex ml_cmplx(double re, double im) {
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


#ifndef MOONLAB_ESHKOL_INTERNAL_H
#define MOONLAB_ESHKOL_INTERNAL_H

extern void set_error(const char *msg);
extern void clear_results(void);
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
extern ML_ESK_TLS double g_vjp_params[ML_ESK_VJP_MAX_PARAMS];
extern ML_ESK_TLS double g_vjp_grads[ML_ESK_VJP_MAX_PARAMS];
extern ML_ESK_TLS int32_t g_vjp_n_params;
extern ML_ESK_TLS double g_res_f64[ML_ESK_RESULT_SLOTS];
extern ML_ESK_TLS int64_t g_res_i64[ML_ESK_RESULT_SLOTS];
extern ML_ESK_TLS int32_t g_res_count;
extern ML_ESK_TLS int64_t g_scope_depth;

#endif
/* =========================================================================
 * Thread-Local Diagnostics & Result Scratchpad
 * ========================================================================= */

#define ML_ESK_ERR_BUF_SIZE 512
#define ML_ESK_RESULT_SLOTS 32
#define ML_ESK_VJP_MAX_PARAMS 1024

ML_ESK_TLS char    g_last_error[ML_ESK_ERR_BUF_SIZE] = {0};
ML_ESK_TLS double  g_res_f64[ML_ESK_RESULT_SLOTS] = {0};
ML_ESK_TLS int64_t g_res_i64[ML_ESK_RESULT_SLOTS] = {0};
ML_ESK_TLS int32_t g_res_count = 0;

ML_ESK_TLS double  g_vjp_params[ML_ESK_VJP_MAX_PARAMS] = {0};
ML_ESK_TLS double  g_vjp_grads[ML_ESK_VJP_MAX_PARAMS] = {0};
ML_ESK_TLS int32_t g_vjp_n_params = 0;

void set_error(const char* msg) {
    if (!msg) {
        g_last_error[0] = '\0';
        return;
    }
    size_t len = strlen(msg);
    if (len >= ML_ESK_ERR_BUF_SIZE) len = ML_ESK_ERR_BUF_SIZE - 1;
    memcpy(g_last_error, msg, len);
    g_last_error[len] = '\0';
}

void clear_results(void) {
    memset(g_res_f64, 0, sizeof(g_res_f64));
    memset(g_res_i64, 0, sizeof(g_res_i64));
    g_res_count = 0;
}

double ml_esk_result_get_f64(int32_t slot) {
    if (slot < 0 || slot >= ML_ESK_RESULT_SLOTS) return ml_nan();
    return g_res_f64[slot];
}

int64_t ml_esk_result_get_i64(int32_t slot) {
    if (slot < 0 || slot >= ML_ESK_RESULT_SLOTS) return -1;
    return g_res_i64[slot];
}

int32_t ml_esk_result_count(void) {
    return g_res_count;
}

/* =========================================================================
 * Opaque Handle Tables (1-indexed; 0 and negative are invalid)
 * ========================================================================= */

#define ML_ESK_TABLE_CAP 512

quantum_state_t*       g_states[ML_ESK_TABLE_CAP]       = {0};
moonlab_nd_state_t*    g_nd_states[ML_ESK_TABLE_CAP]    = {0};
moonlab_ca_mps_t*      g_ca_mps[ML_ESK_TABLE_CAP]       = {0};
moonlab_tdvp_engine_t* g_tdvp[ML_ESK_TABLE_CAP]         = {0};
moonlab_ir_circuit_t*  g_circuits[ML_ESK_TABLE_CAP]     = {0};
pauli_hamiltonian_t*   g_hamiltonians[ML_ESK_TABLE_CAP] = {0};
moonlab_pauli_sum_t*   g_pauli_sums[ML_ESK_TABLE_CAP]   = {0};
moonlab_diff_circuit_t* g_diff_circuits[ML_ESK_TABLE_CAP] = {0};
clifford_tableau_t*    g_cliffords[ML_ESK_TABLE_CAP]    = {0};
tn_mps_state_t*        g_mps[ML_ESK_TABLE_CAP]          = {0};

uint64_t g_handle_gen[12][ML_ESK_TABLE_CAP] = {{0}};

#define DEFINE_ALLOC_GET(fn_suffix, kind_enum, table_arr, ptr_type) \
    int64_t alloc_##fn_suffix(ptr_type* p) { \
        if (!p) return -1; \
        table_lock(); \
        for (int64_t i = 1; i < ML_ESK_TABLE_CAP; ++i) { \
            if (!table_arr[i]) { \
                table_arr[i] = p; \
                g_handle_gen[(int)(kind_enum)][i]++; \
                table_unlock(); \
                return i; \
            } \
        } \
        table_unlock(); \
        set_error("moonlab_eshkol: handle table exhausted for " #fn_suffix); \
        return -1; \
    } \
    ptr_type* get_##fn_suffix(int64_t h) { \
        if (h < 1 || h >= ML_ESK_TABLE_CAP) return NULL; \
        table_lock(); \
        ptr_type* p = table_arr[h]; \
        table_unlock(); \
        return p; \
    }

DEFINE_ALLOC_GET(state,        ML_ESK_HANDLE_STATE,        g_states,        quantum_state_t)
DEFINE_ALLOC_GET(nd_state,     ML_ESK_HANDLE_ND_STATE,     g_nd_states,     moonlab_nd_state_t)
DEFINE_ALLOC_GET(ca_mps,       ML_ESK_HANDLE_CA_MPS,       g_ca_mps,        moonlab_ca_mps_t)
DEFINE_ALLOC_GET(tdvp,         ML_ESK_HANDLE_TDVP,         g_tdvp,          moonlab_tdvp_engine_t)
DEFINE_ALLOC_GET(circuit,      ML_ESK_HANDLE_CIRCUIT_IR,   g_circuits,      moonlab_ir_circuit_t)
DEFINE_ALLOC_GET(hamiltonian,  ML_ESK_HANDLE_HAMILTONIAN,  g_hamiltonians,  pauli_hamiltonian_t)
DEFINE_ALLOC_GET(pauli_sum,    ML_ESK_HANDLE_PAULI_SUM,    g_pauli_sums,    moonlab_pauli_sum_t)
DEFINE_ALLOC_GET(diff_circuit, ML_ESK_HANDLE_DIFF_CIRCUIT, g_diff_circuits, moonlab_diff_circuit_t)
DEFINE_ALLOC_GET(clifford,     ML_ESK_HANDLE_CLIFFORD,     g_cliffords,     clifford_tableau_t)
DEFINE_ALLOC_GET(mps,          ML_ESK_HANDLE_MPS,          g_mps,           tn_mps_state_t)

/* Lazily-initialized hardware entropy context for measurement & VQE. */
quantum_entropy_ctx_t* g_entropy = NULL;

static void teardown_entropy(void) {
    table_lock();
    if (g_entropy) {
        quantum_entropy_ctx_destroy(g_entropy);
        g_entropy = NULL;
    }
    table_unlock();
}

quantum_entropy_ctx_t* ensure_entropy(void) {
    table_lock();
    if (!g_entropy) {
        g_entropy = quantum_entropy_ctx_create_hw();
        if (g_entropy) {
            atexit(teardown_entropy);
        } else {
            set_error("moonlab_eshkol: failed to initialize hardware entropy context");
        }
    }
    quantum_entropy_ctx_t* ent = g_entropy;
    table_unlock();
    return ent;
}

/* =========================================================================
 * OALR Region / Arena Deterministic Finalizer Stack (Thread-Local + ABA-Safe)
 * ========================================================================= */

#define ML_ESK_MAX_SCOPES 64
#define ML_ESK_MAX_REGS   4096

typedef struct {
    int32_t  kind;
    int64_t  handle;
    uint64_t gen;
    void*    custom_ptr;
    ml_esk_destructor_fn_t custom_dtor;
    int32_t  active;
} ml_esk_reg_entry_t;

static ML_ESK_TLS ml_esk_reg_entry_t g_arena_regs[ML_ESK_MAX_REGS];
static ML_ESK_TLS size_t  g_arena_reg_top = 0;
static ML_ESK_TLS size_t  g_scope_marks[ML_ESK_MAX_SCOPES];
ML_ESK_TLS int64_t g_scope_depth = 0;

static void release_handle_by_kind(int32_t kind, int64_t handle,
                                   void* custom_ptr, ml_esk_destructor_fn_t custom_dtor) {
    switch (kind) {
        case ML_ESK_HANDLE_STATE:        ml_esk_state_destroy(handle); break;
        case ML_ESK_HANDLE_ND_STATE:     ml_esk_nd_destroy(handle); break;
        case ML_ESK_HANDLE_CA_MPS:       ml_esk_ca_mps_destroy(handle); break;
        case ML_ESK_HANDLE_TDVP:         ml_esk_tdvp_destroy(handle); break;
        case ML_ESK_HANDLE_CIRCUIT_IR:   ml_esk_ir_destroy(handle); break;
        case ML_ESK_HANDLE_HAMILTONIAN:  ml_esk_vqe_hamiltonian_destroy(handle); break;
        case ML_ESK_HANDLE_PAULI_SUM:    ml_esk_spd_destroy(handle); break;
        case ML_ESK_HANDLE_DIFF_CIRCUIT: ml_esk_diff_circuit_destroy(handle); break;
        case ML_ESK_HANDLE_CLIFFORD:     ml_esk_clifford_destroy(handle); break;
        case ML_ESK_HANDLE_MPS:          ml_esk_mps_destroy(handle); break;
        case ML_ESK_HANDLE_CUSTOM:
            if (custom_ptr && custom_dtor) custom_dtor(custom_ptr);
            break;
        default: break;
    }
}

static int32_t arena_register_internal(int32_t kind, int64_t handle,
                                       void* custom_ptr, ml_esk_destructor_fn_t dtor) {
    if (g_arena_reg_top >= ML_ESK_MAX_REGS) {
        set_error("moonlab_eshkol: OALR arena registration stack full");
        return -1;
    }
    if (kind != ML_ESK_HANDLE_CUSTOM && (handle < 1 || handle >= ML_ESK_TABLE_CAP)) {
        set_error("moonlab_eshkol: cannot register invalid handle in OALR region");
        return -1;
    }
    uint64_t gen = 0;
    if (kind != ML_ESK_HANDLE_CUSTOM && kind >= 0 && kind < 12) {
        table_lock();
        gen = g_handle_gen[kind][handle];
        table_unlock();
    }
    ml_esk_reg_entry_t* e = &g_arena_regs[g_arena_reg_top++];
    e->kind = kind;
    e->handle = handle;
    e->gen = gen;
    e->custom_ptr = custom_ptr;
    e->custom_dtor = dtor;
    e->active = 1;
    return 0;
}

int64_t ml_esk_arena_scope_begin(void) {
    if (g_scope_depth >= ML_ESK_MAX_SCOPES) {
        set_error("moonlab_eshkol: OALR region nesting depth exceeded");
        return -1;
    }
    g_scope_marks[g_scope_depth] = g_arena_reg_top;
    g_scope_depth++;
    return g_scope_depth;
}

int64_t ml_esk_arena_scope_end(int64_t scope_id) {
    if (g_scope_depth <= 0 || scope_id <= 0 || scope_id > g_scope_depth) {
        set_error("moonlab_eshkol: OALR region scope mismatch or underflow");
        return -1;
    }
    int64_t released = 0;
    while (g_scope_depth >= scope_id) {
        g_scope_depth--;
        size_t mark = g_scope_marks[g_scope_depth];
        while (g_arena_reg_top > mark) {
            g_arena_reg_top--;
            ml_esk_reg_entry_t e = g_arena_regs[g_arena_reg_top];
            if (e.active) {
                int should_free = 1;
                if (e.kind != ML_ESK_HANDLE_CUSTOM && e.kind >= 0 && e.kind < 12 &&
                    e.handle >= 1 && e.handle < ML_ESK_TABLE_CAP) {
                    table_lock();
                    should_free = (g_handle_gen[e.kind][e.handle] == e.gen);
                    table_unlock();
                }
                if (should_free) {
                    release_handle_by_kind(e.kind, e.handle, e.custom_ptr, e.custom_dtor);
                    released++;
                }
            }
        }
    }
    return released;
}

int64_t ml_esk_arena_scope_depth(void) {
    return g_scope_depth;
}

int32_t ml_esk_arena_register_state(int64_t h)        { return arena_register_internal(ML_ESK_HANDLE_STATE, h, NULL, NULL); }
int32_t ml_esk_arena_register_nd_state(int64_t h)     { return arena_register_internal(ML_ESK_HANDLE_ND_STATE, h, NULL, NULL); }
int32_t ml_esk_arena_register_ca_mps(int64_t h)       { return arena_register_internal(ML_ESK_HANDLE_CA_MPS, h, NULL, NULL); }
int32_t ml_esk_arena_register_tdvp(int64_t h)         { return arena_register_internal(ML_ESK_HANDLE_TDVP, h, NULL, NULL); }
int32_t ml_esk_arena_register_circuit(int64_t h)      { return arena_register_internal(ML_ESK_HANDLE_CIRCUIT_IR, h, NULL, NULL); }
int32_t ml_esk_arena_register_hamiltonian(int64_t h)  { return arena_register_internal(ML_ESK_HANDLE_HAMILTONIAN, h, NULL, NULL); }
int32_t ml_esk_arena_register_pauli_sum(int64_t h)    { return arena_register_internal(ML_ESK_HANDLE_PAULI_SUM, h, NULL, NULL); }
int32_t ml_esk_arena_register_diff_circuit(int64_t h) { return arena_register_internal(ML_ESK_HANDLE_DIFF_CIRCUIT, h, NULL, NULL); }
int32_t ml_esk_arena_register_clifford(int64_t h)     { return arena_register_internal(ML_ESK_HANDLE_CLIFFORD, h, NULL, NULL); }
int32_t ml_esk_arena_register_mps(int64_t h)          { return arena_register_internal(ML_ESK_HANDLE_MPS, h, NULL, NULL); }
int32_t ml_esk_arena_register_custom(void* res, ml_esk_destructor_fn_t dtor) {
    if (!res || !dtor) { set_error("ml_esk_arena_register_custom: NULL argument"); return -1; }
    return arena_register_internal(ML_ESK_HANDLE_CUSTOM, 0, res, dtor);
}

int32_t ml_esk_arena_detach(int32_t kind, int64_t handle) {
    for (size_t i = g_arena_reg_top; i-- > 0;) {
        if (g_arena_regs[i].active && g_arena_regs[i].kind == kind &&
            g_arena_regs[i].handle == handle) {
            g_arena_regs[i].active = 0;
            return 0;
        }
    }
    return -1;
}

int64_t ml_esk_live_handle_count(void) {
    int64_t total = 0;
    table_lock();
    for (int64_t i = 1; i < ML_ESK_TABLE_CAP; ++i) {
        if (g_states[i])        total++;
        if (g_nd_states[i])     total++;
        if (g_ca_mps[i])        total++;
        if (g_tdvp[i])          total++;
        if (g_circuits[i])      total++;
        if (g_hamiltonians[i])  total++;
        if (g_pauli_sums[i])    total++;
        if (g_diff_circuits[i]) total++;
        if (g_cliffords[i])     total++;
        if (g_mps[i])           total++;
    }
    table_unlock();
    return total;
}

void ml_esk_reset_all_handles(void) {
    g_scope_depth = 0;
    g_arena_reg_top = 0;
    for (int64_t i = 1; i < ML_ESK_TABLE_CAP; ++i) {
        ml_esk_state_destroy(i);
        ml_esk_nd_destroy(i);
        ml_esk_ca_mps_destroy(i);
        ml_esk_tdvp_destroy(i);
        ml_esk_ir_destroy(i);
        ml_esk_vqe_hamiltonian_destroy(i);
        ml_esk_spd_destroy(i);
        ml_esk_diff_circuit_destroy(i);
        ml_esk_clifford_destroy(i);
        ml_esk_mps_destroy(i);
    }
}

