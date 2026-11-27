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

/* =========================================================================
 * Thread-Local Diagnostics & Result Scratchpad
 * ========================================================================= */

#define ML_ESK_ERR_BUF_SIZE 512
#define ML_ESK_RESULT_SLOTS 32
#define ML_ESK_VJP_MAX_PARAMS 1024

static ML_ESK_TLS char    g_last_error[ML_ESK_ERR_BUF_SIZE] = {0};
static ML_ESK_TLS double  g_res_f64[ML_ESK_RESULT_SLOTS] = {0};
static ML_ESK_TLS int64_t g_res_i64[ML_ESK_RESULT_SLOTS] = {0};
static ML_ESK_TLS int32_t g_res_count = 0;

static ML_ESK_TLS double  g_vjp_params[ML_ESK_VJP_MAX_PARAMS] = {0};
static ML_ESK_TLS double  g_vjp_grads[ML_ESK_VJP_MAX_PARAMS] = {0};
static ML_ESK_TLS int32_t g_vjp_n_params = 0;

static void set_error(const char* msg) {
    if (!msg) {
        g_last_error[0] = '\0';
        return;
    }
    size_t len = strlen(msg);
    if (len >= ML_ESK_ERR_BUF_SIZE) len = ML_ESK_ERR_BUF_SIZE - 1;
    memcpy(g_last_error, msg, len);
    g_last_error[len] = '\0';
}

static void clear_results(void) {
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

static quantum_state_t*       g_states[ML_ESK_TABLE_CAP]       = {0};
static moonlab_nd_state_t*    g_nd_states[ML_ESK_TABLE_CAP]    = {0};
static moonlab_ca_mps_t*      g_ca_mps[ML_ESK_TABLE_CAP]       = {0};
static moonlab_tdvp_engine_t* g_tdvp[ML_ESK_TABLE_CAP]         = {0};
static moonlab_ir_circuit_t*  g_circuits[ML_ESK_TABLE_CAP]     = {0};
static pauli_hamiltonian_t*   g_hamiltonians[ML_ESK_TABLE_CAP] = {0};
static moonlab_pauli_sum_t*   g_pauli_sums[ML_ESK_TABLE_CAP]   = {0};
static moonlab_diff_circuit_t* g_diff_circuits[ML_ESK_TABLE_CAP] = {0};
static clifford_tableau_t*    g_cliffords[ML_ESK_TABLE_CAP]    = {0};
static tn_mps_state_t*        g_mps[ML_ESK_TABLE_CAP]          = {0};

static uint64_t g_handle_gen[12][ML_ESK_TABLE_CAP] = {{0}};

#define DEFINE_ALLOC_GET(fn_suffix, kind_enum, table_arr, ptr_type) \
    static int64_t alloc_##fn_suffix(ptr_type* p) { \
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
    static ptr_type* get_##fn_suffix(int64_t h) { \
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
static quantum_entropy_ctx_t* g_entropy = NULL;

static void teardown_entropy(void) {
    table_lock();
    if (g_entropy) {
        quantum_entropy_ctx_destroy(g_entropy);
        g_entropy = NULL;
    }
    table_unlock();
}

static quantum_entropy_ctx_t* ensure_entropy(void) {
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
static ML_ESK_TLS int64_t g_scope_depth = 0;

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

/* =========================================================================
 * 0. ABI Introspection Implementation
 * ========================================================================= */

int64_t ml_esk_abi_version_packed(void) {
    int maj = 0, min = 0, pat = 0;
    moonlab_abi_version(&maj, &min, &pat);
    return (int64_t)maj * 10000LL + (int64_t)min * 100LL + (int64_t)pat;
}

int32_t ml_esk_abi_version(int32_t* major, int32_t* minor, int32_t* patch) {
    int maj = 0, min = 0, pat = 0;
    moonlab_abi_version(&maj, &min, &pat);
    if (major) *major = (int32_t)maj;
    if (minor) *minor = (int32_t)min;
    if (patch) *patch = (int32_t)pat;
    return 0;
}

int64_t ml_esk_runtime_feature_flags(void) {
    moonlab_runtime_capabilities_v1 caps;
    memset(&caps, 0, sizeof(caps));
    if (moonlab_get_runtime_capabilities(&caps) != 0) return -1;
    return (int64_t)caps.feature_flags;
}

int32_t ml_esk_runtime_max_qubits(void) {
    moonlab_runtime_capabilities_v1 caps;
    memset(&caps, 0, sizeof(caps));
    if (moonlab_get_runtime_capabilities(&caps) != 0) return -1;
    return (int32_t)caps.max_qubits;
}

int32_t ml_esk_runtime_state_dtype(void) {
    moonlab_runtime_capabilities_v1 caps;
    memset(&caps, 0, sizeof(caps));
    if (moonlab_get_runtime_capabilities(&caps) != 0) return -1;
    return (int32_t)caps.state_dtype;
}

int32_t ml_esk_last_error(char* buf, int64_t buf_size) {
    if (!buf || buf_size <= 0) return -1;
    size_t len = strlen(g_last_error);
    size_t copy = len < (size_t)(buf_size - 1) ? len : (size_t)(buf_size - 1);
    memcpy(buf, g_last_error, copy);
    buf[copy] = '\0';
    return (int32_t)copy;
}

const char* ml_esk_status_string(int32_t module_id, int32_t status_code) {
    return moonlab_status_string((int)module_id, (int)status_code);
}

/* =========================================================================
 * 2. Zero-Copy Tensor / Buffer View Bridges
 * ========================================================================= */

int32_t ml_esk_state_view_f64(int64_t state_handle, ml_esk_tensor_view_t* out_view) {
    quantum_state_t* s = get_state(state_handle);
    if (!s || !s->amplitudes || !out_view) {
        set_error("ml_esk_state_view_f64: invalid state handle or NULL out_view");
        return -1;
    }
    memset(out_view, 0, sizeof(*out_view));
    out_view->data = (double*)s->amplitudes;
    out_view->dims[0] = (uint64_t)s->state_dim;
    out_view->dims[1] = 2u;
    out_view->rank = 2u;
    out_view->dtype = ML_ESK_DTYPE_COMPLEX128;
    out_view->total_f64 = (uint64_t)s->state_dim * 2u;
    out_view->byte_stride = 2u * sizeof(double);
    return 0;
}

double* ml_esk_state_data_ptr(int64_t state_handle) {
    quantum_state_t* s = get_state(state_handle);
    if (!s || !s->amplitudes) return NULL;
    return (double*)s->amplitudes;
}

int64_t ml_esk_state_data_len_f64(int64_t state_handle) {
    quantum_state_t* s = get_state(state_handle);
    if (!s) return -1;
    return (int64_t)(s->state_dim * 2u);
}

int32_t ml_esk_dm_view_f64(double* interleaved_dm_buf, int64_t dim,
                           ml_esk_tensor_view_t* out_view) {
    if (!interleaved_dm_buf || dim <= 0 || !out_view) {
        set_error("ml_esk_dm_view_f64: invalid buffer, dim, or out_view");
        return -1;
    }
    memset(out_view, 0, sizeof(*out_view));
    out_view->data = interleaved_dm_buf;
    out_view->dims[0] = (uint64_t)dim;
    out_view->dims[1] = (uint64_t)dim;
    out_view->dims[2] = 2u;
    out_view->rank = 3u;
    out_view->dtype = ML_ESK_DTYPE_COMPLEX128;
    out_view->total_f64 = (uint64_t)dim * (uint64_t)dim * 2u;
    out_view->byte_stride = 2u * sizeof(double);
    return 0;
}

int32_t ml_esk_mps_core_view(int64_t mps_handle, int32_t site,
                             ml_esk_tensor_view_t* out_view) {
    tn_mps_state_t* mps = get_mps(mps_handle);
    if (!mps || !out_view || site < 0 || (uint32_t)site >= mps->num_qubits) {
        set_error("ml_esk_mps_core_view: invalid MPS handle or site index");
        return -1;
    }
    const tensor_t* t = tn_mps_get_tensor(mps, (uint32_t)site);
    if (!t || !t->data || t->rank != 3u) {
        set_error("ml_esk_mps_core_view: MPS core tensor unavailable");
        return -1;
    }
    memset(out_view, 0, sizeof(*out_view));
    out_view->data = (double*)t->data;
    out_view->dims[0] = t->dims[0];
    out_view->dims[1] = t->dims[1];
    out_view->dims[2] = t->dims[2];
    out_view->dims[3] = 2u;
    out_view->rank = 4u;
    out_view->dtype = ML_ESK_DTYPE_COMPLEX128;
    out_view->total_f64 = t->total_size * 2u;
    out_view->byte_stride = 2u * sizeof(double);
    return 0;
}

/* =========================================================================
 * 3. Dense Statevector Core
 * ========================================================================= */

int64_t ml_esk_state_create(int32_t num_qubits) {
    if (num_qubits <= 0 || num_qubits > MOONLAB_MAX_QUBITS) {
        set_error("ml_esk_state_create: invalid qubit count");
        return -1;
    }
    quantum_state_t* s = quantum_state_create((int)num_qubits);
    if (!s) {
        set_error("ml_esk_state_create: quantum_state_create failed");
        return -1;
    }
    int64_t h = alloc_state(s);
    if (h < 0) {
        quantum_state_destroy(s);
        return -1;
    }
    if (g_scope_depth > 0) (void)ml_esk_arena_register_state(h);
    return h;
}

int64_t ml_esk_state_create_gpu(int32_t num_qubits) {
    if (num_qubits <= 0 || num_qubits > MOONLAB_MAX_QUBITS) {
        set_error("ml_esk_state_create_gpu: invalid qubit count");
        return -1;
    }
    quantum_state_t* s = NULL;
    qs_error_t rc = quantum_state_create_gpu((size_t)num_qubits, &s);
    if (rc != QS_SUCCESS || !s) {
        set_error("ml_esk_state_create_gpu: GPU backend unavailable or failed");
        return -1;
    }
    int64_t h = alloc_state(s);
    if (h < 0) {
        quantum_state_destroy(s);
        return -1;
    }
    if (g_scope_depth > 0) (void)ml_esk_arena_register_state(h);
    return h;
}

int64_t ml_esk_state_clone(int64_t handle) {
    quantum_state_t* src = get_state(handle);
    if (!src) {
        set_error("ml_esk_state_clone: invalid handle");
        return -1;
    }
    /* quantum_state_clone initializes the destination's buffers. */
    quantum_state_t* dst = calloc(1, sizeof(*dst));
    if (!dst) {
        set_error("ml_esk_state_clone: allocation failed");
        return -1;
    }
    if (quantum_state_clone(dst, src) != QS_SUCCESS) {
        quantum_state_destroy(dst);
        set_error("ml_esk_state_clone: clone failed");
        return -1;
    }
    int64_t h = alloc_state(dst);
    if (h < 0) {
        quantum_state_destroy(dst);
        return -1;
    }
    if (g_scope_depth > 0) (void)ml_esk_arena_register_state(h);
    return h;
}

void ml_esk_state_destroy(int64_t handle) {
    if (handle < 1 || handle >= ML_ESK_TABLE_CAP) return;
    if (g_states[handle]) {
        quantum_state_destroy(g_states[handle]);
        g_states[handle] = NULL;
    }
}

int32_t ml_esk_state_reset(int64_t handle) {
    quantum_state_t* s = get_state(handle);
    if (!s) return -1;
    quantum_state_reset(s);
    return 0;
}

int32_t ml_esk_state_num_qubits(int64_t handle) {
    quantum_state_t* s = get_state(handle);
    return s ? (int32_t)s->num_qubits : -1;
}

int32_t ml_esk_state_sync_to_host(int64_t handle) {
    quantum_state_t* s = get_state(handle);
    return s ? (int32_t)quantum_state_sync_to_host(s) : -1;
}

int32_t ml_esk_state_sync_from_host(int64_t handle) {
    quantum_state_t* s = get_state(handle);
    return s ? (int32_t)quantum_state_sync_from_host(s) : -1;
}

#define STATE_GATE_1Q(name, fn) \
    int32_t ml_esk_state_##name(int64_t h, int32_t q) { \
        quantum_state_t* s = get_state(h); \
        if (!s) { set_error("ml_esk_state_" #name ": invalid handle"); return -1; } \
        return (int32_t)fn(s, (int)q); \
    }

#define STATE_GATE_1Q_ANG(name, fn) \
    int32_t ml_esk_state_##name(int64_t h, int32_t q, double theta) { \
        quantum_state_t* s = get_state(h); \
        if (!s) { set_error("ml_esk_state_" #name ": invalid handle"); return -1; } \
        return (int32_t)fn(s, (int)q, theta); \
    }

#define STATE_GATE_2Q(name, fn) \
    int32_t ml_esk_state_##name(int64_t h, int32_t a, int32_t b) { \
        quantum_state_t* s = get_state(h); \
        if (!s) { set_error("ml_esk_state_" #name ": invalid handle"); return -1; } \
        return (int32_t)fn(s, (int)a, (int)b); \
    }

#define STATE_GATE_2Q_ANG(name, fn) \
    int32_t ml_esk_state_##name(int64_t h, int32_t a, int32_t b, double theta) { \
        quantum_state_t* s = get_state(h); \
        if (!s) { set_error("ml_esk_state_" #name ": invalid handle"); return -1; } \
        return (int32_t)fn(s, (int)a, (int)b, theta); \
    }

STATE_GATE_1Q(h,   gate_hadamard)
STATE_GATE_1Q(x,   gate_pauli_x)
STATE_GATE_1Q(y,   gate_pauli_y)
STATE_GATE_1Q(z,   gate_pauli_z)
STATE_GATE_1Q(s,   gate_s)
STATE_GATE_1Q(sdg, gate_s_dagger)
STATE_GATE_1Q(t,   gate_t)
STATE_GATE_1Q(tdg, gate_t_dagger)
STATE_GATE_1Q_ANG(phase, gate_phase)
STATE_GATE_1Q_ANG(rx,    gate_rx)
STATE_GATE_1Q_ANG(ry,    gate_ry)
STATE_GATE_1Q_ANG(rz,    gate_rz)
STATE_GATE_2Q(cnot, gate_cnot)
STATE_GATE_2Q(cz,   gate_cz)
STATE_GATE_2Q(swap, gate_swap)
STATE_GATE_2Q_ANG(cphase, gate_cphase)
STATE_GATE_2Q_ANG(crx,    gate_crx)
STATE_GATE_2Q_ANG(cry,    gate_cry)
STATE_GATE_2Q_ANG(crz,    gate_crz)

int32_t ml_esk_state_u3(int64_t h, int32_t q, double theta, double phi, double lam) {
    quantum_state_t* s = get_state(h);
    if (!s) return -1;
    return (int32_t)gate_u3(s, (int)q, theta, phi, lam);
}

int32_t ml_esk_state_toffoli(int64_t h, int32_t c1, int32_t c2, int32_t targ) {
    quantum_state_t* s = get_state(h);
    if (!s) return -1;
    return (int32_t)gate_toffoli(s, (int)c1, (int)c2, (int)targ);
}

int32_t ml_esk_state_fredkin(int64_t h, int32_t ctrl, int32_t t1, int32_t t2) {
    quantum_state_t* s = get_state(h);
    if (!s) return -1;
    return (int32_t)gate_fredkin(s, (int)ctrl, (int)t1, (int)t2);
}

int32_t ml_esk_state_measure(int64_t h, int32_t q) {
    quantum_state_t* s = get_state(h);
    if (!s || q < 0 || (size_t)q >= s->num_qubits) {
        set_error("ml_esk_state_measure: invalid handle or qubit");
        return -1;
    }
    quantum_entropy_ctx_t* ent = ensure_entropy();
    if (!ent) return -1;
    measurement_result_t r = quantum_measure(s, (int)q, MEASURE_COMPUTATIONAL, ent);
    return (int32_t)r.outcome;
}

double ml_esk_state_expect_z(int64_t h, int32_t q) {
    quantum_state_t* s = get_state(h);
    if (!s || q < 0 || (size_t)q >= s->num_qubits) return ml_nan();
    return measurement_expectation_z(s, (int)q);
}

double ml_esk_state_expect_x(int64_t h, int32_t q) {
    quantum_state_t* s = get_state(h);
    if (!s || q < 0 || (size_t)q >= s->num_qubits) return ml_nan();
    return measurement_expectation_x(s, (int)q);
}

double ml_esk_state_expect_y(int64_t h, int32_t q) {
    quantum_state_t* s = get_state(h);
    if (!s || q < 0 || (size_t)q >= s->num_qubits) return ml_nan();
    return measurement_expectation_y(s, (int)q);
}

double ml_esk_state_corr_zz(int64_t h, int32_t q0, int32_t q1) {
    quantum_state_t* s = get_state(h);
    if (!s) return ml_nan();
    return measurement_correlation_zz(s, (int)q0, (int)q1);
}

double ml_esk_state_prob(int64_t h, int64_t basis_idx) {
    quantum_state_t* s = get_state(h);
    if (!s || basis_idx < 0 || (uint64_t)basis_idx >= s->state_dim) return ml_nan();
    return quantum_state_get_probability(s, (uint64_t)basis_idx);
}

double ml_esk_state_amp_re(int64_t h, int64_t basis_idx) {
    quantum_state_t* s = get_state(h);
    if (!s || basis_idx < 0 || (uint64_t)basis_idx >= s->state_dim) return ml_nan();
    return creal(quantum_state_get_amplitude(s, (uint64_t)basis_idx));
}

double ml_esk_state_amp_im(int64_t h, int64_t basis_idx) {
    quantum_state_t* s = get_state(h);
    if (!s || basis_idx < 0 || (uint64_t)basis_idx >= s->state_dim) return ml_nan();
    return cimag(quantum_state_get_amplitude(s, (uint64_t)basis_idx));
}

double ml_esk_state_norm_sq(int64_t h) {
    quantum_state_t* s = get_state(h);
    if (!s || !s->amplitudes) return ml_nan();
    double sum = 0.0;
    for (size_t i = 0; i < s->state_dim; ++i) {
        double re = creal(s->amplitudes[i]);
        double im = cimag(s->amplitudes[i]);
        sum += re * re + im * im;
    }
    return sum;
}

double ml_esk_state_fidelity(int64_t ha, int64_t hb) {
    quantum_state_t* a = get_state(ha);
    quantum_state_t* b = get_state(hb);
    if (!a || !b) return ml_nan();
    return quantum_state_fidelity(a, b);
}

double ml_esk_state_bipartite_entropy(int64_t h, int32_t num_qubits_a) {
    quantum_state_t* s = get_state(h);
    if (!s || num_qubits_a <= 0 || (size_t)num_qubits_a >= s->num_qubits) return ml_nan();
    int sub[64];
    if (num_qubits_a > 64) return ml_nan();
    for (int i = 0; i < num_qubits_a; ++i) sub[i] = i;
    return quantum_state_entanglement_entropy(s, sub, (size_t)num_qubits_a);
}

/* =========================================================================
 * 4. K0 — Non-Dense & Adaptive Router
 * ========================================================================= */

int64_t ml_esk_nd_create(int32_t num_qubits, int32_t rep,
                         double prune_threshold, int64_t memory_budget_bytes) {
    if (num_qubits <= 0 || num_qubits > (int32_t)MOONLAB_ND_MAX_QUBITS ||
        rep < 0 || rep > (int32_t)MOONLAB_STATE_REP_ADAPTIVE) {
        set_error("ml_esk_nd_create: invalid qubit count or representation");
        return -1;
    }
    moonlab_nd_config_t cfg;
    moonlab_nd_config_default(&cfg);
    if (prune_threshold >= 0.0) cfg.prune_threshold = prune_threshold;
    if (memory_budget_bytes > 0) cfg.memory_budget_bytes = (size_t)memory_budget_bytes;

    moonlab_nd_state_t* s = moonlab_nd_state_create((size_t)num_qubits, (moonlab_state_rep_t)rep, &cfg);
    if (!s) {
        set_error("ml_esk_nd_create: moonlab_nd_state_create failed");
        return -1;
    }
    int64_t h = alloc_nd_state(s);
    if (h < 0) { moonlab_nd_state_free(s); return -1; }
    if (g_scope_depth > 0) (void)ml_esk_arena_register_nd_state(h);
    return h;
}

int64_t ml_esk_nd_create_sector(int32_t num_qubits, int32_t n_particles,
                                int32_t spin_conserved, int32_t n_up, int32_t n_down) {
    moonlab_nd_config_t cfg;
    moonlab_nd_config_default(&cfg);
    moonlab_nd_state_t* s = moonlab_nd_state_create_sector(
        (size_t)num_qubits, (size_t)n_particles, spin_conserved != 0,
        (size_t)n_up, (size_t)n_down, &cfg);
    if (!s) {
        set_error("ml_esk_nd_create_sector: failed");
        return -1;
    }
    int64_t h = alloc_nd_state(s);
    if (h < 0) { moonlab_nd_state_free(s); return -1; }
    if (g_scope_depth > 0) (void)ml_esk_arena_register_nd_state(h);
    return h;
}

void ml_esk_nd_destroy(int64_t h) {
    if (h < 1 || h >= ML_ESK_TABLE_CAP) return;
    if (g_nd_states[h]) {
        moonlab_nd_state_free(g_nd_states[h]);
        g_nd_states[h] = NULL;
    }
}

#define ND_GATE_1Q(name, fn) \
    int32_t ml_esk_nd_##name(int64_t h, int32_t q) { \
        moonlab_nd_state_t* s = get_nd_state(h); \
        return s ? (int32_t)fn(s, (size_t)q) : -1; \
    }
#define ND_GATE_1Q_ANG(name, fn) \
    int32_t ml_esk_nd_##name(int64_t h, int32_t q, double th) { \
        moonlab_nd_state_t* s = get_nd_state(h); \
        return s ? (int32_t)fn(s, (size_t)q, th) : -1; \
    }
#define ND_GATE_2Q(name, fn) \
    int32_t ml_esk_nd_##name(int64_t h, int32_t a, int32_t b) { \
        moonlab_nd_state_t* s = get_nd_state(h); \
        return s ? (int32_t)fn(s, (size_t)a, (size_t)b) : -1; \
    }

ND_GATE_1Q(h, moonlab_nd_apply_h)
ND_GATE_1Q(x, moonlab_nd_apply_x)
ND_GATE_1Q(y, moonlab_nd_apply_y)
ND_GATE_1Q(z, moonlab_nd_apply_z)
ND_GATE_1Q(s, moonlab_nd_apply_s)
ND_GATE_1Q(t, moonlab_nd_apply_t)
ND_GATE_1Q_ANG(rx, moonlab_nd_apply_rx)
ND_GATE_1Q_ANG(ry, moonlab_nd_apply_ry)
ND_GATE_1Q_ANG(rz, moonlab_nd_apply_rz)
ND_GATE_2Q(cnot, moonlab_nd_apply_cnot)
ND_GATE_2Q(cz,   moonlab_nd_apply_cz)
ND_GATE_2Q(swap, moonlab_nd_apply_swap)

int32_t ml_esk_nd_givens(int64_t h, int32_t q0, int32_t q1, double theta) {
    moonlab_nd_state_t* s = get_nd_state(h);
    return s ? (int32_t)moonlab_nd_apply_givens(s, (size_t)q0, (size_t)q1, theta) : -1;
}

int32_t ml_esk_nd_convert(int64_t h, int32_t target_rep) {
    moonlab_nd_state_t* s = get_nd_state(h);
    if (!s || target_rep < 0 || target_rep > (int32_t)MOONLAB_STATE_REP_ADAPTIVE) return -1;
    return (int32_t)moonlab_nd_convert(s, (moonlab_state_rep_t)target_rep);
}

double ml_esk_nd_expect_pauli_str(int64_t h, const char* pauli_str) {
    moonlab_nd_state_t* s = get_nd_state(h);
    if (!s || !pauli_str) return ml_nan();
    size_t len = strlen(pauli_str);
    moonlab_nd_pauli_t ops[MOONLAB_ND_MAX_QUBITS];
    size_t qubits[MOONLAB_ND_MAX_QUBITS];
    size_t n_ops = 0;
    for (size_t i = 0; i < len && i < MOONLAB_ND_MAX_QUBITS; ++i) {
        char c = pauli_str[i];
        if (c == 'I' || c == 'i') continue;
        if (c == 'X' || c == 'x') ops[n_ops] = MOONLAB_ND_PAULI_X;
        else if (c == 'Y' || c == 'y') ops[n_ops] = MOONLAB_ND_PAULI_Y;
        else if (c == 'Z' || c == 'z') ops[n_ops] = MOONLAB_ND_PAULI_Z;
        else return ml_nan();
        qubits[n_ops++] = i;
    }
    double val = 0.0;
    if (moonlab_nd_expectation_pauli(s, ops, qubits, n_ops, &val) != MOONLAB_ND_OK) return ml_nan();
    return val;
}

double ml_esk_nd_norm_sq(int64_t h) {
    moonlab_nd_state_t* s = get_nd_state(h);
    double n2 = 0.0;
    if (!s || moonlab_nd_norm_sq(s, &n2) != MOONLAB_ND_OK) return ml_nan();
    return n2;
}

int32_t ml_esk_nd_telemetry(int64_t h) {
    moonlab_nd_state_t* s = get_nd_state(h);
    if (!s) return -1;
    moonlab_nd_telemetry_t tel;
    memset(&tel, 0, sizeof(tel));
    if (moonlab_nd_telemetry(s, &tel) != MOONLAB_ND_OK) return -1;
    clear_results();
    g_res_i64[0] = (int64_t)tel.active_rep;
    g_res_i64[1] = (int64_t)tel.num_qubits;
    g_res_i64[2] = (int64_t)tel.active_entries;
    g_res_i64[3] = (int64_t)tel.memory_bytes;
    g_res_i64[4] = (int64_t)tel.migrations_count;
    g_res_f64[0] = tel.cumulative_l2_error;
    g_res_count = 6;
    return 0;
}

/* =========================================================================
 * 5. K1 — Wide Symplectic Sparse Pauli Dynamics (SPD)
 * ========================================================================= */

static int parse_pauli_str_k1(const char* s, moonlab_pauli_str_t* out) {
    if (!s || !out) return -1;
    moonlab_pauli_identity(out);
    size_t len = strlen(s);
    if (len > MOONLAB_PAULI_MAX_QUBITS) return -1;
    for (size_t i = 0; i < len; ++i) {
        switch (s[i]) {
            case 'I': case 'i': break;
            case 'X': case 'x': moonlab_pauli_set(out, i, MOONLAB_P_X); break;
            case 'Y': case 'y': moonlab_pauli_set(out, i, MOONLAB_P_Y); break;
            case 'Z': case 'z': moonlab_pauli_set(out, i, MOONLAB_P_Z); break;
            default: return -1;
        }
    }
    return 0;
}

int64_t ml_esk_spd_create(int32_t num_qubits, int32_t initial_cap) {
    if (num_qubits <= 0 || num_qubits > (int32_t)MOONLAB_PAULI_MAX_QUBITS) return -1;
    moonlab_pauli_sum_t* sum = moonlab_pauli_sum_create(
        (size_t)num_qubits, initial_cap > 0 ? (size_t)initial_cap : 64u);
    if (!sum) return -1;
    int64_t h = alloc_pauli_sum(sum);
    if (h < 0) { moonlab_pauli_sum_free(sum); return -1; }
    if (g_scope_depth > 0) (void)ml_esk_arena_register_pauli_sum(h);
    return h;
}

void ml_esk_spd_destroy(int64_t h) {
    if (h < 1 || h >= ML_ESK_TABLE_CAP) return;
    if (g_pauli_sums[h]) {
        moonlab_pauli_sum_free(g_pauli_sums[h]);
        g_pauli_sums[h] = NULL;
    }
}

int32_t ml_esk_spd_add_term(int64_t h, const char* pauli_str, double re, double im) {
    moonlab_pauli_sum_t* sum = get_pauli_sum(h);
    moonlab_pauli_str_t p;
    if (!sum || parse_pauli_str_k1(pauli_str, &p) != 0) return -1;
    return (int32_t)moonlab_pauli_sum_add(sum, &p, ml_cmplx(re, im));
}

int32_t ml_esk_spd_apply_h(int64_t h, int32_t q) {
    moonlab_pauli_sum_t* sum = get_pauli_sum(h);
    return sum ? (int32_t)moonlab_spd_apply_h(sum, (size_t)q) : -1;
}

int32_t ml_esk_spd_apply_s(int64_t h, int32_t q) {
    moonlab_pauli_sum_t* sum = get_pauli_sum(h);
    return sum ? (int32_t)moonlab_spd_apply_s(sum, (size_t)q) : -1;
}

int32_t ml_esk_spd_apply_cnot(int64_t h, int32_t ctrl, int32_t targ) {
    moonlab_pauli_sum_t* sum = get_pauli_sum(h);
    return sum ? (int32_t)moonlab_spd_apply_cnot(sum, (size_t)ctrl, (size_t)targ) : -1;
}

int32_t ml_esk_spd_apply_cz(int64_t h, int32_t q0, int32_t q1) {
    moonlab_pauli_sum_t* sum = get_pauli_sum(h);
    return sum ? (int32_t)moonlab_spd_apply_cz(sum, (size_t)q0, (size_t)q1) : -1;
}

int32_t ml_esk_spd_apply_pauli_rot(int64_t h, const char* gen_str, double theta,
                                   int32_t max_weight, int32_t max_terms, double coeff_tol) {
    moonlab_pauli_sum_t* sum = get_pauli_sum(h);
    moonlab_pauli_str_t gen;
    if (!sum || parse_pauli_str_k1(gen_str, &gen) != 0) return -1;
    moonlab_spd_config_t cfg;
    moonlab_spd_config_default(&cfg);
    if (max_weight >= 0) cfg.max_weight = (size_t)max_weight;
    if (max_terms >= 0)  cfg.max_terms = (size_t)max_terms;
    if (coeff_tol >= 0.0) cfg.coeff_threshold = coeff_tol;
    return (int32_t)moonlab_spd_apply_pauli_rot(sum, &gen, theta, &cfg);
}

int32_t ml_esk_spd_apply_depolarizing(int64_t h, int32_t q, double p) {
    moonlab_pauli_sum_t* sum = get_pauli_sum(h);
    return sum ? (int32_t)moonlab_spd_apply_depolarizing(sum, (size_t)q, p) : -1;
}

int32_t ml_esk_spd_apply_dephasing(int64_t h, int32_t q, double p) {
    moonlab_pauli_sum_t* sum = get_pauli_sum(h);
    return sum ? (int32_t)moonlab_spd_apply_dephasing(sum, (size_t)q, p) : -1;
}

double ml_esk_spd_expect_zero(int64_t h) {
    moonlab_pauli_sum_t* sum = get_pauli_sum(h);
    return sum ? moonlab_spd_expect_zero(sum) : ml_nan();
}

double ml_esk_spd_l1_norm(int64_t h) {
    moonlab_pauli_sum_t* sum = get_pauli_sum(h);
    return sum ? moonlab_pauli_sum_l1_norm(sum) : ml_nan();
}

double ml_esk_spd_trunc_bound(int64_t h) {
    moonlab_pauli_sum_t* sum = get_pauli_sum(h);
    return sum ? sum->trunc_l1_bound : ml_nan();
}

int64_t ml_esk_spd_term_count(int64_t h) {
    moonlab_pauli_sum_t* sum = get_pauli_sum(h);
    return sum ? (int64_t)sum->count : -1;
}

int32_t ml_esk_spd_tfim_2d_quench(int32_t rows, int32_t cols, double J, double h_field,
                                  double dt, int32_t steps, double depol_p,
                                  int32_t obs_qubit, int32_t max_weight,
                                  int32_t max_terms, double coeff_tol) {
    if (rows <= 0 || cols <= 0 || obs_qubit < 0 || obs_qubit >= rows * cols) return -1;
    moonlab_pauli_str_t obs;
    moonlab_pauli_identity(&obs);
    moonlab_pauli_set(&obs, (size_t)obs_qubit, MOONLAB_P_Z);
    moonlab_spd_config_t cfg;
    moonlab_spd_config_default(&cfg);
    if (max_weight >= 0) cfg.max_weight = (size_t)max_weight;
    if (max_terms >= 0)  cfg.max_terms = (size_t)max_terms;
    if (coeff_tol >= 0.0) cfg.coeff_threshold = coeff_tol;
    double exp_val = 0.0, trunc_b = 0.0;
    size_t final_terms = 0;
    int rc = moonlab_spd_tfim_2d_quench((size_t)rows, (size_t)cols, J, h_field, dt,
                                        (size_t)steps, depol_p, &obs, &cfg,
                                        &exp_val, &trunc_b, &final_terms);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = exp_val;
    g_res_f64[1] = trunc_b;
    g_res_i64[0] = (int64_t)final_terms;
    g_res_count = 3;
    return 0;
}

/* =========================================================================
 * 6. K2 — Tensor Networks (MPS, CA-MPS, DMRG, TDVP, iPEPS, QTCI, Planner)
 * ========================================================================= */

int64_t ml_esk_mps_create(int32_t num_qubits, int32_t max_bond_dim, double svd_cutoff) {
    if (num_qubits <= 0 || max_bond_dim <= 0) return -1;
    tn_state_config_t cfg = tn_state_config_create((uint32_t)max_bond_dim,
                                                    svd_cutoff > 0.0 ? svd_cutoff : 1e-12);
    tn_mps_state_t* s = tn_mps_create_zero((uint32_t)num_qubits, &cfg);
    if (!s) return -1;
    int64_t h = alloc_mps(s);
    if (h < 0) { tn_mps_free(s); return -1; }
    if (g_scope_depth > 0) (void)ml_esk_arena_register_mps(h);
    return h;
}

void ml_esk_mps_destroy(int64_t h) {
    if (h < 1 || h >= ML_ESK_TABLE_CAP) return;
    if (g_mps[h]) { tn_mps_free(g_mps[h]); g_mps[h] = NULL; }
}

int32_t ml_esk_mps_num_qubits(int64_t h) {
    tn_mps_state_t* s = get_mps(h);
    return s ? (int32_t)tn_mps_num_qubits(s) : -1;
}

int32_t ml_esk_mps_max_bond_dim(int64_t h) {
    tn_mps_state_t* s = get_mps(h);
    return s ? (int32_t)tn_mps_max_bond_dim(s) : -1;
}

int64_t ml_esk_ca_mps_create(int32_t num_qubits, int32_t max_bond_dim) {
    if (num_qubits <= 0 || max_bond_dim <= 0) return -1;
    moonlab_ca_mps_t* s = moonlab_ca_mps_create((uint32_t)num_qubits, (uint32_t)max_bond_dim);
    if (!s) return -1;
    int64_t h = alloc_ca_mps(s);
    if (h < 0) { moonlab_ca_mps_free(s); return -1; }
    if (g_scope_depth > 0) (void)ml_esk_arena_register_ca_mps(h);
    return h;
}

void ml_esk_ca_mps_destroy(int64_t h) {
    if (h < 1 || h >= ML_ESK_TABLE_CAP) return;
    if (g_ca_mps[h]) { moonlab_ca_mps_free(g_ca_mps[h]); g_ca_mps[h] = NULL; }
}

int32_t ml_esk_ca_mps_h(int64_t h, int32_t q) {
    moonlab_ca_mps_t* s = get_ca_mps(h); return s ? (int32_t)moonlab_ca_mps_h(s, (uint32_t)q) : -1;
}
int32_t ml_esk_ca_mps_s(int64_t h, int32_t q) {
    moonlab_ca_mps_t* s = get_ca_mps(h); return s ? (int32_t)moonlab_ca_mps_s(s, (uint32_t)q) : -1;
}
int32_t ml_esk_ca_mps_cnot(int64_t h, int32_t c, int32_t t) {
    moonlab_ca_mps_t* s = get_ca_mps(h); return s ? (int32_t)moonlab_ca_mps_cnot(s, (uint32_t)c, (uint32_t)t) : -1;
}
int32_t ml_esk_ca_mps_cz(int64_t h, int32_t a, int32_t b) {
    moonlab_ca_mps_t* s = get_ca_mps(h); return s ? (int32_t)moonlab_ca_mps_cz(s, (uint32_t)a, (uint32_t)b) : -1;
}
int32_t ml_esk_ca_mps_rx(int64_t h, int32_t q, double th) {
    moonlab_ca_mps_t* s = get_ca_mps(h); return s ? (int32_t)moonlab_ca_mps_rx(s, (uint32_t)q, th) : -1;
}
int32_t ml_esk_ca_mps_ry(int64_t h, int32_t q, double th) {
    moonlab_ca_mps_t* s = get_ca_mps(h); return s ? (int32_t)moonlab_ca_mps_ry(s, (uint32_t)q, th) : -1;
}
int32_t ml_esk_ca_mps_rz(int64_t h, int32_t q, double th) {
    moonlab_ca_mps_t* s = get_ca_mps(h); return s ? (int32_t)moonlab_ca_mps_rz(s, (uint32_t)q, th) : -1;
}
int32_t ml_esk_ca_mps_t(int64_t h, int32_t q) {
    moonlab_ca_mps_t* s = get_ca_mps(h); return s ? (int32_t)moonlab_ca_mps_t_gate(s, (uint32_t)q) : -1;
}
int32_t ml_esk_ca_mps_bond_dim(int64_t h) {
    moonlab_ca_mps_t* s = get_ca_mps(h); return s ? (int32_t)moonlab_ca_mps_current_bond_dim(s) : -1;
}
double ml_esk_ca_mps_norm(int64_t h) {
    moonlab_ca_mps_t* s = get_ca_mps(h); return s ? moonlab_ca_mps_norm(s) : ml_nan();
}
double ml_esk_ca_mps_prob_z(int64_t h, int32_t q) {
    moonlab_ca_mps_t* s = get_ca_mps(h);
    double p = 0.0;
    if (!s || moonlab_ca_mps_prob_z(s, (uint32_t)q, &p) != 0) return ml_nan();
    return p;
}

double ml_esk_dmrg_tfim_energy(int32_t num_sites, double g, int32_t max_bond_dim, int32_t num_sweeps) {
    if (num_sites < 2 || max_bond_dim <= 0 || num_sweeps <= 0) return ml_nan();
    double e = moonlab_dmrg_tfim_energy((uint32_t)num_sites, g, (uint32_t)max_bond_dim, (uint32_t)num_sweeps);
    return (e >= DBL_MAX * 0.5) ? ml_nan() : e;
}

double ml_esk_dmrg_heisenberg_energy(int32_t num_sites, double J, double Delta,
                                     double h_field, int32_t max_bond_dim, int32_t num_sweeps) {
    if (num_sites < 2 || max_bond_dim <= 0 || num_sweeps <= 0) return ml_nan();
    double e = moonlab_dmrg_heisenberg_energy((uint32_t)num_sites, J, Delta, h_field,
                                              (uint32_t)max_bond_dim, (uint32_t)num_sweeps);
    return (e >= DBL_MAX * 0.5) ? ml_nan() : e;
}

int64_t ml_esk_tdvp_create_heisenberg(int32_t num_sites, double J, double Delta, double h_field,
                                      int32_t init_chi, int32_t max_chi, double dt,
                                      int32_t imag_time, double adaptive_target_entropy) {
    moonlab_tdvp_engine_t* e = moonlab_tdvp_create_heisenberg(
        (uint32_t)num_sites, J, Delta, h_field, (uint32_t)init_chi, (uint32_t)max_chi,
        dt, (int)imag_time, adaptive_target_entropy);
    if (!e) return -1;
    int64_t h = alloc_tdvp(e);
    if (h < 0) { moonlab_tdvp_engine_free(e); return -1; }
    if (g_scope_depth > 0) (void)ml_esk_arena_register_tdvp(h);
    return h;
}

int64_t ml_esk_tdvp_create_tfim(int32_t num_sites, double J, double h_field,
                                int32_t init_chi, int32_t max_chi, double dt,
                                int32_t imag_time, double adaptive_target_entropy) {
    moonlab_tdvp_engine_t* e = moonlab_tdvp_create_tfim(
        (uint32_t)num_sites, J, h_field, (uint32_t)init_chi, (uint32_t)max_chi,
        dt, (int)imag_time, adaptive_target_entropy);
    if (!e) return -1;
    int64_t h = alloc_tdvp(e);
    if (h < 0) { moonlab_tdvp_engine_free(e); return -1; }
    if (g_scope_depth > 0) (void)ml_esk_arena_register_tdvp(h);
    return h;
}

int32_t ml_esk_tdvp_step(int64_t h) {
    moonlab_tdvp_engine_t* e = get_tdvp(h); return e ? (int32_t)moonlab_tdvp_step(e) : -1;
}
int32_t ml_esk_tdvp_evolve_to(int64_t h, double t) {
    moonlab_tdvp_engine_t* e = get_tdvp(h); return e ? (int32_t)moonlab_tdvp_evolve_to(e, t) : -1;
}
double ml_esk_tdvp_current_time(int64_t h) {
    moonlab_tdvp_engine_t* e = get_tdvp(h); return e ? moonlab_tdvp_current_time(e) : ml_nan();
}
double ml_esk_tdvp_current_energy(int64_t h) {
    moonlab_tdvp_engine_t* e = get_tdvp(h); return e ? moonlab_tdvp_current_energy(e) : ml_nan();
}
double ml_esk_tdvp_current_norm(int64_t h) {
    moonlab_tdvp_engine_t* e = get_tdvp(h); return e ? moonlab_tdvp_current_norm(e) : ml_nan();
}
int32_t ml_esk_tdvp_current_max_bond(int64_t h) {
    moonlab_tdvp_engine_t* e = get_tdvp(h); return e ? (int32_t)moonlab_tdvp_current_max_bond_dim(e) : -1;
}
void ml_esk_tdvp_destroy(int64_t h) {
    if (h < 1 || h >= ML_ESK_TABLE_CAP) return;
    if (g_tdvp[h]) { moonlab_tdvp_engine_free(g_tdvp[h]); g_tdvp[h] = NULL; }
}

int32_t ml_esk_ipeps_tfim_run(int32_t D, int32_t chi, double J, double h_field,
                              double tau, int32_t su_steps, int32_t ctmrg_iters) {
    if (D <= 0 || chi <= 0 || su_steps < 0 || ctmrg_iters <= 0) return -1;
    moonlab_ipeps_t* p = moonlab_ipeps_create((size_t)D, (size_t)chi);
    if (!p) return -1;
    moonlab_ipeps_set_product(p, M_PI * 0.25);
    int rc = moonlab_ipeps_simple_update_tfim(p, J, h_field, tau, (size_t)su_steps);
    double mz = 0.0, mx = 0.0, e_site = 0.0;
    if (rc == 0) {
        rc = moonlab_ipeps_ctmrg_expect(p, J, h_field, (size_t)ctmrg_iters, &mz, &mx, &e_site);
    }
    moonlab_ipeps_free(p);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = mz;
    g_res_f64[1] = mx;
    g_res_f64[2] = e_site;
    g_res_count = 3;
    return 0;
}

static double qtci_sin_cb(double x, void* ctx) {
    double freq = *(const double*)ctx;
    return sin(freq * x);
}

int32_t ml_esk_qtci_sin_quadrature(double freq, double x_min, double x_max,
                                   int32_t num_bits, int32_t max_bond_dim, double tol) {
    if (num_bits <= 0 || max_bond_dim <= 0) return -1;
    moonlab_qtci_t* q = moonlab_qtci_build(qtci_sin_cb, &freq, x_min, x_max,
                                           (size_t)num_bits, (size_t)max_bond_dim, tol);
    if (!q) return -1;
    double integral = moonlab_qtci_integrate(q);
    double max_err = q->max_pivot_err;
    size_t evals = q->eval_count;
    moonlab_qtci_free(q);
    clear_results();
    g_res_f64[0] = integral;
    g_res_f64[1] = max_err;
    g_res_i64[0] = (int64_t)evals;
    g_res_count = 3;
    return 0;
}

int32_t ml_esk_tn_plan_chain(int32_t num_tensors, int32_t bond_dim,
                             int64_t memory_limit_bytes, int64_t seed) {
    if (num_tensors < 2 || num_tensors > (int32_t)MOONLAB_TN_MAX_TENSORS || bond_dim <= 0) return -1;
    moonlab_tn_hypergraph_t hg;
    memset(&hg, 0, sizeof(hg));
    hg.num_tensors = (size_t)num_tensors;
    hg.num_indices = (size_t)(num_tensors - 1);
    for (size_t i = 0; i < hg.num_indices; ++i) hg.index_dims[i] = (size_t)bond_dim;
    for (size_t t = 0; t < hg.num_tensors; ++t) {
        size_t r = 0;
        if (t > 0) hg.tensor_indices[t][r++] = t - 1;
        if (t + 1 < hg.num_tensors) hg.tensor_indices[t][r++] = t;
        hg.tensor_ranks[t] = r;
    }
    moonlab_tn_plan_t plan;
    memset(&plan, 0, sizeof(plan));
    int rc = moonlab_tn_plan_contraction(&hg,
                                         memory_limit_bytes > 0 ? (size_t)memory_limit_bytes : (size_t)(64ULL << 20),
                                         (uint64_t)seed, &plan);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = plan.total_flops;
    g_res_f64[1] = plan.naive_linear_flops;
    g_res_f64[2] = plan.slice_factor;
    g_res_i64[0] = (int64_t)plan.num_steps;
    g_res_i64[1] = (int64_t)plan.num_sliced;
    g_res_i64[2] = (int64_t)plan.peak_bytes;
    g_res_count = 6;
    moonlab_tn_plan_free(&plan);
    return 0;
}

/* =========================================================================
 * 7. K3 — Open Systems, GRAPE Pulse Control & Quantum Metrology
 * ========================================================================= */

int32_t ml_esk_lindblad_qubit_decay(double omega, double gamma, double dt, int32_t steps) {
    if (gamma < 0.0 || dt <= 0.0 || steps <= 0) return -1;
    double _Complex H[4] = {
        ml_cmplx(0.5 * omega, 0.0), ml_cmplx(0.0, 0.0),
        ml_cmplx(0.0, 0.0),         ml_cmplx(-0.5 * omega, 0.0)
    };
    double sg = sqrt(gamma);
    double _Complex L[4] = {
        ml_cmplx(0.0, 0.0), ml_cmplx(sg, 0.0),
        ml_cmplx(0.0, 0.0), ml_cmplx(0.0, 0.0)
    };
    const double _Complex* c_ops[1] = { L };
    double _Complex rho0[4] = {
        ml_cmplx(0.0, 0.0), ml_cmplx(0.0, 0.0),
        ml_cmplx(0.0, 0.0), ml_cmplx(1.0, 0.0)
    };
    double _Complex rho_out[4] = {0};
    int rc = moonlab_lindblad_evolve(2, H, c_ops, 1, rho0, dt, (size_t)steps, rho_out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = creal(rho_out[0]);
    g_res_f64[1] = creal(rho_out[3]);
    g_res_f64[2] = creal(rho_out[0]) + creal(rho_out[3]);
    g_res_count = 3;
    return 0;
}

int32_t ml_esk_heom_qubit_evolve(double omega, double c_re, double c_im, double gamma,
                                 int32_t tier_depth, double dt, int32_t steps) {
    if (tier_depth < 1 || dt <= 0.0 || steps <= 0) return -1;
    double _Complex H[4] = {
        ml_cmplx(0.5 * omega, 0.0), ml_cmplx(0.0, 0.0),
        ml_cmplx(0.0, 0.0),         ml_cmplx(-0.5 * omega, 0.0)
    };
    double _Complex Q[4] = {
        ml_cmplx(0.5, 0.0), ml_cmplx(0.0, 0.0),
        ml_cmplx(0.0, 0.0), ml_cmplx(-0.5, 0.0)
    };
    double _Complex rho0[4] = {
        ml_cmplx(0.5, 0.0), ml_cmplx(0.5, 0.0),
        ml_cmplx(0.5, 0.0), ml_cmplx(0.5, 0.0)
    };
    double _Complex rho_out[4] = {0};
    int rc = moonlab_heom_evolve(2, H, Q, c_re, c_im, gamma, (size_t)tier_depth,
                                 rho0, dt, (size_t)steps, rho_out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = creal(rho_out[0]);
    g_res_f64[1] = creal(rho_out[3]);
    g_res_f64[2] = cabs(rho_out[1]);
    g_res_count = 3;
    return 0;
}

int32_t ml_esk_tempo_spin_boson(double eps, double delta, double alpha, double w_c,
                                double beta, double dt, int32_t steps, int32_t memory_steps) {
    if (steps <= 0 || memory_steps <= 0) return -1;
    double _Complex rho0[4] = {
        ml_cmplx(1.0, 0.0), ml_cmplx(0.0, 0.0),
        ml_cmplx(0.0, 0.0), ml_cmplx(0.0, 0.0)
    };
    double _Complex rho_out[4] = {0};
    int rc = moonlab_tempo_spin_boson(eps, delta, alpha, w_c, beta, dt,
                                      (size_t)steps, (size_t)memory_steps, rho0, rho_out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = creal(rho_out[0]);
    g_res_f64[1] = creal(rho_out[3]);
    g_res_f64[2] = creal(rho_out[0]) - creal(rho_out[3]);
    g_res_count = 3;
    return 0;
}

int32_t ml_esk_grape_1q_x_gate(int32_t n_slices, double dt, int32_t max_iters,
                               double lr, double target_fidelity) {
    if (n_slices <= 0 || n_slices > 512 || dt <= 0.0 || max_iters <= 0) return -1;
    double _Complex H_drift[4] = {
        ml_cmplx(0.1, 0.0), ml_cmplx(0.0, 0.0),
        ml_cmplx(0.0, 0.0), ml_cmplx(-0.1, 0.0)
    };
    double _Complex Hx[4] = {
        ml_cmplx(0.0, 0.0), ml_cmplx(0.5, 0.0),
        ml_cmplx(0.5, 0.0), ml_cmplx(0.0, 0.0)
    };
    double _Complex Hy[4] = {
        ml_cmplx(0.0, 0.0), ml_cmplx(0.0, -0.5),
        ml_cmplx(0.0, 0.5), ml_cmplx(0.0, 0.0)
    };
    const double _Complex* H_ctrl[2] = { Hx, Hy };
    double _Complex U_target[4] = {
        ml_cmplx(0.0, 0.0), ml_cmplx(1.0, 0.0),
        ml_cmplx(1.0, 0.0), ml_cmplx(0.0, 0.0)
    };
    double u[2 * 512];
    for (int i = 0; i < 2 * n_slices; ++i) u[i] = 0.2;
    moonlab_grape_result_t res;
    memset(&res, 0, sizeof(res));
    int rc = moonlab_grape_optimize(2, H_drift, H_ctrl, 2, U_target,
                                    (size_t)n_slices, dt, (size_t)max_iters, lr,
                                    target_fidelity, u, &res);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = res.final_fidelity;
    g_res_f64[1] = res.grad_norm;
    g_res_i64[0] = (int64_t)res.iterations_used;
    g_res_count = 3;
    return 0;
}

int32_t ml_esk_qfi_qubit_z(double theta) {
    double c = cos(0.5 * theta), s = sin(0.5 * theta);
    double _Complex rho[4] = {
        ml_cmplx(c * c, 0.0), ml_cmplx(c * s, 0.0),
        ml_cmplx(c * s, 0.0), ml_cmplx(s * s, 0.0)
    };
    double _Complex G[4] = {
        ml_cmplx(0.5, 0.0), ml_cmplx(0.0, 0.0),
        ml_cmplx(0.0, 0.0), ml_cmplx(-0.5, 0.0)
    };
    double qfi = 0.0, qcrb = 0.0;
    int rc = moonlab_qfi_density_matrix(2, rho, G, &qfi, &qcrb);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = qfi;
    g_res_f64[1] = qcrb;
    g_res_count = 2;
    return 0;
}

int32_t ml_esk_nv_magnetometry(double t2_star_s, double t2_echo_s, double contrast,
                               double photons_per_shot, double overhead_s, int32_t num_nv) {
    if (num_nv <= 0) return -1;
    moonlab_nv_sensitivity_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_nv_magnetometry_ramsey(t2_star_s, t2_echo_s, contrast,
                                            photons_per_shot, overhead_s, (size_t)num_nv, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.dc_ramsey_t_per_rt_hz;
    g_res_f64[1] = out.ac_cpmg_t_per_rt_hz;
    g_res_f64[2] = out.optimal_tau_dc_s;
    g_res_f64[3] = out.optimal_tau_ac_s;
    g_res_count = 4;
    return 0;
}

/* =========================================================================
 * 8. K4 — Clifford, qLDPC Decoders, MWPM/Sparse-Blossom & Cultivation
 * ========================================================================= */

int64_t ml_esk_clifford_create(int32_t num_qubits) {
    if (num_qubits <= 0) return -1;
    clifford_tableau_t* t = clifford_tableau_create((size_t)num_qubits);
    if (!t) return -1;
    int64_t h = alloc_clifford(t);
    if (h < 0) { clifford_tableau_free(t); return -1; }
    if (g_scope_depth > 0) (void)ml_esk_arena_register_clifford(h);
    return h;
}

void ml_esk_clifford_destroy(int64_t h) {
    if (h < 1 || h >= ML_ESK_TABLE_CAP) return;
    if (g_cliffords[h]) { clifford_tableau_free(g_cliffords[h]); g_cliffords[h] = NULL; }
}

int32_t ml_esk_clifford_h(int64_t h, int32_t q) {
    clifford_tableau_t* t = get_clifford(h); return t ? (int32_t)clifford_h(t, (size_t)q) : -1;
}
int32_t ml_esk_clifford_s(int64_t h, int32_t q) {
    clifford_tableau_t* t = get_clifford(h); return t ? (int32_t)clifford_s(t, (size_t)q) : -1;
}
int32_t ml_esk_clifford_cnot(int64_t h, int32_t c, int32_t targ) {
    clifford_tableau_t* t = get_clifford(h); return t ? (int32_t)clifford_cnot(t, (size_t)c, (size_t)targ) : -1;
}
int32_t ml_esk_clifford_cz(int64_t h, int32_t a, int32_t b) {
    clifford_tableau_t* t = get_clifford(h); return t ? (int32_t)clifford_cz(t, (size_t)a, (size_t)b) : -1;
}
int32_t ml_esk_clifford_measure(int64_t h, int32_t q, int64_t seed) {
    clifford_tableau_t* t = get_clifford(h);
    if (!t) return -1;
    uint64_t rng = (seed != 0) ? (uint64_t)seed : UINT64_C(0x9E3779B97F4A7C15);
    int outcome = 0, kind = 0;
    if (clifford_measure(t, (size_t)q, &rng, &outcome, &kind) != CLIFFORD_SUCCESS) return -1;
    return (int32_t)outcome;
}

int32_t ml_esk_qldpc_decode_code(int32_t code_id, int32_t decoder_kind,
                                 int32_t error_bit_idx, double phys_p,
                                 int32_t max_bp_iters, int64_t seed) {
    moonlab_parity_matrix_t* H = (code_id == 0)
        ? moonlab_parity_steane_7_1_3()
        : moonlab_parity_bivariate_bicycle_72_12_6();
    if (!H) return -1;

    uint8_t* err = (uint8_t*)calloc(H->num_vars, 1);
    uint8_t* syn = (uint8_t*)calloc(H->num_checks, 1);
    uint8_t* corr = (uint8_t*)calloc(H->num_vars, 1);
    double* priors = (double*)malloc(H->num_vars * sizeof(double));
    if (!err || !syn || !corr || !priors) {
        free(err); free(syn); free(corr); free(priors); moonlab_parity_free(H);
        return -1;
    }
    if (error_bit_idx >= 0 && (size_t)error_bit_idx < H->num_vars) {
        err[error_bit_idx] = 1;
    }
    for (size_t j = 0; j < H->num_vars; ++j) {
        priors[j] = (phys_p > 0.0 && phys_p < 0.5) ? phys_p : 0.01;
    }
    moonlab_parity_syndrome(H, err, syn);

    moonlab_qldpc_decode_config_t cfg;
    moonlab_qldpc_config_default(&cfg);
    cfg.kind = (moonlab_qldpc_decoder_kind_t)decoder_kind;
    if (max_bp_iters > 0) cfg.max_bp_iters = (size_t)max_bp_iters;
    cfg.seed = (seed != 0) ? (uint64_t)seed : 42u;

    moonlab_qldpc_decode_result_t res;
    memset(&res, 0, sizeof(res));
    int rc = moonlab_qldpc_decode(H, syn, priors, NULL, &cfg, corr, &res);

    int exact_match = 1;
    for (size_t j = 0; j < H->num_vars; ++j) {
        if ((corr[j] & 1u) != (err[j] & 1u)) { exact_match = 0; break; }
    }

    free(err); free(syn); free(corr); free(priors); moonlab_parity_free(H);
    if (rc != 0) return rc;

    clear_results();
    g_res_i64[0] = res.converged ? 1 : 0;
    g_res_i64[1] = (int64_t)res.weight;
    g_res_i64[2] = (int64_t)res.bp_iters_used;
    g_res_i64[3] = exact_match;
    g_res_f64[0] = res.log_likelihood_cost;
    g_res_count = 5;
    return 0;
}

int32_t ml_esk_qldpc_decode_erasure_steane(int32_t error_mask, int32_t erasure_mask) {
    moonlab_parity_matrix_t* H = moonlab_parity_steane_7_1_3();
    if (!H) return -1;
    uint8_t err[7] = {0}, eras[7] = {0}, syn[3] = {0}, corr[7] = {0};
    for (int i = 0; i < 7; ++i) {
        err[i] = (uint8_t)((error_mask >> i) & 1);
        eras[i] = (uint8_t)((erasure_mask >> i) & 1);
    }
    moonlab_parity_syndrome(H, err, syn);
    moonlab_qldpc_decode_result_t res;
    memset(&res, 0, sizeof(res));
    int rc = moonlab_qldpc_decode_erasure(H, syn, eras, corr, &res);
    int exact = 1;
    for (int i = 0; i < 7; ++i) if ((corr[i] & 1u) != err[i]) exact = 0;
    moonlab_parity_free(H);
    if (rc != 0) return rc;
    clear_results();
    g_res_i64[0] = res.converged ? 1 : 0;
    g_res_i64[1] = (int64_t)res.weight;
    g_res_i64[2] = exact;
    g_res_count = 3;
    return 0;
}

int32_t ml_esk_magic_state_cultivation(int32_t d_cultivate, double physical_p,
                                       int32_t mc_trials, int64_t seed) {
    moonlab_cultivation_result_t res;
    memset(&res, 0, sizeof(res));
    int rc = moonlab_magic_state_cultivation_estimate(
        (size_t)d_cultivate, physical_p, (size_t)mc_trials, (uint64_t)seed, &res);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = res.survival_probability;
    g_res_f64[1] = res.logical_t_infidelity;
    g_res_f64[2] = res.qubit_cycles_per_t_state;
    g_res_f64[3] = res.factory_15to1_qubit_cycles;
    g_res_f64[4] = res.spacetime_speedup;
    g_res_count = 5;
    return 0;
}

int32_t ml_esk_mwpm_decode_rep_chain(int32_t distance, int32_t defect_a, int32_t defect_b,
                                     double p_err, int32_t use_sparse) {
    if (distance < 3 || distance > 65 || p_err <= 0.0 || p_err >= 0.5) return -1;
    size_t ndet = (size_t)(distance - 1);
    size_t nedge = (size_t)distance;
    uint32_t ea[66], eb[66];
    double ew[66];
    uint64_t eobs[66];
    double w = log((1.0 - p_err) / p_err);
    /* Edge 0: boundary <-> det 0 (flips observable 0). */
    ea[0] = 0; eb[0] = MOONLAB_MWPM_BOUNDARY; ew[0] = w; eobs[0] = 1ULL;
    for (size_t i = 1; i < ndet; ++i) {
        ea[i] = (uint32_t)(i - 1);
        eb[i] = (uint32_t)i;
        ew[i] = w;
        eobs[i] = 0ULL;
    }
    /* Last edge: det (ndet-1) <-> boundary. */
    ea[ndet] = (uint32_t)(ndet - 1);
    eb[ndet] = MOONLAB_MWPM_BOUNDARY;
    ew[ndet] = w;
    eobs[ndet] = 0ULL;

    moonlab_mwpm_decoder_t* dec = use_sparse
        ? moonlab_mwpm_decoder_new_sparse(ndet, 1, ea, eb, ew, eobs, nedge)
        : moonlab_mwpm_decoder_new(ndet, 1, ea, eb, ew, eobs, nedge);
    if (!dec) return -1;
    if (use_sparse) moonlab_mwpm_decoder_set_weight_mode(dec, MOONLAB_MWPM_MODE_PLAIN);

    uint8_t det[66] = {0};
    if (defect_a >= 0 && (size_t)defect_a < ndet) det[defect_a] ^= 1u;
    if (defect_b >= 0 && (size_t)defect_b < ndet) det[defect_b] ^= 1u;
    uint8_t obs_out = 0;
    double weight_out = 0.0;
    long rc = moonlab_mwpm_decode_batch_weights(dec, det, 1, 1, &obs_out, &weight_out);
    moonlab_mwpm_decoder_free(dec);
    if (rc < 0) return -1;
    clear_results();
    g_res_i64[0] = (int64_t)obs_out;
    g_res_f64[0] = weight_out;
    g_res_count = 2;
    return 0;
}

/* =========================================================================
 * 9. K5 — Circuit IR, ZX, Gridsynth, SABRE, QCEC, QRE & Cryptanalysis
 * ========================================================================= */

int64_t ml_esk_ir_create(int32_t num_qubits, int32_t num_cbits) {
    if (num_qubits <= 0 || num_cbits < 0) return -1;
    moonlab_ir_circuit_t* c = moonlab_ir_create((size_t)num_qubits, (size_t)num_cbits);
    if (!c) return -1;
    int64_t h = alloc_circuit(c);
    if (h < 0) { moonlab_ir_free(c); return -1; }
    if (g_scope_depth > 0) (void)ml_esk_arena_register_circuit(h);
    return h;
}

int64_t ml_esk_ir_parse_qasm3(const char* qasm_src) {
    if (!qasm_src) return -1;
    moonlab_ir_circuit_t* c = moonlab_ir_parse_qasm3(qasm_src);
    if (!c) { set_error("ml_esk_ir_parse_qasm3: parse failed"); return -1; }
    int64_t h = alloc_circuit(c);
    if (h < 0) { moonlab_ir_free(c); return -1; }
    if (g_scope_depth > 0) (void)ml_esk_arena_register_circuit(h);
    return h;
}

void ml_esk_ir_destroy(int64_t h) {
    if (h < 1 || h >= ML_ESK_TABLE_CAP) return;
    if (g_circuits[h]) { moonlab_ir_free(g_circuits[h]); g_circuits[h] = NULL; }
}

int32_t ml_esk_ir_num_qubits(int64_t h) {
    moonlab_ir_circuit_t* c = get_circuit(h); return c ? (int32_t)c->num_qubits : -1;
}

int32_t ml_esk_ir_num_ops(int64_t h) {
    moonlab_ir_circuit_t* c = get_circuit(h); return c ? (int32_t)c->num_ops : -1;
}

int32_t ml_esk_ir_append_gate(int64_t h, int32_t kind, int32_t q0, int32_t q1,
                              int32_t q2, double angle) {
    moonlab_ir_circuit_t* c = get_circuit(h);
    if (!c || kind < 0 || kind > (int32_t)MOONLAB_IR_RESET) return -1;
    moonlab_ir_op_t op;
    memset(&op, 0, sizeof(op));
    op.kind = (moonlab_ir_op_kind_t)kind;
    op.angle = angle;
    op.cond_cbit = -1;
    if (kind == MOONLAB_IR_CCX) {
        op.qubits[0] = (size_t)q0; op.qubits[1] = (size_t)q1; op.qubits[2] = (size_t)q2;
        op.num_qubits = 3;
    } else if (kind == MOONLAB_IR_CX || kind == MOONLAB_IR_CZ || kind == MOONLAB_IR_SWAP) {
        op.qubits[0] = (size_t)q0; op.qubits[1] = (size_t)q1;
        op.num_qubits = 2;
    } else {
        op.qubits[0] = (size_t)q0;
        op.num_qubits = 1;
        if (kind == MOONLAB_IR_MEASURE) op.cbit = (size_t)(q1 >= 0 ? q1 : 0);
    }
    return (int32_t)moonlab_ir_append(c, &op);
}

int32_t ml_esk_ir_emit_qasm3(int64_t h, char* buf, int64_t buf_size) {
    moonlab_ir_circuit_t* c = get_circuit(h);
    if (!c || !buf || buf_size <= 0) return -1;
    char* out = moonlab_ir_emit_qasm3(c);
    if (!out) return -1;
    size_t len = strlen(out);
    size_t copy = len < (size_t)(buf_size - 1) ? len : (size_t)(buf_size - 1);
    memcpy(buf, out, copy);
    buf[copy] = '\0';
    free(out);
    return (int32_t)copy;
}

int32_t ml_esk_ir_emit_qir(int64_t h, const char* entry_name, char* buf, int64_t buf_size) {
    moonlab_ir_circuit_t* c = get_circuit(h);
    if (!c || !buf || buf_size <= 0) return -1;
    char* out = moonlab_ir_emit_qir(c, entry_name ? entry_name : "moonlab_entry");
    if (!out) return -1;
    size_t len = strlen(out);
    size_t copy = len < (size_t)(buf_size - 1) ? len : (size_t)(buf_size - 1);
    memcpy(buf, out, copy);
    buf[copy] = '\0';
    free(out);
    return (int32_t)copy;
}

int32_t ml_esk_ir_execute_k0(int64_t ir_handle, int64_t nd_handle, int64_t seed) {
    moonlab_ir_circuit_t* c = get_circuit(ir_handle);
    moonlab_nd_state_t* s = get_nd_state(nd_handle);
    if (!c || !s) return -1;
    uint8_t cbits[256] = {0};
    return (int32_t)moonlab_ir_execute_k0(c, s, cbits, (uint64_t)seed);
}

int64_t ml_esk_ir_optimize_zx(int64_t h) {
    moonlab_ir_circuit_t* c = get_circuit(h);
    if (!c) return -1;
    moonlab_opt_stats_t stats;
    memset(&stats, 0, sizeof(stats));
    moonlab_ir_circuit_t* opt = moonlab_ir_optimize_zx(c, &stats);
    if (!opt) return -1;
    int64_t nh = alloc_circuit(opt);
    if (nh < 0) { moonlab_ir_free(opt); return -1; }
    if (g_scope_depth > 0) (void)ml_esk_arena_register_circuit(nh);
    clear_results();
    g_res_i64[0] = (int64_t)stats.ops_before;
    g_res_i64[1] = (int64_t)stats.ops_after;
    g_res_i64[2] = (int64_t)stats.t_count_before;
    g_res_i64[3] = (int64_t)stats.t_count_after;
    g_res_i64[4] = (int64_t)stats.cancellations;
    g_res_count = 5;
    return nh;
}

int32_t ml_esk_ir_synthesize_rz(double theta, double eps, int64_t append_ir_handle, int32_t target_qubit) {
    moonlab_ir_circuit_t* c = (append_ir_handle > 0) ? get_circuit(append_ir_handle) : NULL;
    moonlab_rz_synth_result_t res;
    memset(&res, 0, sizeof(res));
    int rc = moonlab_ir_synthesize_rz_clifford_t(theta, eps, c, (size_t)target_qubit, &res);
    if (rc != 0) return rc;
    clear_results();
    g_res_i64[0] = (int64_t)res.t_count;
    g_res_i64[1] = (int64_t)res.h_count;
    g_res_f64[0] = res.synthesis_error;
    g_res_count = 3;
    return 0;
}

int64_t ml_esk_ir_route_sabre_line(int64_t h, int32_t num_phys_qubits, double two_qubit_err_rate) {
    moonlab_ir_circuit_t* c = get_circuit(h);
    if (!c || num_phys_qubits < (int32_t)c->num_qubits || num_phys_qubits > 64) return -1;
    size_t n_edges = (num_phys_qubits > 1) ? (size_t)(num_phys_qubits - 1) : 0u;
    size_t eu[64], ev[64];
    for (size_t i = 0; i < n_edges; ++i) { eu[i] = i; ev[i] = i + 1; }
    moonlab_coupling_map_t map;
    map.num_phys_qubits = (size_t)num_phys_qubits;
    map.edges_u = eu;
    map.edges_v = ev;
    map.num_edges = n_edges;

    moonlab_sabre_result_t res;
    memset(&res, 0, sizeof(res));
    moonlab_ir_circuit_t* routed = moonlab_ir_route_sabre(c, &map, two_qubit_err_rate, &res);
    if (!routed) return -1;
    int64_t nh = alloc_circuit(routed);
    if (nh < 0) { moonlab_ir_free(routed); return -1; }
    if (g_scope_depth > 0) (void)ml_esk_arena_register_circuit(nh);
    clear_results();
    g_res_i64[0] = (int64_t)res.swaps_inserted;
    g_res_i64[1] = (int64_t)res.cx_depth_after;
    g_res_f64[0] = res.added_error_overhead;
    g_res_count = 3;
    return nh;
}

int32_t ml_esk_ir_check_equivalence(int64_t ha, int64_t hb, double tol) {
    moonlab_ir_circuit_t* ca = get_circuit(ha);
    moonlab_ir_circuit_t* cb = get_circuit(hb);
    if (!ca || !cb) return -1;
    bool eq = false;
    double fid = 0.0;
    int rc = moonlab_ir_check_equivalence(ca, cb, NULL, tol, &eq, &fid);
    if (rc != 0) return rc;
    clear_results();
    g_res_i64[0] = eq ? 1 : 0;
    g_res_f64[0] = fid;
    g_res_count = 2;
    return 0;
}

int32_t ml_esk_qre_estimate(int64_t h, double phys_err, double cycle_us, double target_algo_err) {
    moonlab_ir_circuit_t* c = get_circuit(h);
    if (!c) return -1;
    moonlab_ftqc_resource_est_t est;
    memset(&est, 0, sizeof(est));
    int rc = moonlab_qre_estimate_circuit(c, phys_err, cycle_us, target_algo_err, &est);
    if (rc != 0) return rc;
    clear_results();
    g_res_i64[0] = (int64_t)est.logical_qubits;
    g_res_i64[1] = (int64_t)est.t_count;
    g_res_i64[2] = (int64_t)est.code_distance;
    g_res_i64[3] = (int64_t)est.phys_qubits_surface_15to1;
    g_res_i64[4] = (int64_t)est.phys_qubits_cultivation;
    g_res_i64[5] = (int64_t)est.phys_qubits_qldpc;
    g_res_f64[0] = est.runtime_sec_surface;
    g_res_f64[1] = est.runtime_sec_cultivation;
    g_res_count = 8;
    return 0;
}

int32_t ml_esk_cryptanalysis_estimate(int32_t target, int32_t param_bits, double maxdepth_log2) {
    moonlab_cryptanalysis_report_t rep;
    memset(&rep, 0, sizeof(rep));
    int rc = moonlab_cryptanalysis_estimate((moonlab_crypto_target_t)target,
                                            (size_t)param_bits, maxdepth_log2, &rep);
    if (rc != 0) return rc;
    clear_results();
    g_res_i64[0] = (int64_t)rep.logical_qubits;
    g_res_f64[0] = rep.log2_t_gates;
    g_res_f64[1] = rep.phys_qubits_1e3;
    g_res_f64[2] = rep.runtime_hours_1e3;
    g_res_f64[3] = rep.post_quantum_bits;
    g_res_count = 5;
    return 0;
}

/* =========================================================================
 * 10. K6 — PQC Suite & Bell-Certified QRNG
 * ========================================================================= */

int32_t ml_esk_qrng_bytes(uint8_t* buf, int64_t size) {
    if (size < 0) return -1;
    return (int32_t)moonlab_qrng_bytes(buf, (size_t)size);
}

int64_t ml_esk_qrng_u64(void) {
    uint64_t val = 0;
    if (moonlab_qrng_bytes((uint8_t*)&val, sizeof(val)) != 0) {
        set_error("ml_esk_qrng_u64: QRNG failed");
        return -1;
    }
    return (int64_t)(val & 0x7FFFFFFFFFFFFFFFULL);
}

int32_t ml_esk_qrng_status(void) {
    moonlab_qrng_status_t st;
    memset(&st, 0, sizeof(st));
    int rc = moonlab_qrng_get_status(&st);
    if (rc != 0) return rc;
    clear_results();
    g_res_i64[0] = (int64_t)st.capabilities;
    g_res_i64[1] = (int64_t)st.conditioned_requests;
    g_res_i64[2] = (int64_t)st.bell_tests_passed;
    g_res_f64[0] = st.average_chsh;
    g_res_count = 4;
    return 0;
}

double ml_esk_bell_chsh(int32_t num_trials) {
    if (num_trials < 4) return ml_nan();
    bell_test_config_t cfg = bell_test_default_config();
    cfg.num_trials = (int)num_trials;
    cfg.alice_angle_1 = 0.0;
    cfg.alice_angle_2 = M_PI * 0.5;
    cfg.bob_angle_1   = M_PI * 0.25;
    cfg.bob_angle_2   = -M_PI * 0.25;
    bell_test_results_t res;
    if (bell_test_run_chsh(&cfg, &res) != 0) return ml_nan();
    return res.S;
}

int32_t ml_esk_eat_diqrng_certify(double chsh_s, int64_t num_rounds,
                                  double eps_smooth, double eps_ea) {
    moonlab_eat_diqrng_report_t rep;
    memset(&rep, 0, sizeof(rep));
    int rc = moonlab_eat_diqrng_certify(chsh_s, (size_t)num_rounds, eps_smooth, eps_ea, &rep);
    if (rc != 0) return rc;
    clear_results();
    g_res_i64[0] = rep.bell_violated ? 1 : 0;
    g_res_f64[0] = rep.asymptotic_rate_per_round;
    g_res_f64[1] = rep.finite_size_penalty_bits;
    g_res_f64[2] = rep.certified_min_entropy_bits;
    g_res_f64[3] = rep.extractable_bits;
    g_res_count = 5;
    return 0;
}

int32_t ml_esk_mlkem_roundtrip_check(int32_t level) {
    uint8_t k1[32] = {0}, k2[32] = {0};
    if (level == 512) {
        uint8_t ek[MOONLAB_MLKEM512_PUBLICKEYBYTES], dk[MOONLAB_MLKEM512_SECRETKEYBYTES], ct[MOONLAB_MLKEM512_CIPHERTEXTBYTES];
        if (moonlab_mlkem512_keygen_qrng(ek, dk) != 0) return -1;
        if (moonlab_mlkem512_encaps_qrng(ct, k1, ek) != 0) return -2;
        moonlab_mlkem512_decaps(k2, ct, dk);
    } else if (level == 768) {
        uint8_t ek[MOONLAB_MLKEM768_PUBLICKEYBYTES], dk[MOONLAB_MLKEM768_SECRETKEYBYTES], ct[MOONLAB_MLKEM768_CIPHERTEXTBYTES];
        if (moonlab_mlkem768_keygen_qrng(ek, dk) != 0) return -1;
        if (moonlab_mlkem768_encaps_qrng(ct, k1, ek) != 0) return -2;
        moonlab_mlkem768_decaps(k2, ct, dk);
    } else if (level == 1024) {
        uint8_t ek[MOONLAB_MLKEM1024_PUBLICKEYBYTES], dk[MOONLAB_MLKEM1024_SECRETKEYBYTES], ct[MOONLAB_MLKEM1024_CIPHERTEXTBYTES];
        if (moonlab_mlkem1024_keygen_qrng(ek, dk) != 0) return -1;
        if (moonlab_mlkem1024_encaps_qrng(ct, k1, ek) != 0) return -2;
        moonlab_mlkem1024_decaps(k2, ct, dk);
    } else {
        return -3;
    }
    return (memcmp(k1, k2, 32) == 0) ? 1 : 0;
}

int32_t ml_esk_mldsa_roundtrip(int32_t level, const char* msg) {
    if (!msg) return -1;
    uint8_t seed[32];
    for (int i = 0; i < 32; ++i) seed[i] = (uint8_t)(0xA5u ^ (uint8_t)i);
    moonlab_mldsa_pk_t* pk = (moonlab_mldsa_pk_t*)calloc(1, sizeof(*pk));
    moonlab_mldsa_sk_t* sk = (moonlab_mldsa_sk_t*)calloc(1, sizeof(*sk));
    moonlab_mldsa_sig_t* sig = (moonlab_mldsa_sig_t*)calloc(1, sizeof(*sig));
    if (!pk || !sk || !sig) { free(pk); free(sk); free(sig); return -1; }
    int rc = moonlab_mldsa_keygen((moonlab_mldsa_level_t)level, seed, pk, sk);
    bool ok = false;
    if (rc == 0 && moonlab_mldsa_sign(sk, (const uint8_t*)msg, strlen(msg), sig) == 0) {
        ok = moonlab_mldsa_verify(pk, (const uint8_t*)msg, strlen(msg), sig);
    }
    free(pk); free(sk); free(sig);
    return (rc == 0) ? (ok ? 1 : 0) : rc;
}

int32_t ml_esk_slhdsa_roundtrip(int32_t level, const char* msg) {
    if (!msg) return -1;
    uint8_t seed[48];
    for (int i = 0; i < 48; ++i) seed[i] = (uint8_t)(0x3Cu + (uint8_t)i);
    moonlab_slhdsa_pk_t* pk = (moonlab_slhdsa_pk_t*)calloc(1, sizeof(*pk));
    moonlab_slhdsa_sk_t* sk = (moonlab_slhdsa_sk_t*)calloc(1, sizeof(*sk));
    moonlab_slhdsa_sig_t* sig = (moonlab_slhdsa_sig_t*)calloc(1, sizeof(*sig));
    if (!pk || !sk || !sig) { free(pk); free(sk); free(sig); return -1; }
    int rc = moonlab_slhdsa_keygen((moonlab_slhdsa_level_t)level, seed, pk, sk);
    bool ok = false;
    if (rc == 0 && moonlab_slhdsa_sign(sk, (const uint8_t*)msg, strlen(msg), sig) == 0) {
        ok = moonlab_slhdsa_verify(pk, (const uint8_t*)msg, strlen(msg), sig);
    }
    free(pk); free(sk); free(sig);
    return (rc == 0) ? (ok ? 1 : 0) : rc;
}

int32_t ml_esk_fndsa_roundtrip(int32_t level, const char* msg) {
    if (!msg) return -1;
    uint8_t seed[32];
    for (int i = 0; i < 32; ++i) seed[i] = (uint8_t)(0x5Au + (uint8_t)i);
    moonlab_fndsa_pk_t* pk = (moonlab_fndsa_pk_t*)calloc(1, sizeof(*pk));
    moonlab_fndsa_sk_t* sk = (moonlab_fndsa_sk_t*)calloc(1, sizeof(*sk));
    moonlab_fndsa_sig_t* sig = (moonlab_fndsa_sig_t*)calloc(1, sizeof(*sig));
    if (!pk || !sk || !sig) { free(pk); free(sk); free(sig); return -1; }
    int rc = moonlab_fndsa_keygen((moonlab_fndsa_level_t)level, seed, pk, sk);
    bool ok = false;
    if (rc == 0 && moonlab_fndsa_sign(sk, (const uint8_t*)msg, strlen(msg), sig) == 0) {
        ok = moonlab_fndsa_verify(pk, (const uint8_t*)msg, strlen(msg), sig);
    }
    free(pk); free(sk); free(sig);
    return (rc == 0) ? (ok ? 1 : 0) : rc;
}

int32_t ml_esk_hqc_roundtrip(int32_t level) {
    uint8_t seed[32], coins[32], ss1[32] = {0}, ss2[32] = {0};
    for (int i = 0; i < 32; ++i) { seed[i] = (uint8_t)(i + 1); coins[i] = (uint8_t)(255 - i); }
    moonlab_hqc_pk_t pk;
    moonlab_hqc_sk_t sk;
    moonlab_hqc_ct_t ct;
    memset(&pk, 0, sizeof(pk)); memset(&sk, 0, sizeof(sk)); memset(&ct, 0, sizeof(ct));
    int rc = moonlab_hqc_keygen((moonlab_hqc_level_t)level, seed, &pk, &sk);
    if (rc != 0) return rc;
    rc = moonlab_hqc_encaps(&pk, coins, &ct, ss1);
    if (rc != 0) return rc;
    rc = moonlab_hqc_decaps(&sk, &ct, ss2);
    if (rc != 0) return rc;
    return (memcmp(ss1, ss2, 32) == 0) ? 1 : 0;
}

/* =========================================================================
 * 11. D2–D11 Frontier Domains & Quantum Annealing
 * ========================================================================= */

int32_t ml_esk_tcad_transmon(double e_j_ghz, double e_c_ghz, double n_g, int32_t n_cut) {
    moonlab_transmon_spectrum_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_tcad_transmon_solve(e_j_ghz, e_c_ghz, n_g, (size_t)n_cut, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.freq_01_ghz;
    g_res_f64[1] = out.freq_12_ghz;
    g_res_f64[2] = out.anharmonicity_ghz;
    g_res_f64[3] = out.charge_dispersion_ghz;
    g_res_count = 4;
    return 0;
}

int32_t ml_esk_tcad_fluxonium(double e_j_ghz, double e_c_ghz, double e_l_ghz,
                              double phi_ext_rad, int32_t n_fock) {
    moonlab_fluxonium_spectrum_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_tcad_fluxonium_solve(e_j_ghz, e_c_ghz, e_l_ghz, phi_ext_rad, (size_t)n_fock, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.freq_01_ghz;
    g_res_f64[1] = out.freq_12_ghz;
    g_res_f64[2] = out.anharmonicity_ghz;
    g_res_count = 3;
    return 0;
}

int32_t ml_esk_tcad_pyepr(double e_j_ghz, double f_q_ghz, double f_r_ghz,
                          double p_q, double p_r, double g_mhz, double kappa_mhz) {
    moonlab_epr_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_tcad_pyepr_extract(e_j_ghz, f_q_ghz, f_r_ghz, p_q, p_r, g_mhz, kappa_mhz, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.self_kerr_q_mhz;
    g_res_f64[1] = out.self_kerr_r_mhz;
    g_res_f64[2] = out.cross_kerr_chi_mhz;
    g_res_f64[3] = out.purcell_t1_us;
    g_res_count = 4;
    return 0;
}

int32_t ml_esk_tcad_tls_t1(double f_01_ghz, double p_ms, double tan_ms,
                           double p_ma, double tan_ma, double p_sa, double tan_sa,
                           double p_bulk, double tan_bulk, double purcell_t1_us) {
    moonlab_tls_t1_budget_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_tcad_tls_t1_budget(f_01_ghz, p_ms, tan_ms, p_ma, tan_ma,
                                        p_sa, tan_sa, p_bulk, tan_bulk, purcell_t1_us, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.total_t1_us;
    g_res_f64[1] = out.q_total;
    g_res_f64[2] = out.loss_ms;
    g_res_f64[3] = out.loss_ma;
    g_res_f64[4] = out.loss_sa;
    g_res_count = 5;
    return 0;
}

int32_t ml_esk_tcad_fab_yield(int32_t num_qubits, double target_f_ghz, double anharm_ghz,
                              double jj_sigma_pct, double lasiq_residual_pct,
                              int32_t mc_chips, int64_t seed) {
    moonlab_fab_yield_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_tcad_fab_yield_mc((size_t)num_qubits, target_f_ghz, anharm_ghz,
                                       jj_sigma_pct, lasiq_residual_pct, (size_t)mc_chips,
                                       (uint64_t)seed, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.collision_free_yield_raw;
    g_res_f64[1] = out.collision_free_yield_lasiq;
    g_res_f64[2] = out.avg_collisions_raw;
    g_res_f64[3] = out.avg_collisions_lasiq;
    g_res_count = 4;
    return 0;
}

int32_t ml_esk_tcad_sige_valley(double well_width_nm, double e_field_mv_m,
                                double ge_interface_width_nm, int32_t mc_realizations, int64_t seed) {
    moonlab_sige_valley_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_tcad_sige_valley_splitting(well_width_nm, e_field_mv_m, ge_interface_width_nm,
                                                (size_t)mc_realizations, (uint64_t)seed, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.ground_energy_mev;
    g_res_f64[1] = out.mean_valley_splitting_uev;
    g_res_f64[2] = out.min_valley_splitting_uev;
    g_res_f64[3] = out.max_valley_splitting_uev;
    g_res_count = 4;
    return 0;
}

int32_t ml_esk_hw_rydberg(double c6_ghz_um6, double rabi_mhz, double atom_dist_um, double atom_loss_prob) {
    moonlab_rydberg_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_hw_rydberg_blockade(c6_ghz_um6, rabi_mhz, atom_dist_um, atom_loss_prob, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.blockade_radius_um;
    g_res_f64[1] = out.v_vdw_mhz;
    g_res_f64[2] = out.cz_fidelity_est;
    g_res_i64[0] = out.blockaded ? 1 : 0;
    g_res_count = 4;
    return 0;
}

int32_t ml_esk_hw_trapped_ion(double heating_rate, double gate_time_us,
                              double lamb_dicke_eta, double shuttling_time_us) {
    moonlab_trapped_ion_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_hw_trapped_ion_ms_gate(heating_rate, gate_time_us, lamb_dicke_eta,
                                            shuttling_time_us, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.motional_heating_quanta;
    g_res_f64[1] = out.ms_gate_fidelity;
    g_res_count = 2;
    return 0;
}

double ml_esk_photonic_gkp_error(double squeezing_db, double photon_loss_prob) {
    return moonlab_photonic_gkp_logical_error(squeezing_db, photon_loss_prob);
}

/* D3: Materials, Topology & LGT */
int32_t ml_esk_dmft_hubbard(double hubbard_u, double hopping_t, double beta,
                            int32_t n_matsubara, int32_t max_iters) {
    moonlab_dmft_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_dmft_hubbard_bethe(hubbard_u, hopping_t, beta,
                                        (size_t)n_matsubara, (size_t)max_iters, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.quasiparticle_weight_z;
    g_res_f64[1] = out.double_occupancy;
    g_res_f64[2] = out.spectral_dos_fermi;
    g_res_f64[3] = out.self_consistency_err;
    g_res_i64[0] = out.is_mott_insulator ? 1 : 0;
    g_res_i64[1] = (int64_t)out.iters_used;
    g_res_count = 6;
    return 0;
}

int32_t ml_esk_materials_flatband_superfluid(double mass_m, double pairing_delta, int32_t nk_grid) {
    moonlab_flatband_geom_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_materials_flatband_superfluid(mass_m, pairing_delta, (size_t)nk_grid, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.chern_number;
    g_res_f64[1] = out.integrated_metric;
    g_res_f64[2] = out.superfluid_weight_geom;
    g_res_f64[3] = out.topological_lower_bound;
    g_res_count = 4;
    return 0;
}

int32_t ml_esk_lgt_schwinger(int32_t num_sites, double mass, double coupling_g, double lattice_a) {
    moonlab_schwinger_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_lgt_schwinger_exact((size_t)num_sites, mass, coupling_g, lattice_a, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.ground_energy;
    g_res_f64[1] = out.first_excited_energy;
    g_res_f64[2] = out.mass_gap;
    g_res_f64[3] = out.chiral_condensate;
    g_res_count = 4;
    return 0;
}

int32_t ml_esk_lgt_sun_plaquette(int32_t gauge_n, double coupling_g) {
    double e_el = 0.0, plaq = 0.0;
    int rc = moonlab_lgt_sun_plaquette((size_t)gauge_n, coupling_g, &e_el, &plaq);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = e_el;
    g_res_f64[1] = plaq;
    g_res_count = 2;
    return 0;
}

int32_t ml_esk_qwz_chern(double m, int32_t grid_n) { return (int32_t)moonlab_qwz_chern(m, (size_t)grid_n, NULL); }
int32_t ml_esk_ssh_winding(double t1, double t2, int32_t grid_n) { return (int32_t)moonlab_ssh_winding(t1, t2, (size_t)grid_n); }
int32_t ml_esk_kitaev_z2(double t, double mu, double delta) { return (int32_t)moonlab_kitaev_chain_z2(t, mu, delta); }
int32_t ml_esk_kane_mele_z2(double t, double lso, double lr, double lv, int32_t n) { return (int32_t)moonlab_kane_mele_z2(t, lso, lr, lv, (size_t)n); }
int32_t ml_esk_bhz_z2(double A, double B, double M, int32_t n) { return (int32_t)moonlab_bhz_z2(A, B, M, (size_t)n); }
int32_t ml_esk_hofstadter_chern(double t, int32_t p, int32_t q, int32_t n_occ, int32_t n) {
    return (int32_t)moonlab_hofstadter_chern(t, (size_t)p, (size_t)q, (size_t)n_occ, (size_t)n);
}

int32_t ml_esk_qwz_curvature_at(double m, double kx, double ky) {
    double k[2] = { kx, ky }, g[4] = {0}, omega = 0.0;
    int rc = moonlab_qwz_curvature_at(m, k, g, &omega);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = g[0]; g_res_f64[1] = g[1]; g_res_f64[2] = g[2]; g_res_f64[3] = g[3];
    g_res_f64[4] = omega;
    g_res_count = 5;
    return 0;
}

int32_t ml_esk_haldane_curvature_at(double t1, double t2, double phi, double m_stagger,
                                    double kx, double ky) {
    double k[2] = { kx, ky }, g[4] = {0}, omega = 0.0;
    int rc = moonlab_haldane_curvature_at(t1, t2, phi, m_stagger, k, g, &omega);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = g[0]; g_res_f64[1] = g[1]; g_res_f64[2] = g[2]; g_res_f64[3] = g[3];
    g_res_f64[4] = omega;
    g_res_count = 5;
    return 0;
}

/* D4: Quantum Chemistry & VQE */
static int64_t store_ham(pauli_hamiltonian_t* ham) {
    if (!ham) return -1;
    int64_t h = alloc_hamiltonian(ham);
    if (h < 0) { pauli_hamiltonian_free(ham); return -1; }
    if (g_scope_depth > 0) (void)ml_esk_arena_register_hamiltonian(h);
    return h;
}

int64_t ml_esk_vqe_h2_create(double bond_distance)  { return store_ham(vqe_create_h2_hamiltonian(bond_distance)); }
int64_t ml_esk_vqe_lih_create(double bond_distance) { return store_ham(vqe_create_lih_hamiltonian(bond_distance)); }
int64_t ml_esk_vqe_h2o_create(void)                 { return store_ham(vqe_create_h2o_hamiltonian()); }

int64_t ml_esk_vqe_pauli_create(int32_t num_qubits, int32_t num_terms,
                                double nuclear_repulsion, int64_t hf_reference) {
    if (num_qubits <= 0 || num_terms <= 0) return -1;
    pauli_hamiltonian_t* ham = pauli_hamiltonian_create((size_t)num_qubits, (size_t)num_terms);
    if (!ham) return -1;
    ham->nuclear_repulsion = nuclear_repulsion;
    ham->hf_reference = (uint64_t)hf_reference;
    return store_ham(ham);
}

int32_t ml_esk_vqe_pauli_add_term(int64_t ham_handle, double coeff,
                                  const char* pauli_str, int32_t term_idx) {
    pauli_hamiltonian_t* ham = get_hamiltonian(ham_handle);
    if (!ham || !pauli_str || term_idx < 0) return -1;
    return (int32_t)pauli_hamiltonian_add_term(ham, coeff, pauli_str, (size_t)term_idx);
}

void ml_esk_vqe_hamiltonian_destroy(int64_t h) {
    if (h < 1 || h >= ML_ESK_TABLE_CAP) return;
    if (g_hamiltonians[h]) { pauli_hamiltonian_free(g_hamiltonians[h]); g_hamiltonians[h] = NULL; }
}

int32_t ml_esk_vqe_hamiltonian_num_qubits(int64_t h) {
    pauli_hamiltonian_t* ham = get_hamiltonian(h);
    return ham ? (int32_t)ham->num_qubits : -1;
}

double ml_esk_vqe_exact_energy(int64_t h) {
    pauli_hamiltonian_t* ham = get_hamiltonian(h);
    if (!ham) return ml_nan();
    return vqe_exact_ground_state_energy(ham);
}

static vqe_solver_t* make_hea_solver(pauli_hamiltonian_t* ham, int32_t iters,
                                     vqe_ansatz_t** ansatz_out, vqe_optimizer_t** opt_out) {
    quantum_entropy_ctx_t* ent = ensure_entropy();
    if (!ham || !ent) return NULL;
    vqe_ansatz_t* a = vqe_create_hardware_efficient_ansatz(ham->num_qubits, 1);
    if (!a) return NULL;
    vqe_optimizer_t* o = vqe_optimizer_create(VQE_OPTIMIZER_ADAM);
    if (!o) { vqe_ansatz_free(a); return NULL; }
    o->max_iterations = (size_t)(iters > 0 ? iters : 1);
    o->tolerance = 1e-9;
    o->learning_rate = 0.03;
    o->verbose = 0;
    vqe_solver_t* s = vqe_solver_create(ham, a, o, ent);
    if (!s) { vqe_optimizer_free(o); vqe_ansatz_free(a); return NULL; }
    *ansatz_out = a;
    *opt_out = o;
    return s;
}

double ml_esk_vqe_optimize(int64_t h, int32_t iterations) {
    pauli_hamiltonian_t* ham = get_hamiltonian(h);
    vqe_ansatz_t* a = NULL; vqe_optimizer_t* o = NULL;
    vqe_solver_t* s = make_hea_solver(ham, iterations, &a, &o);
    if (!s) return ml_nan();
    vqe_result_t r = vqe_solve(s);
    double e = r.ground_state_energy;
    vqe_result_free(&r);
    vqe_solver_free(s); vqe_optimizer_free(o); vqe_ansatz_free(a);
    return e;
}

double ml_esk_vqe_energy(int64_t h, const double* params, int32_t n_params) {
    pauli_hamiltonian_t* ham = get_hamiltonian(h);
    if (!ham || !params || n_params <= 0) return ml_nan();
    vqe_ansatz_t* a = NULL; vqe_optimizer_t* o = NULL;
    vqe_solver_t* s = make_hea_solver(ham, 1, &a, &o);
    if (!s) return ml_nan();
    double e = ((size_t)n_params == a->num_parameters) ? vqe_compute_energy(s, params) : ml_nan();
    vqe_solver_free(s); vqe_optimizer_free(o); vqe_ansatz_free(a);
    return e;
}

static moonlab_pauli_sum_t* build_h2_pauli_sum_from_vqe(double bond_distance) {
    pauli_hamiltonian_t* ham = vqe_create_h2_hamiltonian(bond_distance);
    if (!ham) return NULL;
    moonlab_pauli_sum_t* ps = moonlab_pauli_sum_create(ham->num_qubits, ham->num_terms + 4);
    if (!ps) { pauli_hamiltonian_free(ham); return NULL; }
    moonlab_pauli_str_t id;
    moonlab_pauli_identity(&id);
    if (ham->nuclear_repulsion != 0.0) {
        moonlab_pauli_sum_add(ps, &id, ml_cmplx(ham->nuclear_repulsion, 0.0));
    }
    for (size_t i = 0; i < ham->num_terms; ++i) {
        moonlab_pauli_str_t p;
        if (parse_pauli_str_k1(ham->terms[i].pauli_string, &p) == 0) {
            moonlab_pauli_sum_add(ps, &p, ml_cmplx(ham->terms[i].coefficient, 0.0));
        }
    }
    pauli_hamiltonian_free(ham);
    return ps;
}

int32_t ml_esk_fermion_taper_z2_h2(double bond_distance, int32_t map_kind) {
    /* 4-spin-orbital minimal H2 toy model with diagonal Z symmetries under Parity/BK/JW. */
    (void)bond_distance;
    const size_t n = 4;
    double h1[16] = {0};
    double h2[256] = {0};
    h1[0 * n + 0] = -1.2525;
    h1[1 * n + 1] = -1.2525;
    h1[2 * n + 2] = -0.4759;
    h1[3 * n + 3] = -0.4759;
    h2[((0 * n + 1) * n + 1) * n + 0] = 0.6745;
    h2[((2 * n + 3) * n + 3) * n + 2] = 0.6974;
    h2[((0 * n + 2) * n + 2) * n + 0] = 0.4822;
    h2[((1 * n + 3) * n + 3) * n + 1] = 0.4822;
    h2[((0 * n + 1) * n + 3) * n + 2] = 0.1813;
    h2[((2 * n + 3) * n + 1) * n + 0] = 0.1813;

    moonlab_pauli_sum_t* full = moonlab_fermion_build_hamiltonian(
        n, 0.7137, h1, h2, (moonlab_fermion_map_t)map_kind, 1e-12);
    if (!full) return -1;
    uint64_t mask = 0;
    size_t removed = 0;
    moonlab_pauli_sum_t* tapered = moonlab_fermion_taper_z2(full, NULL, &mask, &removed);
    size_t orig_q = full->num_qubits;
    size_t new_q = tapered ? tapered->num_qubits : orig_q;
    moonlab_pauli_sum_free(full);
    if (!tapered) return -1;
    moonlab_pauli_sum_free(tapered);
    clear_results();
    g_res_i64[0] = (int64_t)orig_q;
    g_res_i64[1] = (int64_t)new_q;
    g_res_i64[2] = (int64_t)removed;
    g_res_i64[3] = (int64_t)mask;
    g_res_count = 4;
    return 0;
}

int32_t ml_esk_chem_sqd_h2(double bond_distance) {
    moonlab_pauli_sum_t* H = build_h2_pauli_sum_from_vqe(bond_distance);
    if (!H) return -1;
    const uint64_t samples[4] = { 0ULL, 1ULL, 2ULL, 3ULL };
    moonlab_sqd_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_chem_sqd_solve(H, 1, samples, 4, &out);
    moonlab_pauli_sum_free(H);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.ground_energy;
    g_res_f64[1] = out.first_excited_energy;
    g_res_i64[0] = (int64_t)out.subspace_dim;
    g_res_i64[1] = (int64_t)out.recovered_configs;
    g_res_count = 4;
    return 0;
}

double ml_esk_chem_skqd_h2(double bond_distance, int32_t krylov_dim) {
    moonlab_pauli_sum_t* H = build_h2_pauli_sum_from_vqe(bond_distance);
    if (!H) return ml_nan();
    double e0 = 0.0;
    int rc = moonlab_chem_skqd_solve(H, 2ULL, (size_t)(krylov_dim > 0 ? krylov_dim : 3), &e0);
    moonlab_pauli_sum_free(H);
    return (rc == 0) ? e0 : ml_nan();
}

int32_t ml_esk_chem_adapt_select_h2(double bond_distance, double grad_tol) {
    moonlab_pauli_sum_t* H = build_h2_pauli_sum_from_vqe(bond_distance);
    if (!H) return -1;
    moonlab_pauli_str_t pool[3];
    parse_pauli_str_k1("XY", &pool[0]);
    parse_pauli_str_k1("YX", &pool[1]);
    parse_pauli_str_k1("ZI", &pool[2]);
    double _Complex psi[4] = { ml_cmplx(0.0, 0.0), ml_cmplx(0.0, 0.0), ml_cmplx(1.0, 0.0), ml_cmplx(0.0, 0.0) };
    moonlab_adapt_select_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_chem_adapt_select_operator(H, pool, 3, psi, grad_tol, &out);
    moonlab_pauli_sum_free(H);
    if (rc != 0) return rc;
    clear_results();
    g_res_i64[0] = (int64_t)out.best_pool_idx;
    g_res_i64[1] = (int64_t)out.pruned_operators;
    g_res_i64[2] = out.converged ? 1 : 0;
    g_res_f64[0] = out.max_abs_gradient;
    g_res_count = 4;
    return 0;
}

int32_t ml_esk_chem_vibronic_holstein(double delta_e, double v_couple, double omega_vib,
                                      double huang_rhys_g, int32_t n_vib_levels,
                                      double t_end, int32_t steps) {
    moonlab_vibronic_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_chem_vibronic_holstein(delta_e, v_couple, omega_vib, huang_rhys_g,
                                            (size_t)n_vib_levels, t_end, (size_t)steps, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.final_donor_pop;
    g_res_f64[1] = out.final_acceptor_pop;
    g_res_f64[2] = out.mean_phonon_number;
    g_res_count = 3;
    return 0;
}

/* D8: QSP, Quantum PDE, IQAE, Shadows & GST */
int32_t ml_esk_qsp_eval_wx(double x, const double* phases, int32_t degree) {
    if (degree < 0 || (!phases && degree >= 0)) return -1;
    double _Complex p = moonlab_qsp_eval_wx(x, phases, (size_t)degree);
    clear_results();
    g_res_f64[0] = creal(p);
    g_res_f64[1] = cimag(p);
    g_res_count = 2;
    return 0;
}

int32_t ml_esk_pde_carleman_burgers(double u0, double nu, double alpha,
                                    double t_end, int32_t carleman_order) {
    moonlab_carleman_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_pde_carleman_burgers_ode(u0, nu, alpha, t_end, (size_t)carleman_order, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.final_u;
    g_res_f64[1] = out.analytic_u;
    g_res_f64[2] = out.abs_error;
    g_res_i64[0] = (int64_t)out.carleman_dim;
    g_res_count = 4;
    return 0;
}

int32_t ml_esk_pde_schrodingerisation_heat(int32_t nx, double diff_D, double t_end) {
    if (nx < 4 || nx > 128) return -1;
    double u_in[128], u_out[128];
    for (int i = 0; i < nx; ++i) {
        double x = (double)i / (double)nx;
        u_in[i] = sin(2.0 * M_PI * x);
    }
    int rc = moonlab_pde_schrodingerisation_heat_1d((size_t)nx, diff_D, t_end, u_in, u_out);
    if (rc != 0) return rc;
    double max_abs = 0.0;
    for (int i = 0; i < nx; ++i) {
        double a = fabs(u_out[i]);
        if (a > max_abs) max_abs = a;
    }
    clear_results();
    g_res_f64[0] = u_out[nx / 4];
    g_res_f64[1] = max_abs;
    g_res_count = 2;
    return 0;
}

int32_t ml_esk_iqae_estimate(double true_prob_a, double eps_target, double alpha_conf, int64_t seed) {
    moonlab_iqae_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_iqae_estimate(true_prob_a, eps_target, alpha_conf, (uint64_t)seed, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.estimated_amp_sq;
    g_res_f64[1] = out.ci_low;
    g_res_f64[2] = out.ci_high;
    g_res_i64[0] = (int64_t)out.total_oracle_calls;
    g_res_i64[1] = (int64_t)out.max_grover_power_k;
    g_res_count = 5;
    return 0;
}

double ml_esk_shadows_predict_z0(int64_t state_handle, int32_t num_snapshots,
                                 int32_t num_groups, int64_t seed) {
    quantum_state_t* s = get_state(state_handle);
    if (!s || s->num_qubits > 16 || num_snapshots <= 0 || num_groups <= 0) return ml_nan();
    moonlab_pauli_shadow_sample_t* samples =
        (moonlab_pauli_shadow_sample_t*)calloc((size_t)num_snapshots, sizeof(*samples));
    if (!samples) return ml_nan();
    int rc = moonlab_shadows_collect_pauli(s->num_qubits, s->amplitudes,
                                           (size_t)num_snapshots, (uint64_t)seed, samples);
    double est = ml_nan();
    if (rc == 0) {
        uint8_t ops[16] = {0};
        ops[0] = 2u; /* Z on qubit 0 */
        est = moonlab_shadows_predict_pauli(s->num_qubits, samples, (size_t)num_snapshots,
                                            (size_t)num_groups, ops);
    }
    free(samples);
    return est;
}

int32_t ml_esk_gst_reconstruct_1q_x(double depol_noise) {
    double _Complex U_x[4] = {
        ml_cmplx(0.0, 0.0), ml_cmplx(1.0, 0.0),
        ml_cmplx(1.0, 0.0), ml_cmplx(0.0, 0.0)
    };
    moonlab_gst_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_gst_reconstruct_1q(U_x, U_x, depol_noise, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.process_fidelity;
    g_res_f64[1] = out.diamond_est;
    g_res_count = 2;
    return 0;
}

/* D10: Networking / QKD, HEP & Quantum Biology */
int32_t ml_esk_net_repeater(double total_distance_km, int32_t num_segments,
                            double fiber_att_db_per_km, double init_bell_fidelity,
                            int32_t use_bbpssw, double source_rate_hz) {
    moonlab_repeater_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_net_repeater_chain(total_distance_km, (size_t)num_segments,
                                        fiber_att_db_per_km, init_bell_fidelity,
                                        use_bbpssw != 0, source_rate_hz, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.end_to_end_fidelity;
    g_res_f64[1] = out.entanglement_rate_hz;
    g_res_f64[2] = out.bbpssw_purified_fidelity;
    g_res_f64[3] = out.raw_link_transmittance;
    g_res_count = 4;
    return 0;
}

int32_t ml_esk_net_qkd_rates(double distance_km, double fiber_att_db_per_km,
                             double qber, double dark_count_prob) {
    moonlab_qkd_rates_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_net_qkd_rates(distance_km, fiber_att_db_per_km, qber, dark_count_prob, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.transmittance_eta;
    g_res_f64[1] = out.plob_repeaterless_bound;
    g_res_f64[2] = out.bb84_rate_bits_per_pulse;
    g_res_f64[3] = out.tf_qkd_rate_bits_per_pulse;
    g_res_count = 4;
    return 0;
}

int32_t ml_esk_hep_neutrino(int32_t num_neutrinos, double omega_vac,
                            double mu_coupling, double t_end, int32_t steps) {
    moonlab_neutrino_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_hep_neutrino_oscillations((size_t)num_neutrinos, omega_vac, mu_coupling,
                                               t_end, (size_t)steps, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.electron_survival_prob;
    g_res_f64[1] = out.flavor_entanglement_s;
    g_res_count = 2;
    return 0;
}

int32_t ml_esk_hep_syk_otoc(int32_t num_qubits, double coupling_j,
                            double t_end, int32_t steps, int64_t seed) {
    moonlab_otoc_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_hep_syk_otoc((size_t)num_qubits, coupling_j, t_end,
                                  (size_t)steps, (uint64_t)seed, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.otoc_t0;
    g_res_f64[1] = out.otoc_final;
    g_res_f64[2] = out.scrambling_drop;
    g_res_count = 3;
    return 0;
}

int32_t ml_esk_bio_fmo_7site(double dephasing_rate, double sink_rate, double t_end_ps, int32_t steps) {
    moonlab_fmo_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_bio_fmo_7site_transfer(dephasing_rate, sink_rate, t_end_ps, (size_t)steps, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.site1_final_pop;
    g_res_f64[1] = out.site3_target_pop;
    g_res_f64[2] = out.trapped_sink_efficiency;
    g_res_count = 3;
    return 0;
}

int32_t ml_esk_bio_quantum_battery(int32_t num_cells, double omega_0, double drive_g) {
    moonlab_battery_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_bio_quantum_battery((size_t)num_cells, omega_0, drive_g, &out);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = out.max_stored_energy;
    g_res_f64[1] = out.peak_charging_power_collective;
    g_res_f64[2] = out.peak_charging_power_parallel;
    g_res_f64[3] = out.quantum_power_advantage;
    g_res_count = 4;
    return 0;
}

int32_t ml_esk_anneal_ising_chain(int32_t num_qubits, double h_field, double J_coupling,
                                  double total_time, int32_t num_steps,
                                  int32_t num_samples, int64_t seed) {
    if (num_qubits < 2 || num_qubits > 14) return -1;
    double h[14];
    double J[14 * 14];
    memset(J, 0, sizeof(J));
    for (int i = 0; i < num_qubits; ++i) {
        h[i] = h_field;
        if (i + 1 < num_qubits) {
            J[i * num_qubits + (i + 1)] = J_coupling;
            J[(i + 1) * num_qubits + i] = J_coupling;
        }
    }
    moonlab_anneal_options_v2 opts;
    moonlab_anneal_options_v2_default(&opts);
    opts.total_time = total_time;
    opts.num_steps = (size_t)num_steps;
    opts.num_samples = (size_t)num_samples;
    opts.seed = (uint64_t)seed;

    moonlab_anneal_summary_v1 sum;
    memset(&sum, 0, sizeof(sum));
    int rc = moonlab_anneal_ising_v2((size_t)num_qubits, h, J, 0.0, &opts, &sum, NULL, NULL);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = sum.best_energy;
    g_res_f64[1] = sum.ground_energy;
    g_res_f64[2] = sum.expected_energy;
    g_res_f64[3] = sum.success_probability;
    g_res_i64[0] = (int64_t)sum.best_bitstring;
    g_res_i64[1] = (int64_t)sum.ground_bitstring;
    g_res_count = 6;
    return 0;
}

/* D11: Quantum ML Substrate & TT-LoRA */
int32_t ml_esk_ml_diagnose_trainability(int32_t num_qubits, int32_t depth,
                                        int32_t num_samples, int64_t seed) {
    moonlab_trainability_report_t rep;
    memset(&rep, 0, sizeof(rep));
    int rc = moonlab_ml_diagnose_trainability((size_t)num_qubits, (size_t)depth,
                                              (size_t)num_samples, (uint64_t)seed, &rep);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = rep.grad_variance_theta0;
    g_res_f64[1] = rep.grad_norm_mean;
    g_res_f64[2] = rep.pqk_feature_variance;
    g_res_f64[3] = rep.estimated_qfi_trace;
    g_res_i64[0] = (int64_t)rep.status;
    g_res_count = 5;
    return 0;
}

int32_t ml_esk_ml_tt_lora_compress_demo(int32_t d_out, int32_t d_in, int32_t rank) {
    if (d_out <= 0 || d_in <= 0 || rank <= 0 || rank > d_out || rank > d_in ||
        d_out > 64 || d_in > 64) return -1;
    double W[64 * 64], A[64 * 64], B[64 * 64];
    for (int i = 0; i < d_out; ++i) {
        for (int j = 0; j < d_in; ++j) {
            double v = 0.0;
            for (int r = 0; r < rank; ++r) {
                v += cos(0.3 * (i + 1) * (r + 1)) * sin(0.2 * (j + 1) * (r + 1));
            }
            W[i * d_in + j] = v;
        }
    }
    double err = 0.0;
    int rc = moonlab_ml_tt_lora_compress((size_t)d_out, (size_t)d_in, (size_t)rank, W, A, B, &err);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = err;
    g_res_i64[0] = (int64_t)(d_out * d_in);
    g_res_i64[1] = (int64_t)(d_out * rank + rank * d_in);
    g_res_count = 3;
    return 0;
}

int32_t ml_esk_ml_born_sample_stats(int32_t num_bits, int32_t bond_dim,
                                    int32_t num_shots, int64_t seed) {
    if (num_bits <= 0 || num_bits > 20 || bond_dim <= 0 || num_shots <= 0) return -1;
    moonlab_born_machine_t* bm = moonlab_ml_born_create((size_t)num_bits, (size_t)bond_dim, (uint64_t)seed);
    if (!bm) return -1;
    uint64_t* shots = (uint64_t*)calloc((size_t)num_shots, sizeof(uint64_t));
    if (!shots) { moonlab_ml_born_free(bm); return -1; }
    int rc = moonlab_ml_born_sample(bm, (size_t)num_shots, (uint64_t)seed + 1u, shots);
    double p0 = moonlab_ml_born_prob(bm, 0ULL);
    double mean_hamming = 0.0;
    if (rc == 0) {
        for (int i = 0; i < num_shots; ++i) mean_hamming += (double)__builtin_popcountll(shots[i]);
        mean_hamming /= (double)num_shots;
    }
    free(shots);
    moonlab_ml_born_free(bm);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = p0;
    g_res_f64[1] = mean_hamming;
    g_res_count = 2;
    return 0;
}

int32_t ml_esk_ml_qbm_free_energy_chain(int32_t num_qubits, double beta,
                                        double h_z, double h_x, double j_zz) {
    if (num_qubits <= 0 || num_qubits > 10) return -1;
    double fz[10], fx[10], zz[100], z_exp[10];
    memset(zz, 0, sizeof(zz));
    for (int i = 0; i < num_qubits; ++i) {
        fz[i] = h_z; fx[i] = h_x;
        if (i + 1 < num_qubits) {
            zz[i * num_qubits + (i + 1)] = j_zz;
            zz[(i + 1) * num_qubits + i] = j_zz;
        }
    }
    double fe = 0.0;
    int rc = moonlab_ml_qbm_free_energy((size_t)num_qubits, beta, fz, fx, zz, &fe, z_exp);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = fe;
    g_res_f64[1] = z_exp[0];
    g_res_count = 2;
    return 0;
}

/* =========================================================================
 * 12. Forward + Reverse-Mode VJP & Eshkol AD_NODE_CUSTOM Bridge
 * ========================================================================= */

int64_t ml_esk_diff_circuit_create(int32_t num_qubits) {
    if (num_qubits <= 0 || num_qubits > 32) return -1;
    moonlab_diff_circuit_t* c = moonlab_diff_circuit_create((uint32_t)num_qubits);
    if (!c) return -1;
    int64_t h = alloc_diff_circuit(c);
    if (h < 0) { moonlab_diff_circuit_free(c); return -1; }
    if (g_scope_depth > 0) (void)ml_esk_arena_register_diff_circuit(h);
    return h;
}

void ml_esk_diff_circuit_destroy(int64_t h) {
    if (h < 1 || h >= ML_ESK_TABLE_CAP) return;
    if (g_diff_circuits[h]) { moonlab_diff_circuit_free(g_diff_circuits[h]); g_diff_circuits[h] = NULL; }
}

int32_t ml_esk_diff_circuit_num_params(int64_t h) {
    moonlab_diff_circuit_t* c = get_diff_circuit(h);
    return c ? (int32_t)moonlab_diff_num_parameters(c) : -1;
}

int32_t ml_esk_diff_circuit_h(int64_t h, int32_t q) {
    moonlab_diff_circuit_t* c = get_diff_circuit(h); return c ? (int32_t)moonlab_diff_h(c, (int)q) : -1;
}
int32_t ml_esk_diff_circuit_cnot(int64_t h, int32_t ctrl, int32_t targ) {
    moonlab_diff_circuit_t* c = get_diff_circuit(h); return c ? (int32_t)moonlab_diff_cnot(c, (int)ctrl, (int)targ) : -1;
}
int32_t ml_esk_diff_circuit_rx(int64_t h, int32_t q, double th) {
    moonlab_diff_circuit_t* c = get_diff_circuit(h); return c ? (int32_t)moonlab_diff_rx(c, (int)q, th) : -1;
}
int32_t ml_esk_diff_circuit_ry(int64_t h, int32_t q, double th) {
    moonlab_diff_circuit_t* c = get_diff_circuit(h); return c ? (int32_t)moonlab_diff_ry(c, (int)q, th) : -1;
}
int32_t ml_esk_diff_circuit_rz(int64_t h, int32_t q, double th) {
    moonlab_diff_circuit_t* c = get_diff_circuit(h); return c ? (int32_t)moonlab_diff_rz(c, (int)q, th) : -1;
}

int32_t ml_esk_vjp_circuit(int64_t diff_circuit_handle,
                           const double* params, int32_t n_params,
                           int32_t obs_pauli, int32_t obs_qubit,
                           double upstream_cotangent,
                           double* out_value, double* out_grad) {
    moonlab_diff_circuit_t* c = get_diff_circuit(diff_circuit_handle);
    if (!c || !params || !out_value || !out_grad) {
        set_error("ml_esk_vjp_circuit: invalid arguments");
        return -1;
    }
    size_t expected = moonlab_diff_num_parameters(c);
    if ((size_t)n_params != expected) {
        set_error("ml_esk_vjp_circuit: parameter count mismatch");
        return -2;
    }
    for (size_t k = 0; k < expected; ++k) {
        if (moonlab_diff_set_theta(c, k, params[k]) != 0) return -3;
    }
    quantum_state_t* st = quantum_state_create((int)moonlab_diff_num_qubits(c));
    if (!st) return -4;
    int rc = moonlab_diff_forward(c, st);
    if (rc == 0) {
        if (obs_pauli == MOONLAB_DIFF_OBS_Z)      *out_value = measurement_expectation_z(st, (int)obs_qubit);
        else if (obs_pauli == MOONLAB_DIFF_OBS_X) *out_value = measurement_expectation_x(st, (int)obs_qubit);
        else if (obs_pauli == MOONLAB_DIFF_OBS_Y) *out_value = measurement_expectation_y(st, (int)obs_qubit);
        else rc = -5;
    }
    if (rc == 0) {
        rc = moonlab_diff_backward(c, st, (moonlab_diff_observable_t)obs_pauli, (int)obs_qubit, out_grad);
        if (rc == 0) {
            for (size_t k = 0; k < expected; ++k) out_grad[k] *= upstream_cotangent;
        }
    }
    quantum_state_destroy(st);
    return (int32_t)rc;
}

int32_t ml_esk_vjp_vqe(int64_t ham_handle, const double* params, int32_t n_params,
                       double upstream_cotangent, double* out_energy, double* out_grad) {
    pauli_hamiltonian_t* ham = get_hamiltonian(ham_handle);
    if (!ham || !params || !out_energy || !out_grad || n_params <= 0) {
        set_error("ml_esk_vjp_vqe: invalid arguments");
        return -1;
    }
    vqe_ansatz_t* a = NULL; vqe_optimizer_t* o = NULL;
    vqe_solver_t* s = make_hea_solver(ham, 1, &a, &o);
    if (!s) return -2;
    int rc = 0;
    if ((size_t)n_params != a->num_parameters) {
        set_error("ml_esk_vjp_vqe: parameter count mismatch");
        rc = -3;
    } else {
        *out_energy = vqe_compute_energy(s, params);
        rc = moonlab_vqe_gradient(s, params, out_grad, (size_t)n_params);
        if (rc == 0) {
            for (int i = 0; i < n_params; ++i) out_grad[i] *= upstream_cotangent;
        }
    }
    vqe_solver_free(s); vqe_optimizer_free(o); vqe_ansatz_free(a);
    return (int32_t)rc;
}

int32_t ml_esk_vjp_qnn(int32_t batch_size, int32_t num_qubits, int32_t depth,
                       const double* inputs, const double* params,
                       const double* upstream_grad_out,
                       double* out_expectations,
                       double* out_grad_inputs,
                       double* out_grad_params) {
    if (batch_size <= 0 || num_qubits <= 0 || depth <= 0 || !inputs || !params || !out_expectations) {
        set_error("ml_esk_vjp_qnn: invalid arguments");
        return -1;
    }
    return (int32_t)moonlab_ml_qnn_forward_backward_batch(
        (size_t)batch_size, (size_t)num_qubits, (size_t)depth,
        inputs, params, upstream_grad_out,
        out_expectations, out_grad_inputs, out_grad_params);
}

int32_t ml_esk_vjp_param_reset(int32_t n_params) {
    if (n_params < 0 || n_params > ML_ESK_VJP_MAX_PARAMS) return -1;
    g_vjp_n_params = n_params;
    memset(g_vjp_params, 0, sizeof(g_vjp_params));
    memset(g_vjp_grads, 0, sizeof(g_vjp_grads));
    return 0;
}

int32_t ml_esk_vjp_param_set(int32_t idx, double val) {
    if (idx < 0 || idx >= g_vjp_n_params) return -1;
    g_vjp_params[idx] = val;
    return 0;
}

double ml_esk_vjp_grad_get(int32_t idx) {
    if (idx < 0 || idx >= g_vjp_n_params) return ml_nan();
    return g_vjp_grads[idx];
}

int32_t ml_esk_vjp_circuit_staged(int64_t diff_circuit_handle, int32_t obs_pauli,
                                  int32_t obs_qubit, double upstream_cotangent) {
    double val = 0.0;
    int32_t rc = ml_esk_vjp_circuit(diff_circuit_handle, g_vjp_params, g_vjp_n_params,
                                    obs_pauli, obs_qubit, upstream_cotangent, &val, g_vjp_grads);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = val;
    g_res_count = 1;
    return 0;
}

int32_t ml_esk_vjp_vqe_staged(int64_t ham_handle, double upstream_cotangent) {
    double e = 0.0;
    int32_t rc = ml_esk_vjp_vqe(ham_handle, g_vjp_params, g_vjp_n_params,
                                upstream_cotangent, &e, g_vjp_grads);
    if (rc != 0) return rc;
    clear_results();
    g_res_f64[0] = e;
    g_res_count = 1;
    return 0;
}

int32_t ml_esk_vjp_qnn_staged(int32_t num_qubits, int32_t depth,
                              double x0, double upstream_cotangent) {
    if (num_qubits <= 0 || num_qubits > 16 || depth <= 0 ||
        g_vjp_n_params != depth * num_qubits * 2) return -1;
    double x[16], grad_out[16], out_exp[16], grad_in[16];
    for (int i = 0; i < num_qubits; ++i) {
        x[i] = x0 + 0.1 * (double)i;
        grad_out[i] = upstream_cotangent;
    }
    int32_t rc = ml_esk_vjp_qnn(1, num_qubits, depth, x, g_vjp_params, grad_out,
                                out_exp, grad_in, g_vjp_grads);
    if (rc != 0) return rc;
    double sum_exp = 0.0;
    for (int i = 0; i < num_qubits; ++i) sum_exp += out_exp[i];
    clear_results();
    g_res_f64[0] = sum_exp;
    g_res_f64[1] = grad_in[0];
    g_res_count = 2;
    return 0;
}

double ml_esk_vqe_energy_staged(int64_t ham_handle) {
    if (g_vjp_n_params <= 0) return ml_nan();
    return ml_esk_vqe_energy(ham_handle, g_vjp_params, g_vjp_n_params);
}

int32_t ml_esk_qsp_eval_wx_staged(double x, int32_t degree) {
    if (degree < 0 || degree + 1 > g_vjp_n_params) return -1;
    return ml_esk_qsp_eval_wx(x, g_vjp_params, degree);
}

void ml_esk_vjp_vqe_ad_callback(void* raw_ctx, double upstream, double* out_grads, int n) {
    /* Per Eshkol eshkol_custom_vjp_t contract: write unscaled local partials dE/dtheta_i;
     * Eshkol's runtime multiplies by `upstream` exactly once during tape backpropagation. */
    (void)upstream;
    if (!out_grads || n <= 0) return;
    for (int i = 0; i < n; ++i) out_grads[i] = 0.0;
    const ml_esk_vqe_ad_ctx_t* ctx = (const ml_esk_vqe_ad_ctx_t*)raw_ctx;
    if (!ctx || !ctx->params || ctx->num_params != n) return;
    double e_unused = 0.0;
    (void)ml_esk_vjp_vqe(ctx->ham_handle, ctx->params, n, 1.0, &e_unused, out_grads);
}

int32_t ml_esk_vqe_natural_grad_staged(int64_t ham_handle, double regularization) {
    pauli_hamiltonian_t* ham = get_hamiltonian(ham_handle);
    if (!ham || g_vjp_n_params <= 0) return -1;
    vqe_ansatz_t* a = NULL; vqe_optimizer_t* o = NULL;
    vqe_solver_t* s = make_hea_solver(ham, 1, &a, &o);
    if (!s) return -1;
    int rc = 0;
    if ((size_t)g_vjp_n_params != a->num_parameters) {
        rc = -2;
    } else {
        double grad[ML_ESK_VJP_MAX_PARAMS];
        double energy = vqe_compute_energy(s, g_vjp_params);
        rc = moonlab_vqe_gradient(s, g_vjp_params, grad, (size_t)g_vjp_n_params);
        if (rc == 0) {
            rc = moonlab_vqe_natural_gradient(s, g_vjp_params, grad, regularization,
                                              g_vjp_grads, (size_t)g_vjp_n_params);
        }
        clear_results();
        g_res_f64[0] = energy;
        g_res_count = 1;
    }
    vqe_solver_free(s); vqe_optimizer_free(o); vqe_ansatz_free(a);
    return (int32_t)rc;
}
