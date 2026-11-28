#include "moonlab_eshkol_internal.h"

#if defined(_WIN32)
#include <windows.h>
static SRWLOCK g_table_lock = SRWLOCK_INIT;
static void table_lock(void) { AcquireSRWLockExclusive(&g_table_lock); }
static void table_unlock(void) { ReleaseSRWLockExclusive(&g_table_lock); }
#else
#include <pthread.h>
static pthread_mutex_t g_table_lock = PTHREAD_MUTEX_INITIALIZER;
static void table_lock(void) { pthread_mutex_lock(&g_table_lock); }
static void table_unlock(void) { pthread_mutex_unlock(&g_table_lock); }
#endif

/* =========================================================================
 * Thread-Local Diagnostics & Result Scratchpad
 * ========================================================================= */


ML_ESK_TLS char    ml_esk_internal_last_error[ML_ESK_ERR_BUF_SIZE] = {0};
ML_ESK_TLS double  ml_esk_internal_res_f64[ML_ESK_RESULT_SLOTS] = {0};
ML_ESK_TLS int64_t ml_esk_internal_res_i64[ML_ESK_RESULT_SLOTS] = {0};
ML_ESK_TLS int32_t ml_esk_internal_res_count = 0;

ML_ESK_TLS double  ml_esk_internal_vjp_params[ML_ESK_VJP_MAX_PARAMS] = {0};
ML_ESK_TLS double  ml_esk_internal_vjp_grads[ML_ESK_VJP_MAX_PARAMS] = {0};
ML_ESK_TLS int32_t ml_esk_internal_vjp_n_params = 0;

void ml_esk_internal_set_error(const char* msg) {
    if (!msg) {
        ml_esk_internal_last_error[0] = '\0';
        return;
    }
    size_t len = strlen(msg);
    if (len >= ML_ESK_ERR_BUF_SIZE) len = ML_ESK_ERR_BUF_SIZE - 1;
    memcpy(ml_esk_internal_last_error, msg, len);
    ml_esk_internal_last_error[len] = '\0';
}

void ml_esk_internal_clear_results(void) {
    memset(ml_esk_internal_res_f64, 0, sizeof(ml_esk_internal_res_f64));
    memset(ml_esk_internal_res_i64, 0, sizeof(ml_esk_internal_res_i64));
    ml_esk_internal_res_count = 0;
}

double ml_esk_result_get_f64(int32_t slot) {
    if (slot < 0 || slot >= ML_ESK_RESULT_SLOTS) return ml_nan();
    return ml_esk_internal_res_f64[slot];
}

int64_t ml_esk_result_get_i64(int32_t slot) {
    if (slot < 0 || slot >= ML_ESK_RESULT_SLOTS) return -1;
    return ml_esk_internal_res_i64[slot];
}

int32_t ml_esk_result_count(void) {
    return ml_esk_internal_res_count;
}

/* =========================================================================
 * Opaque Handle Tables (1-indexed; 0 and negative are invalid)
 * ========================================================================= */


quantum_state_t*       ml_esk_internal_states[ML_ESK_TABLE_CAP]       = {0};
moonlab_nd_state_t*    ml_esk_internal_nd_states[ML_ESK_TABLE_CAP]    = {0};
moonlab_ca_mps_t*      ml_esk_internal_ca_mps[ML_ESK_TABLE_CAP]       = {0};
moonlab_tdvp_engine_t* ml_esk_internal_tdvp[ML_ESK_TABLE_CAP]         = {0};
moonlab_ir_circuit_t*  ml_esk_internal_circuits[ML_ESK_TABLE_CAP]     = {0};
pauli_hamiltonian_t*   ml_esk_internal_hamiltonians[ML_ESK_TABLE_CAP] = {0};
moonlab_pauli_sum_t*   ml_esk_internal_pauli_sums[ML_ESK_TABLE_CAP]   = {0};
moonlab_diff_circuit_t* ml_esk_internal_diff_circuits[ML_ESK_TABLE_CAP] = {0};
clifford_tableau_t*    ml_esk_internal_cliffords[ML_ESK_TABLE_CAP]    = {0};
tn_mps_state_t*        ml_esk_internal_mps[ML_ESK_TABLE_CAP]          = {0};

static uint64_t g_handle_gen[12][ML_ESK_TABLE_CAP] = {{0}};

#define DEFINE_ALLOC_GET(fn_suffix, kind_enum, table_arr, ptr_type) \
    int64_t ml_esk_internal_alloc_##fn_suffix(ptr_type* p) { \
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
        ml_esk_internal_set_error("moonlab_eshkol: handle table exhausted for " #fn_suffix); \
        return -1; \
    } \
    ptr_type* ml_esk_internal_get_##fn_suffix(int64_t h) { \
        if (h < 1 || h >= ML_ESK_TABLE_CAP) return NULL; \
        table_lock(); \
        ptr_type* p = table_arr[h]; \
        table_unlock(); \
        return p; \
    }

DEFINE_ALLOC_GET(state,        ML_ESK_HANDLE_STATE,        ml_esk_internal_states,        quantum_state_t)
DEFINE_ALLOC_GET(nd_state,     ML_ESK_HANDLE_ND_STATE,     ml_esk_internal_nd_states,     moonlab_nd_state_t)
DEFINE_ALLOC_GET(ca_mps,       ML_ESK_HANDLE_CA_MPS,       ml_esk_internal_ca_mps,        moonlab_ca_mps_t)
DEFINE_ALLOC_GET(tdvp,         ML_ESK_HANDLE_TDVP,         ml_esk_internal_tdvp,          moonlab_tdvp_engine_t)
DEFINE_ALLOC_GET(circuit,      ML_ESK_HANDLE_CIRCUIT_IR,   ml_esk_internal_circuits,      moonlab_ir_circuit_t)
DEFINE_ALLOC_GET(hamiltonian,  ML_ESK_HANDLE_HAMILTONIAN,  ml_esk_internal_hamiltonians,  pauli_hamiltonian_t)
DEFINE_ALLOC_GET(pauli_sum,    ML_ESK_HANDLE_PAULI_SUM,    ml_esk_internal_pauli_sums,    moonlab_pauli_sum_t)
DEFINE_ALLOC_GET(diff_circuit, ML_ESK_HANDLE_DIFF_CIRCUIT, ml_esk_internal_diff_circuits, moonlab_diff_circuit_t)
DEFINE_ALLOC_GET(clifford,     ML_ESK_HANDLE_CLIFFORD,     ml_esk_internal_cliffords,     clifford_tableau_t)
DEFINE_ALLOC_GET(mps,          ML_ESK_HANDLE_MPS,          ml_esk_internal_mps,           tn_mps_state_t)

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

quantum_entropy_ctx_t* ml_esk_internal_ensure_entropy(void) {
    table_lock();
    if (!g_entropy) {
        g_entropy = quantum_entropy_ctx_create_hw();
        if (g_entropy) {
            atexit(teardown_entropy);
        } else {
            ml_esk_internal_set_error("moonlab_eshkol: failed to initialize hardware entropy context");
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
ML_ESK_TLS int64_t ml_esk_internal_scope_depth = 0;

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
        ml_esk_internal_set_error("moonlab_eshkol: OALR arena registration stack full");
        return -1;
    }
    if (kind != ML_ESK_HANDLE_CUSTOM && (handle < 1 || handle >= ML_ESK_TABLE_CAP)) {
        ml_esk_internal_set_error("moonlab_eshkol: cannot register invalid handle in OALR region");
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
    if (ml_esk_internal_scope_depth >= ML_ESK_MAX_SCOPES) {
        ml_esk_internal_set_error("moonlab_eshkol: OALR region nesting depth exceeded");
        return -1;
    }
    g_scope_marks[ml_esk_internal_scope_depth] = g_arena_reg_top;
    ml_esk_internal_scope_depth++;
    return ml_esk_internal_scope_depth;
}

int64_t ml_esk_arena_scope_end(int64_t scope_id) {
    if (ml_esk_internal_scope_depth <= 0 || scope_id <= 0 || scope_id > ml_esk_internal_scope_depth) {
        ml_esk_internal_set_error("moonlab_eshkol: OALR region scope mismatch or underflow");
        return -1;
    }
    int64_t released = 0;
    while (ml_esk_internal_scope_depth >= scope_id) {
        ml_esk_internal_scope_depth--;
        size_t mark = g_scope_marks[ml_esk_internal_scope_depth];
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
    return ml_esk_internal_scope_depth;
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
    if (!res || !dtor) { ml_esk_internal_set_error("ml_esk_arena_register_custom: NULL argument"); return -1; }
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
        if (ml_esk_internal_states[i])        total++;
        if (ml_esk_internal_nd_states[i])     total++;
        if (ml_esk_internal_ca_mps[i])        total++;
        if (ml_esk_internal_tdvp[i])          total++;
        if (ml_esk_internal_circuits[i])      total++;
        if (ml_esk_internal_hamiltonians[i])  total++;
        if (ml_esk_internal_pauli_sums[i])    total++;
        if (ml_esk_internal_diff_circuits[i]) total++;
        if (ml_esk_internal_cliffords[i])     total++;
        if (ml_esk_internal_mps[i])           total++;
    }
    table_unlock();
    return total;
}

void ml_esk_reset_all_handles(void) {
    ml_esk_internal_scope_depth = 0;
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

