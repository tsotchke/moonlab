#include "moonlab_eshkol_internal.h"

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

