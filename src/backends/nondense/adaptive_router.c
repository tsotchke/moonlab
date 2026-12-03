/**
 * @file adaptive_router.c
 * @brief K0 Adaptive Representation Router Middleware & Public API.
 *
 * Sits between the public moonlab_nd_* API and storage backends (Dense,
 * Sparse Bitstring, Symmetry-Sector, LIMDD, Block-Compressed). Monitors
 * nnz, sector violations, memory budget, and L2 error to transparently
 * migrate storage backends without changing any caller code.
 */

#include "state_backend.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

struct moonlab_nd_state {
    size_t num_qubits;
    bool adaptive;
    moonlab_nd_config_t cfg;
    const moonlab_nd_vtable_t* vt;
    void* impl;
    uint64_t migrations_count;
    double migrated_l2_error;
};

void moonlab_nd_config_default(moonlab_nd_config_t* out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->struct_size = (uint32_t)sizeof(*out);
    out->api_version = 1u;
    out->prune_threshold = 1e-15;
    out->max_nnz = 0;
    out->renormalize_after_prune = false;
    out->enable_deferred_gates = true;
    out->memory_budget_bytes = 512ULL * 1024ULL * 1024ULL;
    out->max_l2_error = 1e-4;
    out->compress_bits = 16u;
    out->dense_promote_max_qubits = 20u;
}

static moonlab_nd_status_t router_migrate_to(moonlab_nd_state_t* s, moonlab_state_rep_t target) {
    if (s->vt->rep == target) return MOONLAB_ND_OK;
    moonlab_nd_telemetry_t prev_tel;
    memset(&prev_tel, 0, sizeof(prev_tel));
    (void)s->vt->telemetry(s->impl, &prev_tel);
    moonlab_bitvec_t* keys = NULL;
    double _Complex* vals = NULL;
    size_t nnz = 0;
    moonlab_nd_status_t st = s->vt->export_sparse(s->impl, &keys, &vals, &nnz);
    if (st != MOONLAB_ND_OK) return st;

    const moonlab_nd_vtable_t* new_vt = NULL;
    void* new_impl = NULL;
    switch (target) {
        case MOONLAB_STATE_REP_SPARSE:
            new_impl = moonlab_nd_sparse_create_impl(s->num_qubits, &s->cfg, &new_vt);
            break;
        case MOONLAB_STATE_REP_DENSE:
            new_impl = moonlab_nd_dense_create_impl(s->num_qubits, &s->cfg, &new_vt);
            break;
        case MOONLAB_STATE_REP_LIMDD:
            new_impl = moonlab_nd_limdd_create_impl(s->num_qubits, &s->cfg, &new_vt);
            break;
        case MOONLAB_STATE_REP_COMPRESSED:
            new_impl = moonlab_nd_compressed_create_impl(s->num_qubits, &s->cfg, &new_vt);
            break;
        default:
            free(keys); free(vals);
            return MOONLAB_ND_ERR_UNSUPPORTED;
    }
    if (!new_impl) { free(keys); free(vals); return MOONLAB_ND_ERR_OOM; }
    st = new_vt->import_sparse(new_impl, keys, vals, nnz);
    free(keys); free(vals);
    if (st != MOONLAB_ND_OK) {
        new_vt->destroy(new_impl);
        return st;
    }
    s->migrated_l2_error += prev_tel.cumulative_l2_error;
    s->vt->destroy(s->impl);
    s->vt = new_vt;
    s->impl = new_impl;
    s->migrations_count++;
    return MOONLAB_ND_OK;
}

/* Post-gate adaptive policy: if SPARSE gets dense on small N, promote to DENSE
 * (or COMPRESSED if memory budget would be exceeded). */
static void router_maybe_adapt(moonlab_nd_state_t* s) {
    if (!s->adaptive) return;
    if (s->vt->rep == MOONLAB_STATE_REP_SPARSE && s->num_qubits <= s->cfg.dense_promote_max_qubits) {
        moonlab_nd_telemetry_t tel;
        if (s->vt->telemetry(s->impl, &tel) != MOONLAB_ND_OK) return;
        size_t dense_dim = (size_t)1u << s->num_qubits;
        if (tel.active_entries * 4u >= dense_dim && dense_dim >= 16u) {
            size_t dense_bytes = dense_dim * sizeof(double _Complex);
            if (dense_bytes <= s->cfg.memory_budget_bytes) {
                (void)router_migrate_to(s, MOONLAB_STATE_REP_DENSE);
            } else {
                (void)router_migrate_to(s, MOONLAB_STATE_REP_COMPRESSED);
            }
        }
    }
}

moonlab_nd_state_t* moonlab_nd_state_create(
    size_t num_qubits, moonlab_state_rep_t rep, const moonlab_nd_config_t* cfg) {
    if (num_qubits == 0 || num_qubits > MOONLAB_ND_MAX_QUBITS) return NULL;
    moonlab_nd_state_t* s = (moonlab_nd_state_t*)calloc(1, sizeof(moonlab_nd_state_t));
    if (!s) return NULL;
    s->num_qubits = num_qubits;
    moonlab_nd_config_default(&s->cfg);
    if (cfg) s->cfg = *cfg;

    moonlab_state_rep_t initial = rep;
    if (rep == MOONLAB_STATE_REP_ADAPTIVE) {
        s->adaptive = true;
        initial = MOONLAB_STATE_REP_SPARSE;
    }
    switch (initial) {
        case MOONLAB_STATE_REP_DENSE:
            s->impl = moonlab_nd_dense_create_impl(num_qubits, &s->cfg, &s->vt);
            break;
        case MOONLAB_STATE_REP_SPARSE:
            s->impl = moonlab_nd_sparse_create_impl(num_qubits, &s->cfg, &s->vt);
            break;
        case MOONLAB_STATE_REP_LIMDD:
            s->impl = moonlab_nd_limdd_create_impl(num_qubits, &s->cfg, &s->vt);
            break;
        case MOONLAB_STATE_REP_COMPRESSED:
            s->impl = moonlab_nd_compressed_create_impl(num_qubits, &s->cfg, &s->vt);
            break;
        default:
            free(s);
            return NULL;
    }
    if (!s->impl) { free(s); return NULL; }
    return s;
}

moonlab_nd_state_t* moonlab_nd_state_create_sector(
    size_t num_qubits, size_t n_particles, bool spin_conserved,
    size_t n_up, size_t n_down, const moonlab_nd_config_t* cfg) {
    moonlab_nd_state_t* s = (moonlab_nd_state_t*)calloc(1, sizeof(moonlab_nd_state_t));
    if (!s) return NULL;
    s->num_qubits = num_qubits;
    s->adaptive = true; /* Auto-promotes to SPARSE if a non-conserving gate arrives. */
    moonlab_nd_config_default(&s->cfg);
    if (cfg) s->cfg = *cfg;
    s->impl = moonlab_nd_sector_create_impl(num_qubits, n_particles, spin_conserved,
                                            n_up, n_down, &s->cfg, &s->vt);
    if (!s->impl) { free(s); return NULL; }
    return s;
}

void moonlab_nd_state_free(moonlab_nd_state_t* state) {
    if (!state) return;
    if (state->vt && state->impl) state->vt->destroy(state->impl);
    free(state);
}

moonlab_nd_state_t* moonlab_nd_state_clone(const moonlab_nd_state_t* state) {
    if (!state) return NULL;
    moonlab_nd_state_t* c = (moonlab_nd_state_t*)calloc(1, sizeof(moonlab_nd_state_t));
    if (!c) return NULL;
    *c = *state;
    c->impl = state->vt->clone(state->impl);
    if (!c->impl) { free(c); return NULL; }
    return c;
}

moonlab_nd_status_t moonlab_nd_set_basis(moonlab_nd_state_t* s, const moonlab_bitvec_t* basis) {
    if (!s || !basis) return MOONLAB_ND_ERR_INVALID;
    moonlab_nd_status_t st = s->vt->set_basis(s->impl, basis);
    if (st == MOONLAB_ND_ERR_SECTOR_VIOLATION && s->adaptive) {
        st = router_migrate_to(s, MOONLAB_STATE_REP_SPARSE);
        if (st == MOONLAB_ND_OK) st = s->vt->set_basis(s->impl, basis);
    }
    if (st == MOONLAB_ND_OK) s->migrated_l2_error = 0.0;
    return st;
}

moonlab_nd_status_t moonlab_nd_get_amplitude(moonlab_nd_state_t* s, const moonlab_bitvec_t* basis, double _Complex* out) {
    if (!s || !basis || !out) return MOONLAB_ND_ERR_INVALID;
    return s->vt->get_amplitude(s->impl, basis, out);
}

static inline bool nd_c_isfinite(double _Complex z) {
    return isfinite(creal(z)) && isfinite(cimag(z));
}

moonlab_nd_status_t moonlab_nd_apply_1q(moonlab_nd_state_t* s, size_t q,
                                        double _Complex u00, double _Complex u01,
                                        double _Complex u10, double _Complex u11) {
    if (!s || !nd_c_isfinite(u00) || !nd_c_isfinite(u01) ||
        !nd_c_isfinite(u10) || !nd_c_isfinite(u11)) {
        return MOONLAB_ND_ERR_INVALID;
    }
    moonlab_nd_status_t st = s->vt->apply_1q(s->impl, q, u00, u01, u10, u11);
    if (st == MOONLAB_ND_ERR_SECTOR_VIOLATION && s->adaptive) {
        st = router_migrate_to(s, MOONLAB_STATE_REP_SPARSE);
        if (st == MOONLAB_ND_OK) st = s->vt->apply_1q(s->impl, q, u00, u01, u10, u11);
    }
    if (st == MOONLAB_ND_OK) router_maybe_adapt(s);
    return st;
}

moonlab_nd_status_t moonlab_nd_apply_2q(moonlab_nd_state_t* s, size_t q0, size_t q1, const double _Complex u4[16]) {
    if (!s || !u4) return MOONLAB_ND_ERR_INVALID;
    for (size_t i = 0; i < 16u; ++i) {
        if (!nd_c_isfinite(u4[i])) return MOONLAB_ND_ERR_INVALID;
    }
    moonlab_nd_status_t st = s->vt->apply_2q(s->impl, q0, q1, u4);
    if (st == MOONLAB_ND_ERR_SECTOR_VIOLATION && s->adaptive) {
        st = router_migrate_to(s, MOONLAB_STATE_REP_SPARSE);
        if (st == MOONLAB_ND_OK) st = s->vt->apply_2q(s->impl, q0, q1, u4);
    }
    if (st == MOONLAB_ND_OK) router_maybe_adapt(s);
    return st;
}

moonlab_nd_status_t moonlab_nd_apply_mcx(moonlab_nd_state_t* s, const size_t* ctrls, size_t n_ctrls, size_t target) {
    if (!s || (!ctrls && n_ctrls > 0) || target >= s->num_qubits) return MOONLAB_ND_ERR_INVALID;
    for (size_t i = 0; i < n_ctrls; ++i) {
        if (ctrls[i] >= s->num_qubits || ctrls[i] == target) return MOONLAB_ND_ERR_INVALID;
        for (size_t j = i + 1; j < n_ctrls; ++j) {
            if (ctrls[i] == ctrls[j]) return MOONLAB_ND_ERR_INVALID;
        }
    }
    moonlab_nd_status_t st = s->vt->apply_mcx(s->impl, ctrls, n_ctrls, target);
    if (st == MOONLAB_ND_ERR_SECTOR_VIOLATION && s->adaptive) {
        st = router_migrate_to(s, MOONLAB_STATE_REP_SPARSE);
        if (st == MOONLAB_ND_OK) st = s->vt->apply_mcx(s->impl, ctrls, n_ctrls, target);
    }
    if (st == MOONLAB_ND_OK) router_maybe_adapt(s);
    return st;
}

/* ---- Standard Gate Convenience Helpers ------------------------------ */

moonlab_nd_status_t moonlab_nd_apply_x(moonlab_nd_state_t* s, size_t q) { return moonlab_nd_apply_1q(s, q, 0, 1, 1, 0); }
moonlab_nd_status_t moonlab_nd_apply_y(moonlab_nd_state_t* s, size_t q) { return moonlab_nd_apply_1q(s, q, 0, -I, I, 0); }
moonlab_nd_status_t moonlab_nd_apply_z(moonlab_nd_state_t* s, size_t q) { return moonlab_nd_apply_1q(s, q, 1, 0, 0, -1); }
moonlab_nd_status_t moonlab_nd_apply_h(moonlab_nd_state_t* s, size_t q) {
    const double inv = 0.70710678118654752440;
    return moonlab_nd_apply_1q(s, q, inv, inv, inv, -inv);
}
moonlab_nd_status_t moonlab_nd_apply_s(moonlab_nd_state_t* s, size_t q) { return moonlab_nd_apply_1q(s, q, 1, 0, 0, I); }
moonlab_nd_status_t moonlab_nd_apply_t(moonlab_nd_state_t* s, size_t q) {
    const double inv = 0.70710678118654752440;
    return moonlab_nd_apply_1q(s, q, 1, 0, 0, inv + inv * I);
}
moonlab_nd_status_t moonlab_nd_apply_rx(moonlab_nd_state_t* s, size_t q, double th) {
    if (!isfinite(th)) return MOONLAB_ND_ERR_INVALID;
    double c = cos(0.5 * th), sn = sin(0.5 * th);
    return moonlab_nd_apply_1q(s, q, c, -sn * I, -sn * I, c);
}
moonlab_nd_status_t moonlab_nd_apply_ry(moonlab_nd_state_t* s, size_t q, double th) {
    if (!isfinite(th)) return MOONLAB_ND_ERR_INVALID;
    double c = cos(0.5 * th), sn = sin(0.5 * th);
    return moonlab_nd_apply_1q(s, q, c, -sn, sn, c);
}
moonlab_nd_status_t moonlab_nd_apply_rz(moonlab_nd_state_t* s, size_t q, double th) {
    if (!isfinite(th)) return MOONLAB_ND_ERR_INVALID;
    double c = cos(0.5 * th), sn = sin(0.5 * th);
    return moonlab_nd_apply_1q(s, q, c - sn * I, 0, 0, c + sn * I);
}
moonlab_nd_status_t moonlab_nd_apply_cnot(moonlab_nd_state_t* s, size_t ctrl, size_t target) {
    const double _Complex u[16] = {
        1,0,0,0,  0,1,0,0,  0,0,0,1,  0,0,1,0
    };
    return moonlab_nd_apply_2q(s, ctrl, target, u);
}
moonlab_nd_status_t moonlab_nd_apply_cz(moonlab_nd_state_t* s, size_t q0, size_t q1) {
    const double _Complex u[16] = {
        1,0,0,0,  0,1,0,0,  0,0,1,0,  0,0,0,-1
    };
    return moonlab_nd_apply_2q(s, q0, q1, u);
}
moonlab_nd_status_t moonlab_nd_apply_swap(moonlab_nd_state_t* s, size_t q0, size_t q1) {
    const double _Complex u[16] = {
        1,0,0,0,  0,0,1,0,  0,1,0,0,  0,0,0,1
    };
    return moonlab_nd_apply_2q(s, q0, q1, u);
}
moonlab_nd_status_t moonlab_nd_apply_givens(moonlab_nd_state_t* s, size_t q0, size_t q1, double th) {
    if (!isfinite(th)) return MOONLAB_ND_ERR_INVALID;
    double c = cos(th), sn = sin(th);
    const double _Complex u[16] = {
        1,0,0,0,  0,c,-sn,0,  0,sn,c,0,  0,0,0,1
    };
    return moonlab_nd_apply_2q(s, q0, q1, u);
}

moonlab_nd_status_t moonlab_nd_flush(moonlab_nd_state_t* s) {
    if (!s) return MOONLAB_ND_ERR_INVALID;
    return s->vt->flush(s->impl);
}

moonlab_nd_status_t moonlab_nd_expectation_pauli(
    moonlab_nd_state_t* s, const moonlab_nd_pauli_t* ops,
    const size_t* qubits, size_t n_ops, double* out_val) {
    if (!s || !out_val || (n_ops > 0 && (!ops || !qubits))) return MOONLAB_ND_ERR_INVALID;
    return s->vt->expectation_pauli(s->impl, ops, qubits, n_ops, out_val);
}

moonlab_nd_status_t moonlab_nd_norm_sq(moonlab_nd_state_t* s, double* out_norm_sq) {
    if (!s || !out_norm_sq) return MOONLAB_ND_ERR_INVALID;
    return s->vt->norm_sq(s->impl, out_norm_sq);
}

moonlab_nd_status_t moonlab_nd_inner_product(
    moonlab_nd_state_t* a, moonlab_nd_state_t* b, double _Complex* out_inner) {
    if (!a || !b || !out_inner || a->num_qubits != b->num_qubits) return MOONLAB_ND_ERR_INVALID;
    moonlab_bitvec_t* ka = NULL;
    double _Complex* va = NULL;
    size_t nnza = 0;
    moonlab_nd_status_t st = a->vt->export_sparse(a->impl, &ka, &va, &nnza);
    if (st != MOONLAB_ND_OK) return st;
    double _Complex acc = 0.0;
    for (size_t i = 0; i < nnza; ++i) {
        double _Complex vb = 0.0;
        st = b->vt->get_amplitude(b->impl, &ka[i], &vb);
        if (st != MOONLAB_ND_OK) { free(ka); free(va); return st; }
        acc += conj(va[i]) * vb;
    }
    free(ka); free(va);
    *out_inner = acc;
    return MOONLAB_ND_OK;
}

moonlab_nd_status_t moonlab_nd_sample(
    moonlab_nd_state_t* s, size_t num_shots, uint64_t seed, moonlab_bitvec_t* out_shots) {
    if (!s || (num_shots > 0 && !out_shots)) return MOONLAB_ND_ERR_INVALID;
    return s->vt->sample(s->impl, num_shots, seed, out_shots);
}

moonlab_nd_status_t moonlab_nd_convert(moonlab_nd_state_t* s, moonlab_state_rep_t target_rep) {
    if (!s) return MOONLAB_ND_ERR_INVALID;
    return router_migrate_to(s, target_rep);
}

moonlab_nd_status_t moonlab_nd_telemetry(moonlab_nd_state_t* s, moonlab_nd_telemetry_t* out) {
    if (!s || !out) return MOONLAB_ND_ERR_INVALID;
    moonlab_nd_status_t st = s->vt->telemetry(s->impl, out);
    if (st == MOONLAB_ND_OK) {
        out->migrations_count = s->migrations_count;
        out->cumulative_l2_error += s->migrated_l2_error;
    }
    return st;
}
