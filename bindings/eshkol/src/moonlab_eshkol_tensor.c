#include "moonlab_eshkol_internal.h"

/* =========================================================================
 * 6. K2 — Tensor Networks (MPS, CA-MPS, DMRG, TDVP, iPEPS, QTCI, Planner)
 * ========================================================================= */

int64_t ml_esk_mps_create(int32_t num_qubits, int32_t max_bond_dim, double svd_cutoff) {
    if (num_qubits <= 0 || max_bond_dim <= 0) return -1;
    tn_state_config_t cfg = tn_state_config_create((uint32_t)max_bond_dim,
                                                    svd_cutoff > 0.0 ? svd_cutoff : 1e-12);
    tn_mps_state_t* s = tn_mps_create_zero((uint32_t)num_qubits, &cfg);
    if (!s) return -1;
    int64_t h = ml_esk_internal_alloc_mps(s);
    if (h < 0) { tn_mps_free(s); return -1; }
    if (ml_esk_internal_scope_depth > 0) (void)ml_esk_arena_register_mps(h);
    return h;
}

void ml_esk_mps_destroy(int64_t h) {
    if (h < 1 || h >= ML_ESK_TABLE_CAP) return;
    if (ml_esk_internal_mps[h]) { tn_mps_free(ml_esk_internal_mps[h]); ml_esk_internal_mps[h] = NULL; }
}

int32_t ml_esk_mps_num_qubits(int64_t h) {
    tn_mps_state_t* s = ml_esk_internal_get_mps(h);
    return s ? (int32_t)tn_mps_num_qubits(s) : -1;
}

int32_t ml_esk_mps_max_bond_dim(int64_t h) {
    tn_mps_state_t* s = ml_esk_internal_get_mps(h);
    return s ? (int32_t)tn_mps_max_bond_dim(s) : -1;
}

int64_t ml_esk_ca_mps_create(int32_t num_qubits, int32_t max_bond_dim) {
    if (num_qubits <= 0 || max_bond_dim <= 0) return -1;
    moonlab_ca_mps_t* s = moonlab_ca_mps_create((uint32_t)num_qubits, (uint32_t)max_bond_dim);
    if (!s) return -1;
    int64_t h = ml_esk_internal_alloc_ca_mps(s);
    if (h < 0) { moonlab_ca_mps_free(s); return -1; }
    if (ml_esk_internal_scope_depth > 0) (void)ml_esk_arena_register_ca_mps(h);
    return h;
}

void ml_esk_ca_mps_destroy(int64_t h) {
    if (h < 1 || h >= ML_ESK_TABLE_CAP) return;
    if (ml_esk_internal_ca_mps[h]) { moonlab_ca_mps_free(ml_esk_internal_ca_mps[h]); ml_esk_internal_ca_mps[h] = NULL; }
}

int32_t ml_esk_ca_mps_h(int64_t h, int32_t q) {
    moonlab_ca_mps_t* s = ml_esk_internal_get_ca_mps(h); return s ? (int32_t)moonlab_ca_mps_h(s, (uint32_t)q) : -1;
}
int32_t ml_esk_ca_mps_s(int64_t h, int32_t q) {
    moonlab_ca_mps_t* s = ml_esk_internal_get_ca_mps(h); return s ? (int32_t)moonlab_ca_mps_s(s, (uint32_t)q) : -1;
}
int32_t ml_esk_ca_mps_cnot(int64_t h, int32_t c, int32_t t) {
    moonlab_ca_mps_t* s = ml_esk_internal_get_ca_mps(h); return s ? (int32_t)moonlab_ca_mps_cnot(s, (uint32_t)c, (uint32_t)t) : -1;
}
int32_t ml_esk_ca_mps_cz(int64_t h, int32_t a, int32_t b) {
    moonlab_ca_mps_t* s = ml_esk_internal_get_ca_mps(h); return s ? (int32_t)moonlab_ca_mps_cz(s, (uint32_t)a, (uint32_t)b) : -1;
}
int32_t ml_esk_ca_mps_rx(int64_t h, int32_t q, double th) {
    moonlab_ca_mps_t* s = ml_esk_internal_get_ca_mps(h); return s ? (int32_t)moonlab_ca_mps_rx(s, (uint32_t)q, th) : -1;
}
int32_t ml_esk_ca_mps_ry(int64_t h, int32_t q, double th) {
    moonlab_ca_mps_t* s = ml_esk_internal_get_ca_mps(h); return s ? (int32_t)moonlab_ca_mps_ry(s, (uint32_t)q, th) : -1;
}
int32_t ml_esk_ca_mps_rz(int64_t h, int32_t q, double th) {
    moonlab_ca_mps_t* s = ml_esk_internal_get_ca_mps(h); return s ? (int32_t)moonlab_ca_mps_rz(s, (uint32_t)q, th) : -1;
}
int32_t ml_esk_ca_mps_t(int64_t h, int32_t q) {
    moonlab_ca_mps_t* s = ml_esk_internal_get_ca_mps(h); return s ? (int32_t)moonlab_ca_mps_t_gate(s, (uint32_t)q) : -1;
}
int32_t ml_esk_ca_mps_bond_dim(int64_t h) {
    moonlab_ca_mps_t* s = ml_esk_internal_get_ca_mps(h); return s ? (int32_t)moonlab_ca_mps_current_bond_dim(s) : -1;
}
double ml_esk_ca_mps_norm(int64_t h) {
    moonlab_ca_mps_t* s = ml_esk_internal_get_ca_mps(h); return s ? moonlab_ca_mps_norm(s) : ml_nan();
}
double ml_esk_ca_mps_prob_z(int64_t h, int32_t q) {
    moonlab_ca_mps_t* s = ml_esk_internal_get_ca_mps(h);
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
    int64_t h = ml_esk_internal_alloc_tdvp(e);
    if (h < 0) { moonlab_tdvp_engine_free(e); return -1; }
    if (ml_esk_internal_scope_depth > 0) (void)ml_esk_arena_register_tdvp(h);
    return h;
}

int64_t ml_esk_tdvp_create_tfim(int32_t num_sites, double J, double h_field,
                                int32_t init_chi, int32_t max_chi, double dt,
                                int32_t imag_time, double adaptive_target_entropy) {
    moonlab_tdvp_engine_t* e = moonlab_tdvp_create_tfim(
        (uint32_t)num_sites, J, h_field, (uint32_t)init_chi, (uint32_t)max_chi,
        dt, (int)imag_time, adaptive_target_entropy);
    if (!e) return -1;
    int64_t h = ml_esk_internal_alloc_tdvp(e);
    if (h < 0) { moonlab_tdvp_engine_free(e); return -1; }
    if (ml_esk_internal_scope_depth > 0) (void)ml_esk_arena_register_tdvp(h);
    return h;
}

int32_t ml_esk_tdvp_step(int64_t h) {
    moonlab_tdvp_engine_t* e = ml_esk_internal_get_tdvp(h); return e ? (int32_t)moonlab_tdvp_step(e) : -1;
}
int32_t ml_esk_tdvp_evolve_to(int64_t h, double t) {
    moonlab_tdvp_engine_t* e = ml_esk_internal_get_tdvp(h); return e ? (int32_t)moonlab_tdvp_evolve_to(e, t) : -1;
}
double ml_esk_tdvp_current_time(int64_t h) {
    moonlab_tdvp_engine_t* e = ml_esk_internal_get_tdvp(h); return e ? moonlab_tdvp_current_time(e) : ml_nan();
}
double ml_esk_tdvp_current_energy(int64_t h) {
    moonlab_tdvp_engine_t* e = ml_esk_internal_get_tdvp(h); return e ? moonlab_tdvp_current_energy(e) : ml_nan();
}
double ml_esk_tdvp_current_norm(int64_t h) {
    moonlab_tdvp_engine_t* e = ml_esk_internal_get_tdvp(h); return e ? moonlab_tdvp_current_norm(e) : ml_nan();
}
int32_t ml_esk_tdvp_current_max_bond(int64_t h) {
    moonlab_tdvp_engine_t* e = ml_esk_internal_get_tdvp(h); return e ? (int32_t)moonlab_tdvp_current_max_bond_dim(e) : -1;
}
void ml_esk_tdvp_destroy(int64_t h) {
    if (h < 1 || h >= ML_ESK_TABLE_CAP) return;
    if (ml_esk_internal_tdvp[h]) { moonlab_tdvp_engine_free(ml_esk_internal_tdvp[h]); ml_esk_internal_tdvp[h] = NULL; }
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = mz;
    ml_esk_internal_res_f64[1] = mx;
    ml_esk_internal_res_f64[2] = e_site;
    ml_esk_internal_res_count = 3;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = integral;
    ml_esk_internal_res_f64[1] = max_err;
    ml_esk_internal_res_i64[0] = (int64_t)evals;
    ml_esk_internal_res_count = 3;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = plan.total_flops;
    ml_esk_internal_res_f64[1] = plan.naive_linear_flops;
    ml_esk_internal_res_f64[2] = plan.slice_factor;
    ml_esk_internal_res_i64[0] = (int64_t)plan.num_steps;
    ml_esk_internal_res_i64[1] = (int64_t)plan.num_sliced;
    ml_esk_internal_res_i64[2] = (int64_t)plan.peak_bytes;
    ml_esk_internal_res_count = 6;
    moonlab_tn_plan_free(&plan);
    return 0;
}

