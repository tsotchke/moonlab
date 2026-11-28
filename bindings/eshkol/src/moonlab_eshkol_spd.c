#include "moonlab_eshkol_internal.h"

/* =========================================================================
 * 5. K1 — Wide Symplectic Sparse Pauli Dynamics (SPD)
 * ========================================================================= */

int ml_esk_internal_parse_pauli_str_k1(const char* s, moonlab_pauli_str_t* out) {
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
    int64_t h = ml_esk_internal_alloc_pauli_sum(sum);
    if (h < 0) { moonlab_pauli_sum_free(sum); return -1; }
    if (ml_esk_internal_scope_depth > 0) (void)ml_esk_arena_register_pauli_sum(h);
    return h;
}

void ml_esk_spd_destroy(int64_t h) {
    if (h < 1 || h >= ML_ESK_TABLE_CAP) return;
    if (ml_esk_internal_pauli_sums[h]) {
        moonlab_pauli_sum_free(ml_esk_internal_pauli_sums[h]);
        ml_esk_internal_pauli_sums[h] = NULL;
    }
}

int32_t ml_esk_spd_add_term(int64_t h, const char* pauli_str, double re, double im) {
    moonlab_pauli_sum_t* sum = ml_esk_internal_get_pauli_sum(h);
    moonlab_pauli_str_t p;
    if (!sum || ml_esk_internal_parse_pauli_str_k1(pauli_str, &p) != 0) return -1;
    return (int32_t)moonlab_pauli_sum_add(sum, &p, ml_cmplx(re, im));
}

int32_t ml_esk_spd_apply_h(int64_t h, int32_t q) {
    moonlab_pauli_sum_t* sum = ml_esk_internal_get_pauli_sum(h);
    return sum ? (int32_t)moonlab_spd_apply_h(sum, (size_t)q) : -1;
}

int32_t ml_esk_spd_apply_s(int64_t h, int32_t q) {
    moonlab_pauli_sum_t* sum = ml_esk_internal_get_pauli_sum(h);
    return sum ? (int32_t)moonlab_spd_apply_s(sum, (size_t)q) : -1;
}

int32_t ml_esk_spd_apply_cnot(int64_t h, int32_t ctrl, int32_t targ) {
    moonlab_pauli_sum_t* sum = ml_esk_internal_get_pauli_sum(h);
    return sum ? (int32_t)moonlab_spd_apply_cnot(sum, (size_t)ctrl, (size_t)targ) : -1;
}

int32_t ml_esk_spd_apply_cz(int64_t h, int32_t q0, int32_t q1) {
    moonlab_pauli_sum_t* sum = ml_esk_internal_get_pauli_sum(h);
    return sum ? (int32_t)moonlab_spd_apply_cz(sum, (size_t)q0, (size_t)q1) : -1;
}

int32_t ml_esk_spd_apply_pauli_rot(int64_t h, const char* gen_str, double theta,
                                   int32_t max_weight, int32_t max_terms, double coeff_tol) {
    moonlab_pauli_sum_t* sum = ml_esk_internal_get_pauli_sum(h);
    moonlab_pauli_str_t gen;
    if (!sum || ml_esk_internal_parse_pauli_str_k1(gen_str, &gen) != 0) return -1;
    moonlab_spd_config_t cfg;
    moonlab_spd_config_default(&cfg);
    if (max_weight >= 0) cfg.max_weight = (size_t)max_weight;
    if (max_terms >= 0)  cfg.max_terms = (size_t)max_terms;
    if (coeff_tol >= 0.0) cfg.coeff_threshold = coeff_tol;
    return (int32_t)moonlab_spd_apply_pauli_rot(sum, &gen, theta, &cfg);
}

int32_t ml_esk_spd_apply_depolarizing(int64_t h, int32_t q, double p) {
    moonlab_pauli_sum_t* sum = ml_esk_internal_get_pauli_sum(h);
    return sum ? (int32_t)moonlab_spd_apply_depolarizing(sum, (size_t)q, p) : -1;
}

int32_t ml_esk_spd_apply_dephasing(int64_t h, int32_t q, double p) {
    moonlab_pauli_sum_t* sum = ml_esk_internal_get_pauli_sum(h);
    return sum ? (int32_t)moonlab_spd_apply_dephasing(sum, (size_t)q, p) : -1;
}

double ml_esk_spd_expect_zero(int64_t h) {
    moonlab_pauli_sum_t* sum = ml_esk_internal_get_pauli_sum(h);
    return sum ? moonlab_spd_expect_zero(sum) : ml_nan();
}

double ml_esk_spd_l1_norm(int64_t h) {
    moonlab_pauli_sum_t* sum = ml_esk_internal_get_pauli_sum(h);
    return sum ? moonlab_pauli_sum_l1_norm(sum) : ml_nan();
}

double ml_esk_spd_trunc_bound(int64_t h) {
    moonlab_pauli_sum_t* sum = ml_esk_internal_get_pauli_sum(h);
    return sum ? sum->trunc_l1_bound : ml_nan();
}

int64_t ml_esk_spd_term_count(int64_t h) {
    moonlab_pauli_sum_t* sum = ml_esk_internal_get_pauli_sum(h);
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = exp_val;
    ml_esk_internal_res_f64[1] = trunc_b;
    ml_esk_internal_res_i64[0] = (int64_t)final_terms;
    ml_esk_internal_res_count = 3;
    return 0;
}

