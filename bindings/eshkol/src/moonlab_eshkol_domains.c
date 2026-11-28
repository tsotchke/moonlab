#include "moonlab_eshkol_internal.h"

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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = creal(rho_out[0]);
    ml_esk_internal_res_f64[1] = creal(rho_out[3]);
    ml_esk_internal_res_f64[2] = creal(rho_out[0]) + creal(rho_out[3]);
    ml_esk_internal_res_count = 3;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = creal(rho_out[0]);
    ml_esk_internal_res_f64[1] = creal(rho_out[3]);
    ml_esk_internal_res_f64[2] = cabs(rho_out[1]);
    ml_esk_internal_res_count = 3;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = creal(rho_out[0]);
    ml_esk_internal_res_f64[1] = creal(rho_out[3]);
    ml_esk_internal_res_f64[2] = creal(rho_out[0]) - creal(rho_out[3]);
    ml_esk_internal_res_count = 3;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = res.final_fidelity;
    ml_esk_internal_res_f64[1] = res.grad_norm;
    ml_esk_internal_res_i64[0] = (int64_t)res.iterations_used;
    ml_esk_internal_res_count = 3;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = qfi;
    ml_esk_internal_res_f64[1] = qcrb;
    ml_esk_internal_res_count = 2;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.dc_ramsey_t_per_rt_hz;
    ml_esk_internal_res_f64[1] = out.ac_cpmg_t_per_rt_hz;
    ml_esk_internal_res_f64[2] = out.optimal_tau_dc_s;
    ml_esk_internal_res_f64[3] = out.optimal_tau_ac_s;
    ml_esk_internal_res_count = 4;
    return 0;
}

/* =========================================================================
 * 8. K4 — Clifford, qLDPC Decoders, MWPM/Sparse-Blossom & Cultivation
 * ========================================================================= */

int64_t ml_esk_clifford_create(int32_t num_qubits) {
    if (num_qubits <= 0) return -1;
    clifford_tableau_t* t = clifford_tableau_create((size_t)num_qubits);
    if (!t) return -1;
    int64_t h = ml_esk_internal_alloc_clifford(t);
    if (h < 0) { clifford_tableau_free(t); return -1; }
    if (ml_esk_internal_scope_depth > 0) (void)ml_esk_arena_register_clifford(h);
    return h;
}

void ml_esk_clifford_destroy(int64_t h) {
    if (h < 1 || h >= ML_ESK_TABLE_CAP) return;
    if (ml_esk_internal_cliffords[h]) { clifford_tableau_free(ml_esk_internal_cliffords[h]); ml_esk_internal_cliffords[h] = NULL; }
}

int32_t ml_esk_clifford_h(int64_t h, int32_t q) {
    clifford_tableau_t* t = ml_esk_internal_get_clifford(h); return t ? (int32_t)clifford_h(t, (size_t)q) : -1;
}
int32_t ml_esk_clifford_s(int64_t h, int32_t q) {
    clifford_tableau_t* t = ml_esk_internal_get_clifford(h); return t ? (int32_t)clifford_s(t, (size_t)q) : -1;
}
int32_t ml_esk_clifford_cnot(int64_t h, int32_t c, int32_t targ) {
    clifford_tableau_t* t = ml_esk_internal_get_clifford(h); return t ? (int32_t)clifford_cnot(t, (size_t)c, (size_t)targ) : -1;
}
int32_t ml_esk_clifford_cz(int64_t h, int32_t a, int32_t b) {
    clifford_tableau_t* t = ml_esk_internal_get_clifford(h); return t ? (int32_t)clifford_cz(t, (size_t)a, (size_t)b) : -1;
}
int32_t ml_esk_clifford_measure(int64_t h, int32_t q, int64_t seed) {
    clifford_tableau_t* t = ml_esk_internal_get_clifford(h);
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

    ml_esk_internal_clear_results();
    ml_esk_internal_res_i64[0] = res.converged ? 1 : 0;
    ml_esk_internal_res_i64[1] = (int64_t)res.weight;
    ml_esk_internal_res_i64[2] = (int64_t)res.bp_iters_used;
    ml_esk_internal_res_i64[3] = exact_match;
    ml_esk_internal_res_f64[0] = res.log_likelihood_cost;
    ml_esk_internal_res_count = 5;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_i64[0] = res.converged ? 1 : 0;
    ml_esk_internal_res_i64[1] = (int64_t)res.weight;
    ml_esk_internal_res_i64[2] = exact;
    ml_esk_internal_res_count = 3;
    return 0;
}

int32_t ml_esk_magic_state_cultivation(int32_t d_cultivate, double physical_p,
                                       int32_t mc_trials, int64_t seed) {
    moonlab_cultivation_result_t res;
    memset(&res, 0, sizeof(res));
    int rc = moonlab_magic_state_cultivation_estimate(
        (size_t)d_cultivate, physical_p, (size_t)mc_trials, (uint64_t)seed, &res);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = res.survival_probability;
    ml_esk_internal_res_f64[1] = res.logical_t_infidelity;
    ml_esk_internal_res_f64[2] = res.qubit_cycles_per_t_state;
    ml_esk_internal_res_f64[3] = res.factory_15to1_qubit_cycles;
    ml_esk_internal_res_f64[4] = res.spacetime_speedup;
    ml_esk_internal_res_count = 5;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_i64[0] = (int64_t)obs_out;
    ml_esk_internal_res_f64[0] = weight_out;
    ml_esk_internal_res_count = 2;
    return 0;
}

