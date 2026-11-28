#include "moonlab_eshkol_internal.h"

/* =========================================================================
 * 11. D2–D11 Frontier Domains & Quantum Annealing
 * ========================================================================= */

int32_t ml_esk_tcad_transmon(double e_j_ghz, double e_c_ghz, double n_g, int32_t n_cut) {
    moonlab_transmon_spectrum_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_tcad_transmon_solve(e_j_ghz, e_c_ghz, n_g, (size_t)n_cut, &out);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.freq_01_ghz;
    ml_esk_internal_res_f64[1] = out.freq_12_ghz;
    ml_esk_internal_res_f64[2] = out.anharmonicity_ghz;
    ml_esk_internal_res_f64[3] = out.charge_dispersion_ghz;
    ml_esk_internal_res_count = 4;
    return 0;
}

int32_t ml_esk_tcad_fluxonium(double e_j_ghz, double e_c_ghz, double e_l_ghz,
                              double phi_ext_rad, int32_t n_fock) {
    moonlab_fluxonium_spectrum_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_tcad_fluxonium_solve(e_j_ghz, e_c_ghz, e_l_ghz, phi_ext_rad, (size_t)n_fock, &out);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.freq_01_ghz;
    ml_esk_internal_res_f64[1] = out.freq_12_ghz;
    ml_esk_internal_res_f64[2] = out.anharmonicity_ghz;
    ml_esk_internal_res_count = 3;
    return 0;
}

int32_t ml_esk_tcad_pyepr(double e_j_ghz, double f_q_ghz, double f_r_ghz,
                          double p_q, double p_r, double g_mhz, double kappa_mhz) {
    moonlab_epr_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_tcad_pyepr_extract(e_j_ghz, f_q_ghz, f_r_ghz, p_q, p_r, g_mhz, kappa_mhz, &out);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.self_kerr_q_mhz;
    ml_esk_internal_res_f64[1] = out.self_kerr_r_mhz;
    ml_esk_internal_res_f64[2] = out.cross_kerr_chi_mhz;
    ml_esk_internal_res_f64[3] = out.purcell_t1_us;
    ml_esk_internal_res_count = 4;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.total_t1_us;
    ml_esk_internal_res_f64[1] = out.q_total;
    ml_esk_internal_res_f64[2] = out.loss_ms;
    ml_esk_internal_res_f64[3] = out.loss_ma;
    ml_esk_internal_res_f64[4] = out.loss_sa;
    ml_esk_internal_res_count = 5;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.collision_free_yield_raw;
    ml_esk_internal_res_f64[1] = out.collision_free_yield_lasiq;
    ml_esk_internal_res_f64[2] = out.avg_collisions_raw;
    ml_esk_internal_res_f64[3] = out.avg_collisions_lasiq;
    ml_esk_internal_res_count = 4;
    return 0;
}

int32_t ml_esk_tcad_sige_valley(double well_width_nm, double e_field_mv_m,
                                double ge_interface_width_nm, int32_t mc_realizations, int64_t seed) {
    moonlab_sige_valley_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_tcad_sige_valley_splitting(well_width_nm, e_field_mv_m, ge_interface_width_nm,
                                                (size_t)mc_realizations, (uint64_t)seed, &out);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.ground_energy_mev;
    ml_esk_internal_res_f64[1] = out.mean_valley_splitting_uev;
    ml_esk_internal_res_f64[2] = out.min_valley_splitting_uev;
    ml_esk_internal_res_f64[3] = out.max_valley_splitting_uev;
    ml_esk_internal_res_count = 4;
    return 0;
}

int32_t ml_esk_hw_rydberg(double c6_ghz_um6, double rabi_mhz, double atom_dist_um, double atom_loss_prob) {
    moonlab_rydberg_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_hw_rydberg_blockade(c6_ghz_um6, rabi_mhz, atom_dist_um, atom_loss_prob, &out);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.blockade_radius_um;
    ml_esk_internal_res_f64[1] = out.v_vdw_mhz;
    ml_esk_internal_res_f64[2] = out.cz_fidelity_est;
    ml_esk_internal_res_i64[0] = out.blockaded ? 1 : 0;
    ml_esk_internal_res_count = 4;
    return 0;
}

int32_t ml_esk_hw_trapped_ion(double heating_rate, double gate_time_us,
                              double lamb_dicke_eta, double shuttling_time_us) {
    moonlab_trapped_ion_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_hw_trapped_ion_ms_gate(heating_rate, gate_time_us, lamb_dicke_eta,
                                            shuttling_time_us, &out);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.motional_heating_quanta;
    ml_esk_internal_res_f64[1] = out.ms_gate_fidelity;
    ml_esk_internal_res_count = 2;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.quasiparticle_weight_z;
    ml_esk_internal_res_f64[1] = out.double_occupancy;
    ml_esk_internal_res_f64[2] = out.spectral_dos_fermi;
    ml_esk_internal_res_f64[3] = out.self_consistency_err;
    ml_esk_internal_res_i64[0] = out.is_mott_insulator ? 1 : 0;
    ml_esk_internal_res_i64[1] = (int64_t)out.iters_used;
    ml_esk_internal_res_count = 6;
    return 0;
}

int32_t ml_esk_materials_flatband_superfluid(double mass_m, double pairing_delta, int32_t nk_grid) {
    moonlab_flatband_geom_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_materials_flatband_superfluid(mass_m, pairing_delta, (size_t)nk_grid, &out);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.chern_number;
    ml_esk_internal_res_f64[1] = out.integrated_metric;
    ml_esk_internal_res_f64[2] = out.superfluid_weight_geom;
    ml_esk_internal_res_f64[3] = out.topological_lower_bound;
    ml_esk_internal_res_count = 4;
    return 0;
}

int32_t ml_esk_lgt_schwinger(int32_t num_sites, double mass, double coupling_g, double lattice_a) {
    moonlab_schwinger_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_lgt_schwinger_exact((size_t)num_sites, mass, coupling_g, lattice_a, &out);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.ground_energy;
    ml_esk_internal_res_f64[1] = out.first_excited_energy;
    ml_esk_internal_res_f64[2] = out.mass_gap;
    ml_esk_internal_res_f64[3] = out.chiral_condensate;
    ml_esk_internal_res_count = 4;
    return 0;
}

int32_t ml_esk_lgt_sun_plaquette(int32_t gauge_n, double coupling_g) {
    double e_el = 0.0, plaq = 0.0;
    int rc = moonlab_lgt_sun_plaquette((size_t)gauge_n, coupling_g, &e_el, &plaq);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = e_el;
    ml_esk_internal_res_f64[1] = plaq;
    ml_esk_internal_res_count = 2;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = g[0]; ml_esk_internal_res_f64[1] = g[1]; ml_esk_internal_res_f64[2] = g[2]; ml_esk_internal_res_f64[3] = g[3];
    ml_esk_internal_res_f64[4] = omega;
    ml_esk_internal_res_count = 5;
    return 0;
}

int32_t ml_esk_haldane_curvature_at(double t1, double t2, double phi, double m_stagger,
                                    double kx, double ky) {
    double k[2] = { kx, ky }, g[4] = {0}, omega = 0.0;
    int rc = moonlab_haldane_curvature_at(t1, t2, phi, m_stagger, k, g, &omega);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = g[0]; ml_esk_internal_res_f64[1] = g[1]; ml_esk_internal_res_f64[2] = g[2]; ml_esk_internal_res_f64[3] = g[3];
    ml_esk_internal_res_f64[4] = omega;
    ml_esk_internal_res_count = 5;
    return 0;
}

/* D4: Quantum Chemistry & VQE */
static int64_t store_ham(pauli_hamiltonian_t* ham) {
    if (!ham) return -1;
    int64_t h = ml_esk_internal_alloc_hamiltonian(ham);
    if (h < 0) { pauli_hamiltonian_free(ham); return -1; }
    if (ml_esk_internal_scope_depth > 0) (void)ml_esk_arena_register_hamiltonian(h);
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
    pauli_hamiltonian_t* ham = ml_esk_internal_get_hamiltonian(ham_handle);
    if (!ham || !pauli_str || term_idx < 0) return -1;
    return (int32_t)pauli_hamiltonian_add_term(ham, coeff, pauli_str, (size_t)term_idx);
}

void ml_esk_vqe_hamiltonian_destroy(int64_t h) {
    if (h < 1 || h >= ML_ESK_TABLE_CAP) return;
    if (ml_esk_internal_hamiltonians[h]) { pauli_hamiltonian_free(ml_esk_internal_hamiltonians[h]); ml_esk_internal_hamiltonians[h] = NULL; }
}

int32_t ml_esk_vqe_hamiltonian_num_qubits(int64_t h) {
    pauli_hamiltonian_t* ham = ml_esk_internal_get_hamiltonian(h);
    return ham ? (int32_t)ham->num_qubits : -1;
}

double ml_esk_vqe_exact_energy(int64_t h) {
    pauli_hamiltonian_t* ham = ml_esk_internal_get_hamiltonian(h);
    if (!ham) return ml_nan();
    return vqe_exact_ground_state_energy(ham);
}

static vqe_solver_t* make_hea_solver(pauli_hamiltonian_t* ham, int32_t iters,
                                     vqe_ansatz_t** ansatz_out, vqe_optimizer_t** opt_out) {
    quantum_entropy_ctx_t* ent = ml_esk_internal_ensure_entropy();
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
    pauli_hamiltonian_t* ham = ml_esk_internal_get_hamiltonian(h);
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
    pauli_hamiltonian_t* ham = ml_esk_internal_get_hamiltonian(h);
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
        if (ml_esk_internal_parse_pauli_str_k1(ham->terms[i].pauli_string, &p) == 0) {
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_i64[0] = (int64_t)orig_q;
    ml_esk_internal_res_i64[1] = (int64_t)new_q;
    ml_esk_internal_res_i64[2] = (int64_t)removed;
    ml_esk_internal_res_i64[3] = (int64_t)mask;
    ml_esk_internal_res_count = 4;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.ground_energy;
    ml_esk_internal_res_f64[1] = out.first_excited_energy;
    ml_esk_internal_res_i64[0] = (int64_t)out.subspace_dim;
    ml_esk_internal_res_i64[1] = (int64_t)out.recovered_configs;
    ml_esk_internal_res_count = 4;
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
    ml_esk_internal_parse_pauli_str_k1("XY", &pool[0]);
    ml_esk_internal_parse_pauli_str_k1("YX", &pool[1]);
    ml_esk_internal_parse_pauli_str_k1("ZI", &pool[2]);
    double _Complex psi[4] = { ml_cmplx(0.0, 0.0), ml_cmplx(0.0, 0.0), ml_cmplx(1.0, 0.0), ml_cmplx(0.0, 0.0) };
    moonlab_adapt_select_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_chem_adapt_select_operator(H, pool, 3, psi, grad_tol, &out);
    moonlab_pauli_sum_free(H);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_i64[0] = (int64_t)out.best_pool_idx;
    ml_esk_internal_res_i64[1] = (int64_t)out.pruned_operators;
    ml_esk_internal_res_i64[2] = out.converged ? 1 : 0;
    ml_esk_internal_res_f64[0] = out.max_abs_gradient;
    ml_esk_internal_res_count = 4;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.final_donor_pop;
    ml_esk_internal_res_f64[1] = out.final_acceptor_pop;
    ml_esk_internal_res_f64[2] = out.mean_phonon_number;
    ml_esk_internal_res_count = 3;
    return 0;
}

/* D8: QSP, Quantum PDE, IQAE, Shadows & GST */
int32_t ml_esk_qsp_eval_wx(double x, const double* phases, int32_t degree) {
    if (degree < 0 || (!phases && degree >= 0)) return -1;
    double _Complex p = moonlab_qsp_eval_wx(x, phases, (size_t)degree);
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = creal(p);
    ml_esk_internal_res_f64[1] = cimag(p);
    ml_esk_internal_res_count = 2;
    return 0;
}

int32_t ml_esk_pde_carleman_burgers(double u0, double nu, double alpha,
                                    double t_end, int32_t carleman_order) {
    moonlab_carleman_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_pde_carleman_burgers_ode(u0, nu, alpha, t_end, (size_t)carleman_order, &out);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.final_u;
    ml_esk_internal_res_f64[1] = out.analytic_u;
    ml_esk_internal_res_f64[2] = out.abs_error;
    ml_esk_internal_res_i64[0] = (int64_t)out.carleman_dim;
    ml_esk_internal_res_count = 4;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = u_out[nx / 4];
    ml_esk_internal_res_f64[1] = max_abs;
    ml_esk_internal_res_count = 2;
    return 0;
}

int32_t ml_esk_iqae_estimate(double true_prob_a, double eps_target, double alpha_conf, int64_t seed) {
    moonlab_iqae_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_iqae_estimate(true_prob_a, eps_target, alpha_conf, (uint64_t)seed, &out);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.estimated_amp_sq;
    ml_esk_internal_res_f64[1] = out.ci_low;
    ml_esk_internal_res_f64[2] = out.ci_high;
    ml_esk_internal_res_i64[0] = (int64_t)out.total_oracle_calls;
    ml_esk_internal_res_i64[1] = (int64_t)out.max_grover_power_k;
    ml_esk_internal_res_count = 5;
    return 0;
}

double ml_esk_shadows_predict_z0(int64_t state_handle, int32_t num_snapshots,
                                 int32_t num_groups, int64_t seed) {
    quantum_state_t* s = ml_esk_internal_get_state(state_handle);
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.process_fidelity;
    ml_esk_internal_res_f64[1] = out.diamond_est;
    ml_esk_internal_res_count = 2;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.end_to_end_fidelity;
    ml_esk_internal_res_f64[1] = out.entanglement_rate_hz;
    ml_esk_internal_res_f64[2] = out.bbpssw_purified_fidelity;
    ml_esk_internal_res_f64[3] = out.raw_link_transmittance;
    ml_esk_internal_res_count = 4;
    return 0;
}

int32_t ml_esk_net_qkd_rates(double distance_km, double fiber_att_db_per_km,
                             double qber, double dark_count_prob) {
    moonlab_qkd_rates_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_net_qkd_rates(distance_km, fiber_att_db_per_km, qber, dark_count_prob, &out);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.transmittance_eta;
    ml_esk_internal_res_f64[1] = out.plob_repeaterless_bound;
    ml_esk_internal_res_f64[2] = out.bb84_rate_bits_per_pulse;
    ml_esk_internal_res_f64[3] = out.tf_qkd_rate_bits_per_pulse;
    ml_esk_internal_res_count = 4;
    return 0;
}

int32_t ml_esk_hep_neutrino(int32_t num_neutrinos, double omega_vac,
                            double mu_coupling, double t_end, int32_t steps) {
    moonlab_neutrino_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_hep_neutrino_oscillations((size_t)num_neutrinos, omega_vac, mu_coupling,
                                               t_end, (size_t)steps, &out);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.electron_survival_prob;
    ml_esk_internal_res_f64[1] = out.flavor_entanglement_s;
    ml_esk_internal_res_count = 2;
    return 0;
}

int32_t ml_esk_hep_syk_otoc(int32_t num_qubits, double coupling_j,
                            double t_end, int32_t steps, int64_t seed) {
    moonlab_otoc_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_hep_syk_otoc((size_t)num_qubits, coupling_j, t_end,
                                  (size_t)steps, (uint64_t)seed, &out);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.otoc_t0;
    ml_esk_internal_res_f64[1] = out.otoc_final;
    ml_esk_internal_res_f64[2] = out.scrambling_drop;
    ml_esk_internal_res_count = 3;
    return 0;
}

int32_t ml_esk_bio_fmo_7site(double dephasing_rate, double sink_rate, double t_end_ps, int32_t steps) {
    moonlab_fmo_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_bio_fmo_7site_transfer(dephasing_rate, sink_rate, t_end_ps, (size_t)steps, &out);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.site1_final_pop;
    ml_esk_internal_res_f64[1] = out.site3_target_pop;
    ml_esk_internal_res_f64[2] = out.trapped_sink_efficiency;
    ml_esk_internal_res_count = 3;
    return 0;
}

int32_t ml_esk_bio_quantum_battery(int32_t num_cells, double omega_0, double drive_g) {
    moonlab_battery_result_t out;
    memset(&out, 0, sizeof(out));
    int rc = moonlab_bio_quantum_battery((size_t)num_cells, omega_0, drive_g, &out);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = out.max_stored_energy;
    ml_esk_internal_res_f64[1] = out.peak_charging_power_collective;
    ml_esk_internal_res_f64[2] = out.peak_charging_power_parallel;
    ml_esk_internal_res_f64[3] = out.quantum_power_advantage;
    ml_esk_internal_res_count = 4;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = sum.best_energy;
    ml_esk_internal_res_f64[1] = sum.ground_energy;
    ml_esk_internal_res_f64[2] = sum.expected_energy;
    ml_esk_internal_res_f64[3] = sum.success_probability;
    ml_esk_internal_res_i64[0] = (int64_t)sum.best_bitstring;
    ml_esk_internal_res_i64[1] = (int64_t)sum.ground_bitstring;
    ml_esk_internal_res_count = 6;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = rep.grad_variance_theta0;
    ml_esk_internal_res_f64[1] = rep.grad_norm_mean;
    ml_esk_internal_res_f64[2] = rep.pqk_feature_variance;
    ml_esk_internal_res_f64[3] = rep.estimated_qfi_trace;
    ml_esk_internal_res_i64[0] = (int64_t)rep.status;
    ml_esk_internal_res_count = 5;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = err;
    ml_esk_internal_res_i64[0] = (int64_t)(d_out * d_in);
    ml_esk_internal_res_i64[1] = (int64_t)(d_out * rank + rank * d_in);
    ml_esk_internal_res_count = 3;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = p0;
    ml_esk_internal_res_f64[1] = mean_hamming;
    ml_esk_internal_res_count = 2;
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
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = fe;
    ml_esk_internal_res_f64[1] = z_exp[0];
    ml_esk_internal_res_count = 2;
    return 0;
}

/* =========================================================================
 * 12. Forward + Reverse-Mode VJP & Eshkol AD_NODE_CUSTOM Bridge
 * ========================================================================= */

int64_t ml_esk_diff_circuit_create(int32_t num_qubits) {
    if (num_qubits <= 0 || num_qubits > 32) return -1;
    moonlab_diff_circuit_t* c = moonlab_diff_circuit_create((uint32_t)num_qubits);
    if (!c) return -1;
    int64_t h = ml_esk_internal_alloc_diff_circuit(c);
    if (h < 0) { moonlab_diff_circuit_free(c); return -1; }
    if (ml_esk_internal_scope_depth > 0) (void)ml_esk_arena_register_diff_circuit(h);
    return h;
}

void ml_esk_diff_circuit_destroy(int64_t h) {
    if (h < 1 || h >= ML_ESK_TABLE_CAP) return;
    if (ml_esk_internal_diff_circuits[h]) { moonlab_diff_circuit_free(ml_esk_internal_diff_circuits[h]); ml_esk_internal_diff_circuits[h] = NULL; }
}

int32_t ml_esk_diff_circuit_num_params(int64_t h) {
    moonlab_diff_circuit_t* c = ml_esk_internal_get_diff_circuit(h);
    return c ? (int32_t)moonlab_diff_num_parameters(c) : -1;
}

int32_t ml_esk_diff_circuit_h(int64_t h, int32_t q) {
    moonlab_diff_circuit_t* c = ml_esk_internal_get_diff_circuit(h); return c ? (int32_t)moonlab_diff_h(c, (int)q) : -1;
}
int32_t ml_esk_diff_circuit_cnot(int64_t h, int32_t ctrl, int32_t targ) {
    moonlab_diff_circuit_t* c = ml_esk_internal_get_diff_circuit(h); return c ? (int32_t)moonlab_diff_cnot(c, (int)ctrl, (int)targ) : -1;
}
int32_t ml_esk_diff_circuit_rx(int64_t h, int32_t q, double th) {
    moonlab_diff_circuit_t* c = ml_esk_internal_get_diff_circuit(h); return c ? (int32_t)moonlab_diff_rx(c, (int)q, th) : -1;
}
int32_t ml_esk_diff_circuit_ry(int64_t h, int32_t q, double th) {
    moonlab_diff_circuit_t* c = ml_esk_internal_get_diff_circuit(h); return c ? (int32_t)moonlab_diff_ry(c, (int)q, th) : -1;
}
int32_t ml_esk_diff_circuit_rz(int64_t h, int32_t q, double th) {
    moonlab_diff_circuit_t* c = ml_esk_internal_get_diff_circuit(h); return c ? (int32_t)moonlab_diff_rz(c, (int)q, th) : -1;
}

int32_t ml_esk_vjp_circuit(int64_t diff_circuit_handle,
                           const double* params, int32_t n_params,
                           int32_t obs_pauli, int32_t obs_qubit,
                           double upstream_cotangent,
                           double* out_value, double* out_grad) {
    moonlab_diff_circuit_t* c = ml_esk_internal_get_diff_circuit(diff_circuit_handle);
    if (!c || !params || !out_value || !out_grad) {
        ml_esk_internal_set_error("ml_esk_vjp_circuit: invalid arguments");
        return -1;
    }
    size_t expected = moonlab_diff_num_parameters(c);
    if ((size_t)n_params != expected) {
        ml_esk_internal_set_error("ml_esk_vjp_circuit: parameter count mismatch");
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
    pauli_hamiltonian_t* ham = ml_esk_internal_get_hamiltonian(ham_handle);
    if (!ham || !params || !out_energy || !out_grad || n_params <= 0) {
        ml_esk_internal_set_error("ml_esk_vjp_vqe: invalid arguments");
        return -1;
    }
    vqe_ansatz_t* a = NULL; vqe_optimizer_t* o = NULL;
    vqe_solver_t* s = make_hea_solver(ham, 1, &a, &o);
    if (!s) return -2;
    int rc = 0;
    if ((size_t)n_params != a->num_parameters) {
        ml_esk_internal_set_error("ml_esk_vjp_vqe: parameter count mismatch");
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
        ml_esk_internal_set_error("ml_esk_vjp_qnn: invalid arguments");
        return -1;
    }
    return (int32_t)moonlab_ml_qnn_forward_backward_batch(
        (size_t)batch_size, (size_t)num_qubits, (size_t)depth,
        inputs, params, upstream_grad_out,
        out_expectations, out_grad_inputs, out_grad_params);
}

int32_t ml_esk_vjp_param_reset(int32_t n_params) {
    if (n_params < 0 || n_params > ML_ESK_VJP_MAX_PARAMS) return -1;
    ml_esk_internal_vjp_n_params = n_params;
    memset(ml_esk_internal_vjp_params, 0, sizeof(ml_esk_internal_vjp_params));
    memset(ml_esk_internal_vjp_grads, 0, sizeof(ml_esk_internal_vjp_grads));
    return 0;
}

int32_t ml_esk_vjp_param_set(int32_t idx, double val) {
    if (idx < 0 || idx >= ml_esk_internal_vjp_n_params) return -1;
    ml_esk_internal_vjp_params[idx] = val;
    return 0;
}

double ml_esk_vjp_grad_get(int32_t idx) {
    if (idx < 0 || idx >= ml_esk_internal_vjp_n_params) return ml_nan();
    return ml_esk_internal_vjp_grads[idx];
}

int32_t ml_esk_vjp_circuit_staged(int64_t diff_circuit_handle, int32_t obs_pauli,
                                  int32_t obs_qubit, double upstream_cotangent) {
    double val = 0.0;
    int32_t rc = ml_esk_vjp_circuit(diff_circuit_handle, ml_esk_internal_vjp_params, ml_esk_internal_vjp_n_params,
                                    obs_pauli, obs_qubit, upstream_cotangent, &val, ml_esk_internal_vjp_grads);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = val;
    ml_esk_internal_res_count = 1;
    return 0;
}

int32_t ml_esk_vjp_vqe_staged(int64_t ham_handle, double upstream_cotangent) {
    double e = 0.0;
    int32_t rc = ml_esk_vjp_vqe(ham_handle, ml_esk_internal_vjp_params, ml_esk_internal_vjp_n_params,
                                upstream_cotangent, &e, ml_esk_internal_vjp_grads);
    if (rc != 0) return rc;
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = e;
    ml_esk_internal_res_count = 1;
    return 0;
}

int32_t ml_esk_vjp_qnn_staged(int32_t num_qubits, int32_t depth,
                              double x0, double upstream_cotangent) {
    if (num_qubits <= 0 || num_qubits > 16 || depth <= 0 ||
        ml_esk_internal_vjp_n_params != depth * num_qubits * 2) return -1;
    double x[16], grad_out[16], out_exp[16], grad_in[16];
    for (int i = 0; i < num_qubits; ++i) {
        x[i] = x0 + 0.1 * (double)i;
        grad_out[i] = upstream_cotangent;
    }
    int32_t rc = ml_esk_vjp_qnn(1, num_qubits, depth, x, ml_esk_internal_vjp_params, grad_out,
                                out_exp, grad_in, ml_esk_internal_vjp_grads);
    if (rc != 0) return rc;
    double sum_exp = 0.0;
    for (int i = 0; i < num_qubits; ++i) sum_exp += out_exp[i];
    ml_esk_internal_clear_results();
    ml_esk_internal_res_f64[0] = sum_exp;
    ml_esk_internal_res_f64[1] = grad_in[0];
    ml_esk_internal_res_count = 2;
    return 0;
}

double ml_esk_vqe_energy_staged(int64_t ham_handle) {
    if (ml_esk_internal_vjp_n_params <= 0) return ml_nan();
    return ml_esk_vqe_energy(ham_handle, ml_esk_internal_vjp_params, ml_esk_internal_vjp_n_params);
}

int32_t ml_esk_qsp_eval_wx_staged(double x, int32_t degree) {
    if (degree < 0 || degree + 1 > ml_esk_internal_vjp_n_params) return -1;
    return ml_esk_qsp_eval_wx(x, ml_esk_internal_vjp_params, degree);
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
    pauli_hamiltonian_t* ham = ml_esk_internal_get_hamiltonian(ham_handle);
    if (!ham || ml_esk_internal_vjp_n_params <= 0) return -1;
    vqe_ansatz_t* a = NULL; vqe_optimizer_t* o = NULL;
    vqe_solver_t* s = make_hea_solver(ham, 1, &a, &o);
    if (!s) return -1;
    int rc = 0;
    if ((size_t)ml_esk_internal_vjp_n_params != a->num_parameters) {
        rc = -2;
    } else {
        double grad[ML_ESK_VJP_MAX_PARAMS];
        double energy = vqe_compute_energy(s, ml_esk_internal_vjp_params);
        rc = moonlab_vqe_gradient(s, ml_esk_internal_vjp_params, grad, (size_t)ml_esk_internal_vjp_n_params);
        if (rc == 0) {
            rc = moonlab_vqe_natural_gradient(s, ml_esk_internal_vjp_params, grad, regularization,
                                              ml_esk_internal_vjp_grads, (size_t)ml_esk_internal_vjp_n_params);
        }
        ml_esk_internal_clear_results();
        ml_esk_internal_res_f64[0] = energy;
        ml_esk_internal_res_count = 1;
    }
    vqe_solver_free(s); vqe_optimizer_free(o); vqe_ansatz_free(a);
    return (int32_t)rc;
}
