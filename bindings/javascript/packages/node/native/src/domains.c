#include "napi_helpers.h"
#include "handle_lock.h"
#include "applications/chip_fab_tcad.h"
#include "algorithms/materials/materials_frontier.h"
#include "algorithms/chemistry/chemistry_frontier.h"
#include "algorithms/sciml/qsp_pde_verify.h"
#include "applications/network_hep_bio.h"
#include "algorithms/ml/quantum_ml_substrate.h"
#include "algorithms/mbl/mbl.h"
#include <math.h>

/* =========================================================================
 * D2: TCAD & Multi-Modality Hardware
 * ========================================================================= */

static napi_value napi_tcad_transmon_solve(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double ej = 0, ec = 0, ng = 0;
    uint32_t ncut = 0;
    if (argc < 4 || !ml_get_f64(env, args[0], &ej) || !ml_get_f64(env, args[1], &ec) ||
        !ml_get_f64(env, args[2], &ng) || !ml_get_u32(env, args[3], &ncut)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (ejGhz, ecGhz, ng, nCut)");
        return NULL;
    }
    moonlab_transmon_spectrum_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_tcad_transmon_solve(ej, ec, ng, ncut, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D2", "moonlab_tcad_transmon_solve failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "freq01Ghz", res.freq_01_ghz);
    ml_set_prop_f64(env, obj, "freq12Ghz", res.freq_12_ghz);
    ml_set_prop_f64(env, obj, "anharmonicityGhz", res.anharmonicity_ghz);
    ml_set_prop_f64(env, obj, "chargeDispersionGhz", res.charge_dispersion_ghz);
    ml_set_prop_val(env, obj, "levelsGhz", ml_make_f64_array(env, res.levels_ghz, 6));
    return obj;
}

static napi_value napi_tcad_fluxonium_solve(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double ej = 0, ec = 0, el = 0, phi = 0;
    uint32_t nfock = 0;
    if (argc < 5 || !ml_get_f64(env, args[0], &ej) || !ml_get_f64(env, args[1], &ec) ||
        !ml_get_f64(env, args[2], &el) || !ml_get_f64(env, args[3], &phi) || !ml_get_u32(env, args[4], &nfock)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (ejGhz, ecGhz, elGhz, phiExtRad, nFock)");
        return NULL;
    }
    moonlab_fluxonium_spectrum_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_tcad_fluxonium_solve(ej, ec, el, phi, nfock, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D2", "moonlab_tcad_fluxonium_solve failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "freq01Ghz", res.freq_01_ghz);
    ml_set_prop_f64(env, obj, "freq12Ghz", res.freq_12_ghz);
    ml_set_prop_f64(env, obj, "anharmonicityGhz", res.anharmonicity_ghz);
    ml_set_prop_val(env, obj, "levelsGhz", ml_make_f64_array(env, res.levels_ghz, 6));
    return obj;
}

static napi_value napi_tcad_pyepr_extract(napi_env env, napi_callback_info info) {
    size_t argc = 7;
    napi_value args[7];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double ej = 0, fq = 0, fr = 0, pq = 0, pr = 0, g = 0, kappa = 0;
    if (argc < 7 || !ml_get_f64(env, args[0], &ej) || !ml_get_f64(env, args[1], &fq) ||
        !ml_get_f64(env, args[2], &fr) || !ml_get_f64(env, args[3], &pq) ||
        !ml_get_f64(env, args[4], &pr) || !ml_get_f64(env, args[5], &g) || !ml_get_f64(env, args[6], &kappa)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected 7 numeric pyEPR arguments");
        return NULL;
    }
    moonlab_epr_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_tcad_pyepr_extract(ej, fq, fr, pq, pr, g, kappa, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D2", "moonlab_tcad_pyepr_extract failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "selfKerrQMhz", res.self_kerr_q_mhz);
    ml_set_prop_f64(env, obj, "selfKerrRMhz", res.self_kerr_r_mhz);
    ml_set_prop_f64(env, obj, "crossKerrChiMhz", res.cross_kerr_chi_mhz);
    ml_set_prop_f64(env, obj, "purcellT1Us", res.purcell_t1_us);
    return obj;
}

static napi_value napi_tcad_tls_t1_budget(napi_env env, napi_callback_info info) {
    size_t argc = 10;
    napi_value args[10];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double v[10];
    if (argc < 10) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected 10 numeric TLS T1 budget arguments");
        return NULL;
    }
    for (int i = 0; i < 10; ++i) {
        if (!ml_get_f64(env, args[i], &v[i])) {
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected 10 numeric TLS T1 budget arguments");
            return NULL;
        }
    }
    moonlab_tls_t1_budget_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_tcad_tls_t1_budget(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D2", "moonlab_tcad_tls_t1_budget failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "totalT1Us", res.total_t1_us);
    ml_set_prop_f64(env, obj, "qTotal", res.q_total);
    ml_set_prop_f64(env, obj, "lossMs", res.loss_ms);
    ml_set_prop_f64(env, obj, "lossMa", res.loss_ma);
    ml_set_prop_f64(env, obj, "lossSa", res.loss_sa);
    ml_set_prop_f64(env, obj, "lossBulk", res.loss_bulk);
    ml_set_prop_f64(env, obj, "lossPurcell", res.loss_purcell);
    return obj;
}

static napi_value napi_tcad_fab_yield_mc(napi_env env, napi_callback_info info) {
    size_t argc = 7;
    napi_value args[7];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t nq = 0, mc = 0;
    double tf = 0, anh = 0, jjs = 0, lasiq = 0;
    uint64_t seed = 0;
    if (argc < 7 || !ml_get_u32(env, args[0], &nq) || !ml_get_f64(env, args[1], &tf) ||
        !ml_get_f64(env, args[2], &anh) || !ml_get_f64(env, args[3], &jjs) ||
        !ml_get_f64(env, args[4], &lasiq) || !ml_get_u32(env, args[5], &mc) || !ml_get_u64(env, args[6], &seed)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid tcadFabYieldMc arguments");
        return NULL;
    }
    moonlab_fab_yield_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_tcad_fab_yield_mc(nq, tf, anh, jjs, lasiq, mc, seed, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D2", "moonlab_tcad_fab_yield_mc failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "numQubits", res.num_qubits);
    ml_set_prop_f64(env, obj, "collisionFreeYieldRaw", res.collision_free_yield_raw);
    ml_set_prop_f64(env, obj, "collisionFreeYieldLasiq", res.collision_free_yield_lasiq);
    ml_set_prop_f64(env, obj, "avgCollisionsRaw", res.avg_collisions_raw);
    ml_set_prop_f64(env, obj, "avgCollisionsLasiq", res.avg_collisions_lasiq);
    return obj;
}

static napi_value napi_tcad_sige_valley(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double w = 0, ef = 0, ge = 0;
    uint32_t mc = 0;
    uint64_t seed = 0;
    if (argc < 5 || !ml_get_f64(env, args[0], &w) || !ml_get_f64(env, args[1], &ef) ||
        !ml_get_f64(env, args[2], &ge) || !ml_get_u32(env, args[3], &mc) || !ml_get_u64(env, args[4], &seed)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid tcadSigeValleySplitting arguments");
        return NULL;
    }
    moonlab_sige_valley_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_tcad_sige_valley_splitting(w, ef, ge, mc, seed, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D2", "moonlab_tcad_sige_valley_splitting failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "groundEnergyMev", res.ground_energy_mev);
    ml_set_prop_f64(env, obj, "meanValleySplittingUev", res.mean_valley_splitting_uev);
    ml_set_prop_f64(env, obj, "minValleySplittingUev", res.min_valley_splitting_uev);
    ml_set_prop_f64(env, obj, "maxValleySplittingUev", res.max_valley_splitting_uev);
    return obj;
}

static napi_value napi_hw_rydberg_blockade(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double c6 = 0, rabi = 0, dist = 0, loss = 0;
    if (argc < 4 || !ml_get_f64(env, args[0], &c6) || !ml_get_f64(env, args[1], &rabi) ||
        !ml_get_f64(env, args[2], &dist) || !ml_get_f64(env, args[3], &loss)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid hwRydbergBlockade arguments");
        return NULL;
    }
    moonlab_rydberg_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_hw_rydberg_blockade(c6, rabi, dist, loss, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D2", "moonlab_hw_rydberg_blockade failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "blockadeRadiusUm", res.blockade_radius_um);
    ml_set_prop_f64(env, obj, "vVdwMhz", res.v_vdw_mhz);
    ml_set_prop_bool(env, obj, "blockaded", res.blockaded);
    ml_set_prop_f64(env, obj, "czFidelityEst", res.cz_fidelity_est);
    return obj;
}

static napi_value napi_hw_trapped_ion_ms(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double hr = 0, gt = 0, eta = 0, st = 0;
    if (argc < 4 || !ml_get_f64(env, args[0], &hr) || !ml_get_f64(env, args[1], &gt) ||
        !ml_get_f64(env, args[2], &eta) || !ml_get_f64(env, args[3], &st)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid hwTrappedIonMsGate arguments");
        return NULL;
    }
    moonlab_trapped_ion_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_hw_trapped_ion_ms_gate(hr, gt, eta, st, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D2", "moonlab_hw_trapped_ion_ms_gate failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "motionalHeatingQuanta", res.motional_heating_quanta);
    ml_set_prop_f64(env, obj, "msGateFidelity", res.ms_gate_fidelity);
    return obj;
}

static napi_value napi_photonic_permanent_ryser(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t n = 0;
    double* mat = NULL;
    size_t len = 0;
    if (argc < 2 || !ml_get_u32(env, args[0], &n) ||
        !ml_get_typedarray_bytes(env, args[1], napi_float64_array, (void**)&mat, &len) ||
        n > 16 || len < (size_t)n * n * 2u) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (n <= 16, matFloat64)");
        return NULL;
    }
    double _Complex perm = moonlab_photonic_permanent_ryser(n, (const double _Complex*)mat);
    return ml_make_complex_obj(env, perm);
}

static napi_value napi_photonic_gkp_error(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double sq = 0, loss = 0;
    if (argc < 2 || !ml_get_f64(env, args[0], &sq) || !ml_get_f64(env, args[1], &loss)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (squeezingDb, photonLossProb)");
        return NULL;
    }
    napi_value out = NULL;
    napi_create_double(env, moonlab_photonic_gkp_logical_error(sq, loss), &out);
    return out;
}

/* =========================================================================
 * D3: Materials & Lattice Gauge Theory
 * ========================================================================= */

static napi_value napi_dmft_hubbard_bethe(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double u = 0, t = 0, beta = 0;
    uint32_t nm = 0, mi = 0;
    if (argc < 5 || !ml_get_f64(env, args[0], &u) || !ml_get_f64(env, args[1], &t) ||
        !ml_get_f64(env, args[2], &beta) || !ml_get_u32(env, args[3], &nm) || !ml_get_u32(env, args[4], &mi)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid dmftHubbardBethe arguments");
        return NULL;
    }
    moonlab_dmft_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_dmft_hubbard_bethe(u, t, beta, nm, mi, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D3", "moonlab_dmft_hubbard_bethe failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "hubbardU", res.hubbard_u);
    ml_set_prop_f64(env, obj, "halfBandwidthD", res.half_bandwidth_d);
    ml_set_prop_f64(env, obj, "quasiparticleWeightZ", res.quasiparticle_weight_z);
    ml_set_prop_f64(env, obj, "doubleOccupancy", res.double_occupancy);
    ml_set_prop_f64(env, obj, "spectralDosFermi", res.spectral_dos_fermi);
    ml_set_prop_f64(env, obj, "selfConsistencyErr", res.self_consistency_err);
    ml_set_prop_u64_num(env, obj, "itersUsed", res.iters_used);
    ml_set_prop_bool(env, obj, "isMottInsulator", res.is_mott_insulator);
    return obj;
}

static napi_value napi_wannier90_parse(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Wannier90 hr.dat string required");
        return NULL;
    }
    char* text = ml_get_utf8_alloc(env, args[0], NULL);
    if (!text) return NULL;
    moonlab_wannier90_model_t* m = moonlab_wannier90_parse_hr_dat(text);
    free(text);
    if (!m) {
        napi_throw_error(env, "MOONLAB_ERR_D3", "moonlab_wannier90_parse_hr_dat failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "numWann", m->num_wann);
    ml_set_prop_u64_num(env, obj, "numTerms", m->num_terms);
    napi_value arr = NULL;
    napi_create_array_with_length(env, m->num_terms, &arr);
    for (size_t i = 0; i < m->num_terms; ++i) {
        napi_value item = NULL;
        napi_create_object(env, &item);
        ml_set_prop_i32(env, item, "rx", m->terms[i].rx);
        ml_set_prop_i32(env, item, "ry", m->terms[i].ry);
        ml_set_prop_i32(env, item, "rz", m->terms[i].rz);
        ml_set_prop_u64_num(env, item, "m", m->terms[i].m);
        ml_set_prop_u64_num(env, item, "n", m->terms[i].n);
        ml_set_prop_val(env, item, "hop", ml_make_complex_obj(env, m->terms[i].hop));
        napi_set_element(env, arr, (uint32_t)i, item);
    }
    ml_set_prop_val(env, obj, "terms", arr);
    moonlab_wannier90_free(m);
    return obj;
}

static napi_value napi_materials_flatband_superfluid(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double mass = 0, delta = 0;
    uint32_t nk = 0;
    if (argc < 3 || !ml_get_f64(env, args[0], &mass) || !ml_get_f64(env, args[1], &delta) || !ml_get_u32(env, args[2], &nk)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (massM, pairingDelta, nkGrid)");
        return NULL;
    }
    moonlab_flatband_geom_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_materials_flatband_superfluid(mass, delta, nk, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D3", "moonlab_materials_flatband_superfluid failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "chernNumber", res.chern_number);
    ml_set_prop_f64(env, obj, "integratedMetric", res.integrated_metric);
    ml_set_prop_f64(env, obj, "superfluidWeightGeom", res.superfluid_weight_geom);
    ml_set_prop_f64(env, obj, "topologicalLowerBound", res.topological_lower_bound);
    return obj;
}

static napi_value napi_lgt_schwinger_exact(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t nsites = 0;
    double mass = 0, g = 0, a = 0;
    if (argc < 4 || !ml_get_u32(env, args[0], &nsites) || !ml_get_f64(env, args[1], &mass) ||
        !ml_get_f64(env, args[2], &g) || !ml_get_f64(env, args[3], &a)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (numSites, mass, couplingG, latticeA)");
        return NULL;
    }
    moonlab_schwinger_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_lgt_schwinger_exact(nsites, mass, g, a, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D3", "moonlab_lgt_schwinger_exact failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "numSites", res.num_sites);
    ml_set_prop_f64(env, obj, "groundEnergy", res.ground_energy);
    ml_set_prop_f64(env, obj, "firstExcitedEnergy", res.first_excited_energy);
    ml_set_prop_f64(env, obj, "massGap", res.mass_gap);
    ml_set_prop_f64(env, obj, "chiralCondensate", res.chiral_condensate);
    return obj;
}

static napi_value napi_lgt_sun_plaquette(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t gn = 0;
    double g = 0;
    if (argc < 2 || !ml_get_u32(env, args[0], &gn) || !ml_get_f64(env, args[1], &g)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (gaugeN, couplingG)");
        return NULL;
    }
    double elec = 0, plaq = 0;
    if (moonlab_lgt_sun_plaquette(gn, g, &elec, &plaq) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D3", "moonlab_lgt_sun_plaquette failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "electricEnergy", elec);
    ml_set_prop_f64(env, obj, "plaquetteExp", plaq);
    return obj;
}

/* =========================================================================
 * D4: Frontier Quantum Chemistry
 * ========================================================================= */

static napi_value napi_fcidump_parse(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "FCIDUMP string required");
        return NULL;
    }
    char* text = ml_get_utf8_alloc(env, args[0], NULL);
    if (!text) return NULL;
    moonlab_fcidump_t* f = moonlab_fcidump_parse(text);
    free(text);
    if (!f) {
        napi_throw_error(env, "MOONLAB_ERR_D4", "moonlab_fcidump_parse failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "norb", f->norb);
    ml_set_prop_u64_num(env, obj, "nelec", f->nelec);
    ml_set_prop_i32(env, obj, "ms2", f->ms2);
    ml_set_prop_f64(env, obj, "eCore", f->e_core);
    size_t n2 = f->norb * f->norb;
    ml_set_prop_val(env, obj, "h1", ml_make_f64_array(env, f->h1, n2));
    ml_set_prop_val(env, obj, "h2", ml_make_f64_array(env, f->h2, n2 * n2));
    moonlab_fcidump_free(f);
    return obj;
}

static napi_value napi_chem_sqd_solve(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 3) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (pauliSum, targetNelec, BigUint64Array bitstrings)");
        return NULL;
    }
    const moonlab_pauli_sum_t* H = (const moonlab_pauli_sum_t*)ml_k1_get_psum(env, args[0]);
    if (!H) return NULL;
    uint32_t target_nelec = 0;
    uint64_t* bs = NULL;
    size_t n_samples = 0;
    if (!ml_get_u32(env, args[1], &target_nelec) ||
        !ml_get_typedarray_bytes(env, args[2], napi_biguint64_array, (void**)&bs, &n_samples)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (pauliSum, targetNelec, BigUint64Array bitstrings)");
        return NULL;
    }
    if (H->num_qubits < 1u || H->num_qubits > 64u ||
        (size_t)target_nelec > H->num_qubits || n_samples == 0u) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "SQD requires 1 <= numQubits <= 64, targetNelec <= numQubits, and non-empty bitstrings");
        return NULL;
    }
    moonlab_sqd_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_chem_sqd_solve(H, target_nelec, bs, n_samples, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D4", "moonlab_chem_sqd_solve failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "subspaceDim", res.subspace_dim);
    ml_set_prop_f64(env, obj, "groundEnergy", res.ground_energy);
    ml_set_prop_f64(env, obj, "firstExcitedEnergy", res.first_excited_energy);
    ml_set_prop_u64_num(env, obj, "recoveredConfigs", res.recovered_configs);
    return obj;
}

static napi_value napi_chem_skqd_solve(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 3) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (pauliSum, hfBitstring, krylovDim)");
        return NULL;
    }
    const moonlab_pauli_sum_t* H = (const moonlab_pauli_sum_t*)ml_k1_get_psum(env, args[0]);
    if (!H) return NULL;
    uint64_t hf = 0;
    uint32_t krylov_dim = 0;
    if (!ml_get_u64(env, args[1], &hf) || !ml_get_u32(env, args[2], &krylov_dim)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (pauliSum, hfBitstring, krylovDim)");
        return NULL;
    }
    if (H->num_qubits < 1u || H->num_qubits > 12u || krylov_dim < 1u ||
        hf >= (UINT64_C(1) << H->num_qubits)) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "SKQD requires 1 <= numQubits <= 12, krylovDim >= 1, and hfBitstring < 2^numQubits");
        return NULL;
    }
    double e0 = 0.0;
    if (moonlab_chem_skqd_solve(H, hf, krylov_dim, &e0) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D4", "moonlab_chem_skqd_solve failed");
        return NULL;
    }
    napi_value out = NULL;
    napi_create_double(env, e0, &out);
    return out;
}

typedef struct {
    napi_env env;
    napi_value fn;
    bool failed;
} pes_cb_ctx_t;

static double pes_js_trampoline(double r, void* ctx) {
    pes_cb_ctx_t* c = (pes_cb_ctx_t*)ctx;
    if (c->failed) return 0.0;
    napi_value undef = NULL, arg = NULL, res = NULL;
    napi_get_undefined(c->env, &undef);
    napi_create_double(c->env, r, &arg);
    if (napi_call_function(c->env, undef, c->fn, 1, &arg, &res) != napi_ok) {
        c->failed = true;
        return 0.0;
    }
    double v = 0.0;
    if (!ml_get_f64(c->env, res, &v)) {
        c->failed = true;
        ml_throw_type_if_none(c->env, "MOONLAB_ERR_ARG", "AIMD energyFn callback must return a number");
        return 0.0;
    }
    return v;
}

static napi_value napi_chem_aimd_force(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    napi_valuetype ft = napi_undefined;
    double r = 0.0, dr = 1e-4;
    if (argc < 3 || napi_typeof(env, args[0], &ft) != napi_ok || ft != napi_function ||
        !ml_get_f64(env, args[1], &r) || !ml_get_f64(env, args[2], &dr)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (energyFn, bondR, dr)");
        return NULL;
    }
    pes_cb_ctx_t ctx = { env, args[0], false };
    double force = moonlab_chem_aimd_nuclear_force(pes_js_trampoline, &ctx, r, dr);
    if (ctx.failed) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_D4", "AIMD energyFn callback failed");
        return NULL;
    }
    napi_value out = NULL;
    napi_create_double(env, force, &out);
    return out;
}

static napi_value napi_chem_adapt_select(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 4) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (pauliSum, poolOps, stateVec, gradTol)");
        return NULL;
    }
    const moonlab_pauli_sum_t* H = (const moonlab_pauli_sum_t*)ml_k1_get_psum(env, args[0]);
    if (!H) return NULL;
    double* psi = NULL;
    size_t psi_len = 0;
    double grad_tol = 1e-4;
    bool is_arr = false;
    if (napi_is_array(env, args[1], &is_arr) != napi_ok || !is_arr ||
        !ml_get_typedarray_bytes(env, args[2], napi_float64_array, (void**)&psi, &psi_len) ||
        !ml_get_f64(env, args[3], &grad_tol)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (pauliSum, poolOps, stateVec, gradTol)");
        return NULL;
    }
    if (H->num_qubits < 1u || H->num_qubits > 10u) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "ADAPT-VQE requires 1 <= H.numQubits <= 10");
        return NULL;
    }
    size_t req_psi_len = ((size_t)1u << H->num_qubits) * 2u;
    if (psi_len < req_psi_len) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "stateVec length < 2 * 2^numQubits");
        return NULL;
    }
    uint32_t pool_sz = 0;
    napi_get_array_length(env, args[1], &pool_sz);
    moonlab_pauli_str_t* pool = pool_sz > 0
        ? (moonlab_pauli_str_t*)calloc(pool_sz, sizeof(moonlab_pauli_str_t))
        : NULL;
    if (pool_sz > 0 && !pool) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating ADAPT pool");
        return NULL;
    }
    for (uint32_t i = 0; i < pool_sz; ++i) {
        napi_value item = NULL, qv = NULL, pv = NULL;
        if (napi_get_element(env, args[1], i, &item) != napi_ok ||
            napi_get_named_property(env, item, "qubits", &qv) != napi_ok ||
            napi_get_named_property(env, item, "paulis", &pv) != napi_ok) {
            free(pool);
            ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Invalid pool operator");
            return NULL;
        }
        uint32_t* qs = NULL;
        uint8_t* ps = NULL;
        size_t ql = 0, pl = 0;
        if (!ml_get_typedarray_bytes(env, qv, napi_uint32_array, (void**)&qs, &ql) ||
            !ml_get_typedarray_bytes(env, pv, napi_uint8_array, (void**)&ps, &pl) || ql != pl) {
            free(pool);
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid pool operator");
            return NULL;
        }
        moonlab_pauli_identity(&pool[i]);
        for (size_t k = 0; k < ql; ++k) {
            if (qs[k] >= H->num_qubits || qs[k] >= MOONLAB_PAULI_MAX_QUBITS || ps[k] > 3u) {
                free(pool);
                napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Pool operator qubit or Pauli code out of bounds");
                return NULL;
            }
            /* Canonical 0=I,1=X,2=Y,3=Z -> K1 0=I,1=X,2=Z,3=Y */
            moonlab_pauli_op_t op = MOONLAB_P_I;
            if (ps[k] == 1) op = MOONLAB_P_X;
            else if (ps[k] == 2) op = MOONLAB_P_Y;
            else if (ps[k] == 3) op = MOONLAB_P_Z;
            moonlab_pauli_set(&pool[i], qs[k], op);
        }
    }
    moonlab_adapt_select_t res;
    memset(&res, 0, sizeof(res));
    int rc = moonlab_chem_adapt_select_operator(H, pool, pool_sz, (const double _Complex*)psi, grad_tol, &res);
    free(pool);
    if (rc != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D4", "moonlab_chem_adapt_select_operator failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "bestPoolIdx", res.best_pool_idx);
    ml_set_prop_f64(env, obj, "maxAbsGradient", res.max_abs_gradient);
    ml_set_prop_u64_num(env, obj, "prunedOperators", res.pruned_operators);
    ml_set_prop_bool(env, obj, "converged", res.converged);
    return obj;
}

static napi_value napi_chem_vibronic_holstein(napi_env env, napi_callback_info info) {
    size_t argc = 7;
    napi_value args[7];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double de = 0, vc = 0, om = 0, hr = 0, tend = 0;
    uint32_t nvib = 0, steps = 0;
    if (argc < 7 || !ml_get_f64(env, args[0], &de) || !ml_get_f64(env, args[1], &vc) ||
        !ml_get_f64(env, args[2], &om) || !ml_get_f64(env, args[3], &hr) ||
        !ml_get_u32(env, args[4], &nvib) || !ml_get_f64(env, args[5], &tend) || !ml_get_u32(env, args[6], &steps)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid chemVibronicHolstein arguments");
        return NULL;
    }
    moonlab_vibronic_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_chem_vibronic_holstein(de, vc, om, hr, nvib, tend, steps, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D4", "moonlab_chem_vibronic_holstein failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "finalDonorPop", res.final_donor_pop);
    ml_set_prop_f64(env, obj, "finalAcceptorPop", res.final_acceptor_pop);
    ml_set_prop_f64(env, obj, "meanPhononNumber", res.mean_phonon_number);
    return obj;
}

/* =========================================================================
 * D8: QSP / QSVT / PDE / IQAE / Classical Shadows / GST
 * ========================================================================= */

static napi_value napi_qsp_eval_wx(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double x = 0;
    double* phases = NULL;
    size_t plen = 0;
    if (argc < 2 || !ml_get_f64(env, args[0], &x) ||
        !ml_get_typedarray_bytes(env, args[1], napi_float64_array, (void**)&phases, &plen) || plen < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (x, non-empty Float64Array phases)");
        return NULL;
    }
    double _Complex val = moonlab_qsp_eval_wx(x, phases, plen - 1);
    return ml_make_complex_obj(env, val);
}

static napi_value napi_qsvt_apply_hermitian(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t dim = 0;
    double* A = NULL;
    double* phases = NULL;
    size_t alen = 0, plen = 0;
    size_t d2 = 0;
    if (argc < 3 || !ml_get_u32(env, args[0], &dim) ||
        !ml_get_typedarray_bytes(env, args[1], napi_float64_array, (void**)&A, &alen) ||
        !ml_get_typedarray_bytes(env, args[2], napi_float64_array, (void**)&phases, &plen) ||
        dim < 1 || !ml_mul_size((size_t)dim, (size_t)dim, &d2) || alen < d2 || plen < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid qsvtApplyHermitian arguments");
        return NULL;
    }
    double* out_pa = (double*)calloc(d2, sizeof(double));
    if (!out_pa) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating QSVT output");
        return NULL;
    }
    if (moonlab_qsvt_apply_hermitian(dim, A, phases, plen - 1, out_pa) != 0) {
        free(out_pa);
        napi_throw_error(env, "MOONLAB_ERR_D8", "moonlab_qsvt_apply_hermitian failed");
        return NULL;
    }
    napi_value res = ml_make_f64_array(env, out_pa, d2);
    free(out_pa);
    return res;
}

static napi_value napi_pde_carleman_burgers(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double u0 = 0, nu = 0, alpha = 0, tend = 0;
    uint32_t order = 0;
    if (argc < 5 || !ml_get_f64(env, args[0], &u0) || !ml_get_f64(env, args[1], &nu) ||
        !ml_get_f64(env, args[2], &alpha) || !ml_get_f64(env, args[3], &tend) || !ml_get_u32(env, args[4], &order)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid pdeCarlemanBurgersOde arguments");
        return NULL;
    }
    moonlab_carleman_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_pde_carleman_burgers_ode(u0, nu, alpha, tend, order, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D8", "moonlab_pde_carleman_burgers_ode failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "finalU", res.final_u);
    ml_set_prop_f64(env, obj, "analyticU", res.analytic_u);
    ml_set_prop_f64(env, obj, "absError", res.abs_error);
    ml_set_prop_u64_num(env, obj, "carlemanDim", res.carleman_dim);
    return obj;
}

static napi_value napi_pde_schrodingerisation_heat(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double diff_d = 0, t_end = 0;
    double* u_init = NULL;
    size_t nx = 0;
    if (argc < 3 || !ml_get_f64(env, args[0], &diff_d) || !ml_get_f64(env, args[1], &t_end) ||
        !ml_get_typedarray_bytes(env, args[2], napi_float64_array, (void**)&u_init, &nx) || nx < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (diffD, tEnd, Float64Array uInit (len >= 2))");
        return NULL;
    }
    double* u_out = (double*)calloc(nx, sizeof(double));
    if (!u_out) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating heat PDE output");
        return NULL;
    }
    if (moonlab_pde_schrodingerisation_heat_1d(nx, diff_d, t_end, u_init, u_out) != 0) {
        free(u_out);
        napi_throw_error(env, "MOONLAB_ERR_D8", "moonlab_pde_schrodingerisation_heat_1d failed");
        return NULL;
    }
    napi_value res = ml_make_f64_array(env, u_out, nx);
    free(u_out);
    return res;
}

static napi_value napi_iqae_estimate(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double a = 0, eps = 0, alpha = 0;
    uint64_t seed = 0;
    if (argc < 4 || !ml_get_f64(env, args[0], &a) || !ml_get_f64(env, args[1], &eps) ||
        !ml_get_f64(env, args[2], &alpha) || !ml_get_u64(env, args[3], &seed)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid iqaeEstimate arguments");
        return NULL;
    }
    moonlab_iqae_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_iqae_estimate(a, eps, alpha, seed, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D8", "moonlab_iqae_estimate failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "estimatedAmpSq", res.estimated_amp_sq);
    ml_set_prop_f64(env, obj, "ciLow", res.ci_low);
    ml_set_prop_f64(env, obj, "ciHigh", res.ci_high);
    ml_set_prop_u64_num(env, obj, "totalOracleCalls", res.total_oracle_calls);
    ml_set_prop_u64_num(env, obj, "maxGroverPowerK", res.max_grover_power_k);
    return obj;
}

static napi_value napi_shadows_collect_pauli(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t nq = 0, nsnap = 0;
    double* psi = NULL;
    size_t plen = 0;
    uint64_t seed = 0;
    if (argc < 4 || !ml_get_u32(env, args[0], &nq) ||
        !ml_get_typedarray_bytes(env, args[1], napi_float64_array, (void**)&psi, &plen) ||
        !ml_get_u32(env, args[2], &nsnap) || !ml_get_u64(env, args[3], &seed)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid shadowsCollectPauli args");
        return NULL;
    }
    if (nq < 1 || nq > 10 || nsnap < 1 || plen < ((size_t)1u << nq) * 2u) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "shadowsCollectPauli requires 1 <= numQubits <= 10, numSnapshots >= 1, and psi.length >= 2 * 2^numQubits");
        return NULL;
    }
    moonlab_pauli_shadow_sample_t* samples = (moonlab_pauli_shadow_sample_t*)calloc(
        (size_t)nsnap + 1u, sizeof(moonlab_pauli_shadow_sample_t));
    if (!samples) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating shadow samples");
        return NULL;
    }
    if (moonlab_shadows_collect_pauli(nq, (const double _Complex*)psi, nsnap, seed, samples) != 0) {
        free(samples);
        napi_throw_error(env, "MOONLAB_ERR_D8", "moonlab_shadows_collect_pauli failed");
        return NULL;
    }
    napi_value out = ml_make_u8_array(env, (const uint8_t*)samples, nsnap * sizeof(moonlab_pauli_shadow_sample_t));
    free(samples);
    return out;
}

static napi_value napi_shadows_predict_pauli(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t nq = 0, ngroups = 0;
    uint8_t* samples = NULL;
    uint8_t* pops_in = NULL;
    size_t slen = 0, plen = 0;
    if (argc < 4 || !ml_get_u32(env, args[0], &nq) ||
        !ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&samples, &slen) ||
        !ml_get_u32(env, args[2], &ngroups) ||
        !ml_get_typedarray_bytes(env, args[3], napi_uint8_array, (void**)&pops_in, &plen)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid shadowsPredictPauli args");
        return NULL;
    }
    if (nq < 1 || nq > 16 || plen < nq || (slen % sizeof(moonlab_pauli_shadow_sample_t)) != 0u) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "shadowsPredictPauli requires 1 <= numQubits <= 16, paulis.length >= numQubits, and valid samples buffer");
        return NULL;
    }
    for (uint32_t i = 0; i < nq; ++i) {
        if (pops_in[i] > 3u) {
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Invalid Pauli code in shadowsPredictPauli (expected 0..3)");
            return NULL;
        }
    }
    size_t nsnap = slen / sizeof(moonlab_pauli_shadow_sample_t);
    /* Map canonical 0=I,1=X,2=Y,3=Z -> D8 0=I,1=X,2=Z,3=Y */
    uint8_t* mapped = (uint8_t*)malloc(nq);
    if (!mapped) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating Pauli shadow map");
        return NULL;
    }
    for (uint32_t i = 0; i < nq; ++i) {
        if (pops_in[i] == 2) mapped[i] = 3;
        else if (pops_in[i] == 3) mapped[i] = 2;
        else mapped[i] = pops_in[i];
    }
    double pred = moonlab_shadows_predict_pauli(
        nq, (const moonlab_pauli_shadow_sample_t*)samples, nsnap, ngroups, mapped);
    free(mapped);
    napi_value out = NULL;
    napi_create_double(env, pred, &out);
    return out;
}

static napi_value napi_gst_reconstruct_1q(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double* ua = NULL;
    double* ui = NULL;
    size_t alen = 0, ilen = 0;
    double depol = 0;
    if (argc < 3 ||
        !ml_get_typedarray_bytes(env, args[0], napi_float64_array, (void**)&ua, &alen) ||
        !ml_get_typedarray_bytes(env, args[1], napi_float64_array, (void**)&ui, &ilen) ||
        !ml_get_f64(env, args[2], &depol) || alen < 8 || ilen < 8) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid gstReconstruct1q arguments");
        return NULL;
    }
    moonlab_gst_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_gst_reconstruct_1q((const double _Complex*)ua, (const double _Complex*)ui, depol, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D8", "moonlab_gst_reconstruct_1q failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "ptm", ml_make_f64_array(env, res.ptm, 16));
    ml_set_prop_f64(env, obj, "processFidelity", res.process_fidelity);
    ml_set_prop_f64(env, obj, "diamondEst", res.diamond_est);
    return obj;
}

/* =========================================================================
 * D10: Quantum Networking, HEP & Biology
 * ========================================================================= */

static napi_value napi_net_repeater_chain(napi_env env, napi_callback_info info) {
    size_t argc = 6;
    napi_value args[6];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double dist = 0, att = 0, fid = 0, rate = 0;
    uint32_t nseg = 0;
    bool purif = false;
    if (argc < 6 || !ml_get_f64(env, args[0], &dist) || !ml_get_u32(env, args[1], &nseg) ||
        !ml_get_f64(env, args[2], &att) || !ml_get_f64(env, args[3], &fid) ||
        !ml_get_bool(env, args[4], &purif) || !ml_get_f64(env, args[5], &rate)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid netRepeaterChain arguments");
        return NULL;
    }
    moonlab_repeater_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_net_repeater_chain(dist, nseg, att, fid, purif, rate, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D10", "moonlab_net_repeater_chain failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "rawLinkTransmittance", res.raw_link_transmittance);
    ml_set_prop_f64(env, obj, "bbpsswPurifiedFidelity", res.bbpssw_purified_fidelity);
    ml_set_prop_f64(env, obj, "bbpsswSuccessProb", res.bbpssw_success_prob);
    ml_set_prop_f64(env, obj, "endToEndFidelity", res.end_to_end_fidelity);
    ml_set_prop_f64(env, obj, "entanglementRateHz", res.entanglement_rate_hz);
    return obj;
}

static napi_value napi_net_qkd_rates(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double dist = 0, att = 0, qber = 0, dcp = 0;
    if (argc < 4 || !ml_get_f64(env, args[0], &dist) || !ml_get_f64(env, args[1], &att) ||
        !ml_get_f64(env, args[2], &qber) || !ml_get_f64(env, args[3], &dcp)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid netQkdRates arguments");
        return NULL;
    }
    moonlab_qkd_rates_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_net_qkd_rates(dist, att, qber, dcp, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D10", "moonlab_net_qkd_rates failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "distanceKm", res.distance_km);
    ml_set_prop_f64(env, obj, "transmittanceEta", res.transmittance_eta);
    ml_set_prop_f64(env, obj, "plobRepeaterlessBound", res.plob_repeaterless_bound);
    ml_set_prop_f64(env, obj, "bb84RateBitsPerPulse", res.bb84_rate_bits_per_pulse);
    ml_set_prop_f64(env, obj, "tfQkdRateBitsPerPulse", res.tf_qkd_rate_bits_per_pulse);
    return obj;
}

static napi_value napi_hep_neutrino(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t nn = 0, steps = 0;
    double om = 0, mu = 0, tend = 0;
    if (argc < 5 || !ml_get_u32(env, args[0], &nn) || !ml_get_f64(env, args[1], &om) ||
        !ml_get_f64(env, args[2], &mu) || !ml_get_f64(env, args[3], &tend) || !ml_get_u32(env, args[4], &steps)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid hepNeutrinoOscillations arguments");
        return NULL;
    }
    moonlab_neutrino_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_hep_neutrino_oscillations(nn, om, mu, tend, steps, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D10", "moonlab_hep_neutrino_oscillations failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "numNeutrinos", res.num_neutrinos);
    ml_set_prop_f64(env, obj, "electronSurvivalProb", res.electron_survival_prob);
    ml_set_prop_f64(env, obj, "flavorEntanglementS", res.flavor_entanglement_s);
    return obj;
}

static napi_value napi_hep_syk_otoc(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t nq = 0, steps = 0;
    double j = 0, tend = 0;
    uint64_t seed = 0;
    if (argc < 5 || !ml_get_u32(env, args[0], &nq) || !ml_get_f64(env, args[1], &j) ||
        !ml_get_f64(env, args[2], &tend) || !ml_get_u32(env, args[3], &steps) || !ml_get_u64(env, args[4], &seed)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid hepSykOtoc arguments");
        return NULL;
    }
    moonlab_otoc_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_hep_syk_otoc(nq, j, tend, steps, seed, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D10", "moonlab_hep_syk_otoc failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "otocT0", res.otoc_t0);
    ml_set_prop_f64(env, obj, "otocFinal", res.otoc_final);
    ml_set_prop_f64(env, obj, "scramblingDrop", res.scrambling_drop);
    return obj;
}

static napi_value napi_bio_fmo(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double deph = 0, sink = 0, tend = 0;
    uint32_t steps = 0;
    if (argc < 4 || !ml_get_f64(env, args[0], &deph) || !ml_get_f64(env, args[1], &sink) ||
        !ml_get_f64(env, args[2], &tend) || !ml_get_u32(env, args[3], &steps)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid bioFmo7siteTransfer arguments");
        return NULL;
    }
    moonlab_fmo_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_bio_fmo_7site_transfer(deph, sink, tend, steps, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D10", "moonlab_bio_fmo_7site_transfer failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "site1FinalPop", res.site1_final_pop);
    ml_set_prop_f64(env, obj, "site3TargetPop", res.site3_target_pop);
    ml_set_prop_f64(env, obj, "trappedSinkEfficiency", res.trapped_sink_efficiency);
    return obj;
}

static napi_value napi_bio_quantum_battery(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t ncells = 0;
    double om = 0, g = 0;
    if (argc < 3 || !ml_get_u32(env, args[0], &ncells) || !ml_get_f64(env, args[1], &om) ||
        !ml_get_f64(env, args[2], &g)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid bioQuantumBattery arguments");
        return NULL;
    }
    moonlab_battery_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_bio_quantum_battery(ncells, om, g, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D10", "moonlab_bio_quantum_battery failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "numCells", res.num_cells);
    ml_set_prop_f64(env, obj, "maxStoredEnergy", res.max_stored_energy);
    ml_set_prop_f64(env, obj, "peakChargingPowerCollective", res.peak_charging_power_collective);
    ml_set_prop_f64(env, obj, "peakChargingPowerParallel", res.peak_charging_power_parallel);
    ml_set_prop_f64(env, obj, "quantumPowerAdvantage", res.quantum_power_advantage);
    return obj;
}

/* =========================================================================
 * D11: Quantum ML Substrate
 * ========================================================================= */

static napi_value napi_ml_qnn_forward_backward(napi_env env, napi_callback_info info) {
    size_t argc = 6;
    napi_value args[6];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t bs = 0, nq = 0, depth = 0;
    double* inputs = NULL;
    double* params = NULL;
    double* grad_out = NULL;
    size_t ilen = 0, plen = 0, glen = 0;
    if (argc < 5 || !ml_get_u32(env, args[0], &bs) || !ml_get_u32(env, args[1], &nq) ||
        !ml_get_u32(env, args[2], &depth) ||
        !ml_get_typedarray_bytes(env, args[3], napi_float64_array, (void**)&inputs, &ilen) ||
        !ml_get_typedarray_bytes(env, args[4], napi_float64_array, (void**)&params, &plen)) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Invalid mlQnnForwardBackwardBatch arguments");
        return NULL;
    }
    size_t in_req = 0, dn = 0, p_req = 0;
    if (bs == 0 || nq == 0 || nq > 12u || depth == 0 ||
        !ml_mul_size((size_t)bs, (size_t)nq, &in_req) ||
        !ml_mul_size((size_t)depth, (size_t)nq, &dn) ||
        !ml_mul_size(dn, 2u, &p_req) ||
        ilen < in_req || plen < p_req) {
        napi_throw_range_error(env, "MOONLAB_ERR_RANGE", "QNN batch/qubit/depth or buffer sizes out of bounds");
        return NULL;
    }
    bool compute_grad = false;
    if (argc >= 6 && !ml_is_null_or_undefined(env, args[5])) {
        if (!ml_get_typedarray_bytes(env, args[5], napi_float64_array, (void**)&grad_out, &glen)) {
            ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "gradOut must be a Float64Array");
            return NULL;
        }
        if (glen < in_req) {
            napi_throw_range_error(env, "MOONLAB_ERR_RANGE", "gradOut length smaller than batchSize * numQubits");
            return NULL;
        }
        compute_grad = true;
    }
    double* out_exp = (double*)calloc(in_req, sizeof(double));
    double* out_gi = compute_grad ? (double*)calloc(in_req, sizeof(double)) : NULL;
    double* out_gp = compute_grad ? (double*)calloc(p_req, sizeof(double)) : NULL;
    if (!out_exp || (compute_grad && (!out_gi || !out_gp))) {
        free(out_exp); free(out_gi); free(out_gp);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory in mlQnnForwardBackwardBatch");
        return NULL;
    }

    int rc = moonlab_ml_qnn_forward_backward_batch(
        bs, nq, depth, inputs, params, grad_out, out_exp, out_gi, out_gp);
    if (rc != 0) {
        free(out_exp); free(out_gi); free(out_gp);
        napi_throw_error(env, "MOONLAB_ERR_D11", "moonlab_ml_qnn_forward_backward_batch failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "expectations", ml_make_f64_array(env, out_exp, in_req));
    if (compute_grad) {
        ml_set_prop_val(env, obj, "gradInputs", ml_make_f64_array(env, out_gi, in_req));
        ml_set_prop_val(env, obj, "gradParams", ml_make_f64_array(env, out_gp, p_req));
    }
    free(out_exp); free(out_gi); free(out_gp);
    return obj;
}

static napi_value napi_ml_qnn_hvp(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t nq = 0, depth = 0;
    double* input = NULL;
    double* params = NULL;
    double* vec_v = NULL;
    size_t il = 0, pl = 0, vl = 0;
    if (argc < 5 || !ml_get_u32(env, args[0], &nq) || !ml_get_u32(env, args[1], &depth) ||
        !ml_get_typedarray_bytes(env, args[2], napi_float64_array, (void**)&input, &il) ||
        !ml_get_typedarray_bytes(env, args[3], napi_float64_array, (void**)&params, &pl) ||
        !ml_get_typedarray_bytes(env, args[4], napi_float64_array, (void**)&vec_v, &vl)) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Invalid mlQnnHvp arguments");
        return NULL;
    }
    size_t dn = 0, p_req = 0;
    if (nq == 0 || nq > 12u || depth == 0 ||
        !ml_mul_size((size_t)depth, (size_t)nq, &dn) ||
        !ml_mul_size(dn, 2u, &p_req) ||
        il < nq || pl < p_req || vl < p_req) {
        napi_throw_range_error(env, "MOONLAB_ERR_RANGE", "QNN HVP dimensions or buffer sizes out of bounds");
        return NULL;
    }
    double* out_hvp = (double*)calloc(p_req, sizeof(double));
    if (!out_hvp) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory in mlQnnHvp");
        return NULL;
    }
    if (moonlab_ml_qnn_hvp(nq, depth, input, params, vec_v, out_hvp) != 0) {
        free(out_hvp);
        napi_throw_error(env, "MOONLAB_ERR_D11", "moonlab_ml_qnn_hvp failed");
        return NULL;
    }
    napi_value res = ml_make_f64_array(env, out_hvp, p_req);
    free(out_hvp);
    return res;
}

static napi_value napi_ml_tt_lora_compress(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t dout = 0, din = 0, rank = 0;
    double* w = NULL;
    size_t wl = 0;
    if (argc < 4 || !ml_get_u32(env, args[0], &dout) || !ml_get_u32(env, args[1], &din) ||
        !ml_get_u32(env, args[2], &rank) ||
        !ml_get_typedarray_bytes(env, args[3], napi_float64_array, (void**)&w, &wl)) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Invalid mlTtLoraCompress arguments");
        return NULL;
    }
    size_t w_req = 0, a_sz = 0, b_sz = 0;
    if (dout == 0 || din == 0 || rank == 0 ||
        !ml_mul_size((size_t)dout, (size_t)din, &w_req) ||
        !ml_mul_size((size_t)dout, (size_t)rank, &a_sz) ||
        !ml_mul_size((size_t)rank, (size_t)din, &b_sz) ||
        wl < w_req) {
        napi_throw_range_error(env, "MOONLAB_ERR_RANGE", "TT-LoRA dimensions or weight length out of bounds");
        return NULL;
    }
    double* A = (double*)calloc(a_sz, sizeof(double));
    double* B = (double*)calloc(b_sz, sizeof(double));
    if (!A || !B) {
        free(A); free(B);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory in mlTtLoraCompress");
        return NULL;
    }
    double err = 0.0;
    if (moonlab_ml_tt_lora_compress(dout, din, rank, w, A, B, &err) != 0) {
        free(A); free(B);
        napi_throw_error(env, "MOONLAB_ERR_D11", "moonlab_ml_tt_lora_compress failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "A", ml_make_f64_array(env, A, a_sz));
    ml_set_prop_val(env, obj, "B", ml_make_f64_array(env, B, b_sz));
    ml_set_prop_f64(env, obj, "relFrobErr", err);
    free(A); free(B);
    return obj;
}

static napi_value napi_ml_tt_lora_fb(napi_env env, napi_callback_info info) {
    size_t argc = 8;
    napi_value args[8];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t bs = 0, dout = 0, din = 0, rank = 0;
    double* x = NULL;
    double* A = NULL;
    double* B = NULL;
    double* gy = NULL;
    size_t xl = 0, al = 0, bl = 0, gyl = 0;
    if (argc < 7 || !ml_get_u32(env, args[0], &bs) || !ml_get_u32(env, args[1], &dout) ||
        !ml_get_u32(env, args[2], &din) || !ml_get_u32(env, args[3], &rank) ||
        !ml_get_typedarray_bytes(env, args[4], napi_float64_array, (void**)&x, &xl) ||
        !ml_get_typedarray_bytes(env, args[5], napi_float64_array, (void**)&A, &al) ||
        !ml_get_typedarray_bytes(env, args[6], napi_float64_array, (void**)&B, &bl)) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Invalid mlTtLoraForwardBackward arguments");
        return NULL;
    }
    size_t x_req = 0, a_req = 0, b_req = 0, y_req = 0;
    if (bs == 0 || dout == 0 || din == 0 || rank == 0 ||
        !ml_mul_size((size_t)bs, (size_t)din, &x_req) ||
        !ml_mul_size((size_t)dout, (size_t)rank, &a_req) ||
        !ml_mul_size((size_t)rank, (size_t)din, &b_req) ||
        !ml_mul_size((size_t)bs, (size_t)dout, &y_req) ||
        xl < x_req || al < a_req || bl < b_req) {
        napi_throw_range_error(env, "MOONLAB_ERR_RANGE", "TT-LoRA forward/backward dimensions or buffer sizes out of bounds");
        return NULL;
    }
    bool do_bwd = false;
    if (argc >= 8 && !ml_is_null_or_undefined(env, args[7])) {
        if (!ml_get_typedarray_bytes(env, args[7], napi_float64_array, (void**)&gy, &gyl)) {
            ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "gradY must be a Float64Array");
            return NULL;
        }
        if (gyl < y_req) {
            napi_throw_range_error(env, "MOONLAB_ERR_RANGE", "gradY length smaller than batchSize * dOut");
            return NULL;
        }
        do_bwd = true;
    }
    double* y = (double*)calloc(y_req, sizeof(double));
    double* gx = do_bwd ? (double*)calloc(x_req, sizeof(double)) : NULL;
    double* gA = do_bwd ? (double*)calloc(a_req, sizeof(double)) : NULL;
    double* gB = do_bwd ? (double*)calloc(b_req, sizeof(double)) : NULL;
    if (!y || (do_bwd && (!gx || !gA || !gB))) {
        free(y); free(gx); free(gA); free(gB);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory in mlTtLoraForwardBackward");
        return NULL;
    }
    if (moonlab_ml_tt_lora_forward_backward(bs, dout, din, rank, x, A, B, gy, y, gx, gA, gB) != 0) {
        free(y); free(gx); free(gA); free(gB);
        napi_throw_error(env, "MOONLAB_ERR_D11", "moonlab_ml_tt_lora_forward_backward failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "y", ml_make_f64_array(env, y, y_req));
    if (do_bwd) {
        ml_set_prop_val(env, obj, "gradX", ml_make_f64_array(env, gx, x_req));
        ml_set_prop_val(env, obj, "gradA", ml_make_f64_array(env, gA, a_req));
        ml_set_prop_val(env, obj, "gradB", ml_make_f64_array(env, gB, b_req));
    }
    free(y); free(gx); free(gA); free(gB);
    return obj;
}

typedef struct {
    moonlab_born_machine_t* bm;
    ml_handle_guard_t guard;
} ml_born_wrap_t;

static void ml_born_finalize(napi_env env, void* data, void* hint) {
    (void)env;
    (void)hint;
    ml_born_wrap_t* w = (ml_born_wrap_t*)data;
    if (!w) return;
    if (w->bm && !w->guard.disposed) moonlab_ml_born_free(w->bm);
    free(w);
}

static ml_born_wrap_t* ml_unwrap_born(napi_env env, napi_value v) {
    ml_born_wrap_t* w = NULL;
    if (napi_unwrap(env, v, (void**)&w) != napi_ok || !w) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", "Invalid BornMachine handle");
        return NULL;
    }
    return w;
}

static napi_value napi_born_create(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t nb = 0, bd = 0;
    uint64_t seed = 0;
    if (argc < 3 || !ml_get_u32(env, args[0], &nb) || !ml_get_u32(env, args[1], &bd) || !ml_get_u64(env, args[2], &seed)) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Expected (numBits, bondDim, seed)");
        return NULL;
    }
    moonlab_born_machine_t* bm = moonlab_ml_born_create(nb, bd, seed);
    if (!bm) {
        napi_throw_error(env, "MOONLAB_ERR_D11", "moonlab_ml_born_create failed");
        return NULL;
    }
    ml_born_wrap_t* w = (ml_born_wrap_t*)calloc(1, sizeof(ml_born_wrap_t));
    if (!w) {
        moonlab_ml_born_free(bm);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating BornMachine wrapper");
        return NULL;
    }
    w->bm = bm;
    ml_guard_init(&w->guard);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    napi_wrap(env, obj, w, ml_born_finalize, NULL, NULL);
    return obj;
}

static napi_value napi_born_dispose(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (bornHandle)");
        return NULL;
    }
    ml_born_wrap_t* w = ml_unwrap_born(env, args[0]);
    if (!w) return NULL;
    if (!w->guard.disposed) {
        w->guard.disposed = true;
        moonlab_ml_born_free(w->bm);
        w->bm = NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_born_prob(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (bornHandle, bitstring)");
        return NULL;
    }
    ml_born_wrap_t* w = ml_unwrap_born(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    uint64_t bs = 0;
    if (!ml_get_u64(env, args[1], &bs)) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "bitstring must be a uint64/bigint");
        return NULL;
    }
    napi_value out = NULL;
    napi_create_double(env, moonlab_ml_born_prob(w->bm, bs), &out);
    return out;
}

static napi_value napi_born_sample(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 3) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (bornHandle, numShots, seed)");
        return NULL;
    }
    ml_born_wrap_t* w = ml_unwrap_born(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    uint32_t shots = 0;
    uint64_t seed = 0;
    if (!ml_get_u32(env, args[1], &shots) || !ml_get_u64(env, args[2], &seed)) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Invalid bornSample arguments");
        return NULL;
    }
    uint64_t* out = (uint64_t*)calloc((size_t)shots + 1u, sizeof(uint64_t));
    if (!out) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory in bornSample");
        return NULL;
    }
    if (moonlab_ml_born_sample(w->bm, shots, seed, out) != 0) {
        free(out);
        napi_throw_error(env, "MOONLAB_ERR_D11", "moonlab_ml_born_sample failed");
        return NULL;
    }
    napi_value res = ml_make_u64_bigint_array(env, out, shots);
    free(out);
    return res;
}

static napi_value napi_ml_diagnose_trainability(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t nq = 0, depth = 0, nsamp = 0;
    uint64_t seed = 0;
    if (argc < 4 || !ml_get_u32(env, args[0], &nq) || !ml_get_u32(env, args[1], &depth) ||
        !ml_get_u32(env, args[2], &nsamp) || !ml_get_u64(env, args[3], &seed)) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Expected (numQubits, depth, numSamples, seed)");
        return NULL;
    }
    moonlab_trainability_report_t rep;
    memset(&rep, 0, sizeof(rep));
    if (moonlab_ml_diagnose_trainability(nq, depth, nsamp, seed, &rep) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_D11", "moonlab_ml_diagnose_trainability failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "numQubits", rep.num_qubits);
    ml_set_prop_u64_num(env, obj, "depth", rep.depth);
    ml_set_prop_f64(env, obj, "gradVarianceTheta0", rep.grad_variance_theta0);
    ml_set_prop_f64(env, obj, "gradNormMean", rep.grad_norm_mean);
    ml_set_prop_f64(env, obj, "pqkFeatureVariance", rep.pqk_feature_variance);
    ml_set_prop_f64(env, obj, "estimatedQfiTrace", rep.estimated_qfi_trace);
    ml_set_prop_u32(env, obj, "status", (uint32_t)rep.status);
    return obj;
}

static napi_value napi_ml_pqk(napi_env env, napi_callback_info info) {
    size_t argc = 6;
    napi_value args[6];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t nsamp = 0, nq = 0, depth = 0;
    double* X = NULL;
    double* params = NULL;
    size_t xl = 0, pl = 0;
    double gamma = 1.0;
    if (argc < 6 || !ml_get_u32(env, args[0], &nsamp) || !ml_get_u32(env, args[1], &nq) ||
        !ml_get_u32(env, args[2], &depth) ||
        !ml_get_typedarray_bytes(env, args[3], napi_float64_array, (void**)&X, &xl) ||
        !ml_get_typedarray_bytes(env, args[4], napi_float64_array, (void**)&params, &pl) ||
        !ml_get_f64(env, args[5], &gamma)) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Invalid mlProjectedQuantumKernel arguments");
        return NULL;
    }
    size_t x_req = 0, dn = 0, p_req = 0, k_sz = 0;
    if (nsamp == 0 || nq == 0 || nq > 12u || depth == 0 ||
        !ml_mul_size((size_t)nsamp, (size_t)nq, &x_req) ||
        !ml_mul_size((size_t)depth, (size_t)nq, &dn) ||
        !ml_mul_size(dn, 2u, &p_req) ||
        !ml_mul_size((size_t)nsamp, (size_t)nsamp, &k_sz) ||
        xl < x_req || pl < p_req) {
        napi_throw_range_error(env, "MOONLAB_ERR_RANGE", "PQK dimensions or buffer sizes out of bounds");
        return NULL;
    }
    double* K = (double*)calloc(k_sz, sizeof(double));
    if (!K) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory in mlProjectedQuantumKernel");
        return NULL;
    }
    if (moonlab_ml_projected_quantum_kernel(nsamp, nq, depth, X, params, gamma, K) != 0) {
        free(K);
        napi_throw_error(env, "MOONLAB_ERR_D11", "moonlab_ml_projected_quantum_kernel failed");
        return NULL;
    }
    napi_value res = ml_make_f64_array(env, K, k_sz);
    free(K);
    return res;
}

static napi_value napi_ml_eqnn_forward(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t nq = 0, depth = 0;
    double* x = NULL;
    double* w = NULL;
    size_t xl = 0, wl = 0;
    if (argc < 4 || !ml_get_u32(env, args[0], &nq) || !ml_get_u32(env, args[1], &depth) ||
        !ml_get_typedarray_bytes(env, args[2], napi_float64_array, (void**)&x, &xl) ||
        !ml_get_typedarray_bytes(env, args[3], napi_float64_array, (void**)&w, &wl)) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Invalid mlEqnnForward arguments");
        return NULL;
    }
    size_t w_req = 0;
    if (nq == 0 || nq > 12u || depth == 0 ||
        !ml_mul_size((size_t)depth, 2u, &w_req) ||
        xl < nq || wl < w_req) {
        napi_throw_range_error(env, "MOONLAB_ERR_RANGE", "EQNN dimensions or buffer sizes out of bounds");
        return NULL;
    }
    double* out_z = (double*)calloc(nq, sizeof(double));
    if (!out_z) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory in mlEqnnForward");
        return NULL;
    }
    if (moonlab_ml_eqnn_forward(nq, depth, x, w, out_z) != 0) {
        free(out_z);
        napi_throw_error(env, "MOONLAB_ERR_D11", "moonlab_ml_eqnn_forward failed");
        return NULL;
    }
    napi_value res = ml_make_f64_array(env, out_z, nq);
    free(out_z);
    return res;
}

static napi_value napi_ml_qrc_features(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t nq = 0;
    double* ts = NULL;
    size_t seq_len = 0;
    double coupling = 0;
    uint64_t seed = 0;
    if (argc < 4 || !ml_get_u32(env, args[0], &nq) ||
        !ml_get_typedarray_bytes(env, args[1], napi_float64_array, (void**)&ts, &seq_len) ||
        !ml_get_f64(env, args[2], &coupling) || !ml_get_u64(env, args[3], &seed)) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Invalid mlQrcFeatures arguments");
        return NULL;
    }
    size_t out_sz = 0;
    if (nq == 0 || nq > 10u || seq_len == 0 || !ml_mul_size(seq_len, (size_t)nq, &out_sz)) {
        napi_throw_range_error(env, "MOONLAB_ERR_RANGE", "QRC dimensions or sequence length out of bounds");
        return NULL;
    }
    double* out = (double*)calloc(out_sz, sizeof(double));
    if (!out) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory in mlQrcFeatures");
        return NULL;
    }
    if (moonlab_ml_qrc_features(nq, seq_len, ts, coupling, seed, out) != 0) {
        free(out);
        napi_throw_error(env, "MOONLAB_ERR_D11", "moonlab_ml_qrc_features failed");
        return NULL;
    }
    napi_value res = ml_make_f64_array(env, out, out_sz);
    free(out);
    return res;
}

static napi_value napi_ml_qbm_free_energy(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t nq = 0;
    double beta = 0;
    double* fz = NULL;
    double* fx = NULL;
    double* zz = NULL;
    size_t fzl = 0, fxl = 0, zzl = 0;
    if (argc < 5 || !ml_get_u32(env, args[0], &nq) || !ml_get_f64(env, args[1], &beta) ||
        !ml_get_typedarray_bytes(env, args[2], napi_float64_array, (void**)&fz, &fzl) ||
        !ml_get_typedarray_bytes(env, args[3], napi_float64_array, (void**)&fx, &fxl) ||
        !ml_get_typedarray_bytes(env, args[4], napi_float64_array, (void**)&zz, &zzl)) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Invalid mlQbmFreeEnergy arguments");
        return NULL;
    }
    size_t zz_req = 0;
    if (nq == 0 || nq > 7u || !(beta > 0.0) || (beta * 0.0 != 0.0) ||
        !ml_mul_size((size_t)nq, (size_t)nq, &zz_req) ||
        fzl < nq || fxl < nq || zzl < zz_req) {
        napi_throw_range_error(env, "MOONLAB_ERR_RANGE", "QBM dimensions, beta, or buffer sizes out of bounds");
        return NULL;
    }
    double fe = 0.0;
    double* z_exp = (double*)calloc(nq, sizeof(double));
    if (!z_exp) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory in mlQbmFreeEnergy");
        return NULL;
    }
    if (moonlab_ml_qbm_free_energy(nq, beta, fz, fx, zz, &fe, z_exp) != 0) {
        free(z_exp);
        napi_throw_error(env, "MOONLAB_ERR_D11", "moonlab_ml_qbm_free_energy failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "freeEnergy", fe);
    ml_set_prop_val(env, obj, "zExpectations", ml_make_f64_array(env, z_exp, nq));
    free(z_exp);
    return obj;
}

/* =========================================================================
 * Native-Only MBL (Many-Body Localization) — Synchronous Main Thread Only
 * (src/algorithms/mbl/mbl.c uses global xoshiro_state[4])
 * ========================================================================= */

typedef struct {
    xxz_hamiltonian_t* xxz;
    ml_handle_guard_t guard;
} ml_xxz_wrap_t;

static void ml_xxz_finalize(napi_env env, void* data, void* hint) {
    (void)env;
    (void)hint;
    ml_xxz_wrap_t* w = (ml_xxz_wrap_t*)data;
    if (!w) return;
    if (w->xxz && !w->guard.disposed) xxz_hamiltonian_free(w->xxz);
    free(w);
}

typedef struct {
    sparse_hamiltonian_t* sh;
    ml_handle_guard_t guard;
} ml_sparse_h_wrap_t;

static void ml_sparse_h_finalize(napi_env env, void* data, void* hint) {
    (void)env;
    (void)hint;
    ml_sparse_h_wrap_t* w = (ml_sparse_h_wrap_t*)data;
    if (!w) return;
    if (w->sh && !w->guard.disposed) sparse_hamiltonian_free(w->sh);
    free(w);
}

static napi_value napi_xxz_create(napi_env env, napi_callback_info info) {
    size_t argc = 6;
    napi_value args[6];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t nsites = 0;
    double J = 1.0, delta = 1.0, W = 0.0;
    bool pbc = false;
    uint64_t seed = 0;
    if (argc < 6 || !ml_get_u32(env, args[0], &nsites) || !ml_get_f64(env, args[1], &J) ||
        !ml_get_f64(env, args[2], &delta) || !ml_get_f64(env, args[3], &W) ||
        !ml_get_bool(env, args[4], &pbc) || !ml_get_u64(env, args[5], &seed)) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Expected (numSites, J, delta, W, pbc, seed)");
        return NULL;
    }
    if (nsites < 1 || nsites > 26 || isnan(J) || !isfinite(J) ||
        isnan(delta) || !isfinite(delta) || isnan(W) || !isfinite(W)) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "XXZ requires 1 <= numSites <= 26 and finite J, delta, disorderStrength");
        return NULL;
    }
    xxz_hamiltonian_t* h = xxz_hamiltonian_create(nsites, J, delta, W, pbc, seed);
    if (!h) {
        napi_throw_error(env, "MOONLAB_ERR_MBL", "xxz_hamiltonian_create failed");
        return NULL;
    }
    ml_xxz_wrap_t* w = (ml_xxz_wrap_t*)calloc(1, sizeof(ml_xxz_wrap_t));
    if (!w) {
        xxz_hamiltonian_free(h);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating XXZ handle");
        return NULL;
    }
    w->xxz = h;
    ml_guard_init(&w->guard);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    napi_wrap(env, obj, w, ml_xxz_finalize, NULL, NULL);
    return obj;
}

static napi_value napi_xxz_dispose(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (xxzHandle)");
        return NULL;
    }
    ml_xxz_wrap_t* w = NULL;
    if (napi_unwrap(env, args[0], (void**)&w) != napi_ok || !w) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", "Invalid XXZ handle");
        return NULL;
    }
    if (!w->guard.disposed) {
        w->guard.disposed = true;
        xxz_hamiltonian_free(w->xxz);
        w->xxz = NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_xxz_build_sparse(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (xxzHandle)");
        return NULL;
    }
    ml_xxz_wrap_t* w = NULL;
    if (napi_unwrap(env, args[0], (void**)&w) != napi_ok || !w) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", "Invalid XXZ handle");
        return NULL;
    }
    if (!ml_guard_check_sync_read(env, &w->guard)) {
        return NULL;
    }
    sparse_hamiltonian_t* sh = xxz_build_sparse(w->xxz);
    if (!sh) {
        napi_throw_error(env, "MOONLAB_ERR_MBL", "xxz_build_sparse failed");
        return NULL;
    }
    ml_sparse_h_wrap_t* sw = (ml_sparse_h_wrap_t*)calloc(1, sizeof(ml_sparse_h_wrap_t));
    if (!sw) {
        sparse_hamiltonian_free(sh);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating SparseH handle");
        return NULL;
    }
    sw->sh = sh;
    ml_guard_init(&sw->guard);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    napi_wrap(env, obj, sw, ml_sparse_h_finalize, NULL, NULL);
    return obj;
}

static napi_value napi_sparse_h_dispose(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (sparseHHandle)");
        return NULL;
    }
    ml_sparse_h_wrap_t* w = NULL;
    if (napi_unwrap(env, args[0], (void**)&w) != napi_ok || !w) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", "Invalid SparseH handle");
        return NULL;
    }
    if (!w->guard.disposed) {
        w->guard.disposed = true;
        sparse_hamiltonian_free(w->sh);
        w->sh = NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_sparse_h_diagonalize(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (sparseHHandle)");
        return NULL;
    }
    ml_sparse_h_wrap_t* w = NULL;
    if (napi_unwrap(env, args[0], (void**)&w) != napi_ok || !w) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", "Invalid SparseH handle");
        return NULL;
    }
    if (!ml_guard_check_sync_write(env, &w->guard)) {
        return NULL;
    }
    if (sparse_hamiltonian_diagonalize(w->sh) != QS_SUCCESS) {
        napi_throw_error(env, "MOONLAB_ERR_MBL", "sparse_hamiltonian_diagonalize failed");
        return NULL;
    }
    return ml_make_f64_array(env, w->sh->eigenvalues, w->sh->dim);
}

static napi_value napi_mbl_level_stats(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double* eigs = NULL;
    size_t n = 0;
    double filter = 0.1;
    if (argc < 2 || !ml_get_typedarray_bytes(env, args[0], napi_float64_array, (void**)&eigs, &n) ||
        !ml_get_f64(env, args[1], &filter)) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Expected (eigenvaluesFloat64, filterFraction)");
        return NULL;
    }
    level_statistics_t* st = compute_level_statistics(eigs, (uint32_t)n, filter);
    if (!st) {
        napi_throw_error(env, "MOONLAB_ERR_MBL", "compute_level_statistics failed");
        return NULL;
    }
    int phase = classify_phase_from_levels(st);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u32(env, obj, "numRatios", st->num_ratios);
    ml_set_prop_f64(env, obj, "meanRatio", st->mean_ratio);
    ml_set_prop_f64(env, obj, "stdRatio", st->std_ratio);
    ml_set_prop_f64(env, obj, "poissonDistance", st->poisson_distance);
    ml_set_prop_f64(env, obj, "goeDistance", st->goe_distance);
    ml_set_prop_i32(env, obj, "phase", phase);
    level_statistics_free(st);
    return obj;
}

static napi_value napi_mbl_simulate_imbalance(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 3) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (sparseHHandle, tMax, numSteps)");
        return NULL;
    }
    ml_sparse_h_wrap_t* w = NULL;
    double tmax = 0;
    uint32_t steps = 0;
    if (napi_unwrap(env, args[0], (void**)&w) != napi_ok || !w) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", "Invalid SparseH handle");
        return NULL;
    }
    if (!ml_guard_check_sync_read(env, &w->guard)) {
        return NULL;
    }
    if (!ml_get_f64(env, args[1], &tmax) || !ml_get_u32(env, args[2], &steps)) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Invalid mblSimulateImbalance arguments");
        return NULL;
    }
    if (steps < 2 || isnan(tmax) || !isfinite(tmax) || tmax <= 0.0) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "simulateImbalanceDynamics requires numSteps >= 2 and finite tMax > 0");
        return NULL;
    }
    imbalance_dynamics_t* dyn = simulate_imbalance_dynamics(w->sh, tmax, steps);
    if (!dyn) {
        napi_throw_error(env, "MOONLAB_ERR_MBL", "simulate_imbalance_dynamics failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "times", ml_make_f64_array(env, dyn->times, dyn->num_points));
    ml_set_prop_val(env, obj, "imbalance", ml_make_f64_array(env, dyn->imbalance, dyn->num_points));
    ml_set_prop_f64(env, obj, "initialImbalance", dyn->initial_imbalance);
    ml_set_prop_f64(env, obj, "asymptoticImbalance", dyn->asymptotic_imbalance);
    ml_set_prop_f64(env, obj, "decayRate", dyn->decay_rate);
    ml_set_prop_i32(env, obj, "phase", classify_phase_from_imbalance(dyn, 0.1));
    imbalance_dynamics_free(dyn);
    return obj;
}

static napi_value napi_mbl_simulate_entropy(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 5) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (sparseHHandle, state, subsystem, tMax, numSteps)");
        return NULL;
    }
    ml_sparse_h_wrap_t* w = NULL;
    uint32_t* sub = NULL;
    size_t sub_len = 0;
    double tmax = 0;
    uint32_t steps = 0;
    if (napi_unwrap(env, args[0], (void**)&w) != napi_ok || !w) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", "Invalid SparseH handle");
        return NULL;
    }
    if (!ml_guard_check_sync_read(env, &w->guard)) {
        return NULL;
    }
    if (!ml_get_typedarray_bytes(env, args[2], napi_uint32_array, (void**)&sub, &sub_len) ||
        !ml_get_f64(env, args[3], &tmax) || !ml_get_u32(env, args[4], &steps)) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Invalid mblSimulateEntropy arguments");
        return NULL;
    }
    if (steps < 2 || isnan(tmax) || !isfinite(tmax) || tmax <= 0.0) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "simulateEntropyDynamics requires numSteps >= 2 and finite tMax > 0");
        return NULL;
    }
    quantum_state_t* qs = (quantum_state_t*)ml_dense_get_state(env, args[1], false);
    if (!qs) return NULL;
    if (w->sh->dim != qs->state_dim) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Hamiltonian dimension must match QuantumState dimension");
        return NULL;
    }
    if (sub_len == 0u || sub_len >= qs->num_qubits) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Subsystem must satisfy 0 < subsystem.length < numQubits");
        return NULL;
    }
    uint64_t sub_seen = 0ULL;
    for (size_t k = 0; k < sub_len; ++k) {
        uint32_t q = sub[k];
        if ((size_t)q >= qs->num_qubits) {
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Subsystem qubit index out of bounds (< numQubits)");
            return NULL;
        }
        if (q < 64u) {
            uint64_t bit = UINT64_C(1) << q;
            if (sub_seen & bit) {
                napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Subsystem qubits must be unique");
                return NULL;
            }
            sub_seen |= bit;
        } else {
            for (size_t j = 0; j < k; ++j) {
                if (sub[j] == q) {
                    napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Subsystem qubits must be unique");
                    return NULL;
                }
            }
        }
    }
    entropy_dynamics_t* dyn = simulate_entropy_dynamics(w->sh, qs, sub, (uint32_t)sub_len, tmax, steps);
    if (!dyn) {
        napi_throw_error(env, "MOONLAB_ERR_MBL", "simulate_entropy_dynamics failed");
        return NULL;
    }
    double r2_log = 0, r2_lin = 0;
    int dom = fit_entropy_growth(dyn, &r2_log, &r2_lin);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "times", ml_make_f64_array(env, dyn->times, dyn->num_points));
    ml_set_prop_val(env, obj, "entropies", ml_make_f64_array(env, dyn->entropies, dyn->num_points));
    ml_set_prop_f64(env, obj, "saturationValue", dyn->saturation_value);
    ml_set_prop_f64(env, obj, "growthExponent", dyn->growth_exponent);
    ml_set_prop_f64(env, obj, "logCoefficient", dyn->log_coefficient);
    ml_set_prop_f64(env, obj, "logFitQuality", r2_log);
    ml_set_prop_f64(env, obj, "linearFitQuality", r2_lin);
    ml_set_prop_bool(env, obj, "logarithmicDominates", dom == 1);
    entropy_dynamics_free(dyn);
    return obj;
}

static napi_value napi_mbl_construct_lioms(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (sparseHHandle)");
        return NULL;
    }
    ml_sparse_h_wrap_t* w = NULL;
    if (napi_unwrap(env, args[0], (void**)&w) != napi_ok || !w) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", "Invalid SparseH handle");
        return NULL;
    }
    if (!ml_guard_check_sync_read(env, &w->guard)) {
        return NULL;
    }
    liom_system_t* sys = construct_lioms(w->sh);
    if (!sys) {
        napi_throw_error(env, "MOONLAB_ERR_MBL", "construct_lioms failed");
        return NULL;
    }
    size_t n_lioms = (size_t)sys->num_lioms;
    double* locs = n_lioms > 0 ? (double*)calloc(n_lioms, sizeof(double)) : NULL;
    if (n_lioms > 0 && !locs) {
        liom_system_free(sys);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory in mblConstructLioms");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u32(env, obj, "numLioms", sys->num_lioms);
    ml_set_prop_f64(env, obj, "meanLocLength", sys->mean_loc_length);
    ml_set_prop_f64(env, obj, "maxOverlap", sys->max_overlap);
    for (size_t i = 0; i < n_lioms; ++i) {
        locs[i] = liom_localization_length(sys->lioms[i]);
    }
    ml_set_prop_val(env, obj, "localizationLengths", ml_make_f64_array(env, locs, n_lioms));
    free(locs);
    liom_system_free(sys);
    return obj;
}

static napi_value napi_mbl_prepare_state(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (quantumState, kind, seed?)");
        return NULL;
    }
    quantum_state_t* qs = (quantum_state_t*)ml_dense_get_state(env, args[0], true);
    if (!qs) return NULL;
    uint32_t kind = 0;
    if (!ml_get_u32(env, args[1], &kind)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "kind must be a uint32");
        return NULL;
    }
    if (kind > 2u || qs->num_qubits < 1u || qs->num_qubits > 64u) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "MBL prepare state requires kind in [0, 2] and 1 <= numQubits <= 64");
        return NULL;
    }
    qs_error_t err = QS_ERROR_INVALID_PARAM;
    if (kind == 0) err = prepare_neel_state(qs);
    else if (kind == 1) err = prepare_domain_wall_state(qs);
    else {
        uint64_t seed = 0;
        if (argc >= 3 && !ml_is_null_or_undefined(env, args[2]) && !ml_get_u64(env, args[2], &seed)) {
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "seed must be a uint64/bigint");
            return NULL;
        }
        err = prepare_random_product_state(qs, seed);
    }
    if (err != QS_SUCCESS) {
        napi_throw_error(env, "MOONLAB_ERR_MBL", "MBL prepare state failed");
        return NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_mbl_time_evolve(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 4) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (quantumState, sparseH, time, method)");
        return NULL;
    }
    quantum_state_t* qs = (quantum_state_t*)ml_dense_get_state(env, args[0], true);
    if (!qs) return NULL;
    ml_sparse_h_wrap_t* w = NULL;
    double time = 0;
    uint32_t method = 0;
    if (napi_unwrap(env, args[1], (void**)&w) != napi_ok || !w ||
        !ml_guard_check_sync_read(env, &w->guard) ||
        !ml_get_f64(env, args[2], &time) || !ml_get_u32(env, args[3], &method)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid mblTimeEvolve arguments");
        return NULL;
    }
    if (w->sh->dim != qs->state_dim || method > EVOLUTION_TROTTER || isnan(time) || !isfinite(time)) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "mblTimeEvolve requires matching dimension, finite time, and valid evolution method");
        return NULL;
    }
    if (mbl_time_evolve(qs, w->sh, time, (evolution_method_t)method) != QS_SUCCESS) {
        napi_throw_error(env, "MOONLAB_ERR_MBL", "mbl_time_evolve failed");
        return NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_mbl_observables(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 4) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (quantumState, sparseH, siteI, siteJ)");
        return NULL;
    }
    quantum_state_t* qs = (quantum_state_t*)ml_dense_get_state(env, args[0], false);
    if (!qs) return NULL;
    ml_sparse_h_wrap_t* w = NULL;
    uint32_t site_i = 0, site_j = 0;
    if (napi_unwrap(env, args[1], (void**)&w) != napi_ok || !w ||
        !ml_guard_check_sync_read(env, &w->guard) ||
        !ml_get_u32(env, args[2], &site_i) || !ml_get_u32(env, args[3], &site_j)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid mblObservables arguments");
        return NULL;
    }
    if (w->sh->dim != qs->state_dim ||
        (size_t)site_i >= qs->num_qubits || (size_t)site_j >= qs->num_qubits) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "mblObservables requires matching dimension and siteI, siteJ < numQubits");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "szI", expectation_sz(qs, site_i));
    ml_set_prop_f64(env, obj, "szTotal", expectation_sz_total(qs));
    ml_set_prop_f64(env, obj, "corrSzSz", correlation_sz_sz(qs, site_i, site_j));
    ml_set_prop_f64(env, obj, "corrConnected", correlation_connected(qs, site_i, site_j));
    ml_set_prop_f64(env, obj, "energy", expectation_energy(qs, w->sh));
    ml_set_prop_f64(env, obj, "energyVariance", energy_variance(qs, w->sh));
    return obj;
}

void ml_init_domains(napi_env env, napi_value exports) {
    napi_property_descriptor desc[] = {
        /* D2 */
        { "tcadTransmonSolve", NULL, napi_tcad_transmon_solve, NULL, NULL, NULL, napi_default, NULL },
        { "tcadFluxoniumSolve", NULL, napi_tcad_fluxonium_solve, NULL, NULL, NULL, napi_default, NULL },
        { "tcadPyeprExtract", NULL, napi_tcad_pyepr_extract, NULL, NULL, NULL, napi_default, NULL },
        { "tcadTlsT1Budget", NULL, napi_tcad_tls_t1_budget, NULL, NULL, NULL, napi_default, NULL },
        { "tcadFabYieldMc", NULL, napi_tcad_fab_yield_mc, NULL, NULL, NULL, napi_default, NULL },
        { "tcadSigeValleySplitting", NULL, napi_tcad_sige_valley, NULL, NULL, NULL, napi_default, NULL },
        { "hwRydbergBlockade", NULL, napi_hw_rydberg_blockade, NULL, NULL, NULL, napi_default, NULL },
        { "hwTrappedIonMsGate", NULL, napi_hw_trapped_ion_ms, NULL, NULL, NULL, napi_default, NULL },
        { "photonicPermanentRyser", NULL, napi_photonic_permanent_ryser, NULL, NULL, NULL, napi_default, NULL },
        { "photonicGkpLogicalError", NULL, napi_photonic_gkp_error, NULL, NULL, NULL, napi_default, NULL },
        /* D3 */
        { "dmftHubbardBethe", NULL, napi_dmft_hubbard_bethe, NULL, NULL, NULL, napi_default, NULL },
        { "wannier90ParseHrDat", NULL, napi_wannier90_parse, NULL, NULL, NULL, napi_default, NULL },
        { "materialsFlatbandSuperfluid", NULL, napi_materials_flatband_superfluid, NULL, NULL, NULL, napi_default, NULL },
        { "lgtSchwingerExact", NULL, napi_lgt_schwinger_exact, NULL, NULL, NULL, napi_default, NULL },
        { "lgtSunPlaquette", NULL, napi_lgt_sun_plaquette, NULL, NULL, NULL, napi_default, NULL },
        /* D4 */
        { "fcidumpParse", NULL, napi_fcidump_parse, NULL, NULL, NULL, napi_default, NULL },
        { "chemSqdSolve", NULL, napi_chem_sqd_solve, NULL, NULL, NULL, napi_default, NULL },
        { "chemSkqdSolve", NULL, napi_chem_skqd_solve, NULL, NULL, NULL, napi_default, NULL },
        { "chemAimdNuclearForce", NULL, napi_chem_aimd_force, NULL, NULL, NULL, napi_default, NULL },
        { "chemAdaptSelectOperator", NULL, napi_chem_adapt_select, NULL, NULL, NULL, napi_default, NULL },
        { "chemVibronicHolstein", NULL, napi_chem_vibronic_holstein, NULL, NULL, NULL, napi_default, NULL },
        /* D8 */
        { "qspEvalWx", NULL, napi_qsp_eval_wx, NULL, NULL, NULL, napi_default, NULL },
        { "qsvtApplyHermitian", NULL, napi_qsvt_apply_hermitian, NULL, NULL, NULL, napi_default, NULL },
        { "pdeCarlemanBurgersOde", NULL, napi_pde_carleman_burgers, NULL, NULL, NULL, napi_default, NULL },
        { "pdeSchrodingerisationHeat1d", NULL, napi_pde_schrodingerisation_heat, NULL, NULL, NULL, napi_default, NULL },
        { "iqaeEstimate", NULL, napi_iqae_estimate, NULL, NULL, NULL, napi_default, NULL },
        { "shadowsCollectPauli", NULL, napi_shadows_collect_pauli, NULL, NULL, NULL, napi_default, NULL },
        { "shadowsPredictPauli", NULL, napi_shadows_predict_pauli, NULL, NULL, NULL, napi_default, NULL },
        { "gstReconstruct1q", NULL, napi_gst_reconstruct_1q, NULL, NULL, NULL, napi_default, NULL },
        /* D10 */
        { "netRepeaterChain", NULL, napi_net_repeater_chain, NULL, NULL, NULL, napi_default, NULL },
        { "netQkdRates", NULL, napi_net_qkd_rates, NULL, NULL, NULL, napi_default, NULL },
        { "hepNeutrinoOscillations", NULL, napi_hep_neutrino, NULL, NULL, NULL, napi_default, NULL },
        { "hepSykOtoc", NULL, napi_hep_syk_otoc, NULL, NULL, NULL, napi_default, NULL },
        { "bioFmo7siteTransfer", NULL, napi_bio_fmo, NULL, NULL, NULL, napi_default, NULL },
        { "bioQuantumBattery", NULL, napi_bio_quantum_battery, NULL, NULL, NULL, napi_default, NULL },
        /* D11 */
        { "mlQnnForwardBackwardBatch", NULL, napi_ml_qnn_forward_backward, NULL, NULL, NULL, napi_default, NULL },
        { "mlQnnHvp", NULL, napi_ml_qnn_hvp, NULL, NULL, NULL, napi_default, NULL },
        { "mlTtLoraCompress", NULL, napi_ml_tt_lora_compress, NULL, NULL, NULL, napi_default, NULL },
        { "mlTtLoraForwardBackward", NULL, napi_ml_tt_lora_fb, NULL, NULL, NULL, napi_default, NULL },
        { "bornCreate", NULL, napi_born_create, NULL, NULL, NULL, napi_default, NULL },
        { "bornDispose", NULL, napi_born_dispose, NULL, NULL, NULL, napi_default, NULL },
        { "bornProb", NULL, napi_born_prob, NULL, NULL, NULL, napi_default, NULL },
        { "bornSample", NULL, napi_born_sample, NULL, NULL, NULL, napi_default, NULL },
        { "mlDiagnoseTrainability", NULL, napi_ml_diagnose_trainability, NULL, NULL, NULL, napi_default, NULL },
        { "mlProjectedQuantumKernel", NULL, napi_ml_pqk, NULL, NULL, NULL, napi_default, NULL },
        { "mlEqnnForward", NULL, napi_ml_eqnn_forward, NULL, NULL, NULL, napi_default, NULL },
        { "mlQrcFeatures", NULL, napi_ml_qrc_features, NULL, NULL, NULL, napi_default, NULL },
        { "mlQbmFreeEnergy", NULL, napi_ml_qbm_free_energy, NULL, NULL, NULL, napi_default, NULL },
        /* MBL */
        { "xxzCreate", NULL, napi_xxz_create, NULL, NULL, NULL, napi_default, NULL },
        { "xxzDispose", NULL, napi_xxz_dispose, NULL, NULL, NULL, napi_default, NULL },
        { "xxzBuildSparse", NULL, napi_xxz_build_sparse, NULL, NULL, NULL, napi_default, NULL },
        { "sparseHDispose", NULL, napi_sparse_h_dispose, NULL, NULL, NULL, napi_default, NULL },
        { "sparseHDiagonalize", NULL, napi_sparse_h_diagonalize, NULL, NULL, NULL, napi_default, NULL },
        { "mblLevelStatistics", NULL, napi_mbl_level_stats, NULL, NULL, NULL, napi_default, NULL },
        { "mblSimulateImbalance", NULL, napi_mbl_simulate_imbalance, NULL, NULL, NULL, napi_default, NULL },
        { "mblSimulateEntropy", NULL, napi_mbl_simulate_entropy, NULL, NULL, NULL, napi_default, NULL },
        { "mblConstructLioms", NULL, napi_mbl_construct_lioms, NULL, NULL, NULL, napi_default, NULL },
        { "mblPrepareState", NULL, napi_mbl_prepare_state, NULL, NULL, NULL, napi_default, NULL },
        { "mblTimeEvolve", NULL, napi_mbl_time_evolve, NULL, NULL, NULL, napi_default, NULL },
        { "mblObservables", NULL, napi_mbl_observables, NULL, NULL, NULL, napi_default, NULL },
    };
    napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
}
