#define _POSIX_C_SOURCE 200809L
#include "e2e_common.h"

#include "applications/moonlab_export.h"
#include "applications/qrng_di.h"
#include "algorithms/ml/quantum_ml_substrate.h"
#include "backends/clifford/clifford.h"
#include "backends/clifford/pauli_frame.h"
#include "backends/nondense/state_backend.h"
#include "qec/mwpm_decoder.h"
#include "qec/stim_dem.h"
#include "quantum/gates.h"
#include "quantum/measurement.h"
#include "quantum/state.h"

#if MOONLAB_E2E_HAS_FRONTIER_SYMBOLS
#include "algorithms/chemistry/chemistry_frontier.h"
#include "algorithms/dynamics/open_systems.h"
#include "algorithms/materials/materials_frontier.h"
#include "algorithms/sciml/qsp_pde_verify.h"
#include "algorithms/tensor_network/tn_frontier.h"
#include "applications/chip_fab_tcad.h"
#include "applications/network_hep_bio.h"
#include "core/pauli_sparse.h"
#include "crypto/pqc_suite.h"
#include "ir/circuit_ir.h"
#include "qec/qldpc_decoders.h"
#endif

#include <complex.h>
#include <float.h>
#include <stdint.h>

static int test_t1_f10_02_dense_and_k0(char* detail, size_t cap) {
    /* Dense 4-qubit GHZ state */
    quantum_state_t qs;
    E2E_CHECK(quantum_state_init(&qs, 4) == QS_SUCCESS, detail, cap, "quantum_state_init failed");
    E2E_CHECK(gate_hadamard(&qs, 0) == QS_SUCCESS, detail, cap, "gate_hadamard failed");
    for (int i = 1; i < 4; ++i) {
        E2E_CHECK(gate_cnot(&qs, 0, i) == QS_SUCCESS, detail, cap, "gate_cnot failed");
    }
    E2E_CHECK(quantum_state_is_normalized(&qs, 1e-12) == 1, detail, cap, "dense GHZ not normalized");
    double zz_dense = measurement_correlation_zz(&qs, 0, 3);
    double p0 = quantum_state_get_probability(&qs, 0);
    double p15 = quantum_state_get_probability(&qs, 15);
    quantum_state_free(&qs);
    E2E_CHECK(fabs(zz_dense - 1.0) < 1e-12 && fabs(p0 - 0.5) < 1e-12 && fabs(p15 - 0.5) < 1e-12,
              detail, cap, "dense GHZ mismatch zz=%g p0=%g p15=%g", zz_dense, p0, p15);

    /* K0 5 representations: SPARSE, LIMDD, COMPRESSED, ADAPTIVE (4q GHZ) + SYMMETRY_SECTOR (3q 1-particle W-sector) */
    moonlab_nd_config_t cfg;
    moonlab_nd_config_default(&cfg);

    static const moonlab_state_rep_t reps[4] = {
        MOONLAB_STATE_REP_SPARSE,
        MOONLAB_STATE_REP_LIMDD,
        MOONLAB_STATE_REP_COMPRESSED,
        MOONLAB_STATE_REP_ADAPTIVE
    };
    for (size_t r = 0; r < 4; ++r) {
        moonlab_nd_state_t* nd = moonlab_nd_state_create(4, reps[r], &cfg);
        E2E_CHECK(nd != NULL, detail, cap, "nd_state_create rep=%d failed", (int)reps[r]);
        E2E_CHECK(moonlab_nd_apply_h(nd, 0) == MOONLAB_ND_OK, detail, cap, "nd H failed");
        E2E_CHECK(moonlab_nd_apply_cnot(nd, 0, 1) == MOONLAB_ND_OK, detail, cap, "nd CNOT(0,1) failed");
        E2E_CHECK(moonlab_nd_apply_cnot(nd, 0, 2) == MOONLAB_ND_OK, detail, cap, "nd CNOT(0,2) failed");
        E2E_CHECK(moonlab_nd_apply_cnot(nd, 0, 3) == MOONLAB_ND_OK, detail, cap, "nd CNOT(0,3) failed");
        double nsq = 0.0, zz = 0.0;
        moonlab_nd_pauli_t ops[2] = {MOONLAB_ND_PAULI_Z, MOONLAB_ND_PAULI_Z};
        size_t qs_idx[2] = {0, 3};
        E2E_CHECK(moonlab_nd_norm_sq(nd, &nsq) == MOONLAB_ND_OK, detail, cap, "nd norm_sq failed");
        E2E_CHECK(moonlab_nd_expectation_pauli(nd, ops, qs_idx, 2, &zz) == MOONLAB_ND_OK,
                  detail, cap, "nd expectation failed");
        moonlab_nd_state_free(nd);
        E2E_CHECK(fabs(nsq - 1.0) < 1e-10 && fabs(zz - 1.0) < 1e-10,
                  detail, cap, "K0 rep=%d nsq=%g zz=%g", (int)reps[r], nsq, zz);
    }

    /* SYMMETRY_SECTOR: 3 qubits, 1 particle -> <Z_0> + <Z_1> + <Z_2> == 3 - 2*1 = 1.0 */
    moonlab_nd_state_t* sec = moonlab_nd_state_create_sector(3, 1, false, 0, 0, &cfg);
    E2E_CHECK(sec != NULL, detail, cap, "nd_state_create_sector failed");
    E2E_CHECK(moonlab_nd_apply_givens(sec, 0, 1, 0.7) == MOONLAB_ND_OK, detail, cap, "nd givens(0,1) failed");
    E2E_CHECK(moonlab_nd_apply_givens(sec, 1, 2, 0.5) == MOONLAB_ND_OK, detail, cap, "nd givens(1,2) failed");
    double sec_nsq = 0.0, sum_z = 0.0;
    E2E_CHECK(moonlab_nd_norm_sq(sec, &sec_nsq) == MOONLAB_ND_OK, detail, cap, "sec norm_sq failed");
    for (size_t q = 0; q < 3; ++q) {
        moonlab_nd_pauli_t zop = MOONLAB_ND_PAULI_Z;
        double zval = 0.0;
        E2E_CHECK(moonlab_nd_expectation_pauli(sec, &zop, &q, 1, &zval) == MOONLAB_ND_OK,
                  detail, cap, "sec Z expectation failed");
        sum_z += zval;
    }
    moonlab_nd_state_free(sec);
    E2E_CHECK(fabs(sec_nsq - 1.0) < 1e-12 && fabs(sum_z - 1.0) < 1e-12,
              detail, cap, "SYMMETRY_SECTOR mismatch nsq=%g sum_z=%g", sec_nsq, sum_z);

    e2e_set_detail(detail, cap, "Dense + 5 K0 backends (SPARSE,LIMDD,COMPRESSED,ADAPTIVE,SECTOR) verified");
    return E2E_RC_PASS;
}

static double qtci_sin_fn(double x, void* ctx) {
    (void)ctx;
    return sin(x);
}

static int test_t1_f10_03_k1_k2_k3(char* detail, size_t cap) {
#if !MOONLAB_E2E_HAS_FRONTIER_SYMBOLS
    e2e_set_detail(detail, cap, "frontier K1/K2/K3 symbols not exported in this library build");
    return E2E_RC_UNSUPPORTED;
#else
    /* K1: 2D TFIM quench via SPD */
    moonlab_pauli_str_t obs;
    moonlab_pauli_identity(&obs);
    moonlab_pauli_set(&obs, 4, MOONLAB_P_Z);
    moonlab_spd_config_t spd_cfg;
    moonlab_spd_config_default(&spd_cfg);
    spd_cfg.max_terms = 4096;
    double exp_z = 0.0, trunc_b = -1.0;
    size_t final_terms = 0;
    int rc = moonlab_spd_tfim_2d_quench(3, 3, 1.0, 1.0, 0.05, 4, 0.0, &obs, &spd_cfg,
                                        &exp_z, &trunc_b, &final_terms);
    E2E_CHECK(rc == 0 && trunc_b >= 0.0 && final_terms > 0 && isfinite(exp_z),
              detail, cap, "SPD quench failed rc=%d trunc=%g terms=%zu exp=%g", rc, trunc_b, final_terms, exp_z);

    /* K2: DMRG + QTCI sin(x) integral over [0, pi] == 2.0 */
    double e_dmrg = moonlab_dmrg_tfim_energy(6, 1.0, 16, 6);
    E2E_CHECK(e_dmrg != DBL_MAX && e_dmrg < -7.0, detail, cap, "DMRG TFIM invalid e=%g", e_dmrg);

    moonlab_qtci_t* q = moonlab_qtci_build(qtci_sin_fn, NULL, 0.0, M_PI, 12, 16, 1e-8);
    E2E_CHECK(q != NULL, detail, cap, "qtci_build failed");
    double integral = moonlab_qtci_integrate(q);
    moonlab_qtci_free(q);
    E2E_CHECK(fabs(integral - 2.0) < 1e-5, detail, cap, "QTCI int(sin,0,pi)=%g != 2.0", integral);

    /* K3: QFI of pure |+> under G = Z/2 equals 4 * Var(Z/2) = 1.0 */
    double _Complex rho[4] = {
        0.5 + 0.0 * I, 0.5 + 0.0 * I,
        0.5 + 0.0 * I, 0.5 + 0.0 * I
    };
    double _Complex gen[4] = {
        0.5 + 0.0 * I, 0.0 + 0.0 * I,
        0.0 + 0.0 * I, -0.5 + 0.0 * I
    };
    double qfi = 0.0, qcrb = 0.0;
    rc = moonlab_qfi_density_matrix(2, rho, gen, &qfi, &qcrb);
    E2E_CHECK(rc == 0 && fabs(qfi - 1.0) < 1e-9 && fabs(qcrb - 1.0) < 1e-9,
              detail, cap, "QFI mismatch rc=%d qfi=%g qcrb=%g", rc, qfi, qcrb);

    e2e_set_detail(detail, cap, "K1 SPD <Z4>=%.4f K2 DMRG=%.4f QTCI=%.6f K3 QFI=%.6f",
                   exp_z, e_dmrg, integral, qfi);
    return E2E_RC_PASS;
#endif
}

static int test_t1_f10_04_k4_qec(char* detail, size_t cap) {
    /* 1. 10-qubit Clifford GHZ correlation <Z_0 Z_9> == +1 */
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (int trial = 0; trial < 20; ++trial) {
        clifford_tableau_t* ct = clifford_tableau_create(10);
        E2E_CHECK(ct != NULL, detail, cap, "clifford_tableau_create(10) failed");
        E2E_CHECK(clifford_h(ct, 0) == CLIFFORD_SUCCESS, detail, cap, "clifford_h failed");
        for (size_t q = 1; q < 10; ++q) {
            E2E_CHECK(clifford_cnot(ct, 0, q) == CLIFFORD_SUCCESS, detail, cap, "clifford_cnot failed");
        }
        int o0 = -1, o9 = -1;
        E2E_CHECK(clifford_measure(ct, 0, &rng, &o0, NULL) == CLIFFORD_SUCCESS, detail, cap, "measure 0 failed");
        E2E_CHECK(clifford_measure(ct, 9, &rng, &o9, NULL) == CLIFFORD_SUCCESS, detail, cap, "measure 9 failed");
        clifford_tableau_free(ct);
        E2E_CHECK(o0 == o9, detail, cap, "Clifford GHZ trial=%d o0=%d != o9=%d", trial, o0, o9);
    }

    /* 2. 4-detector rep-code DEM -> MWPM vs Sparse-Blossom PLAIN weight parity */
    const char* dem_txt =
        "error(0.05) D0\n"
        "error(0.05) D0 D1\n"
        "error(0.05) D1 D2 L0\n"
        "error(0.05) D2 D3\n"
        "error(0.05) D3\n";
    moonlab_stim_error_t serr;
    memset(&serr, 0, sizeof(serr));
    moonlab_dem_t* dem = moonlab_dem_parse(dem_txt, &serr);
    E2E_CHECK(dem != NULL, detail, cap, "dem_parse failed: %s", serr.message);
    size_t ndet = moonlab_dem_num_detectors(dem);
    size_t nobs = moonlab_dem_num_observables(dem);
    size_t nedge = moonlab_dem_num_edges(dem);
    E2E_CHECK(ndet == 4 && nobs == 1 && nedge == 5, detail, cap,
              "DEM counts ndet=%zu nobs=%zu nedge=%zu", ndet, nobs, nedge);

    uint32_t ea[8], eb[8];
    double ew[8];
    uint64_t eo[8];
    long copied = moonlab_dem_edges(dem, ea, eb, ew, eo, NULL, 8);
    moonlab_dem_free(dem);
    E2E_CHECK(copied == 5, detail, cap, "dem_edges copied=%ld", copied);

    moonlab_mwpm_decoder_t* mwpm = moonlab_mwpm_decoder_new(ndet, nobs, ea, eb, ew, eo, nedge);
    moonlab_mwpm_decoder_t* sblossom = moonlab_mwpm_decoder_new_sparse(ndet, nobs, ea, eb, ew, eo, nedge);
    E2E_CHECK(mwpm != NULL && sblossom != NULL, detail, cap, "MWPM/Sparse-Blossom alloc failed");
    E2E_CHECK(moonlab_mwpm_decoder_set_weight_mode(mwpm, MOONLAB_MWPM_MODE_PLAIN) == 0, detail, cap, "set_mode mwpm");
    E2E_CHECK(moonlab_mwpm_decoder_set_weight_mode(sblossom, MOONLAB_MWPM_MODE_PLAIN) == 0, detail, cap, "set_mode sblossom");

    /* 4 shots, detector-major [ndet * nshots]: shot 0={1,1,0,0}, shot 1={0,1,1,0}, shot 2={1,0,0,1}, shot 3={0,0,0,0} */
    uint8_t det[4 * 4] = {
        1, 0, 1, 0, /* D0 */
        1, 1, 0, 0, /* D1 */
        0, 1, 0, 0, /* D2 */
        0, 0, 1, 0  /* D3 */
    };
    uint8_t obs_m[4] = {0}, obs_s[4] = {0};
    double w_m[4] = {0}, w_s[4] = {0};
    long r_m = moonlab_mwpm_decode_batch_weights(mwpm, det, 4, 1, obs_m, w_m);
    long r_s = moonlab_mwpm_decode_batch_weights(sblossom, det, 4, 1, obs_s, w_s);
    moonlab_mwpm_decoder_free(mwpm);
    moonlab_mwpm_decoder_free(sblossom);
    E2E_CHECK(r_m == 4 && r_s == 4, detail, cap, "MWPM decode failed r_m=%ld r_s=%ld", r_m, r_s);
    for (int s = 0; s < 4; ++s) {
        E2E_CHECK(fabs(w_m[s] - w_s[s]) < 1e-6 && obs_m[s] == obs_s[s],
                  detail, cap, "MWPM vs Sparse-Blossom shot=%d w_m=%g w_s=%g", s, w_m[s], w_s[s]);
    }

#if MOONLAB_E2E_HAS_FRONTIER_SYMBOLS
    /* 3. Steane [[7,1,3]] single-bit error decode */
    moonlab_parity_matrix_t* H = moonlab_parity_steane_7_1_3();
    E2E_CHECK(H != NULL, detail, cap, "steane parity create failed");
    uint8_t err_vec[7] = {0, 0, 1, 0, 0, 0, 0};
    uint8_t syn[3] = {0};
    E2E_CHECK(moonlab_parity_syndrome(H, err_vec, syn) == 0, detail, cap, "steane syndrome failed");
    double priors[7];
    for (int i = 0; i < 7; ++i) priors[i] = 0.05;
    moonlab_qldpc_decode_config_t qcfg;
    moonlab_qldpc_config_default(&qcfg);
    qcfg.kind = MOONLAB_QLDPC_BP_OSD_0;
    uint8_t corr[7] = {0};
    moonlab_qldpc_decode_result_t qres;
    memset(&qres, 0, sizeof(qres));
    E2E_CHECK(moonlab_qldpc_decode(H, syn, priors, NULL, &qcfg, corr, &qres) == 0, detail, cap, "qldpc_decode failed");
    uint8_t syn_check[3] = {0};
    moonlab_parity_syndrome(H, corr, syn_check);
    moonlab_parity_free(H);
    E2E_CHECK(qres.converged && qres.weight == 1 && memcmp(syn, syn_check, 3) == 0,
              detail, cap, "Steane decode failed conv=%d w=%zu", (int)qres.converged, qres.weight);
    e2e_set_detail(detail, cap, "Clifford 10q GHZ + DEM/MWPM vs Sparse-Blossom + Steane [[7,1,3]] verified");
#else
    e2e_set_detail(detail, cap, "Clifford 10q GHZ + DEM/MWPM vs Sparse-Blossom verified (qLDPC frontier omitted)");
#endif
    return E2E_RC_PASS;
}

static int test_t1_f10_05_k5_k6_c_api(char* detail, size_t cap) {
    /* K6 Toeplitz & Pironio DI-QRNG (MOONLAB_API) */
    double hmin = qrng_di_min_entropy_from_chsh(2.7);
    double hmin_exact = 1.0 - log2(1.0 + sqrt(2.0 - 2.7 * 2.7 / 4.0));
    double hmin0 = qrng_di_min_entropy_from_chsh(1.9);
    E2E_CHECK(fabs(hmin - hmin_exact) < 1e-12 && fabs(hmin0) < 1e-12,
              detail, cap, "qrng_di_min_entropy_from_chsh unexpected hmin=%g exact=%g h0=%g",
              hmin, hmin_exact, hmin0);
    uint8_t raw[16], seed[32], out[8];
    for (size_t i = 0; i < sizeof(raw); ++i) raw[i] = (uint8_t)(i * 37u + 11u);
    for (size_t i = 0; i < sizeof(seed); ++i) seed[i] = (uint8_t)(i * 53u + 7u);
    memset(out, 0, sizeof(out));
    E2E_CHECK(qrng_di_toeplitz_extract(raw, sizeof(raw), seed, sizeof(seed), out, sizeof(out)) == 0,
              detail, cap, "toeplitz extract failed");

#if MOONLAB_E2E_HAS_FRONTIER_SYMBOLS
    /* K5 QASM3 Bell -> emit_qasm3 -> execute_k0 -> QCEC */
    const char* qasm =
        "OPENQASM 3.0;\n"
        "qubit[2] q;\n"
        "h q[0];\n"
        "cx q[0], q[1];\n";
    moonlab_ir_circuit_t* c1 = moonlab_ir_parse_qasm3(qasm);
    E2E_CHECK(c1 != NULL, detail, cap, "ir_parse_qasm3 failed");
    char* emitted = moonlab_ir_emit_qasm3(c1);
    E2E_CHECK(emitted != NULL, detail, cap, "ir_emit_qasm3 failed");
    moonlab_ir_circuit_t* c2 = moonlab_ir_parse_qasm3(emitted);
    free(emitted);
    E2E_CHECK(c2 != NULL, detail, cap, "ir_parse_qasm3(emitted) failed");

    bool equiv = false;
    double pfid = 0.0;
    int qrc = moonlab_ir_check_equivalence(c1, c2, NULL, 1e-10, &equiv, &pfid);
    E2E_CHECK(qrc == 0 && equiv && pfid > 0.999999, detail, cap,
              "QCEC roundtrip failed rc=%d eq=%d fid=%g", qrc, (int)equiv, pfid);

    moonlab_nd_config_t cfg;
    moonlab_nd_config_default(&cfg);
    moonlab_nd_state_t* nd = moonlab_nd_state_create(2, MOONLAB_STATE_REP_SPARSE, &cfg);
    E2E_CHECK(nd != NULL, detail, cap, "nd_state_create failed");
    E2E_CHECK(moonlab_ir_execute_k0(c1, nd, NULL, 123ULL) == 0, detail, cap, "ir_execute_k0 failed");
    moonlab_nd_pauli_t zz[2] = {MOONLAB_ND_PAULI_Z, MOONLAB_ND_PAULI_Z};
    size_t qs[2] = {0, 1};
    double zzval = 0.0;
    E2E_CHECK(moonlab_nd_expectation_pauli(nd, zz, qs, 2, &zzval) == MOONLAB_ND_OK && fabs(zzval - 1.0) < 1e-10,
              detail, cap, "ir_execute_k0 Bell <ZZ>=%g", zzval);
    moonlab_nd_state_free(nd);
    moonlab_ir_free(c1);
    moonlab_ir_free(c2);

    /* K6 EAT DI-QRNG */
    moonlab_eat_diqrng_report_t eat;
    memset(&eat, 0, sizeof(eat));
    E2E_CHECK(moonlab_eat_diqrng_certify(2.7, 1000000, 1e-6, 1e-6, &eat) == 0,
              detail, cap, "eat_diqrng_certify failed");
    E2E_CHECK(eat.bell_violated && eat.certified_min_entropy_bits > 0.0 && eat.extractable_bits > 0.0,
              detail, cap, "EAT invalid bell=%d hmin=%g ext=%g",
              (int)eat.bell_violated, eat.certified_min_entropy_bits, eat.extractable_bits);

    e2e_set_detail(detail, cap, "K5 QASM3 roundtrip+QCEC(F=%.6f)+K0 + K6 EAT(%.0f bits)+Toeplitz verified",
                   pfid, eat.extractable_bits);
#else
    e2e_set_detail(detail, cap, "K6 Pironio Hmin=%.4f + Toeplitz verified (frontier IR/EAT omitted)", hmin);
#endif
    return E2E_RC_PASS;
}

static int test_t1_f10_09_d2_d10_domains(char* detail, size_t cap) {
#if !MOONLAB_E2E_HAS_FRONTIER_SYMBOLS
    e2e_set_detail(detail, cap, "frontier D2-D10 symbols not exported in this library build");
    return E2E_RC_UNSUPPORTED;
#else
    /* D2 Transmon: anharmonicity ~ -E_C = -0.25 GHz */
    moonlab_transmon_spectrum_t tr;
    E2E_CHECK(moonlab_tcad_transmon_solve(20.0, 0.25, 0.0, 15, &tr) == 0, detail, cap, "transmon_solve failed");
    E2E_CHECK(fabs(tr.anharmonicity_ghz - (-0.25)) < 0.06 && tr.freq_01_ghz > 3.0,
              detail, cap, "transmon unexpected f01=%g alpha=%g", tr.freq_01_ghz, tr.anharmonicity_ghz);

    /* D3 DMFT Mott transition */
    moonlab_dmft_result_t dm_metal, dm_ins;
    E2E_CHECK(moonlab_dmft_hubbard_bethe(0.5, 1.0, 40.0, 128, 80, &dm_metal) == 0, detail, cap, "dmft metal failed");
    E2E_CHECK(moonlab_dmft_hubbard_bethe(8.0, 1.0, 40.0, 128, 80, &dm_ins) == 0, detail, cap, "dmft ins failed");
    E2E_CHECK(dm_metal.quasiparticle_weight_z > 0.7 && dm_ins.quasiparticle_weight_z < 0.2 && dm_ins.is_mott_insulator,
              detail, cap, "DMFT Mott mismatch Z(0.5)=%g Z(8.0)=%g ins=%d",
              dm_metal.quasiparticle_weight_z, dm_ins.quasiparticle_weight_z, (int)dm_ins.is_mott_insulator);

    /* D8 QSP Chebyshev T_2(0.5) = 2*0.25 - 1 = -0.5 + IQAE */
    double phases[3] = {0.0, 0.0, 0.0};
    double _Complex pval = moonlab_qsp_eval_wx(0.5, phases, 2);
    E2E_CHECK(fabs(creal(pval) - (-0.5)) < 1e-12 && fabs(cimag(pval)) < 1e-12,
              detail, cap, "QSP T_2(0.5) = %g + %gi", creal(pval), cimag(pval));

    moonlab_iqae_result_t iqae;
    E2E_CHECK(moonlab_iqae_estimate(0.25, 0.01, 0.05, 42ULL, &iqae) == 0, detail, cap, "iqae_estimate failed");
    E2E_CHECK(fabs(iqae.estimated_amp_sq - 0.25) <= 0.02 && iqae.ci_low <= 0.27 && iqae.ci_high >= 0.23,
              detail, cap, "IQAE est=%g [%g, %g]", iqae.estimated_amp_sq, iqae.ci_low, iqae.ci_high);

    /* D10 QKD PLOB bound + SYK OTOC + FMO */
    moonlab_qkd_rates_t qkd;
    E2E_CHECK(moonlab_net_qkd_rates(50.0, 0.2, 0.02, 1e-6, &qkd) == 0, detail, cap, "net_qkd_rates failed");
    double expected_plob = -log2(1.0 - qkd.transmittance_eta);
    E2E_CHECK(fabs(qkd.plob_repeaterless_bound - expected_plob) < 1e-12,
              detail, cap, "QKD PLOB=%g expected=%g", qkd.plob_repeaterless_bound, expected_plob);

    moonlab_otoc_result_t otoc;
    E2E_CHECK(moonlab_hep_syk_otoc(4, 1.0, 2.0, 20, 7ULL, &otoc) == 0 && otoc.scrambling_drop > 0.0,
              detail, cap, "SYK OTOC drop=%g", otoc.scrambling_drop);

    moonlab_fmo_result_t fmo;
    E2E_CHECK(moonlab_bio_fmo_7site_transfer(0.5, 1.0, 5.0, 1000, &fmo) == 0 &&
              fmo.trapped_sink_efficiency > 0.1 && fmo.trapped_sink_efficiency <= 1.0001,
              detail, cap, "FMO eff=%g", fmo.trapped_sink_efficiency);

    e2e_set_detail(detail, cap, "D2 alpha=%.3f D3 Z=%.2f->%.2f D8 IQAE=%.4f D10 PLOB=%.4f FMO=%.3f",
                   tr.anharmonicity_ghz, dm_metal.quasiparticle_weight_z, dm_ins.quasiparticle_weight_z,
                   iqae.estimated_amp_sq, qkd.plob_repeaterless_bound, fmo.trapped_sink_efficiency);
    return E2E_RC_PASS;
#endif
}

static int test_t2_f10_11_dense_bounds(char* detail, size_t cap) {
    quantum_state_t qs;
    E2E_CHECK(quantum_state_init(NULL, 2) == QS_ERROR_INVALID_STATE || quantum_state_init(NULL, 2) < 0,
              detail, cap, "init(NULL) should fail");
    E2E_CHECK(quantum_state_init(&qs, 0) < 0, detail, cap, "init(0) should fail");
    E2E_CHECK(quantum_state_init(&qs, MOONLAB_MAX_QUBITS + 1) < 0, detail, cap, "init(>MAX) should fail");

    E2E_CHECK(quantum_state_init(&qs, 2) == QS_SUCCESS, detail, cap, "init(2) failed");
    E2E_CHECK(gate_hadamard(&qs, -1) == QS_ERROR_INVALID_QUBIT, detail, cap, "gate_h(-1) != INVALID_QUBIT");
    E2E_CHECK(gate_hadamard(&qs, 2) == QS_ERROR_INVALID_QUBIT, detail, cap, "gate_h(2) != INVALID_QUBIT");
    E2E_CHECK(gate_cnot(&qs, 0, 0) == QS_ERROR_INVALID_QUBIT, detail, cap, "gate_cnot(0,0) != INVALID_QUBIT");
    E2E_CHECK(quantum_state_is_normalized(&qs, 1e-12) == 1, detail, cap, "state corrupted by invalid gates");
    quantum_state_free(&qs);

    complex_t bad_amps[4] = {2.0 + 0.0*I, 0.0, 0.0, 0.0};
    quantum_state_t qs2;
    qs_error_t rc = quantum_state_from_amplitudes(&qs2, bad_amps, 4);
    if (rc == QS_SUCCESS) {
        int is_norm = quantum_state_is_normalized(&qs2, 1e-9);
        double p0 = quantum_state_get_probability(&qs2, 0);
        quantum_state_free(&qs2);
        E2E_CHECK(is_norm == 1 && fabs(p0 - 1.0) < 1e-12,
                  detail, cap, "from_amplitudes returned unnormalized state (is_norm=%d p0=%g)", is_norm, p0);
    }
    E2E_CHECK(quantum_state_from_amplitudes(&qs2, bad_amps, 3) < 0, detail, cap, "non-pow2 dim should fail");

    e2e_set_detail(detail, cap, "Dense quantum_state & gate boundary contracts verified");
    return E2E_RC_PASS;
}

static int test_t2_f10_12_k0_bounds(char* detail, size_t cap) {
    moonlab_nd_config_t cfg;
    moonlab_nd_config_default(&cfg);

    E2E_CHECK(moonlab_nd_state_create(0, MOONLAB_STATE_REP_SPARSE, &cfg) == NULL, detail, cap, "nd(0) != NULL");
    E2E_CHECK(moonlab_nd_state_create(MOONLAB_ND_MAX_QUBITS + 1, MOONLAB_STATE_REP_SPARSE, &cfg) == NULL,
              detail, cap, "nd(>1024) != NULL");
    E2E_CHECK(moonlab_nd_state_create_sector(4, 5, false, 0, 0, &cfg) == NULL,
              detail, cap, "sector(n_particles > n) != NULL");

    moonlab_nd_state_t* nd = moonlab_nd_state_create(4, MOONLAB_STATE_REP_SPARSE, &cfg);
    E2E_CHECK(nd != NULL, detail, cap, "nd_state_create(4) failed");
    E2E_CHECK(moonlab_nd_apply_x(nd, 4) == MOONLAB_ND_ERR_QUBIT, detail, cap, "apply_x(4) != ERR_QUBIT");
    E2E_CHECK(moonlab_nd_apply_cnot(nd, 1, 1) < 0, detail, cap, "apply_cnot(1,1) should fail");
    moonlab_nd_state_free(nd);
    E2E_CHECK(moonlab_nd_apply_h(NULL, 0) < 0, detail, cap, "apply_h(NULL) should fail");

    e2e_set_detail(detail, cap, "K0 state_backend boundary contracts verified");
    return E2E_RC_PASS;
}

static int test_t3_01_ir_zx_k0(char* detail, size_t cap) {
#if !MOONLAB_E2E_HAS_FRONTIER_SYMBOLS
    e2e_set_detail(detail, cap, "frontier IR symbols not exported in this library build");
    return E2E_RC_UNSUPPORTED;
#else
    const char* qasm =
        "OPENQASM 3.0;\n"
        "qubit[6] q;\n"
        "h q[0];\n"
        "t q[0];\n"
        "tdg q[0];\n"
        "h q[1];\n"
        "h q[1];\n"
        "cx q[0], q[1];\n"
        "cx q[1], q[2];\n"
        "cx q[2], q[3];\n"
        "cx q[3], q[4];\n"
        "cx q[4], q[5];\n";
    moonlab_ir_circuit_t* orig = moonlab_ir_parse_qasm3(qasm);
    E2E_CHECK(orig != NULL, detail, cap, "parse_qasm3 failed");
    moonlab_opt_stats_t stats;
    memset(&stats, 0, sizeof(stats));
    moonlab_ir_circuit_t* opt = moonlab_ir_optimize_zx(orig, &stats);
    E2E_CHECK(opt != NULL, detail, cap, "optimize_zx failed");
    E2E_CHECK(stats.t_count_after < stats.t_count_before && stats.ops_after < stats.ops_before,
              detail, cap, "ZX did not reduce T/ops: T %zu->%zu ops %zu->%zu",
              stats.t_count_before, stats.t_count_after, stats.ops_before, stats.ops_after);

    moonlab_nd_config_t cfg;
    moonlab_nd_config_default(&cfg);
    static const moonlab_state_rep_t reps[2] = {MOONLAB_STATE_REP_SPARSE, MOONLAB_STATE_REP_LIMDD};
    for (int r = 0; r < 2; ++r) {
        moonlab_nd_state_t* nd = moonlab_nd_state_create(6, reps[r], &cfg);
        E2E_CHECK(nd != NULL, detail, cap, "nd_state_create failed");
        E2E_CHECK(moonlab_ir_execute_k0(opt, nd, NULL, 77ULL) == 0, detail, cap, "execute_k0 failed");
        double nsq = 0.0, zz = 0.0;
        moonlab_nd_pauli_t ops[2] = {MOONLAB_ND_PAULI_Z, MOONLAB_ND_PAULI_Z};
        size_t qs[2] = {0, 5};
        E2E_CHECK(moonlab_nd_norm_sq(nd, &nsq) == MOONLAB_ND_OK && moonlab_nd_expectation_pauli(nd, ops, qs, 2, &zz) == MOONLAB_ND_OK,
                  detail, cap, "expectation failed");
        moonlab_nd_state_free(nd);
        E2E_CHECK(fabs(nsq - 1.0) < 1e-12 && fabs(zz - 1.0) < 1e-12,
                  detail, cap, "T3-01 rep=%d nsq=%g <Z0Z5>=%g", (int)reps[r], nsq, zz);
    }

    moonlab_ir_free(orig);
    moonlab_ir_free(opt);
    e2e_set_detail(detail, cap, "ZX T %zu->%zu ops %zu->%zu + SPARSE/LIMDD <Z0Z5>=1.0",
                   stats.t_count_before, stats.t_count_after, stats.ops_before, stats.ops_after);
    return E2E_RC_PASS;
#endif
}

static int test_t3_03_eat_qrng_mlkem(char* detail, size_t cap) {
#if !MOONLAB_E2E_HAS_FRONTIER_SYMBOLS
    e2e_set_detail(detail, cap, "frontier EAT symbol not exported in this library build");
    return E2E_RC_UNSUPPORTED;
#else
    moonlab_qrng_status_t st0, st1;
    memset(&st0, 0, sizeof(st0));
    memset(&st1, 0, sizeof(st1));
    E2E_CHECK(moonlab_qrng_get_status(&st0) == 0, detail, cap, "qrng_get_status(0) failed");

    moonlab_eat_diqrng_report_t eat;
    E2E_CHECK(moonlab_eat_diqrng_certify(2.75, 1000000, 1e-6, 1e-6, &eat) == 0,
              detail, cap, "eat_diqrng_certify failed");
    E2E_CHECK(eat.bell_violated && eat.extractable_bits > 0.0, detail, cap, "EAT not violated");

    uint8_t ek[MOONLAB_MLKEM768_PUBLICKEYBYTES], dk[MOONLAB_MLKEM768_SECRETKEYBYTES];
    uint8_t ct[MOONLAB_MLKEM768_CIPHERTEXTBYTES], k1[32], k2[32];
    E2E_CHECK(moonlab_mlkem768_keygen_qrng(ek, dk) == 0, detail, cap, "mlkem768 keygen failed");
    E2E_CHECK(moonlab_mlkem768_encaps_qrng(ct, k1, ek) == 0, detail, cap, "mlkem768 encaps failed");
    moonlab_mlkem768_decaps(k2, ct, dk);
    E2E_CHECK(memcmp(k1, k2, 32) == 0, detail, cap, "ML-KEM-768 shared secret mismatch");

    E2E_CHECK(moonlab_qrng_get_status(&st1) == 0, detail, cap, "qrng_get_status(1) failed");
    E2E_CHECK(st1.conditioned_requests > st0.conditioned_requests,
              detail, cap, "conditioned_requests did not increment (%llu -> %llu)",
              (unsigned long long)st0.conditioned_requests,
              (unsigned long long)st1.conditioned_requests);

    e2e_set_detail(detail, cap, "EAT(%.0f bits) + QRNG(%llu->%llu reqs) + ML-KEM-768 K_enc==K_dec",
                   eat.extractable_bits,
                   (unsigned long long)st0.conditioned_requests,
                   (unsigned long long)st1.conditioned_requests);
    return E2E_RC_PASS;
#endif
}

static int test_t3_11_qnn_adjoint_hvp(char* detail, size_t cap) {
    /* batch=4, n=3, depth=2: verify analytic dL/dx, dL/dtheta, and H*v vs 4th-order central finite diff */
    const size_t B = 4, N = 3, D = 2;
    const size_t P = D * N * 2;
    double inputs[4 * 3] = {
        0.15, -0.42, 0.87,
        0.51, 0.23, -0.66,
        -0.31, 0.74, 0.12,
        0.92, -0.18, 0.44
    };
    double params[2 * 3 * 2] = {
        0.31, -0.52, 0.14, 0.77, -0.29, 0.41,
        -0.63, 0.25, 0.58, -0.19, 0.47, -0.35
    };
    double grad_out[4 * 3];
    for (size_t i = 0; i < B * N; ++i) grad_out[i] = 1.0;

    double exp_y[4 * 3] = {0}, g_in[4 * 3] = {0}, g_p[2 * 3 * 2] = {0};
    E2E_CHECK(moonlab_ml_qnn_forward_backward_batch(B, N, D, inputs, params, grad_out, exp_y, g_in, g_p) == 0,
              detail, cap, "qnn_forward_backward_batch failed");

    const double h = 1e-4;
    double max_dx_err = 0.0, max_dp_err = 0.0;
    for (size_t idx = 0; idx < B * N; ++idx) {
        double y_p1[4 * 3], y_m1[4 * 3], y_p2[4 * 3], y_m2[4 * 3];
        double in_tmp[4 * 3];
        memcpy(in_tmp, inputs, sizeof(inputs));
        in_tmp[idx] = inputs[idx] + h;
        moonlab_ml_qnn_forward_backward_batch(B, N, D, in_tmp, params, NULL, y_p1, NULL, NULL);
        in_tmp[idx] = inputs[idx] - h;
        moonlab_ml_qnn_forward_backward_batch(B, N, D, in_tmp, params, NULL, y_m1, NULL, NULL);
        in_tmp[idx] = inputs[idx] + 2.0 * h;
        moonlab_ml_qnn_forward_backward_batch(B, N, D, in_tmp, params, NULL, y_p2, NULL, NULL);
        in_tmp[idx] = inputs[idx] - 2.0 * h;
        moonlab_ml_qnn_forward_backward_batch(B, N, D, in_tmp, params, NULL, y_m2, NULL, NULL);
        double lp1 = 0, lm1 = 0, lp2 = 0, lm2 = 0;
        for (size_t k = 0; k < B * N; ++k) { lp1 += y_p1[k]; lm1 += y_m1[k]; lp2 += y_p2[k]; lm2 += y_m2[k]; }
        double fd = (-lp2 + 8.0 * lp1 - 8.0 * lm1 + lm2) / (12.0 * h);
        double err = fabs(fd - g_in[idx]);
        if (err > max_dx_err) max_dx_err = err;
    }

    for (size_t idx = 0; idx < P; ++idx) {
        double y_p1[4 * 3], y_m1[4 * 3], y_p2[4 * 3], y_m2[4 * 3];
        double p_tmp[2 * 3 * 2];
        memcpy(p_tmp, params, sizeof(params));
        p_tmp[idx] = params[idx] + h;
        moonlab_ml_qnn_forward_backward_batch(B, N, D, inputs, p_tmp, NULL, y_p1, NULL, NULL);
        p_tmp[idx] = params[idx] - h;
        moonlab_ml_qnn_forward_backward_batch(B, N, D, inputs, p_tmp, NULL, y_m1, NULL, NULL);
        p_tmp[idx] = params[idx] + 2.0 * h;
        moonlab_ml_qnn_forward_backward_batch(B, N, D, inputs, p_tmp, NULL, y_p2, NULL, NULL);
        p_tmp[idx] = params[idx] - 2.0 * h;
        moonlab_ml_qnn_forward_backward_batch(B, N, D, inputs, p_tmp, NULL, y_m2, NULL, NULL);
        double lp1 = 0, lm1 = 0, lp2 = 0, lm2 = 0;
        for (size_t k = 0; k < B * N; ++k) { lp1 += y_p1[k]; lm1 += y_m1[k]; lp2 += y_p2[k]; lm2 += y_m2[k]; }
        double fd = (-lp2 + 8.0 * lp1 - 8.0 * lm1 + lm2) / (12.0 * h);
        double err = fabs(fd - g_p[idx]);
        if (err > max_dp_err) max_dp_err = err;
    }

    /* HVP directional derivative check on sample 0: (grad(theta + eps*v) - grad(theta - eps*v)) / (2*eps) */
    double v[2 * 3 * 2] = {0.2, -0.3, 0.1, 0.4, -0.1, 0.2, 0.3, -0.2, 0.15, -0.25, 0.35, -0.15};
    double hvp[2 * 3 * 2] = {0};
    E2E_CHECK(moonlab_ml_qnn_hvp(N, D, inputs, params, v, hvp) == 0, detail, cap, "qnn_hvp failed");

    const double eps = 1e-5;
    double p_plus[12], p_minus[12], gp_plus[12], gp_minus[12], y0[3], g1[3] = {1.0, 1.0, 1.0};
    for (size_t k = 0; k < P; ++k) {
        p_plus[k] = params[k] + eps * v[k];
        p_minus[k] = params[k] - eps * v[k];
    }
    moonlab_ml_qnn_forward_backward_batch(1, N, D, inputs, p_plus, g1, y0, NULL, gp_plus);
    moonlab_ml_qnn_forward_backward_batch(1, N, D, inputs, p_minus, g1, y0, NULL, gp_minus);
    double max_hvp_err = 0.0;
    for (size_t k = 0; k < P; ++k) {
        double fd_hvp = (gp_plus[k] - gp_minus[k]) / (2.0 * eps);
        double err = fabs(fd_hvp - hvp[k]);
        if (err > max_hvp_err) max_hvp_err = err;
    }

    E2E_CHECK(max_dx_err < 1e-8 && max_dp_err < 1e-8 && max_hvp_err < 1e-7,
              detail, cap, "QNN adjoint/HVP FD err dx=%g dp=%g hvp=%g", max_dx_err, max_dp_err, max_hvp_err);

    e2e_set_detail(detail, cap, "QNN adjoint max_dx_err=%.2e max_dp_err=%.2e max_hvp_err=%.2e",
                   max_dx_err, max_dp_err, max_hvp_err);
    return E2E_RC_PASS;
}

static int test_t3_12_qgt_qldpc(char* detail, size_t cap) {
#if !MOONLAB_E2E_HAS_FRONTIER_SYMBOLS
    e2e_set_detail(detail, cap, "frontier qLDPC symbols not exported in this library build");
    return E2E_RC_UNSUPPORTED;
#else
    moonlab_parity_matrix_t* H = moonlab_parity_bivariate_bicycle_72_12_6();
    E2E_CHECK(H != NULL, detail, cap, "BB [[72,12,6]] create failed");
    size_t m = H->num_checks, n = H->num_vars;
    E2E_CHECK(m == 36 && n == 72, detail, cap, "unexpected BB shape %zux%zu", m, n);

    double priors[72], metric[72];
    for (size_t j = 0; j < n; ++j) {
        double k[2] = {0.2 + 0.05 * (double)(j % 12), 0.3 + 0.04 * (double)(j / 12)};
        double g[4] = {0}, om = 0.0;
        E2E_CHECK(moonlab_qwz_curvature_at(-1.0, k, g, &om) == 0, detail, cap, "qwz_curvature_at failed");
        priors[j] = 0.02;
        metric[j] = g[0] + g[3] + fabs(om);
    }

    uint8_t err_vec[72] = {0};
    err_vec[3] = 1;
    err_vec[41] = 1;
    uint8_t syn[36] = {0};
    E2E_CHECK(moonlab_parity_syndrome(H, err_vec, syn) == 0, detail, cap, "BB syndrome failed");

    moonlab_qldpc_decode_config_t cfg;
    moonlab_qldpc_config_default(&cfg);
    cfg.kind = MOONLAB_QLDPC_QGT_GEOMETRIC;
    cfg.qgt_curvature_gain = 0.5;
    uint8_t corr[72] = {0};
    moonlab_qldpc_decode_result_t res;
    memset(&res, 0, sizeof(res));
    E2E_CHECK(moonlab_qldpc_decode(H, syn, priors, metric, &cfg, corr, &res) == 0, detail, cap, "QGT_GEOMETRIC decode failed");

    uint8_t syn_check[36] = {0};
    moonlab_parity_syndrome(H, corr, syn_check);
    moonlab_parity_free(H);
    E2E_CHECK(res.converged && memcmp(syn, syn_check, 36) == 0 && res.weight <= 2,
              detail, cap, "BB QGT_GEOMETRIC failed conv=%d weight=%zu", (int)res.converged, res.weight);

    e2e_set_detail(detail, cap, "D2 QGT metric -> BB [[72,12,6]] QGT_GEOMETRIC converged=true weight=%zu", res.weight);
    return E2E_RC_PASS;
#endif
}

/* Helper CLI oracles for Python/JS differential & Tier 3/4 cross-language tests */
static int run_oracle_cli(int argc, char** argv) {
    if (strcmp(argv[1], "--oracle-dmrg-tfim") == 0 && argc >= 4) {
        uint32_t n = (uint32_t)atoi(argv[2]);
        double g = atof(argv[3]);
        double e = moonlab_dmrg_tfim_energy(n, g, 32, 8);
        printf("%.15g\n", e);
        return (e == DBL_MAX) ? 1 : 0;
    }
    if (strcmp(argv[1], "--oracle-dmrg-heis") == 0 && argc >= 3) {
        uint32_t n = (uint32_t)atoi(argv[2]);
        double e = moonlab_dmrg_heisenberg_energy(n, 1.0, 1.0, 0.0, 32, 8);
        printf("%.15g\n", e);
        return (e == DBL_MAX) ? 1 : 0;
    }
    if (strcmp(argv[1], "--oracle-tdvp-heis") == 0 && argc >= 3) {
        uint32_t n = (uint32_t)atoi(argv[2]);
        moonlab_tdvp_engine_t* eng = moonlab_tdvp_create_heisenberg(n, 1.0, 1.0, 0.0, 8, 32, 0.05, 1, 0.0);
        if (!eng) return 1;
        if (moonlab_tdvp_evolve_to(eng, 12.0) != 0) { moonlab_tdvp_engine_free(eng); return 1; }
        double e = moonlab_tdvp_current_energy(eng);
        double norm = moonlab_tdvp_current_norm(eng);
        moonlab_tdvp_engine_free(eng);
        printf("%.15g %.15g\n", e, norm);
        return 0;
    }
    if (strcmp(argv[1], "--oracle-circuit-probs") == 0 && argc >= 4) {
        size_t n = (size_t)atoi(argv[2]);
        if (n == 0 || n > 14) return 1;
        quantum_state_t qs;
        if (quantum_state_init(&qs, n) != QS_SUCCESS) return 1;
        /* argv[3] is semicolon-separated gates: H,X,Y,Z,S,SDG,T,TDG,CNOT,CZ,SWAP,CPHASE,TOFFOLI,RX,RY,RZ,PHASE,QFT */
        const char* p = argv[3];
        while (*p) {
            const char* semi = strchr(p, ';');
            size_t len = semi ? (size_t)(semi - p) : strlen(p);
            if (len >= 128) {
                fprintf(stderr, "Gate token too long: %zu\n", len);
                quantum_state_free(&qs);
                return 1;
            }
            if (len > 0) {
                char tok[128];
                memcpy(tok, p, len);
                tok[len] = '\0';
                char* colon = strchr(tok, ':');
                if (!colon) {
                    fprintf(stderr, "Malformed gate token: %s\n", tok);
                    quantum_state_free(&qs);
                    return 1;
                }
                *colon = '\0';
                const char* op = tok;
                const char* args = colon + 1;
                int q0 = 0, q1 = 0, q2 = 0;
                double th = 0.0;
                if (strcmp(op, "H") == 0 && sscanf(args, "%d", &q0) == 1) { gate_hadamard(&qs, q0); }
                else if (strcmp(op, "X") == 0 && sscanf(args, "%d", &q0) == 1) { gate_pauli_x(&qs, q0); }
                else if (strcmp(op, "Y") == 0 && sscanf(args, "%d", &q0) == 1) { gate_pauli_y(&qs, q0); }
                else if (strcmp(op, "Z") == 0 && sscanf(args, "%d", &q0) == 1) { gate_pauli_z(&qs, q0); }
                else if (strcmp(op, "S") == 0 && sscanf(args, "%d", &q0) == 1) { gate_s(&qs, q0); }
                else if (strcmp(op, "SDG") == 0 && sscanf(args, "%d", &q0) == 1) { gate_s_dagger(&qs, q0); }
                else if (strcmp(op, "T") == 0 && sscanf(args, "%d", &q0) == 1) { gate_t(&qs, q0); }
                else if (strcmp(op, "TDG") == 0 && sscanf(args, "%d", &q0) == 1) { gate_t_dagger(&qs, q0); }
                else if (strcmp(op, "CNOT") == 0 && sscanf(args, "%d,%d", &q0, &q1) == 2) { gate_cnot(&qs, q0, q1); }
                else if (strcmp(op, "CZ") == 0 && sscanf(args, "%d,%d", &q0, &q1) == 2) { gate_cz(&qs, q0, q1); }
                else if (strcmp(op, "SWAP") == 0 && sscanf(args, "%d,%d", &q0, &q1) == 2) { gate_swap(&qs, q0, q1); }
                else if (strcmp(op, "CPHASE") == 0 && sscanf(args, "%d,%d,%lf", &q0, &q1, &th) == 3) { gate_cphase(&qs, q0, q1, th); }
                else if (strcmp(op, "TOFFOLI") == 0 && sscanf(args, "%d,%d,%d", &q0, &q1, &q2) == 3) { gate_toffoli(&qs, q0, q1, q2); }
                else if (strcmp(op, "RX") == 0 && sscanf(args, "%d,%lf", &q0, &th) == 2) { gate_rx(&qs, q0, th); }
                else if (strcmp(op, "RY") == 0 && sscanf(args, "%d,%lf", &q0, &th) == 2) { gate_ry(&qs, q0, th); }
                else if (strcmp(op, "RZ") == 0 && sscanf(args, "%d,%lf", &q0, &th) == 2) { gate_rz(&qs, q0, th); }
                else if (strcmp(op, "PHASE") == 0 && sscanf(args, "%d,%lf", &q0, &th) == 2) { gate_phase(&qs, q0, th); }
                else if (strcmp(op, "QFT") == 0) {
                    int qubits[14];
                    int k = 0;
                    const char* ap = args;
                    while (*ap && k < 14) {
                        char* endp = NULL;
                        long q = strtol(ap, &endp, 10);
                        if (endp == ap) { quantum_state_free(&qs); return 1; }
                        qubits[k++] = (int)q;
                        if (*endp == ',') ap = endp + 1;
                        else if (*endp == '\0') break;
                        else { quantum_state_free(&qs); return 1; }
                    }
                    if (k <= 0) { quantum_state_free(&qs); return 1; }
                    gate_qft(&qs, qubits, (size_t)k);
                }
                else {
                    fprintf(stderr, "Unsupported op: %s\n", op);
                    quantum_state_free(&qs);
                    return 1;
                }
            }
            if (!semi) break;
            p = semi + 1;
        }
        size_t dim = (size_t)1 << n;
        for (size_t i = 0; i < dim; ++i) {
            printf("%s%.17g", i ? " " : "", quantum_state_get_probability(&qs, i));
        }
        printf("\n");
        quantum_state_free(&qs);
        return 0;
    }
    if (strcmp(argv[1], "--oracle-dem-parse") == 0 && argc >= 3) {
        moonlab_stim_error_t serr;
        memset(&serr, 0, sizeof(serr));
        moonlab_dem_t* d = moonlab_dem_parse_file(argv[2], &serr);
        if (!d) {
            fprintf(stderr, "dem_parse error: %s\n", serr.message);
            return 1;
        }
        printf("%zu %zu %zu\n",
               moonlab_dem_num_detectors(d),
               moonlab_dem_num_observables(d),
               moonlab_dem_num_edges(d));
        moonlab_dem_free(d);
        return 0;
    }
    if (strcmp(argv[1], "--oracle-dem-decode") == 0 && argc >= 5) {
        /* argv[2]=dem_file, argv[3]=shots_file (text lines of 0/1 detector bits), argv[4]=roundtrip_dem_out */
        moonlab_stim_error_t serr;
        memset(&serr, 0, sizeof(serr));
        moonlab_dem_t* d = moonlab_dem_parse_file(argv[2], &serr);
        if (!d) { fprintf(stderr, "dem_parse failed: %s\n", serr.message); return 1; }
        char* rt = moonlab_dem_to_text(d);
        if (!rt) { moonlab_dem_free(d); return 1; }
        FILE* frt = fopen(argv[4], "w");
        if (frt) { fputs(rt, frt); fclose(frt); }
        moonlab_stim_text_free(rt);

        size_t ndet = moonlab_dem_num_detectors(d);
        size_t nobs = moonlab_dem_num_observables(d);
        size_t nedge = moonlab_dem_num_edges(d);
        uint32_t* ea = (uint32_t*)calloc(nedge + 1, sizeof(uint32_t));
        uint32_t* eb = (uint32_t*)calloc(nedge + 1, sizeof(uint32_t));
        double* ew = (double*)calloc(nedge + 1, sizeof(double));
        uint64_t* eo = (uint64_t*)calloc(nedge + 1, sizeof(uint64_t));
        moonlab_dem_edges(d, ea, eb, ew, eo, NULL, nedge);
        moonlab_dem_free(d);

        moonlab_mwpm_decoder_t* dec = moonlab_mwpm_decoder_new_sparse(ndet, nobs, ea, eb, ew, eo, nedge);
        free(ea); free(eb); free(ew); free(eo);
        if (!dec) return 1;
        moonlab_mwpm_decoder_set_weight_mode(dec, MOONLAB_MWPM_MODE_PLAIN);

        FILE* fsh = fopen(argv[3], "r");
        if (!fsh) { moonlab_mwpm_decoder_free(dec); return 1; }
        size_t nshots = 0;
        char line[16384];
        while (fgets(line, sizeof(line), fsh)) {
            if (strlen(line) >= ndet) nshots++;
        }
        rewind(fsh);
        uint8_t* det_maj = (uint8_t*)calloc(ndet * nshots + 1, 1);
        size_t s = 0;
        while (fgets(line, sizeof(line), fsh) && s < nshots) {
            if (strlen(line) < ndet) continue;
            for (size_t i = 0; i < ndet; ++i) det_maj[i * nshots + s] = (line[i] == '1') ? 1 : 0;
            s++;
        }
        fclose(fsh);

        uint8_t* obs_out = (uint8_t*)calloc((nobs > 0 ? nobs : 1) * nshots + 1, 1);
        double* w_out = (double*)calloc(nshots + 1, sizeof(double));
        long rc = moonlab_mwpm_decode_batch_weights(dec, det_maj, nshots, 1, obs_out, w_out);
        moonlab_mwpm_decoder_free(dec);
        free(det_maj);
        if (rc != (long)nshots) { free(obs_out); free(w_out); return 1; }
        for (size_t k = 0; k < nshots; ++k) {
            printf("%u %.15g\n", (unsigned)obs_out[k], w_out[k]);
        }
        free(obs_out); free(w_out);
        return 0;
    }
#if MOONLAB_E2E_HAS_FRONTIER_SYMBOLS
    if (strcmp(argv[1], "--oracle-transmon") == 0 && argc >= 6) {
        double ej = atof(argv[2]), ec = atof(argv[3]), ng = atof(argv[4]);
        size_t ncut = (size_t)atoi(argv[5]);
        moonlab_transmon_spectrum_t sp;
        if (moonlab_tcad_transmon_solve(ej, ec, ng, ncut, &sp) != 0) return 1;
        printf("%.15g %.15g %.15g\n", sp.freq_01_ghz, sp.freq_12_ghz, sp.anharmonicity_ghz);
        return 0;
    }
    if (strcmp(argv[1], "--oracle-qsvt-cheb") == 0) {
        /* A = diag(0.5, -0.25, 0.75, -0.8), degree 2 all-zero phases => T_2(A) = 2*A^2 - I */
        double A[16] = {
            0.5, 0.0, 0.0, 0.0,
            0.0, -0.25, 0.0, 0.0,
            0.0, 0.0, 0.75, 0.0,
            0.0, 0.0, 0.0, -0.8
        };
        double phases[3] = {0.0, 0.0, 0.0};
        double PA[16] = {0};
        if (moonlab_qsvt_apply_hermitian(4, A, phases, 2, PA) != 0) return 1;
        for (int i = 0; i < 16; ++i) printf("%s%.15g", i ? " " : "", PA[i]);
        printf("\n");
        return 0;
    }
    if (strcmp(argv[1], "--oracle-dmft") == 0 && argc >= 3) {
        double u = atof(argv[2]);
        moonlab_dmft_result_t res;
        if (moonlab_dmft_hubbard_bethe(u, 1.0, 40.0, 128, 80, &res) != 0) return 1;
        printf("%.15g %d\n", res.quasiparticle_weight_z, res.is_mott_insulator ? 1 : 0);
        return 0;
    }
    if (strcmp(argv[1], "--oracle-lindblad-2q") == 0) {
        /* 2-qubit dissipative Ising H = Z0 Z1 + 0.5*(X0 + X1), L0 = sqrt(0.2)*sigma_minus_0 */
        double _Complex H[16] = {0};
        double _Complex L0_arr[16] = {0};
        double _Complex rho0[16] = {0};
        double _Complex rho1[16] = {0};
        for (int b = 0; b < 4; ++b) {
            int z0 = (b & 1) ? -1 : 1;
            int z1 = (b & 2) ? -1 : 1;
            H[b*4 + b] = (double)(z0 * z1);
        }
        /* +0.5*X0 + 0.5*X1 */
        H[0*4+1] = 0.5; H[1*4+0] = 0.5; H[2*4+3] = 0.5; H[3*4+2] = 0.5;
        H[0*4+2] = 0.5; H[2*4+0] = 0.5; H[1*4+3] = 0.5; H[3*4+1] = 0.5;
        double g = sqrt(0.2);
        L0_arr[0*4 + 1] = g;
        L0_arr[2*4 + 3] = g;
        rho0[3*4 + 3] = 1.0; /* |11><11| */
        const double _Complex* ops[1] = {L0_arr};
        if (moonlab_lindblad_evolve(4, H, ops, 1, rho0, 0.01, 100, rho1) != 0) return 1;
        for (int i = 0; i < 16; ++i) {
            printf("%.15g %.15g\n", creal(rho1[i]), cimag(rho1[i]));
        }
        return 0;
    }
    if (strcmp(argv[1], "--oracle-sqd-h2") == 0) {
        /* 4-qubit H2 STO-3G Pauli Hamiltonian (O'Malley et al. style / 4q synthetic JW H2) */
        moonlab_pauli_sum_t* H = moonlab_pauli_sum_create(4, 32);
        if (!H) return 1;
        moonlab_pauli_str_t p;
        moonlab_pauli_identity(&p);
        moonlab_pauli_sum_add(H, &p, -0.81261);
        moonlab_pauli_identity(&p); moonlab_pauli_set(&p, 0, MOONLAB_P_Z); moonlab_pauli_sum_add(H, &p, 0.17120);
        moonlab_pauli_identity(&p); moonlab_pauli_set(&p, 1, MOONLAB_P_Z); moonlab_pauli_sum_add(H, &p, 0.17120);
        moonlab_pauli_identity(&p); moonlab_pauli_set(&p, 2, MOONLAB_P_Z); moonlab_pauli_sum_add(H, &p, -0.22279);
        moonlab_pauli_identity(&p); moonlab_pauli_set(&p, 3, MOONLAB_P_Z); moonlab_pauli_sum_add(H, &p, -0.22279);
        moonlab_pauli_identity(&p); moonlab_pauli_set(&p, 0, MOONLAB_P_Z); moonlab_pauli_set(&p, 1, MOONLAB_P_Z); moonlab_pauli_sum_add(H, &p, 0.16862);
        moonlab_pauli_identity(&p); moonlab_pauli_set(&p, 2, MOONLAB_P_Z); moonlab_pauli_set(&p, 3, MOONLAB_P_Z); moonlab_pauli_sum_add(H, &p, 0.17435);
        moonlab_pauli_identity(&p); moonlab_pauli_set(&p, 0, MOONLAB_P_X); moonlab_pauli_set(&p, 1, MOONLAB_P_X);
        moonlab_pauli_set(&p, 2, MOONLAB_P_Y); moonlab_pauli_set(&p, 3, MOONLAB_P_Y); moonlab_pauli_sum_add(H, &p, -0.04532);
        moonlab_pauli_identity(&p); moonlab_pauli_set(&p, 0, MOONLAB_P_Y); moonlab_pauli_set(&p, 1, MOONLAB_P_Y);
        moonlab_pauli_set(&p, 2, MOONLAB_P_X); moonlab_pauli_set(&p, 3, MOONLAB_P_X); moonlab_pauli_sum_add(H, &p, -0.04532);
        moonlab_pauli_identity(&p); moonlab_pauli_set(&p, 0, MOONLAB_P_X); moonlab_pauli_set(&p, 1, MOONLAB_P_Y);
        moonlab_pauli_set(&p, 2, MOONLAB_P_Y); moonlab_pauli_set(&p, 3, MOONLAB_P_X); moonlab_pauli_sum_add(H, &p, 0.04532);
        moonlab_pauli_identity(&p); moonlab_pauli_set(&p, 0, MOONLAB_P_Y); moonlab_pauli_set(&p, 1, MOONLAB_P_X);
        moonlab_pauli_set(&p, 2, MOONLAB_P_X); moonlab_pauli_set(&p, 3, MOONLAB_P_Y); moonlab_pauli_sum_add(H, &p, 0.04532);

        uint64_t samples[6] = {0x3, 0xC, 0x5, 0x6, 0x9, 0xA}; /* all 2-electron bitstrings */
        moonlab_sqd_result_t sqd;
        int rc = moonlab_chem_sqd_solve(H, 2, samples, 6, &sqd);
        moonlab_pauli_sum_free(H);
        if (rc != 0) return 1;
        printf("%.15g %zu\n", sqd.ground_energy, sqd.subspace_dim);
        return 0;
    }
#endif
    return 2;
}

int main(int argc, char** argv) {
    if (argc >= 2 && strncmp(argv[1], "--oracle-", 9) == 0) {
        return run_oracle_cli(argc, argv);
    }
    static const e2e_case_t cases[] = {
        {"T1-F10-02", test_t1_f10_02_dense_and_k0},
        {"T1-F10-03", test_t1_f10_03_k1_k2_k3},
        {"T1-F10-04", test_t1_f10_04_k4_qec},
        {"T1-F10-05", test_t1_f10_05_k5_k6_c_api},
        {"T1-F10-09", test_t1_f10_09_d2_d10_domains},
        {"T2-F10-11", test_t2_f10_11_dense_bounds},
        {"T2-F10-12", test_t2_f10_12_k0_bounds},
        {"T3-01", test_t3_01_ir_zx_k0},
        {"T3-03", test_t3_03_eat_qrng_mlkem},
        {"T3-11", test_t3_11_qnn_adjoint_hvp},
        {"T3-12", test_t3_12_qgt_qldpc},
    };
    return e2e_run_cli(argc, argv, cases, sizeof(cases) / sizeof(cases[0]));
}
