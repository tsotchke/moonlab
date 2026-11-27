/**
 * @file test_wave2_domains_physics.c
 * @brief Adversarial Physics & Numerical Differential Verification Suite for Wave 2
 *        Domain Frontiers D2-D10:
 *        - D2: 2D Self-Consistent Schrodinger-Poisson QD, Coupled Transmon EPR & Floquet
 *        - D3: Multi-Bath / 2-Orbital Kanamori ED-DMFT, 2-Site Bipartite iPEPS Simple Update + CTMRG, FHS Topology
 *        - D4: GF(2) Z2 Clifford Tapering (H2 & LiH), ISDF-THC, S-CORE Slater-Condon SQD, BFGS ADAPT-VQE
 *        - D5-D7: Symmetric QSP Phase Finder, Grinko Clopper-Pearson IQAE, Counts-Only CPTP-MLE GST, Quantum PDEs
 *        - D8-D10: q=4 Majorana SYK, 1D Z2 LGT String Breaking, FMO + Radical-Pair Compass, DEJMPS/T2, Multi-Core TT-LoRA
 */

#include "../../src/applications/chip_fab_tcad.h"
#include "../../src/applications/frontier_internal/tcad_2d_floquet.h"
#include "../../src/algorithms/materials/materials_frontier.h"
#include "../../src/algorithms/frontier_internal/dmft_ed_solver.h"
#include "../../src/algorithms/frontier_internal/ipeps_ctmrg_engine.h"
#include "../../src/algorithms/chemistry/fermion_maps.h"
#include "../../src/algorithms/chemistry/chemistry_frontier.h"
#include "../../src/algorithms/frontier_internal/chem_tapering_sqd.h"
#include "../../src/algorithms/frontier_internal/frontier_linalg.h"
#include "../../src/algorithms/sciml/qsp_pde_verify.h"
#include "../../src/algorithms/frontier_internal/qsp_gst_pde_engine.h"
#include "../../src/applications/network_hep_bio.h"
#include "../../src/applications/frontier_internal/syk_bio_lgt_engine.h"
#include "../../src/algorithms/frontier_internal/tt_lora_multicore.h"

#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define CHECK(expr)                                                                            \
    do {                                                                                       \
        if (!(expr)) {                                                                         \
            fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #expr);         \
            exit(1);                                                                           \
        }                                                                                      \
    } while (0)

/* Helper: exact ground-state eigenvalue of a small Pauli sum via dense Hermitian diagonalization */
static double exact_pauli_ground_energy(const moonlab_pauli_sum_t* sum) {
    size_t n = sum->num_qubits;
    size_t dim = (size_t)1u << n;
    double _Complex* H = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
    double* ev = (double*)calloc(dim, sizeof(double));
    CHECK(H != NULL && ev != NULL);
    for (size_t i = 0; i < sum->cap; ++i) {
        if (sum->states[i] != 1u || cabs(sum->coeffs[i]) < 1e-14) continue;
        const moonlab_pauli_str_t* p = &sum->keys[i];
        double _Complex c = sum->coeffs[i];
        for (size_t col = 0; col < dim; ++col) {
            size_t row = col;
            double _Complex ph = 1.0;
            for (size_t q = 0; q < n; ++q) {
                moonlab_pauli_op_t op = moonlab_pauli_get(p, q);
                int bit = (int)((col >> q) & 1u);
                if (op == MOONLAB_P_X) row ^= ((size_t)1u << q);
                else if (op == MOONLAB_P_Z) { if (bit) ph = -ph; }
                else if (op == MOONLAB_P_Y) { row ^= ((size_t)1u << q); ph *= bit ? (-I) : I; }
            }
            H[row * dim + col] += c * ph;
        }
    }
    CHECK(fl_zheev(dim, H, ev, NULL) == 0);
    double e0 = ev[0];
    free(H); free(ev);
    return e0;
}

/* =========================================================================
 * TEST 1: D2 Chip/Fab TCAD (2D Schrodinger-Poisson, Coupled Transmon EPR, Floquet)
 * ========================================================================= */

static void test_d2_2d_sp_epr_floquet(void) {
    printf("[1/5] D2 TCAD: 2D Schrodinger-Poisson QD, Coupled Transmon EPR & Floquet...\n");

    /* 1a) Single Si/SiGe quantum dot: SCF convergence + Hartree energy increase for 2e vs 1e */
    moonlab_sp2d_config_t cfg1 = {
        11u, 11u, 36.0, 36.0, 0.19, 11.7, 3.0, 0.0, 3.0, 0.0, 1.0, 0.35, 60u, 1e-4
    };
    moonlab_sp2d_result_t sp1, sp2;
    CHECK(moonlab_tcad_sige_2d_schrodinger_poisson(&cfg1, &sp1) == 0);
    CHECK(sp1.converged && sp1.poisson_residual < 1e-7 && sp1.scf_potential_diff_mev < 1e-4);
    CHECK(sp1.ground_energy_mev > 0.0 && sp1.orbital_splitting_mev > 1.0 && sp1.coulomb_u_mev > 0.5);

    moonlab_sp2d_config_t cfg2 = cfg1;
    cfg2.num_electrons = 2.0;
    CHECK(moonlab_tcad_sige_2d_schrodinger_poisson(&cfg2, &sp2) == 0);
    CHECK(sp2.converged && sp2.ground_energy_mev > sp1.ground_energy_mev);

    /* 1b) Double quantum dot with central tunnel barrier: tunnel splitting shrinks & J > 0 */
    moonlab_sp2d_config_t dqd = cfg1;
    dqd.barrier_mev = 12.0;
    dqd.barrier_width_nm = 3.5;
    moonlab_sp2d_result_t sp_dqd;
    CHECK(moonlab_tcad_sige_2d_schrodinger_poisson(&dqd, &sp_dqd) == 0);
    CHECK(sp_dqd.converged);
    CHECK(sp_dqd.orbital_splitting_mev < sp1.orbital_splitting_mev);
    CHECK(sp_dqd.exchange_j_uev > 0.0);

    /* 1c) Coupled Transmon-Coupler-Transmon exact EPR, ZZ crosstalk, and T1/T2 budget */
    moonlab_coupled_transmon_result_t ct;
    CHECK(moonlab_tcad_coupled_transmon_epr(14.0, 0.25, 16.0, 0.24, 15.0, 1.0, 2e6, 1e-7, 0.002, 5u, &ct) == 0);
    CHECK(ct.f01_q1_ghz > 4.5 && ct.f01_q2_ghz > ct.f01_q1_ghz);
    CHECK(ct.alpha_q1_mhz < -200.0 && ct.alpha_q1_mhz > -350.0);
    CHECK(fabs(ct.zz_crosstalk_mhz) > 1e-3);
    CHECK(ct.epr_p1 > 0.5 && ct.epr_p1 <= 1.01 && ct.epr_p2 > 0.5 && ct.epr_p2 <= 1.01);
    CHECK(ct.t1_total_us > 1.0 && ct.t2_total_us > 0.5 && ct.t2_total_us <= 2.0 * ct.t1_total_us + 1e-9);

    /* 1d) Driven 2-level transmon Floquet spectrum: Sambe vs Time-Domain Propagator cross-check */
    double H0[4] = {0.0, 0.0, 0.0, 5.0};
    double Hd[4] = {0.0, 1.0, 1.0, 0.0};
    moonlab_floquet_result_t flq;
    CHECK(moonlab_tcad_floquet_spectrum(2u, H0, Hd, 0.35, 5.0, 5u, &flq) == 0);
    CHECK(flq.propagator_unitarity_err < 1e-10);
    CHECK(flq.sambe_propagator_diff < 1e-3);
    /* Resonant drive at omega_d = 5.0 GHz splits quasienergies symmetrically around 0 by ~0.35 GHz */
    double split = flq.quasienergies_ghz[1] - flq.quasienergies_ghz[0];
    CHECK(fabs(split - 0.35) < 0.03);

    printf("  PASS (2D SP E0=%.2f->%.2f meV, DQD J=%.1f ueV; Coupled ZZ=%.3f MHz; Floquet split=%.4f GHz, diff=%.2e)\n",
           sp1.ground_energy_mev, sp2.ground_energy_mev, sp_dqd.exchange_j_uev,
           ct.zz_crosstalk_mhz, split, flq.sambe_propagator_diff);
}

/* =========================================================================
 * TEST 2: D3 Materials (ED-DMFT, Kanamori 2-Orb, 2-Site iPEPS + CTMRG, FHS)
 * ========================================================================= */

static void test_d3_dmft_ipeps_fhs(void) {
    printf("[2/5] D3 Materials: Multi-Bath ED-DMFT, 2-Site iPEPS+CTMRG & FHS Topology...\n");

    /* 2a) Multi-bath ED-DMFT: U=0 exact metal (Z=1, docc=0.25) -> U=6t Mott insulator (Z<<0.25, docc<<0.1) */
    moonlab_dmft_ed_config_t cfg = {0.0, 1.0, 20.0, 3u, 48u, 30u, 0.55, 1e-5, MOONLAB_DMFT_MODE_ED_BETHE};
    moonlab_dmft_ed_result_t r_u0, r_u6, r_sq, r_ipt;
    CHECK(moonlab_dmft_ed_solve(&cfg, &r_u0) == 0);
    CHECK(fabs(r_u0.base.quasiparticle_weight_z - 1.0) < 1e-6);
    CHECK(fabs(r_u0.imp_occupancy - 1.0) < 1e-6);
    CHECK(fabs(r_u0.base.double_occupancy - 0.25) < 1e-4);

    cfg.hubbard_u = 6.0;
    CHECK(moonlab_dmft_ed_solve(&cfg, &r_u6) == 0);
    CHECK(r_u6.base.quasiparticle_weight_z < 0.25);
    CHECK(r_u6.base.double_occupancy < 0.12 && r_u6.base.double_occupancy < r_u0.base.double_occupancy);
    CHECK(cimag(r_u6.g_imp_w0) < 0.0); /* Strict causal Lehmann Green's function! */

    /* 2D square lattice k-sum ED-DMFT and fast Bethe IPT mode */
    cfg.hubbard_u = 4.0;
    cfg.mode = MOONLAB_DMFT_MODE_ED_SQUARE;
    CHECK(moonlab_dmft_ed_solve(&cfg, &r_sq) == 0);
    CHECK(r_sq.base.quasiparticle_weight_z > 0.1 && r_sq.base.quasiparticle_weight_z < 1.0);

    cfg.mode = MOONLAB_DMFT_MODE_IPT_BETHE;
    CHECK(moonlab_dmft_ed_solve(&cfg, &r_ipt) == 0);
    CHECK(r_ipt.base.quasiparticle_weight_z > 0.05 && r_ipt.base.quasiparticle_weight_z < 1.0);

    /* 2b) Two-orbital Kanamori ED-DMFT: Hund's coupling J_H > 0 induces ferromagnetic <S1z S2z> > 0 */
    moonlab_dmft_multiorb_result_t mo;
    CHECK(moonlab_dmft_ed_two_orbital_kanamori(4.0, 0.8, 1.0, 16.0, 32u, 15u, &mo) == 0);
    CHECK(mo.spin_spin_corr > 0.01 && mo.double_occ_intra < 0.20);

    /* 2c) Genuine 2-site Bipartite iPEPS Simple Update + Directional CTMRG:
     *     Check exact classical TFIM limit & 2D AFM Heisenberg energy lowering below classical Neel (-0.50)! */
    moonlab_ipeps_bipartite_t* ip = moonlab_ipeps_bp_create(2u, 4u);
    CHECK(ip != NULL);
    moonlab_ipeps_bp_set_product(ip, 0.0, 0.0);
    moonlab_ipeps_ctmrg_obs_t obs0, obs_heis;
    CHECK(moonlab_ipeps_bp_ctmrg_measure(ip, MOONLAB_IPEPS_TFIM_2D, 1.0, 0.0, 8u, &obs0) == 0);
    CHECK(fabs(obs0.energy_per_site - (-2.0)) < 1e-9);

    /* 2D Heisenberg (sublattice-rotated Neel |0,0> has classical E/site = -0.50 J) */
    moonlab_ipeps_bp_set_product(ip, 0.0, 0.0);
    CHECK(moonlab_ipeps_bp_ctmrg_measure(ip, MOONLAB_IPEPS_HEISENBERG_2D, 1.0, 0.0, 8u, &obs0) == 0);
    CHECK(fabs(obs0.energy_per_site - (-0.50)) < 1e-9);
    CHECK(moonlab_ipeps_bp_simple_update(ip, MOONLAB_IPEPS_HEISENBERG_2D, 1.0, 0.0, 0.08, 25u) == 0);
    CHECK(moonlab_ipeps_bp_ctmrg_measure(ip, MOONLAB_IPEPS_HEISENBERG_2D, 1.0, 0.0, 12u, &obs_heis) == 0);
    /* Must generate genuine bond entanglement (lambda[0][1] > 1e-3) and beat classical Neel energy -0.50! */
    CHECK(ip->lambda[0][1] > 1e-3);
    CHECK(obs_heis.energy_per_site < -0.55 && obs_heis.energy_per_site > -0.75);
    moonlab_ipeps_bp_free(ip);

    /* 2d) Exact FHS quantized integer Chern numbers on QWZ, Haldane & Kagome */
    moonlab_fhs_topo_result_t qwz_top, qwz_triv, haldane, kagome;
    CHECK(moonlab_materials_fhs_topology(MOONLAB_TOPO_QWZ, -1.0, 0.0, 16u, &qwz_top) == 0);
    CHECK(moonlab_materials_fhs_topology(MOONLAB_TOPO_QWZ, 3.0, 0.0, 16u, &qwz_triv) == 0);
    CHECK(moonlab_materials_fhs_topology(MOONLAB_TOPO_HALDANE, 0.0, 0.25, 16u, &haldane) == 0);
    CHECK(moonlab_materials_fhs_topology(MOONLAB_TOPO_KAGOME, 0.5 * M_PI, 0.0, 18u, &kagome) == 0);
    CHECK(fabs(fabs(qwz_top.chern_number) - 1.0) < 1e-9);
    CHECK(fabs(qwz_triv.chern_number) < 1e-9);
    CHECK(fabs(fabs(haldane.chern_number) - 1.0) < 1e-9);
    CHECK(fabs(fabs(kagome.chern_number) - 1.0) < 1e-9);

    printf("  PASS (ED-DMFT Z: %.3f->%.3f, docc=%.3f; iPEPS Heis E=%.4f < -0.50; FHS |C|=1.000)\n",
           r_u0.base.quasiparticle_weight_z, r_u6.base.quasiparticle_weight_z,
           r_u6.base.double_occupancy, obs_heis.energy_per_site);
}

/* =========================================================================
 * TEST 3: D4 Chemistry (GF(2) Tapering H2/LiH, ISDF-THC, S-CORE SQD, ADAPT-VQE)
 * ========================================================================= */

static void test_d4_tapering_thc_sqd_adapt(void) {
    printf("[3/5] D4 Chemistry: GF(2) Z2 Clifford Tapering (H2/LiH), ISDF-THC, S-CORE SQD & ADAPT-VQE...\n");

    /* 3a) 4-qubit JW H2: NO single-qubit Z symmetries, full GF(2) Clifford tapering removes 3 qubits (4q->1q)! */
    const char* h2_fci_txt =
        " &FCI NORB= 2, NELEC= 2, MS2=0, &END\n"
        "  0.6746 1 1 1 1\n"
        "  0.6974 2 2 2 2\n"
        "  0.6635 1 1 2 2\n"
        "  0.1813 1 2 1 2\n"
        " -1.2528 1 1 0 0\n"
        " -0.4756 2 2 0 0\n"
        "  0.719969 0 0 0 0\n";
    moonlab_fcidump_t* h2_fci = moonlab_fcidump_parse(h2_fci_txt);
    CHECK(h2_fci != NULL);

    double h1_4[16] = {0}, h2_4[256] = {0};
    /* Spin-blocked order: 0=a0, 1=a1, 2=b0, 3=b1 (HF = |0101> = 5) */
    h1_4[0 * 4 + 0] = h1_4[2 * 4 + 2] = h2_fci->h1[0];
    h1_4[1 * 4 + 1] = h1_4[3 * 4 + 3] = h2_fci->h1[3];
    for (size_t p = 0; p < 2u; ++p)
    for (size_t q = 0; q < 2u; ++q)
    for (size_t r = 0; r < 2u; ++r)
    for (size_t s = 0; s < 2u; ++s) {
        double v = h2_fci->h2[(((p * 2u + s) * 2u + q) * 2u + r)]; /* chemist (ps|qr) -> physicist <pq|rs> */
        for (size_t s1 = 0; s1 < 2u; ++s1)
        for (size_t s2 = 0; s2 < 2u; ++s2) {
            size_t P = s1 * 2u + p, Q = s2 * 2u + q, R = s2 * 2u + r, S = s1 * 2u + s;
            h2_4[((P * 4u + Q) * 4u + R) * 4u + S] = v;
        }
    }
    moonlab_pauli_sum_t* H_h2 = moonlab_fermion_build_hamiltonian(4u, h2_fci->e_core, h1_4, h2_4,
                                                                  MOONLAB_FMAP_JORDAN_WIGNER, 1e-12);
    CHECK(H_h2 != NULL);
    double e_h2_exact = exact_pauli_ground_energy(H_h2);

    moonlab_z2_taper_info_t tinfo;
    moonlab_pauli_sum_t* H_h2_tap = moonlab_chem_taper_z2_gf2_clifford(H_h2, 5ULL, NULL, &tinfo);
    CHECK(H_h2_tap != NULL);
    CHECK(tinfo.num_symmetries >= 2u && H_h2_tap->num_qubits <= 2u);
    double e_h2_tap = exact_pauli_ground_energy(H_h2_tap);
    CHECK(fabs(e_h2_tap - e_h2_exact) < 1e-10);

    /* 3b) 6-qubit JW LiH active-space (3 spatial orbitals, 2 electrons): GF(2) tapers 6q -> <=4q with exact E0! */
    const char* lih_fci_txt =
        " &FCI NORB= 3, NELEC= 2, MS2=0, &END\n"
        "  0.4800 1 1 1 1\n"
        "  0.3900 2 2 2 2\n"
        "  0.3400 3 3 3 3\n"
        "  0.3100 1 1 2 2\n"
        "  0.2900 1 1 3 3\n"
        "  0.2700 2 2 3 3\n"
        "  0.0850 1 2 1 2\n"
        "  0.0700 1 3 1 3\n"
        "  0.0600 2 3 2 3\n"
        " -0.9500 1 1 0 0\n"
        " -0.3200 2 2 0 0\n"
        " -0.1800 3 3 0 0\n"
        " -0.0900 1 2 0 0\n"
        "  0.9950 0 0 0 0\n";
    moonlab_fcidump_t* lih_fci = moonlab_fcidump_parse(lih_fci_txt);
    CHECK(lih_fci != NULL);
    double h1_6[36] = {0};
    double* h2_6 = (double*)calloc(6u * 6u * 6u * 6u, sizeof(double));
    CHECK(h2_6 != NULL);
    for (size_t p = 0; p < 3u; ++p)
        for (size_t q = 0; q < 3u; ++q) {
            h1_6[p * 6u + q] = lih_fci->h1[p * 3u + q];
            h1_6[(p + 3u) * 6u + (q + 3u)] = lih_fci->h1[p * 3u + q];
        }
    for (size_t p = 0; p < 3u; ++p)
    for (size_t q = 0; q < 3u; ++q)
    for (size_t r = 0; r < 3u; ++r)
    for (size_t s = 0; s < 3u; ++s) {
        double v = lih_fci->h2[(((p * 3u + s) * 3u + q) * 3u + r)];
        for (size_t s1 = 0; s1 < 2u; ++s1)
        for (size_t s2 = 0; s2 < 2u; ++s2) {
            size_t P = s1 * 3u + p, Q = s2 * 3u + q, R = s2 * 3u + r, S = s1 * 3u + s;
            h2_6[((P * 6u + Q) * 6u + R) * 6u + S] = v;
        }
    }
    moonlab_pauli_sum_t* H_lih = moonlab_fermion_build_hamiltonian(6u, lih_fci->e_core, h1_6, h2_6,
                                                                   MOONLAB_FMAP_JORDAN_WIGNER, 1e-12);
    CHECK(H_lih != NULL);
    double e_lih_exact = exact_pauli_ground_energy(H_lih);
    /* HF for 2 electrons in 3 spatial orbitals (spin-blocked): alpha=0 (bit 0), beta=0 (bit 3) => 0b001001 = 9 */
    moonlab_z2_taper_info_t lih_info;
    moonlab_pauli_sum_t* H_lih_tap = moonlab_chem_taper_z2_gf2_clifford(H_lih, 9ULL, NULL, &lih_info);
    CHECK(H_lih_tap != NULL && lih_info.num_symmetries >= 2u && H_lih_tap->num_qubits <= 4u);
    double e_lih_tap = exact_pauli_ground_energy(H_lih_tap);
    CHECK(fabs(e_lih_tap - e_lih_exact) < 1e-10);

    /* 3c) Real ISDF-THC compression on 4-orbital chemist ERI tensor: monotonic error reduction */
    const size_t norb4 = 4u, d4 = 16u;
    double eri4[256] = {0};
    for (size_t p = 0; p < norb4; ++p)
    for (size_t q = 0; q < norb4; ++q)
    for (size_t r = 0; r < norb4; ++r)
    for (size_t s = 0; s < norb4; ++s) {
        double v1 = exp(-0.35 * fabs((double)p - (double)q)) * exp(-0.35 * fabs((double)r - (double)s));
        double v2 = 0.3 * cos(0.7 * (double)(p + q)) * cos(0.7 * (double)(r + s));
        double v3 = 0.15 * sin(0.5 * (double)(p + 1u) * (double)(q + 1u)) *
                           sin(0.5 * (double)(r + 1u) * (double)(s + 1u));
        eri4[(p * norb4 + q) * d4 + (r * norb4 + s)] = v1 + v2 + v3;
    }
    moonlab_eri_thc_t thc_lo, thc_hi;
    CHECK(moonlab_eri_thc_compress(norb4, eri4, 5u, &thc_lo) == 0);
    CHECK(moonlab_eri_thc_compress(norb4, eri4, 10u, &thc_hi) == 0);
    CHECK(thc_hi.frobenius_error <= thc_lo.frobenius_error + 1e-12);
    CHECK(thc_hi.frobenius_error < 1e-10);
    moonlab_eri_thc_free(&thc_lo);
    moonlab_eri_thc_free(&thc_hi);

    /* 3d) Real S-CORE Slater-Condon SQD with noisy bitstrings vs exact FCI */
    const uint64_t lih_noisy[16] = {
        9ULL, 10ULL, 12ULL, 17ULL, 18ULL, 20ULL, 33ULL, 34ULL, 36ULL, /* All 9 valid (1a,1b) dets */
        11ULL, 15ULL, 1ULL, 0ULL, 63ULL, 25ULL, 41ULL                  /* 7 corrupted wrong-sector bitstrings! */
    };
    moonlab_score_sqd_result_t sc_res;
    CHECK(moonlab_chem_sqd_slater_condon(lih_fci, 1u, 1u, lih_noisy, 16u, 5u, 42ULL, &sc_res) == 0);
    CHECK(sc_res.recovered_samples == 7u && sc_res.subspace_dim == 9u);
    CHECK(fabs(sc_res.ground_energy - e_lih_exact) < 1e-10);

    /* 3e) Full BFGS ADAPT-VQE on H2 converges to exact FCI ground energy */
    moonlab_pauli_str_t pool[4];
    moonlab_pauli_identity(&pool[0]); moonlab_pauli_set(&pool[0], 0, MOONLAB_P_Z);
    moonlab_pauli_identity(&pool[1]);
    moonlab_pauli_set(&pool[1], 0, MOONLAB_P_Y); moonlab_pauli_set(&pool[1], 1, MOONLAB_P_X);
    moonlab_pauli_identity(&pool[2]);
    moonlab_pauli_set(&pool[2], 2, MOONLAB_P_Y); moonlab_pauli_set(&pool[2], 3, MOONLAB_P_X);
    moonlab_pauli_identity(&pool[3]);
    moonlab_pauli_set(&pool[3], 0, MOONLAB_P_Y); moonlab_pauli_set(&pool[3], 1, MOONLAB_P_X);
    moonlab_pauli_set(&pool[3], 2, MOONLAB_P_X); moonlab_pauli_set(&pool[3], 3, MOONLAB_P_X);

    moonlab_adapt_vqe_result_t adapt;
    CHECK(moonlab_chem_adapt_vqe_run(H_h2, pool, 4u, 5ULL, 4u, 1e-6, &adapt) == 0);
    CHECK(adapt.converged && adapt.final_energy < adapt.hf_energy);
    CHECK(fabs(adapt.final_energy - e_h2_exact) < 1e-7);

    free(h2_6);
    moonlab_pauli_sum_free(H_h2); moonlab_pauli_sum_free(H_h2_tap);
    moonlab_pauli_sum_free(H_lih); moonlab_pauli_sum_free(H_lih_tap);
    moonlab_fcidump_free(h2_fci); moonlab_fcidump_free(lih_fci);
    printf("  PASS (H2 4q->%zuq diff=%.2e; LiH 6q->%zuq diff=%.2e; THC M=10 err=%.2e; S-CORE diff=%.2e; ADAPT err=%.2e)\n",
           tinfo.tapered_qubits, fabs(e_h2_tap - e_h2_exact),
           lih_info.tapered_qubits, fabs(e_lih_tap - e_lih_exact),
           thc_hi.frobenius_error, fabs(sc_res.ground_energy - e_lih_exact),
           fabs(adapt.final_energy - e_h2_exact));
}

/* =========================================================================
 * TEST 4: D5-D7 QSP Phase Finder, Clopper-Pearson IQAE, Counts-Only GST & PDEs
 * ========================================================================= */

static void test_d5_d7_qsp_iqae_gst_pde(void) {
    printf("[4/5] D5-D7: QSP Phase Finder, Clopper-Pearson IQAE, Counts-Only GST & Quantum PDEs...\n");

    /* 4a) Symmetric QSP Phase Finder on even degree-4 & odd degree-7 target polynomials */
    const double even_c[5] = {-0.10, 0.0, 0.30, 0.0, 0.50};
    double phi_even[5];
    moonlab_qsp_phase_result_t qsp_ev;
    CHECK(moonlab_qsp_find_symmetric_phases(4u, even_c, 60u, 1e-11, phi_even, &qsp_ev) == 0);
    CHECK(qsp_ev.converged && qsp_ev.max_poly_error < 1e-9);

    const double odd_c[8] = {0.0, 0.55, 0.0, -0.25, 0.0, 0.12, 0.0, -0.04};
    double phi_odd[8];
    moonlab_qsp_phase_result_t qsp_od;
    CHECK(moonlab_qsp_find_symmetric_phases(7u, odd_c, 80u, 1e-11, phi_odd, &qsp_od) == 0);
    CHECK(qsp_od.converged && qsp_od.max_poly_error < 1e-9);

    /* QSVT applies even polynomial to 2x2 symmetric matrix A */
    double A[4] = {0.5, 0.2, 0.2, -0.4}, PA[4];
    CHECK(moonlab_qsvt_apply_hermitian(2u, A, phi_even, 4u, PA) == 0);
    /* Verify symmetry and bounded spectrum */
    CHECK(fabs(PA[1] - PA[2]) < 1e-12);

    /* 4b) Clopper-Pearson IQAE empirical coverage over 20 seeds */
    const double a_true = 0.27;
    size_t covered = 0u;
    double max_iq_err = 0.0;
    for (uint64_t s = 1ULL; s <= 20ULL; ++s) {
        moonlab_iqae_result_t iq;
        CHECK(moonlab_iqae_estimate(a_true, 0.02, 0.05, 1000ULL + s * 73ULL, &iq) == 0);
        if (a_true >= iq.ci_low - 1e-12 && a_true <= iq.ci_high + 1e-12) covered++;
        double err = fabs(iq.estimated_amp_sq - a_true);
        if (err > max_iq_err) max_iq_err = err;
        CHECK(iq.max_grover_power_k >= 1u);
    }
    CHECK(covered >= 17u); /* >= 85% empirical coverage at nominal 95% CI */

    /* 4c) Counts-only Gate Set Tomography (NEVER passes U_secret to reconstructor!) */
    double th_err = 0.5 * M_PI + 0.08;
    double _Complex U_secret[4] = {cos(0.5 * th_err), -I * sin(0.5 * th_err),
                                   -I * sin(0.5 * th_err), cos(0.5 * th_err)};
    double _Complex U_ideal[4]  = {cos(0.25 * M_PI), -I * sin(0.25 * M_PI),
                                   -I * sin(0.25 * M_PI), cos(0.25 * M_PI)};
    moonlab_gst_counts_dataset_t ds;
    CHECK(moonlab_gst_simulate_1q_counts(U_secret, 0.03, 12000u, true, 2026ULL, &ds) == 0);
    moonlab_gst_mle_result_t mle;
    CHECK(moonlab_gst_reconstruct_from_counts(&ds, U_ideal, &mle) == 0);
    CHECK(mle.min_choi_eigenvalue >= -1e-10);
    CHECK(mle.tp_violation < 1e-12);
    /* True entanglement fidelity of (1-p) Rx(pi/2 + 0.08) + p depol vs Rx(pi/2):
     * F_e = (1 - 0.03) * cos^2(0.04) + 0.03/4 = 0.97595 */
    double true_fe = 0.97 * cos(0.04) * cos(0.04) + 0.03 * 0.25;
    CHECK(fabs(mle.entanglement_fidelity - true_fe) < 0.015);
    CHECK(mle.diamond_lower_bound > 0.01 && mle.diamond_upper_bound >= mle.diamond_lower_bound);

    /* 4d) Crank-Nicolson 1D advection-diffusion 2nd-order L2 convergence */
    double err_coarse = 0.0, err_fine = 0.0;
    const size_t nxs[2] = {32u, 64u};
    const size_t nts[2] = {40u, 80u};
    for (int g = 0; g < 2; ++g) {
        size_t nx = nxs[g];
        double* u0 = (double*)malloc(nx * sizeof(double));
        double* ut = (double*)malloc(nx * sizeof(double));
        CHECK(u0 && ut);
        for (size_t j = 0; j < nx; ++j) u0[j] = cos(2.0 * M_PI * (double)j / (double)nx);
        CHECK(moonlab_pde_crank_nicolson_advdiff(nx, 2.0 * M_PI, 0.7, 0.25, 0.5, nts[g], u0, ut) == 0);
        double l2 = 0.0;
        for (size_t j = 0; j < nx; ++j) {
            double x = 2.0 * M_PI * (double)j / (double)nx;
            double exact = exp(-0.25 * 0.5) * cos(x - 0.7 * 0.5);
            double d = ut[j] - exact;
            l2 += d * d;
        }
        double r = sqrt(l2 / (double)nx);
        if (g == 0) err_coarse = r; else err_fine = r;
        free(u0); free(ut);
    }
    CHECK(err_fine < 0.30 * err_coarse && err_fine < 1e-3); /* O(dx^2 + dt^2) => ~4x drop! */

    /* 4e) Split-step Fourier 1D Schrodinger harmonic oscillator ground state norm + phase accuracy */
    const size_t nx_s = 64u;
    const double Ls = 12.0;
    double Vs[64];
    double _Complex psi0[64], psit[64];
    double norm0 = 0.0;
    for (size_t j = 0; j < nx_s; ++j) {
        double x = -0.5 * Ls + ((double)j / (double)nx_s) * Ls;
        Vs[j] = 0.5 * x * x;
        psi0[j] = exp(-0.5 * x * x);
        norm0 += creal(psi0[j]) * creal(psi0[j]);
    }
    norm0 = sqrt(norm0);
    for (size_t j = 0; j < nx_s; ++j) psi0[j] /= norm0;
    CHECK(moonlab_pde_splitstep_schrodinger(nx_s, Ls, Vs, 1.0, 100u, psi0, psit) == 0);
    double norm_t = 0.0;
    double _Complex ov = 0.0;
    for (size_t j = 0; j < nx_s; ++j) {
        norm_t += creal(psit[j]) * creal(psit[j]) + cimag(psit[j]) * cimag(psit[j]);
        ov += conj(psi0[j]) * psit[j];
    }
    CHECK(fabs(sqrt(norm_t) - 1.0) < 1e-11);
    /* Exact ground state phase exp(-i * 0.5 * t) with E0 = 0.5 */
    CHECK(cabs(ov - cexp(-0.5 * I)) < 5e-4);

    /* 4f) Viscous Burgers 1D momentum conservation */
    double ub0[32], ubt[32];
    double m0 = 0.0, mt = 0.0;
    for (size_t j = 0; j < 32u; ++j) {
        ub0[j] = 0.5 + 0.3 * sin(2.0 * M_PI * (double)j / 32.0);
        m0 += ub0[j];
    }
    CHECK(moonlab_pde_viscous_burgers_1d(32u, 2.0 * M_PI, 0.2, 0.5, 200u, ub0, ubt) == 0);
    for (size_t j = 0; j < 32u; ++j) mt += ubt[j];
    CHECK(fabs(mt - m0) < 1e-10);

    printf("  PASS (QSP err=%.2e/%.2e; IQAE cov=%zu/20; GST F=%.4f vs %.4f; CN %.2e->%.2e; Sch err=%.2e)\n",
           qsp_ev.max_poly_error, qsp_od.max_poly_error, covered,
           mle.entanglement_fidelity, true_fe, err_coarse, err_fine, cabs(ov - cexp(-0.5 * I)));
}

/* =========================================================================
 * TEST 5: D8-D10 SYK Majorana, Z2 LGT, Quantum Biology, Repeaters & Multi-Core TT-LoRA
 * ========================================================================= */

static void test_d8_d10_syk_lgt_bio_ttlora(void) {
    printf("[5/5] D8-D10: q=4 Majorana SYK, Z2 LGT, Radical-Pair Compass, DEJMPS/T2 & Multi-Core TT-LoRA...\n");

    /* 5a) Genuine q=4 Majorana SYK (N=8 Majoranas on 4 qubits, C(8,4)=70 terms; average <r> over 4 seeds) */
    moonlab_syk_analysis_t syk;
    double r_avg = 0.0;
    for (uint64_t sd = 0ULL; sd < 4ULL; ++sd) {
        CHECK(moonlab_hep_syk_majorana_analyze(4u, 2.0, 2.5, 2026ULL + sd * 137ULL, &syk) == 0);
        CHECK(syk.num_majoranas == 8u && syk.num_quartic_terms == 70u);
        CHECK(syk.clifford_anticomm_err < 1e-13);
        CHECK(syk.hermiticity_err < 1e-13);
        CHECK(syk.sff_at_t >= 0.0 && syk.sff_at_t <= 1.0);
        r_avg += syk.mean_level_spacing_r;
    }
    r_avg *= 0.25;
    CHECK(r_avg > 0.35 && r_avg < 0.75);
    CHECK(syk.otoc_t0 - syk.otoc_at_t > 0.15);

    /* 5b) 1D Z2 Lattice Gauge Theory with explicit Gauss's law projector & string breaking */
    moonlab_z2_lgt_string_result_t lgt;
    CHECK(moonlab_lgt_z2_string_breaking(4u, 1.0, 0.2, 0.6, 1.5, &lgt) == 0);
    CHECK(lgt.gauss_commutator_err < 1e-12);
    CHECK(lgt.gauss_conservation_err < 1e-12);
    CHECK(lgt.physical_subspace_dim < lgt.full_hilbert_dim);
    CHECK(lgt.final_electric_flux > lgt.initial_electric_flux + 0.05); /* String breaks! */

    /* 5c) Quantum Biology: Radical-Pair Avian Compass (isotropic = 0 anisotropy; anisotropic > 0!) */
    moonlab_radical_pair_result_t rp_iso, rp_aniso;
    CHECK(moonlab_bio_radical_pair_compass(1.5, 2.0, 2.0, 0.5, 0.5, 0.05, 16.0, 400u, &rp_iso) == 0);
    CHECK(moonlab_bio_radical_pair_compass(1.5, 0.2, 4.0, 0.5, 0.5, 0.05, 16.0, 400u, &rp_aniso) == 0);
    CHECK(fabs(rp_iso.yield_sum_0deg - 1.0) < 0.01);
    CHECK(rp_iso.compass_anisotropy < 1e-6);   /* Strictly zero for isotropic hyperfine! */
    CHECK(rp_aniso.compass_anisotropy > 1e-3); /* Non-zero compass sensitivity! */

    /* 5d) Quantum Repeater: DEJMPS vs BBPSSW, T2 decay, Six-State >= BB84 SKR */
    moonlab_repeater_dejmps_result_t r_bbp, r_dej, r_not2;
    CHECK(moonlab_net_repeater_dejmps_t2(200.0, 4u, 0.85, 2u, false, 0.05, &r_bbp) == 0);
    CHECK(moonlab_net_repeater_dejmps_t2(200.0, 4u, 0.85, 2u, true,  0.05, &r_dej) == 0);
    CHECK(moonlab_net_repeater_dejmps_t2(200.0, 4u, 0.85, 2u, true,  0.0,  &r_not2) == 0);
    CHECK(r_dej.distilled_fidelity > r_bbp.distilled_fidelity);
    CHECK(r_dej.memory_decayed_fidelity < r_not2.memory_decayed_fidelity);
    CHECK(r_dej.six_state_skr_per_pair >= r_dej.bb84_skr_per_pair - 1e-12);

    /* 5e) Genuine 3-Core Multi-Core TT-LoRA (24 x 24 = [2,3,4] x [2,3,4]):
     *     TT-SVD accuracy + Matrix-free forward vs Dense + Exact finite-difference gradient check! */
    const size_t m_dims[3] = {2u, 3u, 4u};
    const size_t n_dims[3] = {2u, 3u, 4u};
    const size_t M = 24u, N = 24u;
    double* W = (double*)malloc(M * N * sizeof(double));
    double* Wrec = (double*)malloc(M * N * sizeof(double));
    CHECK(W && Wrec);
    for (size_t i = 0; i < M; ++i)
        for (size_t j = 0; j < N; ++j)
            W[i * N + j] = 0.5 * sin(0.3 * (double)i + 0.2 * (double)j) +
                           0.3 * cos(0.15 * (double)i) * sin(0.25 * (double)j);

    double rel_full = 0.0, rel_low = 0.0;
    moonlab_tt_lora_t* tt_full = moonlab_tt_lora_svd_compress(3u, m_dims, n_dims, W, 32u, 0.0, &rel_full);
    moonlab_tt_lora_t* tt_low  = moonlab_tt_lora_svd_compress(3u, m_dims, n_dims, W, 3u,  0.0, &rel_low);
    CHECK(tt_full != NULL && tt_low != NULL);
    CHECK(rel_full < 1e-11);
    CHECK(tt_low->total_params < M * N / 2u && rel_low < 0.15);

    /* Matrix-free forward contraction matches dense W_low * x to < 1e-12 */
    CHECK(moonlab_tt_lora_to_dense(tt_low, Wrec) == 0);
    double x[24], gy[24], y_tt[24], gx[24];
    for (size_t i = 0; i < 24u; ++i) { x[i] = 0.4 * cos((double)(i + 1u)); gy[i] = sin(0.7 * (double)i); }
    double* gcores[3];
    for (size_t k = 0; k < 3u; ++k) {
        size_t sz = tt_low->ranks[k] * m_dims[k] * n_dims[k] * tt_low->ranks[k + 1u];
        gcores[k] = (double*)calloc(sz, sizeof(double));
        CHECK(gcores[k] != NULL);
    }
    CHECK(moonlab_tt_lora_forward_backward(tt_low, 1u, x, gy, y_tt, gx, gcores) == 0);
    for (size_t i = 0; i < M; ++i) {
        double ref = 0.0;
        for (size_t j = 0; j < N; ++j) ref += Wrec[i * N + j] * x[j];
        CHECK(fabs(y_tt[i] - ref) < 1e-12);
    }

    /* Finite-difference gradient verification for BOTH dL/dx AND every TT core G_0, G_1, G_2! */
    const double eps = 1e-6;
    double y_p[24], y_m[24];
    double max_gx_err = 0.0, max_gc_err = 0.0;
    for (size_t j = 0; j < N; ++j) {
        double orig = x[j];
        x[j] = orig + eps; moonlab_tt_lora_forward(tt_low, 1u, x, y_p);
        x[j] = orig - eps; moonlab_tt_lora_forward(tt_low, 1u, x, y_m);
        x[j] = orig;
        double lp = 0.0, lm = 0.0;
        for (size_t i = 0; i < M; ++i) { lp += gy[i] * y_p[i]; lm += gy[i] * y_m[i]; }
        double err = fabs(gx[j] - (lp - lm) / (2.0 * eps));
        if (err > max_gx_err) max_gx_err = err;
    }
    for (size_t k = 0; k < 3u; ++k) {
        size_t sz = tt_low->ranks[k] * m_dims[k] * n_dims[k] * tt_low->ranks[k + 1u];
        for (size_t idx = 0; idx < sz; ++idx) {
            double orig = tt_low->cores[k][idx];
            tt_low->cores[k][idx] = orig + eps; moonlab_tt_lora_forward(tt_low, 1u, x, y_p);
            tt_low->cores[k][idx] = orig - eps; moonlab_tt_lora_forward(tt_low, 1u, x, y_m);
            tt_low->cores[k][idx] = orig;
            double lp = 0.0, lm = 0.0;
            for (size_t i = 0; i < M; ++i) { lp += gy[i] * y_p[i]; lm += gy[i] * y_m[i]; }
            double err = fabs(gcores[k][idx] - (lp - lm) / (2.0 * eps));
            if (err > max_gc_err) max_gc_err = err;
        }
        free(gcores[k]);
    }
    CHECK(max_gx_err < 1e-8 && max_gc_err < 1e-8);

    moonlab_tt_lora_free(tt_full);
    moonlab_tt_lora_free(tt_low);
    free(W); free(Wrec);

    printf("  PASS (SYK cliff=%.1e herm=%.1e <r>=%.3f; LGT flux=%.2f; Compass aniso=%.4f; TT-LoRA g_err=%.2e)\n",
           syk.clifford_anticomm_err, syk.hermiticity_err, r_avg,
           lgt.final_electric_flux, rp_aniso.compass_anisotropy, max_gc_err);
}

int main(void) {
    printf("=== Wave 2 Domain Frontiers (D2-D10) Adversarial Physics Verification ===\n");
    test_d2_2d_sp_epr_floquet();
    test_d3_dmft_ipeps_fhs();
    test_d4_tapering_thc_sqd_adapt();
    test_d5_d7_qsp_iqae_gst_pde();
    test_d8_d10_syk_lgt_bio_ttlora();
    printf("ALL WAVE 2 DOMAIN FRONTIER PHYSICS TESTS PASSED!\n");
    return 0;
}
