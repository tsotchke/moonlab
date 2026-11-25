/**
 * @file test_domains_fab_materials_chem.c
 * @brief ICC Verification for D2 (Chip Fab/TCAD/Multi-Modality), D3 (DMFT/Wannier90/FlatBand/LGT),
 *        and D4 (FCIDUMP/SQD/SKQD/AIMD/ADAPT-VQE/Vibronic Holstein).
 */

#include "../../src/applications/chip_fab_tcad.h"
#include "../../src/algorithms/materials/materials_frontier.h"
#include "../../src/algorithms/chemistry/chemistry_frontier.h"
#include "../../src/algorithms/chemistry/fermion_maps.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(expr)                                                                            \
    do {                                                                                       \
        if (!(expr)) {                                                                         \
            fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #expr);         \
            exit(1);                                                                           \
        }                                                                                      \
    } while (0)

static void test_d2_chip_fab_and_multimodality(void) {
    printf("Testing D2 Chip Fab TCAD (Transmon/Fluxonium/pyEPR/TLS/LASIQ/SiGe) & Multi-Modality...\n");
    /* 1) Transmon E_J/E_C = 50 -> f_01 ~ sqrt(8*E_J*E_C) - E_C ~ 5.0 GHz, anharm ~ -E_C = -0.25 GHz! */
    moonlab_transmon_spectrum_t tr;
    CHECK(moonlab_tcad_transmon_solve(12.5, 0.25, 0.0, 12u, &tr) == 0);
    CHECK(tr.freq_01_ghz > 4.5 && tr.freq_01_ghz < 5.1);
    CHECK(tr.anharmonicity_ghz < -0.20 && tr.anharmonicity_ghz > -0.35);
    CHECK(tr.charge_dispersion_ghz < 1e-4); /* Exponential charge-noise suppression in transmon regime! */

    /* 2) Fluxonium at half-flux sweet spot (phi_ext = pi) has smaller f_01 and large positive anharmonicity! */
    moonlab_fluxonium_spectrum_t fl;
    CHECK(moonlab_tcad_fluxonium_solve(4.0, 1.0, 0.5, M_PI, 24u, &fl) == 0);
    CHECK(fl.freq_01_ghz > 0.05 && fl.freq_01_ghz < 2.0 && fl.anharmonicity_ghz > 1.0);

    /* 3) pyEPR + TLS interface loss budget */
    moonlab_epr_result_t epr;
    CHECK(moonlab_tcad_pyepr_extract(12.5, 5.0, 7.0, 0.98, 0.02, 80.0, 1.0, &epr) == 0);
    CHECK(epr.self_kerr_q_mhz > 200.0 && epr.cross_kerr_chi_mhz > 5.0 && epr.purcell_t1_us > 50.0);

    moonlab_tls_t1_budget_t tls;
    CHECK(moonlab_tcad_tls_t1_budget(5.0, 2e-4, 2e-3, 1e-4, 1e-3, 5e-4, 1e-3, 0.9, 1e-7, epr.purcell_t1_us, &tls) == 0);
    CHECK(tls.total_t1_us > 10.0 && tls.total_t1_us < epr.purcell_t1_us);

    /* 4) Heavy-hex fab yield MC: LASIQ laser annealing dramatically boosts collision-free yield! */
    moonlab_fab_yield_result_t fy;
    CHECK(moonlab_tcad_fab_yield_mc(27u, 5.0, -0.30, 3.5, 0.3, 400u, 2026ULL, &fy) == 0);
    CHECK(fy.collision_free_yield_lasiq > fy.collision_free_yield_raw);
    CHECK(fy.avg_collisions_lasiq < fy.avg_collisions_raw);

    /* 5) Si/SiGe valley splitting + Rydberg + Trapped Ion + Photonic Ryser Permanent & GKP */
    moonlab_sige_valley_result_t sv;
    CHECK(moonlab_tcad_sige_valley_splitting(10.0, 10.0, 0.3, 200u, 99ULL, &sv) == 0);
    CHECK(sv.ground_energy_mev > 0.0 && sv.mean_valley_splitting_uev > 5.0);

    moonlab_rydberg_result_t ryd;
    CHECK(moonlab_hw_rydberg_blockade(862.69, 2.0, 4.0, 0.002, &ryd) == 0);
    CHECK(ryd.blockaded && ryd.cz_fidelity_est > 0.99);

    moonlab_trapped_ion_result_t ion;
    CHECK(moonlab_hw_trapped_ion_ms_gate(50.0, 100.0, 0.1, 200.0, &ion) == 0);
    CHECK(ion.ms_gate_fidelity > 0.99);

    /* Exact permanent of 3x3 matrix [[1,2,3],[4,5,6],[7,8,9]] = 1*(45+48)+2*(36+42)+3*(32+35) = 93+156+201 = 450! */
    double _Complex m3[9] = {1,2,3, 4,5,6, 7,8,9};
    double _Complex perm = moonlab_photonic_permanent_ryser(3u, m3);
    CHECK(cabs(perm - 450.0) < 1e-11);
    double gkp_hi = moonlab_photonic_gkp_logical_error(15.0, 0.01);
    double gkp_lo = moonlab_photonic_gkp_logical_error(6.0, 0.05);
    CHECK(gkp_hi < gkp_lo);
    printf("  ok (Transmon f01=%.3fGHz alpha=%.3fGHz; LASIQ yield %.1f%%->%.1f%%; Ryser perm=%.1f)\n",
           tr.freq_01_ghz, tr.anharmonicity_ghz,
           100.0 * fy.collision_free_yield_raw, 100.0 * fy.collision_free_yield_lasiq, creal(perm));
}

static void test_d3_materials_and_lgt(void) {
    printf("Testing D3 Materials (DMFT Mott transition, Wannier90, Flat-Band D_s >= |C|, Schwinger & SU(N) LGT)...\n");
    /* 1) DMFT Mott transition: metal at U=0 (Z=1) -> strongly correlated / Mott insulator at U=6*t (Z << 1)! */
    moonlab_dmft_result_t d_metal, d_mott;
    CHECK(moonlab_dmft_hubbard_bethe(0.0, 1.0, 20.0, 64u, 60u, &d_metal) == 0);
    CHECK(moonlab_dmft_hubbard_bethe(6.0, 1.0, 20.0, 64u, 60u, &d_mott) == 0);
    CHECK(fabs(d_metal.quasiparticle_weight_z - 1.0) < 1e-6);
    CHECK(d_mott.quasiparticle_weight_z < 0.35 && d_mott.quasiparticle_weight_z < d_metal.quasiparticle_weight_z);

    /* 2) Wannier90 *_hr.dat parser */
    const char* hr =
        "Wannier90 graphene toy\n2\n3\n1 1 1\n"
        " 0  0  0  1  2  -2.70  0.00\n"
        " 1  0  0  1  2  -2.70  0.00\n"
        " 0  1  0  1  2  -2.70  0.00\n";
    moonlab_wannier90_model_t* w90 = moonlab_wannier90_parse_hr_dat(hr);
    CHECK(w90 != NULL && w90->num_wann == 2u && w90->num_terms == 3u);
    CHECK(fabs(creal(w90->terms[0].hop) - (-2.70)) < 1e-12);
    moonlab_wannier90_free(w90);

    /* 3) Peotta-Torma topological flat-band superfluid weight bound: D_s^{geom} >= (2*Delta/pi)*|C|! */
    moonlab_flatband_geom_result_t fb;
    CHECK(moonlab_materials_flatband_superfluid(-1.0, 0.5, 48u, &fb) == 0);
    CHECK(fabs(fabs(fb.chern_number) - 1.0) < 0.02); /* Exact |C| == 1 topological Chern phase! */
    CHECK(fb.superfluid_weight_geom >= fb.topological_lower_bound - 1e-6);

    /* 4) U(1) Schwinger model mass gap & SU(2)/SU(3) plaquette */
    moonlab_schwinger_result_t sch;
    CHECK(moonlab_lgt_schwinger_exact(4u, 0.5, 1.0, 1.0, &sch) == 0);
    CHECK(sch.mass_gap > 0.5);
    double e2 = 0.0, p2 = 0.0, e3 = 0.0, p3 = 0.0;
    CHECK(moonlab_lgt_sun_plaquette(2u, 1.0, &e2, &p2) == 0);
    CHECK(moonlab_lgt_sun_plaquette(3u, 1.0, &e3, &p3) == 0);
    CHECK(e2 > 0.0 && p2 > 0.0 && e3 > 0.0 && p3 > 0.0);
    printf("  ok (DMFT Z: %.3f->%.3f; QWZ |C|=%.3f D_s=%.4f>=%.4f; Schwinger gap=%.4f)\n",
           d_metal.quasiparticle_weight_z, d_mott.quasiparticle_weight_z,
           fabs(fb.chern_number), fb.superfluid_weight_geom, fb.topological_lower_bound, sch.mass_gap);
}

static double harmonic_pes(double r, void* ctx) {
    (void)ctx;
    double dr = r - 0.74;
    return -1.13 + 0.5 * 2.0 * dr * dr; /* Exact force F = -dE/dR = -2*(r - 0.74) */
}

static void test_d4_chemistry_frontier(void) {
    printf("Testing D4 Chemistry (FCIDUMP, SQD+recovery, SKQD, AIMD forces, ADAPT-VQE, Vibronic Holstein)...\n");
    const char* fci_txt =
        " &FCI NORB= 2, NELEC= 2, MS2=0, &END\n"
        "  0.6746 1 1 1 1\n"
        "  0.6974 2 2 2 2\n"
        "  0.6635 1 1 2 2\n"
        "  0.1813 1 2 1 2\n"
        " -1.2528 1 1 0 0\n"
        " -0.4756 2 2 0 0\n"
        "  0.719969 0 0 0 0\n";
    moonlab_fcidump_t* fci = moonlab_fcidump_parse(fci_txt);
    CHECK(fci != NULL && fci->norb == 2u && fci->nelec == 2u);
    CHECK(fabs(fci->e_core - 0.719969) < 1e-6 && fabs(fci->h1[0] - (-1.2528)) < 1e-6);

    /* Build 4-spin-orbital H2 Hamiltonian in JW and run SQD + SKQD + ADAPT-VQE! */
    double h1[16] = {0}, h2[256] = {0};
    h1[0] = h1[10] = fci->h1[0];
    h1[5] = h1[15] = fci->h1[3];
    h2[((0*4+2)*4+2)*4+0] = h2[((2*4+0)*4+0)*4+2] = 0.6746;
    h2[((1*4+3)*4+3)*4+1] = h2[((3*4+1)*4+1)*4+3] = 0.6974;
    h2[((0*4+3)*4+3)*4+0] = h2[((3*4+0)*4+0)*4+3] = 0.6635;
    h2[((1*4+2)*4+2)*4+1] = h2[((2*4+1)*4+1)*4+2] = 0.6635;
    h2[((0*4+2)*4+3)*4+1] = h2[((2*4+0)*4+1)*4+3] = 0.1813;
    h2[((1*4+3)*4+2)*4+0] = h2[((3*4+1)*4+0)*4+2] = 0.1813;

    moonlab_pauli_sum_t* H = moonlab_fermion_build_hamiltonian(4u, fci->e_core, h1, h2, MOONLAB_FMAP_JORDAN_WIGNER, 1e-12);
    CHECK(H != NULL);

    /* SQD with 2 exact determinants (|0101>=5, |1010>=10) + 1 noisy wrong-weight sample (|1110>=14 -> recovered!) */
    const uint64_t samples[3] = {5ULL, 10ULL, 14ULL};
    moonlab_sqd_result_t sqd;
    CHECK(moonlab_chem_sqd_solve(H, 2u, samples, 3u, &sqd) == 0);
    CHECK(sqd.recovered_configs == 1u && sqd.ground_energy < -1.13);

    /* SKQD Krylov starting from HF |0101> = 5 converges to EXACT FCI ground energy! */
    double e_skqd = 0.0;
    CHECK(moonlab_chem_skqd_solve(H, 5ULL, 4u, &e_skqd) == 0);
    CHECK(fabs(e_skqd - sqd.ground_energy) < 1e-10);

    /* AIMD force F(0.84) = -2*(0.84 - 0.74) = -0.20 */
    double force = moonlab_chem_aimd_nuclear_force(harmonic_pes, NULL, 0.84, 1e-4);
    CHECK(fabs(force - (-0.20)) < 1e-8);

    /* ADAPT-VQE pool: pool[0]=Z0 (commutes -> 0 grad, pruned!), pool[1]=Y0 X1 X2 X3 (double exc -> nonzero grad!) */
    moonlab_pauli_str_t pool[2];
    moonlab_pauli_identity(&pool[0]); moonlab_pauli_set(&pool[0], 0, MOONLAB_P_Z);
    moonlab_pauli_identity(&pool[1]);
    moonlab_pauli_set(&pool[1], 0, MOONLAB_P_Y); moonlab_pauli_set(&pool[1], 1, MOONLAB_P_X);
    moonlab_pauli_set(&pool[1], 2, MOONLAB_P_X); moonlab_pauli_set(&pool[1], 3, MOONLAB_P_X);
    double _Complex hf_state[16] = {0};
    hf_state[5] = 1.0;
    moonlab_adapt_select_t ad;
    CHECK(moonlab_chem_adapt_select_operator(H, pool, 2u, hf_state, 1e-4, &ad) == 0);
    CHECK(!ad.converged && ad.best_pool_idx == 1u && ad.pruned_operators == 1u && ad.max_abs_gradient > 0.1);

    /* Vibronic Holstein-Peierls non-adiabatic transfer */
    moonlab_vibronic_result_t vib;
    CHECK(moonlab_chem_vibronic_holstein(0.2, 0.5, 1.0, 0.4, 5u, 2.0, 200u, &vib) == 0);
    CHECK(fabs(vib.final_donor_pop + vib.final_acceptor_pop - 1.0) < 1e-10);
    CHECK(vib.final_acceptor_pop > 0.1 && vib.mean_phonon_number > 0.01);

    moonlab_pauli_sum_free(H);
    moonlab_fcidump_free(fci);
    printf("  ok (SQD/SKQD E0=%.6f Ha, AIMD F=%.3f, ADAPT grad=%.4f, Vibronic acc=%.3f <n_ph>=%.3f)\n",
           e_skqd, force, ad.max_abs_gradient, vib.final_acceptor_pop, vib.mean_phonon_number);
}

int main(void) {
    test_d2_chip_fab_and_multimodality();
    test_d3_materials_and_lgt();
    test_d4_chemistry_frontier();
    printf("All D2/D3/D4 domain simulation tests passed!\n");
    return 0;
}
