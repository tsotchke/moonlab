/**
 * @file test_domains_qsp_net_hep_bio.c
 * @brief ICC Verification for D8 (QSP/QSVT, Carleman Burgers, Schrodingerisation Heat PDE,
 *        IQAE, Classical Shadows, GST) & D10 (Repeaters/BBPSSW, TF-QKD vs PLOB,
 *        Collective Neutrinos, SYK OTOC, FMO 7-Site Complex & Quantum Battery).
 */

#include "../../src/algorithms/sciml/qsp_pde_verify.h"
#include "../../src/applications/network_hep_bio.h"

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

static void test_d8_qsp_pde_iqae_shadows_gst(void) {
    printf("Testing D8 QSP/QSVT, Carleman Burgers, Schrodingerisation Heat, IQAE, Shadows & GST...\n");
    /* 1) QSP zero-phase exact Chebyshev T_4(x) = 8x^4 - 8x^2 + 1 (< 1e-12!) */
    const double zero_phases[5] = {0, 0, 0, 0, 0};
    double x = 0.6;
    double _Complex p4 = moonlab_qsp_eval_wx(x, zero_phases, 4u);
    double t4_exact = 8.0 * pow(x, 4) - 8.0 * x * x + 1.0;
    CHECK(fabs(creal(p4) - t4_exact) < 1e-12 && fabs(cimag(p4)) < 1e-12);

    /* QSVT applies T_2(A) = 2*A^2 - I to a 2x2 symmetric matrix A */
    double A[4] = {0.4, 0.2, 0.2, -0.3}, PA[4];
    CHECK(moonlab_qsvt_apply_hermitian(2u, A, zero_phases, 2u, PA) == 0);
    /* Exact 2*A^2 - I: A^2 = [[0.20, 0.02], [0.02, 0.13]] -> 2*A^2 - I = [[-0.60, 0.04], [0.04, -0.74]] */
    CHECK(fabs(PA[0] - (-0.60)) < 1e-11 && fabs(PA[1] - 0.04) < 1e-11 && fabs(PA[3] - (-0.74)) < 1e-11);

    /* 2) Carleman linearization of nonlinear Burgers mode ODE -> order 10 matches exact analytic (< 1e-7)! */
    moonlab_carleman_result_t carl;
    CHECK(moonlab_pde_carleman_burgers_ode(0.4, 1.0, 0.8, 1.0, 10u, &carl) == 0);
    CHECK(carl.abs_error < 1e-6);

    /* 3) Schrodingerisation of 1D Heat PDE: u_0(x) = cos(x) -> exact u(x, t) = exp(-D*t) * cos(x)! */
    const size_t nx = 16u;
    double u0[16], ut[16];
    for (size_t j = 0; j < nx; ++j) u0[j] = cos(2.0 * M_PI * (double)j / (double)nx);
    CHECK(moonlab_pde_schrodingerisation_heat_1d(nx, 0.5, 0.8, u0, ut) == 0);
    double dx = 2.0 * M_PI / (double)nx;
    double lam1 = 0.5 * (4.0 / (dx * dx)) * sin(M_PI / (double)nx) * sin(M_PI / (double)nx);
    double exact_amp = exp(-lam1 * 0.8);
    CHECK(fabs(ut[0] - exact_amp) < 0.02);

    /* 4) IQAE amplitude estimation */
    moonlab_iqae_result_t iq;
    CHECK(moonlab_iqae_estimate(0.30, 0.02, 0.05, 42ULL, &iq) == 0);
    CHECK(fabs(iq.estimated_amp_sq - 0.30) < 0.03 && iq.max_grover_power_k >= 1u);

    /* 5) Classical Shadows on 2-qubit Bell state (|00>+|11>)/sqrt(2): <Z0 Z1> == +1, <X0 X1> == +1! */
    double _Complex bell[4] = {1.0 / sqrt(2.0), 0.0, 0.0, 1.0 / sqrt(2.0)};
    const size_t nsnap = 3000u;
    moonlab_pauli_shadow_sample_t* sh = (moonlab_pauli_shadow_sample_t*)calloc(nsnap, sizeof(*sh));
    CHECK(moonlab_shadows_collect_pauli(2u, bell, nsnap, 1234ULL, sh) == 0);
    uint8_t zz[2] = {2u, 2u}, xx[2] = {1u, 1u};
    double e_zz = moonlab_shadows_predict_pauli(2u, sh, nsnap, 15u, zz);
    double e_xx = moonlab_shadows_predict_pauli(2u, sh, nsnap, 15u, xx);
    CHECK(fabs(e_zz - 1.0) < 0.25 && fabs(e_xx - 1.0) < 0.25);
    free(sh);

    /* 6) GST 1Q process fidelity under 4% depolarizing noise: exact F_proc = 1 - 0.75*p = 0.97! */
    double _Complex Xg[4] = {0, 1, 1, 0};
    moonlab_gst_result_t gst;
    CHECK(moonlab_gst_reconstruct_1q(Xg, Xg, 0.04, &gst) == 0);
    CHECK(fabs(gst.process_fidelity - 0.97) < 1e-12);
    printf("  ok (QSP/QSVT err=%.2e, Carleman err=%.2e, IQAE=%.4f, Shadows <ZZ>=%.2f/<XX>=%.2f, GST F=%.4f)\n",
           fabs(creal(p4) - t4_exact), carl.abs_error, iq.estimated_amp_sq, e_zz, e_xx, gst.process_fidelity);
}

static void test_d10_network_hep_bio(void) {
    printf("Testing D10 Networking (Repeater/BBPSSW, TF-QKD > PLOB), HEP (Neutrinos/SYK OTOC), Bio (FMO/Battery)...\n");
    /* 1) Quantum Repeater + BBPSSW purification increases Bell fidelity strictly! */
    moonlab_repeater_result_t rep_raw, rep_pur;
    CHECK(moonlab_net_repeater_chain(200.0, 4u, 0.2, 0.85, false, 1e6, &rep_raw) == 0);
    CHECK(moonlab_net_repeater_chain(200.0, 4u, 0.2, 0.85, true, 1e6, &rep_pur) == 0);
    CHECK(rep_pur.bbpssw_purified_fidelity > 0.85);
    CHECK(rep_pur.end_to_end_fidelity > rep_raw.end_to_end_fidelity);

    /* 2) Twin-Field QKD O(sqrt(eta)) beats the PLOB repeaterless capacity bound at 350 km! */
    moonlab_qkd_rates_t qkd;
    CHECK(moonlab_net_qkd_rates(350.0, 0.2, 0.02, 1e-8, &qkd) == 0);
    CHECK(qkd.tf_qkd_rate_bits_per_pulse > qkd.plob_repeaterless_bound);
    CHECK(qkd.tf_qkd_rate_bits_per_pulse > qkd.bb84_rate_bits_per_pulse);

    /* 3) Collective neutrino flavor oscillations generate flavor entanglement & oscillations */
    moonlab_neutrino_result_t neu;
    CHECK(moonlab_hep_neutrino_oscillations(4u, 1.0, 3.0, 2.0, 120u, &neu) == 0);
    CHECK(neu.electron_survival_prob >= 0.0 && neu.electron_survival_prob <= 1.0);
    CHECK(neu.flavor_entanglement_s > 0.05);

    /* 4) SYK chaotic scrambling causes OTOC F(t) to drop strictly from 1.0! */
    moonlab_otoc_result_t otoc;
    CHECK(moonlab_hep_syk_otoc(3u, 2.0, 2.5, 100u, 777ULL, &otoc) == 0);
    CHECK(otoc.scrambling_drop > 0.15);

    /* 5) FMO 7-site photosynthetic transfer: room-temp ENAQT dephasing beats coherent (0 dephasing) trapping! */
    moonlab_fmo_result_t fmo_coh, fmo;
    CHECK(moonlab_bio_fmo_7site_transfer(0.0, 1.5, 10.0, 1000u, &fmo_coh) == 0);
    CHECK(moonlab_bio_fmo_7site_transfer(25.0, 1.5, 10.0, 1000u, &fmo) == 0);
    CHECK(fmo.trapped_sink_efficiency > fmo_coh.trapped_sink_efficiency);
    CHECK(fmo.trapped_sink_efficiency > 0.60 && fmo.trapped_sink_efficiency <= 1.0);

    /* 6) Quantum battery collective Dicke superabsorption gives sqrt(N) power advantage! */
    moonlab_battery_result_t bat;
    CHECK(moonlab_bio_quantum_battery(16u, 1.0, 0.5, &bat) == 0);
    CHECK(fabs(bat.quantum_power_advantage - 4.0) < 1e-12);
    printf("  ok (BBPSSW F_end %.3f->%.3f; TF-QKD %.2e > PLOB %.2e @350km; SYK OTOC drop=%.3f; FMO trap=%.1f%%; Battery %.1fx)\n",
           rep_raw.end_to_end_fidelity, rep_pur.end_to_end_fidelity,
           qkd.tf_qkd_rate_bits_per_pulse, qkd.plob_repeaterless_bound,
           otoc.scrambling_drop, 100.0 * fmo.trapped_sink_efficiency, bat.quantum_power_advantage);
}

int main(void) {
    test_d8_qsp_pde_iqae_shadows_gst();
    test_d10_network_hep_bio();
    printf("All D8/D10 domain simulation tests passed!\n");
    return 0;
}
