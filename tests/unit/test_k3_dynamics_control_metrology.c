/**
 * @file test_k3_dynamics_control_metrology.c
 * @brief ICC Analytic & Differential Verification for K3:
 *        Lindblad, MCWF trajectories, Non-Markovian HEOM & TEMPO,
 *        Daleckii-Krein GRAPE + Krotov pulse optimal control, and SLD QFI / Metrology.
 */

#include "../../src/algorithms/dynamics/open_systems.h"

#include <complex.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr)                                                                            \
    do {                                                                                       \
        if (!(expr)) {                                                                         \
            fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #expr);         \
            exit(1);                                                                           \
        }                                                                                      \
    } while (0)

static void test_lindblad_and_mcwf_exact_t1_decay(void) {
    printf("Testing K3 GKSL Lindblad analytic T1/T2 decay & MCWF trajectory convergence...\n");
    const double gamma = 0.5;
    const double t_end = 1.2;
    const size_t steps = 240u;
    const double dt = t_end / (double)steps;

    /* H = 0, L = sqrt(gamma) * |0><1|, initial state |+> = (|0>+|1>)/sqrt(2)
     * Exact analytic solution: rho_11(t) = 0.5 * exp(-gamma*t), rho_01(t) = 0.5 * exp(-0.5*gamma*t)! */
    double _Complex H[4] = {0, 0, 0, 0};
    double _Complex L[4] = {0, sqrt(gamma), 0, 0};
    const double _Complex* Lops[1] = {L};
    double _Complex rho0[4] = {0.5, 0.5, 0.5, 0.5};
    double _Complex rho_out[4];

    CHECK(moonlab_lindblad_evolve(2u, H, Lops, 1u, rho0, dt, steps, rho_out) == 0);
    double exact_p1 = 0.5 * exp(-gamma * t_end);
    double exact_coh = 0.5 * exp(-0.5 * gamma * t_end);
    CHECK(fabs(creal(rho_out[3]) - exact_p1) < 1e-9);
    CHECK(fabs(creal(rho_out[1]) - exact_coh) < 1e-9);
    CHECK(fabs(creal(rho_out[0] + rho_out[3]) - 1.0) < 1e-12);

    /* Verify MCWF quantum jump ensemble converges cleanly to Lindblad density matrix! */
    double _Complex psi0[2] = {1.0 / sqrt(2.0), 1.0 / sqrt(2.0)};
    double _Complex rho_mc[4];
    CHECK(moonlab_mcwf_evolve(2u, H, Lops, 1u, psi0, dt, steps, 4000u, 2026ULL, rho_mc) == 0);
    CHECK(fabs(creal(rho_mc[3]) - exact_p1) < 0.025);
    CHECK(fabs(creal(rho_mc[1]) - exact_coh) < 0.025);
    printf("  ok (Lindblad T1 err=%.2e, T2 err=%.2e; MCWF 4000-traj err=%.4f)\n",
           fabs(creal(rho_out[3]) - exact_p1), fabs(creal(rho_out[1]) - exact_coh),
           fabs(creal(rho_mc[3]) - exact_p1));
}

static void test_nonmarkovian_heom_and_tempo(void) {
    printf("Testing K3 Non-Markovian HEOM (memory revival) & TEMPO spin-boson process tensor...\n");
    /* Pure-dephasing spin-boson (H_sys = 0, Q = 0.5*Z) has an EXACT analytical HEOM solution!
     * For C(t) = c_re * exp(-gamma*t) with c_im=0, starting from |+>:
     * |rho_01(t)| = 0.5 * exp( - (c_re / gamma^2) * (gamma*t - 1 + exp(-gamma*t)) )! */
    double _Complex H[4] = {0, 0, 0, 0};
    double _Complex Q[4] = {0.5, 0, 0, -0.5};
    double _Complex rho0[4] = {0.5, 0.5, 0.5, 0.5};
    double _Complex rho_heom[4];
    const double c_re = 0.6, gamma = 0.8, t_end = 1.5;
    CHECK(moonlab_heom_evolve(2u, H, Q, c_re, 0.0, gamma, 8u, rho0, 0.005, 300u, rho_heom) == 0);
    double exact_coh = 0.5 * exp(-(c_re / (gamma * gamma)) * (gamma * t_end - 1.0 + exp(-gamma * t_end)));
    CHECK(fabs(creal(rho_heom[1]) - exact_coh) < 1e-6);
    CHECK(fabs(creal(rho_heom[0] + rho_heom[3]) - 1.0) < 1e-12);

    /* TEMPO ohmic spin-boson: trace=1, damped Rabi oscillations <Z(t)> in [-1, 1] */
    double _Complex rho_sb0[4] = {1.0, 0.0, 0.0, 0.0};
    double _Complex rho_tempo[4];
    CHECK(moonlab_tempo_spin_boson(0.0, 1.0, 0.05, 5.0, 2.0, 0.1, 15u, 4u, rho_sb0, rho_tempo) == 0);
    double tr = creal(rho_tempo[0] + rho_tempo[3]);
    double sz = creal(rho_tempo[0] - rho_tempo[3]);
    CHECK(fabs(tr - 1.0) < 1e-12);
    CHECK(sz >= -1.01 && sz <= 1.01 && sz < 0.9);
    printf("  ok (HEOM exact non-Markovian dephasing err=%.2e; TEMPO spin-boson <Z>=%.4f, Tr=%.12f)\n",
           fabs(creal(rho_heom[1]) - exact_coh), sz, tr);
}

static void test_grape_and_krotov_optimal_control(void) {
    printf("Testing K3 GRAPE (exact Frechet gradient + gate synthesis) & Krotov state transfer...\n");
    /* Synthesize exact Pauli-X gate with drift H_0 = 0.3 * Z and controls H_x = 0.5*X, H_y = 0.5*Y! */
    double _Complex H0[4] = {0.3, 0.0, 0.0, -0.3};
    double _Complex Hx[4] = {0.0, 0.5, 0.5, 0.0};
    double _Complex Hy[4] = {0.0, -0.5 * I, 0.5 * I, 0.0};
    const double _Complex* Hc[2] = {Hx, Hy};
    double _Complex U_x[4] = {0.0, 1.0, 1.0, 0.0};

    const size_t n_slices = 12u;
    const double dt = 0.15;
    double u[24];
    for (size_t i = 0; i < 24u; ++i) u[i] = 0.25 * sin(0.7 * (double)(i + 1u));

    /* 1) Verify analytic Daleckii-Krein GRAPE gradient vs central finite differences (< 1e-7)! */
    double fid0 = 0.0, grad[24];
    CHECK(moonlab_grape_eval_grad(2u, H0, Hc, 2u, U_x, n_slices, dt, u, &fid0, grad) == 0);
    double max_gdiff = 0.0;
    const double eps = 1e-6;
    for (size_t p = 0; p < 24u; ++p) {
        double orig = u[p], fp = 0.0, fm = 0.0;
        u[p] = orig + eps;
        CHECK(moonlab_grape_eval_grad(2u, H0, Hc, 2u, U_x, n_slices, dt, u, &fp, NULL) == 0);
        u[p] = orig - eps;
        CHECK(moonlab_grape_eval_grad(2u, H0, Hc, 2u, U_x, n_slices, dt, u, &fm, NULL) == 0);
        u[p] = orig;
        double fd = (fp - fm) / (2.0 * eps);
        double d = fabs(grad[p] - fd);
        if (d > max_gdiff) max_gdiff = d;
    }
    CHECK(max_gdiff < 1e-7);

    /* 2) Optimize X gate to F > 0.9995! */
    moonlab_grape_result_t gres;
    CHECK(moonlab_grape_optimize(2u, H0, Hc, 2u, U_x, n_slices, dt, 300u, 0.15, 0.9999, u, &gres) == 0);
    CHECK(gres.final_fidelity > 0.9995);

    /* 3) Krotov state transfer |0> -> |1> to F > 0.995! */
    double uk[24];
    for (size_t i = 0; i < 24u; ++i) uk[i] = 0.4;
    double _Complex psi0[2] = {1.0, 0.0}, psi1[2] = {0.0, 1.0};
    double kfid = 0.0;
    CHECK(moonlab_krotov_optimize(2u, H0, Hc, 2u, psi0, psi1, n_slices, dt, 150u, 2.0, uk, &kfid) == 0);
    CHECK(kfid > 0.995);
    printf("  ok (GRAPE Frechet grad err=%.2e, X-gate F=%.6f in %zu iters; Krotov F=%.6f)\n",
           max_gdiff, gres.final_fidelity, gres.iterations_used, kfid);
}

static void test_quantum_metrology_qfi_and_nv(void) {
    printf("Testing K3 Quantum Metrology (Heisenberg-limit SLD QFI = N^2, Wineland, NV-center)...\n");
    /* 3-qubit GHZ state (|000> + |111>)/sqrt(2) under collective generator G = 0.5 * sum_i Z_i:
     * Exact Heisenberg limit: F_Q = N^2 = 9.0 (vs SQL = N = 3.0)! */
    const size_t dim = 8u;
    double _Complex rho[64] = {0};
    rho[0 * 8 + 0] = 0.5; rho[0 * 8 + 7] = 0.5;
    rho[7 * 8 + 0] = 0.5; rho[7 * 8 + 7] = 0.5;
    double _Complex G[64] = {0};
    for (size_t b = 0; b < dim; ++b) {
        int ones = __builtin_popcount((unsigned)b);
        G[b * dim + b] = 0.5 * (double)(3 - 2 * ones); /* +1.5 for |000>, -1.5 for |111> */
    }
    double qfi = 0.0, qcrb = 0.0;
    CHECK(moonlab_qfi_density_matrix(dim, rho, G, &qfi, &qcrb) == 0);
    CHECK(fabs(qfi - 9.0) < 1e-11);
    CHECK(fabs(qcrb - (1.0 / 3.0)) < 1e-11);

    /* Wineland spin squeezing: coherent spin state (<J>=N/2, var=N/4) has xi_R^2 == 1.0! */
    double xi_css = moonlab_spin_squeezing_wineland(100u, 50.0, 25.0);
    double xi_sqz = moonlab_spin_squeezing_wineland(100u, 48.0, 5.0);
    CHECK(fabs(xi_css - 1.0) < 1e-12);
    CHECK(xi_sqz < 0.25); /* > 6 dB metrological squeezing! */

    /* NV-center diamond magnetometry: T2_echo >> T2* -> AC CPMG far more sensitive than DC Ramsey! */
    moonlab_nv_sensitivity_t nv;
    CHECK(moonlab_nv_magnetometry_ramsey(2e-6, 500e-6, 0.05, 0.1, 1e-6, 1000000u, &nv) == 0);
    CHECK(nv.dc_ramsey_t_per_rt_hz > 0.0 && nv.ac_cpmg_t_per_rt_hz < nv.dc_ramsey_t_per_rt_hz);
    printf("  ok (3q GHZ QFI=%.6f==N^2, Wineland CSS=%.2f/squeezed=%.3f, NV DC=%.2e/AC=%.2e T/rtHz)\n",
           qfi, xi_css, xi_sqz, nv.dc_ramsey_t_per_rt_hz, nv.ac_cpmg_t_per_rt_hz);
}

int main(void) {
    test_lindblad_and_mcwf_exact_t1_decay();
    test_nonmarkovian_heom_and_tempo();
    test_grape_and_krotov_optimal_control();
    test_quantum_metrology_qfi_and_nv();
    printf("All K3 open-system dynamics, optimal control & metrology tests passed!\n");
    return 0;
}
