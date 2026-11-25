/**
 * @file test_k1_pauli_spd_mitigation.c
 * @brief ICC Differential & Analytic Verification for K1 (Sparse Pauli Algebra,
 *        Heisenberg SPD, JW/Parity/BK Fermion Maps + Z2 Tapering + DF/THC, PEC/ZNE/TEM).
 */

#include "../../src/backends/nondense/state_backend.h"
#include "../../src/core/pauli_sparse.h"
#include "../../src/algorithms/chemistry/fermion_maps.h"
#include "../../src/mitigation/primitive_mitigation.h"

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

/* Build dense 2^n x 2^n Hermitian matrix from a small Pauli sum and find minimum eigenvalue via Jacobi. */
static double exact_min_eigenvalue_pauli_sum(const moonlab_pauli_sum_t* sum) {
    size_t n = sum->num_qubits;
    size_t dim = (size_t)1u << n;
    double* H = (double*)calloc(dim * dim, sizeof(double));
    CHECK(H != NULL);

    for (size_t i = 0; i < sum->cap; ++i) {
        if (sum->states[i] != 1u) continue;
        double _Complex c = sum->coeffs[i];
        const moonlab_pauli_str_t* p = &sum->keys[i];
        for (size_t col = 0; col < dim; ++col) {
            size_t row = col;
            double _Complex ph = 1.0;
            for (size_t q = 0; q < n; ++q) {
                moonlab_pauli_op_t op = moonlab_pauli_get(p, q);
                int bit = (int)((col >> q) & 1u);
                if (op == MOONLAB_P_X) {
                    row ^= ((size_t)1u << q);
                } else if (op == MOONLAB_P_Z) {
                    if (bit) ph = -ph;
                } else if (op == MOONLAB_P_Y) {
                    row ^= ((size_t)1u << q);
                    ph *= bit ? (-1.0 * I) : (1.0 * I);
                }
            }
            /* Real symmetric molecular Hamiltonians have purely real matrix elements */
            H[row * dim + col] += creal(c * ph);
        }
    }

    /* Jacobi eigensolver on real symmetric H */
    for (size_t sw = 0; sw < 80u; ++sw) {
        double off = 0.0;
        for (size_t p = 0; p < dim; ++p) {
            for (size_t q = p + 1u; q < dim; ++q) {
                double apq = H[p * dim + q];
                off += apq * apq;
                if (fabs(apq) < 1e-14) continue;
                double app = H[p * dim + p], aqq = H[q * dim + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double cs = 1.0 / sqrt(1.0 + t * t), sn = t * cs;
                H[p * dim + p] = app - t * apq;
                H[q * dim + q] = aqq + t * apq;
                H[p * dim + q] = H[q * dim + p] = 0.0;
                for (size_t r = 0; r < dim; ++r) {
                    if (r == p || r == q) continue;
                    double arp = H[r * dim + p], arq = H[r * dim + q];
                    H[r * dim + p] = H[p * dim + r] = cs * arp - sn * arq;
                    H[r * dim + q] = H[q * dim + r] = sn * arp + cs * arq;
                }
            }
        }
        if (off < 1e-24) break;
    }
    double emin = H[0];
    for (size_t i = 1; i < dim; ++i) {
        if (H[i * dim + i] < emin) emin = H[i * dim + i];
    }
    free(H);
    return emin;
}

static void test_spd_vs_dense_2d_tfim(void) {
    printf("Testing K1 Heisenberg SPD vs K0 Dense exact differential equivalence (2x2 TFIM)...\n");
    const size_t rows = 2, cols = 2, n = 4;
    const double J = 0.7, h = 0.5, dt = 0.15;
    const size_t steps = 3;

    /* 1) Dense reference via K0 */
    moonlab_nd_state_t* st = moonlab_nd_state_create(n, MOONLAB_STATE_REP_DENSE, NULL);
    CHECK(st != NULL);
    const size_t edges[4][2] = {{0, 1}, {2, 3}, {0, 2}, {1, 3}};
    for (size_t s = 0; s < steps; ++s) {
        /* R_zz(-2*J*dt) = diag(e^{+iJdt}, e^{-iJdt}, e^{-iJdt}, e^{+iJdt}) */
        double _Complex rzz[16] = {0};
        rzz[0] = cexp(I * J * dt);
        rzz[5] = cexp(-I * J * dt);
        rzz[10] = cexp(-I * J * dt);
        rzz[15] = cexp(I * J * dt);
        for (size_t e = 0; e < 4u; ++e) {
            CHECK(moonlab_nd_apply_2q(st, edges[e][0], edges[e][1], rzz) == MOONLAB_ND_OK);
        }
        for (size_t q = 0; q < n; ++q) {
            CHECK(moonlab_nd_apply_rx(st, q, -2.0 * h * dt) == MOONLAB_ND_OK);
        }
    }
    const moonlab_nd_pauli_t z0_op[1] = {MOONLAB_ND_PAULI_Z};
    const size_t z0_q[1] = {0};
    double e_dense = 0.0;
    CHECK(moonlab_nd_expectation_pauli(st, z0_op, z0_q, 1, &e_dense) == MOONLAB_ND_OK);
    moonlab_nd_state_free(st);

    /* 2) Untruncated Heisenberg SPD */
    moonlab_pauli_str_t obs;
    moonlab_pauli_identity(&obs);
    moonlab_pauli_set(&obs, 0, MOONLAB_P_Z);
    moonlab_spd_config_t exact_cfg = {0u, 0u, 0.0};
    double e_spd = 0.0, bound = 0.0;
    size_t terms = 0u;
    CHECK(moonlab_spd_tfim_2d_quench(rows, cols, J, h, dt, steps, 0.0, &obs, &exact_cfg,
                                     &e_spd, &bound, &terms) == 0);
    CHECK(fabs(e_dense - e_spd) < 1e-12);
    CHECK(bound < 1e-15);

    /* 3) 64-qubit (8x8 2D grid) noisy TFIM quench via SPD (impossible for dense statevector!) */
    moonlab_pauli_str_t obs64;
    moonlab_pauli_identity(&obs64);
    moonlab_pauli_set(&obs64, 27, MOONLAB_P_Z); /* Center site of 8x8 lattice */
    moonlab_spd_config_t cfg64 = {6u, 8192u, 1e-4};
    double e64 = 0.0, b64 = 0.0;
    size_t t64 = 0u;
    CHECK(moonlab_spd_tfim_2d_quench(8, 8, 0.4, 0.35, 0.1, 4, 0.02, &obs64, &cfg64,
                                     &e64, &b64, &t64) == 0);
    CHECK(e64 > 0.0 && e64 <= 1.0);
    CHECK(b64 < 0.05);
    printf("  ok (2x2 exact diff=%.2e; 64-qubit 8x8 noisy TFIM <Z_27>=%.6f, trunc<=%.2e, %zu terms)\n",
           fabs(e_dense - e_spd), e64, b64, t64);
}

static void test_fermion_maps_tapering_and_eri_compression(void) {
    printf("Testing K1 JW/Parity/BK isospectrality, Z2 tapering (4q->2q), and DF/THC ERI compression...\n");
    /* Verify canonical anticommutation {a_j, a_k^\dagger} = delta_{jk} I for all 3 mappings on N=4! */
    const size_t n = 4;
    const moonlab_fermion_map_t maps[3] = {
        MOONLAB_FMAP_JORDAN_WIGNER, MOONLAB_FMAP_PARITY, MOONLAB_FMAP_BRAVYI_KITAEV
    };
    moonlab_pauli_str_t id;
    moonlab_pauli_identity(&id);

    for (int m = 0; m < 3; ++m) {
        for (size_t j = 0; j < n; ++j) {
            moonlab_pauli_sum_t* aj = moonlab_fermion_operator(n, j, false, maps[m]);
            for (size_t k = 0; k < n; ++k) {
                moonlab_pauli_sum_t* akd = moonlab_fermion_operator(n, k, true, maps[m]);
                moonlab_pauli_sum_t* p1 = moonlab_pauli_sum_mul(aj, akd, 1e-13);
                moonlab_pauli_sum_t* p2 = moonlab_pauli_sum_mul(akd, aj, 1e-13);
                for (size_t i = 0; i < p2->cap; ++i) {
                    if (p2->states[i] == 1u) moonlab_pauli_sum_add(p1, &p2->keys[i], p2->coeffs[i]);
                }
                double expected = (j == k) ? 1.0 : 0.0;
                CHECK(cabs(moonlab_pauli_sum_get(p1, &id) - expected) < 1e-12);
                CHECK(p1->count == ((j == k) ? 1u : 0u));
                moonlab_pauli_sum_free(akd);
                moonlab_pauli_sum_free(p1);
                moonlab_pauli_sum_free(p2);
            }
            moonlab_pauli_sum_free(aj);
        }
    }

    /* Realistic 4-spin-orbital H2 STO-3G (0.735 A) in spin-blocked order (0=a0, 1=a1, 2=b0, 3=b1)
     * so Parity mapping exposes BOTH Z_1 (spin-alpha parity) and Z_3 (total parity) symmetries! */
    double h1[16] = {0};
    double h2[256] = {0};
    h1[0 * 4 + 0] = -1.2528; h1[1 * 4 + 1] = -0.4756;
    h1[2 * 4 + 2] = -1.2528; h1[3 * 4 + 3] = -0.4756;
    /* Opposite-spin Coulomb + double-excitation integrals (physicist a_p^\dagger a_q^\dagger a_r a_s) */
    const double g0000 = 0.6746, g1111 = 0.6974, g0110 = 0.6635, g0101 = 0.1813;
    /* (0,2)->(2,0) & (2,0)->(0,2) same-orbital Coulomb */
    h2[((0 * 4 + 2) * 4 + 2) * 4 + 0] = g0000;
    h2[((2 * 4 + 0) * 4 + 0) * 4 + 2] = g0000;
    h2[((1 * 4 + 3) * 4 + 3) * 4 + 1] = g1111;
    h2[((3 * 4 + 1) * 4 + 1) * 4 + 3] = g1111;
    /* Cross-orbital Coulomb */
    h2[((0 * 4 + 3) * 4 + 3) * 4 + 0] = g0110;
    h2[((3 * 4 + 0) * 4 + 0) * 4 + 3] = g0110;
    h2[((1 * 4 + 2) * 4 + 2) * 4 + 1] = g0110;
    h2[((2 * 4 + 1) * 4 + 1) * 4 + 2] = g0110;
    /* Double excitation (0,2) <-> (1,3) */
    h2[((0 * 4 + 2) * 4 + 3) * 4 + 1] = g0101;
    h2[((2 * 4 + 0) * 4 + 1) * 4 + 3] = g0101;
    h2[((1 * 4 + 3) * 4 + 2) * 4 + 0] = g0101;
    h2[((3 * 4 + 1) * 4 + 0) * 4 + 2] = g0101;

    const double e_nuc = 0.7199689944;
    moonlab_pauli_sum_t* H_jw = moonlab_fermion_build_hamiltonian(4, e_nuc, h1, h2, MOONLAB_FMAP_JORDAN_WIGNER, 1e-12);
    moonlab_pauli_sum_t* H_par = moonlab_fermion_build_hamiltonian(4, e_nuc, h1, h2, MOONLAB_FMAP_PARITY, 1e-12);
    moonlab_pauli_sum_t* H_bk = moonlab_fermion_build_hamiltonian(4, e_nuc, h1, h2, MOONLAB_FMAP_BRAVYI_KITAEV, 1e-12);
    CHECK(H_jw && H_par && H_bk);

    double e_jw = exact_min_eigenvalue_pauli_sum(H_jw);
    double e_par = exact_min_eigenvalue_pauli_sum(H_par);
    double e_bk = exact_min_eigenvalue_pauli_sum(H_bk);
    CHECK(fabs(e_jw - e_par) < 1e-11);
    CHECK(fabs(e_jw - e_bk) < 1e-11);

    /* Z2 taper the Parity Hamiltonian: N_alpha=1 -> q1=1 (Z_1=-1), N_total=2 -> q3=0 (Z_3=+1)! */
    const int sector[4] = {1, -1, 1, 1};
    uint64_t mask = 0ULL;
    size_t n_removed = 0u;
    moonlab_pauli_sum_t* H_tap = moonlab_fermion_taper_z2(H_par, sector, &mask, &n_removed);
    CHECK(H_tap != NULL);
    CHECK(n_removed == 2u && H_tap->num_qubits == 2u);
    double e_tap = exact_min_eigenvalue_pauli_sum(H_tap);
    CHECK(fabs(e_tap - e_jw) < 1e-11);

    moonlab_pauli_sum_free(H_jw);
    moonlab_pauli_sum_free(H_par);
    moonlab_pauli_sum_free(H_bk);
    moonlab_pauli_sum_free(H_tap);

    /* Double Factorization & THC on a synthetic symmetric 3-orbital chemist ERI tensor */
    const size_t norb = 3;
    const size_t d = norb * norb;
    double eri[81] = {0};
    for (size_t p = 0; p < norb; ++p)
        for (size_t q = 0; q < norb; ++q)
            for (size_t r = 0; r < norb; ++r)
                for (size_t s = 0; s < norb; ++s) {
                    double v1 = exp(-0.4 * fabs((double)p - (double)q)) * exp(-0.4 * fabs((double)r - (double)s));
                    double v2 = 0.25 * cos((double)(p + q)) * cos((double)(r + s));
                    eri[(p * norb + q) * d + (r * norb + s)] = v1 + v2;
                }
    moonlab_eri_df_t df;
    CHECK(moonlab_eri_double_factorize(norb, eri, 1e-10, &df) == 0);
    CHECK(df.rank_L == 2u); /* Exact rank-2 outer tensor! */
    CHECK(df.frobenius_error < 1e-11);

    moonlab_eri_thc_t thc;
    CHECK(moonlab_eri_thc_compress(norb, eri, 6u, &thc) == 0);
    CHECK(thc.frobenius_error < 1e-10);
    moonlab_eri_df_free(&df);
    moonlab_eri_thc_free(&thc);

    printf("  ok (JW/Par/BK E0=%.8f Ha, Z2 tapered 4q->2q diff=%.2e, DF rank=%zu, THC err=%.2e)\n",
           e_jw, fabs(e_tap - e_jw), df.rank_L, thc.frobenius_error);
}

static void test_pec_zne_and_tem_mitigation(void) {
    printf("Testing K1 Primitive Mitigation (PEC QPD, Richardson/Exp ZNE, and Heisenberg TEM)...\n");
    const double p = 0.08;
    moonlab_pec_1q_qpd_t qpd;
    CHECK(moonlab_pec_decompose_depolarizing_1q(p, &qpd) == 0);
    /* Verify sum eta_k == 1 (trace preservation) and eta_0 - eta_1 == 1/(1-p) (exact inverse). */
    double sum_eta = qpd.eta[0] + qpd.eta[1] + qpd.eta[2] + qpd.eta[3];
    CHECK(fabs(sum_eta - 1.0) < 1e-12);
    CHECK(fabs((qpd.eta[0] - qpd.eta[1]) * (1.0 - p) - 1.0) < 1e-12);
    CHECK(fabs(qpd.gamma - (1.0 + 0.5 * p) / (1.0 - p)) < 1e-12);

    double eta2[16], g2 = 0.0;
    CHECK(moonlab_pec_decompose_depolarizing_2q(0.05, eta2, &g2) == 0);
    CHECK(g2 > 1.0 && fabs(g2 - (1.0 + 7.0 * 0.05 / 8.0) / 0.95) < 1e-12);

    /* ZNE Richardson & Exponential exact recovery on E(lambda) = 0.85 * exp(-0.15 * lambda) */
    const double lambdas[3] = {1.0, 2.0, 3.0};
    double vals[3];
    for (int i = 0; i < 3; ++i) vals[i] = 0.85 * exp(-0.15 * lambdas[i]);
    double est_rich = 0.0, vf = 0.0, est_exp = 0.0;
    CHECK(moonlab_zne_richardson(lambdas, vals, 3, &est_rich, &vf) == 0);
    CHECK(moonlab_zne_exponential(lambdas, vals, 3, &est_exp) == 0);
    CHECK(fabs(est_exp - 0.85) < 1e-12);
    CHECK(fabs(est_rich - 0.85) < 5e-3 && vf > 1.0);

    /* TEM in Heisenberg SPD: apply noise then exact inverse -> recover noiseless expectation to <1e-12! */
    moonlab_pauli_sum_t* obs = moonlab_pauli_sum_create(4, 32);
    moonlab_pauli_str_t z0, gx0;
    moonlab_pauli_identity(&z0); moonlab_pauli_set(&z0, 0, MOONLAB_P_Z);
    moonlab_pauli_identity(&gx0); moonlab_pauli_set(&gx0, 0, MOONLAB_P_X);
    moonlab_pauli_sum_add(obs, &z0, 1.0);
    CHECK(moonlab_spd_apply_pauli_rot(obs, &gx0, 0.6, NULL) == 0);
    double noiseless = moonlab_spd_expect_zero(obs);
    CHECK(moonlab_spd_apply_depolarizing(obs, 0, p) == 0);
    double noisy = moonlab_spd_expect_zero(obs);
    CHECK(fabs(noisy - noiseless * (1.0 - p)) < 1e-12);
    double amp = 0.0;
    CHECK(moonlab_tem_invert_depolarizing_spd(obs, 0, p, &amp) == 0);
    double mitigated = moonlab_spd_expect_zero(obs);
    CHECK(fabs(mitigated - noiseless) < 1e-12);
    moonlab_pauli_sum_free(obs);
    printf("  ok (PEC gamma=%.4f, Exp-ZNE err=%.2e, TEM exact err=%.2e)\n",
           qpd.gamma, fabs(est_exp - 0.85), fabs(mitigated - noiseless));
}

int main(void) {
    test_spd_vs_dense_2d_tfim();
    test_fermion_maps_tapering_and_eri_compression();
    test_pec_zne_and_tem_mitigation();
    printf("All K1 sparse Pauli, SPD, fermion mapping & mitigation tests passed!\n");
    return 0;
}
