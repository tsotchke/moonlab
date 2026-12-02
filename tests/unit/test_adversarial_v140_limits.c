/**
 * @file test_adversarial_v140_limits.c
 * @brief Adversarial Physics & Math Stress Suite for Moonlab v1.4.0.
 *
 * Exercises every new v1.4.0 surface at extreme / adversarial limits:
 *   K0: LIMDD vs Dense (10-12q Clifford+T), Symmetry Sector conservation,
 *       Sparse Bitstring vs Dense, Adaptive Router invalid/zero/NaN guards.
 *   K1: Canonical fermionic anticommutation {c_i, c_j^dag} = delta_ij and
 *       {c_i, c_j} = 0 for JW, Parity, Bravyi-Kitaev up to N=8;
 *       SPD Heisenberg expectation vs exact dense statevector (< 1e-11).
 *   K2: MPDO density matrix physicality (Tr=1, Hermiticity, PSD eigenvalues)
 *       under 12 layers of depolarizing + amplitude-damping + phase-damping
 *       noise with aggressive truncation.
 *   K3: Stiff open-system coupling stress (alpha=0.5, beta=5.0/0.2, w_c=8.0)
 *       for GKSL Lindblad RK4, multi-pole HEOM (Matsubara + Pade), and
 *       MPS-TEMPO: Tr=1, Hermiticity, PSD (no negative populations).
 *   K4: High-noise (p=0.05, 0.10) surface-code Sparse-Blossom MWPM syndrome
 *       parity & exact small-graph optimality; qLDPC BP-OSD/BP-LSD/Relay-BP
 *       and erasure syndrome satisfaction (H e == s mod 2).
 *   K5: Ross-Selinger Gridsynth across 40 adversarial angles at eps=1e-8 and
 *       eps=1e-10: exact 2x2 unitary Frobenius distance <= eps & T-count.
 *   D11: Central finite-difference verification of QNN adjoint gradients
 *        (dL/dtheta, dL/dx), QNN HVP, TT-LoRA backward, and MPS Born Machine
 *        exact normalization sum P(x) == 1.
 */

#include "../../src/backends/nondense/state_backend.h"
#include "../../src/core/pauli_sparse.h"
#include "../../src/algorithms/chemistry/fermion_maps.h"
#include "../../src/quantum/noise_mpdo.h"
#include "../../src/algorithms/tensor_network/tn_frontier.h"
#include "../../src/algorithms/dynamics/open_systems.h"
#include "../../src/qec/dem_graph.h"
#include "../../src/qec/sparse_blossom.h"
#include "../../src/qec/qldpc_decoders.h"
#include "../../src/ir/circuit_ir.h"
#include "../../src/algorithms/ml/quantum_ml_substrate.h"

#include <complex.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int g_failures = 0;

#define ADV_CHECK(cond, fmt, ...)                                                              \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);     \
            g_failures++;                                                                      \
        }                                                                                      \
    } while (0)

/* Deterministic SplitMix64 PRNG */
static uint64_t adv_rng(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double adv_uniform(uint64_t* s) {
    return (double)(adv_rng(s) >> 11) * (1.0 / 9007199254740992.0);
}

/* Independent Hermitian Jacobi eigensolver for test verification (no library dependency) */
static void adv_herm_eigs(size_t n, const double _Complex* A_in, double* evals_out) {
    double _Complex* A = (double _Complex*)malloc(n * n * sizeof(double _Complex));
    if (!A) exit(2);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            A[i * n + j] = 0.5 * (A_in[i * n + j] + conj(A_in[j * n + i]));
        }
    }
    for (size_t sw = 0; sw < 120u; ++sw) {
        double off = 0.0;
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = p + 1u; q < n; ++q) {
                double _Complex apq = A[p * n + q];
                double mag = cabs(apq);
                off += mag * mag;
                if (mag < 1e-15) continue;
                double app = creal(A[p * n + p]), aqq = creal(A[q * n + q]);
                double _Complex ph = apq / mag;
                double tau = (aqq - app) / (2.0 * mag);
                double t = (tau >= 0.0) ? (1.0 / (tau + hypot(1.0, tau)))
                                        : (-1.0 / (-tau + hypot(1.0, tau)));
                double c = 1.0 / hypot(1.0, t), s = t * c;
                double _Complex sp = s * ph, spc = s * conj(ph);
                A[p * n + p] = app - t * mag;
                A[q * n + q] = aqq + t * mag;
                A[p * n + q] = A[q * n + p] = 0.0;
                for (size_t r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double _Complex arp = A[r * n + p], arq = A[r * n + q];
                    A[r * n + p] = c * arp - spc * arq;
                    A[p * n + r] = conj(A[r * n + p]);
                    A[r * n + q] = sp * arp + c * arq;
                    A[q * n + r] = conj(A[r * n + q]);
                }
            }
        }
        if (off < 1e-29) break;
    }
    for (size_t i = 0; i < n; ++i) evals_out[i] = creal(A[i * n + i]);
    free(A);
}

static void check_density_matrix_physical(const char* label, size_t d,
                                          const double _Complex* rho,
                                          double tr_tol, double herm_tol, double eig_tol) {
    double _Complex tr = 0.0;
    double herm_sq = 0.0;
    for (size_t i = 0; i < d; ++i) {
        tr += rho[i * d + i];
        for (size_t j = 0; j < d; ++j) {
            double _Complex diff = rho[i * d + j] - conj(rho[j * d + i]);
            herm_sq += creal(diff) * creal(diff) + cimag(diff) * cimag(diff);
        }
    }
    double tr_err = cabs(tr - 1.0);
    double herm_err = sqrt(herm_sq);
    double* ev = (double*)malloc(d * sizeof(double));
    adv_herm_eigs(d, rho, ev);
    double min_ev = ev[0];
    for (size_t i = 1; i < d; ++i) if (ev[i] < min_ev) min_ev = ev[i];
    free(ev);

    ADV_CHECK(isfinite(tr_err) && tr_err < tr_tol,
              "%s: |Tr(rho)-1| = %.3e >= %.3e", label, tr_err, tr_tol);
    ADV_CHECK(isfinite(herm_err) && herm_err < herm_tol,
              "%s: ||rho - rho^dag||_F = %.3e >= %.3e", label, herm_err, herm_tol);
    ADV_CHECK(isfinite(min_ev) && min_ev >= -eig_tol,
              "%s: min_eig = %.3e < -%.3e", label, min_ev, eig_tol);
    printf("  [PHYS] %-36s |Tr-1|=%.2e  ||rho-rho^H||_F=%.2e  min_eig=%+.2e\n",
           label, tr_err, herm_err, min_ev);
}

/* =========================================================================
 * 1. K0: Non-Dense & Adaptive State Backends
 * ========================================================================= */
static void test_k0_adversarial(void) {
    printf("\n=== [K0] Non-Dense & Adaptive Backends Adversarial Stress ===\n");
    moonlab_nd_config_t cfg;
    moonlab_nd_config_default(&cfg);

    /* 1a: LIMDD vs Dense on 10q and 12q random Clifford+T circuits */
    const size_t nq_list[2] = {10u, 12u};
    for (int ci = 0; ci < 2; ++ci) {
        size_t nq = nq_list[ci];
        moonlab_nd_state_t* dense = moonlab_nd_state_create(nq, MOONLAB_STATE_REP_DENSE, &cfg);
        moonlab_nd_state_t* limdd = moonlab_nd_state_create(nq, MOONLAB_STATE_REP_LIMDD, &cfg);
        ADV_CHECK(dense != NULL && limdd != NULL, "K0 create dense/limdd nq=%zu", nq);

        uint64_t rng = 0xC11FF04D00000001ULL + (uint64_t)ci * 97ULL;
        size_t n_gates = (nq == 10u) ? 45u : 36u;
        size_t t_budget = (nq == 10u) ? 10u : 8u;
        size_t t_used = 0u;
        for (size_t g = 0; g < n_gates; ++g) {
            uint64_t r = adv_rng(&rng);
            size_t q0 = (size_t)(r % nq);
            size_t q1 = (size_t)((r / nq) % (nq - 1u));
            if (q1 >= q0) q1++;
            int kind = (int)((r >> 16) % 7u);
            if (kind == 4 && t_used >= t_budget) kind = 0;
            moonlab_nd_status_t sd = MOONLAB_ND_OK, sl = MOONLAB_ND_OK;
            switch (kind) {
                case 0: sd = moonlab_nd_apply_h(dense, q0); sl = moonlab_nd_apply_h(limdd, q0); break;
                case 1: sd = moonlab_nd_apply_s(dense, q0); sl = moonlab_nd_apply_s(limdd, q0); break;
                case 2: sd = moonlab_nd_apply_x(dense, q0); sl = moonlab_nd_apply_x(limdd, q0); break;
                case 3: sd = moonlab_nd_apply_z(dense, q0); sl = moonlab_nd_apply_z(limdd, q0); break;
                case 4: t_used++; sd = moonlab_nd_apply_t(dense, q0); sl = moonlab_nd_apply_t(limdd, q0); break;
                case 5: sd = moonlab_nd_apply_cnot(dense, q0, q1); sl = moonlab_nd_apply_cnot(limdd, q0, q1); break;
                case 6: sd = moonlab_nd_apply_cz(dense, q0, q1); sl = moonlab_nd_apply_cz(limdd, q0, q1); break;
            }
            ADV_CHECK(sd == MOONLAB_ND_OK && sl == MOONLAB_ND_OK,
                      "K0 gate apply failed nq=%zu g=%zu kind=%d", nq, g, kind);
        }

        double max_amp_err = 0.0;
        uint64_t dim = 1ULL << nq;
        for (uint64_t x = 0; x < dim; ++x) {
            moonlab_bitvec_t bv;
            moonlab_bitvec_from_u64(&bv, x);
            moonlab_nd_complex_t ad = 0.0, al = 0.0;
            ADV_CHECK(moonlab_nd_get_amplitude(dense, &bv, &ad) == MOONLAB_ND_OK, "dense get_amp");
            ADV_CHECK(moonlab_nd_get_amplitude(limdd, &bv, &al) == MOONLAB_ND_OK, "limdd get_amp");
            double e = cabs(ad - al);
            if (e > max_amp_err) max_amp_err = e;
        }
        ADV_CHECK(max_amp_err < 1e-12, "K0 LIMDD vs Dense %zuq max_amp_err=%.3e >= 1e-12", nq, max_amp_err);
        printf("  [K0] LIMDD vs Dense (%zuq, %zu gates, %zu T): max |a_limdd - a_dense| = %.2e\n",
               nq, n_gates, t_used, max_amp_err);
        moonlab_nd_state_free(dense);
        moonlab_nd_state_free(limdd);
    }

    /* 1b: Symmetry Sector particle-number conservation & exact match vs Dense */
    {
        const size_t nq = 8u, n_part = 3u;
        moonlab_nd_state_t* sec = moonlab_nd_state_create_sector(nq, n_part, false, 0u, 0u, &cfg);
        moonlab_nd_state_t* den = moonlab_nd_state_create(nq, MOONLAB_STATE_REP_DENSE, &cfg);
        ADV_CHECK(sec != NULL && den != NULL, "K0 create sector/dense");

        moonlab_bitvec_t init_bv;
        moonlab_bitvec_from_u64(&init_bv, 0b00010101ULL); /* 3 particles */
        ADV_CHECK(moonlab_nd_set_basis(sec, &init_bv) == MOONLAB_ND_OK, "sector set_basis");
        ADV_CHECK(moonlab_nd_set_basis(den, &init_bv) == MOONLAB_ND_OK, "dense set_basis");

        /* Apply 24 particle-conserving Givens + RZ + CZ + SWAP gates */
        uint64_t rng = 0x5EC704BEEFULL;
        for (size_t g = 0; g < 24u; ++g) {
            size_t q0 = (size_t)(adv_rng(&rng) % nq);
            size_t q1 = (size_t)(adv_rng(&rng) % (nq - 1u));
            if (q1 >= q0) q1++;
            double th = (adv_uniform(&rng) - 0.5) * 3.0;
            int k = (int)(g % 4u);
            if (k == 0) {
                ADV_CHECK(moonlab_nd_apply_givens(sec, q0, q1, th) == MOONLAB_ND_OK, "sec givens");
                ADV_CHECK(moonlab_nd_apply_givens(den, q0, q1, th) == MOONLAB_ND_OK, "den givens");
            } else if (k == 1) {
                ADV_CHECK(moonlab_nd_apply_rz(sec, q0, th) == MOONLAB_ND_OK, "sec rz");
                ADV_CHECK(moonlab_nd_apply_rz(den, q0, th) == MOONLAB_ND_OK, "den rz");
            } else if (k == 2) {
                ADV_CHECK(moonlab_nd_apply_cz(sec, q0, q1) == MOONLAB_ND_OK, "sec cz");
                ADV_CHECK(moonlab_nd_apply_cz(den, q0, q1) == MOONLAB_ND_OK, "den cz");
            } else {
                ADV_CHECK(moonlab_nd_apply_swap(sec, q0, q1) == MOONLAB_ND_OK, "sec swap");
                ADV_CHECK(moonlab_nd_apply_swap(den, q0, q1) == MOONLAB_ND_OK, "den swap");
            }
        }
        moonlab_nd_telemetry_t tel;
        ADV_CHECK(moonlab_nd_telemetry(sec, &tel) == MOONLAB_ND_OK &&
                  tel.active_rep == MOONLAB_STATE_REP_SYMMETRY_SECTOR &&
                  tel.migrations_count == 0u,
                  "K0 sector must remain in SYMMETRY_SECTOR on conserving gates");
        double max_err = 0.0, leak_prob = 0.0;
        for (uint64_t x = 0; x < (1ULL << nq); ++x) {
            moonlab_bitvec_t bv;
            moonlab_bitvec_from_u64(&bv, x);
            moonlab_nd_complex_t as = 0.0, ad = 0.0;
            ADV_CHECK(moonlab_nd_get_amplitude(sec, &bv, &as) == MOONLAB_ND_OK, "sec get_amp");
            ADV_CHECK(moonlab_nd_get_amplitude(den, &bv, &ad) == MOONLAB_ND_OK, "den get_amp");
            double e = cabs(as - ad);
            if (e > max_err) max_err = e;
            if (moonlab_bitvec_popcount(&bv) != n_part) {
                leak_prob += creal(as) * creal(as) + cimag(as) * cimag(as);
            }
        }
        ADV_CHECK(max_err < 1e-12, "K0 Sector vs Dense max_err=%.3e >= 1e-12", max_err);
        ADV_CHECK(leak_prob == 0.0, "K0 Sector particle leak_prob=%.3e != 0", leak_prob);

        /* Non-conserving gates X, H trigger lossless auto-promotion out of SYMMETRY_SECTOR */
        ADV_CHECK(moonlab_nd_apply_x(sec, 0u) == MOONLAB_ND_OK &&
                  moonlab_nd_apply_x(den, 0u) == MOONLAB_ND_OK, "K0 sector auto-promote X");
        ADV_CHECK(moonlab_nd_apply_h(sec, 1u) == MOONLAB_ND_OK &&
                  moonlab_nd_apply_h(den, 1u) == MOONLAB_ND_OK, "K0 sector auto-promote H");
        ADV_CHECK(moonlab_nd_telemetry(sec, &tel) == MOONLAB_ND_OK &&
                  tel.active_rep != MOONLAB_STATE_REP_SYMMETRY_SECTOR &&
                  tel.migrations_count >= 1u,
                  "K0 sector must auto-promote on X/H");
        double post_err = 0.0;
        for (uint64_t x = 0; x < (1ULL << nq); ++x) {
            moonlab_bitvec_t bv;
            moonlab_bitvec_from_u64(&bv, x);
            moonlab_nd_complex_t as = 0.0, ad = 0.0;
            moonlab_nd_get_amplitude(sec, &bv, &as);
            moonlab_nd_get_amplitude(den, &bv, &ad);
            double e = cabs(as - ad);
            if (e > post_err) post_err = e;
        }
        ADV_CHECK(post_err < 1e-12, "K0 Sector post-promote max_err=%.3e >= 1e-12", post_err);
        printf("  [K0] Symmetry Sector (8q, N=3): max_err = %.2e, leak = %.1e, post-promote err = %.2e\n",
               max_err, leak_prob, post_err);
        moonlab_nd_state_free(sec);
        moonlab_nd_state_free(den);
    }

    /* 1c: Sparse Bitstring vs Dense */
    {
        const size_t nq = 8u;
        moonlab_nd_config_t scfg = cfg;
        scfg.prune_threshold = 0.0;
        moonlab_nd_state_t* sp = moonlab_nd_state_create(nq, MOONLAB_STATE_REP_SPARSE, &scfg);
        moonlab_nd_state_t* dn = moonlab_nd_state_create(nq, MOONLAB_STATE_REP_DENSE, &cfg);
        uint64_t rng = 0x5BA45E1234ULL;
        for (size_t g = 0; g < 30u; ++g) {
            size_t q0 = (size_t)(adv_rng(&rng) % nq);
            size_t q1 = (size_t)(adv_rng(&rng) % (nq - 1u));
            if (q1 >= q0) q1++;
            double th = (adv_uniform(&rng) - 0.5) * 2.5;
            switch (g % 5u) {
                case 0: moonlab_nd_apply_h(sp, q0); moonlab_nd_apply_h(dn, q0); break;
                case 1: moonlab_nd_apply_rx(sp, q0, th); moonlab_nd_apply_rx(dn, q0, th); break;
                case 2: moonlab_nd_apply_ry(sp, q0, th); moonlab_nd_apply_ry(dn, q0, th); break;
                case 3: moonlab_nd_apply_cnot(sp, q0, q1); moonlab_nd_apply_cnot(dn, q0, q1); break;
                case 4: {
                    size_t ctrls[2] = {q0, q1};
                    size_t tgt = (q0 + q1 + 1u) % nq;
                    while (tgt == q0 || tgt == q1) tgt = (tgt + 1u) % nq;
                    moonlab_nd_apply_mcx(sp, ctrls, 2u, tgt);
                    moonlab_nd_apply_mcx(dn, ctrls, 2u, tgt);
                    break;
                }
            }
        }
        double max_err = 0.0;
        for (uint64_t x = 0; x < (1ULL << nq); ++x) {
            moonlab_bitvec_t bv;
            moonlab_bitvec_from_u64(&bv, x);
            moonlab_nd_complex_t as = 0.0, ad = 0.0;
            moonlab_nd_get_amplitude(sp, &bv, &as);
            moonlab_nd_get_amplitude(dn, &bv, &ad);
            double e = cabs(as - ad);
            if (e > max_err) max_err = e;
        }
        ADV_CHECK(max_err < 1e-12, "K0 Sparse vs Dense max_err=%.3e >= 1e-12", max_err);
        printf("  [K0] Sparse Bitstring vs Dense (8q, 30 gates+MCX): max err = %.2e\n", max_err);
        moonlab_nd_state_free(sp);
        moonlab_nd_state_free(dn);
    }

    /* 1d: Adaptive Router error handling on invalid/zero/NaN inputs */
    {
        ADV_CHECK(moonlab_nd_state_create(0u, MOONLAB_STATE_REP_ADAPTIVE, &cfg) == NULL,
                  "K0 adaptive num_qubits=0 must return NULL");
        ADV_CHECK(moonlab_nd_state_create(MOONLAB_ND_MAX_QUBITS + 1u, MOONLAB_STATE_REP_ADAPTIVE, &cfg) == NULL,
                  "K0 adaptive num_qubits>MAX must return NULL");
        moonlab_nd_state_t* adp = moonlab_nd_state_create(4u, MOONLAB_STATE_REP_ADAPTIVE, &cfg);
        ADV_CHECK(adp != NULL, "K0 adaptive create 4q");
        ADV_CHECK(moonlab_nd_apply_h(adp, 4u) == MOONLAB_ND_ERR_QUBIT,
                  "K0 adaptive OOB qubit must return ERR_QUBIT");
        ADV_CHECK(moonlab_nd_apply_cnot(adp, 2u, 2u) != MOONLAB_ND_OK,
                  "K0 adaptive CNOT(q,q) must fail");
        ADV_CHECK(moonlab_nd_apply_rx(adp, 0u, NAN) == MOONLAB_ND_ERR_INVALID,
                  "K0 adaptive Rx(NAN) must return ERR_INVALID");
        ADV_CHECK(moonlab_nd_apply_ry(adp, 0u, INFINITY) == MOONLAB_ND_ERR_INVALID,
                  "K0 adaptive Ry(INF) must return ERR_INVALID");
        ADV_CHECK(moonlab_nd_apply_rz(adp, 0u, -INFINITY) == MOONLAB_ND_ERR_INVALID,
                  "K0 adaptive Rz(-INF) must return ERR_INVALID");
        ADV_CHECK(moonlab_nd_apply_givens(adp, 0u, 1u, NAN) == MOONLAB_ND_ERR_INVALID,
                  "K0 adaptive Givens(NAN) must return ERR_INVALID");
        ADV_CHECK(moonlab_nd_apply_1q(adp, 0u, NAN, 0.0, 0.0, 1.0) == MOONLAB_ND_ERR_INVALID,
                  "K0 adaptive apply_1q(NAN) must return ERR_INVALID");
        /* State should still be intact |0000> with norm_sq == 1.0 */
        double nsq = 0.0;
        ADV_CHECK(moonlab_nd_norm_sq(adp, &nsq) == MOONLAB_ND_OK && fabs(nsq - 1.0) < 1e-12,
                  "K0 adaptive state corrupted after invalid calls: norm_sq=%.3e", nsq);
        moonlab_nd_state_free(adp);
        printf("  [K0] Adaptive Router invalid/zero/NaN guards: ok\n");
    }
}

/* =========================================================================
 * 2. K1: Fermion Maps Anticommutation & SPD Heisenberg vs Dense
 * ========================================================================= */
static double pauli_sum_anticomm_error(const moonlab_pauli_sum_t* a,
                                       const moonlab_pauli_sum_t* b,
                                       double expected_id) {
    moonlab_pauli_sum_t* ab = moonlab_pauli_sum_mul(a, b, 1e-15);
    moonlab_pauli_sum_t* ba = moonlab_pauli_sum_mul(b, a, 1e-15);
    if (!ab || !ba) { moonlab_pauli_sum_free(ab); moonlab_pauli_sum_free(ba); return 1e9; }

    /* Form ac = ab + ba - expected_id * I */
    moonlab_pauli_term_t* terms = (moonlab_pauli_term_t*)malloc((ba->count + 1u) * sizeof(moonlab_pauli_term_t));
    size_t nb = moonlab_pauli_sum_export(ba, terms, ba->count);
    for (size_t k = 0; k < nb; ++k) {
        moonlab_pauli_sum_add(ab, &terms[k].key, terms[k].coeff);
    }
    free(terms);

    moonlab_pauli_str_t id;
    moonlab_pauli_identity(&id);
    if (expected_id != 0.0) {
        moonlab_pauli_sum_add(ab, &id, -expected_id);
    }
    double err = moonlab_pauli_sum_l1_norm(ab);
    moonlab_pauli_sum_free(ab);
    moonlab_pauli_sum_free(ba);
    return err;
}

static void test_k1_adversarial(void) {
    printf("\n=== [K1] Fermion Anticommutation (N=8) & SPD Heisenberg vs Dense ===\n");
    const size_t N = 8u;
    const moonlab_fermion_map_t maps[3] = {
        MOONLAB_FMAP_JORDAN_WIGNER,
        MOONLAB_FMAP_PARITY,
        MOONLAB_FMAP_BRAVYI_KITAEV
    };
    const char* map_names[3] = {"Jordan-Wigner", "Parity", "Bravyi-Kitaev"};

    for (int m = 0; m < 3; ++m) {
        moonlab_pauli_sum_t* c[8];
        moonlab_pauli_sum_t* cdag[8];
        for (size_t i = 0; i < N; ++i) {
            c[i] = moonlab_fermion_operator(N, i, false, maps[m]);
            cdag[i] = moonlab_fermion_operator(N, i, true, maps[m]);
            ADV_CHECK(c[i] != NULL && cdag[i] != NULL, "K1 fermion_operator %s i=%zu", map_names[m], i);
        }
        double max_car1 = 0.0, max_car2 = 0.0;
        for (size_t i = 0; i < N; ++i) {
            for (size_t j = 0; j < N; ++j) {
                double e1 = pauli_sum_anticomm_error(c[i], cdag[j], (i == j) ? 1.0 : 0.0);
                double e2 = pauli_sum_anticomm_error(c[i], c[j], 0.0);
                if (e1 > max_car1) max_car1 = e1;
                if (e2 > max_car2) max_car2 = e2;
            }
        }
        for (size_t i = 0; i < N; ++i) {
            moonlab_pauli_sum_free(c[i]);
            moonlab_pauli_sum_free(cdag[i]);
        }
        ADV_CHECK(max_car1 < 1e-12, "K1 %s {c_i, c_j^dag} max_err=%.3e", map_names[m], max_car1);
        ADV_CHECK(max_car2 < 1e-12, "K1 %s {c_i, c_j} max_err=%.3e", map_names[m], max_car2);
        printf("  [K1] %-14s (N=8, 64 pairs): max |{c_i,c_j^dag}-d_ij| = %.2e, max |{c_i,c_j}| = %.2e\n",
               map_names[m], max_car1, max_car2);
    }

    /* 2b: SPD Heisenberg expectation vs exact dense statevector under multi-layer Clifford+Rzz+Rx */
    {
        const size_t nq = 6u;
        const size_t layers = 3u;
        moonlab_nd_config_t cfg;
        moonlab_nd_config_default(&cfg);
        moonlab_nd_state_t* dense = moonlab_nd_state_create(nq, MOONLAB_STATE_REP_DENSE, &cfg);

        /* Record circuit to apply in reverse in Heisenberg picture */
        typedef struct { int kind; size_t q0, q1; double theta; } gate_rec_t;
        gate_rec_t recs[256];
        size_t n_recs = 0u;
        uint64_t rng = 0x5BD7077E4ULL;

        for (size_t l = 0; l < layers; ++l) {
            /* H / S / CNOT / CZ Clifford layer */
            for (size_t q = 0; q < nq; ++q) {
                if ((l + q) % 2u == 0u) {
                    moonlab_nd_apply_h(dense, q);
                    recs[n_recs++] = (gate_rec_t){0, q, 0, 0.0};
                } else {
                    moonlab_nd_apply_s(dense, q);
                    recs[n_recs++] = (gate_rec_t){1, q, 0, 0.0};
                }
            }
            for (size_t q = 0; q + 1u < nq; ++q) {
                if (q % 2u == 0u) {
                    moonlab_nd_apply_cnot(dense, q, q + 1u);
                    recs[n_recs++] = (gate_rec_t){2, q, q + 1u, 0.0};
                } else {
                    moonlab_nd_apply_cz(dense, q, q + 1u);
                    recs[n_recs++] = (gate_rec_t){3, q, q + 1u, 0.0};
                }
            }
            /* Rzz layer: exp(-i theta/2 Z_q Z_{q+1}) = CNOT(q,q+1) Rz(theta, q+1) CNOT(q,q+1) */
            for (size_t q = 0; q + 1u < nq; ++q) {
                double th = (adv_uniform(&rng) - 0.5) * 0.7;
                moonlab_nd_apply_cnot(dense, q, q + 1u);
                moonlab_nd_apply_rz(dense, q + 1u, th);
                moonlab_nd_apply_cnot(dense, q, q + 1u);
                recs[n_recs++] = (gate_rec_t){4, q, q + 1u, th};
            }
            /* Rx layer */
            for (size_t q = 0; q < nq; ++q) {
                double th = (adv_uniform(&rng) - 0.5) * 0.7;
                moonlab_nd_apply_rx(dense, q, th);
                recs[n_recs++] = (gate_rec_t){5, q, 0u, th};
            }
        }

        /* Exact observable O = Z_0 Z_3 + 0.5 * X_2 */
        moonlab_pauli_sum_t* obs = moonlab_pauli_sum_create(nq, 64u);
        moonlab_pauli_str_t p1, p2;
        moonlab_pauli_identity(&p1);
        moonlab_pauli_set(&p1, 0u, MOONLAB_P_Z);
        moonlab_pauli_set(&p1, 3u, MOONLAB_P_Z);
        moonlab_pauli_sum_add(obs, &p1, 1.0);
        moonlab_pauli_identity(&p2);
        moonlab_pauli_set(&p2, 2u, MOONLAB_P_X);
        moonlab_pauli_sum_add(obs, &p2, 0.5);

        /* Exact SPD config (no truncation!) */
        moonlab_spd_config_t spd_cfg = {0u, 0u, 0.0};
        for (size_t i = n_recs; i-- > 0;) {
            gate_rec_t g = recs[i];
            if (g.kind == 0) moonlab_spd_apply_h(obs, g.q0);
            else if (g.kind == 1) moonlab_spd_apply_s(obs, g.q0);
            else if (g.kind == 2) moonlab_spd_apply_cnot(obs, g.q0, g.q1);
            else if (g.kind == 3) moonlab_spd_apply_cz(obs, g.q0, g.q1);
            else if (g.kind == 4) {
                moonlab_pauli_str_t gen;
                moonlab_pauli_identity(&gen);
                moonlab_pauli_set(&gen, g.q0, MOONLAB_P_Z);
                moonlab_pauli_set(&gen, g.q1, MOONLAB_P_Z);
                moonlab_spd_apply_pauli_rot(obs, &gen, g.theta, &spd_cfg);
            } else if (g.kind == 5) {
                moonlab_pauli_str_t gen;
                moonlab_pauli_identity(&gen);
                moonlab_pauli_set(&gen, g.q0, MOONLAB_P_X);
                moonlab_spd_apply_pauli_rot(obs, &gen, g.theta, &spd_cfg);
            }
        }
        double exp_spd = moonlab_spd_expect_zero(obs);

        double ez03 = 0.0, ex2 = 0.0;
        moonlab_nd_pauli_t ops1[2] = {MOONLAB_ND_PAULI_Z, MOONLAB_ND_PAULI_Z};
        size_t qs1[2] = {0u, 3u};
        moonlab_nd_pauli_t ops2[1] = {MOONLAB_ND_PAULI_X};
        size_t qs2[1] = {2u};
        moonlab_nd_expectation_pauli(dense, ops1, qs1, 2u, &ez03);
        moonlab_nd_expectation_pauli(dense, ops2, qs2, 1u, &ex2);
        double exp_dense = ez03 + 0.5 * ex2;
        double diff = fabs(exp_spd - exp_dense);
        ADV_CHECK(diff < 1e-11, "K1 SPD vs Dense diff=%.3e >= 1e-11 (spd=%.12f dense=%.12f)",
                  diff, exp_spd, exp_dense);
        printf("  [K1] SPD Heisenberg vs Dense (6q, 3 layers Clifford+Rzz+Rx): |diff| = %.2e (terms=%zu)\n",
               diff, obs->count);
        moonlab_pauli_sum_free(obs);
        moonlab_nd_state_free(dense);
    }
}

/* =========================================================================
 * 3. K2: MPDO Physicality under Heavy Noise & Aggressive Truncation
 * ========================================================================= */
static void test_k2_adversarial(void) {
    printf("\n=== [K2] MPDO Physicality under Heavy Noise & Truncation ===\n");
    /* 3a: noise_mpdo.h 4-qubit MPDO under 12 layers of depol + amp-damp + phase-damp + unitaries */
    {
        const uint32_t nq = 4u;
        moonlab_mpdo_t* m = moonlab_mpdo_create(nq, 8u);
        ADV_CHECK(m != NULL, "K2 mpdo create");

        /* Apply Hadamard + T-like single-qubit Kraus unitary to populate off-diagonals */
        const double inv_s2 = 1.0 / sqrt(2.0);
        const mpdo_complex_t H_kraus[4] = {inv_s2, inv_s2, inv_s2, -inv_s2};
        const mpdo_complex_t S_kraus[4] = {1.0, 0.0, 0.0, I};
        for (uint32_t q = 0; q < nq; ++q) {
            ADV_CHECK(moonlab_mpdo_apply_kraus_1q(m, q, H_kraus, 1u) == MPDO_SUCCESS, "mpdo H");
            ADV_CHECK(moonlab_mpdo_apply_kraus_1q(m, q, S_kraus, 1u) == MPDO_SUCCESS, "mpdo S");
        }
        for (int layer = 0; layer < 12; ++layer) {
            for (uint32_t q = 0; q < nq; ++q) {
                ADV_CHECK(moonlab_mpdo_apply_depolarizing_1q(m, q, 0.08) == MPDO_SUCCESS, "mpdo depol");
                ADV_CHECK(moonlab_mpdo_apply_amplitude_damping_1q(m, q, 0.12) == MPDO_SUCCESS, "mpdo ad");
                ADV_CHECK(moonlab_mpdo_apply_phase_damping_1q(m, q, 0.15) == MPDO_SUCCESS, "mpdo pd");
            }
        }
        double tr = moonlab_mpdo_trace(m);
        ADV_CHECK(fabs(tr - 1.0) < 1e-10, "K2 noise_mpdo |Tr-1|=%.3e", fabs(tr - 1.0));
        double min_ev_all = 1.0;
        for (uint32_t q = 0; q < nq; ++q) {
            double rx = 0.0, ry = 0.0, rz = 0.0;
            ADV_CHECK(moonlab_mpdo_expect_pauli_1q(m, q, 1u, &rx) == MPDO_SUCCESS, "mpdo X");
            ADV_CHECK(moonlab_mpdo_expect_pauli_1q(m, q, 2u, &ry) == MPDO_SUCCESS, "mpdo Y");
            ADV_CHECK(moonlab_mpdo_expect_pauli_1q(m, q, 3u, &rz) == MPDO_SUCCESS, "mpdo Z");
            double bloch = sqrt(rx * rx + ry * ry + rz * rz);
            double ev_min = 0.5 * (1.0 - bloch);
            if (ev_min < min_ev_all) min_ev_all = ev_min;
            ADV_CHECK(ev_min >= -1e-10, "K2 noise_mpdo q=%u min_eig=%.3e", q, ev_min);
        }
        printf("  [K2] noise_mpdo (4q, 12 noise layers): |Tr-1|=%.2e, min_1RDM_eig=%+.2e\n",
               fabs(tr - 1.0), min_ev_all);
        moonlab_mpdo_free(m);
    }

    /* 3b: Purity-preserving MPDO aggressive rank truncation across 12 noisy layers (dim=8, rank=8 -> 2) */
    {
        const size_t dim = 8u;
        const size_t r_in = 8u;
        double _Complex* M = (double _Complex*)calloc(dim * r_in, sizeof(double _Complex));
        double _Complex* rho = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
        uint64_t rng = 0xAB00D01234ULL;

        /* Start with a full-rank random complex purification factor M */
        for (size_t i = 0; i < dim * r_in; ++i) {
            M[i] = (adv_uniform(&rng) - 0.5) + I * (adv_uniform(&rng) - 0.5);
        }

        for (int layer = 0; layer < 12; ++layer) {
            /* Mix noise into purification factor and aggressively truncate to rank 2, 3, or 4 */
            size_t target_r = (size_t)(2u + (layer % 3));
            moonlab_mpdo_trunc_result_t info;
            int rc = moonlab_mpdo_truncate_positive(dim, r_in, M, target_r, rho, &info);
            ADV_CHECK(rc == 0, "K2 mpdo_truncate_positive layer=%d rc=%d", layer, rc);
            ADV_CHECK(info.kept_rank == target_r, "K2 kept_rank=%zu != %zu", info.kept_rank, target_r);

            char lbl[64];
            if (layer == 0 || layer == 11) {
                snprintf(lbl, sizeof(lbl), "K2 MPDO trunc layer=%d r=%zu", layer, target_r);
                check_density_matrix_physical(lbl, dim, rho, 1e-10, 1e-10, 1e-8);
            } else {
                double ev[8];
                adv_herm_eigs(dim, rho, ev);
                double minev = ev[0];
                for (size_t k = 1; k < dim; ++k) if (ev[k] < minev) minev = ev[k];
                ADV_CHECK(fabs(info.trace_value - 1.0) < 1e-10, "K2 layer %d Tr", layer);
                ADV_CHECK(minev >= -1e-8, "K2 layer %d minev=%.3e", layer, minev);
            }
            /* Feed noisy perturbation of rho into next layer's M */
            for (size_t i = 0; i < dim * r_in; ++i) {
                M[i] = 0.85 * rho[i] + 0.15 * ((adv_uniform(&rng) - 0.5) + I * (adv_uniform(&rng) - 0.5));
            }
        }
        free(M);
        free(rho);
    }
}

/* =========================================================================
 * 4. K3: Stiff Open-System Dynamics (Lindblad, Multi-pole HEOM, MPS-TEMPO)
 * ========================================================================= */
static void test_k3_adversarial(void) {
    printf("\n=== [K3] Stiff Open-System Dynamics (Lindblad, HEOM, MPS-TEMPO) ===\n");
    const double _Complex rho0[4] = {0.8, 0.2 + 0.15 * I, 0.2 - 0.15 * I, 0.2};
    const double _Complex H[4] = {0.25, 0.5, 0.5, -0.25};
    const double _Complex Q[4] = {0.5, 0.0, 0.0, -0.5};

    /* 4a: GKSL Lindblad RK4 under stiff dissipation (gamma_down=4.0, gamma_phi=3.0) */
    {
        const double _Complex L1[4] = {0.0, 2.0, 0.0, 0.0};          /* sqrt(4) sigma_- */
        const double _Complex L2[4] = {1.22474487, 0.0, 0.0, -1.22474487}; /* sqrt(1.5) Z */
        const double _Complex* Lops[2] = {L1, L2};
        double _Complex rho_out[4];
        ADV_CHECK(moonlab_lindblad_evolve(2u, H, Lops, 2u, rho0, 0.005, 400u, rho_out) == 0,
                  "K3 Lindblad evolve");
        check_density_matrix_physical("K3 Lindblad stiff (g=4,gphi=3)", 2u, rho_out, 1e-10, 1e-10, 1e-6);
    }

    /* 4b: Multi-pole HEOM (Matsubara & Pade) at stiff coupling (beta=5.0 and beta=0.2) */
    {
        const double betas[2] = {5.0, 0.2};
        for (int bi = 0; bi < 2; ++bi) {
            double beta = betas[bi];
            for (int use_pade = 0; use_pade <= 1; ++use_pade) {
                double _Complex rho_heom[4];
                double dt = (beta > 1.0) ? 0.002 : 0.001;
                size_t steps = (beta > 1.0) ? 250u : 200u;
                int rc = moonlab_heom_drude_lorentz_evolve(
                    2u, H, Q, 0.5, 8.0, beta, 2u, (use_pade != 0), 4u,
                    rho0, dt, steps, rho_heom);
                ADV_CHECK(rc == 0, "K3 HEOM rc=%d beta=%.1f pade=%d", rc, beta, use_pade);
                char lbl[64];
                snprintf(lbl, sizeof(lbl), "K3 HEOM %s (b=%.1f,lam=0.5,g=8)",
                         use_pade ? "Pade" : "Mats", beta);
                check_density_matrix_physical(lbl, 2u, rho_heom, 1e-10, 1e-10, 1e-6);
            }
        }
    }

    /* 4c: MPS-TEMPO at stiff coupling (alpha=0.5, w_c=8.0, beta=5.0 and beta=0.2) */
    {
        const double betas[2] = {5.0, 0.2};
        for (int bi = 0; bi < 2; ++bi) {
            double beta = betas[bi];
            double _Complex rho_t[4];
            size_t chi_used = 0u;
            int rc = moonlab_tempo_spin_boson_mps(
                0.5, 1.0, 0.5, 8.0, beta,
                0.05, 14u, 8u, 24u, 1e-9,
                rho0, rho_t, &chi_used);
            ADV_CHECK(rc == 0, "K3 MPS-TEMPO stiff rc=%d beta=%.1f", rc, beta);
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "K3 MPS-TEMPO (a=0.5,wc=8,b=%.1f)", beta);
            check_density_matrix_physical(lbl, 2u, rho_t, 1e-10, 1e-10, 1e-6);
        }
    }
}

/* =========================================================================
 * 5. K4: Sparse-Blossom MWPM & qLDPC Decoders
 * ========================================================================= */
/* Exact brute-force minimum-weight matching for small graphs (<= 10 defects) */
static double brute_force_mwpm_rec(size_t k, const uint32_t* defs, uint32_t mask,
                                   const moonlab_dem_graph* g) {
    if (mask == 0u) return 0.0;
    size_t i = 0;
    while (!(mask & (1u << i))) i++;
    uint32_t rest = mask ^ (1u << i);
    /* Option 1: match i to boundary */
    double best = g->bdist[defs[i]] + brute_force_mwpm_rec(k, defs, rest, g);
    /* Option 2: match i to some j > i */
    for (size_t j = i + 1u; j < k; ++j) {
        if (!(rest & (1u << j))) continue;
        double d = g->dist_to[defs[i] * g->ndet + defs[j]];
        double cand = d + brute_force_mwpm_rec(k, defs, rest ^ (1u << j), g);
        if (cand < best) best = cand;
    }
    return best;
}

static void test_k4_adversarial(void) {
    printf("\n=== [K4] Sparse-Blossom MWPM & qLDPC Decoders Stress ===\n");
    /* 5a: Build d=5 surface-code 2D grid detector graph (25 detectors) with boundary & weights */
    {
        const size_t L = 5u;
        const size_t ndet = L * L;
        uint32_t ea[128], eb[128];
        double ewt[128];
        uint64_t eobs[128];
        size_t ne = 0u;
        uint64_t rng = 0x5B055041ULL;

        for (size_t r = 0; r < L; ++r) {
            for (size_t c = 0; c < L; ++c) {
                uint32_t u = (uint32_t)(r * L + c);
                if (c + 1u < L) {
                    ea[ne] = u; eb[ne] = u + 1u;
                    ewt[ne] = 1.0 + 0.5 * adv_uniform(&rng);
                    eobs[ne] = 0ULL;
                    ne++;
                }
                if (r + 1u < L) {
                    ea[ne] = u; eb[ne] = u + (uint32_t)L;
                    ewt[ne] = 1.0 + 0.5 * adv_uniform(&rng);
                    eobs[ne] = 0ULL;
                    ne++;
                }
                if (c == 0u || c + 1u == L) {
                    ea[ne] = u; eb[ne] = MOONLAB_DEM_BOUNDARY;
                    ewt[ne] = 1.0 + 0.5 * adv_uniform(&rng);
                    eobs[ne] = (c == 0u) ? 1ULL : 0ULL;
                    ne++;
                }
            }
        }
        moonlab_dem_graph dg;
        memset(&dg, 0, sizeof(dg));
        ADV_CHECK(moonlab_dem_graph_build(&dg, ndet, 1u, ea, eb, ewt, eobs, ne,
                                          NULL, NULL, NULL, NULL, 0u) == 0, "K4 dem_graph_build");
        ADV_CHECK(moonlab_dem_graph_build_apsp(&dg, 0, 64u) == 1, "K4 dem_graph_build_apsp");

        moonlab_sb_graph sbg;
        ADV_CHECK(moonlab_sb_graph_init(&sbg, &dg) == 0, "K4 sb_graph_init");
        moonlab_sb_engine* eng = moonlab_sb_engine_new(&sbg);
        ADV_CHECK(eng != NULL, "K4 sb_engine_new");

        /* High-noise stress at p=0.05 and p=0.10: verify every defect is matched cleanly */
        const double ps[2] = {0.05, 0.10};
        size_t total_shots = 0u;
        for (int pi = 0; pi < 2; ++pi) {
            double p = ps[pi];
            for (int shot = 0; shot < 50; ++shot) {
                uint8_t syn[25] = {0};
                for (size_t e = 0; e < ne; ++e) {
                    if (adv_uniform(&rng) < p) {
                        syn[ea[e]] ^= 1u;
                        if (eb[e] != MOONLAB_DEM_BOUNDARY) syn[eb[e]] ^= 1u;
                    }
                }
                uint32_t defs[25];
                size_t nd = 0u;
                for (size_t d = 0; d < ndet; ++d) if (syn[d]) defs[nd++] = (uint32_t)d;

                uint64_t obs = 0ULL;
                double w = 0.0;
                uint32_t pairs[50];
                size_t npairs = 0u;
                int rc = moonlab_sb_decode_matches(eng, defs, nd, &obs, &w, pairs, &npairs);
                ADV_CHECK(rc == 0, "K4 sb_decode_matches failed p=%.2f shot=%d nd=%zu", p, shot, nd);

                /* Verify parity: every defect covered exactly once in pairs */
                uint8_t covered[25] = {0};
                for (size_t k = 0; k < npairs; ++k) {
                    uint32_t u = pairs[2u * k], v = pairs[2u * k + 1u];
                    ADV_CHECK(u < ndet, "K4 pair u OOB");
                    if (u < ndet) covered[u] ^= 1u;
                    if (v != MOONLAB_DEM_BOUNDARY) {
                        ADV_CHECK(v < ndet, "K4 pair v OOB");
                        if (v < ndet) covered[v] ^= 1u;
                    }
                }
                for (size_t d = 0; d < ndet; ++d) {
                    ADV_CHECK(covered[d] == syn[d],
                              "K4 syndrome mismatch p=%.2f shot=%d det=%zu", p, shot, d);
                }
                total_shots++;
            }
        }

        /* Exact optimality check against brute-force MWPM on <= 8 defects (25 trials) */
        double max_w_err = 0.0;
        for (int trial = 0; trial < 25; ++trial) {
            uint32_t defs[8];
            size_t nd = 0u;
            uint8_t used[25] = {0};
            size_t target_nd = 4u + (size_t)(trial % 5); /* 4..8 defects */
            while (nd < target_nd) {
                uint32_t d = (uint32_t)(adv_rng(&rng) % ndet);
                if (!used[d]) { used[d] = 1u; defs[nd++] = d; }
            }
            uint64_t obs = 0ULL;
            double w_sb = 0.0;
            ADV_CHECK(moonlab_sb_decode(eng, defs, nd, &obs, &w_sb) == 0, "K4 sb_decode opt");
            double w_exact = brute_force_mwpm_rec(nd, defs, (1u << nd) - 1u, &dg);
            double we = fabs(w_sb - w_exact);
            if (we > max_w_err) max_w_err = we;
            ADV_CHECK(we < 1e-4, "K4 SB suboptimal! trial=%d nd=%zu w_sb=%.6f w_exact=%.6f",
                      trial, nd, w_sb, w_exact);
        }
        printf("  [K4] Sparse-Blossom d=5 (%zu shots p=0.05/0.10, 25 exact checks): max |w_sb - w_opt| = %.2e\n",
               total_shots, max_w_err);

        moonlab_sb_engine_free(eng);
        moonlab_sb_graph_free(&sbg);
        moonlab_dem_graph_free(&dg);
    }

    /* 5b: qLDPC BP-OSD / BP-LSD / Relay-BP / Erasure syndrome satisfaction on BB [[72,12,6]] */
    {
        moonlab_parity_matrix_t* H = moonlab_parity_bivariate_bicycle_72_12_6();
        ADV_CHECK(H != NULL && H->num_checks == 36u && H->num_vars == 72u, "K4 BB 72_12_6");
        const moonlab_qldpc_decoder_kind_t kinds[4] = {
            MOONLAB_QLDPC_BP_OSD_0,
            MOONLAB_QLDPC_BP_OSD_CS,
            MOONLAB_QLDPC_BP_LSD,
            MOONLAB_QLDPC_RELAY_BP
        };
        const char* knames[4] = {"BP-OSD-0", "BP-OSD-CS", "BP-LSD", "Relay-BP"};
        uint64_t rng = 0x72126000ULL;

        for (int ki = 0; ki < 4; ++ki) {
            size_t converged = 0u, trials = 20u;
            for (size_t tr = 0; tr < trials; ++tr) {
                uint8_t err[72] = {0}, syn[36] = {0}, corr[72] = {0}, syn_chk[36] = {0};
                double priors[72];
                for (size_t j = 0; j < 72u; ++j) {
                    priors[j] = 0.05;
                    if (adv_uniform(&rng) < 0.05) err[j] = 1u;
                }
                moonlab_parity_syndrome(H, err, syn);
                moonlab_qldpc_decode_config_t cfg;
                moonlab_qldpc_config_default(&cfg);
                cfg.kind = kinds[ki];
                cfg.seed = 1000ULL + tr;
                moonlab_qldpc_decode_result_t res;
                int rc = moonlab_qldpc_decode(H, syn, priors, NULL, &cfg, corr, &res);
                ADV_CHECK(rc == 0, "K4 qldpc %s rc=%d", knames[ki], rc);
                if (res.converged) {
                    converged++;
                    moonlab_parity_syndrome(H, corr, syn_chk);
                    for (size_t c = 0; c < 36u; ++c) {
                        ADV_CHECK(syn_chk[c] == syn[c],
                                  "K4 %s claimed converged but H*e != s at check %zu", knames[ki], c);
                    }
                }
            }
            printf("  [K4] qLDPC %-9s (BB [[72,12,6]], p=0.05): %zu/%zu converged (100%% H*e==s)\n",
                   knames[ki], converged, trials);
        }

        /* Erasure decoder on Steane [[7,1,3]] correcting d-1 = 2 erasures */
        moonlab_parity_matrix_t* Hs = moonlab_parity_steane_7_1_3();
        size_t er_ok = 0u;
        for (size_t i = 0; i < 7u; ++i) {
            for (size_t j = i + 1u; j < 7u; ++j) {
                uint8_t err[7] = {0}, mask[7] = {0}, syn[3] = {0}, corr[7] = {0}, syn_chk[3] = {0};
                mask[i] = mask[j] = 1u;
                err[i] = 1u; err[j] = 1u;
                moonlab_parity_syndrome(Hs, err, syn);
                moonlab_qldpc_decode_result_t res;
                ADV_CHECK(moonlab_qldpc_decode_erasure(Hs, syn, mask, corr, &res) == 0, "K4 erasure");
                ADV_CHECK(res.converged, "K4 Steane 2-erasure must converge (%zu,%zu)", i, j);
                moonlab_parity_syndrome(Hs, corr, syn_chk);
                for (size_t c = 0; c < 3u; ++c) ADV_CHECK(syn_chk[c] == syn[c], "K4 erasure H*e==s");
                er_ok++;
            }
        }
        printf("  [K4] Steane [[7,1,3]] 2-erasure decoder: %zu/21 deterministic exact\n", er_ok);
        moonlab_parity_free(Hs);
        moonlab_parity_free(H);
    }
}

/* =========================================================================
 * 6. K5: Ross-Selinger Gridsynth across 40 Adversarial Angles
 * ========================================================================= */
static void mul_2x2(double _Complex A[4], const double _Complex B[4]) {
    /* A = B * A (left-multiply gate B onto accumulated unitary A) */
    double _Complex out[4];
    out[0] = B[0] * A[0] + B[1] * A[2];
    out[1] = B[0] * A[1] + B[1] * A[3];
    out[2] = B[2] * A[0] + B[3] * A[2];
    out[3] = B[2] * A[1] + B[3] * A[3];
    memcpy(A, out, sizeof(out));
}

static double eval_circuit_rz_frob_dist(const moonlab_ir_circuit_t* c, double theta) {
    const double inv_s2 = 1.0 / sqrt(2.0);
    const double _Complex U_H[4]   = {inv_s2, inv_s2, inv_s2, -inv_s2};
    const double _Complex U_X[4]   = {0.0, 1.0, 1.0, 0.0};
    const double _Complex U_Y[4]   = {0.0, -I, I, 0.0};
    const double _Complex U_Z[4]   = {1.0, 0.0, 0.0, -1.0};
    const double _Complex U_S[4]   = {1.0, 0.0, 0.0, I};
    const double _Complex U_SDG[4] = {1.0, 0.0, 0.0, -I};
    const double _Complex U_T[4]   = {1.0, 0.0, 0.0, cexp(I * M_PI / 4.0)};
    const double _Complex U_TDG[4] = {1.0, 0.0, 0.0, cexp(-I * M_PI / 4.0)};

    double _Complex U[4] = {1.0, 0.0, 0.0, 1.0};
    for (size_t i = 0; i < c->num_ops; ++i) {
        switch (c->ops[i].kind) {
            case MOONLAB_IR_H:   mul_2x2(U, U_H); break;
            case MOONLAB_IR_X:   mul_2x2(U, U_X); break;
            case MOONLAB_IR_Y:   mul_2x2(U, U_Y); break;
            case MOONLAB_IR_Z:   mul_2x2(U, U_Z); break;
            case MOONLAB_IR_S:   mul_2x2(U, U_S); break;
            case MOONLAB_IR_SDG: mul_2x2(U, U_SDG); break;
            case MOONLAB_IR_T:   mul_2x2(U, U_T); break;
            case MOONLAB_IR_TDG: mul_2x2(U, U_TDG); break;
            default: return 10.0; /* Non-Clifford+T gate emitted! */
        }
    }
    double _Complex rz0 = cexp(-0.5 * I * theta);
    double _Complex rz1 = cexp(+0.5 * I * theta);
    double _Complex V[4] = {rz0, 0.0, 0.0, rz1};
    /* Optimal global phase e^{i phi} = conj(Tr(U^H V)) / |Tr(U^H V)| avoids
     * catastrophic cancellation in sqrt(4 - 2|Tr|) near 0! */
    double _Complex tr = conj(U[0]) * rz0 + conj(U[3]) * rz1;
    double abs_tr = cabs(tr);
    double _Complex phase = (abs_tr > 1e-30) ? (conj(tr) / abs_tr) : (1.0 + 0.0 * I);
    double f2 = 0.0;
    for (int k = 0; k < 4; ++k) {
        double _Complex d = U[k] - phase * V[k];
        f2 += creal(d) * creal(d) + cimag(d) * cimag(d);
    }
    return sqrt(f2);
}

static void test_k5_adversarial(void) {
    printf("\n=== [K5] Ross-Selinger Gridsynth (40 Adversarial Angles, eps=1e-8 & 1e-10) ===\n");
    const double phi = 0.5 * (1.0 + sqrt(5.0));
    const double angles[40] = {
        0.0, 1e-7, -1e-7, 1e-5, -1e-5, 1e-3, -1e-3,
        M_PI / 8.0, -M_PI / 8.0, M_PI / 4.0, -M_PI / 4.0, M_PI / 2.0, -M_PI / 2.0,
        M_PI / 3.0, -M_PI / 3.0, M_PI / 5.0, M_PI / 7.0, M_PI / 11.0, M_PI / 13.0,
        M_PI, -M_PI, 2.0 * M_PI - 1e-6, -2.0 * M_PI + 1e-6, 3.0 * M_PI / 4.0,
        phi, -phi, 1.0 / phi, M_PI / phi, sqrt(2.0), -sqrt(2.0), sqrt(3.0),
        2.718281828459045, 0.123456789012345, -0.987654321098765,
        M_PI / 4.0 + 1e-6, M_PI / 4.0 - 1e-6, M_PI / 2.0 + 1e-7, M_PI - 1e-7,
        5.123456789, -4.321098765
    };
    const double eps_list[2] = {1e-8, 1e-10};

    for (int ei = 0; ei < 2; ++ei) {
        double eps = eps_list[ei];
        double max_dist = 0.0;
        size_t max_t = 0u, sum_t = 0u;
        for (int ai = 0; ai < 40; ++ai) {
            moonlab_ir_circuit_t* c = moonlab_ir_create(1u, 0u);
            moonlab_rz_synth_result_t res;
            int rc = moonlab_ir_synthesize_rz_clifford_t(angles[ai], eps, c, 0u, &res);
            ADV_CHECK(rc == 0, "K5 gridsynth failed angle[%d]=%.10g eps=%.1e", ai, angles[ai], eps);
            double dist = eval_circuit_rz_frob_dist(c, angles[ai]);
            if (dist > max_dist) max_dist = dist;
            if (res.t_count > max_t) max_t = res.t_count;
            sum_t += res.t_count;
            ADV_CHECK(dist <= eps,
                      "K5 gridsynth angle[%d]=%.10g eps=%.1e: dist=%.3e > eps (T=%zu)",
                      ai, angles[ai], eps, dist, res.t_count);
            ADV_CHECK(res.t_count <= 260u,
                      "K5 gridsynth excessive T-count=%zu at eps=%.1e", res.t_count, eps);
            moonlab_ir_free(c);
        }
        printf("  [K5] Gridsynth (40 angles, eps=%.0e): max ||U-e^{iphi}Rz||_F = %.2e, avg_T=%.1f, max_T=%zu\n",
               eps, max_dist, (double)sum_t / 40.0, max_t);
    }
}

/* =========================================================================
 * 7. D11: QNN Adjoint Gradients, HVP, TT-LoRA, MPS Born Machine
 * ========================================================================= */
static void test_d11_adversarial(void) {
    printf("\n=== [D11] QNN Adjoint Grad/HVP, TT-LoRA & MPS Born Machine ===\n");
    uint64_t rng = 0xD1100001ULL;

    /* 7a: QNN forward_backward_batch finite-difference check (dL/dtheta and dL/dx) */
    {
        const size_t B = 3u, nq = 4u, depth = 3u;
        const size_t n_in = B * nq;
        const size_t n_p = depth * nq * 2u;
        double inputs[12], params[24], grad_out[12];
        double exp_val[12], g_in[12], g_p[24];
        for (size_t i = 0; i < n_in; ++i) {
            inputs[i] = (adv_uniform(&rng) - 0.5) * 2.0;
            grad_out[i] = (adv_uniform(&rng) - 0.5) * 2.0;
        }
        for (size_t i = 0; i < n_p; ++i) params[i] = (adv_uniform(&rng) - 0.5) * 2.0;

        ADV_CHECK(moonlab_ml_qnn_forward_backward_batch(
            B, nq, depth, inputs, params, grad_out, exp_val, g_in, g_p) == 0, "D11 qnn fwd/bwd");

        const double h = 1e-6;
        double max_gp_err = 0.0, max_gx_err = 0.0;
        for (size_t p = 0; p < n_p; ++p) {
            double p_plus[24], p_minus[24], ep[12], em[12];
            memcpy(p_plus, params, sizeof(params));
            memcpy(p_minus, params, sizeof(params));
            p_plus[p] += h; p_minus[p] -= h;
            moonlab_ml_qnn_forward_backward_batch(B, nq, depth, inputs, p_plus, NULL, ep, NULL, NULL);
            moonlab_ml_qnn_forward_backward_batch(B, nq, depth, inputs, p_minus, NULL, em, NULL, NULL);
            double lp = 0.0, lm = 0.0;
            for (size_t i = 0; i < n_in; ++i) { lp += grad_out[i] * ep[i]; lm += grad_out[i] * em[i]; }
            double fd = (lp - lm) / (2.0 * h);
            double err = fabs(g_p[p] - fd);
            if (err > max_gp_err) max_gp_err = err;
        }
        for (size_t idx = 0; idx < n_in; ++idx) {
            double x_plus[12], x_minus[12], ep[12], em[12];
            memcpy(x_plus, inputs, sizeof(inputs));
            memcpy(x_minus, inputs, sizeof(inputs));
            x_plus[idx] += h; x_minus[idx] -= h;
            moonlab_ml_qnn_forward_backward_batch(B, nq, depth, x_plus, params, NULL, ep, NULL, NULL);
            moonlab_ml_qnn_forward_backward_batch(B, nq, depth, x_minus, params, NULL, em, NULL, NULL);
            double lp = 0.0, lm = 0.0;
            for (size_t i = 0; i < n_in; ++i) { lp += grad_out[i] * ep[i]; lm += grad_out[i] * em[i]; }
            double fd = (lp - lm) / (2.0 * h);
            double err = fabs(g_in[idx] - fd);
            if (err > max_gx_err) max_gx_err = err;
        }
        ADV_CHECK(max_gp_err < 1e-6, "D11 QNN dL/dtheta err=%.3e >= 1e-6", max_gp_err);
        ADV_CHECK(max_gx_err < 1e-6, "D11 QNN dL/dx err=%.3e >= 1e-6", max_gx_err);
        printf("  [D11] QNN Adjoint (B=3, 4q, d=3): max |dL/dtheta - FD| = %.2e, max |dL/dx - FD| = %.2e\n",
               max_gp_err, max_gx_err);

        /* 7b: QNN HVP finite-difference check */
        double vec_v[24], hvp[24], gp_plus[24], gp_minus[24], ones[4] = {1.0, 1.0, 1.0, 1.0}, exp1[4];
        for (size_t p = 0; p < n_p; ++p) vec_v[p] = (adv_uniform(&rng) - 0.5) * 1.5;
        ADV_CHECK(moonlab_ml_qnn_hvp(nq, depth, inputs, params, vec_v, hvp) == 0, "D11 qnn_hvp");

        double p_plus[24], p_minus[24];
        const double hv_h = 1e-6;
        for (size_t p = 0; p < n_p; ++p) {
            p_plus[p] = params[p] + hv_h * vec_v[p];
            p_minus[p] = params[p] - hv_h * vec_v[p];
        }
        moonlab_ml_qnn_forward_backward_batch(1u, nq, depth, inputs, p_plus, ones, exp1, NULL, gp_plus);
        moonlab_ml_qnn_forward_backward_batch(1u, nq, depth, inputs, p_minus, ones, exp1, NULL, gp_minus);
        double max_hvp_err = 0.0;
        for (size_t p = 0; p < n_p; ++p) {
            double fd = (gp_plus[p] - gp_minus[p]) / (2.0 * hv_h);
            double err = fabs(hvp[p] - fd);
            if (err > max_hvp_err) max_hvp_err = err;
        }
        ADV_CHECK(max_hvp_err < 1e-5, "D11 QNN HVP err=%.3e >= 1e-5", max_hvp_err);
        printf("  [D11] QNN HVP (4q, d=3): max |H*v - FD| = %.2e\n", max_hvp_err);
    }

    /* 7c: TT-LoRA forward/backward finite-difference check */
    {
        const size_t B = 3u, d_out = 5u, d_in = 6u, rank = 2u;
        double x[18], A[10], Bmat[12], gy[15], y[15], gx[18], gA[10], gB[12];
        for (size_t i = 0; i < B * d_in; ++i) x[i] = adv_uniform(&rng) - 0.5;
        for (size_t i = 0; i < d_out * rank; ++i) A[i] = adv_uniform(&rng) - 0.5;
        for (size_t i = 0; i < rank * d_in; ++i) Bmat[i] = adv_uniform(&rng) - 0.5;
        for (size_t i = 0; i < B * d_out; ++i) gy[i] = adv_uniform(&rng) - 0.5;

        ADV_CHECK(moonlab_ml_tt_lora_forward_backward(
            B, d_out, d_in, rank, x, A, Bmat, gy, y, gx, gA, gB) == 0, "D11 tt_lora fwd/bwd");

        const double h = 1e-6;
        double max_err = 0.0;
        for (size_t i = 0; i < d_out * rank; ++i) {
            double Ap[10], Am[10], yp[15], ym[15];
            memcpy(Ap, A, sizeof(A)); memcpy(Am, A, sizeof(A));
            Ap[i] += h; Am[i] -= h;
            moonlab_ml_tt_lora_forward_backward(B, d_out, d_in, rank, x, Ap, Bmat, NULL, yp, NULL, NULL, NULL);
            moonlab_ml_tt_lora_forward_backward(B, d_out, d_in, rank, x, Am, Bmat, NULL, ym, NULL, NULL, NULL);
            double lp = 0.0, lm = 0.0;
            for (size_t j = 0; j < B * d_out; ++j) { lp += gy[j] * yp[j]; lm += gy[j] * ym[j]; }
            double e = fabs(gA[i] - (lp - lm) / (2.0 * h));
            if (e > max_err) max_err = e;
        }
        for (size_t i = 0; i < rank * d_in; ++i) {
            double Bp[12], Bm[12], yp[15], ym[15];
            memcpy(Bp, Bmat, sizeof(Bmat)); memcpy(Bm, Bmat, sizeof(Bmat));
            Bp[i] += h; Bm[i] -= h;
            moonlab_ml_tt_lora_forward_backward(B, d_out, d_in, rank, x, A, Bp, NULL, yp, NULL, NULL, NULL);
            moonlab_ml_tt_lora_forward_backward(B, d_out, d_in, rank, x, A, Bm, NULL, ym, NULL, NULL, NULL);
            double lp = 0.0, lm = 0.0;
            for (size_t j = 0; j < B * d_out; ++j) { lp += gy[j] * yp[j]; lm += gy[j] * ym[j]; }
            double e = fabs(gB[i] - (lp - lm) / (2.0 * h));
            if (e > max_err) max_err = e;
        }
        for (size_t i = 0; i < B * d_in; ++i) {
            double xp[18], xm[18], yp[15], ym[15];
            memcpy(xp, x, sizeof(x)); memcpy(xm, x, sizeof(x));
            xp[i] += h; xm[i] -= h;
            moonlab_ml_tt_lora_forward_backward(B, d_out, d_in, rank, xp, A, Bmat, NULL, yp, NULL, NULL, NULL);
            moonlab_ml_tt_lora_forward_backward(B, d_out, d_in, rank, xm, A, Bmat, NULL, ym, NULL, NULL, NULL);
            double lp = 0.0, lm = 0.0;
            for (size_t j = 0; j < B * d_out; ++j) { lp += gy[j] * yp[j]; lm += gy[j] * ym[j]; }
            double e = fabs(gx[i] - (lp - lm) / (2.0 * h));
            if (e > max_err) max_err = e;
        }
        ADV_CHECK(max_err < 1e-6, "D11 TT-LoRA backward max_err=%.3e >= 1e-6", max_err);
        printf("  [D11] TT-LoRA forward/backward (d_out=5, d_in=6, r=2): max |grad - FD| = %.2e\n", max_err);
    }

    /* 7d: MPS Born Machine exact probability sum |sum P(x) - 1| < 1e-10 */
    {
        const size_t bits_list[2] = {6u, 8u};
        const size_t chi_list[2] = {4u, 6u};
        for (int bi = 0; bi < 2; ++bi) {
            size_t nb = bits_list[bi], chi = chi_list[bi];
            moonlab_born_machine_t* bm = moonlab_ml_born_create(nb, chi, 4242ULL + (uint64_t)bi);
            ADV_CHECK(bm != NULL, "D11 born_create nb=%zu chi=%zu", nb, chi);
            double psum = 0.0, pmin = 1.0;
            uint64_t dim = 1ULL << nb;
            for (uint64_t x = 0; x < dim; ++x) {
                double p = moonlab_ml_born_prob(bm, x);
                if (p < pmin) pmin = p;
                psum += p;
            }
            ADV_CHECK(pmin >= 0.0, "D11 BornMachine negative prob %.3e", pmin);
            ADV_CHECK(fabs(psum - 1.0) < 1e-10,
                      "D11 BornMachine (nb=%zu, chi=%zu) |sum P(x) - 1| = %.3e >= 1e-10",
                      nb, chi, fabs(psum - 1.0));
            printf("  [D11] MPSBornMachine (N=%zu, chi=%zu): |sum P(x) - 1| = %.2e, min P(x) = %.2e\n",
                   nb, chi, fabs(psum - 1.0), pmin);
            moonlab_ml_born_free(bm);
        }
    }
}

int main(void) {
    printf("=== Moonlab v1.4.0 Adversarial Physics & Math Stress Suite ===\n");
    test_k0_adversarial();
    test_k1_adversarial();
    test_k2_adversarial();
    test_k3_adversarial();
    test_k4_adversarial();
    test_k5_adversarial();
    test_d11_adversarial();

    if (g_failures > 0) {
        fprintf(stderr, "\n=== ADVERSARIAL SUITE FAILED: %d CHECK(S) FAILED ===\n", g_failures);
        return 1;
    }
    printf("\n=== ALL v1.4.0 ADVERSARIAL PHYSICS & MATH CHECKS PASSED ===\n");
    return 0;
}
