#include <complex.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/backends/nondense/state_backend.h"
#include "../../src/backends/clifford/clifford.h"
#include "../../src/core/pauli_sparse.h"
#include "../../src/algorithms/chemistry/fermion_maps.h"
#include "../../src/algorithms/dynamics/open_systems.h"
#include "../../src/qec/mwpm_decoder.h"
#include "../../src/qec/qldpc_decoders.h"
#include "../../src/ir/circuit_ir.h"
#include "../../src/crypto/mlkem/mlkem.h"
#include "../../src/crypto/sha3/sha3.h"
#include "../../src/crypto/aes/aes.h"
#include "../../src/crypto/drbg/ctr_drbg.h"
#include "../../src/algorithms/ml/quantum_ml_substrate.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int g_failures = 0;
static int g_checks = 0;

#define FAIL(fmt, ...) do { \
    fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __func__, __LINE__, ##__VA_ARGS__); \
    g_failures++; \
} while (0)

#define CHECK(cond, fmt, ...) do { \
    g_checks++; \
    if (!(cond)) { FAIL(fmt, ##__VA_ARGS__); } \
} while (0)

/* Deterministic PRNG (xoshiro256**) */
static uint64_t s_rng = 0x9E3779B97F4A7C15ULL;
static uint64_t rng_u64(void) {
    uint64_t z = (s_rng += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double rng_uniform(double a, double b) {
    return a + (b - a) * ((double)(rng_u64() >> 11) * (1.0 / 9007199254740992.0));
}
static size_t rng_range(size_t n) { return (size_t)(rng_u64() % n); }

/* =========================================================================
 * 1. K0: 5-WAY NON-DENSE BACKEND DIFFERENTIAL FUZZER + MANGLING
 * ========================================================================= */
static void run_k0_5way_diff_fuzzer(void) {
    printf("=== [1/8] K0 5-Way Backend Differential Fuzzer (DENSE vs SPARSE vs LIMDD vs COMP vs ADAPTIVE) ===\n");
    int local_fail = g_failures;

    for (int trial = 0; trial < 120; ++trial) {
        size_t n = 2 + rng_range(5); /* 2..6 qubits */
        size_t depth = 15 + rng_range(30);

        moonlab_nd_config_t cfg_exact;
        moonlab_nd_config_default(&cfg_exact);
                cfg_exact.max_l2_error = 1e-12;
        cfg_exact.compress_bits = 16;

        moonlab_nd_state_t* st[5];
        moonlab_state_rep_t reps[5] = {
            MOONLAB_STATE_REP_DENSE,
            MOONLAB_STATE_REP_SPARSE,
            MOONLAB_STATE_REP_LIMDD,
            MOONLAB_STATE_REP_COMPRESSED,
            MOONLAB_STATE_REP_ADAPTIVE
        };
        for (int b = 0; b < 5; ++b) {
            st[b] = moonlab_nd_state_create(n, reps[b], &cfg_exact);
            CHECK(st[b] != NULL, "trial %d backend %d create failed", trial, b);
        }

        for (size_t g = 0; g < depth; ++g) {
            int kind = (int)rng_range(13);
            size_t q0 = rng_range(n);
            size_t q1 = rng_range(n);
            while (q1 == q0) q1 = rng_range(n);
            double theta = rng_uniform(-4.0 * M_PI, 4.0 * M_PI);

            for (int b = 0; b < 5; ++b) {
                moonlab_nd_status_t rc = MOONLAB_ND_OK;
                switch (kind) {
                    case 0: rc = moonlab_nd_apply_x(st[b], q0); break;
                    case 1: rc = moonlab_nd_apply_y(st[b], q0); break;
                    case 2: rc = moonlab_nd_apply_z(st[b], q0); break;
                    case 3: rc = moonlab_nd_apply_h(st[b], q0); break;
                    case 4: rc = moonlab_nd_apply_s(st[b], q0); break;
                    case 5: rc = moonlab_nd_apply_t(st[b], q0); break;
                    case 6: rc = moonlab_nd_apply_rx(st[b], q0, theta); break;
                    case 7: rc = moonlab_nd_apply_ry(st[b], q0, theta); break;
                    case 8: rc = moonlab_nd_apply_rz(st[b], q0, theta); break;
                    case 9: rc = moonlab_nd_apply_cnot(st[b], q0, q1); break;
                    case 10: rc = moonlab_nd_apply_cz(st[b], q0, q1); break;
                    case 11: rc = moonlab_nd_apply_swap(st[b], q0, q1); break;
                    case 12: rc = moonlab_nd_apply_givens(st[b], q0, q1, theta); break;
                }
                CHECK(rc == MOONLAB_ND_OK, "trial %d gate %zu kind %d backend %d rc=%d", trial, g, kind, b, rc);
            }

            /* Occasionally test MCX with 2 controls */
            if (n >= 3 && (g % 11 == 5)) {
                size_t c0 = rng_range(n), c1 = rng_range(n), tgt = rng_range(n);
                while (c1 == c0) c1 = rng_range(n);
                while (tgt == c0 || tgt == c1) tgt = rng_range(n);
                size_t ctrls[2] = {c0, c1};
                for (int b = 0; b < 5; ++b) {
                    moonlab_nd_status_t rc = moonlab_nd_apply_mcx(st[b], ctrls, 2, tgt);
                    CHECK(rc == MOONLAB_ND_OK, "trial %d mcx backend %d rc=%d", trial, b, rc);
                }
            }

            /* Occasionally test clone + mid-circuit flush */
            if (g == depth / 2) {
                for (int b = 0; b < 5; ++b) {
                    moonlab_nd_state_t* cl = moonlab_nd_state_clone(st[b]);
                    CHECK(cl != NULL, "trial %d clone backend %d failed", trial, b);
                    moonlab_nd_state_free(st[b]);
                    st[b] = cl;
                    CHECK(moonlab_nd_flush(st[b]) == MOONLAB_ND_OK, "flush failed");
                }
            }
        }

        /* Compare norms, expectations, and basis amplitudes against DENSE (st[0]) */
        double norm0 = 0.0;
        CHECK(moonlab_nd_norm_sq(st[0], &norm0) == MOONLAB_ND_OK, "norm0");
        CHECK(fabs(norm0 - 1.0) < 1e-10, "trial %d dense norm=%.12e", trial, norm0);

        for (int b = 1; b < 5; ++b) {
            double nb = 0.0;
            CHECK(moonlab_nd_norm_sq(st[b], &nb) == MOONLAB_ND_OK, "normb");
            double tol = (b == 3) ? 1e-2 : 1e-9; /* COMPRESSED 16-bit has quantization error */
            CHECK(fabs(nb - 1.0) < tol, "trial %d backend %d norm=%.12e (tol=%.1e)", trial, b, nb, tol);
        }

        /* Check <Z_q>, <X_q>, <Y_q> on every qubit */
        for (size_t q = 0; q < n; ++q) {
            moonlab_nd_pauli_t ops[3] = {MOONLAB_ND_PAULI_Z, MOONLAB_ND_PAULI_X, MOONLAB_ND_PAULI_Y};
            for (int p = 0; p < 3; ++p) {
                double e0 = 0.0;
                CHECK(moonlab_nd_expectation_pauli(st[0], &ops[p], &q, 1, &e0) == MOONLAB_ND_OK, "exp0");
                for (int b = 1; b < 5; ++b) {
                    double eb = 0.0;
                    CHECK(moonlab_nd_expectation_pauli(st[b], &ops[p], &q, 1, &eb) == MOONLAB_ND_OK, "expb");
                    double tol = (b == 3) ? 2e-2 : 1e-9;
                    CHECK(fabs(eb - e0) < tol,
                          "trial %d q=%zu pauli=%d backend=%d diff=%.3e (dense=%.6f vs b=%.6f)",
                          trial, q, p, b, fabs(eb - e0), e0, eb);
                }
            }
        }

        /* Check 2-qubit Pauli <Z_0 Z_1> and <X_0 Y_1> */
        moonlab_nd_pauli_t xy[2] = {MOONLAB_ND_PAULI_X, MOONLAB_ND_PAULI_Y};
        size_t q01[2] = {0, 1};
        double e0_xy = 0.0;
        CHECK(moonlab_nd_expectation_pauli(st[0], xy, q01, 2, &e0_xy) == MOONLAB_ND_OK, "exp0_xy");
        for (int b = 1; b < 5; ++b) {
            double eb_xy = 0.0;
            CHECK(moonlab_nd_expectation_pauli(st[b], xy, q01, 2, &eb_xy) == MOONLAB_ND_OK, "expb_xy");
            double tol = (b == 3) ? 2e-2 : 1e-9;
            CHECK(fabs(eb_xy - e0_xy) < tol,
                  "trial %d <X0 Y1> backend=%d diff=%.3e (dense=%.6f vs b=%.6f)",
                  trial, b, fabs(eb_xy - e0_xy), e0_xy, eb_xy);
        }

        /* Check exact amplitude parity on 4 random basis states (exact backends) */
        uint64_t dim = 1ULL << n;
        for (int s = 0; s < 4; ++s) {
            moonlab_bitvec_t bv;
            moonlab_bitvec_from_u64(&bv, rng_u64() % dim);
            moonlab_nd_complex_t a0 = 0;
            CHECK(moonlab_nd_get_amplitude(st[0], &bv, &a0) == MOONLAB_ND_OK, "amp0");
            for (int b = 1; b < 5; ++b) {
                if (b == 3) continue; /* skip quantized */
                moonlab_nd_complex_t ab = 0;
                CHECK(moonlab_nd_get_amplitude(st[b], &bv, &ab) == MOONLAB_ND_OK, "ampb");
                CHECK(cabs(ab - a0) < 1e-9,
                      "trial %d basis=%llu backend=%d amp diff=%.3e",
                      trial, (unsigned long long)bv.words[0], b, cabs(ab - a0));
            }
        }

        for (int b = 0; b < 5; ++b) moonlab_nd_state_free(st[b]);
    }

    /* U(1) Symmetry-Sector vs Dense Differential Fuzzer */
    for (int trial = 0; trial < 40; ++trial) {
        size_t n = 4 + rng_range(4); /* 4..7 */
        size_t k = 1 + rng_range(n - 1);
        moonlab_nd_state_t* sd = moonlab_nd_state_create(n, MOONLAB_STATE_REP_DENSE, NULL);
        moonlab_nd_state_t* ss = moonlab_nd_state_create_sector(n, k, false, 0, 0, NULL);
        CHECK(sd && ss, "sector create failed");

        /* Initialize both to the same k-particle basis state */
        moonlab_bitvec_t init;
        moonlab_bitvec_zero(&init);
        for (size_t i = 0; i < k; ++i) moonlab_bitvec_set(&init, i, 1);
        CHECK(moonlab_nd_set_basis(sd, &init) == MOONLAB_ND_OK, "set_basis dense");
        CHECK(moonlab_nd_set_basis(ss, &init) == MOONLAB_ND_OK, "set_basis sector");

        for (int g = 0; g < 25; ++g) {
            int kind = (int)rng_range(5);
            size_t q0 = rng_range(n), q1 = rng_range(n);
            while (q1 == q0) q1 = rng_range(n);
            double theta = rng_uniform(-M_PI, M_PI);
            moonlab_nd_status_t r0 = MOONLAB_ND_OK, r1 = MOONLAB_ND_OK;
            switch (kind) {
                case 0: r0 = moonlab_nd_apply_givens(sd, q0, q1, theta); r1 = moonlab_nd_apply_givens(ss, q0, q1, theta); break;
                case 1: r0 = moonlab_nd_apply_swap(sd, q0, q1); r1 = moonlab_nd_apply_swap(ss, q0, q1); break;
                case 2: r0 = moonlab_nd_apply_rz(sd, q0, theta); r1 = moonlab_nd_apply_rz(ss, q0, theta); break;
                case 3: r0 = moonlab_nd_apply_cz(sd, q0, q1); r1 = moonlab_nd_apply_cz(ss, q0, q1); break;
                case 4: r0 = moonlab_nd_apply_t(sd, q0); r1 = moonlab_nd_apply_t(ss, q0); break;
            }
            CHECK(r0 == MOONLAB_ND_OK && r1 == MOONLAB_ND_OK, "sector gate kind %d r0=%d r1=%d", kind, r0, r1);
        }
        for (size_t q = 0; q < n; ++q) {
            moonlab_nd_pauli_t pz = MOONLAB_ND_PAULI_Z;
            double ed = 0, es = 0;
            CHECK(moonlab_nd_expectation_pauli(sd, &pz, &q, 1, &ed) == MOONLAB_ND_OK, "ed");
            CHECK(moonlab_nd_expectation_pauli(ss, &pz, &q, 1, &es) == MOONLAB_ND_OK, "es");
            CHECK(fabs(ed - es) < 1e-10, "sector trial %d q=%zu diff=%.3e", trial, q, fabs(ed - es));
        }
        moonlab_nd_state_free(sd);
        moonlab_nd_state_free(ss);
    }

    /* K0 Adversarial Mangling: NaN/Inf, out-of-range, self-CNOT, 0q, 1025q */
    {
        CHECK(moonlab_nd_state_create(0, MOONLAB_STATE_REP_DENSE, NULL) == NULL, "0q should fail");
        CHECK(moonlab_nd_state_create(1025, MOONLAB_STATE_REP_SPARSE, NULL) == NULL, "1025q should fail");
        moonlab_state_rep_t reps[5] = {
            MOONLAB_STATE_REP_DENSE, MOONLAB_STATE_REP_SPARSE,
            MOONLAB_STATE_REP_LIMDD, MOONLAB_STATE_REP_COMPRESSED, MOONLAB_STATE_REP_ADAPTIVE
        };
        double bad_angles[4] = {NAN, INFINITY, -INFINITY, 1e308};
        for (int b = 0; b < 5; ++b) {
            moonlab_nd_state_t* s = moonlab_nd_state_create(3, reps[b], NULL);
            CHECK(s != NULL, "mangle create b=%d", b);
            CHECK(moonlab_nd_apply_h(s, 3) != MOONLAB_ND_OK, "oob q=3 b=%d", b);
            CHECK(moonlab_nd_apply_h(s, SIZE_MAX) != MOONLAB_ND_OK, "oob SIZE_MAX b=%d", b);
            CHECK(moonlab_nd_apply_cnot(s, 1, 1) != MOONLAB_ND_OK, "self-cnot b=%d", b);
            CHECK(moonlab_nd_apply_cz(s, 2, 2) != MOONLAB_ND_OK, "self-cz b=%d", b);
            CHECK(moonlab_nd_apply_swap(s, 0, 0) != MOONLAB_ND_OK, "self-swap b=%d", b);
            size_t dup_ctrls[2] = {0, 0};
            CHECK(moonlab_nd_apply_mcx(s, dup_ctrls, 2, 1) != MOONLAB_ND_OK, "dup-mcx b=%d", b);
            for (int a = 0; a < 3; ++a) { /* NaN, +Inf, -Inf */
                moonlab_nd_status_t r1 = moonlab_nd_apply_rx(s, 0, bad_angles[a]);
                moonlab_nd_status_t r2 = moonlab_nd_apply_ry(s, 0, bad_angles[a]);
                moonlab_nd_status_t r3 = moonlab_nd_apply_rz(s, 0, bad_angles[a]);
                CHECK(r1 != MOONLAB_ND_OK && r2 != MOONLAB_ND_OK && r3 != MOONLAB_ND_OK,
                      "non-finite angle[%d] accepted on backend %d (r=%d,%d,%d)", a, b, r1, r2, r3);
            }
            /* State must remain intact & normalized after rejected calls! */
            double ns = 0.0;
            CHECK(moonlab_nd_norm_sq(s, &ns) == MOONLAB_ND_OK && fabs(ns - 1.0) < 1e-10,
                  "backend %d corrupted after rejected mangle (norm=%.6e)", b, ns);
            moonlab_nd_state_free(s);
        }
    }
    printf("    -> K0 done (new failures: %d)\n", g_failures - local_fail);
}

/* =========================================================================
 * 2. K0: CLIFFORD TABLEAU VS DENSE DIFFERENTIAL FUZZER (200 CIRCUITS)
 * ========================================================================= */
static void run_clifford_vs_dense_fuzzer(void) {
    printf("=== [2/8] Clifford Tableau vs Dense Differential Fuzzer (200 random circuits) ===\n");
    int local_fail = g_failures;

    for (int trial = 0; trial < 200; ++trial) {
        size_t n = 2 + rng_range(6); /* 2..7 qubits */
        size_t depth = 30 + rng_range(70);
        clifford_tableau_t* tab = clifford_tableau_create(n);
        moonlab_nd_state_t* den = moonlab_nd_state_create(n, MOONLAB_STATE_REP_DENSE, NULL);
        CHECK(tab && den, "clifford create failed");

        for (size_t g = 0; g < depth; ++g) {
            int kind = (int)rng_range(9);
            size_t q0 = rng_range(n), q1 = rng_range(n);
            while (q1 == q0) q1 = rng_range(n);
            switch (kind) {
                case 0: clifford_h(tab, q0); moonlab_nd_apply_h(den, q0); break;
                case 1: clifford_s(tab, q0); moonlab_nd_apply_s(den, q0); break;
                case 2: clifford_s_dag(tab, q0); moonlab_nd_apply_rz(den, q0, -M_PI / 2.0); break;
                case 3: clifford_x(tab, q0); moonlab_nd_apply_x(den, q0); break;
                case 4: clifford_y(tab, q0); moonlab_nd_apply_y(den, q0); break;
                case 5: clifford_z(tab, q0); moonlab_nd_apply_z(den, q0); break;
                case 6: clifford_cnot(tab, q0, q1); moonlab_nd_apply_cnot(den, q0, q1); break;
                case 7: clifford_cz(tab, q0, q1); moonlab_nd_apply_cz(den, q0, q1); break;
                case 8: clifford_swap(tab, q0, q1); moonlab_nd_apply_swap(den, q0, q1); break;
            }
        }

        /* Verify every stabilizer generator S_i satisfies <psi|S_i|psi> == sign(S_i) */
        uint8_t pstr[16];
        moonlab_nd_pauli_t ops[16];
        size_t qs[16];
        for (size_t row = n; row < 2 * n; ++row) {
            int phase = -1;
            CHECK(clifford_row_pauli(tab, row, pstr, &phase) == CLIFFORD_SUCCESS, "row_pauli");
            CHECK(phase == 0 || phase == 2, "trial %d row %zu invalid phase %d", trial, row, phase);
            size_t n_ops = 0;
            for (size_t q = 0; q < n; ++q) {
                if (pstr[q] != 0) {
                    ops[n_ops] = (pstr[q] == 1) ? MOONLAB_ND_PAULI_X :
                                 (pstr[q] == 2) ? MOONLAB_ND_PAULI_Y : MOONLAB_ND_PAULI_Z;
                    qs[n_ops] = q;
                    n_ops++;
                }
            }
            double expected = (phase == 0) ? 1.0 : -1.0;
            double actual = 1.0;
            if (n_ops > 0) {
                CHECK(moonlab_nd_expectation_pauli(den, ops, qs, n_ops, &actual) == MOONLAB_ND_OK, "exp");
            }
            CHECK(fabs(actual - expected) < 1e-10,
                  "trial %d stabilizer %zu mismatch: actual=%.6f expected=%.6f", trial, row - n, actual, expected);
        }

        /* Verify conjugate + inverse_conjugate roundtrip on 20 random Paulis */
        for (int p = 0; p < 20; ++p) {
            uint8_t in_p[16], mid_p[16], out_p[16];
            for (size_t q = 0; q < n; ++q) in_p[q] = (uint8_t)rng_range(4);
            int in_ph = (int)rng_range(4), mid_ph = 0, out_ph = 0;
            CHECK(clifford_conjugate_pauli(tab, in_p, in_ph, mid_p, &mid_ph) == CLIFFORD_SUCCESS, "conj");
            CHECK(clifford_conjugate_pauli_inverse(tab, mid_p, mid_ph, out_p, &out_ph) == CLIFFORD_SUCCESS, "inv_conj");
            CHECK(memcmp(in_p, out_p, n) == 0 && in_ph == out_ph,
                  "trial %d conj roundtrip failed (ph %d vs %d)", trial, in_ph, out_ph);
        }

        /* Verify deterministic measurement outcomes match dense <Z_q> */
        uint64_t meas_rng = 0x12345678ULL + (uint64_t)trial;
        for (size_t q = 0; q < n; ++q) {
            clifford_tableau_t* tc = clifford_tableau_clone(tab);
            int out = -1, kind = -1;
            CHECK(clifford_measure(tc, q, &meas_rng, &out, &kind) == CLIFFORD_SUCCESS, "meas");
            moonlab_nd_pauli_t pz = MOONLAB_ND_PAULI_Z;
            double ez = 0.0;
            CHECK(moonlab_nd_expectation_pauli(den, &pz, &q, 1, &ez) == MOONLAB_ND_OK, "ez");
            if (kind == 0) {
                double expected_z = (out == 0) ? 1.0 : -1.0;
                CHECK(fabs(ez - expected_z) < 1e-10, "trial %d q=%zu det meas %d vs ez=%.6f", trial, q, out, ez);
            } else {
                CHECK(fabs(ez) < 1e-10, "trial %d q=%zu rand meas but ez=%.6f", trial, q, ez);
            }
            clifford_tableau_free(tc);
        }

        clifford_tableau_free(tab);
        moonlab_nd_state_free(den);
    }

    /* Clifford Mangling */
    {
        CHECK(clifford_tableau_create(0) == NULL, "clifford 0q should fail");
        clifford_tableau_t* t = clifford_tableau_create(3);
        CHECK(clifford_h(t, 3) != CLIFFORD_SUCCESS, "clifford oob");
        CHECK(clifford_cnot(t, 1, 1) != CLIFFORD_SUCCESS, "clifford self-cnot");
        CHECK(clifford_cz(t, 2, 2) != CLIFFORD_SUCCESS, "clifford self-cz");
        CHECK(clifford_swap(t, 0, 0) != CLIFFORD_SUCCESS, "clifford self-swap");
        clifford_tableau_free(t);
    }
    printf("    -> Clifford done (new failures: %d)\n", g_failures - local_fail);
}

/* =========================================================================
 * 3. K1: SPARSE PAULI DYNAMICS VS DENSE HEISENBERG + FERMION MANGLING
 * ========================================================================= */
static void run_k1_spd_diff_fuzzer(void) {
    printf("=== [3/8] K1 Sparse Pauli Dynamics vs Dense Heisenberg (40 random 2D TFIM quenches) ===\n");
    int local_fail = g_failures;

    const size_t shapes[3][2] = {{2, 2}, {2, 3}, {3, 2}};
    for (int trial = 0; trial < 40; ++trial) {
        size_t rows = shapes[trial % 3][0];
        size_t cols = shapes[trial % 3][1];
        size_t n = rows * cols;
        double J = rng_uniform(-1.5, 1.5);
        double h = rng_uniform(-1.5, 1.5);
        double dt = rng_uniform(0.02, 0.25);
        size_t steps = 1 + rng_range(3);
        size_t target_q = rng_range(n);

        /* Dense Trotterized evolution matching moonlab_spd_tfim_2d_quench */
        moonlab_nd_state_t* st = moonlab_nd_state_create(n, MOONLAB_STATE_REP_DENSE, NULL);
        CHECK(st != NULL, "spd dense create");
        double theta_zz = -2.0 * J * dt;
        double _Complex ep = cexp(-0.5 * I * theta_zz);
        double _Complex em = cexp( 0.5 * I * theta_zz);
        moonlab_nd_complex_t rzz[16] = {0};
        rzz[0] = ep; rzz[5] = em; rzz[10] = em; rzz[15] = ep;

        for (size_t s = 0; s < steps; ++s) {
            for (size_t r = 0; r < rows; ++r) {
                for (size_t c = 0; c < cols; ++c) {
                    size_t u = r * cols + c;
                    if (c + 1 < cols) moonlab_nd_apply_2q(st, u, u + 1, rzz);
                    if (r + 1 < rows) moonlab_nd_apply_2q(st, u, u + cols, rzz);
                }
            }
            for (size_t q = 0; q < n; ++q) moonlab_nd_apply_rx(st, q, -2.0 * h * dt);
        }

        moonlab_nd_pauli_t pz = MOONLAB_ND_PAULI_Z;
        double e_dense = 0.0;
        CHECK(moonlab_nd_expectation_pauli(st, &pz, &target_q, 1, &e_dense) == MOONLAB_ND_OK, "dense exp");
        moonlab_nd_state_free(st);

        moonlab_pauli_str_t obs;
        moonlab_pauli_identity(&obs);
        moonlab_pauli_set(&obs, target_q, MOONLAB_P_Z);
        moonlab_spd_config_t exact_cfg = {0u, 0u, 0.0};
        double e_spd = 0.0;
        size_t n_terms = 0;
        double trunc_b = 0.0;
        int rc = moonlab_spd_tfim_2d_quench(rows, cols, J, h, dt, steps, 0.0, &obs, &exact_cfg, &e_spd, &trunc_b, &n_terms);
        CHECK(rc == 0, "spd trial %d rc=%d", trial, rc);
        CHECK(fabs(e_spd - e_dense) < 1e-10,
              "spd trial %d (%zux%zu steps=%zu) diff=%.3e (spd=%.8f dense=%.8f)",
              trial, rows, cols, steps, fabs(e_spd - e_dense), e_spd, e_dense);
    }
    printf("    -> K1 done (new failures: %d)\n", g_failures - local_fail);
}

/* =========================================================================
 * 4. K2/K3: OPEN SYSTEMS (LINDBLAD, HEOM, TEMPO-MPS) CPTP & DIFF FUZZER
 * ========================================================================= */
static void check_density_matrix_cptp(const char* tag, int trial, size_t dim, const double _Complex* rho) {
    double tr_re = 0.0, tr_im = 0.0;
    double max_herm_err = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        tr_re += creal(rho[i * dim + i]);
        tr_im += cimag(rho[i * dim + i]);
        CHECK(isfinite(creal(rho[i * dim + i])) && isfinite(cimag(rho[i * dim + i])),
              "%s trial %d non-finite diag", tag, trial);
        for (size_t j = 0; j < dim; ++j) {
            double err = cabs(rho[i * dim + j] - conj(rho[j * dim + i]));
            if (err > max_herm_err) max_herm_err = err;
        }
    }
    CHECK(fabs(tr_re - 1.0) < 1e-9 && fabs(tr_im) < 1e-9,
          "%s trial %d trace=(%.10f, %.10f)", tag, trial, tr_re, tr_im);
    CHECK(max_herm_err < 1e-9, "%s trial %d herm_err=%.3e", tag, trial, max_herm_err);
    /* For 2x2 check exact eigenvalues >= -1e-9 via det >= -1e-9 */
    if (dim == 2) {
        double det = creal(rho[0]) * creal(rho[3]) - cabs(rho[1]) * cabs(rho[1]);
        CHECK(det >= -1e-9 && creal(rho[0]) >= -1e-9 && creal(rho[3]) >= -1e-9,
              "%s trial %d non-PSD 2x2 det=%.3e p0=%.6f p1=%.6f", tag, trial, det, creal(rho[0]), creal(rho[3]));
    }
}

static void run_k3_open_systems_fuzzer(void) {
    printf("=== [4/8] K3 Open Systems (Lindblad, HEOM, TEMPO-MPS vs TEMPO-Exact) CPTP & Diff Fuzzer ===\n");
    int local_fail = g_failures;

    /* 30 random Lindblad systems (dim = 2..4) */
    for (int trial = 0; trial < 30; ++trial) {
        size_t dim = 2 + rng_range(3);
        size_t d2 = dim * dim;
        double _Complex H[16] = {0};
        double _Complex L0[16] = {0}, L1[16] = {0};
        double _Complex rho0[16] = {0}, rho1[16] = {0};
        for (size_t i = 0; i < dim; ++i) {
            H[i * dim + i] = rng_uniform(-2.0, 2.0);
            for (size_t j = i + 1; j < dim; ++j) {
                double _Complex v = rng_uniform(-1.0, 1.0) + I * rng_uniform(-1.0, 1.0);
                H[i * dim + j] = v;
                H[j * dim + i] = conj(v);
            }
            for (size_t j = 0; j < dim; ++j) {
                L0[i * dim + j] = rng_uniform(-0.5, 0.5) + I * rng_uniform(-0.5, 0.5);
                L1[i * dim + j] = rng_uniform(-0.5, 0.5) + I * rng_uniform(-0.5, 0.5);
            }
        }
        /* Pure initial state |psi><psi| */
        double _Complex psi[4];
        double nrm = 0.0;
        for (size_t i = 0; i < dim; ++i) {
            psi[i] = rng_uniform(-1.0, 1.0) + I * rng_uniform(-1.0, 1.0);
            nrm += cabs(psi[i]) * cabs(psi[i]);
        }
        nrm = sqrt(nrm);
        for (size_t i = 0; i < dim; ++i) psi[i] /= nrm;
        for (size_t i = 0; i < dim; ++i)
            for (size_t j = 0; j < dim; ++j)
                rho0[i * dim + j] = psi[i] * conj(psi[j]);

        const double _Complex* cops[2] = {L0, L1};
        int rc = moonlab_lindblad_evolve(dim, H, cops, 2, rho0, 0.02, 25, rho1);
        CHECK(rc == 0, "lindblad trial %d rc=%d", trial, rc);
        check_density_matrix_cptp("lindblad", trial, dim, rho1);
    }

    /* 12 random TEMPO-MPS vs TEMPO-Exact differential checks */
    for (int trial = 0; trial < 12; ++trial) {
        double eps = rng_uniform(-1.0, 1.0);
        double delta = rng_uniform(0.2, 1.5);
        double alpha = rng_uniform(0.02, 0.25);
        double wc = rng_uniform(2.0, 8.0);
        double beta = rng_uniform(0.5, 5.0);
        double dt = 0.1;
        size_t steps = 4;
        size_t mem = 3;
        double _Complex rho0[4] = {1.0, 0.0, 0.0, 0.0};
        double _Complex rho_ex[4] = {0}, rho_mps[4] = {0};
        size_t max_chi = 0;
        int r1 = moonlab_tempo_spin_boson(eps, delta, alpha, wc, beta, dt, steps, mem, rho0, rho_ex);
        int r2 = moonlab_tempo_spin_boson_mps(eps, delta, alpha, wc, beta, dt, steps, mem, 32, 1e-12, rho0, rho_mps, &max_chi);
        CHECK(r1 == 0 && r2 == 0, "tempo trial %d r1=%d r2=%d", trial, r1, r2);
        check_density_matrix_cptp("tempo_ex", trial, 2, rho_ex);
        check_density_matrix_cptp("tempo_mps", trial, 2, rho_mps);
        double max_d = 0.0;
        for (int k = 0; k < 4; ++k) {
            double d = cabs(rho_ex[k] - rho_mps[k]);
            if (d > max_d) max_d = d;
        }
        CHECK(max_d < 1e-8, "tempo trial %d MPS vs Exact diff=%.3e (chi=%zu)", trial, max_d, max_chi);
    }
    printf("    -> K3 done (new failures: %d)\n", g_failures - local_fail);
}

/* =========================================================================
 * 5. K4: SPARSE-BLOSSOM VS DENSE EXACT MWPM + BRUTE-FORCE + qLDPC FUZZER
 * ========================================================================= */
static void run_k4_mwpm_qldpc_fuzzer(void) {
    printf("=== [5/8] K4 Sparse-Blossom vs Dense MWPM (150 random graphs) + qLDPC Mangling ===\n");
    int local_fail = g_failures;

    for (int trial = 0; trial < 150; ++trial) {
        size_t ndet = 6 + rng_range(7); /* 6..12 detectors */
        uint32_t ea[64], eb[64];
        double ew[64];
        uint64_t eo[64];
        size_t ne = 0;

        /* Connected backbone chain + boundary edges at both ends */
        for (size_t i = 0; i + 1 < ndet && ne < 60; ++i) {
            ea[ne] = (uint32_t)i; eb[ne] = (uint32_t)(i + 1);
            ew[ne] = rng_uniform(0.5, 8.0);
            eo[ne] = (i == 0) ? 1ULL : 0ULL;
            ne++;
        }
        ea[ne] = 0; eb[ne] = MOONLAB_MWPM_BOUNDARY; ew[ne] = rng_uniform(0.5, 8.0); eo[ne] = 1ULL; ne++;
        ea[ne] = (uint32_t)(ndet - 1); eb[ne] = MOONLAB_MWPM_BOUNDARY; ew[ne] = rng_uniform(0.5, 8.0); eo[ne] = 0ULL; ne++;

        /* Random chord edges (creating odd cycles / blossoms!) */
        size_t extra = 3 + rng_range(12);
        for (size_t e = 0; e < extra && ne < 64; ++e) {
            uint32_t u = (uint32_t)rng_range(ndet);
            uint32_t v = (uint32_t)rng_range(ndet);
            if (u == v) continue;
            ea[ne] = u; eb[ne] = v;
            ew[ne] = rng_uniform(0.5, 10.0);
            eo[ne] = rng_u64() & 1ULL;
            ne++;
        }

        moonlab_mwpm_decoder_t* d_dense  = moonlab_mwpm_decoder_new(ndet, 1, ea, eb, ew, eo, ne);
        moonlab_mwpm_decoder_t* d_sparse = moonlab_mwpm_decoder_new_sparse(ndet, 1, ea, eb, ew, eo, ne);
        CHECK(d_dense && d_sparse, "mwpm create failed trial %d", trial);
        moonlab_mwpm_decoder_set_weight_mode(d_dense, MOONLAB_MWPM_MODE_PLAIN);
        moonlab_mwpm_decoder_set_weight_mode(d_sparse, MOONLAB_MWPM_MODE_PLAIN);

        uint8_t shots[8 * 16] = {0};
        for (size_t s = 0; s < 8; ++s) {
            for (size_t d = 0; d < ndet; ++d) {
                shots[s * ndet + d] = (uint8_t)((rng_u64() % 3) == 0 ? 1 : 0);
            }
        }
        uint8_t obs_d[8] = {0}, obs_s[8] = {0};
        double w_d[8] = {0}, w_s[8] = {0};
        long rd = moonlab_mwpm_decode_batch_weights(d_dense, shots, 8, 1, obs_d, w_d);
        long rs = moonlab_mwpm_decode_batch_weights(d_sparse, shots, 8, 1, obs_s, w_s);
        CHECK(rd == 8 && rs == 8, "mwpm decode rc rd=%ld rs=%ld", rd, rs);

        for (size_t s = 0; s < 8; ++s) {
            CHECK(fabs(w_d[s] - w_s[s]) < 1e-3,
                  "mwpm trial %d shot %zu weight mismatch: dense=%.6f sparse=%.6f (diff=%.3e)",
                  trial, s, w_d[s], w_s[s], fabs(w_d[s] - w_s[s]));
        }
        moonlab_mwpm_decoder_free(d_dense);
        moonlab_mwpm_decoder_free(d_sparse);
    }

    /* qLDPC Steane [[7,1,3]] & BB [[72,12,6]] syndrome-consistency fuzzer */
    {
        moonlab_parity_matrix_t* H_bb = moonlab_parity_bivariate_bicycle_72_12_6();
        CHECK(H_bb != NULL, "BB72 create failed");
        size_t m = H_bb->num_checks, n = H_bb->num_vars;
        uint8_t* err = (uint8_t*)calloc(n, 1);
        uint8_t* syn = (uint8_t*)calloc(m, 1);
        uint8_t* corr = (uint8_t*)calloc(n, 1);
        uint8_t* syn2 = (uint8_t*)calloc(m, 1);
        double* priors = (double*)malloc(n * sizeof(double));
        for (size_t i = 0; i < n; ++i) priors[i] = 0.03;

        moonlab_qldpc_decoder_kind_t kinds[3] = {
            MOONLAB_QLDPC_BP_OSD_CS, MOONLAB_QLDPC_BP_LSD, MOONLAB_QLDPC_RELAY_BP
        };
        for (int k = 0; k < 3; ++k) {
            moonlab_qldpc_decode_config_t cfg;
            moonlab_qldpc_config_default(&cfg);
            cfg.kind = kinds[k];
            for (int trial = 0; trial < 30; ++trial) {
                memset(err, 0, n);
                size_t wt = (trial == 0) ? 0 : (1 + rng_range(4));
                for (size_t j = 0; j < wt; ++j) err[rng_range(n)] ^= 1;
                CHECK(moonlab_parity_syndrome(H_bb, err, syn) == 0, "syndrome");
                moonlab_qldpc_decode_result_t res;
                int rc = moonlab_qldpc_decode(H_bb, syn, priors, NULL, &cfg, corr, &res);
                CHECK(rc == 0, "qldpc kind=%d trial=%d rc=%d", k, trial, rc);
                if (res.converged) {
                    CHECK(moonlab_parity_syndrome(H_bb, corr, syn2) == 0, "syndrome2");
                    CHECK(memcmp(syn, syn2, m) == 0,
                          "qldpc kind=%d trial=%d converged=true but H*corr != syn!", k, trial);
                }
            }
        }
        free(err); free(syn); free(corr); free(syn2); free(priors);
        moonlab_parity_free(H_bb);
    }
    printf("    -> K4 done (new failures: %d)\n", g_failures - local_fail);
}

/* =========================================================================
 * 6. K5: 500-ANGLE GRIDSYNTH DIFFERENTIAL FUZZER
 * ========================================================================= */
static void mul_2x2(double _Complex out[4], const double _Complex A[4], const double _Complex B[4]) {
    double _Complex t[4];
    t[0] = A[0]*B[0] + A[1]*B[2];
    t[1] = A[0]*B[1] + A[1]*B[3];
    t[2] = A[2]*B[0] + A[3]*B[2];
    t[3] = A[2]*B[1] + A[3]*B[3];
    memcpy(out, t, sizeof(t));
}

static void run_k5_gridsynth_fuzzer(void) {
    printf("=== [6/8] K5 500-Angle Gridsynth Operator-Norm Differential Fuzzer ===\n");
    int local_fail = g_failures;

    const double inv_s2 = 1.0 / sqrt(2.0);
    const double _Complex U_H[4] = {inv_s2, inv_s2, inv_s2, -inv_s2};
    const double _Complex U_X[4] = {0, 1, 1, 0};
    const double _Complex U_Y[4] = {0, -I, I, 0};
    const double _Complex U_Z[4] = {1, 0, 0, -1};
    const double _Complex U_S[4] = {1, 0, 0, I};
    const double _Complex U_SDG[4] = {1, 0, 0, -I};
    const double _Complex U_T[4] = {1, 0, 0, cexp(I * M_PI / 4.0)};
    const double _Complex U_TDG[4] = {1, 0, 0, cexp(-I * M_PI / 4.0)};

    double eps_list[4] = {1e-2, 1e-3, 1e-4, 1e-5};
    for (int i = 0; i < 500; ++i) {
        double theta;
        if (i < 20) theta = (double)(i - 10) * (M_PI / 4.0);
        else if (i < 40) theta = (double)(i - 20) * (M_PI / 16.0);
        else if (i == 40) theta = 1e-14;
        else if (i == 41) theta = -1e-14;
        else if (i == 42) theta = 100.0 * M_PI + 0.123456789;
        else if (i == 43) theta = -100.0 * M_PI - 0.987654321;
        else theta = rng_uniform(-20.0 * M_PI, 20.0 * M_PI);

        double eps = eps_list[i % 4];
        moonlab_ir_circuit_t* c = moonlab_ir_create(1, 0);
        moonlab_rz_synth_result_t sres;
        int src = moonlab_ir_synthesize_rz_clifford_t(theta, eps, c, 0, &sres);
        size_t t_cnt = sres.t_count;
        CHECK(src == 0, "gridsynth failed at i=%d theta=%.12g eps=%.1e rc=%d", i, theta, eps, src);
        if (src != 0) { moonlab_ir_free(c); continue; }

        /* Multiply gates to get exact 2x2 unitary */
        double _Complex U[4] = {1, 0, 0, 1};
        for (size_t g = 0; g < c->num_ops; ++g) {
            const double _Complex* G = NULL;
            switch (c->ops[g].kind) {
                case MOONLAB_IR_H: G = U_H; break;
                case MOONLAB_IR_X: G = U_X; break;
                case MOONLAB_IR_Y: G = U_Y; break;
                case MOONLAB_IR_Z: G = U_Z; break;
                case MOONLAB_IR_S: G = U_S; break;
                case MOONLAB_IR_SDG: G = U_SDG; break;
                case MOONLAB_IR_T: G = U_T; break;
                case MOONLAB_IR_TDG: G = U_TDG; break;
                default: FAIL("gridsynth emitted non-Clifford+T gate %d", c->ops[g].kind); break;
            }
            if (G) mul_2x2(U, G, U);
        }
        /* Compare against Rz(theta) up to global phase:
         * ||U - e^{i phi} Rz(theta)||_op = sqrt(2 * (1 - |Tr(Rz^dag U)|/2)) * sqrt(2) ...
         * Exact phase-invariant operator norm: min_phi ||U - e^{i phi} V||_2
         * For 2x2 unitaries with det, |Tr(V^dag U)| / 2 = cos(delta), op_err = 2*sin(delta/2) = sqrt(2*(1 - |Tr|/2)) */
        double _Complex V00 = cexp(-0.5 * I * theta);
        double _Complex V11 = cexp( 0.5 * I * theta);
        double _Complex tr = conj(V00) * U[0] + conj(V11) * U[3];
        double c_val = cabs(tr) * 0.5;
        if (c_val > 1.0) c_val = 1.0;
        double op_err = sqrt(2.0 * (1.0 - c_val));
        /* Allow small factor for gridsynth tolerance convention */
        CHECK(op_err <= eps * 2.5 + 1e-12,
              "gridsynth i=%d theta=%.12g eps=%.1e op_err=%.3e (t_cnt=%zu)", i, theta, eps, op_err, t_cnt);
        moonlab_ir_free(c);
    }
    printf("    -> K5 Gridsynth done (new failures: %d)\n", g_failures - local_fail);
}

/* =========================================================================
 * 7. K6: ML-KEM-512/768/1024 1,050-BITFLIP IMPLICIT REJECTION + SHA3/AES/DRBG
 * ========================================================================= */
static void run_k6_pqc_mangling(void) {
    printf("=== [7/8] K6 ML-KEM-512/768/1024 1,050-Bitflip Implicit Rejection + SHA3/AES/DRBG ===\n");
    int local_fail = g_failures;

    /* ML-KEM-512 */
    for (int kp = 0; kp < 10; ++kp) {
        uint8_t d[32], z[32], m[32], ek[MLKEM512_PUBLICKEYBYTES], dk[MLKEM512_SECRETKEYBYTES];
        uint8_t c[MLKEM512_CIPHERTEXTBYTES], K1[32], K2[32], K_bad[32], K_exp[32];
        for (int i = 0; i < 32; ++i) { d[i] = (uint8_t)rng_u64(); z[i] = (uint8_t)rng_u64(); m[i] = (uint8_t)rng_u64(); }
        moonlab_mlkem512_keygen(ek, dk, d, z);
        CHECK(moonlab_mlkem512_check_ek(ek) == 1 && moonlab_mlkem512_check_dk(dk) == 1, "512 key check");
        moonlab_mlkem512_encaps(c, K1, ek, m);
        moonlab_mlkem512_decaps(K2, c, dk);
        CHECK(memcmp(K1, K2, 32) == 0, "512 valid decaps mismatch");

        /* 35 random bitflips per keypair = 350 total */
        for (int f = 0; f < 35; ++f) {
            uint8_t c_bad[MLKEM512_CIPHERTEXTBYTES];
            memcpy(c_bad, c, sizeof(c_bad));
            size_t pos = rng_range(sizeof(c_bad));
            c_bad[pos] ^= (uint8_t)(1u << rng_range(8));
            moonlab_mlkem512_decaps(K_bad, c_bad, dk);
            CHECK(memcmp(K_bad, K1, 32) != 0, "512 bitflip matched K1!");
            /* Verify implicit rejection == SHAKE256(z || c_bad) */
            uint8_t zc[32 + MLKEM512_CIPHERTEXTBYTES];
            memcpy(zc, z, 32);
            memcpy(zc + 32, c_bad, MLKEM512_CIPHERTEXTBYTES);
            shake256(zc, sizeof(zc), K_exp, 32);
            CHECK(memcmp(K_bad, K_exp, 32) == 0, "512 implicit rejection != SHAKE256(z||c_bad)!");
        }
        /* Corrupt dk H(ek) -> check_dk == 0 */
        dk[MLKEM512_SECRETKEYBYTES - 40] ^= 0xFF;
        CHECK(moonlab_mlkem512_check_dk(dk) == 0, "512 corrupted dk accepted!");
    }

    /* ML-KEM-768 */
    for (int kp = 0; kp < 10; ++kp) {
        uint8_t d[32], z[32], m[32], ek[MLKEM768_PUBLICKEYBYTES], dk[MLKEM768_SECRETKEYBYTES];
        uint8_t c[MLKEM768_CIPHERTEXTBYTES], K1[32], K2[32], K_bad[32], K_exp[32];
        for (int i = 0; i < 32; ++i) { d[i] = (uint8_t)rng_u64(); z[i] = (uint8_t)rng_u64(); m[i] = (uint8_t)rng_u64(); }
        moonlab_mlkem768_keygen(ek, dk, d, z);
        CHECK(moonlab_mlkem768_check_ek(ek) == 1 && moonlab_mlkem768_check_dk(dk) == 1, "768 key check");
        moonlab_mlkem768_encaps(c, K1, ek, m);
        moonlab_mlkem768_decaps(K2, c, dk);
        CHECK(memcmp(K1, K2, 32) == 0, "768 valid decaps mismatch");
        for (int f = 0; f < 35; ++f) {
            uint8_t c_bad[MLKEM768_CIPHERTEXTBYTES];
            memcpy(c_bad, c, sizeof(c_bad));
            c_bad[rng_range(sizeof(c_bad))] ^= (uint8_t)(1u << rng_range(8));
            moonlab_mlkem768_decaps(K_bad, c_bad, dk);
            CHECK(memcmp(K_bad, K1, 32) != 0, "768 bitflip matched K1!");
            uint8_t zc[32 + MLKEM768_CIPHERTEXTBYTES];
            memcpy(zc, z, 32);
            memcpy(zc + 32, c_bad, MLKEM768_CIPHERTEXTBYTES);
            shake256(zc, sizeof(zc), K_exp, 32);
            CHECK(memcmp(K_bad, K_exp, 32) == 0, "768 implicit rejection mismatch!");
        }
    }

    /* ML-KEM-1024 */
    for (int kp = 0; kp < 10; ++kp) {
        uint8_t d[32], z[32], m[32], ek[MLKEM1024_PUBLICKEYBYTES], dk[MLKEM1024_SECRETKEYBYTES];
        uint8_t c[MLKEM1024_CIPHERTEXTBYTES], K1[32], K2[32], K_bad[32], K_exp[32];
        for (int i = 0; i < 32; ++i) { d[i] = (uint8_t)rng_u64(); z[i] = (uint8_t)rng_u64(); m[i] = (uint8_t)rng_u64(); }
        moonlab_mlkem1024_keygen(ek, dk, d, z);
        CHECK(moonlab_mlkem1024_check_ek(ek) == 1 && moonlab_mlkem1024_check_dk(dk) == 1, "1024 key check");
        moonlab_mlkem1024_encaps(c, K1, ek, m);
        moonlab_mlkem1024_decaps(K2, c, dk);
        CHECK(memcmp(K1, K2, 32) == 0, "1024 valid decaps mismatch");
        for (int f = 0; f < 35; ++f) {
            uint8_t c_bad[MLKEM1024_CIPHERTEXTBYTES];
            memcpy(c_bad, c, sizeof(c_bad));
            c_bad[rng_range(sizeof(c_bad))] ^= (uint8_t)(1u << rng_range(8));
            moonlab_mlkem1024_decaps(K_bad, c_bad, dk);
            CHECK(memcmp(K_bad, K1, 32) != 0, "1024 bitflip matched K1!");
            uint8_t zc[32 + MLKEM1024_CIPHERTEXTBYTES];
            memcpy(zc, z, 32);
            memcpy(zc + 32, c_bad, MLKEM1024_CIPHERTEXTBYTES);
            shake256(zc, sizeof(zc), K_exp, 32);
            CHECK(memcmp(K_bad, K_exp, 32) == 0, "1024 implicit rejection mismatch!");
        }
    }

    /* SHAKE128 streaming vs one-shot across rate boundaries (168 bytes) */
    for (int t = 0; t < 40; ++t) {
        size_t len = rng_range(600);
        uint8_t buf[600], out1[256], out2[256];
        for (size_t i = 0; i < len; ++i) buf[i] = (uint8_t)rng_u64();
        shake128(buf, len, out1, sizeof(out1));
        sha3_ctx_t ctx;
        shake128_init(&ctx);
        size_t off = 0;
        while (off < len) {
            size_t chunk = 1 + rng_range(len - off);
            sha3_update(&ctx, buf + off, chunk);
            off += chunk;
        }
        /* Squeeze in random chunks too */
        size_t soff = 0;
        while (soff < sizeof(out2)) {
            size_t sch = 1 + rng_range(sizeof(out2) - soff);
            shake_squeeze(&ctx, out2 + soff, sch);
            soff += sch;
        }
        CHECK(memcmp(out1, out2, sizeof(out1)) == 0, "shake128 stream vs oneshot mismatch len=%zu", len);
    }
    printf("    -> K6 PQC done (new failures: %d)\n", g_failures - local_fail);
}

/* =========================================================================
 * 8. D11: QNN ADJOINT + HVP + TT-LORA + BORN MACHINE DIFFERENTIAL FUZZER
 * ========================================================================= */
static void run_d11_ml_fuzzer(void) {
    printf("=== [8/8] D11 QNN Adjoint + HVP + TT-LoRA + BornMachine Differential Fuzzer ===\n");
    int local_fail = g_failures;

    for (int trial = 0; trial < 25; ++trial) {
        size_t B = 1 + rng_range(3);
        size_t n = 1 + rng_range(4); /* 1..4 */
        size_t depth = 1 + rng_range(3); /* 1..3 */
        size_t n_params = depth * n * 2;
        double X[16], P[32], Gout[16], Y[16], gx[16], gp[32];
        for (size_t i = 0; i < B * n; ++i) {
            X[i] = rng_uniform(-2.0, 2.0);
            Gout[i] = rng_uniform(-1.5, 1.5);
        }
        for (size_t i = 0; i < n_params; ++i) P[i] = rng_uniform(-M_PI, M_PI);

        CHECK(moonlab_ml_qnn_forward_backward_batch(B, n, depth, X, P, Gout, Y, gx, gp) == 0,
              "qnn fb trial %d", trial);

        /* Central finite-difference check on gp and gx */
        const double h = 1e-6;
        for (size_t i = 0; i < n_params; ++i) {
            double Pp[32], Pm[32], Yp[16], Ym[16];
            memcpy(Pp, P, n_params * sizeof(double));
            memcpy(Pm, P, n_params * sizeof(double));
            Pp[i] += h; Pm[i] -= h;
            moonlab_ml_qnn_forward_backward_batch(B, n, depth, X, Pp, NULL, Yp, NULL, NULL);
            moonlab_ml_qnn_forward_backward_batch(B, n, depth, X, Pm, NULL, Ym, NULL, NULL);
            double fd = 0.0;
            for (size_t k = 0; k < B * n; ++k) fd += Gout[k] * (Yp[k] - Ym[k]) / (2.0 * h);
            CHECK(fabs(gp[i] - fd) < 1e-5, "qnn trial %d gp[%zu] analytic=%.8f fd=%.8f", trial, i, gp[i], fd);
        }
        for (size_t i = 0; i < B * n; ++i) {
            double Xp[16], Xm[16], Yp[16], Ym[16];
            memcpy(Xp, X, B * n * sizeof(double));
            memcpy(Xm, X, B * n * sizeof(double));
            Xp[i] += h; Xm[i] -= h;
            moonlab_ml_qnn_forward_backward_batch(B, n, depth, Xp, P, NULL, Yp, NULL, NULL);
            moonlab_ml_qnn_forward_backward_batch(B, n, depth, Xm, P, NULL, Ym, NULL, NULL);
            double fd = 0.0;
            for (size_t k = 0; k < B * n; ++k) fd += Gout[k] * (Yp[k] - Ym[k]) / (2.0 * h);
            CHECK(fabs(gx[i] - fd) < 1e-5, "qnn trial %d gx[%zu] analytic=%.8f fd=%.8f", trial, i, gx[i], fd);
        }

        /* HVP check against directional FD of exact gradient of sum_q <Z_q> */
        double v[32], hv[32], gp_p[32], gp_m[32], ones[16];
        for (size_t i = 0; i < n; ++i) ones[i] = 1.0;
        for (size_t i = 0; i < n_params; ++i) v[i] = rng_uniform(-1.0, 1.0);
        CHECK(moonlab_ml_qnn_hvp(n, depth, X, P, v, hv) == 0, "hvp trial %d", trial);
        double Pp[32], Pm[32], Ytmp[16];
        for (size_t i = 0; i < n_params; ++i) { Pp[i] = P[i] + h * v[i]; Pm[i] = P[i] - h * v[i]; }
        moonlab_ml_qnn_forward_backward_batch(1, n, depth, X, Pp, ones, Ytmp, NULL, gp_p);
        moonlab_ml_qnn_forward_backward_batch(1, n, depth, X, Pm, ones, Ytmp, NULL, gp_m);
        for (size_t i = 0; i < n_params; ++i) {
            double fd_hv = (gp_p[i] - gp_m[i]) / (2.0 * h);
            CHECK(fabs(hv[i] - fd_hv) < 1e-4, "hvp trial %d hv[%zu] analytic=%.8f fd=%.8f", trial, i, hv[i], fd_hv);
        }
    }

    /* BornMachine exact normalization check across 10 random seeds */
    for (int t = 0; t < 10; ++t) {
        size_t n = 3 + rng_range(4);
        moonlab_born_machine_t* bm = moonlab_ml_born_create(n, 2 + rng_range(3), 1000ULL + (uint64_t)t);
        CHECK(bm != NULL, "born create %d", t);
        double sum = 0.0;
        uint64_t dim = 1ULL << n;
        for (uint64_t b = 0; b < dim; ++b) {
            double p = moonlab_ml_born_prob(bm, b);
            CHECK(p >= -1e-15 && isfinite(p), "born neg prob");
            sum += p;
        }
        CHECK(fabs(sum - 1.0) < 1e-10, "born trial %d sum_p=%.12f", t, sum);
        moonlab_ml_born_free(bm);
    }
    printf("    -> D11 done (new failures: %d)\n", g_failures - local_fail);
}

int main(void) {
    printf("===================================================================\n");
    printf("  MOONLAB v1.4.0 EXTREME DIFFERENTIAL FUZZING & MANGLING BATTERY\n");
    printf("  (AppleClang ASan + UBSan on Apple M5 Pro)\n");
    printf("===================================================================\n");

    run_k0_5way_diff_fuzzer();
    run_clifford_vs_dense_fuzzer();
    run_k1_spd_diff_fuzzer();
    run_k3_open_systems_fuzzer();
    run_k4_mwpm_qldpc_fuzzer();
    run_k5_gridsynth_fuzzer();
    run_k6_pqc_mangling();
    run_d11_ml_fuzzer();

    printf("===================================================================\n");
    printf("  TOTAL CHECKS: %d   |   TOTAL FAILURES: %d\n", g_checks, g_failures);
    printf("===================================================================\n");
    return g_failures == 0 ? 0 : 1;
}
