/**
 * @file test_wave1_perf_tn.c
 * @brief Adversarial Differential & Regression Suite for Wave 1 Perf/TN Upgrades:
 *   1. BLAS-3 DMRG effective Hamiltonian & 1D Heisenberg + 2D Skyrmion (2x2, 2x3 with vertical bonds) vs ED
 *   2. TDVP 1-site/2-site norm & energy conservation + dt immutability + single-SVD adaptive truncation
 *   3. Economy zgesdd_ SVD on tall, wide, square, and rank-deficient complex matrices
 *   4. LIMDD hash unique-table + compute-table scalability (20q GHZ + Clifford) & 10q dense differential check
 *   5. AVX-512 1Q unitary kernel vs reference scalar across strides 1, 2, 3, 4, 5, 8, 16 and odd tails
 *   6. Multi-pole Matsubara/Pade HEOM (analytical + Lindblad limit + spin-boson) & MPS-TEMPO vs exact QUAPI + K=16
 */

#include "../../src/algorithms/tensor_network/tensor.h"
#include "../../src/algorithms/tensor_network/tn_state.h"
#include "../../src/algorithms/tensor_network/dmrg.h"
#include "../../src/algorithms/tensor_network/mpo_2d.h"
#include "../../src/algorithms/tensor_network/lattice_2d.h"
#include "../../src/algorithms/tensor_network/tdvp.h"
#include "../../src/backends/nondense/state_backend.h"
#include "../../src/optimization/simd_avx512.h"
#include "../../src/algorithms/dynamics/open_systems.h"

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

/* Exported Wave 1 entry points defined in simd_avx512.c and open_systems.c */
extern void avx512_apply_gate_1q_strided(const complex_t matrix[4],
                                         complex_t* state, size_t state_dim,
                                         size_t stride);

extern int moonlab_heom_multipole_evolve(size_t dim,
                                         const double _Complex* H_sys,
                                         const double _Complex* Q_couple,
                                         size_t num_poles,
                                         const double* c_re,
                                         const double* c_im,
                                         const double* gamma,
                                         double terminator_res,
                                         size_t tier_depth,
                                         const double _Complex* rho_init,
                                         double dt, size_t num_steps,
                                         double _Complex* rho_out);

extern int moonlab_heom_drude_lorentz_poles(double lambda, double gamma_d, double beta,
                                            size_t num_aux_poles, bool use_pade,
                                            double* out_c_re, double* out_c_im,
                                            double* out_gamma, double* out_terminator);

extern int moonlab_heom_drude_lorentz_evolve(size_t dim,
                                             const double _Complex* H_sys,
                                             const double _Complex* Q_couple,
                                             double lambda, double gamma_d, double beta,
                                             size_t num_aux_poles, bool use_pade,
                                             size_t tier_depth,
                                             const double _Complex* rho_init,
                                             double dt, size_t num_steps,
                                             double _Complex* rho_out);

extern int moonlab_tempo_spin_boson_mps(double eps, double delta,
                                        double alpha, double w_c, double beta,
                                        double dt, size_t num_steps, size_t memory_steps,
                                        size_t max_bond_dim, double svd_cutoff,
                                        const double _Complex rho_init[4],
                                        double _Complex rho_out[4],
                                        size_t* out_max_chi_used);

#define CHECK(expr)                                                                            \
    do {                                                                                       \
        if (!(expr)) {                                                                         \
            fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #expr);         \
            exit(1);                                                                           \
        }                                                                                      \
    } while (0)

/* Deterministic splitmix64 PRNG for reproducible tests */
static uint64_t rng_next(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double rng_sym(uint64_t* s) {
    return ((double)(rng_next(s) >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0;
}

/* Independent Hermitian Jacobi eigensolver for exact diagonalization reference */
static double exact_ground_energy_hermitian(size_t n, const double _Complex* H_in) {
    double _Complex* A = (double _Complex*)malloc(n * n * sizeof(double _Complex));
    CHECK(A != NULL);
    memcpy(A, H_in, n * n * sizeof(double _Complex));

    for (size_t sw = 0; sw < 120u; ++sw) {
        double off = 0.0;
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = p + 1u; q < n; ++q) {
                double _Complex apq = A[p * n + q];
                double mag = cabs(apq);
                off += mag * mag;
                if (mag < 1e-15) continue;
                double app = creal(A[p * n + p]);
                double aqq = creal(A[q * n + q]);
                double _Complex ph = apq / mag;
                double tau = (aqq - app) / (2.0 * mag);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                double _Complex sp = s * ph;
                double _Complex spc = s * conj(ph);
                A[p * n + p] = app - t * mag;
                A[q * n + q] = aqq + t * mag;
                A[p * n + q] = 0.0;
                A[q * n + p] = 0.0;
                for (size_t r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double _Complex arp = A[r * n + p];
                    double _Complex arq = A[r * n + q];
                    A[r * n + p] = c * arp - spc * arq;
                    A[p * n + r] = conj(A[r * n + p]);
                    A[r * n + q] = sp * arp + c * arq;
                    A[q * n + r] = conj(A[r * n + q]);
                }
            }
        }
        if (off < 1e-28) break;
    }

    double emin = creal(A[0]);
    for (size_t i = 1u; i < n; ++i) {
        double e = creal(A[i * n + i]);
        if (e < emin) emin = e;
    }
    free(A);
    return emin;
}

/* =========================================================================
 * TEST 1: Economy zgesdd_ SVD on Tall, Wide, Square, and Rank-Deficient
 * ========================================================================= */
static void verify_svd_case(uint32_t m, uint32_t n, uint32_t target_rank, uint64_t seed) {
    uint32_t dims[2] = {m, n};
    tensor_t* A = tensor_create(2, dims);
    CHECK(A != NULL);

    uint64_t rng = seed;
    if (target_rank == 0u) {
        for (uint32_t i = 0; i < m; ++i) {
            for (uint32_t j = 0; j < n; ++j) {
                A->data[(size_t)i * n + j] = rng_sym(&rng) + I * rng_sym(&rng);
            }
        }
    } else {
        /* Explicit low-rank matrix A = L * R (rank <= target_rank) */
        double _Complex* L = (double _Complex*)malloc((size_t)m * target_rank * sizeof(double _Complex));
        double _Complex* R = (double _Complex*)malloc((size_t)target_rank * n * sizeof(double _Complex));
        CHECK(L && R);
        for (size_t i = 0; i < (size_t)m * target_rank; ++i) L[i] = rng_sym(&rng) + I * rng_sym(&rng);
        for (size_t i = 0; i < (size_t)target_rank * n; ++i) R[i] = rng_sym(&rng) + I * rng_sym(&rng);
        for (uint32_t i = 0; i < m; ++i) {
            for (uint32_t j = 0; j < n; ++j) {
                double _Complex s = 0.0;
                for (uint32_t r = 0; r < target_rank; ++r) {
                    s += L[(size_t)i * target_rank + r] * R[(size_t)r * n + j];
                }
                A->data[(size_t)i * n + j] = s;
            }
        }
        free(L);
        free(R);
    }

    uint32_t min_mn = (m < n) ? m : n;
    tensor_svd_result_t* svd = tensor_svd(A, 0, 0.0);
    CHECK(svd != NULL);
    CHECK(svd->k == min_mn);
    CHECK(svd->U->dims[0] == m && svd->U->dims[1] == min_mn);
    CHECK(svd->Vh->dims[0] == min_mn && svd->Vh->dims[1] == n);

    /* Non-negative descending singular values */
    for (uint32_t i = 0; i < svd->k; ++i) {
        CHECK(isfinite(svd->S[i]) && svd->S[i] >= 0.0);
        if (i + 1u < svd->k) CHECK(svd->S[i] + 1e-12 >= svd->S[i + 1u]);
    }
    if (target_rank > 0u && target_rank < min_mn) {
        for (uint32_t i = target_rank; i < svd->k; ++i) {
            CHECK(svd->S[i] < 1e-11);
        }
    }

    /* Reconstruction error ||U * S * Vh - A||_F < 1e-12 */
    double err_sq = 0.0;
    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t j = 0; j < n; ++j) {
            double _Complex rec = 0.0;
            for (uint32_t r = 0; r < svd->k; ++r) {
                rec += svd->U->data[(size_t)i * svd->k + r] * svd->S[r] *
                       svd->Vh->data[(size_t)r * n + j];
            }
            double _Complex diff = rec - A->data[(size_t)i * n + j];
            err_sq += creal(diff) * creal(diff) + cimag(diff) * cimag(diff);
        }
    }
    CHECK(sqrt(err_sq) < 1e-12);

    /* Left/right orthonormality: ||U^H U - I||_F < 1e-12 and ||Vh Vh^H - I||_F < 1e-12 */
    double u_orth_sq = 0.0, v_orth_sq = 0.0;
    for (uint32_t a = 0; a < svd->k; ++a) {
        for (uint32_t b = 0; b < svd->k; ++b) {
            double _Complex du = 0.0, dv = 0.0;
            for (uint32_t i = 0; i < m; ++i) {
                du += conj(svd->U->data[(size_t)i * svd->k + a]) *
                      svd->U->data[(size_t)i * svd->k + b];
            }
            for (uint32_t j = 0; j < n; ++j) {
                dv += svd->Vh->data[(size_t)a * n + j] *
                      conj(svd->Vh->data[(size_t)b * n + j]);
            }
            double _Complex target = (a == b) ? 1.0 : 0.0;
            double _Complex eu = du - target;
            double _Complex ev = dv - target;
            u_orth_sq += creal(eu) * creal(eu) + cimag(eu) * cimag(eu);
            v_orth_sq += creal(ev) * creal(ev) + cimag(ev) * cimag(ev);
        }
    }
    CHECK(sqrt(u_orth_sq) < 1e-12);
    CHECK(sqrt(v_orth_sq) < 1e-12);

    tensor_svd_free(svd);
    tensor_free(A);
}

static void test_economy_svd(void) {
    printf("1. Testing economy zgesdd_ SVD (tall, wide, square, rank-deficient)...\n");
    verify_svd_case(37, 11, 0, 101ULL);  /* tall */
    verify_svd_case(13, 41, 0, 202ULL);  /* wide */
    verify_svd_case(24, 24, 0, 303ULL);  /* square */
    verify_svd_case(20, 15, 5, 404ULL);  /* rank-deficient tall */
    verify_svd_case(14, 22, 4, 505ULL);  /* rank-deficient wide */
    printf("   ok (all 5 SVD shapes matched ||U*S*Vh - A||_F < 1e-12 & orthonormality < 1e-12)\n");
}

/* =========================================================================
 * TEST 2: BLAS-3 DMRG Contraction, 1D Heisenberg, & 2D Skyrmion (2x2, 2x3)
 * ========================================================================= */
static void test_heff_blas_vs_reference(void) {
    printf("2a. Testing BLAS-3 effective_hamiltonian_apply_ws vs naive scalar reference...\n");
    const uint32_t chi_l = 5, chi_r = 6, d = 2, b_l = 4, b_m = 5, b_r = 3;
    uint32_t L_dims[3] = {chi_l, b_l, chi_l};
    uint32_t R_dims[3] = {chi_r, b_r, chi_r};
    uint32_t W1_dims[4] = {b_l, d, d, b_m};
    uint32_t W2_dims[4] = {b_m, d, d, b_r};
    uint32_t x_dims[4] = {chi_l, d, d, chi_r};

    tensor_t* L = tensor_create(3, L_dims);
    tensor_t* R = tensor_create(3, R_dims);
    tensor_t* W1t = tensor_create(4, W1_dims);
    tensor_t* W2t = tensor_create(4, W2_dims);
    tensor_t* x = tensor_create(4, x_dims);
    tensor_t* y_blas = tensor_create(4, x_dims);
    tensor_t* y_ref = tensor_create(4, x_dims);
    CHECK(L && R && W1t && W2t && x && y_blas && y_ref);

    uint64_t rng = 0xCAFEBABE1234ULL;
    for (uint64_t i = 0; i < L->total_size; ++i) L->data[i] = rng_sym(&rng) + I * rng_sym(&rng);
    for (uint64_t i = 0; i < R->total_size; ++i) R->data[i] = rng_sym(&rng) + I * rng_sym(&rng);
    for (uint64_t i = 0; i < W1t->total_size; ++i) W1t->data[i] = rng_sym(&rng) + I * rng_sym(&rng);
    for (uint64_t i = 0; i < W2t->total_size; ++i) W2t->data[i] = rng_sym(&rng) + I * rng_sym(&rng);
    for (uint64_t i = 0; i < x->total_size; ++i) x->data[i] = rng_sym(&rng) + I * rng_sym(&rng);

    mpo_tensor_t W1 = { .W = W1t, .bond_dim_left = b_l, .bond_dim_right = b_m, .phys_dim = d };
    mpo_tensor_t W2 = { .W = W2t, .bond_dim_left = b_m, .bond_dim_right = b_r, .phys_dim = d };
    effective_hamiltonian_t H_eff = {
        .L = L, .R = R, .W_left = &W1, .W_right = &W2,
        .chi_l = chi_l, .chi_r = chi_r, .phys_dim = d
    };

    /* Run repeatedly with persistent workspace to exercise reuse path */
    effective_hamiltonian_workspace_t ws;
    effective_hamiltonian_workspace_init(&ws);
    for (int rep = 0; rep < 5; ++rep) {
        CHECK(effective_hamiltonian_apply_ws(&H_eff, x, y_blas, &ws) == 0);
    }
    effective_hamiltonian_workspace_free(&ws);

    /* Independent naive full contraction */
    for (uint32_t l = 0; l < chi_l; ++l) {
        for (uint32_t s1 = 0; s1 < d; ++s1) {
            for (uint32_t s2 = 0; s2 < d; ++s2) {
                for (uint32_t r = 0; r < chi_r; ++r) {
                    double _Complex sum = 0.0;
                    for (uint32_t lp = 0; lp < chi_l; ++lp) {
                        for (uint32_t s1p = 0; s1p < d; ++s1p) {
                            for (uint32_t s2p = 0; s2p < d; ++s2p) {
                                for (uint32_t rp = 0; rp < chi_r; ++rp) {
                                    double _Complex xv = x->data[(((size_t)lp * d + s1p) * d + s2p) * chi_r + rp];
                                    for (uint32_t bl = 0; bl < b_l; ++bl) {
                                        double _Complex lv = L->data[((size_t)l * b_l + bl) * chi_l + lp];
                                        for (uint32_t bm = 0; bm < b_m; ++bm) {
                                            double _Complex w1v = W1t->data[(((size_t)bl * d + s1) * d + s1p) * b_m + bm];
                                            for (uint32_t br = 0; br < b_r; ++br) {
                                                double _Complex w2v = W2t->data[(((size_t)bm * d + s2) * d + s2p) * b_r + br];
                                                double _Complex rv = R->data[((size_t)r * b_r + br) * chi_r + rp];
                                                sum += lv * w1v * w2v * rv * xv;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    y_ref->data[(((size_t)l * d + s1) * d + s2) * chi_r + r] = sum;
                }
            }
        }
    }

    double max_diff = 0.0;
    for (uint64_t i = 0; i < y_ref->total_size; ++i) {
        double diff = cabs(y_blas->data[i] - y_ref->data[i]);
        if (diff > max_diff) max_diff = diff;
    }
    CHECK(max_diff < 1e-11);
    printf("   ok (max |y_blas - y_ref| = %.2e)\n", max_diff);

    tensor_free(L); tensor_free(R); tensor_free(W1t); tensor_free(W2t);
    tensor_free(x); tensor_free(y_blas); tensor_free(y_ref);
}

/* Helper: add two-site Pauli operator coeff * P_a(site_i) * P_b(site_j) to 2^N x 2^N matrix */
static void add_pauli_2site(double _Complex* H, uint32_t n, uint32_t si, uint32_t sj,
                            int pa, int pb, double coeff) {
    static const double _Complex P[4][4] = {
        {1, 0, 0, 1},     /* I */
        {0, 1, 1, 0},     /* X */
        {0, -I, I, 0},    /* Y */
        {1, 0, 0, -1}     /* Z */
    };
    uint32_t dim = 1u << n;
    for (uint32_t row = 0; row < dim; ++row) {
        uint32_t ri = (row >> si) & 1u;
        uint32_t rj = (row >> sj) & 1u;
        for (uint32_t ci = 0; ci < 2u; ++ci) {
            double _Complex va = P[pa][ri * 2u + ci];
            if (cabs(va) < 1e-15) continue;
            for (uint32_t cj = 0; cj < 2u; ++cj) {
                double _Complex vb = P[pb][rj * 2u + cj];
                if (cabs(vb) < 1e-15) continue;
                uint32_t col = (row & ~(1u << si) & ~(1u << sj)) | (ci << si) | (cj << sj);
                H[(size_t)row * dim + col] += coeff * va * vb;
            }
        }
    }
}

static void add_pauli_1site(double _Complex* H, uint32_t n, uint32_t s, int p, double coeff) {
    static const double _Complex P[4][4] = {
        {1, 0, 0, 1},
        {0, 1, 1, 0},
        {0, -I, I, 0},
        {1, 0, 0, -1}
    };
    uint32_t dim = 1u << n;
    for (uint32_t row = 0; row < dim; ++row) {
        uint32_t rs = (row >> s) & 1u;
        for (uint32_t cs = 0; cs < 2u; ++cs) {
            double _Complex v = P[p][rs * 2u + cs];
            if (cabs(v) < 1e-15) continue;
            uint32_t col = (row & ~(1u << s)) | (cs << s);
            H[(size_t)row * dim + col] += coeff * v;
        }
    }
}

static uint32_t test_snake_idx(uint32_t x, uint32_t y, uint32_t Lx) {
    return (y % 2u == 0u) ? (y * Lx + x) : (y * Lx + (Lx - 1u - x));
}

static void test_dmrg_heisenberg_and_skyrmion_2d(void) {
    printf("2b. Testing BLAS DMRG vs ED (1D Heisenberg + 2D Skyrmion 2x2 & 2x3 with vertical bonds)...\n");

    /* 1D Heisenberg N=6 */
    {
        const uint32_t N = 6;
        mpo_t* mpo = mpo_heisenberg_create(N, 1.0, 1.2, 0.3);
        CHECK(mpo != NULL && mpo_verify(mpo));
        tensor_t* Hmat = mpo_to_matrix(mpo);
        CHECK(Hmat != NULL);
        double E_exact = exact_ground_energy_hermitian(1u << N, Hmat->data);
        tensor_free(Hmat);

        dmrg_config_t cfg = dmrg_config_default();
        cfg.max_bond_dim = 32;
        cfg.max_sweeps = 15;
        cfg.energy_tol = 1e-12;
        cfg.svd_cutoff = 1e-13;
        cfg.noise_strength = 1e-5;
        cfg.dm_perturbation = 0.0;
        cfg.warmup_sweeps = 2;

        tn_state_config_t mps_cfg = tn_state_config_default();
        mps_cfg.max_bond_dim = 32;
        tn_mps_state_t* mps = dmrg_init_random_mps(N, 8, &mps_cfg);
        CHECK(mps != NULL);

        dmrg_result_t* res = dmrg_ground_state(mps, mpo, &cfg);
        CHECK(res != NULL);
        double E_dmrg = dmrg_compute_energy(mps, mpo);
        CHECK(fabs(E_dmrg - E_exact) < 1e-11);
        printf("   1D Heisenberg N=6: E_dmrg=%.12f, E_ed=%.12f, err=%.2e\n",
               E_dmrg, E_exact, fabs(E_dmrg - E_exact));

        dmrg_result_free(res);
        tn_mps_free(mps);
        mpo_free(mpo);
    }

    /* 2D Skyrmion 2x2 and 2x3: verify exact vertical+horizontal bonds, Hermiticity, and DMRG == ED */
    const uint32_t grids[2][2] = { {2, 2}, {2, 3} };
    for (int g = 0; g < 2; ++g) {
        uint32_t Lx = grids[g][0], Ly = grids[g][1];
        uint32_t N = Lx * Ly;
        double J = 1.0, D = 0.35, B = 0.2, K = 0.08;

        mpo_t* mpo = mpo_skyrmion_create(N, Lx, Ly, J, D, B, K);
        CHECK(mpo != NULL && mpo_verify(mpo));

        tensor_t* H_mpo = mpo_to_matrix(mpo);
        CHECK(H_mpo != NULL);
        uint32_t dim = 1u << N;

        /* 1) Verify exact Hermiticity of H_mpo */
        double max_herm_err = 0.0;
        for (uint32_t i = 0; i < dim; ++i) {
            for (uint32_t j = 0; j < dim; ++j) {
                double e = cabs(H_mpo->data[(size_t)i * dim + j] -
                                conj(H_mpo->data[(size_t)j * dim + i]));
                if (e > max_herm_err) max_herm_err = e;
            }
        }
        CHECK(max_herm_err < 1e-13);

        /* 2) Independently assemble full 2D Hamiltonian with BOTH horizontal AND vertical bonds */
        double _Complex* H_ref = (double _Complex*)calloc((size_t)dim * dim, sizeof(double _Complex));
        CHECK(H_ref != NULL);
        for (uint32_t s = 0; s < N; ++s) {
            add_pauli_1site(H_ref, N, s, 3, -B); /* -B * Z_s */
            add_pauli_1site(H_ref, N, s, 0, -K); /* -K * Z_s^2 = -K * I */
        }
        /* Horizontal bonds (x, y) <-> (x+1, y) */
        for (uint32_t y = 0; y < Ly; ++y) {
            for (uint32_t x = 0; x + 1u < Lx; ++x) {
                uint32_t s1 = test_snake_idx(x, y, Lx);
                uint32_t s2 = test_snake_idx(x + 1u, y, Lx);
                uint32_t si = (s1 < s2) ? s1 : s2;
                uint32_t sj = (s1 < s2) ? s2 : s1;
                double rx = (s1 < s2) ? 1.0 : -1.0; /* r_ij from si to sj */
                /* d_ij = z x r_ij = (0, rx, 0) -> D * dy * (Z_i X_j - X_i Z_j) */
                add_pauli_2site(H_ref, N, si, sj, 1, 1, -J);
                add_pauli_2site(H_ref, N, si, sj, 2, 2, -J);
                add_pauli_2site(H_ref, N, si, sj, 3, 3, -J);
                add_pauli_2site(H_ref, N, si, sj, 3, 1, +D * rx);
                add_pauli_2site(H_ref, N, si, sj, 1, 3, -D * rx);
            }
        }
        /* Vertical bonds (x, y) <-> (x, y+1) -- previously omitted in mpo_skyrmion_create! */
        for (uint32_t y = 0; y + 1u < Ly; ++y) {
            for (uint32_t x = 0; x < Lx; ++x) {
                uint32_t s1 = test_snake_idx(x, y, Lx);
                uint32_t s2 = test_snake_idx(x, y + 1u, Lx);
                /* s1 < s2 always since y < y+1; r_ij = (0, +1, 0) -> d_ij = z x r_ij = (-1, 0, 0) */
                /* D * dx * (Y_i Z_j - Z_i Y_j) = -D * Y_i Z_j + D * Z_i Y_j */
                add_pauli_2site(H_ref, N, s1, s2, 1, 1, -J);
                add_pauli_2site(H_ref, N, s1, s2, 2, 2, -J);
                add_pauli_2site(H_ref, N, s1, s2, 3, 3, -J);
                add_pauli_2site(H_ref, N, s1, s2, 2, 3, -D);
                add_pauli_2site(H_ref, N, s1, s2, 3, 2, +D);
            }
        }

        double max_mat_diff = 0.0;
        for (size_t idx = 0; idx < (size_t)dim * dim; ++idx) {
            double e = cabs(H_mpo->data[idx] - H_ref[idx]);
            if (e > max_mat_diff) max_mat_diff = e;
        }
        CHECK(max_mat_diff < 1e-12);

        double E_ed = exact_ground_energy_hermitian(dim, H_ref);

        dmrg_config_t cfg = dmrg_config_default();
        cfg.max_bond_dim = 32;
        cfg.max_sweeps = 16;
        cfg.energy_tol = 1e-12;
        cfg.svd_cutoff = 1e-13;
        cfg.noise_strength = 1e-5;
        cfg.dm_perturbation = 0.0;
        cfg.warmup_sweeps = 2;

        tn_state_config_t mps_cfg = tn_state_config_default();
        mps_cfg.max_bond_dim = 32;
        tn_mps_state_t* mps = dmrg_init_random_mps(N, 8, &mps_cfg);
        CHECK(mps != NULL);

        dmrg_result_t* res = dmrg_ground_state(mps, mpo, &cfg);
        CHECK(res != NULL);
        double E_dmrg = dmrg_compute_energy(mps, mpo);
        CHECK(fabs(E_dmrg - E_ed) < 1e-11);
        printf("   2D Skyrmion %ux%u: herm_err=%.1e, mat_err=%.1e, E_dmrg=%.12f, E_ed=%.12f, err=%.2e\n",
               Lx, Ly, max_herm_err, max_mat_diff, E_dmrg, E_ed, fabs(E_dmrg - E_ed));

        free(H_ref);
        tensor_free(H_mpo);
        dmrg_result_free(res);
        tn_mps_free(mps);
        mpo_free(mpo);
    }
}

/* =========================================================================
 * TEST 3: TDVP Conservation, dt Immutability, & Single-SVD Adaptive Bond
 * ========================================================================= */
typedef struct obs_counter {
    uint32_t calls;
    double last_time;
} obs_counter_t;

static void tdvp_obs_cb(const tn_mps_state_t* mps, double t, void* user_data) {
    (void)mps;
    obs_counter_t* c = (obs_counter_t*)user_data;
    c->calls++;
    c->last_time = t;
}

static void test_tdvp_conservation_dt_and_adaptive(void) {
    printf("3. Testing TDVP BLAS contractions, energy/norm conservation, dt immutability, & single-SVD truncation...\n");
    const uint32_t N = 6;
    mpo_t* mpo = mpo_heisenberg_create(N, 1.0, 0.8, 0.25);
    CHECK(mpo != NULL);

    /* 3a: Real-time TDVP conservation + tdvp_evolve_with_observables dt immutability */
    {
        tn_state_config_t mps_cfg = tn_state_config_default();
        mps_cfg.max_bond_dim = 32;
        tn_mps_state_t* mps = dmrg_init_random_mps(N, 4, &mps_cfg);
        CHECK(mps != NULL);
        double n0 = tn_mps_norm(mps);
        for (uint64_t i = 0; i < mps->tensors[0]->total_size; ++i) mps->tensors[0]->data[i] /= n0;

        double E0 = dmrg_compute_energy(mps, mpo);
        tdvp_config_t cfg = tdvp_config_default();
        cfg.dt = 0.03;
        cfg.max_bond_dim = 32;
        cfg.svd_cutoff = 1e-12;
        cfg.normalize = false; /* Verify intrinsic unitarity without artificial renormalization */

        tdvp_engine_t* eng = tdvp_engine_create(mps, mpo, &cfg);
        CHECK(eng != NULL);

        /* target_time = 0.07 is NOT a multiple of dt = 0.03 (last partial step = 0.01) */
        obs_counter_t cnt = {0, 0.0};
        CHECK(tdvp_evolve_with_observables(eng, 0.07, tdvp_obs_cb, &cnt, 1u) == 0);

        /* Regression check: dt MUST NOT be permanently mutated to 0.01 */
        CHECK(fabs(eng->config.dt - 0.03) < 1e-15);
        CHECK(fabs(tdvp_get_time(eng) - 0.07) < 1e-12);
        CHECK(cnt.calls >= 3u);

        /* Second evolution must still take full 0.03 steps */
        CHECK(tdvp_evolve_with_observables(eng, 0.14, tdvp_obs_cb, &cnt, 1u) == 0);
        CHECK(fabs(eng->config.dt - 0.03) < 1e-15);
        CHECK(fabs(tdvp_get_time(eng) - 0.14) < 1e-12);

        double norm_end = tn_mps_norm(mps);
        double E_end = dmrg_compute_energy(mps, mpo);
        CHECK(fabs(norm_end - 1.0) < 1e-9);
        CHECK(fabs(E_end - E0) < 1e-6);
        printf("   2TDVP real-time: norm_err=%.2e, |dE|=%.2e, dt_preserved=%.4f\n",
               fabs(norm_end - 1.0), fabs(E_end - E0), eng->config.dt);

        tdvp_engine_free(eng);
        tn_mps_free(mps);
    }

    /* 3b: Adaptive-bond TDVP exercising single-SVD truncation path (target_chi < first->bond_dim) */
    {
        tn_state_config_t mps_cfg = tn_state_config_default();
        mps_cfg.max_bond_dim = 16;
        tn_mps_state_t* mps = dmrg_init_random_mps(N, 6, &mps_cfg);
        CHECK(mps != NULL);
        double n0 = tn_mps_norm(mps);
        for (uint64_t i = 0; i < mps->tensors[0]->total_size; ++i) mps->tensors[0]->data[i] /= n0;

        tdvp_config_t cfg = tdvp_config_adaptive(1e-2);
        cfg.dt = 0.02;
        cfg.adaptive_bond.chi_floor = 2;
        cfg.adaptive_bond.chi_ceiling = 12;
        cfg.max_bond_dim = 12;
        cfg.svd_cutoff = 1e-12;
        cfg.normalize = true;

        tdvp_engine_t* eng = tdvp_engine_create(mps, mpo, &cfg);
        CHECK(eng != NULL);

        tdvp_history_t* hist = tdvp_history_create(16);
        CHECK(hist != NULL);
        CHECK(tdvp_evolve_to(eng, 0.08, hist) == 0);
        CHECK(hist->num_steps == 4u);
        for (uint32_t b = 0; b < N - 1u; ++b) {
            uint32_t chi = tdvp_bond_chi(eng, b);
            CHECK(chi >= 2u && chi <= 12u);
        }
        double norm_end = tn_mps_norm(mps);
        CHECK(fabs(norm_end - 1.0) < 1e-10);
        printf("   Adaptive single-SVD TDVP: steps=%u, final_norm=%.12f, mid_chi=%u\n",
               hist->num_steps, norm_end, tdvp_bond_chi(eng, N / 2u));

        tdvp_history_free(hist);
        tdvp_engine_free(eng);
        tn_mps_free(mps);
    }

    mpo_free(mpo);
}

/* =========================================================================
 * TEST 4: LIMDD Hash Unique-Table + Compute-Table Exactness & Scalability
 * ========================================================================= */
static void test_limdd_hash_and_scalability(void) {
    printf("4. Testing LIMDD hash unique-table + compute-table (10q dense diff + 20q GHZ/Clifford)...\n");

    /* 4a: 10-qubit differential check vs Dense statevector (all 1024 amplitudes + Pauli expvals) */
    {
        const size_t n = 10u;
        moonlab_nd_state_t* dense = moonlab_nd_state_create(n, MOONLAB_STATE_REP_DENSE, NULL);
        moonlab_nd_state_t* limdd = moonlab_nd_state_create(n, MOONLAB_STATE_REP_LIMDD, NULL);
        CHECK(dense && limdd);

        moonlab_nd_state_t* both[2] = {dense, limdd};
        for (int k = 0; k < 2; ++k) {
            moonlab_nd_state_t* s = both[k];
            for (size_t q = 0; q < n; ++q) {
                if (q % 2u == 0u) CHECK(moonlab_nd_apply_h(s, q) == MOONLAB_ND_OK);
                else CHECK(moonlab_nd_apply_ry(s, q, 0.37 * (double)(q + 1u)) == MOONLAB_ND_OK);
            }
            for (size_t q = 0; q + 1u < n; q += 2u) {
                CHECK(moonlab_nd_apply_cnot(s, q, q + 1u) == MOONLAB_ND_OK);
            }
            CHECK(moonlab_nd_apply_cz(s, 1, 6) == MOONLAB_ND_OK);
            CHECK(moonlab_nd_apply_t(s, 3) == MOONLAB_ND_OK);
            CHECK(moonlab_nd_apply_rx(s, 7, -0.61) == MOONLAB_ND_OK);
            CHECK(moonlab_nd_apply_givens(s, 4, 8, 0.43) == MOONLAB_ND_OK);
            const size_t ctrls[2] = {0, 2};
            CHECK(moonlab_nd_apply_mcx(s, ctrls, 2u, 9) == MOONLAB_ND_OK);
        }

        double max_amp_err = 0.0;
        for (uint64_t m = 0; m < (1ULL << n); ++m) {
            moonlab_bitvec_t bv;
            moonlab_bitvec_from_u64(&bv, m);
            double _Complex ad = 0.0, al = 0.0;
            CHECK(moonlab_nd_get_amplitude(dense, &bv, &ad) == MOONLAB_ND_OK);
            CHECK(moonlab_nd_get_amplitude(limdd, &bv, &al) == MOONLAB_ND_OK);
            double e = cabs(ad - al);
            if (e > max_amp_err) max_amp_err = e;
        }
        CHECK(max_amp_err < 1e-11);

        const moonlab_nd_pauli_t ops[4] = {
            MOONLAB_ND_PAULI_X, MOONLAB_ND_PAULI_Y, MOONLAB_ND_PAULI_Z, MOONLAB_ND_PAULI_Z
        };
        const size_t qs[4] = {0, 3, 6, 9};
        double ed = 0.0, el = 0.0;
        CHECK(moonlab_nd_expectation_pauli(dense, ops, qs, 4u, &ed) == MOONLAB_ND_OK);
        CHECK(moonlab_nd_expectation_pauli(limdd, ops, qs, 4u, &el) == MOONLAB_ND_OK);
        CHECK(fabs(ed - el) < 1e-11);

        /* Verify clone produces identical amplitudes & cleans up cleanly */
        moonlab_nd_state_t* cl = moonlab_nd_state_clone(limdd);
        CHECK(cl != NULL);
        double ecl = 0.0;
        CHECK(moonlab_nd_expectation_pauli(cl, ops, qs, 4u, &ecl) == MOONLAB_ND_OK);
        CHECK(fabs(ecl - ed) < 1e-11);

        printf("   10q LIMDD vs Dense: max_amp_err=%.2e, pauli_err=%.2e\n",
               max_amp_err, fabs(ed - el));
        moonlab_nd_state_free(cl);
        moonlab_nd_state_free(dense);
        moonlab_nd_state_free(limdd);
    }

    /* 4b: 20-qubit GHZ + Clifford/Pauli compute-table stress test (would blow up O(2^20) without cache) */
    {
        const size_t n = 20u;
        moonlab_nd_state_t* s = moonlab_nd_state_create(n, MOONLAB_STATE_REP_LIMDD, NULL);
        CHECK(s != NULL);

        CHECK(moonlab_nd_apply_h(s, 0) == MOONLAB_ND_OK);
        for (size_t q = 0; q + 1u < n; ++q) {
            CHECK(moonlab_nd_apply_cnot(s, q, q + 1u) == MOONLAB_ND_OK);
        }

        double nsq = 0.0;
        CHECK(moonlab_nd_norm_sq(s, &nsq) == MOONLAB_ND_OK);
        CHECK(fabs(nsq - 1.0) < 1e-12);

        /* <X_0 X_1 ... X_19> == +1.0 on GHZ state (tests memoized 1Q apply + inner product) */
        moonlab_nd_pauli_t all_x[20];
        size_t all_q[20];
        for (size_t q = 0; q < n; ++q) { all_x[q] = MOONLAB_ND_PAULI_X; all_q[q] = q; }
        double ex = 0.0;
        CHECK(moonlab_nd_expectation_pauli(s, all_x, all_q, n, &ex) == MOONLAB_ND_OK);
        CHECK(fabs(ex - 1.0) < 1e-11);

        /* Apply H to all 20 qubits: GHZ -> equal superposition of even-parity bitstrings (still O(N) nodes!).
         * Stabilizer X^{\otimes 20} maps to Z^{\otimes 20} == +1.0! */
        for (size_t q = 0; q < n; ++q) {
            CHECK(moonlab_nd_apply_h(s, q) == MOONLAB_ND_OK);
        }
        moonlab_nd_pauli_t all_z[20];
        for (size_t q = 0; q < n; ++q) all_z[q] = MOONLAB_ND_PAULI_Z;
        double ez = 0.0;
        CHECK(moonlab_nd_expectation_pauli(s, all_z, all_q, n, &ez) == MOONLAB_ND_OK);
        CHECK(fabs(ez - 1.0) < 1e-11);

        moonlab_nd_telemetry_t tel;
        CHECK(moonlab_nd_telemetry(s, &tel) == MOONLAB_ND_OK);
        CHECK(tel.active_entries < 256u);
        printf("   20q GHZ + H^20: <X^20>=%.12f, <Z^20>=%.12f, live_nodes=%zu\n",
               ex, ez, tel.active_entries);
        moonlab_nd_state_free(s);
    }
}

/* =========================================================================
 * TEST 5: AVX-512 1Q Unitary Kernel vs Reference Scalar (All Strides + Tails)
 * ========================================================================= */
static void scalar_ref_1q_strided(const complex_t U[4], complex_t* st, size_t dim, size_t stride) {
    size_t step = 2u * stride;
    for (size_t base = 0; base + step <= dim; base += step) {
        for (size_t j = 0; j < stride; ++j) {
            complex_t a = st[base + j];
            complex_t b = st[base + stride + j];
            st[base + j]          = U[0] * a + U[1] * b;
            st[base + stride + j] = U[2] * a + U[3] * b;
        }
    }
}

static void test_avx512_1q_unitary(void) {
    printf("5. Testing AVX-512 1Q unitary vs reference scalar (strides 1,2,3,4,5,8,16 + non-pow2 tails)...\n");

    /* Construct general complex SU(2) unitary U = exp(-i*0.35*Z) * exp(-i*0.55*Y) * exp(-i*0.2*Z) */
    double a = 0.35, b = 0.55, g = 0.20;
    complex_t U[4] = {
        cexp(-I * (a + g)) * cos(b), -cexp(-I * (a - g)) * sin(b),
        cexp( I * (a - g)) * sin(b),  cexp( I * (a + g)) * cos(b)
    };

    uint64_t rng = 0x51D51D51DULL;

    /* 5a: avx512_batch_apply_gate_2x2 with power-of-two and non-power-of-two lengths */
    const size_t batch_ns[] = {1, 2, 3, 4, 5, 7, 8, 13, 16, 37};
    double max_batch_err = 0.0;
    for (size_t bi = 0; bi < sizeof(batch_ns) / sizeof(batch_ns[0]); ++bi) {
        size_t n = batch_ns[bi];
        complex_t* a0 = (complex_t*)malloc(n * sizeof(complex_t));
        complex_t* a1 = (complex_t*)malloc(n * sizeof(complex_t));
        complex_t* r0 = (complex_t*)malloc(n * sizeof(complex_t));
        complex_t* r1 = (complex_t*)malloc(n * sizeof(complex_t));
        CHECK(a0 && a1 && r0 && r1);
        for (size_t i = 0; i < n; ++i) {
            a0[i] = r0[i] = rng_sym(&rng) + I * rng_sym(&rng);
            a1[i] = r1[i] = rng_sym(&rng) + I * rng_sym(&rng);
        }
        avx512_batch_apply_gate_2x2(U, a0, a1, n);
        for (size_t i = 0; i < n; ++i) {
            complex_t ta = r0[i], tb = r1[i];
            r0[i] = U[0] * ta + U[1] * tb;
            r1[i] = U[2] * ta + U[3] * tb;
            double e0 = cabs(a0[i] - r0[i]);
            double e1 = cabs(a1[i] - r1[i]);
            if (e0 > max_batch_err) max_batch_err = e0;
            if (e1 > max_batch_err) max_batch_err = e1;
        }
        free(a0); free(a1); free(r0); free(r1);
    }
    CHECK(max_batch_err < 1e-13);

    /* 5b: avx512_apply_gate_1q_strided across strides 1, 2, 3, 4, 5, 8, 16 and odd block counts */
    const size_t strides[] = {1, 2, 3, 4, 5, 8, 16};
    const size_t block_counts[] = {1, 3, 5, 8}; /* includes non-power-of-two tails */
    double max_stride_err = 0.0;
    for (size_t si = 0; si < sizeof(strides) / sizeof(strides[0]); ++si) {
        size_t stride = strides[si];
        for (size_t ci = 0; ci < sizeof(block_counts) / sizeof(block_counts[0]); ++ci) {
            size_t dim = 2u * stride * block_counts[ci];
            complex_t* st_vec = (complex_t*)malloc(dim * sizeof(complex_t));
            complex_t* st_ref = (complex_t*)malloc(dim * sizeof(complex_t));
            CHECK(st_vec && st_ref);
            double norm0_sq = 0.0;
            for (size_t i = 0; i < dim; ++i) {
                st_vec[i] = st_ref[i] = rng_sym(&rng) + I * rng_sym(&rng);
                norm0_sq += creal(st_vec[i]) * creal(st_vec[i]) + cimag(st_vec[i]) * cimag(st_vec[i]);
            }
            avx512_apply_gate_1q_strided(U, st_vec, dim, stride);
            scalar_ref_1q_strided(U, st_ref, dim, stride);

            double norm1_sq = 0.0;
            for (size_t i = 0; i < dim; ++i) {
                double e = cabs(st_vec[i] - st_ref[i]);
                if (e > max_stride_err) max_stride_err = e;
                norm1_sq += creal(st_vec[i]) * creal(st_vec[i]) + cimag(st_vec[i]) * cimag(st_vec[i]);
            }
            CHECK(fabs(norm1_sq - norm0_sq) < 1e-12 * (norm0_sq + 1.0));
            free(st_vec);
            free(st_ref);
        }
    }
    CHECK(max_stride_err < 1e-13);
    printf("   ok (batch_err=%.2e, strided_err=%.2e)\n", max_batch_err, max_stride_err);
}

/* =========================================================================
 * TEST 6: Multi-Pole HEOM & True MPS/MPO TEMPO vs Exact Dense QUAPI + K=16
 * ========================================================================= */
static double _Complex ref_ohmic_corr(double alpha, double w_c, double beta, double tau) {
    const int nq = 200;
    double w_max = 12.0 * w_c;
    double dw = w_max / (double)nq;
    double re = 0.0, im = 0.0;
    for (int i = 0; i < nq; ++i) {
        double w = ((double)i + 0.5) * dw;
        double Jw = 2.0 * alpha * w * exp(-w / w_c);
        double x = 0.5 * beta * w;
        double cth = (x > 20.0) ? 1.0 : ((x < 1e-4) ? (1.0 / x + x / 3.0) : (cosh(x) / sinh(x)));
        re += Jw * cth * cos(w * tau) * dw;
        im -= Jw * sin(w * tau) * dw;
    }
    return re + I * im;
}

/* Independent brute-force 4^K dense QUAPI reference for small K <= 5 */
static void ref_dense_quapi_spin_boson(double eps, double delta,
                                       double alpha, double w_c, double beta,
                                       double dt, size_t num_steps, size_t K,
                                       const double _Complex rho_init[4],
                                       double _Complex rho_out[4]) {
    double _Complex eta[8];
    for (size_t dk = 0; dk <= K; ++dk) {
        eta[dk] = dt * dt * ref_ohmic_corr(alpha, w_c, beta, (double)dk * dt);
    }

    /* Exact 2x2 exp(-i * (dt/2) * Hs) for Hs = 0.5*eps*Z + 0.5*delta*X */
    double omega = 0.5 * sqrt(eps * eps + delta * delta);
    double c = cos(0.5 * dt * omega);
    double s = (omega > 1e-15) ? (sin(0.5 * dt * omega) / omega) : (0.5 * dt);
    double _Complex Uh[4] = {
        c - I * s * (0.5 * eps), -I * s * (0.5 * delta),
        -I * s * (0.5 * delta),   c + I * s * (0.5 * eps)
    };
    double _Complex Kprop[16], Kfull[16];
    for (size_t a = 0; a < 4u; ++a) {
        for (size_t b = 0; b < 4u; ++b) {
            Kprop[a * 4u + b] = Uh[(a >> 1) * 2u + (b >> 1)] * conj(Uh[(a & 1u) * 2u + (b & 1u)]);
        }
    }
    for (size_t i = 0; i < 4u; ++i) {
        for (size_t j = 0; j < 4u; ++j) {
            double _Complex acc = 0.0;
            for (size_t k = 0; k < 4u; ++k) acc += Kprop[i * 4u + k] * Kprop[k * 4u + j];
            Kfull[i * 4u + j] = acc;
        }
    }

    size_t dim_aug = (size_t)1u << (2u * K);
    double _Complex* A = (double _Complex*)calloc(dim_aug, sizeof(double _Complex));
    double _Complex* Anext = (double _Complex*)calloc(dim_aug, sizeof(double _Complex));
    CHECK(A && Anext);
    for (size_t s0 = 0; s0 < 4u; ++s0) A[s0] = rho_init[s0];
    static const double q_val[2] = {0.5, -0.5};

    for (size_t step = 0; step < num_steps; ++step) {
        memset(Anext, 0, dim_aug * sizeof(double _Complex));
        size_t active_K = (step + 1u < K) ? (step + 1u) : K;
        size_t active_states = (size_t)1u << (2u * active_K);
        size_t mask = dim_aug - 1u;
        for (size_t h = 0; h < active_states; ++h) {
            double _Complex amp = A[h];
            if (cabs(amp) < 1e-18) continue;
            size_t prev_s = h & 3u;
            for (size_t cur_s = 0; cur_s < 4u; ++cur_s) {
                double sp = q_val[cur_s >> 1], sm = q_val[cur_s & 1u];
                double dq = sp - sm;
                double _Complex ex = -dq * (eta[0] * sp - conj(eta[0]) * sm);
                for (size_t dk = 1u; dk <= active_K; ++dk) {
                    size_t past_s = (h >> (2u * (dk - 1u))) & 3u;
                    double pp = q_val[past_s >> 1], pm = q_val[past_s & 1u];
                    ex -= dq * (eta[dk] * pp - conj(eta[dk]) * pm);
                }
                size_t nh = ((h << 2u) | cur_s) & mask;
                Anext[nh] += amp * Kfull[cur_s * 4u + prev_s] * cexp(ex);
            }
        }
        double _Complex* sw = A; A = Anext; Anext = sw;
    }

    memset(rho_out, 0, 4u * sizeof(double _Complex));
    for (size_t h = 0; h < dim_aug; ++h) rho_out[h & 3u] += A[h];
    double tr = creal(rho_out[0] + rho_out[3]);
    for (size_t s0 = 0; s0 < 4u; ++s0) rho_out[s0] /= tr;
    free(A);
    free(Anext);
}

static void test_multipole_heom_and_mps_tempo(void) {
    printf("6. Testing Multi-Pole Matsubara/Pade HEOM & MPS-TEMPO vs exact QUAPI + K=16...\n");

    /* 6a: 3-pole exact analytical pure-dephasing HEOM (with Ishizaki-Tanimura terminator) */
    {
        double _Complex H[4] = {0, 0, 0, 0};
        double _Complex Q[4] = {0.5, 0, 0, -0.5};
        double _Complex rho0[4] = {0.5, 0.5, 0.5, 0.5};
        double _Complex rho_out[4];

        const double c_re[3] = {0.35, 0.18, 0.09};
        const double c_im[3] = {0.0,  0.0,  0.0};
        const double gam[3]  = {0.9,  2.4,  5.1};
        const double term_res = 0.04;
        const double dt = 0.005;
        const size_t steps = 200u; /* t_end = 1.0 */
        const double t_end = dt * (double)steps;

        CHECK(moonlab_heom_multipole_evolve(2u, H, Q, 3u, c_re, c_im, gam, term_res,
                                            5u, rho0, dt, steps, rho_out) == 0);
        double gamma_int = term_res * t_end;
        for (int k = 0; k < 3; ++k) {
            gamma_int += (c_re[k] / (gam[k] * gam[k])) * (gam[k] * t_end - 1.0 + exp(-gam[k] * t_end));
        }
        double exact_coh = 0.5 * exp(-gamma_int);
        double err = fabs(creal(rho_out[1]) - exact_coh);
        CHECK(err < 1e-6);
        CHECK(fabs(creal(rho_out[0] + rho_out[3]) - 1.0) < 1e-12);
        printf("   3-pole HEOM exact dephasing err=%.2e\n", err);
    }

    /* 6b: Drude-Lorentz Hu-Xu-Yan [N-1/N] Pade vs Matsubara spin-boson (trace=1, positivity, agreement) */
    {
        double _Complex H[4] = {0.25, 0.4, 0.4, -0.25};
        double _Complex Q[4] = {0.5, 0.0, 0.0, -0.5};
        double _Complex rho0[4] = {1.0, 0.0, 0.0, 0.0};
        double _Complex rho_pade[4], rho_mat[4];

        CHECK(moonlab_heom_drude_lorentz_evolve(2u, H, Q, 0.15, 1.5, 1.0, 2u, true,
                                                4u, rho0, 0.005, 160u, rho_pade) == 0);
        CHECK(moonlab_heom_drude_lorentz_evolve(2u, H, Q, 0.15, 1.5, 1.0, 2u, false,
                                                4u, rho0, 0.005, 160u, rho_mat) == 0);

        /* Trace = 1, Hermiticity, positivity (det >= 0 for 2x2 Hermitian trace-1) */
        CHECK(fabs(creal(rho_pade[0] + rho_pade[3]) - 1.0) < 1e-11);
        CHECK(cabs(rho_pade[1] - conj(rho_pade[2])) < 1e-11);
        double det_p = creal(rho_pade[0]) * creal(rho_pade[3])
                     - (creal(rho_pade[1]) * creal(rho_pade[1]) + cimag(rho_pade[1]) * cimag(rho_pade[1]));
        CHECK(det_p >= -1e-9);

        double pm_diff = 0.0;
        for (int i = 0; i < 4; ++i) {
            double d = cabs(rho_pade[i] - rho_mat[i]);
            if (d > pm_diff) pm_diff = d;
        }
        CHECK(pm_diff < 5e-3);
        printf("   Drude-Lorentz Pade vs Matsubara: tr=%.12f, det=%.4f, |rho_pade-rho_mat|=%.2e\n",
               creal(rho_pade[0] + rho_pade[3]), det_p, pm_diff);
    }

    /* 6c: HEOM Markovian Lindblad limit check */
    {
        double _Complex H[4] = {0.2, 0.5, 0.5, -0.2};
        double _Complex Q[4] = {0.5, 0.0, 0.0, -0.5};
        double _Complex rho0[4] = {0.5, 0.5, 0.5, 0.5};
        double _Complex rho_heom[4], rho_lind[4];

        const double gamma_fast = 40.0;
        const double Gamma_rate = 0.4; /* Gamma = 2 * c_re / gamma -> c_re = 0.5 * Gamma * gamma */
        const double c_re = 0.5 * Gamma_rate * gamma_fast;
        double _Complex L_op[4] = {
            sqrt(Gamma_rate) * 0.5, 0.0,
            0.0, -sqrt(Gamma_rate) * 0.5
        };
        const double _Complex* Lops[1] = {L_op};

        CHECK(moonlab_heom_evolve(2u, H, Q, c_re, 0.0, gamma_fast, 5u, rho0, 0.002, 250u, rho_heom) == 0);
        CHECK(moonlab_lindblad_evolve(2u, H, Lops, 1u, rho0, 0.002, 250u, rho_lind) == 0);

        double ldiff = 0.0;
        for (int i = 0; i < 4; ++i) {
            double d = cabs(rho_heom[i] - rho_lind[i]);
            if (d > ldiff) ldiff = d;
        }
        CHECK(ldiff < 1e-2);
        printf("   HEOM -> Lindblad Markovian limit diff=%.2e\n", ldiff);
    }

    /* 6d: MPS-TEMPO vs exact brute-force dense 4^K QUAPI at K = 3, 4, 5 */
    {
        double _Complex rho0[4] = {1.0, 0.0, 0.0, 0.0};
        const size_t ks[3] = {3u, 4u, 5u};
        for (int ki = 0; ki < 3; ++ki) {
            size_t K = ks[ki];
            double _Complex rho_mps[4], rho_ref[4];
            CHECK(moonlab_tempo_spin_boson(0.2, 1.0, 0.08, 4.0, 1.5,
                                           0.1, 9u, K, rho0, rho_mps) == 0);
            ref_dense_quapi_spin_boson(0.2, 1.0, 0.08, 4.0, 1.5,
                                       0.1, 9u, K, rho0, rho_ref);
            double frob_sq = 0.0;
            for (int i = 0; i < 4; ++i) {
                double _Complex d = rho_mps[i] - rho_ref[i];
                frob_sq += creal(d) * creal(d) + cimag(d) * cimag(d);
            }
            double frob = sqrt(frob_sq);
            CHECK(frob < 1e-8);
            printf("   MPS-TEMPO vs exact dense QUAPI (K=%zu, steps=9): ||rho_mps - rho_exact||_F = %.2e\n",
                   K, frob);
        }
    }

    /* 6e: Long-memory K=16 MPS-TEMPO (4^16 = 4.3e9 states impossible in dense QUAPI!) */
    {
        double _Complex rho0[4] = {1.0, 0.0, 0.0, 0.0};
        double _Complex rho_k16[4];
        size_t max_chi_used = 0u;
        CHECK(moonlab_tempo_spin_boson_mps(0.1, 1.0, 0.06, 4.0, 2.0,
                                           0.1, 20u, 16u, 32u, 1e-10,
                                           rho0, rho_k16, &max_chi_used) == 0);
        double tr = creal(rho_k16[0] + rho_k16[3]);
        double p0 = creal(rho_k16[0]);
        double p1 = creal(rho_k16[3]);
        CHECK(fabs(tr - 1.0) < 1e-12);
        CHECK(cabs(rho_k16[1] - conj(rho_k16[2])) < 1e-10);
        CHECK(p0 >= -1e-6 && p0 <= 1.0 + 1e-6 && p1 >= -1e-6 && p1 <= 1.0 + 1e-6);
        CHECK(max_chi_used > 0u && max_chi_used <= 32u);
        printf("   MPS-TEMPO K=16 (20 steps): Tr=%.12f, <Z>=%.4f, max_chi=%zu <= 32\n",
               tr, p0 - p1, max_chi_used);
    }
}

int main(void) {
    printf("=== Wave 1 Perf/TN Adversarial Differential & Regression Suite ===\n");
    test_economy_svd();
    test_heff_blas_vs_reference();
    test_dmrg_heisenberg_and_skyrmion_2d();
    test_tdvp_conservation_dt_and_adaptive();
    test_limdd_hash_and_scalability();
    test_avx512_1q_unitary();
    test_multipole_heom_and_mps_tempo();
    printf("=== ALL WAVE 1 PERF/TN TESTS PASSED ===\n");
    return 0;
}
