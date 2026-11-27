/**
 * @file fermion_maps.c
 * @brief K1 Exact Fermion-to-Qubit Transformations (JW, Parity, Bravyi-Kitaev),
 *        Z2 Symmetry Tapering (Single-Qubit + Full GF(2) Clifford), Double Factorization,
 *        and Genuine Cholesky + Pivoted-QR ISDF Tensor Hypercontraction (THC).
 */

#include "fermion_maps.h"
#include "../frontier_internal/chem_tapering_sqd.h"
#include "../frontier_internal/frontier_linalg.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Build unit lower-triangular basis matrix B (n x n) over GF(2) and its inverse B_inv. */
static int build_fmap_matrices(size_t n, moonlab_fermion_map_t map, uint8_t* B, uint8_t* Binv) {
    memset(B, 0, n * n);
    memset(Binv, 0, n * n);
    for (size_t i = 0; i < n; ++i) {
        if (map == MOONLAB_FMAP_JORDAN_WIGNER) {
            B[i * n + i] = 1u;
        } else if (map == MOONLAB_FMAP_PARITY) {
            for (size_t j = 0; j <= i; ++j) B[i * n + j] = 1u;
        } else {
            size_t idx = i + 1u;
            size_t lb = idx & (~idx + 1u);
            size_t start = idx - lb;
            for (size_t j = start; j <= i; ++j) B[i * n + j] = 1u;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        Binv[i * n + i] = 1u;
        for (size_t j = 0; j < i; ++j) {
            uint8_t sum = 0u;
            for (size_t k = j; k < i; ++k) {
                sum ^= (uint8_t)(B[i * n + k] & Binv[k * n + j]);
            }
            Binv[i * n + j] = sum;
        }
    }
    return 0;
}

moonlab_pauli_sum_t* moonlab_fermion_operator(
    size_t num_spin_orbitals,
    size_t orbital_idx,
    bool is_dag,
    moonlab_fermion_map_t map) {
    if (num_spin_orbitals == 0u || num_spin_orbitals > MOONLAB_PAULI_MAX_QUBITS ||
        orbital_idx >= num_spin_orbitals) {
        return NULL;
    }
    uint8_t* B = (uint8_t*)malloc(num_spin_orbitals * num_spin_orbitals);
    uint8_t* Binv = (uint8_t*)malloc(num_spin_orbitals * num_spin_orbitals);
    if (!B || !Binv) { free(B); free(Binv); return NULL; }
    build_fmap_matrices(num_spin_orbitals, map, B, Binv);

    moonlab_pauli_str_t p_x, p_y;
    moonlab_pauli_identity(&p_x);
    moonlab_pauli_identity(&p_y);

    for (size_t i = orbital_idx + 1u; i < num_spin_orbitals; ++i) {
        if (B[i * num_spin_orbitals + orbital_idx]) {
            moonlab_pauli_set(&p_x, i, MOONLAB_P_X);
            moonlab_pauli_set(&p_y, i, MOONLAB_P_X);
        }
    }
    moonlab_pauli_set(&p_x, orbital_idx, MOONLAB_P_X);
    moonlab_pauli_set(&p_y, orbital_idx, MOONLAB_P_Y);

    for (size_t i = 0; i < orbital_idx; ++i) {
        uint8_t par = 0u;
        for (size_t k = 0; k < orbital_idx; ++k) {
            par ^= Binv[k * num_spin_orbitals + i];
        }
        uint8_t fbit = Binv[orbital_idx * num_spin_orbitals + i];
        if (par) moonlab_pauli_set(&p_x, i, MOONLAB_P_Z);
        if (par ^ fbit) moonlab_pauli_set(&p_y, i, MOONLAB_P_Z);
    }

    free(B);
    free(Binv);

    moonlab_pauli_sum_t* op = moonlab_pauli_sum_create(num_spin_orbitals, 16u);
    if (!op) return NULL;
    moonlab_pauli_sum_add(op, &p_x, 0.5 + 0.0 * I);
    moonlab_pauli_sum_add(op, &p_y, is_dag ? (0.0 - 0.5 * I) : (0.0 + 0.5 * I));
    return op;
}

moonlab_pauli_sum_t* moonlab_fermion_build_hamiltonian(
    size_t n,
    double core_energy,
    const double* h1,
    const double* h2,
    moonlab_fermion_map_t map,
    double drop_tol) {
    if (n == 0u || n > MOONLAB_PAULI_MAX_QUBITS) return NULL;
    if (drop_tol <= 0.0) drop_tol = 1e-12;

    moonlab_pauli_sum_t* H = moonlab_pauli_sum_create(n, 128u);
    if (!H) return NULL;
    moonlab_pauli_str_t id;
    moonlab_pauli_identity(&id);
    if (fabs(core_energy) >= drop_tol) moonlab_pauli_sum_add(H, &id, core_energy);

    moonlab_pauli_sum_t** adag = (moonlab_pauli_sum_t**)calloc(n, sizeof(*adag));
    moonlab_pauli_sum_t** aop = (moonlab_pauli_sum_t**)calloc(n, sizeof(*aop));
    if (!adag || !aop) { free(adag); free(aop); moonlab_pauli_sum_free(H); return NULL; }
    for (size_t i = 0; i < n; ++i) {
        adag[i] = moonlab_fermion_operator(n, i, true, map);
        aop[i] = moonlab_fermion_operator(n, i, false, map);
    }

    if (h1) {
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = 0; q < n; ++q) {
                double c = h1[p * n + q];
                if (fabs(c) < drop_tol) continue;
                moonlab_pauli_sum_t* prod = moonlab_pauli_sum_mul(adag[p], aop[q], drop_tol * 0.1);
                if (!prod) continue;
                for (size_t k = 0; k < prod->cap; ++k) {
                    if (prod->states[k] == 1u) {
                        moonlab_pauli_sum_add(H, &prod->keys[k], prod->coeffs[k] * c);
                    }
                }
                moonlab_pauli_sum_free(prod);
            }
        }
    }

    if (h2) {
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = 0; q < n; ++q) {
                if (p == q) continue;
                moonlab_pauli_sum_t* pq = NULL;
                for (size_t r = 0; r < n; ++r) {
                    for (size_t s = 0; s < n; ++s) {
                        if (r == s) continue;
                        double c = 0.5 * h2[((p * n + q) * n + r) * n + s];
                        if (fabs(c) < drop_tol) continue;
                        if (!pq) pq = moonlab_pauli_sum_mul(adag[p], adag[q], drop_tol * 0.1);
                        moonlab_pauli_sum_t* rs = moonlab_pauli_sum_mul(aop[r], aop[s], drop_tol * 0.1);
                        moonlab_pauli_sum_t* full = (pq && rs) ? moonlab_pauli_sum_mul(pq, rs, drop_tol * 0.1) : NULL;
                        if (full) {
                            for (size_t k = 0; k < full->cap; ++k) {
                                if (full->states[k] == 1u) {
                                    moonlab_pauli_sum_add(H, &full->keys[k], full->coeffs[k] * c);
                                }
                            }
                            moonlab_pauli_sum_free(full);
                        }
                        moonlab_pauli_sum_free(rs);
                    }
                }
                moonlab_pauli_sum_free(pq);
            }
        }
    }

    for (size_t i = 0; i < n; ++i) {
        moonlab_pauli_sum_free(adag[i]);
        moonlab_pauli_sum_free(aop[i]);
    }
    free(adag);
    free(aop);
    return H;
}

moonlab_pauli_sum_t* moonlab_fermion_taper_z2(
    const moonlab_pauli_sum_t* h,
    const int* sector_z_eigs,
    uint64_t* out_tapered_mask,
    size_t* out_num_removed) {
    if (!h) return NULL;
    size_t n = h->num_qubits;
    uint8_t* has_xy = (uint8_t*)calloc(n, 1u);
    if (!has_xy) return NULL;
    for (size_t i = 0; i < h->cap; ++i) {
        if (h->states[i] != 1u || cabs(h->coeffs[i]) < 1e-13) continue;
        for (size_t q = 0; q < n; ++q) {
            moonlab_pauli_op_t op = moonlab_pauli_get(&h->keys[i], q);
            if (op == MOONLAB_P_X || op == MOONLAB_P_Y) has_xy[q] = 1u;
        }
    }

    size_t single_z_removed = 0u;
    for (size_t q = 0; q < n; ++q) {
        if (!has_xy[q]) single_z_removed++;
    }

    /* If no single-qubit Z_q symmetries exist (e.g. Jordan-Wigner Hamiltonians with multi-qubit
     * parity symmetries Z_0 Z_1, Z_2 Z_3), run full GF(2) symplectic Clifford tapering! */
    if (single_z_removed == 0u && n <= 64u) {
        free(has_xy);
        uint64_t hf_mask = 0ULL;
        if (sector_z_eigs) {
            for (size_t q = 0; q < n; ++q) {
                if (sector_z_eigs[q] < 0) hf_mask |= (1ULL << q);
            }
        }
        moonlab_z2_taper_info_t info;
        moonlab_pauli_sum_t* res = moonlab_chem_taper_z2_gf2_clifford(h, hf_mask, NULL, &info);
        if (!res) return NULL;
        uint64_t mask = 0ULL;
        for (size_t j = 0; j < info.num_symmetries; ++j) {
            if (info.tapered_qubit_ids[j] < 64u) mask |= (1ULL << info.tapered_qubit_ids[j]);
        }
        if (out_tapered_mask) *out_tapered_mask = mask;
        if (out_num_removed) *out_num_removed = info.num_symmetries;
        return res;
    }

    size_t* map_q = (size_t*)malloc(n * sizeof(size_t));
    if (!map_q) { free(has_xy); return NULL; }
    size_t kept = 0u;
    uint64_t mask = 0ULL;
    size_t removed = 0u;
    for (size_t q = 0; q < n; ++q) {
        if (has_xy[q]) {
            map_q[q] = kept++;
        } else {
            map_q[q] = (size_t)-1;
            removed++;
            if (q < 64u) mask |= (1ULL << q);
        }
    }
    if (kept == 0u) kept = 1u;

    moonlab_pauli_sum_t* out = moonlab_pauli_sum_create(kept, h->count + 16u);
    if (!out) { free(has_xy); free(map_q); return NULL; }

    for (size_t i = 0; i < h->cap; ++i) {
        if (h->states[i] != 1u || cabs(h->coeffs[i]) < 1e-13) continue;
        moonlab_pauli_str_t nk;
        moonlab_pauli_identity(&nk);
        double sign = 1.0;
        for (size_t q = 0; q < n; ++q) {
            moonlab_pauli_op_t op = moonlab_pauli_get(&h->keys[i], q);
            if (op == MOONLAB_P_I) continue;
            if (map_q[q] != (size_t)-1) {
                moonlab_pauli_set(&nk, map_q[q], op);
            } else if (op == MOONLAB_P_Z) {
                int eig = (sector_z_eigs && sector_z_eigs[q] < 0) ? -1 : 1;
                sign *= (double)eig;
            }
        }
        moonlab_pauli_sum_add(out, &nk, h->coeffs[i] * sign);
    }

    if (out_tapered_mask) *out_tapered_mask = mask;
    if (out_num_removed) *out_num_removed = removed;
    free(has_xy);
    free(map_q);
    return out;
}

int moonlab_eri_double_factorize(size_t n_orb, const double* eri_chemist,
                                 double tol, moonlab_eri_df_t* out) {
    if (n_orb == 0u || !eri_chemist || !out) return -1;
    memset(out, 0, sizeof(*out));
    size_t d = n_orb * n_orb;
    double* M = (double*)malloc(d * d * sizeof(double));
    double* evals = (double*)malloc(d * sizeof(double));
    double* evecs = (double*)malloc(d * d * sizeof(double));
    if (!M || !evals || !evecs) { free(M); free(evals); free(evecs); return -1; }

    for (size_t i = 0; i < d; ++i) {
        for (size_t j = 0; j < d; ++j) {
            M[i * d + j] = 0.5 * (eri_chemist[i * d + j] + eri_chemist[j * d + i]);
        }
    }
    if (fl_dsyev(d, M, evals, evecs) != 0) {
        free(M); free(evals); free(evecs);
        return -1;
    }

    size_t kept = 0u;
    double err_sq = 0.0;
    for (size_t k = 0; k < d; ++k) {
        if (fabs(evals[k]) >= tol) kept++;
        else err_sq += evals[k] * evals[k];
    }
    if (kept == 0u) kept = 1u;

    out->n_orb = n_orb;
    out->rank_L = kept;
    out->eigenvalues = (double*)calloc(kept, sizeof(double));
    out->factors = (double*)calloc(kept * d, sizeof(double));
    if (!out->eigenvalues || !out->factors) {
        free(M); free(evals); free(evecs);
        moonlab_eri_df_free(out);
        return -1;
    }

    size_t idx = 0u;
    size_t inner_rank = 0u;
    double* tmp_mat = (double*)malloc(d * sizeof(double));
    double* tmp_ev = (double*)malloc(n_orb * sizeof(double));
    for (size_t k = 0; k < d && idx < kept; ++k) {
        if (fabs(evals[k]) < tol && kept > 1u) continue;
        out->eigenvalues[idx] = evals[k];
        for (size_t i = 0; i < d; ++i) out->factors[idx * d + i] = evecs[i * d + k];
        if (tmp_mat && tmp_ev) {
            for (size_t p = 0; p < n_orb; ++p) {
                for (size_t q = 0; q < n_orb; ++q) {
                    tmp_mat[p * n_orb + q] = 0.5 * (out->factors[idx * d + p * n_orb + q] +
                                                    out->factors[idx * d + q * n_orb + p]);
                }
            }
            if (fl_dsyev(n_orb, tmp_mat, tmp_ev, NULL) == 0) {
                for (size_t p = 0; p < n_orb; ++p) {
                    if (fabs(tmp_ev[p]) >= tol) inner_rank++;
                }
            }
        }
        idx++;
    }
    out->total_inner_rank = inner_rank;
    out->frobenius_error = sqrt(err_sq);

    free(tmp_mat); free(tmp_ev);
    free(M); free(evals); free(evecs);
    return 0;
}

void moonlab_eri_df_free(moonlab_eri_df_t* df) {
    if (!df) return;
    free(df->eigenvalues);
    free(df->factors);
    memset(df, 0, sizeof(*df));
}

/* Genuine Cholesky + Pivoted-QR ISDF + Least-Squares Core Z Tensor Hypercontraction (THC):
 *   1) Decompose V_{(pq),(rs)} via pivoted Cholesky / symmetric eigen-Cholesky into L_{pq}^gamma.
 *   2) Construct candidate orbital collocation vectors phi_p(g) from Cholesky eigen-orbitals
 *      plus deterministic symmetric pair-spanning grid frames.
 *   3) Select M_THC interpolation pivots X_{p,mu} via Column-Pivoted Householder QR (ISDF)
 *      on the Cholesky-weighted orbital-pair matrix.
 *   4) Solve exact least-squares core Z = K^+ V (K^+)^T via SVD pseudoinverse of K_{(pq),mu} = X_{p,mu} X_{q,mu}! */
int moonlab_eri_thc_compress(size_t n_orb, const double* eri_chemist,
                             size_t target_rank, moonlab_eri_thc_t* out) {
    if (n_orb == 0u || !eri_chemist || !out) return -1;
    memset(out, 0, sizeof(*out));
    size_t d = n_orb * n_orb;
    size_t sym_dim = (n_orb * (n_orb + 1u)) / 2u;

    /* 1) Symmetrize ERI supermatrix V_{(pq),(rs)} and extract Cholesky/eigen factors L_{pq}^gamma */
    double* V = (double*)malloc(d * d * sizeof(double));
    double* evals = (double*)malloc(d * sizeof(double));
    double* evecs = (double*)malloc(d * d * sizeof(double));
    if (!V || !evals || !evecs) { free(V); free(evals); free(evecs); return -1; }
    for (size_t p = 0; p < n_orb; ++p)
    for (size_t q = 0; q < n_orb; ++q)
    for (size_t r = 0; r < n_orb; ++r)
    for (size_t s = 0; s < n_orb; ++s) {
        size_t i1 = p * n_orb + q, i2 = q * n_orb + p;
        size_t j1 = r * n_orb + s, j2 = s * n_orb + r;
        V[i1 * d + j1] = 0.25 * (eri_chemist[i1 * d + j1] + eri_chemist[i2 * d + j1] +
                                 eri_chemist[i1 * d + j2] + eri_chemist[i2 * d + j2]);
    }
    for (size_t i = 0; i < d; ++i) {
        for (size_t j = i + 1u; j < d; ++j) {
            double avg = 0.5 * (V[i * d + j] + V[j * d + i]);
            V[i * d + j] = avg;
            V[j * d + i] = avg;
        }
    }
    if (fl_dsyev(d, V, evals, evecs) != 0) {
        free(V); free(evals); free(evecs);
        return -1;
    }

    size_t n_chol = 0u;
    for (size_t k = 0; k < d; ++k) if (fabs(evals[k]) > 1e-12) n_chol++;
    if (n_chol == 0u) n_chol = 1u;

    double* L = (double*)calloc(d * n_chol, sizeof(double));
    if (!L) { free(V); free(evals); free(evecs); return -1; }
    size_t ci = 0u;
    for (size_t k = d; k-- > 0 && ci < n_chol;) {
        if (fabs(evals[k]) <= 1e-12 && n_chol > 1u) continue;
        double w = sqrt(fabs(evals[k]));
        for (size_t i = 0; i < d; ++i) L[i * n_chol + ci] = w * evecs[i * d + k];
        ci++;
    }

    /* 2) Build rich collocation grid G of orbital vectors phi_p(g) (n_orb x n_grid):
     *    - Canonical basis + pairwise (e_p +- e_q)/sqrt(2) (guarantees full span of Sym^2(R^N))
     *    - Eigenvectors of each Cholesky matrix L^gamma (captures physical orbital density modes)
     *    - Deterministic orthogonal/Gaussian collocation points */
    size_t n_grid_cap = n_orb + n_orb * n_orb + n_chol * n_orb + 4u * sym_dim;
    double* Phi = (double*)calloc(n_orb * n_grid_cap, sizeof(double));
    if (!Phi) { free(L); free(V); free(evals); free(evecs); return -1; }
    size_t n_grid = 0u;

    /* Cholesky eigen-orbitals first */
    double* lmat = (double*)malloc(d * sizeof(double));
    double* lev = (double*)malloc(n_orb * sizeof(double));
    double* lvec = (double*)malloc(d * sizeof(double));
    if (lmat && lev && lvec) {
        for (size_t g = 0; g < n_chol; ++g) {
            for (size_t p = 0; p < n_orb; ++p)
                for (size_t q = 0; q < n_orb; ++q)
                    lmat[p * n_orb + q] = 0.5 * (L[(p * n_orb + q) * n_chol + g] +
                                                 L[(q * n_orb + p) * n_chol + g]);
            if (fl_dsyev(n_orb, lmat, lev, lvec) == 0) {
                for (size_t k = 0; k < n_orb && n_grid < n_grid_cap; ++k) {
                    if (fabs(lev[k]) < 1e-12) continue;
                    for (size_t p = 0; p < n_orb; ++p) Phi[p * n_grid_cap + n_grid] = lvec[p * n_orb + k];
                    n_grid++;
                }
            }
        }
    }
    free(lmat); free(lev); free(lvec);

    /* Basis vectors e_p and symmetric pairs (e_p + e_q)/sqrt(2), (e_p - e_q)/sqrt(2) */
    for (size_t p = 0; p < n_orb && n_grid < n_grid_cap; ++p) {
        Phi[p * n_grid_cap + n_grid] = 1.0;
        n_grid++;
    }
    double inv_s2 = 1.0 / sqrt(2.0);
    for (size_t p = 0; p < n_orb; ++p) {
        for (size_t q = p + 1u; q < n_orb && n_grid + 1u < n_grid_cap; ++q) {
            Phi[p * n_grid_cap + n_grid] = inv_s2;
            Phi[q * n_grid_cap + n_grid] = inv_s2;
            n_grid++;
            Phi[p * n_grid_cap + n_grid] = inv_s2;
            Phi[q * n_grid_cap + n_grid] = -inv_s2;
            n_grid++;
        }
    }
    /* Deterministic seeded collocation grid points */
    uint64_t rng = 0x74C15DF2026ULL;
    size_t extra = 2u * sym_dim;
    for (size_t e = 0; e < extra && n_grid < n_grid_cap; ++e) {
        double nrm = 0.0;
        for (size_t p = 0; p < n_orb; ++p) {
            double v = fl_normal01(&rng);
            Phi[p * n_grid_cap + n_grid] = v;
            nrm += v * v;
        }
        nrm = sqrt(nrm);
        if (nrm > 1e-12) {
            for (size_t p = 0; p < n_orb; ++p) Phi[p * n_grid_cap + n_grid] /= nrm;
            n_grid++;
        }
    }

    /* 3) ISDF Column-Pivoted Householder QR on Cholesky-weighted orbital pair matrix
     *    A_isdf[(pq), g] = (V * P)_{(pq), g} + eps_reg * P_{(pq), g}, where P_{(pq), g} = Phi[p,g]*Phi[q,g]!
     *    Weighting by V ensures QR selects pivots spanning the dominant ERI eigenspace first! */
    size_t M = (target_rank == 0u || target_rank > sym_dim) ? sym_dim : target_rank;
    if (M > n_grid) M = n_grid;
    if (M == 0u) M = 1u;

    double* P_grid = (double*)calloc(d * n_grid, sizeof(double));
    double* A_isdf = (double*)calloc(d * n_grid, sizeof(double));
    size_t* pivots = (size_t*)calloc(n_grid, sizeof(size_t));
    if (!P_grid || !A_isdf || !pivots) {
        free(P_grid); free(A_isdf); free(pivots);
        free(Phi); free(L); free(V); free(evals); free(evecs);
        return -1;
    }
    for (size_t g = 0; g < n_grid; ++g) {
        for (size_t p = 0; p < n_orb; ++p) {
            double xp = Phi[p * n_grid_cap + g];
            for (size_t q = 0; q < n_orb; ++q) {
                P_grid[(p * n_orb + q) * n_grid + g] = xp * Phi[q * n_grid_cap + g];
            }
        }
    }
    /* A_isdf = V * P_grid + 1e-6 * P_grid */
    fl_dgemm(d, n_grid, d, 1.0, V, P_grid, 0.0, A_isdf);
    for (size_t i = 0; i < d * n_grid; ++i) A_isdf[i] += 1e-6 * P_grid[i];

    size_t n_sel = 0u;
    if (fl_pivoted_qr_select(d, n_grid, A_isdf, M, pivots, &n_sel) != 0 || n_sel == 0u) {
        free(P_grid); free(A_isdf); free(pivots);
        free(Phi); free(L); free(V); free(evals); free(evecs);
        return -1;
    }
    M = n_sel;

    /* 4) Assemble X[p, mu] and Khatri-Rao pair basis K[(pq), mu] = X[p,mu] * X[q,mu],
     *    then solve exact least-squares core matrix Z = K^+ * V * (K^+)^T via SVD pseudoinverse! */
    out->n_orb = n_orb;
    out->rank_M = M;
    out->X = (double*)calloc(n_orb * M, sizeof(double));
    out->Z = (double*)calloc(M * M, sizeof(double));
    double* K = (double*)calloc(d * M, sizeof(double));
    double* Kpinv = (double*)calloc(M * d, sizeof(double));
    double* KV = (double*)calloc(M * d, sizeof(double));
    if (!out->X || !out->Z || !K || !Kpinv || !KV) {
        free(K); free(Kpinv); free(KV);
        free(P_grid); free(A_isdf); free(pivots);
        free(Phi); free(L); free(V); free(evals); free(evecs);
        moonlab_eri_thc_free(out);
        return -1;
    }

    for (size_t mu = 0; mu < M; ++mu) {
        size_t g = pivots[mu];
        for (size_t p = 0; p < n_orb; ++p) out->X[p * M + mu] = Phi[p * n_grid_cap + g];
        for (size_t p = 0; p < n_orb; ++p) {
            for (size_t q = 0; q < n_orb; ++q) {
                K[(p * n_orb + q) * M + mu] = out->X[p * M + mu] * out->X[q * M + mu];
            }
        }
    }

    int rc = fl_pinv_svd(d, M, K, 1e-12, Kpinv);
    if (rc == 0) {
        fl_dgemm(M, d, d, 1.0, Kpinv, V, 0.0, KV);
        /* Z = KV * Kpinv^T */
        for (size_t mu = 0; mu < M; ++mu) {
            for (size_t nu = mu; nu < M; ++nu) {
                double s = 0.0;
                for (size_t i = 0; i < d; ++i) s += KV[mu * d + i] * Kpinv[nu * d + i];
                out->Z[mu * M + nu] = s;
                out->Z[nu * M + mu] = s;
            }
        }
        /* Compute exact Frobenius error ||V - K * Z * K^T||_F */
        double* KZ = (double*)calloc(d * M, sizeof(double));
        double* Vrec = (double*)calloc(d * d, sizeof(double));
        if (KZ && Vrec) {
            fl_dgemm(d, M, M, 1.0, K, out->Z, 0.0, KZ);
            for (size_t i = 0; i < d; ++i) {
                for (size_t j = 0; j < d; ++j) {
                    double s = 0.0;
                    for (size_t mu = 0; mu < M; ++mu) s += KZ[i * M + mu] * K[j * M + mu];
                    Vrec[i * d + j] = s;
                }
            }
            double err2 = 0.0;
            for (size_t i = 0; i < d * d; ++i) {
                double diff = V[i] - Vrec[i];
                err2 += diff * diff;
            }
            out->frobenius_error = sqrt(err2);
        }
        free(KZ); free(Vrec);
    }

    free(K); free(Kpinv); free(KV);
    free(P_grid); free(A_isdf); free(pivots);
    free(Phi); free(L); free(V); free(evals); free(evecs);
    return rc;
}

void moonlab_eri_thc_free(moonlab_eri_thc_t* thc) {
    if (!thc) return;
    free(thc->X);
    free(thc->Z);
    memset(thc, 0, sizeof(*thc));
}
