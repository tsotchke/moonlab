/**
 * @file fermion_maps.c
 * @brief K1 Exact Fermion-to-Qubit Transformations (JW, Parity, Bravyi-Kitaev),
 *        Z2 Symmetry Tapering, and Low-Rank ERI Compression (DF & THC).
 */

#include "fermion_maps.h"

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
            /* Bravyi-Kitaev Fenwick tree: q_i = xor_{j = i+1-lowbit(i+1) .. i} n_j */
            size_t idx = i + 1u;
            size_t lb = idx & (~idx + 1u);
            size_t start = idx - lb;
            for (size_t j = start; j <= i; ++j) B[i * n + j] = 1u;
        }
    }
    /* Exact GF(2) lower-triangular inversion: B * Binv = I */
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

    /* Parity set P(j) = XOR_{k < j} row_k(Binv), F'(j) = row_j(Binv) \ {j}, U'(j) = col_j(B) \ {j}. */
    moonlab_pauli_str_t p_x, p_y;
    moonlab_pauli_identity(&p_x);
    moonlab_pauli_identity(&p_y);

    /* Update qubits i > j get X on both terms. */
    for (size_t i = orbital_idx + 1u; i < num_spin_orbitals; ++i) {
        if (B[i * num_spin_orbitals + orbital_idx]) {
            moonlab_pauli_set(&p_x, i, MOONLAB_P_X);
            moonlab_pauli_set(&p_y, i, MOONLAB_P_X);
        }
    }
    /* Qubit j gets X on first term and Y on second term. */
    moonlab_pauli_set(&p_x, orbital_idx, MOONLAB_P_X);
    moonlab_pauli_set(&p_y, orbital_idx, MOONLAB_P_Y);

    /* Qubits i < j get Z according to P(j) (first term) and P(j) XOR F'(j) (second term). */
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

    /* One-body terms: sum_{p,q} h1[p,q] a_p^\dagger a_q */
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

    /* Two-body terms: 0.5 * sum_{p,q,r,s} h2[p,q,r,s] a_p^\dagger a_q^\dagger a_r a_s */
    if (h2) {
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = 0; q < n; ++q) {
                if (p == q) continue; /* a_p^\dagger a_p^\dagger = 0 */
                moonlab_pauli_sum_t* pq = NULL;
                for (size_t r = 0; r < n; ++r) {
                    for (size_t s = 0; s < n; ++s) {
                        if (r == s) continue; /* a_r a_r = 0 */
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
    if (kept == 0u) kept = 1u; /* Keep at least 1 trivial qubit for diagonal Hamiltonians */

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

/* Symmetric Jacobi eigensolver for dense real matrix A (dim x dim). */
static void jacobi_sym_eigen(size_t dim, double* A, double* evals, double* evecs) {
    memset(evecs, 0, dim * dim * sizeof(double));
    for (size_t i = 0; i < dim; ++i) evecs[i * dim + i] = 1.0;
    const size_t max_sweeps = 60u;
    for (size_t sw = 0; sw < max_sweeps; ++sw) {
        double off = 0.0;
        for (size_t p = 0; p < dim; ++p) {
            for (size_t q = p + 1u; q < dim; ++q) {
                double a_pq = A[p * dim + q];
                off += a_pq * a_pq;
                if (fabs(a_pq) < 1e-14) continue;
                double a_pp = A[p * dim + p];
                double a_qq = A[q * dim + q];
                double tau = (a_qq - a_pp) / (2.0 * a_pq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                A[p * dim + p] = a_pp - t * a_pq;
                A[q * dim + q] = a_qq + t * a_pq;
                A[p * dim + q] = A[q * dim + p] = 0.0;
                for (size_t r = 0; r < dim; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r * dim + p], arq = A[r * dim + q];
                    A[r * dim + p] = A[p * dim + r] = c * arp - s * arq;
                    A[r * dim + q] = A[q * dim + r] = s * arp + c * arq;
                }
                for (size_t r = 0; r < dim; ++r) {
                    double vrp = evecs[r * dim + p], vrq = evecs[r * dim + q];
                    evecs[r * dim + p] = c * vrp - s * vrq;
                    evecs[r * dim + q] = s * vrp + c * vrq;
                }
            }
        }
        if (off < 1e-24) break;
    }
    for (size_t i = 0; i < dim; ++i) evals[i] = A[i * dim + i];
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

    /* Symmetrize supermatrix M_{(pq),(rs)} = 0.5 * (V_{pqrs} + V_{rspq}). */
    for (size_t i = 0; i < d; ++i) {
        for (size_t j = 0; j < d; ++j) {
            M[i * d + j] = 0.5 * (eri_chemist[i * d + j] + eri_chemist[j * d + i]);
        }
    }
    jacobi_sym_eigen(d, M, evals, evecs);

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
    double* tmp_vec = (double*)malloc(d * sizeof(double));
    for (size_t k = 0; k < d && idx < kept; ++k) {
        if (fabs(evals[k]) < tol && kept > 1u) continue;
        out->eigenvalues[idx] = evals[k];
        for (size_t i = 0; i < d; ++i) {
            out->factors[idx * d + i] = evecs[i * d + k];
        }
        /* Second factorization: diagonalize each symmetric orbital matrix L_t */
        if (tmp_mat && tmp_ev && tmp_vec) {
            for (size_t p = 0; p < n_orb; ++p) {
                for (size_t q = 0; q < n_orb; ++q) {
                    tmp_mat[p * n_orb + q] = 0.5 * (out->factors[idx * d + p * n_orb + q] +
                                                    out->factors[idx * d + q * n_orb + p]);
                }
            }
            jacobi_sym_eigen(n_orb, tmp_mat, tmp_ev, tmp_vec);
            for (size_t p = 0; p < n_orb; ++p) {
                if (fabs(tmp_ev[p]) >= tol) inner_rank++;
            }
        }
        idx++;
    }
    out->total_inner_rank = inner_rank;
    out->frobenius_error = sqrt(err_sq);

    free(tmp_mat); free(tmp_ev); free(tmp_vec);
    free(M); free(evals); free(evecs);
    return 0;
}

void moonlab_eri_df_free(moonlab_eri_df_t* df) {
    if (!df) return;
    free(df->eigenvalues);
    free(df->factors);
    memset(df, 0, sizeof(*df));
}

int moonlab_eri_thc_compress(size_t n_orb, const double* eri_chemist,
                             size_t target_rank, moonlab_eri_thc_t* out) {
    if (n_orb == 0u || !eri_chemist || !out) return -1;
    memset(out, 0, sizeof(*out));
    /* First obtain symmetric Double Factorization, then diagonalize each L_t to form
     * canonical rank-1 orbital outer products X_{p,mu} X_{q,mu} and core matrix Z_{mu,nu}! */
    moonlab_eri_df_t df;
    if (moonlab_eri_double_factorize(n_orb, eri_chemist, 1e-12, &df) != 0) return -1;

    size_t max_m = df.rank_L * n_orb;
    double* cand_vec = (double*)calloc(max_m * n_orb, sizeof(double));
    double* cand_wt = (double*)calloc(max_m, sizeof(double));
    size_t* cand_blk = (size_t*)calloc(max_m, sizeof(size_t));
    if (!cand_vec || !cand_wt || !cand_blk) {
        free(cand_vec); free(cand_wt); free(cand_blk);
        moonlab_eri_df_free(&df);
        return -1;
    }

    size_t n_cand = 0u;
    double* tmp_mat = (double*)malloc(n_orb * n_orb * sizeof(double));
    double* tmp_ev = (double*)malloc(n_orb * sizeof(double));
    double* tmp_vec = (double*)malloc(n_orb * n_orb * sizeof(double));
    for (size_t t = 0; t < df.rank_L; ++t) {
        for (size_t p = 0; p < n_orb; ++p) {
            for (size_t q = 0; q < n_orb; ++q) {
                tmp_mat[p * n_orb + q] = 0.5 * (df.factors[t * n_orb * n_orb + p * n_orb + q] +
                                                df.factors[t * n_orb * n_orb + q * n_orb + p]);
            }
        }
        jacobi_sym_eigen(n_orb, tmp_mat, tmp_ev, tmp_vec);
        for (size_t k = 0; k < n_orb; ++k) {
            if (fabs(tmp_ev[k]) < 1e-12) continue;
            for (size_t p = 0; p < n_orb; ++p) {
                cand_vec[n_cand * n_orb + p] = tmp_vec[p * n_orb + k];
            }
            cand_wt[n_cand] = tmp_ev[k];
            cand_blk[n_cand] = t;
            n_cand++;
        }
    }
    free(tmp_mat); free(tmp_ev); free(tmp_vec);

    /* Select top target_rank components by |lambda_t * ev_k^2| (exact when target_rank >= n_cand). */
    size_t M = (target_rank == 0u || target_rank > n_cand) ? n_cand : target_rank;
    if (M == 0u) M = 1u;
    size_t* order = (size_t*)malloc(n_cand * sizeof(size_t));
    for (size_t i = 0; i < n_cand; ++i) order[i] = i;
    for (size_t i = 0; i < n_cand; ++i) {
        size_t best = i;
        double best_s = fabs(df.eigenvalues[cand_blk[order[i]]]) * cand_wt[order[i]] * cand_wt[order[i]];
        for (size_t j = i + 1u; j < n_cand; ++j) {
            double sc = fabs(df.eigenvalues[cand_blk[order[j]]]) * cand_wt[order[j]] * cand_wt[order[j]];
            if (sc > best_s) { best = j; best_s = sc; }
        }
        size_t tmp = order[i]; order[i] = order[best]; order[best] = tmp;
    }

    out->n_orb = n_orb;
    out->rank_M = M;
    out->X = (double*)calloc(n_orb * M, sizeof(double));
    out->Z = (double*)calloc(M * M, sizeof(double));
    if (!out->X || !out->Z) {
        free(order); free(cand_vec); free(cand_wt); free(cand_blk);
        moonlab_eri_df_free(&df);
        moonlab_eri_thc_free(out);
        return -1;
    }
    for (size_t mu = 0; mu < M && mu < n_cand; ++mu) {
        size_t id = order[mu];
        for (size_t p = 0; p < n_orb; ++p) out->X[p * M + mu] = cand_vec[id * n_orb + p];
    }
    /* Exact block-diagonal core Z_{mu,nu} = delta_{blk(mu), blk(nu)} * lambda_t * w_mu * w_nu */
    for (size_t mu = 0; mu < M && mu < n_cand; ++mu) {
        for (size_t nu = 0; nu < M && nu < n_cand; ++nu) {
            size_t im = order[mu], in = order[nu];
            if (cand_blk[im] == cand_blk[in]) {
                out->Z[mu * M + nu] = df.eigenvalues[cand_blk[im]] * cand_wt[im] * cand_wt[in];
            }
        }
    }

    /* Certify exact Frobenius reconstruction error ||V - V_THC||_F. */
    double err_sq = 0.0;
    size_t d = n_orb * n_orb;
    for (size_t p = 0; p < n_orb; ++p) {
        for (size_t q = 0; q < n_orb; ++q) {
            for (size_t r = 0; r < n_orb; ++r) {
                for (size_t s = 0; s < n_orb; ++s) {
                    double rec = 0.0;
                    for (size_t mu = 0; mu < M; ++mu) {
                        double xpq = out->X[p * M + mu] * out->X[q * M + mu];
                        if (fabs(xpq) < 1e-15) continue;
                        for (size_t nu = 0; nu < M; ++nu) {
                            double zmn = out->Z[mu * M + nu];
                            if (fabs(zmn) < 1e-15) continue;
                            rec += xpq * zmn * out->X[r * M + nu] * out->X[s * M + nu];
                        }
                    }
                    double ref = 0.5 * (eri_chemist[(p * n_orb + q) * d + (r * n_orb + s)] +
                                        eri_chemist[(r * n_orb + s) * d + (p * n_orb + q)]);
                    double diff = ref - rec;
                    err_sq += diff * diff;
                }
            }
        }
    }
    out->frobenius_error = sqrt(err_sq);

    free(order); free(cand_vec); free(cand_wt); free(cand_blk);
    moonlab_eri_df_free(&df);
    return 0;
}

void moonlab_eri_thc_free(moonlab_eri_thc_t* thc) {
    if (!thc) return;
    free(thc->X);
    free(thc->Z);
    memset(thc, 0, sizeof(*thc));
}
