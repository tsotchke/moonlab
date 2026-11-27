/**
 * @file qldpc_gf2_codes.c
 * @brief Bit-packed GF(2) linear algebra and exact algebraic qLDPC code generators
 *        (Bivariate Bicycle, Hypergraph Product, Lifted Product) with verified CSS commutation.
 */

#include "qldpc_internal.h"

#include <stdlib.h>
#include <string.h>

qldpc_gf2_mat_t* qldpc_gf2_create(size_t rows, size_t cols) {
    if (rows == 0u || cols == 0u) return NULL;
    qldpc_gf2_mat_t* M = (qldpc_gf2_mat_t*)calloc(1, sizeof(*M));
    if (!M) return NULL;
    M->rows = rows;
    M->cols = cols;
    M->words_per_row = (cols + 63u) >> 6;
    M->data = (uint64_t*)calloc(rows * M->words_per_row, sizeof(uint64_t));
    if (!M->data) {
        free(M);
        return NULL;
    }
    return M;
}

void qldpc_gf2_free(qldpc_gf2_mat_t* M) {
    if (!M) return;
    free(M->data);
    free(M);
}

qldpc_gf2_mat_t* qldpc_gf2_from_parity(const moonlab_parity_matrix_t* H) {
    if (!H || H->num_checks == 0u || H->num_vars == 0u) return NULL;
    qldpc_gf2_mat_t* M = qldpc_gf2_create(H->num_checks, H->num_vars);
    if (!M) return NULL;
    for (size_t r = 0; r < H->num_checks; ++r) {
        for (size_t k = H->row_ptr[r]; k < H->row_ptr[r + 1u]; ++k) {
            qldpc_gf2_xor_bit(M, r, H->col_idx[k]);
        }
    }
    return M;
}

moonlab_parity_matrix_t* qldpc_parity_from_gf2(const qldpc_gf2_mat_t* M) {
    if (!M || M->rows == 0u || M->cols == 0u) return NULL;
    size_t m = M->rows, n = M->cols;
    size_t nnz = 0u;
    for (size_t r = 0; r < m; ++r) {
        const uint64_t* row = M->data + r * M->words_per_row;
        for (size_t w = 0; w < M->words_per_row; ++w) {
            nnz += (size_t)qldpc_popcount64(row[w]);
        }
    }

    moonlab_parity_matrix_t* H = (moonlab_parity_matrix_t*)calloc(1, sizeof(*H));
    if (!H) return NULL;
    H->num_checks = m;
    H->num_vars = n;
    H->nnz = nnz;
    H->row_ptr = (size_t*)calloc(m + 1u, sizeof(size_t));
    H->col_idx = (size_t*)calloc(nnz + 1u, sizeof(size_t));
    H->col_ptr = (size_t*)calloc(n + 1u, sizeof(size_t));
    H->row_idx = (size_t*)calloc(nnz + 1u, sizeof(size_t));
    size_t* col_counts = (size_t*)calloc(n, sizeof(size_t));
    if (!H->row_ptr || !H->col_idx || !H->col_ptr || !H->row_idx || !col_counts) {
        free(col_counts);
        moonlab_parity_free(H);
        return NULL;
    }

    size_t pos = 0u;
    for (size_t r = 0; r < m; ++r) {
        H->row_ptr[r] = pos;
        const uint64_t* row = M->data + r * M->words_per_row;
        for (size_t w = 0; w < M->words_per_row; ++w) {
            uint64_t word = row[w];
            size_t base = w << 6;
            while (word) {
                uint64_t lsb = word & (~word + 1ULL);
                /* Count trailing zeros portably via popcount(lsb - 1) */
                size_t bit = (size_t)qldpc_popcount64(lsb - 1ULL);
                size_t c = base + bit;
                if (c < n) {
                    H->col_idx[pos++] = c;
                    col_counts[c]++;
                }
                word ^= lsb;
            }
        }
    }
    H->row_ptr[m] = pos;

    size_t cpos = 0u;
    for (size_t c = 0; c < n; ++c) {
        H->col_ptr[c] = cpos;
        cpos += col_counts[c];
        col_counts[c] = H->col_ptr[c];
    }
    H->col_ptr[n] = cpos;

    for (size_t r = 0; r < m; ++r) {
        for (size_t k = H->row_ptr[r]; k < H->row_ptr[r + 1u]; ++k) {
            size_t c = H->col_idx[k];
            H->row_idx[col_counts[c]++] = r;
        }
    }
    free(col_counts);
    return H;
}

int qldpc_gf2_syndrome(const moonlab_parity_matrix_t* H,
                       const uint8_t* error_vec,
                       uint8_t* out_syndrome) {
    if (!H || !error_vec || !out_syndrome) return -1;
    size_t m = H->num_checks;
    size_t n = H->num_vars;
    /* Pack error vector into 64-bit words for fast bit-parallel parity checks */
    size_t nwords = (n + 63u) >> 6;
    uint64_t stack_err[16];
    uint64_t* err_bits = (nwords <= 16u) ? stack_err : (uint64_t*)calloc(nwords, sizeof(uint64_t));
    if (!err_bits) return -1;
    if (nwords <= 16u) memset(stack_err, 0, nwords * sizeof(uint64_t));

    for (size_t j = 0; j < n; ++j) {
        if (error_vec[j] & 1u) {
            err_bits[j >> 6] |= (1ULL << (j & 63u));
        }
    }

    for (size_t r = 0; r < m; ++r) {
        uint32_t parity = 0u;
        for (size_t k = H->row_ptr[r]; k < H->row_ptr[r + 1u]; ++k) {
            size_t c = H->col_idx[k];
            parity ^= (uint32_t)((err_bits[c >> 6] >> (c & 63u)) & 1ULL);
        }
        out_syndrome[r] = (uint8_t)(parity & 1u);
    }

    if (err_bits != stack_err) free(err_bits);
    return 0;
}

size_t qldpc_gf2_rref(qldpc_gf2_mat_t* aug,
                      size_t num_var_cols,
                      size_t* piv_col,
                      uint8_t* is_piv) {
    if (!aug || num_var_cols > aug->cols) return 0u;
    size_t m = aug->rows;
    size_t rank = 0u;
    if (is_piv) memset(is_piv, 0, num_var_cols);

    for (size_t c = 0; c < num_var_cols && rank < m; ++c) {
        size_t w = c >> 6;
        uint64_t mask = 1ULL << (c & 63u);
        size_t pr = m;
        for (size_t r = rank; r < m; ++r) {
            if (aug->data[r * aug->words_per_row + w] & mask) {
                pr = r;
                break;
            }
        }
        if (pr == m) continue;
        qldpc_gf2_row_swap(aug, rank, pr);
        const uint64_t* piv_row = aug->data + rank * aug->words_per_row;
        for (size_t r = 0; r < m; ++r) {
            if (r != rank && (aug->data[r * aug->words_per_row + w] & mask)) {
                uint64_t* dst = aug->data + r * aug->words_per_row;
                for (size_t kw = w; kw < aug->words_per_row; ++kw) {
                    dst[kw] ^= piv_row[kw];
                }
            }
        }
        if (piv_col) piv_col[rank] = c;
        if (is_piv) is_piv[c] = 1u;
        rank++;
    }
    return rank;
}

size_t qldpc_gf2_rank(const moonlab_parity_matrix_t* H) {
    qldpc_gf2_mat_t* M = qldpc_gf2_from_parity(H);
    if (!M) return 0u;
    size_t r = qldpc_gf2_rref(M, M->cols, NULL, NULL);
    qldpc_gf2_free(M);
    return r;
}

bool qldpc_verify_css_commutation(const moonlab_parity_matrix_t* Hx,
                                  const moonlab_parity_matrix_t* Hz) {
    if (!Hx || !Hz || Hx->num_vars != Hz->num_vars) return false;
    qldpc_gf2_mat_t* Mx = qldpc_gf2_from_parity(Hx);
    qldpc_gf2_mat_t* Mz = qldpc_gf2_from_parity(Hz);
    if (!Mx || !Mz) {
        qldpc_gf2_free(Mx);
        qldpc_gf2_free(Mz);
        return false;
    }

    bool commutes = true;
    size_t wpr = Mx->words_per_row;
    for (size_t rx = 0; rx < Mx->rows && commutes; ++rx) {
        const uint64_t* row_x = Mx->data + rx * wpr;
        for (size_t rz = 0; rz < Mz->rows; ++rz) {
            const uint64_t* row_z = Mz->data + rz * wpr;
            uint32_t dot = 0u;
            for (size_t w = 0; w < wpr; ++w) {
                dot += qldpc_popcount64(row_x[w] & row_z[w]);
            }
            if (dot & 1u) {
                commutes = false;
                break;
            }
        }
    }
    qldpc_gf2_free(Mx);
    qldpc_gf2_free(Mz);
    return commutes;
}

/* =========================================================================
 * Algebraic qLDPC Code Generators:
 *   1. Bivariate Bicycle (Bravyi et al. Nature 2024)
 *   2. Hypergraph Product (Tillich-Zemor 2014)
 *   3. Lifted Product (Panteleev-Kalachev 2021)
 * ========================================================================= */

int qldpc_build_bivariate_bicycle(size_t l, size_t m,
                                  const qldpc_bb_term_t* a_terms, size_t n_a,
                                  const qldpc_bb_term_t* b_terms, size_t n_b,
                                  moonlab_parity_matrix_t** out_Hx,
                                  moonlab_parity_matrix_t** out_Hz) {
    if (l == 0u || m == 0u || !a_terms || n_a == 0u || !b_terms || n_b == 0u) return -1;
    size_t nb = l * m;
    size_t n = 2u * nb;

    qldpc_gf2_mat_t* Mx = out_Hx ? qldpc_gf2_create(nb, n) : NULL;
    qldpc_gf2_mat_t* Mz = out_Hz ? qldpc_gf2_create(nb, n) : NULL;
    if ((out_Hx && !Mx) || (out_Hz && !Mz)) {
        qldpc_gf2_free(Mx);
        qldpc_gf2_free(Mz);
        return -1;
    }

    for (size_t ix = 0; ix < l; ++ix) {
        for (size_t iy = 0; iy < m; ++iy) {
            size_t row = ix * m + iy;
            /* H_X = [A | B] */
            if (Mx) {
                for (size_t t = 0; t < n_a; ++t) {
                    size_t col_a = ((ix + a_terms[t].dx) % l) * m + ((iy + a_terms[t].dy) % m);
                    qldpc_gf2_xor_bit(Mx, row, col_a);
                }
                for (size_t t = 0; t < n_b; ++t) {
                    size_t col_b = ((ix + b_terms[t].dx) % l) * m + ((iy + b_terms[t].dy) % m);
                    qldpc_gf2_xor_bit(Mx, row, nb + col_b);
                }
            }
            /* H_Z = [B^T | A^T] where transpose of x^dx y^dy is x^{-dx mod l} y^{-dy mod m} */
            if (Mz) {
                for (size_t t = 0; t < n_b; ++t) {
                    size_t dx_t = (l - (b_terms[t].dx % l)) % l;
                    size_t dy_t = (m - (b_terms[t].dy % m)) % m;
                    size_t col_bt = ((ix + dx_t) % l) * m + ((iy + dy_t) % m);
                    qldpc_gf2_xor_bit(Mz, row, col_bt);
                }
                for (size_t t = 0; t < n_a; ++t) {
                    size_t dx_t = (l - (a_terms[t].dx % l)) % l;
                    size_t dy_t = (m - (a_terms[t].dy % m)) % m;
                    size_t col_at = ((ix + dx_t) % l) * m + ((iy + dy_t) % m);
                    qldpc_gf2_xor_bit(Mz, row, nb + col_at);
                }
            }
        }
    }

    moonlab_parity_matrix_t* Hx = Mx ? qldpc_parity_from_gf2(Mx) : NULL;
    moonlab_parity_matrix_t* Hz = Mz ? qldpc_parity_from_gf2(Mz) : NULL;
    qldpc_gf2_free(Mx);
    qldpc_gf2_free(Mz);
    if ((out_Hx && !Hx) || (out_Hz && !Hz)) {
        moonlab_parity_free(Hx);
        moonlab_parity_free(Hz);
        return -1;
    }
    if (Hx && Hz && !qldpc_verify_css_commutation(Hx, Hz)) {
        moonlab_parity_free(Hx);
        moonlab_parity_free(Hz);
        return -1;
    }
    if (out_Hx) *out_Hx = Hx;
    if (out_Hz) *out_Hz = Hz;
    return 0;
}

int qldpc_parity_bb_72_12_6_css(moonlab_parity_matrix_t** out_Hx,
                                moonlab_parity_matrix_t** out_Hz) {
    /* Bravyi et al. Nature 2024: [[72, 12, 6]], l=6, m=6, A = x^3 + y + y^2, B = y^3 + x + x^2 */
    static const qldpc_bb_term_t A[3] = {{3u, 0u}, {0u, 1u}, {0u, 2u}};
    static const qldpc_bb_term_t B[3] = {{0u, 3u}, {1u, 0u}, {2u, 0u}};
    return qldpc_build_bivariate_bicycle(6u, 6u, A, 3u, B, 3u, out_Hx, out_Hz);
}

int qldpc_parity_bb_144_12_12_css(moonlab_parity_matrix_t** out_Hx,
                                  moonlab_parity_matrix_t** out_Hz) {
    /* Bravyi et al. Nature 2024 Gross code: [[144, 12, 12]], l=12, m=6,
     * A = x^3 + y + y^2, B = y^3 + x + x^2. */
    static const qldpc_bb_term_t A[3] = {{3u, 0u}, {0u, 1u}, {0u, 2u}};
    static const qldpc_bb_term_t B[3] = {{0u, 3u}, {1u, 0u}, {2u, 0u}};
    return qldpc_build_bivariate_bicycle(12u, 6u, A, 3u, B, 3u, out_Hx, out_Hz);
}

int qldpc_build_hypergraph_product(const moonlab_parity_matrix_t* H1,
                                   const moonlab_parity_matrix_t* H2,
                                   moonlab_parity_matrix_t** out_Hx,
                                   moonlab_parity_matrix_t** out_Hz) {
    if (!H1 || !H2 || (!out_Hx && !out_Hz)) return -1;
    size_t r1 = H1->num_checks, n1 = H1->num_vars;
    size_t r2 = H2->num_checks, n2 = H2->num_vars;
    size_t left_cols = n1 * n2;
    size_t right_cols = r1 * r2;
    size_t total_vars = left_cols + right_cols;
    size_t rows_x = r1 * n2;
    size_t rows_z = n1 * r2;

    qldpc_gf2_mat_t* Mx = out_Hx ? qldpc_gf2_create(rows_x, total_vars) : NULL;
    qldpc_gf2_mat_t* Mz = out_Hz ? qldpc_gf2_create(rows_z, total_vars) : NULL;
    if ((out_Hx && !Mx) || (out_Hz && !Mz)) {
        qldpc_gf2_free(Mx);
        qldpc_gf2_free(Mz);
        return -1;
    }

    /* H_X = [ H1 (x) I_{n2} | I_{r1} (x) H2^T ] */
    if (Mx) {
        for (size_t i1 = 0; i1 < r1; ++i1) {
            for (size_t k1 = H1->row_ptr[i1]; k1 < H1->row_ptr[i1 + 1u]; ++k1) {
                size_t j1 = H1->col_idx[k1];
                for (size_t j2 = 0; j2 < n2; ++j2) {
                    qldpc_gf2_xor_bit(Mx, i1 * n2 + j2, j1 * n2 + j2);
                }
            }
        }
        for (size_t i1 = 0; i1 < r1; ++i1) {
            for (size_t i2 = 0; i2 < r2; ++i2) {
                for (size_t k2 = H2->row_ptr[i2]; k2 < H2->row_ptr[i2 + 1u]; ++k2) {
                    size_t j2 = H2->col_idx[k2];
                    qldpc_gf2_xor_bit(Mx, i1 * n2 + j2, left_cols + i1 * r2 + i2);
                }
            }
        }
    }

    /* H_Z = [ I_{n1} (x) H2 | H1^T (x) I_{r2} ] */
    if (Mz) {
        for (size_t j1 = 0; j1 < n1; ++j1) {
            for (size_t i2 = 0; i2 < r2; ++i2) {
                for (size_t k2 = H2->row_ptr[i2]; k2 < H2->row_ptr[i2 + 1u]; ++k2) {
                    size_t j2 = H2->col_idx[k2];
                    qldpc_gf2_xor_bit(Mz, j1 * r2 + i2, j1 * n2 + j2);
                }
            }
        }
        for (size_t i1 = 0; i1 < r1; ++i1) {
            for (size_t k1 = H1->row_ptr[i1]; k1 < H1->row_ptr[i1 + 1u]; ++k1) {
                size_t j1 = H1->col_idx[k1];
                for (size_t i2 = 0; i2 < r2; ++i2) {
                    qldpc_gf2_xor_bit(Mz, j1 * r2 + i2, left_cols + i1 * r2 + i2);
                }
            }
        }
    }

    moonlab_parity_matrix_t* Hx = Mx ? qldpc_parity_from_gf2(Mx) : NULL;
    moonlab_parity_matrix_t* Hz = Mz ? qldpc_parity_from_gf2(Mz) : NULL;
    qldpc_gf2_free(Mx);
    qldpc_gf2_free(Mz);
    if ((out_Hx && !Hx) || (out_Hz && !Hz)) {
        moonlab_parity_free(Hx);
        moonlab_parity_free(Hz);
        return -1;
    }
    if (Hx && Hz && !qldpc_verify_css_commutation(Hx, Hz)) {
        moonlab_parity_free(Hx);
        moonlab_parity_free(Hz);
        return -1;
    }
    if (out_Hx) *out_Hx = Hx;
    if (out_Hz) *out_Hz = Hz;
    return 0;
}

int qldpc_build_lifted_product(size_t lift_L,
                               size_t r_a, size_t c_a, const int* shifts_A,
                               size_t r_b, size_t c_b, const int* shifts_B,
                               moonlab_parity_matrix_t** out_Hx,
                               moonlab_parity_matrix_t** out_Hz) {
    if (lift_L == 0u || r_a == 0u || c_a == 0u || r_b == 0u || c_b == 0u ||
        !shifts_A || !shifts_B || (!out_Hx && !out_Hz)) {
        return -1;
    }
    /* Lifted Product LP(A, B) over commutative ring R = F_2[C_L]:
     *   H_X = [ A (x)_R I_{c_b} | I_{r_a} (x)_R B^* ]
     *   H_Z = [ I_{c_a} (x)_R B | A^* (x)_R I_{r_b} ]
     * where (M^*)_{j,i} = (M_{i,j})^T (circulant shift s -> (-s) mod L).
     * Since R is commutative, A (x) B^T + A (x) B^T = 0 (mod 2) identically! */
    size_t left_blocks = c_a * c_b;
    size_t right_blocks = r_a * r_b;
    size_t total_vars = (left_blocks + right_blocks) * lift_L;
    size_t rows_x = r_a * c_b * lift_L;
    size_t rows_z = c_a * r_b * lift_L;

    qldpc_gf2_mat_t* Mx = out_Hx ? qldpc_gf2_create(rows_x, total_vars) : NULL;
    qldpc_gf2_mat_t* Mz = out_Hz ? qldpc_gf2_create(rows_z, total_vars) : NULL;
    if ((out_Hx && !Mx) || (out_Hz && !Mz)) {
        qldpc_gf2_free(Mx);
        qldpc_gf2_free(Mz);
        return -1;
    }

    if (Mx) {
        /* Left block: A (x)_R I_{c_b} */
        for (size_t ia = 0; ia < r_a; ++ia) {
            for (size_t ja = 0; ja < c_a; ++ja) {
                int sh = shifts_A[ia * c_a + ja];
                if (sh < 0) continue;
                size_t s = (size_t)sh % lift_L;
                for (size_t jb = 0; jb < c_b; ++jb) {
                    size_t row_blk = (ia * c_b + jb) * lift_L;
                    size_t col_blk = (ja * c_b + jb) * lift_L;
                    for (size_t k = 0; k < lift_L; ++k) {
                        qldpc_gf2_xor_bit(Mx, row_blk + k, col_blk + ((k + s) % lift_L));
                    }
                }
            }
        }
        /* Right block: I_{r_a} (x)_R B^* */
        for (size_t ia = 0; ia < r_a; ++ia) {
            for (size_t ib = 0; ib < r_b; ++ib) {
                for (size_t jb = 0; jb < c_b; ++jb) {
                    int sh = shifts_B[ib * c_b + jb];
                    if (sh < 0) continue;
                    size_t s_adj = (lift_L - ((size_t)sh % lift_L)) % lift_L;
                    size_t row_blk = (ia * c_b + jb) * lift_L;
                    size_t col_blk = (left_blocks + ia * r_b + ib) * lift_L;
                    for (size_t k = 0; k < lift_L; ++k) {
                        qldpc_gf2_xor_bit(Mx, row_blk + k, col_blk + ((k + s_adj) % lift_L));
                    }
                }
            }
        }
    }

    if (Mz) {
        /* Left block: I_{c_a} (x)_R B */
        for (size_t ja = 0; ja < c_a; ++ja) {
            for (size_t ib = 0; ib < r_b; ++ib) {
                for (size_t jb = 0; jb < c_b; ++jb) {
                    int sh = shifts_B[ib * c_b + jb];
                    if (sh < 0) continue;
                    size_t s = (size_t)sh % lift_L;
                    size_t row_blk = (ja * r_b + ib) * lift_L;
                    size_t col_blk = (ja * c_b + jb) * lift_L;
                    for (size_t k = 0; k < lift_L; ++k) {
                        qldpc_gf2_xor_bit(Mz, row_blk + k, col_blk + ((k + s) % lift_L));
                    }
                }
            }
        }
        /* Right block: A^* (x)_R I_{r_b} */
        for (size_t ia = 0; ia < r_a; ++ia) {
            for (size_t ja = 0; ja < c_a; ++ja) {
                int sh = shifts_A[ia * c_a + ja];
                if (sh < 0) continue;
                size_t s_adj = (lift_L - ((size_t)sh % lift_L)) % lift_L;
                for (size_t ib = 0; ib < r_b; ++ib) {
                    size_t row_blk = (ja * r_b + ib) * lift_L;
                    size_t col_blk = (left_blocks + ia * r_b + ib) * lift_L;
                    for (size_t k = 0; k < lift_L; ++k) {
                        qldpc_gf2_xor_bit(Mz, row_blk + k, col_blk + ((k + s_adj) % lift_L));
                    }
                }
            }
        }
    }

    moonlab_parity_matrix_t* Hx = Mx ? qldpc_parity_from_gf2(Mx) : NULL;
    moonlab_parity_matrix_t* Hz = Mz ? qldpc_parity_from_gf2(Mz) : NULL;
    qldpc_gf2_free(Mx);
    qldpc_gf2_free(Mz);
    if ((out_Hx && !Hx) || (out_Hz && !Hz)) {
        moonlab_parity_free(Hx);
        moonlab_parity_free(Hz);
        return -1;
    }
    if (Hx && Hz && !qldpc_verify_css_commutation(Hx, Hz)) {
        moonlab_parity_free(Hx);
        moonlab_parity_free(Hz);
        return -1;
    }
    if (out_Hx) *out_Hx = Hx;
    if (out_Hz) *out_Hz = Hz;
    return 0;
}
