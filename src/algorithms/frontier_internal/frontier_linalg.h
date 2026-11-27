/**
 * @file frontier_linalg.h
 * @brief Internal shared linear algebra, eigensolver, SVD, QR, and PRNG primitives
 *        for Domain Frontiers D2-D10 with BLAS/LAPACK dispatch and portable fallbacks.
 */

#ifndef MOONLAB_FRONTIER_LINALG_H
#define MOONLAB_FRONTIER_LINALG_H

#include "../../applications/moonlab_api.h"

#include <complex.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Portable bit-count & deterministic PRNG helpers */
static inline size_t fl_popcount64(uint64_t x) {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return (size_t)((x * 0x0101010101010101ULL) >> 56);
}

static inline uint64_t fl_splitmix64(uint64_t* state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline double fl_uniform01(uint64_t* state) {
    return (double)(fl_splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

double fl_normal01(uint64_t* state);

/**
 * @brief Real symmetric eigendecomposition A * V = V * diag(evals).
 * @param n      Matrix dimension.
 * @param A_in   Input n x n symmetric matrix (row-major, not modified).
 * @param evals  Output n eigenvalues sorted ascending.
 * @param evecs  Optional output n x n row-major eigenvectors (column k is V[row*n + k]).
 * @return 0 on success, -1 on failure.
 * @stability beta
 */
MOONLAB_API int fl_dsyev(size_t n, const double* A_in, double* evals, double* evecs);

/**
 * @brief Complex Hermitian eigendecomposition H * V = V * diag(evals).
 * @param n      Matrix dimension.
 * @param H_in   Input n x n Hermitian matrix (row-major, not modified).
 * @param evals  Output n real eigenvalues sorted ascending.
 * @param evecs  Optional output n x n row-major complex eigenvectors (column k is V[row*n + k]).
 * @return 0 on success, -1 on failure.
 * @stability beta
 */
MOONLAB_API int fl_zheev(size_t n, const double _Complex* H_in, double* evals, double _Complex* evecs);

/**
 * @brief Thin real SVD: A (m x n) = U (m x k) * diag(S) * Vt (k x n), k = min(m, n),
 *        singular values sorted descending.
 */
int fl_dgesvd(size_t m, size_t n, const double* A_in,
              double* U_out, double* S_out, double* Vt_out);

/**
 * @brief Real matrix multiply C (m x n) = alpha * A (m x k) * B (k x n) + beta * C (row-major).
 */
void fl_dgemm(size_t m, size_t n, size_t k,
              double alpha, const double* A, const double* B,
              double beta, double* C);

/**
 * @brief Solve dense linear system A * x = b (n x n, row-major) via Gaussian elimination
 *        with partial pivoting. Does not overwrite A or b.
 */
int fl_solve_linear(size_t n, const double* A, const double* b, double* x_out);

/**
 * @brief Column-pivoted Householder QR: A * P = Q * R on m x n matrix A (row-major).
 *        Stores chosen column permutation in pivots[0..n-1] ordered by decreasing pivot norm.
 */
int fl_pivoted_qr_select(size_t m, size_t n, const double* A_in,
                         size_t max_pivots, size_t* pivots_out,
                         size_t* num_selected_out);

/**
 * @brief Compute regularized SVD pseudoinverse A^+ (n x m) of real matrix A (m x n).
 *        Singular values below rcond * s_max are zeroed.
 */
int fl_pinv_svd(size_t m, size_t n, const double* A_in, double rcond, double* pinv_out);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_FRONTIER_LINALG_H */
