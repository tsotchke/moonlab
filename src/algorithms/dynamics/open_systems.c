/**
 * @file open_systems.c
 * @brief K3 Unified Open-System Dynamics, Pulse Optimal Control & Quantum Metrology.
 *
 * Upgraded with:
 *   - BLAS-3 / LAPACK acceleration (cblas_zgemm, cblas_zgemv, zheevd_/LAPACKE_zheevd,
 *     economy zgesdd_/LAPACKE_zgesdd with zgesvd_ fallback) + clean scalar fallbacks
 *   - Multi-pole Matsubara and Hu-Xu-Yan [N-1/N] Pade HEOM hierarchy with
 *     optional Ishizaki-Tanimura terminator
 *   - True SVD-compressed MPS/MPO TEMPO process-tensor propagation supporting
 *     arbitrary memory depth K with bounded bond dimension chi
 */

#include "open_systems.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#if defined(__APPLE__)
#  include <Accelerate/Accelerate.h>
#  define MOONLAB_OS_HAVE_BLAS 1
#  define MOONLAB_OS_HAVE_LAPACK 1
#  define MOONLAB_OS_USE_ACCELERATE 1
#elif defined(QSIM_HAS_OPENBLAS) || defined(MOONLAB_HAVE_LAPACKE)
#  include <cblas.h>
#  include <lapacke.h>
#  define MOONLAB_OS_HAVE_BLAS 1
#  define MOONLAB_OS_HAVE_LAPACK 1
#  define MOONLAB_OS_USE_LAPACKE 1
#else
#  define MOONLAB_OS_HAVE_BLAS 0
#  define MOONLAB_OS_HAVE_LAPACK 0
#endif

/* =========================================================================
 * Linear Algebra Primitives (BLAS-3 MatMul, LAPACK Hermitian Eig & Econ SVD)
 * ========================================================================= */

static void mat_mul_rect(size_t m, size_t n, size_t k,
                         const double _Complex* A,
                         const double _Complex* B,
                         double _Complex* C) {
#if MOONLAB_OS_HAVE_BLAS
    const double _Complex one = 1.0, zero = 0.0;
    cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)m, (int)n, (int)k,
                &one,
                A, (int)k,
                B, (int)n,
                &zero,
                C, (int)n);
#else
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double _Complex s = 0.0;
            for (size_t l = 0; l < k; ++l) s += A[i * k + l] * B[l * n + j];
            C[i * n + j] = s;
        }
    }
#endif
}

static void mat_mul(size_t d, const double _Complex* A, const double _Complex* B, double _Complex* C) {
    mat_mul_rect(d, d, d, A, B, C);
}

static void mat_mul_ct_right(size_t m, size_t n, size_t k,
                             const double _Complex* A,
                             const double _Complex* B,
                             double _Complex* C) {
#if MOONLAB_OS_HAVE_BLAS
    const double _Complex one = 1.0, zero = 0.0;
    cblas_zgemm(CblasRowMajor, CblasNoTrans, CblasConjTrans,
                (int)m, (int)n, (int)k,
                &one,
                A, (int)k,
                B, (int)k,
                &zero,
                C, (int)n);
#else
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double _Complex s = 0.0;
            for (size_t l = 0; l < k; ++l) s += A[i * k + l] * conj(B[j * k + l]);
            C[i * n + j] = s;
        }
    }
#endif
}

static void mat_vec(size_t d, const double _Complex* A,
                    const double _Complex* x, double _Complex* y) {
#if MOONLAB_OS_HAVE_BLAS
    const double _Complex one = 1.0, zero = 0.0;
    cblas_zgemv(CblasRowMajor, CblasNoTrans,
                (int)d, (int)d,
                &one, A, (int)d, x, 1, &zero, y, 1);
#else
    for (size_t i = 0; i < d; ++i) {
        double _Complex s = 0.0;
        for (size_t j = 0; j < d; ++j) s += A[i * d + j] * x[j];
        y[i] = s;
    }
#endif
}

static void mat_dag(size_t d, const double _Complex* A, double _Complex* Ad) {
    for (size_t i = 0; i < d; ++i)
        for (size_t j = 0; j < d; ++j) Ad[i * d + j] = conj(A[j * d + i]);
}

/* Fallback Hermitian Jacobi eigensolver (used when LAPACK is unavailable or fails). */
static void herm_jacobi_os(size_t n, double _Complex* A, double* evals, double _Complex* evecs) {
    memset(evecs, 0, n * n * sizeof(double _Complex));
    for (size_t i = 0; i < n; ++i) evecs[i * n + i] = 1.0;
    for (size_t sw = 0; sw < 80u; ++sw) {
        double off = 0.0;
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = p + 1u; q < n; ++q) {
                double _Complex apq = A[p * n + q];
                double mag = cabs(apq);
                off += mag * mag;
                if (mag < 1e-14) continue;
                double app = creal(A[p * n + p]), aqq = creal(A[q * n + q]);
                double _Complex ph = apq / mag;
                double tau = (aqq - app) / (2.0 * mag);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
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
                for (size_t r = 0; r < n; ++r) {
                    double _Complex vrp = evecs[r * n + p], vrq = evecs[r * n + q];
                    evecs[r * n + p] = c * vrp - spc * vrq;
                    evecs[r * n + q] = sp * vrp + c * vrq;
                }
            }
        }
        if (off < 1e-26) break;
    }
    for (size_t i = 0; i < n; ++i) evals[i] = creal(A[i * n + i]);
}

/* LAPACK-accelerated Hermitian eigensolver: A = V diag(evals) V^\dagger.
 * Row-major input A (may be overwritten), row-major output evecs (columns = eigenvectors). */
static void herm_eig_os(size_t n, double _Complex* A, double* evals, double _Complex* evecs) {
    if (n == 0u) return;
    if (n == 1u) {
        evals[0] = creal(A[0]);
        evecs[0] = 1.0 + 0.0 * I;
        return;
    }
#if defined(MOONLAB_OS_USE_ACCELERATE)
    __CLPK_integer N = (__CLPK_integer)n;
    __CLPK_integer info = 0;
    double _Complex* col_a = (double _Complex*)malloc(n * n * sizeof(double _Complex));
    if (col_a) {
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j)
                col_a[j * n + i] = A[i * n + j];

        __CLPK_integer lwork = -1, lrwork = -1, liwork = -1;
        __CLPK_doublecomplex wq;
        double rwq = 0.0;
        __CLPK_integer iwq = 0;
        zheevd_("V", "U", &N, (__CLPK_doublecomplex*)col_a, &N, evals,
                &wq, &lwork, &rwq, &lrwork, &iwq, &liwork, &info);
        if (info == 0) {
            lwork = (__CLPK_integer)wq.r + 1;
            lrwork = (__CLPK_integer)rwq + 1;
            liwork = iwq;
            if (lwork < (int)(2 * n + n * n)) lwork = (__CLPK_integer)(2 * n + n * n);
            if (lrwork < (int)(1 + 5 * n + 2 * n * n)) lrwork = (__CLPK_integer)(1 + 5 * n + 2 * n * n);
            if (liwork < (int)(3 + 5 * n)) liwork = (__CLPK_integer)(3 + 5 * n);
            __CLPK_doublecomplex* work = (__CLPK_doublecomplex*)malloc((size_t)lwork * sizeof(__CLPK_doublecomplex));
            double* rwork = (double*)malloc((size_t)lrwork * sizeof(double));
            __CLPK_integer* iwork = (__CLPK_integer*)malloc((size_t)liwork * sizeof(__CLPK_integer));
            if (work && rwork && iwork) {
                zheevd_("V", "U", &N, (__CLPK_doublecomplex*)col_a, &N, evals,
                        work, &lwork, rwork, &lrwork, iwork, &liwork, &info);
                if (info == 0) {
                    for (size_t i = 0; i < n; ++i)
                        for (size_t j = 0; j < n; ++j)
                            evecs[i * n + j] = col_a[j * n + i];
                    free(work); free(rwork); free(iwork); free(col_a);
                    return;
                }
            }
            free(work); free(rwork); free(iwork);
        }
        free(col_a);
    }
    herm_jacobi_os(n, A, evals, evecs);
#elif defined(MOONLAB_OS_USE_LAPACKE)
    memcpy(evecs, A, n * n * sizeof(double _Complex));
    lapack_int info = LAPACKE_zheevd(LAPACK_ROW_MAJOR, 'V', 'U',
                                     (lapack_int)n,
                                     (lapack_complex_double*)evecs, (lapack_int)n,
                                     evals);
    if (info == 0) return;
    herm_jacobi_os(n, A, evals, evecs);
#else
    herm_jacobi_os(n, A, evals, evecs);
#endif
}

/* Exact exp(-i * dt * H) for Hermitian H via LAPACK/Jacobi eigendecomposition + BLAS-3 gemm. */
static void herm_expm_unitary(size_t d, const double _Complex* H, double dt,
                              double _Complex* U_out, double* evals_out, double _Complex* V_out) {
    double _Complex* Hc = (double _Complex*)malloc(d * d * sizeof(double _Complex));
    double* ev = evals_out ? evals_out : (double*)malloc(d * sizeof(double));
    double _Complex* V = V_out ? V_out : (double _Complex*)malloc(d * d * sizeof(double _Complex));
    double _Complex* Vs = (double _Complex*)malloc(d * d * sizeof(double _Complex));
    if (!Hc || !ev || !V || !Vs) {
        free(Hc);
        if (!evals_out) free(ev);
        if (!V_out) free(V);
        free(Vs);
        return;
    }
    memcpy(Hc, H, d * d * sizeof(double _Complex));
    herm_eig_os(d, Hc, ev, V);
    for (size_t k = 0; k < d; ++k) {
        double _Complex phase = cexp(-I * dt * ev[k]);
        for (size_t i = 0; i < d; ++i) {
            Vs[i * d + k] = V[i * d + k] * phase;
        }
    }
    mat_mul_ct_right(d, d, d, Vs, V, U_out);
    free(Hc);
    free(Vs);
    if (!evals_out) free(ev);
    if (!V_out) free(V);
}

#if !defined(MOONLAB_OS_USE_ACCELERATE) && !defined(MOONLAB_OS_USE_LAPACKE)
/* Complex economy Householder QR for tall matrices (m >= n):
 *   A (m x n, row-major) = Q (m x n, row-major) * R (n x n, col-major).
 * Used to precondition one-sided Jacobi SVD (Drmac-Veselic QR-Jacobi),
 * cutting cost from O(sw * m * n^2) to O(m * n^2 + sw * n^3) and improving
 * orthogonality and reconstruction accuracy to ~1e-15. */
static int os_qr_econ_householder(size_t m, size_t n, const double _Complex* A,
                                  double _Complex* Q_row, double _Complex* R_col) {
    /* Work on column-major copy of A (m x n): col j is at W + j * m */
    double _Complex* W = (double _Complex*)malloc(m * n * sizeof(double _Complex));
    double _Complex* tau = (double _Complex*)calloc(n, sizeof(double _Complex));
    if (!W || !tau) { free(W); free(tau); return -1; }

    for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < n; ++j)
            W[j * m + i] = A[i * n + j];

    for (size_t k = 0; k < n; ++k) {
        double _Complex* col_k = &W[k * m];
        double norm2 = 0.0;
        for (size_t i = k; i < m; ++i) {
            norm2 += creal(col_k[i]) * creal(col_k[i]) + cimag(col_k[i]) * cimag(col_k[i]);
        }
        double norm = sqrt(norm2);
        if (norm <= 1e-300) {
            tau[k] = 0.0;
            continue;
        }
        double _Complex alpha = col_k[k];
        double abs_alpha = cabs(alpha);
        double _Complex phase = (abs_alpha > 1e-300) ? (alpha / abs_alpha) : (1.0 + 0.0 * I);
        double _Complex beta = -phase * norm;
        double _Complex v0 = alpha - beta;
        double v0_abs2 = creal(v0) * creal(v0) + cimag(v0) * cimag(v0);
        if (v0_abs2 <= 1e-300) {
            tau[k] = 0.0;
            continue;
        }
        /* Store normalized Householder vector v (with v[k] = 1 implicit) below diagonal */
        double _Complex inv_v0 = 1.0 / v0;
        double vnorm2 = 1.0;
        for (size_t i = k + 1u; i < m; ++i) {
            col_k[i] *= inv_v0;
            vnorm2 += creal(col_k[i]) * creal(col_k[i]) + cimag(col_k[i]) * cimag(col_k[i]);
        }
        col_k[k] = beta;
        double tau_k = 2.0 / vnorm2;
        tau[k] = tau_k;

        /* Apply H_k = I - tau_k * v * v^H to trailing columns j = k+1 .. n-1 */
        for (size_t j = k + 1u; j < n; ++j) {
            double _Complex* col_j = &W[j * m];
            double _Complex dot = col_j[k];
            for (size_t i = k + 1u; i < m; ++i) {
                dot += conj(col_k[i]) * col_j[i];
            }
            double _Complex scale = tau_k * dot;
            col_j[k] -= scale;
            for (size_t i = k + 1u; i < m; ++i) {
                col_j[i] -= scale * col_k[i];
            }
        }
    }

    /* Extract upper-triangular R (n x n, col-major) */
    memset(R_col, 0, n * n * sizeof(double _Complex));
    for (size_t j = 0; j < n; ++j) {
        for (size_t i = 0; i <= j; ++i) {
            R_col[j * n + i] = W[j * m + i];
        }
    }

    /* Accumulate Q (m x n, col-major) = H_0 H_1 ... H_{n-1} [I_n; 0] */
    double _Complex* Q_col = (double _Complex*)calloc(m * n, sizeof(double _Complex));
    if (!Q_col) { free(W); free(tau); return -1; }
    for (size_t j = 0; j < n; ++j) Q_col[j * m + j] = 1.0;

    for (size_t k = n; k-- > 0;) {
        double tau_k = creal(tau[k]);
        if (tau_k == 0.0) continue;
        const double _Complex* vk = &W[k * m];
        for (size_t j = k; j < n; ++j) {
            double _Complex* qj = &Q_col[j * m];
            double _Complex dot = qj[k];
            for (size_t i = k + 1u; i < m; ++i) {
                dot += conj(vk[i]) * qj[i];
            }
            double _Complex scale = tau_k * dot;
            qj[k] -= scale;
            for (size_t i = k + 1u; i < m; ++i) {
                qj[i] -= scale * vk[i];
            }
        }
    }

    /* Transpose Q_col -> Q_row (m x n, row-major) */
    for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < n; ++j)
            Q_row[i * n + j] = Q_col[j * m + i];

    free(Q_col);
    free(W);
    free(tau);
    return 0;
}

/* Self-contained economy SVD fallback when LAPACK is unavailable.
 * Uses Householder QR preconditioning + column-major one-sided Jacobi SVD. */
static int os_svd_econ_jacobi_tall(size_t m, size_t n, const double _Complex* A,
                                   double _Complex* U_out, double* S_out, double _Complex* Vh_out) {
    /* Assumes m >= n */
    int use_qr = (m > n);
    size_t rows = use_qr ? n : m;
    double _Complex* Q_row = NULL;
    double _Complex* W = (double _Complex*)malloc(rows * n * sizeof(double _Complex)); /* col-major [n cols x rows] */
    double _Complex* V = (double _Complex*)calloc(n * n, sizeof(double _Complex));    /* col-major [n cols x n] */
    if (!W || !V) { free(W); free(V); return -1; }

    if (use_qr) {
        Q_row = (double _Complex*)malloc(m * n * sizeof(double _Complex));
        if (!Q_row || os_qr_econ_householder(m, n, A, Q_row, W) != 0) {
            free(Q_row); free(W); free(V);
            return -1;
        }
    } else {
        for (size_t i = 0; i < rows; ++i)
            for (size_t j = 0; j < n; ++j)
                W[j * rows + i] = A[i * n + j];
    }
    for (size_t i = 0; i < n; ++i) V[i * n + i] = 1.0;

    const double tol = 1e-15;
    for (int sw = 0; sw < 80; ++sw) {
        int rotated = 0;
        for (size_t i = 0; i < n; ++i) {
            double _Complex* wi = &W[i * rows];
            double _Complex* vi = &V[i * n];
            for (size_t j = i + 1u; j < n; ++j) {
                double _Complex* wj = &W[j * rows];
                double a = 0.0, b = 0.0;
                double _Complex c = 0.0;
                for (size_t r = 0; r < rows; ++r) {
                    double _Complex ai = wi[r], aj = wj[r];
                    a += creal(ai) * creal(ai) + cimag(ai) * cimag(ai);
                    b += creal(aj) * creal(aj) + cimag(aj) * cimag(aj);
                    c += conj(ai) * aj;
                }
                double off = cabs(c);
                if (off <= tol * sqrt(a * b) || off <= 1e-300) continue;
                rotated = 1;

                double zeta = (b - a) / (2.0 * off);
                double t = -((zeta >= 0.0) ? 1.0 : -1.0) / (fabs(zeta) + hypot(1.0, zeta));
                double cs = 1.0 / hypot(1.0, t);
                double sn = cs * t;
                double _Complex phase = conj(c) / off;
                double _Complex sn_c = sn * phase;
                double _Complex m_sn_cc = -conj(sn_c);

                for (size_t r = 0; r < rows; ++r) {
                    double _Complex ai = wi[r], aj = wj[r];
                    wi[r] = cs * ai + sn_c * aj;
                    wj[r] = m_sn_cc * ai + cs * aj;
                }
                double _Complex* vj = &V[j * n];
                for (size_t r = 0; r < n; ++r) {
                    double _Complex v_i = vi[r], v_j = vj[r];
                    vi[r] = cs * v_i + sn_c * v_j;
                    vj[r] = m_sn_cc * v_i + cs * v_j;
                }
            }
        }
        if (!rotated) break;
    }

    double max_sig = 0.0;
    for (size_t j = 0; j < n; ++j) {
        const double _Complex* wj = &W[j * rows];
        double n2 = 0.0;
        for (size_t r = 0; r < rows; ++r) {
            n2 += creal(wj[r]) * creal(wj[r]) + cimag(wj[r]) * cimag(wj[r]);
        }
        S_out[j] = sqrt(n2);
        if (S_out[j] > max_sig) max_sig = S_out[j];
    }

    /* Build U_small (rows x n, row-major) with exact zeroing of numerical-zero singular values */
    double _Complex* U_small = use_qr
        ? (double _Complex*)malloc(rows * n * sizeof(double _Complex))
        : U_out;
    if (!U_small) { free(Q_row); free(W); free(V); return -1; }

    double sv_tol = max_sig * 1e-15;
    for (size_t j = 0; j < n; ++j) {
        const double _Complex* wj = &W[j * rows];
        if (S_out[j] > sv_tol && S_out[j] > 1e-300) {
            double inv = 1.0 / S_out[j];
            for (size_t r = 0; r < rows; ++r) U_small[r * n + j] = wj[r] * inv;
        } else {
            S_out[j] = 0.0;
            for (size_t r = 0; r < rows; ++r) U_small[r * n + j] = 0.0;
        }
    }
    /* Complete any zero-singular-value U_small columns via two-pass MGS */
    double _Complex* cand = (double _Complex*)calloc(rows, sizeof(double _Complex));
    if (cand) {
        for (size_t j = 0; j < n; ++j) {
            if (S_out[j] > 0.0) continue;
            for (size_t e = 0; e < rows; ++e) {
                for (size_t r = 0; r < rows; ++r) cand[r] = (r == e) ? 1.0 : 0.0;
                for (int pass = 0; pass < 2; ++pass) {
                    for (size_t c = 0; c < n; ++c) {
                        if (!(S_out[c] > 0.0 || c < j)) continue;
                        double _Complex dot = 0.0;
                        for (size_t r = 0; r < rows; ++r) dot += conj(U_small[r * n + c]) * cand[r];
                        for (size_t r = 0; r < rows; ++r) cand[r] -= dot * U_small[r * n + c];
                    }
                }
                double n2 = 0.0;
                for (size_t r = 0; r < rows; ++r)
                    n2 += creal(cand[r]) * creal(cand[r]) + cimag(cand[r]) * cimag(cand[r]);
                if (n2 > 1e-16) {
                    double inv = 1.0 / sqrt(n2);
                    for (size_t r = 0; r < rows; ++r) U_small[r * n + j] = cand[r] * inv;
                    break;
                }
            }
        }
        free(cand);
    }

    /* Sort singular values descending (note V is col-major: col j is V[j * n + r]) */
    for (size_t i = 0; i + 1u < n; ++i) {
        size_t best = i;
        for (size_t j = i + 1u; j < n; ++j) if (S_out[j] > S_out[best]) best = j;
        if (best != i) {
            double ts = S_out[i]; S_out[i] = S_out[best]; S_out[best] = ts;
            for (size_t r = 0; r < rows; ++r) {
                double _Complex tu = U_small[r * n + i];
                U_small[r * n + i] = U_small[r * n + best];
                U_small[r * n + best] = tu;
            }
            for (size_t r = 0; r < n; ++r) {
                double _Complex tv = V[i * n + r];
                V[i * n + r] = V[best * n + r];
                V[best * n + r] = tv;
            }
        }
    }

    /* Vh_out (n x n, row-major) = V^H: row i, col j is conj(V_col[i * n + j]) */
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j)
            Vh_out[i * n + j] = conj(V[i * n + j]);

    if (use_qr) {
        /* U_out (m x n) = Q_row (m x n) * U_small (n x n) */
        mat_mul_rect(m, n, n, Q_row, U_small, U_out);
        free(U_small);
        free(Q_row);
    }

    free(W);
    free(V);
    return 0;
}
#endif /* !MOONLAB_OS_USE_ACCELERATE && !MOONLAB_OS_USE_LAPACKE */

/* Self-contained economy SVD: A (m x n row-major) = U (m x min_mn) * diag(S) * Vh (min_mn x n).
 * Uses zgesdd_("S") / LAPACKE_zgesdd('S') with automatic zgesvd_("S", "S") fallback,
 * plus one-sided Jacobi fallback when LAPACK is unavailable. */
static int os_svd_econ(size_t m, size_t n, const double _Complex* A,
                       double _Complex* U_out, double* S_out, double _Complex* Vh_out) {
    if (m == 0u || n == 0u || !A || !U_out || !S_out || !Vh_out) return -1;
    size_t min_mn = (m < n) ? m : n;
    size_t max_mn = (m > n) ? m : n;

#if defined(MOONLAB_OS_USE_ACCELERATE)
    double _Complex* a_col = (double _Complex*)malloc(m * n * sizeof(double _Complex));
    double _Complex* u_col = (double _Complex*)malloc(m * min_mn * sizeof(double _Complex));
    double _Complex* vt_col = (double _Complex*)malloc(min_mn * n * sizeof(double _Complex));
    size_t rw1 = 5u * min_mn + 7u;
    size_t rw2 = 2u * max_mn + 2u * min_mn + 1u;
    size_t lrwork = min_mn * (rw1 > rw2 ? rw1 : rw2);
    if (lrwork < 5u * min_mn + 1u) lrwork = 5u * min_mn + 1u;
    double* rwork = (double*)malloc(lrwork * sizeof(double));
    __CLPK_integer* iwork = (__CLPK_integer*)malloc(8u * min_mn * sizeof(__CLPK_integer));
    if (!a_col || !u_col || !vt_col || !rwork || !iwork) {
        free(a_col); free(u_col); free(vt_col); free(rwork); free(iwork);
        return -1;
    }
    for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < n; ++j)
            a_col[j * m + i] = A[i * n + j];

    __CLPK_integer M = (__CLPK_integer)m, N = (__CLPK_integer)n;
    __CLPK_integer lda = M, ldu = M, ldvt = (__CLPK_integer)min_mn;
    __CLPK_integer lwork = -1, info = 0;
    __CLPK_doublecomplex wq;
    zgesdd_("S", &M, &N, (__CLPK_doublecomplex*)a_col, &lda, S_out,
            (__CLPK_doublecomplex*)u_col, &ldu,
            (__CLPK_doublecomplex*)vt_col, &ldvt,
            &wq, &lwork, rwork, iwork, &info);
    lwork = (__CLPK_integer)wq.r + 1;
    if (lwork < 1) lwork = 1;
    __CLPK_doublecomplex* work = (__CLPK_doublecomplex*)malloc((size_t)lwork * sizeof(__CLPK_doublecomplex));
    if (!work) {
        free(a_col); free(u_col); free(vt_col); free(rwork); free(iwork);
        return -1;
    }
    if (info == 0) {
        zgesdd_("S", &M, &N, (__CLPK_doublecomplex*)a_col, &lda, S_out,
                (__CLPK_doublecomplex*)u_col, &ldu,
                (__CLPK_doublecomplex*)vt_col, &ldvt,
                work, &lwork, rwork, iwork, &info);
    }
    if (info != 0) {
        for (size_t i = 0; i < m; ++i)
            for (size_t j = 0; j < n; ++j)
                a_col[j * m + i] = A[i * n + j];
        __CLPK_integer lwork_svd = -1;
        zgesvd_("S", "S", &M, &N, (__CLPK_doublecomplex*)a_col, &lda, S_out,
                (__CLPK_doublecomplex*)u_col, &ldu,
                (__CLPK_doublecomplex*)vt_col, &ldvt,
                &wq, &lwork_svd, rwork, &info);
        lwork_svd = (__CLPK_integer)wq.r + 1;
        if (lwork_svd > lwork) {
            __CLPK_doublecomplex* w2 = (__CLPK_doublecomplex*)realloc(work, (size_t)lwork_svd * sizeof(__CLPK_doublecomplex));
            if (w2) { work = w2; lwork = lwork_svd; }
        }
        zgesvd_("S", "S", &M, &N, (__CLPK_doublecomplex*)a_col, &lda, S_out,
                (__CLPK_doublecomplex*)u_col, &ldu,
                (__CLPK_doublecomplex*)vt_col, &ldvt,
                work, &lwork, rwork, &info);
    }
    if (info == 0) {
        for (size_t i = 0; i < m; ++i)
            for (size_t j = 0; j < min_mn; ++j)
                U_out[i * min_mn + j] = u_col[j * m + i];
        for (size_t i = 0; i < min_mn; ++i)
            for (size_t j = 0; j < n; ++j)
                Vh_out[i * n + j] = vt_col[j * min_mn + i];
    }
    free(work); free(a_col); free(u_col); free(vt_col); free(rwork); free(iwork);
    return (info == 0) ? 0 : -1;
#elif defined(MOONLAB_OS_USE_LAPACKE)
    (void)max_mn;
    double _Complex* a_copy = (double _Complex*)malloc(m * n * sizeof(double _Complex));
    if (!a_copy) return -1;
    memcpy(a_copy, A, m * n * sizeof(double _Complex));
    lapack_int info = LAPACKE_zgesdd(LAPACK_ROW_MAJOR, 'S',
                                     (lapack_int)m, (lapack_int)n,
                                     (lapack_complex_double*)a_copy, (lapack_int)n,
                                     S_out,
                                     (lapack_complex_double*)U_out, (lapack_int)min_mn,
                                     (lapack_complex_double*)Vh_out, (lapack_int)n);
    if (info != 0) {
        memcpy(a_copy, A, m * n * sizeof(double _Complex));
        double* superb = (double*)malloc((min_mn > 1u ? min_mn - 1u : 1u) * sizeof(double));
        if (!superb) { free(a_copy); return -1; }
        info = LAPACKE_zgesvd(LAPACK_ROW_MAJOR, 'S', 'S',
                              (lapack_int)m, (lapack_int)n,
                              (lapack_complex_double*)a_copy, (lapack_int)n,
                              S_out,
                              (lapack_complex_double*)U_out, (lapack_int)min_mn,
                              (lapack_complex_double*)Vh_out, (lapack_int)n,
                              superb);
        free(superb);
    }
    free(a_copy);
    return (info == 0) ? 0 : -1;
#else
    (void)max_mn;
    if (m >= n) {
        return os_svd_econ_jacobi_tall(m, n, A, U_out, S_out, Vh_out);
    } else {
        double _Complex* Ah = (double _Complex*)malloc(n * m * sizeof(double _Complex));
        double _Complex* Uh = (double _Complex*)malloc(n * min_mn * sizeof(double _Complex));
        double _Complex* Vhh = (double _Complex*)malloc(min_mn * m * sizeof(double _Complex));
        if (!Ah || !Uh || !Vhh) { free(Ah); free(Uh); free(Vhh); return -1; }
        for (size_t i = 0; i < m; ++i)
            for (size_t j = 0; j < n; ++j)
                Ah[j * m + i] = conj(A[i * n + j]);
        int rc = os_svd_econ_jacobi_tall(n, m, Ah, Uh, S_out, Vhh);
        if (rc == 0) {
            for (size_t i = 0; i < m; ++i)
                for (size_t j = 0; j < min_mn; ++j)
                    U_out[i * min_mn + j] = conj(Vhh[j * m + i]);
            for (size_t i = 0; i < min_mn; ++i)
                for (size_t j = 0; j < n; ++j)
                    Vh_out[i * n + j] = conj(Uh[j * min_mn + i]);
        }
        free(Ah); free(Uh); free(Vhh);
        return rc;
    }
#endif
}

static uint64_t os_rng(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double os_uniform(uint64_t* s) {
    return (double)(os_rng(s) >> 11) * (1.0 / 9007199254740992.0);
}

/* =========================================================================
 * 1. GKSL Lindblad Master Equation & MCWF Quantum Jump Unraveling
 * ========================================================================= */

static void lindblad_rhs(size_t d, const double _Complex* H,
                         const double _Complex* const* Lops, size_t nL,
                         const double _Complex* rho, double _Complex* drho,
                         double _Complex* tmp1, double _Complex* tmp2, double _Complex* Ldag) {
    /* -i (H rho - rho H) */
    mat_mul(d, H, rho, tmp1);
    mat_mul(d, rho, H, tmp2);
    for (size_t i = 0; i < d * d; ++i) drho[i] = -I * (tmp1[i] - tmp2[i]);

    for (size_t k = 0; k < nL; ++k) {
        const double _Complex* L = Lops[k];
        mat_dag(d, L, Ldag);
        /* L rho L^\dagger */
        mat_mul(d, L, rho, tmp1);
        mat_mul(d, tmp1, Ldag, tmp2);
        for (size_t i = 0; i < d * d; ++i) drho[i] += tmp2[i];
        /* -0.5 * (L^\dagger L rho + rho L^\dagger L) */
        mat_mul(d, Ldag, L, tmp1);
        mat_mul(d, tmp1, rho, tmp2);
        for (size_t i = 0; i < d * d; ++i) drho[i] -= 0.5 * tmp2[i];
        mat_mul(d, rho, tmp1, tmp2);
        for (size_t i = 0; i < d * d; ++i) drho[i] -= 0.5 * tmp2[i];
    }
}

int moonlab_lindblad_evolve(size_t dim,
                            const double _Complex* H,
                            const double _Complex* const* collapse_ops,
                            size_t num_collapse,
                            const double _Complex* rho_init,
                            double dt, size_t num_steps,
                            double _Complex* rho_out) {
    if (dim == 0u || !H || !rho_init || !rho_out || !isfinite(dt) || dt <= 0.0) return -1;
    if (num_collapse > 0u && !collapse_ops) return -1;
    size_t d2 = dim * dim;
    for (size_t i = 0; i < d2; ++i) {
        if (!isfinite(creal(H[i])) || !isfinite(cimag(H[i])) ||
            !isfinite(creal(rho_init[i])) || !isfinite(cimag(rho_init[i]))) return -1;
    }
    for (size_t c = 0; c < num_collapse; ++c) {
        if (!collapse_ops[c]) return -1;
        for (size_t i = 0; i < d2; ++i) {
            if (!isfinite(creal(collapse_ops[c][i])) || !isfinite(cimag(collapse_ops[c][i]))) return -1;
        }
    }
    double _Complex* rho = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* k1  = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* k2  = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* k3  = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* k4  = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* cur = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* t1  = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* t2  = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* ld  = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    if (!rho || !k1 || !k2 || !k3 || !k4 || !cur || !t1 || !t2 || !ld) {
        free(rho); free(k1); free(k2); free(k3); free(k4); free(cur); free(t1); free(t2); free(ld);
        return -1;
    }
    memcpy(rho, rho_init, d2 * sizeof(double _Complex));

    for (size_t st = 0; st < num_steps; ++st) {
        lindblad_rhs(dim, H, collapse_ops, num_collapse, rho, k1, t1, t2, ld);
        for (size_t i = 0; i < d2; ++i) cur[i] = rho[i] + 0.5 * dt * k1[i];
        lindblad_rhs(dim, H, collapse_ops, num_collapse, cur, k2, t1, t2, ld);
        for (size_t i = 0; i < d2; ++i) cur[i] = rho[i] + 0.5 * dt * k2[i];
        lindblad_rhs(dim, H, collapse_ops, num_collapse, cur, k3, t1, t2, ld);
        for (size_t i = 0; i < d2; ++i) cur[i] = rho[i] + dt * k3[i];
        lindblad_rhs(dim, H, collapse_ops, num_collapse, cur, k4, t1, t2, ld);
        for (size_t i = 0; i < d2; ++i) {
            rho[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        /* Re-symmetrize Hermiticity and preserve exact unit trace */
        double tr = 0.0;
        for (size_t i = 0; i < dim; ++i) {
            tr += creal(rho[i * dim + i]);
            for (size_t j = i + 1u; j < dim; ++j) {
                double _Complex avg = 0.5 * (rho[i * dim + j] + conj(rho[j * dim + i]));
                rho[i * dim + j] = avg;
                rho[j * dim + i] = conj(avg);
            }
        }
        if (fabs(tr) > 1e-15) {
            for (size_t i = 0; i < d2; ++i) rho[i] /= tr;
        }
    }

    memcpy(rho_out, rho, d2 * sizeof(double _Complex));
    free(rho); free(k1); free(k2); free(k3); free(k4); free(cur); free(t1); free(t2); free(ld);
    return 0;
}

int moonlab_mcwf_evolve(size_t dim,
                        const double _Complex* H,
                        const double _Complex* const* collapse_ops,
                        size_t num_collapse,
                        const double _Complex* psi_init,
                        double dt, size_t num_steps,
                        size_t num_trajectories, uint64_t seed,
                        double _Complex* rho_avg_out) {
    if (dim == 0u || !H || !psi_init || !rho_avg_out || num_trajectories == 0u || dt <= 0.0) return -1;
    size_t d2 = dim * dim;
    double _Complex* Heff = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* Ldag = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* LdL  = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    if (!Heff || !Ldag || !LdL) { free(Heff); free(Ldag); free(LdL); return -1; }
    memcpy(Heff, H, d2 * sizeof(double _Complex));
    for (size_t k = 0; k < num_collapse; ++k) {
        mat_dag(dim, collapse_ops[k], Ldag);
        mat_mul(dim, Ldag, collapse_ops[k], LdL);
        for (size_t i = 0; i < d2; ++i) Heff[i] -= 0.5 * I * LdL[i];
    }
    free(Ldag);
    free(LdL);

    memset(rho_avg_out, 0, d2 * sizeof(double _Complex));
    double _Complex* psi = (double _Complex*)malloc(dim * sizeof(double _Complex));
    double _Complex* tmp = (double _Complex*)malloc(dim * sizeof(double _Complex));
    double _Complex* k1  = (double _Complex*)malloc(dim * sizeof(double _Complex));
    double _Complex* k2  = (double _Complex*)malloc(dim * sizeof(double _Complex));
    double* jump_p = (double*)calloc(num_collapse + 1u, sizeof(double));
    if (!psi || !tmp || !k1 || !k2 || !jump_p) {
        free(Heff); free(psi); free(tmp); free(k1); free(k2); free(jump_p);
        return -1;
    }

    uint64_t rng = seed ? seed : 0xA5A5F0F012345678ULL;
    for (size_t tr = 0; tr < num_trajectories; ++tr) {
        memcpy(psi, psi_init, dim * sizeof(double _Complex));
        for (size_t st = 0; st < num_steps; ++st) {
            /* Compute jump probabilities dp_k = dt * <psi| L_k^\dagger L_k |psi> */
            double dp_tot = 0.0;
            for (size_t k = 0; k < num_collapse; ++k) {
                mat_vec(dim, collapse_ops[k], psi, tmp);
                double p_k = 0.0;
                for (size_t i = 0; i < dim; ++i) {
                    p_k += creal(tmp[i]) * creal(tmp[i]) + cimag(tmp[i]) * cimag(tmp[i]);
                }
                jump_p[k] = dt * p_k;
                dp_tot += jump_p[k];
            }
            double u = os_uniform(&rng);
            if (u < dp_tot && num_collapse > 0u) {
                /* Quantum jump! Select channel k with probability dp_k / dp_tot */
                double acc = 0.0;
                size_t chosen = num_collapse - 1u;
                for (size_t k = 0; k < num_collapse; ++k) {
                    acc += jump_p[k];
                    if (u <= acc) { chosen = k; break; }
                }
                mat_vec(dim, collapse_ops[chosen], psi, tmp);
                double nsq = 0.0;
                for (size_t i = 0; i < dim; ++i) {
                    nsq += creal(tmp[i]) * creal(tmp[i]) + cimag(tmp[i]) * cimag(tmp[i]);
                }
                double inv = (nsq > 1e-18) ? (1.0 / sqrt(nsq)) : 1.0;
                for (size_t i = 0; i < dim; ++i) psi[i] = tmp[i] * inv;
            } else {
                /* No-jump non-Hermitian RK2 evolution: d|psi>/dt = -i H_eff |psi> */
                mat_vec(dim, Heff, psi, k1);
                for (size_t i = 0; i < dim; ++i) {
                    k1[i] = -I * k1[i];
                    tmp[i] = psi[i] + 0.5 * dt * k1[i];
                }
                mat_vec(dim, Heff, tmp, k2);
                double nsq = 0.0;
                for (size_t i = 0; i < dim; ++i) {
                    psi[i] += dt * (-I * k2[i]);
                    nsq += creal(psi[i]) * creal(psi[i]) + cimag(psi[i]) * cimag(psi[i]);
                }
                double inv = (nsq > 1e-18) ? (1.0 / sqrt(nsq)) : 1.0;
                for (size_t i = 0; i < dim; ++i) psi[i] *= inv;
            }
        }
        for (size_t i = 0; i < dim; ++i)
            for (size_t j = 0; j < dim; ++j)
                rho_avg_out[i * dim + j] += psi[i] * conj(psi[j]);
    }
    double inv_m = 1.0 / (double)num_trajectories;
    for (size_t i = 0; i < d2; ++i) rho_avg_out[i] *= inv_m;

    free(Heff); free(psi); free(tmp); free(k1); free(k2); free(jump_p);
    return 0;
}

/* =========================================================================
 * 2. Non-Markovian Multi-Pole HEOM (Matsubara & Hu-Xu-Yan [N-1/N] Pade)
 * ========================================================================= */

#define HEOM_MAX_ADOS 100000u

typedef struct heom_hierarchy {
    size_t num_poles;
    size_t tier_depth;
    size_t num_ados;
    uint16_t* multi_idx;  /* num_ados * num_poles, lexicographically sorted */
    int32_t* up_idx;      /* num_ados * num_poles, -1 if |n| == tier_depth */
    int32_t* dn_idx;      /* num_ados * num_poles, -1 if n_k == 0 */
    double* decay_rate;   /* num_ados: sum_k n_k * gamma_k */
} heom_hierarchy_t;

static size_t heom_count_ados(size_t M, size_t L) {
    /* Binomial(L + M, M) with overflow cap */
    size_t k = (M < L) ? M : L;
    size_t n = L + M;
    double prod = 1.0;
    for (size_t i = 1u; i <= k; ++i) {
        prod = prod * (double)(n - k + i) / (double)i;
        if (prod > (double)HEOM_MAX_ADOS + 1.0) return HEOM_MAX_ADOS + 1u;
    }
    return (size_t)llround(prod);
}

static void heom_enum_rec(size_t M, size_t pos, size_t rem,
                          uint16_t* cur, uint16_t* out, size_t* count) {
    if (pos == M) {
        memcpy(&out[(*count) * M], cur, M * sizeof(uint16_t));
        (*count)++;
        return;
    }
    for (size_t v = 0; v <= rem; ++v) {
        cur[pos] = (uint16_t)v;
        heom_enum_rec(M, pos + 1u, rem - v, cur, out, count);
    }
}

static int heom_cmp_idx(const uint16_t* a, const uint16_t* b, size_t M) {
    for (size_t k = 0; k < M; ++k) {
        if (a[k] < b[k]) return -1;
        if (a[k] > b[k]) return 1;
    }
    return 0;
}

static int32_t heom_find_idx(const heom_hierarchy_t* h, const uint16_t* key) {
    size_t lo = 0u, hi = h->num_ados;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        int c = heom_cmp_idx(&h->multi_idx[mid * h->num_poles], key, h->num_poles);
        if (c == 0) return (int32_t)mid;
        if (c < 0) lo = mid + 1u;
        else hi = mid;
    }
    return -1;
}

static void heom_hierarchy_free(heom_hierarchy_t* h) {
    if (!h) return;
    free(h->multi_idx);
    free(h->up_idx);
    free(h->dn_idx);
    free(h->decay_rate);
    memset(h, 0, sizeof(*h));
}

static int heom_hierarchy_build(heom_hierarchy_t* h, size_t M, size_t L, const double* gamma) {
    memset(h, 0, sizeof(*h));
    if (M == 0u || L == 0u) return -1;
    size_t n_ados = heom_count_ados(M, L);
    if (n_ados == 0u || n_ados > HEOM_MAX_ADOS) return -1;

    h->num_poles = M;
    h->tier_depth = L;
    h->num_ados = n_ados;
    h->multi_idx = (uint16_t*)calloc(n_ados * M, sizeof(uint16_t));
    h->up_idx = (int32_t*)malloc(n_ados * M * sizeof(int32_t));
    h->dn_idx = (int32_t*)malloc(n_ados * M * sizeof(int32_t));
    h->decay_rate = (double*)calloc(n_ados, sizeof(double));
    uint16_t* cur = (uint16_t*)calloc(M, sizeof(uint16_t));
    if (!h->multi_idx || !h->up_idx || !h->dn_idx || !h->decay_rate || !cur) {
        free(cur);
        heom_hierarchy_free(h);
        return -1;
    }

    size_t cnt = 0u;
    heom_enum_rec(M, 0u, L, cur, h->multi_idx, &cnt);
    if (cnt != n_ados) {
        free(cur);
        heom_hierarchy_free(h);
        return -1;
    }

    for (size_t a = 0; a < n_ados; ++a) {
        const uint16_t* nv = &h->multi_idx[a * M];
        size_t tier = 0u;
        double rate = 0.0;
        for (size_t k = 0; k < M; ++k) {
            tier += nv[k];
            rate += (double)nv[k] * gamma[k];
        }
        h->decay_rate[a] = rate;
        for (size_t k = 0; k < M; ++k) {
            if (tier < L) {
                memcpy(cur, nv, M * sizeof(uint16_t));
                cur[k] = (uint16_t)(nv[k] + 1u);
                h->up_idx[a * M + k] = heom_find_idx(h, cur);
            } else {
                h->up_idx[a * M + k] = -1;
            }
            if (nv[k] > 0u) {
                memcpy(cur, nv, M * sizeof(uint16_t));
                cur[k] = (uint16_t)(nv[k] - 1u);
                h->dn_idx[a * M + k] = heom_find_idx(h, cur);
            } else {
                h->dn_idx[a * M + k] = -1;
            }
        }
    }

    free(cur);
    return 0;
}

static void heom_multipole_rhs(size_t d, const heom_hierarchy_t* h,
                               const double _Complex* H, const double _Complex* Q,
                               const double* c_re, const double* c_im,
                               double terminator_res,
                               const double _Complex* ados, double _Complex* dados,
                               double _Complex* t1, double _Complex* t2, double _Complex* t3) {
    size_t d2 = d * d;
    size_t M = h->num_poles;
    for (size_t a = 0; a < h->num_ados; ++a) {
        const double _Complex* ra = &ados[a * d2];
        double _Complex* da = &dados[a * d2];
        double rate = h->decay_rate[a];

        /* -i [H, rho_n] - (sum_k n_k gamma_k) * rho_n */
        mat_mul(d, H, ra, t1);
        mat_mul(d, ra, H, t2);
        for (size_t i = 0; i < d2; ++i) {
            da[i] = -I * (t1[i] - t2[i]) - rate * ra[i];
        }

        /* Optional Ishizaki-Tanimura terminator: -terminator_res * [Q, [Q, rho_n]] */
        if (fabs(terminator_res) > 1e-18) {
            mat_mul(d, Q, ra, t1);
            mat_mul(d, ra, Q, t2);
            for (size_t i = 0; i < d2; ++i) t3[i] = t1[i] - t2[i]; /* [Q, rho_n] */
            mat_mul(d, Q, t3, t1);
            mat_mul(d, t3, Q, t2);
            for (size_t i = 0; i < d2; ++i) da[i] -= terminator_res * (t1[i] - t2[i]);
        }

        for (size_t k = 0; k < M; ++k) {
            int32_t up = h->up_idx[a * M + k];
            if (up >= 0) {
                const double _Complex* rhi = &ados[(size_t)up * d2];
                mat_mul(d, Q, rhi, t1);
                mat_mul(d, rhi, Q, t2);
                for (size_t i = 0; i < d2; ++i) da[i] -= I * (t1[i] - t2[i]);
            }
            int32_t dn = h->dn_idx[a * M + k];
            if (dn >= 0) {
                const double _Complex* rlo = &ados[(size_t)dn * d2];
                mat_mul(d, Q, rlo, t1);
                mat_mul(d, rlo, Q, t2);
                double nk = (double)h->multi_idx[a * M + k];
                double cr = c_re[k], ci = c_im[k];
                for (size_t i = 0; i < d2; ++i) {
                    double _Complex comm = t1[i] - t2[i];
                    double _Complex anti = t1[i] + t2[i];
                    da[i] -= I * nk * (cr * comm + I * ci * anti);
                }
            }
        }
    }
}

int moonlab_heom_multipole_evolve(size_t dim,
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
                                  double _Complex* rho_out) {
    if (dim == 0u || !H_sys || !Q_couple || num_poles == 0u || !c_re || !c_im || !gamma ||
        !rho_init || !rho_out || tier_depth == 0u || dt <= 0.0) {
        return -1;
    }

    heom_hierarchy_t h;
    if (heom_hierarchy_build(&h, num_poles, tier_depth, gamma) != 0) return -1;

    size_t d2 = dim * dim;
    size_t ntot = h.num_ados * d2;
    double _Complex* ados = (double _Complex*)calloc(ntot, sizeof(double _Complex));
    double _Complex* k1   = (double _Complex*)calloc(ntot, sizeof(double _Complex));
    double _Complex* k2   = (double _Complex*)calloc(ntot, sizeof(double _Complex));
    double _Complex* k3   = (double _Complex*)calloc(ntot, sizeof(double _Complex));
    double _Complex* k4   = (double _Complex*)calloc(ntot, sizeof(double _Complex));
    double _Complex* cur  = (double _Complex*)calloc(ntot, sizeof(double _Complex));
    double _Complex* t1   = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* t2   = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* t3   = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    if (!ados || !k1 || !k2 || !k3 || !k4 || !cur || !t1 || !t2 || !t3) {
        free(ados); free(k1); free(k2); free(k3); free(k4); free(cur);
        free(t1); free(t2); free(t3);
        heom_hierarchy_free(&h);
        return -1;
    }

    /* ADO index 0 is always the zero multi-index (0, 0, ..., 0) = physical rho(t) */
    memcpy(ados, rho_init, d2 * sizeof(double _Complex));

    for (size_t st = 0; st < num_steps; ++st) {
        heom_multipole_rhs(dim, &h, H_sys, Q_couple, c_re, c_im, terminator_res, ados, k1, t1, t2, t3);
        for (size_t i = 0; i < ntot; ++i) cur[i] = ados[i] + 0.5 * dt * k1[i];
        heom_multipole_rhs(dim, &h, H_sys, Q_couple, c_re, c_im, terminator_res, cur, k2, t1, t2, t3);
        for (size_t i = 0; i < ntot; ++i) cur[i] = ados[i] + 0.5 * dt * k2[i];
        heom_multipole_rhs(dim, &h, H_sys, Q_couple, c_re, c_im, terminator_res, cur, k3, t1, t2, t3);
        for (size_t i = 0; i < ntot; ++i) cur[i] = ados[i] + dt * k3[i];
        heom_multipole_rhs(dim, &h, H_sys, Q_couple, c_re, c_im, terminator_res, cur, k4, t1, t2, t3);
        for (size_t i = 0; i < ntot; ++i) {
            ados[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }

    memcpy(rho_out, ados, d2 * sizeof(double _Complex));
    free(ados); free(k1); free(k2); free(k3); free(k4); free(cur);
    free(t1); free(t2); free(t3);
    heom_hierarchy_free(&h);
    return 0;
}

int moonlab_heom_evolve(size_t dim,
                        const double _Complex* H_sys,
                        const double _Complex* Q_couple,
                        double c_re, double c_im, double gamma,
                        size_t tier_depth,
                        const double _Complex* rho_init,
                        double dt, size_t num_steps,
                        double _Complex* rho_out) {
    return moonlab_heom_multipole_evolve(dim, H_sys, Q_couple, 1u,
                                         &c_re, &c_im, &gamma, 0.0,
                                         tier_depth, rho_init, dt, num_steps, rho_out);
}

/* Compute exact Hu-Xu-Yan [N-1/N] Pade or Matsubara poles for Drude-Lorentz bath:
 *   J(w) = 2 * lambda * gamma_d * w / (w^2 + gamma_d^2) at inverse temp beta.
 * Outputs total_poles = 1 + num_aux_poles entries into out_c_re, out_c_im, out_gamma,
 * and Ishizaki-Tanimura terminator residual into *out_terminator (may be NULL). */
int moonlab_heom_drude_lorentz_poles(double lambda, double gamma_d, double beta,
                                     size_t num_aux_poles, bool use_pade,
                                     double* out_c_re, double* out_c_im,
                                     double* out_gamma, double* out_terminator) {
    if (lambda < 0.0 || gamma_d <= 0.0 || beta <= 0.0 || !out_c_re || !out_c_im || !out_gamma) {
        return -1;
    }

    if (num_aux_poles == 0u) {
        double x = 0.5 * beta * gamma_d;
        double cot_val = (x < 1e-4) ? (1.0 / x - x / 3.0) : (cos(x) / sin(x));
        out_gamma[0] = gamma_d;
        out_c_re[0] = lambda * gamma_d * cot_val;
        out_c_im[0] = -lambda * gamma_d;
        if (out_terminator) {
            double res = (2.0 * lambda) / (beta * gamma_d) - out_c_re[0] / gamma_d;
            *out_terminator = (res > 0.0) ? res : 0.0;
        }
        return 0;
    }

    if (!use_pade) {
        /* Standard Matsubara expansion: nu_k = 2*pi*k / beta */
        double x = 0.5 * beta * gamma_d;
        double cot_val = (x < 1e-4) ? (1.0 / x - x / 3.0) : (cos(x) / sin(x));
        out_gamma[0] = gamma_d;
        out_c_re[0] = lambda * gamma_d * cot_val;
        out_c_im[0] = -lambda * gamma_d;
        double sum_ratio = out_c_re[0] / gamma_d;
        for (size_t k = 1u; k <= num_aux_poles; ++k) {
            double nu_k = 2.0 * M_PI * (double)k / beta;
            out_gamma[k] = nu_k;
            out_c_re[k] = (4.0 * lambda * gamma_d / beta) * (nu_k / (nu_k * nu_k - gamma_d * gamma_d));
            out_c_im[k] = 0.0;
            sum_ratio += out_c_re[k] / nu_k;
        }
        if (out_terminator) {
            double res = (2.0 * lambda) / (beta * gamma_d) - sum_ratio;
            *out_terminator = (res > 0.0) ? res : 0.0;
        }
        return 0;
    }

    /* Hu-Xu-Yan [N-1/N] Pade spectral decomposition (J. Chem. Phys. 133, 101106 (2010)) */
    size_t N = num_aux_poles;
    size_t m1 = 2u * N;
    double _Complex* L1 = (double _Complex*)calloc(m1 * m1, sizeof(double _Complex));
    double* ev1 = (double*)calloc(m1, sizeof(double));
    double _Complex* V1 = (double _Complex*)calloc(m1 * m1, sizeof(double _Complex));
    double* xi = (double*)calloc(N, sizeof(double));
    double* eta = (double*)calloc(N, sizeof(double));
    double* zeta = (N > 1u) ? (double*)calloc(N - 1u, sizeof(double)) : NULL;
    if (!L1 || !ev1 || !V1 || !xi || !eta || (N > 1u && !zeta)) {
        free(L1); free(ev1); free(V1); free(xi); free(eta); free(zeta);
        return -1;
    }

    for (size_t j = 0; j + 1u < m1; ++j) {
        double b_j = (double)(2u * j + 3u);
        double b_n = (double)(2u * j + 5u);
        double off = 1.0 / sqrt(b_j * b_n);
        L1[j * m1 + (j + 1u)] = off;
        L1[(j + 1u) * m1 + j] = off;
    }
    herm_eig_os(m1, L1, ev1, V1);

    /* Extract the N positive eigenvalues -> xi_k = 2 / lambda_k (sorted ascending) */
    size_t pos_cnt = 0u;
    for (size_t i = 0; i < m1 && pos_cnt < N; ++i) {
        if (ev1[i] > 1e-14) xi[pos_cnt++] = 2.0 / ev1[i];
    }
    if (pos_cnt != N) {
        free(L1); free(ev1); free(V1); free(xi); free(eta); free(zeta);
        return -1;
    }
    for (size_t i = 0; i + 1u < N; ++i) {
        for (size_t j = i + 1u; j < N; ++j) {
            if (xi[j] < xi[i]) { double t = xi[i]; xi[i] = xi[j]; xi[j] = t; }
        }
    }

    if (N > 1u) {
        size_t m2 = 2u * N - 1u;
        double _Complex* L2 = (double _Complex*)calloc(m2 * m2, sizeof(double _Complex));
        double* ev2 = (double*)calloc(m2, sizeof(double));
        double _Complex* V2 = (double _Complex*)calloc(m2 * m2, sizeof(double _Complex));
        if (!L2 || !ev2 || !V2) {
            free(L2); free(ev2); free(V2);
            free(L1); free(ev1); free(V1); free(xi); free(eta); free(zeta);
            return -1;
        }
        for (size_t j = 0; j + 1u < m2; ++j) {
            double b_j = (double)(2u * j + 5u);
            double b_n = (double)(2u * j + 7u);
            double off = 1.0 / sqrt(b_j * b_n);
            L2[j * m2 + (j + 1u)] = off;
            L2[(j + 1u) * m2 + j] = off;
        }
        herm_eig_os(m2, L2, ev2, V2);
        size_t zc = 0u;
        for (size_t i = 0; i < m2 && zc < N - 1u; ++i) {
            if (ev2[i] > 1e-14) zeta[zc++] = 2.0 / ev2[i];
        }
        free(L2); free(ev2); free(V2);
        if (zc != N - 1u) {
            free(L1); free(ev1); free(V1); free(xi); free(eta); free(zeta);
            return -1;
        }
    }

    /* Residues eta_k = 0.5 * N * (2N + 3) * prod_j (zeta_j^2 - xi_k^2) / prod_{j!=k} (xi_j^2 - xi_k^2) */
    double pre = 0.5 * (double)N * (double)(2u * N + 3u);
    for (size_t k = 0; k < N; ++k) {
        double xk2 = xi[k] * xi[k];
        double num = pre;
        for (size_t j = 0; j + 1u < N; ++j) num *= (zeta[j] * zeta[j] - xk2);
        double den = 1.0;
        for (size_t j = 0; j < N; ++j) if (j != k) den *= (xi[j] * xi[j] - xk2);
        eta[k] = num / den;
    }

    double x_d = beta * gamma_d;
    double cot_pade = 2.0 / x_d;
    for (size_t k = 0; k < N; ++k) {
        cot_pade += (4.0 * eta[k] * x_d) / (x_d * x_d - xi[k] * xi[k]);
    }
    out_gamma[0] = gamma_d;
    out_c_re[0] = lambda * gamma_d * cot_pade;
    out_c_im[0] = -lambda * gamma_d;

    for (size_t k = 0; k < N; ++k) {
        double gk = xi[k] / beta;
        out_gamma[k + 1u] = gk;
        out_c_re[k + 1u] = (4.0 * lambda * gamma_d * eta[k] / beta) * (gk / (gk * gk - gamma_d * gamma_d));
        out_c_im[k + 1u] = 0.0;
    }
    if (out_terminator) *out_terminator = 0.0; /* [N-1/N] Pade static susceptibility is exact */

    free(L1); free(ev1); free(V1); free(xi); free(eta); free(zeta);
    return 0;
}

int moonlab_heom_drude_lorentz_evolve(size_t dim,
                                      const double _Complex* H_sys,
                                      const double _Complex* Q_couple,
                                      double lambda, double gamma_d, double beta,
                                      size_t num_aux_poles, bool use_pade,
                                      size_t tier_depth,
                                      const double _Complex* rho_init,
                                      double dt, size_t num_steps,
                                      double _Complex* rho_out) {
    size_t M = 1u + num_aux_poles;
    double* c_re = (double*)calloc(M, sizeof(double));
    double* c_im = (double*)calloc(M, sizeof(double));
    double* gam  = (double*)calloc(M, sizeof(double));
    double term = 0.0;
    if (!c_re || !c_im || !gam) {
        free(c_re); free(c_im); free(gam);
        return -1;
    }
    int rc = moonlab_heom_drude_lorentz_poles(lambda, gamma_d, beta, num_aux_poles,
                                              use_pade, c_re, c_im, gam, &term);
    if (rc == 0) {
        rc = moonlab_heom_multipole_evolve(dim, H_sys, Q_couple, M,
                                           c_re, c_im, gam, term,
                                           tier_depth, rho_init, dt, num_steps, rho_out);
    }
    free(c_re); free(c_im); free(gam);
    return rc;
}

/* =========================================================================
 * 2b. True SVD-Compressed MPS/MPO TEMPO Process Tensor
 * ========================================================================= */

/* Ohmic bath correlation C(tau) = int_0^inf dw [2*alpha*w*exp(-w/wc)] [coth(beta*w/2)*cos(w*tau) - i*sin(w*tau)]
 * via composite midpoint quadrature. */
static double _Complex ohmic_corr(double alpha, double w_c, double beta, double tau) {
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

typedef struct tempo_mps_site {
    size_t dl;
    size_t dr;
    double _Complex* data; /* row-major [dl, 4, dr] */
} tempo_mps_site_t;

static void tempo_mps_free(tempo_mps_site_t* sites, size_t len) {
    if (!sites) return;
    for (size_t i = 0; i < len; ++i) free(sites[i].data);
    free(sites);
}

/* Compress an L-site MPS (physical dim 4) via Left-to-Right orthogonalization
 * followed by globally optimal Right-to-Left truncated economy SVD. */
static int tempo_mps_compress(tempo_mps_site_t* sites, size_t len,
                              size_t max_bond_dim, double svd_tol,
                              size_t* max_chi_used) {
    if (len < 2u) return 0;

    /* Sweep 1: Left-to-Right orthogonalization */
    for (size_t j = 0; j + 1u < len; ++j) {
        size_t m = sites[j].dl * 4u;
        size_t n = sites[j].dr;
        size_t min_mn = (m < n) ? m : n;
        size_t next_cols = 4u * sites[j + 1u].dr;

#if !defined(MOONLAB_OS_USE_ACCELERATE) && !defined(MOONLAB_OS_USE_LAPACKE)
        /* Exact Householder QR left-canonicalization (O(m*n^2), avoids costly Jacobi SVD on Sweep 1) */
        size_t r = min_mn;
        double _Complex* new_cur = (double _Complex*)calloc(m * r, sizeof(double _Complex));
        double _Complex* R = (double _Complex*)malloc(r * n * sizeof(double _Complex));
        double _Complex* new_nxt = (double _Complex*)malloc(r * next_cols * sizeof(double _Complex));
        if (!new_cur || !R || !new_nxt) {
            free(new_cur); free(R); free(new_nxt);
            return -1;
        }
        if (m >= n) {
            double _Complex* R_col = (double _Complex*)malloc(n * n * sizeof(double _Complex));
            if (!R_col || os_qr_econ_householder(m, n, sites[j].data, new_cur, R_col) != 0) {
                free(R_col); free(new_cur); free(R); free(new_nxt);
                return -1;
            }
            for (size_t i = 0; i < n; ++i)
                for (size_t c = 0; c < n; ++c)
                    R[i * n + c] = R_col[c * n + i];
            free(R_col);
        } else {
            /* m < n: Q = I_m (already left-isometric), R = sites[j].data (m x n) */
            for (size_t i = 0; i < m; ++i) new_cur[i * m + i] = 1.0;
            memcpy(R, sites[j].data, m * n * sizeof(double _Complex));
        }
        mat_mul_rect(r, next_cols, n, R, sites[j + 1u].data, new_nxt);
        free(sites[j].data);
        sites[j].data = new_cur;
        sites[j].dr = r;
        free(sites[j + 1u].data);
        sites[j + 1u].data = new_nxt;
        sites[j + 1u].dl = r;
        free(R);
#else
        double _Complex* U = (double _Complex*)malloc(m * min_mn * sizeof(double _Complex));
        double* S = (double*)malloc(min_mn * sizeof(double));
        double _Complex* Vh = (double _Complex*)malloc(min_mn * n * sizeof(double _Complex));
        if (!U || !S || !Vh) { free(U); free(S); free(Vh); return -1; }

        if (os_svd_econ(m, n, sites[j].data, U, S, Vh) != 0) {
            free(U); free(S); free(Vh);
            return -1;
        }

        size_t r = min_mn;
        double s0 = S[0];
        if (s0 > 0.0) {
            while (r > 1u && S[r - 1u] < 1e-14 * s0) r--;
        } else {
            r = 1u;
        }

        /* New sites[j] = U[:, :r] (m x r) */
        double _Complex* new_cur = (double _Complex*)malloc(m * r * sizeof(double _Complex));
        /* R = diag(S[:r]) * Vh[:r, :] (r x n) */
        double _Complex* R = (double _Complex*)malloc(r * n * sizeof(double _Complex));
        double _Complex* new_nxt = (double _Complex*)malloc(r * next_cols * sizeof(double _Complex));
        if (!new_cur || !R || !new_nxt) {
            free(U); free(S); free(Vh); free(new_cur); free(R); free(new_nxt);
            return -1;
        }

        for (size_t i = 0; i < m; ++i) {
            memcpy(&new_cur[i * r], &U[i * min_mn], r * sizeof(double _Complex));
        }
        for (size_t i = 0; i < r; ++i) {
            double si = S[i];
            for (size_t c = 0; c < n; ++c) R[i * n + c] = si * Vh[i * n + c];
        }
        mat_mul_rect(r, next_cols, n, R, sites[j + 1u].data, new_nxt);

        free(sites[j].data);
        sites[j].data = new_cur;
        sites[j].dr = r;
        free(sites[j + 1u].data);
        sites[j + 1u].data = new_nxt;
        sites[j + 1u].dl = r;

        free(U); free(S); free(Vh); free(R);
#endif
    }

    /* Sweep 2: Right-to-Left globally optimal SVD truncation */
    for (size_t j = len - 1u; j > 0u; --j) {
        size_t m = sites[j].dl;
        size_t n = 4u * sites[j].dr;
        size_t min_mn = (m < n) ? m : n;

        double _Complex* U = (double _Complex*)malloc(m * min_mn * sizeof(double _Complex));
        double* S = (double*)malloc(min_mn * sizeof(double));
        double _Complex* Vh = (double _Complex*)malloc(min_mn * n * sizeof(double _Complex));
        if (!U || !S || !Vh) { free(U); free(S); free(Vh); return -1; }

        if (os_svd_econ(m, n, sites[j].data, U, S, Vh) != 0) {
            free(U); free(S); free(Vh);
            return -1;
        }

        size_t r = min_mn;
        double s0 = S[0];
        if (s0 > 0.0 && svd_tol > 0.0) {
            while (r > 1u && S[r - 1u] < svd_tol * s0) r--;
        } else if (s0 <= 0.0) {
            r = 1u;
        }
        if (max_bond_dim > 0u && r > max_bond_dim) r = max_bond_dim;
        if (max_chi_used && r > *max_chi_used) *max_chi_used = r;

        /* New sites[j] = Vh[:r, :] (r x n) */
        double _Complex* new_cur = (double _Complex*)malloc(r * n * sizeof(double _Complex));
        /* L = U[:, :r] * diag(S[:r]) (m x r) */
        double _Complex* L = (double _Complex*)malloc(m * r * sizeof(double _Complex));
        size_t prev_rows = sites[j - 1u].dl * 4u;
        double _Complex* new_prv = (double _Complex*)malloc(prev_rows * r * sizeof(double _Complex));
        if (!new_cur || !L || !new_prv) {
            free(U); free(S); free(Vh); free(new_cur); free(L); free(new_prv);
            return -1;
        }

        memcpy(new_cur, Vh, r * n * sizeof(double _Complex));
        for (size_t i = 0; i < m; ++i) {
            for (size_t c = 0; c < r; ++c) L[i * r + c] = U[i * min_mn + c] * S[c];
        }
        mat_mul_rect(prev_rows, r, m, sites[j - 1u].data, L, new_prv);

        free(sites[j].data);
        sites[j].data = new_cur;
        sites[j].dl = r;
        free(sites[j - 1u].data);
        sites[j - 1u].data = new_prv;
        sites[j - 1u].dr = r;

        free(U); free(S); free(Vh); free(L);
    }

    /* Normalize MPS orthogonality center at site 0 to prevent overflow/underflow.
     * Linear scaling cancels identically when rho_out is trace-normalized. */
    size_t n0 = sites[0].dl * 4u * sites[0].dr;
    double nsq = 0.0;
    for (size_t i = 0; i < n0; ++i) {
        nsq += creal(sites[0].data[i]) * creal(sites[0].data[i])
             + cimag(sites[0].data[i]) * cimag(sites[0].data[i]);
    }
    double norm = sqrt(nsq);
    if (norm > 1e-300 && isfinite(norm)) {
        double inv = 1.0 / norm;
        for (size_t i = 0; i < n0; ++i) sites[0].data[i] *= inv;
    }

    return 0;
}

int moonlab_tempo_spin_boson_mps(double eps, double delta,
                                 double alpha, double w_c, double beta,
                                 double dt, size_t num_steps, size_t memory_steps,
                                 size_t max_bond_dim, double svd_cutoff,
                                 const double _Complex rho_init[4],
                                 double _Complex rho_out[4],
                                 size_t* out_max_chi_used) {
    if (!rho_init || !rho_out || !isfinite(eps) || !isfinite(delta) ||
        !isfinite(alpha) || alpha < 0.0 || !isfinite(w_c) || w_c <= 0.0 ||
        !isfinite(beta) || beta <= 0.0 || !isfinite(dt) || dt <= 0.0) return -1;
    for (size_t i = 0; i < 4u; ++i) {
        if (!isfinite(creal(rho_init[i])) || !isfinite(cimag(rho_init[i]))) return -1;
    }
    size_t K = memory_steps ? memory_steps : 1u;
    size_t chi_cap = max_bond_dim ? max_bond_dim : 64u;
    double tol = (svd_cutoff >= 0.0) ? svd_cutoff : 1e-11;

    /* Precompute QUAPI influence coefficients eta_{dk} for arbitrary memory depth K */
    double _Complex* eta = (double _Complex*)calloc(K + 1u, sizeof(double _Complex));
    double _Complex* b_lag = (double _Complex*)calloc((K + 1u) * 16u, sizeof(double _Complex));
    if (!eta || !b_lag) { free(eta); free(b_lag); return -1; }

    for (size_t dk = 0; dk <= memory_steps; ++dk) {
        eta[dk] = dt * dt * ohmic_corr(alpha, w_c, beta, (double)dk * dt);
    }

    static const double q_val[2] = {0.5, -0.5};
    double _Complex b0[4];
    for (size_t a = 0; a < 4u; ++a) {
        double sp = q_val[a >> 1], sm = q_val[a & 1u];
        double dq = sp - sm;
        b0[a] = cexp(-dq * (eta[0] * sp - conj(eta[0]) * sm));
    }
    for (size_t dk = 1u; dk <= K; ++dk) {
        for (size_t a = 0; a < 4u; ++a) {
            double dq = q_val[a >> 1] - q_val[a & 1u];
            for (size_t s = 0; s < 4u; ++s) {
                if (dk <= memory_steps) {
                    double pp = q_val[s >> 1], pm = q_val[s & 1u];
                    b_lag[dk * 16u + a * 4u + s] = cexp(-dq * (eta[dk] * pp - conj(eta[dk]) * pm));
                } else {
                    b_lag[dk * 16u + a * 4u + s] = 1.0 + 0.0 * I;
                }
            }
        }
    }
    free(eta);

    /* System half-step propagator U_half = exp(-i * (dt/2) * H_s) and full Liouville Kfull */
    double _Complex Hs[4] = {0.5 * eps, 0.5 * delta, 0.5 * delta, -0.5 * eps};
    double _Complex Uh[4];
    herm_expm_unitary(2u, Hs, 0.5 * dt, Uh, NULL, NULL);
    double _Complex Kprop[16], Kfull[16];
    for (size_t a = 0; a < 4u; ++a) {
        size_t ap = a >> 1, am = a & 1u;
        for (size_t b = 0; b < 4u; ++b) {
            size_t bp = b >> 1, bm = b & 1u;
            Kprop[a * 4u + b] = Uh[ap * 2u + bp] * conj(Uh[am * 2u + bm]);
        }
    }
    mat_mul(4u, Kprop, Kprop, Kfull);

    /* Initialize 1-site MPS holding rho_init */
    size_t len = 1u;
    tempo_mps_site_t* mps = (tempo_mps_site_t*)calloc(1u, sizeof(tempo_mps_site_t));
    if (!mps) { free(b_lag); return -1; }
    mps[0].dl = 1u;
    mps[0].dr = 1u;
    mps[0].data = (double _Complex*)malloc(4u * sizeof(double _Complex));
    if (!mps[0].data) { tempo_mps_free(mps, 1u); free(b_lag); return -1; }
    memcpy(mps[0].data, rho_init, 4u * sizeof(double _Complex));

    size_t max_chi = 1u;

    for (size_t step = 0; step < num_steps; ++step) {
        if (K == 1u) {
            /* Single-site Markovian/1-step memory exact update */
            double _Complex next_s[4] = {0, 0, 0, 0};
            for (size_t a = 0; a < 4u; ++a) {
                double _Complex acc = 0.0;
                for (size_t s = 0; s < 4u; ++s) {
                    acc += mps[0].data[s] * Kfull[a * 4u + s] * b_lag[1u * 16u + a * 4u + s];
                }
                next_s[a] = b0[a] * acc;
            }
            double nsq = 0.0;
            for (size_t a = 0; a < 4u; ++a) nsq += creal(next_s[a]) * creal(next_s[a]) + cimag(next_s[a]) * cimag(next_s[a]);
            double inv = (nsq > 1e-300) ? (1.0 / sqrt(nsq)) : 1.0;
            for (size_t a = 0; a < 4u; ++a) mps[0].data[a] = next_s[a] * inv;
            continue;
        }

        if (len < K) {
            /* Growing phase: apply TEMPO influence MPO across sites 0..len-1 and append site len */
            size_t new_len = len + 1u;
            tempo_mps_site_t* nxt = (tempo_mps_site_t*)calloc(new_len, sizeof(tempo_mps_site_t));
            if (!nxt) { tempo_mps_free(mps, len); free(b_lag); return -1; }

            /* Site 0 (lag dk = len) */
            {
                size_t dr_old = mps[0].dr;
                nxt[0].dl = 1u;
                nxt[0].dr = dr_old * 4u;
                nxt[0].data = (double _Complex*)calloc(4u * nxt[0].dr, sizeof(double _Complex));
                if (!nxt[0].data) { tempo_mps_free(nxt, new_len); tempo_mps_free(mps, len); free(b_lag); return -1; }
                const double _Complex* bl = &b_lag[len * 16u];
                for (size_t s = 0; s < 4u; ++s) {
                    for (size_t r = 0; r < dr_old; ++r) {
                        double _Complex v = mps[0].data[s * dr_old + r];
                        for (size_t a = 0; a < 4u; ++a) {
                            double _Complex fac = bl[a * 4u + s];
                            if (len == 1u) fac *= Kfull[a * 4u + s];
                            nxt[0].data[s * nxt[0].dr + r * 4u + a] = v * fac;
                        }
                    }
                }
            }

            /* Bulk sites j = 1 .. len - 1 (lag dk = len - j) */
            for (size_t j = 1u; j < len; ++j) {
                size_t dl_old = mps[j].dl;
                size_t dr_old = mps[j].dr;
                size_t dk = len - j;
                nxt[j].dl = dl_old * 4u;
                nxt[j].dr = dr_old * 4u;
                nxt[j].data = (double _Complex*)calloc(nxt[j].dl * 4u * nxt[j].dr, sizeof(double _Complex));
                if (!nxt[j].data) { tempo_mps_free(nxt, new_len); tempo_mps_free(mps, len); free(b_lag); return -1; }
                const double _Complex* bl = &b_lag[dk * 16u];
                for (size_t l = 0; l < dl_old; ++l) {
                    for (size_t s = 0; s < 4u; ++s) {
                        for (size_t r = 0; r < dr_old; ++r) {
                            double _Complex v = mps[j].data[(l * 4u + s) * dr_old + r];
                            for (size_t a = 0; a < 4u; ++a) {
                                double _Complex fac = bl[a * 4u + s];
                                if (j + 1u == len) fac *= Kfull[a * 4u + s];
                                size_t l_new = l * 4u + a;
                                size_t r_new = r * 4u + a;
                                nxt[j].data[(l_new * 4u + s) * nxt[j].dr + r_new] = v * fac;
                            }
                        }
                    }
                }
            }

            /* Appended newest site len: delta_{a, s_new} * b0[s_new] */
            nxt[len].dl = 4u;
            nxt[len].dr = 1u;
            nxt[len].data = (double _Complex*)calloc(16u, sizeof(double _Complex));
            if (!nxt[len].data) { tempo_mps_free(nxt, new_len); tempo_mps_free(mps, len); free(b_lag); return -1; }
            for (size_t a = 0; a < 4u; ++a) nxt[len].data[a * 4u + a] = b0[a];

            tempo_mps_free(mps, len);
            mps = nxt;
            len = new_len;
        } else {
            /* Steady-memory phase (len == K >= 2): marginalize oldest site 0, shift, append site K-1 */
            tempo_mps_site_t* nxt = (tempo_mps_site_t*)calloc(K, sizeof(tempo_mps_site_t));
            size_t dr0 = mps[0].dr;
            double _Complex* V = (double _Complex*)calloc(4u * dr0, sizeof(double _Complex));
            if (!nxt || !V) { free(V); tempo_mps_free(nxt, K); tempo_mps_free(mps, len); free(b_lag); return -1; }

            /* Marginalize site 0 with lag K: V[a, r0] = sum_{s0} mps[0][0, s0, r0] * b_lag[K][a, s0] */
            const double _Complex* bK = &b_lag[K * 16u];
            for (size_t a = 0; a < 4u; ++a) {
                for (size_t r0 = 0; r0 < dr0; ++r0) {
                    double _Complex acc = 0.0;
                    for (size_t s0 = 0; s0 < 4u; ++s0) {
                        acc += mps[0].data[s0 * dr0 + r0] * bK[a * 4u + s0];
                    }
                    V[a * dr0 + r0] = acc;
                }
            }

            /* New site 0 from old site 1 (lag K - 1) contracted with V[a, l] */
            {
                size_t dr1 = mps[1].dr;
                nxt[0].dl = 1u;
                nxt[0].dr = dr1 * 4u;
                nxt[0].data = (double _Complex*)calloc(4u * nxt[0].dr, sizeof(double _Complex));
                double _Complex* VM = (double _Complex*)malloc(4u * 4u * dr1 * sizeof(double _Complex));
                if (!nxt[0].data || !VM) {
                    free(VM); free(V); tempo_mps_free(nxt, K); tempo_mps_free(mps, len); free(b_lag);
                    return -1;
                }
                /* VM[a, (s, r)] = sum_l V[a, l] * mps[1][l, (s, r)] via BLAS-3 gemm */
                mat_mul_rect(4u, 4u * dr1, dr0, V, mps[1].data, VM);
                const double _Complex* bl = &b_lag[(K - 1u) * 16u];
                for (size_t a = 0; a < 4u; ++a) {
                    for (size_t s = 0; s < 4u; ++s) {
                        double _Complex fac = bl[a * 4u + s];
                        if (K == 2u) fac *= Kfull[a * 4u + s];
                        for (size_t r = 0; r < dr1; ++r) {
                            nxt[0].data[s * nxt[0].dr + r * 4u + a] = VM[a * (4u * dr1) + s * dr1 + r] * fac;
                        }
                    }
                }
                free(VM);
            }
            free(V);

            /* Shifted bulk sites j_new = 1 .. K - 2 from old site j_old = j_new + 1 (lag K - j_old) */
            for (size_t j_new = 1u; j_new + 1u < K; ++j_new) {
                size_t j_old = j_new + 1u;
                size_t dl_old = mps[j_old].dl;
                size_t dr_old = mps[j_old].dr;
                size_t dk = K - j_old;
                nxt[j_new].dl = dl_old * 4u;
                nxt[j_new].dr = dr_old * 4u;
                nxt[j_new].data = (double _Complex*)calloc(nxt[j_new].dl * 4u * nxt[j_new].dr, sizeof(double _Complex));
                if (!nxt[j_new].data) { tempo_mps_free(nxt, K); tempo_mps_free(mps, len); free(b_lag); return -1; }
                const double _Complex* bl = &b_lag[dk * 16u];
                for (size_t l = 0; l < dl_old; ++l) {
                    for (size_t s = 0; s < 4u; ++s) {
                        for (size_t r = 0; r < dr_old; ++r) {
                            double _Complex v = mps[j_old].data[(l * 4u + s) * dr_old + r];
                            for (size_t a = 0; a < 4u; ++a) {
                                double _Complex fac = bl[a * 4u + s];
                                if (j_old + 1u == K) fac *= Kfull[a * 4u + s];
                                size_t l_new = l * 4u + a;
                                size_t r_new = r * 4u + a;
                                nxt[j_new].data[(l_new * 4u + s) * nxt[j_new].dr + r_new] = v * fac;
                            }
                        }
                    }
                }
            }

            /* Appended newest site K - 1 */
            nxt[K - 1u].dl = 4u;
            nxt[K - 1u].dr = 1u;
            nxt[K - 1u].data = (double _Complex*)calloc(16u, sizeof(double _Complex));
            if (!nxt[K - 1u].data) { tempo_mps_free(nxt, K); tempo_mps_free(mps, len); free(b_lag); return -1; }
            for (size_t a = 0; a < 4u; ++a) nxt[K - 1u].data[a * 4u + a] = b0[a];

            tempo_mps_free(mps, len);
            mps = nxt;
        }

        if (tempo_mps_compress(mps, len, chi_cap, tol, &max_chi) != 0) {
            tempo_mps_free(mps, len);
            free(b_lag);
            return -1;
        }
    }

    /* Marginalize history sites 0 .. len - 2 in O(K * chi^2) to extract rho_out[0..3] */
    double _Complex* vec = (double _Complex*)malloc(sizeof(double _Complex));
    if (!vec) { tempo_mps_free(mps, len); free(b_lag); return -1; }
    vec[0] = 1.0 + 0.0 * I;
    size_t vlen = 1u;

    for (size_t j = 0; j + 1u < len; ++j) {
        size_t dl = mps[j].dl;
        size_t dr = mps[j].dr;
        double _Complex* vnext = (double _Complex*)calloc(dr, sizeof(double _Complex));
        if (!vnext) { free(vec); tempo_mps_free(mps, len); free(b_lag); return -1; }
        for (size_t l = 0; l < dl; ++l) {
            double _Complex vl = vec[l];
            for (size_t s = 0; s < 4u; ++s) {
                const double _Complex* row = &mps[j].data[(l * 4u + s) * dr];
                for (size_t r = 0; r < dr; ++r) vnext[r] += vl * row[r];
            }
        }
        free(vec);
        vec = vnext;
        vlen = dr;
    }

    memset(rho_out, 0, 4u * sizeof(double _Complex));
    for (size_t l = 0; l < vlen; ++l) {
        double _Complex vl = vec[l];
        for (size_t s = 0; s < 4u; ++s) {
            rho_out[s] += vl * mps[len - 1u].data[l * 4u + s];
        }
    }
    double tr = creal(rho_out[0] + rho_out[3]);
    if (fabs(tr) > 1e-15) {
        for (size_t s = 0; s < 4u; ++s) rho_out[s] /= tr;
    }

    if (out_max_chi_used) *out_max_chi_used = max_chi;
    free(vec);
    tempo_mps_free(mps, len);
    free(b_lag);
    return 0;
}

int moonlab_tempo_spin_boson(double eps, double delta,
                             double alpha, double w_c, double beta,
                             double dt, size_t num_steps, size_t memory_steps,
                             const double _Complex rho_init[4],
                             double _Complex rho_out[4]) {
    return moonlab_tempo_spin_boson_mps(eps, delta, alpha, w_c, beta,
                                        dt, num_steps, memory_steps,
                                        64u, 1e-11, rho_init, rho_out, NULL);
}

/* =========================================================================
 * 3. Pulse Optimal Control: Exact Daleckii-Krein GRAPE & Krotov
 * ========================================================================= */

int moonlab_grape_eval_grad(size_t dim,
                            const double _Complex* H_drift,
                            const double _Complex* const* H_ctrl,
                            size_t num_controls,
                            const double _Complex* U_target,
                            size_t n_slices, double dt,
                            const double* u,
                            double* out_fidelity,
                            double* out_grad) {
    if (dim == 0u || !H_drift || !H_ctrl || !U_target || !u || n_slices == 0u || dt <= 0.0) return -1;
    size_t d2 = dim * dim;
    double _Complex* U_sl = (double _Complex*)malloc(n_slices * d2 * sizeof(double _Complex));
    double _Complex* V_sl = (double _Complex*)malloc(n_slices * d2 * sizeof(double _Complex));
    double* ev_sl = (double*)malloc(n_slices * dim * sizeof(double));
    double _Complex* X_fwd = (double _Complex*)malloc((n_slices + 1u) * d2 * sizeof(double _Complex));
    double _Complex* P_bwd = (double _Complex*)malloc((n_slices + 1u) * d2 * sizeof(double _Complex));
    double _Complex* Htot = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* t1 = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* t2 = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* Vdag = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    if (!U_sl || !V_sl || !ev_sl || !X_fwd || !P_bwd || !Htot || !t1 || !t2 || !Vdag) {
        free(U_sl); free(V_sl); free(ev_sl); free(X_fwd); free(P_bwd);
        free(Htot); free(t1); free(t2); free(Vdag);
        return -1;
    }

    /* Forward pass: X_0 = I, X_{j+1} = U_j * X_j */
    memset(X_fwd, 0, d2 * sizeof(double _Complex));
    for (size_t i = 0; i < dim; ++i) X_fwd[i * dim + i] = 1.0;

    for (size_t j = 0; j < n_slices; ++j) {
        memcpy(Htot, H_drift, d2 * sizeof(double _Complex));
        for (size_t k = 0; k < num_controls; ++k) {
            double ukj = u[k * n_slices + j];
            for (size_t i = 0; i < d2; ++i) Htot[i] += ukj * H_ctrl[k][i];
        }
        herm_expm_unitary(dim, Htot, dt, &U_sl[j * d2], &ev_sl[j * dim], &V_sl[j * d2]);
        mat_mul(dim, &U_sl[j * d2], &X_fwd[j * d2], &X_fwd[(j + 1u) * d2]);
    }

    /* Overlap chi = Tr(U_target^\dagger * X_N), F = |chi|^2 / d^2 */
    const double _Complex* UN = &X_fwd[n_slices * d2];
    double _Complex chi = 0.0;
    for (size_t i = 0; i < dim; ++i)
        for (size_t j = 0; j < dim; ++j)
            chi += conj(U_target[i * dim + j]) * UN[i * dim + j];
    double fid = (creal(chi) * creal(chi) + cimag(chi) * cimag(chi)) / (double)(dim * dim);
    if (out_fidelity) *out_fidelity = fid;

    if (out_grad) {
        /* Backward co-state: P_N = U_target, P_j = U_j^\dagger * P_{j+1} */
        memcpy(&P_bwd[n_slices * d2], U_target, d2 * sizeof(double _Complex));
        for (size_t j = n_slices; j-- > 0;) {
            mat_dag(dim, &U_sl[j * d2], t1);
            mat_mul(dim, t1, &P_bwd[(j + 1u) * d2], &P_bwd[j * d2]);
        }

        /* Exact Daleckii-Krein Frechet gradient at each slice j and control k! */
        double inv_d2 = 2.0 / (double)(dim * dim);
        for (size_t j = 0; j < n_slices; ++j) {
            const double _Complex* V = &V_sl[j * d2];
            const double* ev = &ev_sl[j * dim];
            mat_dag(dim, V, Vdag);
            /* M_j = X_j * P_{j+1}^\dagger -> Tr(P_{j+1}^\dagger * dU_j * X_j) = Tr(dU_j * M_j) */
            mat_mul_ct_right(dim, dim, dim, &X_fwd[j * d2], &P_bwd[(j + 1u) * d2], t2);
            /* Transform t2 into eigenbasis: B = V^\dagger * (X_j P_{j+1}^\dagger) * V */
            mat_mul(dim, Vdag, t2, t1);
            mat_mul(dim, t1, V, Htot); /* Htot now holds B = V^\dagger X_j P_{j+1}^\dagger V */

            for (size_t k = 0; k < num_controls; ++k) {
                /* Hk_eig = V^\dagger H_k V */
                mat_mul(dim, Vdag, H_ctrl[k], t1);
                mat_mul(dim, t1, V, t2);
                /* Exact divided-difference d(exp(-i dt H))/du_k in eigenbasis, contracted with B */
                double _Complex dchi = 0.0;
                for (size_t a = 0; a < dim; ++a) {
                    double _Complex ea = cexp(-I * dt * ev[a]);
                    for (size_t b = 0; b < dim; ++b) {
                        double diff = ev[a] - ev[b];
                        double _Complex dd = (fabs(diff) < 1e-11)
                            ? (-I * dt * ea)
                            : ((ea - cexp(-I * dt * ev[b])) / diff);
                        /* Tr(dU_eig * B) = sum_{a,b} (Hk_eig[a,b] * dd[a,b]) * B[b,a] */
                        dchi += (t2[a * dim + b] * dd) * Htot[b * dim + a];
                    }
                }
                out_grad[k * n_slices + j] = inv_d2 * creal(conj(chi) * dchi);
            }
        }
    }

    free(U_sl); free(V_sl); free(ev_sl); free(X_fwd); free(P_bwd);
    free(Htot); free(t1); free(t2); free(Vdag);
    return 0;
}

int moonlab_grape_optimize(size_t dim,
                           const double _Complex* H_drift,
                           const double _Complex* const* H_ctrl,
                           size_t num_controls,
                           const double _Complex* U_target,
                           size_t n_slices, double dt,
                           size_t max_iters, double lr, double target_fidelity,
                           double* u_inout,
                           moonlab_grape_result_t* out_res) {
    if (!u_inout || num_controls == 0u || n_slices == 0u) return -1;
    size_t nparams = num_controls * n_slices;
    double* grad = (double*)calloc(nparams, sizeof(double));
    double* m = (double*)calloc(nparams, sizeof(double));
    double* v = (double*)calloc(nparams, sizeof(double));
    if (!grad || !m || !v) { free(grad); free(m); free(v); return -1; }

    double fid = 0.0, gnorm = 0.0;
    size_t it = 0u;
    const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
    for (it = 0u; it < max_iters; ++it) {
        if (moonlab_grape_eval_grad(dim, H_drift, H_ctrl, num_controls, U_target,
                                    n_slices, dt, u_inout, &fid, grad) != 0) {
            free(grad); free(m); free(v);
            return -1;
        }
        gnorm = 0.0;
        for (size_t p = 0; p < nparams; ++p) gnorm += grad[p] * grad[p];
        gnorm = sqrt(gnorm);
        if (fid >= target_fidelity) break;
        double b1t = 1.0 - pow(b1, (double)(it + 1u));
        double b2t = 1.0 - pow(b2, (double)(it + 1u));
        for (size_t p = 0; p < nparams; ++p) {
            m[p] = b1 * m[p] + (1.0 - b1) * grad[p];
            v[p] = b2 * v[p] + (1.0 - b2) * grad[p] * grad[p];
            double mh = m[p] / b1t;
            double vh = v[p] / b2t;
            u_inout[p] += lr * mh / (sqrt(vh) + eps);
        }
    }
    if (out_res) {
        out_res->final_fidelity = fid;
        out_res->iterations_used = it;
        out_res->grad_norm = gnorm;
    }
    free(grad); free(m); free(v);
    return 0;
}

int moonlab_krotov_optimize(size_t dim,
                            const double _Complex* H_drift,
                            const double _Complex* const* H_ctrl,
                            size_t num_controls,
                            const double _Complex* psi_init,
                            const double _Complex* psi_target,
                            size_t n_slices, double dt,
                            size_t max_iters, double lambda_a,
                            double* u_inout,
                            double* out_fidelity) {
    if (dim == 0u || !H_drift || !H_ctrl || !psi_init || !psi_target || !u_inout || lambda_a <= 0.0) return -1;
    size_t d2 = dim * dim;
    double _Complex* psi = (double _Complex*)malloc((n_slices + 1u) * dim * sizeof(double _Complex));
    double _Complex* chi = (double _Complex*)malloc((n_slices + 1u) * dim * sizeof(double _Complex));
    double _Complex* Htot = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* U = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* tmpv = (double _Complex*)malloc(dim * sizeof(double _Complex));
    if (!psi || !chi || !Htot || !U || !tmpv) {
        free(psi); free(chi); free(Htot); free(U); free(tmpv);
        return -1;
    }

    double fid = 0.0;
    for (size_t it = 0; it < max_iters; ++it) {
        /* 1) Forward propagate current pulse */
        memcpy(&psi[0], psi_init, dim * sizeof(double _Complex));
        for (size_t j = 0; j < n_slices; ++j) {
            memcpy(Htot, H_drift, d2 * sizeof(double _Complex));
            for (size_t k = 0; k < num_controls; ++k)
                for (size_t i = 0; i < d2; ++i) Htot[i] += u_inout[k * n_slices + j] * H_ctrl[k][i];
            herm_expm_unitary(dim, Htot, dt, U, NULL, NULL);
            mat_vec(dim, U, &psi[j * dim], &psi[(j + 1u) * dim]);
        }
        double _Complex ov = 0.0;
        for (size_t i = 0; i < dim; ++i) ov += conj(psi_target[i]) * psi[n_slices * dim + i];
        fid = creal(ov) * creal(ov) + cimag(ov) * cimag(ov);
        if (fid > 0.9999) break;

        /* 2) Backward co-state |chi_N> = <psi_target|psi_N> * |psi_target> */
        for (size_t i = 0; i < dim; ++i) chi[n_slices * dim + i] = ov * psi_target[i];
        for (size_t j = n_slices; j-- > 0;) {
            memcpy(Htot, H_drift, d2 * sizeof(double _Complex));
            for (size_t k = 0; k < num_controls; ++k)
                for (size_t i = 0; i < d2; ++i) Htot[i] += u_inout[k * n_slices + j] * H_ctrl[k][i];
            herm_expm_unitary(dim, Htot, -dt, U, NULL, NULL); /* U^\dagger = exp(+i dt H) */
            mat_vec(dim, U, &chi[(j + 1u) * dim], &chi[j * dim]);
        }

        /* 3) Sequential Krotov forward sweep updating u_k(t_j) immediately before propagating slice j */
        memcpy(&psi[0], psi_init, dim * sizeof(double _Complex));
        for (size_t j = 0; j < n_slices; ++j) {
            for (size_t k = 0; k < num_controls; ++k) {
                mat_vec(dim, H_ctrl[k], &psi[j * dim], tmpv);
                double _Complex me = 0.0;
                for (size_t r = 0; r < dim; ++r) me += conj(chi[j * dim + r]) * tmpv[r];
                u_inout[k * n_slices + j] += (1.0 / lambda_a) * cimag(me);
            }
            memcpy(Htot, H_drift, d2 * sizeof(double _Complex));
            for (size_t k = 0; k < num_controls; ++k)
                for (size_t i = 0; i < d2; ++i) Htot[i] += u_inout[k * n_slices + j] * H_ctrl[k][i];
            herm_expm_unitary(dim, Htot, dt, U, NULL, NULL);
            mat_vec(dim, U, &psi[j * dim], &psi[(j + 1u) * dim]);
        }
    }
    if (out_fidelity) *out_fidelity = fid;
    free(psi); free(chi); free(Htot); free(U); free(tmpv);
    return 0;
}

/* =========================================================================
 * 4. Quantum Metrology & Sensing
 * ========================================================================= */

int moonlab_qfi_density_matrix(size_t dim,
                               const double _Complex* rho,
                               const double _Complex* generator,
                               double* out_qfi,
                               double* out_qcrb_single_shot) {
    if (dim == 0u || !rho || !generator || !out_qfi) return -1;
    size_t d2 = dim * dim;
    double _Complex* rc = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double* ev = (double*)malloc(dim * sizeof(double));
    double _Complex* V = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* t1 = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* G_eig = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    double _Complex* Vdag = (double _Complex*)malloc(d2 * sizeof(double _Complex));
    if (!rc || !ev || !V || !t1 || !G_eig || !Vdag) {
        free(rc); free(ev); free(V); free(t1); free(G_eig); free(Vdag);
        return -1;
    }
    memcpy(rc, rho, d2 * sizeof(double _Complex));
    herm_eig_os(dim, rc, ev, V);
    mat_dag(dim, V, Vdag);
    mat_mul(dim, Vdag, generator, t1);
    mat_mul(dim, t1, V, G_eig);

    double qfi = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        double li = ev[i] > 0.0 ? ev[i] : 0.0;
        for (size_t j = 0; j < dim; ++j) {
            double lj = ev[j] > 0.0 ? ev[j] : 0.0;
            double denom = li + lj;
            if (denom <= 1e-14) continue;
            double diff = li - lj;
            double g2 = creal(G_eig[i * dim + j]) * creal(G_eig[i * dim + j]) +
                        cimag(G_eig[i * dim + j]) * cimag(G_eig[i * dim + j]);
            qfi += 2.0 * (diff * diff / denom) * g2;
        }
    }
    *out_qfi = qfi;
    if (out_qcrb_single_shot) *out_qcrb_single_shot = (qfi > 1e-15) ? (1.0 / sqrt(qfi)) : INFINITY;

    free(rc); free(ev); free(V); free(t1); free(G_eig); free(Vdag);
    return 0;
}

double moonlab_spin_squeezing_wineland(size_t num_spins, double mean_j_norm, double min_var_j_perp) {
    if (num_spins == 0u || mean_j_norm <= 1e-15 || min_var_j_perp < 0.0) return INFINITY;
    return ((double)num_spins * min_var_j_perp) / (mean_j_norm * mean_j_norm);
}

int moonlab_nv_magnetometry_ramsey(double t2_star_s, double t2_echo_s,
                                   double contrast, double photons_per_shot,
                                   double overhead_s, size_t num_nv,
                                   moonlab_nv_sensitivity_t* out) {
    if (!out || t2_star_s <= 0.0 || t2_echo_s <= 0.0 || contrast <= 0.0 ||
        photons_per_shot <= 0.0 || num_nv == 0u) return -1;
    const double gamma_e = 1.76085963e11;
    double c_readout = contrast * sqrt((double)num_nv * photons_per_shot);

    double tau_dc = 0.70710678 * t2_star_s;
    double eta_dc = (exp(0.5) * sqrt(tau_dc + overhead_s)) / (gamma_e * c_readout * tau_dc);

    double tau_ac = 0.70710678 * t2_echo_s;
    double eta_ac = (M_PI / 2.0) * (exp(0.5) * sqrt(tau_ac + overhead_s)) / (gamma_e * c_readout * tau_ac);

    out->optimal_tau_dc_s = tau_dc;
    out->optimal_tau_ac_s = tau_ac;
    out->dc_ramsey_t_per_rt_hz = eta_dc;
    out->ac_cpmg_t_per_rt_hz = eta_ac;
    return 0;
}
