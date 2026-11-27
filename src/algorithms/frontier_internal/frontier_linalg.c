/**
 * @file frontier_linalg.c
 * @brief Internal shared linear algebra kernels for Domain Frontiers D2-D10.
 *        Uses LAPACKE/OpenBLAS on Linux, Apple Accelerate on macOS, and
 *        high-precision portable Jacobi / Householder / one-sided Jacobi SVD fallbacks.
 */

#include "frontier_linalg.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(MOONLAB_HAVE_LAPACKE) || defined(QSIM_HAS_OPENBLAS)
#include <cblas.h>
#include <lapacke.h>
#define FL_USE_LAPACKE 1
#define FL_USE_ACCELERATE 0
#elif defined(HAS_ACCELERATE) && defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#define FL_USE_LAPACKE 0
#define FL_USE_ACCELERATE 1
#else
#define FL_USE_LAPACKE 0
#define FL_USE_ACCELERATE 0
#endif

double fl_normal01(uint64_t* state) {
    double u1 = ((double)(fl_splitmix64(state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = ((double)(fl_splitmix64(state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    if (u1 < 1e-300) u1 = 1e-300;
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

/* =========================================================================
 * Portable Fallbacks (Cyclic Jacobi & One-Sided Jacobi SVD)
 * ========================================================================= */

static int fl_dsyev_fallback(size_t n, const double* A_in, double* evals, double* evecs) {
    double* A = (double*)malloc(n * n * sizeof(double));
    if (!A) return -1;
    for (size_t i = 0; i < n; ++i) {
        A[i * n + i] = A_in[i * n + i];
        for (size_t j = i + 1u; j < n; ++j) {
            double sym = 0.5 * (A_in[i * n + j] + A_in[j * n + i]);
            A[i * n + j] = sym;
            A[j * n + i] = sym;
        }
    }
    if (evecs) {
        memset(evecs, 0, n * n * sizeof(double));
        for (size_t i = 0; i < n; ++i) evecs[i * n + i] = 1.0;
    }

    const size_t max_sweeps = 100u;
    for (size_t sw = 0; sw < max_sweeps; ++sw) {
        double off = 0.0;
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = p + 1u; q < n; ++q) {
                double apq = A[p * n + q];
                off += apq * apq;
                if (fabs(apq) < 1e-15) continue;
                double app = A[p * n + p];
                double aqq = A[q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                A[p * n + p] = app - t * apq;
                A[q * n + q] = aqq + t * apq;
                A[p * n + q] = 0.0;
                A[q * n + p] = 0.0;
                for (size_t r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r * n + p];
                    double arq = A[r * n + q];
                    double nrp = c * arp - s * arq;
                    double nrq = s * arp + c * arq;
                    A[r * n + p] = nrp;
                    A[p * n + r] = nrp;
                    A[r * n + q] = nrq;
                    A[q * n + r] = nrq;
                }
                if (evecs) {
                    for (size_t r = 0; r < n; ++r) {
                        double vrp = evecs[r * n + p];
                        double vrq = evecs[r * n + q];
                        evecs[r * n + p] = c * vrp - s * vrq;
                        evecs[r * n + q] = s * vrp + c * vrq;
                    }
                }
            }
        }
        if (off < 1e-28) break;
    }

    for (size_t i = 0; i < n; ++i) evals[i] = A[i * n + i];
    for (size_t i = 0; i < n; ++i) {
        size_t best = i;
        for (size_t j = i + 1u; j < n; ++j) {
            if (evals[j] < evals[best]) best = j;
        }
        if (best != i) {
            double tmp = evals[i];
            evals[i] = evals[best];
            evals[best] = tmp;
            if (evecs) {
                for (size_t r = 0; r < n; ++r) {
                    double tv = evecs[r * n + i];
                    evecs[r * n + i] = evecs[r * n + best];
                    evecs[r * n + best] = tv;
                }
            }
        }
    }
    free(A);
    return 0;
}

static int fl_zheev_fallback(size_t n, const double _Complex* H_in,
                             double* evals, double _Complex* evecs) {
    double _Complex* A = (double _Complex*)malloc(n * n * sizeof(double _Complex));
    if (!A) return -1;
    for (size_t i = 0; i < n; ++i) {
        A[i * n + i] = creal(H_in[i * n + i]);
        for (size_t j = i + 1u; j < n; ++j) {
            double _Complex h = 0.5 * (H_in[i * n + j] + conj(H_in[j * n + i]));
            A[i * n + j] = h;
            A[j * n + i] = conj(h);
        }
    }
    if (evecs) {
        memset(evecs, 0, n * n * sizeof(double _Complex));
        for (size_t i = 0; i < n; ++i) evecs[i * n + i] = 1.0;
    }

    const size_t max_sweeps = 100u;
    for (size_t sw = 0; sw < max_sweeps; ++sw) {
        double off = 0.0;
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = p + 1u; q < n; ++q) {
                double _Complex apq = A[p * n + q];
                double mag = cabs(apq);
                off += mag * mag;
                if (mag < 1e-15) continue;
                double app = creal(A[p * n + p]);
                double aqq = creal(A[q * n + q]);
                double _Complex phase = apq / mag;
                double tau = (aqq - app) / (2.0 * mag);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                double _Complex sp = s * phase;
                double _Complex spc = s * conj(phase);
                A[p * n + p] = app - t * mag;
                A[q * n + q] = aqq + t * mag;
                A[p * n + q] = 0.0;
                A[q * n + p] = 0.0;
                for (size_t r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double _Complex arp = A[r * n + p];
                    double _Complex arq = A[r * n + q];
                    double _Complex nrp = c * arp - spc * arq;
                    double _Complex nrq = sp * arp + c * arq;
                    A[r * n + p] = nrp;
                    A[p * n + r] = conj(nrp);
                    A[r * n + q] = nrq;
                    A[q * n + r] = conj(nrq);
                }
                if (evecs) {
                    for (size_t r = 0; r < n; ++r) {
                        double _Complex vrp = evecs[r * n + p];
                        double _Complex vrq = evecs[r * n + q];
                        evecs[r * n + p] = c * vrp - spc * vrq;
                        evecs[r * n + q] = sp * vrp + c * vrq;
                    }
                }
            }
        }
        if (off < 1e-28) break;
    }

    for (size_t i = 0; i < n; ++i) evals[i] = creal(A[i * n + i]);
    for (size_t i = 0; i < n; ++i) {
        size_t best = i;
        for (size_t j = i + 1u; j < n; ++j) {
            if (evals[j] < evals[best]) best = j;
        }
        if (best != i) {
            double tmp = evals[i];
            evals[i] = evals[best];
            evals[best] = tmp;
            if (evecs) {
                for (size_t r = 0; r < n; ++r) {
                    double _Complex tv = evecs[r * n + i];
                    evecs[r * n + i] = evecs[r * n + best];
                    evecs[r * n + best] = tv;
                }
            }
        }
    }
    free(A);
    return 0;
}

static int fl_dgesvd_onesided_jacobi(size_t m, size_t n, const double* A_in,
                                     double* U_out, double* S_out, double* Vt_out) {
    /* If m < n, transpose A -> A^T (n x m), compute SVD, then swap U and V. */
    if (m < n) {
        double* At = (double*)malloc(n * m * sizeof(double));
        double* Ut = (double*)malloc(n * m * sizeof(double));
        double* Vt = (double*)malloc(m * m * sizeof(double));
        if (!At || !Ut || !Vt) {
            free(At); free(Ut); free(Vt);
            return -1;
        }
        for (size_t i = 0; i < m; ++i)
            for (size_t j = 0; j < n; ++j) At[j * m + i] = A_in[i * n + j];
        int rc = fl_dgesvd_onesided_jacobi(n, m, At, Ut, S_out, Vt);
        if (rc == 0) {
            /* A^T = Ut * S * Vt  =>  A = Vt^T * S * Ut^T */
            if (U_out) {
                for (size_t i = 0; i < m; ++i)
                    for (size_t k = 0; k < m; ++k) U_out[i * m + k] = Vt[k * m + i];
            }
            if (Vt_out) {
                for (size_t k = 0; k < m; ++k)
                    for (size_t j = 0; j < n; ++j) Vt_out[k * n + j] = Ut[j * m + k];
            }
        }
        free(At); free(Ut); free(Vt);
        return rc;
    }

    /* Here m >= n, thin SVD has k = n. Work on B = A * V with orthogonal columns. */
    double* B = (double*)malloc(m * n * sizeof(double));
    double* V = (double*)calloc(n * n, sizeof(double));
    double* s = (double*)calloc(n, sizeof(double));
    size_t* ord = (size_t*)malloc(n * sizeof(size_t));
    if (!B || !V || !s || !ord) {
        free(B); free(V); free(s); free(ord);
        return -1;
    }
    memcpy(B, A_in, m * n * sizeof(double));
    for (size_t i = 0; i < n; ++i) V[i * n + i] = 1.0;

    const size_t max_sweeps = 80u;
    for (size_t sw = 0; sw < max_sweeps; ++sw) {
        bool rotated = false;
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = p + 1u; q < n; ++q) {
                double app = 0.0, aqq = 0.0, apq = 0.0;
                for (size_t r = 0; r < m; ++r) {
                    double bp = B[r * n + p];
                    double bq = B[r * n + q];
                    app += bp * bp;
                    aqq += bq * bq;
                    apq += bp * bq;
                }
                double scale = sqrt(app * aqq);
                if (scale < 1e-30 || fabs(apq) <= 1e-14 * scale) continue;
                rotated = true;
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double sn = t * c;
                for (size_t r = 0; r < m; ++r) {
                    double bp = B[r * n + p];
                    double bq = B[r * n + q];
                    B[r * n + p] = c * bp - sn * bq;
                    B[r * n + q] = sn * bp + c * bq;
                }
                for (size_t r = 0; r < n; ++r) {
                    double vp = V[r * n + p];
                    double vq = V[r * n + q];
                    V[r * n + p] = c * vp - sn * vq;
                    V[r * n + q] = sn * vp + c * vq;
                }
            }
        }
        if (!rotated) break;
    }

    for (size_t j = 0; j < n; ++j) {
        double nrm = 0.0;
        for (size_t r = 0; r < m; ++r) nrm += B[r * n + j] * B[r * n + j];
        s[j] = sqrt(nrm);
        ord[j] = j;
    }
    for (size_t i = 0; i < n; ++i) {
        size_t best = i;
        for (size_t j = i + 1u; j < n; ++j) {
            if (s[ord[j]] > s[ord[best]]) best = j;
        }
        size_t tmp = ord[i]; ord[i] = ord[best]; ord[best] = tmp;
    }

    for (size_t k = 0; k < n; ++k) {
        size_t col = ord[k];
        S_out[k] = s[col];
        if (U_out) {
            if (s[col] > 1e-15) {
                double inv = 1.0 / s[col];
                for (size_t r = 0; r < m; ++r) U_out[r * n + k] = B[r * n + col] * inv;
            } else {
                for (size_t r = 0; r < m; ++r) U_out[r * n + k] = 0.0;
            }
        }
        if (Vt_out) {
            for (size_t j = 0; j < n; ++j) Vt_out[k * n + j] = V[j * n + col];
        }
    }

    /* Orthonormalize any zero-singular-value columns of U_out via Gram-Schmidt */
    if (U_out) {
        for (size_t k = 0; k < n; ++k) {
            if (S_out[k] > 1e-15) continue;
            for (size_t cand = 0; cand < m; ++cand) {
                for (size_t r = 0; r < m; ++r) U_out[r * n + k] = (r == cand) ? 1.0 : 0.0;
                for (size_t prev = 0; prev < k; ++prev) {
                    double dot = 0.0;
                    for (size_t r = 0; r < m; ++r) dot += U_out[r * n + prev] * U_out[r * n + k];
                    for (size_t r = 0; r < m; ++r) U_out[r * n + k] -= dot * U_out[r * n + prev];
                }
                double nrm = 0.0;
                for (size_t r = 0; r < m; ++r) nrm += U_out[r * n + k] * U_out[r * n + k];
                nrm = sqrt(nrm);
                if (nrm > 1e-10) {
                    for (size_t r = 0; r < m; ++r) U_out[r * n + k] /= nrm;
                    break;
                }
            }
        }
    }

    free(B); free(V); free(s); free(ord);
    return 0;
}

/* =========================================================================
 * Dispatched Public Internal API
 * ========================================================================= */

int fl_dsyev(size_t n, const double* A_in, double* evals, double* evecs) {
    if (n == 0u || !A_in || !evals) return -1;
    if (n == 1u) {
        evals[0] = A_in[0];
        if (evecs) evecs[0] = 1.0;
        return 0;
    }
#if FL_USE_LAPACKE
    double* buf = (double*)malloc(n * n * sizeof(double));
    if (!buf) return -1;
    for (size_t i = 0; i < n; ++i) {
        buf[i * n + i] = A_in[i * n + i];
        for (size_t j = i + 1u; j < n; ++j) {
            double sym = 0.5 * (A_in[i * n + j] + A_in[j * n + i]);
            buf[i * n + j] = sym;
            buf[j * n + i] = sym;
        }
    }
    char jobz = evecs ? 'V' : 'N';
    lapack_int info = LAPACKE_dsyevd(LAPACK_ROW_MAJOR, jobz, 'U', (lapack_int)n,
                                     buf, (lapack_int)n, evals);
    if (info == 0) {
        if (evecs) memcpy(evecs, buf, n * n * sizeof(double));
        free(buf);
        return 0;
    }
    free(buf);
    return fl_dsyev_fallback(n, A_in, evals, evecs);
#elif FL_USE_ACCELERATE
    double* col = (double*)malloc(n * n * sizeof(double));
    if (!col) return -1;
    for (size_t r = 0; r < n; ++r) {
        col[r * n + r] = A_in[r * n + r];
        for (size_t c = r + 1u; c < n; ++c) {
            double sym = 0.5 * (A_in[r * n + c] + A_in[c * n + r]);
            col[c * n + r] = sym;
            col[r * n + c] = sym;
        }
    }
    char jobz = evecs ? 'V' : 'N';
    char uplo = 'U';
    __CLPK_integer N = (__CLPK_integer)n;
    __CLPK_integer lwork = -1, liwork = -1, info = 0;
    double wkopt = 0.0;
    __CLPK_integer iwkopt = 0;
    dsyevd_(&jobz, &uplo, &N, col, &N, evals, &wkopt, &lwork, &iwkopt, &liwork, &info);
    if (info == 0) {
        lwork = (__CLPK_integer)wkopt;
        liwork = iwkopt;
        double* work = (double*)malloc((size_t)lwork * sizeof(double));
        __CLPK_integer* iwork = (__CLPK_integer*)malloc((size_t)liwork * sizeof(__CLPK_integer));
        if (work && iwork) {
            dsyevd_(&jobz, &uplo, &N, col, &N, evals, work, &lwork, iwork, &liwork, &info);
            if (info == 0) {
                if (evecs) {
                    for (size_t r = 0; r < n; ++r)
                        for (size_t k = 0; k < n; ++k) evecs[r * n + k] = col[k * n + r];
                }
                free(work); free(iwork); free(col);
                return 0;
            }
        }
        free(work); free(iwork);
    }
    free(col);
    return fl_dsyev_fallback(n, A_in, evals, evecs);
#else
    return fl_dsyev_fallback(n, A_in, evals, evecs);
#endif
}

int fl_zheev(size_t n, const double _Complex* H_in, double* evals, double _Complex* evecs) {
    if (n == 0u || !H_in || !evals) return -1;
    if (n == 1u) {
        evals[0] = creal(H_in[0]);
        if (evecs) evecs[0] = 1.0;
        return 0;
    }
#if FL_USE_LAPACKE
    lapack_complex_double* buf = (lapack_complex_double*)malloc(n * n * sizeof(*buf));
    if (!buf) return -1;
    for (size_t i = 0; i < n; ++i) {
        buf[i * n + i] = lapack_make_complex_double(creal(H_in[i * n + i]), 0.0);
        for (size_t j = i + 1u; j < n; ++j) {
            double _Complex h = 0.5 * (H_in[i * n + j] + conj(H_in[j * n + i]));
            buf[i * n + j] = lapack_make_complex_double(creal(h), cimag(h));
            buf[j * n + i] = lapack_make_complex_double(creal(h), -cimag(h));
        }
    }
    char jobz = evecs ? 'V' : 'N';
    lapack_int info = LAPACKE_zheevd(LAPACK_ROW_MAJOR, jobz, 'U', (lapack_int)n,
                                     buf, (lapack_int)n, evals);
    if (info == 0) {
        if (evecs) {
            for (size_t i = 0; i < n * n; ++i) {
                evecs[i] = lapack_complex_double_real(buf[i]) +
                           I * lapack_complex_double_imag(buf[i]);
            }
        }
        free(buf);
        return 0;
    }
    free(buf);
    return fl_zheev_fallback(n, H_in, evals, evecs);
#elif FL_USE_ACCELERATE
    __CLPK_doublecomplex* col = (__CLPK_doublecomplex*)malloc(n * n * sizeof(*col));
    if (!col) return -1;
    for (size_t r = 0; r < n; ++r) {
        col[r * n + r].r = creal(H_in[r * n + r]);
        col[r * n + r].i = 0.0;
        for (size_t c = r + 1u; c < n; ++c) {
            double _Complex h = 0.5 * (H_in[r * n + c] + conj(H_in[c * n + r]));
            col[c * n + r].r = creal(h);
            col[c * n + r].i = cimag(h);
            col[r * n + c].r = creal(h);
            col[r * n + c].i = -cimag(h);
        }
    }
    char jobz = evecs ? 'V' : 'N';
    char uplo = 'U';
    __CLPK_integer N = (__CLPK_integer)n;
    __CLPK_integer lwork = -1, lrwork = -1, liwork = -1, info = 0;
    __CLPK_doublecomplex wkopt;
    double rwkopt = 0.0;
    __CLPK_integer iwkopt = 0;
    zheevd_(&jobz, &uplo, &N, col, &N, evals, &wkopt, &lwork, &rwkopt, &lrwork,
            &iwkopt, &liwork, &info);
    if (info == 0) {
        lwork = (__CLPK_integer)wkopt.r;
        lrwork = (__CLPK_integer)rwkopt;
        liwork = iwkopt;
        __CLPK_doublecomplex* work = (__CLPK_doublecomplex*)malloc((size_t)lwork * sizeof(*work));
        double* rwork = (double*)malloc((size_t)lrwork * sizeof(double));
        __CLPK_integer* iwork = (__CLPK_integer*)malloc((size_t)liwork * sizeof(*iwork));
        if (work && rwork && iwork) {
            zheevd_(&jobz, &uplo, &N, col, &N, evals, work, &lwork, rwork, &lrwork,
                    iwork, &liwork, &info);
            if (info == 0) {
                if (evecs) {
                    for (size_t r = 0; r < n; ++r) {
                        for (size_t k = 0; k < n; ++k) {
                            evecs[r * n + k] = col[k * n + r].r + I * col[k * n + r].i;
                        }
                    }
                }
                free(work); free(rwork); free(iwork); free(col);
                return 0;
            }
        }
        free(work); free(rwork); free(iwork);
    }
    free(col);
    return fl_zheev_fallback(n, H_in, evals, evecs);
#else
    return fl_zheev_fallback(n, H_in, evals, evecs);
#endif
}

int fl_dgesvd(size_t m, size_t n, const double* A_in,
              double* U_out, double* S_out, double* Vt_out) {
    if (m == 0u || n == 0u || !A_in || !S_out) return -1;
    size_t k = (m < n) ? m : n;
#if FL_USE_LAPACKE
    double* a = (double*)malloc(m * n * sizeof(double));
    double* u = U_out ? U_out : (double*)malloc(m * k * sizeof(double));
    double* vt = Vt_out ? Vt_out : (double*)malloc(k * n * sizeof(double));
    double* superb = (double*)malloc((k > 1u ? k - 1u : 1u) * sizeof(double));
    if (!a || !u || !vt || !superb) {
        free(a);
        if (!U_out) free(u);
        if (!Vt_out) free(vt);
        free(superb);
        return -1;
    }
    memcpy(a, A_in, m * n * sizeof(double));
    lapack_int info = LAPACKE_dgesvd(LAPACK_ROW_MAJOR, 'S', 'S',
                                     (lapack_int)m, (lapack_int)n, a, (lapack_int)n,
                                     S_out, u, (lapack_int)k, vt, (lapack_int)n, superb);
    free(a);
    if (!U_out) free(u);
    if (!Vt_out) free(vt);
    free(superb);
    if (info == 0) return 0;
    return fl_dgesvd_onesided_jacobi(m, n, A_in, U_out, S_out, Vt_out);
#elif FL_USE_ACCELERATE
    double* col_a = (double*)malloc(m * n * sizeof(double));
    double* col_u = (double*)malloc(m * k * sizeof(double));
    double* col_vt = (double*)malloc(k * n * sizeof(double));
    if (!col_a || !col_u || !col_vt) {
        free(col_a); free(col_u); free(col_vt);
        return -1;
    }
    for (size_t r = 0; r < m; ++r)
        for (size_t c = 0; c < n; ++c) col_a[c * m + r] = A_in[r * n + c];
    char jobu = 'S', jobvt = 'S';
    __CLPK_integer M = (__CLPK_integer)m, N = (__CLPK_integer)n, K = (__CLPK_integer)k;
    __CLPK_integer lwork = -1, info = 0;
    double wkopt = 0.0;
    dgesvd_(&jobu, &jobvt, &M, &N, col_a, &M, S_out, col_u, &M, col_vt, &K,
            &wkopt, &lwork, &info);
    if (info == 0) {
        lwork = (__CLPK_integer)wkopt;
        double* work = (double*)malloc((size_t)lwork * sizeof(double));
        if (work) {
            dgesvd_(&jobu, &jobvt, &M, &N, col_a, &M, S_out, col_u, &M, col_vt, &K,
                    work, &lwork, &info);
            if (info == 0) {
                if (U_out) {
                    for (size_t r = 0; r < m; ++r)
                        for (size_t j = 0; j < k; ++j) U_out[r * k + j] = col_u[j * m + r];
                }
                if (Vt_out) {
                    for (size_t j = 0; j < k; ++j)
                        for (size_t c = 0; c < n; ++c) Vt_out[j * n + c] = col_vt[c * k + j];
                }
                free(work); free(col_a); free(col_u); free(col_vt);
                return 0;
            }
            free(work);
        }
    }
    free(col_a); free(col_u); free(col_vt);
    return fl_dgesvd_onesided_jacobi(m, n, A_in, U_out, S_out, Vt_out);
#else
    return fl_dgesvd_onesided_jacobi(m, n, A_in, U_out, S_out, Vt_out);
#endif
}

void fl_dgemm(size_t m, size_t n, size_t k,
              double alpha, const double* A, const double* B,
              double beta, double* C) {
    if (m == 0u || n == 0u || !C) return;
#if FL_USE_LAPACKE || FL_USE_ACCELERATE
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)m, (int)n, (int)k, alpha, A, (int)k, B, (int)n, beta, C, (int)n);
#else
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double acc = 0.0;
            for (size_t p = 0; p < k; ++p) acc += A[i * k + p] * B[p * n + j];
            C[i * n + j] = alpha * acc + ((beta != 0.0) ? (beta * C[i * n + j]) : 0.0);
        }
    }
#endif
}

int fl_solve_linear(size_t n, const double* A_in, const double* b_in, double* x_out) {
    if (n == 0u || !A_in || !b_in || !x_out) return -1;
    double* A = (double*)malloc(n * n * sizeof(double));
    double* b = (double*)malloc(n * sizeof(double));
    if (!A || !b) { free(A); free(b); return -1; }
    memcpy(A, A_in, n * n * sizeof(double));
    memcpy(b, b_in, n * sizeof(double));

    for (size_t k = 0; k < n; ++k) {
        size_t piv = k;
        double best = fabs(A[k * n + k]);
        for (size_t i = k + 1u; i < n; ++i) {
            double v = fabs(A[i * n + k]);
            if (v > best) { best = v; piv = i; }
        }
        if (best < 1e-15) { free(A); free(b); return -1; }
        if (piv != k) {
            for (size_t j = k; j < n; ++j) {
                double t = A[k * n + j]; A[k * n + j] = A[piv * n + j]; A[piv * n + j] = t;
            }
            double tb = b[k]; b[k] = b[piv]; b[piv] = tb;
        }
        double diag = A[k * n + k];
        for (size_t i = k + 1u; i < n; ++i) {
            double f = A[i * n + k] / diag;
            A[i * n + k] = 0.0;
            for (size_t j = k + 1u; j < n; ++j) A[i * n + j] -= f * A[k * n + j];
            b[i] -= f * b[k];
        }
    }
    for (size_t i = n; i-- > 0;) {
        double s = b[i];
        for (size_t j = i + 1u; j < n; ++j) s -= A[i * n + j] * x_out[j];
        x_out[i] = s / A[i * n + i];
    }
    free(A); free(b);
    return 0;
}

int fl_pivoted_qr_select(size_t m, size_t n, const double* A_in,
                         size_t max_pivots, size_t* pivots_out,
                         size_t* num_selected_out) {
    if (m == 0u || n == 0u || !A_in || !pivots_out) return -1;
    size_t limit = max_pivots;
    if (limit == 0u || limit > n) limit = n;
    if (limit > m) limit = m;

    double* R = (double*)malloc(m * n * sizeof(double));
    double* col_norms = (double*)malloc(n * sizeof(double));
    size_t* perm = (size_t*)malloc(n * sizeof(size_t));
    double* v = (double*)malloc(m * sizeof(double));
    if (!R || !col_norms || !perm || !v) {
        free(R); free(col_norms); free(perm); free(v);
        return -1;
    }
    memcpy(R, A_in, m * n * sizeof(double));
    for (size_t j = 0; j < n; ++j) {
        perm[j] = j;
        double s = 0.0;
        for (size_t i = 0; i < m; ++i) s += R[i * n + j] * R[i * n + j];
        col_norms[j] = s;
    }

    size_t selected = 0u;
    for (size_t k = 0; k < limit; ++k) {
        size_t best = k;
        double best_nrm = col_norms[k];
        for (size_t j = k + 1u; j < n; ++j) {
            if (col_norms[j] > best_nrm) { best_nrm = col_norms[j]; best = j; }
        }
        if (best_nrm < 1e-24) break;
        if (best != k) {
            size_t tp = perm[k]; perm[k] = perm[best]; perm[best] = tp;
            double tn = col_norms[k]; col_norms[k] = col_norms[best]; col_norms[best] = tn;
            for (size_t i = 0; i < m; ++i) {
                double tr = R[i * n + k]; R[i * n + k] = R[i * n + best]; R[i * n + best] = tr;
            }
        }
        pivots_out[selected++] = perm[k];

        /* Householder reflector zeroing R[k+1..m-1, k] */
        double norm2 = 0.0;
        for (size_t i = k; i < m; ++i) {
            v[i] = R[i * n + k];
            norm2 += v[i] * v[i];
        }
        double norm = sqrt(norm2);
        if (norm < 1e-15) continue;
        double sign = (v[k] >= 0.0) ? 1.0 : -1.0;
        v[k] += sign * norm;
        double vnorm2 = 0.0;
        for (size_t i = k; i < m; ++i) vnorm2 += v[i] * v[i];
        if (vnorm2 < 1e-30) continue;
        double beta = 2.0 / vnorm2;
        for (size_t j = k; j < n; ++j) {
            double dot = 0.0;
            for (size_t i = k; i < m; ++i) dot += v[i] * R[i * n + j];
            double scale = beta * dot;
            for (size_t i = k; i < m; ++i) R[i * n + j] -= scale * v[i];
        }
        /* Recompute remaining column norms accurately */
        for (size_t j = k + 1u; j < n; ++j) {
            double s = 0.0;
            for (size_t i = k + 1u; i < m; ++i) s += R[i * n + j] * R[i * n + j];
            col_norms[j] = s;
        }
    }
    if (num_selected_out) *num_selected_out = selected;
    free(R); free(col_norms); free(perm); free(v);
    return 0;
}

int fl_pinv_svd(size_t m, size_t n, const double* A_in, double rcond, double* pinv_out) {
    if (m == 0u || n == 0u || !A_in || !pinv_out) return -1;
    size_t k = (m < n) ? m : n;
    double* U = (double*)malloc(m * k * sizeof(double));
    double* S = (double*)malloc(k * sizeof(double));
    double* Vt = (double*)malloc(k * n * sizeof(double));
    if (!U || !S || !Vt) { free(U); free(S); free(Vt); return -1; }

    int rc = fl_dgesvd(m, n, A_in, U, S, Vt);
    if (rc == 0) {
        double thresh = (rcond > 0.0 ? rcond : 1e-12) * S[0];
        memset(pinv_out, 0, n * m * sizeof(double));
        for (size_t p = 0; p < k; ++p) {
            if (S[p] <= thresh) continue;
            double inv_s = 1.0 / S[p];
            for (size_t i = 0; i < n; ++i) {
                double vi = Vt[p * n + i] * inv_s;
                for (size_t j = 0; j < m; ++j) {
                    pinv_out[i * m + j] += vi * U[j * k + p];
                }
            }
        }
    }
    free(U); free(S); free(Vt);
    return rc;
}
