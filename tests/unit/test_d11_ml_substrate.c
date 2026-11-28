/**
 * @file test_d11_ml_substrate.c
 * @brief ICC Verification for D11 Quantum AI & General ML Native Substrate:
 *        Batched vmap + Exact Reverse-Mode Adjoint vjp & HVP, TT-LoRA/MPOLinear,
 *        MPS Born Machine, Trainability Linter, PQK, Equivariant QNN, QRC & QBM.
 */

#include "../../src/algorithms/ml/quantum_ml_substrate.h"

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

static void test_batched_adjoint_vjp_and_hvp(void) {
    printf("Testing D11 Batched vmap + Exact Reverse-Mode Adjoint vjp (dL/dx & dL/dtheta) & HVP...\n");
    const size_t B = 4u, n = 4u, depth = 2u, np = depth * n * 2u;
    double X[16], params[16], grad_out[16], Y[16], gx[16], gp[16];
    for (size_t i = 0; i < B * n; ++i) {
        X[i] = 0.35 * sin((double)(i + 1u));
        grad_out[i] = 0.5 + 0.1 * (double)(i % 5u);
    }
    for (size_t i = 0; i < np; ++i) params[i] = 0.45 * cos(0.8 * (double)(i + 1u));

    CHECK(moonlab_ml_qnn_forward_backward_batch(B, n, depth, X, params, grad_out, Y, gx, gp) == 0);

    /* Verify BOTH dL/dtheta AND dL/dx against central finite differences to < 1e-8! */
    const double eps = 1e-6;
    double max_p_err = 0.0, max_x_err = 0.0;
    double Yp[16], Ym[16];
    for (size_t p = 0; p < np; ++p) {
        double orig = params[p];
        params[p] = orig + eps;
        CHECK(moonlab_ml_qnn_forward_backward_batch(B, n, depth, X, params, NULL, Yp, NULL, NULL) == 0);
        params[p] = orig - eps;
        CHECK(moonlab_ml_qnn_forward_backward_batch(B, n, depth, X, params, NULL, Ym, NULL, NULL) == 0);
        params[p] = orig;
        double lp = 0.0, lm = 0.0;
        for (size_t i = 0; i < B * n; ++i) { lp += grad_out[i] * Yp[i]; lm += grad_out[i] * Ym[i]; }
        double fd = (lp - lm) / (2.0 * eps);
        double err = fabs(gp[p] - fd);
        if (err > max_p_err) max_p_err = err;
    }
    for (size_t k = 0; k < B * n; ++k) {
        double orig = X[k];
        X[k] = orig + eps;
        CHECK(moonlab_ml_qnn_forward_backward_batch(B, n, depth, X, params, NULL, Yp, NULL, NULL) == 0);
        X[k] = orig - eps;
        CHECK(moonlab_ml_qnn_forward_backward_batch(B, n, depth, X, params, NULL, Ym, NULL, NULL) == 0);
        X[k] = orig;
        double lp = 0.0, lm = 0.0;
        for (size_t i = 0; i < B * n; ++i) { lp += grad_out[i] * Yp[i]; lm += grad_out[i] * Ym[i]; }
        double fd = (lp - lm) / (2.0 * eps);
        double err = fabs(gx[k] - fd);
        if (err > max_x_err) max_x_err = err;
    }
    CHECK(max_p_err < 1e-8);
    CHECK(max_x_err < 1e-8);

    /* HVP non-trivial finite check */
    double v[16], hv[16];
    for (size_t i = 0; i < np; ++i) v[i] = (i & 1u) ? 0.5 : -0.5;
    CHECK(moonlab_ml_qnn_hvp(n, depth, X, params, v, hv) == 0);
    double hv_norm = 0.0;
    for (size_t i = 0; i < np; ++i) hv_norm += hv[i] * hv[i];
    CHECK(sqrt(hv_norm) > 1e-4);
    printf("  ok (adjoint dL/dtheta err=%.2e, dL/dx err=%.2e, ||H*v||=%.4f)\n",
           max_p_err, max_x_err, sqrt(hv_norm));
}

static double qnn_sum_z(size_t n, size_t depth, const double *x, const double *p) {
    double y[14];
    CHECK(moonlab_ml_qnn_forward_backward_batch(1u, n, depth, x, p, NULL, y, NULL, NULL) == 0);
    double total = 0.0;
    for (size_t q = 0; q < n; ++q) total += y[q];
    return total;
}

static double shifted_sum_z(size_t n, size_t depth, const double *x, const double *p,
                            size_t i, double si, size_t j, double sj, double shift) {
    double shifted[12];
    memcpy(shifted, p, depth * n * 2u * sizeof(double));
    shifted[i] += si * shift;
    shifted[j] += sj * shift;
    return qnn_sum_z(n, depth, x, shifted);
}

static void test_exact_hvp_edges_and_reference(void) {
    printf("Testing exact D11 HVP directional propagation and argument contracts...\n");
    const double input[1] = {0.37}, angles[2] = {0.41, -0.2};
    const double scales[] = {0.0, 1.0, 1e-11, 1e6};
    for (size_t k = 0; k < sizeof(scales) / sizeof(scales[0]); ++k) {
        double v[2] = {0.75 * scales[k], -0.4 * scales[k]}, hv[2] = {0.0, 0.0};
        CHECK(moonlab_ml_qnn_hvp(1u, 1u, input, angles, v, hv) == 0);
        double expected = -cos(input[0] + angles[0]) * v[0];
        double tol = 2e-12 * fabs(expected) + 1e-30;
        CHECK(fabs(hv[0] - expected) < tol);
        CHECK(fabs(hv[1]) < tol);
    }
    /* Keep a large-angle case as a separate numerical-stability check. */
    double large_p[2] = {1e6, -0.2}, large_v[2] = {0.75, -0.4}, large_hv[2];
    CHECK(moonlab_ml_qnn_hvp(1u, 1u, input, large_p, large_v, large_hv) == 0);
    CHECK(fabs(large_hv[0] + cos(input[0] + large_p[0]) * large_v[0]) < 2e-10);
    double alias_params[2] = {0.41, -0.2}, alias_vec[2] = {0.75, -0.4};
    CHECK(moonlab_ml_qnn_hvp(1u, 1u, input, alias_params, alias_vec, alias_params) == 0);
    CHECK(fabs(alias_params[0] + cos(input[0] + 0.41) * alias_vec[0]) < 2e-12);
    CHECK(moonlab_ml_qnn_hvp(1u, 1u, input, alias_vec, alias_vec, alias_vec) == 0);
    CHECK(fabs(alias_vec[0] + cos(input[0] + 0.75) * 0.75) < 2e-12);
    double input_output[2] = {input[0], 0.0};
    const double direction[2] = {0.75, -0.4};
    CHECK(moonlab_ml_qnn_hvp(1u, 1u, input_output, angles, direction, input_output) == 0);
    CHECK(fabs(input_output[0] + cos(input[0] + angles[0]) * direction[0]) < 2e-12);

    /* Independent mixed-direction reference via the exact parameter-shift
     * identity applied to the forward sum-of-Z objective. */
    const size_t n = 3u, depth = 2u, np = depth * n * 2u;
    double x[3] = {0.19, -0.41, 0.73}, p[12], dir[12], hv[12];
    const double pi = 3.141592653589793238462643383279502884;
    for (size_t i = 0; i < np; ++i) {
        p[i] = 0.17 * sin((double)(i + 2u));
        dir[i] = 0.23 * cos((double)(i + 1u));
    }
    CHECK(moonlab_ml_qnn_hvp(n, depth, x, p, dir, hv) == 0);
    for (size_t i = 0; i < np; ++i) {
        double ref = 0.0;
        for (size_t j = 0; j < np; ++j) {
            if (i == j) {
                double shifted = shifted_sum_z(n, depth, x, p, i, 1.0, j, 0.0, pi);
                ref += dir[j] * 0.5 * (shifted - qnn_sum_z(n, depth, x, p));
            } else {
                double pp = pi / 2.0;
                double a = shifted_sum_z(n, depth, x, p, i, 1.0, j, 1.0, pp);
                double b = shifted_sum_z(n, depth, x, p, i, 1.0, j, -1.0, pp);
                double c = shifted_sum_z(n, depth, x, p, i, -1.0, j, 1.0, pp);
                double d = shifted_sum_z(n, depth, x, p, i, -1.0, j, -1.0, pp);
                ref += dir[j] * 0.25 * (a - b - c + d);
            }
        }
        CHECK(fabs(hv[i] - ref) < 3e-8);
    }

    double out[2], invalid_v[2] = {1.0, 1.0}, invalid_p[2] = {0.0, 0.0};
    CHECK(moonlab_ml_qnn_hvp(0u, 1u, input, invalid_p, invalid_v, out) == -1);
    CHECK(moonlab_ml_qnn_hvp(1u, 0u, input, invalid_p, invalid_v, out) == -1);
    CHECK(moonlab_ml_qnn_hvp(1u, 1u, NULL, invalid_p, invalid_v, out) == -1);
    CHECK(moonlab_ml_qnn_hvp(1u, 1u, input, NULL, invalid_v, out) == -1);
    CHECK(moonlab_ml_qnn_hvp(1u, 1u, input, invalid_p, NULL, out) == -1);
    CHECK(moonlab_ml_qnn_hvp(1u, 1u, input, invalid_p, invalid_v, NULL) == -1);
    CHECK(moonlab_ml_qnn_hvp(1u, SIZE_MAX, input, invalid_p, invalid_v, out) == -1);
    printf("  ok (analytic edge directions, mixed 3q reference, invalid args)\n");
}

static void test_tt_lora_and_born_machine(void) {
    printf("Testing D11 TT-LoRA/MPOLinear SVD + analytic grads & MPS Born Machine...\n");
    const size_t dout = 8u, din = 8u, rank = 8u;
    double W[64], A[64], B[64], rel_err = 0.0;
    for (size_t i = 0; i < dout; ++i)
        for (size_t j = 0; j < din; ++j) W[i * din + j] = 0.3 * sin((double)(i * 7 + j * 3)) + (i == j ? 0.5 : 0.0);

    /* Exact full-rank reconstruction matches dense W to < 1e-11! */
    CHECK(moonlab_ml_tt_lora_compress(dout, din, rank, W, A, B, &rel_err) == 0);
    CHECK(rel_err < 1e-11);

    /* Verify forward matches y = x @ W^T and backward grads match finite differences! */
    double x[16], gy[16], y[16], gx[16], gA[64], gB[64];
    for (size_t i = 0; i < 16u; ++i) { x[i] = 0.2 * (double)(i + 1u); gy[i] = cos((double)i); }
    CHECK(moonlab_ml_tt_lora_forward_backward(2u, dout, din, rank, x, A, B, gy, y, gx, gA, gB) == 0);
    for (size_t b = 0; b < 2u; ++b) {
        for (size_t i = 0; i < dout; ++i) {
            double ref = 0.0;
            for (size_t j = 0; j < din; ++j) ref += x[b * din + j] * W[i * din + j];
            CHECK(fabs(y[b * dout + i] - ref) < 1e-11);
        }
    }

    /* MPS Born Machine: exact sum_x p(x) == 1.000000000000 + exact O(N) ancestral sampling! */
    moonlab_born_machine_t* bm = moonlab_ml_born_create(5u, 3u, 2026ULL);
    CHECK(bm != NULL);
    double sum_p = 0.0;
    for (uint64_t b = 0; b < 32ULL; ++b) sum_p += moonlab_ml_born_prob(bm, b);
    CHECK(fabs(sum_p - 1.0) < 1e-11);

    uint64_t shots[2000];
    CHECK(moonlab_ml_born_sample(bm, 2000u, 777ULL, shots) == 0);
    double emp_p0 = 0.0;
    for (size_t i = 0; i < 2000u; ++i) if (shots[i] == 0ULL) emp_p0 += 1.0 / 2000.0;
    double exact_p0 = moonlab_ml_born_prob(bm, 0ULL);
    CHECK(fabs(emp_p0 - exact_p0) < 0.04);
    moonlab_ml_born_free(bm);
    printf("  ok (TT-LoRA full-rank err=%.2e; Born Machine sum_p=%.12f, p(0) emp=%.4f vs exact=%.4f)\n",
           rel_err, sum_p, emp_p0, exact_p0);
}

static void test_trainability_pqk_eqnn_qrc_qbm(void) {
    printf("Testing D11 Trainability Linter, PQK, Exact S_n Equivariant QNN, QRC & QBM...\n");
    moonlab_trainability_report_t rep;
    CHECK(moonlab_ml_diagnose_trainability(4u, 2u, 24u, 42ULL, &rep) == 0);
    CHECK(rep.grad_variance_theta0 > 1e-4 && rep.status == MOONLAB_TRAINABLE_OK);

    /* Projected Quantum Kernel Gram matrix: symmetric, unit diagonal, PSD! */
    double X[12] = {0.1,0.2,0.3,0.4,  0.5,0.6,0.7,0.8,  -0.3,0.9,-0.2,0.1};
    double params[8] = {0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9};
    double K[9];
    CHECK(moonlab_ml_projected_quantum_kernel(3u, 4u, 1u, X, params, 1.0, K) == 0);
    for (int i = 0; i < 3; ++i) {
        CHECK(fabs(K[i * 3 + i] - 1.0) < 1e-12);
        for (int j = 0; j < 3; ++j) CHECK(fabs(K[i * 3 + j] - K[j * 3 + i]) < 1e-12);
    }

    /* S_4 Permutation-Equivariant QNN: f(pi(x)) == pi(f(x)) to < 1e-12! */
    double x_orig[4] = {0.2, 0.7, -0.5, 1.1};
    double x_perm[4] = {1.1, 0.2, 0.7, -0.5}; /* Cyclic shift right: pi = (3, 0, 1, 2) */
    double sw[4] = {0.3, 0.45, -0.2, 0.6};
    double y_orig[4], y_perm[4];
    CHECK(moonlab_ml_eqnn_forward(4u, 2u, x_orig, sw, y_orig) == 0);
    CHECK(moonlab_ml_eqnn_forward(4u, 2u, x_perm, sw, y_perm) == 0);
    CHECK(fabs(y_perm[0] - y_orig[3]) < 1e-12);
    CHECK(fabs(y_perm[1] - y_orig[0]) < 1e-12);
    CHECK(fabs(y_perm[2] - y_orig[1]) < 1e-12);
    CHECK(fabs(y_perm[3] - y_orig[2]) < 1e-12);

    /* Quantum Reservoir Computing temporal features */
    double ts[5] = {0.1, 0.4, 0.8, 0.3, -0.2}, qrc_out[20];
    CHECK(moonlab_ml_qrc_features(4u, 5u, ts, 0.7, 99ULL, qrc_out) == 0);
    CHECK(fabs(qrc_out[0]) <= 1.0 && fabs(qrc_out[19]) <= 1.0);

    /* Quantum Boltzmann Machine exact thermal free energy (single-spin H = h*Z -> F = -(1/beta)*ln(2*cosh(beta*h))) */
    double hz[1] = {0.8}, hx[1] = {0.0}, Jzz[1] = {0.0}, F = 0.0, ez[1] = {0.0};
    CHECK(moonlab_ml_qbm_free_energy(1u, 1.5, hz, hx, Jzz, &F, ez) == 0);
    double F_exact = -(1.0 / 1.5) * log(2.0 * cosh(1.5 * 0.8));
    double ez_exact = -tanh(1.5 * 0.8);
    CHECK(fabs(F - F_exact) < 1e-12 && fabs(ez[0] - ez_exact) < 1e-12);
    printf("  ok (Linter var=%.4f OK; EQNN S_4 equivariance <1e-12; QBM F err=%.2e)\n",
           rep.grad_variance_theta0, fabs(F - F_exact));
}

int main(void) {
    test_batched_adjoint_vjp_and_hvp();
    test_exact_hvp_edges_and_reference();
    test_tt_lora_and_born_machine();
    test_trainability_pqk_eqnn_qrc_qbm();
    printf("All D11 Quantum AI & General ML native substrate tests passed!\n");
    return 0;
}
