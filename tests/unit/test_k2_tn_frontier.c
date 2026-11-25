/**
 * @file test_k2_tn_frontier.c
 * @brief ICC Verification for K2 Tensor-Network Frontier Primitives:
 *        Hypergraph Contraction Planner + Dynamic Index Slicing, Purity-Preserving MPDO,
 *        2D iPEPS + CTMRG, and Adaptive Quantics Tensor Cross Interpolation (QTCI).
 */

#include "../../src/algorithms/tensor_network/tn_frontier.h"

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

static void test_hypergraph_planner_and_slicing(void) {
    printf("Testing K2 Cotengra-class hypergraph contraction planner & dynamic index slicing...\n");
    /* 3x3 2D PEPS-like grid (9 tensors, 12 edges of dim=4): naive linear ordering has high peak,
     * optimized ordering lowers FLOPs & peak, and tight memory cap triggers exact dynamic slicing! */
    moonlab_tn_hypergraph_t hg;
    memset(&hg, 0, sizeof(hg));
    hg.num_tensors = 9u;
    size_t e = 0u;
    for (size_t r = 0; r < 3u; ++r) {
        for (size_t c = 0; c < 3u; ++c) {
            size_t u = r * 3u + c;
            if (c + 1u < 3u) {
                size_t v = r * 3u + (c + 1u);
                hg.index_dims[e] = 4u;
                hg.tensor_indices[u][hg.tensor_ranks[u]++] = e;
                hg.tensor_indices[v][hg.tensor_ranks[v]++] = e;
                e++;
            }
            if (r + 1u < 3u) {
                size_t v = (r + 1u) * 3u + c;
                hg.index_dims[e] = 4u;
                hg.tensor_indices[u][hg.tensor_ranks[u]++] = e;
                hg.tensor_indices[v][hg.tensor_ranks[v]++] = e;
                e++;
            }
        }
    }
    hg.num_indices = e;

    moonlab_tn_plan_t plan;
    CHECK(moonlab_tn_plan_contraction(&hg, 0u, 1337ULL, &plan) == 0);
    CHECK(plan.num_steps == 8u);
    CHECK(plan.total_flops <= plan.naive_linear_flops + 1e-6);
    CHECK(plan.num_sliced == 0u);

    /* Now impose a tight 1024-byte memory cap -> forces dynamic index slicing! */
    moonlab_tn_plan_t sliced;
    CHECK(moonlab_tn_plan_contraction(&hg, 1024u, 1337ULL, &sliced) == 0);
    CHECK(sliced.peak_bytes <= 1024u);
    CHECK(sliced.num_sliced >= 1u && sliced.slice_factor >= 4.0);
    printf("  ok (unsliced peak=%zu B, flops=%.0f vs naive=%.0f; sliced %zu indices -> peak=%zu B <= 1024 B)\n",
           plan.peak_bytes, plan.total_flops, plan.naive_linear_flops, sliced.num_sliced, sliced.peak_bytes);
    moonlab_tn_plan_free(&plan);
    moonlab_tn_plan_free(&sliced);
}

static void test_purity_preserving_mpdo(void) {
    printf("Testing K2 Purity-Preserving Open-System MPDO truncation (PSD + unit trace)...\n");
    const size_t dim = 4u, r = 4u;
    double _Complex M[16] = {
        0.70, 0.12 * I, 0.04, 0.01,
        0.10, 0.55,    -0.05 * I, 0.02,
        0.05 * I, -0.08, 0.35, 0.01,
        0.02, 0.04, 0.03 * I, 0.15
    };
    double _Complex rho[16];
    moonlab_mpdo_trunc_result_t info;
    CHECK(moonlab_mpdo_truncate_positive(dim, r, M, 2u, rho, &info) == 0);
    CHECK(info.kept_rank == 2u);
    CHECK(fabs(info.trace_value - 1.0) < 1e-12);
    CHECK(info.min_eigenvalue >= -1e-12); /* Strictly PSD! */
    CHECK(info.trace_norm_error >= 0.0 && info.trace_norm_error < 0.4);
    /* Verify Hermiticity */
    for (size_t i = 0; i < dim; ++i)
        for (size_t j = 0; j < dim; ++j)
            CHECK(cabs(rho[i * dim + j] - conj(rho[j * dim + i])) < 1e-12);
    printf("  ok (kept_rank=%zu, Tr=%.12f, min_eig=%.2e >= 0, trace_err=%.4f)\n",
           info.kept_rank, info.trace_value, info.min_eigenvalue, info.trace_norm_error);
}

static void test_2d_ipeps_ctmrg(void) {
    printf("Testing K2 2D iPEPS + CTMRG thermodynamic-limit expectations...\n");
    moonlab_ipeps_t* p = moonlab_ipeps_create(2u, 4u);
    CHECK(p != NULL);

    /* 1) Exact classical ferromagnetic limit (theta=0 -> |0>^inf): <Z>=+1, <X>=0, E/site=-2J! */
    moonlab_ipeps_set_product(p, 0.0);
    double mz = 0.0, mx = 0.0, e_site = 0.0;
    CHECK(moonlab_ipeps_ctmrg_expect(p, 1.0, 0.0, 10u, &mz, &mx, &e_site) == 0);
    CHECK(fabs(mz - 1.0) < 1e-10);
    CHECK(fabs(mx) < 1e-10);
    CHECK(fabs(e_site - (-2.0)) < 1e-10);

    /* 2) Exact paramagnetic limit (theta=pi/2 -> |+>^inf): <Z>=0, <X>=+1, E/site=-h! */
    moonlab_ipeps_set_product(p, M_PI / 2.0);
    CHECK(moonlab_ipeps_ctmrg_expect(p, 0.0, 1.5, 10u, &mz, &mx, &e_site) == 0);
    CHECK(fabs(mz) < 1e-10);
    CHECK(fabs(mx - 1.0) < 1e-10);
    CHECK(fabs(e_site - (-1.5)) < 1e-10);

    /* 3) Non-trivial 2D TFIM imaginary-time evolution lowers energy below classical product bound! */
    moonlab_ipeps_set_product(p, 0.4);
    double e_init = 0.0;
    CHECK(moonlab_ipeps_ctmrg_expect(p, 1.0, 2.0, 10u, &mz, &mx, &e_init) == 0);
    CHECK(moonlab_ipeps_simple_update_tfim(p, 1.0, 2.0, 0.05, 15u) == 0);
    CHECK(moonlab_ipeps_ctmrg_expect(p, 1.0, 2.0, 12u, &mz, &mx, &e_site) == 0);
    CHECK(e_site < e_init && e_site < -2.0);
    moonlab_ipeps_free(p);
    printf("  ok (ferro <Z>=1/E=-2, para <X>=1/E=-1.5 exact; TFIM E/site: %.5f -> %.5f)\n", e_init, e_site);
}

static double smooth_oscillatory_fn(double x, void* ctx) {
    (void)ctx;
    /* Smooth + multi-frequency oscillatory test function (exact integral on [0, 1] known analytically!) */
    return 0.6 * cos(3.0 * x) + 0.4 * sin(7.0 * x) + 0.5 * exp(-1.5 * x);
}

static void test_adaptive_qtci(void) {
    printf("Testing K2 Adaptive Quantics Tensor Cross Interpolation (QTCI on 2^16 = 65536 grid)...\n");
    const size_t nbits = 16u; /* 65,536 grid points! */
    moonlab_qtci_t* q = moonlab_qtci_build(smooth_oscillatory_fn, NULL, 0.0, 1.0, nbits, 8u, 1e-10);
    CHECK(q != NULL);
    /* Verify exponentially fewer function evaluations than dense 65536 grid! */
    CHECK(q->eval_count < 16000u);

    /* Verify pointwise accuracy across 64 spread-out grid indices (< 1e-8)! */
    double max_err = 0.0;
    double n_grid = ldexp(1.0, (int)nbits);
    for (uint64_t k = 0; k < 64u; ++k) {
        uint64_t idx = (k * 1009ULL) & ((1ULL << nbits) - 1ULL);
        double x = ((double)idx + 0.5) / n_grid;
        double ref = smooth_oscillatory_fn(x, NULL);
        double approx = moonlab_qtci_eval_index(q, idx);
        double err = fabs(ref - approx);
        if (err > max_err) max_err = err;
    }
    CHECK(max_err < 1e-8);

    /* Verify O(N chi^2) exact quadrature integral against analytical antiderivative!
     * int_0^1 [0.6 cos(3x) + 0.4 sin(7x) + 0.5 exp(-1.5x)] dx
     * = 0.2 sin(3) + (0.4/7)*(1 - cos(7)) + (0.5/1.5)*(1 - exp(-1.5)) */
    double exact_int = 0.2 * sin(3.0) + (0.4 / 7.0) * (1.0 - cos(7.0)) + (0.5 / 1.5) * (1.0 - exp(-1.5));
    double qtci_int = moonlab_qtci_integrate(q);
    CHECK(fabs(qtci_int - exact_int) < 1e-7);
    printf("  ok (65536 grid compressed in %zu evals, max pointwise err=%.2e, integral err=%.2e)\n",
           q->eval_count, max_err, fabs(qtci_int - exact_int));
    moonlab_qtci_free(q);
}

int main(void) {
    test_hypergraph_planner_and_slicing();
    test_purity_preserving_mpdo();
    test_2d_ipeps_ctmrg();
    test_adaptive_qtci();
    printf("All K2 tensor-network frontier tests passed!\n");
    return 0;
}
