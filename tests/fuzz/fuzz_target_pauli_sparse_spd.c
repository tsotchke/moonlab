/**
 * @file    fuzz_target_pauli_sparse_spd.c
 * @brief   Surface: K1 wide symplectic Pauli algebra & Heisenberg Sparse Pauli
 *          Dynamics (`src/core/pauli_sparse.h`).
 */

#include "fuzz_common.h"

#include "core/pauli_sparse.h"

#include <assert.h>
#include <complex.h>
#include <stdlib.h>

static void fill_pauli(const uint8_t **p, const uint8_t *end,
                       moonlab_pauli_str_t *out, size_t nq)
{
    moonlab_pauli_identity(out);
    size_t nw = 1u + (size_t)(fuzz_u8(p, end) % 5u);
    for (size_t i = 0; i < nw; i++) {
        size_t q = (size_t)(fuzz_u8(p, end) % nq);
        moonlab_pauli_op_t op = (moonlab_pauli_op_t)(fuzz_u8(p, end) % 4u);
        moonlab_pauli_set(out, q, op);
    }
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    const uint8_t *p   = data;
    const uint8_t *end = data + size;

    static const size_t caps[4] = {4u, 8u, 16u, 32u};
    size_t nq  = 1u + (size_t)(fuzz_u8(&p, end) % 128u);
    size_t cap = caps[fuzz_u8(&p, end) % 4u];
    uint8_t mode = fuzz_u8(&p, end);

    moonlab_pauli_str_t pa, pb, pc;
    fill_pauli(&p, end, &pa, nq);
    fill_pauli(&p, end, &pb, nq);
    (void)moonlab_pauli_get(&pa, fuzz_u8(&p, end) % nq);
    (void)moonlab_pauli_weight(&pa);
    (void)moonlab_pauli_is_diagonal(&pa);
    (void)moonlab_pauli_commutes(&pa, &pb);
    uint8_t ph = moonlab_pauli_mul(&pa, &pb, &pc);
    assert(ph < 4u);

    moonlab_pauli_sum_t *sum = moonlab_pauli_sum_create(nq, cap);
    if (!sum) return 0;

    moonlab_spd_config_t cfg;
    moonlab_spd_config_default(&cfg);
    cfg.max_weight = 1u + (size_t)(fuzz_u8(&p, end) % 8u);
    cfg.max_terms  = 8u + (size_t)(fuzz_u8(&p, end) % 249u);
    cfg.coeff_threshold = 1e-6;

    /* Seed initial term */
    (void)moonlab_pauli_sum_add(sum, &pa, 1.0);

    for (size_t step = 0; step < 48u && p < end; step++) {
        uint8_t op = fuzz_u8(&p, end) % 15u;
        size_t q0 = (size_t)(fuzz_u8(&p, end) % nq);
        size_t q1 = (nq > 1u) ? ((q0 + 1u + (size_t)(fuzz_u8(&p, end) % (nq - 1u))) % nq) : 0u;
        double theta = (double)(int8_t)fuzz_u8(&p, end) * 0.05;
        double prob  = (double)(fuzz_u8(&p, end) % 101u) * 0.01;

        switch (op) {
        case 0: {
            moonlab_pauli_str_t pt;
            fill_pauli(&p, end, &pt, nq);
            double _Complex c = ((double)(int8_t)fuzz_u8(&p, end) / 16.0) +
                                ((double)(int8_t)fuzz_u8(&p, end) / 16.0) * I;
            (void)moonlab_pauli_sum_add(sum, &pt, c);
            break;
        }
        case 1: {
            /* Add and immediately cancel to exercise tombstone recycling / churn. */
            moonlab_pauli_str_t pt;
            fill_pauli(&p, end, &pt, nq);
            (void)moonlab_pauli_sum_add(sum, &pt, 1.0);
            (void)moonlab_pauli_sum_add(sum, &pt, -1.0);
            break;
        }
        case 2: (void)moonlab_pauli_sum_get(sum, &pa); break;
        case 3: (void)moonlab_pauli_sum_scale(sum, 0.5); break;
        case 4: (void)moonlab_spd_apply_h(sum, q0); break;
        case 5: (void)moonlab_spd_apply_s(sum, q0); break;
        case 6: (void)moonlab_spd_apply_sdg(sum, q0); break;
        case 7: if (nq >= 2u) (void)moonlab_spd_apply_cnot(sum, q0, q1); break;
        case 8: if (nq >= 2u) (void)moonlab_spd_apply_cz(sum, q0, q1); break;
        case 9: {
            moonlab_pauli_str_t gen;
            fill_pauli(&p, end, &gen, nq);
            (void)moonlab_spd_apply_pauli_rot(sum, &gen, theta, &cfg);
            break;
        }
        case 10: (void)moonlab_spd_apply_depolarizing(sum, q0, prob); break;
        case 11: (void)moonlab_spd_apply_dephasing(sum, q0, prob * 0.5); break;
        case 12: (void)moonlab_spd_apply_amplitude_damping(sum, q0, prob); break;
        case 13: (void)moonlab_pauli_sum_l1_norm(sum); break;
        default: (void)moonlab_spd_expect_zero(sum); break;
        }
    }

    moonlab_pauli_term_t exported[32];
    (void)moonlab_pauli_sum_export(sum, exported, 32u);

    moonlab_pauli_sum_t *cl = moonlab_pauli_sum_clone(sum);
    if (cl) {
        if (sum->count <= 16u) {
            moonlab_pauli_sum_t *prod = moonlab_pauli_sum_mul(sum, cl, 1e-8);
            moonlab_pauli_sum_free(prod);
        }
        moonlab_pauli_sum_free(cl);
    }
    moonlab_pauli_sum_free(sum);

    if (mode & 1u) {
        size_t rows = 1u + (size_t)(fuzz_u8(&p, end) % 3u);
        size_t cols = 1u + (size_t)(fuzz_u8(&p, end) % 3u);
        size_t steps = 1u + (size_t)(fuzz_u8(&p, end) % 3u);
        moonlab_pauli_str_t obs;
        moonlab_pauli_identity(&obs);
        moonlab_pauli_set(&obs, 0u, MOONLAB_P_Z);
        double ex = 0.0, tb = 0.0;
        size_t ft = 0u;
        (void)moonlab_spd_tfim_2d_quench(
            rows, cols, 1.0, 0.8, 0.05, steps, 0.01, &obs, &cfg, &ex, &tb, &ft);
    }

    return 0;
}
