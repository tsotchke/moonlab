/**
 * @file    fuzz_target_limdd_state.c
 * @brief   Surface: K0 Pauli-LIM Decision Diagram (LIMDD) backend
 *          (`MOONLAB_STATE_REP_LIMDD` in `src/backends/nondense/state_backend.h`).
 */

#include "fuzz_common.h"

#include "backends/nondense/state_backend.h"

#include <assert.h>
#include <complex.h>
#include <math.h>
#include <stdlib.h>

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    const uint8_t *p   = data;
    const uint8_t *end = data + size;

    uint8_t mode = fuzz_u8(&p, end);
    int clifford_only = (mode & 1u) != 0u;
    size_t nq = clifford_only
                    ? (1u + (size_t)(fuzz_u8(&p, end) % 32u))
                    : (1u + (size_t)(fuzz_u8(&p, end) % 10u));

    moonlab_nd_config_t cfg;
    moonlab_nd_config_default(&cfg);

    moonlab_nd_state_t *st = moonlab_nd_state_create(nq, MOONLAB_STATE_REP_LIMDD, &cfg);
    if (!st) return 0;

    if (mode & 2u) {
        moonlab_bitvec_t bv;
        moonlab_bitvec_zero(&bv);
        for (size_t q = 0; q < nq && q < 64u; q++) {
            if (fuzz_u8(&p, end) & 1u) moonlab_bitvec_set(&bv, q, 1);
        }
        (void)moonlab_nd_set_basis(st, &bv);
    }

    size_t max_ops = clifford_only ? 40u : 28u;
    for (size_t i = 0; i < max_ops && p < end; i++) {
        uint8_t op = fuzz_u8(&p, end);
        size_t q0 = (size_t)(fuzz_u8(&p, end) % nq);
        size_t q1 = (nq > 1u) ? ((q0 + 1u + (size_t)(fuzz_u8(&p, end) % (nq - 1u))) % nq) : 0u;
        double ang = (double)(int8_t)fuzz_u8(&p, end) * 0.08;

        if (clifford_only) {
            switch (op % 7u) {
            case 0: (void)moonlab_nd_apply_h(st, q0); break;
            case 1: (void)moonlab_nd_apply_x(st, q0); break;
            case 2: (void)moonlab_nd_apply_y(st, q0); break;
            case 3: (void)moonlab_nd_apply_z(st, q0); break;
            case 4: (void)moonlab_nd_apply_s(st, q0); break;
            case 5: if (nq >= 2u) (void)moonlab_nd_apply_cnot(st, q0, q1); break;
            default: if (nq >= 2u) (void)moonlab_nd_apply_cz(st, q0, q1); break;
            }
        } else {
            switch (op % 15u) {
            case 0: (void)moonlab_nd_apply_h(st, q0); break;
            case 1: (void)moonlab_nd_apply_x(st, q0); break;
            case 2: (void)moonlab_nd_apply_y(st, q0); break;
            case 3: (void)moonlab_nd_apply_z(st, q0); break;
            case 4: (void)moonlab_nd_apply_s(st, q0); break;
            case 5: (void)moonlab_nd_apply_t(st, q0); break;
            case 6: (void)moonlab_nd_apply_rx(st, q0, ang); break;
            case 7: (void)moonlab_nd_apply_ry(st, q0, ang); break;
            case 8: (void)moonlab_nd_apply_rz(st, q0, ang); break;
            case 9: if (nq >= 2u) (void)moonlab_nd_apply_cnot(st, q0, q1); break;
            case 10: if (nq >= 2u) (void)moonlab_nd_apply_cz(st, q0, q1); break;
            case 11: if (nq >= 2u) (void)moonlab_nd_apply_swap(st, q0, q1); break;
            case 12: if (nq >= 2u) (void)moonlab_nd_apply_givens(st, q0, q1, ang); break;
            case 13: {
                if (nq >= 3u) {
                    size_t q2 = (q1 + 1u) % nq;
                    if (q2 == q0) q2 = (q2 + 1u) % nq;
                    if (q2 != q0 && q2 != q1) {
                        size_t ctrls[2] = {q0, q1};
                        (void)moonlab_nd_apply_mcx(st, ctrls, 2u, q2);
                    }
                }
                break;
            }
            default: {
                double c = cos(ang), s = sin(ang);
                (void)moonlab_nd_apply_1q(st, q0, c, -s, s, c);
                break;
            }
            }
        }
    }

    (void)moonlab_nd_flush(st);

    double nsq = 0.0;
    assert(moonlab_nd_norm_sq(st, &nsq) == MOONLAB_ND_OK);

    moonlab_bitvec_t qbv;
    moonlab_bitvec_zero(&qbv);
    for (size_t q = 0; q < nq && q < 32u; q++) {
        if (fuzz_u8(&p, end) & 1u) moonlab_bitvec_set(&qbv, q, 1);
    }
    double _Complex amp = 0.0;
    (void)moonlab_nd_get_amplitude(st, &qbv, &amp);

    size_t n_pauli = 1u + (size_t)(fuzz_u8(&p, end) % (nq < 4u ? nq : 4u));
    moonlab_nd_pauli_t pops[4];
    size_t pq[4];
    for (size_t i = 0; i < n_pauli; i++) {
        pops[i] = (moonlab_nd_pauli_t)(fuzz_u8(&p, end) % 4u);
        pq[i]   = (size_t)(fuzz_u8(&p, end) % nq);
    }
    double ex = 0.0;
    (void)moonlab_nd_expectation_pauli(st, pops, pq, n_pauli, &ex);

    size_t shots = 1u + (size_t)(fuzz_u8(&p, end) % 16u);
    moonlab_bitvec_t out_shots[16];
    (void)moonlab_nd_sample(st, shots, fuzz_u32(&p, end) + 1ULL, out_shots);

    moonlab_nd_telemetry_t tel;
    assert(moonlab_nd_telemetry(st, &tel) == MOONLAB_ND_OK);

    moonlab_nd_state_t *cl = moonlab_nd_state_clone(st);
    if (cl) {
        if (!clifford_only && nq <= 8u) {
            double _Complex ip = 0.0;
            (void)moonlab_nd_inner_product(st, cl, &ip);
        }
        moonlab_nd_state_free(cl);
    }

    moonlab_nd_state_free(st);
    return 0;
}
