/**
 * @file    fuzz_target_compressed_ooc.c
 * @brief   Surface: K0 Compressed-OOC, Adaptive Router, and Symmetry-Sector
 *          non-dense state backends (`src/backends/nondense/state_backend.h`).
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
    uint8_t flags = fuzz_u8(&p, end);

    moonlab_nd_config_t cfg;
    moonlab_nd_config_default(&cfg);
    cfg.compress_bits = (flags & 1u) ? 16u : 8u;
    cfg.dense_promote_max_qubits = 2u + (size_t)(fuzz_u8(&p, end) % 7u); /* 2..8 */
    cfg.memory_budget_bytes = (size_t)(1u + (fuzz_u8(&p, end) % 64u)) * 1024u;
    cfg.enable_deferred_gates = (flags & 2u) != 0u;

    size_t nq = 1u;
    moonlab_nd_state_t *st = NULL;
    uint8_t kind = mode % 3u;

    if (kind == 0u) {
        nq = 1u + (size_t)(fuzz_u8(&p, end) % 10u);
        st = moonlab_nd_state_create(nq, MOONLAB_STATE_REP_COMPRESSED, &cfg);
    } else if (kind == 1u) {
        nq = 1u + (size_t)(fuzz_u8(&p, end) % 20u);
        st = moonlab_nd_state_create(nq, MOONLAB_STATE_REP_ADAPTIVE, &cfg);
    } else {
        nq = 2u + (size_t)(fuzz_u8(&p, end) % 9u);
        size_t npart = (size_t)(fuzz_u8(&p, end) % (nq + 1u));
        bool spin = (flags & 4u) != 0u && ((nq % 2u) == 0u);
        size_t nup = npart / 2u;
        size_t ndn = npart - nup;
        if (spin && (nup > nq / 2u || ndn > nq / 2u)) {
            spin = false;
        }
        st = moonlab_nd_state_create_sector(nq, npart, spin, nup, ndn, &cfg);
    }
    if (!st) return 0;

    if (flags & 8u) {
        moonlab_bitvec_t bv;
        moonlab_bitvec_zero(&bv);
        for (size_t q = 0; q < nq && q < 20u; q++) {
            if (fuzz_u8(&p, end) & 1u) moonlab_bitvec_set(&bv, q, 1);
        }
        if ((flags & 0x10u) != 0u) {
            /* Probe high-word rejection/truncation in compressed_ooc. */
            bv.words[1] = 1ULL;
        }
        (void)moonlab_nd_set_basis(st, &bv);
    }

    size_t nops = 1u + (size_t)(fuzz_u8(&p, end) % 24u);
    for (size_t i = 0; i < nops && p < end; i++) {
        uint8_t op = fuzz_u8(&p, end);
        size_t q0 = (size_t)(fuzz_u8(&p, end) % nq);
        size_t q1 = (nq > 1u) ? ((q0 + 1u + (size_t)(fuzz_u8(&p, end) % (nq - 1u))) % nq) : 0u;
        double ang = (double)(int8_t)fuzz_u8(&p, end) * 0.1;

        switch (op % 13u) {
        case 0: (void)moonlab_nd_apply_h(st, q0); break;
        case 1: (void)moonlab_nd_apply_x(st, q0); break;
        case 2: (void)moonlab_nd_apply_z(st, q0); break;
        case 3: (void)moonlab_nd_apply_s(st, q0); break;
        case 4: (void)moonlab_nd_apply_t(st, q0); break;
        case 5: (void)moonlab_nd_apply_rx(st, q0, ang); break;
        case 6: (void)moonlab_nd_apply_rz(st, q0, ang); break;
        case 7: if (nq >= 2u) (void)moonlab_nd_apply_cnot(st, q0, q1); break;
        case 8: if (nq >= 2u) (void)moonlab_nd_apply_cz(st, q0, q1); break;
        case 9: if (nq >= 2u) (void)moonlab_nd_apply_givens(st, q0, q1, ang); break;
        case 10: {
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
        case 11: {
            if ((flags & 0x20u) != 0u) {
                /* Non-unitary zeroing probe followed by sample() below. */
                (void)moonlab_nd_apply_1q(st, q0, 0.0, 0.0, 0.0, 0.0);
            } else {
                double c = cos(ang), s = sin(ang);
                (void)moonlab_nd_apply_1q(st, q0, c, -s, s, c);
            }
            break;
        }
        default: {
            if (nq <= 10u) {
                static const moonlab_state_rep_t reps[3] = {
                    MOONLAB_STATE_REP_SPARSE,
                    MOONLAB_STATE_REP_COMPRESSED,
                    MOONLAB_STATE_REP_DENSE
                };
                (void)moonlab_nd_convert(st, reps[fuzz_u8(&p, end) % 3u]);
            }
            break;
        }
        }
    }

    (void)moonlab_nd_flush(st);

    moonlab_nd_telemetry_t tel;
    assert(moonlab_nd_telemetry(st, &tel) == MOONLAB_ND_OK);

    double nsq = 0.0;
    assert(moonlab_nd_norm_sq(st, &nsq) == MOONLAB_ND_OK);

    moonlab_bitvec_t qbv;
    moonlab_bitvec_zero(&qbv);
    for (size_t q = 0; q < nq && q < 20u; q++) {
        if (fuzz_u8(&p, end) & 1u) moonlab_bitvec_set(&qbv, q, 1);
    }
    double _Complex amp = 0.0;
    (void)moonlab_nd_get_amplitude(st, &qbv, &amp);

    moonlab_nd_pauli_t pop = (moonlab_nd_pauli_t)(fuzz_u8(&p, end) % 4u);
    size_t pq = (size_t)(fuzz_u8(&p, end) % nq);
    double ex = 0.0;
    (void)moonlab_nd_expectation_pauli(st, &pop, &pq, 1u, &ex);

    size_t shots = 1u + (size_t)(fuzz_u8(&p, end) % 16u);
    moonlab_bitvec_t out_shots[16];
    (void)moonlab_nd_sample(st, shots, fuzz_u32(&p, end) + 1ULL, out_shots);

    moonlab_nd_state_t *cl = moonlab_nd_state_clone(st);
    moonlab_nd_state_free(cl);
    moonlab_nd_state_free(st);
    return 0;
}
