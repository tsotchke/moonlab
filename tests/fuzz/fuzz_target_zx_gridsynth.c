/**
 * @file    fuzz_target_zx_gridsynth.c
 * @brief   Surface: K5 ZX/phase-poly optimizer, Clifford+T Rz synthesizer,
 *          SABRE SWAP router, QCEC equivalence checker, and QRE estimator.
 */

#include "fuzz_common.h"

#include "ir/circuit_ir.h"

#include <assert.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    const uint8_t *p   = data;
    const uint8_t *end = data + size;

    uint8_t flags = fuzz_u8(&p, end);
    size_t nq = 1u + (size_t)(fuzz_u8(&p, end) % 5u); /* 1..5 qubits */
    moonlab_ir_circuit_t *c = moonlab_ir_create(nq, 0u);
    if (!c) return 0;

    size_t nops = (size_t)(fuzz_u8(&p, end) % 33u);
    for (size_t i = 0; i < nops && p < end; i++) {
        moonlab_ir_op_t op;
        memset(&op, 0, sizeof(op));
        /* Unitary gates only so QCEC equivalence check stays unitary. */
        uint8_t k = fuzz_u8(&p, end) % 15u;
        op.kind = (moonlab_ir_op_kind_t)k;
        op.cond_cbit = -1;
        size_t q0 = (size_t)(fuzz_u8(&p, end) % nq);
        size_t q1 = (nq > 1u) ? ((q0 + 1u + (size_t)(fuzz_u8(&p, end) % (nq - 1u))) % nq) : 0u;
        size_t q2 = (nq > 2u) ? ((q1 + 1u) % nq) : 0u;
        if (q2 == q0 && nq > 2u) q2 = (q2 + 1u) % nq;

        if ((fuzz_u8(&p, end) & 3u) == 0u) {
            op.angle = (double)(int8_t)(fuzz_u8(&p, end) % 16u) * (M_PI / 4.0);
        } else {
            op.angle = (double)(int8_t)fuzz_u8(&p, end) * 0.1;
        }

        if (op.kind == MOONLAB_IR_CCX) {
            if (nq < 3u) op.kind = MOONLAB_IR_H;
            else {
                op.num_qubits = 3u;
                op.qubits[0] = q0;
                op.qubits[1] = q1;
                op.qubits[2] = q2;
            }
        } else if (op.kind == MOONLAB_IR_CX || op.kind == MOONLAB_IR_CZ || op.kind == MOONLAB_IR_SWAP) {
            if (nq < 2u) op.kind = MOONLAB_IR_H;
            else {
                op.num_qubits = 2u;
                op.qubits[0] = q0;
                op.qubits[1] = q1;
            }
        }
        if (op.num_qubits == 0u) {
            op.num_qubits = 1u;
            op.qubits[0] = q0;
        }
        (void)moonlab_ir_append(c, &op);
    }

    /* 1. Clifford+T Rz synthesis (finite + edge eps/theta probes). */
    double theta = (double)(int16_t)(fuzz_u8(&p, end) | ((uint16_t)fuzz_u8(&p, end) << 8)) * 1e-3;
    double eps = pow(10.0, -(1.0 + (double)(fuzz_u8(&p, end) % 10u))); /* 1e-1 .. 1e-10 */
    if ((flags & 0xC0u) == 0xC0u) {
        /* Edge probe: eps > 2^(2/3) or tiny subnormal eps */
        eps = (flags & 1u) ? 10.0 : 1e-320;
    }
    moonlab_rz_synth_result_t rz_res;
    (void)moonlab_ir_synthesize_rz_clifford_t(theta, eps, c, 0u, &rz_res);

    /* 2. ZX / phase-polynomial optimizer. */
    moonlab_opt_stats_t stats;
    moonlab_ir_circuit_t *opt = moonlab_ir_optimize_zx(c, &stats);

    /* 3. SABRE SWAP router over connected coupling map (P in 2..64, plus P=65 probe). */
    size_t P = (nq < 2u) ? 2u : (nq + (size_t)(fuzz_u8(&p, end) % (65u - nq)));
    if (P > 64u) P = 64u;
    size_t max_edges = 128u;
    size_t *eu = (size_t *)calloc(max_edges, sizeof(size_t));
    size_t *ev = (size_t *)calloc(max_edges, sizeof(size_t));
    if (eu && ev) {
        size_t nedges = 0u;
        for (size_t i = 0; i + 1u < P && nedges < max_edges; i++) {
            eu[nedges] = i;
            ev[nedges] = i + 1u;
            nedges++;
        }
        size_t extra = (size_t)(fuzz_u8(&p, end) % 16u);
        for (size_t k = 0; k < extra && nedges < max_edges; k++) {
            eu[nedges] = (size_t)(fuzz_u8(&p, end) % P);
            ev[nedges] = (size_t)(fuzz_u8(&p, end) % P);
            nedges++;
        }
        moonlab_coupling_map_t map = {
            .num_phys_qubits = P,
            .edges_u = eu,
            .edges_v = ev,
            .num_edges = nedges,
        };
        moonlab_sabre_result_t sres;
        moonlab_ir_circuit_t *routed = moonlab_ir_route_sabre(c, &map, 0.005, &sres);
        moonlab_ir_free(routed);

        /* P > 64 error-path probe must return NULL cleanly. */
        map.num_phys_qubits = 65u;
        assert(moonlab_ir_route_sabre(c, &map, 0.005, &sres) == NULL);
    }
    free(eu);
    free(ev);

    /* 4. QCEC equivalence check (capped nq <= 4 for speed, plus nq=11 error probe). */
    if (opt && nq <= 4u) {
        bool eq = false;
        double pfid = 0.0;
        (void)moonlab_ir_check_equivalence(c, opt, NULL, 1e-4, &eq, &pfid);
    }
    if (flags & 0x20u) {
        moonlab_ir_circuit_t *big11 = moonlab_ir_create(11u, 0u);
        if (big11) {
            bool eq = false;
            double pfid = 0.0;
            assert(moonlab_ir_check_equivalence(big11, big11, NULL, 1e-4, &eq, &pfid) == 0);
            assert(eq);
            moonlab_ir_free(big11);
        }
    }

    /* 5. FTQC QRE estimation. */
    moonlab_ftqc_resource_est_t qre;
    (void)moonlab_qre_estimate_circuit(c, 1e-3, 1.0, 1e-4, &qre);

    moonlab_ir_free(opt);
    moonlab_ir_free(c);
    return 0;
}
