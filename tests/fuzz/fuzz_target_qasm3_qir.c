/**
 * @file    fuzz_target_qasm3_qir.c
 * @brief   Surface: K5 OpenQASM 3 parser/emitter, QIR LLVM IR emitter, K0 executor,
 *          and QRE / cryptanalysis estimators (`src/ir/circuit_ir.h`).
 */

#include "fuzz_common.h"

#include "ir/circuit_ir.h"

#include <stdlib.h>
#include <string.h>

static void exercise_ir_circuit(const moonlab_ir_circuit_t *c, uint64_t seed)
{
    if (!c) return;

    char *qasm = moonlab_ir_emit_qasm3(c);
    if (qasm) {
        moonlab_ir_circuit_t *reparsed = moonlab_ir_parse_qasm3(qasm);
        moonlab_ir_free(reparsed);
        free(qasm);
    }

    char *qir = moonlab_ir_emit_qir(c, "fuzz_entry");
    free(qir);

    moonlab_ir_circuit_t *cl = moonlab_ir_clone(c);
    moonlab_ir_free(cl);

    moonlab_ftqc_resource_est_t qre;
    (void)moonlab_qre_estimate_circuit(c, 1e-3, 1.0, 1e-4, &qre);

    if (c->num_qubits >= 1u && c->num_qubits <= 10u && c->num_ops <= 64u) {
        moonlab_nd_state_t *st = moonlab_nd_state_create(
            c->num_qubits, MOONLAB_STATE_REP_SPARSE, NULL);
        if (st) {
            uint8_t cbits_out[256] = {0};
            (void)moonlab_ir_execute_k0(c, st, cbits_out, seed);
            moonlab_nd_state_free(st);
        }
    }
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
    const uint8_t *p   = data;
    const uint8_t *end = data + size;

    uint8_t mode = fuzz_u8(&p, end);
    uint64_t seed = ((uint64_t)fuzz_u32(&p, end) << 32) | (uint64_t)fuzz_u32(&p, end);

    int is_qasm_text = (size > 0u && (data[0] == 'O' || data[0] == 'q' ||
                                      data[0] == 'b' || data[0] == '/' ||
                                      data[0] == 'h' || data[0] == 'c' ||
                                      data[0] == '\n'));
    if (is_qasm_text || (mode & 1u) == 0u) {
        /* Raw OpenQASM 3 text parse mode. */
        const uint8_t *src = is_qasm_text ? data : p;
        size_t len = is_qasm_text ? size : (size_t)(end - p);
        char *buf = (char *)malloc(len + 1u);
        if (!buf) return 0;
        if (len > 0u) memcpy(buf, src, len);
        buf[len] = '\0';

        moonlab_ir_circuit_t *c = moonlab_ir_parse_qasm3(buf);
        if (c) {
            exercise_ir_circuit(c, seed);
            moonlab_ir_free(c);
        }
        free(buf);
    } else {
        /* Structured IR builder + QIR/QASM3/K0/QRE/cryptanalysis round-trip. */
        size_t nq = 1u + (size_t)(fuzz_u8(&p, end) % 8u);
        size_t nc = (size_t)(fuzz_u8(&p, end) % 9u);
        moonlab_ir_circuit_t *c = moonlab_ir_create(nq, nc);
        if (!c) return 0;

        size_t nops = (size_t)(fuzz_u8(&p, end) % 33u);
        for (size_t i = 0; i < nops && p < end; i++) {
            moonlab_ir_op_t op;
            memset(&op, 0, sizeof(op));
            op.kind = (moonlab_ir_op_kind_t)(fuzz_u8(&p, end) % 17u);
            op.cond_cbit = -1;
            if (nc > 0u && (fuzz_u8(&p, end) & 3u) == 0u) {
                op.cond_cbit = (int)(fuzz_u8(&p, end) % nc);
                op.cond_val = (int)(fuzz_u8(&p, end) & 1u);
            }
            size_t q0 = (size_t)(fuzz_u8(&p, end) % nq);
            size_t q1 = (nq > 1u) ? ((q0 + 1u + (size_t)(fuzz_u8(&p, end) % (nq - 1u))) % nq) : 0u;
            size_t q2 = (nq > 2u) ? ((q1 + 1u) % nq) : 0u;
            if (q2 == q0 && nq > 2u) q2 = (q2 + 1u) % nq;
            op.angle = (double)(int8_t)fuzz_u8(&p, end) * 0.05;
            op.cbit = nc ? (size_t)(fuzz_u8(&p, end) % nc) : 0u;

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

        exercise_ir_circuit(c, seed);
        moonlab_ir_free(c);

        moonlab_cryptanalysis_report_t cr;
        moonlab_crypto_target_t tgt = (moonlab_crypto_target_t)(mode % 6u);
        size_t pbits = 128u + (size_t)(fuzz_u8(&p, end) % 8u) * 256u;
        (void)moonlab_cryptanalysis_estimate(tgt, pbits, 64.0, &cr);
    }

    return 0;
}
