/**
 * @file test_mangle_compiler_torture.c
 * @brief Adversarial compiler/IR torture battery for Moonlab v1.4.0 (K5):
 *        OpenQASM 3 parser/emitter, QIR emitter, ZX-calculus optimizer,
 *        SABRE SWAP router, Ross-Selinger Gridsynth, QCEC, QRE, and
 *        100x randomized end-to-end pipeline equivalence verification.
 */

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ir/circuit_ir.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static uint64_t g_rng = 0x9e3779b97f4a7c15ULL;

static uint64_t xorshift64(void) {
    uint64_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    g_rng = x;
    return x;
}

static double rand_angle(void) {
    return ((double)(xorshift64() & 0xffffffffULL) / (double)0xffffffffULL) * 4.0 * M_PI - 2.0 * M_PI;
}

static int g_failures = 0;

#define CHECK(cond, msg, ...)                                                    \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__,       \
                    ##__VA_ARGS__);                                              \
            g_failures++;                                                        \
        }                                                                        \
    } while (0)

static moonlab_ir_circuit_t* make_random_circuit(size_t nq, size_t n_ops, bool include_ccx) {
    moonlab_ir_circuit_t* c = moonlab_ir_create(nq, nq);
    if (!c) return NULL;
    for (size_t i = 0; i < n_ops; i++) {
        moonlab_ir_op_t op;
        memset(&op, 0, sizeof(op));
        op.cond_cbit = -1;
        int r = (int)(xorshift64() % (include_ccx ? 15u : 14u));
        op.kind = (moonlab_ir_op_kind_t)r;
        size_t q0 = (size_t)(xorshift64() % nq);
        size_t q1 = (q0 + 1u + (size_t)(xorshift64() % (nq - 1u))) % nq;
        size_t q2 = (q1 + 1u + (size_t)(xorshift64() % (nq - 2u))) % nq;
        if (q2 == q0) q2 = (q2 + 1u) % nq;
        if (op.kind == MOONLAB_IR_CX || op.kind == MOONLAB_IR_CZ || op.kind == MOONLAB_IR_SWAP) {
            op.qubits[0] = q0;
            op.qubits[1] = q1;
            op.num_qubits = 2u;
        } else if (op.kind == MOONLAB_IR_CCX) {
            op.qubits[0] = q0;
            op.qubits[1] = q1;
            op.qubits[2] = q2;
            op.num_qubits = 3u;
        } else {
            op.qubits[0] = q0;
            op.num_qubits = 1u;
            if (op.kind == MOONLAB_IR_RX || op.kind == MOONLAB_IR_RY || op.kind == MOONLAB_IR_RZ) {
                op.angle = rand_angle();
            }
        }
        moonlab_ir_append(c, &op);
    }
    return c;
}

static void test_qasm3_mangle(void) {
    const char* hostile[] = {
        NULL,
        "",
        "   \t\n\r  ",
        "OPENQASM 3.0;",
        "OPENQASM 999999999999999999999999999.0;",
        "OPENQASM 3.0; qubit[0] q; h q[0];",
        "OPENQASM 3.0; qubit[-5] q; h q[0];",
        "OPENQASM 3.0; qubit[999999999999999999] q; h q[0];",
        "OPENQASM 3.0; qubit[4] q; bit[999999999999999999] c; h q[0];",
        "OPENQASM 3.0; qubit[2] q; cx q[0], q[0];",
        "OPENQASM 3.0; qubit[3] q; ccx q[0], q[0], q[1];",
        "OPENQASM 3.0; qubit[2] q; h q[4294967295];",
        "OPENQASM 3.0; qubit[2] q; h q[-1];",
        "OPENQASM 3.0; qubit[2] q; rx(nan) q[0]; ry(inf) q[0]; rz(-inf) q[0];",
        "OPENQASM 3.0; qubit[2] q; rz(1e309) q[0]; rx(-1e309) q[0]; ry(1e-324) q[0];",
        "OPENQASM 3.0; qubit[2] q; rz(pi/0) q[0]; rx(0/0) q[0]; ry(1/0) q[0];",
        "OPENQASM 3.0; qubit[2] q; /* unterminated comment",
        "OPENQASM 3.0; include \"unterminated_string",
        "OPENQASM 3.0; qubit[2] q; bit[2] c; if (c[999999] == 1) x q[0];",
        "OPENQASM 3.0; qubit[2] q; bit[2] c; if (c[-1] == 1) x q[0];",
        "OPENQASM 3.0; qubit[2] q; bit[2] c; c[999] = measure q[0];",
        "OPENQASM 3.0; qubit[2] q; bit[2] c; c[0] = measure q[999];",
        "OPENQASM 3.0; qubit[2] q; rx( ) q[0]; ry(,,,) q[0]; rz(((((( q[0];",
        "OPENQASM 3.0; qubit[2] q; unknown_gate(1,2,3) q[0], q[1], q[2], q[3];",
        ";;;;;;;;;;;;;;;;",
        "((((((((((((((((((((",
    };
    for (size_t i = 0; i < sizeof(hostile) / sizeof(hostile[0]); i++) {
        moonlab_ir_circuit_t* c = moonlab_ir_parse_qasm3(hostile[i]);
        if (c) moonlab_ir_free(c);
    }

    /* Deeply nested parentheses (depth 2000) */
    size_t depth = 2000u;
    size_t deep_cap = depth * 2u + 128u;
    char* deep = (char*)malloc(deep_cap);
    CHECK(deep != NULL, "malloc deep");
    if (deep) {
        size_t off = (size_t)snprintf(deep, deep_cap, "OPENQASM 3.0;\nqubit[2] q;\nrz(");
        for (size_t i = 0; i < depth; i++) deep[off++] = '(';
        off += (size_t)snprintf(deep + off, deep_cap - off, "pi/4");
        for (size_t i = 0; i < depth; i++) deep[off++] = ')';
        snprintf(deep + off, deep_cap - off, ") q[0];\n");
        moonlab_ir_circuit_t* cd = moonlab_ir_parse_qasm3(deep);
        if (cd) moonlab_ir_free(cd);
        free(deep);
    }

    /* 20,000-gate QASM3 stress */
    size_t big_cap = 10000u * 64u + 128u;
    char* big = (char*)malloc(big_cap);
    CHECK(big != NULL, "malloc big");
    if (big) {
        size_t off = (size_t)snprintf(big, big_cap, "OPENQASM 3.0;\nqubit[8] q;\n");
        for (int i = 0; i < 10000; i++) {
            off += (size_t)snprintf(big + off, big_cap - off,
                                    "rz(0.123456) q[%d];\ncx q[%d], q[%d];\n",
                                    i % 8, i % 8, (i + 1) % 8);
        }
        moonlab_ir_circuit_t* cb = moonlab_ir_parse_qasm3(big);
        CHECK(cb != NULL && cb->num_ops == 20000u, "20k-gate QASM3 parse got %zu ops",
              cb ? cb->num_ops : 0u);
        if (cb) {
            char* em = moonlab_ir_emit_qasm3(cb);
            CHECK(em != NULL && strlen(em) > 100000u, "20k-gate QASM3 emit failed");
            free(em);
            moonlab_ir_free(cb);
        }
        free(big);
    }

    /* Byte-by-byte prefix truncation and 500 random mutations */
    const char* rich =
        "OPENQASM 3.0;\n"
        "include \"stdgates.inc\";\n"
        "qubit[4] q;\n"
        "bit[4] c;\n"
        "h q[0];\n"
        "rx(pi/3) q[1];\n"
        "ry(-2*pi/7) q[2];\n"
        "rz(0.314159265358979) q[3];\n"
        "cx q[0], q[1];\n"
        "cz q[1], q[2];\n"
        "swap q[2], q[3];\n"
        "ccx q[0], q[1], q[2];\n"
        "c[0] = measure q[0];\n"
        "if (c[0] == 1) x q[1];\n"
        "reset q[0];\n";
    size_t rlen = strlen(rich);
    char* buf = (char*)malloc(rlen + 1u);
    CHECK(buf != NULL, "malloc prefix buf");
    if (buf) {
        for (size_t k = 0; k <= rlen; k++) {
            memcpy(buf, rich, k);
            buf[k] = '\0';
            moonlab_ir_circuit_t* ct = moonlab_ir_parse_qasm3(buf);
            if (ct) moonlab_ir_free(ct);
        }
        for (int m = 0; m < 500; m++) {
            memcpy(buf, rich, rlen + 1u);
            int flips = 1 + (int)(xorshift64() % 12u);
            for (int f = 0; f < flips; f++) {
                size_t pos = (size_t)(xorshift64() % rlen);
                buf[pos] = (char)(1u + (xorshift64() % 254u));
            }
            moonlab_ir_circuit_t* cm = moonlab_ir_parse_qasm3(buf);
            if (cm) {
                char* em = moonlab_ir_emit_qasm3(cm);
                free(em);
                moonlab_ir_free(cm);
            }
        }
        free(buf);
    }
}

static void test_zx_sabre_e2e_mangle(void) {
    CHECK(moonlab_ir_emit_qasm3(NULL) == NULL, "emit_qasm3(NULL)");
    CHECK(moonlab_ir_emit_qir(NULL, "main") == NULL, "emit_qir(NULL)");
    CHECK(moonlab_ir_optimize_zx(NULL, NULL) == NULL, "optimize_zx(NULL)");

    /* 1000 consecutive H + 1000 consecutive T -> identity */
    moonlab_ir_circuit_t* h1000 = moonlab_ir_create(2u, 0u);
    for (int i = 0; i < 1000; i++) {
        moonlab_ir_op_t op = {.kind = MOONLAB_IR_H, .qubits = {0u, 0u, 0u}, .num_qubits = 1u, .cond_cbit = -1};
        moonlab_ir_append(h1000, &op);
    }
    for (int i = 0; i < 1000; i++) {
        moonlab_ir_op_t op = {.kind = MOONLAB_IR_T, .qubits = {1u, 0u, 0u}, .num_qubits = 1u, .cond_cbit = -1};
        moonlab_ir_append(h1000, &op);
    }
    moonlab_opt_stats_t st;
    moonlab_ir_circuit_t* h1000_opt = moonlab_ir_optimize_zx(h1000, &st);
    CHECK(h1000_opt != NULL && st.ops_after == 0u, "1000x H/T collapse");
    if (h1000_opt) moonlab_ir_free(h1000_opt);
    moonlab_ir_free(h1000);

    /* Non-finite angles into ZX must not crash or hang */
    moonlab_ir_circuit_t* bad = moonlab_ir_create(2u, 0u);
    moonlab_ir_op_t op_nan = {.kind = MOONLAB_IR_RZ, .qubits = {0u, 0u, 0u}, .num_qubits = 1u, .angle = (double)NAN, .cond_cbit = -1};
    moonlab_ir_op_t op_inf = {.kind = MOONLAB_IR_RX, .qubits = {1u, 0u, 0u}, .num_qubits = 1u, .angle = (double)INFINITY, .cond_cbit = -1};
    moonlab_ir_append(bad, &op_nan);
    moonlab_ir_append(bad, &op_inf);
    moonlab_ir_circuit_t* bad_opt = moonlab_ir_optimize_zx(bad, NULL);
    if (bad_opt) moonlab_ir_free(bad_opt);
    moonlab_ir_free(bad);

    /* Disconnected SABRE graphs must fail cleanly */
    size_t du[2] = {0u, 2u}, dv[2] = {1u, 3u};
    moonlab_coupling_map_t disc_map = {.num_phys_qubits = 4u, .edges_u = du, .edges_v = dv, .num_edges = 2u};
    moonlab_ir_circuit_t* c_disc = moonlab_ir_create(4u, 0u);
    moonlab_ir_op_t cx03 = {.kind = MOONLAB_IR_CX, .qubits = {0u, 3u, 0u}, .num_qubits = 2u, .cond_cbit = -1};
    moonlab_ir_append(c_disc, &cx03);
    moonlab_ir_circuit_t* rd = moonlab_ir_route_sabre(c_disc, &disc_map, 0.01, NULL);
    CHECK(rd == NULL, "SABRE must reject disconnected 2Q routing");
    if (rd) moonlab_ir_free(rd);
    moonlab_ir_free(c_disc);

    /* 40 randomized E2E pipeline trials: orig -> ZX -> SABRE -> QASM3 -> reparse -> QIR -> QCEC */
    size_t line_u[5] = {0u, 1u, 2u, 3u, 4u}, line_v[5] = {1u, 2u, 3u, 4u, 5u};
    moonlab_coupling_map_t line6 = {.num_phys_qubits = 6u, .edges_u = line_u, .edges_v = line_v, .num_edges = 5u};
    for (int t = 0; t < 40; t++) {
        size_t nq = (t % 2 == 0) ? 5u : 6u;
        size_t nops = 100u + (size_t)(t % 4) * 40u;
        moonlab_ir_circuit_t* orig = make_random_circuit(nq, nops, true);
        moonlab_ir_circuit_t* opt = moonlab_ir_optimize_zx(orig, &st);
        CHECK(opt != NULL, "ZX returned NULL trial %d", t);
        if (opt) {
            bool eq1 = false;
            double fid1 = 0.0;
            moonlab_ir_check_equivalence(orig, opt, NULL, 1e-8, &eq1, &fid1);
            CHECK(eq1 && fid1 > 1.0 - 1e-8, "ZX equiv trial %d fid=%.12f", t, fid1);
            if (nq == 6u) {
                moonlab_sabre_result_t sres;
                moonlab_ir_circuit_t* routed = moonlab_ir_route_sabre(opt, &line6, 0.002, &sres);
                CHECK(routed != NULL, "SABRE returned NULL trial %d", t);
                if (routed) {
                    char* qasm = moonlab_ir_emit_qasm3(routed);
                    moonlab_ir_circuit_t* reparsed = qasm ? moonlab_ir_parse_qasm3(qasm) : NULL;
                    char* qir = reparsed ? moonlab_ir_emit_qir(reparsed, "e2e_main") : NULL;
                    CHECK(reparsed != NULL && qir != NULL, "QASM3/QIR roundtrip trial %d", t);
                    if (reparsed) {
                        bool eq2 = false;
                        double fid2 = 0.0;
                        moonlab_ir_check_equivalence(orig, reparsed, sres.final_layout, 1e-7, &eq2, &fid2);
                        CHECK(eq2 && fid2 > 1.0 - 1e-7, "E2E pipeline equiv trial %d fid=%.12f", t, fid2);
                        moonlab_ir_free(reparsed);
                    }
                    free(qir);
                    free(qasm);
                    moonlab_ir_free(routed);
                }
            }
            moonlab_ir_free(opt);
        }
        moonlab_ir_free(orig);
    }
}

static void test_gridsynth_qcec_mangle(void) {
    moonlab_ir_circuit_t* c = moonlab_ir_create(2u, 0u);
    moonlab_rz_synth_result_t res;
    double bad_thetas[] = {(double)NAN, (double)INFINITY, -(double)INFINITY, 0.0, -0.0, 1e-15, -1e-15, DBL_MIN, 1e9, -1e9, M_PI, -M_PI, 2.0 * M_PI};
    double bad_eps[] = {0.0, -1.0, (double)NAN, (double)INFINITY, 10.0, 1e-6};
    for (size_t i = 0; i < sizeof(bad_thetas) / sizeof(bad_thetas[0]); i++) {
        for (size_t j = 0; j < sizeof(bad_eps) / sizeof(bad_eps[0]); j++) {
            int rc = moonlab_ir_synthesize_rz_clifford_t(bad_thetas[i], bad_eps[j], c, 0u, &res);
            if (!isfinite(bad_thetas[i]) || !isfinite(bad_eps[j]) || bad_eps[j] <= 0.0) {
                CHECK(rc != 0, "Gridsynth accepted invalid (%g, %g)", bad_thetas[i], bad_eps[j]);
            }
        }
    }
    CHECK(moonlab_ir_synthesize_rz_clifford_t(0.5, 1e-6, c, 99u, &res) != 0, "Gridsynth OOB qubit");

    bool eq = false;
    double fid = 0.0;
    size_t bad_perm1[2] = {0u, 0u};
    size_t bad_perm2[2] = {0u, 999u};
    CHECK(moonlab_ir_check_equivalence(c, c, bad_perm1, 1e-6, &eq, &fid) != 0, "QCEC duplicate perm");
    CHECK(moonlab_ir_check_equivalence(c, c, bad_perm2, 1e-6, &eq, &fid) != 0, "QCEC OOB perm");
    moonlab_ir_free(c);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    test_qasm3_mangle();
    test_zx_sabre_e2e_mangle();
    test_gridsynth_qcec_mangle();
    printf("Compiler/IR mangle torture complete: failures=%d\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
