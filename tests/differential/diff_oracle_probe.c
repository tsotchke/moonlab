/*
 * diff_oracle_probe.c -- Self-contained C probe binary for Moonlab's 5 external
 * cross-differential oracles (Qiskit, Stim, PyMatching, QuTiP, SciPy) and
 * isolated pre-merge P0 regression probes.
 *
 * Outputs structured JSON to stdout. Every --probe-p0 invocation runs a single
 * minimal trigger in isolation so crashes/ASan/UBSan/timeouts do not affect
 * other tests.
 */

#define _POSIX_C_SOURCE 200809L

#include <complex.h>
#include <ctype.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../../src/quantum/state.h"
#include "../../src/quantum/gates.h"
#include "../../src/algorithms/tensor_network/ca_mps.h"
#include "../../src/algorithms/tensor_network/tn_state.h"
#include "../../src/algorithms/tensor_network/tn_gates.h"
#include "../../src/algorithms/tensor_network/tensor.h"
#include "../../src/algorithms/tensor_network/dmrg.h"
#include "../../src/algorithms/tensor_network/tdvp.h"
#include "../../src/algorithms/tensor_network/tn_frontier.h"
#include "../../src/algorithms/dynamics/open_systems.h"
#include "../../src/algorithms/vqe.h"
#include "../../src/ir/circuit_ir.h"
#include "../../src/backends/nondense/state_backend.h"
#include "../../src/backends/clifford/clifford.h"
#include "../../src/backends/clifford/pauli_frame.h"
#include "../../src/core/pauli_sparse.h"
#include "../../src/crypto/pqc_suite.h"
#include "../../src/qec/stim_circuit.h"
#include "../../src/qec/stim_dem.h"
#include "../../src/qec/mwpm_decoder.h"
#include "../../src/qec/qldpc_decoders.h"

#ifdef QSIM_DIFF_HAS_CUDA
#include "../../src/optimization/gpu/gpu_backend.h"
#endif

#ifdef QSIM_DIFF_HAS_MPI
#include <mpi.h>
#include "../../src/distributed/mpi_bridge.h"
#include "../../src/distributed/state_partition.h"
#include "../../src/distributed/distributed_gates.h"
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ========================================================================= */
/* Utilities                                                                 */
/* ========================================================================= */

static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz ? sz : 1);
    if (!p) {
        fprintf(stderr, "diff_oracle_probe: OOM (%zu x %zu)\n", n, sz);
        exit(2);
    }
    return p;
}

static char *read_text_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    char *buf = (char *)xcalloc((size_t)sz + 1u, 1u);
    size_t got = fread(buf, 1u, (size_t)sz, f);
    fclose(f);
    buf[got] = '\0';
    if (out_len) *out_len = got;
    return buf;
}

static void print_json_escaped(const char *s) {
    putchar('"');
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
            switch (*p) {
                case '\\': printf("\\\\"); break;
                case '"':  printf("\\\""); break;
                case '\n': printf("\\n"); break;
                case '\r': printf("\\r"); break;
                case '\t': printf("\\t"); break;
                default:
                    if (*p < 0x20) printf("\\u%04x", (unsigned)*p);
                    else putchar((int)*p);
                    break;
            }
        }
    }
    putchar('"');
}

static void print_double_json(double v) {
    if (isnan(v) || isinf(v)) printf("null");
    else printf("%.17g", v);
}

static void print_complex_arrays(const double _Complex *amps, size_t dim) {
    printf("\"amps_re\":[");
    for (size_t i = 0; i < dim; ++i) {
        if (i) putchar(',');
        print_double_json(creal(amps[i]));
    }
    printf("],\"amps_im\":[");
    for (size_t i = 0; i < dim; ++i) {
        if (i) putchar(',');
        print_double_json(cimag(amps[i]));
    }
    printf("],\"probs\":[");
    for (size_t i = 0; i < dim; ++i) {
        if (i) putchar(',');
        double r = creal(amps[i]), im = cimag(amps[i]);
        print_double_json(r * r + im * im);
    }
    putchar(']');
}

static size_t bitrev(size_t idx, int n) {
    size_t r = 0;
    for (int i = 0; i < n; ++i) {
        r = (r << 1) | ((idx >> i) & 1u);
    }
    return r;
}

static const char *get_arg(int argc, char **argv, const char *flag, const char *def) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (strcmp(argv[i], flag) == 0) return argv[i + 1];
    }
    return def;
}

static bool has_flag(int argc, char **argv, const char *flag) {
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], flag) == 0) return true;
    }
    return false;
}

static int parse_pauli_char(char ch) {
    switch (toupper((unsigned char)ch)) {
        case 'I': return 0;
        case 'X': return 1;
        case 'Y': return 2;
        case 'Z': return 3;
        default: return -1;
    }
}

/* ========================================================================= */
/* Gate Ops Parser                                                           */
/* ========================================================================= */

typedef struct {
    char name[24];
    int q[3];
    double a[3];
    int nq;
    int na;
} parsed_op_t;

static int parse_ops_string(const char *ops_str, parsed_op_t **out_ops, size_t *out_n) {
    if (!ops_str || !*ops_str) {
        *out_ops = NULL;
        *out_n = 0;
        return 0;
    }
    char *copy = strdup(ops_str);
    if (!copy) return -1;
    size_t cap = 32, cnt = 0;
    parsed_op_t *ops = (parsed_op_t *)xcalloc(cap, sizeof(parsed_op_t));

    char *save_semi = NULL;
    for (char *tok = strtok_r(copy, ";", &save_semi); tok; tok = strtok_r(NULL, ";", &save_semi)) {
        while (*tok && isspace((unsigned char)*tok)) tok++;
        if (!*tok) continue;
        char *save_sp = NULL;
        char *cmd = strtok_r(tok, " \t", &save_sp);
        if (!cmd) continue;

        if (cnt == cap) {
            cap *= 2;
            ops = (parsed_op_t *)realloc(ops, cap * sizeof(parsed_op_t));
            if (!ops) { free(copy); return -1; }
        }
        parsed_op_t op;
        memset(&op, 0, sizeof(op));
        snprintf(op.name, sizeof(op.name), "%s", cmd);

        char *args[8];
        int nargs = 0;
        while (nargs < 8) {
            char *a = strtok_r(NULL, " \t,", &save_sp);
            if (!a) break;
            args[nargs++] = a;
        }
        if (strcmp(cmd, "hadamard_all") == 0) {
            op.nq = 0; op.na = 0;
        } else if (strcmp(cmd, "h") == 0 || strcmp(cmd, "x") == 0 || strcmp(cmd, "y") == 0 ||
                   strcmp(cmd, "z") == 0 || strcmp(cmd, "s") == 0 || strcmp(cmd, "sdg") == 0 ||
                   strcmp(cmd, "t") == 0 || strcmp(cmd, "tdg") == 0) {
            if (nargs < 1) { free(ops); free(copy); return -1; }
            op.nq = 1; op.q[0] = atoi(args[0]);
        } else if (strcmp(cmd, "rx") == 0 || strcmp(cmd, "ry") == 0 ||
                   strcmp(cmd, "rz") == 0 || strcmp(cmd, "p") == 0) {
            if (nargs < 2) { free(ops); free(copy); return -1; }
            op.nq = 1; op.q[0] = atoi(args[0]);
            op.na = 1; op.a[0] = strtod(args[1], NULL);
        } else if (strcmp(cmd, "u3") == 0) {
            if (nargs < 4) { free(ops); free(copy); return -1; }
            op.nq = 1; op.q[0] = atoi(args[0]);
            op.na = 3;
            op.a[0] = strtod(args[1], NULL);
            op.a[1] = strtod(args[2], NULL);
            op.a[2] = strtod(args[3], NULL);
        } else if (strcmp(cmd, "cx") == 0 || strcmp(cmd, "cnot") == 0 ||
                   strcmp(cmd, "cz") == 0 || strcmp(cmd, "cy") == 0 ||
                   strcmp(cmd, "swap") == 0) {
            if (nargs < 2) { free(ops); free(copy); return -1; }
            op.nq = 2; op.q[0] = atoi(args[0]); op.q[1] = atoi(args[1]);
        } else if (strcmp(cmd, "cp") == 0 || strcmp(cmd, "crx") == 0 ||
                   strcmp(cmd, "cry") == 0 || strcmp(cmd, "crz") == 0 ||
                   strcmp(cmd, "givens") == 0) {
            if (nargs < 3) { free(ops); free(copy); return -1; }
            op.nq = 2; op.q[0] = atoi(args[0]); op.q[1] = atoi(args[1]);
            op.na = 1; op.a[0] = strtod(args[2], NULL);
        } else if (strcmp(cmd, "ccx") == 0 || strcmp(cmd, "toffoli") == 0 ||
                   strcmp(cmd, "cswap") == 0 || strcmp(cmd, "fredkin") == 0) {
            if (nargs < 3) { free(ops); free(copy); return -1; }
            op.nq = 3; op.q[0] = atoi(args[0]); op.q[1] = atoi(args[1]); op.q[2] = atoi(args[2]);
        } else {
            fprintf(stderr, "unknown op: %s\n", cmd);
            free(ops); free(copy); return -1;
        }
        ops[cnt++] = op;
    }
    free(copy);
    *out_ops = ops;
    *out_n = cnt;
    return 0;
}

static void build_controlled_1q_matrix(double _Complex u00, double _Complex u01,
                                       double _Complex u10, double _Complex u11,
                                       double _Complex out_u4[16]) {
    memset(out_u4, 0, 16 * sizeof(double _Complex));
    out_u4[0 * 4 + 0] = 1.0;
    out_u4[1 * 4 + 1] = 1.0;
    out_u4[2 * 4 + 2] = u00;
    out_u4[2 * 4 + 3] = u01;
    out_u4[3 * 4 + 2] = u10;
    out_u4[3 * 4 + 3] = u11;
}

/* ========================================================================= */
/* Oracle 1 Probes: dense, tn_mps, ca_mps, nondense, qasm3                   */
/* ========================================================================= */

static int probe_dense(int argc, char **argv) {
    int n = atoi(get_arg(argc, argv, "--n", "2"));
    const char *ops_str = get_arg(argc, argv, "--ops", "");
    parsed_op_t *ops = NULL;
    size_t nops = 0;
    if (parse_ops_string(ops_str, &ops, &nops) != 0) return 2;

    quantum_state_t *st = quantum_state_create(n);
    if (!st) { free(ops); return 3; }

    for (size_t i = 0; i < nops; ++i) {
        const parsed_op_t *op = &ops[i];
        qs_error_t rc = QS_SUCCESS;
        if (!strcmp(op->name, "hadamard_all")) {
            for (int q = 0; q < n && rc == QS_SUCCESS; ++q) rc = gate_hadamard(st, q);
        }
        else if (!strcmp(op->name, "h")) rc = gate_hadamard(st, op->q[0]);
        else if (!strcmp(op->name, "x")) rc = gate_pauli_x(st, op->q[0]);
        else if (!strcmp(op->name, "y")) rc = gate_pauli_y(st, op->q[0]);
        else if (!strcmp(op->name, "z")) rc = gate_pauli_z(st, op->q[0]);
        else if (!strcmp(op->name, "s")) rc = gate_s(st, op->q[0]);
        else if (!strcmp(op->name, "sdg")) rc = gate_s_dagger(st, op->q[0]);
        else if (!strcmp(op->name, "t")) rc = gate_t(st, op->q[0]);
        else if (!strcmp(op->name, "tdg")) rc = gate_t_dagger(st, op->q[0]);
        else if (!strcmp(op->name, "rx")) rc = gate_rx(st, op->q[0], op->a[0]);
        else if (!strcmp(op->name, "ry")) rc = gate_ry(st, op->q[0], op->a[0]);
        else if (!strcmp(op->name, "rz")) rc = gate_rz(st, op->q[0], op->a[0]);
        else if (!strcmp(op->name, "p")) rc = gate_phase(st, op->q[0], op->a[0]);
        else if (!strcmp(op->name, "u3")) rc = gate_u3(st, op->q[0], op->a[0], op->a[1], op->a[2]);
        else if (!strcmp(op->name, "cx") || !strcmp(op->name, "cnot")) rc = gate_cnot(st, op->q[0], op->q[1]);
        else if (!strcmp(op->name, "cz")) rc = gate_cz(st, op->q[0], op->q[1]);
        else if (!strcmp(op->name, "cy")) rc = gate_cy(st, op->q[0], op->q[1]);
        else if (!strcmp(op->name, "swap")) rc = gate_swap(st, op->q[0], op->q[1]);
        else if (!strcmp(op->name, "cp")) rc = gate_cphase(st, op->q[0], op->q[1], op->a[0]);
        else if (!strcmp(op->name, "crx")) rc = gate_crx(st, op->q[0], op->q[1], op->a[0]);
        else if (!strcmp(op->name, "cry")) rc = gate_cry(st, op->q[0], op->q[1], op->a[0]);
        else if (!strcmp(op->name, "crz")) rc = gate_crz(st, op->q[0], op->q[1], op->a[0]);
        else if (!strcmp(op->name, "ccx") || !strcmp(op->name, "toffoli")) rc = gate_toffoli(st, op->q[0], op->q[1], op->q[2]);
        else if (!strcmp(op->name, "cswap") || !strcmp(op->name, "fredkin")) rc = gate_fredkin(st, op->q[0], op->q[1], op->q[2]);
        if (rc != QS_SUCCESS) { quantum_state_destroy(st); free(ops); return 4; }
    }

    printf("{\"probe\":\"dense\",\"n\":%d,\"dim\":%zu,", n, st->state_dim);
    print_complex_arrays(st->amplitudes, st->state_dim);
    printf("}\n");

    quantum_state_destroy(st);
    free(ops);
    return 0;
}

static int probe_tn_mps(int argc, char **argv) {
    int n = atoi(get_arg(argc, argv, "--n", "2"));
    uint32_t chi = (uint32_t)atoi(get_arg(argc, argv, "--chi", "64"));
    const char *ops_str = get_arg(argc, argv, "--ops", "");
    parsed_op_t *ops = NULL;
    size_t nops = 0;
    if (parse_ops_string(ops_str, &ops, &nops) != 0) return 2;

    tn_state_config_t cfg = tn_state_config_create(chi, 1e-14);
    tn_mps_state_t *mps = tn_mps_create_zero((uint32_t)n, &cfg);
    if (!mps) { free(ops); return 3; }

    for (size_t i = 0; i < nops; ++i) {
        const parsed_op_t *op = &ops[i];
        int rc = 0;
        if (!strcmp(op->name, "hadamard_all")) rc = tn_apply_h_all(mps);
        else if (!strcmp(op->name, "h")) rc = tn_apply_h(mps, (uint32_t)op->q[0]);
        else if (!strcmp(op->name, "x")) rc = tn_apply_x(mps, (uint32_t)op->q[0]);
        else if (!strcmp(op->name, "y")) rc = tn_apply_y(mps, (uint32_t)op->q[0]);
        else if (!strcmp(op->name, "z")) rc = tn_apply_z(mps, (uint32_t)op->q[0]);
        else if (!strcmp(op->name, "s")) rc = tn_apply_s(mps, (uint32_t)op->q[0]);
        else if (!strcmp(op->name, "sdg")) rc = tn_apply_gate_1q(mps, (uint32_t)op->q[0], &TN_GATE_SDG);
        else if (!strcmp(op->name, "t")) rc = tn_apply_t(mps, (uint32_t)op->q[0]);
        else if (!strcmp(op->name, "tdg")) rc = tn_apply_gate_1q(mps, (uint32_t)op->q[0], &TN_GATE_TDG);
        else if (!strcmp(op->name, "rx")) rc = tn_apply_rx(mps, (uint32_t)op->q[0], op->a[0]);
        else if (!strcmp(op->name, "ry")) rc = tn_apply_ry(mps, (uint32_t)op->q[0], op->a[0]);
        else if (!strcmp(op->name, "rz")) rc = tn_apply_rz(mps, (uint32_t)op->q[0], op->a[0]);
        else if (!strcmp(op->name, "p")) {
            tn_gate_1q_t gp = tn_gate_phase(op->a[0]);
            rc = tn_apply_gate_1q(mps, (uint32_t)op->q[0], &gp);
        } else if (!strcmp(op->name, "u3")) {
            tn_gate_1q_t gu = tn_gate_u3(op->a[0], op->a[1], op->a[2]);
            rc = tn_apply_gate_1q(mps, (uint32_t)op->q[0], &gu);
        } else if (!strcmp(op->name, "cx") || !strcmp(op->name, "cnot")) rc = tn_apply_cnot(mps, (uint32_t)op->q[0], (uint32_t)op->q[1]);
        else if (!strcmp(op->name, "cz")) rc = tn_apply_cz(mps, (uint32_t)op->q[0], (uint32_t)op->q[1]);
        else if (!strcmp(op->name, "swap")) rc = tn_apply_swap(mps, (uint32_t)op->q[0], (uint32_t)op->q[1]);
        else if (!strcmp(op->name, "cp")) {
            tn_gate_2q_t gc = tn_gate_cphase(op->a[0]);
            rc = tn_apply_gate_2q(mps, (uint32_t)op->q[0], (uint32_t)op->q[1], &gc, NULL);
        } else if (!strcmp(op->name, "crz")) {
            tn_gate_2q_t gc = tn_gate_crz(op->a[0]);
            rc = tn_apply_gate_2q(mps, (uint32_t)op->q[0], (uint32_t)op->q[1], &gc, NULL);
        } else if (!strcmp(op->name, "crx") || !strcmp(op->name, "cry") || !strcmp(op->name, "cy")) {
            tn_gate_2q_t gc;
            double _Complex u4[16];
            if (!strcmp(op->name, "cy")) build_controlled_1q_matrix(0.0, -1.0 * I, 1.0 * I, 0.0, u4);
            else if (!strcmp(op->name, "crx")) {
                double c = cos(op->a[0] * 0.5), s = sin(op->a[0] * 0.5);
                build_controlled_1q_matrix(c, -I * s, -I * s, c, u4);
            } else {
                double c = cos(op->a[0] * 0.5), s = sin(op->a[0] * 0.5);
                build_controlled_1q_matrix(c, -s, s, c, u4);
            }
            memcpy(gc.elements, u4, sizeof(u4));
            rc = tn_apply_gate_2q(mps, (uint32_t)op->q[0], (uint32_t)op->q[1], &gc, NULL);
        } else if (!strcmp(op->name, "ccx") || !strcmp(op->name, "toffoli")) {
            rc = tn_apply_toffoli(mps, (uint32_t)op->q[0], (uint32_t)op->q[1], (uint32_t)op->q[2]);
        } else {
            tn_mps_free(mps); free(ops); return 4;
        }
        if (rc != 0) { tn_mps_free(mps); free(ops); return 5; }
    }

    size_t dim = (size_t)1u << n;
    double _Complex *be = (double _Complex *)xcalloc(dim, sizeof(double _Complex));
    double _Complex *le = (double _Complex *)xcalloc(dim, sizeof(double _Complex));
    if (tn_mps_to_statevector(mps, be) != TN_STATE_SUCCESS) {
        free(be); free(le); tn_mps_free(mps); free(ops); return 6;
    }
    for (size_t i = 0; i < dim; ++i) le[bitrev(i, n)] = be[i];

    printf("{\"probe\":\"tn_mps\",\"n\":%d,\"dim\":%zu,\"max_bond\":%u,\"trunc_err\":%.17g,",
           n, dim, tn_mps_max_bond_dim(mps), mps->cumulative_truncation_error);
    print_complex_arrays(le, dim);
    printf("}\n");

    free(be); free(le); tn_mps_free(mps); free(ops);
    return 0;
}

static int probe_ca_mps(int argc, char **argv) {
    int n = atoi(get_arg(argc, argv, "--n", "3"));
    uint32_t chi = (uint32_t)atoi(get_arg(argc, argv, "--chi", "32"));
    const char *ops_str = get_arg(argc, argv, "--ops", "");
    const char *paulis_str = get_arg(argc, argv, "--paulis", "");

    parsed_op_t *ops = NULL;
    size_t nops = 0;
    if (parse_ops_string(ops_str, &ops, &nops) != 0) return 2;

    moonlab_ca_mps_t *s = moonlab_ca_mps_create((uint32_t)n, chi);
    if (!s) { free(ops); return 3; }

    for (size_t i = 0; i < nops; ++i) {
        const parsed_op_t *op = &ops[i];
        ca_mps_error_t rc = CA_MPS_SUCCESS;
        if (!strcmp(op->name, "hadamard_all")) {
            for (int q = 0; q < n && rc == CA_MPS_SUCCESS; ++q) rc = moonlab_ca_mps_h(s, (uint32_t)q);
        }
        else if (!strcmp(op->name, "h")) rc = moonlab_ca_mps_h(s, (uint32_t)op->q[0]);
        else if (!strcmp(op->name, "x")) rc = moonlab_ca_mps_x(s, (uint32_t)op->q[0]);
        else if (!strcmp(op->name, "y")) rc = moonlab_ca_mps_y(s, (uint32_t)op->q[0]);
        else if (!strcmp(op->name, "z")) rc = moonlab_ca_mps_z(s, (uint32_t)op->q[0]);
        else if (!strcmp(op->name, "s")) rc = moonlab_ca_mps_s(s, (uint32_t)op->q[0]);
        else if (!strcmp(op->name, "sdg")) rc = moonlab_ca_mps_sdag(s, (uint32_t)op->q[0]);
        else if (!strcmp(op->name, "t")) rc = moonlab_ca_mps_t_gate(s, (uint32_t)op->q[0]);
        else if (!strcmp(op->name, "tdg")) rc = moonlab_ca_mps_t_dagger(s, (uint32_t)op->q[0]);
        else if (!strcmp(op->name, "rx")) rc = moonlab_ca_mps_rx(s, (uint32_t)op->q[0], op->a[0]);
        else if (!strcmp(op->name, "ry")) rc = moonlab_ca_mps_ry(s, (uint32_t)op->q[0], op->a[0]);
        else if (!strcmp(op->name, "rz")) rc = moonlab_ca_mps_rz(s, (uint32_t)op->q[0], op->a[0]);
        else if (!strcmp(op->name, "p")) rc = moonlab_ca_mps_phase(s, (uint32_t)op->q[0], op->a[0]);
        else if (!strcmp(op->name, "u3")) rc = moonlab_ca_mps_u3(s, (uint32_t)op->q[0], op->a[0], op->a[1], op->a[2]);
        else if (!strcmp(op->name, "cx") || !strcmp(op->name, "cnot")) rc = moonlab_ca_mps_cnot(s, (uint32_t)op->q[0], (uint32_t)op->q[1]);
        else if (!strcmp(op->name, "cz")) rc = moonlab_ca_mps_cz(s, (uint32_t)op->q[0], (uint32_t)op->q[1]);
        else if (!strcmp(op->name, "swap")) rc = moonlab_ca_mps_swap(s, (uint32_t)op->q[0], (uint32_t)op->q[1]);
        else if (!strcmp(op->name, "crx")) rc = moonlab_ca_mps_crx(s, (uint32_t)op->q[0], (uint32_t)op->q[1], op->a[0]);
        else if (!strcmp(op->name, "cry")) rc = moonlab_ca_mps_cry(s, (uint32_t)op->q[0], (uint32_t)op->q[1], op->a[0]);
        else if (!strcmp(op->name, "crz")) rc = moonlab_ca_mps_crz(s, (uint32_t)op->q[0], (uint32_t)op->q[1], op->a[0]);
        else if (!strcmp(op->name, "ccx") || !strcmp(op->name, "toffoli")) rc = moonlab_ca_mps_toffoli(s, (uint32_t)op->q[0], (uint32_t)op->q[1], (uint32_t)op->q[2]);
        else if (!strcmp(op->name, "cswap") || !strcmp(op->name, "fredkin")) rc = moonlab_ca_mps_fredkin(s, (uint32_t)op->q[0], (uint32_t)op->q[1], (uint32_t)op->q[2]);
        else rc = CA_MPS_ERR_INVALID;
        if (rc != CA_MPS_SUCCESS) { moonlab_ca_mps_free(s); free(ops); return 4; }
    }

    printf("{\"probe\":\"ca_mps\",\"n\":%d,\"norm\":%.17g,\"cur_bond\":%u,\"prob_z\":[",
           n, moonlab_ca_mps_norm(s), moonlab_ca_mps_current_bond_dim(s));
    for (int q = 0; q < n; ++q) {
        double pz = 0.0;
        moonlab_ca_mps_prob_z(s, (uint32_t)q, &pz);
        if (q) putchar(',');
        print_double_json(pz);
    }
    printf("],\"expvals\":[");
    if (paulis_str && *paulis_str) {
        char *pcopy = strdup(paulis_str);
        uint8_t *pbuf = (uint8_t *)xcalloc((size_t)n, 1u);
        char *save_p = NULL;
        int idx = 0;
        for (char *pt = strtok_r(pcopy, ",", &save_p); pt; pt = strtok_r(NULL, ",", &save_p)) {
            if ((int)strlen(pt) != n) { free(pbuf); free(pcopy); moonlab_ca_mps_free(s); free(ops); return 5; }
            for (int q = 0; q < n; ++q) {
                int pv = parse_pauli_char(pt[q]);
                if (pv < 0) { free(pbuf); free(pcopy); moonlab_ca_mps_free(s); free(ops); return 5; }
                pbuf[q] = (uint8_t)pv;
            }
            double _Complex ev = 0.0;
            moonlab_ca_mps_expect_pauli(s, pbuf, &ev);
            if (idx++) putchar(',');
            print_double_json(creal(ev));
        }
        free(pbuf);
        free(pcopy);
    }
    printf("]}\n");

    moonlab_ca_mps_free(s);
    free(ops);
    return 0;
}

static moonlab_state_rep_t parse_rep(const char *s, uint8_t *out_bits) {
    *out_bits = 16;
    if (!strcmp(s, "dense")) return MOONLAB_STATE_REP_DENSE;
    if (!strcmp(s, "sparse")) return MOONLAB_STATE_REP_SPARSE;
    if (!strcmp(s, "sector")) return MOONLAB_STATE_REP_SYMMETRY_SECTOR;
    if (!strcmp(s, "limdd")) return MOONLAB_STATE_REP_LIMDD;
    if (!strcmp(s, "compressed8")) { *out_bits = 8; return MOONLAB_STATE_REP_COMPRESSED; }
    if (!strcmp(s, "compressed16")) { *out_bits = 16; return MOONLAB_STATE_REP_COMPRESSED; }
    if (!strcmp(s, "compressed")) { *out_bits = 16; return MOONLAB_STATE_REP_COMPRESSED; }
    if (!strcmp(s, "adaptive")) return MOONLAB_STATE_REP_ADAPTIVE;
    return MOONLAB_STATE_REP_DENSE;
}

static int apply_ops_nondense(moonlab_nd_state_t *st, int n, const parsed_op_t *ops, size_t nops) {
    for (size_t i = 0; i < nops; ++i) {
        const parsed_op_t *op = &ops[i];
        moonlab_nd_status_t rc = MOONLAB_ND_OK;
        if (!strcmp(op->name, "hadamard_all")) {
            for (int q = 0; q < n && rc == MOONLAB_ND_OK; ++q) rc = moonlab_nd_apply_h(st, (size_t)q);
        }
        else if (!strcmp(op->name, "h")) rc = moonlab_nd_apply_h(st, (size_t)op->q[0]);
        else if (!strcmp(op->name, "x")) rc = moonlab_nd_apply_x(st, (size_t)op->q[0]);
        else if (!strcmp(op->name, "y")) rc = moonlab_nd_apply_1q(st, (size_t)op->q[0], 0.0, -1.0 * I, 1.0 * I, 0.0);
        else if (!strcmp(op->name, "z")) rc = moonlab_nd_apply_z(st, (size_t)op->q[0]);
        else if (!strcmp(op->name, "s")) rc = moonlab_nd_apply_s(st, (size_t)op->q[0]);
        else if (!strcmp(op->name, "sdg")) rc = moonlab_nd_apply_1q(st, (size_t)op->q[0], 1.0, 0.0, 0.0, -1.0 * I);
        else if (!strcmp(op->name, "t")) rc = moonlab_nd_apply_t(st, (size_t)op->q[0]);
        else if (!strcmp(op->name, "tdg")) rc = moonlab_nd_apply_1q(st, (size_t)op->q[0], 1.0, 0.0, 0.0, cexp(-I * M_PI / 4.0));
        else if (!strcmp(op->name, "rx")) rc = moonlab_nd_apply_rx(st, (size_t)op->q[0], op->a[0]);
        else if (!strcmp(op->name, "ry")) rc = moonlab_nd_apply_ry(st, (size_t)op->q[0], op->a[0]);
        else if (!strcmp(op->name, "rz")) rc = moonlab_nd_apply_rz(st, (size_t)op->q[0], op->a[0]);
        else if (!strcmp(op->name, "p")) rc = moonlab_nd_apply_1q(st, (size_t)op->q[0], 1.0, 0.0, 0.0, cexp(I * op->a[0]));
        else if (!strcmp(op->name, "u3")) {
            double c = cos(op->a[0] * 0.5), sn = sin(op->a[0] * 0.5);
            rc = moonlab_nd_apply_1q(st, (size_t)op->q[0],
                                     c, -cexp(I * op->a[2]) * sn,
                                     cexp(I * op->a[1]) * sn, cexp(I * (op->a[1] + op->a[2])) * c);
        } else if (!strcmp(op->name, "cx") || !strcmp(op->name, "cnot")) rc = moonlab_nd_apply_cnot(st, (size_t)op->q[0], (size_t)op->q[1]);
        else if (!strcmp(op->name, "cz")) rc = moonlab_nd_apply_cz(st, (size_t)op->q[0], (size_t)op->q[1]);
        else if (!strcmp(op->name, "swap")) rc = moonlab_nd_apply_swap(st, (size_t)op->q[0], (size_t)op->q[1]);
        else if (!strcmp(op->name, "givens")) rc = moonlab_nd_apply_givens(st, (size_t)op->q[0], (size_t)op->q[1], op->a[0]);
        else if (!strcmp(op->name, "cp") || !strcmp(op->name, "crx") ||
                 !strcmp(op->name, "cry") || !strcmp(op->name, "crz") || !strcmp(op->name, "cy")) {
            double _Complex u4[16];
            if (!strcmp(op->name, "cp")) build_controlled_1q_matrix(1.0, 0.0, 0.0, cexp(I * op->a[0]), u4);
            else if (!strcmp(op->name, "cy")) build_controlled_1q_matrix(0.0, -1.0 * I, 1.0 * I, 0.0, u4);
            else if (!strcmp(op->name, "crx")) {
                double c = cos(op->a[0] * 0.5), sn = sin(op->a[0] * 0.5);
                build_controlled_1q_matrix(c, -I * sn, -I * sn, c, u4);
            } else if (!strcmp(op->name, "cry")) {
                double c = cos(op->a[0] * 0.5), sn = sin(op->a[0] * 0.5);
                build_controlled_1q_matrix(c, -sn, sn, c, u4);
            } else {
                build_controlled_1q_matrix(cexp(-I * op->a[0] * 0.5), 0.0, 0.0, cexp(I * op->a[0] * 0.5), u4);
            }
            rc = moonlab_nd_apply_2q(st, (size_t)op->q[0], (size_t)op->q[1], u4);
        } else if (!strcmp(op->name, "ccx") || !strcmp(op->name, "toffoli")) {
            size_t ctrls[2] = {(size_t)op->q[0], (size_t)op->q[1]};
            rc = moonlab_nd_apply_mcx(st, ctrls, 2u, (size_t)op->q[2]);
        } else {
            return -1;
        }
        if (rc != MOONLAB_ND_OK) return -1;
    }
    return 0;
}

static int probe_nondense(int argc, char **argv) {
    int n = atoi(get_arg(argc, argv, "--n", "3"));
    const char *rep_str = get_arg(argc, argv, "--rep", "sparse");
    const char *ops_str = get_arg(argc, argv, "--ops", "");
    const char *paulis_str = get_arg(argc, argv, "--paulis", "");
    int particles = atoi(get_arg(argc, argv, "--particles", "-1"));
    int n_up = atoi(get_arg(argc, argv, "--n-up", "0"));
    int n_down = atoi(get_arg(argc, argv, "--n-down", "0"));

    uint8_t cbits = 16;
    moonlab_state_rep_t rep = parse_rep(rep_str, &cbits);

    moonlab_nd_config_t cfg;
    moonlab_nd_config_default(&cfg);
    cfg.compress_bits = cbits;
    if (has_flag(argc, argv, "--no-defer")) cfg.enable_deferred_gates = false;
    const char *mem_cap = get_arg(argc, argv, "--mem-budget", "");
    if (*mem_cap) cfg.memory_budget_bytes = (size_t)strtoull(mem_cap, NULL, 10);

    parsed_op_t *ops = NULL;
    size_t nops = 0;
    if (parse_ops_string(ops_str, &ops, &nops) != 0) return 2;

    moonlab_nd_state_t *st = NULL;
    if (rep == MOONLAB_STATE_REP_SYMMETRY_SECTOR) {
        size_t np = (particles >= 0) ? (size_t)particles : (size_t)(n / 2);
        bool spin = has_flag(argc, argv, "--spin-conserved");
        st = moonlab_nd_state_create_sector((size_t)n, np, spin, (size_t)n_up, (size_t)n_down, &cfg);
    } else {
        st = moonlab_nd_state_create((size_t)n, rep, &cfg);
    }
    if (!st) { free(ops); return 3; }

    if (apply_ops_nondense(st, n, ops, nops) != 0) {
        moonlab_nd_state_free(st); free(ops); return 4;
    }
    moonlab_nd_flush(st);

    double nsq = 0.0;
    moonlab_nd_norm_sq(st, &nsq);
    moonlab_nd_telemetry_t tel;
    memset(&tel, 0, sizeof(tel));
    moonlab_nd_telemetry(st, &tel);

    printf("{\"probe\":\"nondense\",\"rep\":\"%s\",\"active_rep\":%d,\"n\":%d,"
           "\"norm_sq\":%.17g,\"active_entries\":%zu,\"memory_bytes\":%zu,"
           "\"cumulative_l2_error\":%.17g,\"migrations_count\":%llu",
           rep_str, (int)tel.active_rep, n, nsq, tel.active_entries, tel.memory_bytes,
           tel.cumulative_l2_error, (unsigned long long)tel.migrations_count);

    if (n <= 10) {
        size_t dim = (size_t)1u << n;
        double _Complex *amps = (double _Complex *)xcalloc(dim, sizeof(double _Complex));
        for (size_t i = 0; i < dim; ++i) {
            moonlab_bitvec_t bv;
            moonlab_bitvec_from_u64(&bv, (uint64_t)i);
            moonlab_nd_get_amplitude(st, &bv, &amps[i]);
        }
        putchar(',');
        print_complex_arrays(amps, dim);
        free(amps);
    }

    if (paulis_str && *paulis_str) {
        printf(",\"expvals\":[");
        char *pcopy = strdup(paulis_str);
        moonlab_nd_pauli_t *pops = (moonlab_nd_pauli_t *)xcalloc((size_t)n, sizeof(moonlab_nd_pauli_t));
        size_t *pqs = (size_t *)xcalloc((size_t)n, sizeof(size_t));
        char *save_p = NULL;
        int idx = 0;
        for (char *pt = strtok_r(pcopy, ",", &save_p); pt; pt = strtok_r(NULL, ",", &save_p)) {
            size_t cnt = 0;
            for (int q = 0; q < n && pt[q]; ++q) {
                int pv = parse_pauli_char(pt[q]);
                if (pv > 0) {
                    pops[cnt] = (moonlab_nd_pauli_t)pv;
                    pqs[cnt] = (size_t)q;
                    cnt++;
                }
            }
            double val = 0.0;
            moonlab_nd_expectation_pauli(st, pops, pqs, cnt, &val);
            if (idx++) putchar(',');
            print_double_json(val);
        }
        free(pops); free(pqs); free(pcopy);
        putchar(']');
    }

    printf("}\n");
    moonlab_nd_state_free(st);
    free(ops);
    return 0;
}

static int probe_qasm3(int argc, char **argv) {
    const char *qasm_file = get_arg(argc, argv, "--qasm-file", "");
    const char *rep_str = get_arg(argc, argv, "--rep", "dense");
    uint64_t seed = strtoull(get_arg(argc, argv, "--seed", "12345"), NULL, 10);
    if (!*qasm_file) return 2;

    char *src = read_text_file(qasm_file, NULL);
    if (!src) return 3;

    moonlab_ir_circuit_t *c = moonlab_ir_parse_qasm3(src);
    free(src);
    if (!c) return 4;

    char *emitted = moonlab_ir_emit_qasm3(c);
    uint8_t cbits_dummy = 16;
    moonlab_state_rep_t rep = parse_rep(rep_str, &cbits_dummy);
    moonlab_nd_config_t cfg;
    moonlab_nd_config_default(&cfg);
    moonlab_nd_state_t *st = moonlab_nd_state_create(c->num_qubits > 0 ? c->num_qubits : 1u, rep, &cfg);
    if (!st) { free(emitted); moonlab_ir_free(c); return 5; }

    uint8_t *cbits = (uint8_t *)xcalloc(c->num_cbits ? c->num_cbits : 1u, 1u);
    int exec_rc = moonlab_ir_execute_k0(c, st, cbits, seed);
    double nsq = 0.0;
    moonlab_nd_norm_sq(st, &nsq);

    printf("{\"probe\":\"qasm3\",\"exec_rc\":%d,\"n\":%zu,\"num_cbits\":%zu,\"num_ops\":%zu,\"norm_sq\":%.17g,\"emitted\":",
           exec_rc, c->num_qubits, c->num_cbits, c->num_ops, nsq);
    print_json_escaped(emitted ? emitted : "");
    printf(",\"cbits\":[");
    for (size_t i = 0; i < c->num_cbits; ++i) {
        if (i) putchar(',');
        printf("%u", (unsigned)cbits[i]);
    }
    putchar(']');

    if (c->num_qubits <= 10) {
        size_t dim = (size_t)1u << c->num_qubits;
        double _Complex *amps = (double _Complex *)xcalloc(dim, sizeof(double _Complex));
        for (size_t i = 0; i < dim; ++i) {
            moonlab_bitvec_t bv;
            moonlab_bitvec_from_u64(&bv, (uint64_t)i);
            moonlab_nd_get_amplitude(st, &bv, &amps[i]);
        }
        putchar(',');
        print_complex_arrays(amps, dim);
        free(amps);
    }
    printf("}\n");

    free(cbits);
    free(emitted);
    moonlab_nd_state_free(st);
    moonlab_ir_free(c);
    return 0;
}

static int probe_ir_zx_qcec(int argc, char **argv) {
    const char *qasm_file = get_arg(argc, argv, "--qasm-file", "");
    const char *qasm_file2 = get_arg(argc, argv, "--qasm-file2", "");
    const char *perm_str = get_arg(argc, argv, "--perm", "");
    double tol = strtod(get_arg(argc, argv, "--tol", "1e-9"), NULL);
    if (!*qasm_file) return 2;

    char *src1 = read_text_file(qasm_file, NULL);
    if (!src1) return 3;
    moonlab_ir_circuit_t *c1 = moonlab_ir_parse_qasm3(src1);
    free(src1);
    if (!c1) return 4;

    moonlab_opt_stats_t stats;
    memset(&stats, 0, sizeof(stats));
    moonlab_ir_circuit_t *opt_c = moonlab_ir_optimize_zx(c1, &stats);
    if (!opt_c) { moonlab_ir_free(c1); return 5; }
    char *opt_qasm = moonlab_ir_emit_qasm3(opt_c);

    bool eq_opt = false;
    double fid_opt = 0.0;
    int rc_opt = moonlab_ir_check_equivalence(c1, opt_c, NULL, tol, &eq_opt, &fid_opt);

    moonlab_ir_circuit_t *neq_c = moonlab_ir_clone(c1);
    bool eq_neq = true;
    double fid_neq = 1.0;
    int rc_neq = -1;
    if (neq_c) {
        moonlab_ir_op_t x0 = {.kind = MOONLAB_IR_X, .qubits = {0, 0, 0}, .num_qubits = 1u, .cond_cbit = -1};
        moonlab_ir_append(neq_c, &x0);
        rc_neq = moonlab_ir_check_equivalence(c1, neq_c, NULL, tol, &eq_neq, &fid_neq);
        moonlab_ir_free(neq_c);
    }

    bool has_perm = false, eq_perm = false;
    double fid_perm = 0.0;
    int rc_perm = 0;
    if (*qasm_file2) {
        char *src2 = read_text_file(qasm_file2, NULL);
        if (!src2) {
            free(opt_qasm);
            moonlab_ir_free(opt_c);
            moonlab_ir_free(c1);
            return 3;
        }
        moonlab_ir_circuit_t *c2 = moonlab_ir_parse_qasm3(src2);
        free(src2);
        if (!c2) {
            free(opt_qasm);
            moonlab_ir_free(opt_c);
            moonlab_ir_free(c1);
            return 4;
        }
        size_t *perm = NULL;
        if (*perm_str) {
            if (c2->num_qubits == 0u) {
                fprintf(stderr, "ir_zx_qcec: --perm provided for 0-qubit circuit\n");
                moonlab_ir_free(c2);
                free(opt_qasm);
                moonlab_ir_free(opt_c);
                moonlab_ir_free(c1);
                return 2;
            }
            perm = (size_t *)xcalloc(c2->num_qubits, sizeof(size_t));
            uint8_t *seen = (uint8_t *)xcalloc(c2->num_qubits, sizeof(uint8_t));
            char *pcopy = strdup(perm_str);
            if (!pcopy) {
                free(seen);
                free(perm);
                moonlab_ir_free(c2);
                free(opt_qasm);
                moonlab_ir_free(opt_c);
                moonlab_ir_free(c1);
                return 2;
            }
            char *sp = NULL;
            size_t idx = 0u;
            bool bad_perm = false;
            for (char *tok = strtok_r(pcopy, ",", &sp); tok; tok = strtok_r(NULL, ",", &sp)) {
                if (idx >= c2->num_qubits) {
                    bad_perm = true;
                    idx++;
                    break;
                }
                char *endp = NULL;
                long val = strtol(tok, &endp, 10);
                if (!*tok || *endp != '\0' || val < 0 || (size_t)val >= c2->num_qubits ||
                    seen[(size_t)val]) {
                    bad_perm = true;
                    break;
                }
                seen[(size_t)val] = 1u;
                perm[idx++] = (size_t)val;
            }
            free(pcopy);
            free(seen);
            if (bad_perm || idx != c2->num_qubits) {
                fprintf(stderr, "ir_zx_qcec: invalid --perm (parsed %zu indices, expected %zu)\n",
                        idx, c2->num_qubits);
                free(perm);
                moonlab_ir_free(c2);
                free(opt_qasm);
                moonlab_ir_free(opt_c);
                moonlab_ir_free(c1);
                return 2;
            }
        }
        has_perm = true;
        rc_perm = moonlab_ir_check_equivalence(c1, c2, perm, tol, &eq_perm, &fid_perm);
        free(perm);
        moonlab_ir_free(c2);
    }

    printf("{\"probe\":\"ir_zx_qcec\",\"n\":%zu,"
           "\"ops_before\":%zu,\"ops_after\":%zu,\"t_before\":%zu,\"t_after\":%zu,"
           "\"cancellations\":%zu,\"phase_merges\":%zu,"
           "\"rc_opt\":%d,\"eq_opt\":%s,\"fid_opt\":%.17g,"
           "\"rc_neq\":%d,\"eq_neq\":%s,\"fid_neq\":%.17g,"
           "\"has_perm\":%s,\"rc_perm\":%d,\"eq_perm\":%s,\"fid_perm\":%.17g,"
           "\"opt_emitted\":",
           c1->num_qubits,
           stats.ops_before, stats.ops_after, stats.t_count_before, stats.t_count_after,
           stats.cancellations, stats.phase_merges,
           rc_opt, eq_opt ? "true" : "false", fid_opt,
           rc_neq, eq_neq ? "true" : "false", fid_neq,
           has_perm ? "true" : "false", rc_perm, eq_perm ? "true" : "false", fid_perm);
    print_json_escaped(opt_qasm ? opt_qasm : "");
    printf("}\n");

    free(opt_qasm);
    moonlab_ir_free(opt_c);
    moonlab_ir_free(c1);
    return 0;
}

static double elapsed_ms_since(const struct timespec *t0) {
    struct timespec t1;
    clock_gettime(CLOCK_MONOTONIC, &t1);
    return (double)(t1.tv_sec - t0->tv_sec) * 1000.0 +
           (double)(t1.tv_nsec - t0->tv_nsec) * 1e-6;
}

static int run_limdd_shared_dag_circuit(size_t n,
                                        double *out_norm_sq,
                                        size_t *out_active_entries,
                                        size_t *out_mem_bytes,
                                        double *out_expvals4,
                                        double *out_elapsed_ms) {
    if (n < 4u) return -1;
    moonlab_nd_config_t cfg;
    moonlab_nd_config_default(&cfg);
    moonlab_nd_state_t *st = moonlab_nd_state_create(n, MOONLAB_STATE_REP_LIMDD, &cfg);
    if (!st) return -1;

    struct timespec t0;
    clock_gettime(CLOCK_MONOTONIC, &t0);

    /* Layered 2-qubit entangled blocks across all n qubits + global bottom-qubit H(0)
     * creates a diamond shared DAG with O(n) nodes and 2^n root-to-terminal paths. */
    for (size_t k = 0u; 2u * k + 1u < n; ++k) {
        size_t q0 = 2u * k;
        size_t q1 = 2u * k + 1u;
        double th_y = 0.41 + 0.07 * (double)(k % 5u);
        double th_x = -0.33 + 0.05 * (double)(k % 3u);
        if (moonlab_nd_apply_ry(st, q0, th_y) != MOONLAB_ND_OK ||
            moonlab_nd_apply_rx(st, q1, th_x) != MOONLAB_ND_OK ||
            moonlab_nd_apply_cnot(st, q0, q1) != MOONLAB_ND_OK ||
            moonlab_nd_apply_rz(st, q0, 0.52) != MOONLAB_ND_OK ||
            moonlab_nd_apply_cz(st, q0, q1) != MOONLAB_ND_OK) {
            moonlab_nd_state_free(st);
            return -1;
        }
    }
    if (n & 1u) {
        if (moonlab_nd_apply_ry(st, n - 1u, 0.37) != MOONLAB_ND_OK) {
            moonlab_nd_state_free(st);
            return -1;
        }
    }
    if (moonlab_nd_apply_h(st, 0u) != MOONLAB_ND_OK) {
        moonlab_nd_state_free(st);
        return -1;
    }
    moonlab_nd_flush(st);

    double nsq = 0.0;
    moonlab_nd_norm_sq(st, &nsq);
    moonlab_nd_telemetry_t tel;
    memset(&tel, 0, sizeof(tel));
    moonlab_nd_telemetry(st, &tel);

    moonlab_nd_pauli_t pz = MOONLAB_ND_PAULI_Z;
    moonlab_nd_pauli_t px = MOONLAB_ND_PAULI_X;
    moonlab_nd_pauli_t pzz[2] = {MOONLAB_ND_PAULI_Z, MOONLAB_ND_PAULI_Z};
    moonlab_nd_pauli_t pxx[2] = {MOONLAB_ND_PAULI_X, MOONLAB_ND_PAULI_X};
    size_t q0_arr[1] = {0u};
    size_t q01_arr[2] = {0u, 1u};
    moonlab_nd_expectation_pauli(st, &pz, q0_arr, 1u, &out_expvals4[0]);
    moonlab_nd_expectation_pauli(st, &px, q0_arr, 1u, &out_expvals4[1]);
    moonlab_nd_expectation_pauli(st, pzz, q01_arr, 2u, &out_expvals4[2]);
    moonlab_nd_expectation_pauli(st, pxx, q01_arr, 2u, &out_expvals4[3]);

    *out_elapsed_ms = elapsed_ms_since(&t0);
    *out_norm_sq = nsq;
    *out_active_entries = tel.active_entries;
    *out_mem_bytes = tel.memory_bytes;
    moonlab_nd_state_free(st);
    return 0;
}

static int probe_limdd_dag(int argc, char **argv) {
    size_t n = (size_t)atoi(get_arg(argc, argv, "--n", "20"));
    double nsq = 0.0, elapsed_ms = 0.0, expvals[4] = {0};
    size_t active_entries = 0, mem_bytes = 0;
    if (run_limdd_shared_dag_circuit(n, &nsq, &active_entries, &mem_bytes, expvals, &elapsed_ms) != 0) {
        return 3;
    }
    printf("{\"probe\":\"limdd_dag\",\"n\":%zu,\"norm_sq\":%.17g,\"active_entries\":%zu,"
           "\"memory_bytes\":%zu,\"elapsed_ms\":%.6f,"
           "\"exp_z0\":%.17g,\"exp_x0\":%.17g,\"exp_z0z1\":%.17g,\"exp_x0x1\":%.17g}\n",
           n, nsq, active_entries, mem_bytes, elapsed_ms,
           expvals[0], expvals[1], expvals[2], expvals[3]);
    return 0;
}

/* ========================================================================= */
/* Oracle 2 Probes: clifford, pauli_frame_batch, stim_circuit, stim_dem      */
/* ========================================================================= */

static int probe_clifford(int argc, char **argv) {
    size_t n = (size_t)atoi(get_arg(argc, argv, "--n", "4"));
    const char *ops_str = get_arg(argc, argv, "--ops", "");
    const char *paulis_str = get_arg(argc, argv, "--paulis", "");
    size_t shots = (size_t)atoi(get_arg(argc, argv, "--shots", "0"));
    uint64_t seed = strtoull(get_arg(argc, argv, "--seed", "42"), NULL, 10);

    parsed_op_t *ops = NULL;
    size_t nops = 0;
    if (parse_ops_string(ops_str, &ops, &nops) != 0) return 2;

    clifford_tableau_t *t = clifford_tableau_create(n);
    if (!t) { free(ops); return 3; }

    for (size_t i = 0; i < nops; ++i) {
        const parsed_op_t *op = &ops[i];
        clifford_error_t rc = CLIFFORD_SUCCESS;
        if (!strcmp(op->name, "hadamard_all")) {
            for (size_t q = 0; q < n && rc == CLIFFORD_SUCCESS; ++q) rc = clifford_h(t, q);
        }
        else if (!strcmp(op->name, "h")) rc = clifford_h(t, (size_t)op->q[0]);
        else if (!strcmp(op->name, "s")) rc = clifford_s(t, (size_t)op->q[0]);
        else if (!strcmp(op->name, "sdg")) rc = clifford_s_dag(t, (size_t)op->q[0]);
        else if (!strcmp(op->name, "x")) rc = clifford_x(t, (size_t)op->q[0]);
        else if (!strcmp(op->name, "y")) rc = clifford_y(t, (size_t)op->q[0]);
        else if (!strcmp(op->name, "z")) rc = clifford_z(t, (size_t)op->q[0]);
        else if (!strcmp(op->name, "cx") || !strcmp(op->name, "cnot")) rc = clifford_cnot(t, (size_t)op->q[0], (size_t)op->q[1]);
        else if (!strcmp(op->name, "cz")) rc = clifford_cz(t, (size_t)op->q[0], (size_t)op->q[1]);
        else if (!strcmp(op->name, "swap")) rc = clifford_swap(t, (size_t)op->q[0], (size_t)op->q[1]);
        else rc = CLIFFORD_ERR_INVALID;
        if (rc != CLIFFORD_SUCCESS) { clifford_tableau_free(t); free(ops); return 4; }
    }

    printf("{\"probe\":\"clifford\",\"n\":%zu,\"expvals\":[", n);
    if (paulis_str && *paulis_str) {
        char *pcopy = strdup(paulis_str);
        uint8_t *in_p = (uint8_t *)xcalloc(n, 1u);
        uint8_t *out_p = (uint8_t *)xcalloc(n, 1u);
        char *save_p = NULL;
        int idx = 0;
        for (char *pt = strtok_r(pcopy, ",", &save_p); pt; pt = strtok_r(NULL, ",", &save_p)) {
            for (size_t q = 0; q < n; ++q) {
                int pv = parse_pauli_char(pt[q]);
                in_p[q] = (uint8_t)(pv >= 0 ? pv : 0);
            }
            int ph = 0;
            clifford_conjugate_pauli_inverse(t, in_p, 0, out_p, &ph);
            bool diag = true;
            for (size_t q = 0; q < n; ++q) {
                if (out_p[q] == 1u || out_p[q] == 2u) { diag = false; break; }
            }
            double ev = 0.0;
            if (diag) ev = (ph == 2) ? -1.0 : 1.0;
            if (idx++) putchar(',');
            print_double_json(ev);
        }
        free(in_p); free(out_p); free(pcopy);
    }
    printf("],\"meas_ones\":[");
    if (shots > 0) {
        size_t *ones = (size_t *)xcalloc(n, sizeof(size_t));
        uint64_t rng = seed ? seed : 1ULL;
        for (size_t s = 0; s < shots; ++s) {
            clifford_tableau_t *clone = clifford_tableau_clone(t);
            for (size_t q = 0; q < n; ++q) {
                int out = 0;
                clifford_measure(clone, q, &rng, &out, NULL);
                if (out) ones[q]++;
            }
            clifford_tableau_free(clone);
        }
        for (size_t q = 0; q < n; ++q) {
            if (q) putchar(',');
            printf("%zu", ones[q]);
        }
        free(ones);
    }
    printf("]}\n");

    clifford_tableau_free(t);
    free(ops);
    return 0;
}

static int probe_pauli_frame_batch(int argc, char **argv) {
    size_t n = (size_t)atoi(get_arg(argc, argv, "--n", "2"));
    size_t shots = (size_t)atoi(get_arg(argc, argv, "--shots", "4096"));
    const char *kind = get_arg(argc, argv, "--kind", "depol1");
    double p = strtod(get_arg(argc, argv, "--p", "0.1"), NULL);
    uint64_t seed = strtoull(get_arg(argc, argv, "--seed", "777"), NULL, 10);

    pauli_frame_batch_t *b = pauli_frame_batch_create(n, shots);
    if (!b) return 2;
    uint8_t *out = (uint8_t *)xcalloc(n * shots, 1u);
    uint64_t rng = seed ? seed : 1ULL;

    printf("{\"probe\":\"pauli_frame_batch\",\"n\":%zu,\"shots\":%zu,\"kind\":", n, shots);
    print_json_escaped(kind);
    printf(",\"p\":%.17g,\"counts\":[", p);

    if (!strcmp(kind, "depol1")) {
        for (size_t q = 0; q < n; ++q) pauli_frame_batch_depolarising(b, q, p, &rng);
        for (size_t q = 0; q < n; ++q) {
            pauli_frame_batch_measure_z(b, q, out);
            size_t cnt = 0;
            for (size_t s = 0; s < shots; ++s) cnt += out[s];
            if (q) putchar(',');
            printf("%zu", cnt);
        }
    } else if (!strcmp(kind, "bitflip")) {
        for (size_t q = 0; q < n; ++q) pauli_frame_batch_bit_flip(b, q, p, &rng);
        for (size_t q = 0; q < n; ++q) {
            pauli_frame_batch_measure_z(b, q, out);
            size_t cnt = 0;
            for (size_t s = 0; s < shots; ++s) cnt += out[s];
            if (q) putchar(',');
            printf("%zu", cnt);
        }
    } else if (!strcmp(kind, "meas_noisy")) {
        for (size_t q = 0; q < n; ++q) {
            pauli_frame_batch_measure_z_noisy(b, q, p, &rng, out);
            size_t cnt = 0;
            for (size_t s = 0; s < shots; ++s) cnt += out[s];
            if (q) putchar(',');
            printf("%zu", cnt);
        }
    } else if (!strcmp(kind, "depol2_circuit")) {
        pf_circuit_op_t ops[3];
        ops[0] = (pf_circuit_op_t){PF_OP_DEPOLARIZE2, 0, 1, p};
        ops[1] = (pf_circuit_op_t){PF_OP_MEASURE, 0, 0, 0.0};
        ops[2] = (pf_circuit_op_t){PF_OP_MEASURE, 1, 0, 0.0};
        pauli_frame_batch_sample_circuit(2, ops, 3, shots, seed, 1, out);
        for (size_t q = 0; q < 2; ++q) {
            size_t cnt = 0;
            for (size_t s = 0; s < shots; ++s) cnt += out[q * shots + s];
            if (q) putchar(',');
            printf("%zu", cnt);
        }
    }
    printf("]}\n");

    free(out);
    pauli_frame_batch_free(b);
    return 0;
}

static int probe_stim_circuit(int argc, char **argv) {
    const char *stim_file = get_arg(argc, argv, "--stim-file", "");
    size_t shots = (size_t)atoi(get_arg(argc, argv, "--shots", "4096"));
    uint64_t seed = strtoull(get_arg(argc, argv, "--seed", "123"), NULL, 10);
    bool do_det = has_flag(argc, argv, "--detectors");
    bool include_shots = has_flag(argc, argv, "--include-shots");
    if (!*stim_file) return 2;

    moonlab_stim_error_t err;
    memset(&err, 0, sizeof(err));
    moonlab_stim_circuit_t *c = moonlab_stim_circuit_parse_file(stim_file, &err);
    if (!c) {
        fprintf(stderr, "stim parse error line %zu: %s\n", err.line, err.message);
        return 3;
    }

    size_t nq = moonlab_stim_circuit_num_qubits(c);
    size_t nm = moonlab_stim_circuit_num_measurements(c);
    size_t nd = moonlab_stim_circuit_num_detectors(c);
    size_t no = moonlab_stim_circuit_num_observables(c);
    char *txt = moonlab_stim_circuit_to_text(c, 0);

    printf("{\"probe\":\"stim_circuit\",\"n_qubits\":%zu,\"n_meas\":%zu,\"n_det\":%zu,\"n_obs\":%zu,\"shots\":%zu,\"to_text\":",
           nq, nm, nd, no, shots);
    print_json_escaped(txt ? txt : "");

    if (!do_det && nm > 0 && shots > 0) {
        uint8_t *m = (uint8_t *)xcalloc(nm * shots, 1u);
        long rc = moonlab_stim_circuit_sample_measurements(c, shots, seed, 1, m);
        printf(",\"sample_rc\":%ld,\"meas_ones\":[", rc);
        for (size_t k = 0; k < nm; ++k) {
            size_t cnt = 0;
            for (size_t s = 0; s < shots; ++s) cnt += m[k * shots + s];
            if (k) putchar(',');
            printf("%zu", cnt);
        }
        putchar(']');
        if (include_shots) {
            printf(",\"meas_shots\":[");
            for (size_t s = 0; s < shots; ++s) {
                if (s) putchar(',');
                putchar('[');
                for (size_t k = 0; k < nm; ++k) {
                    if (k) putchar(',');
                    printf("%u", (unsigned)m[k * shots + s]);
                }
                putchar(']');
            }
            putchar(']');
        }
        free(m);
    }

    if (do_det && (nd > 0 || no > 0) && shots > 0) {
        uint8_t *det = nd ? (uint8_t *)xcalloc(nd * shots, 1u) : NULL;
        uint8_t *obs = no ? (uint8_t *)xcalloc(no * shots, 1u) : NULL;
        long rc = moonlab_stim_circuit_sample_detectors(c, shots, seed, 1, det, obs);
        printf(",\"det_rc\":%ld,\"det_ones\":[", rc);
        for (size_t d = 0; d < nd; ++d) {
            size_t cnt = 0;
            for (size_t s = 0; s < shots; ++s) cnt += det[d * shots + s];
            if (d) putchar(',');
            printf("%zu", cnt);
        }
        printf("],\"obs_ones\":[");
        for (size_t o = 0; o < no; ++o) {
            size_t cnt = 0;
            for (size_t s = 0; s < shots; ++s) cnt += obs[o * shots + s];
            if (o) putchar(',');
            printf("%zu", cnt);
        }
        putchar(']');
        if (include_shots) {
            printf(",\"det_shots\":[");
            for (size_t s = 0; s < shots; ++s) {
                if (s) putchar(',');
                putchar('[');
                for (size_t d = 0; d < nd; ++d) {
                    if (d) putchar(',');
                    printf("%u", (unsigned)det[d * shots + s]);
                }
                putchar(']');
            }
            printf("],\"obs_shots\":[");
            for (size_t s = 0; s < shots; ++s) {
                if (s) putchar(',');
                putchar('[');
                for (size_t o = 0; o < no; ++o) {
                    if (o) putchar(',');
                    printf("%u", (unsigned)obs[o * shots + s]);
                }
                putchar(']');
            }
            putchar(']');
        }
        free(det); free(obs);
    }

    printf("}\n");
    moonlab_stim_text_free(txt);
    moonlab_stim_circuit_free(c);
    return 0;
}

static int probe_stim_dem(int argc, char **argv) {
    const char *dem_file = get_arg(argc, argv, "--dem-file", "");
    if (!*dem_file) return 2;
    moonlab_stim_error_t err;
    memset(&err, 0, sizeof(err));
    moonlab_dem_t *d = moonlab_dem_parse_file(dem_file, &err);
    if (!d) {
        fprintf(stderr, "dem parse error line %zu: %s\n", err.line, err.message);
        return 3;
    }

    size_t nd = moonlab_dem_num_detectors(d);
    size_t no = moonlab_dem_num_observables(d);
    size_t ne = moonlab_dem_num_edges(d);
    size_t nc = moonlab_dem_num_correlations(d);
    size_t nh = moonlab_dem_num_hyperedges(d);
    size_t ndl = moonlab_dem_num_detectorless(d);

    uint32_t *ea = (uint32_t *)xcalloc(ne, sizeof(uint32_t));
    uint32_t *eb = (uint32_t *)xcalloc(ne, sizeof(uint32_t));
    double *ew = (double *)xcalloc(ne, sizeof(double));
    uint64_t *eo = (uint64_t *)xcalloc(ne, sizeof(uint64_t));
    double *ep = (double *)xcalloc(ne, sizeof(double));
    if (ne > 0) moonlab_dem_edges(d, ea, eb, ew, eo, ep, ne);

    uint32_t *ca = (uint32_t *)xcalloc(nc, sizeof(uint32_t));
    uint32_t *cb = (uint32_t *)xcalloc(nc, sizeof(uint32_t));
    double *cp = (double *)xcalloc(nc, sizeof(double));
    if (nc > 0) moonlab_dem_correlations(d, ca, cb, cp, nc);

    char *emitted = moonlab_dem_to_text(d);

    printf("{\"probe\":\"stim_dem\",\"num_detectors\":%zu,\"num_observables\":%zu,"
           "\"num_edges\":%zu,\"num_correlations\":%zu,\"num_hyperedges\":%zu,"
           "\"num_detectorless\":%zu,\"edges\":[",
           nd, no, ne, nc, nh, ndl);
    for (size_t i = 0; i < ne; ++i) {
        if (i) putchar(',');
        long bval = (eb[i] == MOONLAB_UF_BOUNDARY) ? -1L : (long)eb[i];
        printf("[%u,%ld,%.17g,%llu,%.17g]",
               ea[i], bval, ew[i], (unsigned long long)eo[i], ep[i]);
    }
    printf("],\"correlations\":[");
    for (size_t i = 0; i < nc; ++i) {
        if (i) putchar(',');
        printf("[%u,%u,%.17g]", ca[i], cb[i], cp[i]);
    }
    printf("],\"emitted\":");
    print_json_escaped(emitted ? emitted : "");
    printf("}\n");

    moonlab_stim_text_free(emitted);
    free(ea); free(eb); free(ew); free(eo); free(ep);
    free(ca); free(cb); free(cp);
    moonlab_dem_free(d);
    return 0;
}

/* ========================================================================= */
/* Oracle 3 Probes: mwpm, qldpc                                              */
/* ========================================================================= */

static int probe_mwpm(int argc, char **argv) {
    const char *dem_file = get_arg(argc, argv, "--dem-file", "");
    const char *shots_file = get_arg(argc, argv, "--shots-file", "");
    const char *mode_str = get_arg(argc, argv, "--mode", "plain");
    const char *impl_str = get_arg(argc, argv, "--impl", "dense");
    if (!*dem_file || !*shots_file) return 2;

    moonlab_stim_error_t err;
    memset(&err, 0, sizeof(err));
    moonlab_dem_t *d = moonlab_dem_parse_file(dem_file, &err);
    if (!d) return 3;

    size_t nd = moonlab_dem_num_detectors(d);
    size_t no = moonlab_dem_num_observables(d);
    size_t ne = moonlab_dem_num_edges(d);
    size_t nc = moonlab_dem_num_correlations(d);

    uint32_t *ea = (uint32_t *)xcalloc(ne, sizeof(uint32_t));
    uint32_t *eb = (uint32_t *)xcalloc(ne, sizeof(uint32_t));
    double *ew = (double *)xcalloc(ne, sizeof(double));
    uint64_t *eo = (uint64_t *)xcalloc(ne, sizeof(uint64_t));
    double *ep = (double *)xcalloc(ne, sizeof(double));
    if (ne > 0) moonlab_dem_edges(d, ea, eb, ew, eo, ep, ne);
    /* Convert MOONLAB_UF_BOUNDARY to MOONLAB_MWPM_BOUNDARY (both UINT32_MAX, explicit check) */
    for (size_t i = 0; i < ne; ++i) {
        if (eb[i] == MOONLAB_UF_BOUNDARY) eb[i] = MOONLAB_MWPM_BOUNDARY;
    }

    uint32_t *ca = (uint32_t *)xcalloc(nc, sizeof(uint32_t));
    uint32_t *cb = (uint32_t *)xcalloc(nc, sizeof(uint32_t));
    double *cp = (double *)xcalloc(nc, sizeof(double));
    if (nc > 0) moonlab_dem_correlations(d, ca, cb, cp, nc);

    moonlab_mwpm_decoder_t *dec = NULL;
    if (!strcmp(impl_str, "dense")) {
        dec = moonlab_mwpm_decoder_new(nd, no, ea, eb, ew, eo, ne);
    } else if (!strcmp(impl_str, "sparse")) {
        dec = moonlab_mwpm_decoder_new_sparse(nd, no, ea, eb, ew, eo, ne);
    } else if (!strcmp(impl_str, "correlated")) {
        dec = moonlab_mwpm_decoder_new_correlated(nd, no, ea, eb, ew, eo, ne, ep, ca, cb, cp, nc);
    } else if (!strcmp(impl_str, "sparse_correlated")) {
        dec = moonlab_mwpm_decoder_new_sparse_correlated(nd, no, ea, eb, ew, eo, ne, ep, ca, cb, cp, nc);
    }
    if (!dec) {
        free(ea); free(eb); free(ew); free(eo); free(ep);
        free(ca); free(cb); free(cp);
        moonlab_dem_free(d);
        return 4;
    }

    int mode = (!strcmp(mode_str, "degeneracy")) ? MOONLAB_MWPM_MODE_DEGENERACY : MOONLAB_MWPM_MODE_PLAIN;
    moonlab_mwpm_decoder_set_weight_mode(dec, mode);

    /* Read shots file: first token = num_shots, followed by num_shots * nd 0/1 ints (shot-major) */
    FILE *sf = fopen(shots_file, "r");
    if (!sf) { moonlab_mwpm_decoder_free(dec); return 5; }
    size_t nshots = 0;
    if (fscanf(sf, "%zu", &nshots) != 1) { fclose(sf); moonlab_mwpm_decoder_free(dec); return 5; }
    uint8_t *det_maj = (uint8_t *)xcalloc(nd * nshots, 1u);
    for (size_t s = 0; s < nshots; ++s) {
        for (size_t i = 0; i < nd; ++i) {
            unsigned v = 0;
            if (fscanf(sf, "%u", &v) != 1) { fclose(sf); free(det_maj); moonlab_mwpm_decoder_free(dec); return 5; }
            det_maj[i * nshots + s] = (uint8_t)(v & 1u);
        }
    }
    fclose(sf);

    uint8_t *obs_maj = (uint8_t *)xcalloc((no ? no : 1u) * nshots, 1u);
    double *weights = (double *)xcalloc(nshots, sizeof(double));
    long rc = moonlab_mwpm_decode_batch_weights(dec, det_maj, nshots, 1, obs_maj, weights);

    printf("{\"probe\":\"mwpm\",\"impl\":\"%s\",\"mode\":\"%s\",\"rc\":%ld,\"num_shots\":%zu,\"num_obs\":%zu,\"obs\":[",
           impl_str, mode_str, rc, nshots, no);
    for (size_t s = 0; s < nshots; ++s) {
        if (s) putchar(',');
        putchar('[');
        for (size_t o = 0; o < no; ++o) {
            if (o) putchar(',');
            printf("%u", (unsigned)obs_maj[o * nshots + s]);
        }
        putchar(']');
    }
    printf("],\"weights\":[");
    for (size_t s = 0; s < nshots; ++s) {
        if (s) putchar(',');
        print_double_json(weights[s]);
    }
    printf("]}\n");

    free(det_maj); free(obs_maj); free(weights);
    moonlab_mwpm_decoder_free(dec);
    free(ea); free(eb); free(ew); free(eo); free(ep);
    free(ca); free(cb); free(cp);
    moonlab_dem_free(d);
    return 0;
}

static int probe_qldpc(int argc, char **argv) {
    const char *code_str = get_arg(argc, argv, "--code", "steane");
    const char *kind_str = get_arg(argc, argv, "--kind", "bp_osd_cs");
    const char *err_str = get_arg(argc, argv, "--error", "");
    const char *syn_str = get_arg(argc, argv, "--syndrome", "");
    const char *era_str = get_arg(argc, argv, "--erasure", "");
    double p = strtod(get_arg(argc, argv, "--p", "0.05"), NULL);
    uint64_t seed = strtoull(get_arg(argc, argv, "--seed", "42"), NULL, 10);
    size_t osd_ord = (size_t)atoi(get_arg(argc, argv, "--osd-order", "2"));

    moonlab_parity_matrix_t *H = (!strcmp(code_str, "bb72"))
        ? moonlab_parity_bivariate_bicycle_72_12_6()
        : moonlab_parity_steane_7_1_3();
    if (!H) return 2;

    size_t m = H->num_checks;
    size_t n = H->num_vars;
    uint8_t *syndrome = (uint8_t *)xcalloc(m, 1u);
    uint8_t *evec = (uint8_t *)xcalloc(n, 1u);
    uint8_t *erasure = (uint8_t *)xcalloc(n, 1u);
    uint8_t *corr = (uint8_t *)xcalloc(n, 1u);
    uint8_t *check_syn = (uint8_t *)xcalloc(m, 1u);
    double *priors = (double *)xcalloc(n, sizeof(double));
    double *qgt = (double *)xcalloc(n, sizeof(double));
    for (size_t j = 0; j < n; ++j) { priors[j] = p; qgt[j] = (j % 3 == 0) ? 1.5 : 0.2; }

    if (*err_str) {
        char *ec = strdup(err_str);
        char *sp = NULL;
        for (char *tok = strtok_r(ec, ",", &sp); tok; tok = strtok_r(NULL, ",", &sp)) {
            size_t idx = (size_t)atoi(tok);
            if (idx < n) evec[idx] ^= 1u;
        }
        free(ec);
        moonlab_parity_syndrome(H, evec, syndrome);
    } else if (*syn_str) {
        for (size_t i = 0; i < m && syn_str[i]; ++i) syndrome[i] = (uint8_t)(syn_str[i] == '1');
    }
    if (*era_str) {
        char *ec = strdup(era_str);
        char *sp = NULL;
        for (char *tok = strtok_r(ec, ",", &sp); tok; tok = strtok_r(NULL, ",", &sp)) {
            size_t idx = (size_t)atoi(tok);
            if (idx < n) erasure[idx] = 1u;
        }
        free(ec);
    }

    moonlab_qldpc_decode_config_t cfg;
    moonlab_qldpc_config_default(&cfg);
    cfg.seed = seed;
    cfg.osd_order = osd_ord;
    if (!strcmp(kind_str, "bp_only")) cfg.kind = MOONLAB_QLDPC_BP_ONLY;
    else if (!strcmp(kind_str, "bp_osd_0")) cfg.kind = MOONLAB_QLDPC_BP_OSD_0;
    else if (!strcmp(kind_str, "bp_osd_cs")) cfg.kind = MOONLAB_QLDPC_BP_OSD_CS;
    else if (!strcmp(kind_str, "bp_lsd")) cfg.kind = MOONLAB_QLDPC_BP_LSD;
    else if (!strcmp(kind_str, "relay_bp")) cfg.kind = MOONLAB_QLDPC_RELAY_BP;
    else if (!strcmp(kind_str, "erasure")) cfg.kind = MOONLAB_QLDPC_ERASURE_PEEL_GE;
    else if (!strcmp(kind_str, "qgt")) cfg.kind = MOONLAB_QLDPC_QGT_GEOMETRIC;

    moonlab_qldpc_decode_result_t res;
    memset(&res, 0, sizeof(res));
    int rc = 0;
    if (cfg.kind == MOONLAB_QLDPC_ERASURE_PEEL_GE) {
        rc = moonlab_qldpc_decode_erasure(H, syndrome, erasure, corr, &res);
    } else {
        rc = moonlab_qldpc_decode(H, syndrome, priors, qgt, &cfg, corr, &res);
    }
    moonlab_parity_syndrome(H, corr, check_syn);
    bool syn_ok = (memcmp(syndrome, check_syn, m) == 0);

    printf("{\"probe\":\"qldpc\",\"code\":\"%s\",\"kind\":\"%s\",\"rc\":%d,\"m\":%zu,\"n\":%zu,"
           "\"converged\":%s,\"bp_iters\":%zu,\"weight\":%zu,\"ll_cost\":%.17g,\"syndrome_match\":%s,"
           "\"syndrome\":[",
           code_str, kind_str, rc, m, n,
           res.converged ? "true" : "false", res.bp_iters_used, res.weight, res.log_likelihood_cost,
           syn_ok ? "true" : "false");
    for (size_t i = 0; i < m; ++i) { if (i) putchar(','); printf("%u", (unsigned)syndrome[i]); }
    printf("],\"correction\":[");
    for (size_t j = 0; j < n; ++j) { if (j) putchar(','); printf("%u", (unsigned)corr[j]); }
    printf("],\"H_rows\":[");
    for (size_t r = 0; r < m; ++r) {
        if (r) putchar(',');
        putchar('[');
        for (size_t p_i = H->row_ptr[r]; p_i < H->row_ptr[r + 1u]; ++p_i) {
            if (p_i > H->row_ptr[r]) putchar(',');
            printf("%zu", H->col_idx[p_i]);
        }
        putchar(']');
    }
    printf("]}\n");

    free(syndrome); free(evec); free(erasure); free(corr); free(check_syn);
    free(priors); free(qgt);
    moonlab_parity_free(H);
    return 0;
}

/* ========================================================================= */
/* Oracle 4 Probes: open_systems                                             */
/* ========================================================================= */

static int read_complex_block(FILE *f, size_t count, double _Complex *out) {
    for (size_t i = 0; i < count; ++i) {
        double re = 0.0, im = 0.0;
        if (fscanf(f, "%lf %lf", &re, &im) != 2) return -1;
        out[i] = re + I * im;
    }
    return 0;
}

static int probe_open_systems(int argc, char **argv) {
    const char *sub = get_arg(argc, argv, "--sub", "lindblad");
    const char *in_file = get_arg(argc, argv, "--input-file", "");
    if (!*in_file) return 2;

    FILE *f = fopen(in_file, "r");
    if (!f) return 3;

    if (!strcmp(sub, "lindblad") || !strcmp(sub, "mcwf")) {
        size_t dim = 0, num_col = 0, num_steps = 0, ntraj = 0;
        double dt = 0.0;
        uint64_t seed = 42;
        if (!strcmp(sub, "lindblad")) {
            if (fscanf(f, "%zu %zu %lf %zu", &dim, &num_col, &dt, &num_steps) != 4) { fclose(f); return 4; }
        } else {
            if (fscanf(f, "%zu %zu %lf %zu %zu %llu", &dim, &num_col, &dt, &num_steps, &ntraj, (unsigned long long *)&seed) != 6) {
                fclose(f); return 4;
            }
        }
        size_t d2 = dim * dim;
        double _Complex *H = (double _Complex *)xcalloc(d2, sizeof(double _Complex));
        if (read_complex_block(f, d2, H) != 0) { fclose(f); free(H); return 4; }
        double _Complex **cols = (double _Complex **)xcalloc(num_col ? num_col : 1u, sizeof(double _Complex *));
        for (size_t k = 0; k < num_col; ++k) {
            cols[k] = (double _Complex *)xcalloc(d2, sizeof(double _Complex));
            if (read_complex_block(f, d2, cols[k]) != 0) { fclose(f); return 4; }
        }
        double _Complex *rho_out = (double _Complex *)xcalloc(d2, sizeof(double _Complex));
        int rc = 0;
        if (!strcmp(sub, "lindblad")) {
            double _Complex *rho_init = (double _Complex *)xcalloc(d2, sizeof(double _Complex));
            if (read_complex_block(f, d2, rho_init) != 0) { fclose(f); return 4; }
            rc = moonlab_lindblad_evolve(dim, H, (const double _Complex *const *)cols, num_col, rho_init, dt, num_steps, rho_out);
            free(rho_init);
        } else {
            double _Complex *psi_init = (double _Complex *)xcalloc(dim, sizeof(double _Complex));
            if (read_complex_block(f, dim, psi_init) != 0) { fclose(f); return 4; }
            rc = moonlab_mcwf_evolve(dim, H, (const double _Complex *const *)cols, num_col, psi_init, dt, num_steps, ntraj, seed, rho_out);
            free(psi_init);
        }
        fclose(f);
        printf("{\"probe\":\"open_systems\",\"sub\":\"%s\",\"rc\":%d,\"dim\":%zu,\"rho_re\":[", sub, rc, dim);
        for (size_t i = 0; i < d2; ++i) { if (i) putchar(','); print_double_json(creal(rho_out[i])); }
        printf("],\"rho_im\":[");
        for (size_t i = 0; i < d2; ++i) { if (i) putchar(','); print_double_json(cimag(rho_out[i])); }
        printf("]}\n");
        free(H);
        for (size_t k = 0; k < num_col; ++k) free(cols[k]);
        free(cols); free(rho_out);
        return 0;
    }

    if (!strcmp(sub, "heom")) {
        size_t dim = 0, tier_depth = 0, num_steps = 0;
        double c_re = 0, c_im = 0, gamma = 0, dt = 0;
        if (fscanf(f, "%zu %lf %lf %lf %zu %lf %zu", &dim, &c_re, &c_im, &gamma, &tier_depth, &dt, &num_steps) != 7) {
            fclose(f); return 4;
        }
        size_t d2 = dim * dim;
        double _Complex *H = (double _Complex *)xcalloc(d2, sizeof(double _Complex));
        double _Complex *Q = (double _Complex *)xcalloc(d2, sizeof(double _Complex));
        double _Complex *rho_init = (double _Complex *)xcalloc(d2, sizeof(double _Complex));
        double _Complex *rho_out = (double _Complex *)xcalloc(d2, sizeof(double _Complex));
        if (read_complex_block(f, d2, H) != 0 || read_complex_block(f, d2, Q) != 0 || read_complex_block(f, d2, rho_init) != 0) {
            fclose(f); return 4;
        }
        fclose(f);
        int rc = moonlab_heom_evolve(dim, H, Q, c_re, c_im, gamma, tier_depth, rho_init, dt, num_steps, rho_out);
        printf("{\"probe\":\"open_systems\",\"sub\":\"heom\",\"rc\":%d,\"dim\":%zu,\"rho_re\":[", rc, dim);
        for (size_t i = 0; i < d2; ++i) { if (i) putchar(','); print_double_json(creal(rho_out[i])); }
        printf("],\"rho_im\":[");
        for (size_t i = 0; i < d2; ++i) { if (i) putchar(','); print_double_json(cimag(rho_out[i])); }
        printf("]}\n");
        free(H); free(Q); free(rho_init); free(rho_out);
        return 0;
    }

    if (!strcmp(sub, "tempo")) {
        double eps = 0, delta = 0, alpha = 0, wc = 0, beta = 0, dt = 0;
        size_t nsteps = 0, mem = 0;
        if (fscanf(f, "%lf %lf %lf %lf %lf %lf %zu %zu", &eps, &delta, &alpha, &wc, &beta, &dt, &nsteps, &mem) != 8) {
            fclose(f); return 4;
        }
        double _Complex rho_init[4], rho_out[4];
        if (read_complex_block(f, 4, rho_init) != 0) { fclose(f); return 4; }
        fclose(f);
        int rc = moonlab_tempo_spin_boson(eps, delta, alpha, wc, beta, dt, nsteps, mem, rho_init, rho_out);
        printf("{\"probe\":\"open_systems\",\"sub\":\"tempo\",\"rc\":%d,\"dim\":2,\"rho_re\":[", rc);
        for (size_t i = 0; i < 4; ++i) { if (i) putchar(','); print_double_json(creal(rho_out[i])); }
        printf("],\"rho_im\":[");
        for (size_t i = 0; i < 4; ++i) { if (i) putchar(','); print_double_json(cimag(rho_out[i])); }
        printf("]}\n");
        return 0;
    }

    if (!strcmp(sub, "grape")) {
        size_t dim = 0, nctrl = 0, nslices = 0;
        double dt = 0.0;
        if (fscanf(f, "%zu %zu %zu %lf", &dim, &nctrl, &nslices, &dt) != 4) { fclose(f); return 4; }
        size_t d2 = dim * dim;
        double _Complex *Hdr = (double _Complex *)xcalloc(d2, sizeof(double _Complex));
        double _Complex *Ut = (double _Complex *)xcalloc(d2, sizeof(double _Complex));
        if (read_complex_block(f, d2, Hdr) != 0) { fclose(f); return 4; }
        double _Complex **Hctrl = (double _Complex **)xcalloc(nctrl, sizeof(double _Complex *));
        for (size_t k = 0; k < nctrl; ++k) {
            Hctrl[k] = (double _Complex *)xcalloc(d2, sizeof(double _Complex));
            if (read_complex_block(f, d2, Hctrl[k]) != 0) { fclose(f); return 4; }
        }
        if (read_complex_block(f, d2, Ut) != 0) { fclose(f); return 4; }
        size_t np = nctrl * nslices;
        double *u = (double *)xcalloc(np, sizeof(double));
        double *grad = (double *)xcalloc(np, sizeof(double));
        for (size_t i = 0; i < np; ++i) {
            if (fscanf(f, "%lf", &u[i]) != 1) { fclose(f); return 4; }
        }
        fclose(f);
        double fid = 0.0;
        int rc = moonlab_grape_eval_grad(dim, Hdr, (const double _Complex *const *)Hctrl, nctrl, Ut, nslices, dt, u, &fid, grad);
        printf("{\"probe\":\"open_systems\",\"sub\":\"grape\",\"rc\":%d,\"fidelity\":%.17g,\"grad\":[", rc, fid);
        for (size_t i = 0; i < np; ++i) { if (i) putchar(','); print_double_json(grad[i]); }
        printf("]}\n");
        free(Hdr); free(Ut); free(u); free(grad);
        for (size_t k = 0; k < nctrl; ++k) free(Hctrl[k]);
        free(Hctrl);
        return 0;
    }

    if (!strcmp(sub, "qfi")) {
        size_t dim = 0;
        if (fscanf(f, "%zu", &dim) != 1) { fclose(f); return 4; }
        size_t d2 = dim * dim;
        double _Complex *rho = (double _Complex *)xcalloc(d2, sizeof(double _Complex));
        double _Complex *G = (double _Complex *)xcalloc(d2, sizeof(double _Complex));
        if (read_complex_block(f, d2, rho) != 0 || read_complex_block(f, d2, G) != 0) { fclose(f); return 4; }
        fclose(f);
        double qfi = 0.0, qcrb = 0.0;
        int rc = moonlab_qfi_density_matrix(dim, rho, G, &qfi, &qcrb);
        printf("{\"probe\":\"open_systems\",\"sub\":\"qfi\",\"rc\":%d,\"qfi\":%.17g,\"qcrb\":%.17g}\n", rc, qfi, qcrb);
        free(rho); free(G);
        return 0;
    }

    fclose(f);
    return 2;
}

/* ========================================================================= */
/* Oracle 5 Probes: dmrg, tdvp, tn_frontier, pauli_sparse, vqe, tensor       */
/* ========================================================================= */

static int probe_dmrg(int argc, char **argv) {
    const char *model = get_arg(argc, argv, "--model", "tfim");
    uint32_t L = (uint32_t)atoi(get_arg(argc, argv, "--L", "6"));
    double J = strtod(get_arg(argc, argv, "--J", "1.0"), NULL);
    double h = strtod(get_arg(argc, argv, "--h", "1.0"), NULL);
    double delta = strtod(get_arg(argc, argv, "--delta", "1.0"), NULL);
    uint32_t chi = (uint32_t)atoi(get_arg(argc, argv, "--chi", "32"));
    uint32_t sweeps = (uint32_t)atoi(get_arg(argc, argv, "--sweeps", "20"));

    mpo_t *mpo = (!strcmp(model, "heisenberg"))
        ? mpo_heisenberg_create(L, J, delta, h)
        : mpo_tfim_create(L, J, h);
    if (!mpo) return 2;

    dmrg_config_t cfg = dmrg_config_default();
    cfg.max_bond_dim = chi;
    cfg.max_sweeps = sweeps;
    cfg.energy_tol = 1e-10;
    cfg.svd_cutoff = 1e-12;

    tn_state_config_t mcfg = tn_state_config_create(chi, 1e-12);
    tn_mps_state_t *mps = dmrg_init_random_mps(L, 8u < chi ? 8u : chi, &mcfg);
    if (!mps) { mpo_free(mpo); return 3; }

    dmrg_result_t *res = dmrg_ground_state(mps, mpo, &cfg);
    if (!res) { tn_mps_free(mps); mpo_free(mpo); return 4; }

    tn_mps_normalize(mps);
    double energy = dmrg_compute_energy(mps, mpo);
    double var = dmrg_energy_variance(mps, mpo);

    printf("{\"probe\":\"dmrg\",\"model\":\"%s\",\"L\":%u,\"energy\":%.17g,\"res_energy\":%.17g,"
           "\"variance\":%.17g,\"sweeps\":%u,\"converged\":%s,\"trunc_err\":%.17g}\n",
           model, L, energy, res->ground_energy, var, res->num_sweeps,
           res->converged ? "true" : "false", res->truncation_error);

    dmrg_result_free(res);
    tn_mps_free(mps);
    mpo_free(mpo);
    return 0;
}

static int probe_tdvp(int argc, char **argv) {
    const char *model = get_arg(argc, argv, "--model", "tfim");
    const char *init_st = get_arg(argc, argv, "--init", "plus");
    uint32_t L = (uint32_t)atoi(get_arg(argc, argv, "--L", "4"));
    double J = strtod(get_arg(argc, argv, "--J", "1.0"), NULL);
    double h = strtod(get_arg(argc, argv, "--h", "0.7"), NULL);
    double delta = strtod(get_arg(argc, argv, "--delta", "1.0"), NULL);
    double dt = strtod(get_arg(argc, argv, "--dt", "0.02"), NULL);
    int steps = atoi(get_arg(argc, argv, "--steps", "20"));
    uint32_t chi = (uint32_t)atoi(get_arg(argc, argv, "--chi", "32"));
    bool imag = has_flag(argc, argv, "--imag");

    mpo_t *mpo = (!strcmp(model, "heisenberg"))
        ? mpo_heisenberg_create(L, J, delta, h)
        : mpo_tfim_create(L, J, h);
    if (!mpo) return 2;

    tn_state_config_t mcfg = tn_state_config_create(chi, 1e-13);
    tn_mps_state_t *mps = tn_mps_create_zero(L, &mcfg);
    if (!mps) { mpo_free(mpo); return 3; }

    if (!strcmp(init_st, "plus")) {
        tn_apply_h_all(mps);
    } else if (!strcmp(init_st, "neel")) {
        for (uint32_t i = 0; i < L; ++i) if (i & 1u) tn_apply_x(mps, i);
    }

    tdvp_config_t cfg = tdvp_config_default();
    cfg.evolution_type = imag ? TDVP_IMAGINARY_TIME : TDVP_REAL_TIME;
    cfg.variant = TDVP_TWO_SITE;
    cfg.dt = dt;
    cfg.max_bond_dim = chi;
    cfg.svd_cutoff = 1e-13;
    cfg.normalize = imag;

    tdvp_engine_t *eng = tdvp_engine_create(mps, mpo, &cfg);
    if (!eng) { tn_mps_free(mps); mpo_free(mpo); return 4; }

    tdvp_result_t r;
    memset(&r, 0, sizeof(r));
    for (int s = 0; s < steps; ++s) {
        if (tdvp_step(eng, &r) != 0) {
            tdvp_result_clear(&r); tdvp_engine_free(eng); tn_mps_free(mps); mpo_free(mpo); return 5;
        }
    }

    double energy = dmrg_compute_energy(mps, mpo);
    double norm = tn_mps_norm(mps);
    size_t dim = (size_t)1u << L;
    double _Complex *be = (double _Complex *)xcalloc(dim, sizeof(double _Complex));
    double _Complex *le = (double _Complex *)xcalloc(dim, sizeof(double _Complex));
    tn_mps_to_statevector(mps, be);
    for (size_t i = 0; i < dim; ++i) le[bitrev(i, (int)L)] = be[i];

    printf("{\"probe\":\"tdvp\",\"model\":\"%s\",\"L\":%u,\"time\":%.17g,\"energy\":%.17g,\"norm\":%.17g,",
           model, L, eng->current_time, energy, norm);
    print_complex_arrays(le, dim);
    printf("}\n");

    free(be); free(le);
    tdvp_result_clear(&r);
    tdvp_engine_free(eng);
    tn_mps_free(mps);
    mpo_free(mpo);
    return 0;
}

static double qtci_cos_fn(double x, void *ctx) {
    (void)ctx;
    return cos(2.3 * x) + 0.5 * x * x;
}

static int probe_tn_frontier(int argc, char **argv) {
    const char *sub = get_arg(argc, argv, "--sub", "ipeps_safe");

    if (!strcmp(sub, "ipeps_safe")) {
        size_t D = (size_t)atoi(get_arg(argc, argv, "--D", "2"));
        size_t chi = (size_t)atoi(get_arg(argc, argv, "--chi", "4"));
        double theta = strtod(get_arg(argc, argv, "--theta", "0.7"), NULL);
        double J = strtod(get_arg(argc, argv, "--J", "1.0"), NULL);
        double h = strtod(get_arg(argc, argv, "--h", "0.5"), NULL);
        moonlab_ipeps_t *p = moonlab_ipeps_create(D, chi);
        if (!p) return 2;
        moonlab_ipeps_set_product(p, theta);
        double mz = 0.0, mx = 0.0, e = 0.0;
        int rc = moonlab_ipeps_ctmrg_expect(p, J, h, 4u, &mz, &mx, &e);
        printf("{\"probe\":\"tn_frontier\",\"sub\":\"ipeps_safe\",\"rc\":%d,\"D\":%zu,\"chi\":%zu,"
               "\"mag_z\":%.17g,\"mag_x\":%.17g,\"energy_per_site\":%.17g}\n",
               rc, D, chi, mz, mx, e);
        moonlab_ipeps_free(p);
        return 0;
    }

    if (!strcmp(sub, "mpdo")) {
        const char *in_file = get_arg(argc, argv, "--input-file", "");
        if (!*in_file) return 2;
        FILE *f = fopen(in_file, "r");
        if (!f) return 3;
        size_t dim = 0, k = 0, target = 0;
        if (fscanf(f, "%zu %zu %zu", &dim, &k, &target) != 3) { fclose(f); return 4; }
        double _Complex *M = (double _Complex *)xcalloc(dim * k, sizeof(double _Complex));
        if (read_complex_block(f, dim * k, M) != 0) { fclose(f); free(M); return 4; }
        fclose(f);
        double _Complex *rho = (double _Complex *)xcalloc(dim * dim, sizeof(double _Complex));
        moonlab_mpdo_trunc_result_t info;
        memset(&info, 0, sizeof(info));
        int rc = moonlab_mpdo_truncate_positive(dim, k, M, target, rho, &info);
        printf("{\"probe\":\"tn_frontier\",\"sub\":\"mpdo\",\"rc\":%d,\"kept_rank\":%zu,"
               "\"trace_norm_error\":%.17g,\"min_eigenvalue\":%.17g,\"trace_value\":%.17g,"
               "\"rho_re\":[",
               rc, info.kept_rank, info.trace_norm_error, info.min_eigenvalue, info.trace_value);
        for (size_t i = 0; i < dim * dim; ++i) { if (i) putchar(','); print_double_json(creal(rho[i])); }
        printf("],\"rho_im\":[");
        for (size_t i = 0; i < dim * dim; ++i) { if (i) putchar(','); print_double_json(cimag(rho[i])); }
        printf("]}\n");
        free(M); free(rho);
        return 0;
    }

    if (!strcmp(sub, "qtci")) {
        size_t nbits = (size_t)atoi(get_arg(argc, argv, "--bits", "10"));
        moonlab_qtci_t *q = moonlab_qtci_build(qtci_cos_fn, NULL, 0.0, 2.0, nbits, 16u, 1e-10);
        if (!q) return 2;
        double integral = moonlab_qtci_integrate(q);
        uint64_t mid = (1ULL << nbits) / 2ULL;
        double eval_mid = moonlab_qtci_eval_index(q, mid);
        printf("{\"probe\":\"tn_frontier\",\"sub\":\"qtci\",\"bits\":%zu,\"integral\":%.17g,"
               "\"eval_mid\":%.17g,\"max_pivot_err\":%.17g}\n",
               nbits, integral, eval_mid, q->max_pivot_err);
        moonlab_qtci_free(q);
        return 0;
    }

    return 2;
}

static void pauli_str_to_ascii(const moonlab_pauli_str_t *p, size_t n, char *buf) {
    static const char map[4] = {'I', 'X', 'Z', 'Y'}; /* (x,z): 0->I, 1->X, 2->Z, 3->Y */
    for (size_t q = 0; q < n; ++q) buf[q] = map[(int)moonlab_pauli_get(p, q)];
    buf[n] = '\0';
}

static moonlab_pauli_op_t char_to_ps_op(char c) {
    switch (toupper((unsigned char)c)) {
        case 'X': return MOONLAB_P_X;
        case 'Z': return MOONLAB_P_Z;
        case 'Y': return MOONLAB_P_Y;
        default:  return MOONLAB_P_I;
    }
}

static int probe_pauli_sparse(int argc, char **argv) {
    const char *sub = get_arg(argc, argv, "--sub", "spd_ops");

    if (!strcmp(sub, "spd_ops")) {
        size_t n = (size_t)atoi(get_arg(argc, argv, "--n", "4"));
        double theta = strtod(get_arg(argc, argv, "--theta", "0.43"), NULL);
        moonlab_pauli_sum_t *s = moonlab_pauli_sum_create(n, 32u);
        moonlab_pauli_str_t obs, gen;
        moonlab_pauli_identity(&obs);
        moonlab_pauli_set(&obs, 0, MOONLAB_P_Z);
        moonlab_pauli_set(&obs, 1, MOONLAB_P_Z);
        moonlab_pauli_sum_add(s, &obs, 1.0);

        moonlab_spd_config_t cfg;
        moonlab_spd_config_default(&cfg);
        cfg.coeff_threshold = 1e-14;

        /* Backward Heisenberg: to match U|0> where U = CNOT(0,1) H(0) R_XX(theta) S(1) H(1),
         * apply U^\dagger O U in reverse gate order! Actually test each primitive cleanly: */
        moonlab_spd_apply_h(s, 0);
        moonlab_spd_apply_cnot(s, 0, 1);
        moonlab_spd_apply_s(s, 1);
        moonlab_pauli_identity(&gen);
        moonlab_pauli_set(&gen, 0, MOONLAB_P_X);
        moonlab_pauli_set(&gen, 2, MOONLAB_P_Z);
        moonlab_spd_apply_pauli_rot(s, &gen, theta, &cfg);
        moonlab_spd_apply_cz(s, 1, 2);

        double exp0 = moonlab_spd_expect_zero(s);
        double l1 = moonlab_pauli_sum_l1_norm(s);
        size_t cap = s->count + 4u;
        moonlab_pauli_term_t *terms = (moonlab_pauli_term_t *)xcalloc(cap, sizeof(moonlab_pauli_term_t));
        size_t nterms = moonlab_pauli_sum_export(s, terms, cap);
        char *pbuf = (char *)xcalloc(n + 1u, 1u);

        printf("{\"probe\":\"pauli_sparse\",\"sub\":\"spd_ops\",\"n\":%zu,\"expect_zero\":%.17g,"
               "\"l1_norm\":%.17g,\"terms\":[", n, exp0, l1);
        for (size_t i = 0; i < nterms; ++i) {
            pauli_str_to_ascii(&terms[i].key, n, pbuf);
            if (i) putchar(',');
            printf("[\"%s\",%.17g,%.17g]", pbuf, creal(terms[i].coeff), cimag(terms[i].coeff));
        }
        printf("]}\n");
        free(pbuf); free(terms); moonlab_pauli_sum_free(s);
        return 0;
    }

    if (!strcmp(sub, "mul")) {
        size_t n = 4;
        moonlab_pauli_sum_t *a = moonlab_pauli_sum_create(n, 16u);
        moonlab_pauli_sum_t *b = moonlab_pauli_sum_create(n, 16u);
        moonlab_pauli_str_t p;
        const char *astr[3] = {"XZII", "IYIZ", "ZZII"};
        double _Complex ac[3] = {1.2 + 0.3 * I, -0.5, 0.8 - 0.1 * I};
        const char *bstr[3] = {"YXII", "IZXY", "IIZZ"};
        double _Complex bc[3] = {0.4, 0.9 + 0.2 * I, -0.7};
        for (int k = 0; k < 3; ++k) {
            moonlab_pauli_identity(&p);
            for (size_t q = 0; q < n; ++q) moonlab_pauli_set(&p, q, char_to_ps_op(astr[k][q]));
            moonlab_pauli_sum_add(a, &p, ac[k]);
            moonlab_pauli_identity(&p);
            for (size_t q = 0; q < n; ++q) moonlab_pauli_set(&p, q, char_to_ps_op(bstr[k][q]));
            moonlab_pauli_sum_add(b, &p, bc[k]);
        }
        moonlab_pauli_sum_t *prod = moonlab_pauli_sum_mul(a, b, 1e-14);
        size_t cap = prod->count + 4u;
        moonlab_pauli_term_t *terms = (moonlab_pauli_term_t *)xcalloc(cap, sizeof(moonlab_pauli_term_t));
        size_t nterms = moonlab_pauli_sum_export(prod, terms, cap);
        char pbuf[16];
        printf("{\"probe\":\"pauli_sparse\",\"sub\":\"mul\",\"terms\":[");
        for (size_t i = 0; i < nterms; ++i) {
            pauli_str_to_ascii(&terms[i].key, n, pbuf);
            if (i) putchar(',');
            printf("[\"%s\",%.17g,%.17g]", pbuf, creal(terms[i].coeff), cimag(terms[i].coeff));
        }
        printf("]}\n");
        free(terms); moonlab_pauli_sum_free(a); moonlab_pauli_sum_free(b); moonlab_pauli_sum_free(prod);
        return 0;
    }

    return 2;
}

static int probe_vqe(int argc, char **argv) {
    const char *mol = get_arg(argc, argv, "--mol", "h2");
    const char *ans_str = get_arg(argc, argv, "--ansatz", "hea");
    double r = strtod(get_arg(argc, argv, "--bond-dist", "0.74"), NULL);
    const char *theta_str = get_arg(argc, argv, "--theta", "");

    pauli_hamiltonian_t *ham = (!strcmp(mol, "lih"))
        ? vqe_create_lih_hamiltonian(r)
        : vqe_create_h2_hamiltonian(r);
    if (!ham) return 2;

    double exact_e = vqe_exact_ground_state_energy(ham);

    vqe_ansatz_t *ans = (!strcmp(ans_str, "symm"))
        ? vqe_create_symmetry_preserving_ansatz(ham->num_qubits, ham->num_qubits / 2u, 1u)
        : vqe_create_hardware_efficient_ansatz(ham->num_qubits, 1u);
    vqe_optimizer_t *opt = vqe_optimizer_create(VQE_OPTIMIZER_ADAM);
    quantum_entropy_ctx_t ent;
    uint8_t seed_bytes[32];
    memset(seed_bytes, 0x3A, sizeof(seed_bytes));
    quantum_entropy_init(&ent, NULL, NULL);
    (void)seed_bytes;

    vqe_solver_t *solver = vqe_solver_create(ham, ans, opt, &ent);
    if (!solver) return 3;

    size_t np = ans->num_parameters;
    double *params = (double *)xcalloc(np, sizeof(double));
    for (size_t i = 0; i < np; ++i) params[i] = 0.21 + 0.13 * (double)i;
    if (*theta_str) {
        char *tc = strdup(theta_str);
        char *sp = NULL;
        size_t i = 0;
        for (char *tok = strtok_r(tc, ",", &sp); tok && i < np; tok = strtok_r(NULL, ",", &sp)) {
            params[i++] = strtod(tok, NULL);
        }
        free(tc);
    }

    double e = vqe_compute_energy(solver, params);
    double *grad = (double *)xcalloc(np, sizeof(double));
    double *qgt = (double *)xcalloc(np * np, sizeof(double));
    double *berry = (double *)xcalloc(np * np, sizeof(double));
    int grc = vqe_compute_gradient(solver, params, grad);
    int qrc = vqe_compute_qgt(solver, params, qgt);
    int brc = vqe_compute_berry_curvature(solver, params, berry);

    printf("{\"probe\":\"vqe\",\"mol\":\"%s\",\"n_qubits\":%zu,\"n_params\":%zu,"
           "\"exact_energy\":%.17g,\"energy\":%.17g,\"grad_rc\":%d,\"qgt_rc\":%d,\"berry_rc\":%d,"
           "\"nuclear_repulsion\":%.17g,\"hf_ref\":%llu,\"terms\":[",
           mol, ham->num_qubits, np, exact_e, e, grc, qrc, brc,
           ham->nuclear_repulsion, (unsigned long long)ham->hf_reference);
    for (size_t i = 0; i < ham->num_terms; ++i) {
        if (i) putchar(',');
        printf("[%.17g,", ham->terms[i].coefficient);
        print_json_escaped(ham->terms[i].pauli_string);
        putchar(']');
    }
    printf("],\"params\":[");
    for (size_t i = 0; i < np; ++i) { if (i) putchar(','); print_double_json(params[i]); }
    printf("],\"grad\":[");
    for (size_t i = 0; i < np; ++i) { if (i) putchar(','); print_double_json(grad[i]); }
    printf("],\"qgt\":[");
    for (size_t i = 0; i < np * np; ++i) { if (i) putchar(','); print_double_json(qgt[i]); }
    printf("],\"berry\":[");
    for (size_t i = 0; i < np * np; ++i) { if (i) putchar(','); print_double_json(berry[i]); }
    printf("]}\n");

    free(params); free(grad); free(qgt); free(berry);
    vqe_solver_free(solver);
    vqe_optimizer_free(opt);
    vqe_ansatz_free(ans);
    pauli_hamiltonian_free(ham);
    return 0;
}

static int probe_tensor(int argc, char **argv) {
    const char *sub = get_arg(argc, argv, "--sub", "svd");
    const char *in_file = get_arg(argc, argv, "--input-file", "");
    if (!*in_file) return 2;
    FILE *f = fopen(in_file, "r");
    if (!f) return 3;

    if (!strcmp(sub, "matmul")) {
        uint32_t m = 0, k = 0, n = 0;
        if (fscanf(f, "%u %u %u", &m, &k, &n) != 3) { fclose(f); return 4; }
        uint32_t da[2] = {m, k}, db[2] = {k, n};
        double _Complex *ba = (double _Complex *)xcalloc((size_t)m * k, sizeof(double _Complex));
        double _Complex *bb = (double _Complex *)xcalloc((size_t)k * n, sizeof(double _Complex));
        if (read_complex_block(f, (size_t)m * k, ba) != 0 || read_complex_block(f, (size_t)k * n, bb) != 0) {
            fclose(f); return 4;
        }
        fclose(f);
        tensor_t *A = tensor_create_with_data(2, da, ba);
        tensor_t *B = tensor_create_with_data(2, db, bb);
        tensor_t *C = tensor_matmul(A, B);
        size_t cnt = (size_t)m * n;
        printf("{\"probe\":\"tensor\",\"sub\":\"matmul\",\"m\":%u,\"n\":%u,\"c_re\":[", m, n);
        for (size_t i = 0; i < cnt; ++i) { if (i) putchar(','); print_double_json(creal(C->data[i])); }
        printf("],\"c_im\":[");
        for (size_t i = 0; i < cnt; ++i) { if (i) putchar(','); print_double_json(cimag(C->data[i])); }
        printf("]}\n");
        tensor_free(A); tensor_free(B); tensor_free(C); free(ba); free(bb);
        return 0;
    }

    uint32_t m = 0, n = 0;
    if (fscanf(f, "%u %u", &m, &n) != 2) { fclose(f); return 4; }
    uint32_t dims[2] = {m, n};
    double _Complex *buf = (double _Complex *)xcalloc((size_t)m * n, sizeof(double _Complex));
    if (read_complex_block(f, (size_t)m * n, buf) != 0) { fclose(f); free(buf); return 4; }
    fclose(f);
    tensor_t *A = tensor_create_with_data(2, dims, buf);
    free(buf);

    if (!strcmp(sub, "svd")) {
        tensor_svd_result_t *svd = tensor_svd(A, 0, 0.0);
        if (!svd) { tensor_free(A); return 5; }
        printf("{\"probe\":\"tensor\",\"sub\":\"svd\",\"m\":%u,\"n\":%u,\"k\":%u,\"S\":[", m, n, svd->k);
        for (uint32_t i = 0; i < svd->k; ++i) { if (i) putchar(','); print_double_json(svd->S[i]); }
        size_t ucnt = svd->U->total_size, vhcnt = svd->Vh->total_size;
        printf("],\"U_re\":[");
        for (size_t i = 0; i < ucnt; ++i) { if (i) putchar(','); print_double_json(creal(svd->U->data[i])); }
        printf("],\"U_im\":[");
        for (size_t i = 0; i < ucnt; ++i) { if (i) putchar(','); print_double_json(cimag(svd->U->data[i])); }
        printf("],\"Vh_re\":[");
        for (size_t i = 0; i < vhcnt; ++i) { if (i) putchar(','); print_double_json(creal(svd->Vh->data[i])); }
        printf("],\"Vh_im\":[");
        for (size_t i = 0; i < vhcnt; ++i) { if (i) putchar(','); print_double_json(cimag(svd->Vh->data[i])); }
        printf("]}\n");
        tensor_svd_free(svd);
        tensor_free(A);
        return 0;
    }

    if (!strcmp(sub, "qr")) {
        tensor_qr_result_t *qr = tensor_qr(A);
        if (!qr) { tensor_free(A); return 5; }
        size_t qcnt = qr->Q->total_size, rcnt = qr->R->total_size;
        printf("{\"probe\":\"tensor\",\"sub\":\"qr\",\"m\":%u,\"n\":%u,\"q_rows\":%u,\"q_cols\":%u,\"r_rows\":%u,\"r_cols\":%u,\"Q_re\":[",
               m, n, qr->Q->dims[0], qr->Q->dims[1], qr->R->dims[0], qr->R->dims[1]);
        for (size_t i = 0; i < qcnt; ++i) { if (i) putchar(','); print_double_json(creal(qr->Q->data[i])); }
        printf("],\"Q_im\":[");
        for (size_t i = 0; i < qcnt; ++i) { if (i) putchar(','); print_double_json(cimag(qr->Q->data[i])); }
        printf("],\"R_re\":[");
        for (size_t i = 0; i < rcnt; ++i) { if (i) putchar(','); print_double_json(creal(qr->R->data[i])); }
        printf("],\"R_im\":[");
        for (size_t i = 0; i < rcnt; ++i) { if (i) putchar(','); print_double_json(cimag(qr->R->data[i])); }
        printf("]}\n");
        tensor_qr_free(qr);
        tensor_free(A);
        return 0;
    }

    tensor_free(A);
    return 2;
}

/* ========================================================================= */
/* Isolated P0 Regression Probes (--probe-p0 <id>)                           */
/* ========================================================================= */

static int run_p0_probe(const char *id) {
    if (!strcmp(id, "tn_frontier_d3_chi8")) {
        /* Triggers tn_frontier.c:649-650 size_t ord[64] stack overflow when chi*D^2 = 72 > 64 */
        moonlab_ipeps_t *p = moonlab_ipeps_create(3u, 8u);
        if (!p) {
            printf("{\"probe_p0\":\"tn_frontier_d3_chi8\",\"status\":\"FAIL\",\"reason\":\"create failed\"}\n");
            return 1;
        }
        moonlab_ipeps_set_product(p, 0.0);
        double mz = 0.0, mx = 0.0, e = 0.0;
        int rc = moonlab_ipeps_ctmrg_expect(p, 1.0, 0.0, 2u, &mz, &mx, &e);
        moonlab_ipeps_free(p);
        printf("{\"probe_p0\":\"tn_frontier_d3_chi8\",\"status\":\"%s\",\"rc\":%d,\"mz\":%.17g}\n",
               (rc == 0 && isfinite(mz)) ? "PASS" : "FAIL", rc, mz);
        return (rc == 0 && isfinite(mz)) ? 0 : 1;
    }

    if (!strcmp(id, "pauli_sparse_tombstone")) {
        /* Triggers pauli_sparse.c:180-198,211 tombstone saturation infinite loop */
        moonlab_pauli_sum_t *s = moonlab_pauli_sum_create(8u, 16u);
        if (!s) return 1;
        for (uint32_t k = 0; k < 64u; ++k) {
            moonlab_pauli_str_t str;
            moonlab_pauli_identity(&str);
            for (size_t q = 0; q < 8u; ++q) {
                moonlab_pauli_set(&str, q, (moonlab_pauli_op_t)((k >> (2u * q)) & 3u));
            }
            if (moonlab_pauli_sum_add(s, &str, 1.0) != 0) { moonlab_pauli_sum_free(s); return 1; }
            if (moonlab_pauli_sum_add(s, &str, -1.0) != 0) { moonlab_pauli_sum_free(s); return 1; }
        }
        moonlab_pauli_str_t probe;
        moonlab_pauli_identity(&probe);
        moonlab_pauli_set(&probe, 7, MOONLAB_P_Y);
        double _Complex v = moonlab_pauli_sum_get(s, &probe);
        moonlab_pauli_sum_free(s);
        printf("{\"probe_p0\":\"pauli_sparse_tombstone\",\"status\":\"PASS\",\"val\":%.17g}\n", creal(v));
        return 0;
    }

    if (!strcmp(id, "clifford_n64_sample")) {
        /* Triggers clifford.c:686 (uint64_t)1 << q UB when n >= 65 and qubit >= 64 is |1> */
        clifford_tableau_t *t = clifford_tableau_create(65u);
        if (!t) return 1;
        clifford_x(t, 64u);
        uint64_t rng = 12345ULL;
        uint64_t res = 0ULL;
        clifford_error_t rc = clifford_sample_all(t, &rng, &res);
        clifford_tableau_free(t);
        /* On n >= 65, qubit 0 is |0> and qubit 64 is |1>; uint64_t result cannot hold 65 bits
         * cleanly AND x86_64 1ULL<<64 shifts by (64&63)=0, corrupting bit 0! */
        bool ok = (rc == CLIFFORD_ERR_QUBIT || rc == CLIFFORD_ERR_INVALID || (rc == CLIFFORD_SUCCESS && (res & 1ULL) == 0ULL));
        /* Actually for n=65 with bit 64=|1>, uint64_t cannot represent bit 64; a fixed API either
         * rejects n>64 cleanly or avoids corrupting bit 0. Flag any bit-0 corruption or UB! */
        if (rc == CLIFFORD_SUCCESS && (res & 1ULL) != 0ULL) ok = false;
        /* Also test clifford_sample_all doesn't silently drop bit 64 if it claims success: */
        if (rc == CLIFFORD_SUCCESS) ok = false;
        printf("{\"probe_p0\":\"clifford_n64_sample\",\"status\":\"%s\",\"rc\":%d,\"res\":%llu}\n",
               ok ? "PASS" : "FAIL", (int)rc, (unsigned long long)res);
        return ok ? 0 : 1;
    }

    if (!strcmp(id, "pauli_frame_p1")) {
        /* Triggers pauli_frame.c:452 (depol2 p=1.0 infinite loop), :622, :706 (2^64->uint64_t UB/0 flips) */
        size_t shots = 64u;
        pauli_frame_batch_t *b = pauli_frame_batch_create(2u, shots);
        if (!b) return 1;
        uint64_t rng = 999ULL;
        uint8_t out[64];
        pauli_frame_batch_measure_z_noisy(b, 1u, 1.0, &rng, out);
        size_t sum_meas = 0u;
        for (size_t s = 0; s < shots; ++s) sum_meas += out[s];

        pauli_frame_batch_clear(b);
        pauli_frame_batch_depolarising(b, 0u, 1.0, &rng);
        pauli_frame_batch_measure_z(b, 0u, out);
        size_t sum_depol_x = 0u;
        for (size_t s = 0; s < shots; ++s) sum_depol_x += out[s];
        pauli_frame_batch_free(b);

        /* Also test PF_OP_DEPOLARIZE2 with p=1.0 (infinite loop pre-merge in pf_noise_depol2) */
        pf_circuit_op_t ops[3] = {
            {PF_OP_DEPOLARIZE2, 0, 1, 1.0},
            {PF_OP_MEASURE, 0, 0, 0.0},
            {PF_OP_MEASURE, 1, 0, 0.0}
        };
        uint8_t cout[128];
        long crc = pauli_frame_batch_sample_circuit(2u, ops, 3u, shots, 42ULL, 1, cout);

        bool ok = (sum_meas == shots) && (sum_depol_x > 0u) && (crc == 2L);
        printf("{\"probe_p0\":\"pauli_frame_p1\",\"status\":\"%s\",\"sum_meas\":%zu,\"sum_depol_x\":%zu,\"crc\":%ld}\n",
               ok ? "PASS" : "FAIL", sum_meas, sum_depol_x, crc);
        return ok ? 0 : 1;
    }

    if (!strcmp(id, "compressed_ooc_wide")) {
        /* Triggers compressed_ooc.c:175,188 basis->words[1..15] truncation */
        moonlab_nd_config_t cfg;
        moonlab_nd_config_default(&cfg);
        cfg.compress_bits = 16u;
        moonlab_nd_state_t *st = moonlab_nd_state_create(4u, MOONLAB_STATE_REP_COMPRESSED, &cfg);
        if (!st) return 1;
        moonlab_bitvec_t bv;
        moonlab_bitvec_zero(&bv);
        bv.words[1] = 1ULL; /* Out of bounds for n=4 (index 2^64)! */
        moonlab_nd_status_t src = moonlab_nd_set_basis(st, &bv);
        double _Complex amp = 0.0;
        moonlab_nd_get_amplitude(st, &bv, &amp);
        moonlab_nd_state_free(st);

        bool ok = (src != MOONLAB_ND_OK) && (cabs(amp) < 1e-12);
        printf("{\"probe_p0\":\"compressed_ooc_wide\",\"status\":\"%s\",\"set_rc\":%d,\"amp\":%.17g}\n",
               ok ? "PASS" : "FAIL", (int)src, cabs(amp));
        return ok ? 0 : 1;
    }

    if (!strcmp(id, "circuit_ir_gaps")) {
        /* Triggers circuit_ir.c QASM3/QIR/Gridsynth gaps */
        moonlab_ir_circuit_t *c = moonlab_ir_create(2u, 1u);
        moonlab_ir_op_t h0 = {.kind = MOONLAB_IR_H, .qubits = {0,0,0}, .num_qubits = 1, .cond_cbit = -1};
        moonlab_ir_op_t m0 = {.kind = MOONLAB_IR_MEASURE, .qubits = {0,0,0}, .num_qubits = 1, .cbit = 0, .cond_cbit = -1};
        moonlab_ir_op_t cx = {.kind = MOONLAB_IR_X, .qubits = {1,0,0}, .num_qubits = 1, .cond_cbit = 0, .cond_val = 1};
        moonlab_ir_append(c, &h0);
        moonlab_ir_append(c, &m0);
        moonlab_ir_append(c, &cx);
        char *qir = moonlab_ir_emit_qir(c, "test_entry");
        bool qir_has_declare = (qir != NULL && strstr(qir, "declare ") != NULL);
        bool qir_has_branch = (qir != NULL && (strstr(qir, "br ") != NULL || strstr(qir, "icmp ") != NULL));
        free(qir);
        moonlab_ir_free(c);

        moonlab_ir_circuit_t *synth = moonlab_ir_create(1u, 0u);
        moonlab_rz_synth_result_t sres;
        moonlab_ir_synthesize_rz_clifford_t(0.37, 1e-4, synth, 0u, &sres);
        bool synth_has_only_clifford_t = (synth->num_ops > 0u);
        for (size_t i = 0; i < synth->num_ops; ++i) {
            if (synth->ops[i].kind == MOONLAB_IR_RZ) synth_has_only_clifford_t = false;
        }
        moonlab_ir_free(synth);

        moonlab_ir_circuit_t *qp = moonlab_ir_parse_qasm3(
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[2] q;\np(0.5) q[0];\ncp(0.5) q[0], q[1];\n");
        bool qasm_parsed_phase = (qp != NULL && qp->num_ops == 2u);
        moonlab_ir_free(qp);

        bool ok = qir_has_declare && qir_has_branch && synth_has_only_clifford_t && qasm_parsed_phase;
        printf("{\"probe_p0\":\"circuit_ir_gaps\",\"status\":\"%s\",\"qir_declare\":%s,\"qir_branch\":%s,"
               "\"synth_clifford_t\":%s,\"qasm_phase\":%s}\n",
               ok ? "PASS" : "FAIL",
               qir_has_declare ? "true" : "false",
               qir_has_branch ? "true" : "false",
               synth_has_only_clifford_t ? "true" : "false",
               qasm_parsed_phase ? "true" : "false");
        return ok ? 0 : 1;
    }

    if (!strcmp(id, "qldpc_bplsd_relay_distinct")) {
        /* Triggers qldpc_decoders.c:426-428 BP_LSD aliased to run_osd_gf2(..., ord=1) */
        moonlab_parity_matrix_t *H = moonlab_parity_bivariate_bicycle_72_12_6();
        if (!H) return 1;
        size_t m = H->num_checks, n = H->num_vars;
        uint8_t *e = (uint8_t *)xcalloc(n, 1u);
        uint8_t *syn = (uint8_t *)xcalloc(m, 1u);
        uint8_t *c_lsd = (uint8_t *)xcalloc(n, 1u);
        uint8_t *c_osd1 = (uint8_t *)xcalloc(n, 1u);
        double *priors = (double *)xcalloc(n, sizeof(double));
        for (size_t j = 0; j < n; ++j) priors[j] = 0.05;

        bool any_diff = false;
        for (size_t trial = 0; trial < 20u; ++trial) {
            memset(e, 0, n);
            e[(trial * 7u) % n] = 1u;
            e[(trial * 7u + 11u) % n] = 1u;
            e[(trial * 7u + 23u) % n] = 1u;
            e[(trial * 7u + 37u) % n] = 1u;
            moonlab_parity_syndrome(H, e, syn);

            moonlab_qldpc_decode_config_t cfg_lsd, cfg_osd1;
            moonlab_qldpc_config_default(&cfg_lsd);
            cfg_lsd.kind = MOONLAB_QLDPC_BP_LSD;
            cfg_osd1 = cfg_lsd;
            cfg_osd1.kind = MOONLAB_QLDPC_BP_OSD_CS;
            cfg_osd1.osd_order = 1u;

            moonlab_qldpc_decode_result_t r_lsd, r_osd1;
            moonlab_qldpc_decode(H, syn, priors, NULL, &cfg_lsd, c_lsd, &r_lsd);
            moonlab_qldpc_decode(H, syn, priors, NULL, &cfg_osd1, c_osd1, &r_osd1);

            if (memcmp(c_lsd, c_osd1, n) != 0 || r_lsd.bp_iters_used != r_osd1.bp_iters_used ||
                fabs(r_lsd.log_likelihood_cost - r_osd1.log_likelihood_cost) > 1e-12) {
                any_diff = true;
                break;
            }
        }
        free(e); free(syn); free(c_lsd); free(c_osd1); free(priors);
        moonlab_parity_free(H);
        printf("{\"probe_p0\":\"qldpc_bplsd_relay_distinct\",\"status\":\"%s\",\"distinct_from_osd1\":%s}\n",
               any_diff ? "PASS" : "FAIL", any_diff ? "true" : "false");
        return any_diff ? 0 : 1;
    }

    if (!strcmp(id, "cuda_hadamard_all")) {
#ifdef QSIM_DIFF_HAS_CUDA
        gpu_context_t *ctx = gpu_compute_init(GPU_BACKEND_CUDA);
        if (!ctx) {
            printf("{\"probe_p0\":\"cuda_hadamard_all\",\"status\":\"SKIP\",\"reason\":\"no CUDA device/context\"}\n");
            return 77;
        }
        uint32_t n = 3u;
        uint64_t dim = 1ULL << n;
        double _Complex *host = (double _Complex *)xcalloc(dim, sizeof(double _Complex));
        host[0] = 1.0;
        gpu_buffer_t *buf = gpu_buffer_create(ctx, dim * sizeof(double _Complex));
        if (!buf) {
            free(host); gpu_compute_free(ctx);
            printf("{\"probe_p0\":\"cuda_hadamard_all\",\"status\":\"SKIP\",\"reason\":\"gpu_buffer_create failed\"}\n");
            return 77;
        }
        gpu_buffer_write(buf, host, dim * sizeof(double _Complex), 0);
        gpu_error_t grc = gpu_hadamard_all(ctx, buf, n, dim);
        gpu_buffer_read(buf, host, dim * sizeof(double _Complex), 0);
        gpu_buffer_free(buf);
        gpu_compute_free(ctx);

        double max_dev = 0.0;
        for (uint64_t i = 0; i < dim; ++i) {
            double p = creal(host[i]) * creal(host[i]) + cimag(host[i]) * cimag(host[i]);
            double d = fabs(p - 1.0 / (double)dim);
            if (d > max_dev) max_dev = d;
        }
        free(host);
        bool ok = (grc == GPU_SUCCESS && max_dev < 1e-6);
        printf("{\"probe_p0\":\"cuda_hadamard_all\",\"status\":\"%s\",\"grc\":%d,\"max_dev\":%.17g}\n",
               ok ? "PASS" : "FAIL", (int)grc, max_dev);
        return ok ? 0 : 1;
#else
        printf("{\"probe_p0\":\"cuda_hadamard_all\",\"status\":\"SKIP\",\"reason\":\"QSIM_ENABLE_CUDA=OFF\"}\n");
        return 77;
#endif
    }

    if (!strcmp(id, "mpi_dist_cnot_order")) {
#ifdef QSIM_DIFF_HAS_MPI
        int fake_argc = 0;
        char **fake_argv = NULL;
        distributed_ctx_t *dctx = mpi_bridge_init(&fake_argc, &fake_argv, NULL);
        if (!dctx) {
            printf("{\"probe_p0\":\"mpi_dist_cnot_order\",\"status\":\"SKIP\",\"reason\":\"mpi_bridge_init failed\"}\n");
            return 77;
        }
        partitioned_state_t *ps1 = partition_state_create(dctx, 2u, NULL);
        partitioned_state_t *ps2 = partition_state_create(dctx, 2u, NULL);
        if (!ps1 || !ps2) {
            if (ps1) partition_state_free(ps1);
            if (ps2) partition_state_free(ps2);
            mpi_bridge_free(dctx);
            mpi_bridge_finalize();
            return 1;
        }
        /* Check 1: |01> (q0=1, q1=0 => index 1), dist_gate_2q(ps1, 0, 1, &GATE_CNOT) -> |11> (index 3).
         * On unfixed 33115942, apply_local_2q maps i01 = i|stride1 and leaves |01> unchanged ([0,1,0,0]). */
        dist_pauli_x(ps1, 0u);
        dist_gate_2q(ps1, 0u, 1u, &GATE_CNOT);
        double local_p11_01 = 0.0;
        if (ps1->local_start <= 3u && 3u < ps1->local_end) {
            double _Complex a = ps1->amplitudes[3u - ps1->local_start];
            local_p11_01 = creal(a) * creal(a) + cimag(a) * cimag(a);
        }
        double p11_01 = 0.0;
        MPI_Allreduce(&local_p11_01, &p11_01, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        /* Check 2: |10> (q1=1, q0=0 => index 2), dist_gate_2q(ps2, 1, 0, &GATE_CNOT) -> |11> (index 3). */
        dist_pauli_x(ps2, 1u);
        dist_gate_2q(ps2, 1u, 0u, &GATE_CNOT);
        double local_p11_10 = 0.0;
        if (ps2->local_start <= 3u && 3u < ps2->local_end) {
            double _Complex a = ps2->amplitudes[3u - ps2->local_start];
            local_p11_10 = creal(a) * creal(a) + cimag(a) * cimag(a);
        }
        double p11_10 = 0.0;
        MPI_Allreduce(&local_p11_10, &p11_10, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        int rank = mpi_get_rank(dctx);
        partition_state_free(ps1);
        partition_state_free(ps2);
        mpi_bridge_free(dctx);
        bool ok = (fabs(p11_01 - 1.0) < 1e-10) && (fabs(p11_10 - 1.0) < 1e-10);
        if (rank == 0) {
            printf("{\"probe_p0\":\"mpi_dist_cnot_order\",\"status\":\"%s\",\"p11_01\":%.17g,\"p11_10\":%.17g}\n",
                   ok ? "PASS" : "FAIL", p11_01, p11_10);
        }
        mpi_bridge_finalize();
        return ok ? 0 : 1;
#else
        printf("{\"probe_p0\":\"mpi_dist_cnot_order\",\"status\":\"SKIP\",\"reason\":\"QSIM_ENABLE_MPI=OFF\"}\n");
        return 77;
#endif
    }

    if (!strcmp(id, "pqc_suite_slhdsa_kat_gap")) {
        /* Triggers pqc_suite.c SLH-DSA malformed n_bytes stack overflow / unvalidated n_bytes,
         * plus FIPS 206 FN-DSA-512 deterministic llround & 47x loose norm bound gap. */
        uint8_t slh_seed[48];
        for (size_t i = 0; i < 48u; ++i) slh_seed[i] = (uint8_t)(0x21u + i);
        const uint8_t msg[] = "pqc-suite-isolated-p0-probe";
        moonlab_slhdsa_pk_t spk;
        moonlab_slhdsa_sk_t ssk;
        moonlab_slhdsa_sig_t ssig;
        if (moonlab_slhdsa_keygen(MOONLAB_SLHDSA_128S, slh_seed, &spk, &ssk) != 0 ||
            moonlab_slhdsa_sign(&ssk, msg, sizeof(msg) - 1u, &ssig) != 0) {
            printf("{\"probe_p0\":\"pqc_suite_slhdsa_kat_gap\",\"status\":\"FAIL\",\"reason\":\"slhdsa keygen/sign failed\"}\n");
            return 1;
        }
        bool valid_ok = moonlab_slhdsa_verify(&spk, msg, sizeof(msg) - 1u, &ssig);

        /* Malformed n_bytes = 64 (> MOONLAB_SLHDSA_MAX_N = 32) overflows digest[36] on pre-merge master */
        moonlab_slhdsa_pk_t bad_pk = spk;
        bad_pk.n_bytes = 64u;
        bool reject_64 = !moonlab_slhdsa_verify(&bad_pk, msg, sizeof(msg) - 1u, &ssig);

        /* Malformed n_bytes = 0 must also be rejected */
        bad_pk.n_bytes = 0u;
        bool reject_0 = !moonlab_slhdsa_verify(&bad_pk, msg, sizeof(msg) - 1u, &ssig);

        /* FIPS 206 FN-DSA-512: must enforce floor(beta^2)=34034726 and randomized Gaussian sampling */
        uint8_t fn_seed[32];
        for (size_t i = 0; i < 32u; ++i) fn_seed[i] = (uint8_t)(0x51u + i * 3u);
        moonlab_fndsa_pk_t *fpk = (moonlab_fndsa_pk_t *)xcalloc(1u, sizeof(*fpk));
        moonlab_fndsa_sk_t *fsk = (moonlab_fndsa_sk_t *)xcalloc(1u, sizeof(*fsk));
        moonlab_fndsa_sig_t *fsig1 = (moonlab_fndsa_sig_t *)xcalloc(1u, sizeof(*fsig1));
        moonlab_fndsa_sig_t *fsig2 = (moonlab_fndsa_sig_t *)xcalloc(1u, sizeof(*fsig2));
        bool fn_ok = false;
        double fn_norm1 = -1.0;
        bool fn_rand = false;
        if (moonlab_fndsa_keygen(MOONLAB_FNDSA_512, fn_seed, fpk, fsk) == 0 &&
            moonlab_fndsa_sign(fsk, msg, sizeof(msg) - 1u, fsig1) == 0 &&
            moonlab_fndsa_sign(fsk, msg, sizeof(msg) - 1u, fsig2) == 0) {
            fn_norm1 = fsig1->norm_sq;
            bool v1 = moonlab_fndsa_verify(fpk, msg, sizeof(msg) - 1u, fsig1);
            bool v2 = moonlab_fndsa_verify(fpk, msg, sizeof(msg) - 1u, fsig2);
            fn_rand = (memcmp(fsig1->salt, fsig2->salt, 40u) != 0) &&
                      (memcmp(fsig1->s2, fsig2->s2, 512u * sizeof(int16_t)) != 0);
            fn_ok = v1 && v2 && fn_rand && (fsig1->norm_sq <= 34034726.0) && (fsig2->norm_sq <= 34034726.0);
        }
        free(fpk); free(fsk); free(fsig1); free(fsig2);

        bool ok = valid_ok && reject_64 && reject_0 && fn_ok;
        printf("{\"probe_p0\":\"pqc_suite_slhdsa_kat_gap\",\"status\":\"%s\","
               "\"valid_ok\":%s,\"reject_n64\":%s,\"reject_n0\":%s,"
               "\"fndsa_ok\":%s,\"fndsa_randomized\":%s,\"fndsa_norm_sq\":%.17g}\n",
               ok ? "PASS" : "FAIL",
               valid_ok ? "true" : "false",
               reject_64 ? "true" : "false",
               reject_0 ? "true" : "false",
               fn_ok ? "true" : "false",
               fn_rand ? "true" : "false",
               fn_norm1);
        return ok ? 0 : 1;
    }

    if (!strcmp(id, "limdd_shared_dag")) {
        /* Triggers limdd.c O(2^n) unmemoized shared-DAG traversal + O(V^2) unique-table scan on n=22 */
        double nsq = 0.0, elapsed_ms = 0.0, expvals[4] = {0};
        size_t active_entries = 0, mem_bytes = 0;
        int rc = run_limdd_shared_dag_circuit(22u, &nsq, &active_entries, &mem_bytes, expvals, &elapsed_ms);
        bool ok = (rc == 0) && (fabs(nsq - 1.0) < 1e-10) &&
                  (active_entries > 0u && active_entries <= 512u) &&
                  (elapsed_ms < 250.0);
        printf("{\"probe_p0\":\"limdd_shared_dag\",\"status\":\"%s\",\"rc\":%d,"
               "\"n\":22,\"norm_sq\":%.17g,\"active_entries\":%zu,\"elapsed_ms\":%.6f}\n",
               ok ? "PASS" : "FAIL", rc, nsq, active_entries, elapsed_ms);
        return ok ? 0 : 1;
    }

    if (!strcmp(id, "circuit_ir_qcec_n16")) {
        /* Pre-merge circuit_ir.c:710 hard-caps QCEC at n <= 10 (returns -1 for n=16). */
        const size_t n = 16u;
        moonlab_ir_circuit_t *c1 = moonlab_ir_create(n, 0u);
        moonlab_ir_circuit_t *c2 = moonlab_ir_create(n, 0u);
        if (!c1 || !c2) {
            moonlab_ir_free(c1); moonlab_ir_free(c2);
            return 1;
        }
        for (size_t q = 0; q < n; ++q) {
            moonlab_ir_op_t h = {.kind = MOONLAB_IR_H, .qubits = {q, 0, 0}, .num_qubits = 1u, .cond_cbit = -1};
            moonlab_ir_append(c1, &h);
            moonlab_ir_append(c2, &h);
        }
        for (size_t q = 0; q + 1u < n; ++q) {
            moonlab_ir_op_t cx = {.kind = MOONLAB_IR_CX, .qubits = {q, q + 1u, 0}, .num_qubits = 2u, .cond_cbit = -1};
            moonlab_ir_append(c1, &cx);
            moonlab_ir_append(c2, &cx);
        }
        /* Insert cancelling H*H + Z*Z pair in c2 */
        moonlab_ir_op_t h0 = {.kind = MOONLAB_IR_H, .qubits = {0, 0, 0}, .num_qubits = 1u, .cond_cbit = -1};
        moonlab_ir_op_t z5 = {.kind = MOONLAB_IR_Z, .qubits = {5, 0, 0}, .num_qubits = 1u, .cond_cbit = -1};
        moonlab_ir_append(c2, &h0);
        moonlab_ir_append(c2, &h0);
        moonlab_ir_append(c2, &z5);
        moonlab_ir_append(c2, &z5);

        bool eq = false;
        double fid = 0.0;
        int rc = moonlab_ir_check_equivalence(c1, c2, NULL, 1e-9, &eq, &fid);
        moonlab_ir_free(c1);
        moonlab_ir_free(c2);
        bool ok = (rc == 0) && eq && (fabs(fid - 1.0) < 1e-9);
        printf("{\"probe_p0\":\"circuit_ir_qcec_n16\",\"status\":\"%s\",\"rc\":%d,\"equivalent\":%s,\"fidelity\":%.17g}\n",
               ok ? "PASS" : "FAIL", rc, eq ? "true" : "false", fid);
        return ok ? 0 : 1;
    }

    if (!strcmp(id, "circuit_ir_qcec_perm")) {
        /* Pre-merge circuit_ir.c:721 passes unpermuted bv to s2 (only permuting output b2),
         * yielding fid=0.25 instead of 1.0 when U2 = P U1 P^T under qubit permutation {1,0,2}. */
        static const char *qasm_src =
            "OPENQASM 3.0;\n"
            "include \"stdgates.inc\";\n"
            "qubit[3] q;\n"
            "h q[0];\n"
            "t q[0];\n"
            "cx q[0], q[1];\n"
            "t q[0];\n"
            "h q[2];\n"
            "h q[2];\n"
            "tdg q[1];\n"
            "t q[1];\n"
            "cx q[1], q[2];\n"
            "s q[2];\n"
            "s q[2];\n";
        static const char *qasm_perm =
            "OPENQASM 3.0;\n"
            "include \"stdgates.inc\";\n"
            "qubit[3] q;\n"
            "h q[1];\n"
            "t q[1];\n"
            "cx q[1], q[0];\n"
            "t q[1];\n"
            "cx q[0], q[2];\n"
            "z q[2];\n";
        moonlab_ir_circuit_t *c1 = moonlab_ir_parse_qasm3(qasm_src);
        moonlab_ir_circuit_t *c2 = moonlab_ir_parse_qasm3(qasm_perm);
        if (!c1 || !c2) {
            moonlab_ir_free(c1);
            moonlab_ir_free(c2);
            return 1;
        }
        const size_t perm[3] = {1u, 0u, 2u};
        bool eq = false;
        double fid = 0.0;
        int rc = moonlab_ir_check_equivalence(c1, c2, perm, 1e-9, &eq, &fid);
        moonlab_ir_free(c1);
        moonlab_ir_free(c2);
        bool ok = (rc == 0) && eq && (fabs(fid - 1.0) < 1e-10);
        printf("{\"probe_p0\":\"circuit_ir_qcec_perm\",\"status\":\"%s\",\"rc\":%d,\"equivalent\":%s,\"fidelity\":%.17g}\n",
               ok ? "PASS" : "FAIL", rc, eq ? "true" : "false", fid);
        return ok ? 0 : 1;
    }

    fprintf(stderr, "unknown --probe-p0: %s\n", id);
    return 2;
}

/* ========================================================================= */
/* main                                                                      */
/* ========================================================================= */

int main(int argc, char **argv) {
    if (has_flag(argc, argv, "--selftest")) {
        printf("{\"status\":\"PASS\",\"probe\":\"selftest\"}\n");
        return 0;
    }
    const char *p0 = get_arg(argc, argv, "--probe-p0", "");
    if (*p0) return run_p0_probe(p0);

    const char *probe = get_arg(argc, argv, "--probe", "");
    if (!*probe) {
        fprintf(stderr, "Usage: diff_oracle_probe --probe <name> [args] | --probe-p0 <id> | --selftest\n");
        return 2;
    }
    if (!strcmp(probe, "dense")) return probe_dense(argc, argv);
    if (!strcmp(probe, "tn_mps")) return probe_tn_mps(argc, argv);
    if (!strcmp(probe, "ca_mps")) return probe_ca_mps(argc, argv);
    if (!strcmp(probe, "nondense")) return probe_nondense(argc, argv);
    if (!strcmp(probe, "qasm3")) return probe_qasm3(argc, argv);
    if (!strcmp(probe, "ir_zx_qcec")) return probe_ir_zx_qcec(argc, argv);
    if (!strcmp(probe, "limdd_dag")) return probe_limdd_dag(argc, argv);
    if (!strcmp(probe, "clifford")) return probe_clifford(argc, argv);
    if (!strcmp(probe, "pauli_frame_batch")) return probe_pauli_frame_batch(argc, argv);
    if (!strcmp(probe, "stim_circuit")) return probe_stim_circuit(argc, argv);
    if (!strcmp(probe, "stim_dem")) return probe_stim_dem(argc, argv);
    if (!strcmp(probe, "mwpm")) return probe_mwpm(argc, argv);
    if (!strcmp(probe, "qldpc")) return probe_qldpc(argc, argv);
    if (!strcmp(probe, "open_systems")) return probe_open_systems(argc, argv);
    if (!strcmp(probe, "dmrg")) return probe_dmrg(argc, argv);
    if (!strcmp(probe, "tdvp")) return probe_tdvp(argc, argv);
    if (!strcmp(probe, "tn_frontier")) return probe_tn_frontier(argc, argv);
    if (!strcmp(probe, "pauli_sparse")) return probe_pauli_sparse(argc, argv);
    if (!strcmp(probe, "vqe")) return probe_vqe(argc, argv);
    if (!strcmp(probe, "tensor")) return probe_tensor(argc, argv);

    fprintf(stderr, "unknown --probe: %s\n", probe);
    return 2;
}
