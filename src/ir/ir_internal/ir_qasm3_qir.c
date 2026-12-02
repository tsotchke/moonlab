/**
 * @file ir_qasm3_qir.c
 * @brief Real OpenQASM 3.0 Lexer, Recursive-Descent Parser & Emitter, plus
 *        syntactically valid LLVM 17+ QIR (Base & Adaptive Profile) Emitter.
 */

#include "ir_internal.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Dynamic String Builder
 * ========================================================================= */

typedef struct strbuf {
    char* data;
    size_t len;
    size_t cap;
} strbuf_t;

static void sb_append(strbuf_t* sb, const char* s) {
    if (!s) return;
    size_t sl = strlen(s);
    if (sb->len + sl + 1u > sb->cap) {
        size_t nc = sb->cap ? sb->cap * 2u : 1024u;
        while (nc < sb->len + sl + 1u) nc *= 2u;
        char* nd = (char*)realloc(sb->data, nc);
        if (!nd) return;
        sb->data = nd;
        sb->cap = nc;
    }
    memcpy(sb->data + sb->len, s, sl + 1u);
    sb->len += sl;
}

/* =========================================================================
 * OpenQASM 3.0 Lexer
 * ========================================================================= */

typedef enum qtok_kind {
    QTOK_EOF = 0,
    QTOK_IDENT,
    QTOK_INT,
    QTOK_FLOAT,
    QTOK_STRING,
    QTOK_LPAREN,
    QTOK_RPAREN,
    QTOK_LBRACK,
    QTOK_RBRACK,
    QTOK_LBRACE,
    QTOK_RBRACE,
    QTOK_SEMI,
    QTOK_COMMA,
    QTOK_COLON,
    QTOK_AT,
    QTOK_PLUS,
    QTOK_MINUS,
    QTOK_STAR,
    QTOK_SLASH,
    QTOK_EQ,
    QTOK_EQEQ,
    QTOK_NEQ,
    QTOK_ARROW
} qtok_kind_t;

typedef struct qtok {
    qtok_kind_t kind;
    const char* ptr;
    size_t len;
    double fval;
    int64_t ival;
} qtok_t;

typedef struct qtok_list {
    qtok_t* data;
    size_t len;
    size_t cap;
} qtok_list_t;

static void qtok_push(qtok_list_t* tl, qtok_t t) {
    if (tl->len == tl->cap) {
        size_t nc = tl->cap ? tl->cap * 2u : 128u;
        qtok_t* nd = (qtok_t*)realloc(tl->data, nc * sizeof(qtok_t));
        if (!nd) return;
        tl->data = nd;
        tl->cap = nc;
    }
    tl->data[tl->len++] = t;
}

static bool qtok_eq_ci(const qtok_t* t, const char* kw) {
    size_t n = strlen(kw);
    if (t->len != n) return false;
    for (size_t i = 0; i < n; ++i) {
        if (tolower((unsigned char)t->ptr[i]) != tolower((unsigned char)kw[i])) return false;
    }
    return true;
}

static bool qtok_eq(const qtok_t* t, const char* s) {
    size_t n = strlen(s);
    return t->len == n && memcmp(t->ptr, s, n) == 0;
}

static void qasm_lex(const char* src, qtok_list_t* out) {
    memset(out, 0, sizeof(*out));
    const char* p = src;
    while (*p) {
        if (isspace((unsigned char)*p)) { p++; continue; }
        /* Line comment // */
        if (p[0] == '/' && p[1] == '/') {
            p += 2;
            while (*p && *p != '\n') p++;
            continue;
        }
        /* Block comment */
        if (p[0] == '/' && p[1] == '*') {
            p += 2;
            while (*p && !(p[0] == '*' && p[1] == '/')) p++;
            if (*p) p += 2;
            continue;
        }
        qtok_t t;
        memset(&t, 0, sizeof(t));
        t.ptr = p;
        if (*p == '"') {
            p++;
            t.ptr = p;
            while (*p && *p != '"') p++;
            t.kind = QTOK_STRING;
            t.len = (size_t)(p - t.ptr);
            if (*p == '"') p++;
            qtok_push(out, t);
            continue;
        }
        if (isalpha((unsigned char)*p) || *p == '_') {
            while (isalnum((unsigned char)*p) || *p == '_') p++;
            t.kind = QTOK_IDENT;
            t.len = (size_t)(p - t.ptr);
            qtok_push(out, t);
            continue;
        }
        if (isdigit((unsigned char)*p) || (*p == '.' && isdigit((unsigned char)p[1]))) {
            const char* start = p;
            bool is_flt = false;
            while (isdigit((unsigned char)*p)) p++;
            if (*p == '.') { is_flt = true; p++; while (isdigit((unsigned char)*p)) p++; }
            if (*p == 'e' || *p == 'E') {
                is_flt = true; p++;
                if (*p == '+' || *p == '-') p++;
                while (isdigit((unsigned char)*p)) p++;
            }
            t.len = (size_t)(p - start);
            char buf[64];
            size_t bl = t.len < sizeof(buf) - 1u ? t.len : sizeof(buf) - 1u;
            memcpy(buf, start, bl);
            buf[bl] = '\0';
            if (is_flt) {
                t.kind = QTOK_FLOAT;
                t.fval = strtod(buf, NULL);
                if (!isfinite(t.fval) || t.fval >= 9223372036854775808.0 || t.fval < -9223372036854775808.0) {
                    t.ival = 0;
                } else {
                    t.ival = (int64_t)t.fval;
                }
            } else {
                t.kind = QTOK_INT;
                t.ival = strtoll(buf, NULL, 10);
                t.fval = (double)t.ival;
            }
            qtok_push(out, t);
            continue;
        }
        if (p[0] == '=' && p[1] == '=') { t.kind = QTOK_EQEQ; t.len = 2; p += 2; qtok_push(out, t); continue; }
        if (p[0] == '!' && p[1] == '=') { t.kind = QTOK_NEQ; t.len = 2; p += 2; qtok_push(out, t); continue; }
        if (p[0] == '-' && p[1] == '>') { t.kind = QTOK_ARROW; t.len = 2; p += 2; qtok_push(out, t); continue; }

        t.len = 1;
        switch (*p++) {
            case '(': t.kind = QTOK_LPAREN; break;
            case ')': t.kind = QTOK_RPAREN; break;
            case '[': t.kind = QTOK_LBRACK; break;
            case ']': t.kind = QTOK_RBRACK; break;
            case '{': t.kind = QTOK_LBRACE; break;
            case '}': t.kind = QTOK_RBRACE; break;
            case ';': t.kind = QTOK_SEMI; break;
            case ',': t.kind = QTOK_COMMA; break;
            case ':': t.kind = QTOK_COLON; break;
            case '@': t.kind = QTOK_AT; break;
            case '+': t.kind = QTOK_PLUS; break;
            case '-': t.kind = QTOK_MINUS; break;
            case '*': t.kind = QTOK_STAR; break;
            case '/': t.kind = QTOK_SLASH; break;
            case '=': t.kind = QTOK_EQ; break;
            default: continue;
        }
        qtok_push(out, t);
    }
    qtok_t eof;
    memset(&eof, 0, sizeof(eof));
    eof.kind = QTOK_EOF;
    qtok_push(out, eof);
}

/* =========================================================================
 * OpenQASM 3.0 Recursive-Descent Parser & Inline Gate Expander
 * ========================================================================= */

#define QASM_MAX_REGS 64u
#define QASM_MAX_GATES 64u
#define QASM_MAX_PARAMS 16u
#define QASM_MAX_QARGS 16u
#define QASM_MAX_VARS 32u

typedef struct qreg_decl {
    char name[48];
    size_t offset;
    size_t size;
    bool is_cbit;
} qreg_decl_t;

typedef struct qgate_def {
    char name[48];
    char params[QASM_MAX_PARAMS][32];
    size_t n_params;
    char qargs[QASM_MAX_QARGS][32];
    size_t n_qargs;
    size_t body_start;
    size_t body_end;
} qgate_def_t;

typedef struct qvar_bind {
    char name[32];
    double fval;
    int64_t ival;
    bool is_qubit;
    size_t qubit_idx;
} qvar_bind_t;

typedef struct qasm_parser {
    const qtok_list_t* toks;
    size_t pos;
    qreg_decl_t regs[QASM_MAX_REGS];
    size_t n_regs;
    qgate_def_t gates[QASM_MAX_GATES];
    size_t n_gates;
    qvar_bind_t vars[QASM_MAX_VARS];
    size_t n_vars;
    moonlab_ir_circuit_t* circ;
    int cond_cbit;
    int cond_val;
    int depth;
} qasm_parser_t;

static const qtok_t* qp_peek(const qasm_parser_t* P, size_t off) {
    size_t idx = P->pos + off;
    if (idx >= P->toks->len) idx = P->toks->len - 1u;
    return &P->toks->data[idx];
}

static const qtok_t* qp_next(qasm_parser_t* P) {
    const qtok_t* t = qp_peek(P, 0u);
    if (P->pos + 1u < P->toks->len) P->pos++;
    return t;
}

static bool qp_match(qasm_parser_t* P, qtok_kind_t k) {
    if (qp_peek(P, 0u)->kind == k) { P->pos++; return true; }
    return false;
}

static double qp_parse_expr(qasm_parser_t* P);

static double qp_parse_primary(qasm_parser_t* P) {
    const qtok_t* t = qp_peek(P, 0u);
    if (t->kind == QTOK_INT || t->kind == QTOK_FLOAT) {
        qp_next(P);
        return t->fval;
    }
    if (t->kind == QTOK_LPAREN) {
        qp_next(P);
        double v = qp_parse_expr(P);
        qp_match(P, QTOK_RPAREN);
        return v;
    }
    if (t->kind == QTOK_IDENT) {
        qp_next(P);
        if (qtok_eq_ci(t, "pi")) return M_PI;
        if (qtok_eq_ci(t, "tau")) return 2.0 * M_PI;
        if (qtok_eq_ci(t, "euler")) return 2.71828182845904523536;
        if (qtok_eq_ci(t, "sin") && qp_match(P, QTOK_LPAREN)) {
            double v = qp_parse_expr(P); qp_match(P, QTOK_RPAREN); return sin(v);
        }
        if (qtok_eq_ci(t, "cos") && qp_match(P, QTOK_LPAREN)) {
            double v = qp_parse_expr(P); qp_match(P, QTOK_RPAREN); return cos(v);
        }
        if (qtok_eq_ci(t, "sqrt") && qp_match(P, QTOK_LPAREN)) {
            double v = qp_parse_expr(P); qp_match(P, QTOK_RPAREN); return sqrt(v > 0.0 ? v : 0.0);
        }
        /* Search bound variables from innermost scope outward */
        for (size_t i = P->n_vars; i-- > 0u;) {
            if (!P->vars[i].is_qubit && qtok_eq(t, P->vars[i].name)) {
                return P->vars[i].fval;
            }
        }
    }
    return 0.0;
}

static double qp_parse_unary(qasm_parser_t* P) {
    if (qp_match(P, QTOK_MINUS)) return -qp_parse_unary(P);
    if (qp_match(P, QTOK_PLUS)) return qp_parse_unary(P);
    return qp_parse_primary(P);
}

static double qp_parse_term(qasm_parser_t* P) {
    double v = qp_parse_unary(P);
    for (;;) {
        if (qp_match(P, QTOK_STAR)) v *= qp_parse_unary(P);
        else if (qp_match(P, QTOK_SLASH)) {
            double d = qp_parse_unary(P);
            v = (fabs(d) > 1e-18) ? (v / d) : 0.0;
        } else break;
    }
    return v;
}

static double qp_parse_expr(qasm_parser_t* P) {
    double v = qp_parse_term(P);
    for (;;) {
        if (qp_match(P, QTOK_PLUS)) v += qp_parse_term(P);
        else if (qp_match(P, QTOK_MINUS)) v -= qp_parse_term(P);
        else break;
    }
    return v;
}

static bool qp_resolve_ref(qasm_parser_t* P, bool want_cbit, size_t* out_idx) {
    const qtok_t* id = qp_peek(P, 0u);
    if (id->kind != QTOK_IDENT) return false;
    qp_next(P);

    /* Check formal qubit parameter binding first (inside custom gate expansion) */
    if (!want_cbit) {
        for (size_t i = P->n_vars; i-- > 0u;) {
            if (P->vars[i].is_qubit && qtok_eq(id, P->vars[i].name)) {
                *out_idx = P->vars[i].qubit_idx;
                return true;
            }
        }
    }

    size_t idx = 0u;
    if (qp_match(P, QTOK_LBRACK)) {
        double v = qp_parse_expr(P);
        qp_match(P, QTOK_RBRACK);
        if (!isfinite(v) || v < 0.0) v = 0.0;
        else if (v > 1048576.0) v = 1048576.0;
        idx = (size_t)llround(v);
    }

    for (size_t r = 0; r < P->n_regs; ++r) {
        if (P->regs[r].is_cbit == want_cbit && qtok_eq(id, P->regs[r].name)) {
            *out_idx = P->regs[r].offset + idx;
            return true;
        }
    }
    *out_idx = idx;
    return true;
}

static void qp_emit_op(qasm_parser_t* P, moonlab_ir_op_kind_t kind,
                       size_t q0, size_t q1, size_t q2, size_t nq, double angle, size_t cbit) {
    moonlab_ir_op_t op;
    memset(&op, 0, sizeof(op));
    op.kind = kind;
    op.qubits[0] = q0;
    op.qubits[1] = q1;
    op.qubits[2] = q2;
    op.num_qubits = nq;
    op.angle = angle;
    op.cbit = cbit;
    op.cond_cbit = P->cond_cbit;
    op.cond_val = P->cond_val;
    if (kind == MOONLAB_IR_MEASURE && cbit + 1u > P->circ->num_cbits) {
        P->circ->num_cbits = cbit + 1u;
    }
    moonlab_ir_append(P->circ, &op);
}

static void invert_op_in_place(moonlab_ir_op_t* op) {
    switch (op->kind) {
        case MOONLAB_IR_S:   op->kind = MOONLAB_IR_SDG; break;
        case MOONLAB_IR_SDG: op->kind = MOONLAB_IR_S; break;
        case MOONLAB_IR_T:   op->kind = MOONLAB_IR_TDG; break;
        case MOONLAB_IR_TDG: op->kind = MOONLAB_IR_T; break;
        case MOONLAB_IR_RX:
        case MOONLAB_IR_RY:
        case MOONLAB_IR_RZ:  op->angle = -op->angle; break;
        default: break;
    }
}

/* Emit a controlled version of a single elementary IR op (ctrl_q controlling op) */
static void qp_emit_controlled_op(qasm_parser_t* P, size_t c, const moonlab_ir_op_t* op) {
    size_t t = op->qubits[0];
    switch (op->kind) {
        case MOONLAB_IR_X:   qp_emit_op(P, MOONLAB_IR_CX, c, t, 0u, 2u, 0.0, 0u); break;
        case MOONLAB_IR_Z:   qp_emit_op(P, MOONLAB_IR_CZ, c, t, 0u, 2u, 0.0, 0u); break;
        case MOONLAB_IR_Y:
            qp_emit_op(P, MOONLAB_IR_SDG, t, 0u, 0u, 1u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_CX, c, t, 0u, 2u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_S, t, 0u, 0u, 1u, 0.0, 0u);
            break;
        case MOONLAB_IR_H:
            qp_emit_op(P, MOONLAB_IR_RY, t, 0u, 0u, 1u, M_PI / 4.0, 0u);
            qp_emit_op(P, MOONLAB_IR_CX, c, t, 0u, 2u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_RY, t, 0u, 0u, 1u, -M_PI / 4.0, 0u);
            break;
        case MOONLAB_IR_S:
            qp_emit_op(P, MOONLAB_IR_T, c, 0u, 0u, 1u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_T, t, 0u, 0u, 1u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_CX, c, t, 0u, 2u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_TDG, t, 0u, 0u, 1u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_CX, c, t, 0u, 2u, 0.0, 0u);
            break;
        case MOONLAB_IR_SDG:
            qp_emit_op(P, MOONLAB_IR_TDG, c, 0u, 0u, 1u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_TDG, t, 0u, 0u, 1u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_CX, c, t, 0u, 2u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_T, t, 0u, 0u, 1u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_CX, c, t, 0u, 2u, 0.0, 0u);
            break;
        case MOONLAB_IR_T:
            qp_emit_op(P, MOONLAB_IR_RZ, c, 0u, 0u, 1u, M_PI / 8.0, 0u);
            qp_emit_op(P, MOONLAB_IR_RZ, t, 0u, 0u, 1u, M_PI / 8.0, 0u);
            qp_emit_op(P, MOONLAB_IR_CX, c, t, 0u, 2u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_RZ, t, 0u, 0u, 1u, -M_PI / 8.0, 0u);
            qp_emit_op(P, MOONLAB_IR_CX, c, t, 0u, 2u, 0.0, 0u);
            break;
        case MOONLAB_IR_TDG:
            qp_emit_op(P, MOONLAB_IR_RZ, c, 0u, 0u, 1u, -M_PI / 8.0, 0u);
            qp_emit_op(P, MOONLAB_IR_RZ, t, 0u, 0u, 1u, -M_PI / 8.0, 0u);
            qp_emit_op(P, MOONLAB_IR_CX, c, t, 0u, 2u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_RZ, t, 0u, 0u, 1u, M_PI / 8.0, 0u);
            qp_emit_op(P, MOONLAB_IR_CX, c, t, 0u, 2u, 0.0, 0u);
            break;
        case MOONLAB_IR_RZ:
            qp_emit_op(P, MOONLAB_IR_RZ, t, 0u, 0u, 1u, 0.5 * op->angle, 0u);
            qp_emit_op(P, MOONLAB_IR_CX, c, t, 0u, 2u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_RZ, t, 0u, 0u, 1u, -0.5 * op->angle, 0u);
            qp_emit_op(P, MOONLAB_IR_CX, c, t, 0u, 2u, 0.0, 0u);
            break;
        case MOONLAB_IR_RY:
            qp_emit_op(P, MOONLAB_IR_RY, t, 0u, 0u, 1u, 0.5 * op->angle, 0u);
            qp_emit_op(P, MOONLAB_IR_CX, c, t, 0u, 2u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_RY, t, 0u, 0u, 1u, -0.5 * op->angle, 0u);
            qp_emit_op(P, MOONLAB_IR_CX, c, t, 0u, 2u, 0.0, 0u);
            break;
        case MOONLAB_IR_RX:
            qp_emit_op(P, MOONLAB_IR_S, t, 0u, 0u, 1u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_RY, t, 0u, 0u, 1u, 0.5 * op->angle, 0u);
            qp_emit_op(P, MOONLAB_IR_CX, c, t, 0u, 2u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_RY, t, 0u, 0u, 1u, -0.5 * op->angle, 0u);
            qp_emit_op(P, MOONLAB_IR_CX, c, t, 0u, 2u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_SDG, t, 0u, 0u, 1u, 0.0, 0u);
            break;
        case MOONLAB_IR_CX:
            qp_emit_op(P, MOONLAB_IR_CCX, c, op->qubits[0], op->qubits[1], 3u, 0.0, 0u);
            break;
        case MOONLAB_IR_CZ:
            qp_emit_op(P, MOONLAB_IR_H, op->qubits[1], 0u, 0u, 1u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_CCX, c, op->qubits[0], op->qubits[1], 3u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_H, op->qubits[1], 0u, 0u, 1u, 0.0, 0u);
            break;
        case MOONLAB_IR_SWAP:
            qp_emit_op(P, MOONLAB_IR_CX, op->qubits[1], op->qubits[0], 0u, 2u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_CCX, c, op->qubits[0], op->qubits[1], 3u, 0.0, 0u);
            qp_emit_op(P, MOONLAB_IR_CX, op->qubits[1], op->qubits[0], 0u, 2u, 0.0, 0u);
            break;
        default:
            moonlab_ir_append(P->circ, op);
            break;
    }
}

static void qp_parse_stmt(qasm_parser_t* P, size_t end_pos);

static void qp_parse_block_range(qasm_parser_t* P, size_t start_pos, size_t end_pos) {
    size_t saved = P->pos;
    P->pos = start_pos;
    while (P->pos < end_pos && qp_peek(P, 0u)->kind != QTOK_EOF) {
        size_t before = P->pos;
        qp_parse_stmt(P, end_pos);
        if (P->pos == before) P->pos++;
    }
    P->pos = saved;
}

static void qp_emit_builtin_or_custom(qasm_parser_t* P, const qtok_t* gtok,
                                      const double* params, size_t n_params,
                                      const size_t* qargs, size_t n_qargs) {
    /* First search custom user-defined gates */
    for (size_t g = 0; g < P->n_gates; ++g) {
        if (qtok_eq(gtok, P->gates[g].name) && P->depth < 16) {
            const qgate_def_t* def = &P->gates[g];
            size_t saved_vars = P->n_vars;
            for (size_t i = 0; i < def->n_params && P->n_vars < QASM_MAX_VARS; ++i) {
                qvar_bind_t vb;
                memset(&vb, 0, sizeof(vb));
                strncpy(vb.name, def->params[i], sizeof(vb.name) - 1u);
                vb.fval = (i < n_params) ? params[i] : 0.0;
                vb.ival = (int64_t)vb.fval;
                vb.is_qubit = false;
                P->vars[P->n_vars++] = vb;
            }
            for (size_t i = 0; i < def->n_qargs && P->n_vars < QASM_MAX_VARS; ++i) {
                qvar_bind_t vb;
                memset(&vb, 0, sizeof(vb));
                strncpy(vb.name, def->qargs[i], sizeof(vb.name) - 1u);
                vb.is_qubit = true;
                vb.qubit_idx = (i < n_qargs) ? qargs[i] : 0u;
                P->vars[P->n_vars++] = vb;
            }
            P->depth++;
            qp_parse_block_range(P, def->body_start, def->body_end);
            P->depth--;
            P->n_vars = saved_vars;
            return;
        }
    }

    double a0 = n_params >= 1u ? params[0] : 0.0;
    double a1 = n_params >= 2u ? params[1] : 0.0;
    double a2 = n_params >= 3u ? params[2] : 0.0;
    size_t q0 = n_qargs >= 1u ? qargs[0] : 0u;
    size_t q1 = n_qargs >= 2u ? qargs[1] : 0u;
    size_t q2 = n_qargs >= 3u ? qargs[2] : 0u;

    if (qtok_eq_ci(gtok, "h")) qp_emit_op(P, MOONLAB_IR_H, q0, 0u, 0u, 1u, 0.0, 0u);
    else if (qtok_eq_ci(gtok, "x")) qp_emit_op(P, MOONLAB_IR_X, q0, 0u, 0u, 1u, 0.0, 0u);
    else if (qtok_eq_ci(gtok, "y")) qp_emit_op(P, MOONLAB_IR_Y, q0, 0u, 0u, 1u, 0.0, 0u);
    else if (qtok_eq_ci(gtok, "z")) qp_emit_op(P, MOONLAB_IR_Z, q0, 0u, 0u, 1u, 0.0, 0u);
    else if (qtok_eq_ci(gtok, "s")) qp_emit_op(P, MOONLAB_IR_S, q0, 0u, 0u, 1u, 0.0, 0u);
    else if (qtok_eq_ci(gtok, "sdg")) qp_emit_op(P, MOONLAB_IR_SDG, q0, 0u, 0u, 1u, 0.0, 0u);
    else if (qtok_eq_ci(gtok, "t")) qp_emit_op(P, MOONLAB_IR_T, q0, 0u, 0u, 1u, 0.0, 0u);
    else if (qtok_eq_ci(gtok, "tdg")) qp_emit_op(P, MOONLAB_IR_TDG, q0, 0u, 0u, 1u, 0.0, 0u);
    else if (qtok_eq_ci(gtok, "sx")) qp_emit_op(P, MOONLAB_IR_RX, q0, 0u, 0u, 1u, M_PI / 2.0, 0u);
    else if (qtok_eq_ci(gtok, "sxdg")) qp_emit_op(P, MOONLAB_IR_RX, q0, 0u, 0u, 1u, -M_PI / 2.0, 0u);
    else if (qtok_eq_ci(gtok, "rx")) qp_emit_op(P, MOONLAB_IR_RX, q0, 0u, 0u, 1u, a0, 0u);
    else if (qtok_eq_ci(gtok, "ry")) qp_emit_op(P, MOONLAB_IR_RY, q0, 0u, 0u, 1u, a0, 0u);
    else if (qtok_eq_ci(gtok, "rz") || qtok_eq_ci(gtok, "p") || qtok_eq_ci(gtok, "u1"))
        qp_emit_op(P, MOONLAB_IR_RZ, q0, 0u, 0u, 1u, a0, 0u);
    else if (qtok_eq_ci(gtok, "u3") || qtok_eq_ci(gtok, "u")) {
        /* U(theta, phi, lam) = Rz(phi) Ry(theta) Rz(lam) */
        qp_emit_op(P, MOONLAB_IR_RZ, q0, 0u, 0u, 1u, a2, 0u);
        qp_emit_op(P, MOONLAB_IR_RY, q0, 0u, 0u, 1u, a0, 0u);
        qp_emit_op(P, MOONLAB_IR_RZ, q0, 0u, 0u, 1u, a1, 0u);
    } else if (qtok_eq_ci(gtok, "u2")) {
        qp_emit_op(P, MOONLAB_IR_RZ, q0, 0u, 0u, 1u, a1, 0u);
        qp_emit_op(P, MOONLAB_IR_RY, q0, 0u, 0u, 1u, M_PI / 2.0, 0u);
        qp_emit_op(P, MOONLAB_IR_RZ, q0, 0u, 0u, 1u, a0, 0u);
    } else if (qtok_eq_ci(gtok, "cx") || qtok_eq_ci(gtok, "cnot"))
        qp_emit_op(P, MOONLAB_IR_CX, q0, q1, 0u, 2u, 0.0, 0u);
    else if (qtok_eq_ci(gtok, "cz"))
        qp_emit_op(P, MOONLAB_IR_CZ, q0, q1, 0u, 2u, 0.0, 0u);
    else if (qtok_eq_ci(gtok, "cy")) {
        qp_emit_op(P, MOONLAB_IR_SDG, q1, 0u, 0u, 1u, 0.0, 0u);
        qp_emit_op(P, MOONLAB_IR_CX, q0, q1, 0u, 2u, 0.0, 0u);
        qp_emit_op(P, MOONLAB_IR_S, q1, 0u, 0u, 1u, 0.0, 0u);
    } else if (qtok_eq_ci(gtok, "ch")) {
        moonlab_ir_op_t h_op = {.kind = MOONLAB_IR_H, .qubits = {q1, 0u, 0u}, .num_qubits = 1u, .cond_cbit = -1};
        qp_emit_controlled_op(P, q0, &h_op);
    } else if (qtok_eq_ci(gtok, "swap"))
        qp_emit_op(P, MOONLAB_IR_SWAP, q0, q1, 0u, 2u, 0.0, 0u);
    else if (qtok_eq_ci(gtok, "ccx") || qtok_eq_ci(gtok, "toffoli"))
        qp_emit_op(P, MOONLAB_IR_CCX, q0, q1, q2, 3u, 0.0, 0u);
    else if (qtok_eq_ci(gtok, "cswap") || qtok_eq_ci(gtok, "fredkin")) {
        moonlab_ir_op_t sw = {.kind = MOONLAB_IR_SWAP, .qubits = {q1, q2, 0u}, .num_qubits = 2u, .cond_cbit = -1};
        qp_emit_controlled_op(P, q0, &sw);
    } else if (qtok_eq_ci(gtok, "crz")) {
        moonlab_ir_op_t rz = {.kind = MOONLAB_IR_RZ, .qubits = {q1, 0u, 0u}, .num_qubits = 1u, .angle = a0, .cond_cbit = -1};
        qp_emit_controlled_op(P, q0, &rz);
    } else if (qtok_eq_ci(gtok, "reset"))
        qp_emit_op(P, MOONLAB_IR_RESET, q0, 0u, 0u, 1u, 0.0, 0u);
}

static size_t qp_skip_braced_block(qasm_parser_t* P) {
    if (!qp_match(P, QTOK_LBRACE)) return P->pos;
    int depth = 1;
    while (depth > 0 && qp_peek(P, 0u)->kind != QTOK_EOF) {
        if (qp_peek(P, 0u)->kind == QTOK_LBRACE) depth++;
        else if (qp_peek(P, 0u)->kind == QTOK_RBRACE) depth--;
        if (depth == 0) break;
        P->pos++;
    }
    size_t body_end = P->pos;
    qp_match(P, QTOK_RBRACE);
    return body_end;
}

static void qp_parse_stmt(qasm_parser_t* P, size_t end_pos) {
    if (P->pos >= end_pos) return;
    const qtok_t* t = qp_peek(P, 0u);
    if (t->kind == QTOK_EOF || t->kind == QTOK_SEMI) { qp_next(P); return; }

    /* OPENQASM / include / barrier / declarations already collected in pass 1 */
    if (t->kind == QTOK_IDENT &&
        (qtok_eq_ci(t, "OPENQASM") || qtok_eq_ci(t, "include") || qtok_eq_ci(t, "barrier") ||
         qtok_eq_ci(t, "qubit") || qtok_eq_ci(t, "bit") ||
         qtok_eq_ci(t, "qreg") || qtok_eq_ci(t, "creg"))) {
        while (P->pos < end_pos && qp_peek(P, 0u)->kind != QTOK_SEMI && qp_peek(P, 0u)->kind != QTOK_EOF) {
            P->pos++;
        }
        qp_match(P, QTOK_SEMI);
        return;
    }

    /* Custom gate definition: gate name(p0, p1) q0, q1 { ... } */
    if (t->kind == QTOK_IDENT && qtok_eq_ci(t, "gate")) {
        qp_next(P);
        const qtok_t* name = qp_next(P);
        qgate_def_t def;
        memset(&def, 0, sizeof(def));
        size_t nl = name->len < sizeof(def.name) - 1u ? name->len : sizeof(def.name) - 1u;
        memcpy(def.name, name->ptr, nl);
        if (qp_match(P, QTOK_LPAREN)) {
            while (qp_peek(P, 0u)->kind != QTOK_RPAREN && qp_peek(P, 0u)->kind != QTOK_EOF) {
                const qtok_t* pn = qp_next(P);
                if (pn->kind == QTOK_IDENT && def.n_params < QASM_MAX_PARAMS) {
                    size_t pl = pn->len < 31u ? pn->len : 31u;
                    memcpy(def.params[def.n_params++], pn->ptr, pl);
                }
                qp_match(P, QTOK_COMMA);
            }
            qp_match(P, QTOK_RPAREN);
        }
        while (qp_peek(P, 0u)->kind != QTOK_LBRACE && qp_peek(P, 0u)->kind != QTOK_EOF) {
            const qtok_t* qn = qp_next(P);
            if (qn->kind == QTOK_IDENT && def.n_qargs < QASM_MAX_QARGS) {
                size_t ql = qn->len < 31u ? qn->len : 31u;
                memcpy(def.qargs[def.n_qargs++], qn->ptr, ql);
            }
            qp_match(P, QTOK_COMMA);
        }
        def.body_start = P->pos + 1u;
        def.body_end = qp_skip_braced_block(P);
        if (P->n_gates < QASM_MAX_GATES) P->gates[P->n_gates++] = def;
        return;
    }

    /* Classical feed-forward: if (c[i] == val) stmt_or_block */
    if (t->kind == QTOK_IDENT && qtok_eq_ci(t, "if")) {
        qp_next(P);
        int saved_c = P->cond_cbit, saved_v = P->cond_val;
        size_t cb = 0u;
        int val = 1;
        if (qp_match(P, QTOK_LPAREN)) {
            qp_resolve_ref(P, true, &cb);
            if (qp_match(P, QTOK_EQEQ)) {
                val = (int)llround(qp_parse_expr(P));
            } else if (qp_match(P, QTOK_NEQ)) {
                val = ((int)llround(qp_parse_expr(P)) == 0) ? 1 : 0;
            }
            qp_match(P, QTOK_RPAREN);
        }
        P->cond_cbit = (int)cb;
        P->cond_val = val;
        if (qp_peek(P, 0u)->kind == QTOK_LBRACE) {
            size_t bs = P->pos + 1u;
            size_t be = qp_skip_braced_block(P);
            qp_parse_block_range(P, bs, be);
        } else {
            qp_parse_stmt(P, end_pos);
        }
        P->cond_cbit = saved_c;
        P->cond_val = saved_v;
        return;
    }

    /* Loop: for int i in [start:end] { ... } or [start:step:end] */
    if (t->kind == QTOK_IDENT && qtok_eq_ci(t, "for")) {
        qp_next(P);
        if (qp_peek(P, 0u)->kind == QTOK_IDENT && qtok_eq_ci(qp_peek(P, 0u), "int")) qp_next(P);
        const qtok_t* var_tok = qp_next(P);
        if (qp_peek(P, 0u)->kind == QTOK_IDENT && qtok_eq_ci(qp_peek(P, 0u), "in")) qp_next(P);
        int64_t start_v = 0, step_v = 1, end_v = -1;
        if (qp_match(P, QTOK_LBRACK)) {
            start_v = llround(qp_parse_expr(P));
            qp_match(P, QTOK_COLON);
            int64_t second = llround(qp_parse_expr(P));
            if (qp_match(P, QTOK_COLON)) {
                step_v = second;
                end_v = llround(qp_parse_expr(P));
            } else {
                end_v = second;
            }
            qp_match(P, QTOK_RBRACK);
        }
        size_t bs = P->pos + 1u;
        size_t be = qp_skip_braced_block(P);
        if (step_v == 0) step_v = 1;
        if (P->n_vars < QASM_MAX_VARS) {
            qvar_bind_t vb;
            memset(&vb, 0, sizeof(vb));
            size_t vl = var_tok->len < sizeof(vb.name) - 1u ? var_tok->len : sizeof(vb.name) - 1u;
            memcpy(vb.name, var_tok->ptr, vl);
            size_t vidx = P->n_vars++;
            int guard = 0;
            for (int64_t iv = start_v;
                 (step_v > 0 ? iv <= end_v : iv >= end_v) && guard < 4096;
                 iv += step_v, ++guard) {
                vb.ival = iv;
                vb.fval = (double)iv;
                P->vars[vidx] = vb;
                qp_parse_block_range(P, bs, be);
            }
            P->n_vars--;
        }
        return;
    }

    /* OpenQASM 2/3 measurement: measure q[i] -> c[j]; */
    if (t->kind == QTOK_IDENT && qtok_eq_ci(t, "measure")) {
        qp_next(P);
        size_t qi = 0u, ci = 0u;
        qp_resolve_ref(P, false, &qi);
        if (qp_match(P, QTOK_ARROW)) qp_resolve_ref(P, true, &ci);
        qp_match(P, QTOK_SEMI);
        qp_emit_op(P, MOONLAB_IR_MEASURE, qi, 0u, 0u, 1u, 0.0, ci);
        return;
    }

    /* OpenQASM 3 assignment measurement: c[j] = measure q[i]; */
    if (t->kind == QTOK_IDENT) {
        size_t save_p = P->pos;
        size_t ci = 0u;
        if (qp_resolve_ref(P, true, &ci) && qp_match(P, QTOK_EQ)) {
            if (qp_peek(P, 0u)->kind == QTOK_IDENT && qtok_eq_ci(qp_peek(P, 0u), "measure")) {
                qp_next(P);
                size_t qi = 0u;
                qp_resolve_ref(P, false, &qi);
                qp_match(P, QTOK_SEMI);
                qp_emit_op(P, MOONLAB_IR_MEASURE, qi, 0u, 0u, 1u, 0.0, ci);
                return;
            }
        }
        P->pos = save_p;
    }

    /* Gate modifiers: inv @, ctrl @, ctrl(k) @, pow(k) @ */
    bool mod_inv = false;
    int mod_ctrls = 0;
    int mod_pow = 1;
    bool has_pow = false;
    for (;;) {
        const qtok_t* mt = qp_peek(P, 0u);
        if (mt->kind == QTOK_IDENT && qtok_eq_ci(mt, "inv") && qp_peek(P, 1u)->kind == QTOK_AT) {
            mod_inv = !mod_inv;
            P->pos += 2u;
        } else if (mt->kind == QTOK_IDENT && qtok_eq_ci(mt, "ctrl")) {
            size_t sp = P->pos;
            qp_next(P);
            int k = 1;
            if (qp_match(P, QTOK_LPAREN)) {
                k = (int)llround(qp_parse_expr(P));
                qp_match(P, QTOK_RPAREN);
            }
            if (qp_match(P, QTOK_AT)) {
                mod_ctrls += (k > 0 ? k : 1);
            } else {
                P->pos = sp;
                break;
            }
        } else if (mt->kind == QTOK_IDENT && qtok_eq_ci(mt, "pow")) {
            size_t sp = P->pos;
            qp_next(P);
            int k = 1;
            if (qp_match(P, QTOK_LPAREN)) {
                k = (int)llround(qp_parse_expr(P));
                qp_match(P, QTOK_RPAREN);
            }
            if (qp_match(P, QTOK_AT)) {
                mod_pow *= k;
                has_pow = true;
            } else {
                P->pos = sp;
                break;
            }
        } else {
            break;
        }
    }

    /* Gate call: name [(params)] q0, q1, ... ; */
    const qtok_t* gtok = qp_next(P);
    if (gtok->kind != QTOK_IDENT) {
        while (P->pos < end_pos && qp_peek(P, 0u)->kind != QTOK_SEMI && qp_peek(P, 0u)->kind != QTOK_EOF) P->pos++;
        qp_match(P, QTOK_SEMI);
        return;
    }

    double params[QASM_MAX_PARAMS];
    size_t n_params = 0u;
    if (qp_match(P, QTOK_LPAREN)) {
        while (qp_peek(P, 0u)->kind != QTOK_RPAREN && qp_peek(P, 0u)->kind != QTOK_EOF) {
            size_t before = P->pos;
            double v = qp_parse_expr(P);
            if (n_params < QASM_MAX_PARAMS) params[n_params++] = v;
            qp_match(P, QTOK_COMMA);
            if (P->pos == before) P->pos++;
        }
        qp_match(P, QTOK_RPAREN);
    }

    size_t qargs[QASM_MAX_QARGS];
    size_t n_qargs = 0u;
    while (qp_peek(P, 0u)->kind != QTOK_SEMI && qp_peek(P, 0u)->kind != QTOK_EOF &&
           qp_peek(P, 0u)->kind != QTOK_RBRACE) {
        size_t qi = 0u;
        if (qp_resolve_ref(P, false, &qi)) {
            if (n_qargs < QASM_MAX_QARGS) qargs[n_qargs++] = qi;
        } else {
            P->pos++;
        }
        qp_match(P, QTOK_COMMA);
    }
    qp_match(P, QTOK_SEMI);

    if (n_qargs == 0u) return;

    /* Separate leading control qubits if ctrl @ was specified */
    size_t ctrl_cnt = (size_t)mod_ctrls;
    if (ctrl_cnt >= n_qargs) ctrl_cnt = 0u;
    const size_t* tgt_qargs = qargs + ctrl_cnt;
    size_t n_tgt = n_qargs - ctrl_cnt;

    /* Emit base gate sequence into a temporary mark on P->circ */
    size_t mark = P->circ->num_ops;
    qp_emit_builtin_or_custom(P, gtok, params, n_params, tgt_qargs, n_tgt);
    size_t base_len = P->circ->num_ops - mark;
    if (base_len == 0u) return;

    /* Extract base ops to apply inv / pow / ctrl cleanly */
    moonlab_ir_op_t* base = (moonlab_ir_op_t*)malloc(base_len * sizeof(moonlab_ir_op_t));
    if (!base) return;
    memcpy(base, P->circ->ops + mark, base_len * sizeof(moonlab_ir_op_t));
    P->circ->num_ops = mark;

    int reps = has_pow ? mod_pow : 1;
    if (reps < 0) { mod_inv = !mod_inv; reps = -reps; }

    if (mod_inv) {
        for (size_t i = 0; i < base_len / 2u; ++i) {
            moonlab_ir_op_t tmp = base[i];
            base[i] = base[base_len - 1u - i];
            base[base_len - 1u - i] = tmp;
        }
        for (size_t i = 0; i < base_len; ++i) invert_op_in_place(&base[i]);
    }

    for (int r = 0; r < reps; ++r) {
        for (size_t i = 0; i < base_len; ++i) {
            if (ctrl_cnt == 0u) {
                moonlab_ir_append(P->circ, &base[i]);
            } else if (ctrl_cnt == 1u) {
                qp_emit_controlled_op(P, qargs[0], &base[i]);
            } else {
                /* Multi-controlled X -> CCX when 2 controls on X */
                if (ctrl_cnt == 2u && base[i].kind == MOONLAB_IR_X) {
                    qp_emit_op(P, MOONLAB_IR_CCX, qargs[0], qargs[1], base[i].qubits[0], 3u, 0.0, 0u);
                } else {
                    qp_emit_controlled_op(P, qargs[0], &base[i]);
                }
            }
        }
    }
    free(base);
}

moonlab_ir_circuit_t* ir_parse_qasm3_impl(const char* qasm_src) {
    if (!qasm_src) return NULL;
    qtok_list_t toks;
    qasm_lex(qasm_src, &toks);
    if (!toks.data) return NULL;

    qasm_parser_t P;
    memset(&P, 0, sizeof(P));
    P.toks = &toks;
    P.cond_cbit = -1;

    /* Pass 1: collect qubit/qreg and bit/creg declarations */
    size_t total_q = 0u, total_c = 0u;
    for (size_t i = 0; i < toks.len; ++i) {
        const qtok_t* t = &toks.data[i];
        if (t->kind != QTOK_IDENT) continue;
        bool is_q = qtok_eq_ci(t, "qubit") || qtok_eq_ci(t, "qreg");
        bool is_c = qtok_eq_ci(t, "bit") || qtok_eq_ci(t, "creg");
        if (!is_q && !is_c) continue;
        size_t j = i + 1u;
        size_t sz = 1u;
        const qtok_t* name_tok = NULL;
        if (j < toks.len && toks.data[j].kind == QTOK_LBRACK) {
            /* OpenQASM 3 style: qubit[N] name; */
            j++;
            if (j < toks.len && toks.data[j].kind == QTOK_INT) {
                sz = (size_t)toks.data[j].ival;
                j++;
            }
            if (j < toks.len && toks.data[j].kind == QTOK_RBRACK) j++;
            if (j < toks.len && toks.data[j].kind == QTOK_IDENT) name_tok = &toks.data[j];
        } else if (j < toks.len && toks.data[j].kind == QTOK_IDENT) {
            /* OpenQASM 2 style: qreg name[N]; OR scalar qubit name; */
            name_tok = &toks.data[j++];
            if (j < toks.len && toks.data[j].kind == QTOK_LBRACK) {
                j++;
                if (j < toks.len && toks.data[j].kind == QTOK_INT) sz = (size_t)toks.data[j].ival;
            }
        }
        if (name_tok && P.n_regs < QASM_MAX_REGS && sz > 0u) {
            qreg_decl_t rd;
            memset(&rd, 0, sizeof(rd));
            size_t nl = name_tok->len < sizeof(rd.name) - 1u ? name_tok->len : sizeof(rd.name) - 1u;
            memcpy(rd.name, name_tok->ptr, nl);
            rd.size = sz;
            rd.is_cbit = is_c;
            if (is_c) { rd.offset = total_c; total_c += sz; }
            else      { rd.offset = total_q; total_q += sz; }
            P.regs[P.n_regs++] = rd;
        }
    }

    if (total_q == 0u) total_q = 1u;
    P.circ = moonlab_ir_create(total_q, total_c);
    if (!P.circ) {
        free(toks.data);
        return NULL;
    }

    /* Pass 2: recursive-descent statement parsing */
    P.pos = 0u;
    while (P.pos < toks.len && qp_peek(&P, 0u)->kind != QTOK_EOF) {
        size_t before = P.pos;
        qp_parse_stmt(&P, toks.len);
        if (P.pos == before) P.pos++;
    }

    free(toks.data);
    return P.circ;
}

/* =========================================================================
 * OpenQASM 3.0 Round-Trip Emitter
 * ========================================================================= */

char* ir_emit_qasm3_impl(const moonlab_ir_circuit_t* c) {
    if (!c) return NULL;
    strbuf_t sb = {NULL, 0, 0};
    char line[256];
    sb_append(&sb, "OPENQASM 3.0;\ninclude \"stdgates.inc\";\n");
    snprintf(line, sizeof(line), "qubit[%zu] q;\n", c->num_qubits);
    sb_append(&sb, line);
    if (c->num_cbits > 0u) {
        snprintf(line, sizeof(line), "bit[%zu] c;\n", c->num_cbits);
        sb_append(&sb, line);
    }
    for (size_t i = 0; i < c->num_ops; ++i) {
        const moonlab_ir_op_t* op = &c->ops[i];
        if (op->cond_cbit >= 0) {
            snprintf(line, sizeof(line), "if (c[%d] == %d) ", op->cond_cbit, op->cond_val);
            sb_append(&sb, line);
        }
        switch (op->kind) {
            case MOONLAB_IR_H:     snprintf(line, sizeof(line), "h q[%zu];\n", op->qubits[0]); break;
            case MOONLAB_IR_X:     snprintf(line, sizeof(line), "x q[%zu];\n", op->qubits[0]); break;
            case MOONLAB_IR_Y:     snprintf(line, sizeof(line), "y q[%zu];\n", op->qubits[0]); break;
            case MOONLAB_IR_Z:     snprintf(line, sizeof(line), "z q[%zu];\n", op->qubits[0]); break;
            case MOONLAB_IR_S:     snprintf(line, sizeof(line), "s q[%zu];\n", op->qubits[0]); break;
            case MOONLAB_IR_SDG:   snprintf(line, sizeof(line), "sdg q[%zu];\n", op->qubits[0]); break;
            case MOONLAB_IR_T:     snprintf(line, sizeof(line), "t q[%zu];\n", op->qubits[0]); break;
            case MOONLAB_IR_TDG:   snprintf(line, sizeof(line), "tdg q[%zu];\n", op->qubits[0]); break;
            case MOONLAB_IR_RX:    snprintf(line, sizeof(line), "rx(%.15g) q[%zu];\n", op->angle, op->qubits[0]); break;
            case MOONLAB_IR_RY:    snprintf(line, sizeof(line), "ry(%.15g) q[%zu];\n", op->angle, op->qubits[0]); break;
            case MOONLAB_IR_RZ:    snprintf(line, sizeof(line), "rz(%.15g) q[%zu];\n", op->angle, op->qubits[0]); break;
            case MOONLAB_IR_CX:    snprintf(line, sizeof(line), "cx q[%zu], q[%zu];\n", op->qubits[0], op->qubits[1]); break;
            case MOONLAB_IR_CZ:    snprintf(line, sizeof(line), "cz q[%zu], q[%zu];\n", op->qubits[0], op->qubits[1]); break;
            case MOONLAB_IR_SWAP:  snprintf(line, sizeof(line), "swap q[%zu], q[%zu];\n", op->qubits[0], op->qubits[1]); break;
            case MOONLAB_IR_CCX:   snprintf(line, sizeof(line), "ccx q[%zu], q[%zu], q[%zu];\n", op->qubits[0], op->qubits[1], op->qubits[2]); break;
            case MOONLAB_IR_MEASURE: snprintf(line, sizeof(line), "c[%zu] = measure q[%zu];\n", op->cbit, op->qubits[0]); break;
            case MOONLAB_IR_RESET: snprintf(line, sizeof(line), "reset q[%zu];\n", op->qubits[0]); break;
        }
        sb_append(&sb, line);
    }
    return sb.data;
}

/* =========================================================================
 * Valid LLVM 17+ QIR Emitter (Base & Adaptive Profile, Opaque Pointers `ptr`)
 * ========================================================================= */

static void qir_emit_call(strbuf_t* sb, const moonlab_ir_op_t* op) {
    char line[320];
    switch (op->kind) {
        case MOONLAB_IR_H:
            snprintf(line, sizeof(line), "  call void @__quantum__qis__h__body(ptr inttoptr (i64 %zu to ptr))\n", op->qubits[0]); break;
        case MOONLAB_IR_X:
            snprintf(line, sizeof(line), "  call void @__quantum__qis__x__body(ptr inttoptr (i64 %zu to ptr))\n", op->qubits[0]); break;
        case MOONLAB_IR_Y:
            snprintf(line, sizeof(line), "  call void @__quantum__qis__y__body(ptr inttoptr (i64 %zu to ptr))\n", op->qubits[0]); break;
        case MOONLAB_IR_Z:
            snprintf(line, sizeof(line), "  call void @__quantum__qis__z__body(ptr inttoptr (i64 %zu to ptr))\n", op->qubits[0]); break;
        case MOONLAB_IR_S:
            snprintf(line, sizeof(line), "  call void @__quantum__qis__s__body(ptr inttoptr (i64 %zu to ptr))\n", op->qubits[0]); break;
        case MOONLAB_IR_SDG:
            snprintf(line, sizeof(line), "  call void @__quantum__qis__s__adj(ptr inttoptr (i64 %zu to ptr))\n", op->qubits[0]); break;
        case MOONLAB_IR_T:
            snprintf(line, sizeof(line), "  call void @__quantum__qis__t__body(ptr inttoptr (i64 %zu to ptr))\n", op->qubits[0]); break;
        case MOONLAB_IR_TDG:
            snprintf(line, sizeof(line), "  call void @__quantum__qis__t__adj(ptr inttoptr (i64 %zu to ptr))\n", op->qubits[0]); break;
        case MOONLAB_IR_RX:
            snprintf(line, sizeof(line), "  call void @__quantum__qis__rx__body(double %.15e, ptr inttoptr (i64 %zu to ptr))\n", op->angle, op->qubits[0]); break;
        case MOONLAB_IR_RY:
            snprintf(line, sizeof(line), "  call void @__quantum__qis__ry__body(double %.15e, ptr inttoptr (i64 %zu to ptr))\n", op->angle, op->qubits[0]); break;
        case MOONLAB_IR_RZ:
            snprintf(line, sizeof(line), "  call void @__quantum__qis__rz__body(double %.15e, ptr inttoptr (i64 %zu to ptr))\n", op->angle, op->qubits[0]); break;
        case MOONLAB_IR_CX:
            snprintf(line, sizeof(line), "  call void @__quantum__qis__cnot__body(ptr inttoptr (i64 %zu to ptr), ptr inttoptr (i64 %zu to ptr))\n", op->qubits[0], op->qubits[1]); break;
        case MOONLAB_IR_CZ:
            snprintf(line, sizeof(line), "  call void @__quantum__qis__cz__body(ptr inttoptr (i64 %zu to ptr), ptr inttoptr (i64 %zu to ptr))\n", op->qubits[0], op->qubits[1]); break;
        case MOONLAB_IR_SWAP:
            snprintf(line, sizeof(line), "  call void @__quantum__qis__swap__body(ptr inttoptr (i64 %zu to ptr), ptr inttoptr (i64 %zu to ptr))\n", op->qubits[0], op->qubits[1]); break;
        case MOONLAB_IR_CCX:
            snprintf(line, sizeof(line), "  call void @__quantum__qis__ccx__body(ptr inttoptr (i64 %zu to ptr), ptr inttoptr (i64 %zu to ptr), ptr inttoptr (i64 %zu to ptr))\n", op->qubits[0], op->qubits[1], op->qubits[2]); break;
        case MOONLAB_IR_MEASURE:
            snprintf(line, sizeof(line), "  call void @__quantum__qis__mz__body(ptr inttoptr (i64 %zu to ptr), ptr inttoptr (i64 %zu to ptr))\n", op->qubits[0], op->cbit); break;
        case MOONLAB_IR_RESET:
            snprintf(line, sizeof(line), "  call void @__quantum__qis__reset__body(ptr inttoptr (i64 %zu to ptr))\n", op->qubits[0]); break;
    }
    sb_append(sb, line);
}

char* ir_emit_qir_impl(const moonlab_ir_circuit_t* c, const char* entry_name) {
    if (!c) return NULL;
    const char* name = (entry_name && *entry_name) ? entry_name : "moonlab_circuit";

    uint32_t used_mask = 0u;
    bool has_adaptive = false;
    bool seen_measure = false;
    bool has_results = false;
    size_t max_result = c->num_cbits;

    for (size_t i = 0; i < c->num_ops; ++i) {
        const moonlab_ir_op_t* op = &c->ops[i];
        used_mask |= (1u << (unsigned)op->kind);
        if (op->cond_cbit >= 0) has_adaptive = true;
        if (op->kind == MOONLAB_IR_RESET) has_adaptive = true;
        if (op->kind == MOONLAB_IR_MEASURE) {
            seen_measure = true;
            has_results = true;
            if (op->cbit + 1u > max_result) max_result = op->cbit + 1u;
        } else if (seen_measure) {
            has_adaptive = true; /* Mid-circuit measurement followed by quantum op */
        }
    }

    strbuf_t sb = {NULL, 0, 0};
    char line[384];
    snprintf(line, sizeof(line),
             "; ModuleID = '%s'\nsource_filename = \"%s.ll\"\n"
             "target datalayout = \"e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128\"\n\n",
             name, name);
    sb_append(&sb, line);

    /* Entry point function with valid SSA numbering and real br i1 basic blocks for conditionals */
    snprintf(line, sizeof(line), "define void @%s() #0 {\nentry:\n", name);
    sb_append(&sb, line);

    size_t ssa = 0u;
    size_t br_id = 0u;
    for (size_t i = 0; i < c->num_ops; ++i) {
        const moonlab_ir_op_t* op = &c->ops[i];
        if (op->cond_cbit >= 0) {
            size_t r_val = ssa++;
            size_t r_cmp = ssa++;
            size_t bid = br_id++;
            snprintf(line, sizeof(line),
                     "  %%%zu = call i1 @__quantum__rt__read_result(ptr inttoptr (i64 %d to ptr))\n"
                     "  %%%zu = icmp eq i1 %%%zu, %s\n"
                     "  br i1 %%%zu, label %%then_%zu, label %%merge_%zu\n"
                     "then_%zu:\n",
                     r_val, op->cond_cbit,
                     r_cmp, r_val, (op->cond_val ? "true" : "false"),
                     r_cmp, bid, bid, bid);
            sb_append(&sb, line);
            qir_emit_call(&sb, op);
            snprintf(line, sizeof(line), "  br label %%merge_%zu\nmerge_%zu:\n", bid, bid);
            sb_append(&sb, line);
        } else {
            qir_emit_call(&sb, op);
        }
    }

    if (has_results) {
        for (size_t r = 0; r < max_result; ++r) {
            snprintf(line, sizeof(line),
                     "  call void @__quantum__rt__result_record_output(ptr inttoptr (i64 %zu to ptr), ptr null)\n",
                     r);
            sb_append(&sb, line);
        }
    }
    sb_append(&sb, "  ret void\n}\n\n");

    /* Emit exact `declare` statements for EVERY referenced QIS / RT intrinsic */
    if (used_mask & (1u << MOONLAB_IR_H))     sb_append(&sb, "declare void @__quantum__qis__h__body(ptr)\n");
    if (used_mask & (1u << MOONLAB_IR_X))     sb_append(&sb, "declare void @__quantum__qis__x__body(ptr)\n");
    if (used_mask & (1u << MOONLAB_IR_Y))     sb_append(&sb, "declare void @__quantum__qis__y__body(ptr)\n");
    if (used_mask & (1u << MOONLAB_IR_Z))     sb_append(&sb, "declare void @__quantum__qis__z__body(ptr)\n");
    if (used_mask & (1u << MOONLAB_IR_S))     sb_append(&sb, "declare void @__quantum__qis__s__body(ptr)\n");
    if (used_mask & (1u << MOONLAB_IR_SDG))   sb_append(&sb, "declare void @__quantum__qis__s__adj(ptr)\n");
    if (used_mask & (1u << MOONLAB_IR_T))     sb_append(&sb, "declare void @__quantum__qis__t__body(ptr)\n");
    if (used_mask & (1u << MOONLAB_IR_TDG))   sb_append(&sb, "declare void @__quantum__qis__t__adj(ptr)\n");
    if (used_mask & (1u << MOONLAB_IR_RX))    sb_append(&sb, "declare void @__quantum__qis__rx__body(double, ptr)\n");
    if (used_mask & (1u << MOONLAB_IR_RY))    sb_append(&sb, "declare void @__quantum__qis__ry__body(double, ptr)\n");
    if (used_mask & (1u << MOONLAB_IR_RZ))    sb_append(&sb, "declare void @__quantum__qis__rz__body(double, ptr)\n");
    if (used_mask & (1u << MOONLAB_IR_CX))    sb_append(&sb, "declare void @__quantum__qis__cnot__body(ptr, ptr)\n");
    if (used_mask & (1u << MOONLAB_IR_CZ))    sb_append(&sb, "declare void @__quantum__qis__cz__body(ptr, ptr)\n");
    if (used_mask & (1u << MOONLAB_IR_SWAP))  sb_append(&sb, "declare void @__quantum__qis__swap__body(ptr, ptr)\n");
    if (used_mask & (1u << MOONLAB_IR_CCX))   sb_append(&sb, "declare void @__quantum__qis__ccx__body(ptr, ptr, ptr)\n");
    if (used_mask & (1u << MOONLAB_IR_MEASURE)) sb_append(&sb, "declare void @__quantum__qis__mz__body(ptr, ptr)\n");
    if (used_mask & (1u << MOONLAB_IR_RESET)) sb_append(&sb, "declare void @__quantum__qis__reset__body(ptr)\n");
    if (br_id > 0u)                           sb_append(&sb, "declare i1 @__quantum__rt__read_result(ptr)\n");
    if (has_results)                          sb_append(&sb, "declare void @__quantum__rt__result_record_output(ptr, ptr)\n");

    const char* profile = has_adaptive ? "adaptive_profile" : "base_profile";
    snprintf(line, sizeof(line),
             "\nattributes #0 = { \"entry_point\" \"output_labeling_schema\"=\"labeled\" "
             "\"qir_profiles\"=\"%s\" \"required_num_qubits\"=\"%zu\" \"required_num_results\"=\"%zu\" }\n",
             profile, c->num_qubits, max_result);
    sb_append(&sb, line);
    return sb.data;
}
