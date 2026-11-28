/**
 * @file    tensorcore_bridge.c
 * @brief   Production bridge between moonlab and TensorCore's quantum substrate.
 *
 * Two-mode TU (matching libirrep_bridge.c): when MOONLAB_HAS_TENSORCORE is
 * defined, calls directly into libtensorcore's quantum-gate, density-matrix,
 * and quantum-attention C ABI; otherwise returns MOONLAB_TENSORCORE_NOT_BUILT
 * cleanly from every entry point.
 */

#include "tensorcore_bridge.h"

#ifdef MOONLAB_HAS_TENSORCORE

#include <tensorcore/density_matrix.h>
#include <tensorcore/quantum_attention.h>
#include <tensorcore/quantum_gates.h>
#include <tensorcore/tensorcore.h>

#include <complex.h>
#include <math.h>
#include <stdlib.h>

/* Staging limits to prevent accidental multi-GB allocation on fp32 conversion:
 * - State-vector ops: up to 24 qubits (16M amplitudes = 128 MB fp32).
 * - Density-matrix ops: up to 12 qubits (4^12 * 8 B = 128 MB fp32). */
#define MOONLAB_TC_MAX_STATE_QUBITS 24
#define MOONLAB_TC_MAX_DM_QUBITS    12

static int validate_state(const quantum_state_t *state, int max_qubits)
{
    if (!state || !state->amplitudes) return MOONLAB_TENSORCORE_BAD_ARG;
    if (state->num_qubits < 1) return MOONLAB_TENSORCORE_BAD_ARG;
    if (state->num_qubits > (size_t)max_qubits) return MOONLAB_TENSORCORE_LIMIT;
    const size_t expected_dim = (size_t)1 << state->num_qubits;
    if (state->state_dim != expected_dim) return MOONLAB_TENSORCORE_BAD_ARG;
    return MOONLAB_TENSORCORE_OK;
}

static float *moonlab_state_to_tc_fp32(const quantum_state_t *state)
{
    const size_t n = state->state_dim;
    float *buf = (float *)malloc(2 * n * sizeof(float));
    if (!buf) return NULL;
    for (size_t i = 0; i < n; ++i) {
        buf[2 * i]     = (float)creal(state->amplitudes[i]);
        buf[2 * i + 1] = (float)cimag(state->amplitudes[i]);
    }
    return buf;
}

static void tc_fp32_to_moonlab_state(const float *buf, quantum_state_t *state)
{
    const size_t n = state->state_dim;
    for (size_t i = 0; i < n; ++i) {
        state->amplitudes[i] = (double)buf[2 * i] + (double)buf[2 * i + 1] * I;
    }
}

int moonlab_tensorcore_available(void)
{
    return 1;
}

const char *moonlab_tensorcore_version(void)
{
    return tc_version();
}

int moonlab_tensorcore_apply_gate(
    quantum_state_t *state,
    int              gate_type,
    const int       *qubits,
    const float     *params)
{
    const int vr = validate_state(state, MOONLAB_TC_MAX_STATE_QUBITS);
    if (vr != MOONLAB_TENSORCORE_OK) return vr;
    if (!qubits) return MOONLAB_TENSORCORE_BAD_ARG;

    const int nq = (int)state->num_qubits;
    if (qubits[0] < 0 || qubits[0] >= nq) return MOONLAB_TENSORCORE_BAD_ARG;

    float *buf = moonlab_state_to_tc_fp32(state);
    if (!buf) return MOONLAB_TENSORCORE_OOM;

    tc_qstate_apply_gate(buf, nq, (tc_gate_type_t)gate_type, qubits, params);
    tc_fp32_to_moonlab_state(buf, state);
    free(buf);
    return MOONLAB_TENSORCORE_OK;
}

int moonlab_tensorcore_entanglement_entropy(
    const quantum_state_t *state,
    int                    qubit_keep,
    double                *out_entropy)
{
    const int vr = validate_state(state, MOONLAB_TC_MAX_DM_QUBITS);
    if (vr != MOONLAB_TENSORCORE_OK) return vr;
    if (!out_entropy) return MOONLAB_TENSORCORE_BAD_ARG;
    const int nq = (int)state->num_qubits;
    if (qubit_keep < 0 || qubit_keep >= nq) return MOONLAB_TENSORCORE_BAD_ARG;

    float *buf = moonlab_state_to_tc_fp32(state);
    if (!buf) return MOONLAB_TENSORCORE_OOM;

    const float ent = tc_quantum_entanglement_entropy(buf, nq, qubit_keep);
    free(buf);
    *out_entropy = (double)ent;
    return MOONLAB_TENSORCORE_OK;
}

int moonlab_tensorcore_born_overlap(
    const quantum_state_t *state_q,
    const quantum_state_t *state_k,
    double                *out_overlap)
{
    const int vq = validate_state(state_q, MOONLAB_TC_MAX_STATE_QUBITS);
    if (vq != MOONLAB_TENSORCORE_OK) return vq;
    const int vk = validate_state(state_k, MOONLAB_TC_MAX_STATE_QUBITS);
    if (vk != MOONLAB_TENSORCORE_OK) return vk;
    if (!out_overlap || state_q->num_qubits != state_k->num_qubits) {
        return MOONLAB_TENSORCORE_BAD_ARG;
    }

    float *q_buf = moonlab_state_to_tc_fp32(state_q);
    float *k_buf = moonlab_state_to_tc_fp32(state_k);
    if (!q_buf || !k_buf) {
        free(q_buf);
        free(k_buf);
        return MOONLAB_TENSORCORE_OOM;
    }

    const float score = tc_quantum_attention_score(
        q_buf, k_buf, (int)state_q->num_qubits);
    free(q_buf);
    free(k_buf);
    *out_overlap = (double)score;
    return MOONLAB_TENSORCORE_OK;
}

int moonlab_tensorcore_quantum_attention(
    const quantum_state_t *const *queries,
    int                           n_q,
    const quantum_state_t *const *keys,
    int                           n_k,
    const float                  *values,
    int                           d_v,
    float                         temperature,
    float                        *out)
{
    if (!queries || !keys || !values || !out) return MOONLAB_TENSORCORE_BAD_ARG;
    if (n_q < 1 || n_k < 1 || d_v < 1) return MOONLAB_TENSORCORE_BAD_ARG;
    if (!(temperature > 0.0f) || !isfinite(temperature)) {
        return MOONLAB_TENSORCORE_BAD_ARG;
    }

    const int v0 = validate_state(queries[0], MOONLAB_TC_MAX_STATE_QUBITS);
    if (v0 != MOONLAB_TENSORCORE_OK) return v0;
    const size_t nq_size = queries[0]->num_qubits;

    float **q_bufs = (float **)calloc((size_t)n_q, sizeof(float *));
    float **k_bufs = (float **)calloc((size_t)n_k, sizeof(float *));
    float *scores  = (float *)malloc((size_t)n_q * (size_t)n_k * sizeof(float));
    float *attn    = (float *)malloc((size_t)n_q * (size_t)n_k * sizeof(float));
    int rc = MOONLAB_TENSORCORE_OK;

    if (!q_bufs || !k_bufs || !scores || !attn) {
        rc = MOONLAB_TENSORCORE_OOM;
        goto cleanup;
    }

    for (int i = 0; i < n_q; ++i) {
        rc = validate_state(queries[i], MOONLAB_TC_MAX_STATE_QUBITS);
        if (rc != MOONLAB_TENSORCORE_OK) goto cleanup;
        if (queries[i]->num_qubits != nq_size) {
            rc = MOONLAB_TENSORCORE_BAD_ARG;
            goto cleanup;
        }
        q_bufs[i] = moonlab_state_to_tc_fp32(queries[i]);
        if (!q_bufs[i]) {
            rc = MOONLAB_TENSORCORE_OOM;
            goto cleanup;
        }
    }
    for (int j = 0; j < n_k; ++j) {
        rc = validate_state(keys[j], MOONLAB_TC_MAX_STATE_QUBITS);
        if (rc != MOONLAB_TENSORCORE_OK) goto cleanup;
        if (keys[j]->num_qubits != nq_size) {
            rc = MOONLAB_TENSORCORE_BAD_ARG;
            goto cleanup;
        }
        k_bufs[j] = moonlab_state_to_tc_fp32(keys[j]);
        if (!k_bufs[j]) {
            rc = MOONLAB_TENSORCORE_OOM;
            goto cleanup;
        }
    }

    const int nq = (int)nq_size;
    for (int i = 0; i < n_q; ++i) {
        for (int j = 0; j < n_k; ++j) {
            scores[(size_t)i * (size_t)n_k + (size_t)j] =
                tc_quantum_attention_score(q_bufs[i], k_bufs[j], nq);
        }
    }

    tc_quantum_attention_softmax(scores, attn, n_q, n_k, temperature);
    tc_quantum_attention_apply(attn, values, out, n_q, n_k, d_v);

cleanup:
    if (q_bufs) {
        for (int i = 0; i < n_q; ++i) free(q_bufs[i]);
        free(q_bufs);
    }
    if (k_bufs) {
        for (int j = 0; j < n_k; ++j) free(k_bufs[j]);
        free(k_bufs);
    }
    free(scores);
    free(attn);
    return rc;
}

int moonlab_tensorcore_density_purity_and_trace(
    const quantum_state_t *state,
    int                    trace_out_qubit,
    double                *out_purity,
    double                *out_trace_re)
{
    const int vr = validate_state(state, MOONLAB_TC_MAX_DM_QUBITS);
    if (vr != MOONLAB_TENSORCORE_OK) return vr;
    const int nq = (int)state->num_qubits;
    if (trace_out_qubit >= nq) return MOONLAB_TENSORCORE_BAD_ARG;
    if (trace_out_qubit >= 0 && nq < 2) return MOONLAB_TENSORCORE_BAD_ARG;

    float *psi = moonlab_state_to_tc_fp32(state);
    float *rho = (float *)malloc(tc_dmstate_size(nq) * sizeof(float));
    if (!psi || !rho) {
        free(psi);
        free(rho);
        return MOONLAB_TENSORCORE_OOM;
    }

    tc_dmstate_from_pure(rho, psi, nq);
    free(psi);

    float tr_re = 0.0f;
    float tr_im = 0.0f;
    float purity = 0.0f;

    if (trace_out_qubit >= 0) {
        float *rho_red = (float *)malloc(tc_dmstate_size(nq - 1) * sizeof(float));
        if (!rho_red) {
            free(rho);
            return MOONLAB_TENSORCORE_OOM;
        }
        tc_dmstate_partial_trace(rho, nq, trace_out_qubit, rho_red);
        tc_dmstate_trace(rho_red, nq - 1, &tr_re, &tr_im);
        purity = tc_dmstate_purity(rho_red, nq - 1);
        free(rho_red);
    } else {
        tc_dmstate_trace(rho, nq, &tr_re, &tr_im);
        purity = tc_dmstate_purity(rho, nq);
    }

    free(rho);
    if (out_purity) *out_purity = (double)purity;
    if (out_trace_re) *out_trace_re = (double)tr_re;
    return MOONLAB_TENSORCORE_OK;
}

int moonlab_tensorcore_apply_kraus_1q(
    const quantum_state_t *state,
    int                    qubit,
    const float           *kraus_ops,
    int                    n_kraus,
    double                *out_purity,
    double                *out_trace_re)
{
    const int vr = validate_state(state, MOONLAB_TC_MAX_DM_QUBITS);
    if (vr != MOONLAB_TENSORCORE_OK) return vr;
    const int nq = (int)state->num_qubits;
    if (qubit < 0 || qubit >= nq || !kraus_ops || n_kraus < 1) {
        return MOONLAB_TENSORCORE_BAD_ARG;
    }

    float *psi = moonlab_state_to_tc_fp32(state);
    float *rho = (float *)malloc(tc_dmstate_size(nq) * sizeof(float));
    if (!psi || !rho) {
        free(psi);
        free(rho);
        return MOONLAB_TENSORCORE_OOM;
    }

    tc_dmstate_from_pure(rho, psi, nq);
    free(psi);

    tc_dmstate_apply_kraus_1q(rho, nq, qubit, kraus_ops, n_kraus);

    float tr_re = 0.0f;
    float tr_im = 0.0f;
    tc_dmstate_trace(rho, nq, &tr_re, &tr_im);
    const float purity = tc_dmstate_purity(rho, nq);
    free(rho);

    if (out_purity) *out_purity = (double)purity;
    if (out_trace_re) *out_trace_re = (double)tr_re;
    return MOONLAB_TENSORCORE_OK;
}

#else /* !MOONLAB_HAS_TENSORCORE */

int moonlab_tensorcore_available(void)
{
    return 0;
}

const char *moonlab_tensorcore_version(void)
{
    return "not-built";
}

int moonlab_tensorcore_apply_gate(
    quantum_state_t *state,
    int              gate_type,
    const int       *qubits,
    const float     *params)
{
    (void)state;
    (void)gate_type;
    (void)qubits;
    (void)params;
    return MOONLAB_TENSORCORE_NOT_BUILT;
}

int moonlab_tensorcore_entanglement_entropy(
    const quantum_state_t *state,
    int                    qubit_keep,
    double                *out_entropy)
{
    (void)state;
    (void)qubit_keep;
    (void)out_entropy;
    return MOONLAB_TENSORCORE_NOT_BUILT;
}

int moonlab_tensorcore_born_overlap(
    const quantum_state_t *state_q,
    const quantum_state_t *state_k,
    double                *out_overlap)
{
    (void)state_q;
    (void)state_k;
    (void)out_overlap;
    return MOONLAB_TENSORCORE_NOT_BUILT;
}

int moonlab_tensorcore_quantum_attention(
    const quantum_state_t *const *queries,
    int                           n_q,
    const quantum_state_t *const *keys,
    int                           n_k,
    const float                  *values,
    int                           d_v,
    float                         temperature,
    float                        *out)
{
    (void)queries;
    (void)n_q;
    (void)keys;
    (void)n_k;
    (void)values;
    (void)d_v;
    (void)temperature;
    (void)out;
    return MOONLAB_TENSORCORE_NOT_BUILT;
}

int moonlab_tensorcore_density_purity_and_trace(
    const quantum_state_t *state,
    int                    trace_out_qubit,
    double                *out_purity,
    double                *out_trace_re)
{
    (void)state;
    (void)trace_out_qubit;
    (void)out_purity;
    (void)out_trace_re;
    return MOONLAB_TENSORCORE_NOT_BUILT;
}

int moonlab_tensorcore_apply_kraus_1q(
    const quantum_state_t *state,
    int                    qubit,
    const float           *kraus_ops,
    int                    n_kraus,
    double                *out_purity,
    double                *out_trace_re)
{
    (void)state;
    (void)qubit;
    (void)kraus_ops;
    (void)n_kraus;
    (void)out_purity;
    (void)out_trace_re;
    return MOONLAB_TENSORCORE_NOT_BUILT;
}

#endif /* MOONLAB_HAS_TENSORCORE */
