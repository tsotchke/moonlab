/**
 * @file    tensorcore_bridge.h
 * @brief   Optional bridge between moonlab and TensorCore
 *          (https://github.com/tsotchke/tensorcore).
 *
 * TensorCore ships a shared C11/C++17 quantum + geometric math substrate
 * (`include/tensorcore/quantum_gates.h`, `density_matrix.h`,
 * `quantum_attention.h`).  This bridge connects moonlab's `quantum_state_t`
 * directly to TensorCore's state-vector gate engine, reduced density-matrix
 * / Kraus open-systems engine, Born-rule overlap & quantum attention pipeline,
 * and single-qubit von Neumann entanglement entropy.
 *
 * @section build  Build-time activation
 *
 * Pass `-DQSIM_ENABLE_TENSORCORE=ON` to CMake.  The CMake glue tries, in
 * order, `find_package(tensorcore CONFIG)`, then `pkg-config tensorcore`,
 * then `-DQSIM_TENSORCORE_ROOT=<path>` / `$TENSORCORE_ROOT`.  When TensorCore
 * is found, CMake defines `MOONLAB_HAS_TENSORCORE=1` and links `libtensorcore`;
 * @section precision  Numeric precision
 *
 * TensorCore's state-vector and density-matrix kernels stage complex128
 * amplitudes through interleaved FP32 buffers and write results back to
 * `quantum_state_t`, introducing ~1e-8 single-precision roundoff per call.
 *
 * @stability beta
 * @since v1.4.0
 */

#ifndef MOONLAB_TENSORCORE_BRIDGE_H
#define MOONLAB_TENSORCORE_BRIDGE_H

#include "../applications/moonlab_api.h"
#include "../quantum/state.h"

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Bridge-specific status codes (in the -250 band, disjoint from
 *         libirrep's -200 band and canonical -1..-4 codes). */
#define MOONLAB_TENSORCORE_OK              ( 0)
#define MOONLAB_TENSORCORE_NOT_BUILT       (-251) /**< Built without TensorCore linkage. */
#define MOONLAB_TENSORCORE_BAD_ARG         (-252) /**< Invalid state, qubit, or NULL pointer. */
#define MOONLAB_TENSORCORE_OOM             (-253) /**< Bridge-side allocation failure. */
#define MOONLAB_TENSORCORE_LIMIT           (-254) /**< Qubit count exceeds bridge fp32 staging cap. */

/**
 * @brief  Indicates whether moonlab was compiled with TensorCore linkage active.
 * @return `1` if `MOONLAB_HAS_TENSORCORE=1`, `0` otherwise.
 * @stability beta
 */
MOONLAB_API int moonlab_tensorcore_available(void);

/**
 * @brief  Return the linked TensorCore semantic version string (e.g. "0.1.23"),
 *         or "not-built" when compiled without TensorCore.
 * @stability beta
 */
MOONLAB_API const char *moonlab_tensorcore_version(void);

/**
 * @brief  Apply a TensorCore gate (`tc_gate_type_t` integer code: 0..35) to
 *         a moonlab `quantum_state_t` via `tc_qstate_apply_gate`.
 *
 * Gate enum values match both `tc_gate_type_t` and QGTL's `gate_type_t`
 * (e.g. X=1, Y=2, Z=3, H=4, S=5, T=6, RX=7, RY=8, RZ=9, CNOT=10, CY=11,
 * CZ=12, SWAP=13, CCX=18, ISWAP=21, etc.).
 *
 * @param[in,out] state      Moonlab quantum state (updated in place).
 * @param[in]     gate_type  TensorCore `tc_gate_type_t` enum value.
 * @param[in]     qubits     Target/control qubit indices (1, 2, or 3 ints).
 * @param[in]     params     Optional rotation parameters (may be NULL).
 * @stability beta
 */
MOONLAB_API int moonlab_tensorcore_apply_gate(
    quantum_state_t *state,
    int              gate_type,
    const int       *qubits,
    const float     *params);

/**
 * @brief  Compute single-qubit von Neumann entanglement entropy S(rho_q) in
 *         bits using `tc_quantum_entanglement_entropy`.
 *
 * Returns 0.0 for product states and 1.0 for maximally entangled qubits.
 * @stability beta
 */
MOONLAB_API int moonlab_tensorcore_entanglement_entropy(
    const quantum_state_t *state,
    int                    qubit_keep,
    double                *out_entropy);

/**
 * @brief  Compute Born-rule overlap |<psi_q | psi_k>|^2 between two equal-qubit
 *         pure states via `tc_quantum_attention_score`.
 * @stability beta
 */
MOONLAB_API int moonlab_tensorcore_born_overlap(
    const quantum_state_t *state_q,
    const quantum_state_t *state_k,
    double                *out_overlap);

/**
 * @brief  Run TensorCore's full Born-rule quantum attention pipeline:
 *           scores[q,k] = |<queries[q] | keys[k]>|^2
 *           attn        = softmax(scores / temperature)
 *           out         = attn @ values
 *
 * @param[in]  queries      Array of `n_q` equal-qubit quantum states.
 * @param[in]  n_q          Number of query states (>= 1).
 * @param[in]  keys         Array of `n_k` equal-qubit quantum states.
 * @param[in]  n_k          Number of key states (>= 1).
 * @param[in]  values       Row-major `[n_k, d_v]` fp32 value matrix.
 * @param[in]  d_v          Value feature dimension (>= 1).
 * @param[in]  temperature  Softmax temperature (> 0.0f).
 * @param[out] out          Row-major `[n_q, d_v]` fp32 output matrix.
 * @stability beta
 */
MOONLAB_API int moonlab_tensorcore_quantum_attention(
    const quantum_state_t *const *queries,
    int                           n_q,
    const quantum_state_t *const *keys,
    int                           n_k,
    const float                  *values,
    int                           d_v,
    float                         temperature,
    float                        *out);

/**
 * @brief  Construct rho = |psi><psi| via TensorCore, optionally partial-trace
 *         out one qubit (`trace_out_qubit >= 0`), and return purity tr(rho^2)
 *         and real trace Re(tr(rho)).
 *
 * Pass `trace_out_qubit < 0` to evaluate purity & trace on the full state.
 * @stability beta
 */
MOONLAB_API int moonlab_tensorcore_density_purity_and_trace(
    const quantum_state_t *state,
    int                    trace_out_qubit,
    double                *out_purity,
    double                *out_trace_re);

/**
 * @brief  Apply a single-qubit Kraus channel (rho -> sum_k K_k rho K_k^dagger)
 *         to rho = |psi><psi| via TensorCore and report resulting purity and
 *         trace.
 *
 * @param[in]  state         Pure input state.
 * @param[in]  qubit         Target qubit index.
 * @param[in]  kraus_ops     Flat array of `n_kraus` 2x2 interleaved-complex
 *                           fp32 matrices (`8 * n_kraus` floats).
 * @param[in]  n_kraus       Number of Kraus operators (>= 1).
 * @param[out] out_purity    Resulting purity tr(rho^2) (may be NULL).
 * @param[out] out_trace_re  Resulting real trace Re(tr(rho)) (may be NULL).
 * @stability beta
 */
MOONLAB_API int moonlab_tensorcore_apply_kraus_1q(
    const quantum_state_t *state,
    int                    qubit,
    const float           *kraus_ops,
    int                    n_kraus,
    double                *out_purity,
    double                *out_trace_re);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_TENSORCORE_BRIDGE_H */
