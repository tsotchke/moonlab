/**
 * @file tn_state.h
 * @brief Matrix-product state representation of 1D / quasi-1D systems.
 *
 * OVERVIEW
 * --------
 * A matrix-product state (MPS) is an ansatz for the full quantum
 * state on an @f$L@f$-site chain,
 * @f[
 *   |\psi\rangle \;=\;
 *   \sum_{\sigma_1\ldots\sigma_L}
 *   \operatorname{Tr}\!\bigl(
 *     A^{\sigma_1}_{1}\,A^{\sigma_2}_{2}\,\cdots\,A^{\sigma_L}_{L}
 *   \bigr)\,
 *   |\sigma_1\ldots\sigma_L\rangle,
 * @f]
 * where @f$A^{\sigma_i}_{i}@f$ are matrices with physical index
 * @f$\sigma_i@f$ and bond indices connecting to neighbours.  The
 * maximum bond dimension @f$\chi@f$ fixes the representational
 * capacity: for a state with Schmidt decomposition of rank
 * @f$r@f$ across any bipartition, an MPS with @f$\chi \ge r@f$
 * represents it exactly.  Entanglement-area-law ground states of
 * gapped 1D Hamiltonians satisfy @f$\chi \sim O(1)@f$ in the
 * thermodynamic limit (Hastings), so DMRG on MPS gives controlled
 * accuracy for the canonical 1D many-body problems.  Vidal (2003)
 * was the first to show that bounded-entanglement circuits admit
 * efficient MPS simulation; Schollwoeck (2011) and Orus (2014) are
 * the canonical modern reviews.
 *
 * COST SCALING
 * ------------
 * For fixed bond dimension @f$\chi@f$ and physical dimension @f$d@f$:
 *  - Storage: @f$O(L\,d\,\chi^{2})@f$.
 *  - Application of a local two-site gate: @f$O(d^2\,\chi^3)@f$ per
 *    bond (matrix product + SVD).
 *  - Expectation of a local operator: @f$O(L\,d\,\chi^2)@f$ with a
 *    single left-right sweep.
 *  - DMRG sweep: @f$O(L\,d^2\,\chi^3)@f$ per sweep for the 2-site
 *    algorithm.
 *
 * Rough memory reference for an MPS on qubits (@f$d = 2@f$):
 *
 *   | L   | @f$\chi = 256@f$ | @f$\chi = 512@f$ |
 *   |-----|------------------|------------------|
 *   | 50  | ~13 MB           | ~52 MB           |
 *   | 100 | ~26 MB           | ~105 MB          |
 *   | 200 | ~52 MB           | ~210 MB          |
 *
 * These numbers assume area-law entanglement and are valid only for
 * circuits / Hamiltonians whose Schmidt rank across every bipartition
 * stays below @f$\chi@f$ throughout the simulation.  For volume-law
 * entanglement (Grover, QFT output, deep random circuits) the MPS
 * representation is exponentially expensive and state-vector (or
 * tree tensor / PEPS) methods should be used instead.
 *
 * LIMITATIONS
 * -----------
 * - Bit-order convention: MPS basis indices are MSB-first (site/qubit 0 is the
 *   most significant bit in @c tn_mps_create_basis, @c tn_mps_amplitude,
 *   @c tn_mps_to_statevector, @c tn_measure_bitstring_probability, and
 *   @c tn_sample_*). By contrast, Moonlab's state-vector, CA-MPS, Clifford
 *   tableau, and @c moonlab_diff APIs are LSB-first (qubit 0 is bit 0).
 * - Accuracy depends entirely on the truncated Schmidt spectrum
 *   across every bipartition; a single saturated bond silently breaks
 *   the rest of the simulation.  Track the truncation error field of
 *   @c tn_mps_state_t to monitor.
 * - Best suited for local connectivity and circuit depth @f$\ll L@f$;
 *   long-range two-qubit gates require swap networks or MPO
 *   conversion.
 * - Unlike the state-vector core, the MPS representation cannot
 *   express arbitrary post-measurement updates efficiently.
 *
 * REFERENCES
 * ----------
 *  - U. Schollwoeck, "The density-matrix renormalization group in the
 *    age of matrix product states", Ann. Phys. 326, 96 (2011),
 *    arXiv:1008.3477.  Canonical reference; every canonical-form
 *    gauge, SVD / QR update rule, and Schmidt-decomposition
 *    convention here follows this paper.
 *  - G. Vidal, "Efficient classical simulation of slightly entangled
 *    quantum computations", Phys. Rev. Lett. 91, 147902 (2003),
 *    arXiv:quant-ph/0301063.
 *  - R. Orus, "A practical introduction to tensor networks: Matrix
 *    product states and projected entangled pair states",
 *    Ann. Phys. 349, 117 (2014), arXiv:1306.2164.
 *
 * @stability evolving
 * @since v0.1.2
 *
 * Copyright 2024-2026 tsotchke
 * Licensed under the MIT License
 */

#ifndef TN_STATE_H
#define TN_STATE_H
#include "../../applications/moonlab_api.h"

#include "tensor.h"
#include "svd_compress.h"
#include "contraction.h"
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// CONFIGURATION
// ============================================================================

/** Default maximum bond dimension */
#define TN_DEFAULT_BOND_DIM 256

/** Maximum bond dimension supported */
#define TN_MAX_BOND_DIM 8192

/** Maximum qubits for tensor network simulation */
#define TN_MAX_QUBITS 1024

/** Local Hilbert space dimension (2 for qubits) */
#define TN_PHYSICAL_DIM 2

// ============================================================================
// ERROR CODES
// ============================================================================

typedef enum {
    TN_STATE_SUCCESS = 0,
    TN_STATE_ERROR_NULL_PTR = -1,
    TN_STATE_ERROR_INVALID_QUBITS = -2,
    TN_STATE_ERROR_INVALID_QUBIT_INDEX = -3,
    TN_STATE_ERROR_ALLOC_FAILED = -4,
    TN_STATE_ERROR_TRUNCATION = -5,
    TN_STATE_ERROR_CONTRACTION_FAILED = -6,
    TN_STATE_ERROR_NORMALIZATION = -7,
    TN_STATE_ERROR_INVALID_CONFIG = -8,
    TN_STATE_ERROR_ENTANGLEMENT_TOO_HIGH = -9
} tn_state_error_t;

// ============================================================================
// CANONICAL FORMS
// ============================================================================

/**
 * @brief MPS canonical form
 *
 * Canonical forms provide numerical stability and efficient computation.
 */
typedef enum {
    TN_CANONICAL_NONE,      /**< No canonical form */
    TN_CANONICAL_LEFT,      /**< Left-canonical (orthogonal from left) */
    TN_CANONICAL_RIGHT,     /**< Right-canonical (orthogonal from right) */
    TN_CANONICAL_MIXED      /**< Mixed-canonical (orthogonal except center) */
} tn_canonical_form_t;

// ============================================================================
// STATE STRUCTURES
// ============================================================================

/**
 * @brief Configuration for tensor network state
 */
typedef struct {
    uint32_t max_bond_dim;          /**< Maximum bond dimension */
    double svd_cutoff;              /**< SVD truncation cutoff */
    double max_truncation_error;    /**< Max allowed truncation error per step */
    bool track_truncation;          /**< Track cumulative truncation error */
    bool auto_canonicalize;         /**< Auto-canonicalize after operations */
    tn_canonical_form_t target_form; /**< Target canonical form */
} tn_state_config_t;

/**
 * @brief Workspace for optimized MPS operations
 *
 * Pre-allocated buffers for norm/overlap calculations to avoid repeated allocation.
 */
typedef struct {
    double _Complex *transfer_buffer; /**< Pre-allocated transfer matrix buffer */
    double _Complex *local_buffer;    /**< Pre-allocated local contraction buffer */
    uint64_t buffer_capacity;        /**< Current buffer capacity in elements */
    bool valid;                      /**< Whether workspace is initialized */
} tn_mps_workspace_t;

/**
 * @brief Matrix Product State (MPS)
 *
 * Represents quantum state as chain of tensors:
 *   |psi> = sum_{s1,s2,...} A[1]^{s1} A[2]^{s2} ... A[n]^{sn} |s1,s2,...,sn>
 *
 * Each tensor A[i] has shape [left_bond, physical, right_bond]
 * - First tensor: [1, 2, bond]
 * - Middle tensors: [bond, 2, bond]
 * - Last tensor: [bond, 2, 1]
 */
typedef struct {
    uint32_t num_qubits;            /**< Number of qubits */
    tensor_t **tensors;             /**< Array of MPS tensors [num_qubits] */
    uint32_t *bond_dims;            /**< Bond dimensions [num_qubits-1] */
    tn_canonical_form_t canonical;  /**< Current canonical form */
    int32_t canonical_center;       /**< Center site for mixed canonical (-1 if none) */
    tn_state_config_t config;       /**< Configuration */
    double norm;                    /**< State norm (may be non-1 after truncation) */
    double log_norm_factor;         /**< Log of accumulated norm factor (for lazy normalization) */
    /** Running sum of `truncation_error` (L2 norm of dropped singular values)
     *  across every SVD truncation since state creation.  NOT normalised
     *  by the per-step state norm, so this drifts above 1 under
     *  non-unitary evolution (e.g. imaginary-time TEBD).  For a unit-norm
     *  quality indicator use `max_relative_truncation_error` below. */
    double cumulative_truncation_error;
    /** max_i [ trunc_err_i / sqrt(trunc_err_i^2 + sum kept_s_i^2) ] over all
     *  SVD truncations.  Bounded in [0, 1).  Equals zero when no
     *  truncation has occurred (all bonds fit in `max_bond_dim`). */
    double max_relative_truncation_error;
    uint64_t num_truncations;       /**< Number of truncation operations */
    tn_mps_workspace_t workspace;   /**< Pre-allocated workspace for optimized operations */
} tn_mps_state_t;

/**
 * @brief Statistics for MPS state
 */
typedef struct {
    uint64_t total_elements;        /**< Total tensor elements */
    uint64_t memory_bytes;          /**< Total memory usage */
    uint32_t max_bond_dim;          /**< Maximum bond dimension */
    double avg_bond_dim;            /**< Average bond dimension */
    double entanglement_entropy;    /**< Entanglement entropy at center */
    double truncation_error;        /**< Cumulative truncation error (unbounded) */
    double max_relative_truncation_error; /**< Max per-step relative error, [0,1) */
    double norm;                    /**< Current norm */
} tn_mps_stats_t;

/**
 * @brief Update `max_relative_truncation_error` from one SVD compression.
 *
 * Computes trunc_err / sqrt(trunc_err^2 + sum(kept_singular_values^2))
 * (bounded in [0, 1)) and lifts the state's running max.  No-op when
 * `kept` is NULL or all-zero (e.g. before any truncation), or when
 * `dropped == 0` (lossless step).  Internal helper exposed for the
 * SVD-bond + 2-qubit-gate truncation sites.
 */
void tn_mps_track_relative_truncation(tn_mps_state_t *state,
                                       const double *kept_singular_values,
                                       uint32_t kept_count,
                                       double dropped_l2_norm);

// ============================================================================
// STATE CREATION AND DESTRUCTION
// ============================================================================

/**
 * @brief Create default configuration
 *
 * @return Default MPS configuration
 * @stability evolving
 */
MOONLAB_API tn_state_config_t tn_state_config_default(void);

/**
 * @brief Create configuration with specified bond dimension
 *
 * @param max_bond Maximum bond dimension
 * @param cutoff SVD truncation cutoff
 * @return Configuration
 * @stability evolving
 */
MOONLAB_API tn_state_config_t tn_state_config_create(uint32_t max_bond, double cutoff);

/**
 * @brief Create MPS in |00...0> state
 *
 * @param num_qubits Number of qubits
 * @param config Configuration (NULL for defaults)
 * @return MPS state or NULL on failure
 * @stability evolving
 */
MOONLAB_API tn_mps_state_t *tn_mps_create_zero(uint32_t num_qubits,
                                    const tn_state_config_t *config);

/**
 * @brief Create MPS from computational basis state
 *
 * @param num_qubits Number of qubits
 * @param basis_state Binary representation of basis state
 * @param config Configuration
 * @return MPS state or NULL on failure
 * @stability evolving
 */
MOONLAB_API tn_mps_state_t *tn_mps_create_basis(uint32_t num_qubits,
                                     uint64_t basis_state,
                                     const tn_state_config_t *config);

/**
 * @brief Create MPS in product state
 *
 * Each qubit initialized to individual state.
 *
 * @param num_qubits Number of qubits
 * @param qubit_states Array of 2-component complex vectors [num_qubits][2]
 * @param config Configuration
 * @return MPS state or NULL on failure
 * @stability evolving
 */
MOONLAB_API tn_mps_state_t *tn_mps_create_product(uint32_t num_qubits,
                                       const double _Complex (*qubit_states)[2],
                                       const tn_state_config_t *config);

/**
 * @brief Create MPS from full state vector
 *
 * Converts state vector to MPS via successive SVD.
 * May involve significant truncation for entangled states.
 *
 * @param amplitudes Full state vector (length 2^num_qubits)
 * @param num_qubits Number of qubits
 * @param config Configuration
 * @return MPS state or NULL on failure
 * @stability evolving
 */
MOONLAB_API tn_mps_state_t *tn_mps_from_statevector(const double _Complex *amplitudes,
                                         uint32_t num_qubits,
                                         const tn_state_config_t *config);

/**
 * @brief Create copy of MPS state
 *
 * @param state State to copy
 * @return Copy or NULL on failure
 * @stability evolving
 */
MOONLAB_API tn_mps_state_t *tn_mps_copy(const tn_mps_state_t *state);

/**
 * @brief Free MPS state
 *
 * @param state State to free
 * @stability evolving
 */
MOONLAB_API void tn_mps_free(tn_mps_state_t *state);

// ============================================================================
// STATE PROPERTIES
// ============================================================================

/**
 * @brief Get number of qubits
 *
 * @param state MPS state
 * @return Number of qubits
 * @stability evolving
 */
MOONLAB_API uint32_t tn_mps_num_qubits(const tn_mps_state_t *state);

/**
 * @brief Get bond dimension between qubits
 *
 * @param state MPS state
 * @param bond Bond index (0 to num_qubits-2)
 * @return Bond dimension
 * @stability evolving
 */
MOONLAB_API uint32_t tn_mps_bond_dim(const tn_mps_state_t *state, uint32_t bond);

/**
 * @brief Get maximum bond dimension
 *
 * @param state MPS state
 * @return Maximum bond dimension across all bonds
 * @stability evolving
 */
MOONLAB_API uint32_t tn_mps_max_bond_dim(const tn_mps_state_t *state);

/**
 * @brief Get tensor for specific qubit
 *
 * @param state MPS state
 * @param qubit Qubit index
 * @return Tensor (do not free)
 * @stability evolving
 */
MOONLAB_API const tensor_t *tn_mps_get_tensor(const tn_mps_state_t *state, uint32_t qubit);

/**
 * @brief Get state statistics
 *
 * @param state MPS state
 * @return Statistics structure
 * @stability evolving
 */
MOONLAB_API tn_mps_stats_t tn_mps_get_stats(const tn_mps_state_t *state);

/**
 * @brief Print state information
 *
 * @param state MPS state
 */
void tn_mps_print_info(const tn_mps_state_t *state);

// ============================================================================
// AMPLITUDE ACCESS
// ============================================================================

/**
 * @brief Get amplitude for basis state
 *
 * Contracts MPS to compute single amplitude.
 * Cost: O(num_qubits * bond_dim^2)
 *
 * @param state MPS state
 * @param basis_state Binary representation
 * @return Complex amplitude
 * @stability evolving
 */
MOONLAB_API double _Complex tn_mps_amplitude(const tn_mps_state_t *state, uint64_t basis_state);

/**
 * @brief Get multiple amplitudes efficiently
 *
 * @param state MPS state
 * @param basis_states Array of basis states
 * @param num_states Number of states
 * @param amplitudes Output array for amplitudes
 * @return TN_STATE_SUCCESS or error code
 */
tn_state_error_t tn_mps_amplitudes(const tn_mps_state_t *state,
                                    const uint64_t *basis_states,
                                    uint32_t num_states,
                                    double _Complex *amplitudes);

/**
 * @brief Convert MPS to full state vector
 *
 * Warning: Only feasible for small qubit counts (<~30).
 *
 * @param state MPS state
 * @param amplitudes Output array (length 2^num_qubits)
 * @return TN_STATE_SUCCESS or error code
 * @stability evolving
 */
MOONLAB_API tn_state_error_t tn_mps_to_statevector(const tn_mps_state_t *state,
                                        double _Complex *amplitudes);

// ============================================================================
// CANONICAL FORM OPERATIONS
// ============================================================================

/**
 * @brief Bring MPS to left-canonical form
 *
 * All tensors except rightmost become left-isometric.
 *
 * @param state MPS state (modified in place)
 * @return TN_STATE_SUCCESS or error code
 * @stability evolving
 */
MOONLAB_API tn_state_error_t tn_mps_left_canonicalize(tn_mps_state_t *state);

/**
 * @brief Bring MPS to right-canonical form
 *
 * All tensors except leftmost become right-isometric.
 *
 * @param state MPS state (modified in place)
 * @return TN_STATE_SUCCESS or error code
 * @stability evolving
 */
MOONLAB_API tn_state_error_t tn_mps_right_canonicalize(tn_mps_state_t *state);

/**
 * @brief Bring MPS to mixed-canonical form
 *
 * Tensors left of center are left-isometric, right are right-isometric.
 *
 * @param state MPS state (modified in place)
 * @param center Center site index
 * @return TN_STATE_SUCCESS or error code
 * @stability evolving
 */
MOONLAB_API tn_state_error_t tn_mps_mixed_canonicalize(tn_mps_state_t *state, uint32_t center);

/**
 * @brief Move canonical center by one site
 *
 * @param state MPS state
 * @param direction Direction (-1 for left, +1 for right)
 * @return TN_STATE_SUCCESS or error code
 */
tn_state_error_t tn_mps_move_center(tn_mps_state_t *state, int direction);

/**
 * @brief Mark MPS as left-canonical after TEBD sweep (O(1) operation)
 *
 * After a complete left-to-right TEBD sweep where each two-qubit gate uses
 * SVD with singular values absorbed into the right tensor, the MPS is in
 * left-canonical form. This function marks it as such, enabling the O(chi^2)
 * fast path for norm computation instead of O(n*chi^3) transfer matrix method.
 *
 * Call this after completing a full Trotter step (even bonds then odd bonds).
 *
 * @param state MPS state
 * @stability evolving
 */
MOONLAB_API void tn_mps_mark_canonical_left(tn_mps_state_t *state);

/**
 * @brief Mark MPS as right-canonical (O(1) operation)
 *
 * Similar to tn_mps_mark_canonical_left but for right-canonical form.
 *
 * @param state MPS state
 */
void tn_mps_mark_canonical_right(tn_mps_state_t *state);

// ============================================================================
// NORMALIZATION
// ============================================================================

/**
 * @brief Compute norm of MPS state
 *
 * @param state MPS state
 * @return Norm (should be 1 for normalized state)
 * @stability evolving
 */
MOONLAB_API double tn_mps_norm(const tn_mps_state_t *state);

/**
 * @brief Compute norm squared using optimized algorithm with memory pooling
 *
 * Uses pre-allocated workspace buffers and avoids unnecessary transposes.
 * Approximately 3-5x faster than tn_mps_norm() for large states.
 *
 * @param state MPS state
 * @return Norm squared (|<psi|psi>|)
 */
double tn_mps_norm_squared_fast(tn_mps_state_t *state);

/**
 * @brief Normalize MPS state
 *
 * @param state MPS state (modified in place)
 * @return TN_STATE_SUCCESS or error code
 * @stability evolving
 */
MOONLAB_API tn_state_error_t tn_mps_normalize(tn_mps_state_t *state);

/**
 * @brief Apply lazy normalization (accumulate norm factor)
 *
 * Instead of renormalizing tensors, accumulates log(norm) in log_norm_factor.
 * Use tn_mps_commit_normalization() to apply when needed.
 * This is much faster when norm is computed frequently but actual
 * normalized values are only needed occasionally.
 *
 * @param state MPS state
 * @return TN_STATE_SUCCESS or error code
 */
tn_state_error_t tn_mps_normalize_lazy(tn_mps_state_t *state);

/**
 * @brief Commit accumulated lazy normalization to tensors
 *
 * Applies the accumulated log_norm_factor to tensor data.
 * Call this before operations that need actual normalized amplitudes.
 *
 * @param state MPS state
 * @return TN_STATE_SUCCESS or error code
 */
tn_state_error_t tn_mps_commit_normalization(tn_mps_state_t *state);

/**
 * @brief Get true norm including lazy normalization factor
 *
 * Returns exp(log_norm_factor) * tn_mps_norm()
 *
 * @param state MPS state
 * @return True norm including lazy factor
 * @stability evolving
 */
MOONLAB_API double tn_mps_true_norm(const tn_mps_state_t *state);

/**
 * @brief Initialize workspace for optimized operations
 *
 * Pre-allocates buffers sized for current max bond dimension.
 *
 * @param state MPS state
 * @return TN_STATE_SUCCESS or error code
 */
tn_state_error_t tn_mps_init_workspace(tn_mps_state_t *state);

/**
 * @brief Free workspace buffers
 *
 * @param state MPS state
 */
void tn_mps_free_workspace(tn_mps_state_t *state);

// ============================================================================
// ENTANGLEMENT
// ============================================================================

/**
 * @brief Compute entanglement entropy at bond
 *
 * Uses Schmidt decomposition (singular values at bond).
 *
 * @param state MPS state
 * @param bond Bond index
 * @return Entanglement entropy (von Neumann)
 * @stability evolving
 */
MOONLAB_API double tn_mps_entanglement_entropy(const tn_mps_state_t *state, uint32_t bond);

/**
 * @brief Compute the von Neumann entropy (nats) at every bond in one sweep
 *
 * Equivalent to calling tn_mps_entanglement_entropy for each bond, but performs
 * a single copy and a single canonicalization sweep instead of one per bond.
 *
 * @param state     MPS state
 * @param entropies Output array with at least num_qubits-1 elements
 * @param num_bonds Output: number of bonds written (num_qubits-1, or 0 for a
 *                  single-qubit state)
 * @return TN_STATE_SUCCESS or error code
 */
tn_state_error_t tn_mps_entanglement_entropy_all(const tn_mps_state_t *state,
                                                 double *entropies,
                                                 uint32_t *num_bonds);

/**
 * @brief Compute entanglement spectrum at bond
 *
 * Returns Schmidt coefficients (squared singular values).
 *
 * @param state MPS state
 * @param bond Bond index
 * @param spectrum Output array (at least bond_dim elements)
 * @param num_values Output: number of values written
 * @return TN_STATE_SUCCESS or error code
 */
tn_state_error_t tn_mps_entanglement_spectrum(const tn_mps_state_t *state,
                                               uint32_t bond,
                                               double *spectrum,
                                               uint32_t *num_values);

/**
 * @brief Check if state is approximately product state
 *
 * @param state MPS state
 * @param tolerance Tolerance for entanglement
 * @return true if all bonds have bond_dim <= 1 + tolerance
 */
bool tn_mps_is_product_state(const tn_mps_state_t *state, double tolerance);

// ============================================================================
// BOND DIMENSION MANAGEMENT
// ============================================================================

/**
 * @brief Truncate all bonds to maximum dimension
 *
 * @param state MPS state
 * @param max_bond Maximum bond dimension
 * @param truncation_error Output: total truncation error
 * @return TN_STATE_SUCCESS or error code
 * @stability evolving
 */
MOONLAB_API tn_state_error_t tn_mps_truncate(tn_mps_state_t *state,
                                  uint32_t max_bond,
                                  double *truncation_error);

/**
 * @brief Truncate single bond
 *
 * @param state MPS state
 * @param bond Bond index
 * @param max_dim Maximum dimension for this bond
 * @param truncation_error Output: truncation error
 * @return TN_STATE_SUCCESS or error code
 */
tn_state_error_t tn_mps_truncate_bond(tn_mps_state_t *state,
                                       uint32_t bond,
                                       uint32_t max_dim,
                                       double *truncation_error);

/**
 * @brief Grow bond dimension to allow more entanglement
 *
 * @param state MPS state
 * @param bond Bond index
 * @param new_dim New dimension (must be >= current)
 * @return TN_STATE_SUCCESS or error code
 */
tn_state_error_t tn_mps_grow_bond(tn_mps_state_t *state,
                                   uint32_t bond,
                                   uint32_t new_dim);

// ============================================================================
// OVERLAP AND FIDELITY
// ============================================================================

/**
 * @brief Compute overlap <psi1|psi2>
 *
 * @param state1 First MPS state
 * @param state2 Second MPS state
 * @return Complex overlap
 * @stability evolving
 */
MOONLAB_API double _Complex tn_mps_overlap(const tn_mps_state_t *state1,
                               const tn_mps_state_t *state2);

/**
 * @brief Compute fidelity |<psi1|psi2>|^2
 *
 * @param state1 First MPS state
 * @param state2 Second MPS state
 * @return Fidelity (0 to 1)
 * @stability evolving
 */
MOONLAB_API double tn_mps_fidelity(const tn_mps_state_t *state1,
                        const tn_mps_state_t *state2);

// ============================================================================
// UTILITIES
// ============================================================================

/**
 * @brief Get error string
 *
 * @param error Error code
 * @return Human-readable error string
 */
const char *tn_state_error_string(tn_state_error_t error);

/**
 * @brief Estimate memory for MPS
 *
 * @param num_qubits Number of qubits
 * @param bond_dim Uniform bond dimension
 * @return Estimated memory in bytes
 * @stability evolving
 */
MOONLAB_API uint64_t tn_mps_estimate_memory(uint32_t num_qubits, uint32_t bond_dim);

/**
 * @brief Check if MPS is valid
 *
 * Validates tensor shapes and bond consistency.
 *
 * @param state MPS state
 * @return TN_STATE_SUCCESS if valid
 * @stability evolving
 */
MOONLAB_API tn_state_error_t tn_mps_validate(const tn_mps_state_t *state);

#ifdef __cplusplus
}
#endif

#endif /* TN_STATE_H */
