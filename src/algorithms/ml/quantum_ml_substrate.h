/**
 * @file quantum_ml_substrate.h
 * @brief D11 Quantum AI & General ML Native Substrate:
 *        - Single-Launch Batched vmap + Exact Reverse-Mode Adjoint vjp & HVP
 *        - General-ML Tensor-Network MPOLinear / TT-LoRA Forward/Backward/SVD
 *        - MPS Born Machine (Exact Normalized Log-Likelihood & O(N) Ancestral Sampling)
 *        - Pre-Flight Trainability Linter (Barren-Plateau / QFI Rank / Kernel Concentration)
 *        - Projected Quantum Kernels (PQK), Equivariant QNN (EQNN), Quantum Reservoir (QRC) & QBM
 *
 * @stability stable
 */

#ifndef MOONLAB_QUANTUM_ML_SUBSTRATE_H
#define MOONLAB_QUANTUM_ML_SUBSTRATE_H

#include "../../applications/moonlab_api.h"

#include <complex.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Batched vmap + Exact Reverse-Mode Adjoint vjp & HVP (Zero Finite-Diff!)
 * ========================================================================= */

/**
 * @brief Single-launch batched forward + exact reverse-mode adjoint backward for a
 *        data-reuploading hardware-efficient QNN ansatz:
 *          Layer 0..depth-1: RY(x[b, q]) -> RY(theta[l, q, 0]) -> RZ(theta[l, q, 1]) -> ring CNOT
 *          Readout: y[b, q] = <psi_b | Z_q | psi_b>
 *
 * Computes BOTH exact dL/dx[b, q] AND exact dL/dtheta[l, q, 2] in O(B * depth * n * 2^n)
 * (1 backward pass instead of 2*P parameter-shift passes and zero finite-diff eps error!).
 * @stability beta
 */
MOONLAB_API int moonlab_ml_qnn_forward_backward_batch(
    size_t batch_size,
    size_t num_qubits,
    size_t depth,
    const double* inputs,      /* [batch_size * num_qubits] */
    const double* params,      /* [depth * num_qubits * 2] */
    const double* grad_out,    /* Optional [batch_size * num_qubits] upstream dL/dy; NULL skips backward */
    double* out_expectations,  /* [batch_size * num_qubits] */
    double* out_grad_inputs,   /* Optional [batch_size * num_qubits] exact dL/dx */
    double* out_grad_params);  /* Optional [depth * num_qubits * 2] exact dL/dtheta */

/** @brief Exact Hessian-Vector Product H * v of scalar loss sum(y_q) w.r.t. params via directional adjoint. @stability beta */
MOONLAB_API int moonlab_ml_qnn_hvp(
    size_t num_qubits,
    size_t depth,
    const double* input,       /* [num_qubits] */
    const double* params,      /* [depth * num_qubits * 2] */
    const double* vec_v,       /* [depth * num_qubits * 2] */
    double* out_hvp);          /* [depth * num_qubits * 2] */

/* =========================================================================
 * 2. General-ML MPOLinear / TT-LoRA Forward, Backward & Adaptive SVD
 * ========================================================================= */

/**
 * @brief Low-rank factored linear layer / TT-LoRA adapter:
 *        y = x @ (A @ B)^T where A is [d_out, rank], B is [rank, d_in],
 *        plus exact Frobenius-optimal SVD compression from dense W [d_out, d_in]!
 * @stability beta
 */
MOONLAB_API int moonlab_ml_tt_lora_compress(
    size_t d_out, size_t d_in, size_t rank,
    const double* W_dense,     /* [d_out * d_in] */
    double* out_A,             /* [d_out * rank] */
    double* out_B,             /* [rank * d_in] */
    double* out_rel_frob_err);

/** @stability beta */
MOONLAB_API int moonlab_ml_tt_lora_forward_backward(
    size_t batch_size, size_t d_out, size_t d_in, size_t rank,
    const double* x,           /* [batch_size * d_in] */
    const double* A,           /* [d_out * rank] */
    const double* B,           /* [rank * d_in] */
    const double* grad_y,      /* Optional [batch_size * d_out] */
    double* out_y,             /* [batch_size * d_out] */
    double* out_grad_x,        /* Optional [batch_size * d_in] */
    double* out_grad_A,        /* Optional [d_out * rank] */
    double* out_grad_B);       /* Optional [rank * d_in] */

/* =========================================================================
 * 3. MPS Born Machine (Exact Normalized Density & O(N) Ancestral Sampling)
 * ========================================================================= */

typedef struct moonlab_born_machine {
    size_t num_bits;
    size_t bond_dim;
    double* cores; /* [num_bits] each of shape [bond_dim * 2 * bond_dim] (rL=1 at 0, rR=1 at N-1) */
    double log_z;  /* Exact log partition function log(<psi|psi>) */
} moonlab_born_machine_t;

/** @stability beta */
MOONLAB_API moonlab_born_machine_t* moonlab_ml_born_create(size_t num_bits, size_t bond_dim, uint64_t seed);
/** @stability beta */
MOONLAB_API void moonlab_ml_born_free(moonlab_born_machine_t* bm);
/** @stability beta */
MOONLAB_API double moonlab_ml_born_prob(const moonlab_born_machine_t* bm, uint64_t bitstring);
/** @stability beta */
MOONLAB_API int moonlab_ml_born_sample(const moonlab_born_machine_t* bm, size_t num_shots,
                                       uint64_t seed, uint64_t* out_bitstrings);

/* =========================================================================
 * 4. Pre-Flight Trainability Linter, PQK, Equivariant QNN, QRC & QBM
 * ========================================================================= */

typedef enum moonlab_trainability_status {
    MOONLAB_TRAINABLE_OK = 0,
    MOONLAB_TRAINABLE_WARNING_FLAT = 1,
    MOONLAB_TRAINABLE_BARREN_PLATEAU = 2
} moonlab_trainability_status_t;

typedef struct moonlab_trainability_report {
    size_t num_qubits;
    size_t depth;
    double grad_variance_theta0;
    double grad_norm_mean;
    double pqk_feature_variance;
    double estimated_qfi_trace;
    moonlab_trainability_status_t status;
} moonlab_trainability_report_t;

/** @stability beta */
MOONLAB_API int moonlab_ml_diagnose_trainability(size_t num_qubits, size_t depth,
                                                 size_t num_samples, uint64_t seed,
                                                 moonlab_trainability_report_t* out);

/** @brief Projected Quantum Kernel (PQK): K(x, x') = exp(-gamma * ||1-RDM(x) - 1-RDM(x')||^2). @stability beta */
MOONLAB_API int moonlab_ml_projected_quantum_kernel(
    size_t n_samples, size_t num_qubits, size_t depth,
    const double* X,           /* [n_samples * num_qubits] */
    const double* params,      /* [depth * num_qubits * 2] */
    double gamma,
    double* out_kernel_matrix);/* [n_samples * n_samples] PSD Gram matrix */

/** @brief Permutation-Equivariant QNN (EQNN): shared all-to-all symmetric layers guaranteeing f(pi(x)) = pi(f(x))! @stability beta */
MOONLAB_API int moonlab_ml_eqnn_forward(
    size_t num_qubits, size_t depth,
    const double* x,           /* [num_qubits] */
    const double* shared_w,    /* [depth * 2]: (single-qubit RY weight, all-to-all ZZ weight) */
    double* out_z_exp);        /* [num_qubits] */

/** @brief Quantum Reservoir Computing (QRC) temporal feature extractor. @stability beta */
MOONLAB_API int moonlab_ml_qrc_features(
    size_t num_qubits, size_t seq_len,
    const double* time_series, /* [seq_len] */
    double coupling_j, uint64_t seed,
    double* out_features);     /* [seq_len * num_qubits] */

/** @brief Quantum Boltzmann Machine (QBM): exact thermal state rho = exp(-beta*H)/Z + free energy. @stability beta */
MOONLAB_API int moonlab_ml_qbm_free_energy(
    size_t num_qubits, double beta,
    const double* fields_z,    /* [num_qubits] */
    const double* fields_x,    /* [num_qubits] transverse quantum terms */
    const double* couplings_zz,/* [num_qubits * num_qubits] */
    double* out_free_energy,
    double* out_z_expectations);/* [num_qubits] */

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_QUANTUM_ML_SUBSTRATE_H */
