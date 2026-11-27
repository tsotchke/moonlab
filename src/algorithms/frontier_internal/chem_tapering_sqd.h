/**
 * @file chem_tapering_sqd.h
 * @brief Internal D4 Quantum Chemistry Frontier Engines:
 *        - Full GF(2) Symplectic Z2 Symmetry Tapering + Exact Clifford Tapering Unitary
 *        - S-CORE / SQD with Iterative Occupancy-Weighted Configuration Recovery & Slater-Condon CI
 *        - Full ADAPT-VQE Driver with Exact Commutator Pool Screening & BFGS Adjoint Optimization
 */

#ifndef MOONLAB_CHEM_TAPERING_SQD_H
#define MOONLAB_CHEM_TAPERING_SQD_H

#include "../../applications/moonlab_api.h"
#include "../../core/pauli_sparse.h"
#include "../chemistry/chemistry_frontier.h"

#include <complex.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Real GF(2) Z2 Symmetry Tapering (Bravyi et al. 2017)
 * ========================================================================= */

typedef struct moonlab_z2_taper_info {
    size_t orig_qubits;
    size_t tapered_qubits;
    size_t num_symmetries;
    size_t tapered_qubit_ids[64];
    int sector_eigs[64];
    moonlab_pauli_str_t generators[64]; /* Independent commuting Z2 symmetry generators tau_k */
} moonlab_z2_taper_info_t;

/**
 * @brief Full GF(2) binary symplectic Gaussian elimination Z2 tapering:
 *        1) Builds binary symplectic tableau (X|Z) of all Pauli terms in H.
 *        2) Computes exact GF(2) symplectic nullspace (all commuting Z2 symmetry generators tau_k).
 *        3) Constructs exact Clifford tapering unitary U = prod_j (tau_j + sigma_{q_j})/sqrt(2)
 *           mapping each tau_j -> single-qubit sigma_{q_j} in {X_{q_j}, Z_{q_j}}.
 *        4) Projects into the physical sector determined by `hf_bitstring` (or `explicit_eigs`)
 *           and compacts the remaining qubits!
 * @stability beta
 */
MOONLAB_API moonlab_pauli_sum_t* moonlab_chem_taper_z2_gf2_clifford(
    const moonlab_pauli_sum_t* H,
    uint64_t hf_bitstring,
    const int* explicit_eigs,
    moonlab_z2_taper_info_t* out_info);

/* =========================================================================
 * 2. Real S-CORE / SQD with Iterative Recovery & Exact Slater-Condon Rules
 * ========================================================================= */

typedef struct moonlab_score_sqd_result {
    size_t subspace_dim;
    size_t scf_recovery_iters;
    size_t recovered_samples;
    double ground_energy;
    double first_excited_energy;
    double orbital_occupancies[64];
} moonlab_score_sqd_result_t;

/**
 * @brief Exact Slater-Condon matrix element <D_I | H | D_J> for spin-blocked determinants
 *        (bits 0..norb-1 = alpha, norb..2*norb-1 = beta) from spatial integrals (h1, h2, e_core).
 * @stability beta
 */
MOONLAB_API double moonlab_chem_slater_condon_elem(const moonlab_fcidump_t* fci,
                                       uint64_t det_bra, uint64_t det_ket);

/**
 * @brief Run iterative S-CORE Sample-Based Quantum Diagonalization (Robledo-Moreno et al. 2024):
 *        probabilistically recovers noisy samples onto exact (n_alpha, n_beta) sector weighted
 *        by |x_{p,sigma} - n_{p,sigma}|, builds exact CI matrix via Slater-Condon rules,
 *        diagonalizes, and updates orbital occupancies to self-consistency!
 * @stability beta
 */
MOONLAB_API int moonlab_chem_sqd_slater_condon(const moonlab_fcidump_t* fci,
                                   size_t n_alpha, size_t n_beta,
                                   const uint64_t* raw_samples,
                                   size_t num_samples,
                                   size_t max_recovery_iters,
                                   uint64_t seed,
                                   moonlab_score_sqd_result_t* out);

/* =========================================================================
 * 3. Full ADAPT-VQE Driver with Exact Commutator Gradients & BFGS Joint Opt
 * ========================================================================= */

typedef struct moonlab_adapt_vqe_result {
    double hf_energy;
    double final_energy;
    double final_max_grad;
    size_t ansatz_depth;
    size_t selected_ops[32];
    double optimal_params[32];
    bool converged;
} moonlab_adapt_vqe_result_t;

/** @stability beta */
MOONLAB_API int moonlab_chem_adapt_vqe_run(const moonlab_pauli_sum_t* H,
                               const moonlab_pauli_str_t* pool_ops,
                               size_t pool_size,
                               uint64_t hf_bitstring,
                               size_t max_depth,
                               double grad_tol,
                               moonlab_adapt_vqe_result_t* out);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_CHEM_TAPERING_SQD_H */
