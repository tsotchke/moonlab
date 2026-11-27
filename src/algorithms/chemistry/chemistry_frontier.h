/**
 * @file chemistry_frontier.h
 * @brief D4 Frontier Quantum Chemistry:
 *        - Standard FCIDUMP Molecular Integral Parser
 *        - SQD & SKQD (Sample-Based & Krylov Quantum Diagonalization + Configuration Recovery)
 *        - Finite-Difference AIMD Nuclear Forces (-dE/dR)
 *        - ADAPT-VQE Pool Gradient Selector with Barren-Operator Pruning
 *        - Non-Adiabatic Vibronic Holstein-Peierls Electron-Phonon Dimer Dynamics
 *
 * @stability evolving
 */

#ifndef MOONLAB_CHEMISTRY_FRONTIER_H
#define MOONLAB_CHEMISTRY_FRONTIER_H

#include "../../core/pauli_sparse.h"
#include "../../applications/moonlab_api.h"

#include <complex.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 1. Standard FCIDUMP Molecular Integral Parser */
typedef struct moonlab_fcidump {
    size_t norb;
    size_t nelec;
    int ms2;
    double e_core;
    double* h1;  /* [norb * norb] spatial 1-electron integrals */
    double* h2;  /* [norb^4] chemist-notation 2-electron integrals (pq|rs) */
} moonlab_fcidump_t;

/** @stability beta */
MOONLAB_API moonlab_fcidump_t* moonlab_fcidump_parse(const char* fcidump_text);
/** @stability beta */
MOONLAB_API void moonlab_fcidump_free(moonlab_fcidump_t* fci);

/* 2. SQD (Sample-Based Quantum Diagonalization) & SKQD (Krylov) */
typedef struct moonlab_sqd_result {
    size_t subspace_dim;
    double ground_energy;
    double first_excited_energy;
    size_t recovered_configs;
} moonlab_sqd_result_t;

/**
 * @brief Run Sample-Based Quantum Diagonalization (SQD) with bit-flip configuration recovery
 *        onto exact particle-number sector N_e, projecting sparse Pauli Hamiltonian H into
 *        the sampled Slater-determinant subspace and diagonalizing exactly!
 * @stability beta
 */
MOONLAB_API int moonlab_chem_sqd_solve(const moonlab_pauli_sum_t* H,
                                       size_t target_nelec,
                                       const uint64_t* raw_bitstrings,
                                       size_t num_samples,
                                       moonlab_sqd_result_t* out);

/**
 * @brief Run Sample-Based Krylov Quantum Diagonalization (SKQD): generates Krylov basis
 *        {|psi_0>, H|psi_0>, ..., H^{K-1}|psi_0>} and solves the generalized eigenvalue problem!
 * @stability beta
 */
MOONLAB_API int moonlab_chem_skqd_solve(const moonlab_pauli_sum_t* H,
                                        uint64_t hf_bitstring,
                                        size_t krylov_dim,
                                        double* out_ground_energy);

/** @brief Finite-difference AIMD nuclear force F = -(E(R+dR) - E(R-dR)) / (2*dR). */
typedef double (*moonlab_pes_energy_fn_t)(double bond_r, void* ctx);
/** @stability beta */
MOONLAB_API double moonlab_chem_aimd_nuclear_force(moonlab_pes_energy_fn_t energy_fn, void* ctx,
                                                   double bond_r, double dr);

/* 3. ADAPT-VQE Pool Gradient Selection with Barren-Operator Pruning */
typedef struct moonlab_adapt_select {
    size_t best_pool_idx;
    double max_abs_gradient;
    size_t pruned_operators;
    bool converged;
} moonlab_adapt_select_t;

/**
 * @brief Compute exact ADAPT-VQE commutator gradients g_k = <psi| [H, A_k] |psi> across a pool
 *        of anti-Hermitian excitation generators i*P_k and select the steepest non-barren operator!
 * @stability beta
 */
MOONLAB_API int moonlab_chem_adapt_select_operator(const moonlab_pauli_sum_t* H,
                                                   const moonlab_pauli_str_t* pool_ops,
                                                   size_t pool_size,
                                                   const double _Complex* state_vec,
                                                   double grad_tol,
                                                   moonlab_adapt_select_t* out);

/* 4. Non-Adiabatic Vibronic Holstein-Peierls Electron-Phonon Dimer Dynamics */
typedef struct moonlab_vibronic_result {
    double final_donor_pop;
    double final_acceptor_pop;
    double mean_phonon_number;
} moonlab_vibronic_result_t;

/** @stability beta */
MOONLAB_API int moonlab_chem_vibronic_holstein(double delta_e, double v_couple,
                                               double omega_vib, double huang_rhys_g,
                                               size_t n_vib_levels, double t_end, size_t steps,
                                               moonlab_vibronic_result_t* out);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_CHEMISTRY_FRONTIER_H */
