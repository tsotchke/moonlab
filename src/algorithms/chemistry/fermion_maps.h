/**
 * @file fermion_maps.h
 * @brief K1 Exact Fermion-to-Qubit Transformations (JW, Parity, Bravyi-Kitaev),
 *        Z2 Symmetry Tapering, and Low-Rank ERI Compression (Double Factorization & THC).
 *
 * @stability stable
 */

#ifndef MOONLAB_FERMION_MAPS_H
#define MOONLAB_FERMION_MAPS_H

#include "../../core/pauli_sparse.h"
#include "../../applications/moonlab_api.h"

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum moonlab_fermion_map {
    MOONLAB_FMAP_JORDAN_WIGNER = 0,
    MOONLAB_FMAP_PARITY = 1,
    MOONLAB_FMAP_BRAVYI_KITAEV = 2
} moonlab_fermion_map_t;

/**
 * @brief Construct a molecular electronic Hamiltonian in sparse Pauli sum form:
 *        H = core_energy + sum_{p,q} h1[p*n+q] a_p^\dagger a_q
 *                        + 0.5 * sum_{p,q,r,s} h2[((p*n+q)*n+r)*n+s] a_p^\dagger a_q^\dagger a_r a_s
 *        (physicist/creation-annihilation ordering: a_p^\dagger a_q^\dagger a_r a_s).
 * @stability beta
 */
MOONLAB_API moonlab_pauli_sum_t* moonlab_fermion_build_hamiltonian(
    size_t num_spin_orbitals,
    double core_energy,
    const double* h1,
    const double* h2,
    moonlab_fermion_map_t map,
    double drop_tol);

/**
 * @brief Build exact single creation (is_dag=true) or annihilation (is_dag=false)
 *        operator a_j^\dagger / a_j under the chosen fermion-to-qubit mapping.
 * @stability beta
 */
MOONLAB_API moonlab_pauli_sum_t* moonlab_fermion_operator(
    size_t num_spin_orbitals,
    size_t orbital_idx,
    bool is_dag,
    moonlab_fermion_map_t map);

/**
 * @brief Z2 diagonal-qubit tapering: detects all single-qubit Z_q symmetries
 *        (qubits on which every Hamiltonian term has only I or Z), substitutes
 *        their sector eigenvalues s_q in {+1, -1}, and compacts the remaining
 *        qubits into a strictly smaller Hamiltonian with identical sector spectrum!
 *
 * @param h                 Input Hamiltonian.
 * @param sector_z_eigs     Optional length-n array of {+1, -1} Z eigenvalues for
 *                          each qubit (NULL defaults to +1 on tapered qubits).
 * @param out_tapered_mask  Optional bitmask (up to 64 qubits) of removed qubits.
 * @param out_num_removed   Optional count of tapered qubits.
 * @stability beta
 */
MOONLAB_API moonlab_pauli_sum_t* moonlab_fermion_taper_z2(
    const moonlab_pauli_sum_t* h,
    const int* sector_z_eigs,
    uint64_t* out_tapered_mask,
    size_t* out_num_removed);

/** @brief Double Factorization (DF) representation of spatial 2-electron integrals V_{(pq),(rs)}. */
typedef struct moonlab_eri_df {
    size_t n_orb;         /* Number of spatial orbitals N */
    size_t rank_L;        /* Retained outer Cholesky/eigen rank L */
    double* eigenvalues;  /* Length rank_L */
    double* factors;      /* [rank_L][n_orb * n_orb] symmetric matrices L_t */
    size_t total_inner_rank;
    double frobenius_error;
} moonlab_eri_df_t;

/** @brief Compress chemist-notation 4-index ERI tensor V[p,q,r,s] via Double Factorization. @stability beta */
MOONLAB_API int moonlab_eri_double_factorize(size_t n_orb, const double* eri_chemist,
                                             double tol, moonlab_eri_df_t* out);
/** @stability beta */
MOONLAB_API void moonlab_eri_df_free(moonlab_eri_df_t* df);

/** @brief Tensor Hypercontraction (THC) low-rank representation V_{pqrs} ~ sum_{mu,nu} X_{p,mu} X_{q,mu} Z_{mu,nu} X_{r,nu} X_{s,nu}. */
typedef struct moonlab_eri_thc {
    size_t n_orb;
    size_t rank_M;
    double* X;            /* [n_orb * rank_M] */
    double* Z;            /* [rank_M * rank_M] */
    double frobenius_error;
} moonlab_eri_thc_t;

/** @brief Compress chemist-notation ERI tensor via interpolative/SVD THC factorization. @stability beta */
MOONLAB_API int moonlab_eri_thc_compress(size_t n_orb, const double* eri_chemist,
                                         size_t target_rank, moonlab_eri_thc_t* out);
/** @stability beta */
MOONLAB_API void moonlab_eri_thc_free(moonlab_eri_thc_t* thc);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_FERMION_MAPS_H */
