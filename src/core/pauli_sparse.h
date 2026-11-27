/**
 * @file pauli_sparse.h
 * @brief K1 Wide Symplectic Sparse Pauli Algebra & Heisenberg Sparse Pauli Dynamics (SPD).
 *
 * Provides 1024-qubit bit-packed Hermitian Pauli strings, sparse Pauli sums,
 * exact Heisenberg-picture Clifford + Pauli-rotation propagation with certified
 * L1 operator-norm truncation bounds, and adjoint open-system noise channels.
 *
 * @stability stable
 */

#ifndef MOONLAB_PAULI_SPARSE_H
#define MOONLAB_PAULI_SPARSE_H

#include <complex.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../applications/moonlab_api.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MOONLAB_PAULI_MAX_QUBITS 1024u
#define MOONLAB_PAULI_WORDS      (MOONLAB_PAULI_MAX_QUBITS / 64u)

typedef enum moonlab_pauli_op {
    MOONLAB_P_I = 0,
    MOONLAB_P_X = 1,
    MOONLAB_P_Z = 2,
    MOONLAB_P_Y = 3
} moonlab_pauli_op_t;

/**
 * @brief Hermitian Pauli string P = bigotimes_{q} P_q where (x_q, z_q):
 *        (0,0)=I, (1,0)=X, (0,1)=Z, (1,1)=Y.
 */
typedef struct moonlab_pauli_str {
    uint64_t x[MOONLAB_PAULI_WORDS];
    uint64_t z[MOONLAB_PAULI_WORDS];
} moonlab_pauli_str_t;

typedef struct moonlab_pauli_term {
    moonlab_pauli_str_t key;
    double _Complex coeff;
} moonlab_pauli_term_t;

typedef struct moonlab_pauli_sum {
    size_t num_qubits;
    moonlab_pauli_str_t* keys;
    double _Complex* coeffs;
    uint8_t* states; /* 0=empty, 1=occupied, 2=tombstone */
    size_t cap;
    size_t count;
    double trunc_l1_bound; /* Certified cumulative L1 operator-norm truncation error */
} moonlab_pauli_sum_t;

typedef struct moonlab_spd_config {
    size_t max_weight;       /* Drop terms with Pauli weight > max_weight (0 = unlimited) */
    size_t max_terms;        /* Hard cap on active terms (0 = unlimited) */
    double coeff_threshold;  /* Drop terms with |coeff| < coeff_threshold */
} moonlab_spd_config_t;

/* Pauli string primitives */
/** @stability beta */
MOONLAB_API void moonlab_pauli_identity(moonlab_pauli_str_t* p);
/** @stability beta */
MOONLAB_API void moonlab_pauli_set(moonlab_pauli_str_t* p, size_t q, moonlab_pauli_op_t op);
/** @stability beta */
MOONLAB_API moonlab_pauli_op_t moonlab_pauli_get(const moonlab_pauli_str_t* p, size_t q);
/** @stability beta */
MOONLAB_API size_t moonlab_pauli_weight(const moonlab_pauli_str_t* p);
/** @stability beta */
MOONLAB_API bool moonlab_pauli_is_diagonal(const moonlab_pauli_str_t* p);
/** @stability beta */
MOONLAB_API bool moonlab_pauli_commutes(const moonlab_pauli_str_t* a, const moonlab_pauli_str_t* b);

/**
 * @brief Exact Pauli product A * B = (i^phase_mod4) * out.
 * @return phase_mod4 in {0, 1, 2, 3} corresponding to {+1, +i, -1, -i}.
 * @stability beta
 */
MOONLAB_API uint8_t moonlab_pauli_mul(const moonlab_pauli_str_t* a,
                                      const moonlab_pauli_str_t* b,
                                      moonlab_pauli_str_t* out);

/* Sparse Pauli sum lifecycle and algebra */
/** @stability beta */
MOONLAB_API moonlab_pauli_sum_t* moonlab_pauli_sum_create(size_t num_qubits, size_t initial_cap);
/** @stability beta */
MOONLAB_API void moonlab_pauli_sum_free(moonlab_pauli_sum_t* sum);
/** @stability beta */
MOONLAB_API moonlab_pauli_sum_t* moonlab_pauli_sum_clone(const moonlab_pauli_sum_t* src);
/** @stability beta */
MOONLAB_API int moonlab_pauli_sum_add(moonlab_pauli_sum_t* sum, const moonlab_pauli_str_t* p, double _Complex coeff);
/** @stability beta */
MOONLAB_API double _Complex moonlab_pauli_sum_get(const moonlab_pauli_sum_t* sum, const moonlab_pauli_str_t* p);
/** @stability beta */
MOONLAB_API int moonlab_pauli_sum_scale(moonlab_pauli_sum_t* sum, double _Complex factor);
/** @stability beta */
MOONLAB_API moonlab_pauli_sum_t* moonlab_pauli_sum_mul(const moonlab_pauli_sum_t* a,
                                                       const moonlab_pauli_sum_t* b,
                                                       double drop_tol);
/** @stability beta */
MOONLAB_API double moonlab_pauli_sum_l1_norm(const moonlab_pauli_sum_t* sum);
/** @stability beta */
MOONLAB_API size_t moonlab_pauli_sum_export(const moonlab_pauli_sum_t* sum,
                                            moonlab_pauli_term_t* out_terms,
                                            size_t max_terms);

/* Heisenberg Sparse Pauli Dynamics (SPD): U^\dagger O U and E^\dagger(O) */
/** @stability beta */
MOONLAB_API void moonlab_spd_config_default(moonlab_spd_config_t* cfg);
/** @stability beta */
MOONLAB_API int moonlab_spd_apply_h(moonlab_pauli_sum_t* sum, size_t q);
/** @stability beta */
MOONLAB_API int moonlab_spd_apply_s(moonlab_pauli_sum_t* sum, size_t q);
/** @stability beta */
MOONLAB_API int moonlab_spd_apply_sdg(moonlab_pauli_sum_t* sum, size_t q);
/** @stability beta */
MOONLAB_API int moonlab_spd_apply_cnot(moonlab_pauli_sum_t* sum, size_t ctrl, size_t target);
/** @stability beta */
MOONLAB_API int moonlab_spd_apply_cz(moonlab_pauli_sum_t* sum, size_t q0, size_t q1);

/**
 * @brief Exact Heisenberg evolution under U = exp(-i * theta / 2 * generator):
 *        O -> exp(+i * theta / 2 * G) O exp(-i * theta / 2 * G)
 *        with certified L1 truncation bound accumulated into sum->trunc_l1_bound.
 * @stability beta
 */
MOONLAB_API int moonlab_spd_apply_pauli_rot(moonlab_pauli_sum_t* sum,
                                            const moonlab_pauli_str_t* generator,
                                            double theta,
                                            const moonlab_spd_config_t* cfg);

/* Adjoint noise channels E^\dagger(O) directly in Heisenberg picture */
/** @stability beta */
MOONLAB_API int moonlab_spd_apply_depolarizing(moonlab_pauli_sum_t* sum, size_t q, double p);
/** @stability beta */
MOONLAB_API int moonlab_spd_apply_dephasing(moonlab_pauli_sum_t* sum, size_t q, double p);
/** @stability beta */
MOONLAB_API int moonlab_spd_apply_amplitude_damping(moonlab_pauli_sum_t* sum, size_t q, double gamma);

/** @brief Exact expectation <0...0| O |0...0> = sum_{P: x(P)==0} coeff(P). @stability beta */
MOONLAB_API double moonlab_spd_expect_zero(const moonlab_pauli_sum_t* sum);

/**
 * @brief High-level 1D/2D Transverse-Field Ising Model (TFIM) Trotter quench via SPD:
 *        H = -J sum_<i,j> Z_i Z_j - h sum_i X_i, initial state |0...0>.
 *        Works cleanly up to 1024 qubits!
 * @stability beta
 */
MOONLAB_API int moonlab_spd_tfim_2d_quench(size_t rows, size_t cols,
                                           double J, double h,
                                           double dt, size_t trotter_steps,
                                           double depol_p,
                                           const moonlab_pauli_str_t* observable,
                                           const moonlab_spd_config_t* cfg,
                                           double* out_expectation,
                                           double* out_trunc_bound,
                                           size_t* out_final_terms);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_PAULI_SPARSE_H */
