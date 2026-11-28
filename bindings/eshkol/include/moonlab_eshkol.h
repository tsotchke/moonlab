/**
 * @file moonlab_eshkol.h
 * @brief Flat, OALR-arena-friendly, zero-copy C shim for Eshkol <-> Moonlab ABI 1.0.0.
 *
 * Exposes Moonlab's full v1.4.0 kernel and frontier-domain surface behind opaque
 * int64_t handles and fixed-arity C functions compatible with Eshkol's `(extern ...)`
 * FFI, OALR lexical regions (`with-quantum-region`), zero-copy tensor/buffer views,
 * and Eshkol's `AD_NODE_CUSTOM` reverse-mode autodiff tape (`eshkol_custom_vjp_t`).
 *
 * DESIGN CONTRACT
 * ---------------
 *  - Fixed-arity primitives only on every Eshkol-facing entry point (`void`, `int32_t`,
 *    `int64_t`, `double`, pointers) — safe on arm64 AAPCS64 and x86_64 SysV ABI.
 *  - Zero struct mirroring in Scheme: structured results are accessible both via
 *    typed C structs (for C consumers) and flat `double*` / result-slot accessors.
 *  - Deterministic OALR lifecycle: `ml_esk_arena_scope_begin()` / `_end()` track
 *    handles registered in the active lexical quantum region and release them in
 *    LIFO order with zero GC pauses and zero memory leaks.
 *  - Exact-or-error AD honesty: every VJP entry point delegates to Moonlab's exact
 *    reverse-mode adjoint / parameter-shift engines; no silent finite differences.
 *
 * @since Moonlab v1.4.0 (ABI 1.0.0)
 * @copyright 2024-2026 tsotchke. Licensed under the MIT License.
 */

#ifndef MOONLAB_ESHKOL_H
#define MOONLAB_ESHKOL_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
  #if defined(MOONLAB_ESHKOL_STATIC)
    #define ML_ESK_API
  #elif defined(MOONLAB_ESHKOL_BUILDING_SHARED)
    #define ML_ESK_API __declspec(dllexport)
  #else
    #define ML_ESK_API __declspec(dllimport)
  #endif
#elif defined(__GNUC__) || defined(__clang__)
  #define ML_ESK_API __attribute__((visibility("default")))
#else
  #define ML_ESK_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 0. ABI Introspection, Capabilities & Error Diagnostics
 * ========================================================================= */

#define ML_ESK_SHIM_VERSION_MAJOR 1
#define ML_ESK_SHIM_VERSION_MINOR 0
#define ML_ESK_SHIM_VERSION_PATCH 0

/** Dtype tags for zero-copy Eshkol / StableHLO / GPU tensor views. */
#define ML_ESK_DTYPE_F64        1u
#define ML_ESK_DTYPE_COMPLEX128 2u

/** Handle kind tags for OALR arena registration. */
typedef enum ml_esk_handle_kind {
    ML_ESK_HANDLE_NONE         = 0,
    ML_ESK_HANDLE_STATE        = 1,
    ML_ESK_HANDLE_ND_STATE     = 2,
    ML_ESK_HANDLE_CA_MPS       = 3,
    ML_ESK_HANDLE_TDVP         = 4,
    ML_ESK_HANDLE_CIRCUIT_IR   = 5,
    ML_ESK_HANDLE_HAMILTONIAN  = 6,
    ML_ESK_HANDLE_PAULI_SUM    = 7,
    ML_ESK_HANDLE_DIFF_CIRCUIT = 8,
    ML_ESK_HANDLE_CLIFFORD     = 9,
    ML_ESK_HANDLE_MPS          = 10,
    ML_ESK_HANDLE_CUSTOM       = 11
} ml_esk_handle_kind_t;

/** Zero-copy view descriptor for Eshkol eshkol_tensor_t / StableHLO / GPU interop. */
typedef struct ml_esk_tensor_view {
    double*  data;         /**< Interleaved f64 pointer (complex128 = [re0, im0, ...]). */
    uint64_t dims[4];      /**< Shape dimensions (rank <= 4). */
    uint32_t rank;         /**< Number of valid entries in dims[]. */
    uint32_t dtype;        /**< ML_ESK_DTYPE_F64 or ML_ESK_DTYPE_COMPLEX128. */
    uint64_t total_f64;    /**< Total number of f64 scalars addressable from data. */
    uint64_t byte_stride;  /**< Byte stride per logical element (8 or 16). */
} ml_esk_tensor_view_t;

/** Packed ABI version: major * 10000 + minor * 100 + patch. */
ML_ESK_API int64_t ml_esk_abi_version_packed(void);
ML_ESK_API int32_t ml_esk_abi_version(int32_t* major, int32_t* minor, int32_t* patch);
ML_ESK_API int64_t ml_esk_runtime_feature_flags(void);
ML_ESK_API int32_t ml_esk_runtime_max_qubits(void);
ML_ESK_API int32_t ml_esk_runtime_state_dtype(void);
ML_ESK_API int32_t ml_esk_last_error(char* buf, int64_t buf_size);
ML_ESK_API const char* ml_esk_status_string(int32_t module_id, int32_t status_code);

/* Thread-local scalar result scratchpad (for flat Eshkol FFI multi-return calls). */
ML_ESK_API double  ml_esk_result_get_f64(int32_t slot);
ML_ESK_API int64_t ml_esk_result_get_i64(int32_t slot);
ML_ESK_API int32_t ml_esk_result_count(void);

/* =========================================================================
 * 1. OALR Region / Arena Lifecycle & Deterministic Finalizers
 * ========================================================================= */

typedef void (*ml_esk_destructor_fn_t)(void* resource);

/** Push a new lexical quantum region scope; returns scope depth (>= 1) or -1. */
ML_ESK_API int64_t ml_esk_arena_scope_begin(void);

/** Pop the active region scope and deterministically free all handles registered in it.
 *  Returns the number of handles released, or -1 on underflow. */
ML_ESK_API int64_t ml_esk_arena_scope_end(int64_t scope_id);

/** Current nested quantum region depth (0 when outside any region). */
ML_ESK_API int64_t ml_esk_arena_scope_depth(void);

/** Register handles in the current OALR region (or global scope if depth == 0). */
ML_ESK_API int32_t ml_esk_arena_register_state(int64_t handle);
ML_ESK_API int32_t ml_esk_arena_register_nd_state(int64_t handle);
ML_ESK_API int32_t ml_esk_arena_register_ca_mps(int64_t handle);
ML_ESK_API int32_t ml_esk_arena_register_tdvp(int64_t handle);
ML_ESK_API int32_t ml_esk_arena_register_circuit(int64_t handle);
ML_ESK_API int32_t ml_esk_arena_register_hamiltonian(int64_t handle);
ML_ESK_API int32_t ml_esk_arena_register_pauli_sum(int64_t handle);
ML_ESK_API int32_t ml_esk_arena_register_diff_circuit(int64_t handle);
ML_ESK_API int32_t ml_esk_arena_register_clifford(int64_t handle);
ML_ESK_API int32_t ml_esk_arena_register_mps(int64_t handle);
ML_ESK_API int32_t ml_esk_arena_register_custom(void* resource, ml_esk_destructor_fn_t dtor);

/** Unregister a handle if it escapes the region (move semantics). */
ML_ESK_API int32_t ml_esk_arena_detach(int32_t kind, int64_t handle);

/** Total currently live handles across all Moonlab shim tables (leak-check oracle). */
ML_ESK_API int64_t ml_esk_live_handle_count(void);

/** Release all remaining live handles across every table (for clean test resets). */
ML_ESK_API void ml_esk_reset_all_handles(void);

/* =========================================================================
 * 2. Zero-Copy Tensor / Buffer View Bridges (Eshkol / StableHLO / GPU)
 * ========================================================================= */

/** Expose a dense statevector's complex128 amplitude buffer as interleaved f64 [2^n, 2]. */
ML_ESK_API int32_t ml_esk_state_view_f64(int64_t state_handle, ml_esk_tensor_view_t* out_view);
ML_ESK_API double* ml_esk_state_data_ptr(int64_t state_handle);
ML_ESK_API int64_t ml_esk_state_data_len_f64(int64_t state_handle);

/** Expose a caller-supplied or reduced density matrix buffer (dim x dim complex128)
 *  as a zero-copy interleaved f64 tensor view [dim, dim, 2]. */
ML_ESK_API int32_t ml_esk_dm_view_f64(double* interleaved_dm_buf, int64_t dim,
                                      ml_esk_tensor_view_t* out_view);

/** Expose an MPS site core tensor A[site] as a zero-copy interleaved f64 view
 *  with shape [chi_left, 2, chi_right, 2]. */
ML_ESK_API int32_t ml_esk_mps_core_view(int64_t mps_handle, int32_t site,
                                        ml_esk_tensor_view_t* out_view);

/* =========================================================================
 * 3. Dense Statevector Core (Universal Gates, Measurement, GPU, Entanglement)
 * ========================================================================= */

ML_ESK_API int64_t ml_esk_state_create(int32_t num_qubits);
ML_ESK_API int64_t ml_esk_state_create_gpu(int32_t num_qubits);
ML_ESK_API int64_t ml_esk_state_clone(int64_t handle);
ML_ESK_API void    ml_esk_state_destroy(int64_t handle);
ML_ESK_API int32_t ml_esk_state_reset(int64_t handle);
ML_ESK_API int32_t ml_esk_state_num_qubits(int64_t handle);
ML_ESK_API int32_t ml_esk_state_sync_to_host(int64_t handle);
ML_ESK_API int32_t ml_esk_state_sync_from_host(int64_t handle);

ML_ESK_API int32_t ml_esk_state_h(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_state_x(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_state_y(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_state_z(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_state_s(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_state_sdg(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_state_t(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_state_tdg(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_state_phase(int64_t handle, int32_t q, double theta);
ML_ESK_API int32_t ml_esk_state_rx(int64_t handle, int32_t q, double theta);
ML_ESK_API int32_t ml_esk_state_ry(int64_t handle, int32_t q, double theta);
ML_ESK_API int32_t ml_esk_state_rz(int64_t handle, int32_t q, double theta);
ML_ESK_API int32_t ml_esk_state_u3(int64_t handle, int32_t q, double theta, double phi, double lam);
ML_ESK_API int32_t ml_esk_state_cnot(int64_t handle, int32_t ctrl, int32_t targ);
ML_ESK_API int32_t ml_esk_state_cz(int64_t handle, int32_t a, int32_t b);
ML_ESK_API int32_t ml_esk_state_swap(int64_t handle, int32_t a, int32_t b);
ML_ESK_API int32_t ml_esk_state_cphase(int64_t handle, int32_t ctrl, int32_t targ, double theta);
ML_ESK_API int32_t ml_esk_state_crx(int64_t handle, int32_t ctrl, int32_t targ, double theta);
ML_ESK_API int32_t ml_esk_state_cry(int64_t handle, int32_t ctrl, int32_t targ, double theta);
ML_ESK_API int32_t ml_esk_state_crz(int64_t handle, int32_t ctrl, int32_t targ, double theta);
ML_ESK_API int32_t ml_esk_state_toffoli(int64_t handle, int32_t c1, int32_t c2, int32_t targ);
ML_ESK_API int32_t ml_esk_state_fredkin(int64_t handle, int32_t ctrl, int32_t t1, int32_t t2);

ML_ESK_API int32_t ml_esk_state_measure(int64_t handle, int32_t q);
ML_ESK_API double  ml_esk_state_expect_z(int64_t handle, int32_t q);
ML_ESK_API double  ml_esk_state_expect_x(int64_t handle, int32_t q);
ML_ESK_API double  ml_esk_state_expect_y(int64_t handle, int32_t q);
ML_ESK_API double  ml_esk_state_corr_zz(int64_t handle, int32_t q0, int32_t q1);
ML_ESK_API double  ml_esk_state_prob(int64_t handle, int64_t basis_idx);
ML_ESK_API double  ml_esk_state_amp_re(int64_t handle, int64_t basis_idx);
ML_ESK_API double  ml_esk_state_amp_im(int64_t handle, int64_t basis_idx);
ML_ESK_API double  ml_esk_state_norm_sq(int64_t handle);
ML_ESK_API double  ml_esk_state_fidelity(int64_t handle_a, int64_t handle_b);
ML_ESK_API double  ml_esk_state_bipartite_entropy(int64_t handle, int32_t num_qubits_a);

/* =========================================================================
 * 4. K0 — Non-Dense & Adaptive Router (Sparse, Sector, LIMDD, Compressed-OOC)
 * ========================================================================= */

/** rep: 0=DENSE, 1=SPARSE, 2=SYMMETRY_SECTOR, 3=LIMDD, 4=COMPRESSED, 5=ADAPTIVE */
ML_ESK_API int64_t ml_esk_nd_create(int32_t num_qubits, int32_t rep,
                                    double prune_threshold, int64_t memory_budget_bytes);
ML_ESK_API int64_t ml_esk_nd_create_sector(int32_t num_qubits, int32_t n_particles,
                                           int32_t spin_conserved, int32_t n_up, int32_t n_down);
ML_ESK_API void    ml_esk_nd_destroy(int64_t handle);
ML_ESK_API int32_t ml_esk_nd_h(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_nd_x(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_nd_y(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_nd_z(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_nd_s(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_nd_t(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_nd_rx(int64_t handle, int32_t q, double theta);
ML_ESK_API int32_t ml_esk_nd_ry(int64_t handle, int32_t q, double theta);
ML_ESK_API int32_t ml_esk_nd_rz(int64_t handle, int32_t q, double theta);
ML_ESK_API int32_t ml_esk_nd_cnot(int64_t handle, int32_t ctrl, int32_t targ);
ML_ESK_API int32_t ml_esk_nd_cz(int64_t handle, int32_t q0, int32_t q1);
ML_ESK_API int32_t ml_esk_nd_swap(int64_t handle, int32_t q0, int32_t q1);
ML_ESK_API int32_t ml_esk_nd_givens(int64_t handle, int32_t q0, int32_t q1, double theta);
ML_ESK_API int32_t ml_esk_nd_convert(int64_t handle, int32_t target_rep);
ML_ESK_API double  ml_esk_nd_expect_pauli_str(int64_t handle, const char* pauli_str);
ML_ESK_API double  ml_esk_nd_norm_sq(int64_t handle);
/** Populates result slots: i64[0]=active_rep, i64[1]=num_qubits, i64[2]=active_entries,
 *  i64[3]=memory_bytes, i64[4]=migrations_count, f64[0]=cumulative_l2_error. */
ML_ESK_API int32_t ml_esk_nd_telemetry(int64_t handle);

/* =========================================================================
 * 5. K1 — Wide Symplectic Sparse Pauli Dynamics (SPD up to 1024 qubits)
 * ========================================================================= */

ML_ESK_API int64_t ml_esk_spd_create(int32_t num_qubits, int32_t initial_cap);
ML_ESK_API void    ml_esk_spd_destroy(int64_t handle);
ML_ESK_API int32_t ml_esk_spd_add_term(int64_t handle, const char* pauli_str,
                                       double coeff_re, double coeff_im);
ML_ESK_API int32_t ml_esk_spd_apply_h(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_spd_apply_s(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_spd_apply_cnot(int64_t handle, int32_t ctrl, int32_t targ);
ML_ESK_API int32_t ml_esk_spd_apply_cz(int64_t handle, int32_t q0, int32_t q1);
ML_ESK_API int32_t ml_esk_spd_apply_pauli_rot(int64_t handle, const char* gen_str,
                                              double theta, int32_t max_weight,
                                              int32_t max_terms, double coeff_tol);
ML_ESK_API int32_t ml_esk_spd_apply_depolarizing(int64_t handle, int32_t q, double p);
ML_ESK_API int32_t ml_esk_spd_apply_dephasing(int64_t handle, int32_t q, double p);
ML_ESK_API double  ml_esk_spd_expect_zero(int64_t handle);
ML_ESK_API double  ml_esk_spd_l1_norm(int64_t handle);
ML_ESK_API double  ml_esk_spd_trunc_bound(int64_t handle);
ML_ESK_API int64_t ml_esk_spd_term_count(int64_t handle);
/** 2D TFIM Trotter quench via SPD; writes f64[0]=expectation, f64[1]=trunc_bound, i64[0]=final_terms. */
ML_ESK_API int32_t ml_esk_spd_tfim_2d_quench(int32_t rows, int32_t cols,
                                             double J, double h, double dt,
                                             int32_t steps, double depol_p,
                                             int32_t obs_qubit, int32_t max_weight,
                                             int32_t max_terms, double coeff_tol);

/* =========================================================================
 * 6. K2 — Tensor Networks (MPS, CA-MPS, DMRG, TDVP, iPEPS, QTCI, MPDO, Planner)
 * ========================================================================= */

ML_ESK_API int64_t ml_esk_mps_create(int32_t num_qubits, int32_t max_bond_dim, double svd_cutoff);
ML_ESK_API void    ml_esk_mps_destroy(int64_t handle);
ML_ESK_API int32_t ml_esk_mps_num_qubits(int64_t handle);
ML_ESK_API int32_t ml_esk_mps_max_bond_dim(int64_t handle);

ML_ESK_API int64_t ml_esk_ca_mps_create(int32_t num_qubits, int32_t max_bond_dim);
ML_ESK_API void    ml_esk_ca_mps_destroy(int64_t handle);
ML_ESK_API int32_t ml_esk_ca_mps_h(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_ca_mps_s(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_ca_mps_cnot(int64_t handle, int32_t ctrl, int32_t targ);
ML_ESK_API int32_t ml_esk_ca_mps_cz(int64_t handle, int32_t a, int32_t b);
ML_ESK_API int32_t ml_esk_ca_mps_rx(int64_t handle, int32_t q, double theta);
ML_ESK_API int32_t ml_esk_ca_mps_ry(int64_t handle, int32_t q, double theta);
ML_ESK_API int32_t ml_esk_ca_mps_rz(int64_t handle, int32_t q, double theta);
ML_ESK_API int32_t ml_esk_ca_mps_t(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_ca_mps_bond_dim(int64_t handle);
ML_ESK_API double  ml_esk_ca_mps_norm(int64_t handle);
ML_ESK_API double  ml_esk_ca_mps_prob_z(int64_t handle, int32_t q);

ML_ESK_API double  ml_esk_dmrg_tfim_energy(int32_t num_sites, double g,
                                           int32_t max_bond_dim, int32_t num_sweeps);
ML_ESK_API double  ml_esk_dmrg_heisenberg_energy(int32_t num_sites, double J, double Delta,
                                                 double h, int32_t max_bond_dim, int32_t num_sweeps);

ML_ESK_API int64_t ml_esk_tdvp_create_heisenberg(int32_t num_sites, double J, double Delta,
                                                 double h, int32_t init_chi, int32_t max_chi,
                                                 double dt, int32_t imag_time,
                                                 double adaptive_target_entropy);
ML_ESK_API int64_t ml_esk_tdvp_create_tfim(int32_t num_sites, double J, double h,
                                           int32_t init_chi, int32_t max_chi,
                                           double dt, int32_t imag_time,
                                           double adaptive_target_entropy);
ML_ESK_API int32_t ml_esk_tdvp_step(int64_t handle);
ML_ESK_API int32_t ml_esk_tdvp_evolve_to(int64_t handle, double target_time);
ML_ESK_API double  ml_esk_tdvp_current_time(int64_t handle);
ML_ESK_API double  ml_esk_tdvp_current_energy(int64_t handle);
ML_ESK_API double  ml_esk_tdvp_current_norm(int64_t handle);
ML_ESK_API int32_t ml_esk_tdvp_current_max_bond(int64_t handle);
ML_ESK_API void    ml_esk_tdvp_destroy(int64_t handle);

/** 2D iPEPS + CTMRG on 2D TFIM; writes f64[0]=mag_z, f64[1]=mag_x, f64[2]=energy_per_site. */
ML_ESK_API int32_t ml_esk_ipeps_tfim_run(int32_t D, int32_t chi, double J, double h,
                                         double tau, int32_t su_steps, int32_t ctmrg_iters);

/** Adaptive QTCI quadrature of sin(freq*x) on [x_min, x_max];
 *  writes f64[0]=integral, f64[1]=max_pivot_err, i64[0]=eval_count. */
ML_ESK_API int32_t ml_esk_qtci_sin_quadrature(double freq, double x_min, double x_max,
                                              int32_t num_bits, int32_t max_bond_dim, double tol);

/** Cotengra-class hypergraph contraction planner on a chain of N tensors of bond dim chi;
 *  writes f64[0]=total_flops, f64[1]=naive_flops, f64[2]=slice_factor,
 *  i64[0]=num_steps, i64[1]=num_sliced, i64[2]=peak_bytes. */
ML_ESK_API int32_t ml_esk_tn_plan_chain(int32_t num_tensors, int32_t bond_dim,
                                        int64_t memory_limit_bytes, int64_t seed);

/* =========================================================================
 * 7. K3 — Open Systems (Lindblad, HEOM, TEMPO), GRAPE Pulse Control & Metrology
 * ========================================================================= */

/** Single-qubit amplitude-damping Lindblad evolution from |1><1|;
 *  writes f64[0]=rho_00, f64[1]=rho_11, f64[2]=trace. */
ML_ESK_API int32_t ml_esk_lindblad_qubit_decay(double omega, double gamma,
                                               double dt, int32_t steps);

/** Single-qubit Drude-Lorentz HEOM evolution from |+><+|;
 *  writes f64[0]=rho_00, f64[1]=rho_11, f64[2]=coherence_abs. */
ML_ESK_API int32_t ml_esk_heom_qubit_evolve(double omega, double c_re, double c_im,
                                            double gamma, int32_t tier_depth,
                                            double dt, int32_t steps);

/** TEMPO spin-boson process-tensor evolution from |0><0|;
 *  writes f64[0]=rho_00, f64[1]=rho_11, f64[2]=sz_expect. */
ML_ESK_API int32_t ml_esk_tempo_spin_boson(double eps, double delta, double alpha,
                                           double w_c, double beta, double dt,
                                           int32_t steps, int32_t memory_steps);

/** GRAPE analytic adjoint optimization for a 1-qubit X gate;
 *  writes f64[0]=final_fidelity, f64[1]=grad_norm, i64[0]=iterations_used. */
ML_ESK_API int32_t ml_esk_grape_1q_x_gate(int32_t n_slices, double dt,
                                          int32_t max_iters, double lr, double target_fidelity);

/** Exact SLD QFI for a 1-qubit state cos(theta/2)|0> + sin(theta/2)|1> under Z/2;
 *  writes f64[0]=qfi, f64[1]=qcrb_single_shot. */
ML_ESK_API int32_t ml_esk_qfi_qubit_z(double theta);

/** NV-center diamond magnetometry sensitivity;
 *  writes f64[0]=dc_ramsey_t_per_rt_hz, f64[1]=ac_cpmg_t_per_rt_hz,
 *  f64[2]=optimal_tau_dc_s, f64[3]=optimal_tau_ac_s. */
ML_ESK_API int32_t ml_esk_nv_magnetometry(double t2_star_s, double t2_echo_s,
                                          double contrast, double photons_per_shot,
                                          double overhead_s, int32_t num_nv);

/* =========================================================================
 * 8. K4 — Clifford Stabilizer, qLDPC Decoders (BP-OSD/BP-LSD/Relay-BP), MWPM & Cultivation
 * ========================================================================= */

ML_ESK_API int64_t ml_esk_clifford_create(int32_t num_qubits);
ML_ESK_API void    ml_esk_clifford_destroy(int64_t handle);
ML_ESK_API int32_t ml_esk_clifford_h(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_clifford_s(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_clifford_cnot(int64_t handle, int32_t ctrl, int32_t targ);
ML_ESK_API int32_t ml_esk_clifford_cz(int64_t handle, int32_t a, int32_t b);
ML_ESK_API int32_t ml_esk_clifford_measure(int64_t handle, int32_t q, int64_t seed);

/** Decode single-bit or multi-bit error on Steane [[7,1,3]] or Bivariate-Bicycle [[72,12,6]]
 *  code using decoder_kind (0=BP, 1=BP-OSD0, 2=BP-OSD-CS, 3=BP-LSD, 4=Relay-BP, 6=QGT-Geom).
 *  error_bit_idx < 0 injects zero error; writes i64[0]=converged, i64[1]=weight,
 *  i64[2]=bp_iters_used, i64[3]=exact_match, f64[0]=log_likelihood_cost. */
ML_ESK_API int32_t ml_esk_qldpc_decode_code(int32_t code_id, int32_t decoder_kind,
                                            int32_t error_bit_idx, double phys_p,
                                            int32_t max_bp_iters, int64_t seed);

/** Erasure-aware peeling+GE decoding on Steane [[7,1,3]] with erasure mask bitfield;
 *  writes i64[0]=converged, i64[1]=weight, i64[2]=exact_match. */
ML_ESK_API int32_t ml_esk_qldpc_decode_erasure_steane(int32_t error_mask, int32_t erasure_mask);

/** Magic State Cultivation estimator;
 *  writes f64[0]=survival_prob, f64[1]=logical_t_infidelity,
 *  f64[2]=qubit_cycles_per_t, f64[3]=factory_15to1_cycles, f64[4]=spacetime_speedup. */
ML_ESK_API int32_t ml_esk_magic_state_cultivation(int32_t d_cultivate, double physical_p,
                                                  int32_t mc_trials, int64_t seed);

/** Exact MWPM / Sparse-Blossom decode on a repetition-code detector chain of distance d;
 *  use_sparse=1 uses sparse blossom; writes i64[0]=decoded_observable, f64[0]=matching_weight. */
ML_ESK_API int32_t ml_esk_mwpm_decode_rep_chain(int32_t distance, int32_t defect_a,
                                                int32_t defect_b, double p_err,
                                                int32_t use_sparse);

/* =========================================================================
 * 9. K5 — Circuit IR (OpenQASM 3, QIR, ZX, Gridsynth, SABRE, QCEC, QRE/Crypto)
 * ========================================================================= */

ML_ESK_API int64_t ml_esk_ir_create(int32_t num_qubits, int32_t num_cbits);
ML_ESK_API int64_t ml_esk_ir_parse_qasm3(const char* qasm_src);
ML_ESK_API void    ml_esk_ir_destroy(int64_t handle);
ML_ESK_API int32_t ml_esk_ir_num_qubits(int64_t handle);
ML_ESK_API int32_t ml_esk_ir_num_ops(int64_t handle);
ML_ESK_API int32_t ml_esk_ir_append_gate(int64_t handle, int32_t kind,
                                         int32_t q0, int32_t q1, int32_t q2, double angle);
/** Emit OpenQASM 3.0 / QIR LLVM IR into caller buffer; returns byte length or -1. */
ML_ESK_API int32_t ml_esk_ir_emit_qasm3(int64_t handle, char* buf, int64_t buf_size);
ML_ESK_API int32_t ml_esk_ir_emit_qir(int64_t handle, const char* entry_name,
                                      char* buf, int64_t buf_size);
/** Execute circuit IR on a K0 nd_state handle; returns 0 on success. */
ML_ESK_API int32_t ml_esk_ir_execute_k0(int64_t ir_handle, int64_t nd_handle, int64_t seed);
/** Optimize circuit IR with ZX / phase-poly pass; returns new IR handle and writes
 *  i64[0]=ops_before, i64[1]=ops_after, i64[2]=t_before, i64[3]=t_after, i64[4]=cancellations. */
ML_ESK_API int64_t ml_esk_ir_optimize_zx(int64_t handle);
/** Gridsynth-class Rz(theta) -> Clifford+T synthesis into target circuit;
 *  writes i64[0]=t_count, i64[1]=h_count, f64[0]=synthesis_error. */
ML_ESK_API int32_t ml_esk_ir_synthesize_rz(double theta, double eps,
                                           int64_t append_ir_handle, int32_t target_qubit);
/** SABRE hardware routing on a linear coupling chain; returns routed IR handle and writes
 *  i64[0]=swaps_inserted, i64[1]=cx_depth_after, f64[0]=added_error_overhead. */
ML_ESK_API int64_t ml_esk_ir_route_sabre_line(int64_t handle, int32_t num_phys_qubits,
                                              double two_qubit_err_rate);
/** Formal circuit equivalence check (QCEC);
 *  writes i64[0]=equivalent (0/1), f64[0]=process_fidelity. */
ML_ESK_API int32_t ml_esk_ir_check_equivalence(int64_t handle_a, int64_t handle_b, double tol);
/** FTQC resource estimation; writes i64[0]=logical_qubits, i64[1]=t_count, i64[2]=code_distance,
 *  i64[3]=phys_surface_15to1, i64[4]=phys_cultivation, i64[5]=phys_qldpc,
 *  f64[0]=runtime_sec_surface, f64[1]=runtime_sec_cultivation. */
ML_ESK_API int32_t ml_esk_qre_estimate(int64_t handle, double phys_err,
                                       double cycle_us, double target_algo_err);
/** Cryptanalysis resource estimate (target: 0=SHOR_RSA..5=BKZ_CORE_SVP);
 *  writes i64[0]=logical_qubits, f64[0]=log2_t_gates, f64[1]=phys_qubits_1e3,
 *  f64[2]=runtime_hours_1e3, f64[3]=post_quantum_bits. */
ML_ESK_API int32_t ml_esk_cryptanalysis_estimate(int32_t target, int32_t param_bits,
                                                 double maxdepth_log2);

/* =========================================================================
 * 10. K6 — Post-Quantum Cryptography Suite & Bell-Certified QRNG
 * ========================================================================= */

ML_ESK_API int32_t ml_esk_qrng_bytes(uint8_t* buf, int64_t size);
ML_ESK_API int64_t ml_esk_qrng_u64(void);
/** Populates i64[0]=capabilities, i64[1]=requests, i64[2]=bell_passed, f64[0]=avg_chsh. */
ML_ESK_API int32_t ml_esk_qrng_status(void);
ML_ESK_API double  ml_esk_bell_chsh(int32_t num_trials);
/** EAT finite-size DI-QRNG certification; writes i64[0]=bell_violated,
 *  f64[0]=asymptotic_rate, f64[1]=finite_size_penalty, f64[2]=certified_min_entropy,
 *  f64[3]=extractable_bits. */
ML_ESK_API int32_t ml_esk_eat_diqrng_certify(double chsh_s, int64_t num_rounds,
                                             double eps_smooth, double eps_ea);
/** FIPS 203 ML-KEM roundtrip/ops (level: 512, 768, 1024). */
ML_ESK_API int32_t ml_esk_mlkem_roundtrip_check(int32_t level);
/** FIPS 204 ML-DSA (44/65/87), FIPS 205 SLH-DSA (0/1/2), FIPS 206 FN-DSA (512/1024),
 *  HQC (128/192/256) verified roundtrip checks returning 1 on valid verify/match, 0 on fail, <0 on err. */
ML_ESK_API int32_t ml_esk_mldsa_roundtrip(int32_t level, const char* msg);
ML_ESK_API int32_t ml_esk_slhdsa_roundtrip(int32_t level, const char* msg);
ML_ESK_API int32_t ml_esk_fndsa_roundtrip(int32_t level, const char* msg);
ML_ESK_API int32_t ml_esk_hqc_roundtrip(int32_t level);

/* =========================================================================
 * 11. D2–D10 Frontier Domains & Quantum Annealing
 * ========================================================================= */

/* D2: Chip/Fab TCAD & Multi-Modality Hardware */
ML_ESK_API int32_t ml_esk_tcad_transmon(double e_j_ghz, double e_c_ghz, double n_g, int32_t n_cut);
ML_ESK_API int32_t ml_esk_tcad_fluxonium(double e_j_ghz, double e_c_ghz, double e_l_ghz,
                                         double phi_ext_rad, int32_t n_fock);
ML_ESK_API int32_t ml_esk_tcad_pyepr(double e_j_ghz, double f_q_ghz, double f_r_ghz,
                                     double p_q, double p_r, double g_mhz, double kappa_mhz);
ML_ESK_API int32_t ml_esk_tcad_tls_t1(double f_01_ghz, double p_ms, double tan_ms,
                                      double p_ma, double tan_ma, double p_sa, double tan_sa,
                                      double p_bulk, double tan_bulk, double purcell_t1_us);
ML_ESK_API int32_t ml_esk_tcad_fab_yield(int32_t num_qubits, double target_f_ghz, double anharm_ghz,
                                         double jj_sigma_pct, double lasiq_residual_pct,
                                         int32_t mc_chips, int64_t seed);
ML_ESK_API int32_t ml_esk_tcad_sige_valley(double well_width_nm, double e_field_mv_m,
                                           double ge_interface_width_nm, int32_t mc_realizations,
                                           int64_t seed);
ML_ESK_API int32_t ml_esk_hw_rydberg(double c6_ghz_um6, double rabi_mhz,
                                     double atom_dist_um, double atom_loss_prob);
ML_ESK_API int32_t ml_esk_hw_trapped_ion(double heating_rate, double gate_time_us,
                                         double lamb_dicke_eta, double shuttling_time_us);
ML_ESK_API double  ml_esk_photonic_gkp_error(double squeezing_db, double photon_loss_prob);

/* D3: Strongly Correlated Materials, Topology & LGT */
ML_ESK_API int32_t ml_esk_dmft_hubbard(double hubbard_u, double hopping_t, double beta,
                                       int32_t n_matsubara, int32_t max_iters);
ML_ESK_API int32_t ml_esk_materials_flatband_superfluid(double mass_m, double pairing_delta,
                                                        int32_t nk_grid);
ML_ESK_API int32_t ml_esk_lgt_schwinger(int32_t num_sites, double mass,
                                        double coupling_g, double lattice_a);
ML_ESK_API int32_t ml_esk_lgt_sun_plaquette(int32_t gauge_n, double coupling_g);
ML_ESK_API int32_t ml_esk_qwz_chern(double m, int32_t grid_n);
ML_ESK_API int32_t ml_esk_ssh_winding(double t1, double t2, int32_t grid_n);
ML_ESK_API int32_t ml_esk_kitaev_z2(double t, double mu, double delta);
ML_ESK_API int32_t ml_esk_kane_mele_z2(double t, double lambda_so, double lambda_r,
                                       double lambda_v, int32_t grid_n);
ML_ESK_API int32_t ml_esk_bhz_z2(double A, double B, double M, int32_t grid_n);
ML_ESK_API int32_t ml_esk_hofstadter_chern(double t, int32_t p, int32_t q,
                                           int32_t n_occ, int32_t grid_n);
ML_ESK_API int32_t ml_esk_qwz_curvature_at(double m, double kx, double ky);
ML_ESK_API int32_t ml_esk_haldane_curvature_at(double t1, double t2, double phi,
                                               double m_stagger, double kx, double ky);

/* D4: Quantum Chemistry, Fermion Maps & VQE */
ML_ESK_API int64_t ml_esk_vqe_h2_create(double bond_distance);
ML_ESK_API int64_t ml_esk_vqe_lih_create(double bond_distance);
ML_ESK_API int64_t ml_esk_vqe_h2o_create(void);
ML_ESK_API int64_t ml_esk_vqe_pauli_create(int32_t num_qubits, int32_t num_terms,
                                           double nuclear_repulsion, int64_t hf_reference);
ML_ESK_API int32_t ml_esk_vqe_pauli_add_term(int64_t ham_handle, double coeff,
                                             const char* pauli_str, int32_t term_idx);
ML_ESK_API void    ml_esk_vqe_hamiltonian_destroy(int64_t ham_handle);
ML_ESK_API int32_t ml_esk_vqe_hamiltonian_num_qubits(int64_t ham_handle);
ML_ESK_API double  ml_esk_vqe_exact_energy(int64_t ham_handle);
ML_ESK_API double  ml_esk_vqe_optimize(int64_t ham_handle, int32_t iterations);
ML_ESK_API double  ml_esk_vqe_energy(int64_t ham_handle, const double* params, int32_t n_params);
/** Tapered Z2 reduction demo on 4-spin-orbital H2 Hamiltonian;
 *  writes i64[0]=orig_qubits, i64[1]=tapered_qubits, i64[2]=num_removed, i64[3]=tapered_mask. */
ML_ESK_API int32_t ml_esk_fermion_taper_z2_h2(double bond_distance, int32_t map_kind);
/** SQD & SKQD on H2 Pauli Hamiltonian; writes f64[0]=ground_energy, f64[1]=first_excited,
 *  i64[0]=subspace_dim, i64[1]=recovered_configs. */
ML_ESK_API int32_t ml_esk_chem_sqd_h2(double bond_distance);
ML_ESK_API double  ml_esk_chem_skqd_h2(double bond_distance, int32_t krylov_dim);
/** ADAPT-VQE commutator gradient operator selection on H2;
 *  writes i64[0]=best_pool_idx, i64[1]=pruned_ops, i64[2]=converged, f64[0]=max_abs_grad. */
ML_ESK_API int32_t ml_esk_chem_adapt_select_h2(double bond_distance, double grad_tol);
/** Vibronic Holstein-Peierls dimer dynamics;
 *  writes f64[0]=final_donor_pop, f64[1]=final_acceptor_pop, f64[2]=mean_phonon_number. */
ML_ESK_API int32_t ml_esk_chem_vibronic_holstein(double delta_e, double v_couple,
                                                 double omega_vib, double huang_rhys_g,
                                                 int32_t n_vib_levels, double t_end, int32_t steps);

/* D8: SciML, QSP/QSVT, Quantum PDE, IQAE, Shadows & GST */
ML_ESK_API int32_t ml_esk_qsp_eval_wx(double x, const double* phases, int32_t degree);
ML_ESK_API int32_t ml_esk_pde_carleman_burgers(double u0, double nu, double alpha,
                                               double t_end, int32_t carleman_order);
ML_ESK_API int32_t ml_esk_pde_schrodingerisation_heat(int32_t nx, double diff_D, double t_end);
ML_ESK_API int32_t ml_esk_iqae_estimate(double true_prob_a, double eps_target,
                                        double alpha_conf, int64_t seed);
ML_ESK_API double  ml_esk_shadows_predict_z0(int64_t state_handle, int32_t num_snapshots,
                                             int32_t num_groups, int64_t seed);
ML_ESK_API int32_t ml_esk_gst_reconstruct_1q_x(double depol_noise);

/* D10: Networking / QKD, HEP & Quantum Biology */
ML_ESK_API int32_t ml_esk_net_repeater(double total_distance_km, int32_t num_segments,
                                       double fiber_att_db_per_km, double init_bell_fidelity,
                                       int32_t use_bbpssw, double source_rate_hz);
ML_ESK_API int32_t ml_esk_net_qkd_rates(double distance_km, double fiber_att_db_per_km,
                                        double qber, double dark_count_prob);
ML_ESK_API int32_t ml_esk_hep_neutrino(int32_t num_neutrinos, double omega_vac,
                                       double mu_coupling, double t_end, int32_t steps);
ML_ESK_API int32_t ml_esk_hep_syk_otoc(int32_t num_qubits, double coupling_j,
                                       double t_end, int32_t steps, int64_t seed);
ML_ESK_API int32_t ml_esk_bio_fmo_7site(double dephasing_rate, double sink_rate,
                                        double t_end_ps, int32_t steps);
ML_ESK_API int32_t ml_esk_bio_quantum_battery(int32_t num_cells, double omega_0, double drive_g);

/* Quantum Annealing v2 */
ML_ESK_API int32_t ml_esk_anneal_ising_chain(int32_t num_qubits, double h_field, double J_coupling,
                                             double total_time, int32_t num_steps,
                                             int32_t num_samples, int64_t seed);

/* D11: Quantum ML Substrate & TT-LoRA */
ML_ESK_API int32_t ml_esk_ml_diagnose_trainability(int32_t num_qubits, int32_t depth,
                                                   int32_t num_samples, int64_t seed);
ML_ESK_API int32_t ml_esk_ml_tt_lora_compress_demo(int32_t d_out, int32_t d_in, int32_t rank);
ML_ESK_API int32_t ml_esk_ml_born_sample_stats(int32_t num_bits, int32_t bond_dim,
                                               int32_t num_shots, int64_t seed);
ML_ESK_API int32_t ml_esk_ml_qbm_free_energy_chain(int32_t num_qubits, double beta,
                                                   double h_z, double h_x, double j_zz);

/* =========================================================================
 * 12. Forward + Reverse-Mode VJP & Eshkol AD_NODE_CUSTOM Compatibility
 * ========================================================================= */

/** Exact callback signature matching Eshkol's eshkol_custom_vjp_t::backward. */
typedef void (*ml_esk_custom_vjp_backward_fn_t)(void* ctx, double upstream,
                                                double* out_grads, int n);

/** Differentiable circuit tape lifecycle for ml_esk_vjp_circuit. */
ML_ESK_API int64_t ml_esk_diff_circuit_create(int32_t num_qubits);
ML_ESK_API void    ml_esk_diff_circuit_destroy(int64_t handle);
ML_ESK_API int32_t ml_esk_diff_circuit_num_params(int64_t handle);
ML_ESK_API int32_t ml_esk_diff_circuit_h(int64_t handle, int32_t q);
ML_ESK_API int32_t ml_esk_diff_circuit_cnot(int64_t handle, int32_t ctrl, int32_t targ);
ML_ESK_API int32_t ml_esk_diff_circuit_rx(int64_t handle, int32_t q, double theta);
ML_ESK_API int32_t ml_esk_diff_circuit_ry(int64_t handle, int32_t q, double theta);
ML_ESK_API int32_t ml_esk_diff_circuit_rz(int64_t handle, int32_t q, double theta);

/**
 * @brief Forward + exact reverse-mode adjoint VJP for a parameterized circuit.
 *
 * Updates the circuit's `n_params` angles to `params`, evaluates
 * y = <psi(params)| O_{obs_pauli, obs_qubit} |psi(params)> (obs_pauli: 0=Z, 1=X, 2=Y),
 * and writes `grad_out[k] = upstream_cotangent * dy/dparams[k]` using Moonlab's
 * O(1)-pass reverse-mode adjoint engine (zero finite differences).
 */
ML_ESK_API int32_t ml_esk_vjp_circuit(int64_t diff_circuit_handle,
                                      const double* params, int32_t n_params,
                                      int32_t obs_pauli, int32_t obs_qubit,
                                      double upstream_cotangent,
                                      double* out_value,
                                      double* out_grad);

/**
 * @brief Forward + exact reverse-mode VJP for a VQE Hamiltonian on the
 *        1-layer hardware-efficient ansatz (2 * num_qubits parameters).
 *
 * Writes `*out_energy = E(params)` and `out_grad[k] = upstream_cotangent * dE/dparams[k]`
 * via `moonlab_vqe_gradient` (exact adjoint / analytic parameter-shift).
 */
ML_ESK_API int32_t ml_esk_vjp_vqe(int64_t ham_handle,
                                  const double* params, int32_t n_params,
                                  double upstream_cotangent,
                                  double* out_energy,
                                  double* out_grad);

/**
 * @brief Forward + exact batched adjoint VJP for Moonlab's data-reuploading QNN.
 *
 * Computes `out_expectations[batch * n_qubits]`, `out_grad_inputs[batch * n_qubits]`,
 * and `out_grad_params[depth * n_qubits * 2]` in a single batched adjoint pass.
 */
ML_ESK_API int32_t ml_esk_vjp_qnn(int32_t batch_size, int32_t num_qubits, int32_t depth,
                                  const double* inputs, const double* params,
                                  const double* upstream_grad_out,
                                  double* out_expectations,
                                  double* out_grad_inputs,
                                  double* out_grad_params);

/**
 * @brief Scratchpad-backed scalar VJP helpers for Scheme callers without raw C buffers.
 *
 * Staging buffer holds up to 1024 parameters; after calling `_vjp_*_staged`, read
 * primal value from `ml_esk_result_get_f64(0)` and gradient k from
 * `ml_esk_vjp_grad_get(k)`.
 */
ML_ESK_API int32_t ml_esk_vjp_param_reset(int32_t n_params);
ML_ESK_API int32_t ml_esk_vjp_param_set(int32_t idx, double val);
ML_ESK_API double  ml_esk_vjp_grad_get(int32_t idx);
ML_ESK_API int32_t ml_esk_vjp_circuit_staged(int64_t diff_circuit_handle,
                                             int32_t obs_pauli, int32_t obs_qubit,
                                             double upstream_cotangent);
ML_ESK_API int32_t ml_esk_vjp_vqe_staged(int64_t ham_handle, double upstream_cotangent);
ML_ESK_API int32_t ml_esk_vjp_qnn_staged(int32_t num_qubits, int32_t depth,
                                         double x0, double upstream_cotangent);
ML_ESK_API double  ml_esk_vqe_energy_staged(int64_t ham_handle);
ML_ESK_API int32_t ml_esk_qsp_eval_wx_staged(double x, int32_t degree);

/**
 * @brief Direct Eshkol AD_NODE_CUSTOM-compatible VJP backward callback for VQE.
 *
 * `ctx` points to `ml_esk_vqe_ad_ctx_t`. Populates unscaled local partials
 * `out_grads[i] = dE/dtheta_i` per Eshkol's `eshkol_custom_vjp_t` contract.
 */
typedef struct ml_esk_vqe_ad_ctx {
    int64_t ham_handle;
    int32_t num_params;
    const double* params;
} ml_esk_vqe_ad_ctx_t;

ML_ESK_API void ml_esk_vjp_vqe_ad_callback(void* raw_ctx, double upstream,
                                           double* out_grads, int n);

/** Compute VQE Fubini-Study QGT / natural gradient via staging buffer:
 *  natural gradient direction lands in ml_esk_vjp_grad_get(k). */
ML_ESK_API int32_t ml_esk_vqe_natural_grad_staged(int64_t ham_handle, double regularization);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* MOONLAB_ESHKOL_H */
