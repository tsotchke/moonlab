# Frontier Algorithms, Chemistry, Materials, SciML, QML, MBL, and Core Solvers — API Reference

Moonlab organizes its algorithm suites across production Tier-1 state-vector and resource-estimation engines in [`src/algorithms/mbl/mbl.h`](../../src/algorithms/mbl/mbl.h), [`src/algorithms/diff/differentiable.h`](../../src/algorithms/diff/differentiable.h), [`src/algorithms/shor_ecdlp/shor_ecdlp.h`](../../src/algorithms/shor_ecdlp/shor_ecdlp.h), [`src/algorithms/chemistry/chemistry.h`](../../src/algorithms/chemistry/chemistry.h), [`src/algorithms/h2_sto3g.h`](../../src/algorithms/h2_sto3g.h), [`src/algorithms/grover.h`](../../src/algorithms/grover.h), [`src/algorithms/grover_optimizer.h`](../../src/algorithms/grover_optimizer.h), [`src/algorithms/qaoa.h`](../../src/algorithms/qaoa.h), [`src/algorithms/qpe.h`](../../src/algorithms/qpe.h), [`src/algorithms/quantum_annealing.h`](../../src/algorithms/quantum_annealing.h), [`src/algorithms/bell_tests.h`](../../src/algorithms/bell_tests.h), and [`src/algorithms/quantum_rng.h`](../../src/algorithms/quantum_rng.h), alongside v1.4.0 Tier-2 prototype modules in [`src/algorithms/dynamics/open_systems.h`](../../src/algorithms/dynamics/open_systems.h), [`src/algorithms/chemistry/chemistry_frontier.h`](../../src/algorithms/chemistry/chemistry_frontier.h), [`src/algorithms/chemistry/fermion_maps.h`](../../src/algorithms/chemistry/fermion_maps.h), [`src/algorithms/materials/materials_frontier.h`](../../src/algorithms/materials/materials_frontier.h), [`src/algorithms/sciml/qsp_pde_verify.h`](../../src/algorithms/sciml/qsp_pde_verify.h), and [`src/algorithms/ml/quantum_ml_substrate.h`](../../src/algorithms/ml/quantum_ml_substrate.h).

## Engineering Tiers and Verified 33115942 Limitations

Every module below is documented strictly against its checked-in implementation and `MOONLAB_API` export declarations in [`src/applications/moonlab_api.h`](../../src/applications/moonlab_api.h) so downstream callers can distinguish production-ready APIs from v1.4.0 prototype implementations and symbol-visibility gaps.

| Header / Implementation | Engineering Tier | `MOONLAB_API` Status | Honest Scope and Verified Limitations |
|---|---|---|---|
| `src/algorithms/mbl/mbl.h` | Tier 1 | All functions tagged `MOONLAB_API` | Exact diagonalization (LAPACK) and Krylov evolution for disordered XXZ chains; practical for small chain lengths ($L \lesssim 16\text{--}20$). |
| `src/algorithms/shor_ecdlp/shor_ecdlp.h` | Tier 1 | All functions tagged `MOONLAB_API` | Logical and planar surface-code FTQC resource estimator (`secp256k1`, P-256, Curve25519). |
| `src/algorithms/diff/differentiable.h` | Tier 1 | All functions tagged `MOONLAB_API` | Reverse-mode adjoint automatic differentiation on dense statevectors, capped at 63 qubits (`moonlab_diff_circuit_create`). |
| `src/algorithms/chemistry/chemistry.h` | Tier 1 | All functions tagged `MOONLAB_API` | Jordan-Wigner transformation, UCCSD ansatz, Hartree-Fock reference preparation, and built-in `H2`, `LiH`, `H2O` molecular builders. |
| `src/algorithms/h2_sto3g.h` | Tier 1 | Tagged `MOONLAB_API` | Smooth C-infinity STO-3G H2 Pauli coefficients for geometry differentiation. |
| `src/algorithms/grover.h`, `grover_optimizer.h`, `qaoa.h`, `qpe.h`, `quantum_annealing.h`, `bell_tests.h`, `quantum_rng.h` | Tier 1 | Tagged `MOONLAB_API` (note `grover_optimizer.h` only tags `grover_quantum_counting`, and `bell_tests.h` leaves `create_bell_state_*`, `measure_correlation`, `bell_theoretical_chsh`, `bell_monitor_*` untagged) | Core state-vector algorithms; `quantum_rng.h` is simulation-backed (not physical hardware QRNG). |
| `src/algorithms/chemistry/fermion_maps.h` | Tier 1/2 Hybrid | **NONE** (no `MOONLAB_API`) | Jordan-Wigner, Parity, and Bravyi-Kitaev transforms are exact; `moonlab_fermion_taper_z2` detects single-qubit diagonal Z symmetries only (not full GF(2) Clifford nullspace tapering), and `moonlab_eri_thc_compress` uses SVD/interpolative compression rather than full ISDF. |
| `src/algorithms/dynamics/open_systems.h` | **Tier 2 Prototype** | **NONE** (no `MOONLAB_API`) | Dense $O(d^3)$ scalar triple-loop `mat_mul` and Jacobi diagonalization (no BLAS/LAPACK or GPU); fixed-step RK4 Lindblad; single-exponential 1-mode HEOM; dense $4^K$ 2-level TEMPO capped at `memory_steps <= 6` (not MPS/MPO TEMPO). |
| `src/algorithms/chemistry/chemistry_frontier.h` | **Tier 2 Prototype** | **NONE** (no `MOONLAB_API`) | `moonlab_chem_skqd_solve` runs classical Lanczos Krylov rather than sampled quantum-circuit Krylov; `moonlab_chem_aimd_nuclear_force` computes central finite differences over a 1D bond-length callback rather than analytic nuclear gradients. |
| `src/algorithms/materials/materials_frontier.h` | **Tier 2 Prototype** | **NONE** (no `MOONLAB_API`) | `moonlab_dmft_hubbard_bethe` implements a 1-band Bethe-lattice IPT solver (no multi-orbital CT-HYB/DMRG); `moonlab_materials_flatband_superfluid` evaluates the 2-band QWZ model rather than arbitrary Wannier90 flat bands; `moonlab_lgt_schwinger_exact` and `moonlab_lgt_sun_plaquette` are small-site dense exact solvers. |
| `src/algorithms/sciml/qsp_pde_verify.h` | **Tier 2 Prototype** | **NONE** (no `MOONLAB_API`) | Evaluation-only QSP/QSVT requiring user-supplied phase angles (no phase-factor synthesis); small-dim dense Burgers Carleman ODE and 1D Heat Schrodingerisation; oracle-free binomial IQAE; 16-qubit max shadow sample buffer; known-unitary 1-qubit linear-inversion GST. |
| `src/algorithms/ml/quantum_ml_substrate.h` | **Tier 2 Prototype** | **All functions tagged `MOONLAB_API`** | Reverse-mode QNN adjoint (`moonlab_ml_qnn_forward_backward_batch`) and MPS Born sampler (`moonlab_ml_born_sample`) run genuine kernels at small sizes; `moonlab_ml_tt_lora_compress` and `moonlab_ml_tt_lora_forward_backward` operate on a plain factored matrix rather than a multi-core Tensor-Train; `moonlab_ml_qbm_free_energy` performs dense exact diagonalization. |

---

## 1. Open-System Dynamics, Optimal Control, and Metrology (`src/algorithms/dynamics/open_systems.h`)

The Tier-2 prototype header [`src/algorithms/dynamics/open_systems.h`](../../src/algorithms/dynamics/open_systems.h) (guarded by `MOONLAB_OPEN_SYSTEMS_H`, without `MOONLAB_API`) exposes Lindblad master equation evolution via `moonlab_lindblad_evolve`, Monte Carlo wave-function trajectories via `moonlab_mcwf_evolve`, single-mode Drude-Lorentz HEOM via `moonlab_heom_evolve`, finite-memory spin-boson TEMPO via `moonlab_tempo_spin_boson`, GRAPE and Krotov pulse optimization via `moonlab_grape_optimize`, `moonlab_grape_eval_grad`, and `moonlab_krotov_optimize`, and metrology estimators via `moonlab_qfi_density_matrix`, `moonlab_spin_squeezing_wineland`, and `moonlab_nv_magnetometry_ramsey`. Internally, [`src/algorithms/dynamics/open_systems.c`](../../src/algorithms/dynamics/open_systems.c) relies on dense scalar triple loops and Jacobi eigensolvers rather than BLAS/LAPACK or MPS/MPO TEMPO, which restricts practical dimensions to small Hilbert spaces and short memory lengths.

```c
#define MOONLAB_OPEN_SYSTEMS_H

typedef struct moonlab_grape_result {
    double final_fidelity;
    size_t iterations_used;
    double grad_norm;
} moonlab_grape_result_t;

typedef struct moonlab_nv_sensitivity {
    double dc_ramsey_t_per_rt_hz;
    double ac_cpmg_t_per_rt_hz;
    double optimal_tau_dc_s;
    double optimal_tau_ac_s;
} moonlab_nv_sensitivity_t;

int moonlab_lindblad_evolve(size_t dim, const double _Complex* H,
                            const double _Complex* const* collapse_ops, size_t num_collapse,
                            const double _Complex* rho_init, double dt, size_t num_steps,
                            double _Complex* rho_out);
int moonlab_mcwf_evolve(size_t dim, const double _Complex* H,
                        const double _Complex* const* collapse_ops, size_t num_collapse,
                        const double _Complex* psi_init, double dt, size_t num_steps,
                        size_t num_trajectories, uint64_t seed, double _Complex* rho_avg_out);
int moonlab_heom_evolve(size_t dim, const double _Complex* H_sys, const double _Complex* Q_couple,
                        double c_re, double c_im, double gamma, size_t tier_depth,
                        const double _Complex* rho_init, double dt, size_t num_steps,
                        double _Complex* rho_out);
int moonlab_tempo_spin_boson(double eps, double delta, double alpha, double w_c, double beta,
                             double dt, size_t num_steps, size_t memory_steps,
                             const double _Complex rho_init[4], double _Complex rho_out[4]);
int moonlab_grape_optimize(size_t dim, const double _Complex* H_drift,
                           const double _Complex* const* H_ctrl, size_t num_controls,
                           const double _Complex* U_target, size_t n_slices, double dt,
                           size_t max_iters, double lr, double target_fidelity,
                           double* u_inout, moonlab_grape_result_t* out_res);
int moonlab_grape_eval_grad(size_t dim, const double _Complex* H_drift,
                            const double _Complex* const* H_ctrl, size_t num_controls,
                            const double _Complex* U_target, size_t n_slices, double dt,
                            const double* u, double* out_fidelity, double* out_grad);
int moonlab_krotov_optimize(size_t dim, const double _Complex* H_drift,
                            const double _Complex* const* H_ctrl, size_t num_controls,
                            const double _Complex* psi_init, const double _Complex* psi_target,
                            size_t n_slices, double dt, size_t max_iters, double lambda_a,
                            double* u_inout, double* out_fidelity);
int moonlab_qfi_density_matrix(size_t dim, const double _Complex* rho,
                               const double _Complex* generator,
                               double* out_qfi, double* out_qcrb_single_shot);
double moonlab_spin_squeezing_wineland(size_t num_spins, double mean_j_norm, double min_var_j_perp);
int moonlab_nv_magnetometry_ramsey(double t2_star_s, double t2_echo_s, double contrast,
                                   double photons_per_shot, double overhead_s, size_t num_nv,
                                   moonlab_nv_sensitivity_t* out);
```

| Symbol | Kind | Tier / Notes |
|---|---|---|
| `MOONLAB_OPEN_SYSTEMS_H` | Macro | Include guard for `src/algorithms/dynamics/open_systems.h` |
| `moonlab_grape_result` (`moonlab_grape_result_t`) | Struct Tag / Typedef | Output summary for `moonlab_grape_optimize` |
| `moonlab_nv_sensitivity` (`moonlab_nv_sensitivity_t`) | Struct Tag / Typedef | DC Ramsey and AC CPMG NV-center magnetometry metrics |
| `moonlab_lindblad_evolve`, `moonlab_mcwf_evolve` | Function (untagged) | Tier-2 dense RK4 Lindblad and quantum-jump trajectory solvers |
| `moonlab_heom_evolve`, `moonlab_tempo_spin_boson` | Function (untagged) | Tier-2 1-mode HEOM and dense 2-level TEMPO (`memory_steps <= 6`) |
| `moonlab_grape_optimize`, `moonlab_grape_eval_grad`, `moonlab_krotov_optimize` | Function (untagged) | Analytic adjoint GRAPE and monotonic Krotov pulse optimizers |
| `moonlab_qfi_density_matrix`, `moonlab_spin_squeezing_wineland`, `moonlab_nv_magnetometry_ramsey` | Function (untagged) | SLD quantum Fisher information, Wineland squeezing, and NV sensitivity formula |

---

## 2. Quantum Chemistry, Fermion Maps, and Potential Surfaces

### 2.1 Frontier Chemistry and Fermion Mappings (`src/algorithms/chemistry/chemistry_frontier.h`, `src/algorithms/chemistry/fermion_maps.h`)

The header [`src/algorithms/chemistry/fermion_maps.h`](../../src/algorithms/chemistry/fermion_maps.h) (guarded by `MOONLAB_FERMION_MAPS_H`, without `MOONLAB_API`) maps molecular spatial/spin integrals into sparse Pauli sums via `moonlab_fermion_build_hamiltonian` and `moonlab_fermion_operator`, performs single-qubit Z tapering via `moonlab_fermion_taper_z2`, and provides double factorization and tensor hypercontraction via `moonlab_eri_double_factorize`, `moonlab_eri_df_free`, `moonlab_eri_thc_compress`, and `moonlab_eri_thc_free`. Note that `moonlab_fermion_taper_z2` only eliminates single-qubit diagonal Z symmetries rather than performing full Clifford nullspace tapering, and `moonlab_eri_thc_compress` uses SVD/interpolative compression rather than ISDF in [`src/algorithms/chemistry/fermion_maps.c`](../../src/algorithms/chemistry/fermion_maps.c).

The Tier-2 prototype header [`src/algorithms/chemistry/chemistry_frontier.h`](../../src/algorithms/chemistry/chemistry_frontier.h) (guarded by `MOONLAB_CHEMISTRY_FRONTIER_H`, without `MOONLAB_API`) adds FCIDUMP parsing (`moonlab_fcidump_parse`, `moonlab_fcidump_free`), sample-based diagonalization (`moonlab_chem_sqd_solve`), classical-Lanczos Krylov diagonalization (`moonlab_chem_skqd_solve`), 1D finite-difference nuclear forces (`moonlab_chem_aimd_nuclear_force`), ADAPT-VQE gradient selection (`moonlab_chem_adapt_select_operator`), and Holstein-Peierls dimer dynamics (`moonlab_chem_vibronic_holstein`).

```c
typedef enum moonlab_fermion_map {
    MOONLAB_FMAP_JORDAN_WIGNER = 0,
    MOONLAB_FMAP_PARITY = 1,
    MOONLAB_FMAP_BRAVYI_KITAEV = 2
} moonlab_fermion_map_t;

moonlab_pauli_sum_t* moonlab_fermion_build_hamiltonian(
    size_t num_spin_orbitals, double core_energy, const double* h1, const double* h2,
    moonlab_fermion_map_t map, double drop_tol);
moonlab_pauli_sum_t* moonlab_fermion_operator(
    size_t num_spin_orbitals, size_t orbital_idx, bool is_dag, moonlab_fermion_map_t map);
moonlab_pauli_sum_t* moonlab_fermion_taper_z2(
    const moonlab_pauli_sum_t* h, const int* sector_z_eigs,
    uint64_t* out_tapered_mask, size_t* out_num_removed);
int moonlab_eri_double_factorize(size_t n_orb, const double* eri_chemist, double tol, moonlab_eri_df_t* out);
void moonlab_eri_df_free(moonlab_eri_df_t* df);
int moonlab_eri_thc_compress(size_t n_orb, const double* eri_chemist, size_t target_rank, moonlab_eri_thc_t* out);
void moonlab_eri_thc_free(moonlab_eri_thc_t* thc);

moonlab_fcidump_t* moonlab_fcidump_parse(const char* fcidump_text);
void moonlab_fcidump_free(moonlab_fcidump_t* fci);
int moonlab_chem_sqd_solve(const moonlab_pauli_sum_t* H, size_t target_nelec,
                           const uint64_t* raw_bitstrings, size_t num_samples,
                           moonlab_sqd_result_t* out);
int moonlab_chem_skqd_solve(const moonlab_pauli_sum_t* H, uint64_t hf_bitstring,
                            size_t krylov_dim, double* out_ground_energy);
double moonlab_chem_aimd_nuclear_force(moonlab_pes_energy_fn_t energy_fn, void* ctx,
                                       double bond_r, double dr);
int moonlab_chem_adapt_select_operator(const moonlab_pauli_sum_t* H,
                                       const moonlab_pauli_str_t* pool_ops, size_t pool_size,
                                       const double _Complex* state_vec, double grad_tol,
                                       moonlab_adapt_select_t* out);
int moonlab_chem_vibronic_holstein(double delta_e, double v_couple, double omega_vib,
                                   double huang_rhys_g, size_t n_vib_levels,
                                   double t_end, size_t steps,
                                   moonlab_vibronic_result_t* out);
```

| Header | Symbols (`#define`, Enum/Struct Tags, Functions) |
|---|---|
| `src/algorithms/chemistry/fermion_maps.h` | `MOONLAB_FERMION_MAPS_H`, `moonlab_fermion_map`, `moonlab_fermion_map_t` (`MOONLAB_FMAP_JORDAN_WIGNER`, `MOONLAB_FMAP_PARITY`, `MOONLAB_FMAP_BRAVYI_KITAEV`), `moonlab_eri_df` (`moonlab_eri_df_t`), `moonlab_eri_thc` (`moonlab_eri_thc_t`), `moonlab_fermion_build_hamiltonian`, `moonlab_fermion_operator`, `moonlab_fermion_taper_z2`, `moonlab_eri_double_factorize`, `moonlab_eri_df_free`, `moonlab_eri_thc_compress`, `moonlab_eri_thc_free` |
| `src/algorithms/chemistry/chemistry_frontier.h` | `MOONLAB_CHEMISTRY_FRONTIER_H`, `moonlab_fcidump` (`moonlab_fcidump_t`), `moonlab_sqd_result` (`moonlab_sqd_result_t`), `moonlab_adapt_select` (`moonlab_adapt_select_t`), `moonlab_vibronic_result` (`moonlab_vibronic_result_t`), `moonlab_pes_energy_fn_t`, `moonlab_fcidump_parse`, `moonlab_fcidump_free`, `moonlab_chem_sqd_solve`, `moonlab_chem_skqd_solve`, `moonlab_chem_aimd_nuclear_force`, `moonlab_chem_adapt_select_operator`, `moonlab_chem_vibronic_holstein` |

### 2.2 Tier-1 Core Chemistry and STO-3G H2 (`src/algorithms/chemistry/chemistry.h`, `src/algorithms/h2_sto3g.h`)

The Tier-1 header [`src/algorithms/chemistry/chemistry.h`](../../src/algorithms/chemistry/chemistry.h) (guarded by `CHEMISTRY_H`) provides Jordan-Wigner mappings (`jw_transform_single`, `jw_transform_product`, `jw_operator_free`, `pauli_string_free`), molecular and qubit Hamiltonian construction (`molecular_hamiltonian_create`, `molecular_to_qubit_hamiltonian`, `qubit_hamiltonian_expectation`, `qubit_hamiltonian_free`), UCCSD excitation operators (`uccsd_config_create`, `uccsd_apply`, `uccsd_apply_single`, `uccsd_apply_double`), Hartree-Fock initialization (`hartree_fock_state`), and molecule geometry helpers (`molecule_create`, `molecule_free`, `molecule_nuclear_repulsion`, `molecule_h2`, `molecule_lih`, `molecule_h2o`). Analytical STO-3G H2 Pauli coefficients for smooth geometry differentiation are provided by `h2_sto3g_pauli_coeffs` in [`src/algorithms/h2_sto3g.h`](../../src/algorithms/h2_sto3g.h) (guarded by `MOONLAB_H2_STO3G_H`).

```c
MOONLAB_API void pauli_string_free(pauli_string_t *ps);
MOONLAB_API void qubit_hamiltonian_free(qubit_hamiltonian_t *h);
MOONLAB_API double qubit_hamiltonian_expectation(const qubit_hamiltonian_t *h,
                                                 const quantum_state_t *state);
MOONLAB_API void molecule_free(molecule_t *mol);
MOONLAB_API double molecule_nuclear_repulsion(const molecule_t *mol);
MOONLAB_API void h2_sto3g_pauli_coeffs(double r_angstrom, double g[5]);
```

| Header | Symbols (`#define`, Structs, Functions) |
|---|---|
| `src/algorithms/chemistry/chemistry.h` | `CHEMISTRY_H`, `fermion_op_type_t`, `fermion_op_t`, `pauli_type_t`, `pauli_string_t`, `jw_operator_t`, `one_electron_integral_t`, `two_electron_integral_t`, `molecular_hamiltonian_t`, `qubit_hamiltonian_t`, `uccsd_config_t`, `single_excitation_t`, `double_excitation_t`, `atom_t`, `molecule_t`, `jw_transform_single`, `jw_transform_product`, `jw_operator_free`, `pauli_string_free`, `molecular_hamiltonian_create`, `molecular_hamiltonian_add_h1`, `molecular_hamiltonian_add_h2`, `molecular_to_qubit_hamiltonian`, `molecular_hamiltonian_free`, `qubit_hamiltonian_free`, `qubit_hamiltonian_expectation`, `uccsd_config_create`, `uccsd_config_free`, `uccsd_apply`, `uccsd_apply_single`, `uccsd_apply_double`, `hartree_fock_state`, `molecule_create`, `molecule_free`, `molecule_nuclear_repulsion`, `molecule_h2`, `molecule_lih`, `molecule_h2o` |
| `src/algorithms/h2_sto3g.h` | `MOONLAB_H2_STO3G_H`, `h2_sto3g_pauli_coeffs` |

---

## 3. Correlated Materials, Wannier90, and Lattice Gauge Theory (`src/algorithms/materials/materials_frontier.h`)

The Tier-2 prototype header [`src/algorithms/materials/materials_frontier.h`](../../src/algorithms/materials/materials_frontier.h) (guarded by `MOONLAB_MATERIALS_FRONTIER_H`, without `MOONLAB_API`) defines a single-band Bethe-lattice IPT DMFT solver (`moonlab_dmft_hubbard_bethe`), a Wannier90 hopping-table parser (`moonlab_wannier90_parse_hr_dat`, `moonlab_wannier90_free`), a 2-band QWZ flat-band quantum-metric superfluid-weight calculator (`moonlab_materials_flatband_superfluid`), and small-site dense exact diagonalization models for the 1+1D Schwinger model (`moonlab_lgt_schwinger_exact`) and SU(N) single plaquette (`moonlab_lgt_sun_plaquette`).

```c
#define MOONLAB_MATERIALS_FRONTIER_H

int moonlab_dmft_hubbard_bethe(double hubbard_u, double hopping_t, double beta,
                               size_t n_matsubara, size_t max_iters,
                               moonlab_dmft_result_t* out);
moonlab_wannier90_model_t* moonlab_wannier90_parse_hr_dat(const char* text);
void moonlab_wannier90_free(moonlab_wannier90_model_t* m);
int moonlab_materials_flatband_superfluid(double mass_m, double pairing_delta,
                                          size_t nk_grid,
                                          moonlab_flatband_geom_result_t* out);
int moonlab_lgt_schwinger_exact(size_t num_sites, double mass, double coupling_g,
                                double lattice_a, moonlab_schwinger_result_t* out);
int moonlab_lgt_sun_plaquette(size_t gauge_n, double coupling_g,
                              double* out_electric_energy, double* out_plaquette_exp);
```

| Symbol | Kind | Tier-2 Caveats |
|---|---|---|
| `MOONLAB_MATERIALS_FRONTIER_H` | Macro | Include guard for `src/algorithms/materials/materials_frontier.h` |
| `moonlab_dmft_result` (`moonlab_dmft_result_t`) | Struct Tag / Typedef | Quasiparticle weight, double occupancy, and Fermi DOS output |
| `moonlab_wannier90_term` (`moonlab_wannier90_term_t`), `moonlab_wannier90_model` (`moonlab_wannier90_model_t`) | Struct Tag / Typedef | Parsed real-space Wannier90 hopping terms |
| `moonlab_flatband_geom_result` (`moonlab_flatband_geom_result_t`) | Struct Tag / Typedef | Integrated Fubini-Study metric, Chern number, and Peotta-Torma bound |
| `moonlab_schwinger_result` (`moonlab_schwinger_result_t`) | Struct Tag / Typedef | Ground/excited energies, mass gap, and chiral condensate |
| `moonlab_dmft_hubbard_bethe`, `moonlab_wannier90_parse_hr_dat`, `moonlab_wannier90_free`, `moonlab_materials_flatband_superfluid`, `moonlab_lgt_schwinger_exact`, `moonlab_lgt_sun_plaquette` | Function (untagged) | 1-band Bethe-IPT DMFT, 2-band QWZ flat-band metric (not arbitrary Wannier90 BZ), small-site dense LGT |

---

## 4. SciML, QSP/QSVT, PDEs, and Verification (`src/algorithms/sciml/qsp_pde_verify.h`)

The Tier-2 prototype header [`src/algorithms/sciml/qsp_pde_verify.h`](../../src/algorithms/sciml/qsp_pde_verify.h) (guarded by `MOONLAB_QSP_PDE_VERIFY_H`, without `MOONLAB_API`) exposes SU(2) Wx-convention QSP evaluation (`moonlab_qsp_eval_wx`), Hermitian spectral QSVT (`moonlab_qsvt_apply_hermitian`), Carleman Burgers ODE linearization (`moonlab_pde_carleman_burgers_ode`), 1D Heat Schrodingerisation (`moonlab_pde_schrodingerisation_heat_1d`), iterative quantum amplitude estimation (`moonlab_iqae_estimate`), randomized Pauli classical shadows (`moonlab_shadows_collect_pauli`, `moonlab_shadows_predict_pauli`), and 1-qubit linear-inversion gate set tomography (`moonlab_gst_reconstruct_1q`). In [`src/algorithms/sciml/qsp_pde_verify.c`](../../src/algorithms/sciml/qsp_pde_verify.c), QSP/QSVT require caller-supplied phase angles, IQAE samples an oracle-free binomial model, shadows are fixed-buffered up to 16 qubits, and GST reconstructs a 4x4 Pauli transfer matrix from a known unitary.

```c
#define MOONLAB_QSP_PDE_VERIFY_H

double _Complex moonlab_qsp_eval_wx(double x, const double* phases, size_t degree);
int moonlab_qsvt_apply_hermitian(size_t dim, const double* A_sym,
                                 const double* phases, size_t degree,
                                 double* out_PA);
int moonlab_pde_carleman_burgers_ode(double u0, double nu, double alpha,
                                     double t_end, size_t carleman_order,
                                     moonlab_carleman_result_t* out);
int moonlab_pde_schrodingerisation_heat_1d(size_t nx, double diff_D, double t_end,
                                           const double* u_init, double* u_out);
int moonlab_iqae_estimate(double true_prob_a, double eps_target, double alpha_conf,
                          uint64_t seed, moonlab_iqae_result_t* out);
int moonlab_shadows_collect_pauli(size_t num_qubits, const double _Complex* psi,
                                  size_t num_snapshots, uint64_t seed,
                                  moonlab_pauli_shadow_sample_t* out_samples);
double moonlab_shadows_predict_pauli(size_t num_qubits,
                                     const moonlab_pauli_shadow_sample_t* samples,
                                     size_t num_snapshots, size_t num_groups,
                                     const uint8_t* pauli_ops);
int moonlab_gst_reconstruct_1q(const double _Complex U_actual[4],
                               const double _Complex U_ideal[4],
                               double depol_noise,
                               moonlab_gst_result_t* out);
```

| Symbol | Kind | Tier-2 Prototype Notes |
|---|---|---|
| `MOONLAB_QSP_PDE_VERIFY_H` | Macro | Include guard for `src/algorithms/sciml/qsp_pde_verify.h` |
| `moonlab_carleman_result` (`moonlab_carleman_result_t`), `moonlab_iqae_result` (`moonlab_iqae_result_t`), `moonlab_pauli_shadow_sample` (`moonlab_pauli_shadow_sample_t`), `moonlab_gst_result` (`moonlab_gst_result_t`) | Struct Tag / Typedef | Result structs and 16-qubit shadow sample container |
| `moonlab_qsp_eval_wx`, `moonlab_qsvt_apply_hermitian` | Function (untagged) | Evaluation-only QSP/QSVT (caller supplies phases; no phase-angle finder) |
| `moonlab_pde_carleman_burgers_ode`, `moonlab_pde_schrodingerisation_heat_1d` | Function (untagged) | Small-dim dense 1D PDE/ODE prototypes |
| `moonlab_iqae_estimate`, `moonlab_shadows_collect_pauli`, `moonlab_shadows_predict_pauli`, `moonlab_gst_reconstruct_1q` | Function (untagged) | Binomial IQAE, 16-qubit max Pauli shadows, known-unitary 1Q GST |

---

## 5. Quantum Machine Learning Substrate (`src/algorithms/ml/quantum_ml_substrate.h`)

The header [`src/algorithms/ml/quantum_ml_substrate.h`](../../src/algorithms/ml/quantum_ml_substrate.h) (guarded by `MOONLAB_QUANTUM_ML_SUBSTRATE_H`) exports every function with `MOONLAB_API`, providing batched data-reuploading QNN forward/backward adjoint differentiation (`moonlab_ml_qnn_forward_backward_batch`, `moonlab_ml_qnn_hvp`), low-rank linear layers (`moonlab_ml_tt_lora_compress`, `moonlab_ml_tt_lora_forward_backward`), MPS Born machines (`moonlab_ml_born_create`, `moonlab_ml_born_free`, `moonlab_ml_born_prob`, `moonlab_ml_born_sample`), trainability diagnostics (`moonlab_ml_diagnose_trainability`), projected quantum kernels (`moonlab_ml_projected_quantum_kernel`), equivariant QNN (`moonlab_ml_eqnn_forward`), quantum reservoir computing (`moonlab_ml_qrc_features`), and quantum Boltzmann machines (`moonlab_ml_qbm_free_energy`). As a Tier-2 prototype in [`src/algorithms/ml/quantum_ml_substrate.c`](../../src/algorithms/ml/quantum_ml_substrate.c), `moonlab_ml_tt_lora_compress` and `moonlab_ml_tt_lora_forward_backward` factor a plain matrix product rather than a multi-core Tensor-Train, and `moonlab_ml_qbm_free_energy` runs dense exact diagonalization.

```c
#define MOONLAB_QUANTUM_ML_SUBSTRATE_H

typedef enum moonlab_trainability_status {
    MOONLAB_TRAINABLE_OK = 0,
    MOONLAB_TRAINABLE_WARNING_FLAT = 1,
    MOONLAB_TRAINABLE_BARREN_PLATEAU = 2
} moonlab_trainability_status_t;

MOONLAB_API int moonlab_ml_qnn_forward_backward_batch(
    size_t batch_size, size_t num_qubits, size_t depth,
    const double* inputs, const double* params, const double* grad_out,
    double* out_expectations, double* out_grad_inputs, double* out_grad_params);
MOONLAB_API int moonlab_ml_qnn_hvp(
    size_t num_qubits, size_t depth, const double* input,
    const double* params, const double* vec_v, double* out_hvp);
MOONLAB_API int moonlab_ml_tt_lora_compress(
    size_t d_out, size_t d_in, size_t rank, const double* W_dense,
    double* out_A, double* out_B, double* out_rel_frob_err);
MOONLAB_API int moonlab_ml_tt_lora_forward_backward(
    size_t batch_size, size_t d_out, size_t d_in, size_t rank,
    const double* x, const double* A, const double* B, const double* grad_y,
    double* out_y, double* out_grad_x, double* out_grad_A, double* out_grad_B);
MOONLAB_API moonlab_born_machine_t* moonlab_ml_born_create(size_t num_bits, size_t bond_dim, uint64_t seed);
MOONLAB_API void moonlab_ml_born_free(moonlab_born_machine_t* bm);
MOONLAB_API double moonlab_ml_born_prob(const moonlab_born_machine_t* bm, uint64_t bitstring);
MOONLAB_API int moonlab_ml_born_sample(const moonlab_born_machine_t* bm, size_t num_shots,
                                       uint64_t seed, uint64_t* out_bitstrings);
MOONLAB_API int moonlab_ml_diagnose_trainability(size_t num_qubits, size_t depth,
                                                 size_t num_samples, uint64_t seed,
                                                 moonlab_trainability_report_t* out);
MOONLAB_API int moonlab_ml_projected_quantum_kernel(
    size_t n_samples, size_t num_qubits, size_t depth,
    const double* X, const double* params, double gamma, double* out_kernel_matrix);
MOONLAB_API int moonlab_ml_eqnn_forward(
    size_t num_qubits, size_t depth, const double* x, const double* shared_w, double* out_z_exp);
MOONLAB_API int moonlab_ml_qrc_features(
    size_t num_qubits, size_t seq_len, const double* time_series,
    double coupling_j, uint64_t seed, double* out_features);
MOONLAB_API int moonlab_ml_qbm_free_energy(
    size_t num_qubits, double beta, const double* fields_z,
    const double* fields_x, const double* couplings_zz,
    double* out_free_energy, double* out_z_expectations);
```

| Symbol | Kind | Notes |
|---|---|---|
| `MOONLAB_QUANTUM_ML_SUBSTRATE_H` | Macro | Include guard for `src/algorithms/ml/quantum_ml_substrate.h` |
| `moonlab_trainability_status` (`moonlab_trainability_status_t`), `MOONLAB_TRAINABLE_OK`, `MOONLAB_TRAINABLE_WARNING_FLAT`, `MOONLAB_TRAINABLE_BARREN_PLATEAU` | Enum Tag / Typedef / Constants | Trainability classification returned in `moonlab_trainability_report` |
| `moonlab_born_machine` (`moonlab_born_machine_t`), `moonlab_trainability_report` (`moonlab_trainability_report_t`) | Struct Tag / Typedef | MPS Born machine state and gradient/QFI diagnostic report |
| `moonlab_ml_qnn_forward_backward_batch`, `moonlab_ml_qnn_hvp`, `moonlab_ml_tt_lora_compress`, `moonlab_ml_tt_lora_forward_backward`, `moonlab_ml_born_create`, `moonlab_ml_born_free`, `moonlab_ml_born_prob`, `moonlab_ml_born_sample`, `moonlab_ml_diagnose_trainability`, `moonlab_ml_projected_quantum_kernel`, `moonlab_ml_eqnn_forward`, `moonlab_ml_qrc_features`, `moonlab_ml_qbm_free_energy` | Function (`MOONLAB_API`) | All 13 QML functions exported (`moonlab_ml_tt_lora_compress` / `moonlab_ml_tt_lora_forward_backward` factor $A B^T$; QBM is dense exact diag) |

---

## 6. Many-Body Localization (`src/algorithms/mbl/mbl.h`)

The Tier-1 header [`src/algorithms/mbl/mbl.h`](../../src/algorithms/mbl/mbl.h) (guarded by `MBL_H`) models 1D disordered XXZ spin chains (`xxz_hamiltonian_create`, `xxz_hamiltonian_free`, `xxz_build_sparse`, `sparse_hamiltonian_free`, `sparse_hamiltonian_diagonalize`) and exports all symbols with `MOONLAB_API` for level-spacing statistics (`compute_level_statistics`, `level_statistics_free`, `classify_phase_from_levels`), entanglement entropy and imbalance dynamics (`simulate_entropy_dynamics`, `entropy_dynamics_free`, `fit_entropy_growth`, `simulate_imbalance_dynamics`, `imbalance_dynamics_free`, `classify_phase_from_imbalance`), LIOM construction (`construct_lioms`, `liom_system_free`, `liom_localization_length`), exact/Krylov/Trotter time evolution (`mbl_time_evolve`, `mbl_evolve_exact`, `mbl_evolve_krylov`), initial product states (`prepare_neel_state`, `prepare_domain_wall_state`, `prepare_random_product_state`), disorder phase scans (`scan_phase_diagram`, `phase_diagram_free`, `estimate_critical_disorder`), and spin observables (`expectation_sz`, `expectation_sz_total`, `correlation_sz_sz`, `correlation_connected`, `expectation_energy`, `energy_variance`).

```c
MOONLAB_API void xxz_hamiltonian_free(xxz_hamiltonian_t *h);
MOONLAB_API void level_statistics_free(level_statistics_t *stats);
MOONLAB_API int classify_phase_from_levels(const level_statistics_t *stats);
MOONLAB_API void entropy_dynamics_free(entropy_dynamics_t *dyn);
MOONLAB_API int fit_entropy_growth(const entropy_dynamics_t *dyn, double *log_fit_quality, double *linear_fit_quality);
MOONLAB_API void imbalance_dynamics_free(imbalance_dynamics_t *dyn);
MOONLAB_API int classify_phase_from_imbalance(const imbalance_dynamics_t *dyn, double threshold);
MOONLAB_API void liom_system_free(liom_system_t *sys);
MOONLAB_API double liom_localization_length(const liom_t *liom);
MOONLAB_API qs_error_t mbl_time_evolve(quantum_state_t *state, const sparse_hamiltonian_t *h,
                                       double time, evolution_method_t method);
MOONLAB_API qs_error_t mbl_evolve_exact(quantum_state_t *state, const sparse_hamiltonian_t *h, double time);
MOONLAB_API qs_error_t mbl_evolve_krylov(quantum_state_t *state, const sparse_hamiltonian_t *h,
                                         double time, uint32_t krylov_dim);
MOONLAB_API qs_error_t prepare_neel_state(quantum_state_t *state);
MOONLAB_API qs_error_t prepare_domain_wall_state(quantum_state_t *state);
MOONLAB_API qs_error_t prepare_random_product_state(quantum_state_t *state, uint64_t seed);
MOONLAB_API void phase_diagram_free(phase_diagram_t *pd);
MOONLAB_API double estimate_critical_disorder(const phase_diagram_t *pd);
MOONLAB_API double expectation_sz(const quantum_state_t *state, uint32_t site);
MOONLAB_API double expectation_sz_total(const quantum_state_t *state);
MOONLAB_API double correlation_sz_sz(const quantum_state_t *state, uint32_t site_i, uint32_t site_j);
MOONLAB_API double correlation_connected(const quantum_state_t *state, uint32_t site_i, uint32_t site_j);
MOONLAB_API double expectation_energy(const quantum_state_t *state, const sparse_hamiltonian_t *h);
MOONLAB_API double energy_variance(const quantum_state_t *state, const sparse_hamiltonian_t *h);
```

| Category | Symbols in `src/algorithms/mbl/mbl.h` |
|---|---|
| Macro & Enum Constants | `MBL_H`, `EVOLUTION_EXACT`, `EVOLUTION_KRYLOV`, `EVOLUTION_TROTTER` |
| Structs & Typedefs | `xxz_hamiltonian_t`, `sparse_hamiltonian_t`, `level_statistics_t`, `entropy_dynamics_t`, `imbalance_dynamics_t`, `liom_t`, `liom_system_t`, `evolution_method_t`, `phase_point_t`, `phase_diagram_t` |
| Exported Functions (`MOONLAB_API`) | `xxz_hamiltonian_create`, `xxz_hamiltonian_free`, `xxz_build_sparse`, `sparse_hamiltonian_free`, `sparse_hamiltonian_diagonalize`, `compute_level_statistics`, `level_statistics_free`, `classify_phase_from_levels`, `simulate_entropy_dynamics`, `entropy_dynamics_free`, `fit_entropy_growth`, `simulate_imbalance_dynamics`, `imbalance_dynamics_free`, `classify_phase_from_imbalance`, `construct_lioms`, `liom_system_free`, `liom_localization_length`, `mbl_time_evolve`, `mbl_evolve_exact`, `mbl_evolve_krylov`, `prepare_neel_state`, `prepare_domain_wall_state`, `prepare_random_product_state`, `scan_phase_diagram`, `phase_diagram_free`, `estimate_critical_disorder`, `expectation_sz`, `expectation_sz_total`, `correlation_sz_sz`, `correlation_connected`, `expectation_energy`, `energy_variance` |

---

## 7. Differentiable Quantum Circuits (`src/algorithms/diff/differentiable.h`)

The Tier-1 adjoint autograd header [`src/algorithms/diff/differentiable.h`](../../src/algorithms/diff/differentiable.h) (guarded by `MOONLAB_DIFFERENTIABLE_H`) records gate tapes up to 63 qubits (`moonlab_diff_circuit_create`, `moonlab_diff_circuit_free`, `moonlab_diff_num_qubits`, `moonlab_diff_num_parameters`) and computes exact reverse-mode gradients in two sweeps (`moonlab_diff_forward`, `moonlab_diff_backward`, `moonlab_diff_backward_pauli_sum`, `moonlab_diff_expect_z`, `moonlab_diff_expect_x`, `moonlab_diff_expect_pauli_sum`) for single-qubit Pauli observables and multi-term Pauli sums.

```c
#define MOONLAB_DIFFERENTIABLE_H

typedef enum {
    MOONLAB_DIFF_OBS_Z = 0,
    MOONLAB_DIFF_OBS_X = 1,
    MOONLAB_DIFF_OBS_Y = 2,
} moonlab_diff_observable_t;

MOONLAB_API moonlab_diff_circuit_t* moonlab_diff_circuit_create(uint32_t num_qubits);
MOONLAB_API int moonlab_diff_forward(const moonlab_diff_circuit_t *c, quantum_state_t *state);
MOONLAB_API int moonlab_diff_backward(const moonlab_diff_circuit_t *c, const quantum_state_t *forward_state,
                                      moonlab_diff_observable_t obs, int obs_qubit, double *grad_out);
MOONLAB_API int moonlab_diff_backward_pauli_sum(const moonlab_diff_circuit_t *c,
                                                const quantum_state_t *forward_state,
                                                const moonlab_diff_pauli_term_t *terms,
                                                size_t num_terms, double *grad_out);
```

| Symbol | Kind | Notes |
|---|---|---|
| `MOONLAB_DIFFERENTIABLE_H` | Macro | Include guard for `src/algorithms/diff/differentiable.h` |
| `MOONLAB_DIFF_OBS_Z`, `MOONLAB_DIFF_OBS_X`, `MOONLAB_DIFF_OBS_Y` | Enum Constant | Single-qubit Pauli observable selectors in `moonlab_diff_observable_t` |
| `moonlab_diff_circuit` (`moonlab_diff_circuit_t`), `moonlab_diff_pauli_term_t` | Struct Tag / Typedef | Opaque tape (max 63 qubits) and Pauli-sum term descriptor |
| `moonlab_diff_circuit_create`, `moonlab_diff_circuit_free`, `moonlab_diff_num_qubits`, `moonlab_diff_num_parameters`, `moonlab_diff_h`, `moonlab_diff_x`, `moonlab_diff_y`, `moonlab_diff_z`, `moonlab_diff_cnot`, `moonlab_diff_cz`, `moonlab_diff_rx`, `moonlab_diff_ry`, `moonlab_diff_rz`, `moonlab_diff_crx`, `moonlab_diff_cry`, `moonlab_diff_crz`, `moonlab_diff_set_theta`, `moonlab_diff_forward`, `moonlab_diff_expect_z`, `moonlab_diff_expect_x`, `moonlab_diff_backward`, `moonlab_diff_backward_pauli_sum`, `moonlab_diff_expect_pauli_sum` | Function (`MOONLAB_API`) | Full tape construction, forward pass, and adjoint gradient API |

---

## 8. Shor-ECDLP Resource Estimation (`src/algorithms/shor_ecdlp/shor_ecdlp.h`)

The Tier-1 resource estimator [`src/algorithms/shor_ecdlp/shor_ecdlp.h`](../../src/algorithms/shor_ecdlp/shor_ecdlp.h) (guarded by `MOONLAB_SHOR_ECDLP_H`) computes logical Toffoli, CNOT, T, qubit, and depth counts (`shor_ecdlp_estimate`), maps logical counts to planar surface-code physical qubits and wall-clock estimates (`shor_ecdlp_ftqc_estimate`), and provides preset parameters for standard elliptic curves (`shor_ecdlp_params_secp256k1`, `shor_ecdlp_params_p256`, `shor_ecdlp_params_curve25519`).

```c
#define MOONLAB_SHOR_ECDLP_H

MOONLAB_API int shor_ecdlp_estimate(const shor_ecdlp_params_t* p, shor_ecdlp_resources_t* out);
MOONLAB_API int shor_ecdlp_ftqc_estimate(const shor_ecdlp_resources_t* logical,
                                         const shor_ecdlp_ftqc_params_t* ftqc,
                                         shor_ecdlp_ftqc_resources_t* out);
MOONLAB_API void shor_ecdlp_params_secp256k1(shor_ecdlp_params_t* p);
MOONLAB_API void shor_ecdlp_params_p256(shor_ecdlp_params_t* p);
MOONLAB_API void shor_ecdlp_params_curve25519(shor_ecdlp_params_t* p);
```

| Symbol | Kind | Notes |
|---|---|---|
| `MOONLAB_SHOR_ECDLP_H` | Macro | Include guard for `src/algorithms/shor_ecdlp/shor_ecdlp.h` |
| `shor_ecdlp_params_t`, `shor_ecdlp_resources_t`, `shor_ecdlp_ftqc_params_t`, `shor_ecdlp_ftqc_resources_t` | Struct Typedef | Logical and surface-code FTQC resource parameter/output structs |
| `shor_ecdlp_estimate`, `shor_ecdlp_ftqc_estimate`, `shor_ecdlp_params_secp256k1`, `shor_ecdlp_params_p256`, `shor_ecdlp_params_curve25519` | Function (`MOONLAB_API`) | Roetteler 2017 / Gidney-Drake-Boneh 2026 logical and Fowler-model FTQC estimators |

---

## 9. Search, Optimization, Phase Estimation, Annealing, Bell Tests, and Simulation RNG

Moonlab's core Tier-1 state-vector algorithm headers cover Grover search ([`src/algorithms/grover.h`](../../src/algorithms/grover.h), guarded by `GROVER_H`), multi-target/SIMD Grover optimization ([`src/algorithms/grover_optimizer.h`](../../src/algorithms/grover_optimizer.h), guarded by `ALGORITHMS_GROVER_OPTIMIZER_H`, providing `amplitude_amplification` and `grover_quantum_counting`), QAOA ([`src/algorithms/qaoa.h`](../../src/algorithms/qaoa.h), guarded by `QAOA_H`), QPE ([`src/algorithms/qpe.h`](../../src/algorithms/qpe.h), guarded by `QPE_H`), transverse-field and Zephyr-embedded quantum annealing ([`src/algorithms/quantum_annealing.h`](../../src/algorithms/quantum_annealing.h), guarded by `MOONLAB_QUANTUM_ANNEALING_H`), Bell/CHSH/Mermin tests ([`src/algorithms/bell_tests.h`](../../src/algorithms/bell_tests.h), guarded by `BELL_TEST_H`), and simulation-backed RNG ([`src/algorithms/quantum_rng.h`](../../src/algorithms/quantum_rng.h), guarded by `ALGORITHMS_QUANTUM_RNG_H`). Note that [`src/algorithms/quantum_rng.h`](../../src/algorithms/quantum_rng.h) explicitly documents that it simulates quantum measurements in software and does not claim a physical entropy source.

```c
#define GROVER_H
#define ALGORITHMS_GROVER_OPTIMIZER_H
#define QAOA_H
#define QPE_H
#define MOONLAB_QUANTUM_ANNEALING_H
#define BELL_TEST_H
#define ALGORITHMS_QUANTUM_RNG_H

void amplitude_amplification(quantum_state_t* state,
                             int (*oracle_func)(uint64_t, void*),
                             void* oracle_data,
                             void (*reflect_func)(quantum_state_t*, void*),
                             void* reflect_data,
                             int iterations);
MOONLAB_API int grover_quantum_counting(quantum_state_t* state,
                                        int (*oracle_func)(uint64_t, void*),
                                        void* oracle_data,
                                        int precision_bits);
MOONLAB_API int moonlab_quantum_anneal_ising(size_t num_qubits, const double *h,
                                             const double *J, double offset,
                                             const moonlab_anneal_config_t *config,
                                             moonlab_anneal_result_t **out_result);
MOONLAB_API qs_error_t create_bell_state(quantum_state_t *state, int qubit1, int qubit2,
                                         bell_state_type_t type);
```

| Header | Macro / Enum Constants | Structs & Key Functions |
|---|---|---|
| `src/algorithms/grover.h` | `GROVER_H` | `grover_config_t`, `grover_result_t`, `grover_analysis_t`, `grover_search`, `grover_optimal_iterations`, `grover_oracle`, `grover_diffusion`, `grover_iteration`, `grover_random_sample`, `grover_random_samples`, `grover_analyze_performance`, `grover_print_result`, `grover_adaptive_search`, `grover_oracle_multi_phase`, `grover_amplitude_amplification`, `grover_importance_sampling`, `grover_mcmc_step` |
| `src/algorithms/grover_optimizer.h` | `ALGORITHMS_GROVER_OPTIMIZER_H` | `grover_optimal_iterations_multi`, `grover_success_probability`, `grover_oracle_multi_target`, `grover_oracle_function`, `grover_diffusion_optimized`, `grover_diffusion_simd`, `grover_search_optimized`, `grover_search_with_oracle`, `amplitude_amplification`, `grover_quantum_counting`, `grover_partial_search`, `grover_benchmark` |
| `src/algorithms/qaoa.h` | `QAOA_H` | `ising_model_t`, `graph_t`, `portfolio_problem_t`, `partition_problem_t`, `qaoa_config_t`, `qaoa_result_t`, `qaoa_solver_t`, `ising_model_create`, `ising_model_free`, `ising_encode_maxcut`, `ising_encode_portfolio`, `ising_encode_partition`, `qaoa_solver_create`, `qaoa_solver_free`, `qaoa_compute_expectation`, `qaoa_expectation_exact`, `qaoa_solve`, `qaoa_apply_circuit`, `qaoa_compute_gradient`, `qaoa_result_free` |
| `src/algorithms/qpe.h` | `QPE_H` | `unitary_operator_t`, `eigenstate_t`, `qpe_config_t`, `qpe_result_t`, `unitary_operator_create`, `unitary_operator_free`, `eigenstate_create`, `eigenstate_free`, `qpe_estimate_phase`, `qpe_apply_controlled_unitary_power`, `qpe_bitstring_to_phase`, `qpe_print_result`, `qpe_create_phase_gate`, `qpe_create_t_gate`, `qpe_create_rz_gate` |
| `src/algorithms/quantum_annealing.h` | `MOONLAB_QUANTUM_ANNEALING_H`, `MOONLAB_ANNEAL_OK`, `MOONLAB_ANNEAL_BAD_ARG`, `MOONLAB_ANNEAL_OOM`, `MOONLAB_ANNEAL_STATE_ERROR`, `MOONLAB_ANNEAL_SCHEDULE_ERROR`, `MOONLAB_ANNEAL_EMBEDDING_ERROR`, `MOONLAB_ANNEAL_SCHEDULE_LINEAR`, `MOONLAB_ANNEAL_SCHEDULE_QUADRATIC`, `MOONLAB_ANNEAL_SCHEDULE_COSINE`, `MOONLAB_ANNEAL_SCHEDULE_PIECEWISE` | `moonlab_anneal_status_t`, `moonlab_anneal_schedule_t`, `moonlab_anneal_schedule_point_t`, `moonlab_anneal_config_t`, `moonlab_anneal_result_t`, `moonlab_zephyr_graph_t`, `moonlab_zephyr_embedding_t`, `moonlab_anneal_status_string`, `moonlab_anneal_config_default`, `moonlab_anneal_schedule_values`, `moonlab_qubo_to_ising`, `moonlab_qubo_evaluate`, `moonlab_quantum_anneal_ising`, `moonlab_quantum_anneal_qubo`, `moonlab_anneal_result_free`, `moonlab_anneal_schedule_make_pause`, `moonlab_anneal_schedule_make_quench`, `moonlab_quantum_reverse_anneal_ising`, `moonlab_quantum_reverse_anneal_qubo`, `moonlab_zephyr_graph_create`, `moonlab_zephyr_graph_free`, `moonlab_zephyr_has_coupler`, `moonlab_zephyr_embedding_free`, `moonlab_zephyr_find_clique_embedding`, `moonlab_zephyr_embed_ising`, `moonlab_zephyr_unembed_samples` |
| `src/algorithms/bell_tests.h` | `BELL_TEST_H`, `BELL_PHI_PLUS`, `BELL_PHI_MINUS`, `BELL_PSI_PLUS`, `BELL_PSI_MINUS` | `bell_measurement_settings_t`, `bell_test_result_t`, `bell_state_type_t`, `bell_test_monitor_t`, `create_bell_state_phi_plus`, `create_bell_state_phi_minus`, `create_bell_state_psi_plus`, `create_bell_state_psi_minus`, `create_bell_state`, `measure_correlation`, `calculate_chsh_parameter`, `bell_test_chsh`, `bell_get_optimal_settings`, `bell_test_confirms_quantum`, `bell_chsh_print_results`, `bell_theoretical_chsh`, `bell_monitor_init`, `bell_monitor_add_result`, `bell_monitor_get_statistics`, `bell_monitor_free`, `bell_test_mermin_ghz`, `bell_test_mermin_klyshko` |
| `src/algorithms/quantum_rng.h` | `ALGORITHMS_QUANTUM_RNG_H` | `qrng_context_t`, `qrng_config_t`, `qrng_stats_t`, `qrng_create`, `qrng_create_configured`, `qrng_destroy`, `qrng_reset_stats`, `qrng_bit`, `qrng_byte`, `qrng_uint32`, `qrng_uint64`, `qrng_range`, `qrng_double`, `qrng_double_range`, `qrng_bytes`, `qrng_uint32_array`, `qrng_double_array`, `qrng_normal`, `qrng_normal_params`, `qrng_exponential`, `qrng_shuffle`, `qrng_get_stats`, `qrng_validate`, `qrng_nist_tests`, `qrng_generate_bytes`, `qrng_generate_uint64`, `qrng_generate_double`, `qrng_mix_entropy`, `qrng_set_entropy_source` |
