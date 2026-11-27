/**
 * @file tcad_2d_floquet.h
 * @brief Internal D2 TCAD engines:
 *        - 2D Self-Consistent Schrodinger-Poisson Si/SiGe Quantum Dot Solver (CG Poisson + Lanczos/LAPACK)
 *        - Coupled Transmon-Coupler-Transmon Exact Diagonalization + EPR + T1/T2 Decoherence
 *        - Driven Superconducting Floquet Quasienergy Solver (Sambe-space Hermitian + Propagator check)
 */

#ifndef MOONLAB_TCAD_2D_FLOQUET_H
#define MOONLAB_TCAD_2D_FLOQUET_H

#include "../moonlab_api.h"

#include <complex.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. 2D Self-Consistent Schrodinger-Poisson Quantum Dot Solver
 * ========================================================================= */

typedef struct moonlab_sp2d_config {
    size_t nx;
    size_t ny;
    double lx_nm;              /* Domain width in x (nm) */
    double ly_nm;              /* Domain height in y (nm) */
    double m_eff_ratio;        /* Effective mass m* / m_0 (0.19 for in-plane Si) */
    double eps_r;              /* Relative permittivity (11.7 for Si) */
    double omega_conf_mev;     /* Parabolic gate confinement hbar*omega (meV) */
    double barrier_mev;        /* Central interdot barrier height (0 = single dot, >0 = double dot) */
    double barrier_width_nm;   /* Gaussian barrier width sigma_b (nm) */
    double detuning_mev;       /* Left-right interdot detuning (meV) */
    double num_electrons;      /* Electron occupancy (e.g. 1.0 or 2.0) */
    double mixing_alpha;       /* Self-consistent potential mixing in (0, 1] */
    size_t max_scf_iters;
    double scf_tol_mev;
} moonlab_sp2d_config_t;

typedef struct moonlab_sp2d_result {
    double ground_energy_mev;
    double first_excited_mev;
    double second_excited_mev;
    double orbital_splitting_mev; /* E1 - E0 */
    double exchange_j_uev;        /* 4 * t_c^2 / U (for double dot, 0 if single dot) */
    double coulomb_u_mev;         /* On-dot Hartree repulsion U */
    double poisson_residual;      /* Final Poisson CG residual */
    double scf_potential_diff_mev;/* Final ||V^(k+1) - V^(k)||_inf */
    size_t scf_iters;
    bool converged;
} moonlab_sp2d_result_t;

/** @stability beta */
MOONLAB_API int moonlab_tcad_sige_2d_schrodinger_poisson(const moonlab_sp2d_config_t* cfg,
                                                         moonlab_sp2d_result_t* out);

/* =========================================================================
 * 2. Coupled Transmon-Coupler-Transmon Exact Spectrum, EPR & T1/T2 Budget
 * ========================================================================= */

typedef struct moonlab_coupled_transmon_result {
    double f01_q1_ghz;
    double f01_q2_ghz;
    double alpha_q1_mhz;          /* True anharmonicity from exact diagonalization */
    double alpha_q2_mhz;
    double zz_crosstalk_mhz;      /* E_11 - E_10 - E_01 + E_00 */
    double epr_p1;                /* Junction energy participation ratio of mode 1 */
    double epr_p2;                /* Junction energy participation ratio of mode 2 */
    double t1_total_us;           /* Combined Purcell + dielectric + quasiparticle T1 */
    double t2_total_us;           /* Combined T1 + pure dephasing T2 */
} moonlab_coupled_transmon_result_t;

/** @stability beta */
MOONLAB_API int moonlab_tcad_coupled_transmon_epr(
    double ej1_ghz, double ec1_ghz,
    double ej2_ghz, double ec2_ghz,
    double g_eff_mhz,             /* Effective transverse coupling (including coupler mediation) */
    double kappa_mhz,             /* Readout cavity linewidth for Purcell */
    double q_dielectric,          /* Dielectric quality factor */
    double x_qp,                  /* Quasiparticle density (e.g. 1e-7) */
    double gamma_phi_mhz,         /* Pure dephasing rate (MHz) */
    size_t n_levels_per_mode,     /* Truncation per transmon (e.g. 4..6) */
    moonlab_coupled_transmon_result_t* out);

/* =========================================================================
 * 3. Driven Superconducting Floquet Quasienergy Solver
 * ========================================================================= */

typedef struct moonlab_floquet_result {
    size_t dim;
    double quasienergies_ghz[8];  /* Folded quasienergies in [-omega_d/2, +omega_d/2) */
    double propagator_unitarity_err; /* ||U(T)^dag U(T) - I||_F */
    double sambe_propagator_diff;    /* Max |exp(-i*eps*T) - eig(U(T))| cross-check */
} moonlab_floquet_result_t;

/**
 * @brief Solve time-periodic driven superconducting Hamiltonian
 *        H(t) = H_0 + omega_drive_amp * cos(omega_drive * t) * H_drive
 *        via both exact Sambe-space Floquet Hamiltonian and RK4/unitary one-period propagator U(T).
 * @stability beta
 */
MOONLAB_API int moonlab_tcad_floquet_spectrum(size_t dim,
                                  const double* H0_ghz,
                                  const double* Hdrive,
                                  double drive_amp_ghz,
                                  double drive_freq_ghz,
                                  size_t num_harmonics,
                                  moonlab_floquet_result_t* out);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_TCAD_2D_FLOQUET_H */
