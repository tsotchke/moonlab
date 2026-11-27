/**
 * @file chip_fab_tcad.h
 * @brief D2 Quantum Chip Fabrication, Superconducting/Silicon TCAD & Multi-Modality Hardware:
 *        - scqubits-class Transmon & Fluxonium Exact Eigensolvers
 *        - pyEPR Energy-Participation-Ratio Kerr & Purcell Extractor
 *        - TLS MS/MA/SA Interface Loss T1 Budget
 *        - JJ Resistance-Spread + Heavy-Hex Frequency-Crowding + LASIQ Laser-Annealing Yield MC
 *        - Si/SiGe 1D Schrodinger-Poisson & Atomic-Disorder Valley Splitting Solver
 *        - Neutral-Atom Rydberg Blockade, Trapped-Ion Heating, and Photonic Boson-Sampling / GKP
 *
 * @stability evolving
 */

#ifndef MOONLAB_CHIP_FAB_TCAD_H
#define MOONLAB_CHIP_FAB_TCAD_H

#include <complex.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "moonlab_api.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct moonlab_transmon_spectrum {
    double freq_01_ghz;
    double freq_12_ghz;
    double anharmonicity_ghz;     /* f12 - f01 (typically ~ -E_C) */
    double charge_dispersion_ghz; /* |f01(ng=0) - f01(ng=0.5)| */
    double levels_ghz[6];
} moonlab_transmon_spectrum_t;

/** @brief Exact charge-basis Transmon eigensolver for H = 4*E_C*(n - n_g)^2 - E_J*cos(phi). @stability beta */
MOONLAB_API int moonlab_tcad_transmon_solve(double e_j_ghz, double e_c_ghz, double n_g,
                                            size_t n_cut, moonlab_transmon_spectrum_t* out);

typedef struct moonlab_fluxonium_spectrum {
    double freq_01_ghz;
    double freq_12_ghz;
    double anharmonicity_ghz;
    double levels_ghz[6];
} moonlab_fluxonium_spectrum_t;

/** @brief Harmonic-oscillator basis Fluxonium eigensolver: H = 4*E_C*n^2 + 0.5*E_L*phi^2 - E_J*cos(phi - phi_ext). @stability beta */
MOONLAB_API int moonlab_tcad_fluxonium_solve(double e_j_ghz, double e_c_ghz, double e_l_ghz,
                                             double phi_ext_rad, size_t n_fock,
                                             moonlab_fluxonium_spectrum_t* out);

typedef struct moonlab_epr_result {
    double self_kerr_q_mhz;
    double self_kerr_r_mhz;
    double cross_kerr_chi_mhz;
    double purcell_t1_us;
} moonlab_epr_result_t;

/** @brief pyEPR-class Kerr & Purcell extraction from junction energy participations p_q, p_r. @stability beta */
MOONLAB_API int moonlab_tcad_pyepr_extract(double e_j_ghz, double f_q_ghz, double f_r_ghz,
                                           double p_q, double p_r, double g_mhz, double kappa_mhz,
                                           moonlab_epr_result_t* out);

typedef struct moonlab_tls_t1_budget {
    double total_t1_us;
    double q_total;
    double loss_ms;
    double loss_ma;
    double loss_sa;
    double loss_bulk;
    double loss_purcell;
} moonlab_tls_t1_budget_t;

/** @brief Interface TLS dielectric participation loss budget (MS/MA/SA/bulk + Purcell). @stability beta */
MOONLAB_API int moonlab_tcad_tls_t1_budget(double f_01_ghz,
                                           double p_ms, double tan_ms,
                                           double p_ma, double tan_ma,
                                           double p_sa, double tan_sa,
                                           double p_bulk, double tan_bulk,
                                           double purcell_t1_us,
                                           moonlab_tls_t1_budget_t* out);

typedef struct moonlab_fab_yield_result {
    size_t num_qubits;
    double collision_free_yield_raw;   /* Fraction of chips with zero frequency collisions */
    double collision_free_yield_lasiq; /* Fraction after bi-directional LASIQ laser annealing */
    double avg_collisions_raw;
    double avg_collisions_lasiq;
} moonlab_fab_yield_result_t;

/** @brief Heavy-hex chip fab Monte Carlo: JJ resistance spread -> frequency collisions -> LASIQ trim! @stability beta */
MOONLAB_API int moonlab_tcad_fab_yield_mc(size_t num_qubits, double target_f_ghz, double anharm_ghz,
                                          double jj_sigma_pct, double lasiq_residual_pct,
                                          size_t mc_chips, uint64_t seed,
                                          moonlab_fab_yield_result_t* out);

typedef struct moonlab_sige_valley_result {
    double ground_energy_mev;
    double mean_valley_splitting_uev;
    double min_valley_splitting_uev;
    double max_valley_splitting_uev;
} moonlab_sige_valley_result_t;

/** @brief Si/SiGe quantum well 1D Schrodinger solver + atomic alloy-disorder valley splitting MC. @stability beta */
MOONLAB_API int moonlab_tcad_sige_valley_splitting(double well_width_nm, double e_field_mv_m,
                                                   double ge_interface_width_nm,
                                                   size_t mc_realizations, uint64_t seed,
                                                   moonlab_sige_valley_result_t* out);

/* Multi-Modality Hardware Models: Neutral Atom, Trapped Ion, Photonic Boson Sampling & GKP */
typedef struct moonlab_rydberg_result {
    double blockade_radius_um;
    double v_vdw_mhz;
    bool blockaded;
    double cz_fidelity_est;
} moonlab_rydberg_result_t;

/** @stability beta */
MOONLAB_API int moonlab_hw_rydberg_blockade(double c6_ghz_um6, double rabi_mhz,
                                            double atom_dist_um, double atom_loss_prob,
                                            moonlab_rydberg_result_t* out);

typedef struct moonlab_trapped_ion_result {
    double motional_heating_quanta;
    double ms_gate_fidelity;
} moonlab_trapped_ion_result_t;

/** @stability beta */
MOONLAB_API int moonlab_hw_trapped_ion_ms_gate(double heating_rate_q_per_s, double gate_time_us,
                                               double lamb_dicke_eta, double shuttling_time_us,
                                               moonlab_trapped_ion_result_t* out);

/** @brief Exact Ryser's algorithm complex matrix permanent for Photonic Boson Sampling (n <= 16). @stability beta */
MOONLAB_API double _Complex moonlab_photonic_permanent_ryser(size_t n, const double _Complex* mat);

/** @brief GKP bosonic grid-state logical error rate under photon loss kappa*t and squeezing delta_db. @stability beta */
MOONLAB_API double moonlab_photonic_gkp_logical_error(double squeezing_db, double photon_loss_prob);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_CHIP_FAB_TCAD_H */
