/**
 * @file network_hep_bio.h
 * @brief D10 Quantum Networking / QKD, High-Energy Physics & Quantum Biology:
 *        - Discrete-Event Quantum Repeater Chain (Fiber Loss + Swapping + BBPSSW Purification)
 *        - QKD Rate Engine (BB84, PLOB Repeaterless Bound & Twin-Field O(sqrt(eta)) QKD)
 *        - Collective Neutrino Flavor Oscillations (All-to-All J_i . J_j)
 *        - SYK / Holographic OTOC Fast-Scrambling Simulator
 *        - FMO 7-Site Photosynthetic Excitonic Energy Transfer & Quantum Battery Charging
 *
 * @stability evolving
 */

#ifndef MOONLAB_NETWORK_HEP_BIO_H
#define MOONLAB_NETWORK_HEP_BIO_H

#include <complex.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "moonlab_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 1. Quantum Repeater Chain & BBPSSW Entanglement Purification */
typedef struct moonlab_repeater_result {
    double raw_link_transmittance;
    double bbpssw_purified_fidelity;
    double bbpssw_success_prob;
    double end_to_end_fidelity;
    double entanglement_rate_hz;
} moonlab_repeater_result_t;

/** @stability beta */
MOONLAB_API int moonlab_net_repeater_chain(double total_distance_km, size_t num_segments,
                                           double fiber_att_db_per_km, double init_bell_fidelity,
                                           bool use_bbpssw_purification, double source_rate_hz,
                                           moonlab_repeater_result_t* out);

/* 2. QKD Secret Key Rate Engine (BB84, PLOB Repeaterless Bound, Twin-Field QKD) */
typedef struct moonlab_qkd_rates {
    double distance_km;
    double transmittance_eta;
    double plob_repeaterless_bound; /* -log2(1 - eta) bits/mode */
    double bb84_rate_bits_per_pulse;
    double tf_qkd_rate_bits_per_pulse; /* O(sqrt(eta)) surpasses PLOB at long distance! */
} moonlab_qkd_rates_t;

/** @stability beta */
MOONLAB_API int moonlab_net_qkd_rates(double distance_km, double fiber_att_db_per_km,
                                      double qber, double dark_count_prob,
                                      moonlab_qkd_rates_t* out);

/* 3. Collective Neutrino Flavor Oscillations (N-body all-to-all J_i . J_j) */
typedef struct moonlab_neutrino_result {
    size_t num_neutrinos;
    double electron_survival_prob; /* Average P(nu_e -> nu_e) at time t */
    double flavor_entanglement_s;  /* Single-neutrino von Neumann entropy */
} moonlab_neutrino_result_t;

/** @stability beta */
MOONLAB_API int moonlab_hep_neutrino_oscillations(size_t num_neutrinos, double omega_vac,
                                                  double mu_coupling, double t_end, size_t steps,
                                                  moonlab_neutrino_result_t* out);

/* 4. Holographic / SYK Out-of-Time-Order Correlator (OTOC) Scrambling */
typedef struct moonlab_otoc_result {
    double otoc_t0;
    double otoc_final;
    double scrambling_drop; /* otoc_t0 - otoc_final > 0 */
} moonlab_otoc_result_t;

/** @stability beta */
MOONLAB_API int moonlab_hep_syk_otoc(size_t num_qubits, double coupling_j, double t_end,
                                     size_t steps, uint64_t seed, moonlab_otoc_result_t* out);

/* 5. Quantum Biology: FMO 7-Site Excitonic Transfer & Quantum Battery Superabsorption */
typedef struct moonlab_fmo_result {
    double site1_final_pop;
    double site3_target_pop;
    double trapped_sink_efficiency; /* Fraction of exciton trapped at reaction center sink! */
} moonlab_fmo_result_t;

/** @stability beta */
MOONLAB_API int moonlab_bio_fmo_7site_transfer(double dephasing_rate_inv_ps, double sink_rate_inv_ps,
                                               double t_end_ps, size_t steps,
                                               moonlab_fmo_result_t* out);

typedef struct moonlab_battery_result {
    size_t num_cells;
    double max_stored_energy;
    double peak_charging_power_collective;
    double peak_charging_power_parallel;
    double quantum_power_advantage; /* collective / parallel > 1 (superabsorption!) */
} moonlab_battery_result_t;

/** @stability beta */
MOONLAB_API int moonlab_bio_quantum_battery(size_t num_cells, double omega_0, double drive_g,
                                            moonlab_battery_result_t* out);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_NETWORK_HEP_BIO_H */
