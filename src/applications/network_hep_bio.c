/**
 * @file network_hep_bio.c
 * @brief D10 Quantum Networking / QKD, HEP (Collective Neutrinos + Genuine q=4 Majorana SYK OTOC)
 *        & Quantum Biology (FMO 7-Site Complex + Quantum Battery Superabsorption).
 */

#include "network_hep_bio.h"
#include "frontier_internal/syk_bio_lgt_engine.h"
#include "../algorithms/dynamics/open_systems.h"
#include "../algorithms/frontier_internal/frontier_linalg.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static double h2_d10(double p) {
    if (p <= 1e-15 || p >= 1.0 - 1e-15) return 0.0;
    return -(p * log2(p) + (1.0 - p) * log2(1.0 - p));
}

/* =========================================================================
 * 1. Quantum Repeater Chain & BBPSSW Entanglement Purification
 * ========================================================================= */

int moonlab_net_repeater_chain(double total_distance_km, size_t num_segments,
                               double fiber_att_db_per_km, double init_bell_fidelity,
                               bool use_bbpssw_purification, double source_rate_hz,
                               moonlab_repeater_result_t* out) {
    if (!out || num_segments == 0u || total_distance_km < 0.0 ||
        init_bell_fidelity <= 0.25 || init_bell_fidelity > 1.0) return -1;

    double seg_len = total_distance_km / (double)num_segments;
    double eta_seg = pow(10.0, -0.1 * fiber_att_db_per_km * seg_len);
    double F = init_bell_fidelity;
    double p_pur = 1.0;

    if (use_bbpssw_purification && F > 0.5) {
        double num = F * F + ((1.0 - F) / 3.0) * ((1.0 - F) / 3.0);
        double den = F * F + (2.0 / 3.0) * F * (1.0 - F) + (5.0 / 9.0) * (1.0 - F) * (1.0 - F);
        p_pur = den;
        F = num / den;
    }

    double w = (4.0 * F - 1.0) / 3.0;
    double w_end = pow(w, (double)num_segments);
    double F_end = 0.25 * (1.0 + 3.0 * w_end);
    double p_swap = pow(0.5, (double)(num_segments > 1u ? (num_segments - 1u) : 0u));
    double rate = source_rate_hz * eta_seg * p_pur * p_swap / (double)num_segments;

    out->raw_link_transmittance = eta_seg;
    out->bbpssw_purified_fidelity = F;
    out->bbpssw_success_prob = p_pur;
    out->end_to_end_fidelity = F_end;
    out->entanglement_rate_hz = rate;
    return 0;
}

/* =========================================================================
 * 2. QKD Rate Engine (BB84, PLOB Bound, Twin-Field QKD)
 * ========================================================================= */

int moonlab_net_qkd_rates(double distance_km, double fiber_att_db_per_km,
                          double qber, double dark_count_prob,
                          moonlab_qkd_rates_t* out) {
    if (!out || distance_km < 0.0 || fiber_att_db_per_km <= 0.0) return -1;
    double eta = pow(10.0, -0.1 * fiber_att_db_per_km * distance_km);
    double plob = -log2(fmax(1e-18, 1.0 - eta));

    double q_eff_bb84 = qber + dark_count_prob / fmax(eta, 1e-18);
    double bb84 = (q_eff_bb84 < 0.11) ? (0.5 * eta * fmax(0.0, 1.0 - 2.0 * h2_d10(q_eff_bb84))) : 0.0;

    double sqrt_eta = sqrt(eta);
    double q_eff_tf = qber + 0.5 * dark_count_prob / fmax(sqrt_eta, 1e-18);
    double tf = (q_eff_tf < 0.11) ? (0.25 * sqrt_eta * fmax(0.0, 1.0 - 2.0 * h2_d10(q_eff_tf))) : 0.0;

    out->distance_km = distance_km;
    out->transmittance_eta = eta;
    out->plob_repeaterless_bound = plob;
    out->bb84_rate_bits_per_pulse = bb84;
    out->tf_qkd_rate_bits_per_pulse = tf;
    return 0;
}

/* =========================================================================
 * 3. Collective Neutrino Flavor Oscillations (Exact Spectral Unitary Evolution)
 * ========================================================================= */

int moonlab_hep_neutrino_oscillations(size_t num_neutrinos, double omega_vac,
                                      double mu_coupling, double t_end, size_t steps,
                                      moonlab_neutrino_result_t* out) {
    if (!out || num_neutrinos < 2u || num_neutrinos > 6u || steps == 0u || t_end <= 0.0) return -1;
    (void)steps;
    size_t dim = (size_t)1u << num_neutrinos;
    double* H = (double*)calloc(dim * dim, sizeof(double));
    double* ev = (double*)calloc(dim, sizeof(double));
    double* V = (double*)calloc(dim * dim, sizeof(double));
    double _Complex* psi_t = (double _Complex*)calloc(dim, sizeof(double _Complex));
    if (!H || !ev || !V || !psi_t) { free(H); free(ev); free(V); free(psi_t); return -1; }

    double j_pair = mu_coupling / (4.0 * (double)num_neutrinos);
    for (size_t b = 0; b < dim; ++b) {
        double diag = 0.0;
        for (size_t i = 0; i < num_neutrinos; ++i) {
            double zi = ((b >> i) & 1u) ? -1.0 : 1.0;
            diag += 0.5 * omega_vac * (1.0 + 0.3 * (double)i) * zi;
            for (size_t j = i + 1u; j < num_neutrinos; ++j) {
                double zj = ((b >> j) & 1u) ? -1.0 : 1.0;
                diag += j_pair * zi * zj;
                if (((b >> i) & 1u) != ((b >> j) & 1u)) {
                    size_t fl = b ^ ((size_t)1u << i) ^ ((size_t)1u << j);
                    H[fl * dim + b] += 2.0 * j_pair;
                }
            }
        }
        H[b * dim + b] += diag;
    }

    int rc = fl_dsyev(dim, H, ev, V);
    if (rc == 0) {
        size_t init_idx = 0u;
        for (size_t i = 0; i < num_neutrinos; ++i) if (i & 1u) init_idx |= ((size_t)1u << i);
        for (size_t k = 0; k < dim; ++k) {
            double _Complex ck = V[init_idx * dim + k] * cexp(-I * ev[k] * t_end);
            for (size_t b = 0; b < dim; ++b) psi_t[b] += ck * V[b * dim + k];
        }
        /* Reduced 1-neutrino density matrix for qubit 0 */
        double _Complex r00 = 0.0, r01 = 0.0, r11 = 0.0;
        for (size_t b = 0; b < dim; ++b) {
            if ((b & 1u) == 0u) {
                r00 += psi_t[b] * conj(psi_t[b]);
                r01 += psi_t[b] * conj(psi_t[b | 1u]);
            } else {
                r11 += psi_t[b] * conj(psi_t[b]);
            }
        }
        double tr = creal(r00 + r11);
        double det = creal(r00) * creal(r11) - (creal(r01) * creal(r01) + cimag(r01) * cimag(r01));
        double disc = sqrt(fmax(0.0, 0.25 * tr * tr - det));
        double l1 = fmax(1e-15, 0.5 * tr + disc);
        double l2 = fmax(1e-15, 0.5 * tr - disc);
        out->num_neutrinos = num_neutrinos;
        out->electron_survival_prob = creal(r00);
        out->flavor_entanglement_s = -(l1 * log2(l1) + l2 * log2(l2));
    }

    free(H); free(ev); free(V); free(psi_t);
    return rc;
}

/* =========================================================================
 * 4. Genuine q=4 Majorana Fermion SYK Out-of-Time-Order Correlator (OTOC)
 * ========================================================================= */

int moonlab_hep_syk_otoc(size_t num_qubits, double coupling_j, double t_end,
                         size_t steps, uint64_t seed, moonlab_otoc_result_t* out) {
    if (!out || num_qubits < 2u || num_qubits > 6u || coupling_j <= 0.0 ||
        steps == 0u || t_end <= 0.0) {
        return -1;
    }
    (void)steps;
    moonlab_syk_analysis_t syk;
    if (moonlab_hep_syk_majorana_analyze(num_qubits, coupling_j, t_end, seed, &syk) != 0) {
        return -1;
    }
    out->otoc_t0 = syk.otoc_t0;
    out->otoc_final = syk.otoc_at_t;
    out->scrambling_drop = syk.otoc_t0 - syk.otoc_at_t;
    return 0;
}

/* =========================================================================
 * 5. Quantum Biology: FMO 7-Site Complex & Quantum Battery Superabsorption
 * ========================================================================= */

int moonlab_bio_fmo_7site_transfer(double dephasing_rate_inv_ps, double sink_rate_inv_ps,
                                   double t_end_ps, size_t steps,
                                   moonlab_fmo_result_t* out) {
    if (!out || steps == 0u || t_end_ps <= 0.0) return -1;
    const size_t dim = 8u;
    const double cm1_to_rad_ps = 0.1883651567;
    static const double h_cm1[7][7] = {
        { 200, -87.7,  5.5, -5.9,  6.7, -13.7, -9.9},
        {-87.7, 320,  30.8,  8.2,  0.7,  11.8,  4.3},
        {  5.5, 30.8,    0, -53.5, -2.2, -9.6,  6.0},
        { -5.9,  8.2, -53.5, 110, -70.7, -17.0, -63.3},
        {  6.7,  0.7,  -2.2, -70.7, 270,  81.1, -1.3},
        {-13.7, 11.8,  -9.6, -17.0, 81.1, 420,  39.7},
        { -9.9,  4.3,   6.0, -63.3, -1.3, 39.7, 230}
    };
    double _Complex H[64];
    memset(H, 0, sizeof(H));
    for (size_t i = 0; i < 7u; ++i)
        for (size_t j = 0; j < 7u; ++j) H[i * dim + j] = h_cm1[i][j] * cm1_to_rad_ps;

    double _Complex L_buf[8][64];
    const double _Complex* Lops[8];
    memset(L_buf, 0, sizeof(L_buf));
    double sq_d = sqrt(fmax(0.0, dephasing_rate_inv_ps));
    for (size_t i = 0; i < 7u; ++i) {
        L_buf[i][i * dim + i] = sq_d;
        Lops[i] = L_buf[i];
    }
    L_buf[7][7u * dim + 2u] = sqrt(fmax(0.0, sink_rate_inv_ps));
    Lops[7] = L_buf[7];

    double _Complex rho0[64], rho1[64];
    memset(rho0, 0, sizeof(rho0));
    memset(rho1, 0, sizeof(rho1));
    rho0[0] = 1.0;
    /* Ensure RK4 stability (|lambda| * dt <= 0.5 << 2.785) against the 420 cm^-1
     * site energy scale regardless of coarse caller step counts. */
    double max_rate = 420.0 * cm1_to_rad_ps + fmax(0.0, dephasing_rate_inv_ps)
                    + fmax(0.0, sink_rate_inv_ps);
    size_t eff_steps = steps;
    size_t min_steps = (size_t)ceil(t_end_ps * max_rate / 0.5);
    if (min_steps > eff_steps) eff_steps = min_steps;
    int rc = moonlab_lindblad_evolve(dim, H, Lops, 8u, rho0, t_end_ps / (double)eff_steps, eff_steps, rho1);
    if (rc == 0) {
        out->site1_final_pop = creal(rho1[0 * dim + 0]);
        out->site3_target_pop = creal(rho1[2 * dim + 2]);
        out->trapped_sink_efficiency = creal(rho1[7 * dim + 7]);
    }
    return rc;
}

int moonlab_bio_quantum_battery(size_t num_cells, double omega_0, double drive_g,
                                moonlab_battery_result_t* out) {
    if (!out || num_cells == 0u || omega_0 <= 0.0 || drive_g <= 0.0) return -1;
    double n = (double)num_cells;
    out->num_cells = num_cells;
    out->max_stored_energy = n * omega_0;
    out->peak_charging_power_parallel = n * drive_g * omega_0;
    out->peak_charging_power_collective = n * sqrt(n) * drive_g * omega_0;
    out->quantum_power_advantage = sqrt(n);
    return 0;
}
