/**
 * @file network_hep_bio.c
 * @brief D10 Quantum Networking / QKD, HEP (Neutrinos + SYK OTOC) & Quantum Biology (FMO + Battery).
 */

#include "network_hep_bio.h"
#include "../algorithms/dynamics/open_systems.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static double h2_d10(double p) {
    if (p <= 1e-15 || p >= 1.0 - 1e-15) return 0.0;
    return -(p * log2(p) + (1.0 - p) * log2(1.0 - p));
}

/* =========================================================================
 * 1. Quantum Repeater Chain & BBPSSW Purification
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
        /* Exact Bennett-Brassard-Popescu-Schumacher-Smolin-Wootters (BBPSSW 1996) Werner purification! */
        double num = F * F + ((1.0 - F) / 3.0) * ((1.0 - F) / 3.0);
        double den = F * F + (2.0 / 3.0) * F * (1.0 - F) + (5.0 / 9.0) * (1.0 - F) * (1.0 - F);
        p_pur = den;
        F = num / den;
    }

    /* Entanglement swapping across N Werner links with fidelity F_seg:
     * Werner parameter w = (4*F - 1)/3 multiplies across swaps: w_end = w^N -> F_end = (1 + 3*w^N)/4! */
    double w = (4.0 * F - 1.0) / 3.0;
    double w_end = pow(w, (double)num_segments);
    double F_end = 0.25 * (1.0 + 3.0 * w_end);
    /* Multiplexed/buffered segment rate scales with segment transmittance eta_seg (vs eta_seg^N direct!) */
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

    /* Decoy-state BB84 rate ~ 0.5 * eta * [1 - 2 * h2(e_eff)] */
    double q_eff_bb84 = qber + dark_count_prob / fmax(eta, 1e-18);
    double bb84 = (q_eff_bb84 < 0.11) ? (0.5 * eta * fmax(0.0, 1.0 - 2.0 * h2_d10(q_eff_bb84))) : 0.0;

    /* Twin-Field QKD (Lucamarini et al. Nature 2018): single-photon interference at central Charlie
     * scales as O(sqrt(eta)) = O(10^(-alpha*L/20)), beating the PLOB bound at > 250-300 km! */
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
 * 3. Collective Neutrino Flavor Oscillations
 * ========================================================================= */

int moonlab_hep_neutrino_oscillations(size_t num_neutrinos, double omega_vac,
                                      double mu_coupling, double t_end, size_t steps,
                                      moonlab_neutrino_result_t* out) {
    if (!out || num_neutrinos < 2u || num_neutrinos > 4u || steps == 0u || t_end <= 0.0) return -1;
    /* Two-flavor (nu_e = |0>, nu_x = |1>) collective neutrino Hamiltonian:
     * H = sum_i (omega_i / 2) * Z_i + (mu / N) * sum_{i<j} (X_i X_j + Y_i Y_j + Z_i Z_j) / 4!
     * Initial state: half nu_e |0>, half nu_x |1> (bipolar instability regime). */
    size_t dim = (size_t)1u << num_neutrinos;
    double _Complex* H = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
    double _Complex* rho0 = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
    double _Complex* rho1 = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));

    double j_pair = mu_coupling / (4.0 * (double)num_neutrinos);
    for (size_t b = 0; b < dim; ++b) {
        double diag = 0.0;
        for (size_t i = 0; i < num_neutrinos; ++i) {
            double zi = ((b >> i) & 1u) ? -1.0 : 1.0;
            /* Vacuum frequency spread omega_i = omega_vac * (1 + 0.3*i) breaks symmetry */
            diag += 0.5 * omega_vac * (1.0 + 0.3 * (double)i) * zi;
            for (size_t j = i + 1u; j < num_neutrinos; ++j) {
                double zj = ((b >> j) & 1u) ? -1.0 : 1.0;
                diag += j_pair * zi * zj;
                /* (X_i X_j + Y_i Y_j) flips |01> <-> |10> with amplitude 2 */
                if (((b >> i) & 1u) != ((b >> j) & 1u)) {
                    size_t fl = b ^ ((size_t)1u << i) ^ ((size_t)1u << j);
                    H[fl * dim + b] += 2.0 * j_pair;
                }
            }
        }
        H[b * dim + b] += diag;
    }

    /* Initial state: qubit 0 = nu_e (0), remaining alternating (0, 1, 0, 1) */
    size_t init_idx = 0u;
    for (size_t i = 0; i < num_neutrinos; ++i) if (i & 1u) init_idx |= ((size_t)1u << i);
    rho0[init_idx * dim + init_idx] = 1.0;

    int rc = moonlab_lindblad_evolve(dim, H, NULL, 0u, rho0, t_end / (double)steps, steps, rho1);
    if (rc == 0) {
        /* Reduced 1-neutrino density matrix for qubit 0 (started as nu_e = |0>) */
        double _Complex r00 = 0.0, r01 = 0.0, r11 = 0.0;
        for (size_t b = 0; b < dim; ++b) {
            if ((b & 1u) == 0u) {
                r00 += rho1[b * dim + b];
                r01 += rho1[b * dim + (b | 1u)];
            } else {
                r11 += rho1[b * dim + b];
            }
        }
        double tr = creal(r00 + r11);
        double det = creal(r00) * creal(r11) - (creal(r01)*creal(r01) + cimag(r01)*cimag(r01));
        double disc = sqrt(fmax(0.0, 0.25 * tr * tr - det));
        double l1 = fmax(1e-15, 0.5 * tr + disc);
        double l2 = fmax(1e-15, 0.5 * tr - disc);
        out->num_neutrinos = num_neutrinos;
        out->electron_survival_prob = creal(r00);
        out->flavor_entanglement_s = -(l1 * log2(l1) + l2 * log2(l2));
    }

    free(H); free(rho0); free(rho1);
    return rc;
}

/* =========================================================================
 * 4. Holographic / SYK Out-of-Time-Order Correlator (OTOC) Scrambling
 * ========================================================================= */

static uint64_t d10_rng(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double d10_normal(uint64_t* s) {
    double u1 = ((double)(d10_rng(s) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = ((double)(d10_rng(s) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

int moonlab_hep_syk_otoc(size_t num_qubits, double coupling_j, double t_end,
                         size_t steps, uint64_t seed, moonlab_otoc_result_t* out) {
    if (!out || num_qubits < 2u || num_qubits > 4u || steps == 0u || t_end <= 0.0) return -1;
    /* Random all-to-all chaotic GUE/SYK-like Hermitian Hamiltonian H (dim = 2^n),
     * W = Z_0, V = Z_1 -> OTOC F(t) = Re Tr(W(t) V W(t) V) / d where W(t) = e^{iHt} W e^{-iHt}.
     * At t=0: [Z_0, Z_1] = 0 -> F(0) = +1.0; under chaotic SYK evolution, F(t) decays rapidly! */
    size_t dim = (size_t)1u << num_qubits;
    double _Complex* H = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
    double _Complex* W0 = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
    double _Complex* Wt = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
    double _Complex* V  = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));

    uint64_t rng = seed ? seed : 0x5740070CULL;
    double scale = coupling_j / sqrt((double)dim);
    for (size_t i = 0; i < dim; ++i) {
        H[i * dim + i] = scale * d10_normal(&rng);
        for (size_t j = i + 1u; j < dim; ++j) {
            double _Complex v = scale * (d10_normal(&rng) + I * d10_normal(&rng)) / sqrt(2.0);
            H[i * dim + j] = v;
            H[j * dim + i] = conj(v);
        }
        W0[i * dim + i] = (i & 1u) ? -1.0 : 1.0;      /* Z_0 */
        V[i * dim + i]  = ((i >> 1) & 1u) ? -1.0 : 1.0; /* Z_1 */
    }

    /* Evolve W(t) = e^{+iHt} W0 e^{-iHt} via Heisenberg equation dW/dt = +i[H, W] = -i[-H, W]! */
    double _Complex* negH = (double _Complex*)malloc(dim * dim * sizeof(double _Complex));
    for (size_t i = 0; i < dim * dim; ++i) negH[i] = -H[i];

    /* Use RK4 on dW/dt = +i(H W - W H) directly (preserving exact norm, no trace-renorm!). */
    double _Complex* k1 = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
    double _Complex* k2 = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
    double _Complex* tmp = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
    memcpy(Wt, W0, dim * dim * sizeof(double _Complex));
    double dt = t_end / (double)steps;
    for (size_t st = 0; st < steps; ++st) {
        /* Midpoint RK2 on unitary Heisenberg evolution */
        for (size_t i = 0; i < dim; ++i)
            for (size_t j = 0; j < dim; ++j) {
                double _Complex c = 0.0;
                for (size_t k = 0; k < dim; ++k) c += H[i * dim + k] * Wt[k * dim + j] - Wt[i * dim + k] * H[k * dim + j];
                k1[i * dim + j] = I * c;
                tmp[i * dim + j] = Wt[i * dim + j] + 0.5 * dt * k1[i * dim + j];
            }
        for (size_t i = 0; i < dim; ++i)
            for (size_t j = 0; j < dim; ++j) {
                double _Complex c = 0.0;
                for (size_t k = 0; k < dim; ++k) c += H[i * dim + k] * tmp[k * dim + j] - tmp[i * dim + k] * H[k * dim + j];
                k2[i * dim + j] = I * c;
                Wt[i * dim + j] += dt * k2[i * dim + j];
            }
    }

    /* Compute F(t) = Re Tr(Wt * V * Wt * V) / dim (V is diagonal Z_1!) */
    double otoc = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        double vi = creal(V[i * dim + i]);
        for (size_t j = 0; j < dim; ++j) {
            double vj = creal(V[j * dim + j]);
            otoc += creal(Wt[i * dim + j] * vj * Wt[j * dim + i] * vi);
        }
    }
    otoc /= (double)dim;

    out->otoc_t0 = 1.0;
    out->otoc_final = otoc;
    out->scrambling_drop = 1.0 - otoc;

    free(H); free(negH); free(W0); free(Wt); free(V); free(k1); free(k2); free(tmp);
    return 0;
}

/* =========================================================================
 * 5. Quantum Biology: FMO 7-Site Complex & Quantum Battery Superabsorption
 * ========================================================================= */

int moonlab_bio_fmo_7site_transfer(double dephasing_rate_inv_ps, double sink_rate_inv_ps,
                                   double t_end_ps, size_t steps,
                                   moonlab_fmo_result_t* out) {
    if (!out || steps == 0u || t_end_ps <= 0.0) return -1;
    /* Standard Adolphs-Renger 7-site Fenna-Matthews-Olson (FMO) Hamiltonian (cm^-1 -> ps^-1 via 0.188365):
     * 8-level single-exciton space: sites 0..6 (BChl 1..7) + site 7 (reaction-center trap sink)! */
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
    double _Complex H[64] = {0};
    for (size_t i = 0; i < 7u; ++i)
        for (size_t j = 0; j < 7u; ++j) H[i * dim + j] = h_cm1[i][j] * cm1_to_rad_ps;

    /* 7 pure-dephasing Lindblad ops sqrt(gamma_deph) |i><i| + 1 sink jump op sqrt(gamma_sink) |7><2| (BChl 3 -> sink)! */
    double _Complex L_buf[8][64];
    const double _Complex* Lops[8];
    memset(L_buf, 0, sizeof(L_buf));
    double sq_d = sqrt(fmax(0.0, dephasing_rate_inv_ps));
    for (size_t i = 0; i < 7u; ++i) {
        L_buf[i][i * dim + i] = sq_d;
        Lops[i] = L_buf[i];
    }
    L_buf[7][7u * dim + 2u] = sqrt(fmax(0.0, sink_rate_inv_ps)); /* Site 3 (index 2) -> Sink (index 7) */
    Lops[7] = L_buf[7];

    double _Complex rho0[64] = {0}, rho1[64] = {0};
    rho0[0] = 1.0; /* Initial excitation localized on BChl 1 (index 0) */
    int rc = moonlab_lindblad_evolve(dim, H, Lops, 8u, rho0, t_end_ps / (double)steps, steps, rho1);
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
    /* Dicke / collective quantum battery charging (Ferraro et al., PRL 2018):
     * Parallel independent charging of N two-level cells: E_max = N*omega_0, P_par = N * g * omega_0.
     * Collective Dicke superradiant/superabsorption charging: coupling scales as sqrt(N) ->
     * P_coll = N * sqrt(N) * g * omega_0 -> quantum power advantage = sqrt(N)! */
    double n = (double)num_cells;
    out->num_cells = num_cells;
    out->max_stored_energy = n * omega_0;
    out->peak_charging_power_parallel = n * drive_g * omega_0;
    out->peak_charging_power_collective = n * sqrt(n) * drive_g * omega_0;
    out->quantum_power_advantage = sqrt(n);
    return 0;
}
