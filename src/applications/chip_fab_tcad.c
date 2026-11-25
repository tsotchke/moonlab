/**
 * @file chip_fab_tcad.c
 * @brief D2 Quantum Chip Fabrication, Superconducting/Silicon TCAD & Multi-Modality Hardware.
 */

#include "chip_fab_tcad.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static void sym_jacobi_d2(size_t n, double* A, double* evals, double* evecs) {
    if (evecs) {
        memset(evecs, 0, n * n * sizeof(double));
        for (size_t i = 0; i < n; ++i) evecs[i * n + i] = 1.0;
    }
    for (size_t sw = 0; sw < 80u; ++sw) {
        double off = 0.0;
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = p + 1u; q < n; ++q) {
                double apq = A[p * n + q];
                off += apq * apq;
                if (fabs(apq) < 1e-14) continue;
                double app = A[p * n + p], aqq = A[q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                A[p * n + p] = app - t * apq;
                A[q * n + q] = aqq + t * apq;
                A[p * n + q] = A[q * n + p] = 0.0;
                for (size_t r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r * n + p], arq = A[r * n + q];
                    A[r * n + p] = A[p * n + r] = c * arp - s * arq;
                    A[r * n + q] = A[q * n + r] = s * arp + c * arq;
                }
                if (evecs) {
                    for (size_t r = 0; r < n; ++r) {
                        double vrp = evecs[r * n + p], vrq = evecs[r * n + q];
                        evecs[r * n + p] = c * vrp - s * vrq;
                        evecs[r * n + q] = s * vrp + c * vrq;
                    }
                }
            }
        }
        if (off < 1e-24) break;
    }
    for (size_t i = 0; i < n; ++i) evals[i] = A[i * n + i];
    /* Sort ascending */
    for (size_t i = 0; i < n; ++i) {
        size_t best = i;
        for (size_t j = i + 1u; j < n; ++j) if (evals[j] < evals[best]) best = j;
        if (best != i) {
            double t = evals[i]; evals[i] = evals[best]; evals[best] = t;
            if (evecs) {
                for (size_t r = 0; r < n; ++r) {
                    double tv = evecs[r * n + i];
                    evecs[r * n + i] = evecs[r * n + best];
                    evecs[r * n + best] = tv;
                }
            }
        }
    }
}

static uint64_t d2_rng(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double d2_normal(uint64_t* s) {
    double u1 = ((double)(d2_rng(s) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = ((double)(d2_rng(s) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

static int transmon_eval_levels(double ej, double ec, double ng, size_t n_cut, double* evals) {
    size_t dim = 2u * n_cut + 1u;
    double* H = (double*)calloc(dim * dim, sizeof(double));
    if (!H) return -1;
    for (size_t i = 0; i < dim; ++i) {
        double n = (double)((int)i - (int)n_cut);
        H[i * dim + i] = 4.0 * ec * (n - ng) * (n - ng);
        if (i + 1u < dim) {
            H[i * dim + (i + 1u)] = -0.5 * ej;
            H[(i + 1u) * dim + i] = -0.5 * ej;
        }
    }
    sym_jacobi_d2(dim, H, evals, NULL);
    free(H);
    return 0;
}

int moonlab_tcad_transmon_solve(double e_j_ghz, double e_c_ghz, double n_g,
                                size_t n_cut, moonlab_transmon_spectrum_t* out) {
    if (!out || e_j_ghz <= 0.0 || e_c_ghz <= 0.0 || n_cut < 4u || n_cut > 40u) return -1;
    size_t dim = 2u * n_cut + 1u;
    double* ev = (double*)calloc(dim, sizeof(double));
    double* ev0 = (double*)calloc(dim, sizeof(double));
    double* evh = (double*)calloc(dim, sizeof(double));
    if (!ev || !ev0 || !evh) { free(ev); free(ev0); free(evh); return -1; }

    transmon_eval_levels(e_j_ghz, e_c_ghz, n_g, n_cut, ev);
    transmon_eval_levels(e_j_ghz, e_c_ghz, 0.0, n_cut, ev0);
    transmon_eval_levels(e_j_ghz, e_c_ghz, 0.5, n_cut, evh);

    for (size_t k = 0; k < 6u && k < dim; ++k) out->levels_ghz[k] = ev[k] - ev[0];
    out->freq_01_ghz = ev[1] - ev[0];
    out->freq_12_ghz = ev[2] - ev[1];
    out->anharmonicity_ghz = out->freq_12_ghz - out->freq_01_ghz;
    out->charge_dispersion_ghz = fabs((evh[1] - evh[0]) - (ev0[1] - ev0[0]));
    free(ev); free(ev0); free(evh);
    return 0;
}

int moonlab_tcad_fluxonium_solve(double e_j_ghz, double e_c_ghz, double e_l_ghz,
                                 double phi_ext_rad, size_t n_fock,
                                 moonlab_fluxonium_spectrum_t* out) {
    if (!out || e_c_ghz <= 0.0 || e_l_ghz <= 0.0 || n_fock < 8u || n_fock > 64u) return -1;
    /* Harmonic oscillator basis of H_LC = 4*E_C*n^2 + 0.5*E_L*phi^2:
     * omega_LC = sqrt(8*E_C*E_L), phi_zpf = (2*E_C/E_L)^(1/4), phi = phi_zpf*(a + a^\dagger). */
    double w_lc = sqrt(8.0 * e_c_ghz * e_l_ghz);
    double phi_zpf = pow(2.0 * e_c_ghz / e_l_ghz, 0.25);

    /* Diagonalize phi matrix first so cos(phi - phi_ext) = V * diag(cos(lambda - phi_ext)) * V^T is EXACT! */
    double* phi_mat = (double*)calloc(n_fock * n_fock, sizeof(double));
    double* phi_ev  = (double*)calloc(n_fock, sizeof(double));
    double* V       = (double*)calloc(n_fock * n_fock, sizeof(double));
    double* H       = (double*)calloc(n_fock * n_fock, sizeof(double));
    double* evals   = (double*)calloc(n_fock, sizeof(double));
    if (!phi_mat || !phi_ev || !V || !H || !evals) {
        free(phi_mat); free(phi_ev); free(V); free(H); free(evals); return -1;
    }
    for (size_t i = 0; i + 1u < n_fock; ++i) {
        double v = phi_zpf * sqrt((double)(i + 1u));
        phi_mat[i * n_fock + (i + 1u)] = v;
        phi_mat[(i + 1u) * n_fock + i] = v;
    }
    sym_jacobi_d2(n_fock, phi_mat, phi_ev, V);

    for (size_t i = 0; i < n_fock; ++i) {
        H[i * n_fock + i] = w_lc * ((double)i + 0.5);
        for (size_t j = 0; j < n_fock; ++j) {
            double c_ij = 0.0;
            for (size_t k = 0; k < n_fock; ++k) {
                c_ij += V[i * n_fock + k] * cos(phi_ev[k] - phi_ext_rad) * V[j * n_fock + k];
            }
            H[i * n_fock + j] -= e_j_ghz * c_ij;
        }
    }
    sym_jacobi_d2(n_fock, H, evals, NULL);
    for (size_t k = 0; k < 6u && k < n_fock; ++k) out->levels_ghz[k] = evals[k] - evals[0];
    out->freq_01_ghz = evals[1] - evals[0];
    out->freq_12_ghz = evals[2] - evals[1];
    out->anharmonicity_ghz = out->freq_12_ghz - out->freq_01_ghz;

    free(phi_mat); free(phi_ev); free(V); free(H); free(evals);
    return 0;
}

int moonlab_tcad_pyepr_extract(double e_j_ghz, double f_q_ghz, double f_r_ghz,
                               double p_q, double p_r, double g_mhz, double kappa_mhz,
                               moonlab_epr_result_t* out) {
    if (!out || e_j_ghz <= 0.0 || f_q_ghz <= 0.0 || f_r_ghz <= 0.0) return -1;
    /* Minev et al. (npj QI 2021) pyEPR formulas (in MHz):
     * alpha_m = 0.5 * (h*f_m^2 / (4*E_J)) * p_m^2  (with E_C_eff = f_q^2 / (8 * E_J)!)
     * chi_mn = (f_q * f_r / (4 * E_J)) * p_q * p_r */
    double f_q_mhz = f_q_ghz * 1000.0;
    double f_r_mhz = f_r_ghz * 1000.0;
    double ej_mhz  = e_j_ghz * 1000.0;
    out->self_kerr_q_mhz = (p_q * p_q * f_q_mhz * f_q_mhz) / (8.0 * ej_mhz);
    out->self_kerr_r_mhz = (p_r * p_r * f_r_mhz * f_r_mhz) / (8.0 * ej_mhz);
    out->cross_kerr_chi_mhz = (p_q * p_r * f_q_mhz * f_r_mhz) / (4.0 * ej_mhz);
    double delta_mhz = fabs(f_q_mhz - f_r_mhz);
    if (delta_mhz < 1.0) delta_mhz = 1.0;
    double gamma_p_mhz = kappa_mhz * (g_mhz / delta_mhz) * (g_mhz / delta_mhz);
    /* T1_Purcell in microseconds = 1 / (2*pi * gamma_p_MHz) */
    out->purcell_t1_us = (gamma_p_mhz > 1e-12) ? (1.0 / (2.0 * M_PI * gamma_p_mhz)) : 1e9;
    return 0;
}

int moonlab_tcad_tls_t1_budget(double f_01_ghz,
                               double p_ms, double tan_ms,
                               double p_ma, double tan_ma,
                               double p_sa, double tan_sa,
                               double p_bulk, double tan_bulk,
                               double purcell_t1_us,
                               moonlab_tls_t1_budget_t* out) {
    if (!out || f_01_ghz <= 0.0) return -1;
    double omega_us = 2.0 * M_PI * f_01_ghz * 1000.0; /* rad / us */
    double l_ms = p_ms * tan_ms;
    double l_ma = p_ma * tan_ma;
    double l_sa = p_sa * tan_sa;
    double l_bk = p_bulk * tan_bulk;
    double l_pu = (purcell_t1_us > 1e-9) ? (1.0 / (omega_us * purcell_t1_us)) : 0.0;
    double inv_q = l_ms + l_ma + l_sa + l_bk + l_pu;
    out->loss_ms = l_ms;
    out->loss_ma = l_ma;
    out->loss_sa = l_sa;
    out->loss_bulk = l_bk;
    out->loss_purcell = l_pu;
    out->q_total = (inv_q > 1e-18) ? (1.0 / inv_q) : 1e18;
    out->total_t1_us = out->q_total / omega_us;
    return 0;
}

int moonlab_tcad_fab_yield_mc(size_t num_qubits, double target_f_ghz, double anharm_ghz,
                              double jj_sigma_pct, double lasiq_residual_pct,
                              size_t mc_chips, uint64_t seed,
                              moonlab_fab_yield_result_t* out) {
    if (!out || num_qubits < 2u || mc_chips == 0u) return -1;
    /* Heavy-hex 3-frequency pattern (f0, f0 + 0.07, f0 + 0.14 GHz) with degree <= 3 neighbors.
     * Collision windows (IBM Hertzberg et al. 2021): |f_i - f_j| < 17 MHz OR |f_i - f_j - alpha| < 25 MHz! */
    uint64_t rng = seed ? seed : 0xFA8B1E2026ULL;
    double* f_nom = (double*)malloc(num_qubits * sizeof(double));
    double* f_raw = (double*)malloc(num_qubits * sizeof(double));
    double* f_las = (double*)malloc(num_qubits * sizeof(double));
    if (!f_nom || !f_raw || !f_las) { free(f_nom); free(f_raw); free(f_las); return -1; }
    for (size_t i = 0; i < num_qubits; ++i) {
        f_nom[i] = target_f_ghz + 0.07 * (double)(i % 3u);
    }

    size_t ok_raw = 0u, ok_las = 0u;
    size_t col_raw_tot = 0u, col_las_tot = 0u;
    /* df/f = -0.5 * dR/R since E_J ~ 1/R_n and f_01 ~ sqrt(E_J)! */
    double sig_f_raw = 0.5 * (jj_sigma_pct / 100.0);
    double sig_f_las = 0.5 * (lasiq_residual_pct / 100.0);

    for (size_t ch = 0; ch < mc_chips; ++ch) {
        for (size_t i = 0; i < num_qubits; ++i) {
            f_raw[i] = f_nom[i] * (1.0 + sig_f_raw * d2_normal(&rng));
            f_las[i] = f_nom[i] * (1.0 + sig_f_las * d2_normal(&rng));
        }
        size_t cr = 0u, cl = 0u;
        for (size_t i = 0; i + 1u < num_qubits; ++i) {
            /* Nearest-neighbor heavy-hex chain + every-4th cross-link */
            size_t nbrs[2] = {i + 1u, (i % 4u == 0u && i + 4u < num_qubits) ? (i + 4u) : num_qubits};
            for (int k = 0; k < 2; ++k) {
                size_t j = nbrs[k];
                if (j >= num_qubits) continue;
                double dr = fabs(f_raw[i] - f_raw[j]);
                if (dr < 0.017 || fabs(dr - fabs(anharm_ghz)) < 0.025) cr++;
                double dl = fabs(f_las[i] - f_las[j]);
                if (dl < 0.017 || fabs(dl - fabs(anharm_ghz)) < 0.025) cl++;
            }
        }
        if (cr == 0u) ok_raw++;
        if (cl == 0u) ok_las++;
        col_raw_tot += cr;
        col_las_tot += cl;
    }

    out->num_qubits = num_qubits;
    out->collision_free_yield_raw = (double)ok_raw / (double)mc_chips;
    out->collision_free_yield_lasiq = (double)ok_las / (double)mc_chips;
    out->avg_collisions_raw = (double)col_raw_tot / (double)mc_chips;
    out->avg_collisions_lasiq = (double)col_las_tot / (double)mc_chips;
    free(f_nom); free(f_raw); free(f_las);
    return 0;
}

int moonlab_tcad_sige_valley_splitting(double well_width_nm, double e_field_mv_m,
                                       double ge_interface_width_nm,
                                       size_t mc_realizations, uint64_t seed,
                                       moonlab_sige_valley_result_t* out) {
    if (!out || well_width_nm <= 0.0 || mc_realizations == 0u) return -1;
    /* 1D effective-mass Schrodinger solver in Si (m_z = 0.916 m_0):
     * hbar^2 / (2 * m_z) = 41.6 meV * nm^2! Discretize z in [0, well_width_nm] on N=32 grid. */
    const size_t N = 32u;
    double dz = well_width_nm / (double)(N + 1u);
    double t_hop = 41.6 / (dz * dz); /* meV */
    double* H = (double*)calloc(N * N, sizeof(double));
    double* ev = (double*)calloc(N, sizeof(double));
    double* V = (double*)calloc(N * N, sizeof(double));
    for (size_t i = 0; i < N; ++i) {
        double z_nm = (double)(i + 1u) * dz;
        /* E_field in MV/m == meV/nm! */
        H[i * N + i] = 2.0 * t_hop + e_field_mv_m * z_nm;
        if (i + 1u < N) { H[i * N + i + 1u] = -t_hop; H[(i + 1u) * N + i] = -t_hop; }
    }
    sym_jacobi_d2(N, H, ev, V);
    out->ground_energy_mev = ev[0];

    /* Compute deterministic + random alloy-disorder intervalley coupling Delta = |int dz psi^2(z) U_Ge(z) exp(-2 i k_0 z)|
     * (Losert et al., PRB 2023): k_0 = 0.82 * (2*pi / 0.543 nm) = 9.488 nm^-1! */
    const double two_k0 = 2.0 * 9.488;
    const double dU_uev = 150000.0; /* 150 meV Si/Si0.7Ge0.3 conduction band offset */
    double w_if = ge_interface_width_nm > 0.05 ? ge_interface_width_nm : 0.05;
    double det_re = 0.0, det_im = 0.0;
    double psi4_if = 0.0;
    for (size_t i = 0; i < N; ++i) {
        double z = (double)(i + 1u) * dz;
        double psi2 = V[i * N + 0] * V[i * N + 0]; /* Normalized discrete |psi|^2 */
        double ge_prof = 0.5 * (1.0 - tanh(z / w_if));
        det_re += psi2 * dU_uev * ge_prof * cos(two_k0 * z);
        det_im -= psi2 * dU_uev * ge_prof * sin(two_k0 * z);
        psi4_if += psi2 * psi2 * ge_prof * (1.0 - ge_prof);
    }
    double sig_dis = 0.15 * dU_uev * sqrt(psi4_if + 1e-6);

    uint64_t rng = seed ? seed : 0x516E2026ULL;
    double sum_v = 0.0, min_v = 1e18, max_v = 0.0;
    for (size_t m = 0; m < mc_realizations; ++m) {
        double re = det_re + sig_dis * d2_normal(&rng);
        double im = det_im + sig_dis * d2_normal(&rng);
        double ev_uev = 2.0 * hypot(re, im); /* E_v = 2 * |Delta| */
        sum_v += ev_uev;
        if (ev_uev < min_v) min_v = ev_uev;
        if (ev_uev > max_v) max_v = ev_uev;
    }
    out->mean_valley_splitting_uev = sum_v / (double)mc_realizations;
    out->min_valley_splitting_uev = min_v;
    out->max_valley_splitting_uev = max_v;

    free(H); free(ev); free(V);
    return 0;
}

int moonlab_hw_rydberg_blockade(double c6_ghz_um6, double rabi_mhz,
                                double atom_dist_um, double atom_loss_prob,
                                moonlab_rydberg_result_t* out) {
    if (!out || c6_ghz_um6 <= 0.0 || rabi_mhz <= 0.0 || atom_dist_um <= 0.0) return -1;
    double rabi_ghz = rabi_mhz * 1e-3;
    double rb = pow(c6_ghz_um6 / rabi_ghz, 1.0 / 6.0);
    double v_mhz = (c6_ghz_um6 * 1e3) / pow(atom_dist_um, 6.0);
    out->blockade_radius_um = rb;
    out->v_vdw_mhz = v_mhz;
    out->blockaded = (atom_dist_um < rb);
    /* Blockade error ~ (Omega / V)^2 + 2 * atom_loss */
    double block_err = (v_mhz > 1e-9) ? ((rabi_mhz / v_mhz) * (rabi_mhz / v_mhz)) : 1.0;
    if (block_err > 1.0) block_err = 1.0;
    double fid = (1.0 - 2.0 * atom_loss_prob) * (1.0 - 0.5 * block_err);
    out->cz_fidelity_est = fid > 0.0 ? fid : 0.0;
    return 0;
}

int moonlab_hw_trapped_ion_ms_gate(double heating_rate_q_per_s, double gate_time_us,
                                   double lamb_dicke_eta, double shuttling_time_us,
                                   moonlab_trapped_ion_result_t* out) {
    if (!out || gate_time_us <= 0.0) return -1;
    double total_s = (gate_time_us + shuttling_time_us) * 1e-6;
    double nbar = heating_rate_q_per_s * total_s;
    /* Sorensen-Molmer heating infidelity ~ 0.5 * heating_rate * gate_time_s + 0.25 * eta^4 * nbar^2 */
    double infid = 0.5 * heating_rate_q_per_s * (gate_time_us * 1e-6) +
                   0.25 * pow(lamb_dicke_eta, 4.0) * nbar * nbar;
    out->motional_heating_quanta = nbar;
    out->ms_gate_fidelity = (infid < 1.0) ? (1.0 - infid) : 0.0;
    return 0;
}

double _Complex moonlab_photonic_permanent_ryser(size_t n, const double _Complex* mat) {
    if (n == 0u || n > 16u || !mat) return 0.0;
    uint32_t limit = 1u << n;
    double _Complex total = 0.0;
    for (uint32_t mask = 1u; mask < limit; ++mask) {
        double _Complex prod = 1.0;
        for (size_t i = 0; i < n; ++i) {
            double _Complex rsum = 0.0;
            for (size_t j = 0; j < n; ++j) {
                if ((mask >> j) & 1u) rsum += mat[i * n + j];
            }
            prod *= rsum;
        }
        int pop = __builtin_popcount(mask);
        double sign = (((int)n - pop) & 1) ? -1.0 : 1.0;
        total += sign * prod;
    }
    return total;
}

double moonlab_photonic_gkp_logical_error(double squeezing_db, double photon_loss_prob) {
    if (squeezing_db <= 0.0) return 0.5;
    /* Effective Gaussian variance sigma^2 = 0.5 * 10^(-dB/10) + photon_loss_prob / (1 - photon_loss_prob)
     * GKP square-lattice logical error ~ erfc(sqrt(pi) / (2 * sqrt(2) * sigma))! */
    double delta2 = 0.5 * pow(10.0, -squeezing_db / 10.0);
    double loss_var = (photon_loss_prob < 0.99) ? (photon_loss_prob / (1.0 - photon_loss_prob)) : 100.0;
    double sigma = sqrt(delta2 + loss_var);
    return erfc(sqrt(M_PI) / (2.0 * sqrt(2.0) * sigma));
}
