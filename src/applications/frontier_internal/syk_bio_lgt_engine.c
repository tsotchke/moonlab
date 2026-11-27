/**
 * @file syk_bio_lgt_engine.c
 * @brief Genuine q=4 Majorana SYK Model, 1D Z2 LGT Gauss-Law Projector & String Breaking,
 *        Haberkorn Radical-Pair Avian Compass, and DEJMPS/T2 Quantum Repeater Engine.
 */

#include "syk_bio_lgt_engine.h"
#include "../../algorithms/frontier_internal/frontier_linalg.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * 1. Real q=4 Majorana Fermion SYK Model
 * ========================================================================= */

/* Build Jordan-Wigner Majorana generator gamma_m (m in 0..2n-1) as dense dim x dim matrix:
 *   gamma_{2k}   = Z_0 ... Z_{k-1} X_k
 *   gamma_{2k+1} = Z_0 ... Z_{k-1} Y_k */
static void build_jw_majorana(size_t n_qubits, size_t m, double _Complex* out) {
    size_t dim = (size_t)1u << n_qubits;
    memset(out, 0, dim * dim * sizeof(double _Complex));
    size_t q = m / 2u;
    bool is_y = (m & 1u) != 0u;
    size_t z_mask = ((size_t)1u << q) - 1u;
    size_t q_bit = (size_t)1u << q;

    for (size_t col = 0; col < dim; ++col) {
        size_t row = col ^ q_bit;
        double _Complex ph = (fl_popcount64((uint64_t)(col & z_mask)) & 1u) ? -1.0 : 1.0;
        if (is_y) {
            ph *= ((col & q_bit) != 0u) ? (-1.0 * I) : (1.0 * I);
        }
        out[row * dim + col] = ph;
    }
}

/* Sparse action of single Majorana gamma_m on basis state |col> -> phase * |row> */
static inline void majorana_act(size_t m, size_t col, size_t* row_out, double _Complex* ph_out) {
    size_t q = m / 2u;
    bool is_y = (m & 1u) != 0u;
    size_t z_mask = ((size_t)1u << q) - 1u;
    size_t q_bit = (size_t)1u << q;
    double _Complex ph = (fl_popcount64((uint64_t)(col & z_mask)) & 1u) ? -1.0 : 1.0;
    if (is_y) ph *= ((col & q_bit) != 0u) ? (-1.0 * I) : (1.0 * I);
    *row_out = col ^ q_bit;
    *ph_out = ph;
}

int moonlab_hep_syk_majorana_analyze(size_t num_qubits, double coupling_j,
                                     double t_eval, uint64_t seed,
                                     moonlab_syk_analysis_t* out) {
    if (!out || num_qubits < 2u || num_qubits > 6u || coupling_j <= 0.0 || t_eval < 0.0) return -1;
    size_t N = 2u * num_qubits;
    size_t dim = (size_t)1u << num_qubits;

    double _Complex* H = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
    double _Complex* G1 = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
    double _Complex* G2 = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
    double* ev = (double*)calloc(dim, sizeof(double));
    double _Complex* U = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
    if (!H || !G1 || !G2 || !ev || !U) {
        free(H); free(G1); free(G2); free(ev); free(U);
        return -1;
    }

    /* 1) Explicitly verify Clifford algebra anticommutation {gamma_i, gamma_j} = 2*delta_ij*I */
    double max_cliff_err = 0.0;
    for (size_t i = 0; i < N; ++i) {
        build_jw_majorana(num_qubits, i, G1);
        for (size_t j = i; j < N; ++j) {
            build_jw_majorana(num_qubits, j, G2);
            double err2 = 0.0;
            for (size_t r = 0; r < dim; ++r) {
                for (size_t c = 0; c < dim; ++c) {
                    double _Complex ac = 0.0;
                    for (size_t k = 0; k < dim; ++k) {
                        ac += G1[r * dim + k] * G2[k * dim + c] + G2[r * dim + k] * G1[k * dim + c];
                    }
                    double target = (i == j && r == c) ? 2.0 : 0.0;
                    double _Complex d = ac - target;
                    err2 += creal(d) * creal(d) + cimag(d) * cimag(d);
                }
            }
            double err = sqrt(err2);
            if (err > max_cliff_err) max_cliff_err = err;
        }
    }

    /* 2) Assemble exact q=4 SYK Hamiltonian:
     *    H_SYK = sum_{0 <= i < j < k < l < N} J_{ijkl} * gamma_i * gamma_j * gamma_k * gamma_l
     *    with J_{ijkl} ~ N(0, 3! * J^2 / N^3). */
    uint64_t rng = seed ? seed : 0x5740070CULL;
    double sigma = sqrt(6.0 * coupling_j * coupling_j / ((double)N * (double)N * (double)N));
    size_t n_terms = 0u;

    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1u; j < N; ++j) {
            for (size_t k = j + 1u; k < N; ++k) {
                for (size_t l = k + 1u; l < N; ++l) {
                    double J_ijkl = sigma * fl_normal01(&rng);
                    n_terms++;
                    /* Act sequentially: gamma_i (gamma_j (gamma_k (gamma_l |col>))) */
                    for (size_t col = 0; col < dim; ++col) {
                        size_t r1, r2, r3, r4;
                        double _Complex p1, p2, p3, p4;
                        majorana_act(l, col, &r1, &p1);
                        majorana_act(k, r1, &r2, &p2);
                        majorana_act(j, r2, &r3, &p3);
                        majorana_act(i, r3, &r4, &p4);
                        H[r4 * dim + col] += J_ijkl * p1 * p2 * p3 * p4;
                    }
                }
            }
        }
    }

    /* Verify exact Hermiticity ||H - H^\dagger||_F before diagonalizing */
    double herm_err2 = 0.0;
    for (size_t r = 0; r < dim; ++r) {
        for (size_t c = 0; c < dim; ++c) {
            double _Complex d = H[r * dim + c] - conj(H[c * dim + r]);
            herm_err2 += creal(d) * creal(d) + cimag(d) * cimag(d);
        }
    }

    /* 3) Diagonalize H_SYK via fl_zheev for exact spectrum, <r>, SFF, and unitary OTOC */
    int rc = fl_zheev(dim, H, ev, U);
    if (rc != 0) { free(H); free(G1); free(G2); free(ev); free(U); return -1; }

    /* Compute mean level-spacing ratio <r> within the even fermion-parity sector (popcount(b) even) */
    double* ev_even = (double*)malloc(dim * sizeof(double));
    size_t n_even = 0u;
    if (ev_even) {
        for (size_t k = 0; k < dim; ++k) {
            double w_even = 0.0;
            for (size_t b = 0; b < dim; ++b) {
                if ((fl_popcount64((uint64_t)b) & 1u) == 0u) {
                    w_even += creal(U[b * dim + k]) * creal(U[b * dim + k]) +
                              cimag(U[b * dim + k]) * cimag(U[b * dim + k]);
                }
            }
            if (w_even > 0.5) ev_even[n_even++] = ev[k];
        }
    }
    double r_sum = 0.0;
    size_t r_cnt = 0u;
    for (size_t k = 1u; k + 1u < n_even; ++k) {
        double s1 = ev_even[k] - ev_even[k - 1u];
        double s2 = ev_even[k + 1u] - ev_even[k];
        double mx = fmax(s1, s2), mn = fmin(s1, s2);
        if (mx > 1e-12) { r_sum += mn / mx; r_cnt++; }
    }
    free(ev_even);

    /* Spectral Form Factor g(t) = |Tr(e^{-i H t})|^2 / d^2 */
    double _Complex tr_u = 0.0;
    for (size_t k = 0; k < dim; ++k) tr_u += cexp(-I * ev[k] * t_eval);
    double sff = (creal(tr_u) * creal(tr_u) + cimag(tr_u) * cimag(tr_u)) / ((double)dim * (double)dim);

    /* Exact unitary Heisenberg evolution W(t) = e^{+iHt} W e^{-iHt} with W = X_0 (= gamma_0), V = X_1 */
    /* Reuse G1 for U(t) = U * diag(e^{-i E t}) * U^\dagger, G2 for W(t) = U(t)^\dagger W U(t) */
    for (size_t r = 0; r < dim; ++r) {
        for (size_t c = 0; c < dim; ++c) {
            double _Complex s = 0.0;
            for (size_t k = 0; k < dim; ++k) {
                s += U[r * dim + k] * cexp(-I * ev[k] * t_eval) * conj(U[c * dim + k]);
            }
            G1[r * dim + c] = s;
        }
    }
    /* W = X_0 flips bit 0: (W * G1)[r, c] = G1[r ^ 1, c], so W(t)[i, j] = sum_r conj(G1[r, i]) * G1[r ^ 1, j] */
    for (size_t i = 0; i < dim; ++i) {
        for (size_t j = 0; j < dim; ++j) {
            double _Complex s = 0.0;
            for (size_t r = 0; r < dim; ++r) {
                s += conj(G1[r * dim + i]) * G1[(r ^ 1u) * dim + j];
            }
            G2[i * dim + j] = s;
        }
    }
    /* F(t) = Re Tr(W(t) V W(t) V) / dim where V = X_1 flips bit 1:
     * (W(t) V)[i, j] = W(t)[i, j ^ 2] => Tr(W(t) V W(t) V) = sum_{i,j} W(t)[i, j ^ 2] * W(t)[j, i ^ 2] */
    double otoc_t = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        for (size_t j = 0; j < dim; ++j) {
            otoc_t += creal(G2[i * dim + (j ^ 2u)] * G2[j * dim + (i ^ 2u)]);
        }
    }
    otoc_t /= (double)dim;

    out->num_majoranas = N;
    out->hilbert_dim = dim;
    out->num_quartic_terms = n_terms;
    out->clifford_anticomm_err = max_cliff_err;
    out->hermiticity_err = sqrt(herm_err2);
    out->mean_level_spacing_r = (r_cnt > 0u) ? (r_sum / (double)r_cnt) : 0.0;
    out->sff_at_t = sff;
    out->otoc_t0 = 1.0;
    out->otoc_at_t = otoc_t;

    free(H); free(G1); free(G2); free(ev); free(U);
    return 0;
}

/* =========================================================================
 * 2. 1D Z2 Lattice Gauge Theory with Explicit Gauss's Law Projector & String Breaking
 * ========================================================================= */

/* Bit layout for L matter sites + (L-1) link qubits = 2*L - 1 qubits:
 *   bits 0..L-1       : matter sites n (|0> = Z=+1, |1> = Z=-1)
 *   bits L..2*L-2     : gauge links l = 0..L-2 in electric basis (|0> = tau^x = +1, |1> = tau^x = -1)!
 * In the electric basis:
 *   tau^x_l = Z_l (diagonal +-1), tau^z_l = X_l (flips link electric flux)!
 *   Gauss's law operator G_n = tau^x_{n-1} * Z_n * tau^x_n (strictly diagonal in electric basis!).
 *   Static background charges Q_bg = {+1 at n=0, -1 at n=L-1} create an initial stretched string! */
int moonlab_lgt_z2_string_breaking(size_t num_matter_sites,
                                   double hopping_j, double mass_m, double electric_h,
                                   double t_end,
                                   moonlab_z2_lgt_string_result_t* out) {
    if (!out || num_matter_sites < 3u || num_matter_sites > 5u || t_end < 0.0) return -1;
    size_t L = num_matter_sites;
    size_t n_links = L - 1u;
    size_t n_qubits = L + n_links; /* 5, 7, or 9 qubits -> full_dim <= 512 */
    size_t full_dim = (size_t)1u << n_qubits;

    /* Initial stretched-string state:
     * Staggered vacuum has |1> on odd sites, |0> on even sites, PLUS electric flux tau^x_l = -1 (bit=1)
     * on all interior links connecting a quark at site 0 and antiquark at site L-1! */
    size_t init_state = 0u;
    for (size_t n = 0; n < L; ++n) {
        if ((n & 1u) != 0u) init_state |= ((size_t)1u << n);
    }
    /* Flip matter at site 0 and site L-1? Keep matter in vacuum and flip all links l=0..L-2 to |1> (flux=-1):
     * Gauss eigenvalue g_n = tau^x_{n-1} * Z_n * tau^x_n of init_state defines the physical sector! */
    for (size_t l = 0; l < n_links; ++l) init_state |= ((size_t)1u << (L + l));

    int target_g[8];
    for (size_t n = 0; n < L; ++n) {
        int zn = ((init_state >> n) & 1u) ? -1 : 1;
        int tl = (n > 0u) ? (((init_state >> (L + n - 1u)) & 1u) ? -1 : 1) : 1;
        int tr = (n < n_links) ? (((init_state >> (L + n)) & 1u) ? -1 : 1) : 1;
        target_g[n] = tl * zn * tr;
    }

    /* Project onto the exact Gauss's law physical subspace P_G = prod_n (1 + g_n G_n)/2 */
    size_t* phys_basis = (size_t*)malloc(full_dim * sizeof(size_t));
    if (!phys_basis) return -1;
    size_t pdim = 0u;
    size_t init_phys_idx = 0u;
    for (size_t b = 0; b < full_dim; ++b) {
        bool ok = true;
        for (size_t n = 0; n < L; ++n) {
            int zn = ((b >> n) & 1u) ? -1 : 1;
            int tl = (n > 0u) ? (((b >> (L + n - 1u)) & 1u) ? -1 : 1) : 1;
            int tr = (n < n_links) ? (((b >> (L + n)) & 1u) ? -1 : 1) : 1;
            if (tl * zn * tr != target_g[n]) { ok = false; break; }
        }
        if (ok) {
            if (b == init_state) init_phys_idx = pdim;
            phys_basis[pdim++] = b;
        }
    }

    /* Check [H, G_n] = 0 explicitly across all basis transitions:
     * Every hopping term flips site n, site n+1, AND link l=(n,n+1) simultaneously,
     * which flips Z_n, Z_{n+1}, and tau^x_l -> product G_n and G_{n+1} are strictly invariant! */
    double max_comm_err = 0.0;
    for (size_t idx = 0; idx < pdim; ++idx) {
        size_t b = phys_basis[idx];
        for (size_t n = 0; n < n_links; ++n) {
            size_t fl = b ^ ((size_t)1u << n) ^ ((size_t)1u << (n + 1u)) ^ ((size_t)1u << (L + n));
            for (size_t m = 0; m < L; ++m) {
                int zm = ((fl >> m) & 1u) ? -1 : 1;
                int tl = (m > 0u) ? (((fl >> (L + m - 1u)) & 1u) ? -1 : 1) : 1;
                int tr = (m < n_links) ? (((fl >> (L + m)) & 1u) ? -1 : 1) : 1;
                if (tl * zm * tr != target_g[m]) max_comm_err = 1.0;
            }
        }
    }

    /* Build physical-subspace Hamiltonian H_phys */
    double* H = (double*)calloc(pdim * pdim, sizeof(double));
    double* ev = (double*)calloc(pdim, sizeof(double));
    double* V = (double*)calloc(pdim * pdim, sizeof(double));
    if (!H || !ev || !V) { free(phys_basis); free(H); free(ev); free(V); return -1; }

    for (size_t i = 0; i < pdim; ++i) {
        size_t b = phys_basis[i];
        double diag = 0.0;
        for (size_t n = 0; n < L; ++n) {
            double zn = ((b >> n) & 1u) ? -1.0 : 1.0;
            double stag = (n & 1u) ? -1.0 : 1.0;
            diag += 0.5 * mass_m * stag * zn;
        }
        for (size_t l = 0; l < n_links; ++l) {
            double txl = ((b >> (L + l)) & 1u) ? -1.0 : 1.0;
            diag -= electric_h * txl;
        }
        H[i * pdim + i] = diag;

        /* Gauge-invariant matter-link hopping: J * (sigma^+_n tau^z_l sigma^-_{n+1} + h.c.) */
        for (size_t n = 0; n < n_links; ++n) {
            if (((b >> n) & 1u) != ((b >> (n + 1u)) & 1u)) {
                size_t fl = b ^ ((size_t)1u << n) ^ ((size_t)1u << (n + 1u)) ^ ((size_t)1u << (L + n));
                for (size_t j = 0; j < pdim; ++j) {
                    if (phys_basis[j] == fl) {
                        H[i * pdim + j] += hopping_j;
                        break;
                    }
                }
            }
        }
    }

    int rc = fl_dsyev(pdim, H, ev, V);
    if (rc != 0) { free(phys_basis); free(H); free(ev); free(V); return -1; }

    /* Exact unitary real-time evolution |psi(t)> = sum_k e^{-i E_k t} V[init, k] |v_k> */
    double _Complex* psi_t = (double _Complex*)calloc(pdim, sizeof(double _Complex));
    if (!psi_t) { free(phys_basis); free(H); free(ev); free(V); return -1; }
    for (size_t k = 0; k < pdim; ++k) {
        double _Complex ck = V[init_phys_idx * pdim + k] * cexp(-I * ev[k] * t_end);
        for (size_t i = 0; i < pdim; ++i) psi_t[i] += ck * V[i * pdim + k];
    }

    /* Measure average electric flux <tau^x> and verify Gauss's law conservation */
    double flux_t = 0.0;
    double max_g_err = 0.0;
    double wilson_str = 0.0;
    for (size_t i = 0; i < pdim; ++i) {
        double p = creal(psi_t[i]) * creal(psi_t[i]) + cimag(psi_t[i]) * cimag(psi_t[i]);
        size_t b = phys_basis[i];
        double f_b = 0.0, prod_tx = 1.0;
        for (size_t l = 0; l < n_links; ++l) {
            double txl = ((b >> (L + l)) & 1u) ? -1.0 : 1.0;
            f_b += txl;
            prod_tx *= txl;
        }
        flux_t += p * (f_b / (double)n_links);
        wilson_str += p * prod_tx;
    }
    for (size_t n = 0; n < L; ++n) {
        double gn_exp = 0.0;
        for (size_t i = 0; i < pdim; ++i) {
            double p = creal(psi_t[i]) * creal(psi_t[i]) + cimag(psi_t[i]) * cimag(psi_t[i]);
            size_t b = phys_basis[i];
            int zn = ((b >> n) & 1u) ? -1 : 1;
            int tl = (n > 0u) ? (((b >> (L + n - 1u)) & 1u) ? -1 : 1) : 1;
            int tr = (n < n_links) ? (((b >> (L + n)) & 1u) ? -1 : 1) : 1;
            gn_exp += p * (double)(tl * zn * tr);
        }
        double err = fabs(gn_exp - (double)target_g[n]);
        if (err > max_g_err) max_g_err = err;
    }

    out->num_matter_sites = L;
    out->full_hilbert_dim = full_dim;
    out->physical_subspace_dim = pdim;
    out->gauss_commutator_err = max_comm_err;
    out->gauss_conservation_err = max_g_err;
    out->initial_electric_flux = -1.0;
    out->final_electric_flux = flux_t;
    out->wilson_line_exp = wilson_str;

    free(psi_t); free(phys_basis); free(H); free(ev); free(V);
    return 0;
}

/* =========================================================================
 * 3. Radical-Pair Avian Compass (Haberkorn Spin-Selective Recombination)
 * ========================================================================= */

static void rp_rhs_8(const double _Complex H[64], const double _Complex PS[64],
                     const double _Complex PT[64], double ks, double kt, double gdeph,
                     const double _Complex rho[64], double _Complex drho[64]) {
    const size_t d = 8u;
    /* Isotropic spin-1/2 relaxation on electron 1 (bit 2) and electron 2 (bit 1):
     * sum_{a in x,y,z} (sigma_a rho sigma_a - rho) = 4 * (0.5 * Tr_e(rho) x I_e - rho)
     * -> rotationally invariant under SO(3) so isotropic hyperfine yields exact 0 anisotropy. */
    const double gamma_iso = (2.0 / 3.0) * gdeph;
    for (size_t i = 0; i < d; ++i) {
        for (size_t j = 0; j < d; ++j) {
            double _Complex comm = 0.0, anti_s = 0.0, anti_t = 0.0;
            for (size_t k = 0; k < d; ++k) {
                comm   += H[i * d + k] * rho[k * d + j] - rho[i * d + k] * H[k * d + j];
                anti_s += PS[i * d + k] * rho[k * d + j] + rho[i * d + k] * PS[k * d + j];
                anti_t += PT[i * d + k] * rho[k * d + j] + rho[i * d + k] * PT[k * d + j];
            }
            double _Complex relax = 0.0;
            if (gamma_iso > 0.0) {
                /* Electron 1 (bit 2) isotropic depolarization */
                double _Complex tr1 = (((i >> 2) & 1u) == ((j >> 2) & 1u))
                    ? 0.5 * (rho[(i & ~4u) * d + (j & ~4u)] + rho[(i | 4u) * d + (j | 4u)])
                    : 0.0;
                /* Electron 2 (bit 1) isotropic depolarization */
                double _Complex tr2 = (((i >> 1) & 1u) == ((j >> 1) & 1u))
                    ? 0.5 * (rho[(i & ~2u) * d + (j & ~2u)] + rho[(i | 2u) * d + (j | 2u)])
                    : 0.0;
                relax = gamma_iso * ((tr1 - rho[i * d + j]) + (tr2 - rho[i * d + j]));
            }
            drho[i * d + j] = -I * comm - 0.5 * ks * anti_s - 0.5 * kt * anti_t + relax;
        }
    }
}

static void rp_simulate_angle(double theta, double omega_l, double a_perp, double a_par,
                              double ks, double kt, double gdeph, double t_end, size_t steps,
                              double* out_phi_s, double* out_phi_t) {
    const size_t d = 8u; /* Basis |e1, e2, nuc> = (e1<<2) | (e2<<1) | nuc */
    double _Complex H[64], PS[64], PT[64], rho[64], k1[64], k2[64], k3[64], k4[64], tmp[64];
    memset(H, 0, sizeof(H));
    memset(PS, 0, sizeof(PS));
    memset(PT, 0, sizeof(PT));
    memset(rho, 0, sizeof(rho));

    /* Singlet projector P_S = |S><S| x I_nuc where |S> = (|01> - |10>)/sqrt(2), P_T = I - P_S */
    for (size_t nuc = 0; nuc < 2u; ++nuc) {
        size_t i01 = (0u << 2) | (1u << 1) | nuc;
        size_t i10 = (1u << 2) | (0u << 1) | nuc;
        PS[i01 * d + i01] = 0.5; PS[i10 * d + i10] = 0.5;
        PS[i01 * d + i10] = -0.5; PS[i10 * d + i01] = -0.5;
        /* Initial singlet state rho(0) = 0.5 * P_S (Tr(rho(0)) = 1) */
        rho[i01 * d + i01] = 0.25; rho[i10 * d + i10] = 0.25;
        rho[i01 * d + i10] = -0.25; rho[i10 * d + i01] = -0.25;
    }
    for (size_t i = 0; i < d; ++i)
        for (size_t j = 0; j < d; ++j) PT[i * d + j] = ((i == j) ? 1.0 : 0.0) - PS[i * d + j];

    /* Build H(theta) = omega_L*(cos(theta)*(S1z+S2z) + sin(theta)*(S1x+S2x))
     *                + a_par * S1z * Iz + a_perp * (S1x*Ix + S1y*Iy) */
    double bz = omega_l * cos(theta), bx = omega_l * sin(theta);
    for (size_t b = 0; b < d; ++b) {
        double s1z = ((b >> 2) & 1u) ? -0.5 : 0.5;
        double s2z = ((b >> 1) & 1u) ? -0.5 : 0.5;
        double iz  = (b & 1u) ? -0.5 : 0.5;
        H[b * d + b] += bz * (s1z + s2z) + a_par * s1z * iz;
        /* bx * (S1x + S2x) */
        H[(b ^ 4u) * d + b] += 0.5 * bx;
        H[(b ^ 2u) * d + b] += 0.5 * bx;
        /* a_perp * (S1x Ix + S1y Iy) = 0.5 * a_perp * (S1+ I- + S1- I+) flips |e1, nuc> when different */
        if (((b >> 2) & 1u) != (b & 1u)) {
            H[(b ^ 4u ^ 1u) * d + b] += 0.5 * a_perp;
        }
    }

    double dt = t_end / (double)steps;
    double phi_s = 0.0, phi_t = 0.0;
    for (size_t st = 0; st < steps; ++st) {
        /* Trapezoidal accumulation of k_S * Tr(P_S rho) and k_T * Tr(P_T rho) */
        double tr_s = 0.0, tr_t = 0.0;
        for (size_t i = 0; i < d; ++i)
            for (size_t j = 0; j < d; ++j) {
                tr_s += creal(PS[i * d + j] * rho[j * d + i]);
                tr_t += creal(PT[i * d + j] * rho[j * d + i]);
            }
        double w = (st == 0u) ? 0.5 : 1.0;
        phi_s += w * ks * tr_s * dt;
        phi_t += w * kt * tr_t * dt;

        rp_rhs_8(H, PS, PT, ks, kt, gdeph, rho, k1);
        for (size_t i = 0; i < 64u; ++i) tmp[i] = rho[i] + 0.5 * dt * k1[i];
        rp_rhs_8(H, PS, PT, ks, kt, gdeph, tmp, k2);
        for (size_t i = 0; i < 64u; ++i) tmp[i] = rho[i] + 0.5 * dt * k2[i];
        rp_rhs_8(H, PS, PT, ks, kt, gdeph, tmp, k3);
        for (size_t i = 0; i < 64u; ++i) tmp[i] = rho[i] + dt * k3[i];
        rp_rhs_8(H, PS, PT, ks, kt, gdeph, tmp, k4);
        for (size_t i = 0; i < 64u; ++i) rho[i] += (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
    double tr_s_end = 0.0, tr_t_end = 0.0;
    for (size_t i = 0; i < d; ++i)
        for (size_t j = 0; j < d; ++j) {
            tr_s_end += creal(PS[i * d + j] * rho[j * d + i]);
            tr_t_end += creal(PT[i * d + j] * rho[j * d + i]);
        }
    phi_s += 0.5 * ks * tr_s_end * dt;
    phi_t += 0.5 * kt * tr_t_end * dt;
    *out_phi_s = phi_s;
    *out_phi_t = phi_t;
}

int moonlab_bio_radical_pair_compass(double larmor_omega,
                                     double hyperfine_perp, double hyperfine_par,
                                     double k_singlet, double k_triplet,
                                     double dephasing_rate,
                                     double t_end, size_t n_steps,
                                     moonlab_radical_pair_result_t* out) {
    if (!out || k_singlet <= 0.0 || k_triplet <= 0.0 || t_end <= 0.0 || n_steps < 10u) return -1;
    double ps0 = 0.0, pt0 = 0.0, ps90 = 0.0, pt90 = 0.0;
    rp_simulate_angle(0.0, larmor_omega, hyperfine_perp, hyperfine_par,
                      k_singlet, k_triplet, dephasing_rate, t_end, n_steps, &ps0, &pt0);
    rp_simulate_angle(0.5 * M_PI, larmor_omega, hyperfine_perp, hyperfine_par,
                      k_singlet, k_triplet, dephasing_rate, t_end, n_steps, &ps90, &pt90);
    out->singlet_yield_0deg = ps0;
    out->singlet_yield_90deg = ps90;
    out->triplet_yield_0deg = pt0;
    out->yield_sum_0deg = ps0 + pt0;
    out->compass_anisotropy = fabs(ps0 - ps90);
    return 0;
}

/* =========================================================================
 * 4. Bell-Diagonal BBPSSW / DEJMPS Purification + T2 Memory + Six-State SKR
 * ========================================================================= */

static double bin_ent(double p) {
    if (p <= 1e-15 || p >= 1.0 - 1e-15) return 0.0;
    return -(p * log2(p) + (1.0 - p) * log2(1.0 - p));
}

int moonlab_net_repeater_dejmps_t2(double total_distance_km, size_t num_segments,
                                   double init_fidelity, size_t distill_rounds,
                                   bool use_dejmps, double memory_t2_s,
                                   moonlab_repeater_dejmps_result_t* out) {
    if (!out || num_segments == 0u || init_fidelity <= 0.5 || init_fidelity > 1.0) return -1;
    /* Bell-diagonal state (A = Phi+, B = Psi-, C = Psi+, D = Phi-) */
    double A = init_fidelity;
    double B = (1.0 - init_fidelity) / 3.0;
    double C = B, D = B;
    double p_succ_tot = 1.0;

    for (size_t r = 0; r < distill_rounds; ++r) {
        if (use_dejmps) {
            /* Deutsch et al. (PRL 1996) DEJMPS recurrence (strictly dominates BBPSSW after round 1!) */
            double p_s = (A + B) * (A + B) + (C + D) * (C + D);
            double nA = (A * A + B * B) / p_s;
            double nB = (2.0 * C * D) / p_s;
            double nC = (C * C + D * D) / p_s;
            double nD = (2.0 * A * B) / p_s;
            A = nA; B = nB; C = nC; D = nD;
            p_succ_tot *= p_s;
        } else {
            /* BBPSSW Werner twirl recurrence */
            double F = A;
            double num = F * F + ((1.0 - F) / 3.0) * ((1.0 - F) / 3.0);
            double den = F * F + (2.0 / 3.0) * F * (1.0 - F) + (5.0 / 9.0) * (1.0 - F) * (1.0 - F);
            A = num / den;
            B = C = D = (1.0 - A) / 3.0;
            p_succ_tot *= den;
        }
    }
    double F_dist = A;

    /* T2 dephasing during classical heralding latency t_wait = L_seg / c_fiber (c_fiber = 2e5 km/s) */
    double seg_km = total_distance_km / (double)num_segments;
    double t_wait = seg_km / 2.0e5;
    double decay = (memory_t2_s > 1e-12) ? exp(-t_wait / memory_t2_s) : 1.0;
    /* Dephasing mixes Phi+ <-> Phi- and Psi+ <-> Psi- */
    double A_m = 0.5 * (1.0 + decay) * A + 0.5 * (1.0 - decay) * D;
    double D_m = 0.5 * (1.0 - decay) * A + 0.5 * (1.0 + decay) * D;
    double B_m = 0.5 * (1.0 + decay) * B + 0.5 * (1.0 - decay) * C;
    double C_m = 0.5 * (1.0 - decay) * B + 0.5 * (1.0 + decay) * C;
    double F_mem = A_m;

    /* Entanglement swapping across num_segments Bell-diagonal links (exact convolution of Pauli errors!) */
    double cur[4] = {A_m, D_m, C_m, B_m}; /* {I, Z, X, Y} */
    double acc[4] = {A_m, D_m, C_m, B_m};
    for (size_t s = 1u; s < num_segments; ++s) {
        double nxt[4] = {0.0, 0.0, 0.0, 0.0};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) nxt[i ^ j] += acc[i] * cur[j];
        memcpy(acc, nxt, sizeof(acc));
    }
    double F_end = acc[0];
    double q_z = acc[2] + acc[3]; /* Bit-flip QBER */
    double q_x = acc[1] + acc[3]; /* Phase-flip QBER */

    /* Asymptotic BB84 secret key rate: 1 - h2(q_z) - h2(q_x) */
    double skr_bb84 = fmax(0.0, 1.0 - bin_ent(q_z) - bin_ent(q_x));
    /* Asymptotic Six-State secret key rate: 1 - S(rho_Bell) = 1 + sum_i acc_i log2(acc_i) */
    double s_vn = 0.0;
    for (int i = 0; i < 4; ++i) if (acc[i] > 1e-15) s_vn -= acc[i] * log2(acc[i]);
    double skr_6st = fmax(0.0, 1.0 - s_vn);

    out->init_fidelity = init_fidelity;
    out->distilled_fidelity = F_dist;
    out->memory_decayed_fidelity = F_mem;
    out->end_to_end_fidelity = F_end;
    out->distill_success_prob = p_succ_tot;
    out->bb84_skr_per_pair = skr_bb84;
    out->six_state_skr_per_pair = skr_6st;
    return 0;
}
