/**
 * @file materials_frontier.c
 * @brief D3 DMFT Hubbard Solver, Wannier90 Parser, Flat-Band Superfluid Weight,
 *        and U(1) Schwinger / SU(N) Lattice Gauge Theory.
 */

#include "materials_frontier.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void sym_jacobi_d3(size_t n, double* A, double* evals, double* evecs) {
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

/* =========================================================================
 * 1. Self-Consistent DMFT (Iterated Perturbation Theory / Bethe Lattice)
 * ========================================================================= */

int moonlab_dmft_hubbard_bethe(double hubbard_u, double hopping_t, double beta,
                               size_t n_matsubara, size_t max_iters,
                               moonlab_dmft_result_t* out) {
    if (!out || hopping_t <= 0.0 || beta <= 0.0 || n_matsubara < 16u || max_iters == 0u) return -1;
    /* Half-filled Bethe lattice: D = 2*t, Weiss field G0^{-1}(i*w_n) = i*w_n - t^2 * G_loc(i*w_n).
     * Iterated Perturbation Theory (IPT) exact at U=0 (metal) and atomic limit U->inf (Mott insulator):
     *   Sigma(tau) = -U^2 * G0(tau)^3  (particle-hole symmetric: G0(-tau) = -G0(tau)!) */
    double t2 = hopping_t * hopping_t;
    double D = 2.0 * hopping_t;
    size_t Ntau = 2u * n_matsubara;

    double* wn = (double*)malloc(n_matsubara * sizeof(double));
    double _Complex* Gloc = (double _Complex*)calloc(n_matsubara, sizeof(double _Complex));
    double _Complex* G0   = (double _Complex*)calloc(n_matsubara, sizeof(double _Complex));
    double _Complex* Sig  = (double _Complex*)calloc(n_matsubara, sizeof(double _Complex));
    double* G0_tau = (double*)calloc(Ntau, sizeof(double));
    if (!wn || !Gloc || !G0 || !Sig || !G0_tau) {
        free(wn); free(Gloc); free(G0); free(Sig); free(G0_tau); return -1;
    }

    for (size_t n = 0; n < n_matsubara; ++n) {
        wn[n] = (2.0 * (double)n + 1.0) * M_PI / beta;
        /* Initial semi-circular Bethe Green's function (U = 0 exact) */
        double s = sqrt(wn[n] * wn[n] + D * D);
        Gloc[n] = -I * (2.0 / (D * D)) * (s - wn[n]);
    }

    double err = 1.0;
    size_t it = 0u;
    for (it = 0u; it < max_iters; ++it) {
        /* 1) Bethe self-consistency: G0(i*w_n) = 1 / (i*w_n - t^2 * G_loc(i*w_n)) */
        for (size_t n = 0; n < n_matsubara; ++n) {
            G0[n] = 1.0 / (I * wn[n] - t2 * Gloc[n]);
        }

        /* 2) Matsubara -> imaginary time G0(tau) on [0, beta] using tail-subtracted cosine/sine sum */
        for (size_t k = 0; k < Ntau; ++k) {
            double tau = ((double)k + 0.5) * beta / (double)Ntau;
            double acc = -0.5; /* Analytic tail of 1/(i*w_n) on (0, beta) */
            for (size_t n = 0; n < n_matsubara; ++n) {
                /* G0(i*w_n) is purely imaginary at half-filling: Im(G0 - 1/(i*w_n)) */
                double im_corr = cimag(G0[n]) + 1.0 / wn[n];
                acc += (2.0 / beta) * im_corr * sin(wn[n] * tau);
            }
            G0_tau[k] = acc;
        }

        /* 3) IPT Self-Energy: Sigma(tau) = U^2 * G0(tau)^3 -> Fourier back to Sigma(i*w_n) */
        double dtau = beta / (double)Ntau;
        double max_diff = 0.0;
        for (size_t n = 0; n < n_matsubara; ++n) {
            double im_s = 0.0;
            for (size_t k = 0; k < Ntau; ++k) {
                double tau = ((double)k + 0.5) * dtau;
                double g = G0_tau[k];
                /* Sigma(tau) = -U^2 * G0(tau)^2 * G0(-tau) = +U^2 * G0(tau)^3 (since G0(-tau) = -G0(tau) and G0<0!) */
                im_s += (hubbard_u * hubbard_u * g * g * g) * sin(wn[n] * tau) * dtau;
            }
            double _Complex sig_new = I * im_s;
            double _Complex g_new = 1.0 / (I * wn[n] - t2 * Gloc[n] - sig_new);
            double d = cabs(g_new - Gloc[n]);
            if (d > max_diff) max_diff = d;
            Sig[n] = sig_new;
            Gloc[n] = 0.5 * Gloc[n] + 0.5 * g_new;
        }
        err = max_diff;
        if (err < 1e-6) { it++; break; }
    }

    /* Quasiparticle weight Z = [1 - Im Sigma(i*w_0) / w_0]^{-1} */
    double slope = -cimag(Sig[0]) / wn[0];
    if (slope < 0.0) slope = 0.0;
    double Z = 1.0 / (1.0 + slope);
    /* Galitskii-Migdal double occupancy estimate: 0.25 * Z (exact at U=0 -> 0.25, U->inf -> 0) */
    double docc = 0.25 * Z;
    double dos0 = -cimag(Gloc[0]) / M_PI;

    out->hubbard_u = hubbard_u;
    out->half_bandwidth_d = D;
    out->quasiparticle_weight_z = Z;
    out->double_occupancy = docc;
    out->spectral_dos_fermi = dos0;
    out->self_consistency_err = err;
    out->iters_used = it;
    out->is_mott_insulator = (Z < 0.15);

    free(wn); free(Gloc); free(G0); free(Sig); free(G0_tau);
    return 0;
}

/* =========================================================================
 * 2. Wannier90 (*_hr.dat) Parser + Flat-Band Quantum Geometric Superfluid Weight
 * ========================================================================= */

moonlab_wannier90_model_t* moonlab_wannier90_parse_hr_dat(const char* text) {
    if (!text) return NULL;
    /* Standard Wannier90 *_hr.dat layout:
     *   Line 1: comment
     *   Line 2: num_wann
     *   Line 3: nrpts
     *   Next ceil(nrpts/15) lines: degeneracy weights (integers)
     *   Remaining lines: rx ry rz m n re_hop im_hop */
    const char* p = strchr(text, '\n');
    if (!p) return NULL;
    p++;
    size_t num_wann = (size_t)strtoull(p, (char**)&p, 10);
    size_t nrpts = (size_t)strtoull(p, (char**)&p, 10);
    if (num_wann == 0u || nrpts == 0u) return NULL;

    int* deg = (int*)calloc(nrpts, sizeof(int));
    if (!deg) return NULL;
    for (size_t i = 0; i < nrpts; ++i) deg[i] = (int)strtol(p, (char**)&p, 10);

    size_t cap = nrpts * num_wann * num_wann;
    moonlab_wannier90_model_t* mod = (moonlab_wannier90_model_t*)calloc(1, sizeof(*mod));
    mod->num_wann = num_wann;
    mod->terms = (moonlab_wannier90_term_t*)calloc(cap + 1u, sizeof(moonlab_wannier90_term_t));
    if (!mod->terms) { free(deg); free(mod); return NULL; }

    size_t cnt = 0u;
    while (*p) {
        int rx, ry, rz;
        size_t m, n;
        double re, im;
        int nread = 0;
        if (sscanf(p, " %d %d %d %zu %zu %lf %lf%n", &rx, &ry, &rz, &m, &n, &re, &im, &nread) == 7) {
            if (cnt < cap) {
                size_t ridx = cnt / (num_wann * num_wann);
                double w = (ridx < nrpts && deg[ridx] > 0) ? (1.0 / (double)deg[ridx]) : 1.0;
                mod->terms[cnt].rx = rx;
                mod->terms[cnt].ry = ry;
                mod->terms[cnt].rz = rz;
                mod->terms[cnt].m = (m > 0u) ? (m - 1u) : 0u;
                mod->terms[cnt].n = (n > 0u) ? (n - 1u) : 0u;
                mod->terms[cnt].hop = (re + I * im) * w;
                cnt++;
            }
            p += nread;
        } else {
            const char* nl = strchr(p, '\n');
            if (!nl) break;
            p = nl + 1;
        }
    }
    mod->num_terms = cnt;
    free(deg);
    return mod;
}

void moonlab_wannier90_free(moonlab_wannier90_model_t* m) {
    if (!m) return;
    free(m->terms);
    free(m);
}

/* 2-band Qi-Wu-Zhang Chern insulator / flat-band projector d(k) = (sin kx, sin ky, m + cos kx + cos ky):
 * Exact analytical 2-band Quantum Geometric Tensor on unit vector n(k) = d(k) / |d(k)|:
 *   g_{ij}(k) = (1/4) (dn/dk_i) . (dn/dk_j)
 *   Omega_{xy}(k) = (1/2) n . (dn/dk_x x dn/dk_y)
 * Peotta-Torma (Nature Comm. 2015) exact inequality: Tr(g(k)) >= |Omega_{xy}(k)| pointwise,
 * hence D_s^{geom} = (2*Delta/pi) * (1/(2*pi)) int Tr[g] d^2k >= (2*Delta/pi) * |C|! */
static void qwz_unit_vec(double kx, double ky, double mass, double n_out[3]) {
    double dx = sin(kx);
    double dy = sin(ky);
    double dz = mass + cos(kx) + cos(ky);
    double r = sqrt(dx * dx + dy * dy + dz * dz);
    if (r < 1e-12) r = 1e-12;
    n_out[0] = dx / r; n_out[1] = dy / r; n_out[2] = dz / r;
}

int moonlab_materials_flatband_superfluid(double mass_m, double pairing_delta,
                                          size_t nk_grid,
                                          moonlab_flatband_geom_result_t* out) {
    if (!out || nk_grid < 8u || pairing_delta < 0.0) return -1;
    double dk = (2.0 * M_PI) / (double)nk_grid;
    double h = 1e-5;
    double chern_acc = 0.0;
    double metric_acc = 0.0;

    for (size_t ix = 0; ix < nk_grid; ++ix) {
        double kx = -M_PI + ((double)ix + 0.5) * dk;
        for (size_t iy = 0; iy < nk_grid; ++iy) {
            double ky = -M_PI + ((double)iy + 0.5) * dk;
            double n0[3], nxp[3], nxm[3], nyp[3], nym[3];
            qwz_unit_vec(kx, ky, mass_m, n0);
            qwz_unit_vec(kx + h, ky, mass_m, nxp);
            qwz_unit_vec(kx - h, ky, mass_m, nxm);
            qwz_unit_vec(kx, ky + h, mass_m, nyp);
            qwz_unit_vec(kx, ky - h, mass_m, nym);

            double dnx[3], dny[3];
            for (int c = 0; c < 3; ++c) {
                dnx[c] = (nxp[c] - nxm[c]) / (2.0 * h);
                dny[c] = (nyp[c] - nym[c]) / (2.0 * h);
            }
            double tr_g = 0.25 * (dnx[0]*dnx[0] + dnx[1]*dnx[1] + dnx[2]*dnx[2] +
                                  dny[0]*dny[0] + dny[1]*dny[1] + dny[2]*dny[2]);
            double cx = dnx[1]*dny[2] - dnx[2]*dny[1];
            double cy = dnx[2]*dny[0] - dnx[0]*dny[2];
            double cz = dnx[0]*dny[1] - dnx[1]*dny[0];
            double omega = 0.5 * (n0[0]*cx + n0[1]*cy + n0[2]*cz);

            metric_acc += tr_g * dk * dk;
            chern_acc += omega * dk * dk;
        }
    }

    double C = chern_acc / (2.0 * M_PI);
    double int_g = metric_acc / (2.0 * M_PI);
    out->chern_number = C;
    out->integrated_metric = int_g;
    out->superfluid_weight_geom = (2.0 * pairing_delta / M_PI) * int_g;
    out->topological_lower_bound = (2.0 * pairing_delta / M_PI) * fabs(C);
    return 0;
}

/* =========================================================================
 * 3. Lattice Gauge Theory: U(1) Schwinger Model & SU(N) Plaquette
 * ========================================================================= */

int moonlab_lgt_schwinger_exact(size_t num_sites, double mass, double coupling_g,
                                double lattice_a, moonlab_schwinger_result_t* out) {
    if (!out || num_sites < 2u || num_sites > 8u || (num_sites & 1u) != 0u || lattice_a <= 0.0) return -1;
    /* Kogut-Susskind 1+1D Schwinger Hamiltonian (open BC, Q_total = 0 neutral sector dim = C(N, N/2)):
     * H = (1/(2a)) sum_{n=0}^{N-2} (sigma^+_n sigma^-_{n+1} + h.c.)
     *   + m * sum_{n=0}^{N-1} (-1)^n * (Z_n / 2)
     *   + (g^2 * a / 2) * sum_{n=0}^{N-2} L_n^2, where L_n = sum_{k=0}^n q_k, q_k = 0.5*(Z_k + (-1)^k)! */
    size_t full_dim = (size_t)1u << num_sites;
    size_t half = num_sites / 2u;
    size_t* basis = (size_t*)malloc(full_dim * sizeof(size_t));
    size_t dim = 0u;
    for (size_t s = 0; s < full_dim; ++s) {
        if ((size_t)__builtin_popcount((unsigned)s) == half) basis[dim++] = s;
    }

    double* H = (double*)calloc(dim * dim, sizeof(double));
    double* ev = (double*)calloc(dim, sizeof(double));
    double* V = (double*)calloc(dim * dim, sizeof(double));
    double j_hop = 0.5 / lattice_a;
    double j_elec = 0.5 * coupling_g * coupling_g * lattice_a;

    for (size_t idx = 0; idx < dim; ++idx) {
        size_t s = basis[idx];
        double diag = 0.0;
        double L = 0.0;
        for (size_t n = 0; n < num_sites; ++n) {
            double z_n = ((s >> n) & 1u) ? -1.0 : 1.0; /* |0> -> +1, |1> -> -1 */
            double stag = (n & 1u) ? -1.0 : 1.0;
            diag += 0.5 * mass * stag * z_n;
            if (n + 1u < num_sites) {
                L += 0.5 * (z_n + stag);
                diag += j_elec * L * L;
            }
        }
        H[idx * dim + idx] = diag;

        /* Hopping (sigma^+_n sigma^-_{n+1} + h.c.) swaps adjacent bits when different */
        for (size_t n = 0; n + 1u < num_sites; ++n) {
            int b0 = (int)((s >> n) & 1u);
            int b1 = (int)((s >> (n + 1u)) & 1u);
            if (b0 != b1) {
                size_t flipped = s ^ ((size_t)1u << n) ^ ((size_t)1u << (n + 1u));
                /* Find flipped in basis */
                for (size_t jdx = 0; jdx < dim; ++jdx) {
                    if (basis[jdx] == flipped) {
                        H[idx * dim + jdx] += j_hop;
                        break;
                    }
                }
            }
        }
    }

    sym_jacobi_d3(dim, H, ev, V);
    /* Chiral condensate <psi_bar psi> = (1/N) sum_n (-1)^n <0| Z_n / 2 |0> */
    double cond = 0.0;
    for (size_t idx = 0; idx < dim; ++idx) {
        double p = V[idx * dim + 0] * V[idx * dim + 0];
        size_t s = basis[idx];
        double val = 0.0;
        for (size_t n = 0; n < num_sites; ++n) {
            double z_n = ((s >> n) & 1u) ? -1.0 : 1.0;
            double stag = (n & 1u) ? -1.0 : 1.0;
            val += 0.5 * stag * z_n;
        }
        cond += p * (val / (double)num_sites);
    }

    out->num_sites = num_sites;
    out->ground_energy = ev[0];
    out->first_excited_energy = (dim > 1u) ? ev[1] : ev[0];
    out->mass_gap = out->first_excited_energy - out->ground_energy;
    out->chiral_condensate = cond;

    free(basis); free(H); free(ev); free(V);
    return 0;
}

int moonlab_lgt_sun_plaquette(size_t gauge_n, double coupling_g,
                              double* out_electric_energy, double* out_plaquette_exp) {
    if (gauge_n < 2u || gauge_n > 3u || coupling_g <= 0.0) return -1;
    /* Single-plaquette Kogut-Susskind truncated Casimir basis (trivial j=0, fundamental j=1, adjoint/2-box j=2):
     * Fundamental quadratic Casimir C_2(F) = (N^2 - 1) / (2*N) (SU(2): 3/4, SU(3): 4/3).
     * H = (g^2 / 2) * 4 * C_2(r) - (1 / g^2) * (P + P^\dagger)! */
    double c2_f = (double)(gauge_n * gauge_n - 1u) / (2.0 * (double)gauge_n);
    double c2_adj = (double)gauge_n;
    double g2 = coupling_g * coupling_g;
    double mag = 1.0 / g2;

    double H[9] = {
        0.0,               -mag * sqrt(2.0), 0.0,
        -mag * sqrt(2.0),  2.0 * g2 * c2_f,  -mag,
        0.0,               -mag,             2.0 * g2 * c2_adj
    };
    double ev[3], V[9];
    sym_jacobi_d3(3u, H, ev, V);
    /* Ground-state electric energy = <0| H_E |0> and plaquette <P+P^\dagger>/2 */
    double p1 = V[3]*V[3], p2 = V[6]*V[6];
    double e_elec = p1 * (2.0 * g2 * c2_f) + p2 * (2.0 * g2 * c2_adj);
    double plaq = (e_elec - ev[0]) * g2; /* Since E_0 = <H_E> - (1/g^2)<P+P^\dagger> */
    if (out_electric_energy) *out_electric_energy = e_elec;
    if (out_plaquette_exp) *out_plaquette_exp = plaq;
    return 0;
}
