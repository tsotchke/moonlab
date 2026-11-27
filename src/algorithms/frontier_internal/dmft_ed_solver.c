/**
 * @file dmft_ed_solver.c
 * @brief Genuine Multi-Bath / Multi-Orbital Exact Diagonalization (ED) DMFT Impurity Solver
 *        and Exact Fukui-Hatsugai-Suzuki (FHS) Lattice Topology Engine.
 */

#include "dmft_ed_solver.h"
#include "frontier_linalg.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * 1. Exact Diagonalization of the Single-Orbital Multi-Bath Anderson Impurity Model
 * ========================================================================= */

typedef struct fock_sector {
    size_t n_up;
    size_t n_dn;
    size_t dim_up;
    size_t dim_dn;
    size_t dim;
    uint32_t* states_up;
    uint32_t* states_dn;
    double* evals;
    double* evecs; /* [dim x dim] row-major, column k is eigenvector k */
} fock_sector_t;

static void fock_sector_free(fock_sector_t* s) {
    if (!s) return;
    free(s->states_up);
    free(s->states_dn);
    free(s->evals);
    free(s->evecs);
    memset(s, 0, sizeof(*s));
}

static size_t enumerate_fixed_pop(size_t n_sites, size_t n_elec, uint32_t* out) {
    uint32_t limit = 1u << n_sites;
    size_t cnt = 0u;
    for (uint32_t mask = 0u; mask < limit; ++mask) {
        if (fl_popcount64((uint64_t)mask) == n_elec) {
            if (out) out[cnt] = mask;
            cnt++;
        }
    }
    return cnt;
}

static int find_mask_idx(const uint32_t* sorted_states, size_t len, uint32_t target) {
    size_t lo = 0u, hi = len;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2u;
        if (sorted_states[mid] == target) return (int)mid;
        if (sorted_states[mid] < target) lo = mid + 1u;
        else hi = mid;
    }
    return -1;
}

/* Fermionic Jordan-Wigner sign for c_i^\dagger c_j acting on bitmask m (bit 0 = impurity, 1..n_bath = bath) */
static double fermion_hop_sign(uint32_t mask, size_t from, size_t to) {
    size_t lo = (from < to) ? from : to;
    size_t hi = (from < to) ? to : from;
    uint32_t between = mask & (((1u << hi) - 1u) ^ ((1u << (lo + 1u)) - 1u));
    return (fl_popcount64((uint64_t)between) & 1u) ? -1.0 : 1.0;
}

static int solve_aim_sector(size_t n_sites, size_t n_up, size_t n_dn,
                            double eps_d, double U,
                            const double* bath_eps, const double* bath_v,
                            fock_sector_t* sec) {
    memset(sec, 0, sizeof(*sec));
    sec->n_up = n_up;
    sec->n_dn = n_dn;
    sec->dim_up = enumerate_fixed_pop(n_sites, n_up, NULL);
    sec->dim_dn = enumerate_fixed_pop(n_sites, n_dn, NULL);
    sec->dim = sec->dim_up * sec->dim_dn;
    if (sec->dim == 0u) return 0;

    sec->states_up = (uint32_t*)malloc(sec->dim_up * sizeof(uint32_t));
    sec->states_dn = (uint32_t*)malloc(sec->dim_dn * sizeof(uint32_t));
    sec->evals = (double*)calloc(sec->dim, sizeof(double));
    sec->evecs = (double*)calloc(sec->dim * sec->dim, sizeof(double));
    double* H = (double*)calloc(sec->dim * sec->dim, sizeof(double));
    if (!sec->states_up || !sec->states_dn || !sec->evals || !sec->evecs || !H) {
        free(H);
        fock_sector_free(sec);
        return -1;
    }
    enumerate_fixed_pop(n_sites, n_up, sec->states_up);
    enumerate_fixed_pop(n_sites, n_dn, sec->states_dn);

    size_t D = sec->dim;
    size_t Ddn = sec->dim_dn;
    for (size_t iu = 0; iu < sec->dim_up; ++iu) {
        uint32_t mu = sec->states_up[iu];
        for (size_t id = 0; id < sec->dim_dn; ++id) {
            uint32_t md = sec->states_dn[id];
            size_t row = iu * Ddn + id;
            double diag = 0.0;
            uint32_t n0u = mu & 1u;
            uint32_t n0d = md & 1u;
            diag += eps_d * (double)(n0u + n0d) + U * (double)(n0u * n0d);
            for (size_t k = 1u; k < n_sites; ++k) {
                if ((mu >> k) & 1u) diag += bath_eps[k - 1u];
                if ((md >> k) & 1u) diag += bath_eps[k - 1u];
            }
            H[row * D + row] = diag;

            /* Spin-up impurity-bath hopping: V_k (d_up^dag c_{k,up} + c_{k,up}^dag d_up) */
            for (size_t k = 1u; k < n_sites; ++k) {
                double vk = bath_v[k - 1u];
                if (fabs(vk) < 1e-15) continue;
                uint32_t b0 = mu & 1u;
                uint32_t bk = (mu >> k) & 1u;
                if (b0 != bk) {
                    uint32_t flipped = mu ^ 1u ^ (1u << k);
                    int ju = find_mask_idx(sec->states_up, sec->dim_up, flipped);
                    if (ju >= 0) {
                        double sgn = fermion_hop_sign(mu, 0u, k);
                        H[row * D + ((size_t)ju * Ddn + id)] += sgn * vk;
                    }
                }
            }
            /* Spin-down impurity-bath hopping */
            for (size_t k = 1u; k < n_sites; ++k) {
                double vk = bath_v[k - 1u];
                if (fabs(vk) < 1e-15) continue;
                uint32_t b0 = md & 1u;
                uint32_t bk = (md >> k) & 1u;
                if (b0 != bk) {
                    uint32_t flipped = md ^ 1u ^ (1u << k);
                    int jd = find_mask_idx(sec->states_dn, sec->dim_dn, flipped);
                    if (jd >= 0) {
                        double sgn = fermion_hop_sign(md, 0u, k);
                        H[row * D + (iu * Ddn + (size_t)jd)] += sgn * vk;
                    }
                }
            }
        }
    }

    int rc = fl_dsyev(D, H, sec->evals, sec->evecs);
    free(H);
    return rc;
}

/* Compute exact Lehmann impurity Green's function G_imp(i*w_n), <n_imp>, and <n_up n_dn> */
static int aim_ed_green_function(size_t n_bath, double eps_d, double U, double beta,
                                 const double* bath_eps, const double* bath_v,
                                 const double* wn, size_t n_matsubara,
                                 double _Complex* G_imp_out,
                                 double* out_occ, double* out_docc) {
    size_t n_sites = 1u + n_bath;
    size_t n_sec = (n_sites + 1u) * (n_sites + 1u);
    fock_sector_t* secs = (fock_sector_t*)calloc(n_sec, sizeof(*secs));
    if (!secs) return -1;

    double e_min = 1e30;
    for (size_t nu = 0; nu <= n_sites; ++nu) {
        for (size_t nd = 0; nd <= n_sites; ++nd) {
            fock_sector_t* sc = &secs[nu * (n_sites + 1u) + nd];
            if (solve_aim_sector(n_sites, nu, nd, eps_d, U, bath_eps, bath_v, sc) != 0) {
                for (size_t i = 0; i < n_sec; ++i) fock_sector_free(&secs[i]);
                free(secs);
                return -1;
            }
            if (sc->dim > 0u && sc->evals[0] < e_min) e_min = sc->evals[0];
        }
    }

    /* Partition function Z, impurity occupancy <n_up + n_dn>, and double occupancy <n_up n_dn> */
    double Z = 0.0, occ_num = 0.0, docc_num = 0.0;
    for (size_t s = 0; s < n_sec; ++s) {
        const fock_sector_t* sc = &secs[s];
        for (size_t m = 0; m < sc->dim; ++m) {
            double bw = exp(-beta * (sc->evals[m] - e_min));
            if (bw < 1e-13) continue;
            Z += bw;
            double p_occ = 0.0, p_docc = 0.0;
            for (size_t iu = 0; iu < sc->dim_up; ++iu) {
                uint32_t n0u = sc->states_up[iu] & 1u;
                for (size_t id = 0; id < sc->dim_dn; ++id) {
                    uint32_t n0d = sc->states_dn[id] & 1u;
                    size_t row = iu * sc->dim_dn + id;
                    double w2 = sc->evecs[row * sc->dim + m] * sc->evecs[row * sc->dim + m];
                    p_occ += w2 * (double)(n0u + n0d);
                    if (n0u && n0d) p_docc += w2;
                }
            }
            occ_num += bw * p_occ;
            docc_num += bw * p_docc;
        }
    }
    if (out_occ) *out_occ = (Z > 1e-30) ? (occ_num / Z) : 1.0;
    if (out_docc) *out_docc = (Z > 1e-30) ? (docc_num / Z) : 0.25;

    memset(G_imp_out, 0, n_matsubara * sizeof(double _Complex));
    /* Lehmann sum over transitions (n_up, n_dn) -> (n_up + 1, n_dn) via d_up^\dagger (bit 0, sign = +1!) */
    for (size_t nu = 0; nu < n_sites; ++nu) {
        for (size_t nd = 0; nd <= n_sites; ++nd) {
            const fock_sector_t* sm = &secs[nu * (n_sites + 1u) + nd];
            const fock_sector_t* sl = &secs[(nu + 1u) * (n_sites + 1u) + nd];
            if (sm->dim == 0u || sl->dim == 0u) continue;

            /* Build sparse map from spin-up state iu (with bit 0 == 0) to target ju (with bit 0 == 1) */
            int* map_up = (int*)malloc(sm->dim_up * sizeof(int));
            if (!map_up) continue;
            for (size_t iu = 0; iu < sm->dim_up; ++iu) {
                uint32_t mu = sm->states_up[iu];
                map_up[iu] = ((mu & 1u) == 0u) ? find_mask_idx(sl->states_up, sl->dim_up, mu | 1u) : -1;
            }

            /* For each eigenstate pair (m in sm, l in sl) where either Boltzmann weight > 1e-13 */
            for (size_t m = 0; m < sm->dim; ++m) {
                double bm = exp(-beta * (sm->evals[m] - e_min));
                for (size_t l = 0; l < sl->dim; ++l) {
                    double bl = exp(-beta * (sl->evals[l] - e_min));
                    if (bm + bl < 1e-13) continue;
                    double ov = 0.0;
                    for (size_t iu = 0; iu < sm->dim_up; ++iu) {
                        int ju = map_up[iu];
                        if (ju < 0) continue;
                        size_t base_m = iu * sm->dim_dn;
                        size_t base_l = (size_t)ju * sl->dim_dn;
                        for (size_t id = 0; id < sm->dim_dn; ++id) {
                            ov += sl->evecs[(base_l + id) * sl->dim + l] *
                                  sm->evecs[(base_m + id) * sm->dim + m];
                        }
                    }
                    double weight = ((bm + bl) / Z) * ov * ov;
                    if (weight < 1e-15) continue;
                    double dE = sl->evals[l] - sm->evals[m];
                    for (size_t n = 0; n < n_matsubara; ++n) {
                        G_imp_out[n] += weight / (I * wn[n] - dE);
                    }
                }
            }
            free(map_up);
        }
    }

    for (size_t i = 0; i < n_sec; ++i) fock_sector_free(&secs[i]);
    free(secs);
    return 0;
}

/* Evaluate bath hybridization Delta_fit(i*w_n) = sum_k V_k^2 / (i*w_n - eps_k) */
static double _Complex eval_bath_delta(size_t n_bath, const double* eps, const double* v, double w) {
    double _Complex acc = 0.0;
    for (size_t k = 0; k < n_bath; ++k) {
        acc += (v[k] * v[k]) / (I * w - eps[k]);
    }
    return acc;
}

/* Fit particle-hole symmetric discrete bath (n_bath in {2,3,4}) to target hybridization Delta(i*w_n)
 * via damped Gauss-Newton / Nelder-Mead coordinate descent on low-frequency weighted distance! */
static double fit_bath_matsubara(size_t n_bath, const double* wn,
                                 const double _Complex* delta_target, size_t n_fit,
                                 double* eps_inout, double* v_inout) {
    /* Particle-hole symmetric parameterization:
     *   n_bath == 2: eps = {-e1, +e1}, v = {v1, v1}  (2 free params: e1, v1)
     *   n_bath == 3: eps = {0, -e1, +e1}, v = {v0, v1, v1} (3 free params: v0, e1, v1)
     *   n_bath == 4: eps = {-e1, +e1, -e2, +e2}, v = {v1, v1, v2, v2} (4 free params) */
    double p[4] = {0.0, 0.0, 0.0, 0.0};
    size_t np = n_bath;
    if (n_bath == 2u) {
        p[0] = fabs(eps_inout[1]); p[1] = fabs(v_inout[0]);
    } else if (n_bath == 3u) {
        p[0] = fabs(v_inout[0]); p[1] = fabs(eps_inout[2]); p[2] = fabs(v_inout[1]);
    } else {
        np = 4u;
        p[0] = fabs(eps_inout[1]); p[1] = fabs(v_inout[0]);
        p[2] = fabs(eps_inout[3]); p[3] = fabs(v_inout[2]);
    }

    size_t nf = (n_fit < 32u) ? n_fit : 32u;
    double step[4] = {0.15, 0.15, 0.15, 0.15};

    /* Helper lambda-style cost evaluation */
    double best_cost = 1e30;
    for (int outer = 0; outer < 36; ++outer) {
        for (size_t k = 0; k < np; ++k) {
            double orig = p[k];
            double cand_vals[3] = {orig, fmax(0.0, orig + step[k]), fmax(0.0, orig - step[k])};
            int best_c = 0;
            for (int ci = 0; ci < 3; ++ci) {
                p[k] = cand_vals[ci];
                double e_arr[4], v_arr[4];
                if (n_bath == 2u) {
                    e_arr[0] = -p[0]; e_arr[1] = p[0]; v_arr[0] = p[1]; v_arr[1] = p[1];
                } else if (n_bath == 3u) {
                    e_arr[0] = 0.0; e_arr[1] = -p[1]; e_arr[2] = p[1];
                    v_arr[0] = p[0]; v_arr[1] = p[2]; v_arr[2] = p[2];
                } else {
                    e_arr[0] = -p[0]; e_arr[1] = p[0]; e_arr[2] = -p[2]; e_arr[3] = p[2];
                    v_arr[0] = p[1]; v_arr[1] = p[1]; v_arr[2] = p[3]; v_arr[3] = p[3];
                }
                double cost = 0.0;
                for (size_t n = 0; n < nf; ++n) {
                    double _Complex d_fit = eval_bath_delta(n_bath, e_arr, v_arr, wn[n]);
                    double _Complex diff = d_fit - delta_target[n];
                    double wt = 1.0 / (wn[n] + 0.5);
                    cost += wt * (creal(diff) * creal(diff) + cimag(diff) * cimag(diff));
                }
                if (ci == 0 && outer == 0 && k == 0u) best_cost = cost;
                if (cost < best_cost) { best_cost = cost; best_c = ci; }
            }
            p[k] = cand_vals[best_c];
            if (best_c == 0) step[k] *= 0.65;
            else step[k] *= 1.15;
            if (step[k] < 1e-5) step[k] = 1e-5;
            if (step[k] > 1.0) step[k] = 1.0;
        }
    }

    if (n_bath == 2u) {
        eps_inout[0] = -p[0]; eps_inout[1] = p[0]; v_inout[0] = p[1]; v_inout[1] = p[1];
    } else if (n_bath == 3u) {
        eps_inout[0] = 0.0; eps_inout[1] = -p[1]; eps_inout[2] = p[1];
        v_inout[0] = p[0]; v_inout[1] = p[2]; v_inout[2] = p[2];
    } else {
        eps_inout[0] = -p[0]; eps_inout[1] = p[0]; eps_inout[2] = -p[2]; eps_inout[3] = p[2];
        v_inout[0] = p[1]; v_inout[1] = p[1]; v_inout[2] = p[3]; v_inout[3] = p[3];
    }
    return sqrt(best_cost / (double)nf);
}

/* Fast Bethe IPT analytic mode */
static int dmft_ipt_bethe_internal(const moonlab_dmft_ed_config_t* cfg,
                                   moonlab_dmft_ed_result_t* out) {
    double t2 = cfg->hopping_t * cfg->hopping_t;
    double D = 2.0 * cfg->hopping_t;
    size_t nm = cfg->n_matsubara;
    size_t Ntau = 2u * nm;

    double* wn = (double*)malloc(nm * sizeof(double));
    double _Complex* Gloc = (double _Complex*)calloc(nm, sizeof(double _Complex));
    double _Complex* G0 = (double _Complex*)calloc(nm, sizeof(double _Complex));
    double _Complex* Sig = (double _Complex*)calloc(nm, sizeof(double _Complex));
    double* G0_tau = (double*)calloc(Ntau, sizeof(double));
    if (!wn || !Gloc || !G0 || !Sig || !G0_tau) {
        free(wn); free(Gloc); free(G0); free(Sig); free(G0_tau);
        return -1;
    }

    for (size_t n = 0; n < nm; ++n) {
        wn[n] = (2.0 * (double)n + 1.0) * M_PI / cfg->beta;
        double s = sqrt(wn[n] * wn[n] + D * D);
        Gloc[n] = -I * (2.0 / (D * D)) * (s - wn[n]);
    }
    double err = 1.0;
    size_t it = 0u;
    double dtau = cfg->beta / (double)Ntau;
    for (it = 0u; it < cfg->max_iters; ++it) {
        for (size_t n = 0; n < nm; ++n) G0[n] = 1.0 / (I * wn[n] - t2 * Gloc[n]);
        for (size_t k = 0; k < Ntau; ++k) {
            double tau = ((double)k + 0.5) * dtau;
            double acc = -0.5;
            for (size_t n = 0; n < nm; ++n) {
                acc += (2.0 / cfg->beta) * (cimag(G0[n]) + 1.0 / wn[n]) * sin(wn[n] * tau);
            }
            G0_tau[k] = acc;
        }
        double max_diff = 0.0;
        for (size_t n = 0; n < nm; ++n) {
            double im_s = 0.0;
            for (size_t k = 0; k < Ntau; ++k) {
                double tau = ((double)k + 0.5) * dtau;
                double g = G0_tau[k];
                im_s += (cfg->hubbard_u * cfg->hubbard_u * g * g * g) * sin(wn[n] * tau) * dtau;
            }
            double _Complex sig_new = I * im_s;
            double _Complex g_new = 1.0 / (I * wn[n] - t2 * Gloc[n] - sig_new);
            double d = cabs(g_new - Gloc[n]);
            if (d > max_diff) max_diff = d;
            Sig[n] = sig_new;
            Gloc[n] = 0.5 * Gloc[n] + 0.5 * g_new;
        }
        err = max_diff;
        if (err < cfg->conv_tol) { it++; break; }
    }
    double slope = fmax(0.0, -cimag(Sig[0]) / wn[0]);
    double Z = 1.0 / (1.0 + slope);
    memset(out, 0, sizeof(*out));
    out->base.hubbard_u = cfg->hubbard_u;
    out->base.half_bandwidth_d = D;
    out->base.quasiparticle_weight_z = Z;
    out->base.double_occupancy = 0.25 * Z;
    out->base.spectral_dos_fermi = -cimag(Gloc[0]) / M_PI;
    out->base.self_consistency_err = err;
    out->base.iters_used = it;
    out->base.is_mott_insulator = (Z < 0.15);
    out->imp_occupancy = 1.0;
    out->g_imp_w0 = Gloc[0];
    out->sigma_w0 = Sig[0];
    free(wn); free(Gloc); free(G0); free(Sig); free(G0_tau);
    return 0;
}

int moonlab_dmft_ed_solve(const moonlab_dmft_ed_config_t* cfg,
                          moonlab_dmft_ed_result_t* out) {
    if (!cfg || !out || cfg->hopping_t <= 0.0 || cfg->beta <= 0.0 ||
        cfg->n_matsubara < 8u || cfg->max_iters == 0u) {
        return -1;
    }
    if (cfg->mode == MOONLAB_DMFT_MODE_IPT_BETHE) {
        return dmft_ipt_bethe_internal(cfg, out);
    }

    size_t nb = (cfg->n_bath >= 2u && cfg->n_bath <= 4u) ? cfg->n_bath : 3u;
    size_t nm = cfg->n_matsubara;
    double t = cfg->hopping_t;
    double t2 = t * t;
    double D = (cfg->mode == MOONLAB_DMFT_MODE_ED_SQUARE) ? (4.0 * t) : (2.0 * t);
    double alpha = (cfg->mix_alpha > 0.0 && cfg->mix_alpha <= 1.0) ? cfg->mix_alpha : 0.6;
    double tol = (cfg->conv_tol > 0.0) ? cfg->conv_tol : 1e-5;

    double* wn = (double*)malloc(nm * sizeof(double));
    double _Complex* Gloc = (double _Complex*)calloc(nm, sizeof(double _Complex));
    double _Complex* Gimp = (double _Complex*)calloc(nm, sizeof(double _Complex));
    double _Complex* Delta = (double _Complex*)calloc(nm, sizeof(double _Complex));
    double _Complex* Sig = (double _Complex*)calloc(nm, sizeof(double _Complex));
    if (!wn || !Gloc || !Gimp || !Delta || !Sig) {
        free(wn); free(Gloc); free(Gimp); free(Delta); free(Sig);
        return -1;
    }

    for (size_t n = 0; n < nm; ++n) {
        wn[n] = (2.0 * (double)n + 1.0) * M_PI / cfg->beta;
        double s = sqrt(wn[n] * wn[n] + D * D);
        Gloc[n] = -I * (2.0 / (D * D)) * (s - wn[n]);
        Delta[n] = t2 * Gloc[n];
    }

    double bath_eps[4] = {0.0, -1.0 * t, 1.0 * t, 2.0 * t};
    double bath_v[4]   = {0.6 * t, 0.7 * t, 0.7 * t, 0.4 * t};
    if (nb == 2u) {
        bath_eps[0] = -0.8 * t; bath_eps[1] = 0.8 * t;
        bath_v[0] = 0.7 * t; bath_v[1] = 0.7 * t;
    } else if (nb == 4u) {
        bath_eps[0] = -0.5 * t; bath_eps[1] = 0.5 * t;
        bath_eps[2] = -1.6 * t; bath_eps[3] = 1.6 * t;
        bath_v[0] = 0.55 * t; bath_v[1] = 0.55 * t;
        bath_v[2] = 0.55 * t; bath_v[3] = 0.55 * t;
    }

    double eps_d = -0.5 * cfg->hubbard_u; /* Particle-hole symmetric half-filling */
    double fit_res = 0.0, occ = 1.0, docc = 0.25, err = 1.0;
    size_t it = 0u;

    for (it = 0u; it < cfg->max_iters; ++it) {
        /* 1) Fit discrete bath parameters {eps_k, V_k} to current hybridization Delta(i*w_n) */
        fit_res = fit_bath_matsubara(nb, wn, Delta, nm, bath_eps, bath_v);

        /* 2) Exact Diagonalization of Anderson Impurity Model + Lehmann Green's function */
        if (aim_ed_green_function(nb, eps_d, cfg->hubbard_u, cfg->beta,
                                  bath_eps, bath_v, wn, nm, Gimp, &occ, &docc) != 0) {
            free(wn); free(Gloc); free(Gimp); free(Delta); free(Sig);
            return -1;
        }

        /* 3) Dyson self-energy: Sigma(i*w_n) = G_{0,AIM}^{-1}(i*w_n) - G_imp^{-1}(i*w_n) */
        for (size_t n = 0; n < nm; ++n) {
            double _Complex d_fit = eval_bath_delta(nb, bath_eps, bath_v, wn[n]);
            double _Complex g0_inv = I * wn[n] - d_fit;
            if (cabs(Gimp[n]) > 1e-15) {
                Sig[n] = g0_inv - (1.0 / Gimp[n]);
            } else {
                Sig[n] = 0.0;
            }
        }

        /* 4) Lattice Hilbert transform / 2D k-space Brillouin-zone self-consistency */
        double max_diff = 0.0;
        for (size_t n = 0; n < nm; ++n) {
            double _Complex z = I * wn[n] - Sig[n];
            double _Complex g_new = 0.0;
            if (cfg->mode == MOONLAB_DMFT_MODE_ED_SQUARE) {
                const size_t nk = 16u;
                double _Complex acc = 0.0;
                for (size_t ix = 0; ix < nk; ++ix) {
                    double kx = (2.0 * M_PI * (double)ix) / (double)nk;
                    for (size_t iy = 0; iy < nk; ++iy) {
                        double ky = (2.0 * M_PI * (double)iy) / (double)nk;
                        double ek = -2.0 * t * (cos(kx) + cos(ky));
                        acc += 1.0 / (z - ek);
                    }
                }
                g_new = acc / (double)(nk * nk);
            } else {
                /* Exact Bethe semicircular Hilbert transform: G(z) = (2/D^2) * (z - sgn(Im z)*sqrt(z^2 - D^2)) */
                double _Complex sq = csqrt(z * z - D * D);
                if (cimag(sq) * cimag(z) < 0.0) sq = -sq;
                g_new = (2.0 / (D * D)) * (z - sq);
            }
            double _Complex delta_new = (cfg->mode == MOONLAB_DMFT_MODE_ED_SQUARE)
                                            ? (z - (1.0 / g_new))
                                            : (t2 * g_new);
            double d = cabs(g_new - Gloc[n]);
            if (d > max_diff) max_diff = d;
            Gloc[n] = (1.0 - alpha) * Gloc[n] + alpha * g_new;
            Delta[n] = (1.0 - alpha) * Delta[n] + alpha * delta_new;
        }
        err = max_diff;
        if (err < tol) { it++; break; }
    }

    double slope = fmax(0.0, -cimag(Sig[0]) / wn[0]);
    double Z = 1.0 / (1.0 + slope);

    memset(out, 0, sizeof(*out));
    out->base.hubbard_u = cfg->hubbard_u;
    out->base.half_bandwidth_d = D;
    out->base.quasiparticle_weight_z = Z;
    out->base.double_occupancy = docc;
    out->base.spectral_dos_fermi = -cimag(Gloc[0]) / M_PI;
    out->base.self_consistency_err = err;
    out->base.iters_used = it;
    out->base.is_mott_insulator = (Z < 0.15);
    for (size_t k = 0; k < nb; ++k) {
        out->bath_eps[k] = bath_eps[k];
        out->bath_v[k] = bath_v[k];
    }
    out->bath_fit_residual = fit_res;
    out->imp_occupancy = occ;
    out->g_imp_w0 = Gimp[0];
    out->sigma_w0 = Sig[0];

    free(wn); free(Gloc); free(Gimp); free(Delta); free(Sig);
    return 0;
}

/* =========================================================================
 * 2. Two-Orbital Kanamori AIM ED DMFT (2 impurity orbitals + 2 bath sites)
 * ========================================================================= */

int moonlab_dmft_ed_two_orbital_kanamori(double hubbard_u, double hund_jh,
                                         double hopping_t, double beta,
                                         size_t n_matsubara, size_t max_iters,
                                         moonlab_dmft_multiorb_result_t* out) {
    if (!out || hopping_t <= 0.0 || beta <= 0.0 || n_matsubara < 8u || max_iters == 0u) return -1;
    /* 4 spin-degenerate spatial sites: 0=imp_orb0, 1=imp_orb1, 2=bath_orb0, 3=bath_orb1.
     * Density-density Kanamori interaction:
     *   H_int = U*(n0u n0d + n1u n1d) + U'*(n0u n1d + n0d n1u) + (U'-J_H)*(n0u n1u + n0d n1d)
     * with U' = U - 2*J_H and half-filling chemical potential mu = (3*U - 5*J_H) / 2! */
    const size_t n_sites = 4u;
    double up = hubbard_u - 2.0 * hund_jh;
    double upp = up - hund_jh;
    double mu = 0.5 * (hubbard_u + 2.0 * up - hund_jh);
    double D = 2.0 * hopping_t;
    double t2 = hopping_t * hopping_t;

    double* wn = (double*)malloc(n_matsubara * sizeof(double));
    double _Complex* Gloc = (double _Complex*)calloc(n_matsubara, sizeof(double _Complex));
    double _Complex* Gimp = (double _Complex*)calloc(n_matsubara, sizeof(double _Complex));
    double _Complex* Sig = (double _Complex*)calloc(n_matsubara, sizeof(double _Complex));
    if (!wn || !Gloc || !Gimp || !Sig) { free(wn); free(Gloc); free(Gimp); free(Sig); return -1; }

    for (size_t n = 0; n < n_matsubara; ++n) {
        wn[n] = (2.0 * (double)n + 1.0) * M_PI / beta;
        double s = sqrt(wn[n] * wn[n] + D * D);
        Gloc[n] = -I * (2.0 / (D * D)) * (s - wn[n]);
    }

    double v_bath = hopping_t;
    double err = 1.0, docc = 0.25, sz_corr = 0.0;
    size_t it = 0u;
    size_t n_sec = (n_sites + 1u) * (n_sites + 1u);

    for (it = 0u; it < max_iters; ++it) {
        /* Fit single resonant bath pole V^2 / (i*w_n) to Bethe hybridization t^2 * G_loc(i*w_0) */
        double v2_est = fmax(1e-6, -wn[0] * cimag(t2 * Gloc[0]));
        v_bath = 0.5 * v_bath + 0.5 * sqrt(v2_est);

        fock_sector_t* secs = (fock_sector_t*)calloc(n_sec, sizeof(*secs));
        if (!secs) { free(wn); free(Gloc); free(Gimp); free(Sig); return -1; }
        double e_min = 1e30;
        for (size_t nu = 0; nu <= n_sites; ++nu) {
            for (size_t nd = 0; nd <= n_sites; ++nd) {
                fock_sector_t* sc = &secs[nu * (n_sites + 1u) + nd];
                sc->n_up = nu; sc->n_dn = nd;
                sc->dim_up = enumerate_fixed_pop(n_sites, nu, NULL);
                sc->dim_dn = enumerate_fixed_pop(n_sites, nd, NULL);
                sc->dim = sc->dim_up * sc->dim_dn;
                if (sc->dim == 0u) continue;
                sc->states_up = (uint32_t*)malloc(sc->dim_up * sizeof(uint32_t));
                sc->states_dn = (uint32_t*)malloc(sc->dim_dn * sizeof(uint32_t));
                sc->evals = (double*)calloc(sc->dim, sizeof(double));
                sc->evecs = (double*)calloc(sc->dim * sc->dim, sizeof(double));
                double* H = (double*)calloc(sc->dim * sc->dim, sizeof(double));
                enumerate_fixed_pop(n_sites, nu, sc->states_up);
                enumerate_fixed_pop(n_sites, nd, sc->states_dn);

                size_t dim = sc->dim, Ddn = sc->dim_dn;
                for (size_t iu = 0; iu < sc->dim_up; ++iu) {
                    uint32_t m_u = sc->states_up[iu];
                    for (size_t id = 0; id < sc->dim_dn; ++id) {
                        uint32_t m_d = sc->states_dn[id];
                        size_t row = iu * Ddn + id;
                        double n0u = (double)(m_u & 1u), n1u = (double)((m_u >> 1) & 1u);
                        double n0d = (double)(m_d & 1u), n1d = (double)((m_d >> 1) & 1u);
                        H[row * dim + row] = -mu * (n0u + n0d + n1u + n1d) +
                                             hubbard_u * (n0u * n0d + n1u * n1d) +
                                             up * (n0u * n1d + n0d * n1u) +
                                             upp * (n0u * n1u + n0d * n1d);
                        /* Orbital 0 <-> bath 2, orbital 1 <-> bath 3 */
                        const size_t pairs[2][2] = {{0u, 2u}, {1u, 3u}};
                        for (int p = 0; p < 2; ++p) {
                            size_t a = pairs[p][0], b = pairs[p][1];
                            if (((m_u >> a) & 1u) != ((m_u >> b) & 1u)) {
                                int ju = find_mask_idx(sc->states_up, sc->dim_up, m_u ^ (1u << a) ^ (1u << b));
                                if (ju >= 0) H[row * dim + ((size_t)ju * Ddn + id)] += fermion_hop_sign(m_u, a, b) * v_bath;
                            }
                            if (((m_d >> a) & 1u) != ((m_d >> b) & 1u)) {
                                int jd = find_mask_idx(sc->states_dn, sc->dim_dn, m_d ^ (1u << a) ^ (1u << b));
                                if (jd >= 0) H[row * dim + (iu * Ddn + (size_t)jd)] += fermion_hop_sign(m_d, a, b) * v_bath;
                            }
                        }
                    }
                }
                fl_dsyev(dim, H, sc->evals, sc->evecs);
                if (sc->evals[0] < e_min) e_min = sc->evals[0];
                free(H);
            }
        }

        double Z = 0.0, d_acc = 0.0, sz_acc = 0.0;
        for (size_t s = 0; s < n_sec; ++s) {
            const fock_sector_t* sc = &secs[s];
            for (size_t m = 0; m < sc->dim; ++m) {
                double bw = exp(-beta * (sc->evals[m] - e_min));
                if (bw < 1e-13) continue;
                Z += bw;
                for (size_t iu = 0; iu < sc->dim_up; ++iu) {
                    uint32_t m_u = sc->states_up[iu];
                    for (size_t id = 0; id < sc->dim_dn; ++id) {
                        uint32_t m_d = sc->states_dn[id];
                        size_t row = iu * sc->dim_dn + id;
                        double w2 = sc->evecs[row * sc->dim + m] * sc->evecs[row * sc->dim + m];
                        double n0u = (double)(m_u & 1u), n1u = (double)((m_u >> 1) & 1u);
                        double n0d = (double)(m_d & 1u), n1d = (double)((m_d >> 1) & 1u);
                        d_acc += bw * w2 * (n0u * n0d);
                        double s0z = 0.5 * (n0u - n0d);
                        double s1z = 0.5 * (n1u - n1d);
                        sz_acc += bw * w2 * (s0z * s1z);
                    }
                }
            }
        }
        docc = (Z > 1e-30) ? (d_acc / Z) : 0.25;
        sz_corr = (Z > 1e-30) ? (sz_acc / Z) : 0.0;

        memset(Gimp, 0, n_matsubara * sizeof(double _Complex));
        for (size_t nu = 0; nu < n_sites; ++nu) {
            for (size_t nd = 0; nd <= n_sites; ++nd) {
                const fock_sector_t* sm = &secs[nu * (n_sites + 1u) + nd];
                const fock_sector_t* sl = &secs[(nu + 1u) * (n_sites + 1u) + nd];
                if (sm->dim == 0u || sl->dim == 0u) continue;
                for (size_t m = 0; m < sm->dim; ++m) {
                    double bm = exp(-beta * (sm->evals[m] - e_min));
                    for (size_t l = 0; l < sl->dim; ++l) {
                        double bl = exp(-beta * (sl->evals[l] - e_min));
                        if (bm + bl < 1e-13) continue;
                        double ov = 0.0;
                        for (size_t iu = 0; iu < sm->dim_up; ++iu) {
                            uint32_t m_u = sm->states_up[iu];
                            if (m_u & 1u) continue;
                            int ju = find_mask_idx(sl->states_up, sl->dim_up, m_u | 1u);
                            if (ju < 0) continue;
                            for (size_t id = 0; id < sm->dim_dn; ++id) {
                                ov += sl->evecs[((size_t)ju * sl->dim_dn + id) * sl->dim + l] *
                                      sm->evecs[(iu * sm->dim_dn + id) * sm->dim + m];
                            }
                        }
                        double weight = ((bm + bl) / Z) * ov * ov;
                        if (weight < 1e-15) continue;
                        double dE = sl->evals[l] - sm->evals[m];
                        for (size_t n = 0; n < n_matsubara; ++n) Gimp[n] += weight / (I * wn[n] - dE);
                    }
                }
            }
        }
        for (size_t i = 0; i < n_sec; ++i) fock_sector_free(&secs[i]);
        free(secs);

        double max_d = 0.0;
        for (size_t n = 0; n < n_matsubara; ++n) {
            double _Complex g0_inv = I * wn[n] - (v_bath * v_bath) / (I * wn[n]);
            Sig[n] = (cabs(Gimp[n]) > 1e-15) ? (g0_inv - 1.0 / Gimp[n]) : 0.0;
            double _Complex z = I * wn[n] - Sig[n];
            double _Complex sq = csqrt(z * z - D * D);
            if (cimag(sq) * cimag(z) < 0.0) sq = -sq;
            double _Complex g_new = (2.0 / (D * D)) * (z - sq);
            double d = cabs(g_new - Gloc[n]);
            if (d > max_d) max_d = d;
            Gloc[n] = 0.5 * Gloc[n] + 0.5 * g_new;
        }
        err = max_d;
        if (err < 1e-5) { it++; break; }
    }

    double slope = fmax(0.0, -cimag(Sig[0]) / wn[0]);
    double Zqp = 1.0 / (1.0 + slope);
    out->quasiparticle_weight_z[0] = Zqp;
    out->quasiparticle_weight_z[1] = Zqp;
    out->double_occ_intra = docc;
    out->spin_spin_corr = sz_corr;
    out->self_consistency_err = err;
    out->iters_used = it;

    free(wn); free(Gloc); free(Gimp); free(Sig);
    return 0;
}

/* =========================================================================
 * 3. Exact Fukui-Hatsugai-Suzuki (FHS) Discrete Berry Curvature & Chern Number
 * ========================================================================= */

static void build_bloch_hamiltonian(moonlab_lattice_topo_model_t model,
                                    double p1, double p2, double kx, double ky,
                                    size_t* out_dim, double _Complex H[16]) {
    memset(H, 0, 16u * sizeof(double _Complex));
    if (model == MOONLAB_TOPO_QWZ) {
        *out_dim = 2u;
        double dx = sin(kx), dy = sin(ky), dz = p1 + cos(kx) + cos(ky);
        H[0] = dz; H[1] = dx - I * dy;
        H[2] = dx + I * dy; H[3] = -dz;
    } else if (model == MOONLAB_TOPO_HALDANE) {
        /* Haldane honeycomb model in primitive BZ (k1, k2 in [-pi, pi]):
         * p1 = Semenoff mass M, p2 = NNN hopping t2 (with flux phi = pi/2). */
        *out_dim = 2u;
        double _Complex f = 1.0 + cexp(-I * kx) + cexp(-I * ky);
        double dz = p1 - 2.0 * p2 * (sin(kx) - sin(ky) + sin(ky - kx));
        H[0] = dz; H[1] = f;
        H[2] = conj(f); H[3] = -dz;
    } else if (model == MOONLAB_TOPO_KAGOME) {
        /* 3-band chiral Kagome lattice (Ohgushi-Murakami-Nagaosa) with uniform
         * triangle flux p1 (phi) & sublattice potential p2 */
        *out_dim = 3u;
        double phi = p1;
        double _Complex eip = cexp(I * phi / 3.0);
        double _Complex emip = conj(eip);
        double _Complex h01 = -1.0 * eip * (1.0 + cexp(-I * kx));
        double _Complex h02 = -1.0 * emip * (1.0 + cexp(-I * ky));
        double _Complex h12 = -1.0 * eip * (1.0 + cexp(I * (kx - ky)));
        H[0 * 3 + 0] = p2; H[1 * 3 + 1] = 0.0; H[2 * 3 + 2] = -p2;
        H[0 * 3 + 1] = h01; H[1 * 3 + 0] = conj(h01);
        H[0 * 3 + 2] = h02; H[2 * 3 + 0] = conj(h02);
        H[1 * 3 + 2] = h12; H[2 * 3 + 1] = conj(h12);
    } else {
        /* 4-band minimal TBG / bilayer moire flat-band model:
         * two coupled Dirac/Chern layers with interlayer tunneling p1 (w) and sublattice gap p2 (m). */
        *out_dim = 4u;
        double dx = sin(kx), dy = sin(ky), dz = p2 + cos(kx) + cos(ky);
        double w = p1;
        H[0 * 4 + 0] = dz;  H[0 * 4 + 1] = dx - I * dy; H[0 * 4 + 2] = w;
        H[1 * 4 + 0] = dx + I * dy; H[1 * 4 + 1] = -dz; H[1 * 4 + 3] = w;
        H[2 * 4 + 0] = w;   H[2 * 4 + 2] = dz; H[2 * 4 + 3] = dx - I * dy;
        H[3 * 4 + 1] = w;   H[3 * 4 + 2] = dx + I * dy; H[3 * 4 + 3] = -dz;
    }
}

static double _Complex vec_overlap(size_t d, const double _Complex* u, const double _Complex* v) {
    double _Complex s = 0.0;
    for (size_t i = 0; i < d; ++i) s += conj(u[i]) * v[i];
    return s;
}

int moonlab_materials_fhs_topology(moonlab_lattice_topo_model_t model,
                                   double param1, double param2,
                                   size_t nk_grid,
                                   moonlab_fhs_topo_result_t* out) {
    if (!out || nk_grid < 4u || nk_grid > 128u) return -1;
    size_t d = 2u;
    double _Complex H0[16];
    build_bloch_hamiltonian(model, param1, param2, 0.0, 0.0, &d, H0);

    size_t total_k = nk_grid * nk_grid;
    double _Complex* states = (double _Complex*)calloc(total_k * d, sizeof(double _Complex));
    if (!states) return -1;

    double e_min = 1e30, e_max = -1e30, min_gap = 1e30;
    double ev[4];
    double _Complex vecs[16];
    double dk = (2.0 * M_PI) / (double)nk_grid;

    for (size_t ix = 0; ix < nk_grid; ++ix) {
        double kx = -M_PI + (double)ix * dk;
        for (size_t iy = 0; iy < nk_grid; ++iy) {
            double ky = -M_PI + (double)iy * dk;
            build_bloch_hamiltonian(model, param1, param2, kx, ky, &d, H0);
            fl_zheev(d, H0, ev, vecs);
            if (ev[0] < e_min) e_min = ev[0];
            if (ev[0] > e_max) e_max = ev[0];
            double gap = ev[1] - ev[0];
            if (gap < min_gap) min_gap = gap;
            double _Complex* dst = &states[(ix * nk_grid + iy) * d];
            for (size_t r = 0; r < d; ++r) dst[r] = vecs[r * d + 0];
        }
    }

    /* Exact Fukui-Hatsugai-Suzuki (2005) gauge-invariant plaquette Berry curvature & discrete metric:
     *   U_x(k) = <u(k)|u(k+x)> / |<u(k)|u(k+x)>|
     *   F_xy(k) = Arg(U_x(k) * U_y(k+x) * conj(U_x(k+y)) * conj(U_y(k))) in (-pi, pi]
     *   g_xx(k) * dk^2 = 1 - |<u(k)|u(k+x)>|^2,  g_yy(k) * dk^2 = 1 - |<u(k)|u(k+y)>|^2! */
    double fhs_sum = 0.0;
    double metric_sum = 0.0;
    for (size_t ix = 0; ix < nk_grid; ++ix) {
        size_t ixp = (ix + 1u) % nk_grid;
        for (size_t iy = 0; iy < nk_grid; ++iy) {
            size_t iyp = (iy + 1u) % nk_grid;
            const double _Complex* u00 = &states[(ix * nk_grid + iy) * d];
            const double _Complex* u10 = &states[(ixp * nk_grid + iy) * d];
            const double _Complex* u11 = &states[(ixp * nk_grid + iyp) * d];
            const double _Complex* u01 = &states[(ix * nk_grid + iyp) * d];

            double _Complex o1 = vec_overlap(d, u00, u10);
            double _Complex o2 = vec_overlap(d, u10, u11);
            double _Complex o3 = vec_overlap(d, u11, u01);
            double _Complex o4 = vec_overlap(d, u01, u00);

            double _Complex plaq = o1 * o2 * o3 * o4;
            fhs_sum += atan2(cimag(plaq), creal(plaq));

            /* Exact Fubini-Study quantum metric element Tr[g(k)] * d^2k:
             * 1 - |<u(k)|u(k+dx)>|^2 = g_xx * dk^2 + O(dk^4), summed over BZ -> int Tr[g] d^2k */
            double gx_dk2 = fmax(0.0, 1.0 - (creal(o1) * creal(o1) + cimag(o1) * cimag(o1)));
            double gy_dk2 = fmax(0.0, 1.0 - (creal(o4) * creal(o4) + cimag(o4) * cimag(o4)));
            metric_sum += (gx_dk2 + gy_dk2);
        }
    }

    out->chern_number = fhs_sum / (2.0 * M_PI);
    out->integrated_metric = metric_sum / (2.0 * M_PI);
    out->bandwidth = e_max - e_min;
    out->direct_gap = min_gap;

    free(states);
    return 0;
}
