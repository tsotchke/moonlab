/**
 * @file tcad_2d_floquet.c
 * @brief Genuine 2D Self-Consistent Schrodinger-Poisson Quantum Dot Solver,
 *        Coupled Transmon Exact EPR + T1/T2 Decoherence, and Floquet Quasienergies.
 */

#include "tcad_2d_floquet.h"
#include "../../algorithms/frontier_internal/frontier_linalg.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * 1. 2D Self-Consistent Schrodinger-Poisson Solver (CG Poisson + Lanczos)
 * ========================================================================= */

/* Apply 2D 5-point negative Laplacian (-d^2/dx^2 - d^2/dy^2) with Dirichlet BC */
static void apply_neg_laplacian_2d(size_t nx, size_t ny, double inv_dx2, double inv_dy2,
                                   const double* u, double* out) {
    double diag = 2.0 * (inv_dx2 + inv_dy2);
    for (size_t iy = 0; iy < ny; ++iy) {
        size_t row = iy * nx;
        for (size_t ix = 0; ix < nx; ++ix) {
            size_t idx = row + ix;
            double v = diag * u[idx];
            if (ix > 0u)      v -= inv_dx2 * u[idx - 1u];
            if (ix + 1u < nx) v -= inv_dx2 * u[idx + 1u];
            if (iy > 0u)      v -= inv_dy2 * u[idx - nx];
            if (iy + 1u < ny) v -= inv_dy2 * u[idx + nx];
            out[idx] = v;
        }
    }
}

/* Solve (-nabla^2) phi = rhs on 2D Dirichlet grid via Conjugate Gradient */
static double solve_poisson_2d_cg(size_t nx, size_t ny, double dx, double dy,
                                  const double* rhs, double* phi, size_t max_iters) {
    size_t N = nx * ny;
    double inv_dx2 = 1.0 / (dx * dx);
    double inv_dy2 = 1.0 / (dy * dy);
    double* r = (double*)calloc(N, sizeof(double));
    double* p = (double*)calloc(N, sizeof(double));
    double* Ap = (double*)calloc(N, sizeof(double));
    if (!r || !p || !Ap) { free(r); free(p); free(Ap); return 1.0; }

    apply_neg_laplacian_2d(nx, ny, inv_dx2, inv_dy2, phi, Ap);
    double rr = 0.0;
    for (size_t i = 0; i < N; ++i) {
        r[i] = rhs[i] - Ap[i];
        p[i] = r[i];
        rr += r[i] * r[i];
    }
    for (size_t it = 0; it < max_iters && sqrt(rr) > 1e-11; ++it) {
        apply_neg_laplacian_2d(nx, ny, inv_dx2, inv_dy2, p, Ap);
        double pAp = 0.0;
        for (size_t i = 0; i < N; ++i) pAp += p[i] * Ap[i];
        if (pAp <= 1e-30) break;
        double alpha = rr / pAp;
        double rr_new = 0.0;
        for (size_t i = 0; i < N; ++i) {
            phi[i] += alpha * p[i];
            r[i]   -= alpha * Ap[i];
            rr_new += r[i] * r[i];
        }
        double beta = rr_new / rr;
        for (size_t i = 0; i < N; ++i) p[i] = r[i] + beta * p[i];
        rr = rr_new;
    }
    double res = sqrt(rr / (double)N);
    free(r); free(p); free(Ap);
    return res;
}

/* Apply 2D Schrodinger Hamiltonian H = -t_kin * nabla^2 + V(x,y) */
static void apply_schrodinger_2d(size_t nx, size_t ny, double tx, double ty,
                                 const double* V, const double* psi, double* Hpsi) {
    double kin_diag = 2.0 * (tx + ty);
    for (size_t iy = 0; iy < ny; ++iy) {
        size_t row = iy * nx;
        for (size_t ix = 0; ix < nx; ++ix) {
            size_t idx = row + ix;
            double v = (kin_diag + V[idx]) * psi[idx];
            if (ix > 0u)      v -= tx * psi[idx - 1u];
            if (ix + 1u < nx) v -= tx * psi[idx + 1u];
            if (iy > 0u)      v -= ty * psi[idx - nx];
            if (iy + 1u < ny) v -= ty * psi[idx + nx];
            Hpsi[idx] = v;
        }
    }
}

/* Reorthogonalized Lanczos eigensolver for lowest k_want states of 2D Schrodinger operator */
static int solve_schrodinger_2d_lanczos(size_t nx, size_t ny, double tx, double ty,
                                        const double* V, size_t k_want,
                                        double* evals_out, double* evecs_out) {
    size_t N = nx * ny;
    if (N <= 144u) {
        /* Exact dense diagonalization via LAPACK/fallback for small 2D grids */
        double* H = (double*)calloc(N * N, sizeof(double));
        double* ev = (double*)calloc(N, sizeof(double));
        double* U = (double*)calloc(N * N, sizeof(double));
        if (!H || !ev || !U) { free(H); free(ev); free(U); return -1; }
        double kin_diag = 2.0 * (tx + ty);
        for (size_t iy = 0; iy < ny; ++iy) {
            for (size_t ix = 0; ix < nx; ++ix) {
                size_t idx = iy * nx + ix;
                H[idx * N + idx] = kin_diag + V[idx];
                if (ix + 1u < nx) {
                    H[idx * N + (idx + 1u)] = -tx;
                    H[(idx + 1u) * N + idx] = -tx;
                }
                if (iy + 1u < ny) {
                    H[idx * N + (idx + nx)] = -ty;
                    H[(idx + nx) * N + idx] = -ty;
                }
            }
        }
        int rc = fl_dsyev(N, H, ev, U);
        if (rc == 0) {
            for (size_t k = 0; k < k_want && k < N; ++k) {
                evals_out[k] = ev[k];
                for (size_t i = 0; i < N; ++i) evecs_out[k * N + i] = U[i * N + k];
            }
        }
        free(H); free(ev); free(U);
        return rc;
    }

    size_t m = 64u;
    if (m > N) m = N;
    double* Q = (double*)calloc(m * N, sizeof(double));
    double* w = (double*)calloc(N, sizeof(double));
    double* T = (double*)calloc(m * m, sizeof(double));
    double* tev = (double*)calloc(m, sizeof(double));
    double* tvec = (double*)calloc(m * m, sizeof(double));
    if (!Q || !w || !T || !tev || !tvec) {
        free(Q); free(w); free(T); free(tev); free(tvec);
        return -1;
    }

    /* Deterministic smooth-plus-asymmetric starting vector overlapping both even and odd modes */
    double nrm0 = 0.0;
    for (size_t iy = 0; iy < ny; ++iy) {
        double sy = sin(M_PI * (double)(iy + 1u) / (double)(ny + 1u));
        for (size_t ix = 0; ix < nx; ++ix) {
            double sx = sin(M_PI * (double)(ix + 1u) / (double)(nx + 1u)) +
                        0.35 * sin(2.0 * M_PI * (double)(ix + 1u) / (double)(nx + 1u)) +
                        0.20 * sin(3.0 * M_PI * (double)(ix + 1u) / (double)(nx + 1u));
            double val = sx * (sy + 0.25 * sin(2.0 * M_PI * (double)(iy + 1u) / (double)(ny + 1u)));
            Q[iy * nx + ix] = val;
            nrm0 += val * val;
        }
    }
    nrm0 = sqrt(nrm0);
    for (size_t i = 0; i < N; ++i) Q[i] /= nrm0;

    size_t actual_m = 0u;
    for (size_t j = 0; j < m; ++j) {
        actual_m = j + 1u;
        apply_schrodinger_2d(nx, ny, tx, ty, V, &Q[j * N], w);
        /* Full Gram-Schmidt reorthogonalization (twice for machine orthogonality) */
        for (int pass = 0; pass < 2; ++pass) {
            for (size_t i = 0; i <= j; ++i) {
                double dot = 0.0;
                for (size_t r = 0; r < N; ++r) dot += Q[i * N + r] * w[r];
                if (pass == 0) {
                    T[i * m + j] = dot;
                    T[j * m + i] = dot;
                }
                for (size_t r = 0; r < N; ++r) w[r] -= dot * Q[i * N + r];
            }
        }
        double beta = 0.0;
        for (size_t r = 0; r < N; ++r) beta += w[r] * w[r];
        beta = sqrt(beta);
        if (beta < 1e-12 || j + 1u == m) break;
        T[(j + 1u) * m + j] = beta;
        T[j * m + (j + 1u)] = beta;
        for (size_t r = 0; r < N; ++r) Q[(j + 1u) * N + r] = w[r] / beta;
    }

    double* Tc = (double*)calloc(actual_m * actual_m, sizeof(double));
    if (!Tc) { free(Q); free(w); free(T); free(tev); free(tvec); return -1; }
    for (size_t i = 0; i < actual_m; ++i)
        for (size_t j = 0; j < actual_m; ++j) Tc[i * actual_m + j] = T[i * m + j];
    int rc = fl_dsyev(actual_m, Tc, tev, tvec);
    if (rc == 0) {
        for (size_t k = 0; k < k_want && k < actual_m; ++k) {
            evals_out[k] = tev[k];
            memset(&evecs_out[k * N], 0, N * sizeof(double));
            for (size_t j = 0; j < actual_m; ++j) {
                double cj = tvec[j * actual_m + k];
                for (size_t r = 0; r < N; ++r) evecs_out[k * N + r] += cj * Q[j * N + r];
            }
            double vn = 0.0;
            for (size_t r = 0; r < N; ++r) vn += evecs_out[k * N + r] * evecs_out[k * N + r];
            vn = sqrt(vn);
            if (vn > 1e-15) {
                for (size_t r = 0; r < N; ++r) evecs_out[k * N + r] /= vn;
            }
        }
    }
    free(Tc); free(Q); free(w); free(T); free(tev); free(tvec);
    return rc;
}

int moonlab_tcad_sige_2d_schrodinger_poisson(const moonlab_sp2d_config_t* cfg,
                                             moonlab_sp2d_result_t* out) {
    if (!cfg || !out || cfg->nx < 5u || cfg->ny < 5u || cfg->nx > 48u || cfg->ny > 48u ||
        cfg->lx_nm <= 0.0 || cfg->ly_nm <= 0.0 || cfg->m_eff_ratio <= 0.0 ||
        cfg->eps_r <= 0.0 || cfg->max_scf_iters == 0u) {
        return -1;
    }
    size_t nx = cfg->nx, ny = cfg->ny, N = nx * ny;
    double dx = cfg->lx_nm / (double)(nx + 1u);
    double dy = cfg->ly_nm / (double)(ny + 1u);

    /* hbar^2 / (2 m_0) = 38.0998 meV * nm^2 */
    const double hbar2_2m0 = 38.099821;
    double hbar2_2m = hbar2_2m0 / cfg->m_eff_ratio;
    double tx = hbar2_2m / (dx * dx);
    double ty = hbar2_2m / (dy * dy);

    /* 2D parabolic confinement: 0.5 * m* * omega^2 * r^2 = (hbar*omega)^2 / (4 * hbar^2/(2m*)) * r^2 */
    double k_conf = (cfg->omega_conf_mev * cfg->omega_conf_mev) / (4.0 * hbar2_2m);
    double sig_b = (cfg->barrier_width_nm > 0.5) ? cfg->barrier_width_nm : 3.0;

    /* 2D Hartree-Poisson constant: e^2 / (4*pi*eps_0) = 1439.9645 meV * nm.
     * In 2D effective slice of thickness t_z = 8 nm, -nabla^2 V_H = (4*pi*e^2/(4*pi*eps_0*eps_r*t_z)) * n_2d(x,y)
     * with repulsive self-interaction factor (N_e - 1) for Hartree (or N_e for total electron cloud). */
    const double e2_4pie0_mev_nm = 1439.9645;
    const double t_z_eff_nm = 8.0;
    double poisson_pref = (4.0 * M_PI * e2_4pie0_mev_nm) / (cfg->eps_r * t_z_eff_nm);
    double n_hartree = (cfg->num_electrons > 1.0) ? (cfg->num_electrons - 1.0) : (0.5 * cfg->num_electrons);
    if (n_hartree < 0.0) n_hartree = 0.0;

    double* V_ext = (double*)calloc(N, sizeof(double));
    double* V_tot = (double*)calloc(N, sizeof(double));
    double* V_hartree = (double*)calloc(N, sizeof(double));
    double* rhs = (double*)calloc(N, sizeof(double));
    double* evecs = (double*)calloc(3u * N, sizeof(double));
    if (!V_ext || !V_tot || !V_hartree || !rhs || !evecs) {
        free(V_ext); free(V_tot); free(V_hartree); free(rhs); free(evecs);
        return -1;
    }

    for (size_t iy = 0; iy < ny; ++iy) {
        double y = ((double)(iy + 1u) * dy) - 0.5 * cfg->ly_nm;
        for (size_t ix = 0; ix < nx; ++ix) {
            double x = ((double)(ix + 1u) * dx) - 0.5 * cfg->lx_nm;
            double v = k_conf * (x * x + y * y);
            if (cfg->barrier_mev > 0.0) {
                v += cfg->barrier_mev * exp(-(x * x) / (2.0 * sig_b * sig_b));
            }
            if (fabs(cfg->detuning_mev) > 1e-15) {
                v += cfg->detuning_mev * (x / cfg->lx_nm);
            }
            V_ext[iy * nx + ix] = v;
            V_tot[iy * nx + ix] = v;
        }
    }

    double evals[3] = {0.0, 0.0, 0.0};
    double alpha = (cfg->mixing_alpha > 0.0 && cfg->mixing_alpha <= 1.0) ? cfg->mixing_alpha : 0.30;
    double tol = (cfg->scf_tol_mev > 0.0) ? cfg->scf_tol_mev : 1e-5;
    double v_diff = 1e9, prev_diff = 1e30;
    double p_res = 0.0;
    size_t it = 0u;
    bool conv = false;

    for (it = 0u; it < cfg->max_scf_iters; ++it) {
        if (solve_schrodinger_2d_lanczos(nx, ny, tx, ty, V_tot, 3u, evals, evecs) != 0) {
            free(V_ext); free(V_tot); free(V_hartree); free(rhs); free(evecs);
            return -1;
        }
        /* Charge density n(x,y) = sum_k occ_k |psi_k(x,y)|^2 / (dx * dy) */
        double inv_cell = 1.0 / (dx * dy);
        for (size_t i = 0; i < N; ++i) {
            double p0 = evecs[i] * evecs[i];
            rhs[i] = poisson_pref * n_hartree * p0 * inv_cell;
        }
        p_res = solve_poisson_2d_cg(nx, ny, dx, dy, rhs, V_hartree, 300u);

        v_diff = 0.0;
        for (size_t i = 0; i < N; ++i) {
            double v_new = V_ext[i] + V_hartree[i];
            double d = fabs(v_new - V_tot[i]);
            if (d > v_diff) v_diff = d;
        }
        if (v_diff > prev_diff && alpha > 0.05) {
            alpha = fmax(0.05, alpha * 0.7);
        }
        prev_diff = v_diff;
        for (size_t i = 0; i < N; ++i) {
            double v_new = V_ext[i] + V_hartree[i];
            V_tot[i] = (1.0 - alpha) * V_tot[i] + alpha * v_new;
        }
        if (v_diff < tol) {
            conv = true;
            it++;
            break;
        }
    }

    /* Compute on-dot Hartree Coulomb energy U = int |psi_0|^2 V_H(1-electron) dx dy */
    double u_coul = 0.0;
    if (n_hartree > 1e-12) {
        for (size_t i = 0; i < N; ++i) {
            u_coul += (evecs[i] * evecs[i]) * (V_hartree[i] / n_hartree);
        }
    } else {
        /* Estimate single-electron self-Hartree U from Poisson solve for 1 electron */
        double inv_cell = 1.0 / (dx * dy);
        for (size_t i = 0; i < N; ++i) rhs[i] = poisson_pref * (evecs[i] * evecs[i]) * inv_cell;
        memset(V_hartree, 0, N * sizeof(double));
        solve_poisson_2d_cg(nx, ny, dx, dy, rhs, V_hartree, 300u);
        for (size_t i = 0; i < N; ++i) u_coul += (evecs[i] * evecs[i]) * V_hartree[i];
    }

    double orb_split = evals[1] - evals[0];
    double j_uev = 0.0;
    if (cfg->barrier_mev > 0.0 && u_coul > 1e-9) {
        /* For symmetric double dot: tunnel splitting 2*t_c = E_1 - E_0 => J = 4*t_c^2 / U (in uev = 1000*mev) */
        double tc = 0.5 * orb_split;
        j_uev = 1000.0 * (4.0 * tc * tc) / u_coul;
    }

    out->ground_energy_mev = evals[0];
    out->first_excited_mev = evals[1];
    out->second_excited_mev = evals[2];
    out->orbital_splitting_mev = orb_split;
    out->exchange_j_uev = j_uev;
    out->coulomb_u_mev = u_coul;
    out->poisson_residual = p_res;
    out->scf_potential_diff_mev = v_diff;
    out->scf_iters = it;
    out->converged = conv;

    free(V_ext); free(V_tot); free(V_hartree); free(rhs); free(evecs);
    return 0;
}

/* =========================================================================
 * 2. Coupled Transmon Exact Diagonalization + EPR + T1/T2 Decoherence
 * ========================================================================= */

static int build_single_transmon_basis(double ej_ghz, double ec_ghz, size_t n_keep,
                                       double* levels_out, double* n_mat_out, double* phi2_out) {
    size_t n_cut = 16u;
    size_t dim = 2u * n_cut + 1u;
    double* H = (double*)calloc(dim * dim, sizeof(double));
    double* ev = (double*)calloc(dim, sizeof(double));
    double* V = (double*)calloc(dim * dim, sizeof(double));
    if (!H || !ev || !V) { free(H); free(ev); free(V); return -1; }
    for (size_t i = 0; i < dim; ++i) {
        double nq = (double)((int)i - (int)n_cut);
        H[i * dim + i] = 4.0 * ec_ghz * nq * nq;
        if (i + 1u < dim) {
            H[i * dim + (i + 1u)] = -0.5 * ej_ghz;
            H[(i + 1u) * dim + i] = -0.5 * ej_ghz;
        }
    }
    int rc = fl_dsyev(dim, H, ev, V);
    if (rc == 0) {
        for (size_t a = 0; a < n_keep; ++a) {
            levels_out[a] = ev[a] - ev[0];
            for (size_t b = 0; b < n_keep; ++b) {
                double n_ab = 0.0;
                for (size_t i = 0; i < dim; ++i) {
                    double nq = (double)((int)i - (int)n_cut);
                    n_ab += V[i * dim + a] * nq * V[i * dim + b];
                }
                n_mat_out[a * n_keep + b] = n_ab;
            }
        }
        /* Compute <1|1 - cos(phi)|1> - <0|1 - cos(phi)|0> for inductive energy participation */
        double e_cos0 = 0.0, e_cos1 = 0.0;
        for (size_t i = 0; i + 1u < dim; ++i) {
            e_cos0 += V[i * dim + 0] * V[(i + 1u) * dim + 0];
            e_cos1 += V[i * dim + 1] * V[(i + 1u) * dim + 1];
        }
        /* <cos(phi)> = sum_i (V_i V_{i+1}) -> inductive excitation energy E_J*(<cos>_0 - <cos>_1) */
        *phi2_out = 2.0 * ej_ghz * (e_cos0 - e_cos1);
    }
    free(H); free(ev); free(V);
    return rc;
}

int moonlab_tcad_coupled_transmon_epr(
    double ej1_ghz, double ec1_ghz,
    double ej2_ghz, double ec2_ghz,
    double g_eff_mhz,
    double kappa_mhz,
    double q_dielectric,
    double x_qp,
    double gamma_phi_mhz,
    size_t n_levels_per_mode,
    moonlab_coupled_transmon_result_t* out) {
    if (!out || ej1_ghz <= 0.0 || ec1_ghz <= 0.0 || ej2_ghz <= 0.0 || ec2_ghz <= 0.0 ||
        n_levels_per_mode < 3u || n_levels_per_mode > 8u) {
        return -1;
    }
    size_t M = n_levels_per_mode;
    size_t D = M * M;
    double* e1 = (double*)calloc(M, sizeof(double));
    double* e2 = (double*)calloc(M, sizeof(double));
    double* n1 = (double*)calloc(M * M, sizeof(double));
    double* n2 = (double*)calloc(M * M, sizeof(double));
    double* H2 = (double*)calloc(D * D, sizeof(double));
    double* ev = (double*)calloc(D, sizeof(double));
    double* V  = (double*)calloc(D * D, sizeof(double));
    if (!e1 || !e2 || !n1 || !n2 || !H2 || !ev || !V) {
        free(e1); free(e2); free(n1); free(n2); free(H2); free(ev); free(V);
        return -1;
    }

    double ind1 = 0.0, ind2 = 0.0;
    if (build_single_transmon_basis(ej1_ghz, ec1_ghz, M, e1, n1, &ind1) != 0 ||
        build_single_transmon_basis(ej2_ghz, ec2_ghz, M, e2, n2, &ind2) != 0) {
        free(e1); free(e2); free(n1); free(n2); free(H2); free(ev); free(V);
        return -1;
    }

    /* Normalize charge coupling so g_eff_ghz = coupling * |<0|n1|1>| * |<0|n2|1>| */
    double n1_01 = fabs(n1[0 * M + 1u]);
    double n2_01 = fabs(n2[0 * M + 1u]);
    double g_ghz = g_eff_mhz * 1e-3;
    double j_chg = (n1_01 * n2_01 > 1e-12) ? (g_ghz / (n1_01 * n2_01)) : 0.0;

    for (size_t a = 0; a < M; ++a) {
        for (size_t b = 0; b < M; ++b) {
            size_t row = a * M + b;
            H2[row * D + row] = e1[a] + e2[b];
            for (size_t ap = 0; ap < M; ++ap) {
                for (size_t bp = 0; bp < M; ++bp) {
                    size_t col = ap * M + bp;
                    H2[row * D + col] += j_chg * n1[a * M + ap] * n2[b * M + bp];
                }
            }
        }
    }

    int rc = fl_dsyev(D, H2, ev, V);
    if (rc != 0) {
        free(e1); free(e2); free(n1); free(n2); free(H2); free(ev); free(V);
        return -1;
    }

    /* Identify dressed states |00>, |10>, |01>, |20>, |02>, |11> by maximum bare-state overlap */
    size_t targets[6] = {0u, 1u * M + 0u, 0u * M + 1u, 2u * M + 0u, 0u * M + 2u, 1u * M + 1u};
    size_t idx_dr[6] = {0u, 0u, 0u, 0u, 0u, 0u};
    for (int t = 0; t < 6; ++t) {
        double best_ov = -1.0;
        for (size_t k = 0; k < D; ++k) {
            double ov = fabs(V[targets[t] * D + k]);
            if (ov > best_ov) { best_ov = ov; idx_dr[t] = k; }
        }
    }

    double E00 = ev[idx_dr[0]];
    double E10 = ev[idx_dr[1]] - E00;
    double E01 = ev[idx_dr[2]] - E00;
    double E20 = ev[idx_dr[3]] - E00;
    double E02 = ev[idx_dr[4]] - E00;
    double E11 = ev[idx_dr[5]] - E00;

    out->f01_q1_ghz = E10;
    out->f01_q2_ghz = E01;
    out->alpha_q1_mhz = 1000.0 * ((E20 - E10) - E10);
    out->alpha_q2_mhz = 1000.0 * ((E02 - E01) - E01);
    out->zz_crosstalk_mhz = 1000.0 * (E11 - E10 - E01);

    /* Dressed junction energy participation ratios p_m from hybrid eigenmode weights */
    double w1_on_1 = V[(1u * M + 0u) * D + idx_dr[1]] * V[(1u * M + 0u) * D + idx_dr[1]];
    double w2_on_2 = V[(0u * M + 1u) * D + idx_dr[2]] * V[(0u * M + 1u) * D + idx_dr[2]];
    double epr_bare1 = (e1[1] > 1e-9) ? fmin(1.0, (0.5 * ind1) / (0.5 * e1[1])) : 1.0;
    double epr_bare2 = (e2[1] > 1e-9) ? fmin(1.0, (0.5 * ind2) / (0.5 * e2[1])) : 1.0;
    out->epr_p1 = w1_on_1 * epr_bare1;
    out->epr_p2 = w2_on_2 * epr_bare2;

    /* T1/T2 rate budget for mode 1 (in 1/us):
     *   Gamma_Purcell = 2*pi*kappa_MHz*(g/Delta)^2
     *   Gamma_diel    = 2*pi*f01_MHz / Q_diel
     *   Gamma_qp      = (2*pi*f01_MHz) * (x_qp / pi) * sqrt(2*Delta_Al / (h*f01))  (Delta_Al ~ 46 GHz) */
    double omega1_us = 2.0 * M_PI * E10 * 1000.0;
    double det_mhz = fabs(E10 - E01) * 1000.0;
    if (det_mhz < 50.0) det_mhz = 50.0;
    double gamma_purcell = 2.0 * M_PI * fmax(0.0, kappa_mhz) * (g_eff_mhz / det_mhz) * (g_eff_mhz / det_mhz);
    double gamma_diel = (q_dielectric > 1.0) ? (omega1_us / q_dielectric) : 0.0;
    double delta_al_ghz = 46.0;
    double gamma_qp = (x_qp > 0.0) ? (omega1_us * (x_qp / M_PI) * sqrt(2.0 * delta_al_ghz / fmax(E10, 0.1))) : 0.0;
    double gamma1 = gamma_purcell + gamma_diel + gamma_qp;
    double gamma2 = 0.5 * gamma1 + 2.0 * M_PI * fmax(0.0, gamma_phi_mhz);

    out->t1_total_us = (gamma1 > 1e-12) ? (1.0 / gamma1) : 1e9;
    out->t2_total_us = (gamma2 > 1e-12) ? (1.0 / gamma2) : 1e9;

    free(e1); free(e2); free(n1); free(n2); free(H2); free(ev); free(V);
    return 0;
}

/* =========================================================================
 * 3. Driven Superconducting Floquet Quasienergy Solver
 * ========================================================================= */

static void mat_mul_c(size_t n, const double _Complex* A, const double _Complex* B,
                      double _Complex* C) {
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            double _Complex s = 0.0;
            for (size_t k = 0; k < n; ++k) s += A[i * n + k] * B[k * n + j];
            C[i * n + j] = s;
        }
    }
}

/* Exact exp(-i * dt * H) for small real symmetric H via eigendecomposition */
static int exp_minus_i_sym(size_t dim, const double* H_rad, double dt, double _Complex* U_out) {
    double* ev = (double*)malloc(dim * sizeof(double));
    double* V = (double*)malloc(dim * dim * sizeof(double));
    if (!ev || !V) { free(ev); free(V); return -1; }
    int rc = fl_dsyev(dim, H_rad, ev, V);
    if (rc == 0) {
        for (size_t i = 0; i < dim; ++i) {
            for (size_t j = 0; j < dim; ++j) {
                double _Complex s = 0.0;
                for (size_t k = 0; k < dim; ++k) {
                    s += V[i * dim + k] * cexp(-I * ev[k] * dt) * V[j * dim + k];
                }
                U_out[i * dim + j] = s;
            }
        }
    }
    free(ev); free(V);
    return rc;
}

int moonlab_tcad_floquet_spectrum(size_t dim,
                                  const double* H0_ghz,
                                  const double* Hdrive,
                                  double drive_amp_ghz,
                                  double drive_freq_ghz,
                                  size_t num_harmonics,
                                  moonlab_floquet_result_t* out) {
    if (!H0_ghz || !Hdrive || !out || dim < 2u || dim > 8u ||
        drive_freq_ghz <= 0.0 || num_harmonics < 1u || num_harmonics > 8u) {
        return -1;
    }

    /* 1) Exact Sambe-space Floquet Hamiltonian H_F of size (2*M + 1)*dim:
     *    (H_F)_{m, m}   = H_0 + m * omega_d * I
     *    (H_F)_{m, m+-1} = 0.5 * drive_amp * H_drive */
    size_t n_blocks = 2u * num_harmonics + 1u;
    size_t big = n_blocks * dim;
    double* HF = (double*)calloc(big * big, sizeof(double));
    double* fev = (double*)calloc(big, sizeof(double));
    double* fvec = (double*)calloc(big * big, sizeof(double));
    if (!HF || !fev || !fvec) { free(HF); free(fev); free(fvec); return -1; }

    for (size_t b = 0; b < n_blocks; ++b) {
        double m_val = (double)((int)b - (int)num_harmonics);
        size_t off = b * dim;
        for (size_t i = 0; i < dim; ++i) {
            for (size_t j = 0; j < dim; ++j) {
                double h0 = 0.5 * (H0_ghz[i * dim + j] + H0_ghz[j * dim + i]);
                HF[(off + i) * big + (off + j)] = h0 + ((i == j) ? (m_val * drive_freq_ghz) : 0.0);
                double hd = 0.5 * drive_amp_ghz * 0.5 * (Hdrive[i * dim + j] + Hdrive[j * dim + i]);
                if (b + 1u < n_blocks) {
                    HF[(off + i) * big + ((b + 1u) * dim + j)] = hd;
                    HF[((b + 1u) * dim + i) * big + (off + j)] = hd;
                }
            }
        }
    }
    if (fl_dsyev(big, HF, fev, fvec) != 0) {
        free(HF); free(fev); free(fvec);
        return -1;
    }

    /* Extract the dim quasienergies inside the fundamental Brillouin zone [-omega_d/2, +omega_d/2) */
    double half_w = 0.5 * drive_freq_ghz;
    double q_e[8] = {0.0};
    size_t found = 0u;
    for (size_t k = 0; k < big && found < dim; ++k) {
        if (fev[k] >= -half_w - 1e-12 && fev[k] < half_w - 1e-12) {
            q_e[found++] = fev[k];
        }
    }
    /* Fallback if an eigenvalue sits right on the zone boundary */
    for (size_t k = 0; k < big && found < dim; ++k) {
        if (fev[k] >= -half_w - 1e-6 && fev[k] <= half_w + 1e-6) {
            bool dup = false;
            for (size_t j = 0; j < found; ++j) {
                if (fabs(q_e[j] - fev[k]) < 1e-9) { dup = true; break; }
            }
            if (!dup) q_e[found++] = fev[k];
        }
    }
    /* Sort ascending */
    for (size_t i = 0; i < found; ++i) {
        for (size_t j = i + 1u; j < found; ++j) {
            if (q_e[j] < q_e[i]) { double t = q_e[i]; q_e[i] = q_e[j]; q_e[j] = t; }
        }
    }

    /* 2) Independent Time-Domain One-Period Unitary Propagator U(T, 0) via midpoint unitary product!
     *    With H in GHz, phase is exp(-i * 2*pi * H_ghz * t_ns), period T = 1 / drive_freq_ghz. */
    double T_period = 1.0 / drive_freq_ghz;
    const size_t n_steps = 96u;
    double dt = T_period / (double)n_steps;
    double* Ht = (double*)malloc(dim * dim * sizeof(double));
    double _Complex* U_tot = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
    double _Complex* U_step = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
    double _Complex* U_tmp = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
    if (!Ht || !U_tot || !U_step || !U_tmp) {
        free(Ht); free(U_tot); free(U_step); free(U_tmp);
        free(HF); free(fev); free(fvec);
        return -1;
    }
    for (size_t i = 0; i < dim; ++i) U_tot[i * dim + i] = 1.0;

    for (size_t st = 0; st < n_steps; ++st) {
        double t_mid = ((double)st + 0.5) * dt;
        double drive_cos = drive_amp_ghz * cos(2.0 * M_PI * drive_freq_ghz * t_mid);
        for (size_t i = 0; i < dim * dim; ++i) {
            Ht[i] = 2.0 * M_PI * (H0_ghz[i] + drive_cos * Hdrive[i]);
        }
        exp_minus_i_sym(dim, Ht, dt, U_step);
        mat_mul_c(dim, U_step, U_tot, U_tmp);
        memcpy(U_tot, U_tmp, dim * dim * sizeof(double _Complex));
    }

    /* Verify unitarity ||U^dag U - I||_F */
    double unit_err2 = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        for (size_t j = 0; j < dim; ++j) {
            double _Complex s = 0.0;
            for (size_t k = 0; k < dim; ++k) s += conj(U_tot[k * dim + i]) * U_tot[k * dim + j];
            double _Complex d = s - ((i == j) ? 1.0 : 0.0);
            unit_err2 += creal(d) * creal(d) + cimag(d) * cimag(d);
        }
    }

    /* Cross-check Sambe quasienergies against U(T) via min singular value of (U(T) - e^{-i*2pi*eps*T} I) */
    double max_cross = 0.0;
    for (size_t a = 0; a < dim; ++a) {
        double _Complex lam = cexp(-I * 2.0 * M_PI * q_e[a] * T_period);
        /* Build Hermitian M = (U - lam*I)^dag (U - lam*I); its smallest eigenvalue = min_v ||(U - lam I)v||^2 */
        double _Complex* M = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
        double* mev = (double*)calloc(dim, sizeof(double));
        if (M && mev) {
            for (size_t i = 0; i < dim; ++i) {
                for (size_t j = 0; j < dim; ++j) {
                    double _Complex s = 0.0;
                    for (size_t k = 0; k < dim; ++k) {
                        double _Complex aki = U_tot[k * dim + i] - ((k == i) ? lam : 0.0);
                        double _Complex akj = U_tot[k * dim + j] - ((k == j) ? lam : 0.0);
                        s += conj(aki) * akj;
                    }
                    M[i * dim + j] = s;
                }
            }
            fl_zheev(dim, M, mev, NULL);
            double res = sqrt(fmax(0.0, mev[0]));
            if (res > max_cross) max_cross = res;
        }
        free(M); free(mev);
    }

    memset(out, 0, sizeof(*out));
    out->dim = dim;
    for (size_t i = 0; i < dim; ++i) out->quasienergies_ghz[i] = q_e[i];
    out->propagator_unitarity_err = sqrt(unit_err2);
    out->sambe_propagator_diff = max_cross;

    free(Ht); free(U_tot); free(U_step); free(U_tmp);
    free(HF); free(fev); free(fvec);
    return 0;
}
