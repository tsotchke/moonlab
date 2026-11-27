/**
 * @file chemistry_frontier.c
 * @brief D4 FCIDUMP Parser, Iterative S-CORE SQD & Fast Krylov SKQD, AIMD Forces,
 *        ADAPT-VQE Pool Selector & Non-Adiabatic Vibronic Holstein Dynamics.
 */

#include "chemistry_frontier.h"
#include "../dynamics/open_systems.h"
#include "../frontier_internal/frontier_linalg.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * 1. Standard FCIDUMP Molecular Integral Parser
 * ========================================================================= */

moonlab_fcidump_t* moonlab_fcidump_parse(const char* text) {
    if (!text) return NULL;
    size_t norb = 0u, nelec = 0u;
    int ms2 = 0;
    const char* p = strstr(text, "NORB");
    if (p) { const char* eq = strchr(p, '='); if (eq) norb = (size_t)strtoull(eq + 1, NULL, 10); }
    p = strstr(text, "NELEC");
    if (p) { const char* eq = strchr(p, '='); if (eq) nelec = (size_t)strtoull(eq + 1, NULL, 10); }
    p = strstr(text, "MS2");
    if (p) { const char* eq = strchr(p, '='); if (eq) ms2 = (int)strtol(eq + 1, NULL, 10); }
    if (norb == 0u || norb > 32u) return NULL;

    const char* body = strstr(text, "&END");
    if (body) body += 4;
    else {
        body = strchr(text, '/');
        if (body) body += 1;
        else return NULL;
    }

    moonlab_fcidump_t* fci = (moonlab_fcidump_t*)calloc(1, sizeof(*fci));
    if (!fci) return NULL;
    fci->norb = norb;
    fci->nelec = nelec;
    fci->ms2 = ms2;
    fci->h1 = (double*)calloc(norb * norb, sizeof(double));
    size_t n4 = norb * norb * norb * norb;
    fci->h2 = (double*)calloc(n4, sizeof(double));
    if (!fci->h1 || !fci->h2) { moonlab_fcidump_free(fci); return NULL; }

    while (*body) {
        double val = 0.0;
        size_t i = 0, j = 0, k = 0, l = 0;
        int nread = 0;
        if (sscanf(body, " %lf %zu %zu %zu %zu%n", &val, &i, &j, &k, &l, &nread) == 5) {
            if (i == 0u && j == 0u && k == 0u && l == 0u) {
                fci->e_core = val;
            } else if (k == 0u && l == 0u && i >= 1u && j >= 1u && i <= norb && j <= norb) {
                fci->h1[(i - 1u) * norb + (j - 1u)] = val;
                fci->h1[(j - 1u) * norb + (i - 1u)] = val;
            } else if (i >= 1u && j >= 1u && k >= 1u && l >= 1u &&
                       i <= norb && j <= norb && k <= norb && l <= norb) {
                size_t a = i - 1u, b = j - 1u, c = k - 1u, d = l - 1u;
                size_t idx[8][4] = {
                    {a,b,c,d}, {b,a,c,d}, {a,b,d,c}, {b,a,d,c},
                    {c,d,a,b}, {d,c,a,b}, {c,d,b,a}, {d,c,b,a}
                };
                for (int s = 0; s < 8; ++s) {
                    size_t off = (((idx[s][0] * norb + idx[s][1]) * norb + idx[s][2]) * norb + idx[s][3]);
                    fci->h2[off] = val;
                }
            }
            body += nread;
        } else {
            const char* nl = strchr(body, '\n');
            if (!nl) break;
            body = nl + 1;
        }
    }
    return fci;
}

void moonlab_fcidump_free(moonlab_fcidump_t* fci) {
    if (!fci) return;
    free(fci->h1);
    free(fci->h2);
    free(fci);
}

/* Exact matrix element <bra| H |ket> for computational basis bitstrings bra, ket */
static double _Complex pauli_sum_matrix_elem(const moonlab_pauli_sum_t* H, uint64_t bra, uint64_t ket) {
    uint64_t x_need = bra ^ ket;
    size_t n = H->num_qubits;
    double _Complex acc = 0.0;
    for (size_t i = 0; i < H->cap; ++i) {
        if (H->states[i] != 1u) continue;
        const moonlab_pauli_str_t* p = &H->keys[i];
        if (p->x[0] != x_need) continue;
        double _Complex ph = 1.0;
        uint64_t zmask = p->z[0];
        uint64_t xmask = p->x[0];
        uint64_t z_only = zmask & ~xmask;
        uint64_t y_bits = zmask & xmask;
        if (fl_popcount64(z_only & ket) & 1u) ph = -ph;
        for (size_t q = 0; q < n; ++q) {
            if ((y_bits >> q) & 1ULL) {
                ph *= ((ket >> q) & 1ULL) ? (-1.0 * I) : (1.0 * I);
            }
        }
        acc += H->coeffs[i] * ph;
    }
    return acc;
}

/* =========================================================================
 * 2. Iterative S-CORE SQD (Occupancy-Weighted Recovery) & Fast Krylov SKQD
 * ========================================================================= */

static uint64_t sqd_recover_bitstring(uint64_t b, size_t n, size_t target_nelec,
                                      const double* occ, uint64_t* rng) {
    size_t hw = fl_popcount64(b);
    while (hw > target_nelec) {
        double tot = 0.0;
        for (size_t q = 0; q < n; ++q) {
            if ((b >> q) & 1ULL) tot += fmax(0.02, 1.0 - occ[q]);
        }
        double u = fl_uniform01(rng) * tot;
        double acc = 0.0;
        size_t pick = 0u;
        for (size_t q = 0; q < n; ++q) {
            if (!((b >> q) & 1ULL)) continue;
            pick = q;
            acc += fmax(0.02, 1.0 - occ[q]);
            if (u <= acc) break;
        }
        b &= ~(1ULL << pick);
        hw--;
    }
    while (hw < target_nelec) {
        double tot = 0.0;
        for (size_t q = 0; q < n; ++q) {
            if (!((b >> q) & 1ULL)) tot += fmax(0.02, occ[q]);
        }
        double u = fl_uniform01(rng) * tot;
        double acc = 0.0;
        size_t pick = 0u;
        for (size_t q = 0; q < n; ++q) {
            if ((b >> q) & 1ULL) continue;
            pick = q;
            acc += fmax(0.02, occ[q]);
            if (u <= acc) break;
        }
        b |= (1ULL << pick);
        hw++;
    }
    return b;
}

int moonlab_chem_sqd_solve(const moonlab_pauli_sum_t* H,
                           size_t target_nelec,
                           const uint64_t* raw_bitstrings,
                           size_t num_samples,
                           moonlab_sqd_result_t* out) {
    if (!H || !raw_bitstrings || num_samples == 0u || !out || H->num_qubits > 64u ||
        target_nelec > H->num_qubits) {
        return -1;
    }
    size_t n = H->num_qubits;
    uint64_t mask = (n == 64u) ? ~0ULL : ((1ULL << n) - 1ULL);

    /* Initialize average orbital occupancies n_q from valid-particle-number samples */
    double occ[64];
    memset(occ, 0, sizeof(occ));
    size_t valid_cnt = 0u;
    for (size_t s = 0; s < num_samples; ++s) {
        uint64_t b = raw_bitstrings[s] & mask;
        if (fl_popcount64(b) == target_nelec) {
            valid_cnt++;
            for (size_t q = 0; q < n; ++q) if ((b >> q) & 1ULL) occ[q] += 1.0;
        }
    }
    if (valid_cnt > 0u) {
        for (size_t q = 0; q < n; ++q) occ[q] /= (double)valid_cnt;
    } else {
        for (size_t q = 0; q < n; ++q) occ[q] = (double)target_nelec / (double)n;
    }

    uint64_t* uniq = (uint64_t*)calloc(num_samples + 1u, sizeof(uint64_t));
    if (!uniq) return -1;

    uint64_t rng = 0x5C08E2026ULL;
    size_t n_uniq = 0u, recovered = 0u;
    double e0 = 0.0, e1 = 0.0;

    /* Iterative S-CORE configuration recovery (Robledo-Moreno et al. 2024) */
    for (size_t scf = 0; scf < 4u; ++scf) {
        n_uniq = 0u;
        recovered = 0u;
        for (size_t s = 0; s < num_samples; ++s) {
            uint64_t b = raw_bitstrings[s] & mask;
            if (fl_popcount64(b) != target_nelec) {
                recovered++;
                b = sqd_recover_bitstring(b, n, target_nelec, occ, &rng);
            }
            bool seen = false;
            for (size_t j = 0; j < n_uniq; ++j) if (uniq[j] == b) { seen = true; break; }
            if (!seen) uniq[n_uniq++] = b;
        }

        double* Hsub = (double*)calloc(n_uniq * n_uniq, sizeof(double));
        double* ev = (double*)calloc(n_uniq, sizeof(double));
        double* V = (double*)calloc(n_uniq * n_uniq, sizeof(double));
        if (!Hsub || !ev || !V) {
            free(Hsub); free(ev); free(V); free(uniq);
            return -1;
        }
        for (size_t i = 0; i < n_uniq; ++i) {
            for (size_t j = i; j < n_uniq; ++j) {
                double v = creal(pauli_sum_matrix_elem(H, uniq[i], uniq[j]));
                Hsub[i * n_uniq + j] = v;
                Hsub[j * n_uniq + i] = v;
            }
        }
        int rc = fl_dsyev(n_uniq, Hsub, ev, V);
        if (rc != 0) {
            free(Hsub); free(ev); free(V); free(uniq);
            return -1;
        }
        e0 = ev[0];
        e1 = (n_uniq > 1u) ? ev[1] : ev[0];

        double max_d = 0.0;
        for (size_t q = 0; q < n; ++q) {
            double oq = 0.0;
            for (size_t i = 0; i < n_uniq; ++i) {
                if ((uniq[i] >> q) & 1ULL) oq += V[i * n_uniq + 0] * V[i * n_uniq + 0];
            }
            double d = fabs(oq - occ[q]);
            if (d > max_d) max_d = d;
            occ[q] = oq;
        }
        free(Hsub); free(ev); free(V);
        if (max_d < 1e-6 || recovered == 0u) break;
    }

    out->subspace_dim = n_uniq;
    out->ground_energy = e0;
    out->first_excited_energy = e1;
    out->recovered_configs = recovered;

    free(uniq);
    return 0;
}

static void apply_pauli_vec(size_t n, const moonlab_pauli_str_t* p,
                            const double _Complex* in, double _Complex* out) {
    size_t dim = (size_t)1u << n;
    uint64_t xm = p->x[0], zm = p->z[0];
    uint64_t z_only = zm & ~xm, y_bits = zm & xm;
    for (size_t col = 0; col < dim; ++col) {
        size_t row = col ^ (size_t)xm;
        double _Complex ph = (fl_popcount64(z_only & (uint64_t)col) & 1u) ? -1.0 : 1.0;
        for (size_t q = 0; q < n; ++q) {
            if ((y_bits >> q) & 1ULL) ph *= ((col >> q) & 1u) ? (-1.0 * I) : (1.0 * I);
        }
        out[row] = in[col] * ph;
    }
}

int moonlab_chem_skqd_solve(const moonlab_pauli_sum_t* H,
                            uint64_t hf_bitstring,
                            size_t krylov_dim,
                            double* out_ground_energy) {
    if (!H || !out_ground_energy || krylov_dim == 0u || H->num_qubits > 12u) return -1;
    size_t n = H->num_qubits;
    size_t dim = (size_t)1u << n;
    if (hf_bitstring >= dim) return -1;
    if (krylov_dim > dim) krylov_dim = dim;

    /* Fast O(N_terms * 2^n) Lanczos Krylov basis with full reorthogonalization */
    double* Q = (double*)calloc(krylov_dim * dim, sizeof(double));
    double* w = (double*)calloc(dim, sizeof(double));
    double* T = (double*)calloc(krylov_dim * krylov_dim, sizeof(double));
    double* ev = (double*)calloc(krylov_dim, sizeof(double));
    double _Complex* vc = (double _Complex*)calloc(dim, sizeof(double _Complex));
    double _Complex* tmp = (double _Complex*)calloc(dim, sizeof(double _Complex));
    if (!Q || !w || !T || !ev || !vc || !tmp) {
        free(Q); free(w); free(T); free(ev); free(vc); free(tmp);
        return -1;
    }
    Q[hf_bitstring] = 1.0;

    size_t actual_k = 0u;
    for (size_t k = 0; k < krylov_dim; ++k) {
        actual_k = k + 1u;
        for (size_t i = 0; i < dim; ++i) vc[i] = Q[k * dim + i];
        memset(w, 0, dim * sizeof(double));
        for (size_t t = 0; t < H->cap; ++t) {
            if (H->states[t] != 1u || cabs(H->coeffs[t]) < 1e-15) continue;
            apply_pauli_vec(n, &H->keys[t], vc, tmp);
            double _Complex c = H->coeffs[t];
            for (size_t i = 0; i < dim; ++i) w[i] += creal(c * tmp[i]);
        }
        for (size_t j = 0; j <= k; ++j) {
            double dot = 0.0;
            for (size_t i = 0; i < dim; ++i) dot += Q[j * dim + i] * w[i];
            T[j * krylov_dim + k] = dot;
            T[k * krylov_dim + j] = dot;
            for (size_t i = 0; i < dim; ++i) w[i] -= dot * Q[j * dim + i];
        }
        double beta = 0.0;
        for (size_t i = 0; i < dim; ++i) beta += w[i] * w[i];
        beta = sqrt(beta);
        if (beta < 1e-12 || k + 1u == krylov_dim) break;
        T[(k + 1u) * krylov_dim + k] = beta;
        T[k * krylov_dim + (k + 1u)] = beta;
        for (size_t i = 0; i < dim; ++i) Q[(k + 1u) * dim + i] = w[i] / beta;
    }

    double* Tcomp = (double*)calloc(actual_k * actual_k, sizeof(double));
    if (!Tcomp) {
        free(Q); free(w); free(T); free(ev); free(vc); free(tmp);
        return -1;
    }
    for (size_t i = 0; i < actual_k; ++i)
        for (size_t j = 0; j < actual_k; ++j) Tcomp[i * actual_k + j] = T[i * krylov_dim + j];
    int rc = fl_dsyev(actual_k, Tcomp, ev, NULL);
    if (rc == 0) *out_ground_energy = ev[0];

    free(Q); free(w); free(T); free(Tcomp); free(ev); free(vc); free(tmp);
    return rc;
}

double moonlab_chem_aimd_nuclear_force(moonlab_pes_energy_fn_t energy_fn, void* ctx,
                                       double bond_r, double dr) {
    if (!energy_fn || dr <= 0.0) return 0.0;
    return -(energy_fn(bond_r + dr, ctx) - energy_fn(bond_r - dr, ctx)) / (2.0 * dr);
}

/* =========================================================================
 * 3. ADAPT-VQE Pool Gradient Selector with Barren-Operator Pruning
 * ========================================================================= */

int moonlab_chem_adapt_select_operator(const moonlab_pauli_sum_t* H,
                                       const moonlab_pauli_str_t* pool_ops,
                                       size_t pool_size,
                                       const double _Complex* state_vec,
                                       double grad_tol,
                                       moonlab_adapt_select_t* out) {
    if (!H || !pool_ops || pool_size == 0u || !state_vec || !out || H->num_qubits > 10u) return -1;
    size_t n = H->num_qubits;
    size_t dim = (size_t)1u << n;
    double _Complex* Hpsi = (double _Complex*)calloc(dim, sizeof(double _Complex));
    double _Complex* Ppsi = (double _Complex*)calloc(dim, sizeof(double _Complex));
    double _Complex* tmp  = (double _Complex*)calloc(dim, sizeof(double _Complex));
    if (!Hpsi || !Ppsi || !tmp) { free(Hpsi); free(Ppsi); free(tmp); return -1; }

    for (size_t i = 0; i < H->cap; ++i) {
        if (H->states[i] != 1u || cabs(H->coeffs[i]) < 1e-15) continue;
        apply_pauli_vec(n, &H->keys[i], state_vec, tmp);
        for (size_t b = 0; b < dim; ++b) Hpsi[b] += H->coeffs[i] * tmp[b];
    }

    /* For unitary exp(-i theta P_k), dE/dtheta = i <psi| [P_k, H] |psi> = +2 Im(<Hpsi | P_k | psi>) */
    size_t best_idx = 0u, pruned = 0u;
    double max_g = 0.0;
    for (size_t k = 0; k < pool_size; ++k) {
        apply_pauli_vec(n, &pool_ops[k], state_vec, Ppsi);
        double _Complex ov = 0.0;
        for (size_t b = 0; b < dim; ++b) ov += conj(Hpsi[b]) * Ppsi[b];
        double g = fabs(2.0 * cimag(ov));
        if (g < grad_tol) pruned++;
        if (g > max_g) { max_g = g; best_idx = k; }
    }

    out->best_pool_idx = best_idx;
    out->max_abs_gradient = max_g;
    out->pruned_operators = pruned;
    out->converged = (max_g < grad_tol);

    free(Hpsi); free(Ppsi); free(tmp);
    return 0;
}

/* =========================================================================
 * 4. Non-Adiabatic Vibronic Holstein-Peierls Electron-Phonon Dynamics
 * ========================================================================= */

int moonlab_chem_vibronic_holstein(double delta_e, double v_couple,
                                   double omega_vib, double huang_rhys_g,
                                   size_t n_vib_levels, double t_end, size_t steps,
                                   moonlab_vibronic_result_t* out) {
    if (!out || n_vib_levels < 2u || n_vib_levels > 12u || steps == 0u || t_end <= 0.0) return -1;
    size_t dim = 2u * n_vib_levels;
    double _Complex* H = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
    double _Complex* rho0 = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
    double _Complex* rho1 = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
    if (!H || !rho0 || !rho1) { free(H); free(rho0); free(rho1); return -1; }

    for (size_t e = 0; e < 2u; ++e) {
        double sz = (e == 0u) ? 1.0 : -1.0;
        for (size_t n = 0; n < n_vib_levels; ++n) {
            size_t row = e * n_vib_levels + n;
            H[row * dim + row] = 0.5 * delta_e * sz + omega_vib * (double)n;
            size_t opp = (1u - e) * n_vib_levels + n;
            H[row * dim + opp] += v_couple;
            if (n + 1u < n_vib_levels) {
                size_t np = e * n_vib_levels + (n + 1u);
                double v = huang_rhys_g * sz * sqrt((double)(n + 1u));
                H[row * dim + np] += v;
                H[np * dim + row] += v;
            }
        }
    }
    rho0[0] = 1.0;
    int rc = moonlab_lindblad_evolve(dim, H, NULL, 0u, rho0, t_end / (double)steps, steps, rho1);
    if (rc == 0) {
        double p_don = 0.0, p_acc = 0.0, n_ph = 0.0;
        for (size_t n = 0; n < n_vib_levels; ++n) {
            double pd = creal(rho1[n * dim + n]);
            double pa = creal(rho1[(n_vib_levels + n) * dim + (n_vib_levels + n)]);
            p_don += pd;
            p_acc += pa;
            n_ph += (double)n * (pd + pa);
        }
        out->final_donor_pop = p_don;
        out->final_acceptor_pop = p_acc;
        out->mean_phonon_number = n_ph;
    }
    free(H); free(rho0); free(rho1);
    return rc;
}
