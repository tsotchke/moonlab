/**
 * @file chemistry_frontier.c
 * @brief D4 FCIDUMP Parser, SQD / SKQD Subspace Diagonalization, AIMD Forces,
 *        ADAPT-VQE Pool Selector & Non-Adiabatic Vibronic Holstein Dynamics.
 */

#include "chemistry_frontier.h"
#include "../dynamics/open_systems.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void sym_jacobi_d4(size_t n, double* A, double* evals) {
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
            }
        }
        if (off < 1e-24) break;
    }
    for (size_t i = 0; i < n; ++i) evals[i] = A[i * n + i];
    for (size_t i = 0; i < n; ++i) {
        size_t best = i;
        for (size_t j = i + 1u; j < n; ++j) if (evals[j] < evals[best]) best = j;
        double tmp = evals[i]; evals[i] = evals[best]; evals[best] = tmp;
    }
}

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

    /* Find end of Fortran namelist (&END or /) */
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
                /* Populate full 8-fold real-orbital chemist symmetry (ij|kl) */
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

/* Exact matrix element <bra| H |ket> for computational basis bitstrings bra, ket! */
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
        /* For each bit q: Z contributes (-1)^{ket_q}; Y=i*X*Z contributes +i if ket_q==0 else -i */
        uint64_t z_only = zmask & ~xmask;
        uint64_t y_bits = zmask & xmask;
        if (__builtin_popcountll(z_only & ket) & 1) ph = -ph;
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
 * 2. SQD (with Bit-Flip Configuration Recovery) & SKQD (Krylov)
 * ========================================================================= */

int moonlab_chem_sqd_solve(const moonlab_pauli_sum_t* H,
                           size_t target_nelec,
                           const uint64_t* raw_bitstrings,
                           size_t num_samples,
                           moonlab_sqd_result_t* out) {
    if (!H || !raw_bitstrings || num_samples == 0u || !out || H->num_qubits > 64u) return -1;
    size_t n = H->num_qubits;
    uint64_t* uniq = (uint64_t*)calloc(num_samples + 1u, sizeof(uint64_t));
    size_t n_uniq = 0u, recovered = 0u;

    /* Configuration recovery (Robledo-Moreno et al. 2024): if a noisy sample has wrong Hamming weight,
     * flip lowest/highest excess bits deterministically into target_nelec sector! */
    for (size_t s = 0; s < num_samples; ++s) {
        uint64_t b = raw_bitstrings[s] & ((n == 64u) ? ~0ULL : ((1ULL << n) - 1ULL));
        size_t hw = (size_t)__builtin_popcountll(b);
        if (hw != target_nelec) {
            recovered++;
            while (hw > target_nelec) {
                for (size_t q = n; q-- > 0;) {
                    if ((b >> q) & 1ULL) { b &= ~(1ULL << q); hw--; break; }
                }
            }
            while (hw < target_nelec) {
                for (size_t q = 0; q < n; ++q) {
                    if (!((b >> q) & 1ULL)) { b |= (1ULL << q); hw++; break; }
                }
            }
        }
        bool seen = false;
        for (size_t j = 0; j < n_uniq; ++j) if (uniq[j] == b) { seen = true; break; }
        if (!seen) uniq[n_uniq++] = b;
    }

    double* Hsub = (double*)calloc(n_uniq * n_uniq, sizeof(double));
    double* ev = (double*)calloc(n_uniq, sizeof(double));
    for (size_t i = 0; i < n_uniq; ++i) {
        for (size_t j = i; j < n_uniq; ++j) {
            double v = creal(pauli_sum_matrix_elem(H, uniq[i], uniq[j]));
            Hsub[i * n_uniq + j] = Hsub[j * n_uniq + i] = v;
        }
    }
    sym_jacobi_d4(n_uniq, Hsub, ev);

    out->subspace_dim = n_uniq;
    out->ground_energy = ev[0];
    out->first_excited_energy = (n_uniq > 1u) ? ev[1] : ev[0];
    out->recovered_configs = recovered;

    free(uniq); free(Hsub); free(ev);
    return 0;
}

int moonlab_chem_skqd_solve(const moonlab_pauli_sum_t* H,
                            uint64_t hf_bitstring,
                            size_t krylov_dim,
                            double* out_ground_energy) {
    if (!H || !out_ground_energy || krylov_dim == 0u || H->num_qubits > 12u) return -1;
    size_t dim = (size_t)1u << H->num_qubits;
    if (krylov_dim > dim) krylov_dim = dim;

    /* Lanczos orthonormal Krylov basis starting from |hf_bitstring> */
    double* Q = (double*)calloc(krylov_dim * dim, sizeof(double));
    double* w = (double*)calloc(dim, sizeof(double));
    double* T = (double*)calloc(krylov_dim * krylov_dim, sizeof(double));
    double* ev = (double*)calloc(krylov_dim, sizeof(double));
    Q[hf_bitstring] = 1.0;

    size_t actual_k = 0u;
    for (size_t k = 0; k < krylov_dim; ++k) {
        actual_k = k + 1u;
        /* w = H * q_k */
        memset(w, 0, dim * sizeof(double));
        for (size_t col = 0; col < dim; ++col) {
            double qc = Q[k * dim + col];
            if (fabs(qc) < 1e-15) continue;
            for (size_t row = 0; row < dim; ++row) {
                double hrc = creal(pauli_sum_matrix_elem(H, row, col));
                if (fabs(hrc) > 1e-15) w[row] += hrc * qc;
            }
        }
        /* Re-orthogonalize against all previous Lanczos vectors */
        for (size_t j = 0; j <= k; ++j) {
            double dot = 0.0;
            for (size_t i = 0; i < dim; ++i) dot += Q[j * dim + i] * w[i];
            T[j * krylov_dim + k] = T[k * krylov_dim + j] = dot;
            for (size_t i = 0; i < dim; ++i) w[i] -= dot * Q[j * dim + i];
        }
        double beta = 0.0;
        for (size_t i = 0; i < dim; ++i) beta += w[i] * w[i];
        beta = sqrt(beta);
        if (beta < 1e-12 || k + 1u == krylov_dim) break;
        T[(k + 1u) * krylov_dim + k] = T[k * krylov_dim + (k + 1u)] = beta;
        for (size_t i = 0; i < dim; ++i) Q[(k + 1u) * dim + i] = w[i] / beta;
    }

    double* Tcomp = (double*)calloc(actual_k * actual_k, sizeof(double));
    for (size_t i = 0; i < actual_k; ++i)
        for (size_t j = 0; j < actual_k; ++j) Tcomp[i * actual_k + j] = T[i * krylov_dim + j];
    sym_jacobi_d4(actual_k, Tcomp, ev);
    *out_ground_energy = ev[0];

    free(Q); free(w); free(T); free(Tcomp); free(ev);
    return 0;
}

double moonlab_chem_aimd_nuclear_force(moonlab_pes_energy_fn_t energy_fn, void* ctx,
                                       double bond_r, double dr) {
    if (!energy_fn || dr <= 0.0) return 0.0;
    return -(energy_fn(bond_r + dr, ctx) - energy_fn(bond_r - dr, ctx)) / (2.0 * dr);
}

/* =========================================================================
 * 3. ADAPT-VQE Pool Gradient Selector with Barren-Operator Pruning
 * ========================================================================= */

static void apply_pauli_vec(size_t n, const moonlab_pauli_str_t* p,
                            const double _Complex* in, double _Complex* out) {
    size_t dim = (size_t)1u << n;
    uint64_t xm = p->x[0], zm = p->z[0];
    uint64_t z_only = zm & ~xm, y_bits = zm & xm;
    for (size_t col = 0; col < dim; ++col) {
        size_t row = col ^ (size_t)xm;
        double _Complex ph = (__builtin_popcountll(z_only & col) & 1) ? -1.0 : 1.0;
        for (size_t q = 0; q < n; ++q) {
            if ((y_bits >> q) & 1ULL) ph *= ((col >> q) & 1ULL) ? (-1.0 * I) : (1.0 * I);
        }
        out[row] = in[col] * ph;
    }
}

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

    /* Compute |Hpsi> = H |psi> once */
    for (size_t i = 0; i < H->cap; ++i) {
        if (H->states[i] != 1u) continue;
        apply_pauli_vec(n, &H->keys[i], state_vec, tmp);
        for (size_t b = 0; b < dim; ++b) Hpsi[b] += H->coeffs[i] * tmp[b];
    }

    /* For unitary exp(-i theta P_k), dE/dtheta = i <psi| [P_k, H] |psi> = -2 Im(<Hpsi | P_k | psi>)! */
    size_t best_idx = 0u, pruned = 0u;
    double max_g = 0.0;
    for (size_t k = 0; k < pool_size; ++k) {
        apply_pauli_vec(n, &pool_ops[k], state_vec, Ppsi);
        double _Complex ov = 0.0;
        for (size_t b = 0; b < dim; ++b) ov += conj(Hpsi[b]) * Ppsi[b];
        double g = fabs(-2.0 * cimag(ov));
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
    /* Hilbert space: |electronic in {0=donor, 1=acceptor}> x |phonon n in 0..n_vib-1>, dim = 2 * n_vib.
     * H = (delta_e/2)*sigma_z + v_couple*sigma_x + omega_vib*(a^\dagger a) + g*sigma_z*(a + a^\dagger)! */
    size_t dim = 2u * n_vib_levels;
    double _Complex* H = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
    double _Complex* rho0 = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));
    double _Complex* rho1 = (double _Complex*)calloc(dim * dim, sizeof(double _Complex));

    for (size_t e = 0; e < 2u; ++e) {
        double sz = (e == 0u) ? 1.0 : -1.0;
        for (size_t n = 0; n < n_vib_levels; ++n) {
            size_t row = e * n_vib_levels + n;
            H[row * dim + row] = 0.5 * delta_e * sz + omega_vib * (double)n;
            /* Electronic transfer v_couple * sigma_x */
            size_t opp = (1u - e) * n_vib_levels + n;
            H[row * dim + opp] += v_couple;
            /* Holstein electron-phonon coupling g * sigma_z * (a + a^\dagger) */
            if (n + 1u < n_vib_levels) {
                size_t np = e * n_vib_levels + (n + 1u);
                double v = huang_rhys_g * sz * sqrt((double)(n + 1u));
                H[row * dim + np] += v;
                H[np * dim + row] += v;
            }
        }
    }
    /* Start in donor electronic state |e=0, n=0> */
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
