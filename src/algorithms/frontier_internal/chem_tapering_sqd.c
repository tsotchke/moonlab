/**
 * @file chem_tapering_sqd.c
 * @brief Genuine GF(2) Z2 Clifford Tapering, S-CORE Slater-Condon SQD, and BFGS ADAPT-VQE.
 */

#include "chem_tapering_sqd.h"
#include "frontier_linalg.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * 1. Real GF(2) Binary Symplectic Z2 Symmetry Tapering
 * ========================================================================= */

static inline uint8_t gf2_symp_inner(size_t n, const uint8_t* a, const uint8_t* b) {
    uint8_t acc = 0u;
    for (size_t q = 0; q < n; ++q) {
        acc ^= (uint8_t)((a[q] & b[n + q]) ^ (a[n + q] & b[q]));
    }
    return acc;
}

static void row_to_pauli(size_t n, const uint8_t* row, moonlab_pauli_str_t* out) {
    moonlab_pauli_identity(out);
    for (size_t q = 0; q < n; ++q) {
        uint8_t x = row[q], z = row[n + q];
        if (x && z) moonlab_pauli_set(out, q, MOONLAB_P_Y);
        else if (x) moonlab_pauli_set(out, q, MOONLAB_P_X);
        else if (z) moonlab_pauli_set(out, q, MOONLAB_P_Z);
    }
}

/* Compute exact GF(2) RREF of m x cols binary matrix M in place, recording pivot columns. */
static size_t gf2_rref(size_t m, size_t cols, uint8_t* M, size_t* pivot_cols) {
    size_t r = 0u;
    for (size_t c = 0; c < cols && r < m; ++c) {
        size_t piv = m;
        for (size_t i = r; i < m; ++i) {
            if (M[i * cols + c]) { piv = i; break; }
        }
        if (piv == m) continue;
        if (piv != r) {
            for (size_t j = 0; j < cols; ++j) {
                uint8_t t = M[r * cols + j];
                M[r * cols + j] = M[piv * cols + j];
                M[piv * cols + j] = t;
            }
        }
        for (size_t i = 0; i < m; ++i) {
            if (i != r && M[i * cols + c]) {
                for (size_t j = 0; j < cols; ++j) M[i * cols + j] ^= M[r * cols + j];
            }
        }
        pivot_cols[r] = c;
        r++;
    }
    return r;
}

/* Conjugate Pauli string P by Hermitian Clifford U_j = (tau_j + sigma_j) / sqrt(2),
 * where [P, tau_j] == 0 and {tau_j, sigma_j} == 0:
 *   if [P, sigma_j] == 0 -> P unchanged;
 *   if {P, sigma_j} == 0 -> P * tau_j * sigma_j (with exact Hermitian sign +-1)! */
static void clifford_conjugate_term(const moonlab_pauli_str_t* tau,
                                    const moonlab_pauli_str_t* sigma,
                                    moonlab_pauli_str_t* p_inout,
                                    double _Complex* coeff_inout) {
    if (moonlab_pauli_commutes(p_inout, sigma)) return;
    moonlab_pauli_str_t tmp, res;
    uint8_t ph1 = moonlab_pauli_mul(p_inout, tau, &tmp);
    uint8_t ph2 = moonlab_pauli_mul(&tmp, sigma, &res);
    uint8_t ph = (uint8_t)((ph1 + ph2) & 3u);
    static const double _Complex phase_tbl[4] = {1.0, I, -1.0, -I};
    *p_inout = res;
    *coeff_inout *= phase_tbl[ph];
}

moonlab_pauli_sum_t* moonlab_chem_taper_z2_gf2_clifford(
    const moonlab_pauli_sum_t* H,
    uint64_t hf_bitstring,
    const int* explicit_eigs,
    moonlab_z2_taper_info_t* out_info) {
    if (!H || H->num_qubits == 0u || H->num_qubits > 64u) return NULL;
    size_t n = H->num_qubits;
    size_t cols = 2u * n;

    /* 1) Collect all non-trivial Pauli terms into symplectic check matrix E_symp = [Z | X]
     *    so that E_symp * [tau_x; tau_z] = 0 mod 2 iff tau commutes with every term in H! */
    size_t n_terms = 0u;
    for (size_t i = 0; i < H->cap; ++i) {
        if (H->states[i] == 1u && cabs(H->coeffs[i]) >= 1e-13) n_terms++;
    }
    if (n_terms == 0u) return moonlab_pauli_sum_clone(H);

    uint8_t* E = (uint8_t*)calloc(n_terms * cols, 1u);
    size_t* pivs = (size_t*)calloc(cols, sizeof(size_t));
    uint8_t* is_piv = (uint8_t*)calloc(cols, 1u);
    if (!E || !pivs || !is_piv) { free(E); free(pivs); free(is_piv); return NULL; }

    size_t row_idx = 0u;
    for (size_t i = 0; i < H->cap; ++i) {
        if (H->states[i] != 1u || cabs(H->coeffs[i]) < 1e-13) continue;
        for (size_t q = 0; q < n; ++q) {
            moonlab_pauli_op_t op = moonlab_pauli_get(&H->keys[i], q);
            uint8_t x = (op == MOONLAB_P_X || op == MOONLAB_P_Y) ? 1u : 0u;
            uint8_t z = (op == MOONLAB_P_Z || op == MOONLAB_P_Y) ? 1u : 0u;
            /* Column q checks tau_x[q] against term's z[q]; column n+q checks tau_z[q] against x[q] */
            E[row_idx * cols + q] = z;
            E[row_idx * cols + (n + q)] = x;
        }
        row_idx++;
    }

    size_t rank = gf2_rref(n_terms, cols, E, pivs);
    for (size_t r = 0; r < rank; ++r) is_piv[pivs[r]] = 1u;

    /* 2) Extract nullspace basis vectors tau in (tau_x | tau_z) order */
    size_t null_dim = cols - rank;
    if (null_dim == 0u) {
        free(E); free(pivs); free(is_piv);
        if (out_info) {
            memset(out_info, 0, sizeof(*out_info));
            out_info->orig_qubits = n;
            out_info->tapered_qubits = n;
        }
        return moonlab_pauli_sum_clone(H);
    }

    uint8_t* kern = (uint8_t*)calloc(null_dim * cols, 1u);
    if (!kern) { free(E); free(pivs); free(is_piv); return NULL; }
    size_t k_cnt = 0u;
    /* Prioritize Z-only symmetries (free columns c >= n) first so Z-diagonal symmetries are chosen first! */
    for (int pass = 0; pass < 2; ++pass) {
        size_t c_start = (pass == 0) ? n : 0u;
        size_t c_end   = (pass == 0) ? cols : n;
        for (size_t c = c_start; c < c_end; ++c) {
            if (is_piv[c]) continue;
            uint8_t* v = &kern[k_cnt * cols];
            v[c] = 1u;
            for (size_t r = 0; r < rank; ++r) {
                if (E[r * cols + c]) v[pivs[r]] = 1u;
            }
            k_cnt++;
        }
    }
    free(E); free(pivs); free(is_piv);

    /* 3) Extract maximal mutually commuting subset of generators from ker(E) */
    uint8_t* comm = (uint8_t*)calloc(null_dim * cols, 1u);
    if (!comm) { free(kern); return NULL; }
    size_t n_comm = 0u;
    for (size_t i = 0; i < k_cnt; ++i) {
        const uint8_t* cand = &kern[i * cols];
        bool ok = true;
        for (size_t j = 0; j < n_comm; ++j) {
            if (gf2_symp_inner(n, cand, &comm[j * cols]) != 0u) { ok = false; break; }
        }
        if (ok) {
            memcpy(&comm[n_comm * cols], cand, cols);
            n_comm++;
        }
    }
    free(kern);

    /* 4) Put commuting generators in GF(2) RREF so each generator j has a unique pivot column! */
    size_t* gen_pivs = (size_t*)calloc(cols, sizeof(size_t));
    if (!gen_pivs) { free(comm); return NULL; }
    size_t n_gen = gf2_rref(n_comm, cols, comm, gen_pivs);

    /* 5) Select independent generators with distinct target qubits q_j and anticommuting single-qubit sigma_{q_j}. */
    moonlab_pauli_str_t taus[64];
    moonlab_pauli_str_t sigmas[64];
    size_t target_q[64];
    moonlab_pauli_op_t target_op[64];
    uint8_t q_used[64];
    memset(q_used, 0, sizeof(q_used));
    size_t n_tap = 0u;

    for (size_t j = 0; j < n_gen && n_tap < n; ++j) {
        size_t pc = gen_pivs[j];
        size_t q = pc % n;
        if (q_used[q]) continue;
        /* Verify if this generator's sigma_q commutes with all previously selected generators */
        moonlab_pauli_str_t tau_j, sig_j;
        row_to_pauli(n, &comm[j * cols], &tau_j);
        moonlab_pauli_op_t sop = (pc < n) ? MOONLAB_P_Z : MOONLAB_P_X;
        moonlab_pauli_identity(&sig_j);
        moonlab_pauli_set(&sig_j, q, sop);

        /* Because of RREF:
         * - entry (j, pc) == 1 => {tau_j, sig_j} == 0
         * - entry (i, pc) == 0 for all i != j => [tau_i, sig_j] == 0!
         * Double-check commutation explicitly as a safety invariant. */
        bool valid = !moonlab_pauli_commutes(&tau_j, &sig_j);
        for (size_t prev = 0; prev < n_tap && valid; ++prev) {
            if (!moonlab_pauli_commutes(&taus[prev], &sig_j)) valid = false;
            if (!moonlab_pauli_commutes(&tau_j, &sigmas[prev])) valid = false;
        }
        if (!valid) continue;

        /* Do not taper the very last qubit if all qubits would be removed */
        if (n_tap + 1u == n) break;

        q_used[q] = 1u;
        taus[n_tap] = tau_j;
        sigmas[n_tap] = sig_j;
        target_q[n_tap] = q;
        target_op[n_tap] = sop;
        n_tap++;
    }
    free(comm);
    free(gen_pivs);

    /* 6) Determine physical sector eigenvalues s_j in {+1, -1} */
    int eigs[64];
    for (size_t j = 0; j < n_tap; ++j) {
        if (explicit_eigs) {
            eigs[j] = (explicit_eigs[j] < 0) ? -1 : 1;
        } else if (moonlab_pauli_is_diagonal(&taus[j])) {
            size_t par = fl_popcount64(taus[j].z[0] & hf_bitstring);
            eigs[j] = (par & 1u) ? -1 : 1;
        } else {
            eigs[j] = 1;
        }
    }

    /* 7) Conjugate H -> H' = U H U^\dagger, substitute sigma_{q_j} -> eigs[j], and compact remaining qubits */
    size_t map_q[64];
    size_t kept = 0u;
    for (size_t q = 0; q < n; ++q) {
        if (!q_used[q]) map_q[q] = kept++;
        else map_q[q] = (size_t)-1;
    }
    if (kept == 0u) kept = 1u;

    moonlab_pauli_sum_t* out = moonlab_pauli_sum_create(kept, H->count + 16u);
    if (!out) return NULL;

    for (size_t i = 0; i < H->cap; ++i) {
        if (H->states[i] != 1u || cabs(H->coeffs[i]) < 1e-13) continue;
        moonlab_pauli_str_t p = H->keys[i];
        double _Complex coeff = H->coeffs[i];

        /* Apply sequential Clifford unitaries U_0, U_1, ..., U_{n_tap-1} */
        for (size_t j = 0; j < n_tap; ++j) {
            /* If tau_j is ALREADY single-qubit Z_{q_j} (or X_{q_j}), no rotation needed! */
            if (moonlab_pauli_weight(&taus[j]) == 1u &&
                moonlab_pauli_get(&taus[j], target_q[j]) != MOONLAB_P_I) {
                continue;
            }
            clifford_conjugate_term(&taus[j], &sigmas[j], &p, &coeff);
        }

        /* Project tapered qubits q_j and compact remaining qubits */
        moonlab_pauli_str_t nk;
        moonlab_pauli_identity(&nk);
        for (size_t j = 0; j < n_tap; ++j) {
            moonlab_pauli_op_t op = moonlab_pauli_get(&p, target_q[j]);
            if (op != MOONLAB_P_I) {
                coeff *= (double)eigs[j];
            }
        }
        for (size_t q = 0; q < n; ++q) {
            if (map_q[q] == (size_t)-1) continue;
            moonlab_pauli_op_t op = moonlab_pauli_get(&p, q);
            if (op != MOONLAB_P_I) moonlab_pauli_set(&nk, map_q[q], op);
        }
        moonlab_pauli_sum_add(out, &nk, coeff);
    }

    if (out_info) {
        memset(out_info, 0, sizeof(*out_info));
        out_info->orig_qubits = n;
        out_info->tapered_qubits = kept;
        out_info->num_symmetries = n_tap;
        for (size_t j = 0; j < n_tap; ++j) {
            out_info->tapered_qubit_ids[j] = target_q[j];
            out_info->sector_eigs[j] = eigs[j];
            out_info->generators[j] = taus[j];
        }
    }
    return out;
}

/* =========================================================================
 * 2. Real S-CORE / SQD with Exact Slater-Condon Rules
 * ========================================================================= */

/* Fermionic excitation sign for moving electron from spin-orbital `from` to `to` in bitstring `det` */
static double sc_single_sign(uint64_t det, size_t from, size_t to) {
    size_t lo = (from < to) ? from : to;
    size_t hi = (from < to) ? to : from;
    uint64_t mask_hi = (hi >= 64u) ? ~0ULL : ((1ULL << hi) - 1ULL);
    uint64_t mask_lo = ((lo + 1u) >= 64u) ? ~0ULL : ((1ULL << (lo + 1u)) - 1ULL);
    uint64_t between = det & (mask_hi ^ mask_lo);
    return (fl_popcount64(between) & 1u) ? -1.0 : 1.0;
}

static inline double fci_eri(const moonlab_fcidump_t* fci, size_t p, size_t q, size_t r, size_t s) {
    size_t n = fci->norb;
    return fci->h2[(((p * n + q) * n + r) * n + s)];
}

double moonlab_chem_slater_condon_elem(const moonlab_fcidump_t* fci,
                                       uint64_t bra, uint64_t ket) {
    if (!fci || fci->norb == 0u || fci->norb > 32u) return 0.0;
    size_t norb = fci->norb;
    size_t nso = 2u * norb;
    uint64_t diff = bra ^ ket;
    size_t n_diff = fl_popcount64(diff);
    if (n_diff > 4u || (n_diff & 1u) != 0u) return 0.0;

    uint64_t only_ket = ket & ~bra; /* Annihilated spin-orbitals in |ket> */
    uint64_t only_bra = bra & ~ket; /* Created spin-orbitals in <bra| */
    if (fl_popcount64(only_ket) != fl_popcount64(only_bra)) return 0.0;

    size_t n_exc = fl_popcount64(only_ket);
    if (n_exc == 0u) {
        /* 0-excitation diagonal element: E_core + sum_i h_{ii} + 0.5*sum_{i,j}[(ii|jj) - delta_s(ij|ji)] */
        double acc = fci->e_core;
        size_t occ[64];
        size_t nocc = 0u;
        for (size_t p = 0; p < nso; ++p) {
            if ((ket >> p) & 1ULL) occ[nocc++] = p;
        }
        for (size_t a = 0; a < nocc; ++a) {
            size_t pa = occ[a] % norb;
            size_t sa = occ[a] / norb;
            acc += fci->h1[pa * norb + pa];
            for (size_t b = a + 1u; b < nocc; ++b) {
                size_t pb = occ[b] % norb;
                size_t sb = occ[b] / norb;
                acc += fci_eri(fci, pa, pa, pb, pb);
                if (sa == sb) acc -= fci_eri(fci, pa, pb, pb, pa);
            }
        }
        return acc;
    }

    if (n_exc == 1u) {
        /* 1-excitation: m (in ket) -> p (in bra) */
        size_t m = 0u, p = 0u;
        while (((only_ket >> m) & 1ULL) == 0ULL) m++;
        while (((only_bra >> p) & 1ULL) == 0ULL) p++;
        size_t sm = m / norb, sp = p / norb;
        if (sm != sp) return 0.0;
        size_t om = m % norb, op = p % norb;
        double sgn = sc_single_sign(ket, m, p);
        double acc = fci->h1[op * norb + om];
        uint64_t common = bra & ket;
        for (size_t q = 0; q < nso; ++q) {
            if (((common >> q) & 1ULL) == 0ULL) continue;
            size_t oq = q % norb, sq = q / norb;
            acc += fci_eri(fci, op, om, oq, oq);
            if (sp == sq) acc -= fci_eri(fci, op, oq, oq, om);
        }
        return sgn * acc;
    }

    /* 2-excitation: (m, n) in ket -> (p, q) in bra with m < n and p < q */
    size_t ann[2] = {0u, 0u}, cre[2] = {0u, 0u};
    size_t ca = 0u, cc = 0u;
    for (size_t idx = 0; idx < nso; ++idx) {
        if ((only_ket >> idx) & 1ULL) ann[ca++] = idx;
        if ((only_bra >> idx) & 1ULL) cre[cc++] = idx;
    }
    size_t m = ann[0], n = ann[1], p = cre[0], q = cre[1];
    /* Sequential excitation sign: move m -> p on ket, then n -> q on intermediate determinant */
    double s1 = sc_single_sign(ket, m, p);
    uint64_t mid = (ket ^ (1ULL << m)) | (1ULL << p);
    double s2 = sc_single_sign(mid, n, q);
    double sgn = s1 * s2;

    size_t om = m % norb, sm = m / norb;
    size_t on = n % norb, sn = n / norb;
    size_t op = p % norb, sp = p / norb;
    size_t oq = q % norb, sq = q / norb;

    double val = 0.0;
    if (sp == sm && sq == sn) val += fci_eri(fci, op, om, oq, on);
    if (sp == sn && sq == sm) val -= fci_eri(fci, op, on, oq, om);
    return sgn * val;
}

static uint64_t recover_spin_block(uint64_t bits, size_t norb, size_t target_n,
                                   const double* occ_probs, uint64_t* rng) {
    size_t hw = fl_popcount64(bits);
    while (hw > target_n) {
        /* Flip an occupied bit 1 -> 0 with probability weighted by (1 - n_p) */
        double total_w = 0.0;
        for (size_t p = 0; p < norb; ++p) {
            if ((bits >> p) & 1ULL) total_w += fmax(0.02, 1.0 - occ_probs[p]);
        }
        double u = fl_uniform01(rng) * total_w;
        double acc = 0.0;
        size_t pick = 0u;
        for (size_t p = 0; p < norb; ++p) {
            if (!((bits >> p) & 1ULL)) continue;
            pick = p;
            acc += fmax(0.02, 1.0 - occ_probs[p]);
            if (u <= acc) break;
        }
        bits &= ~(1ULL << pick);
        hw--;
    }
    while (hw < target_n) {
        /* Flip an unoccupied bit 0 -> 1 with probability weighted by n_p */
        double total_w = 0.0;
        for (size_t p = 0; p < norb; ++p) {
            if (!((bits >> p) & 1ULL)) total_w += fmax(0.02, occ_probs[p]);
        }
        double u = fl_uniform01(rng) * total_w;
        double acc = 0.0;
        size_t pick = 0u;
        for (size_t p = 0; p < norb; ++p) {
            if ((bits >> p) & 1ULL) continue;
            pick = p;
            acc += fmax(0.02, occ_probs[p]);
            if (u <= acc) break;
        }
        bits |= (1ULL << pick);
        hw++;
    }
    return bits;
}

int moonlab_chem_sqd_slater_condon(const moonlab_fcidump_t* fci,
                                   size_t n_alpha, size_t n_beta,
                                   const uint64_t* raw_samples,
                                   size_t num_samples,
                                   size_t max_recovery_iters,
                                   uint64_t seed,
                                   moonlab_score_sqd_result_t* out) {
    if (!fci || !raw_samples || num_samples == 0u || !out ||
        fci->norb == 0u || fci->norb > 32u || n_alpha > fci->norb || n_beta > fci->norb) {
        return -1;
    }
    size_t norb = fci->norb;
    size_t nso = 2u * norb;
    uint64_t half_mask = (norb == 64u) ? ~0ULL : ((1ULL << norb) - 1ULL);
    size_t n_iters = (max_recovery_iters > 0u) ? max_recovery_iters : 4u;

    /* Initialize orbital occupancies from valid samples (or uniform N_sigma / norb) */
    double occ[64];
    memset(occ, 0, sizeof(occ));
    size_t valid_cnt = 0u;
    for (size_t s = 0; s < num_samples; ++s) {
        uint64_t a = raw_samples[s] & half_mask;
        uint64_t b = (raw_samples[s] >> norb) & half_mask;
        if (fl_popcount64(a) == n_alpha && fl_popcount64(b) == n_beta) {
            valid_cnt++;
            for (size_t q = 0; q < nso; ++q) {
                if ((raw_samples[s] >> q) & 1ULL) occ[q] += 1.0;
            }
        }
    }
    if (valid_cnt > 0u) {
        for (size_t q = 0; q < nso; ++q) occ[q] /= (double)valid_cnt;
    } else {
        for (size_t p = 0; p < norb; ++p) {
            occ[p] = (double)n_alpha / (double)norb;
            occ[norb + p] = (double)n_beta / (double)norb;
        }
    }

    uint64_t* uniq = (uint64_t*)calloc(num_samples + 1u, sizeof(uint64_t));
    if (!uniq) return -1;

    uint64_t rng = seed ? seed : 0x5C08E50DULL;
    double e0 = 0.0, e1 = 0.0;
    size_t n_uniq = 0u, rec_cnt = 0u, it = 0u;

    for (it = 0u; it < n_iters; ++it) {
        n_uniq = 0u;
        rec_cnt = 0u;
        for (size_t s = 0; s < num_samples; ++s) {
            uint64_t a = raw_samples[s] & half_mask;
            uint64_t b = (raw_samples[s] >> norb) & half_mask;
            bool needed = (fl_popcount64(a) != n_alpha || fl_popcount64(b) != n_beta);
            if (needed) {
                rec_cnt++;
                a = recover_spin_block(a, norb, n_alpha, occ, &rng);
                b = recover_spin_block(b, norb, n_beta, occ + norb, &rng);
            }
            uint64_t det = a | (b << norb);
            bool seen = false;
            for (size_t j = 0; j < n_uniq; ++j) {
                if (uniq[j] == det) { seen = true; break; }
            }
            if (!seen) uniq[n_uniq++] = det;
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
                double val = moonlab_chem_slater_condon_elem(fci, uniq[i], uniq[j]);
                Hsub[i * n_uniq + j] = val;
                Hsub[j * n_uniq + i] = val;
            }
        }
        int rc = fl_dsyev(n_uniq, Hsub, ev, V);
        if (rc != 0) {
            free(Hsub); free(ev); free(V); free(uniq);
            return -1;
        }
        e0 = ev[0];
        e1 = (n_uniq > 1u) ? ev[1] : ev[0];

        /* Update average orbital occupancies from ground-state CI vector c^(0) */
        double occ_new[64];
        memset(occ_new, 0, sizeof(occ_new));
        for (size_t i = 0; i < n_uniq; ++i) {
            double p_i = V[i * n_uniq + 0] * V[i * n_uniq + 0];
            for (size_t q = 0; q < nso; ++q) {
                if ((uniq[i] >> q) & 1ULL) occ_new[q] += p_i;
            }
        }
        double max_do = 0.0;
        for (size_t q = 0; q < nso; ++q) {
            double d = fabs(occ_new[q] - occ[q]);
            if (d > max_do) max_do = d;
            occ[q] = occ_new[q];
        }
        free(Hsub); free(ev); free(V);
        if (max_do < 1e-6) { it++; break; }
    }

    memset(out, 0, sizeof(*out));
    out->subspace_dim = n_uniq;
    out->scf_recovery_iters = it;
    out->recovered_samples = rec_cnt;
    out->ground_energy = e0;
    out->first_excited_energy = e1;
    for (size_t q = 0; q < nso; ++q) out->orbital_occupancies[q] = occ[q];

    free(uniq);
    return 0;
}

/* =========================================================================
 * 3. Full ADAPT-VQE Driver with Exact Commutator Gradients & BFGS Joint Opt
 * ========================================================================= */

static void apply_pauli_str_vec(size_t n, const moonlab_pauli_str_t* p,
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

static void apply_pauli_exp_vec(size_t n, const moonlab_pauli_str_t* p, double theta,
                                double _Complex* psi, double _Complex* scratch) {
    /* |psi> <- (cos(theta)*I - i*sin(theta)*P) |psi> */
    size_t dim = (size_t)1u << n;
    apply_pauli_str_vec(n, p, psi, scratch);
    double c = cos(theta), s = sin(theta);
    for (size_t b = 0; b < dim; ++b) {
        psi[b] = c * psi[b] - I * s * scratch[b];
    }
}

static void apply_hamiltonian_vec(const moonlab_pauli_sum_t* H,
                                  const double _Complex* in, double _Complex* out,
                                  double _Complex* tmp) {
    size_t n = H->num_qubits;
    size_t dim = (size_t)1u << n;
    memset(out, 0, dim * sizeof(double _Complex));
    for (size_t i = 0; i < H->cap; ++i) {
        if (H->states[i] != 1u || cabs(H->coeffs[i]) < 1e-15) continue;
        apply_pauli_str_vec(n, &H->keys[i], in, tmp);
        double _Complex c = H->coeffs[i];
        for (size_t b = 0; b < dim; ++b) out[b] += c * tmp[b];
    }
}

/* Forward + exact reverse-mode adjoint gradient of E(theta) = <psi(theta)| H |psi(theta)> */
static double adapt_eval_energy_and_grad(const moonlab_pauli_sum_t* H,
                                         const moonlab_pauli_str_t* ops,
                                         size_t depth,
                                         uint64_t hf_bitstring,
                                         const double* theta,
                                         double* grad_out,
                                         double _Complex* phi_out) {
    size_t n = H->num_qubits;
    size_t dim = (size_t)1u << n;
    double _Complex* phi = (double _Complex*)calloc(dim, sizeof(double _Complex));
    double _Complex* lam = (double _Complex*)calloc(dim, sizeof(double _Complex));
    double _Complex* tmp = (double _Complex*)calloc(dim, sizeof(double _Complex));
    phi[hf_bitstring] = 1.0;

    for (size_t l = 0; l < depth; ++l) {
        apply_pauli_exp_vec(n, &ops[l], theta[l], phi, tmp);
    }
    if (phi_out) memcpy(phi_out, phi, dim * sizeof(double _Complex));

    apply_hamiltonian_vec(H, phi, lam, tmp);
    double energy = 0.0;
    for (size_t b = 0; b < dim; ++b) energy += creal(conj(phi[b]) * lam[b]);

    if (grad_out) {
        for (size_t l = depth; l-- > 0;) {
            /* dE/dtheta_l = 2 * Im(<lam | P_l | phi>) */
            apply_pauli_str_vec(n, &ops[l], phi, tmp);
            double _Complex ov = 0.0;
            for (size_t b = 0; b < dim; ++b) ov += conj(lam[b]) * tmp[b];
            grad_out[l] = 2.0 * cimag(ov);
            /* Uncompute U_l^\dagger = exp(+i * theta_l * P_l) */
            apply_pauli_exp_vec(n, &ops[l], -theta[l], phi, tmp);
            apply_pauli_exp_vec(n, &ops[l], -theta[l], lam, tmp);
        }
    }

    free(phi); free(lam); free(tmp);
    return energy;
}

/* BFGS optimizer with backtracking Armijo line search */
static double adapt_bfgs_optimize(const moonlab_pauli_sum_t* H,
                                  const moonlab_pauli_str_t* ops,
                                  size_t depth,
                                  uint64_t hf_bitstring,
                                  double* theta,
                                  size_t max_bfgs_iters) {
    double* g = (double*)calloc(depth, sizeof(double));
    double* g_new = (double*)calloc(depth, sizeof(double));
    double* p = (double*)calloc(depth, sizeof(double));
    double* s = (double*)calloc(depth, sizeof(double));
    double* y = (double*)calloc(depth, sizeof(double));
    double* th_try = (double*)calloc(depth, sizeof(double));
    double* Binv = (double*)calloc(depth * depth, sizeof(double));
    double* Hy = (double*)calloc(depth, sizeof(double));
    if (!g || !g_new || !p || !s || !y || !th_try || !Binv || !Hy) {
        free(g); free(g_new); free(p); free(s); free(y); free(th_try); free(Binv); free(Hy);
        return 0.0;
    }
    for (size_t i = 0; i < depth; ++i) Binv[i * depth + i] = 1.0;

    double f = adapt_eval_energy_and_grad(H, ops, depth, hf_bitstring, theta, g, NULL);
    for (size_t it = 0; it < max_bfgs_iters; ++it) {
        double gnorm = 0.0;
        for (size_t i = 0; i < depth; ++i) gnorm += g[i] * g[i];
        if (sqrt(gnorm) < 1e-9) break;

        /* Search direction p = -Binv * g */
        double slope = 0.0;
        for (size_t i = 0; i < depth; ++i) {
            double pi = 0.0;
            for (size_t j = 0; j < depth; ++j) pi -= Binv[i * depth + j] * g[j];
            p[i] = pi;
            slope += g[i] * pi;
        }
        if (slope >= 0.0) {
            /* Reset inverse Hessian to identity if non-descent */
            memset(Binv, 0, depth * depth * sizeof(double));
            slope = 0.0;
            for (size_t i = 0; i < depth; ++i) {
                Binv[i * depth + i] = 1.0;
                p[i] = -g[i];
                slope -= g[i] * g[i];
            }
        }

        /* Backtracking Armijo line search */
        double step = 1.0;
        double f_new = f;
        bool accepted = false;
        for (int ls = 0; ls < 16; ++ls) {
            for (size_t i = 0; i < depth; ++i) th_try[i] = theta[i] + step * p[i];
            f_new = adapt_eval_energy_and_grad(H, ops, depth, hf_bitstring, th_try, g_new, NULL);
            if (f_new <= f + 1e-4 * step * slope) { accepted = true; break; }
            step *= 0.5;
        }
        if (!accepted) break;

        double sy = 0.0;
        for (size_t i = 0; i < depth; ++i) {
            s[i] = th_try[i] - theta[i];
            y[i] = g_new[i] - g[i];
            sy += s[i] * y[i];
            theta[i] = th_try[i];
            g[i] = g_new[i];
        }
        f = f_new;

        if (sy > 1e-14) {
            double rho = 1.0 / sy;
            double yHy = 0.0;
            for (size_t i = 0; i < depth; ++i) {
                double acc = 0.0;
                for (size_t j = 0; j < depth; ++j) acc += Binv[i * depth + j] * y[j];
                Hy[i] = acc;
                yHy += y[i] * acc;
            }
            double coeff_ss = (1.0 + rho * yHy) * rho;
            for (size_t i = 0; i < depth; ++i) {
                for (size_t j = 0; j < depth; ++j) {
                    Binv[i * depth + j] += coeff_ss * s[i] * s[j] -
                                           rho * (Hy[i] * s[j] + s[i] * Hy[j]);
                }
            }
        }
    }

    free(g); free(g_new); free(p); free(s); free(y); free(th_try); free(Binv); free(Hy);
    return f;
}

int moonlab_chem_adapt_vqe_run(const moonlab_pauli_sum_t* H,
                               const moonlab_pauli_str_t* pool_ops,
                               size_t pool_size,
                               uint64_t hf_bitstring,
                               size_t max_depth,
                               double grad_tol,
                               moonlab_adapt_vqe_result_t* out) {
    if (!H || !pool_ops || pool_size == 0u || !out || H->num_qubits > 10u || max_depth == 0u) return -1;
    if (max_depth > 32u) max_depth = 32u;
    size_t n = H->num_qubits;
    size_t dim = (size_t)1u << n;

    double _Complex* psi = (double _Complex*)calloc(dim, sizeof(double _Complex));
    if (!psi) return -1;
    psi[hf_bitstring] = 1.0;

    moonlab_pauli_str_t chosen[32];
    double params[32];
    memset(params, 0, sizeof(params));
    memset(out, 0, sizeof(*out));

    double energy = adapt_eval_energy_and_grad(H, chosen, 0u, hf_bitstring, params, NULL, psi);
    out->hf_energy = energy;

    size_t depth = 0u;
    double last_grad = 0.0;
    bool converged = false;

    for (size_t step = 0; step < max_depth; ++step) {
        moonlab_adapt_select_t sel;
        if (moonlab_chem_adapt_select_operator(H, pool_ops, pool_size, psi, grad_tol, &sel) != 0) {
            free(psi);
            return -1;
        }
        last_grad = sel.max_abs_gradient;
        if (sel.converged) {
            converged = true;
            break;
        }
        chosen[depth] = pool_ops[sel.best_pool_idx];
        out->selected_ops[depth] = sel.best_pool_idx;
        params[depth] = 0.0;
        depth++;

        /* Jointly optimize all parameters [0..depth-1] via BFGS with exact adjoint gradients */
        energy = adapt_bfgs_optimize(H, chosen, depth, hf_bitstring, params, 40u);
        adapt_eval_energy_and_grad(H, chosen, depth, hf_bitstring, params, NULL, psi);
    }

    /* Final gradient check after last BFGS step */
    if (!converged) {
        moonlab_adapt_select_t sel_end;
        if (moonlab_chem_adapt_select_operator(H, pool_ops, pool_size, psi, grad_tol, &sel_end) == 0) {
            last_grad = sel_end.max_abs_gradient;
            converged = sel_end.converged;
        }
    }

    out->final_energy = energy;
    out->final_max_grad = last_grad;
    out->ansatz_depth = depth;
    for (size_t i = 0; i < depth; ++i) out->optimal_params[i] = params[i];
    out->converged = converged;

    free(psi);
    return 0;
}
