/**
 * @file syk_bio_lgt_engine.h
 * @brief Internal D8-D10 Frontier Physics Engines:
 *        - Genuine q=4 Majorana Fermion SYK Model (Clifford algebra, Hermiticity, <r> Bott periodicity, SFF & OTOC)
 *        - 1D Z2 Lattice Gauge Theory with Explicit Gauss's Law Projector & Real-Time String Breaking
 *        - Radical-Pair Avian Compass (Haberkorn / Jones-Hore Spin-Selective Recombination Master Equation)
 *        - Bell-Diagonal BBPSSW/DEJMPS Repeater Purification + T2 Decoherence + Six-State Key Rate
 */

#ifndef MOONLAB_SYK_BIO_LGT_ENGINE_H
#define MOONLAB_SYK_BIO_LGT_ENGINE_H

#include "../moonlab_api.h"

#include <complex.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Real q=4 Majorana Fermion SYK Model
 * ========================================================================= */

typedef struct moonlab_syk_analysis {
    size_t num_majoranas;          /* N = 2 * num_qubits */
    size_t hilbert_dim;            /* 2^(N/2) */
    size_t num_quartic_terms;      /* C(N, 4) */
    double clifford_anticomm_err;  /* max_{i,j} ||{gamma_i, gamma_j} - 2*delta_ij*I||_F */
    double hermiticity_err;        /* ||H - H^dag||_F */
    double mean_level_spacing_r;   /* <r> within fixed fermion-parity sector */
    double sff_at_t;               /* Spectral form factor |Tr(e^{-iHt})|^2 / d^2 */
    double otoc_t0;
    double otoc_at_t;
} moonlab_syk_analysis_t;

/** @brief Build exact N-Majorana q=4 SYK Hamiltonian, verify Clifford & Hermiticity, compute <r>, SFF & OTOC.
 * @stability beta
 */
MOONLAB_API int moonlab_hep_syk_majorana_analyze(size_t num_qubits, double coupling_j,
                                     double t_eval, uint64_t seed,
                                     moonlab_syk_analysis_t* out);

/* =========================================================================
 * 2. 1D Z2 Lattice Gauge Theory with Explicit Gauss's Law Projector & String Breaking
 * ========================================================================= */

typedef struct moonlab_z2_lgt_string_result {
    size_t num_matter_sites;
    size_t full_hilbert_dim;
    size_t physical_subspace_dim;
    double gauss_commutator_err;   /* max_n ||[H, G_n]||_F */
    double gauss_conservation_err; /* max_n |<G_n(t)> - <G_n(0)>| */
    double initial_electric_flux;  /* Average <tau^x> on string links at t=0 */
    double final_electric_flux;    /* Average <tau^x> at t=t_end (string breaking!) */
    double wilson_line_exp;        /* Expectation of gauge-invariant Wilson string */
} moonlab_z2_lgt_string_result_t;

/** @stability beta */
MOONLAB_API int moonlab_lgt_z2_string_breaking(size_t num_matter_sites,
                                   double hopping_j, double mass_m, double electric_h,
                                   double t_end,
                                   moonlab_z2_lgt_string_result_t* out);

/* =========================================================================
 * 3. Quantum Biology: Radical-Pair Avian Compass (Haberkorn Master Equation)
 * ========================================================================= */

typedef struct moonlab_radical_pair_result {
    double singlet_yield_0deg;     /* Singlet yield Phi_S(theta = 0) */
    double singlet_yield_90deg;    /* Singlet yield Phi_S(theta = pi/2) */
    double triplet_yield_0deg;     /* Triplet yield Phi_T(theta = 0) */
    double yield_sum_0deg;         /* Phi_S + Phi_T (approaches 1.0 as T -> inf) */
    double compass_anisotropy;     /* |Phi_S(0) - Phi_S(pi/2)| > 0 for anisotropic hyperfine */
} moonlab_radical_pair_result_t;

/** @stability beta */
MOONLAB_API int moonlab_bio_radical_pair_compass(double larmor_omega,
                                     double hyperfine_perp, double hyperfine_par,
                                     double k_singlet, double k_triplet,
                                     double dephasing_rate,
                                     double t_end, size_t n_steps,
                                     moonlab_radical_pair_result_t* out);

/* =========================================================================
 * 4. Quantum Repeater: Bell-Diagonal DEJMPS/BBPSSW + T2 Memory + Six-State QKD
 * ========================================================================= */

typedef struct moonlab_repeater_dejmps_result {
    double init_fidelity;
    double distilled_fidelity;
    double memory_decayed_fidelity;
    double end_to_end_fidelity;
    double distill_success_prob;
    double bb84_skr_per_pair;
    double six_state_skr_per_pair;
} moonlab_repeater_dejmps_result_t;

/** @stability beta */
MOONLAB_API int moonlab_net_repeater_dejmps_t2(double total_distance_km, size_t num_segments,
                                   double init_fidelity, size_t distill_rounds,
                                   bool use_dejmps, double memory_t2_s,
                                   moonlab_repeater_dejmps_result_t* out);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_SYK_BIO_LGT_ENGINE_H */
