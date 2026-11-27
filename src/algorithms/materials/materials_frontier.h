/**
 * @file materials_frontier.h
 * @brief D3 Strongly Correlated Materials, Moire Flat-Band Quantum Geometry & Lattice Gauge Theory:
 *        - Dynamical Mean-Field Theory (DMFT) Self-Consistent Hubbard Solver (Mott Transition Z)
 *        - Wannier90 (*_hr.dat) Parser + Flat-Band Quantum Geometric Superfluid Weight D_s^{geom}
 *        - U(1) Schwinger Model Lattice Gauge Theory + SU(2)/SU(3) Kogut-Susskind Plaquette
 *
 * @stability evolving
 */

#ifndef MOONLAB_MATERIALS_FRONTIER_H
#define MOONLAB_MATERIALS_FRONTIER_H

#include <complex.h>
#include <stdbool.h>
#include <stddef.h>

#include "../../applications/moonlab_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 1. Dynamical Mean-Field Theory (DMFT) on Bethe Lattice (Half-Filled Hubbard Model) */
typedef struct moonlab_dmft_result {
    double hubbard_u;
    double half_bandwidth_d;
    double quasiparticle_weight_z; /* Z -> 1 (metal U=0), Z -> 0 (Mott insulator U > U_c) */
    double double_occupancy;       /* <n_up n_dn> in [0, 0.25] */
    double spectral_dos_fermi;     /* A(omega=0) = -Im G_loc(i*w_0) / pi */
    double self_consistency_err;
    size_t iters_used;
    bool is_mott_insulator;
} moonlab_dmft_result_t;

/** @stability beta */
MOONLAB_API int moonlab_dmft_hubbard_bethe(double hubbard_u, double hopping_t, double beta,
                                           size_t n_matsubara, size_t max_iters,
                                           moonlab_dmft_result_t* out);

/* 2. Wannier90 (*_hr.dat) Parser + Moire Flat-Band Superfluid Weight D_s^{geom} */
typedef struct moonlab_wannier90_term {
    int rx, ry, rz;
    size_t m, n;
    double _Complex hop;
} moonlab_wannier90_term_t;

typedef struct moonlab_wannier90_model {
    size_t num_wann;
    size_t num_terms;
    moonlab_wannier90_term_t* terms;
} moonlab_wannier90_model_t;

/** @stability beta */
MOONLAB_API moonlab_wannier90_model_t* moonlab_wannier90_parse_hr_dat(const char* text);
/** @stability beta */
MOONLAB_API void moonlab_wannier90_free(moonlab_wannier90_model_t* m);

typedef struct moonlab_flatband_geom_result {
    double chern_number;           /* Integer topological Chern number C */
    double integrated_metric;      /* int_BZ Tr[g(k)] d^2k / (2*pi) */
    double superfluid_weight_geom; /* Peotta-Torma D_s^{geom} = (2*Delta/pi) * int Tr[g] */
    double topological_lower_bound;/* (2*Delta/pi) * |C| (D_s^{geom} >= bound!) */
} moonlab_flatband_geom_result_t;

/**
 * @brief Compute 2D Qi-Wu-Zhang / moire flat-band Quantum Metric g_{ij}(k), Berry Curvature F(k),
 *        and Peotta-Torma geometric superfluid weight D_s^{geom} verifying D_s^{geom} >= (2*Delta/pi)|C|!
 * @stability beta
 */
MOONLAB_API int moonlab_materials_flatband_superfluid(double mass_m, double pairing_delta,
                                                      size_t nk_grid,
                                                      moonlab_flatband_geom_result_t* out);

/* 3. Lattice Gauge Theory: U(1) Schwinger Model & SU(N) Kogut-Susskind Electric Casimir */
typedef struct moonlab_schwinger_result {
    size_t num_sites;
    double ground_energy;
    double first_excited_energy;
    double mass_gap;               /* E_1 - E_0 */
    double chiral_condensate;      /* (1/N) sum_n (-1)^n <Z_n> / 2 */
} moonlab_schwinger_result_t;

/** @brief Exact U(1) Schwinger 1+1D staggered-fermion Lattice Gauge Theory (Gauss-law eliminated). @stability beta */
MOONLAB_API int moonlab_lgt_schwinger_exact(size_t num_sites, double mass, double coupling_g,
                                            double lattice_a, moonlab_schwinger_result_t* out);

/** @brief SU(N) Kogut-Susskind single-plaquette ground-state energy & electric Casimir expectation. @stability beta */
MOONLAB_API int moonlab_lgt_sun_plaquette(size_t gauge_n, double coupling_g,
                                          double* out_electric_energy, double* out_plaquette_exp);

#ifdef __cplusplus
}
#endif

#endif /* MOONLAB_MATERIALS_FRONTIER_H */
