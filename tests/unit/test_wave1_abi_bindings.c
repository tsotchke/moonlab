/**
 * @file test_wave1_abi_bindings.c
 * @brief Regression tests for Wave 1 ABI visibility, capability gating,
 *        portable K0 state_backend helpers, and v1.4.0 MOONLAB_API exports.
 */

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "applications/moonlab_export.h"
#include "backends/nondense/state_backend.h"
#include "core/pauli_sparse.h"
#include "algorithms/chemistry/fermion_maps.h"
#include "mitigation/primitive_mitigation.h"
#include "algorithms/tensor_network/tn_frontier.h"
#include "algorithms/dynamics/open_systems.h"
#include "qec/qldpc_decoders.h"
#include "qec/dem_graph.h"
#include "qec/sparse_blossom.h"
#include "ir/circuit_ir.h"
#include "crypto/pqc_suite.h"
#include "applications/chip_fab_tcad.h"
#include "algorithms/materials/materials_frontier.h"
#include "algorithms/chemistry/chemistry_frontier.h"
#include "algorithms/sciml/qsp_pde_verify.h"
#include "applications/network_hep_bio.h"

static double quadratic_pes(double r, void* ctx) {
    (void)ctx;
    double d = r - 1.0;
    return d * d;
}

static void test_abi_version_and_capabilities(void) {
    int major = -1, minor = -1, patch = -1;
    moonlab_abi_version(&major, &minor, &patch);
    assert(major == MOONLAB_ABI_VERSION_MAJOR);
    assert(minor == MOONLAB_ABI_VERSION_MINOR);
    assert(patch == MOONLAB_ABI_VERSION_PATCH);

    moonlab_runtime_capabilities_v1 caps;
    memset(&caps, 0, sizeof(caps));
    assert(moonlab_get_runtime_capabilities(&caps) == 0);
    assert(caps.struct_size == sizeof(moonlab_runtime_capabilities_v1));
    assert(caps.api_version == 1u);
    assert(caps.abi_major == MOONLAB_ABI_VERSION_MAJOR);
    assert(caps.abi_minor == MOONLAB_ABI_VERSION_MINOR);
    assert(caps.abi_patch == MOONLAB_ABI_VERSION_PATCH);
    assert(caps.state_dtype == MOONLAB_DTYPE_COMPLEX128);
    assert((caps.feature_flags & MOONLAB_CAP_FP64_COMPLEX128) != 0);
    assert((caps.feature_flags & MOONLAB_CAP_ANNEAL_V2) != 0);
    assert((caps.feature_flags & MOONLAB_CAP_VQE_QGT) != 0);
    assert((caps.feature_flags & MOONLAB_CAP_TDVP_ADAPTIVE) != 0);
    assert((caps.feature_flags & MOONLAB_CAP_QGTL_CCX) != 0);

    const uint64_t native_only_mask =
        MOONLAB_CAP_QRNG_STATUS |
        MOONLAB_CAP_NONDENSE_K0 |
        MOONLAB_CAP_SPARSE_PAULI |
        MOONLAB_CAP_TN_FRONTIER |
        MOONLAB_CAP_OPEN_SYSTEMS |
        MOONLAB_CAP_QLDPC_DECODERS |
        MOONLAB_CAP_OPENQASM3_QIR |
        MOONLAB_CAP_PQC_SUITE |
        MOONLAB_CAP_ML_ADJOINT_DLPACK;

#if defined(WASM_BUILD) || defined(__EMSCRIPTEN__) || defined(MOONLAB_LEAN_WASM)
    assert((caps.feature_flags & native_only_mask) == 0);
#else
    assert((caps.feature_flags & native_only_mask) == native_only_mask);
#endif
}

static void test_state_backend_portability(void) {
    assert(sizeof(moonlab_nd_complex_t) == 2 * sizeof(double));
    assert(moonlab_popcount64(0ULL) == 0u);
    assert(moonlab_popcount64(1ULL) == 1u);
    assert(moonlab_popcount64(0x5555555555555555ULL) == 32u);
    assert(moonlab_popcount64(0xFFFFFFFFFFFFFFFFULL) == 64u);
    assert(moonlab_popcount64(0x8000000000000001ULL) == 2u);

    moonlab_bitvec_t bv;
    moonlab_bitvec_zero(&bv);
    assert(moonlab_bitvec_popcount(&bv) == 0u);
    moonlab_bitvec_set(&bv, 0u, 1);
    moonlab_bitvec_set(&bv, 63u, 1);
    moonlab_bitvec_set(&bv, 64u, 1);
    moonlab_bitvec_set(&bv, 127u, 1);
    moonlab_bitvec_set(&bv, 255u, 1);
    assert(moonlab_bitvec_popcount(&bv) == 5u);
}

static void test_v140_exported_headers_smoke(void) {
    /* 1. K1 Sparse Pauli */
    moonlab_pauli_str_t p;
    moonlab_pauli_identity(&p);
    moonlab_pauli_set(&p, 0, MOONLAB_P_Z);
    assert(moonlab_pauli_weight(&p) == 1u);
    assert(moonlab_pauli_commutes(&p, &p));

    moonlab_pauli_sum_t* sum = moonlab_pauli_sum_create(2, 4);
    assert(sum != NULL);
    assert(moonlab_pauli_sum_add(sum, &p, 0.75) == 0);
    assert(fabs(moonlab_pauli_sum_l1_norm(sum) - 0.75) < 1e-12);
    assert(fabs(moonlab_spd_expect_zero(sum) - 0.75) < 1e-12);
    moonlab_pauli_sum_free(sum);

    /* 2. K1 Fermion maps */
    moonlab_pauli_sum_t* fop = moonlab_fermion_operator(2, 0, true, MOONLAB_FMAP_JORDAN_WIGNER);
    assert(fop != NULL);
    moonlab_pauli_sum_free(fop);

    /* 3. K1 Primitive mitigation */
    moonlab_pec_1q_qpd_t qpd;
    assert(moonlab_pec_decompose_depolarizing_1q(0.05, &qpd) == 0);
    assert(qpd.gamma > 1.0);
    assert(moonlab_pea_amplified_rate(0.01, 2.0) > 0.01);

    /* 4. K2 TN frontier */
    moonlab_ipeps_t* peps = moonlab_ipeps_create(2, 4);
    assert(peps != NULL);
    moonlab_ipeps_set_product(peps, 0.0);
    moonlab_ipeps_free(peps);

    /* 5. K3 Open systems & metrology */
    double xi2 = moonlab_spin_squeezing_wineland(10, 5.0, 1.0);
    assert(isfinite(xi2) && xi2 > 0.0);

    /* 6. K4 qLDPC decoders */
    moonlab_parity_matrix_t* steane = moonlab_parity_steane_7_1_3();
    assert(steane != NULL);
    assert(steane->num_checks == 3u && steane->num_vars == 7u);
    moonlab_parity_free(steane);

    /* 7 & 8. QEC DEM graph + sparse blossom */
    double cw = moonlab_dem_cond_weight(0.05, 0.05, 0.01);
    assert(isfinite(cw) && cw > 0.0);
    moonlab_sb_probe_reset();

    /* 9. K5 Circuit IR */
    moonlab_ir_circuit_t* ir = moonlab_ir_create(2, 2);
    assert(ir != NULL);
    char* qasm = moonlab_ir_emit_qasm3(ir);
    assert(qasm != NULL);
    free(qasm);
    moonlab_ir_free(ir);

    /* 10. K6 PQC / DI-QRNG */
    moonlab_eat_diqrng_report_t eat;
    assert(moonlab_eat_diqrng_certify(2.7, 100000, 1e-6, 1e-6, &eat) == 0);
    assert(eat.bell_violated);

    /* 11. D2 Chip fab / TCAD */
    double gkp_err = moonlab_photonic_gkp_logical_error(10.0, 0.01);
    assert(isfinite(gkp_err) && gkp_err >= 0.0);

    /* 12. D3 Materials frontier */
    double e_el = 0.0, plaq = 0.0;
    assert(moonlab_lgt_sun_plaquette(2, 1.0, &e_el, &plaq) == 0);
    assert(isfinite(e_el) && isfinite(plaq));

    /* 13. D4 Chemistry frontier */
    double force = moonlab_chem_aimd_nuclear_force(quadratic_pes, NULL, 2.0, 1e-5);
    assert(fabs(force - (-2.0)) < 1e-6);

    /* 14. D8 QSP / PDE / Verification */
    const double zero_phases[3] = {0.0, 0.0, 0.0};
    double _Complex qsp_val = moonlab_qsp_eval_wx(0.5, zero_phases, 2);
    assert(fabs(creal(qsp_val) - (-0.5)) < 1e-12);
    assert(fabs(cimag(qsp_val)) < 1e-12);

    /* 15. D10 Networking / HEP / Bio */
    moonlab_qkd_rates_t qkd;
    assert(moonlab_net_qkd_rates(50.0, 0.2, 0.02, 1e-6, &qkd) == 0);
    assert(qkd.plob_repeaterless_bound > 0.0);
}

int main(void) {
    test_abi_version_and_capabilities();
    test_state_backend_portability();
    test_v140_exported_headers_smoke();
    printf("PASS: test_wave1_abi_bindings\n");
    return 0;
}
