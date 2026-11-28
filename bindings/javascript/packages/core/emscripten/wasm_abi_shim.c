/**
 * @file wasm_abi_shim.c
 * @brief WASM ABI shims, QRNG/entropy adapters, aligned allocators, and struct
 *        layout helpers for @tsotchkecorp/moonlab.
 *
 * Lives strictly inside bindings/javascript/packages/core/emscripten/ so src/
 * stays untouched.
 */

#include <complex.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "applications/moonlab_export.h"
#include "applications/chip_fab_tcad.h"
#include "applications/network_hep_bio.h"
#include "applications/quantum_volume.h"
#include "algorithms/chemistry/chemistry.h"
#include "algorithms/chemistry/chemistry_frontier.h"
#include "algorithms/chemistry/fermion_maps.h"
#include "algorithms/dynamics/open_systems.h"
#include "algorithms/materials/materials_frontier.h"
#include "algorithms/ml/quantum_ml_substrate.h"
#include "algorithms/qpe.h"
#include "algorithms/sciml/qsp_pde_verify.h"
#include "algorithms/shor_ecdlp/shor_ecdlp.h"
#include "algorithms/tensor_network/tn_frontier.h"
#include "algorithms/topology_realspace/mpo_kpm.h"
#include "backends/nondense/state_backend.h"
#include "core/pauli_sparse.h"
#include "crypto/pqc_suite.h"
#include "crypto/sha3/sha3.h"
#include "ir/circuit_ir.h"
#include "mitigation/primitive_mitigation.h"
#include "optimization/memory_align.h"
#include "qec/qldpc_decoders.h"
#include "qec/stim_circuit.h"
#include "quantum/state.h"

/* =========================================================================
 * 1. QRNG & OS Entropy Shims (under -sFILESYSTEM=0 / Emscripten getentropy)
 * ========================================================================= */

#ifdef MOONLAB_WASM_QRNG_SHIM

static int moonlab_wasm_fill_getentropy(uint8_t* buf, size_t len) {
    if (!buf || len == 0u) return -1;
    size_t off = 0u;
    while (off < len) {
        size_t chunk = (len - off) > 256u ? 256u : (len - off);
        if (getentropy(buf + off, chunk) != 0) {
            return -1;
        }
        off += chunk;
    }
    return 0;
}

int moonlab_qrng_bytes(uint8_t* buf, size_t size) {
    if (size == 0u) return 0;
    if (!buf) return -1;

    uint8_t seed[64];
    if (moonlab_wasm_fill_getentropy(seed, sizeof(seed)) != 0) {
        simd_secure_zero(buf, size);
        simd_secure_zero(seed, sizeof(seed));
        return -4;
    }

    shake256(seed, sizeof(seed), buf, size);
    simd_secure_zero(seed, sizeof(seed));
    return 0;
}

int moonlab_wasm_qrng_probe_os_entropy(uint8_t* buf, size_t len,
                                       double* out_shannon_bits_per_byte) {
    if (!buf || len == 0u) return -1;
    if (moonlab_wasm_fill_getentropy(buf, len) != 0) {
        return -1;
    }
    if (out_shannon_bits_per_byte) {
        size_t hist[256] = {0};
        for (size_t i = 0u; i < len; ++i) {
            hist[buf[i]]++;
        }
        double H = 0.0;
        for (size_t b = 0u; b < 256u; ++b) {
            if (hist[b] == 0u) continue;
            double p = (double)hist[b] / (double)len;
            H -= p * log2(p);
        }
        *out_shannon_bits_per_byte = H;
    }
    return 0;
}

#endif /* MOONLAB_WASM_QRNG_SHIM */

/* =========================================================================
 * 2. SIMD-Aligned Allocation Shims
 * ========================================================================= */

void* moonlab_wasm_aligned_alloc(size_t size, size_t alignment) {
    if (alignment < 16u) alignment = 16u;
    return simd_aligned_alloc(size, alignment);
}

void moonlab_wasm_aligned_free(void* ptr, size_t size) {
    simd_aligned_free(ptr, size);
}

int moonlab_wasm_is_aligned(const void* ptr, size_t alignment) {
    return simd_is_aligned(ptr, alignment);
}

/* =========================================================================
 * 3. double _Complex & Struct-By-Value ABI Wrappers
 * ========================================================================= */

int moonlab_wasm_nd_apply_1q(moonlab_nd_state_t* s, size_t q,
                             double u00_re, double u00_im,
                             double u01_re, double u01_im,
                             double u10_re, double u10_im,
                             double u11_re, double u11_im) {
    double _Complex u00 = u00_re + u00_im * I;
    double _Complex u01 = u01_re + u01_im * I;
    double _Complex u10 = u10_re + u10_im * I;
    double _Complex u11 = u11_re + u11_im * I;
    return (int)moonlab_nd_apply_1q(s, q, u00, u01, u10, u11);
}

int moonlab_wasm_pauli_sum_add(moonlab_pauli_sum_t* sum,
                               const moonlab_pauli_str_t* p,
                               double re, double im) {
    return moonlab_pauli_sum_add(sum, p, re + im * I);
}

void moonlab_wasm_pauli_sum_get(const moonlab_pauli_sum_t* sum,
                                const moonlab_pauli_str_t* p,
                                double* out_re, double* out_im) {
    double _Complex val = moonlab_pauli_sum_get(sum, p);
    if (out_re) *out_re = creal(val);
    if (out_im) *out_im = cimag(val);
}

int moonlab_wasm_pauli_sum_scale(moonlab_pauli_sum_t* sum,
                                 double re, double im) {
    return moonlab_pauli_sum_scale(sum, re + im * I);
}

void moonlab_wasm_photonic_permanent_ryser(size_t n,
                                           const double _Complex* mat,
                                           double* out_re, double* out_im) {
    double _Complex val = moonlab_photonic_permanent_ryser(n, mat);
    if (out_re) *out_re = creal(val);
    if (out_im) *out_im = cimag(val);
}

void moonlab_wasm_qsp_eval_wx(double x, const double* phases, size_t degree,
                              double* out_re, double* out_im) {
    double _Complex val = moonlab_qsp_eval_wx(x, phases, degree);
    if (out_re) *out_re = creal(val);
    if (out_im) *out_im = cimag(val);
}

void moonlab_wasm_quantum_state_get_amplitude(const quantum_state_t* state,
                                              uint64_t basis_index,
                                              double* out_re, double* out_im) {
    complex_t val = quantum_state_get_amplitude(state, basis_index);
    if (out_re) *out_re = creal(val);
    if (out_im) *out_im = cimag(val);
}

tn_mps_state_t* moonlab_wasm_mpo_kpm_mps_combine(const tn_mps_state_t* A,
                                                 double a_re, double a_im,
                                                 const tn_mps_state_t* B,
                                                 double b_re, double b_im) {
    return mpo_kpm_mps_combine(A, a_re + a_im * I, B, b_re + b_im * I);
}

void moonlab_wasm_mpo_kpm_sign_matrix_element(const tn_mpo_t* H,
                                              const tn_mps_state_t* bra,
                                              const tn_mps_state_t* ket,
                                              const mpo_kpm_params_t* params,
                                              double* out_re, double* out_im) {
    double _Complex val = mpo_kpm_sign_matrix_element(H, bra, ket, params);
    if (out_re) *out_re = creal(val);
    if (out_im) *out_im = cimag(val);
}

void moonlab_wasm_mpo_kpm_projector_matrix_element(const tn_mpo_t* H,
                                                   const tn_mps_state_t* bra,
                                                   const tn_mps_state_t* ket,
                                                   const mpo_kpm_params_t* params,
                                                   double* out_re, double* out_im) {
    double _Complex val = mpo_kpm_projector_matrix_element(H, bra, ket, params);
    if (out_re) *out_re = creal(val);
    if (out_im) *out_im = cimag(val);
}

tn_mpo_t* moonlab_wasm_mpo_kpm_mpo_combine(const tn_mpo_t* A,
                                           double a_re, double a_im,
                                           const tn_mpo_t* B,
                                           double b_re, double b_im,
                                           uint32_t max_bond_dim) {
    return mpo_kpm_mpo_combine(A, a_re + a_im * I, B, b_re + b_im * I, max_bond_dim);
}

void moonlab_wasm_mpo_kpm_params_default(mpo_kpm_params_t* out) {
    if (!out) return;
    *out = mpo_kpm_params_default();
}

int moonlab_wasm_qpe_estimate_phase(const unitary_operator_t* u,
                                    const eigenstate_t* es,
                                    size_t precision_qubits,
                                    quantum_entropy_ctx_t* ent,
                                    double* out_phase,
                                    double* out_eig_re,
                                    double* out_eig_im,
                                    uint64_t* out_bits,
                                    double* out_conf,
                                    size_t* out_prec_bits) {
    if (!u || !es || !ent) return -1;
    qpe_result_t r = qpe_estimate_phase(u, es, precision_qubits, ent);
    if (out_phase) *out_phase = r.estimated_phase;
    if (out_eig_re) *out_eig_re = creal(r.estimated_eigenvalue);
    if (out_eig_im) *out_eig_im = cimag(r.estimated_eigenvalue);
    if (out_bits) *out_bits = r.phase_bitstring;
    if (out_conf) *out_conf = r.confidence;
    if (out_prec_bits) *out_prec_bits = r.precision_bits;
    return 0;
}

jw_operator_t* moonlab_wasm_jw_transform_single(int type, uint32_t orbital,
                                                uint32_t num_orbitals) {
    jw_operator_t* op = (jw_operator_t*)calloc(1u, sizeof(jw_operator_t));
    if (!op) return NULL;
    fermion_op_t fop;
    fop.type = (fermion_op_type_t)type;
    fop.orbital = orbital;
    *op = jw_transform_single(fop, num_orbitals);
    return op;
}

jw_operator_t* moonlab_wasm_jw_transform_product(const int* types,
                                                 const uint32_t* orbitals,
                                                 uint32_t num_ops,
                                                 uint32_t num_orbitals) {
    if (!types || !orbitals || num_ops == 0u) return NULL;
    fermion_op_t* fops = (fermion_op_t*)calloc(num_ops, sizeof(fermion_op_t));
    if (!fops) return NULL;
    for (uint32_t i = 0u; i < num_ops; ++i) {
        fops[i].type = (fermion_op_type_t)types[i];
        fops[i].orbital = orbitals[i];
    }
    jw_operator_t* op = (jw_operator_t*)calloc(1u, sizeof(jw_operator_t));
    if (!op) {
        free(fops);
        return NULL;
    }
    *op = jw_transform_product(fops, num_ops, num_orbitals);
    free(fops);
    return op;
}

void moonlab_wasm_jw_operator_free(jw_operator_t* op) {
    if (!op) return;
    jw_operator_free(op);
    free(op);
}

/* =========================================================================
 * 4. Struct Size Helpers (wasm32 ILP32 Layout Safety)
 * ========================================================================= */

#define MOONLAB_WASM_SIZEOF_FN(name, type) \
    size_t moonlab_wasm_sizeof_##name(void) { return sizeof(type); }

MOONLAB_WASM_SIZEOF_FN(runtime_capabilities_v1, moonlab_runtime_capabilities_v1)
MOONLAB_WASM_SIZEOF_FN(bitvec, moonlab_bitvec_t)
MOONLAB_WASM_SIZEOF_FN(nd_config, moonlab_nd_config_t)
MOONLAB_WASM_SIZEOF_FN(nd_telemetry, moonlab_nd_telemetry_t)
MOONLAB_WASM_SIZEOF_FN(pauli_str, moonlab_pauli_str_t)
MOONLAB_WASM_SIZEOF_FN(pauli_term, moonlab_pauli_term_t)
MOONLAB_WASM_SIZEOF_FN(spd_config, moonlab_spd_config_t)
MOONLAB_WASM_SIZEOF_FN(eri_df, moonlab_eri_df_t)
MOONLAB_WASM_SIZEOF_FN(eri_thc, moonlab_eri_thc_t)
MOONLAB_WASM_SIZEOF_FN(pec_1q_qpd, moonlab_pec_1q_qpd_t)
MOONLAB_WASM_SIZEOF_FN(tn_hypergraph, moonlab_tn_hypergraph_t)
MOONLAB_WASM_SIZEOF_FN(tn_pair, moonlab_tn_pair_t)
MOONLAB_WASM_SIZEOF_FN(tn_plan, moonlab_tn_plan_t)
MOONLAB_WASM_SIZEOF_FN(mpdo_trunc_result, moonlab_mpdo_trunc_result_t)
MOONLAB_WASM_SIZEOF_FN(grape_result, moonlab_grape_result_t)
MOONLAB_WASM_SIZEOF_FN(nv_sensitivity, moonlab_nv_sensitivity_t)
MOONLAB_WASM_SIZEOF_FN(qldpc_decode_config, moonlab_qldpc_decode_config_t)
MOONLAB_WASM_SIZEOF_FN(qldpc_decode_result, moonlab_qldpc_decode_result_t)
MOONLAB_WASM_SIZEOF_FN(cultivation_result, moonlab_cultivation_result_t)
MOONLAB_WASM_SIZEOF_FN(stim_error, moonlab_stim_error_t)
MOONLAB_WASM_SIZEOF_FN(ir_op, moonlab_ir_op_t)
MOONLAB_WASM_SIZEOF_FN(opt_stats, moonlab_opt_stats_t)
MOONLAB_WASM_SIZEOF_FN(rz_synth_result, moonlab_rz_synth_result_t)
MOONLAB_WASM_SIZEOF_FN(coupling_map, moonlab_coupling_map_t)
MOONLAB_WASM_SIZEOF_FN(sabre_result, moonlab_sabre_result_t)
MOONLAB_WASM_SIZEOF_FN(ftqc_resource_est, moonlab_ftqc_resource_est_t)
MOONLAB_WASM_SIZEOF_FN(cryptanalysis_report, moonlab_cryptanalysis_report_t)
MOONLAB_WASM_SIZEOF_FN(mldsa_pk, moonlab_mldsa_pk_t)
MOONLAB_WASM_SIZEOF_FN(mldsa_sk, moonlab_mldsa_sk_t)
MOONLAB_WASM_SIZEOF_FN(mldsa_sig, moonlab_mldsa_sig_t)
MOONLAB_WASM_SIZEOF_FN(slhdsa_pk, moonlab_slhdsa_pk_t)
MOONLAB_WASM_SIZEOF_FN(slhdsa_sk, moonlab_slhdsa_sk_t)
MOONLAB_WASM_SIZEOF_FN(slhdsa_sig, moonlab_slhdsa_sig_t)
MOONLAB_WASM_SIZEOF_FN(fndsa_pk, moonlab_fndsa_pk_t)
MOONLAB_WASM_SIZEOF_FN(fndsa_sk, moonlab_fndsa_sk_t)
MOONLAB_WASM_SIZEOF_FN(fndsa_sig, moonlab_fndsa_sig_t)
MOONLAB_WASM_SIZEOF_FN(hqc_pk, moonlab_hqc_pk_t)
MOONLAB_WASM_SIZEOF_FN(hqc_sk, moonlab_hqc_sk_t)
MOONLAB_WASM_SIZEOF_FN(hqc_ct, moonlab_hqc_ct_t)
MOONLAB_WASM_SIZEOF_FN(eat_diqrng_report, moonlab_eat_diqrng_report_t)
MOONLAB_WASM_SIZEOF_FN(transmon_spectrum, moonlab_transmon_spectrum_t)
MOONLAB_WASM_SIZEOF_FN(fluxonium_spectrum, moonlab_fluxonium_spectrum_t)
MOONLAB_WASM_SIZEOF_FN(epr_result, moonlab_epr_result_t)
MOONLAB_WASM_SIZEOF_FN(tls_t1_budget, moonlab_tls_t1_budget_t)
MOONLAB_WASM_SIZEOF_FN(fab_yield_result, moonlab_fab_yield_result_t)
MOONLAB_WASM_SIZEOF_FN(sige_valley_result, moonlab_sige_valley_result_t)
MOONLAB_WASM_SIZEOF_FN(rydberg_result, moonlab_rydberg_result_t)
MOONLAB_WASM_SIZEOF_FN(trapped_ion_result, moonlab_trapped_ion_result_t)
MOONLAB_WASM_SIZEOF_FN(dmft_result, moonlab_dmft_result_t)
MOONLAB_WASM_SIZEOF_FN(flatband_geom_result, moonlab_flatband_geom_result_t)
MOONLAB_WASM_SIZEOF_FN(schwinger_result, moonlab_schwinger_result_t)
MOONLAB_WASM_SIZEOF_FN(fcidump, moonlab_fcidump_t)
MOONLAB_WASM_SIZEOF_FN(sqd_result, moonlab_sqd_result_t)
MOONLAB_WASM_SIZEOF_FN(adapt_select, moonlab_adapt_select_t)
MOONLAB_WASM_SIZEOF_FN(vibronic_result, moonlab_vibronic_result_t)
MOONLAB_WASM_SIZEOF_FN(carleman_result, moonlab_carleman_result_t)
MOONLAB_WASM_SIZEOF_FN(iqae_result, moonlab_iqae_result_t)
MOONLAB_WASM_SIZEOF_FN(pauli_shadow_sample, moonlab_pauli_shadow_sample_t)
MOONLAB_WASM_SIZEOF_FN(gst_result, moonlab_gst_result_t)
MOONLAB_WASM_SIZEOF_FN(repeater_result, moonlab_repeater_result_t)
MOONLAB_WASM_SIZEOF_FN(qkd_rates, moonlab_qkd_rates_t)
MOONLAB_WASM_SIZEOF_FN(neutrino_result, moonlab_neutrino_result_t)
MOONLAB_WASM_SIZEOF_FN(otoc_result, moonlab_otoc_result_t)
MOONLAB_WASM_SIZEOF_FN(fmo_result, moonlab_fmo_result_t)
MOONLAB_WASM_SIZEOF_FN(battery_result, moonlab_battery_result_t)
MOONLAB_WASM_SIZEOF_FN(trainability_report, moonlab_trainability_report_t)
MOONLAB_WASM_SIZEOF_FN(shor_ecdlp_params, shor_ecdlp_params_t)
MOONLAB_WASM_SIZEOF_FN(shor_ecdlp_resources, shor_ecdlp_resources_t)
MOONLAB_WASM_SIZEOF_FN(shor_ecdlp_ftqc_params, shor_ecdlp_ftqc_params_t)
MOONLAB_WASM_SIZEOF_FN(shor_ecdlp_ftqc_resources, shor_ecdlp_ftqc_resources_t)
MOONLAB_WASM_SIZEOF_FN(mpo_kpm_params, mpo_kpm_params_t)
MOONLAB_WASM_SIZEOF_FN(qv_result, qv_result_t)

/* =========================================================================
 * 5. Flat Builder & Reader Helpers for Nested / Padded Structs
 * ========================================================================= */

void moonlab_wasm_nd_config_init(moonlab_nd_config_t* cfg,
                                 double prune_thresh, size_t max_nnz,
                                 int renorm, int defer,
                                 size_t budget_bytes, double max_l2,
                                 uint8_t compress_bits,
                                 size_t dense_promote_max_q) {
    if (!cfg) return;
    moonlab_nd_config_default(cfg);
    if (prune_thresh >= 0.0) cfg->prune_threshold = prune_thresh;
    cfg->max_nnz = max_nnz;
    cfg->renormalize_after_prune = (renorm != 0);
    cfg->enable_deferred_gates = (defer != 0);
    if (budget_bytes > 0u) cfg->memory_budget_bytes = budget_bytes;
    if (max_l2 >= 0.0) cfg->max_l2_error = max_l2;
    if (compress_bits == 8u || compress_bits == 16u) cfg->compress_bits = compress_bits;
    cfg->dense_promote_max_qubits = dense_promote_max_q;
}

int moonlab_wasm_nd_telemetry_read(moonlab_nd_state_t* s,
                                   int* out_rep, size_t* out_nq,
                                   size_t* out_entries, size_t* out_mem,
                                   double* out_l2_err, uint64_t* out_mig,
                                   size_t* out_deferred, size_t* out_particles) {
    moonlab_nd_telemetry_t t;
    moonlab_nd_status_t st = moonlab_nd_telemetry(s, &t);
    if (st != MOONLAB_ND_OK) return (int)st;
    if (out_rep) *out_rep = (int)t.active_rep;
    if (out_nq) *out_nq = t.num_qubits;
    if (out_entries) *out_entries = t.active_entries;
    if (out_mem) *out_mem = t.memory_bytes;
    if (out_l2_err) *out_l2_err = t.cumulative_l2_error;
    if (out_mig) *out_mig = t.migrations_count;
    if (out_deferred) *out_deferred = t.deferred_gates_queued;
    if (out_particles) *out_particles = t.particle_count;
    return 0;
}

void moonlab_wasm_pauli_sum_info(const moonlab_pauli_sum_t* sum,
                                 size_t* out_num_qubits,
                                 size_t* out_count,
                                 double* out_trunc_l1_bound) {
    if (!sum) return;
    if (out_num_qubits) *out_num_qubits = sum->num_qubits;
    if (out_count) *out_count = sum->count;
    if (out_trunc_l1_bound) *out_trunc_l1_bound = sum->trunc_l1_bound;
}

void moonlab_wasm_eri_df_read(const moonlab_eri_df_t* df,
                              size_t* out_n_orb, size_t* out_rank_L,
                              const double** out_eigenvalues,
                              const double** out_factors,
                              size_t* out_total_inner_rank,
                              double* out_frob_err) {
    if (!df) return;
    if (out_n_orb) *out_n_orb = df->n_orb;
    if (out_rank_L) *out_rank_L = df->rank_L;
    if (out_eigenvalues) *out_eigenvalues = df->eigenvalues;
    if (out_factors) *out_factors = df->factors;
    if (out_total_inner_rank) *out_total_inner_rank = df->total_inner_rank;
    if (out_frob_err) *out_frob_err = df->frobenius_error;
}

void moonlab_wasm_eri_thc_read(const moonlab_eri_thc_t* thc,
                               size_t* out_n_orb, size_t* out_rank_M,
                               const double** out_X, const double** out_Z,
                               double* out_frob_err) {
    if (!thc) return;
    if (out_n_orb) *out_n_orb = thc->n_orb;
    if (out_rank_M) *out_rank_M = thc->rank_M;
    if (out_X) *out_X = thc->X;
    if (out_Z) *out_Z = thc->Z;
    if (out_frob_err) *out_frob_err = thc->frobenius_error;
}

void moonlab_wasm_tn_hypergraph_init(moonlab_tn_hypergraph_t* hg,
                                     size_t num_tensors, size_t num_indices,
                                     const size_t* index_dims,
                                     size_t output_rank,
                                     const size_t* output_indices) {
    if (!hg) return;
    memset(hg, 0, sizeof(*hg));
    hg->num_tensors = num_tensors <= MOONLAB_TN_MAX_TENSORS ? num_tensors : MOONLAB_TN_MAX_TENSORS;
    hg->num_indices = num_indices <= MOONLAB_TN_MAX_INDICES ? num_indices : MOONLAB_TN_MAX_INDICES;
    if (index_dims) {
        for (size_t i = 0u; i < hg->num_indices; ++i) {
            hg->index_dims[i] = index_dims[i];
        }
    }
    hg->output_rank = output_rank <= MOONLAB_TN_MAX_RANK ? output_rank : MOONLAB_TN_MAX_RANK;
    if (output_indices) {
        for (size_t i = 0u; i < hg->output_rank; ++i) {
            hg->output_indices[i] = output_indices[i];
        }
    }
}

void moonlab_wasm_tn_hypergraph_set_tensor(moonlab_tn_hypergraph_t* hg,
                                           size_t t_idx, size_t rank,
                                           const size_t* indices) {
    if (!hg || t_idx >= MOONLAB_TN_MAX_TENSORS) return;
    size_t r = rank <= MOONLAB_TN_MAX_RANK ? rank : MOONLAB_TN_MAX_RANK;
    hg->tensor_ranks[t_idx] = r;
    if (indices) {
        for (size_t i = 0u; i < r; ++i) {
            hg->tensor_indices[t_idx][i] = indices[i];
        }
    }
}

void moonlab_wasm_tn_plan_read(const moonlab_tn_plan_t* p,
                               size_t* out_steps, size_t* out_sliced,
                               double* out_slice_factor, double* out_flops,
                               double* out_naive_flops, size_t* out_peak_elems,
                               size_t* out_peak_bytes) {
    if (!p) return;
    if (out_steps) *out_steps = p->num_steps;
    if (out_sliced) *out_sliced = p->num_sliced;
    if (out_slice_factor) *out_slice_factor = p->slice_factor;
    if (out_flops) *out_flops = p->total_flops;
    if (out_naive_flops) *out_naive_flops = p->naive_linear_flops;
    if (out_peak_elems) *out_peak_elems = p->peak_elements;
    if (out_peak_bytes) *out_peak_bytes = p->peak_bytes;
}

void moonlab_wasm_qtci_read(const moonlab_qtci_t* q,
                            size_t* out_num_bits,
                            double* out_x_min, double* out_x_max,
                            size_t* out_eval_count,
                            double* out_max_pivot_err,
                            size_t* out_ranks) {
    if (!q) return;
    if (out_num_bits) *out_num_bits = q->num_bits;
    if (out_x_min) *out_x_min = q->x_min;
    if (out_x_max) *out_x_max = q->x_max;
    if (out_eval_count) *out_eval_count = q->eval_count;
    if (out_max_pivot_err) *out_max_pivot_err = q->max_pivot_err;
    if (out_ranks && q->ranks) {
        for (size_t i = 0u; i <= q->num_bits; ++i) {
            out_ranks[i] = q->ranks[i];
        }
    }
}

void moonlab_wasm_ipeps_read(const moonlab_ipeps_t* p,
                             size_t* out_D, size_t* out_chi) {
    if (!p) return;
    if (out_D) *out_D = p->D;
    if (out_chi) *out_chi = p->chi;
}

int moonlab_wasm_qldpc_decode_simple(const moonlab_parity_matrix_t* H,
                                     const uint8_t* syndrome,
                                     const double* prior_probs,
                                     const double* qgt_diag,
                                     int kind, size_t max_bp_iters,
                                     double min_sum_scale, size_t osd_order,
                                     size_t relay_legs, double qgt_gain,
                                     uint64_t seed, uint8_t* out_corr,
                                     int* out_converged, size_t* out_iters,
                                     size_t* out_weight, double* out_cost) {
    moonlab_qldpc_decode_config_t cfg;
    moonlab_qldpc_config_default(&cfg);
    cfg.kind = (moonlab_qldpc_decoder_kind_t)kind;
    if (max_bp_iters > 0u) cfg.max_bp_iters = max_bp_iters;
    if (min_sum_scale > 0.0) cfg.min_sum_scale = min_sum_scale;
    cfg.osd_order = osd_order;
    if (relay_legs > 0u) cfg.relay_legs = relay_legs;
    cfg.qgt_curvature_gain = qgt_gain;
    cfg.seed = seed;

    moonlab_qldpc_decode_result_t res;
    memset(&res, 0, sizeof(res));
    int rc = moonlab_qldpc_decode(H, syndrome, prior_probs, qgt_diag, &cfg, out_corr, &res);
    if (out_converged) *out_converged = res.converged ? 1 : 0;
    if (out_iters) *out_iters = res.bp_iters_used;
    if (out_weight) *out_weight = res.weight;
    if (out_cost) *out_cost = res.log_likelihood_cost;
    return rc;
}

int moonlab_wasm_qldpc_decode_erasure_simple(const moonlab_parity_matrix_t* H,
                                             const uint8_t* syndrome,
                                             const uint8_t* erasure_mask,
                                             uint8_t* out_corr,
                                             int* out_converged,
                                             size_t* out_iters,
                                             size_t* out_weight,
                                             double* out_cost) {
    moonlab_qldpc_decode_result_t res;
    memset(&res, 0, sizeof(res));
    int rc = moonlab_qldpc_decode_erasure(H, syndrome, erasure_mask, out_corr, &res);
    if (out_converged) *out_converged = res.converged ? 1 : 0;
    if (out_iters) *out_iters = res.bp_iters_used;
    if (out_weight) *out_weight = res.weight;
    if (out_cost) *out_cost = res.log_likelihood_cost;
    return rc;
}

void moonlab_wasm_parity_info(const moonlab_parity_matrix_t* H,
                              size_t* out_checks, size_t* out_vars,
                              size_t* out_nnz) {
    if (!H) return;
    if (out_checks) *out_checks = H->num_checks;
    if (out_vars) *out_vars = H->num_vars;
    if (out_nnz) *out_nnz = H->nnz;
}

void moonlab_wasm_ir_circuit_info(const moonlab_ir_circuit_t* c,
                                  size_t* out_num_qubits,
                                  size_t* out_num_cbits,
                                  size_t* out_num_ops) {
    if (!c) return;
    if (out_num_qubits) *out_num_qubits = c->num_qubits;
    if (out_num_cbits) *out_num_cbits = c->num_cbits;
    if (out_num_ops) *out_num_ops = c->num_ops;
}

int moonlab_wasm_ir_append_op(moonlab_ir_circuit_t* c, int kind,
                              size_t q0, size_t q1, size_t q2,
                              size_t nq, double angle, size_t cbit,
                              int cond_cbit, int cond_val) {
    moonlab_ir_op_t op;
    memset(&op, 0, sizeof(op));
    op.kind = (moonlab_ir_op_kind_t)kind;
    op.qubits[0] = q0;
    op.qubits[1] = q1;
    op.qubits[2] = q2;
    op.num_qubits = nq;
    op.angle = angle;
    op.cbit = cbit;
    op.cond_cbit = cond_cbit;
    op.cond_val = cond_val;
    return moonlab_ir_append(c, &op);
}

int moonlab_wasm_ir_op_read(const moonlab_ir_circuit_t* c, size_t idx,
                            int* out_kind, size_t* out_q0, size_t* out_q1,
                            size_t* out_q2, size_t* out_nq, double* out_angle,
                            size_t* out_cbit, int* out_cond_cbit,
                            int* out_cond_val) {
    if (!c || idx >= c->num_ops || !c->ops) return -1;
    const moonlab_ir_op_t* op = &c->ops[idx];
    if (out_kind) *out_kind = (int)op->kind;
    if (out_q0) *out_q0 = op->qubits[0];
    if (out_q1) *out_q1 = op->qubits[1];
    if (out_q2) *out_q2 = op->qubits[2];
    if (out_nq) *out_nq = op->num_qubits;
    if (out_angle) *out_angle = op->angle;
    if (out_cbit) *out_cbit = op->cbit;
    if (out_cond_cbit) *out_cond_cbit = op->cond_cbit;
    if (out_cond_val) *out_cond_val = op->cond_val;
    return 0;
}

moonlab_ir_circuit_t* moonlab_wasm_ir_route_sabre_simple(
    const moonlab_ir_circuit_t* c, size_t num_phys_qubits,
    const size_t* edges_u, const size_t* edges_v, size_t num_edges,
    double two_qubit_err_rate,
    size_t* out_swaps_inserted, size_t* out_cx_depth_after,
    double* out_added_err, size_t* out_final_layout) {
    moonlab_coupling_map_t map;
    map.num_phys_qubits = num_phys_qubits;
    map.edges_u = (size_t*)edges_u;
    map.edges_v = (size_t*)edges_v;
    map.num_edges = num_edges;
    moonlab_sabre_result_t res;
    memset(&res, 0, sizeof(res));
    moonlab_ir_circuit_t* routed = moonlab_ir_route_sabre(c, &map, two_qubit_err_rate, &res);
    if (out_swaps_inserted) *out_swaps_inserted = res.swaps_inserted;
    if (out_cx_depth_after) *out_cx_depth_after = res.cx_depth_after;
    if (out_added_err) *out_added_err = res.added_error_overhead;
    if (out_final_layout) {
        for (size_t i = 0u; i < 64u; ++i) {
            out_final_layout[i] = res.final_layout[i];
        }
    }
    return routed;
}

int moonlab_wasm_runtime_capabilities_read(int* out_abi_major,
                                           int* out_abi_minor,
                                           int* out_abi_patch,
                                           uint32_t* out_dtype,
                                           uint32_t* out_max_qubits,
                                           uint64_t* out_flags) {
    moonlab_runtime_capabilities_v1 caps;
    int rc = moonlab_get_runtime_capabilities(&caps);
    if (rc != 0) return rc;
    if (out_abi_major) *out_abi_major = caps.abi_major;
    if (out_abi_minor) *out_abi_minor = caps.abi_minor;
    if (out_abi_patch) *out_abi_patch = caps.abi_patch;
    if (out_dtype) *out_dtype = caps.state_dtype;
    if (out_max_qubits) *out_max_qubits = caps.max_qubits;
    if (out_flags) *out_flags = caps.feature_flags;
    return 0;
}

void moonlab_wasm_wannier90_info(const moonlab_wannier90_model_t* m,
                                 size_t* out_num_wann, size_t* out_num_terms) {
    if (!m) return;
    if (out_num_wann) *out_num_wann = m->num_wann;
    if (out_num_terms) *out_num_terms = m->num_terms;
}

int moonlab_wasm_wannier90_term(const moonlab_wannier90_model_t* m, size_t idx,
                                int* out_rx, int* out_ry, int* out_rz,
                                size_t* out_m, size_t* out_n,
                                double* out_re, double* out_im) {
    if (!m || idx >= m->num_terms || !m->terms) return -1;
    const moonlab_wannier90_term_t* t = &m->terms[idx];
    if (out_rx) *out_rx = t->rx;
    if (out_ry) *out_ry = t->ry;
    if (out_rz) *out_rz = t->rz;
    if (out_m) *out_m = t->m;
    if (out_n) *out_n = t->n;
    if (out_re) *out_re = creal(t->hop);
    if (out_im) *out_im = cimag(t->hop);
    return 0;
}

void moonlab_wasm_fcidump_read(const moonlab_fcidump_t* f,
                               size_t* out_norb, size_t* out_nelec,
                               int* out_ms2, double* out_e_core,
                               const double** out_h1, const double** out_h2) {
    if (!f) return;
    if (out_norb) *out_norb = f->norb;
    if (out_nelec) *out_nelec = f->nelec;
    if (out_ms2) *out_ms2 = f->ms2;
    if (out_e_core) *out_e_core = f->e_core;
    if (out_h1) *out_h1 = f->h1;
    if (out_h2) *out_h2 = f->h2;
}

void moonlab_wasm_born_info(const moonlab_born_machine_t* bm,
                            size_t* out_num_bits, size_t* out_bond_dim,
                            double* out_log_z) {
    if (!bm) return;
    if (out_num_bits) *out_num_bits = bm->num_bits;
    if (out_bond_dim) *out_bond_dim = bm->bond_dim;
    if (out_log_z) *out_log_z = bm->log_z;
}

void moonlab_wasm_jw_operator_info(const jw_operator_t* op,
                                   uint32_t* out_num_terms) {
    if (!op) return;
    if (out_num_terms) *out_num_terms = op->num_terms;
}

int moonlab_wasm_jw_operator_term(const jw_operator_t* op, uint32_t idx,
                                  uint32_t* out_num_qubits,
                                  double* out_re, double* out_im,
                                  int32_t* out_ops, uint32_t max_qubits) {
    if (!op || idx >= op->num_terms || !op->terms) return -1;
    const pauli_string_t* ps = &op->terms[idx];
    if (out_num_qubits) *out_num_qubits = ps->num_qubits;
    if (out_re) *out_re = creal(ps->coeff);
    if (out_im) *out_im = cimag(ps->coeff);
    if (out_ops && ps->ops) {
        uint32_t n = ps->num_qubits < max_qubits ? ps->num_qubits : max_qubits;
        for (uint32_t q = 0u; q < n; ++q) {
            out_ops[q] = (int32_t)ps->ops[q];
        }
    }
    return 0;
}
