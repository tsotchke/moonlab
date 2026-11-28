#include "napi_helpers.h"
#include "handle_lock.h"
#include "qec/qldpc_decoders.h"
#include "qec/mwpm_decoder.h"
#include "qec/uf_decoder.h"
#include "qec/stim_circuit.h"
#include "qec/stim_dem.h"
#include "backends/clifford/pauli_frame.h"
#include <math.h>

/* ---- ParityMatrix Wrapper ---- */
typedef struct {
    moonlab_parity_matrix_t* mat;
    ml_handle_guard_t guard;
} ml_parity_wrap_t;

static void ml_parity_finalize(napi_env env, void* data, void* hint) {
    (void)env;
    (void)hint;
    ml_parity_wrap_t* w = (ml_parity_wrap_t*)data;
    if (!w) return;
    if (w->mat && !w->guard.disposed) moonlab_parity_free(w->mat);
    free(w);
}

static ml_parity_wrap_t* ml_unwrap_parity(napi_env env, napi_value v) {
    ml_parity_wrap_t* w = NULL;
    if (napi_unwrap(env, v, (void**)&w) != napi_ok || !w) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", "Invalid ParityMatrix handle");
        return NULL;
    }
    return w;
}

static napi_value ml_create_parity_handle(napi_env env, moonlab_parity_matrix_t* m) {
    ml_parity_wrap_t* w = (ml_parity_wrap_t*)calloc(1, sizeof(ml_parity_wrap_t));
    if (!w) {
        moonlab_parity_free(m);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating ParityMatrix wrapper");
        return NULL;
    }
    w->mat = m;
    ml_guard_init(&w->guard);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    napi_wrap(env, obj, w, ml_parity_finalize, NULL, NULL);
    return obj;
}

static napi_value napi_parity_from_dense(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t m = 0, n = 0;
    uint8_t* hd = NULL;
    size_t len = 0;
    if (argc < 3 || !ml_get_u32(env, args[0], &m) || !ml_get_u32(env, args[1], &n) ||
        !ml_get_typedarray_bytes(env, args[2], napi_uint8_array, (void**)&hd, &len) ||
        len < (size_t)m * n) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (m, n, Uint8Array)");
        return NULL;
    }
    moonlab_parity_matrix_t* H = moonlab_parity_from_dense(m, n, hd);
    if (!H) {
        napi_throw_error(env, "MOONLAB_ERR_K4", "moonlab_parity_from_dense failed");
        return NULL;
    }
    return ml_create_parity_handle(env, H);
}

static napi_value napi_parity_steane(napi_env env, napi_callback_info info) {
    (void)info;
    moonlab_parity_matrix_t* H = moonlab_parity_steane_7_1_3();
    if (!H) {
        napi_throw_error(env, "MOONLAB_ERR_K4", "moonlab_parity_steane_7_1_3 failed");
        return NULL;
    }
    return ml_create_parity_handle(env, H);
}

static napi_value napi_parity_bb72(napi_env env, napi_callback_info info) {
    (void)info;
    moonlab_parity_matrix_t* H = moonlab_parity_bivariate_bicycle_72_12_6();
    if (!H) {
        napi_throw_error(env, "MOONLAB_ERR_K4", "moonlab_parity_bivariate_bicycle_72_12_6 failed");
        return NULL;
    }
    return ml_create_parity_handle(env, H);
}

static napi_value napi_parity_dispose(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_parity_wrap_t* w = ml_unwrap_parity(env, args[0]);
    if (!w) return NULL;
    if (!w->guard.disposed) {
        w->guard.disposed = true;
        moonlab_parity_free(w->mat);
        w->mat = NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_parity_info(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_parity_wrap_t* w = ml_unwrap_parity(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "numChecks", w->mat->num_checks);
    ml_set_prop_u64_num(env, obj, "numVars", w->mat->num_vars);
    ml_set_prop_u64_num(env, obj, "nnz", w->mat->nnz);
    return obj;
}

static napi_value napi_parity_syndrome(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, errorVec Uint8Array)");
        return NULL;
    }
    ml_parity_wrap_t* w = ml_unwrap_parity(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    uint8_t* err_vec = NULL;
    size_t elen = 0;
    if (!ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&err_vec, &elen) ||
        elen < w->mat->num_vars) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "errorVec Uint8Array of length >= numVars required");
        return NULL;
    }
    uint8_t* syn = (uint8_t*)calloc(w->mat->num_checks + 1u, 1);
    if (!syn) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating syndrome");
        return NULL;
    }
    if (moonlab_parity_syndrome(w->mat, err_vec, syn) != 0) {
        free(syn);
        napi_throw_error(env, "MOONLAB_ERR_K4", "moonlab_parity_syndrome failed");
        return NULL;
    }
    napi_value out = ml_make_u8_array(env, syn, w->mat->num_checks);
    free(syn);
    return out;
}

static void parse_qldpc_config(napi_env env, napi_value v, moonlab_qldpc_decode_config_t* cfg) {
    moonlab_qldpc_config_default(cfg);
    if (ml_is_null_or_undefined(env, v)) return;
    napi_valuetype t;
    if (napi_typeof(env, v, &t) != napi_ok || t != napi_object) return;
    napi_value prop = NULL;
    bool has = false;
    if (napi_has_named_property(env, v, "kind", &has) == napi_ok && has) {
        napi_get_named_property(env, v, "kind", &prop);
        uint32_t k = 0;
        if (ml_get_u32(env, prop, &k)) cfg->kind = (moonlab_qldpc_decoder_kind_t)k;
    }
    if (napi_has_named_property(env, v, "maxBpIters", &has) == napi_ok && has) {
        napi_get_named_property(env, v, "maxBpIters", &prop);
        uint32_t val = 0;
        if (ml_get_u32(env, prop, &val)) cfg->max_bp_iters = val;
    }
    if (napi_has_named_property(env, v, "minSumScale", &has) == napi_ok && has) {
        napi_get_named_property(env, v, "minSumScale", &prop);
        ml_get_f64(env, prop, &cfg->min_sum_scale);
    }
    if (napi_has_named_property(env, v, "osdOrder", &has) == napi_ok && has) {
        napi_get_named_property(env, v, "osdOrder", &prop);
        uint32_t val = 0;
        if (ml_get_u32(env, prop, &val)) cfg->osd_order = val;
    }
    if (napi_has_named_property(env, v, "relayLegs", &has) == napi_ok && has) {
        napi_get_named_property(env, v, "relayLegs", &prop);
        uint32_t val = 0;
        if (ml_get_u32(env, prop, &val)) cfg->relay_legs = val;
    }
    if (napi_has_named_property(env, v, "qgtCurvatureGain", &has) == napi_ok && has) {
        napi_get_named_property(env, v, "qgtCurvatureGain", &prop);
        ml_get_f64(env, prop, &cfg->qgt_curvature_gain);
    }
    if (napi_has_named_property(env, v, "seed", &has) == napi_ok && has) {
        napi_get_named_property(env, v, "seed", &prop);
        ml_get_u64(env, prop, &cfg->seed);
    }
}

static napi_value napi_qldpc_decode(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 3) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid syndrome or priorProbs");
        return NULL;
    }
    ml_parity_wrap_t* w = ml_unwrap_parity(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    uint8_t* syn = NULL;
    double* priors = NULL;
    double* qgt = NULL;
    size_t slen = 0, plen = 0, qlen = 0;
    if (!ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&syn, &slen) ||
        !ml_get_typedarray_bytes(env, args[2], napi_float64_array, (void**)&priors, &plen) ||
        slen < w->mat->num_checks || plen < w->mat->num_vars) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid syndrome or priorProbs");
        return NULL;
    }
    if (argc >= 4 && !ml_is_null_or_undefined(env, args[3])) {
        if (!ml_get_typedarray_bytes(env, args[3], napi_float64_array, (void**)&qgt, &qlen) ||
            qlen < w->mat->num_vars) {
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid qgtMetricDiag");
            return NULL;
        }
    }
    moonlab_qldpc_decode_config_t cfg;
    parse_qldpc_config(env, argc >= 5 ? args[4] : NULL, &cfg);

    uint8_t* corr = (uint8_t*)calloc(w->mat->num_vars + 1u, 1);
    if (!corr) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating correction");
        return NULL;
    }
    moonlab_qldpc_decode_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_qldpc_decode(w->mat, syn, priors, qgt, &cfg, corr, &res) != 0) {
        free(corr);
        napi_throw_error(env, "MOONLAB_ERR_K4", "moonlab_qldpc_decode failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "correction", ml_make_u8_array(env, corr, w->mat->num_vars));
    ml_set_prop_bool(env, obj, "converged", res.converged);
    ml_set_prop_u64_num(env, obj, "bpItersUsed", res.bp_iters_used);
    ml_set_prop_u64_num(env, obj, "weight", res.weight);
    ml_set_prop_f64(env, obj, "logLikelihoodCost", res.log_likelihood_cost);
    free(corr);
    return obj;
}

static napi_value napi_qldpc_decode_erasure(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 3) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid syndrome or erasureMask");
        return NULL;
    }
    ml_parity_wrap_t* w = ml_unwrap_parity(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    uint8_t* syn = NULL;
    uint8_t* mask = NULL;
    size_t slen = 0, mlen = 0;
    if (!ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&syn, &slen) ||
        !ml_get_typedarray_bytes(env, args[2], napi_uint8_array, (void**)&mask, &mlen) ||
        slen < w->mat->num_checks || mlen < w->mat->num_vars) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid syndrome or erasureMask");
        return NULL;
    }
    uint8_t* corr = (uint8_t*)calloc(w->mat->num_vars + 1u, 1);
    if (!corr) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating erasure correction");
        return NULL;
    }
    moonlab_qldpc_decode_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_qldpc_decode_erasure(w->mat, syn, mask, corr, &res) != 0) {
        free(corr);
        napi_throw_error(env, "MOONLAB_ERR_K4", "moonlab_qldpc_decode_erasure failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "correction", ml_make_u8_array(env, corr, w->mat->num_vars));
    ml_set_prop_bool(env, obj, "converged", res.converged);
    ml_set_prop_u64_num(env, obj, "bpItersUsed", res.bp_iters_used);
    ml_set_prop_u64_num(env, obj, "weight", res.weight);
    ml_set_prop_f64(env, obj, "logLikelihoodCost", res.log_likelihood_cost);
    free(corr);
    return obj;
}

static napi_value napi_magic_state_cultivation(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t d = 0, mc = 0;
    double p = 0.0;
    uint64_t seed = 0;
    if (argc < 4 || !ml_get_u32(env, args[0], &d) || !ml_get_f64(env, args[1], &p) ||
        !ml_get_u32(env, args[2], &mc) || !ml_get_u64(env, args[3], &seed)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (dCultivate, physicalP, mcTrials, seed)");
        return NULL;
    }
    moonlab_cultivation_result_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_magic_state_cultivation_estimate(d, p, mc, seed, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K4", "moonlab_magic_state_cultivation_estimate failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "codeDistance", res.code_distance);
    ml_set_prop_f64(env, obj, "physicalErrorRate", res.physical_error_rate);
    ml_set_prop_f64(env, obj, "survivalProbability", res.survival_probability);
    ml_set_prop_f64(env, obj, "logicalTInfidelity", res.logical_t_infidelity);
    ml_set_prop_f64(env, obj, "qubitCyclesPerTState", res.qubit_cycles_per_t_state);
    ml_set_prop_f64(env, obj, "factory15to1QubitCycles", res.factory_15to1_qubit_cycles);
    ml_set_prop_f64(env, obj, "spacetimeSpeedup", res.spacetime_speedup);
    return obj;
}

/* ---- MWPM Decoder Wrapper ---- */
typedef struct {
    moonlab_mwpm_decoder_t* dec;
    size_t num_detectors;
    size_t num_observables;
    ml_handle_guard_t guard;
} ml_mwpm_wrap_t;

static void ml_mwpm_finalize(napi_env env, void* data, void* hint) {
    (void)env;
    (void)hint;
    ml_mwpm_wrap_t* w = (ml_mwpm_wrap_t*)data;
    if (!w) return;
    if (w->dec && !w->guard.disposed) moonlab_mwpm_decoder_free(w->dec);
    free(w);
}

static ml_mwpm_wrap_t* ml_unwrap_mwpm(napi_env env, napi_value v) {
    ml_mwpm_wrap_t* w = NULL;
    if (napi_unwrap(env, v, (void**)&w) != napi_ok || !w) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", "Invalid MwpmDecoder handle");
        return NULL;
    }
    return w;
}

static napi_value ml_create_mwpm_handle(napi_env env, moonlab_mwpm_decoder_t* d, size_t ndet, size_t nobs) {
    ml_mwpm_wrap_t* w = (ml_mwpm_wrap_t*)calloc(1, sizeof(ml_mwpm_wrap_t));
    if (!w) {
        moonlab_mwpm_decoder_free(d);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating MwpmDecoder wrapper");
        return NULL;
    }
    w->dec = d;
    w->num_detectors = ndet;
    w->num_observables = nobs;
    ml_guard_init(&w->guard);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    napi_wrap(env, obj, w, ml_mwpm_finalize, NULL, NULL);
    return obj;
}

static napi_value napi_mwpm_new(napi_env env, napi_callback_info info) {
    size_t argc = 11;
    napi_value args[11];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t kind = 0, ndet = 0, nobs = 0;
    uint32_t* ea = NULL;
    uint32_t* eb = NULL;
    double* ew = NULL;
    uint64_t* eobs = NULL;
    size_t eal = 0, ebl = 0, ewl = 0, eol = 0;
    if (argc < 7 || !ml_get_u32(env, args[0], &kind) ||
        !ml_get_u32(env, args[1], &ndet) || !ml_get_u32(env, args[2], &nobs) ||
        !ml_get_typedarray_bytes(env, args[3], napi_uint32_array, (void**)&ea, &eal) ||
        !ml_get_typedarray_bytes(env, args[4], napi_uint32_array, (void**)&eb, &ebl) ||
        !ml_get_typedarray_bytes(env, args[6], napi_biguint64_array, (void**)&eobs, &eol) ||
        eal != ebl || eal != eol) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid MwpmDecoder edge list");
        return NULL;
    }
    if (!ml_is_null_or_undefined(env, args[5])) {
        if (!ml_get_typedarray_bytes(env, args[5], napi_float64_array, (void**)&ew, &ewl) || ewl != eal) {
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid edgeWeights Float64Array");
            return NULL;
        }
    }
    moonlab_mwpm_decoder_t* d = NULL;
    if (kind == 0) {
        d = moonlab_mwpm_decoder_new(ndet, nobs, ea, eb, ew, eobs, eal);
    } else if (kind == 1) {
        d = moonlab_mwpm_decoder_new_sparse(ndet, nobs, ea, eb, ew, eobs, eal);
    } else {
        double* eprob = NULL;
        uint32_t* ca = NULL;
        uint32_t* cb = NULL;
        double* cp = NULL;
        size_t epl = 0, cal = 0, cbl = 0, cpl = 0;
        if (argc < 11 ||
            !ml_get_typedarray_bytes(env, args[7], napi_float64_array, (void**)&eprob, &epl) ||
            epl != eal) {
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "edgeProb required for correlated MWPM");
            return NULL;
        }
        if (!ml_is_null_or_undefined(env, args[8])) {
            if (!ml_get_typedarray_bytes(env, args[8], napi_uint32_array, (void**)&ca, &cal) ||
                !ml_get_typedarray_bytes(env, args[9], napi_uint32_array, (void**)&cb, &cbl) ||
                !ml_get_typedarray_bytes(env, args[10], napi_float64_array, (void**)&cp, &cpl) ||
                cal != cbl || cal != cpl) {
                napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid correlation arrays");
                return NULL;
            }
        }
        if (kind == 2) {
            d = moonlab_mwpm_decoder_new_correlated(ndet, nobs, ea, eb, ew, eobs, eal, eprob, ca, cb, cp, cal);
        } else {
            d = moonlab_mwpm_decoder_new_sparse_correlated(ndet, nobs, ea, eb, ew, eobs, eal, eprob, ca, cb, cp, cal);
        }
    }
    if (!d) {
        napi_throw_error(env, "MOONLAB_ERR_K4", "Failed to create MWPM decoder");
        return NULL;
    }
    return ml_create_mwpm_handle(env, d, ndet, nobs);
}

static napi_value napi_mwpm_dispose(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_mwpm_wrap_t* w = ml_unwrap_mwpm(env, args[0]);
    if (!w) return NULL;
    if (!w->guard.disposed) {
        w->guard.disposed = true;
        moonlab_mwpm_decoder_free(w->dec);
        w->dec = NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_mwpm_set_weight_mode(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, weightMode)");
        return NULL;
    }
    ml_mwpm_wrap_t* w = ml_unwrap_mwpm(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;
    int32_t mode = 0;
    if (!ml_get_i32(env, args[1], &mode) ||
        moonlab_mwpm_decoder_set_weight_mode(w->dec, mode) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K4", "moonlab_mwpm_decoder_set_weight_mode failed");
        return NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_mwpm_info(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_mwpm_wrap_t* w = ml_unwrap_mwpm(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_i32(env, obj, "weightMode", moonlab_mwpm_decoder_weight_mode(w->dec));
    ml_set_prop_u64_num(env, obj, "numEdges", moonlab_mwpm_decoder_num_edges(w->dec));
    ml_set_prop_u64_num(env, obj, "numDetectors", w->num_detectors);
    ml_set_prop_u64_num(env, obj, "numObservables", w->num_observables);
    return obj;
}

static napi_value napi_mwpm_decode_batch(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 3) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, detUint8, numShots, numThreads?)");
        return NULL;
    }
    ml_mwpm_wrap_t* w = ml_unwrap_mwpm(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    uint8_t* det = NULL;
    size_t dlen = 0;
    uint32_t num_shots = 0;
    int32_t num_threads = 0;
    size_t det_req = 0, obs_req = 0;
    if (!ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&det, &dlen) ||
        !ml_get_u32(env, args[2], &num_shots) ||
        !ml_mul_size(w->num_detectors, (size_t)num_shots, &det_req) ||
        !ml_mul_size(w->num_observables, (size_t)num_shots, &obs_req) ||
        dlen < det_req) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, detUint8, numShots, numThreads?)");
        return NULL;
    }
    if (argc >= 4 && !ml_is_null_or_undefined(env, args[3])) {
        ml_get_i32(env, args[3], &num_threads);
    }
    uint8_t* obs = (uint8_t*)calloc(obs_req + 1u, 1);
    double* weights = (double*)calloc((size_t)num_shots + 1u, sizeof(double));
    if (!obs || !weights) {
        free(obs);
        free(weights);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating MWPM output buffers");
        return NULL;
    }
    long rc = moonlab_mwpm_decode_batch_weights(w->dec, det, num_shots, num_threads, obs, weights);
    if (rc < 0) {
        free(obs);
        free(weights);
        napi_throw_error(env, "MOONLAB_ERR_K4", "moonlab_mwpm_decode_batch_weights failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "observables", ml_make_u8_array(env, obs, obs_req));
    ml_set_prop_val(env, obj, "weights", ml_make_f64_array(env, weights, num_shots));
    free(obs);
    free(weights);
    return obj;
}

/* ---- UF Decoder Wrapper ---- */
typedef struct {
    moonlab_uf_decoder_t* dec;
    size_t num_detectors;
    size_t num_observables;
    ml_handle_guard_t guard;
} ml_uf_wrap_t;

static void ml_uf_finalize(napi_env env, void* data, void* hint) {
    (void)env;
    (void)hint;
    ml_uf_wrap_t* w = (ml_uf_wrap_t*)data;
    if (!w) return;
    if (w->dec && !w->guard.disposed) moonlab_uf_decoder_free(w->dec);
    free(w);
}

static ml_uf_wrap_t* ml_unwrap_uf(napi_env env, napi_value v) {
    ml_uf_wrap_t* w = NULL;
    if (napi_unwrap(env, v, (void**)&w) != napi_ok || !w) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", "Invalid UfDecoder handle");
        return NULL;
    }
    return w;
}

static napi_value ml_create_uf_handle(napi_env env, moonlab_uf_decoder_t* d, size_t ndet, size_t nobs) {
    ml_uf_wrap_t* w = (ml_uf_wrap_t*)calloc(1, sizeof(ml_uf_wrap_t));
    if (!w) {
        moonlab_uf_decoder_free(d);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating UfDecoder wrapper");
        return NULL;
    }
    w->dec = d;
    w->num_detectors = ndet;
    w->num_observables = nobs;
    ml_guard_init(&w->guard);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    napi_wrap(env, obj, w, ml_uf_finalize, NULL, NULL);
    return obj;
}

static napi_value napi_uf_new(napi_env env, napi_callback_info info) {
    size_t argc = 11;
    napi_value args[11];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    bool correlated = false;
    uint32_t ndet = 0, nobs = 0;
    uint32_t* ea = NULL;
    uint32_t* eb = NULL;
    double* ew = NULL;
    uint64_t* eobs = NULL;
    size_t eal = 0, ebl = 0, ewl = 0, eol = 0;
    if (argc < 7 || !ml_get_bool(env, args[0], &correlated) ||
        !ml_get_u32(env, args[1], &ndet) || !ml_get_u32(env, args[2], &nobs) ||
        !ml_get_typedarray_bytes(env, args[3], napi_uint32_array, (void**)&ea, &eal) ||
        !ml_get_typedarray_bytes(env, args[4], napi_uint32_array, (void**)&eb, &ebl) ||
        !ml_get_typedarray_bytes(env, args[6], napi_biguint64_array, (void**)&eobs, &eol) ||
        eal != ebl || eal != eol) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid UfDecoder edge list");
        return NULL;
    }
    if (!ml_is_null_or_undefined(env, args[5])) {
        if (!ml_get_typedarray_bytes(env, args[5], napi_float64_array, (void**)&ew, &ewl) || ewl != eal) {
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid edgeWeights");
            return NULL;
        }
    }
    moonlab_uf_decoder_t* d = NULL;
    if (!correlated) {
        d = moonlab_uf_decoder_new(ndet, nobs, ea, eb, ew, eobs, eal);
    } else {
        double* eprob = NULL;
        uint32_t* ca = NULL;
        uint32_t* cb = NULL;
        double* cp = NULL;
        size_t epl = 0, cal = 0, cbl = 0, cpl = 0;
        if (argc < 11 || !ml_get_typedarray_bytes(env, args[7], napi_float64_array, (void**)&eprob, &epl) || epl != eal) {
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "edgeProb required for correlated UF");
            return NULL;
        }
        if (!ml_is_null_or_undefined(env, args[8])) {
            if (!ml_get_typedarray_bytes(env, args[8], napi_uint32_array, (void**)&ca, &cal) ||
                !ml_get_typedarray_bytes(env, args[9], napi_uint32_array, (void**)&cb, &cbl) ||
                !ml_get_typedarray_bytes(env, args[10], napi_float64_array, (void**)&cp, &cpl) ||
                cal != cbl || cal != cpl) {
                napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid UF correlation arrays");
                return NULL;
            }
        }
        d = moonlab_uf_decoder_new_correlated(ndet, nobs, ea, eb, ew, eobs, eal, eprob, ca, cb, cp, cal);
    }
    if (!d) {
        napi_throw_error(env, "MOONLAB_ERR_K4", "Failed to create UF decoder");
        return NULL;
    }
    return ml_create_uf_handle(env, d, ndet, nobs);
}

static napi_value napi_uf_dispose(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_uf_wrap_t* w = ml_unwrap_uf(env, args[0]);
    if (!w) return NULL;
    if (!w->guard.disposed) {
        w->guard.disposed = true;
        moonlab_uf_decoder_free(w->dec);
        w->dec = NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_uf_decode_batch(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 3) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid UF decodeBatch args");
        return NULL;
    }
    ml_uf_wrap_t* w = ml_unwrap_uf(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    uint8_t* det = NULL;
    size_t dlen = 0;
    uint32_t num_shots = 0;
    int32_t num_threads = 0;
    size_t det_req = 0, obs_req = 0;
    if (!ml_get_typedarray_bytes(env, args[1], napi_uint8_array, (void**)&det, &dlen) ||
        !ml_get_u32(env, args[2], &num_shots) ||
        !ml_mul_size(w->num_detectors, (size_t)num_shots, &det_req) ||
        !ml_mul_size(w->num_observables, (size_t)num_shots, &obs_req) ||
        dlen < det_req) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid UF decodeBatch args");
        return NULL;
    }
    if (argc >= 4 && !ml_is_null_or_undefined(env, args[3])) ml_get_i32(env, args[3], &num_threads);
    uint8_t* obs = (uint8_t*)calloc(obs_req + 1u, 1);
    if (!obs) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating UF output");
        return NULL;
    }
    long rc = moonlab_uf_decode_batch(w->dec, det, num_shots, num_threads, obs);
    if (rc < 0) {
        free(obs);
        napi_throw_error(env, "MOONLAB_ERR_K4", "moonlab_uf_decode_batch failed");
        return NULL;
    }
    napi_value out = ml_make_u8_array(env, obs, obs_req);
    free(obs);
    return out;
}

static napi_value napi_uf_num_edges(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_uf_wrap_t* w = ml_unwrap_uf(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    napi_value out = NULL;
    napi_create_double(env, (double)moonlab_uf_decoder_num_edges(w->dec), &out);
    return out;
}

/* ---- StimCircuit Wrapper ---- */
typedef struct {
    moonlab_stim_circuit_t* circuit;
    ml_handle_guard_t guard;
} ml_stim_wrap_t;

static void ml_stim_finalize(napi_env env, void* data, void* hint) {
    (void)env;
    (void)hint;
    ml_stim_wrap_t* w = (ml_stim_wrap_t*)data;
    if (!w) return;
    if (w->circuit && !w->guard.disposed) moonlab_stim_circuit_free(w->circuit);
    free(w);
}

static ml_stim_wrap_t* ml_unwrap_stim(napi_env env, napi_value v) {
    ml_stim_wrap_t* w = NULL;
    if (napi_unwrap(env, v, (void**)&w) != napi_ok || !w) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", "Invalid StimCircuit handle");
        return NULL;
    }
    return w;
}

static napi_value napi_stim_circuit_parse(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Stim circuit string required");
        return NULL;
    }
    char* text = ml_get_utf8_alloc(env, args[0], NULL);
    if (!text) return NULL;
    moonlab_stim_error_t err;
    memset(&err, 0, sizeof(err));
    moonlab_stim_circuit_t* c = moonlab_stim_circuit_parse(text, &err);
    free(text);
    if (!c) {
        napi_throw_error(env, "MOONLAB_ERR_STIM", err.message[0] ? err.message : "Failed to parse Stim circuit");
        return NULL;
    }
    ml_stim_wrap_t* w = (ml_stim_wrap_t*)calloc(1, sizeof(ml_stim_wrap_t));
    if (!w) {
        moonlab_stim_circuit_free(c);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating StimCircuit wrapper");
        return NULL;
    }
    w->circuit = c;
    ml_guard_init(&w->guard);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    napi_wrap(env, obj, w, ml_stim_finalize, NULL, NULL);
    return obj;
}

static napi_value napi_stim_circuit_dispose(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_stim_wrap_t* w = ml_unwrap_stim(env, args[0]);
    if (!w) return NULL;
    if (!w->guard.disposed) {
        w->guard.disposed = true;
        moonlab_stim_circuit_free(w->circuit);
        w->circuit = NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_stim_circuit_to_text(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_stim_wrap_t* w = ml_unwrap_stim(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    bool flatten = false;
    if (argc >= 2 && !ml_is_null_or_undefined(env, args[1])) ml_get_bool(env, args[1], &flatten);
    char* txt = moonlab_stim_circuit_to_text(w->circuit, flatten ? 1 : 0);
    if (!txt) {
        napi_throw_error(env, "MOONLAB_ERR_STIM", "moonlab_stim_circuit_to_text failed");
        return NULL;
    }
    napi_value out = NULL;
    napi_create_string_utf8(env, txt, NAPI_AUTO_LENGTH, &out);
    moonlab_stim_text_free(txt);
    return out;
}

static napi_value napi_stim_circuit_info(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_stim_wrap_t* w = ml_unwrap_stim(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "numQubits", moonlab_stim_circuit_num_qubits(w->circuit));
    ml_set_prop_u64_num(env, obj, "numMeasurements", moonlab_stim_circuit_num_measurements(w->circuit));
    ml_set_prop_u64_num(env, obj, "numDetectors", moonlab_stim_circuit_num_detectors(w->circuit));
    ml_set_prop_u64_num(env, obj, "numObservables", moonlab_stim_circuit_num_observables(w->circuit));
    ml_set_prop_u64_num(env, obj, "numTicks", moonlab_stim_circuit_num_ticks(w->circuit));
    ml_set_prop_f64(env, obj, "numOps", (double)moonlab_stim_circuit_num_ops(w->circuit));
    return obj;
}

static napi_value napi_stim_circuit_sample_measurements(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 3) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, numShots, seed, numThreads?)");
        return NULL;
    }
    ml_stim_wrap_t* w = ml_unwrap_stim(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    uint32_t shots = 0;
    uint64_t seed = 0;
    int32_t threads = 0;
    if (!ml_get_u32(env, args[1], &shots) || !ml_get_u64(env, args[2], &seed)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, numShots, seed, numThreads?)");
        return NULL;
    }
    if (argc >= 4 && !ml_is_null_or_undefined(env, args[3])) ml_get_i32(env, args[3], &threads);
    size_t nm = moonlab_stim_circuit_num_measurements(w->circuit);
    size_t total = 0;
    if (!ml_mul_size(nm, (size_t)shots, &total)) {
        napi_throw_range_error(env, "MOONLAB_ERR_OOM", "Stim measurement buffer size overflow");
        return NULL;
    }
    uint8_t* out = (uint8_t*)calloc(total + 1u, 1);
    if (!out) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating Stim measurements");
        return NULL;
    }
    long rc = moonlab_stim_circuit_sample_measurements(w->circuit, shots, seed, threads, out);
    if (rc < 0) {
        free(out);
        napi_throw_error(env, "MOONLAB_ERR_STIM", "moonlab_stim_circuit_sample_measurements failed");
        return NULL;
    }
    napi_value res = ml_make_u8_array(env, out, total);
    free(out);
    return res;
}

static napi_value napi_stim_circuit_sample_detectors(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 3) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, numShots, seed, numThreads?)");
        return NULL;
    }
    ml_stim_wrap_t* w = ml_unwrap_stim(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    uint32_t shots = 0;
    uint64_t seed = 0;
    int32_t threads = 0;
    if (!ml_get_u32(env, args[1], &shots) || !ml_get_u64(env, args[2], &seed)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, numShots, seed, numThreads?)");
        return NULL;
    }
    if (argc >= 4 && !ml_is_null_or_undefined(env, args[3])) ml_get_i32(env, args[3], &threads);
    size_t nd = moonlab_stim_circuit_num_detectors(w->circuit);
    size_t no = moonlab_stim_circuit_num_observables(w->circuit);
    size_t det_sz = 0, obs_sz = 0;
    if (!ml_mul_size(nd, (size_t)shots, &det_sz) || !ml_mul_size(no, (size_t)shots, &obs_sz)) {
        napi_throw_range_error(env, "MOONLAB_ERR_OOM", "Stim detector buffer size overflow");
        return NULL;
    }
    uint8_t* det = (uint8_t*)calloc(det_sz + 1u, 1);
    uint8_t* obs = (uint8_t*)calloc(obs_sz + 1u, 1);
    if (!det || !obs) {
        free(det);
        free(obs);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating Stim detectors");
        return NULL;
    }
    long rc = moonlab_stim_circuit_sample_detectors(w->circuit, shots, seed, threads, det, obs);
    if (rc < 0) {
        free(det);
        free(obs);
        napi_throw_error(env, "MOONLAB_ERR_STIM", "moonlab_stim_circuit_sample_detectors failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "detectors", ml_make_u8_array(env, det, det_sz));
    ml_set_prop_val(env, obj, "observables", ml_make_u8_array(env, obs, obs_sz));
    free(det);
    free(obs);
    return obj;
}

/* ---- StimDem Wrapper ---- */
typedef struct {
    moonlab_dem_t* dem;
    ml_handle_guard_t guard;
} ml_dem_wrap_t;

static void ml_dem_finalize(napi_env env, void* data, void* hint) {
    (void)env;
    (void)hint;
    ml_dem_wrap_t* w = (ml_dem_wrap_t*)data;
    if (!w) return;
    if (w->dem && !w->guard.disposed) moonlab_dem_free(w->dem);
    free(w);
}

static ml_dem_wrap_t* ml_unwrap_dem(napi_env env, napi_value v) {
    ml_dem_wrap_t* w = NULL;
    if (napi_unwrap(env, v, (void**)&w) != napi_ok || !w) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", "Invalid StimDem handle");
        return NULL;
    }
    return w;
}

static napi_value napi_stim_dem_parse(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "DEM string required");
        return NULL;
    }
    char* text = ml_get_utf8_alloc(env, args[0], NULL);
    if (!text) return NULL;
    moonlab_stim_error_t err;
    memset(&err, 0, sizeof(err));
    moonlab_dem_t* d = moonlab_dem_parse(text, &err);
    free(text);
    if (!d) {
        napi_throw_error(env, "MOONLAB_ERR_STIM", err.message[0] ? err.message : "Failed to parse DEM");
        return NULL;
    }
    ml_dem_wrap_t* w = (ml_dem_wrap_t*)calloc(1, sizeof(ml_dem_wrap_t));
    if (!w) {
        moonlab_dem_free(d);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating StimDem wrapper");
        return NULL;
    }
    w->dem = d;
    ml_guard_init(&w->guard);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    napi_wrap(env, obj, w, ml_dem_finalize, NULL, NULL);
    return obj;
}

static napi_value napi_stim_dem_dispose(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_dem_wrap_t* w = ml_unwrap_dem(env, args[0]);
    if (!w) return NULL;
    if (!w->guard.disposed) {
        w->guard.disposed = true;
        moonlab_dem_free(w->dem);
        w->dem = NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_stim_dem_to_text(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_dem_wrap_t* w = ml_unwrap_dem(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    char* txt = moonlab_dem_to_text(w->dem);
    if (!txt) {
        napi_throw_error(env, "MOONLAB_ERR_STIM", "moonlab_dem_to_text failed");
        return NULL;
    }
    napi_value out = NULL;
    napi_create_string_utf8(env, txt, NAPI_AUTO_LENGTH, &out);
    moonlab_stim_text_free(txt);
    return out;
}

static napi_value napi_stim_dem_info(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_dem_wrap_t* w = ml_unwrap_dem(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "numDetectors", moonlab_dem_num_detectors(w->dem));
    ml_set_prop_u64_num(env, obj, "numObservables", moonlab_dem_num_observables(w->dem));
    ml_set_prop_u64_num(env, obj, "numEdges", moonlab_dem_num_edges(w->dem));
    ml_set_prop_u64_num(env, obj, "numCorrelations", moonlab_dem_num_correlations(w->dem));
    ml_set_prop_u64_num(env, obj, "numHyperedges", moonlab_dem_num_hyperedges(w->dem));
    ml_set_prop_u64_num(env, obj, "numDetectorless", moonlab_dem_num_detectorless(w->dem));
    return obj;
}

static napi_value napi_stim_dem_edges(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_dem_wrap_t* w = ml_unwrap_dem(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    size_t ne = moonlab_dem_num_edges(w->dem);
    uint32_t* ea = ne > 0 ? (uint32_t*)calloc(ne, sizeof(uint32_t)) : NULL;
    uint32_t* eb = ne > 0 ? (uint32_t*)calloc(ne, sizeof(uint32_t)) : NULL;
    double* ew = ne > 0 ? (double*)calloc(ne, sizeof(double)) : NULL;
    uint64_t* eo = ne > 0 ? (uint64_t*)calloc(ne, sizeof(uint64_t)) : NULL;
    double* ep = ne > 0 ? (double*)calloc(ne, sizeof(double)) : NULL;
    if (ne > 0 && (!ea || !eb || !ew || !eo || !ep)) {
        free(ea); free(eb); free(ew); free(eo); free(ep);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating DEM edges");
        return NULL;
    }
    if (ne > 0) moonlab_dem_edges(w->dem, ea, eb, ew, eo, ep, ne);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "edgeA", ml_make_u32_array(env, ea, ne));
    ml_set_prop_val(env, obj, "edgeB", ml_make_u32_array(env, eb, ne));
    ml_set_prop_val(env, obj, "edgeWeights", ml_make_f64_array(env, ew, ne));
    ml_set_prop_val(env, obj, "edgeObs", ml_make_u64_bigint_array(env, eo, ne));
    ml_set_prop_val(env, obj, "edgeProbs", ml_make_f64_array(env, ep, ne));
    free(ea); free(eb); free(ew); free(eo); free(ep);
    return obj;
}

static napi_value napi_stim_dem_correlations(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_dem_wrap_t* w = ml_unwrap_dem(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    size_t nc = moonlab_dem_num_correlations(w->dem);
    uint32_t* ca = nc > 0 ? (uint32_t*)calloc(nc, sizeof(uint32_t)) : NULL;
    uint32_t* cb = nc > 0 ? (uint32_t*)calloc(nc, sizeof(uint32_t)) : NULL;
    double* cp = nc > 0 ? (double*)calloc(nc, sizeof(double)) : NULL;
    if (nc > 0 && (!ca || !cb || !cp)) {
        free(ca); free(cb); free(cp);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating DEM correlations");
        return NULL;
    }
    if (nc > 0) moonlab_dem_correlations(w->dem, ca, cb, cp, nc);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "corrA", ml_make_u32_array(env, ca, nc));
    ml_set_prop_val(env, obj, "corrB", ml_make_u32_array(env, cb, nc));
    ml_set_prop_val(env, obj, "corrJointP", ml_make_f64_array(env, cp, nc));
    free(ca); free(cb); free(cp);
    return obj;
}

static napi_value napi_stim_dem_make_uf(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_dem_wrap_t* w = ml_unwrap_dem(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    bool correlated = false;
    if (argc >= 2 && !ml_is_null_or_undefined(env, args[1])) ml_get_bool(env, args[1], &correlated);
    moonlab_uf_decoder_t* uf = moonlab_dem_make_uf_decoder(w->dem, correlated ? 1 : 0);
    if (!uf) {
        napi_throw_error(env, "MOONLAB_ERR_STIM", "moonlab_dem_make_uf_decoder failed");
        return NULL;
    }
    return ml_create_uf_handle(env, uf, moonlab_dem_num_detectors(w->dem), moonlab_dem_num_observables(w->dem));
}

/* ---- Pauli Frame Batch Sampler ---- */
static bool pf_op_is_2q(uint32_t kind) {
    return kind == PF_OP_CNOT || kind == PF_OP_CZ || kind == PF_OP_SWAP ||
           kind == PF_OP_DEPOLARIZE2 || kind == PF_OP_PAULI_CHANNEL_2;
}

static bool pf_op_has_prob(uint32_t kind) {
    return kind == PF_OP_X_ERROR || kind == PF_OP_Z_ERROR || kind == PF_OP_Y_ERROR ||
           kind == PF_OP_DEPOLARIZE1 || kind == PF_OP_DEPOLARIZE2 ||
           kind == PF_OP_MEASURE_NOISY;
}

static bool extract_pf_ops(napi_env env, napi_value arr_val, uint32_t nq,
                           pf_circuit_op_t** out_ops, size_t* out_count) {
    bool is_arr = false;
    if (napi_is_array(env, arr_val, &is_arr) != napi_ok || !is_arr) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "ops must be an Array");
        return false;
    }
    uint32_t len = 0;
    if (napi_get_array_length(env, arr_val, &len) != napi_ok) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Failed to read ops length");
        return false;
    }
    if (len == 0) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "ops must not be empty");
        return false;
    }
    pf_circuit_op_t* ops = (pf_circuit_op_t*)calloc(len, sizeof(pf_circuit_op_t));
    if (!ops) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating Pauli frame ops");
        return false;
    }
    for (uint32_t i = 0; i < len; ++i) {
        napi_value item = NULL, prop = NULL;
        napi_valuetype item_t = napi_undefined;
        bool is_item_arr = false;
        if (napi_get_element(env, arr_val, i, &item) != napi_ok ||
            napi_typeof(env, item, &item_t) != napi_ok || item_t != napi_object ||
            (napi_is_array(env, item, &is_item_arr) == napi_ok && is_item_arr)) {
            free(ops);
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Each PauliFrameOp must be an object");
            return false;
        }
        uint32_t kind = 0, q0 = 0, q1 = 0;
        double p = 0.0;
        if (napi_get_named_property(env, item, "kind", &prop) != napi_ok || !ml_get_u32(env, prop, &kind)) {
            free(ops);
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "PauliFrameOp.kind must be a uint32");
            return false;
        }
        if (kind > PF_OP_PAULI_CHANNEL_2) {
            free(ops);
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "PauliFrameOp.kind out of range");
            return false;
        }
        if (napi_get_named_property(env, item, "q0", &prop) != napi_ok || !ml_get_u32(env, prop, &q0)) {
            free(ops);
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "PauliFrameOp.q0 must be a uint32");
            return false;
        }
        if (q0 >= nq) {
            free(ops);
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "PauliFrameOp.q0 out of bounds (< numQubits)");
            return false;
        }
        if (pf_op_is_2q(kind)) {
            if (napi_get_named_property(env, item, "q1", &prop) != napi_ok ||
                ml_is_null_or_undefined(env, prop) || !ml_get_u32(env, prop, &q1)) {
                free(ops);
                napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Two-qubit PauliFrameOp requires uint32 q1");
                return false;
            }
            if (q1 >= nq) {
                free(ops);
                napi_throw_range_error(env, "MOONLAB_ERR_ARG", "PauliFrameOp.q1 out of bounds (< numQubits)");
                return false;
            }
            if (q0 == q1) {
                free(ops);
                napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Two-qubit PauliFrameOp requires q0 != q1");
                return false;
            }
        } else if (napi_get_named_property(env, item, "q1", &prop) == napi_ok &&
                   !ml_is_null_or_undefined(env, prop)) {
            if (!ml_get_u32(env, prop, &q1)) {
                free(ops);
                napi_throw_type_error(env, "MOONLAB_ERR_ARG", "PauliFrameOp.q1 must be a uint32");
                return false;
            }
        }
        if (napi_get_named_property(env, item, "p", &prop) == napi_ok &&
            !ml_is_null_or_undefined(env, prop)) {
            if (!ml_get_f64(env, prop, &p)) {
                free(ops);
                napi_throw_type_error(env, "MOONLAB_ERR_ARG", "PauliFrameOp.p must be a number");
                return false;
            }
        }
        if (pf_op_has_prob(kind)) {
            if (isnan(p) || p < 0.0 || p > 1.0) {
                free(ops);
                napi_throw_range_error(env, "MOONLAB_ERR_ARG", "PauliFrameOp probability p must satisfy 0 <= p <= 1");
                return false;
            }
        } else if (kind == PF_OP_PAULI_CHANNEL_1 || kind == PF_OP_PAULI_CHANNEL_2) {
            if (isnan(p) || !isfinite(p) || p < 0.0) {
                free(ops);
                napi_throw_range_error(env, "MOONLAB_ERR_ARG", "PauliFrameOp channel base index p must be finite and >= 0");
                return false;
            }
        }
        ops[i].kind = (uint8_t)kind;
        ops[i].q0 = q0;
        ops[i].q1 = q1;
        ops[i].p = p;
    }
    *out_ops = ops;
    *out_count = len;
    return true;
}

static napi_value napi_pauli_frame_sample_circuit(napi_env env, napi_callback_info info) {
    size_t argc = 6;
    napi_value args[6];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t nq = 0, shots = 0;
    uint64_t seed = 0;
    int32_t threads = 0;
    double* chan_args = NULL;
    size_t chan_len = 0;
    if (argc < 5 || !ml_get_u32(env, args[0], &nq) || !ml_get_u32(env, args[3], &shots) ||
        !ml_get_u64(env, args[4], &seed)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid pauliFrameSampleCircuit args");
        return NULL;
    }
    if (nq < 1 || shots < 1) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "numQubits and numShots must be >= 1");
        return NULL;
    }
    if (!ml_is_null_or_undefined(env, args[2])) {
        if (!ml_get_typedarray_bytes(env, args[2], napi_float64_array, (void**)&chan_args, &chan_len)) {
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "chanArgs must be Float64Array");
            return NULL;
        }
    }
    if (argc >= 6 && !ml_is_null_or_undefined(env, args[5])) ml_get_i32(env, args[5], &threads);

    size_t n_ops = 0;
    pf_circuit_op_t* ops = NULL;
    if (!extract_pf_ops(env, args[1], nq, &ops, &n_ops)) return NULL;

    size_t nm = pauli_frame_circuit_num_measurements(ops, n_ops);
    size_t out_sz = 0;
    if (!ml_mul_size(nm, (size_t)shots, &out_sz)) {
        free(ops);
        napi_throw_range_error(env, "MOONLAB_ERR_OOM", "Pauli frame output buffer overflow");
        return NULL;
    }
    uint8_t* out = (uint8_t*)calloc(out_sz + 1u, 1);
    if (!out) {
        free(ops);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating Pauli frame output");
        return NULL;
    }
    long rc = pauli_frame_batch_sample_circuit_ex(nq, ops, n_ops, chan_args, chan_len, shots, seed, threads, out);
    free(ops);
    if (rc < 0) {
        free(out);
        napi_throw_error(env, "MOONLAB_ERR_K4", "pauli_frame_batch_sample_circuit_ex failed");
        return NULL;
    }
    napi_value res = ml_make_u8_array(env, out, out_sz);
    free(out);
    return res;
}

static napi_value napi_pauli_frame_sample_detectors(napi_env env, napi_callback_info info) {
    size_t argc = 8;
    napi_value args[8];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t nq = 0, shots = 0;
    uint64_t seed = 0;
    int32_t threads = 0;
    double* chan_args = NULL;
    size_t chan_len = 0;
    uint32_t* det_off_u32 = NULL;
    uint32_t* det_idx = NULL;
    size_t off_len = 0, idx_len = 0;
    if (argc < 7 || !ml_get_u32(env, args[0], &nq) ||
        !ml_get_typedarray_bytes(env, args[3], napi_uint32_array, (void**)&det_off_u32, &off_len) ||
        !ml_get_typedarray_bytes(env, args[4], napi_uint32_array, (void**)&det_idx, &idx_len) ||
        !ml_get_u32(env, args[5], &shots) || !ml_get_u64(env, args[6], &seed) || off_len < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid pauliFrameSampleDetectors args");
        return NULL;
    }
    if (nq < 1 || shots < 1 || off_len < 2) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "numQubits >= 1, numShots >= 1, and at least 1 detector required");
        return NULL;
    }
    if (det_off_u32[0] > idx_len) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Invalid detector CSR detOffsets[0] > detIndices.length");
        return NULL;
    }
    for (size_t i = 1; i < off_len; ++i) {
        if (det_off_u32[i] < det_off_u32[i - 1] || det_off_u32[i] > idx_len) {
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Invalid or non-monotonic detector CSR detOffsets");
            return NULL;
        }
    }
    if (!ml_is_null_or_undefined(env, args[2])) {
        if (!ml_get_typedarray_bytes(env, args[2], napi_float64_array, (void**)&chan_args, &chan_len)) {
            napi_throw_type_error(env, "MOONLAB_ERR_ARG", "chanArgs must be Float64Array");
            return NULL;
        }
    }
    if (argc >= 8 && !ml_is_null_or_undefined(env, args[7])) ml_get_i32(env, args[7], &threads);

    size_t n_ops = 0;
    pf_circuit_op_t* ops = NULL;
    if (!extract_pf_ops(env, args[1], nq, &ops, &n_ops)) return NULL;

    size_t ndet = off_len - 1;
    size_t out_sz = 0;
    if (!ml_mul_size(ndet, (size_t)shots, &out_sz)) {
        free(ops);
        napi_throw_range_error(env, "MOONLAB_ERR_OOM", "Detector output buffer overflow");
        return NULL;
    }
    size_t* det_off = (size_t*)malloc(off_len * sizeof(size_t));
    uint8_t* out = (uint8_t*)calloc(out_sz + 1u, 1);
    if (!det_off || !out) {
        free(det_off);
        free(out);
        free(ops);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating Pauli frame detector buffers");
        return NULL;
    }
    for (size_t i = 0; i < off_len; ++i) det_off[i] = (size_t)det_off_u32[i];

    long rc = pauli_frame_batch_sample_detectors_ex(
        nq, ops, n_ops, chan_args, chan_len, det_off, det_idx, ndet, shots, seed, threads, out);
    free(det_off);
    free(ops);
    if (rc < 0) {
        free(out);
        napi_throw_error(env, "MOONLAB_ERR_K4", "pauli_frame_batch_sample_detectors_ex failed");
        return NULL;
    }
    napi_value res = ml_make_u8_array(env, out, out_sz);
    free(out);
    return res;
}

static napi_value napi_pauli_frame_simd_info(napi_env env, napi_callback_info info) {
    (void)info;
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_str(env, obj, "backend", pauli_frame_simd_backend());
    ml_set_prop_i32(env, obj, "lanes", pauli_frame_simd_lanes());
    return obj;
}

void ml_init_k4(napi_env env, napi_value exports) {
    napi_property_descriptor desc[] = {
        { "parityFromDense", NULL, napi_parity_from_dense, NULL, NULL, NULL, napi_default, NULL },
        { "paritySteane713", NULL, napi_parity_steane, NULL, NULL, NULL, napi_default, NULL },
        { "parityBivariateBicycle72126", NULL, napi_parity_bb72, NULL, NULL, NULL, napi_default, NULL },
        { "parityDispose", NULL, napi_parity_dispose, NULL, NULL, NULL, napi_default, NULL },
        { "parityInfo", NULL, napi_parity_info, NULL, NULL, NULL, napi_default, NULL },
        { "paritySyndrome", NULL, napi_parity_syndrome, NULL, NULL, NULL, napi_default, NULL },
        { "qldpcDecode", NULL, napi_qldpc_decode, NULL, NULL, NULL, napi_default, NULL },
        { "qldpcDecodeErasure", NULL, napi_qldpc_decode_erasure, NULL, NULL, NULL, napi_default, NULL },
        { "magicStateCultivationEstimate", NULL, napi_magic_state_cultivation, NULL, NULL, NULL, napi_default, NULL },
        { "mwpmNew", NULL, napi_mwpm_new, NULL, NULL, NULL, napi_default, NULL },
        { "mwpmDispose", NULL, napi_mwpm_dispose, NULL, NULL, NULL, napi_default, NULL },
        { "mwpmSetWeightMode", NULL, napi_mwpm_set_weight_mode, NULL, NULL, NULL, napi_default, NULL },
        { "mwpmInfo", NULL, napi_mwpm_info, NULL, NULL, NULL, napi_default, NULL },
        { "mwpmDecodeBatch", NULL, napi_mwpm_decode_batch, NULL, NULL, NULL, napi_default, NULL },
        { "ufNew", NULL, napi_uf_new, NULL, NULL, NULL, napi_default, NULL },
        { "ufDispose", NULL, napi_uf_dispose, NULL, NULL, NULL, napi_default, NULL },
        { "ufDecodeBatch", NULL, napi_uf_decode_batch, NULL, NULL, NULL, napi_default, NULL },
        { "ufNumEdges", NULL, napi_uf_num_edges, NULL, NULL, NULL, napi_default, NULL },
        { "stimCircuitParse", NULL, napi_stim_circuit_parse, NULL, NULL, NULL, napi_default, NULL },
        { "stimCircuitDispose", NULL, napi_stim_circuit_dispose, NULL, NULL, NULL, napi_default, NULL },
        { "stimCircuitToText", NULL, napi_stim_circuit_to_text, NULL, NULL, NULL, napi_default, NULL },
        { "stimCircuitInfo", NULL, napi_stim_circuit_info, NULL, NULL, NULL, napi_default, NULL },
        { "stimCircuitSampleMeasurements", NULL, napi_stim_circuit_sample_measurements, NULL, NULL, NULL, napi_default, NULL },
        { "stimCircuitSampleDetectors", NULL, napi_stim_circuit_sample_detectors, NULL, NULL, NULL, napi_default, NULL },
        { "stimDemParse", NULL, napi_stim_dem_parse, NULL, NULL, NULL, napi_default, NULL },
        { "stimDemDispose", NULL, napi_stim_dem_dispose, NULL, NULL, NULL, napi_default, NULL },
        { "stimDemToText", NULL, napi_stim_dem_to_text, NULL, NULL, NULL, napi_default, NULL },
        { "stimDemInfo", NULL, napi_stim_dem_info, NULL, NULL, NULL, napi_default, NULL },
        { "stimDemEdges", NULL, napi_stim_dem_edges, NULL, NULL, NULL, napi_default, NULL },
        { "stimDemCorrelations", NULL, napi_stim_dem_correlations, NULL, NULL, NULL, napi_default, NULL },
        { "stimDemMakeUfDecoder", NULL, napi_stim_dem_make_uf, NULL, NULL, NULL, napi_default, NULL },
        { "pauliFrameSampleCircuit", NULL, napi_pauli_frame_sample_circuit, NULL, NULL, NULL, napi_default, NULL },
        { "pauliFrameSampleDetectors", NULL, napi_pauli_frame_sample_detectors, NULL, NULL, NULL, napi_default, NULL },
        { "pauliFrameSimdInfo", NULL, napi_pauli_frame_simd_info, NULL, NULL, NULL, napi_default, NULL },
    };
    napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
}
