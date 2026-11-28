#include "napi_helpers.h"
#include "handle_lock.h"
#include "algorithms/tensor_network/tn_frontier.h"

typedef struct ml_ipeps_wrap {
    moonlab_ipeps_t* ipeps;
    ml_handle_guard_t guard;
} ml_ipeps_wrap_t;

static void ml_ipeps_finalize(napi_env env, void* data, void* hint) {
    (void)env;
    (void)hint;
    ml_ipeps_wrap_t* w = (ml_ipeps_wrap_t*)data;
    if (!w) return;
    if (w->ipeps && !w->guard.disposed) {
        moonlab_ipeps_free(w->ipeps);
        w->ipeps = NULL;
    }
    free(w);
}

static ml_ipeps_wrap_t* ml_unwrap_ipeps(napi_env env, napi_value v) {
    ml_ipeps_wrap_t* w = NULL;
    if (napi_unwrap(env, v, (void**)&w) != napi_ok || !w) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", "Invalid Ipeps handle");
        return NULL;
    }
    return w;
}

typedef struct ml_qtci_wrap {
    moonlab_qtci_t* qtci;
    ml_handle_guard_t guard;
} ml_qtci_wrap_t;

static void ml_qtci_finalize(napi_env env, void* data, void* hint) {
    (void)env;
    (void)hint;
    ml_qtci_wrap_t* w = (ml_qtci_wrap_t*)data;
    if (!w) return;
    if (w->qtci && !w->guard.disposed) {
        moonlab_qtci_free(w->qtci);
        w->qtci = NULL;
    }
    free(w);
}

static ml_qtci_wrap_t* ml_unwrap_qtci(napi_env env, napi_value v) {
    ml_qtci_wrap_t* w = NULL;
    if (napi_unwrap(env, v, (void**)&w) != napi_ok || !w) {
        napi_throw_error(env, "MOONLAB_ERR_ARG", "Invalid Qtci handle");
        return NULL;
    }
    return w;
}

/* 1. Hypergraph Contraction Planner */
static napi_value napi_tn_plan_contraction(napi_env env, napi_callback_info info) {
    size_t argc = 6;
    napi_value args[6];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));

    uint32_t* index_dims = NULL;
    uint32_t* tensor_ranks = NULL;
    uint32_t* tensor_indices_flat = NULL;
    uint32_t* output_indices = NULL;
    size_t n_indices = 0, n_tensors = 0, flat_len = 0, out_rank = 0;
    uint64_t mem_limit = 0, seed = 0;

    if (argc < 6 ||
        !ml_get_typedarray_bytes(env, args[0], napi_uint32_array, (void**)&index_dims, &n_indices) ||
        !ml_get_typedarray_bytes(env, args[1], napi_uint32_array, (void**)&tensor_ranks, &n_tensors) ||
        !ml_get_typedarray_bytes(env, args[2], napi_uint32_array, (void**)&tensor_indices_flat, &flat_len) ||
        !ml_get_typedarray_bytes(env, args[3], napi_uint32_array, (void**)&output_indices, &out_rank) ||
        !ml_get_u64(env, args[4], &mem_limit) || !ml_get_u64(env, args[5], &seed)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid tnPlanContraction arguments");
        return NULL;
    }

    if (n_tensors < 2 || n_tensors > MOONLAB_TN_MAX_TENSORS ||
        n_indices == 0 || n_indices > MOONLAB_TN_MAX_INDICES ||
        out_rank > MOONLAB_TN_MAX_RANK) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Hypergraph dimensions exceed bounds (require 2 <= numTensors <= 256, 1 <= numIndices <= 512, outputRank <= 16)");
        return NULL;
    }

    moonlab_tn_hypergraph_t hg;
    memset(&hg, 0, sizeof(hg));
    hg.num_tensors = n_tensors;
    hg.num_indices = n_indices;
    hg.output_rank = out_rank;
    for (size_t i = 0; i < n_indices; ++i) hg.index_dims[i] = index_dims[i];

    uint64_t out_seen[8] = {0};
    for (size_t i = 0; i < out_rank; ++i) {
        uint32_t oidx = output_indices[i];
        if ((size_t)oidx >= n_indices) {
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "outputIndices element out of bounds");
            return NULL;
        }
        uint64_t bit = UINT64_C(1) << (oidx & 63u);
        if (out_seen[oidx >> 6] & bit) {
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "outputIndices must not contain duplicates");
            return NULL;
        }
        out_seen[oidx >> 6] |= bit;
        hg.output_indices[i] = oidx;
    }

    size_t off = 0;
    for (size_t t = 0; t < n_tensors; ++t) {
        if (tensor_ranks[t] > MOONLAB_TN_MAX_RANK || (size_t)tensor_ranks[t] > flat_len - off) {
            napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Invalid tensor rank or flat index buffer");
            return NULL;
        }
        hg.tensor_ranks[t] = tensor_ranks[t];
        for (size_t r = 0; r < tensor_ranks[t]; ++r) {
            uint32_t tidx = tensor_indices_flat[off++];
            if ((size_t)tidx >= n_indices) {
                napi_throw_range_error(env, "MOONLAB_ERR_ARG", "Tensor index out of bounds");
                return NULL;
            }
            hg.tensor_indices[t][r] = tidx;
        }
    }

    moonlab_tn_plan_t plan;
    memset(&plan, 0, sizeof(plan));
    if (moonlab_tn_plan_contraction(&hg, (size_t)mem_limit, seed, &plan) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K2", "moonlab_tn_plan_contraction failed");
        return NULL;
    }

    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "numSteps", plan.num_steps);
    ml_set_prop_u64_num(env, obj, "numSliced", plan.num_sliced);
    ml_set_prop_f64(env, obj, "sliceFactor", plan.slice_factor);
    ml_set_prop_f64(env, obj, "totalFlops", plan.total_flops);
    ml_set_prop_f64(env, obj, "naiveLinearFlops", plan.naive_linear_flops);
    ml_set_prop_u64_num(env, obj, "peakElements", plan.peak_elements);
    ml_set_prop_u64_num(env, obj, "peakBytes", plan.peak_bytes);

    napi_value steps_arr = NULL;
    napi_create_array_with_length(env, plan.num_steps, &steps_arr);
    for (size_t i = 0; i < plan.num_steps; ++i) {
        napi_value st = NULL;
        napi_create_object(env, &st);
        ml_set_prop_u64_num(env, st, "a", plan.steps[i].a);
        ml_set_prop_u64_num(env, st, "b", plan.steps[i].b);
        ml_set_prop_f64(env, st, "stepFlops", plan.steps[i].step_flops);
        ml_set_prop_u64_num(env, st, "resultElements", plan.steps[i].result_elements);
        napi_set_element(env, steps_arr, (uint32_t)i, st);
    }
    ml_set_prop_val(env, obj, "steps", steps_arr);

    uint32_t* sliced = plan.num_sliced > 0 ? (uint32_t*)malloc(plan.num_sliced * sizeof(uint32_t)) : NULL;
    if (plan.num_sliced > 0 && !sliced) {
        moonlab_tn_plan_free(&plan);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating slicedIndices");
        return NULL;
    }
    for (size_t i = 0; i < plan.num_sliced; ++i) sliced[i] = (uint32_t)plan.sliced_indices[i];
    ml_set_prop_val(env, obj, "slicedIndices", ml_make_u32_array(env, sliced, plan.num_sliced));
    free(sliced);

    moonlab_tn_plan_free(&plan);
    return obj;
}

/* 2. MPDO Positive Truncation */
static napi_value napi_mpdo_truncate_positive(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t dim = 0, kraus_rank = 0, target_rank = 0;
    double* m_in = NULL;
    size_t m_len = 0;
    size_t dk = 0, dk2 = 0, d2 = 0;
    if (argc < 4 || !ml_get_u32(env, args[0], &dim) || !ml_get_u32(env, args[1], &kraus_rank) ||
        !ml_get_typedarray_bytes(env, args[2], napi_float64_array, (void**)&m_in, &m_len) ||
        !ml_get_u32(env, args[3], &target_rank) || dim < 1 || kraus_rank < 1 ||
        !ml_mul_size((size_t)dim, (size_t)kraus_rank, &dk) || !ml_mul_size(dk, 2u, &dk2) ||
        !ml_mul_size((size_t)dim, (size_t)dim, &d2) || m_len < dk2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (dim, krausRank, mInFloat64, targetRank)");
        return NULL;
    }
    double _Complex* rho_out = (double _Complex*)calloc(d2, sizeof(double _Complex));
    if (!rho_out) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating MPDO rhoOut");
        return NULL;
    }
    moonlab_mpdo_trunc_result_t info_res;
    memset(&info_res, 0, sizeof(info_res));
    if (moonlab_mpdo_truncate_positive(dim, kraus_rank, (const double _Complex*)m_in, target_rank, rho_out, &info_res) != 0) {
        free(rho_out);
        napi_throw_error(env, "MOONLAB_ERR_K2", "moonlab_mpdo_truncate_positive failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_val(env, obj, "rhoOut", ml_make_f64_array(env, (const double*)rho_out, d2 * 2u));
    ml_set_prop_u64_num(env, obj, "keptRank", info_res.kept_rank);
    ml_set_prop_f64(env, obj, "traceNormError", info_res.trace_norm_error);
    ml_set_prop_f64(env, obj, "minEigenvalue", info_res.min_eigenvalue);
    ml_set_prop_f64(env, obj, "traceValue", info_res.trace_value);
    free(rho_out);
    return obj;
}

/* 3. iPEPS + CTMRG */
static napi_value napi_ipeps_create(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t D = 0, chi = 0;
    if (argc < 2 || !ml_get_u32(env, args[0], &D) || !ml_get_u32(env, args[1], &chi) || D < 1 || chi < 1) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "D and chi must be >= 1");
        return NULL;
    }
    moonlab_ipeps_t* p = moonlab_ipeps_create(D, chi);
    if (!p) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "moonlab_ipeps_create failed");
        return NULL;
    }
    ml_ipeps_wrap_t* w = (ml_ipeps_wrap_t*)calloc(1, sizeof(ml_ipeps_wrap_t));
    if (!w) {
        moonlab_ipeps_free(p);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating Ipeps wrapper");
        return NULL;
    }
    w->ipeps = p;
    ml_guard_init(&w->guard);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    napi_wrap(env, obj, w, ml_ipeps_finalize, NULL, NULL);
    return obj;
}

static napi_value napi_ipeps_dispose(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_ipeps_wrap_t* w = ml_unwrap_ipeps(env, args[0]);
    if (!w) return NULL;
    if (!w->guard.disposed) {
        if (!ml_guard_check_sync_write(env, &w->guard)) return NULL;
        w->guard.disposed = true;
        moonlab_ipeps_free(w->ipeps);
        w->ipeps = NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_ipeps_set_product(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, theta)");
        return NULL;
    }
    ml_ipeps_wrap_t* w = ml_unwrap_ipeps(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;
    double theta = 0.0;
    if (!ml_get_f64(env, args[1], &theta)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "theta required");
        return NULL;
    }
    moonlab_ipeps_set_product(w->ipeps, theta);
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_ipeps_simple_update_tfim(napi_env env, napi_callback_info info) {
    size_t argc = 5;
    napi_value args[5];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 5) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, J, h, tau, steps)");
        return NULL;
    }
    ml_ipeps_wrap_t* w = ml_unwrap_ipeps(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;
    double J = 0.0, h = 0.0, tau = 0.0;
    uint32_t steps = 0;
    if (!ml_get_f64(env, args[1], &J) || !ml_get_f64(env, args[2], &h) ||
        !ml_get_f64(env, args[3], &tau) || !ml_get_u32(env, args[4], &steps)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, J, h, tau, steps)");
        return NULL;
    }
    if (moonlab_ipeps_simple_update_tfim(w->ipeps, J, h, tau, steps) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K2", "moonlab_ipeps_simple_update_tfim failed");
        return NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_ipeps_ctmrg_expect(napi_env env, napi_callback_info info) {
    size_t argc = 4;
    napi_value args[4];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 4) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, J, h, ctmrgIters)");
        return NULL;
    }
    ml_ipeps_wrap_t* w = ml_unwrap_ipeps(env, args[0]);
    if (!w || !ml_guard_check_sync_write(env, &w->guard)) return NULL;
    double J = 0.0, h = 0.0;
    uint32_t iters = 0;
    if (!ml_get_f64(env, args[1], &J) || !ml_get_f64(env, args[2], &h) ||
        !ml_get_u32(env, args[3], &iters)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, J, h, ctmrgIters)");
        return NULL;
    }
    double mz = 0.0, mx = 0.0, en = 0.0;
    if (moonlab_ipeps_ctmrg_expect(w->ipeps, J, h, iters, &mz, &mx, &en) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K2", "moonlab_ipeps_ctmrg_expect failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "magZ", mz);
    ml_set_prop_f64(env, obj, "magX", mx);
    ml_set_prop_f64(env, obj, "energyPerSite", en);
    return obj;
}

/* 4. QTCI */
typedef struct {
    napi_env env;
    napi_value fn;
    bool failed;
} qtci_cb_ctx_t;

static double qtci_js_trampoline(double x, void* user) {
    qtci_cb_ctx_t* ctx = (qtci_cb_ctx_t*)user;
    if (ctx->failed) return 0.0;
    napi_value undef = NULL, arg = NULL, res = NULL;
    napi_get_undefined(ctx->env, &undef);
    napi_create_double(ctx->env, x, &arg);
    if (napi_call_function(ctx->env, undef, ctx->fn, 1, &arg, &res) != napi_ok) {
        ctx->failed = true;
        return 0.0;
    }
    double val = 0.0;
    if (!ml_get_f64(ctx->env, res, &val)) {
        ctx->failed = true;
        ml_throw_type_if_none(ctx->env, "MOONLAB_ERR_ARG", "QTCI callback must return a number");
        return 0.0;
    }
    return val;
}

static napi_value napi_qtci_build(napi_env env, napi_callback_info info) {
    size_t argc = 6;
    napi_value args[6];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    napi_valuetype ft = napi_undefined;
    double x_min = 0.0, x_max = 1.0, tol = 1e-8;
    uint32_t num_bits = 0, max_bond = 0;
    if (argc < 6 || napi_typeof(env, args[0], &ft) != napi_ok || ft != napi_function ||
        !ml_get_f64(env, args[1], &x_min) || !ml_get_f64(env, args[2], &x_max) ||
        !ml_get_u32(env, args[3], &num_bits) || !ml_get_u32(env, args[4], &max_bond) ||
        !ml_get_f64(env, args[5], &tol)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (fn, xMin, xMax, numBits, maxBondDim, tol)");
        return NULL;
    }
    qtci_cb_ctx_t ctx = { env, args[0], false };
    moonlab_qtci_t* q = moonlab_qtci_build(qtci_js_trampoline, &ctx, x_min, x_max, num_bits, max_bond, tol);
    if (ctx.failed) {
        if (q) moonlab_qtci_free(q);
        ml_throw_type_if_none(env, "MOONLAB_ERR_K2", "QTCI callback failed");
        return NULL;
    }
    if (!q) {
        napi_throw_error(env, "MOONLAB_ERR_K2", "moonlab_qtci_build failed");
        return NULL;
    }
    ml_qtci_wrap_t* w = (ml_qtci_wrap_t*)calloc(1, sizeof(ml_qtci_wrap_t));
    if (!w) {
        moonlab_qtci_free(q);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating Qtci wrapper");
        return NULL;
    }
    w->qtci = q;
    ml_guard_init(&w->guard);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    napi_wrap(env, obj, w, ml_qtci_finalize, NULL, NULL);
    return obj;
}

static napi_value napi_qtci_dispose(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_qtci_wrap_t* w = ml_unwrap_qtci(env, args[0]);
    if (!w) return NULL;
    if (!w->guard.disposed) {
        if (!ml_guard_check_sync_write(env, &w->guard)) return NULL;
        w->guard.disposed = true;
        moonlab_qtci_free(w->qtci);
        w->qtci = NULL;
    }
    napi_value undef = NULL;
    napi_get_undefined(env, &undef);
    return undef;
}

static napi_value napi_qtci_eval_index(napi_env env, napi_callback_info info) {
    size_t argc = 2;
    napi_value args[2];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (handle, idx)");
        return NULL;
    }
    ml_qtci_wrap_t* w = ml_unwrap_qtci(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    uint64_t idx = 0;
    if (!ml_get_u64(env, args[1], &idx)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "idx required");
        return NULL;
    }
    napi_value out = NULL;
    napi_create_double(env, moonlab_qtci_eval_index(w->qtci, idx), &out);
    return out;
}

static napi_value napi_qtci_integrate(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_qtci_wrap_t* w = ml_unwrap_qtci(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    napi_value out = NULL;
    napi_create_double(env, moonlab_qtci_integrate(w->qtci), &out);
    return out;
}

static napi_value napi_qtci_info(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    if (argc < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Handle required");
        return NULL;
    }
    ml_qtci_wrap_t* w = ml_unwrap_qtci(env, args[0]);
    if (!w || !ml_guard_check_sync_read(env, &w->guard)) return NULL;
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u64_num(env, obj, "numBits", w->qtci->num_bits);
    ml_set_prop_f64(env, obj, "xMin", w->qtci->x_min);
    ml_set_prop_f64(env, obj, "xMax", w->qtci->x_max);
    ml_set_prop_u64_num(env, obj, "evalCount", w->qtci->eval_count);
    ml_set_prop_f64(env, obj, "maxPivotErr", w->qtci->max_pivot_err);
    uint32_t* ranks = (uint32_t*)malloc((w->qtci->num_bits + 1) * sizeof(uint32_t));
    if (!ranks) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating QTCI ranks");
        return NULL;
    }
    for (size_t i = 0; i <= w->qtci->num_bits; ++i) ranks[i] = (uint32_t)w->qtci->ranks[i];
    ml_set_prop_val(env, obj, "ranks", ml_make_u32_array(env, ranks, w->qtci->num_bits + 1));
    free(ranks);
    return obj;
}

void ml_init_k2(napi_env env, napi_value exports) {
    napi_property_descriptor desc[] = {
        { "tnPlanContraction", NULL, napi_tn_plan_contraction, NULL, NULL, NULL, napi_default, NULL },
        { "mpdoTruncatePositive", NULL, napi_mpdo_truncate_positive, NULL, NULL, NULL, napi_default, NULL },
        { "ipepsCreate", NULL, napi_ipeps_create, NULL, NULL, NULL, napi_default, NULL },
        { "ipepsDispose", NULL, napi_ipeps_dispose, NULL, NULL, NULL, napi_default, NULL },
        { "ipepsSetProduct", NULL, napi_ipeps_set_product, NULL, NULL, NULL, napi_default, NULL },
        { "ipepsSimpleUpdateTfim", NULL, napi_ipeps_simple_update_tfim, NULL, NULL, NULL, napi_default, NULL },
        { "ipepsCtmrgExpect", NULL, napi_ipeps_ctmrg_expect, NULL, NULL, NULL, napi_default, NULL },
        { "qtciBuild", NULL, napi_qtci_build, NULL, NULL, NULL, napi_default, NULL },
        { "qtciDispose", NULL, napi_qtci_dispose, NULL, NULL, NULL, napi_default, NULL },
        { "qtciEvalIndex", NULL, napi_qtci_eval_index, NULL, NULL, NULL, napi_default, NULL },
        { "qtciIntegrate", NULL, napi_qtci_integrate, NULL, NULL, NULL, napi_default, NULL },
        { "qtciInfo", NULL, napi_qtci_info, NULL, NULL, NULL, napi_default, NULL },
    };
    napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
}
