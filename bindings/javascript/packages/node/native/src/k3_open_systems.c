#include "napi_helpers.h"
#include "algorithms/dynamics/open_systems.h"

static bool extract_complex_op_array(
    napi_env env, napi_value arr_val, size_t expected_elems,
    const double _Complex*** out_ptrs, size_t* out_count
) {
    bool is_arr = false;
    if (napi_is_array(env, arr_val, &is_arr) != napi_ok || !is_arr) return false;
    uint32_t count = 0;
    napi_get_array_length(env, arr_val, &count);
    const double _Complex** ptrs = count > 0
        ? (const double _Complex**)calloc(count, sizeof(double _Complex*))
        : NULL;
    if (count > 0 && !ptrs) {
        ml_throw_err_if_none(env, "MOONLAB_ERR_OOM", "Out of memory allocating operator array");
        return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
        napi_value elem = NULL;
        napi_get_element(env, arr_val, i, &elem);
        void* data = NULL;
        size_t len = 0;
        if (!ml_get_typedarray_bytes(env, elem, napi_float64_array, &data, &len) || len < expected_elems * 2u) {
            free(ptrs);
            return false;
        }
        ptrs[i] = (const double _Complex*)data;
    }
    *out_ptrs = ptrs;
    *out_count = count;
    return true;
}

static napi_value napi_lindblad_evolve(napi_env env, napi_callback_info info) {
    size_t argc = 6;
    napi_value args[6];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t dim = 0, num_steps = 0;
    double* H = NULL;
    double* rho_init = NULL;
    size_t h_len = 0, rho_len = 0;
    double dt = 0.0;
    size_t d2 = 0, mat2 = 0;
    if (argc < 6 || !ml_get_u32(env, args[0], &dim) ||
        !ml_get_typedarray_bytes(env, args[1], napi_float64_array, (void**)&H, &h_len) ||
        !ml_get_typedarray_bytes(env, args[3], napi_float64_array, (void**)&rho_init, &rho_len) ||
        !ml_get_f64(env, args[4], &dt) || !ml_get_u32(env, args[5], &num_steps) ||
        dim < 1 || !ml_mul_size((size_t)dim, (size_t)dim, &d2) || !ml_mul_size(d2, 2u, &mat2) ||
        h_len < mat2 || rho_len < mat2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid lindbladEvolve arguments");
        return NULL;
    }
    const double _Complex** c_ops = NULL;
    size_t n_cops = 0;
    if (!extract_complex_op_array(env, args[2], d2, &c_ops, &n_cops)) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "collapseOps must be Array<Float64Array>");
        return NULL;
    }
    double _Complex* rho_out = (double _Complex*)calloc(d2, sizeof(double _Complex));
    if (!rho_out) {
        free(c_ops);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating Lindblad rhoOut");
        return NULL;
    }
    int rc = moonlab_lindblad_evolve(
        dim, (const double _Complex*)H, c_ops, n_cops,
        (const double _Complex*)rho_init, dt, num_steps, rho_out);
    free(c_ops);
    if (rc != 0) {
        free(rho_out);
        napi_throw_error(env, "MOONLAB_ERR_K3", "moonlab_lindblad_evolve failed");
        return NULL;
    }
    napi_value out = ml_make_f64_array(env, (const double*)rho_out, mat2);
    free(rho_out);
    return out;
}

static napi_value napi_mcwf_evolve(napi_env env, napi_callback_info info) {
    size_t argc = 8;
    napi_value args[8];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t dim = 0, num_steps = 0, num_traj = 0;
    double* H = NULL;
    double* psi_init = NULL;
    size_t h_len = 0, psi_len = 0;
    double dt = 0.0;
    uint64_t seed = 0;
    size_t d2 = 0, mat2 = 0;
    if (argc < 8 || !ml_get_u32(env, args[0], &dim) ||
        !ml_get_typedarray_bytes(env, args[1], napi_float64_array, (void**)&H, &h_len) ||
        !ml_get_typedarray_bytes(env, args[3], napi_float64_array, (void**)&psi_init, &psi_len) ||
        !ml_get_f64(env, args[4], &dt) || !ml_get_u32(env, args[5], &num_steps) ||
        !ml_get_u32(env, args[6], &num_traj) || !ml_get_u64(env, args[7], &seed) ||
        dim < 1 || !ml_mul_size((size_t)dim, (size_t)dim, &d2) || !ml_mul_size(d2, 2u, &mat2) ||
        h_len < mat2 || psi_len < (size_t)dim * 2u) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid mcwfEvolve arguments");
        return NULL;
    }
    const double _Complex** c_ops = NULL;
    size_t n_cops = 0;
    if (!extract_complex_op_array(env, args[2], d2, &c_ops, &n_cops)) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "collapseOps must be Array<Float64Array>");
        return NULL;
    }
    double _Complex* rho_out = (double _Complex*)calloc(d2, sizeof(double _Complex));
    if (!rho_out) {
        free(c_ops);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating MCWF rhoOut");
        return NULL;
    }
    int rc = moonlab_mcwf_evolve(
        dim, (const double _Complex*)H, c_ops, n_cops,
        (const double _Complex*)psi_init, dt, num_steps, num_traj, seed, rho_out);
    free(c_ops);
    if (rc != 0) {
        free(rho_out);
        napi_throw_error(env, "MOONLAB_ERR_K3", "moonlab_mcwf_evolve failed");
        return NULL;
    }
    napi_value out = ml_make_f64_array(env, (const double*)rho_out, mat2);
    free(rho_out);
    return out;
}

static napi_value napi_heom_evolve(napi_env env, napi_callback_info info) {
    size_t argc = 10;
    napi_value args[10];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t dim = 0, tier_depth = 0, num_steps = 0;
    double* H = NULL;
    double* Q = NULL;
    double* rho_init = NULL;
    size_t h_len = 0, q_len = 0, r_len = 0;
    double c_re = 0.0, c_im = 0.0, gamma = 0.0, dt = 0.0;
    if (argc < 10 || !ml_get_u32(env, args[0], &dim) ||
        !ml_get_typedarray_bytes(env, args[1], napi_float64_array, (void**)&H, &h_len) ||
        !ml_get_typedarray_bytes(env, args[2], napi_float64_array, (void**)&Q, &q_len) ||
        !ml_get_f64(env, args[3], &c_re) || !ml_get_f64(env, args[4], &c_im) ||
        !ml_get_f64(env, args[5], &gamma) || !ml_get_u32(env, args[6], &tier_depth) ||
        !ml_get_typedarray_bytes(env, args[7], napi_float64_array, (void**)&rho_init, &r_len) ||
        !ml_get_f64(env, args[8], &dt) || !ml_get_u32(env, args[9], &num_steps) || dim < 1) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid heomEvolve arguments");
        return NULL;
    }
    size_t d2 = 0, mat2 = 0;
    if (!ml_mul_size((size_t)dim, (size_t)dim, &d2) || !ml_mul_size(d2, 2u, &mat2) ||
        h_len < mat2 || q_len < mat2 || r_len < mat2) {
        napi_throw_range_error(env, "MOONLAB_ERR_ARG", "HEOM matrix buffer too small");
        return NULL;
    }
    double _Complex* rho_out = (double _Complex*)calloc(d2, sizeof(double _Complex));
    if (!rho_out) {
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating HEOM rhoOut");
        return NULL;
    }
    int rc = moonlab_heom_evolve(
        dim, (const double _Complex*)H, (const double _Complex*)Q,
        c_re, c_im, gamma, tier_depth, (const double _Complex*)rho_init, dt, num_steps, rho_out);
    if (rc != 0) {
        free(rho_out);
        napi_throw_error(env, "MOONLAB_ERR_K3", "moonlab_heom_evolve failed");
        return NULL;
    }
    napi_value out = ml_make_f64_array(env, (const double*)rho_out, mat2);
    free(rho_out);
    return out;
}

static napi_value napi_tempo_spin_boson(napi_env env, napi_callback_info info) {
    size_t argc = 9;
    napi_value args[9];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double eps = 0, delta = 0, alpha = 0, w_c = 0, beta = 0, dt = 0;
    uint32_t num_steps = 0, mem_steps = 0;
    double* rho_init = NULL;
    size_t r_len = 0;
    if (argc < 9 || !ml_get_f64(env, args[0], &eps) || !ml_get_f64(env, args[1], &delta) ||
        !ml_get_f64(env, args[2], &alpha) || !ml_get_f64(env, args[3], &w_c) ||
        !ml_get_f64(env, args[4], &beta) || !ml_get_f64(env, args[5], &dt) ||
        !ml_get_u32(env, args[6], &num_steps) || !ml_get_u32(env, args[7], &mem_steps) ||
        !ml_get_typedarray_bytes(env, args[8], napi_float64_array, (void**)&rho_init, &r_len) ||
        r_len < 8) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid tempoSpinBoson arguments");
        return NULL;
    }
    double _Complex rho_out[4];
    if (moonlab_tempo_spin_boson(eps, delta, alpha, w_c, beta, dt, num_steps, mem_steps,
                                 (const double _Complex*)rho_init, rho_out) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K3", "moonlab_tempo_spin_boson failed");
        return NULL;
    }
    return ml_make_f64_array(env, (const double*)rho_out, 8);
}

static napi_value napi_grape_optimize(napi_env env, napi_callback_info info) {
    size_t argc = 10;
    napi_value args[10];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t dim = 0, n_slices = 0, max_iters = 0;
    double* H_drift = NULL;
    double* U_target = NULL;
    double* u_inout = NULL;
    size_t hd_len = 0, ut_len = 0, u_len = 0;
    double dt = 0.0, lr = 0.0, target_fid = 0.99;
    size_t d2 = 0, mat2 = 0;
    if (argc < 10 || !ml_get_u32(env, args[0], &dim) ||
        !ml_get_typedarray_bytes(env, args[1], napi_float64_array, (void**)&H_drift, &hd_len) ||
        !ml_get_typedarray_bytes(env, args[3], napi_float64_array, (void**)&U_target, &ut_len) ||
        !ml_get_u32(env, args[4], &n_slices) || !ml_get_f64(env, args[5], &dt) ||
        !ml_get_u32(env, args[6], &max_iters) || !ml_get_f64(env, args[7], &lr) ||
        !ml_get_f64(env, args[8], &target_fid) ||
        !ml_get_typedarray_bytes(env, args[9], napi_float64_array, (void**)&u_inout, &u_len) ||
        dim < 1 || !ml_mul_size((size_t)dim, (size_t)dim, &d2) || !ml_mul_size(d2, 2u, &mat2) ||
        hd_len < mat2 || ut_len < mat2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid grapeOptimize arguments");
        return NULL;
    }
    const double _Complex** h_ctrl = NULL;
    size_t n_ctrl = 0;
    size_t u_req = 0;
    if (!extract_complex_op_array(env, args[2], d2, &h_ctrl, &n_ctrl) ||
        !ml_mul_size(n_ctrl, (size_t)n_slices, &u_req) || u_len < u_req) {
        free(h_ctrl);
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Invalid Hctrl or uInOut array");
        return NULL;
    }
    moonlab_grape_result_t res;
    memset(&res, 0, sizeof(res));
    int rc = moonlab_grape_optimize(
        dim, (const double _Complex*)H_drift, h_ctrl, n_ctrl,
        (const double _Complex*)U_target, n_slices, dt, max_iters, lr, target_fid, u_inout, &res);
    free(h_ctrl);
    if (rc != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K3", "moonlab_grape_optimize failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "finalFidelity", res.final_fidelity);
    ml_set_prop_u64_num(env, obj, "iterationsUsed", res.iterations_used);
    ml_set_prop_f64(env, obj, "gradNorm", res.grad_norm);
    return obj;
}

static napi_value napi_grape_eval_grad(napi_env env, napi_callback_info info) {
    size_t argc = 7;
    napi_value args[7];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t dim = 0, n_slices = 0;
    double* H_drift = NULL;
    double* U_target = NULL;
    double* u = NULL;
    size_t hd_len = 0, ut_len = 0, u_len = 0;
    double dt = 0.0;
    size_t d2 = 0, mat2 = 0;
    if (argc < 7 || !ml_get_u32(env, args[0], &dim) ||
        !ml_get_typedarray_bytes(env, args[1], napi_float64_array, (void**)&H_drift, &hd_len) ||
        !ml_get_typedarray_bytes(env, args[3], napi_float64_array, (void**)&U_target, &ut_len) ||
        !ml_get_u32(env, args[4], &n_slices) || !ml_get_f64(env, args[5], &dt) ||
        !ml_get_typedarray_bytes(env, args[6], napi_float64_array, (void**)&u, &u_len) ||
        dim < 1 || !ml_mul_size((size_t)dim, (size_t)dim, &d2) || !ml_mul_size(d2, 2u, &mat2) ||
        hd_len < mat2 || ut_len < mat2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid grapeEvalGrad arguments");
        return NULL;
    }
    const double _Complex** h_ctrl = NULL;
    size_t n_ctrl = 0;
    size_t u_req = 0;
    if (!extract_complex_op_array(env, args[2], d2, &h_ctrl, &n_ctrl) ||
        !ml_mul_size(n_ctrl, (size_t)n_slices, &u_req) || u_len < u_req) {
        free(h_ctrl);
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Invalid Hctrl or u array");
        return NULL;
    }
    double fidelity = 0.0;
    double* grad = u_req > 0 ? (double*)calloc(u_req, sizeof(double)) : NULL;
    if (u_req > 0 && !grad) {
        free(h_ctrl);
        napi_throw_error(env, "MOONLAB_ERR_OOM", "Out of memory allocating GRAPE gradient");
        return NULL;
    }
    int rc = moonlab_grape_eval_grad(
        dim, (const double _Complex*)H_drift, h_ctrl, n_ctrl,
        (const double _Complex*)U_target, n_slices, dt, u, &fidelity, grad);
    free(h_ctrl);
    if (rc != 0) {
        free(grad);
        napi_throw_error(env, "MOONLAB_ERR_K3", "moonlab_grape_eval_grad failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "fidelity", fidelity);
    ml_set_prop_val(env, obj, "grad", ml_make_f64_array(env, grad, u_req));
    free(grad);
    return obj;
}

static napi_value napi_krotov_optimize(napi_env env, napi_callback_info info) {
    size_t argc = 10;
    napi_value args[10];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t dim = 0, n_slices = 0, max_iters = 0;
    double* H_drift = NULL;
    double* psi_init = NULL;
    double* psi_target = NULL;
    double* u_inout = NULL;
    size_t hd_len = 0, pi_len = 0, pt_len = 0, u_len = 0;
    double dt = 0.0, lambda_a = 1.0;
    size_t d2 = 0, mat2 = 0, vec2 = 0;
    if (argc < 10 || !ml_get_u32(env, args[0], &dim) ||
        !ml_get_typedarray_bytes(env, args[1], napi_float64_array, (void**)&H_drift, &hd_len) ||
        !ml_get_typedarray_bytes(env, args[3], napi_float64_array, (void**)&psi_init, &pi_len) ||
        !ml_get_typedarray_bytes(env, args[4], napi_float64_array, (void**)&psi_target, &pt_len) ||
        !ml_get_u32(env, args[5], &n_slices) || !ml_get_f64(env, args[6], &dt) ||
        !ml_get_u32(env, args[7], &max_iters) || !ml_get_f64(env, args[8], &lambda_a) ||
        !ml_get_typedarray_bytes(env, args[9], napi_float64_array, (void**)&u_inout, &u_len) ||
        dim < 1 || !ml_mul_size((size_t)dim, (size_t)dim, &d2) || !ml_mul_size(d2, 2u, &mat2) ||
        !ml_mul_size((size_t)dim, 2u, &vec2) || hd_len < mat2) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid krotovOptimize arguments");
        return NULL;
    }
    const double _Complex** h_ctrl = NULL;
    size_t n_ctrl = 0;
    size_t u_req = 0;
    if (!extract_complex_op_array(env, args[2], d2, &h_ctrl, &n_ctrl) ||
        !ml_mul_size(n_ctrl, (size_t)n_slices, &u_req) ||
        u_len < u_req || pi_len < vec2 || pt_len < vec2) {
        free(h_ctrl);
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Invalid Krotov buffer dimensions");
        return NULL;
    }
    double final_fid = 0.0;
    int rc = moonlab_krotov_optimize(
        dim, (const double _Complex*)H_drift, h_ctrl, n_ctrl,
        (const double _Complex*)psi_init, (const double _Complex*)psi_target,
        n_slices, dt, max_iters, lambda_a, u_inout, &final_fid);
    free(h_ctrl);
    if (rc != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K3", "moonlab_krotov_optimize failed");
        return NULL;
    }
    napi_value out = NULL;
    napi_create_double(env, final_fid, &out);
    return out;
}

static napi_value napi_qfi_density_matrix(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t dim = 0;
    double* rho = NULL;
    double* gen = NULL;
    size_t r_len = 0, g_len = 0;
    size_t d2 = 0, mat2 = 0;
    if (argc < 3 || !ml_get_u32(env, args[0], &dim) ||
        !ml_get_typedarray_bytes(env, args[1], napi_float64_array, (void**)&rho, &r_len) ||
        !ml_get_typedarray_bytes(env, args[2], napi_float64_array, (void**)&gen, &g_len) ||
        dim == 0 || !ml_mul_size((size_t)dim, (size_t)dim, &d2) || !ml_mul_size(d2, 2u, &mat2) ||
        r_len < mat2 || g_len < mat2) {
        ml_throw_type_if_none(env, "MOONLAB_ERR_ARG", "Invalid qfiDensityMatrix arguments");
        return NULL;
    }
    double qfi = 0.0, qcrb = 0.0;
    if (moonlab_qfi_density_matrix(dim, (const double _Complex*)rho, (const double _Complex*)gen, &qfi, &qcrb) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K3", "moonlab_qfi_density_matrix failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "qfi", qfi);
    ml_set_prop_f64(env, obj, "qcrbSingleShot", qcrb);
    return obj;
}

static napi_value napi_spin_squeezing_wineland(napi_env env, napi_callback_info info) {
    size_t argc = 3;
    napi_value args[3];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    uint32_t n_spins = 0;
    double mean_j = 0.0, min_var = 0.0;
    if (argc < 3 || !ml_get_u32(env, args[0], &n_spins) ||
        !ml_get_f64(env, args[1], &mean_j) || !ml_get_f64(env, args[2], &min_var)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Expected (numSpins, meanJNorm, minVarJPerp)");
        return NULL;
    }
    napi_value out = NULL;
    napi_create_double(env, moonlab_spin_squeezing_wineland(n_spins, mean_j, min_var), &out);
    return out;
}

static napi_value napi_nv_magnetometry_ramsey(napi_env env, napi_callback_info info) {
    size_t argc = 6;
    napi_value args[6];
    ML_NAPI_CHECK(env, napi_get_cb_info(env, info, &argc, args, NULL, NULL));
    double t2s = 0, t2e = 0, contrast = 0, photons = 0, overhead = 0;
    uint32_t num_nv = 0;
    if (argc < 6 || !ml_get_f64(env, args[0], &t2s) || !ml_get_f64(env, args[1], &t2e) ||
        !ml_get_f64(env, args[2], &contrast) || !ml_get_f64(env, args[3], &photons) ||
        !ml_get_f64(env, args[4], &overhead) || !ml_get_u32(env, args[5], &num_nv)) {
        napi_throw_type_error(env, "MOONLAB_ERR_ARG", "Invalid nvMagnetometryRamsey arguments");
        return NULL;
    }
    moonlab_nv_sensitivity_t res;
    memset(&res, 0, sizeof(res));
    if (moonlab_nv_magnetometry_ramsey(t2s, t2e, contrast, photons, overhead, num_nv, &res) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_K3", "moonlab_nv_magnetometry_ramsey failed");
        return NULL;
    }
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_f64(env, obj, "dcRamseyTPerRtHz", res.dc_ramsey_t_per_rt_hz);
    ml_set_prop_f64(env, obj, "acCpmgTPerRtHz", res.ac_cpmg_t_per_rt_hz);
    ml_set_prop_f64(env, obj, "optimalTauDcS", res.optimal_tau_dc_s);
    ml_set_prop_f64(env, obj, "optimalTauAcS", res.optimal_tau_ac_s);
    return obj;
}

void ml_init_k3(napi_env env, napi_value exports) {
    napi_property_descriptor desc[] = {
        { "lindbladEvolve", NULL, napi_lindblad_evolve, NULL, NULL, NULL, napi_default, NULL },
        { "mcwfEvolve", NULL, napi_mcwf_evolve, NULL, NULL, NULL, napi_default, NULL },
        { "heomEvolve", NULL, napi_heom_evolve, NULL, NULL, NULL, napi_default, NULL },
        { "tempoSpinBoson", NULL, napi_tempo_spin_boson, NULL, NULL, NULL, napi_default, NULL },
        { "grapeOptimize", NULL, napi_grape_optimize, NULL, NULL, NULL, napi_default, NULL },
        { "grapeEvalGrad", NULL, napi_grape_eval_grad, NULL, NULL, NULL, napi_default, NULL },
        { "krotovOptimize", NULL, napi_krotov_optimize, NULL, NULL, NULL, napi_default, NULL },
        { "qfiDensityMatrix", NULL, napi_qfi_density_matrix, NULL, NULL, NULL, napi_default, NULL },
        { "spinSqueezingWineland", NULL, napi_spin_squeezing_wineland, NULL, NULL, NULL, napi_default, NULL },
        { "nvMagnetometryRamsey", NULL, napi_nv_magnetometry_ramsey, NULL, NULL, NULL, napi_default, NULL },
    };
    napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
}
