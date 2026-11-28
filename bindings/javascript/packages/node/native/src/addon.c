#include "napi_helpers.h"
#include "applications/moonlab_export.h"
#include "quantum/state.h"
#include "utils/config.h"

static napi_value napi_get_runtime_capabilities(napi_env env, napi_callback_info info) {
    (void)info;
    moonlab_runtime_capabilities_v1 caps;
    if (moonlab_get_runtime_capabilities(&caps) != 0) {
        napi_throw_error(env, "MOONLAB_ERR_ABI", "moonlab_get_runtime_capabilities failed");
        return NULL;
    }

    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_u32(env, obj, "structSize", caps.struct_size);
    ml_set_prop_u32(env, obj, "apiVersion", caps.api_version);
    ml_set_prop_i32(env, obj, "abiMajor", caps.abi_major);
    ml_set_prop_i32(env, obj, "abiMinor", caps.abi_minor);
    ml_set_prop_i32(env, obj, "abiPatch", caps.abi_patch);
    ml_set_prop_u32(env, obj, "stateDtype", caps.state_dtype);
    ml_set_prop_u32(env, obj, "maxQubits", caps.max_qubits);

    napi_value flags_bi = NULL;
    napi_create_bigint_uint64(env, caps.feature_flags, &flags_bi);
    napi_set_named_property(env, obj, "featureFlags", flags_bi);

    napi_value feats = NULL;
    napi_create_object(env, &feats);
    ml_set_prop_bool(env, feats, "fp64Complex128", (caps.feature_flags & MOONLAB_CAP_FP64_COMPLEX128) != 0);
    ml_set_prop_bool(env, feats, "openmp", (caps.feature_flags & MOONLAB_CAP_OPENMP) != 0);
    ml_set_prop_bool(env, feats, "accelerate", (caps.feature_flags & MOONLAB_CAP_ACCELERATE) != 0);
    ml_set_prop_bool(env, feats, "metal", (caps.feature_flags & MOONLAB_CAP_METAL) != 0);
    ml_set_prop_bool(env, feats, "cuda", (caps.feature_flags & MOONLAB_CAP_CUDA) != 0);
    ml_set_prop_bool(env, feats, "mpi", (caps.feature_flags & MOONLAB_CAP_MPI) != 0);
    ml_set_prop_bool(env, feats, "simdNeon", (caps.feature_flags & MOONLAB_CAP_SIMD_NEON) != 0);
    ml_set_prop_bool(env, feats, "simdAvx2", (caps.feature_flags & MOONLAB_CAP_SIMD_AVX2) != 0);
    ml_set_prop_bool(env, feats, "simdAvx512", (caps.feature_flags & MOONLAB_CAP_SIMD_AVX512) != 0);
    ml_set_prop_bool(env, feats, "annealV2", (caps.feature_flags & MOONLAB_CAP_ANNEAL_V2) != 0);
    ml_set_prop_bool(env, feats, "vqeQgt", (caps.feature_flags & MOONLAB_CAP_VQE_QGT) != 0);
    ml_set_prop_bool(env, feats, "tdvpAdaptive", (caps.feature_flags & MOONLAB_CAP_TDVP_ADAPTIVE) != 0);
    ml_set_prop_bool(env, feats, "qrngStatus", (caps.feature_flags & MOONLAB_CAP_QRNG_STATUS) != 0);
    ml_set_prop_bool(env, feats, "qgtlCcx", (caps.feature_flags & MOONLAB_CAP_QGTL_CCX) != 0);
    ml_set_prop_bool(env, feats, "nondenseK0", (caps.feature_flags & MOONLAB_CAP_NONDENSE_K0) != 0);
    ml_set_prop_bool(env, feats, "sparsePauli", (caps.feature_flags & MOONLAB_CAP_SPARSE_PAULI) != 0);
    ml_set_prop_bool(env, feats, "tnFrontier", (caps.feature_flags & MOONLAB_CAP_TN_FRONTIER) != 0);
    ml_set_prop_bool(env, feats, "openSystems", (caps.feature_flags & MOONLAB_CAP_OPEN_SYSTEMS) != 0);
    ml_set_prop_bool(env, feats, "qldpcDecoders", (caps.feature_flags & MOONLAB_CAP_QLDPC_DECODERS) != 0);
    ml_set_prop_bool(env, feats, "openqasm3Qir", (caps.feature_flags & MOONLAB_CAP_OPENQASM3_QIR) != 0);
    ml_set_prop_bool(env, feats, "pqcSuite", (caps.feature_flags & MOONLAB_CAP_PQC_SUITE) != 0);
    ml_set_prop_bool(env, feats, "mlAdjointDlpack", (caps.feature_flags & MOONLAB_CAP_ML_ADJOINT_DLPACK) != 0);
    napi_set_named_property(env, obj, "features", feats);

    return obj;
}

static napi_value napi_detect_hardware(napi_env env, napi_callback_info info) {
    (void)info;
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    qsim_backend_t backend = qsim_detect_backend();
    qsim_simd_t simd = qsim_detect_simd();
    ml_set_prop_str(env, obj, "backend", qsim_backend_to_string(backend));
    ml_set_prop_str(env, obj, "simd", qsim_simd_to_string(simd));
    ml_set_prop_i32(env, obj, "threads", qsim_detect_threads());
    ml_set_prop_i32(env, obj, "recommendedMaxQubits", qsim_detect_max_qubits());
    ml_set_prop_i32(env, obj, "compiledMaxQubits", MOONLAB_MAX_QUBITS);
    return obj;
}

static napi_value napi_abi_version(napi_env env, napi_callback_info info) {
    (void)info;
    int major = 0, minor = 0, patch = 0;
    moonlab_abi_version(&major, &minor, &patch);
    napi_value obj = NULL;
    napi_create_object(env, &obj);
    ml_set_prop_i32(env, obj, "major", major);
    ml_set_prop_i32(env, obj, "minor", minor);
    ml_set_prop_i32(env, obj, "patch", patch);
    return obj;
}

static napi_value Init(napi_env env, napi_value exports) {
    napi_property_descriptor desc[] = {
        { "getRuntimeCapabilities", NULL, napi_get_runtime_capabilities, NULL, NULL, NULL, napi_default, NULL },
        { "detectHardware", NULL, napi_detect_hardware, NULL, NULL, NULL, napi_default, NULL },
        { "abiVersion", NULL, napi_abi_version, NULL, NULL, NULL, napi_default, NULL },
    };
    napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);

    ml_init_dense(env, exports);
    ml_init_k0(env, exports);
    ml_init_k1(env, exports);
    ml_init_k2(env, exports);
    ml_init_k3(env, exports);
    ml_init_k4(env, exports);
    ml_init_k5(env, exports);
    ml_init_k6(env, exports);
    ml_init_domains(env, exports);

    return exports;
}

NAPI_MODULE(NODE_GYP_MODULE_NAME, Init)
