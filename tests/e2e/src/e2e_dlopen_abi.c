#define _POSIX_C_SOURCE 200809L
#include "e2e_common.h"
#include "applications/moonlab_export.h"

#include <float.h>
#include <limits.h>
#include <stdint.h>

#if defined(_WIN32)
#include <windows.h>
static DWORD g_dl_last_err = 0;

static void set_dll_dir(const char* path) {
    char dir[MAX_PATH];
    size_t n = strlen(path);
    if (n >= sizeof(dir)) return;
    memcpy(dir, path, n + 1);
    for (size_t i = n; i > 0; --i) {
        if (dir[i - 1] == '\\' || dir[i - 1] == '/') {
            dir[i - 1] = '\0';
            SetDllDirectoryA(dir);
            return;
        }
    }
}

static void* e2e_dlopen(const char* name) {
    if (strchr(name, '\\') || strchr(name, '/')) {
        set_dll_dir(name);
    }
    HMODULE h = LoadLibraryA(name);
    g_dl_last_err = h ? 0 : GetLastError();
    return (void*)h;
}

static void* e2e_dlsym(void* h, const char* sym) {
    FARPROC p = GetProcAddress((HMODULE)h, sym);
    g_dl_last_err = p ? 0 : GetLastError();
    return (void*)p;
}

static int e2e_dlclose(void* h) {
    return h ? (FreeLibrary((HMODULE)h) ? 0 : 1) : 0;
}

static const char* e2e_dlerror(void) {
    static char buf[256];
    DWORD e = g_dl_last_err;
    g_dl_last_err = 0;
    if (!e) return "unknown";
    snprintf(buf, sizeof(buf), "Win32 error %lu", (unsigned long)e);
    return buf;
}
#else
#include <dlfcn.h>
static void* e2e_dlopen(const char* name) { return dlopen(name, RTLD_NOW | RTLD_LOCAL); }
static void* e2e_dlsym(void* h, const char* sym) { return dlsym(h, sym); }
static int e2e_dlclose(void* h) { return h ? dlclose(h) : 0; }
static const char* e2e_dlerror(void) {
    const char* e = dlerror();
    return e ? e : "unknown";
}
#endif

static void* open_moonlab_shlib(char* used_path, size_t cap) {
    const char* env = getenv("MOONLAB_QUANTUMSIM_LIBRARY");
    if (env && env[0] != '\0') {
        void* h = e2e_dlopen(env);
        if (h) {
            snprintf(used_path, cap, "%s", env);
            return h;
        }
    }
#ifdef MOONLAB_E2E_DEFAULT_SHLIB
    {
        void* h = e2e_dlopen(MOONLAB_E2E_DEFAULT_SHLIB);
        if (h) {
            snprintf(used_path, cap, "%s", MOONLAB_E2E_DEFAULT_SHLIB);
            return h;
        }
    }
#endif
    static const char* const cands[] = {
#if defined(_WIN32)
        "quantumsim.dll", "libquantumsim.dll",
#elif defined(__APPLE__)
        "libquantumsim.dylib", "libquantumsim.0.dylib",
#else
        "libquantumsim.so", "libquantumsim.so.0",
#endif
        NULL
    };
    for (int i = 0; cands[i]; ++i) {
        void* h = e2e_dlopen(cands[i]);
        if (h) {
            snprintf(used_path, cap, "%s", cands[i]);
            return h;
        }
    }
    return NULL;
}

#define RESOLVE(h, ptr, type, name, detail, cap) do { \
    void* _raw = e2e_dlsym((h), (name)); \
    if (!_raw) { \
        e2e_set_detail((detail), (cap), "dlsym(%s) failed: %s", (name), e2e_dlerror()); \
        e2e_dlclose((h)); \
        return E2E_RC_FAIL; \
    } \
    memcpy(&(ptr), &_raw, sizeof(ptr)); \
} while (0)

typedef void (*pfn_abi_version)(int*, int*, int*);
typedef int (*pfn_get_caps)(moonlab_runtime_capabilities_v1*);
typedef int (*pfn_qrng_bytes)(uint8_t*, size_t);
typedef int (*pfn_qrng_status)(moonlab_qrng_status_t*);
typedef int (*pfn_qwz_chern)(double, size_t, double*);
typedef int (*pfn_ssh_winding)(double, double, size_t);
typedef int (*pfn_kitaev_z2)(double, double, double);
typedef int (*pfn_qwz_proj)(double, size_t);
typedef int (*pfn_qwz_pt)(double, size_t);
typedef int (*pfn_kane_mele)(double, double, double, double, size_t);
typedef int (*pfn_bhz_z2)(double, double, double, size_t);
typedef int (*pfn_hofstadter)(double, size_t, size_t, size_t, size_t);
typedef int (*pfn_mlkem768_keygen)(uint8_t*, uint8_t*);
typedef int (*pfn_mlkem768_encaps)(uint8_t*, uint8_t*, const uint8_t*);
typedef void (*pfn_mlkem768_decaps)(uint8_t*, const uint8_t*, const uint8_t*);
typedef moonlab_ca_mps_t* (*pfn_ca_create)(uint32_t, uint32_t);
typedef void (*pfn_ca_free)(moonlab_ca_mps_t*);
typedef int (*pfn_ca_1q)(moonlab_ca_mps_t*, uint32_t);
typedef int (*pfn_ca_2q)(moonlab_ca_mps_t*, uint32_t, uint32_t);
typedef int (*pfn_ca_rot)(moonlab_ca_mps_t*, uint32_t, double);
typedef double (*pfn_ca_norm)(const moonlab_ca_mps_t*);
typedef int (*pfn_ca_exp)(const moonlab_ca_mps_t*, const uint8_t*, moonlab_complex_double*);
typedef int (*pfn_ca_conj)(const moonlab_ca_mps_t*, const uint8_t*, uint8_t*, int*);
typedef int (*pfn_z2_build)(uint32_t, double, double, double, double, uint8_t**, double**, uint32_t*, uint32_t*);
typedef int (*pfn_z2_gauss)(uint32_t, uint32_t, uint8_t*);
typedef double (*pfn_dmrg_tfim)(uint32_t, double, uint32_t, uint32_t);
typedef double (*pfn_dmrg_heis)(uint32_t, double, double, double, uint32_t, uint32_t);
typedef moonlab_tdvp_engine_t* (*pfn_tdvp_tfim)(uint32_t, double, double, uint32_t, uint32_t, double, int, double);
typedef int (*pfn_tdvp_step)(moonlab_tdvp_engine_t*);
typedef double (*pfn_tdvp_scalar)(const moonlab_tdvp_engine_t*);
typedef uint32_t (*pfn_tdvp_u32)(const moonlab_tdvp_engine_t*);
typedef int (*pfn_tdvp_hist_step)(const moonlab_tdvp_engine_t*, uint32_t, double*, double*, double*);
typedef void (*pfn_tdvp_free)(moonlab_tdvp_engine_t*);
typedef int (*pfn_vqe_grad)(moonlab_vqe_solver_t*, const double*, double*, size_t);
typedef int (*pfn_dsigma)(const double*, const double*, const double*, double*, double*);
typedef int (*pfn_qwz_curv)(double, const double*, double*, double*);
typedef int (*pfn_anneal_ising_v1)(size_t, const double*, const double*, double, double, size_t, size_t, uint64_t, int, double, double, int, moonlab_anneal_summary_v1*, uint64_t*, double*);
typedef int (*pfn_anneal_qubo_v1)(size_t, const double*, double, double, size_t, size_t, uint64_t, int, double, double, int, moonlab_anneal_summary_v1*, uint64_t*, double*);
typedef void (*pfn_anneal_opts_v2)(moonlab_anneal_options_v2*);
typedef int (*pfn_anneal_ising_v2)(size_t, const double*, const double*, double, const moonlab_anneal_options_v2*, moonlab_anneal_summary_v1*, uint64_t*, double*);
typedef const char* (*pfn_status_str)(int, int);

static int test_t1_f10_01_abi_qrng(char* detail, size_t cap) {
    char path[512] = {0};
    void* h = open_moonlab_shlib(path, sizeof(path));
    if (!h) {
        e2e_set_detail(detail, cap, "shared library not found for dlopen (%s)", e2e_dlerror());
        return E2E_RC_UNSUPPORTED;
    }

    pfn_abi_version fn_ver;
    pfn_get_caps fn_caps;
    pfn_qrng_bytes fn_qrng;
    pfn_qrng_status fn_status;
    RESOLVE(h, fn_ver, pfn_abi_version, "moonlab_abi_version", detail, cap);
    RESOLVE(h, fn_caps, pfn_get_caps, "moonlab_get_runtime_capabilities", detail, cap);
    RESOLVE(h, fn_qrng, pfn_qrng_bytes, "moonlab_qrng_bytes", detail, cap);
    RESOLVE(h, fn_status, pfn_qrng_status, "moonlab_qrng_get_status", detail, cap);

    int maj = -1, min = -1, pat = -1;
    fn_ver(&maj, &min, &pat);
    if (maj != MOONLAB_ABI_VERSION_MAJOR || min != MOONLAB_ABI_VERSION_MINOR) {
        e2e_dlclose(h);
        E2E_FAIL(detail, cap, "unexpected ABI version %d.%d.%d", maj, min, pat);
    }

    moonlab_runtime_capabilities_v1 caps;
    memset(&caps, 0, sizeof(caps));
    int rc = fn_caps(&caps);
    if (rc != 0 || caps.struct_size != sizeof(moonlab_runtime_capabilities_v1) ||
        caps.struct_size != 40u || caps.api_version != 1u ||
        caps.state_dtype != MOONLAB_DTYPE_COMPLEX128 || caps.max_qubits < 28u ||
        (caps.feature_flags & MOONLAB_CAP_FP64_COMPLEX128) == 0) {
        e2e_dlclose(h);
        E2E_FAIL(detail, cap, "invalid capabilities struct rc=%d size=%u dtype=%u maxq=%u flags=0x%llx",
                 rc, caps.struct_size, caps.state_dtype, caps.max_qubits,
                 (unsigned long long)caps.feature_flags);
    }

    uint8_t rnd[64];
    memset(rnd, 0, sizeof(rnd));
    rc = fn_qrng(rnd, sizeof(rnd));
    int nonzero = 0;
    for (size_t i = 0; i < sizeof(rnd); ++i) {
        if (rnd[i] != 0) nonzero = 1;
    }
    if (rc != 0 || !nonzero) {
        e2e_dlclose(h);
        E2E_FAIL(detail, cap, "moonlab_qrng_bytes failed rc=%d nonzero=%d", rc, nonzero);
    }

    moonlab_qrng_status_t st;
    memset(&st, 0, sizeof(st));
    rc = fn_status(&st);
    uint64_t req_caps = MOONLAB_QRNG_CAP_SHAKE256_CONDITIONED | MOONLAB_QRNG_CAP_BELL_SIMULATION_GATED;
    if (rc != 0 || (st.capabilities & req_caps) != req_caps ||
        st.conditioned_requests < 1 || st.average_chsh <= 2.0) {
        e2e_dlclose(h);
        E2E_FAIL(detail, cap, "qrng status invalid rc=%d caps=0x%llx reqs=%llu avg_chsh=%.4f",
                 rc, (unsigned long long)st.capabilities,
                 (unsigned long long)st.conditioned_requests, st.average_chsh);
    }

#if defined(__linux__) && defined(RTLD_NOLOAD)
    e2e_dlclose(h);
    void* resident = dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
    if (!resident) {
        E2E_FAIL(detail, cap, "Linux NODELETE residency broken after dlclose on %s", path);
    }
    h = resident;
    fn_ver(&maj, &min, &pat);
    if (maj != MOONLAB_ABI_VERSION_MAJOR) {
        e2e_dlclose(h);
        E2E_FAIL(detail, cap, "reopened symbol check failed");
    }
#endif

#if !defined(_WIN32)
    e2e_dlclose(h);
#endif
    e2e_set_detail(detail, cap, "ABI %d.%d.%d max_q=%u chsh=%.3f shlib=%s",
                   maj, min, pat, caps.max_qubits, st.average_chsh, path);
    return E2E_RC_PASS;
}

static int test_t1_f10_05_mlkem768_dlopen(char* detail, size_t cap) {
    char path[512] = {0};
    void* h = open_moonlab_shlib(path, sizeof(path));
    if (!h) {
        e2e_set_detail(detail, cap, "shared library not found (%s)", e2e_dlerror());
        return E2E_RC_UNSUPPORTED;
    }

    pfn_mlkem768_keygen fn_kg;
    pfn_mlkem768_encaps fn_enc;
    pfn_mlkem768_decaps fn_dec;
    RESOLVE(h, fn_kg, pfn_mlkem768_keygen, "moonlab_mlkem768_keygen_qrng", detail, cap);
    RESOLVE(h, fn_enc, pfn_mlkem768_encaps, "moonlab_mlkem768_encaps_qrng", detail, cap);
    RESOLVE(h, fn_dec, pfn_mlkem768_decaps, "moonlab_mlkem768_decaps", detail, cap);

    uint8_t ek[MOONLAB_MLKEM768_PUBLICKEYBYTES];
    uint8_t dk[MOONLAB_MLKEM768_SECRETKEYBYTES];
    uint8_t ct[MOONLAB_MLKEM768_CIPHERTEXTBYTES];
    uint8_t k_enc[MOONLAB_MLKEM768_SHAREDSECRETBYTES];
    uint8_t k_dec[MOONLAB_MLKEM768_SHAREDSECRETBYTES];
    uint8_t k_bad[MOONLAB_MLKEM768_SHAREDSECRETBYTES];

    if (fn_kg(ek, dk) != 0 || fn_enc(ct, k_enc, ek) != 0) {
        e2e_dlclose(h);
        E2E_FAIL(detail, cap, "ML-KEM-768 keygen/encaps failed");
    }
    fn_dec(k_dec, ct, dk);
    if (memcmp(k_enc, k_dec, MOONLAB_MLKEM768_SHAREDSECRETBYTES) != 0) {
        e2e_dlclose(h);
        E2E_FAIL(detail, cap, "ML-KEM-768 shared secret mismatch");
    }

    ct[17] ^= 0x01u;
    fn_dec(k_bad, ct, dk);
    if (memcmp(k_enc, k_bad, MOONLAB_MLKEM768_SHAREDSECRETBYTES) == 0) {
        e2e_dlclose(h);
        E2E_FAIL(detail, cap, "ML-KEM-768 tampered ciphertext did not reject implicitly");
    }

#if !defined(_WIN32)
    e2e_dlclose(h);
#endif
    e2e_set_detail(detail, cap, "ML-KEM-768 keygen/encaps/decaps + FO implicit rejection verified");
    return E2E_RC_PASS;
}

static int test_t1_f10_06_topology_qgt(char* detail, size_t cap) {
    char path[512] = {0};
    void* h = open_moonlab_shlib(path, sizeof(path));
    if (!h) {
        e2e_set_detail(detail, cap, "shared library not found");
        return E2E_RC_UNSUPPORTED;
    }

    pfn_qwz_chern fn_qwz;
    pfn_ssh_winding fn_ssh;
    pfn_kitaev_z2 fn_kit;
    pfn_qwz_proj fn_proj;
    pfn_qwz_pt fn_pt;
    pfn_kane_mele fn_km;
    pfn_bhz_z2 fn_bhz;
    pfn_hofstadter fn_hof;
    pfn_qwz_curv fn_curv;
    RESOLVE(h, fn_qwz, pfn_qwz_chern, "moonlab_qwz_chern", detail, cap);
    RESOLVE(h, fn_ssh, pfn_ssh_winding, "moonlab_ssh_winding", detail, cap);
    RESOLVE(h, fn_kit, pfn_kitaev_z2, "moonlab_kitaev_chain_z2", detail, cap);
    RESOLVE(h, fn_proj, pfn_qwz_proj, "moonlab_chern_qwz_proj", detail, cap);
    RESOLVE(h, fn_pt, pfn_qwz_pt, "moonlab_chern_qwz_pt", detail, cap);
    RESOLVE(h, fn_km, pfn_kane_mele, "moonlab_kane_mele_z2", detail, cap);
    RESOLVE(h, fn_bhz, pfn_bhz_z2, "moonlab_bhz_z2", detail, cap);
    RESOLVE(h, fn_hof, pfn_hofstadter, "moonlab_hofstadter_chern", detail, cap);
    RESOLVE(h, fn_curv, pfn_qwz_curv, "moonlab_qwz_curvature_at", detail, cap);

    double raw_c = 0.0;
    int c_neg = fn_qwz(-1.0, 16, &raw_c);
    int c_pos = fn_qwz(+1.0, 16, NULL);
    int c_triv = fn_qwz(4.0, 16, NULL);
    int c_proj = fn_proj(-1.0, 16);
    int c_pt = fn_pt(-1.0, 16);

    if (abs(c_neg) != 1 || c_pos != -c_neg || c_triv != 0 || c_proj != c_neg || c_pt != c_neg) {
        e2e_dlclose(h);
        E2E_FAIL(detail, cap, "QWZ Chern mismatch: neg=%d pos=%d triv=%d proj=%d pt=%d",
                 c_neg, c_pos, c_triv, c_proj, c_pt);
    }

    int ssh_topo = fn_ssh(0.5, 1.5, 32);
    int ssh_triv = fn_ssh(1.5, 0.5, 32);
    int kit_topo = fn_kit(1.0, 0.5, 0.5);
    int kit_triv = fn_kit(1.0, 3.0, 0.5);
    int km_z2 = fn_km(1.0, 0.2, 0.05, 0.1, 12);
    int bhz_z2 = fn_bhz(1.0, 1.0, 1.0, 12);
    int hof_c = fn_hof(1.0, 1, 3, 1, 12);

    if (ssh_topo != 1 || ssh_triv != 0 || kit_topo != 1 || kit_triv != 0 ||
        km_z2 == INT_MIN || bhz_z2 != 1 || hof_c == 0 || hof_c == INT_MIN) {
        e2e_dlclose(h);
        E2E_FAIL(detail, cap, "Topology mismatch: ssh=%d/%d kit=%d/%d km=%d bhz=%d hof=%d",
                 ssh_topo, ssh_triv, kit_topo, kit_triv, km_z2, bhz_z2, hof_c);
    }

    double k[2] = {0.4, 0.7};
    double g[4] = {0}, omega = 0.0;
    int rc = fn_curv(-1.0, k, g, &omega);
    double det = g[0] * g[3] - g[1] * g[2];
    if (rc != 0 || fabs(g[1] - g[2]) > 1e-12 || g[0] < -1e-12 || g[3] < -1e-12 || det < -1e-12) {
        e2e_dlclose(h);
        E2E_FAIL(detail, cap, "QWZ metric invalid rc=%d g=[%g,%g,%g,%g] omega=%g",
                 rc, g[0], g[1], g[2], g[3], omega);
    }

    e2e_dlclose(h);
    e2e_set_detail(detail, cap, "QWZ C=%d SSH=%d/%d Kitaev=%d/%d BHZ=%d Hof=%d det(g)=%.4f",
                   c_neg, ssh_topo, ssh_triv, kit_topo, kit_triv, bhz_z2, hof_c, det);
    return E2E_RC_PASS;
}

static int test_t1_f10_07_camps_dmrg_tdvp(char* detail, size_t cap) {
    char path[512] = {0};
    void* h = open_moonlab_shlib(path, sizeof(path));
    if (!h) {
        e2e_set_detail(detail, cap, "shared library not found");
        return E2E_RC_UNSUPPORTED;
    }

    pfn_ca_create fn_ca_create;
    pfn_ca_free fn_ca_free;
    pfn_ca_1q fn_ca_h;
    pfn_ca_2q fn_ca_cnot;
    pfn_ca_rot fn_ca_rz;
    pfn_ca_norm fn_ca_norm;
    pfn_ca_exp fn_ca_exp;
    pfn_ca_conj fn_ca_conj;
    pfn_z2_build fn_z2_build;
    pfn_z2_gauss fn_z2_gauss;
    pfn_dmrg_tfim fn_dmrg_tfim;
    pfn_dmrg_heis fn_dmrg_heis;
    pfn_tdvp_tfim fn_tdvp_tfim;
    pfn_tdvp_step fn_tdvp_step;
    pfn_tdvp_scalar fn_tdvp_e;
    pfn_tdvp_scalar fn_tdvp_n;
    pfn_tdvp_u32 fn_tdvp_hsteps;
    pfn_tdvp_free fn_tdvp_free;

    RESOLVE(h, fn_ca_create, pfn_ca_create, "moonlab_ca_mps_create", detail, cap);
    RESOLVE(h, fn_ca_free, pfn_ca_free, "moonlab_ca_mps_free", detail, cap);
    RESOLVE(h, fn_ca_h, pfn_ca_1q, "moonlab_ca_mps_h", detail, cap);
    RESOLVE(h, fn_ca_cnot, pfn_ca_2q, "moonlab_ca_mps_cnot", detail, cap);
    RESOLVE(h, fn_ca_rz, pfn_ca_rot, "moonlab_ca_mps_rz", detail, cap);
    RESOLVE(h, fn_ca_norm, pfn_ca_norm, "moonlab_ca_mps_norm", detail, cap);
    RESOLVE(h, fn_ca_exp, pfn_ca_exp, "moonlab_ca_mps_expect_pauli", detail, cap);
    RESOLVE(h, fn_ca_conj, pfn_ca_conj, "moonlab_ca_mps_conjugate_pauli", detail, cap);
    RESOLVE(h, fn_z2_build, pfn_z2_build, "moonlab_z2_lgt_1d_build", detail, cap);
    RESOLVE(h, fn_z2_gauss, pfn_z2_gauss, "moonlab_z2_lgt_1d_gauss_law", detail, cap);
    RESOLVE(h, fn_dmrg_tfim, pfn_dmrg_tfim, "moonlab_dmrg_tfim_energy", detail, cap);
    RESOLVE(h, fn_dmrg_heis, pfn_dmrg_heis, "moonlab_dmrg_heisenberg_energy", detail, cap);
    RESOLVE(h, fn_tdvp_tfim, pfn_tdvp_tfim, "moonlab_tdvp_create_tfim", detail, cap);
    RESOLVE(h, fn_tdvp_step, pfn_tdvp_step, "moonlab_tdvp_step", detail, cap);
    RESOLVE(h, fn_tdvp_e, pfn_tdvp_scalar, "moonlab_tdvp_current_energy", detail, cap);
    RESOLVE(h, fn_tdvp_n, pfn_tdvp_scalar, "moonlab_tdvp_current_norm", detail, cap);
    RESOLVE(h, fn_tdvp_hsteps, pfn_tdvp_u32, "moonlab_tdvp_history_num_steps", detail, cap);
    RESOLVE(h, fn_tdvp_free, pfn_tdvp_free, "moonlab_tdvp_engine_free", detail, cap);

    moonlab_ca_mps_t* ca = fn_ca_create(4, 8);
    if (!ca) { e2e_dlclose(h); E2E_FAIL(detail, cap, "ca_mps_create failed"); }
    if (fn_ca_h(ca, 0) != 0 || fn_ca_cnot(ca, 0, 1) != 0 || fn_ca_rz(ca, 1, M_PI / 4.0) != 0) {
        fn_ca_free(ca); e2e_dlclose(h); E2E_FAIL(detail, cap, "ca_mps gates failed");
    }
    double ca_n = fn_ca_norm(ca);
    uint8_t zz[4] = {3, 3, 0, 0};
    moonlab_complex_double ev;
    if (fn_ca_exp(ca, zz, &ev) != 0) {
        fn_ca_free(ca); e2e_dlclose(h); E2E_FAIL(detail, cap, "ca_mps_expect_pauli failed");
    }
    double ev_re;
    memcpy(&ev_re, &ev, sizeof(double));
    uint8_t out_p[4] = {0};
    int out_ph = 0;
    if (fabs(ca_n - 1.0) > 1e-10 || fabs(ev_re - 1.0) > 1e-10 || fn_ca_conj(ca, zz, out_p, &out_ph) != 0) {
        fn_ca_free(ca); e2e_dlclose(h); E2E_FAIL(detail, cap, "ca_mps norm=%g <ZZ>=%g", ca_n, ev_re);
    }
    fn_ca_free(ca);

    uint8_t* lgt_p = NULL;
    double* lgt_c = NULL;
    uint32_t lgt_terms = 0, lgt_nq = 0;
    if (fn_z2_build(3, 1.0, 0.5, 0.2, 0.0, &lgt_p, &lgt_c, &lgt_terms, &lgt_nq) != 0 || lgt_nq != 5 || lgt_terms == 0) {
        free(lgt_p); free(lgt_c); e2e_dlclose(h);
        E2E_FAIL(detail, cap, "z2_lgt_1d_build failed");
    }
    uint8_t gl[5] = {0};
    if (fn_z2_gauss(3, 1, gl) != 0 || gl[1] != 1 || gl[2] != 3 || gl[3] != 1) {
        free(lgt_p); free(lgt_c); e2e_dlclose(h);
        E2E_FAIL(detail, cap, "z2_lgt_1d_gauss_law mismatch");
    }
    free(lgt_p);
    free(lgt_c);

    double e_tfim = fn_dmrg_tfim(6, 1.0, 16, 6);
    double e_heis = fn_dmrg_heis(4, 1.0, 1.0, 0.0, 16, 6);
    if (e_tfim == DBL_MAX || e_tfim > -7.0 || fabs(e_heis - (-6.4641016)) > 1e-3) {
        e2e_dlclose(h);
        E2E_FAIL(detail, cap, "DMRG mismatch tfim=%g heis4=%g", e_tfim, e_heis);
    }

    moonlab_tdvp_engine_t* tdvp = fn_tdvp_tfim(4, 1.0, 1.0, 2, 8, 0.05, 1, 0.0);
    if (!tdvp) { e2e_dlclose(h); E2E_FAIL(detail, cap, "tdvp_create_tfim failed"); }
    double e0 = fn_tdvp_e(tdvp);
    for (int s = 0; s < 5; ++s) {
        if (fn_tdvp_step(tdvp) != 0) {
            fn_tdvp_free(tdvp); e2e_dlclose(h); E2E_FAIL(detail, cap, "tdvp_step failed");
        }
    }
    double e1 = fn_tdvp_e(tdvp);
    double tn = fn_tdvp_n(tdvp);
    uint32_t steps = fn_tdvp_hsteps(tdvp);
    fn_tdvp_free(tdvp);
    if (fabs(tn - 1.0) > 1e-9 || e1 > e0 + 1e-8 || steps < 5) {
        e2e_dlclose(h);
        E2E_FAIL(detail, cap, "TDVP imag-time failed e0=%g e1=%g norm=%g steps=%u", e0, e1, tn, steps);
    }

    e2e_dlclose(h);
    e2e_set_detail(detail, cap, "CA-MPS <ZZ>=1 DMRG(TFIM6)=%.4f DMRG(Heis4)=%.4f TDVP dE=%.4f",
                   e_tfim, e_heis, e1 - e0);
    return E2E_RC_PASS;
}

static int test_t1_f10_08_annealing(char* detail, size_t cap) {
    char path[512] = {0};
    void* h = open_moonlab_shlib(path, sizeof(path));
    if (!h) {
        e2e_set_detail(detail, cap, "shared library not found");
        return E2E_RC_UNSUPPORTED;
    }

    pfn_anneal_ising_v1 fn_ising1;
    pfn_anneal_qubo_v1 fn_qubo1;
    pfn_anneal_opts_v2 fn_opts2;
    pfn_anneal_ising_v2 fn_ising2;
    RESOLVE(h, fn_ising1, pfn_anneal_ising_v1, "moonlab_anneal_ising_v1", detail, cap);
    RESOLVE(h, fn_qubo1, pfn_anneal_qubo_v1, "moonlab_anneal_qubo_v1", detail, cap);
    RESOLVE(h, fn_opts2, pfn_anneal_opts_v2, "moonlab_anneal_options_v2_default", detail, cap);
    RESOLVE(h, fn_ising2, pfn_anneal_ising_v2, "moonlab_anneal_ising_v2", detail, cap);

    /* 4-qubit ferromagnetic chain: H = -0.1 Z0 - (Z0 Z1 + Z1 Z2 + Z2 Z3) -> |0000> E=-3.1 */
    double h_vec[4] = {-0.1, 0.0, 0.0, 0.0};
    double J[16] = {0};
    J[0*4 + 1] = J[1*4 + 0] = -1.0;
    J[1*4 + 2] = J[2*4 + 1] = -1.0;
    J[2*4 + 3] = J[3*4 + 2] = -1.0;

    moonlab_anneal_summary_v1 sum1;
    memset(&sum1, 0, sizeof(sum1));
    uint64_t samples[32];
    double s_eng[32];
    int rc = fn_ising1(4, h_vec, J, 0.0, 12.0, 120, 32, 42ULL, 2, 1.0, 1.0, 1, &sum1, samples, s_eng);
    if (rc != 0 || fabs(sum1.final_norm - 1.0) > 1e-8 ||
        fabs(sum1.ground_energy - (-3.1)) > 1e-9 ||
        fabs(sum1.best_energy - (-3.1)) > 1e-9 || sum1.success_probability <= 0.4) {
        e2e_dlclose(h);
        E2E_FAIL(detail, cap, "anneal_ising_v1 rc=%d gs=%g best=%g p_succ=%g norm=%g",
                 rc, sum1.ground_energy, sum1.best_energy, sum1.success_probability, sum1.final_norm);
    }

    /* 3-var QUBO: diag(-1, -2, -3) -> x=111 (7) E=-6.0 */
    double Q[9] = {-1, 0, 0, 0, -2, 0, 0, 0, -3};
    moonlab_anneal_summary_v1 sumq;
    memset(&sumq, 0, sizeof(sumq));
    rc = fn_qubo1(3, Q, 0.0, 10.0, 100, 16, 77ULL, 0, 1.0, 1.0, 1, &sumq, NULL, NULL);
    if (rc != 0 || fabs(sumq.ground_energy - (-6.0)) > 1e-9 || sumq.ground_bitstring != 7ULL) {
        e2e_dlclose(h);
        E2E_FAIL(detail, cap, "anneal_qubo_v1 rc=%d gs=%g bit=%llu",
                 rc, sumq.ground_energy, (unsigned long long)sumq.ground_bitstring);
    }

    /* v2 piecewise pause-quench schedule */
    moonlab_anneal_options_v2 opts;
    fn_opts2(&opts);
    moonlab_anneal_knot_v2 knots[4] = {{0.0, 0.0}, {0.3, 0.5}, {0.7, 0.5}, {1.0, 1.0}};
    opts.total_time = 10.0;
    opts.num_steps = 100;
    opts.num_samples = 16;
    opts.seed = 99ULL;
    opts.schedule = 3;
    opts.schedule_knots = knots;
    opts.num_schedule_knots = 4;

    moonlab_anneal_summary_v1 sum2;
    memset(&sum2, 0, sizeof(sum2));
    rc = fn_ising2(4, h_vec, J, 0.0, &opts, &sum2, NULL, NULL);
    if (rc != 0 || fabs(sum2.final_norm - 1.0) > 1e-8 || fabs(sum2.best_energy - (-3.1)) > 1e-6) {
        e2e_dlclose(h);
        E2E_FAIL(detail, cap, "anneal_ising_v2 rc=%d best=%g norm=%g", rc, sum2.best_energy, sum2.final_norm);
    }

    e2e_dlclose(h);
    e2e_set_detail(detail, cap, "ising_v1 E=%.2f(p=%.3f) qubo_v1 E=%.2f ising_v2 E=%.2f",
                   sum1.best_energy, sum1.success_probability, sumq.ground_energy, sum2.best_energy);
    return E2E_RC_PASS;
}

static int test_t2_f10_01_null_invalid_abi(char* detail, size_t cap) {
    char path[512] = {0};
    void* h = open_moonlab_shlib(path, sizeof(path));
    if (!h) {
        e2e_set_detail(detail, cap, "shared library not found");
        return E2E_RC_UNSUPPORTED;
    }

    pfn_get_caps fn_caps;
    pfn_qrng_bytes fn_qrng;
    pfn_vqe_grad fn_vqe_grad;
    pfn_dsigma fn_dsigma;
    pfn_qwz_chern fn_qwz;
    pfn_dmrg_tfim fn_dmrg;
    pfn_status_str fn_str;
    RESOLVE(h, fn_caps, pfn_get_caps, "moonlab_get_runtime_capabilities", detail, cap);
    RESOLVE(h, fn_qrng, pfn_qrng_bytes, "moonlab_qrng_bytes", detail, cap);
    RESOLVE(h, fn_vqe_grad, pfn_vqe_grad, "moonlab_vqe_gradient", detail, cap);
    RESOLVE(h, fn_dsigma, pfn_dsigma, "moonlab_dsigma_metric_curvature", detail, cap);
    RESOLVE(h, fn_qwz, pfn_qwz_chern, "moonlab_qwz_chern", detail, cap);
    RESOLVE(h, fn_dmrg, pfn_dmrg_tfim, "moonlab_dmrg_tfim_energy", detail, cap);
    RESOLVE(h, fn_str, pfn_status_str, "moonlab_status_string", detail, cap);

    uint8_t buf[16] = {0};
    double params[2] = {0.1, 0.2}, grad[2] = {0};
    double zero3[3] = {0, 0, 0}, dx[3] = {1, 0, 0}, dy[3] = {0, 1, 0}, g[4] = {0}, om = 0.0;

    E2E_CHECK(fn_caps(NULL) == -1, detail, cap, "caps(NULL) != -1");
    E2E_CHECK(fn_qrng(NULL, 16) == -1, detail, cap, "qrng(NULL, 16) != -1");
    E2E_CHECK(fn_qrng(buf, 0) == 0, detail, cap, "qrng(buf, 0) != 0");
    E2E_CHECK(fn_vqe_grad(NULL, params, grad, 2) == -1, detail, cap, "vqe_grad(NULL) != -1");
    E2E_CHECK(fn_dsigma(zero3, dx, dy, g, &om) == -2, detail, cap, "dsigma band touching != -2");
    E2E_CHECK(fn_qwz(1.0, 0, NULL) == INT_MIN, detail, cap, "qwz_chern(N=0) != INT_MIN");
    E2E_CHECK(fn_dmrg(1, 1.0, 8, 4) == DBL_MAX, detail, cap, "dmrg_tfim(N=1) != DBL_MAX");
    const char* s = fn_str(-999, -999);
    E2E_CHECK(s != NULL && s[0] != '\0', detail, cap, "status_string(-999,-999) empty");

    e2e_dlclose(h);
    e2e_set_detail(detail, cap, "all NULL/band-touching/out-of-range ABI error contracts verified");
    return E2E_RC_PASS;
}

static int test_t2_f10_13_anneal_tdvp_camps_bounds(char* detail, size_t cap) {
    char path[512] = {0};
    void* h = open_moonlab_shlib(path, sizeof(path));
    if (!h) {
        e2e_set_detail(detail, cap, "shared library not found");
        return E2E_RC_UNSUPPORTED;
    }

    pfn_anneal_ising_v1 fn_ising1;
    pfn_ca_create fn_ca_create;
    pfn_ca_free fn_ca_free;
    pfn_ca_2q fn_ca_cnot;
    pfn_ca_conj fn_ca_conj;
    pfn_tdvp_hist_step fn_tdvp_hist;
    RESOLVE(h, fn_ising1, pfn_anneal_ising_v1, "moonlab_anneal_ising_v1", detail, cap);
    RESOLVE(h, fn_ca_create, pfn_ca_create, "moonlab_ca_mps_create", detail, cap);
    RESOLVE(h, fn_ca_free, pfn_ca_free, "moonlab_ca_mps_free", detail, cap);
    RESOLVE(h, fn_ca_cnot, pfn_ca_2q, "moonlab_ca_mps_cnot", detail, cap);
    RESOLVE(h, fn_ca_conj, pfn_ca_conj, "moonlab_ca_mps_conjugate_pauli", detail, cap);
    RESOLVE(h, fn_tdvp_hist, pfn_tdvp_hist_step, "moonlab_tdvp_history_get_step", detail, cap);

    double hh[2] = {0, 0}, JJ[4] = {0};
    moonlab_anneal_summary_v1 sum;
    E2E_CHECK(fn_ising1(2, hh, JJ, 0.0, 1.0, 10, 0, 1, 0, 1.0, 1.0, 1, NULL, NULL, NULL) == -1,
              detail, cap, "anneal(NULL summary) != -1");
    E2E_CHECK(fn_ising1(0, hh, JJ, 0.0, 1.0, 10, 0, 1, 0, 1.0, 1.0, 1, &sum, NULL, NULL) == -1,
              detail, cap, "anneal(n=0) != -1");
    E2E_CHECK(fn_ising1(2, hh, JJ, 0.0, 1.0, 10, 0, 1, 99, 1.0, 1.0, 1, &sum, NULL, NULL) < 0,
              detail, cap, "anneal(sched=99) did not return negative error");

    E2E_CHECK(fn_ca_create(0, 4) == NULL, detail, cap, "ca_mps_create(0) != NULL");
    moonlab_ca_mps_t* ca = fn_ca_create(2, 4);
    E2E_CHECK(ca != NULL, detail, cap, "ca_mps_create(2) failed");
    E2E_CHECK(fn_ca_cnot(ca, 0, 0) < 0, detail, cap, "ca_mps_cnot(0,0) should fail");
    E2E_CHECK(fn_ca_conj(ca, NULL, NULL, NULL) < 0, detail, cap, "ca_mps_conj(NULL) should fail");
    fn_ca_free(ca);

    E2E_CHECK(fn_tdvp_hist(NULL, 0, NULL, NULL, NULL) == -1, detail, cap, "tdvp_hist(NULL) != -1");

    e2e_dlclose(h);
    e2e_set_detail(detail, cap, "annealing/CA-MPS/TDVP negative/boundary contracts verified");
    return E2E_RC_PASS;
}

int main(int argc, char** argv) {
    static const e2e_case_t cases[] = {
        {"T1-F10-01", test_t1_f10_01_abi_qrng},
        {"T1-F10-05", test_t1_f10_05_mlkem768_dlopen},
        {"T1-F10-06", test_t1_f10_06_topology_qgt},
        {"T1-F10-07", test_t1_f10_07_camps_dmrg_tdvp},
        {"T1-F10-08", test_t1_f10_08_annealing},
        {"T2-F10-01", test_t2_f10_01_null_invalid_abi},
        {"T2-F10-13", test_t2_f10_13_anneal_tdvp_camps_bounds},
    };
    return e2e_run_cli(argc, argv, cases, sizeof(cases) / sizeof(cases[0]));
}
