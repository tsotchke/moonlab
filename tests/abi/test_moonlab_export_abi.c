/**
 * @file test_moonlab_export_abi.c
 * @brief Smoke test for the committed stable ABI surface.
 *
 * This test dlopens libquantumsim at runtime and resolves every symbol
 * declared in `src/applications/moonlab_export.h` via dlsym — exactly as a
 * downstream consumer (e.g. QGTL) would. A regression here means a
 * downstream integration just broke.
 *
 * Exits 0 on success, non-zero with a printed reason on any failure.
 */

#include <stdio.h>
#include <stdint.h>
#include "../../src/applications/moonlab_export.h"
#include "../../src/algorithms/vqe.h"
#include "../../src/utils/quantum_entropy.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <complex.h>
#include <math.h>
#include <limits.h>

#if defined(_WIN32)
#include <windows.h>
static DWORD g_dl_last_error = 0;

static void set_dll_directory_for_path(const char* path) {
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

static const char* dlerror(void) {
    static char buf[512];
    DWORD err = g_dl_last_error;
    g_dl_last_error = 0;
    if (err == 0) return NULL;
    DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM |
                             FORMAT_MESSAGE_IGNORE_INSERTS,
                             NULL, err, 0, buf, sizeof(buf), NULL);
    if (n == 0) {
        snprintf(buf, sizeof(buf), "Win32 error %lu", (unsigned long)err);
    }
    return buf;
}

static void* dlopen(const char* name, int flags) {
    (void)flags;
    if (strchr(name, '\\') || strchr(name, '/')) {
        set_dll_directory_for_path(name);
    }
    HMODULE h = LoadLibraryA(name);
    g_dl_last_error = h ? 0 : GetLastError();
    return (void*)h;
}

static void* dlsym(void* h, const char* name) {
    FARPROC p = GetProcAddress((HMODULE)h, name);
    g_dl_last_error = p ? 0 : GetLastError();
    return (void*)p;
}

static int dlclose(void* h) {
    if (!h) return 0;
    return FreeLibrary((HMODULE)h) ? 0 : 1;
}

#define RTLD_NOW 0
#define RTLD_LOCAL 0
#else
#include <dlfcn.h>
#endif

#define ABI_STEP(name) do { \
    fprintf(stdout, "[abi] %s\n", (name)); \
} while (0)

typedef int (*moonlab_qrng_bytes_fn)(uint8_t* buf, size_t size);
typedef void (*moonlab_abi_version_fn)(int* major, int* minor, int* patch);
typedef int (*moonlab_qwz_chern_fn)(double m, size_t N, double* out_chern);

typedef int (*moonlab_qrng_get_status_fn)(moonlab_qrng_status_t* status);
_Static_assert(sizeof(moonlab_qrng_status_t) == 64, "QRNG status ABI size changed");

typedef pauli_hamiltonian_t *(*vqe_h2_fn)(double);
typedef vqe_ansatz_t *(*vqe_hea_fn)(size_t, size_t);
typedef vqe_optimizer_t *(*vqe_opt_create_fn)(vqe_optimizer_type_t);
typedef quantum_entropy_ctx_t *(*entropy_hw_fn)(void);
typedef void (*entropy_destroy_fn)(quantum_entropy_ctx_t *);
typedef vqe_solver_t *(*vqe_solver_create_fn)(pauli_hamiltonian_t *, vqe_ansatz_t *,
                                             vqe_optimizer_t *, quantum_entropy_ctx_t *);
typedef void (*vqe_solver_free_fn)(vqe_solver_t *);
typedef void (*vqe_ansatz_free_fn)(vqe_ansatz_t *);
typedef void (*vqe_optimizer_free_fn)(vqe_optimizer_t *);
typedef void (*vqe_hamiltonian_free_fn)(pauli_hamiltonian_t *);

static const char* const LIB_CANDIDATES[] = {
#if defined(_WIN32)
    "libquantumsim.dll",
    "quantumsim.dll",
#else
    "libquantumsim.dylib",
    "libquantumsim.0.dylib",
    "libquantumsim.so",
    "libquantumsim.so.0",
#endif
    NULL,
};

static void* open_library(void) {
    const char* configured = getenv("MOONLAB_QUANTUMSIM_LIBRARY");
    if (configured && configured[0] != '\0') {
        void* h = dlopen(configured, RTLD_NOW | RTLD_LOCAL);
        if (h) {
            fprintf(stdout, "opened %s\n", configured);
            return h;
        }
        fprintf(stderr, "configured library failed: %s\n", dlerror());
    }
    for (const char* const* name = LIB_CANDIDATES; *name; ++name) {
        void* h = dlopen(*name, RTLD_NOW | RTLD_LOCAL);
        if (h) {
            fprintf(stdout, "opened %s\n", *name);
            return h;
        }
    }
    return NULL;
}

#if defined(__linux__)
#ifndef RTLD_NOLOAD
#error "Linux ABI lifecycle coverage requires RTLD_NOLOAD"
#endif

static void* open_resident_library(void) {
    const char* configured = getenv("MOONLAB_QUANTUMSIM_LIBRARY");
    if (configured && configured[0] != '\0') {
        /* The configured path is authoritative. Falling back to a generic
         * soname here could find a different resident libquantumsim and mask
         * physical unload of the exact DSO the lifecycle test opened. */
        return dlopen(configured, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
    }
    for (const char* const* name = LIB_CANDIDATES; *name; ++name) {
        void* h = dlopen(*name, RTLD_NOW | RTLD_LOCAL | RTLD_NOLOAD);
        if (h) return h;
    }
    return NULL;
}

static int test_configured_path_authority(void) {
    const char* configured = getenv("MOONLAB_QUANTUMSIM_LIBRARY");
    if (!configured || configured[0] == '\0') return 0;

    char* saved = strdup(configured);
    if (!saved) {
        fprintf(stderr, "lifecycle setup: could not copy configured DSO path\n");
        return 1;
    }

    const char* missing =
        "/__moonlab_lifecycle_missing__/libquantumsim.so";
    if (setenv("MOONLAB_QUANTUMSIM_LIBRARY", missing, 1) != 0) {
        fprintf(stderr, "lifecycle setup: could not install missing DSO path\n");
        free(saved);
        return 1;
    }

    dlerror();
    void* unexpected = open_resident_library();
    int restore_failed =
        setenv("MOONLAB_QUANTUMSIM_LIBRARY", saved, 1) != 0;
    free(saved);

    if (unexpected) {
        dlclose(unexpected);
        fprintf(stderr,
                "lifecycle setup: configured missing DSO path fell back to "
                "a generic resident library\n");
        return 1;
    }
    if (restore_failed) {
        fprintf(stderr, "lifecycle setup: could not restore configured DSO path\n");
        return 1;
    }
    return 0;
}

static int probe_lifecycle_apis(void* h,
                                int expected_major,
                                int expected_minor,
                                int expected_patch,
                                const char* phase,
                                int cycle) {
    dlerror();
    moonlab_abi_version_fn version =
        (moonlab_abi_version_fn)dlsym(h, "moonlab_abi_version");
    const char* version_error = dlerror();
    if (!version || version_error) {
        fprintf(stderr,
                "lifecycle cycle %d (%s): dlsym(moonlab_abi_version) "
                "failed: %s\n",
                cycle, phase, version_error ? version_error : "null");
        return 1;
    }

    dlerror();
    moonlab_qrng_bytes_fn qrng =
        (moonlab_qrng_bytes_fn)dlsym(h, "moonlab_qrng_bytes");
    const char* qrng_error = dlerror();
    if (!qrng || qrng_error) {
        fprintf(stderr,
                "lifecycle cycle %d (%s): dlsym(moonlab_qrng_bytes) "
                "failed: %s\n",
                cycle, phase, qrng_error ? qrng_error : "null");
        return 1;
    }

    int major = -1, minor = -1, patch = -1;
    version(&major, &minor, &patch);
    if (major != expected_major || minor != expected_minor ||
        patch != expected_patch) {
        fprintf(stderr,
                "lifecycle cycle %d (%s): ABI version changed from %d.%d.%d "
                "to %d.%d.%d\n",
                cycle, phase,
                expected_major, expected_minor, expected_patch,
                major, minor, patch);
        return 1;
    }

    uint8_t sample[8];
    if (qrng(sample, sizeof sample) != 0) {
        fprintf(stderr,
                "lifecycle cycle %d (%s): moonlab_qrng_bytes failed\n",
                cycle, phase);
        return 1;
    }
    return 0;
}

static int test_linux_resident_lifecycle(void** handle_io) {
    enum { LIFECYCLE_CYCLES = 3 };
    void* h = *handle_io;

    if (test_configured_path_authority() != 0) return 1;

    dlerror();
    moonlab_abi_version_fn version =
        (moonlab_abi_version_fn)dlsym(h, "moonlab_abi_version");
    const char* version_error = dlerror();
    if (!version || version_error) {
        fprintf(stderr, "lifecycle setup: dlsym(moonlab_abi_version) failed: %s\n",
                version_error ? version_error : "null");
        return 1;
    }

    int expected_major = -1, expected_minor = -1, expected_patch = -1;
    version(&expected_major, &expected_minor, &expected_patch);

    for (int cycle = 1; cycle <= LIFECYCLE_CYCLES; ++cycle) {
        if (dlclose(h) != 0) {
            fprintf(stderr, "lifecycle cycle %d: dlclose failed: %s\n",
                    cycle, dlerror());
            return 1;
        }
        h = NULL;
        *handle_io = NULL;

        /* RTLD_NOLOAD is the assertion that this is NODELETE residency, not
         * a successful unload followed by a fresh load that hides teardown
         * defects. It must find the exact configured DSO after the last
         * consumer handle was closed. */
        void* resident = open_resident_library();
        if (!resident) {
            fprintf(stderr,
                    "lifecycle cycle %d: library was physically unloaded; "
                    "ELF NODELETE residency is missing (%s)\n",
                    cycle, dlerror());
            return 1;
        }

        int failures = probe_lifecycle_apis(
            resident, expected_major, expected_minor, expected_patch,
            "resident-after-close", cycle);
        if (dlclose(resident) != 0) {
            fprintf(stderr,
                    "lifecycle cycle %d: closing RTLD_NOLOAD handle failed: %s\n",
                    cycle, dlerror());
            failures++;
        }

        h = open_library();
        if (!h) {
            fprintf(stderr, "lifecycle cycle %d: reopen failed: %s\n",
                    cycle, dlerror());
            return failures + 1;
        }
        *handle_io = h;
        failures += probe_lifecycle_apis(
            h, expected_major, expected_minor, expected_patch,
            "reopened", cycle);
        if (failures) return failures;
    }

    fprintf(stdout,
            "Linux resident lifecycle OK (%d dlclose/RTLD_NOLOAD/reopen cycles)\n",
            LIFECYCLE_CYCLES);
    return 0;
}
#endif

static int test_version(void* h) {
    dlerror();
    moonlab_abi_version_fn fn =
        (moonlab_abi_version_fn)dlsym(h, "moonlab_abi_version");
    const char* err = dlerror();
    if (!fn || err) {
        fprintf(stderr, "dlsym(moonlab_abi_version) failed: %s\n",
                err ? err : "null");
        return 1;
    }

    int major = -1, minor = -1, patch = -1;
    fn(&major, &minor, &patch);
    if (major < 0 || minor < 0 || patch < 0) {
        fprintf(stderr, "moonlab_abi_version returned negative components: "
                        "%d.%d.%d\n", major, minor, patch);
        return 1;
    }
    if (major != 1 || minor != 0 || patch != 0) {
        fprintf(stderr, "moonlab_abi_version = %d.%d.%d, expected 1.0.0\n",
                major, minor, patch);
        return 1;
    }
    fprintf(stdout, "ABI version: %d.%d.%d\n", major, minor, patch);

    /* Accept a NULL-tolerant call shape. */
    fn(NULL, NULL, NULL);
    return 0;
}

static int test_qrng(void* h) {
    dlerror();
    moonlab_qrng_bytes_fn fn =
        (moonlab_qrng_bytes_fn)dlsym(h, "moonlab_qrng_bytes");
    const char* err = dlerror();
    if (!fn || err) {
        fprintf(stderr, "dlsym(moonlab_qrng_bytes) failed: %s\n",
                err ? err : "null");
        return 1;
    }

    /* Zero-size call must succeed and not touch the buffer. */
    if (fn(NULL, 0) != 0) {
        fprintf(stderr, "moonlab_qrng_bytes(NULL, 0) did not succeed\n");
        return 1;
    }

    /* NULL buffer with nonzero size must fail gracefully. */
    if (fn(NULL, 16) == 0) {
        fprintf(stderr, "moonlab_qrng_bytes(NULL, 16) must reject NULL buf\n");
        return 1;
    }

    /* Draw some bytes and verify they are not all zero (entropy sanity). */
    uint8_t buf[64];
    memset(buf, 0, sizeof buf);
    int rc = fn(buf, sizeof buf);
    if (rc != 0) {
        fprintf(stderr, "moonlab_qrng_bytes(buf, 64) returned %d\n", rc);
        return 1;
    }

    int nonzero = 0;
    for (size_t i = 0; i < sizeof buf; ++i) {
        if (buf[i] != 0) { nonzero = 1; break; }
    }
    if (!nonzero) {
        fprintf(stderr, "moonlab_qrng_bytes produced an all-zero 64B block\n");
        return 1;
    }

    /* A second draw must differ from the first (probabilistically — a
     * 64-byte collision has vanishing probability for a functioning
     * source). */
    uint8_t buf2[64];
    memset(buf2, 0, sizeof buf2);
    if (fn(buf2, sizeof buf2) != 0) {
        fprintf(stderr, "second moonlab_qrng_bytes draw failed\n");
        return 1;
    }
    if (memcmp(buf, buf2, sizeof buf) == 0) {
        fprintf(stderr,
                "two consecutive 64B draws produced identical output — "
                "the QRNG appears broken\n");
        return 1;
    }

    fprintf(stdout, "QRNG draws look healthy (64B + 64B, distinct, non-zero)\n");
    return 0;
}

static int test_qrng_status(void* h) {
    dlerror();
    moonlab_qrng_get_status_fn fn =
        (moonlab_qrng_get_status_fn)dlsym(h, "moonlab_qrng_get_status");
    const char* err = dlerror();
    if (!fn || err) {
        fprintf(stderr, "dlsym(moonlab_qrng_get_status) failed: %s\n",
                err ? err : "null");
        return 1;
    }
    if (fn(NULL) == 0) {
        fprintf(stderr, "moonlab_qrng_get_status(NULL) must reject NULL\n");
        return 1;
    }

    moonlab_qrng_status_t status;
    memset(&status, 0, sizeof(status));
    if (fn(&status) != 0) {
        fprintf(stderr, "moonlab_qrng_get_status failed\n");
        return 1;
    }
    const uint64_t required = UINT64_C(0x1f); /* Capability bits 0..4. */
    if (status.struct_size != sizeof(status) || status.api_version != 1 ||
        (status.capabilities & required) != required) {
        fprintf(stderr,
                "QRNG status contract mismatch: size=%u api=%u caps=0x%llx\n",
                status.struct_size, status.api_version,
                (unsigned long long)status.capabilities);
        return 1;
    }
    if (status.bell_tests_performed == 0 ||
        status.bell_tests_passed != status.bell_tests_performed ||
        status.minimum_chsh <= 2.0) {
        fprintf(stderr,
                "QRNG Bell epoch status unhealthy: tests=%llu pass=%llu min=%.4f\n",
                (unsigned long long)status.bell_tests_performed,
                (unsigned long long)status.bell_tests_passed,
                status.minimum_chsh);
        return 1;
    }
    if ((status.capabilities & (UINT64_C(1) << 6)) != 0 ||
        (status.capabilities & (UINT64_C(1) << 7)) != 0) {
        fprintf(stderr, "QRNG status overclaims DI or FIPS validation\n");
        return 1;
    }
    fprintf(stdout, "QRNG status ABI OK (caps=0x%llx, CHSH min=%.4f)\n",
            (unsigned long long)status.capabilities, status.minimum_chsh);
    return 0;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);

    ABI_STEP("open library");
    void* h = open_library();
    if (!h) {
        fprintf(stderr,
                "could not dlopen libquantumsim; tried: ");
        for (const char* const* name = LIB_CANDIDATES; *name; ++name) {
            fprintf(stderr, "%s%s", *name, *(name + 1) ? ", " : "\n");
        }
        fprintf(stderr, "dlerror: %s\n", dlerror());
        return 1;
    }

    int failures = 0;
    ABI_STEP("version");
    failures += test_version(h);
    ABI_STEP("qrng");
    failures += test_qrng(h);
    ABI_STEP("qrng status");
    failures += test_qrng_status(h);

    /* moonlab_qwz_chern: topological / trivial phases of QWZ. */
    ABI_STEP("qwz chern");
    dlerror();
    moonlab_qwz_chern_fn qwz =
        (moonlab_qwz_chern_fn)dlsym(h, "moonlab_qwz_chern");
    if (!qwz || dlerror()) {
        fprintf(stderr, "dlsym(moonlab_qwz_chern) failed\n");
        failures++;
    } else {
        double c;
        int ct = qwz(+1.0, 32, &c);
        if (ct != -1) {
            fprintf(stderr, "moonlab_qwz_chern(m=+1) = %d (raw %.3f), "
                    "expected -1\n", ct, c);
            failures++;
        }
        int cz = qwz(+3.0, 32, NULL);
        if (cz != 0) {
            fprintf(stderr, "moonlab_qwz_chern(m=+3) = %d, expected 0\n", cz);
            failures++;
        }
        if (!failures) fprintf(stdout, "moonlab_qwz_chern OK\n");
    }

    /* CA-MPS ABI surface: probe the create / Clifford / non-Clifford /
     * observable entry points.  Don't drive a full simulation -- the
     * goal is verifying the symbols are exported with the documented
     * signatures.  Two-qubit Bell-state round-trip pins the most-used
     * shape (H + CNOT, then <Z_0 Z_1> = +1 on the +Phi+ Bell state). */
    ABI_STEP("ca-mps bell");
    typedef moonlab_ca_mps_t *(*camps_create_fn)(uint32_t, uint32_t);
    typedef void (*camps_free_fn)(moonlab_ca_mps_t *);
    typedef int (*camps_q_fn)(moonlab_ca_mps_t *, uint32_t);
    typedef int (*camps_cc_fn)(moonlab_ca_mps_t *, uint32_t, uint32_t);
    typedef int (*camps_expect_fn)(const moonlab_ca_mps_t *, const uint8_t *, double _Complex *);

    dlerror();
    camps_create_fn  camps_create  = (camps_create_fn)  dlsym(h, "moonlab_ca_mps_create");
    camps_free_fn    camps_free    = (camps_free_fn)    dlsym(h, "moonlab_ca_mps_free");
    camps_q_fn       camps_h       = (camps_q_fn)       dlsym(h, "moonlab_ca_mps_h");
    camps_cc_fn      camps_cnot    = (camps_cc_fn)      dlsym(h, "moonlab_ca_mps_cnot");
    camps_expect_fn  camps_expect  = (camps_expect_fn)  dlsym(h, "moonlab_ca_mps_expect_pauli");

    if (!camps_create || !camps_free || !camps_h || !camps_cnot || !camps_expect) {
        fprintf(stderr, "dlsym for CA-MPS ABI symbols failed\n");
        failures++;
    } else {
        void* s = camps_create(2, 4);
        if (!s) {
            fprintf(stderr, "moonlab_ca_mps_create(2, 4) returned NULL\n");
            failures++;
        } else {
            (void)camps_h(s, 0);          /* prepare Bell state |Phi+> */
            (void)camps_cnot(s, 0, 1);
            uint8_t zz[2] = {3, 3};       /* Z_0 Z_1 */
            double _Complex e = 0.0;
            int rc = camps_expect(s, zz, &e);
            if (rc != 0) {
                fprintf(stderr, "expect_pauli rc = %d\n", rc); failures++;
            } else {
                double diff = creal(e) - 1.0;
                if (diff < 0) diff = -diff;
                if (diff > 1e-12) {
                    fprintf(stderr, "Bell <Z_0 Z_1> = %.6f, expected +1\n", creal(e));
                    failures++;
                } else {
                    fprintf(stdout, "moonlab_ca_mps_* (Bell <ZZ> = %.6f) OK\n", creal(e));
                }
            }
            camps_free(s);
        }
    }

    /* CA-MPS conjugate_pauli (since 0.2.4): get back Q_k = D^dagger P D
     * for the current Clifford D in the state.  Probe with D = identity
     * (default after create) so Q_k must equal the input string and the
     * phase is 0. */
    ABI_STEP("ca-mps conjugate_pauli");
    typedef int (*camps_conj_fn)(const moonlab_ca_mps_t *, const uint8_t *, uint8_t *, int *);
    dlerror();
    camps_conj_fn camps_conj =
        (camps_conj_fn)dlsym(h, "moonlab_ca_mps_conjugate_pauli");
    if (!camps_conj) {
        fprintf(stderr, "dlsym(moonlab_ca_mps_conjugate_pauli) failed\n");
        failures++;
    } else if (camps_create) {
        void* s = camps_create(3, 4);
        if (!s) {
            fprintf(stderr, "moonlab_ca_mps_create(3,4) NULL for conj probe\n");
            failures++;
        } else {
            uint8_t in_p[3] = {1, 2, 3};   /* X Y Z */
            uint8_t out_p[3] = {0, 0, 0};
            int phase = -1;
            int rc = camps_conj(s, in_p, out_p, &phase);
            if (rc != 0 || out_p[0] != 1 || out_p[1] != 2 || out_p[2] != 3 ||
                phase != 0) {
                fprintf(stderr,
                        "conjugate_pauli (D=I): rc=%d out=[%u,%u,%u] phase=%d\n",
                        rc, out_p[0], out_p[1], out_p[2], phase);
                failures++;
            } else {
                fprintf(stdout, "moonlab_ca_mps_conjugate_pauli OK\n");
            }
            camps_free(s);
        }
    }

    /* var-D entry points (v0.2.1 + v0.2.4): probe both symbols are
     * exported.  Don't actually run them (they're tested elsewhere) --
     * just verify that bindings consumers (QGTL, lilirrep) can resolve
     * them. */
    ABI_STEP("ca-mps var-d symbols");
    dlerror();
    void* var_d_run_sym    = dlsym(h, "moonlab_ca_mps_var_d_run");
    void* var_d_run_v2_sym = dlsym(h, "moonlab_ca_mps_var_d_run_v2");
    if (!var_d_run_sym) {
        fprintf(stderr, "dlsym(moonlab_ca_mps_var_d_run) failed\n");
        failures++;
    } else if (!var_d_run_v2_sym) {
        fprintf(stderr, "dlsym(moonlab_ca_mps_var_d_run_v2) failed\n");
        failures++;
    } else {
        fprintf(stdout, "moonlab_ca_mps_var_d_run + var_d_run_v2 OK\n");
    }

    /* DMRG scalar entry point: TFIM ground-state energy at g = 1
     * (the quantum critical point), N = 8 chain, chi = 16, 5 sweeps.
     * Per-site energy at the critical point is ~ -4/pi for large N;
     * for N = 8 with periodic BCs we accept anything in [-1.3, -1.0]
     * per site, which is generous and only catches gross regressions
     * (a returned 0, +inf, or DBL_MAX). */
    ABI_STEP("dmrg tfim");
    typedef double (*dmrg_tfim_fn)(uint32_t, double, uint32_t, uint32_t);
    dlerror();
    dmrg_tfim_fn dmrg_tfim = (dmrg_tfim_fn)dlsym(h, "moonlab_dmrg_tfim_energy");
    if (!dmrg_tfim) {
        fprintf(stderr, "dlsym(moonlab_dmrg_tfim_energy) failed\n");
        failures++;
    } else {
        double E = dmrg_tfim(/*N=*/8, /*g=*/1.0, /*chi=*/16, /*sweeps=*/5);
        if (E >= 1e30) {
            fprintf(stderr, "moonlab_dmrg_tfim_energy returned sentinel %.3e\n", E);
            failures++;
        } else {
            double e_per_site = E / 8.0;
            if (e_per_site < -1.3 || e_per_site > -1.0) {
                fprintf(stderr, "moonlab_dmrg_tfim_energy/N = %.4f outside "
                        "expected [-1.3, -1.0]\n", e_per_site);
                failures++;
            } else {
                fprintf(stdout, "moonlab_dmrg_tfim_energy(N=8, g=1) = %.4f "
                        "(%.4f / site) OK\n", E, e_per_site);
            }
        }
    }

    /* DMRG Heisenberg: isotropic OBC chain N = 8, J = 1, Delta = 1,
     * h = 0.  The MPO uses Pauli convention (X.X + Y.Y + Z.Z per bond),
     * so the OBC ground-state energy from direct ED is -13.4997.  DMRG
     * with chi = 32, 8 sweeps converges to that within 1e-3.  Accept
     * [-13.6, -13.4] as the smoke band. */
    ABI_STEP("dmrg heisenberg");
    typedef double (*dmrg_heis_fn)(uint32_t, double, double, double,
                                    uint32_t, uint32_t);
    dlerror();
    dmrg_heis_fn dmrg_heis =
        (dmrg_heis_fn)dlsym(h, "moonlab_dmrg_heisenberg_energy");
    if (!dmrg_heis) {
        fprintf(stderr, "dlsym(moonlab_dmrg_heisenberg_energy) failed\n");
        failures++;
    } else {
        double E = dmrg_heis(/*N=*/8, /*J=*/1.0, /*Delta=*/1.0, /*h=*/0.0,
                             /*chi=*/32, /*sweeps=*/8);
        if (E >= 1e30) {
            fprintf(stderr, "moonlab_dmrg_heisenberg_energy returned sentinel %.3e\n", E);
            failures++;
        } else if (E > -13.4 || E < -13.6) {
            fprintf(stderr, "moonlab_dmrg_heisenberg_energy = %.4f outside "
                    "[-13.6, -13.4] (OBC ED = -13.4997)\n", E);
            failures++;
        } else {
            fprintf(stdout, "moonlab_dmrg_heisenberg_energy(N=8) = %.4f OK\n", E);
        }
    }

    /* moonlab_z2_lgt_1d_build + moonlab_z2_lgt_1d_gauss_law: probe the
     * 1+1D Z2 LGT Pauli-sum and Gauss-law accessors, new in 0.2.1. */
    ABI_STEP("z2 lgt");
    typedef int (*z2_build_fn)(uint32_t, double, double, double, double,
                                uint8_t**, double**, uint32_t*, uint32_t*);
    typedef int (*z2_gauss_fn)(uint32_t, uint32_t, uint8_t*);
    dlerror();
    z2_build_fn z2_build = (z2_build_fn)dlsym(h, "moonlab_z2_lgt_1d_build");
    z2_gauss_fn z2_gauss = (z2_gauss_fn)dlsym(h, "moonlab_z2_lgt_1d_gauss_law");
    if (!z2_build || !z2_gauss) {
        fprintf(stderr, "dlsym(moonlab_z2_lgt_1d_*) failed: %s\n",
                dlerror() ? dlerror() : "(null)");
        failures++;
    } else {
        uint8_t* paulis = NULL;
        double*  coeffs = NULL;
        uint32_t T = 0, nq = 0;
        int rc = z2_build(/*N=*/4, /*t=*/1.0, /*h=*/0.5, /*m=*/0.0,
                           /*lambda=*/0.0, &paulis, &coeffs, &T, &nq);
        if (rc != 0 || nq != 7 || T == 0) {
            fprintf(stderr,
                    "moonlab_z2_lgt_1d_build N=4 wrong: rc=%d nq=%u T=%u\n",
                    rc, nq, T);
            failures++;
        } else {
            fprintf(stdout, "moonlab_z2_lgt_1d_build N=4: nq=%u T=%u OK\n",
                    nq, T);
        }
        free(paulis);
        free(coeffs);

        uint8_t gx[7] = {0};
        rc = z2_gauss(/*N=*/4, /*site_x=*/1, gx);
        /* G_1 = X_1 Z_2 X_3 -> bytes 0,1,3,1,0,0,0 (X=1, Z=3). */
        if (rc != 0 || gx[1] != 1 || gx[2] != 3 || gx[3] != 1) {
            fprintf(stderr,
                    "moonlab_z2_lgt_1d_gauss_law: layout wrong (rc=%d, "
                    "got %u %u %u %u %u %u %u)\n",
                    rc, gx[0], gx[1], gx[2], gx[3], gx[4], gx[5], gx[6]);
            failures++;
        } else {
            fprintf(stdout, "moonlab_z2_lgt_1d_gauss_law N=4 site=1 OK\n");
        }
    }

    ABI_STEP("QGTL runtime primitives");
    const char *runtime_symbols[] = {
        "entropy_util_hardware_available", "entropy_util_hardware_bytes",
        "entropy_util_os_bytes", "entropy_util_generate",
        "qsim_config_global", "qsim_config_init", "qsim_config_cleanup"
    };
    for (size_t i = 0; i < sizeof(runtime_symbols) / sizeof(runtime_symbols[0]); ++i) {
        if (!dlsym(h, runtime_symbols[i])) {
            fprintf(stderr, "missing runtime symbol %s\n", runtime_symbols[i]);
            ++failures;
        }
    }

    /* moonlab_status_string: probe the diagnostic stringifier. */
    ABI_STEP("status string");
    typedef const char* (*status_fn)(int, int);
    dlerror();
    status_fn status = (status_fn)dlsym(h, "moonlab_status_string");
    if (!status) {
        fprintf(stderr, "dlsym(moonlab_status_string) failed\n");
        failures++;
    } else {
        const char* ok = status(/*module=GENERIC=*/0, /*status=SUCCESS=*/0);
        const char* err = status(/*module=CA_MPS=*/1, /*status=INVALID=*/-1);
        if (!ok || !err || strcmp(ok, "SUCCESS") != 0 ||
            strcmp(err, "ERR_INVALID") != 0) {
            fprintf(stderr,
                    "moonlab_status_string: unexpected (%s, %s)\n",
                    ok ? ok : "(null)", err ? err : "(null)");
            failures++;
        } else {
            fprintf(stdout, "moonlab_status_string OK\n");
        }
    }

    /* moonlab_ca_mps_var_d_run + moonlab_ca_mps_gauge_warmstart:
     * dlsym-find the new ABI entry points (don't run them; the
     * existing CA-MPS handle creation is already exercised by
     * test_qrng's CA-MPS API probes elsewhere). */
    ABI_STEP("gauge warmstart symbol");
    if (!dlsym(h, "moonlab_ca_mps_var_d_run")) {
        fprintf(stderr, "dlsym(moonlab_ca_mps_var_d_run) failed\n");
        failures++;
    } else {
        fprintf(stdout, "moonlab_ca_mps_var_d_run dlsym OK\n");
    }
    if (!dlsym(h, "moonlab_ca_mps_gauge_warmstart")) {
        fprintf(stderr, "dlsym(moonlab_ca_mps_gauge_warmstart) failed\n");
        failures++;
    } else {
        fprintf(stdout, "moonlab_ca_mps_gauge_warmstart dlsym OK\n");
    }

    /* v0.4.1 adaptive-bond TDVP ABI: dlsym every entry point and run
     * a TFIM imag-time short evolve end-to-end to pin the full create
     * -> step -> history -> free lifecycle. */
    ABI_STEP("tdvp");
    typedef moonlab_tdvp_engine_t *(*tdvp_create_tfim_fn)(uint32_t, double, double, uint32_t, uint32_t, double, int, double);
    typedef moonlab_tdvp_engine_t *(*tdvp_create_heis_fn)(uint32_t, double, double, double, uint32_t, uint32_t, double, int, double);
    typedef int (*tdvp_step_fn)(moonlab_tdvp_engine_t *);
    typedef int (*tdvp_evolve_to_fn)(moonlab_tdvp_engine_t *, double);
    typedef double (*tdvp_dbl_fn)(const moonlab_tdvp_engine_t *);
    typedef uint32_t (*tdvp_u32_fn)(const moonlab_tdvp_engine_t *);
    typedef uint32_t (*tdvp_bond_fn)(const moonlab_tdvp_engine_t *, uint32_t);
    typedef int (*tdvp_hist_step_fn)(const moonlab_tdvp_engine_t *, uint32_t, double *, double *, double *);
    typedef int (*tdvp_hist_chi_fn)(const moonlab_tdvp_engine_t *, uint32_t, uint32_t *, uint32_t);
    typedef void (*tdvp_free_fn)(moonlab_tdvp_engine_t *);

    tdvp_create_tfim_fn create_tfim =
        (tdvp_create_tfim_fn)dlsym(h, "moonlab_tdvp_create_tfim");
    tdvp_create_heis_fn create_heis =
        (tdvp_create_heis_fn)dlsym(h, "moonlab_tdvp_create_heisenberg");
    tdvp_step_fn step_fn =
        (tdvp_step_fn)dlsym(h, "moonlab_tdvp_step");
    tdvp_evolve_to_fn evolve_to =
        (tdvp_evolve_to_fn)dlsym(h, "moonlab_tdvp_evolve_to");
    tdvp_dbl_fn cur_time =
        (tdvp_dbl_fn)dlsym(h, "moonlab_tdvp_current_time");
    tdvp_dbl_fn cur_energy =
        (tdvp_dbl_fn)dlsym(h, "moonlab_tdvp_current_energy");
    tdvp_dbl_fn cur_norm =
        (tdvp_dbl_fn)dlsym(h, "moonlab_tdvp_current_norm");
    tdvp_u32_fn cur_chi =
        (tdvp_u32_fn)dlsym(h, "moonlab_tdvp_current_max_bond_dim");
    tdvp_u32_fn nbonds =
        (tdvp_u32_fn)dlsym(h, "moonlab_tdvp_num_bonds");
    tdvp_bond_fn bond_chi =
        (tdvp_bond_fn)dlsym(h, "moonlab_tdvp_bond_chi");
    tdvp_u32_fn hist_steps =
        (tdvp_u32_fn)dlsym(h, "moonlab_tdvp_history_num_steps");
    tdvp_hist_step_fn hist_step =
        (tdvp_hist_step_fn)dlsym(h, "moonlab_tdvp_history_get_step");
    tdvp_hist_chi_fn hist_chi =
        (tdvp_hist_chi_fn)dlsym(h, "moonlab_tdvp_history_get_bond_chi");
    tdvp_free_fn engine_free =
        (tdvp_free_fn)dlsym(h, "moonlab_tdvp_engine_free");

    if (!create_tfim || !create_heis || !step_fn || !evolve_to ||
        !cur_time || !cur_energy || !cur_norm || !cur_chi ||
        !nbonds || !bond_chi || !hist_steps || !hist_step ||
        !hist_chi || !engine_free) {
        fprintf(stderr,
                "dlsym for one or more moonlab_tdvp_* symbols failed\n");
        failures++;
    } else {
        /* Drive a TFIM imag-time evolution at critical g = 1 with the
         * adaptive controller on.  Just three steps -- this is an ABI
         * smoke, not a physics test (the physics is covered by
         * tests/unit/test_tdvp_adaptive_tfim_ground.c). */
        void *engine = create_tfim(
            /*N=*/8, /*J=*/1.0, /*h=*/1.0,
            /*chi_init=*/8, /*chi_max=*/32, /*dt=*/0.05,
            /*imag_time=*/1, /*adaptive_target_entropy=*/1e-3);
        if (!engine) {
            fprintf(stderr, "moonlab_tdvp_create_tfim returned NULL\n");
            failures++;
        } else {
            int rc = step_fn(engine);
            if (rc != 0) {
                fprintf(stderr, "moonlab_tdvp_step rc=%d\n", rc);
                failures++;
            }
            rc = evolve_to(engine, cur_time(engine) + 0.1);
            if (rc != 0) {
                fprintf(stderr, "moonlab_tdvp_evolve_to rc=%d\n", rc);
                failures++;
            }
            uint32_t steps = hist_steps(engine);
            if (steps == 0) {
                fprintf(stderr, "tdvp history empty after step+evolve\n");
                failures++;
            }
            double t = 0, e = 0, n = 0;
            if (hist_step(engine, 0, &t, &e, &n) != 0) {
                fprintf(stderr, "hist_step(0) failed\n");
                failures++;
            }
            uint32_t nb = nbonds(engine);
            if (nb != 7) {
                fprintf(stderr, "nbonds expected 7, got %u\n", nb);
                failures++;
            }
            /* Bond-chi readback. */
            uint32_t buf[7] = {0};
            if (hist_chi(engine, steps - 1, buf, 7) != 0) {
                fprintf(stderr, "hist_chi readback failed\n");
                failures++;
            }
            /* Adaptive controller is on; at least one bond should have
             * received a non-zero chi assignment. */
            uint32_t any_nonzero = 0;
            for (uint32_t b = 0; b < 7; b++) any_nonzero |= buf[b];
            if (any_nonzero == 0) {
                fprintf(stderr,
                        "all per-bond chi readings are zero with "
                        "adaptive controller enabled\n");
                failures++;
            }
            /* Current-energy / norm should be finite. */
            double E = cur_energy(engine);
            double N = cur_norm(engine);
            uint32_t MaxChi = cur_chi(engine);
            if (!(E == E) || !(N == N) || MaxChi == 0) {
                fprintf(stderr,
                        "current accessors: E=%g N=%g MaxChi=%u\n",
                        E, N, MaxChi);
                failures++;
            }
            engine_free(engine);

            /* Also exercise Heisenberg constructor + legacy
             * (adaptive_target_entropy = 0) path. */
            void *eh = create_heis(/*N=*/6, /*J=*/1.0, /*Delta=*/1.0,
                                    /*h=*/0.0, /*chi_init=*/8,
                                    /*chi_max=*/16, /*dt=*/0.05,
                                    /*imag_time=*/0,
                                    /*adaptive=*/0.0);
            if (!eh) {
                fprintf(stderr,
                        "moonlab_tdvp_create_heisenberg (legacy) returned NULL\n");
                failures++;
            } else {
                if (step_fn(eh) != 0) {
                    fprintf(stderr, "Heisenberg legacy step failed\n");
                    failures++;
                }
                engine_free(eh);
            }
            if (!failures) {
                fprintf(stdout, "moonlab_tdvp_* ABI smoke OK\n");
            }
        }
    }

    /* v1.1.0 / ABI 0.4.0 exact VQE gradient: resolve the stable entry,
     * build an H2 hardware-efficient solver through the exported
     * lower-level surface, and pin (a) argument validation, (b) exact
     * agreement with a central finite difference of vqe_compute_energy.
     * The finite difference is a TEST-ONLY cross-check: the library
     * path under test is adjoint autograd / parameter-shift, never FD. */
    ABI_STEP("vqe gradient");
    {
        typedef double (*vqe_energy_fn)(vqe_solver_t *, const double *);
        typedef int (*vqe_grad_fn)(moonlab_vqe_solver_t *, const double *, double *, size_t);

        dlerror();
        vqe_grad_fn vqe_grad = (vqe_grad_fn)dlsym(h, "moonlab_vqe_gradient");
        if (!vqe_grad) {
            fprintf(stderr, "dlsym(moonlab_vqe_gradient) failed: %s\n",
                    dlerror());
            failures++;
        } else {
            vqe_h2_fn h2 = (vqe_h2_fn)dlsym(h, "vqe_create_h2_hamiltonian");
            vqe_hea_fn hea =
                (vqe_hea_fn)dlsym(h, "vqe_create_hardware_efficient_ansatz");
            vqe_opt_create_fn opt_create =
                (vqe_opt_create_fn)dlsym(h, "vqe_optimizer_create");
            entropy_hw_fn entropy_hw =
                (entropy_hw_fn)dlsym(h, "quantum_entropy_ctx_create_hw");
            entropy_destroy_fn entropy_destroy =
                (entropy_destroy_fn)dlsym(h, "quantum_entropy_ctx_destroy");
            vqe_solver_create_fn solver_create =
                (vqe_solver_create_fn)dlsym(h, "vqe_solver_create");
            vqe_solver_free_fn solver_free = (vqe_solver_free_fn)dlsym(h, "vqe_solver_free");
            vqe_ansatz_free_fn ansatz_free = (vqe_ansatz_free_fn)dlsym(h, "vqe_ansatz_free");
            vqe_optimizer_free_fn opt_free = (vqe_optimizer_free_fn)dlsym(h, "vqe_optimizer_free");
            vqe_hamiltonian_free_fn ham_free =
                (vqe_hamiltonian_free_fn)dlsym(h, "pauli_hamiltonian_free");
            vqe_energy_fn energy =
                (vqe_energy_fn)dlsym(h, "vqe_compute_energy");

            if (!h2 || !hea || !opt_create || !entropy_hw ||
                !entropy_destroy || !solver_create || !solver_free ||
                !ansatz_free || !opt_free || !ham_free || !energy) {
                fprintf(stderr,
                        "VQE construction surface incomplete (dlsym)\n");
                failures++;
            } else {
                /* NULL args must be rejected without touching memory. */
                double dummy = 0.0;
                if (vqe_grad(NULL, &dummy, &dummy, 1) != -1) {
                    fprintf(stderr,
                            "moonlab_vqe_gradient(NULL,...) != -1\n");
                    failures++;
                }

                void *H = h2(0.74);
                /* H2 is a 2-qubit Hamiltonian; 2 HEA layers give
                 * 2 qubits * 2 layers * 2 rotations = 8 parameters. */
                void *ansatz = hea(2, 2);
                void *opt = opt_create(/*VQE_OPTIMIZER_ADAM=*/2);
                void *entropy = entropy_hw();
                void *solver = (H && ansatz && opt && entropy)
                                   ? solver_create(H, ansatz, opt, entropy)
                                   : NULL;
                if (!solver) {
                    fprintf(stderr, "VQE solver construction failed\n");
                    failures++;
                } else {
                    enum { N_PARAMS = 8 };
                    double theta[N_PARAMS];
                    double grad[N_PARAMS];
                    for (size_t k = 0; k < N_PARAMS; k++) {
                        theta[k] = 0.1 * (double)(k + 1);
                    }

                    /* Parameter-count mismatch must be refused. */
                    if (vqe_grad(solver, theta, grad, N_PARAMS + 1) != -2) {
                        fprintf(stderr,
                                "moonlab_vqe_gradient mismatch != -2\n");
                        failures++;
                    }

                    int rc = vqe_grad(solver, theta, grad, N_PARAMS);
                    if (rc != 0) {
                        fprintf(stderr,
                                "moonlab_vqe_gradient returned %d\n", rc);
                        failures++;
                    } else {
                        /* Central-difference cross-check (test-only). */
                        const double h_step = 1e-4;
                        double theta_p[N_PARAMS];
                        double max_err = 0.0, max_mag = 0.0;
                        for (size_t k = 0; k < N_PARAMS; k++) {
                            memcpy(theta_p, theta, sizeof(theta));
                            theta_p[k] = theta[k] + h_step;
                            double ep = energy(solver, theta_p);
                            theta_p[k] = theta[k] - h_step;
                            double em = energy(solver, theta_p);
                            double fd = (ep - em) / (2.0 * h_step);
                            double err = fabs(grad[k] - fd);
                            if (err > max_err) max_err = err;
                            if (fabs(grad[k]) > max_mag) {
                                max_mag = fabs(grad[k]);
                            }
                        }
                        if (max_err > 1e-6) {
                            fprintf(stderr,
                                    "gradient/central-diff mismatch: "
                                    "max err %.2e\n", max_err);
                            failures++;
                        } else if (max_mag < 1e-8) {
                            fprintf(stderr,
                                    "gradient is identically zero at a "
                                    "generic point\n");
                            failures++;
                        } else {
                            fprintf(stdout,
                                    "moonlab_vqe_gradient OK "
                                    "(max |grad-fd| = %.2e)\n", max_err);
                        }
                    }
                    solver_free(solver);
                }
                if (entropy) entropy_destroy(entropy);
                if (opt) opt_free(opt);
                if (ansatz) ansatz_free(ansatz);
                if (H) ham_free(H);
            }
        }
    }

    /* v1.2.1 / ABI 0.7.0 VQE quantum geometry: resolve the three stable
     * entries, pin argument validation, and check the tensors against
     * properties an implementation cannot fake -- the metric is symmetric
     * PSD, the curvature is antisymmetric with a zero diagonal, and the
     * natural-gradient direction solves (g + eps I) x = grad. */
    ABI_STEP("vqe quantum geometry");
    {
        typedef int    (*geom_fn)(moonlab_vqe_solver_t*, const double*, double*, size_t);
        typedef int    (*natgrad_fn)(moonlab_vqe_solver_t*, const double*, const double*,
                                     double, double*, size_t);

        dlerror();
        geom_fn qgt = (geom_fn)dlsym(h, "moonlab_vqe_qgt");
        geom_fn berry = (geom_fn)dlsym(h, "moonlab_vqe_berry_curvature");
        natgrad_fn natgrad =
            (natgrad_fn)dlsym(h, "moonlab_vqe_natural_gradient");
        if (!qgt || !berry || !natgrad) {
            fprintf(stderr, "dlsym(moonlab_vqe geometry) failed: %s\n",
                    dlerror());
            failures++;
        } else {
            vqe_h2_fn h2 = (vqe_h2_fn)dlsym(h, "vqe_create_h2_hamiltonian");
            vqe_hea_fn hea =
                (vqe_hea_fn)dlsym(h, "vqe_create_hardware_efficient_ansatz");
            vqe_opt_create_fn opt_create =
                (vqe_opt_create_fn)dlsym(h, "vqe_optimizer_create");
            entropy_hw_fn entropy_hw =
                (entropy_hw_fn)dlsym(h, "quantum_entropy_ctx_create_hw");
            entropy_destroy_fn entropy_destroy =
                (entropy_destroy_fn)dlsym(h, "quantum_entropy_ctx_destroy");
            vqe_solver_create_fn solver_create =
                (vqe_solver_create_fn)dlsym(h, "vqe_solver_create");
            vqe_solver_free_fn solver_free = (vqe_solver_free_fn)dlsym(h, "vqe_solver_free");
            vqe_ansatz_free_fn ansatz_free = (vqe_ansatz_free_fn)dlsym(h, "vqe_ansatz_free");
            vqe_optimizer_free_fn opt_free = (vqe_optimizer_free_fn)dlsym(h, "vqe_optimizer_free");
            vqe_hamiltonian_free_fn ham_free =
                (vqe_hamiltonian_free_fn)dlsym(h, "pauli_hamiltonian_free");

            if (!h2 || !hea || !opt_create || !entropy_hw ||
                !entropy_destroy || !solver_create || !solver_free ||
                !ansatz_free || !opt_free || !ham_free) {
                fprintf(stderr,
                        "VQE construction surface incomplete (dlsym)\n");
                failures++;
            } else {
                double dummy = 0.0;
                if (qgt(NULL, &dummy, &dummy, 1) != -1 ||
                    berry(NULL, &dummy, &dummy, 1) != -1 ||
                    natgrad(NULL, &dummy, &dummy, 1e-3, &dummy, 1) != -1) {
                    fprintf(stderr, "VQE geometry NULL check != -1\n");
                    failures++;
                }

                void *H = h2(0.74);
                void *ansatz = hea(2, 1);       /* 2 qubits x 1 layer -> 4 */
                void *opt = opt_create(/*VQE_OPTIMIZER_QNG=*/4);
                void *entropy = entropy_hw();
                void *solver = (H && ansatz && opt && entropy)
                                   ? solver_create(H, ansatz, opt, entropy)
                                   : NULL;
                if (!solver) {
                    fprintf(stderr, "VQE solver construction failed\n");
                    failures++;
                } else {
                    enum { NP = 4 };
                    double theta[NP] = { 0.31, -0.87, 1.24, 0.55 };
                    double g[NP * NP], F[NP * NP], grad[NP], dir[NP];

                    if (qgt(solver, theta, g, NP + 1) != -2 ||
                        berry(solver, theta, F, NP + 1) != -2) {
                        fprintf(stderr, "VQE geometry mismatch != -2\n");
                        failures++;
                    }

                    int rc_g = qgt(solver, theta, g, NP);
                    int rc_f = berry(solver, theta, F, NP);
                    if (rc_g != 0 || rc_f != 0) {
                        fprintf(stderr, "VQE geometry rc %d / %d\n",
                                rc_g, rc_f);
                        failures++;
                    } else {
                        /* Row-major n x n, symmetric metric. */
                        double asym = 0.0, fasym = 0.0, fdiag = 0.0;
                        for (size_t i = 0; i < NP; i++) {
                            if (fabs(F[i * NP + i]) > fdiag) {
                                fdiag = fabs(F[i * NP + i]);
                            }
                            for (size_t j = 0; j < NP; j++) {
                                double a = fabs(g[i * NP + j] - g[j * NP + i]);
                                if (a > asym) asym = a;
                                double b = fabs(F[i * NP + j] + F[j * NP + i]);
                                if (b > fasym) fasym = b;
                            }
                        }
                        if (asym > 1e-9 || fasym > 1e-9 || fdiag > 1e-12) {
                            fprintf(stderr,
                                    "VQE geometry symmetry violated: "
                                    "g asym %.2e, F asym %.2e, F diag %.2e\n",
                                    asym, fasym, fdiag);
                            failures++;
                        }

                        /* Natural gradient solves (g + eps I) dir = grad. */
                        for (size_t k = 0; k < NP; k++) {
                            grad[k] = 0.1 * (double)(k + 1);
                        }
                        const double eps = 1e-2;
                        if (natgrad(solver, theta, grad, eps, dir, NP) != 0) {
                            fprintf(stderr, "moonlab_vqe_natural_gradient "
                                            "failed\n");
                            failures++;
                        } else {
                            double resid = 0.0;
                            for (size_t i = 0; i < NP; i++) {
                                double lhs = eps * dir[i];
                                for (size_t j = 0; j < NP; j++) {
                                    lhs += g[i * NP + j] * dir[j];
                                }
                                double e = fabs(lhs - grad[i]);
                                if (e > resid) resid = e;
                            }
                            if (resid > 1e-8) {
                                fprintf(stderr,
                                        "natural gradient residual %.2e\n",
                                        resid);
                                failures++;
                            } else {
                                fprintf(stdout,
                                        "moonlab_vqe geometry OK "
                                        "(natgrad residual %.2e)\n", resid);
                            }
                        }
                    }
                    solver_free((vqe_solver_t*)solver);
                }
                if (entropy) entropy_destroy(entropy);
                if (opt) opt_free((vqe_optimizer_t*)opt);
                if (ansatz) ansatz_free((vqe_ansatz_t*)ansatz);
                if (H) ham_free((pauli_hamiltonian_t*)H);
            }
        }
    }

    /* v1.2.1 / ABI 0.7.0 pointwise band geometry one-shots.  QWZ at m=+1
     * has an analytically known total curvature (Chern -1), so integrating
     * the one-shot over the BZ is a real check, not a smoke test; the
     * d.sigma entry is cross-checked against the QWZ one at the same k,
     * and the band-touching return is pinned at the m=-2 Dirac point. */
    ABI_STEP("pointwise band geometry");
    {
        typedef int (*dsig_fn)(const double*, const double*, const double*,
                               double*, double*);
        typedef int (*qwz_fn)(double, const double*, double*, double*);
        typedef int (*hal_fn)(double, double, double, double, const double*,
                              double*, double*);

        dlerror();
        dsig_fn dsig = (dsig_fn)dlsym(h, "moonlab_dsigma_metric_curvature");
        qwz_fn qwz = (qwz_fn)dlsym(h, "moonlab_qwz_curvature_at");
        hal_fn hal = (hal_fn)dlsym(h, "moonlab_haldane_curvature_at");
        if (!dsig || !qwz || !hal) {
            fprintf(stderr, "dlsym(band geometry one-shots) failed: %s\n",
                    dlerror());
            failures++;
        } else {
            double g[4], om = 0.0;
            const double k[2] = { 0.83, -1.47 };

            if (qwz(1.0, NULL, g, &om) != -1 ||
                dsig(NULL, NULL, NULL, g, &om) != -1) {
                fprintf(stderr, "band geometry NULL check != -1\n");
                failures++;
            }

            /* d.sigma entry fed the QWZ d-vector must equal the QWZ entry. */
            const double m = 1.0;
            double d[3]  = { sin(k[0]), sin(k[1]),
                             m + cos(k[0]) + cos(k[1]) };
            double dx[3] = { cos(k[0]), 0.0, -sin(k[0]) };
            double dy[3] = { 0.0, cos(k[1]), -sin(k[1]) };
            double g_d[4], om_d = 0.0;
            int rc_d = dsig(d, dx, dy, g_d, &om_d);
            int rc_q = qwz(m, k, g, &om);
            if (rc_d != 0 || rc_q != 0) {
                fprintf(stderr, "band geometry rc %d / %d\n", rc_d, rc_q);
                failures++;
            } else {
                double worst = fabs(om - om_d);
                for (int j = 0; j < 4; j++) {
                    double e = fabs(g[j] - g_d[j]);
                    if (e > worst) worst = e;
                }
                if (worst > 1e-15) {
                    fprintf(stderr,
                            "qwz one-shot vs d.sigma one-shot: %.2e\n", worst);
                    failures++;
                }
            }

            /* Integrate the pointwise curvature over the BZ: QWZ m=+1 is
             * the C=-1 phase, so the integral must round to -1. */
            const int N = 120;
            const double step = 2.0 * 3.14159265358979323846 / (double)N;
            double acc = 0.0;
            int bad = 0;
            for (int iy = 0; iy < N; iy++) {
                for (int ix = 0; ix < N; ix++) {
                    double kk[2] = { (ix + 0.5) * step, (iy + 0.5) * step };
                    double gg[4], oo = 0.0;
                    if (qwz(m, kk, gg, &oo) != 0) { bad++; continue; }
                    acc += oo * step * step;
                }
            }
            double chern = acc / (2.0 * 3.14159265358979323846);
            if (bad != 0 || fabs(chern - (-1.0)) > 1e-2) {
                fprintf(stderr,
                        "QWZ m=+1 integrated curvature %.6f (want -1), "
                        "%d bad points\n", chern, bad);
                failures++;
            }

            /* Band touching at the m=-2 Dirac point returns -2. */
            const double k0[2] = { 0.0, 0.0 };
            if (qwz(-2.0, k0, g, &om) != -2) {
                fprintf(stderr, "QWZ band touching != -2\n");
                failures++;
            }

            /* Haldane resolves and produces a finite curvature. */
            if (hal(1.0, 0.2, -1.5707963267948966, 0.2, k, g, &om) != 0 ||
                !isfinite(om) || !isfinite(g[0])) {
                fprintf(stderr, "moonlab_haldane_curvature_at failed\n");
                failures++;
            }

            if (!failures) {
                fprintf(stdout,
                        "band geometry one-shots OK (QWZ Chern %.4f)\n",
                        chern);
            }
        }
    }

    /* CA-MPS full gate + observable surface: resolve and exercise every
     * stable CA-MPS entry a binding depends on (the Bell probe above only
     * touches create / h / cnot / expect_pauli / free).  Physics is
     * covered elsewhere; here we pin that every symbol is exported with
     * the documented signature and returns success on a tiny state. */
    ABI_STEP("ca-mps full surface");
    {
        typedef moonlab_ca_mps_t *(*mk_fn)(uint32_t, uint32_t);
        typedef moonlab_ca_mps_t *(*clone_fn)(const moonlab_ca_mps_t *);
        typedef void (*free1_fn)(moonlab_ca_mps_t *);
        typedef uint32_t (*u32_fn)(const moonlab_ca_mps_t *);
        typedef int (*q_fn)(moonlab_ca_mps_t *, uint32_t);
        typedef int (*qq_fn)(moonlab_ca_mps_t *, uint32_t, uint32_t);
        typedef int (*qt_fn)(moonlab_ca_mps_t *, uint32_t, double);
        typedef int (*cct_fn)(moonlab_ca_mps_t *, uint32_t, uint32_t, double);
        typedef int (*u3_fn)(moonlab_ca_mps_t *, uint32_t, double, double, double);
        typedef int (*ccc_fn)(moonlab_ca_mps_t *, uint32_t, uint32_t, uint32_t);
        typedef int (*pr_fn)(moonlab_ca_mps_t *, const uint8_t *, double);
        typedef int (*n_fn)(moonlab_ca_mps_t *);
        typedef double (*d_fn)(const moonlab_ca_mps_t *);
        typedef int (*esum_fn)(const moonlab_ca_mps_t *, const uint8_t *, const double _Complex *, uint32_t, double _Complex *);
        typedef int (*pz_fn)(const moonlab_ca_mps_t *, uint32_t, double *);

        mk_fn    mk       = (mk_fn)   dlsym(h, "moonlab_ca_mps_create");
        free1_fn fr       = (free1_fn)dlsym(h, "moonlab_ca_mps_free");
        clone_fn cl       = (clone_fn)dlsym(h, "moonlab_ca_mps_clone");
        u32_fn   nq       = (u32_fn)  dlsym(h, "moonlab_ca_mps_num_qubits");
        q_fn     g_s      = (q_fn)    dlsym(h, "moonlab_ca_mps_s");
        q_fn     g_sdag   = (q_fn)    dlsym(h, "moonlab_ca_mps_sdag");
        q_fn     g_x      = (q_fn)    dlsym(h, "moonlab_ca_mps_x");
        q_fn     g_y      = (q_fn)    dlsym(h, "moonlab_ca_mps_y");
        q_fn     g_z      = (q_fn)    dlsym(h, "moonlab_ca_mps_z");
        qq_fn    g_cz     = (qq_fn)   dlsym(h, "moonlab_ca_mps_cz");
        qq_fn    g_swap   = (qq_fn)   dlsym(h, "moonlab_ca_mps_swap");
        qt_fn    g_rx     = (qt_fn)   dlsym(h, "moonlab_ca_mps_rx");
        qt_fn    g_ry     = (qt_fn)   dlsym(h, "moonlab_ca_mps_ry");
        qt_fn    g_rz     = (qt_fn)   dlsym(h, "moonlab_ca_mps_rz");
        q_fn     g_t      = (q_fn)    dlsym(h, "moonlab_ca_mps_t_gate");
        q_fn     g_tdag   = (q_fn)    dlsym(h, "moonlab_ca_mps_t_dagger");
        qt_fn    g_phase  = (qt_fn)   dlsym(h, "moonlab_ca_mps_phase");
        cct_fn   g_crx    = (cct_fn)  dlsym(h, "moonlab_ca_mps_crx");
        cct_fn   g_cry    = (cct_fn)  dlsym(h, "moonlab_ca_mps_cry");
        cct_fn   g_crz    = (cct_fn)  dlsym(h, "moonlab_ca_mps_crz");
        u3_fn    g_u3     = (u3_fn)   dlsym(h, "moonlab_ca_mps_u3");
        ccc_fn   g_toff   = (ccc_fn)  dlsym(h, "moonlab_ca_mps_toffoli");
        ccc_fn   g_fred   = (ccc_fn)  dlsym(h, "moonlab_ca_mps_fredkin");
        pr_fn    g_prot   = (pr_fn)   dlsym(h, "moonlab_ca_mps_pauli_rotation");
        pr_fn    g_iprot  = (pr_fn)   dlsym(h, "moonlab_ca_mps_imag_pauli_rotation");
        n_fn     g_norm_i = (n_fn)    dlsym(h, "moonlab_ca_mps_normalize");
        d_fn     g_norm   = (d_fn)    dlsym(h, "moonlab_ca_mps_norm");
        esum_fn  g_esum   = (esum_fn) dlsym(h, "moonlab_ca_mps_expect_pauli_sum");
        pz_fn    g_pz     = (pz_fn)   dlsym(h, "moonlab_ca_mps_prob_z");

        if (!mk || !fr || !cl || !nq || !g_s || !g_sdag || !g_x || !g_y ||
            !g_z || !g_cz || !g_swap || !g_rx || !g_ry || !g_rz || !g_t ||
            !g_tdag || !g_phase || !g_crx || !g_cry || !g_crz || !g_u3 ||
            !g_toff || !g_fred || !g_prot || !g_iprot || !g_norm_i ||
            !g_norm || !g_esum || !g_pz) {
            fprintf(stderr, "dlsym for one or more CA-MPS surface symbols failed\n");
            failures++;
        } else {
            void* s = mk(3, 4);
            void* s2 = s ? cl(s) : NULL;
            if (!s || !s2) {
                fprintf(stderr, "CA-MPS create/clone returned NULL\n");
                failures++;
            } else {
                int rc = 0;
                if (nq(s) != 3) {
                    fprintf(stderr, "ca_mps_num_qubits != 3\n"); failures++;
                }
                rc |= g_s(s, 0);  rc |= g_sdag(s, 0);
                rc |= g_x(s, 1);  rc |= g_y(s, 1);  rc |= g_z(s, 2);
                rc |= g_cz(s, 0, 1);  rc |= g_swap(s, 1, 2);
                rc |= g_rx(s, 0, 0.3); rc |= g_ry(s, 1, 0.3); rc |= g_rz(s, 2, 0.3);
                rc |= g_t(s, 0); rc |= g_tdag(s, 1); rc |= g_phase(s, 2, 0.2);
                rc |= g_crx(s, 0, 1, 0.4); rc |= g_cry(s, 1, 2, 0.4);
                rc |= g_crz(s, 0, 2, 0.4);
                rc |= g_u3(s, 0, 0.3, 0.2, 0.1);
                rc |= g_toff(s, 0, 1, 2);
                rc |= g_fred(s, 0, 1, 2);
                uint8_t ps[3] = {3, 0, 3};       /* Z_0 Z_2 */
                rc |= g_prot(s, ps, 0.15);
                rc |= g_iprot(s, ps, 0.05);
                rc |= g_norm_i(s);
                if (rc != 0) {
                    fprintf(stderr, "a CA-MPS gate returned non-zero (rc=%d)\n", rc);
                    failures++;
                }
                double nrm = g_norm(s);
                if (!(nrm > 0.0) || nrm != nrm) {
                    fprintf(stderr, "ca_mps_norm not positive-finite: %g\n", nrm);
                    failures++;
                }
                /* expect_pauli_sum of H = 1.0 * Z_0 on the state: value must
                 * be real, finite, and in [-1, 1]. */
                uint8_t hp[3] = {3, 0, 0};
                double _Complex coeff = 1.0;
                double _Complex ev = 0.0;
                if (g_esum(s, hp, &coeff, 1, &ev) != 0) {
                    fprintf(stderr, "ca_mps_expect_pauli_sum rc != 0\n"); failures++;
                } else if (creal(ev) < -1.0001 || creal(ev) > 1.0001) {
                    fprintf(stderr, "ca_mps_expect_pauli_sum <Z_0> out of range: %g\n",
                            creal(ev));
                    failures++;
                }
                double pz = -1.0;
                if (g_pz(s, 0, &pz) != 0 || pz < -1e-9 || pz > 1.0 + 1e-9) {
                    fprintf(stderr, "ca_mps_prob_z out of [0,1]: %g\n", pz);
                    failures++;
                }
                fr(s2);
                fr(s);
                if (!failures) fprintf(stdout, "moonlab_ca_mps_* full surface OK\n");
            }
        }
    }

    /* ML-KEM (FIPS 203) KEMs: resolve all nine QRNG-backed entry points
     * and run a keygen -> encaps -> decaps round trip per parameter set,
     * asserting the decapsulated shared secret matches. */
    ABI_STEP("ml-kem kems");
    {
        typedef int  (*kg_fn)(uint8_t*, uint8_t*);
        typedef int  (*enc_fn)(uint8_t*, uint8_t*, const uint8_t*);
        typedef void (*dec_fn)(uint8_t*, const uint8_t*, const uint8_t*);
        struct { const char* kg; const char* en; const char* de;
                 size_t ek, dk, ct; } kem[] = {
            {"moonlab_mlkem512_keygen_qrng",  "moonlab_mlkem512_encaps_qrng",
             "moonlab_mlkem512_decaps",  800, 1632,  768},
            {"moonlab_mlkem768_keygen_qrng",  "moonlab_mlkem768_encaps_qrng",
             "moonlab_mlkem768_decaps", 1184, 2400, 1088},
            {"moonlab_mlkem1024_keygen_qrng", "moonlab_mlkem1024_encaps_qrng",
             "moonlab_mlkem1024_decaps", 1568, 3168, 1568},
        };
        for (size_t i = 0; i < sizeof(kem) / sizeof(kem[0]); ++i) {
            kg_fn  kg = (kg_fn) dlsym(h, kem[i].kg);
            enc_fn en = (enc_fn)dlsym(h, kem[i].en);
            dec_fn de = (dec_fn)dlsym(h, kem[i].de);
            if (!kg || !en || !de) {
                fprintf(stderr, "dlsym failed for %s / %s / %s\n",
                        kem[i].kg, kem[i].en, kem[i].de);
                failures++;
                continue;
            }
            uint8_t* ek = (uint8_t*)malloc(kem[i].ek);
            uint8_t* dk = (uint8_t*)malloc(kem[i].dk);
            uint8_t* ct = (uint8_t*)malloc(kem[i].ct);
            uint8_t k1[32], k2[32];
            if (!ek || !dk || !ct) { failures++; free(ek); free(dk); free(ct); continue; }
            if (kg(ek, dk) != 0) {
                fprintf(stderr, "%s failed\n", kem[i].kg); failures++;
            } else if (en(ct, k1, ek) != 0) {
                fprintf(stderr, "%s failed\n", kem[i].en); failures++;
            } else {
                de(k2, ct, dk);
                if (memcmp(k1, k2, 32) != 0) {
                    fprintf(stderr, "%s round trip: shared secret mismatch\n",
                            kem[i].kg);
                    failures++;
                } else {
                    fprintf(stdout, "%s round trip OK\n", kem[i].kg);
                }
            }
            free(ek); free(dk); free(ct);
        }
    }

    /* Quantum annealing (ABI 0.8.0): resolve both stable one-shots and pin
     * deterministic summary semantics on analytic one- and two-bit models. */
    ABI_STEP("quantum annealing");
    {
        typedef int (*anneal_ising_fn)(
            size_t, const double*, const double*, double,
            double, size_t, size_t, uint64_t, int,
            double, double, int, moonlab_anneal_summary_v1*,
            uint64_t*, double*);
        typedef int (*anneal_qubo_fn)(
            size_t, const double*, double,
            double, size_t, size_t, uint64_t, int,
            double, double, int, moonlab_anneal_summary_v1*,
            uint64_t*, double*);
        anneal_ising_fn anneal_ising =
            (anneal_ising_fn)dlsym(h, "moonlab_anneal_ising_v1");
        anneal_qubo_fn anneal_qubo =
            (anneal_qubo_fn)dlsym(h, "moonlab_anneal_qubo_v1");
        if (!anneal_ising || !anneal_qubo) {
            fprintf(stderr, "dlsym quantum annealing one-shots failed\n");
            failures++;
        } else {
            const double h1[1] = {-1.0}, J1[1] = {0.0};
            moonlab_anneal_summary_v1 s1;
            uint64_t samples1[64];
            double energies1[64];
            const uint64_t seed = UINT64_C(0x123456789abcdef0);
            int rc = anneal_ising(1, h1, J1, 0.0, 12.0, 1200, 64,
                                  seed, 2, 1.0, 1.0, 1,
                                  &s1, samples1, energies1);
            if (rc != 0 || s1.effective_seed != seed ||
                fabs(s1.ground_energy + 1.0) > 1e-12 ||
                s1.success_probability < 0.98 ||
                fabs(s1.final_norm - 1.0) > 1e-10 ||
                energies1[0] < s1.ground_energy - 1e-12) {
                fprintf(stderr,
                        "moonlab_anneal_ising_v1 rc=%d seed=%llx E0=%.12g "
                        "p=%.12g norm=%.12g\n",
                        rc, (unsigned long long)s1.effective_seed,
                        s1.ground_energy, s1.success_probability, s1.final_norm);
                failures++;
            }

            const double Q[4] = {-1.0, 1.0, 1.0, -1.0};
            moonlab_anneal_summary_v1 sq;
            uint64_t samplesq[128];
            double energiesq[128];
            rc = anneal_qubo(2, Q, 1.0, 12.0, 1200, 128,
                             seed, 2, 1.0, 1.0, 1,
                             &sq, samplesq, energiesq);
            if (rc != 0 || sq.ground_degeneracy != 2 ||
                fabs(sq.ground_energy) > 1e-12 ||
                fabs(sq.problem_gap - 1.0) > 1e-12 ||
                fabs(sq.best_energy) > 1e-12) {
                fprintf(stderr,
                        "moonlab_anneal_qubo_v1 rc=%d deg=%zu E0=%.12g "
                        "gap=%.12g best=%.12g\n",
                        rc, sq.ground_degeneracy, sq.ground_energy,
                        sq.problem_gap, sq.best_energy);
                failures++;
            } else {
                fprintf(stdout, "quantum annealing one-shots OK\n");
            }
        }
    }

    /* Topology invariant one-shots (ABI 0.6.0): resolve all seven and
     * pin the invariants that are settled by the existing qwz_chern test,
     * plus resolve + non-error smoke the multi-band models. */
    ABI_STEP("topology one-shots");
    {
        typedef int (*ssh_fn)(double, double, size_t);
        typedef int (*kit_fn)(double, double, double);
        typedef int (*chn_fn)(double, size_t);
        typedef int (*km_fn)(double, double, double, double, size_t);
        typedef int (*bhz_fn)(double, double, double, size_t);
        typedef int (*hof_fn)(double, size_t, size_t, size_t, size_t);

        ssh_fn ssh = (ssh_fn)dlsym(h, "moonlab_ssh_winding");
        kit_fn kit = (kit_fn)dlsym(h, "moonlab_kitaev_chain_z2");
        chn_fn cpr = (chn_fn)dlsym(h, "moonlab_chern_qwz_proj");
        chn_fn cpt = (chn_fn)dlsym(h, "moonlab_chern_qwz_pt");
        km_fn  km  = (km_fn) dlsym(h, "moonlab_kane_mele_z2");
        bhz_fn bhz = (bhz_fn)dlsym(h, "moonlab_bhz_z2");
        hof_fn hof = (hof_fn)dlsym(h, "moonlab_hofstadter_chern");

        if (!ssh || !kit || !cpr || !cpt || !km || !bhz || !hof) {
            fprintf(stderr, "dlsym for one or more topology one-shots failed\n");
            failures++;
        } else {
            int wt = ssh(0.5, 1.0, 16);   /* |t2| > |t1|: topological */
            int wv = ssh(1.0, 0.5, 16);   /* |t1| > |t2|: trivial     */
            if (wt != 1 || wv != 0) {
                fprintf(stderr, "moonlab_ssh_winding: got (%d, %d), expected (1, 0)\n",
                        wt, wv);
                failures++;
            }
            int kz = kit(1.0, 0.0, 1.0);  /* |mu| < 2|t|: topological */
            if (kz != 1) {
                fprintf(stderr, "moonlab_kitaev_chain_z2 = %d, expected 1\n", kz);
                failures++;
            }
            int cproj = cpr(1.0, 16);
            int cpar  = cpt(1.0, 16);
            if (cproj != -1 || cpar != -1) {
                fprintf(stderr, "moonlab_chern_qwz proj/pt = (%d, %d), expected (-1, -1)\n",
                        cproj, cpar);
                failures++;
            }
            int kmv = km(1.0, 0.06, 0.0, 0.0, 8);
            int bz  = bhz(1.0, 1.0, 1.0, 8);
            int hc  = hof(1.0, 1, 3, 1, 12);
            if (kmv == INT_MIN || bz == INT_MIN || hc == INT_MIN) {
                fprintf(stderr, "multi-band one-shot errored: km=%d bhz=%d hof=%d\n",
                        kmv, bz, hc);
                failures++;
            }
            if (!failures) fprintf(stdout, "topology one-shots OK\n");
        }
    }

    /* ABI 0.9.0: runtime precision/capabilities, VQE exact-or-error setters,
     * and 2026 D-Wave advanced annealing options (piecewise pause + reverse). */
    ABI_STEP("ABI 0.9.0 capabilities, VQE setters, and annealing v2");
    {
        typedef struct {
            uint32_t struct_size;
            uint32_t api_version;
            int abi_major;
            int abi_minor;
            int abi_patch;
            uint32_t state_dtype;
            uint32_t max_qubits;
            uint64_t feature_flags;
        } caps_v1_t;
        _Static_assert(sizeof(caps_v1_t) == sizeof(moonlab_runtime_capabilities_v1),
                       "runtime capabilities layout changed");
        typedef int (*get_caps_fn)(moonlab_runtime_capabilities_v1*);

        typedef struct { double t; double s; } knot_v2_t;
        typedef struct {
            uint32_t struct_size;
            uint32_t api_version;
            double total_time;
            size_t num_steps;
            size_t num_samples;
            uint64_t seed;
            int schedule;
            double driver_strength;
            double problem_strength;
            int second_order;
            const knot_v2_t* schedule_knots;
            size_t num_schedule_knots;
            int reverse_anneal;
            uint64_t initial_bitstring;
            double reverse_s_target;
            double reverse_hold_fraction;
            const double* anneal_offsets;
        } anneal_opts_v2_t;
        _Static_assert(sizeof(anneal_opts_v2_t) == sizeof(moonlab_anneal_options_v2),
                       "annealing v2 options layout changed");
        _Static_assert(offsetof(anneal_opts_v2_t, schedule_knots) ==
                       offsetof(moonlab_anneal_options_v2, schedule_knots),
                       "annealing v2 schedule offset changed");
        _Static_assert(sizeof(knot_v2_t) == sizeof(moonlab_anneal_knot_v2),
                       "annealing knot layout changed");
        typedef void (*anneal_opts_def_fn)(moonlab_anneal_options_v2*);
        typedef int (*anneal_ising_v2_fn)(size_t, const double*, const double*, double,
                                          const moonlab_anneal_options_v2*, moonlab_anneal_summary_v1*,
                                          uint64_t*, double*);
        typedef int (*anneal_qubo_v2_fn)(size_t, const double*, double,
                                         const moonlab_anneal_options_v2*, moonlab_anneal_summary_v1*,
                                         uint64_t*, double*);
        typedef int (*vqe_set_flag_fn)(moonlab_vqe_solver_t*, int);

        get_caps_fn get_caps = (get_caps_fn)dlsym(h, "moonlab_get_runtime_capabilities");
        anneal_opts_def_fn opts_def = (anneal_opts_def_fn)dlsym(h, "moonlab_anneal_options_v2_default");
        anneal_ising_v2_fn ising_v2 = (anneal_ising_v2_fn)dlsym(h, "moonlab_anneal_ising_v2");
        anneal_qubo_v2_fn qubo_v2 = (anneal_qubo_v2_fn)dlsym(h, "moonlab_anneal_qubo_v2");
        vqe_set_flag_fn set_stoch = (vqe_set_flag_fn)dlsym(h, "moonlab_vqe_set_allow_stochastic_gradient");
        vqe_set_flag_fn set_approx = (vqe_set_flag_fn)dlsym(h, "moonlab_vqe_set_allow_approximate_gradient");

        if (!get_caps || !opts_def || !ising_v2 || !qubo_v2 || !set_stoch || !set_approx) {
            fprintf(stderr, "dlsym for one or more ABI 0.9.0 symbols failed\n");
            failures++;
        } else {
            moonlab_runtime_capabilities_v1 caps;
            if (get_caps(NULL) != -1 || get_caps(&caps) != 0 ||
                caps.struct_size != sizeof(caps) || caps.api_version != 1u ||
                caps.abi_major != 1 || caps.abi_minor != 0 ||
                caps.state_dtype != 1u || caps.max_qubits < 20 ||
                (caps.feature_flags & 1u) == 0 || (caps.feature_flags & (1ULL << 9)) == 0) {
                fprintf(stderr, "moonlab_get_runtime_capabilities validation failed\n");
                failures++;
            }
            if (set_stoch(NULL, 1) != -1 || set_approx(NULL, 1) != -1) {
                fprintf(stderr, "VQE gradient setters must reject NULL solver\n");
                failures++;
            }
            moonlab_anneal_options_v2 opts;
            opts_def(&opts);
            opts.total_time = 10.0;
            opts.num_steps = 200;
            opts.num_samples = 64;
            opts.seed = 9001;
            /* Piecewise pause schedule (schedule=3) + per-qubit offsets */
            moonlab_anneal_knot_v2 knots[4] = { {0.0, 0.0}, {0.35, 0.45}, {0.65, 0.45}, {1.0, 1.0} };
            double offsets[2] = { 0.02, -0.02 };
            opts.schedule = 3;
            opts.schedule_knots = knots;
            opts.num_schedule_knots = 4;
            opts.anneal_offsets = offsets;
            double h_ising[2] = { -1.0, -1.0 };
            double J_ising[4] = { 0.0, -0.5, -0.5, 0.0 };
            moonlab_anneal_summary_v1 sum;
            int rc_i = ising_v2(2, h_ising, J_ising, 0.0, &opts, &sum, NULL, NULL);
            if (rc_i != 0 || fabs(sum.final_norm - 1.0) > 1e-6 || sum.success_probability < 0.7) {
                fprintf(stderr, "moonlab_anneal_ising_v2 pause+offset smoke failed (rc=%d p=%.4f norm=%.6f)\n",
                        rc_i, sum.success_probability, sum.final_norm);
                failures++;
            }
            /* Reverse annealing QUBO smoke */
            moonlab_anneal_options_v2 ropts;
            opts_def(&ropts);
            ropts.total_time = 5.0;
            ropts.num_steps = 100;
            ropts.num_samples = 32;
            ropts.seed = 9002;
            ropts.reverse_anneal = 1;
            ropts.initial_bitstring = 0;
            ropts.reverse_s_target = 0.4;
            ropts.reverse_hold_fraction = 0.2;
            double Q[4] = { -1.0, 0.0, 0.0, -1.0 };
            int rc_q = qubo_v2(2, Q, 0.0, &ropts, &sum, NULL, NULL);
            if (rc_q != 0 || fabs(sum.final_norm - 1.0) > 1e-6 || sum.best_energy > -1.9) {
                fprintf(stderr, "moonlab_anneal_qubo_v2 reverse smoke failed (rc=%d best=%.4f norm=%.6f)\n",
                        rc_q, sum.best_energy, sum.final_norm);
                failures++;
            }
            if (!dlsym(h, "moonlab_ml_qnn_forward_backward_batch")) { fprintf(stderr, "ABI 1.0.0 missing D11 ML adjoint symbol\n"); failures++; }
            if ((caps.feature_flags & (UINT64_C(1) << 14)) == 0 || (caps.feature_flags & (UINT64_C(1) << 21)) == 0) { fprintf(stderr, "ABI 1.0.0 missing K0/D11 capability bits\n"); failures++; }
            if (!failures) fprintf(stdout, "ABI 1.0.0 capabilities + K0-K6 + D11 ML + annealing v2 OK\n");
        }
    }

#if defined(__linux__)
    ABI_STEP("resident lifecycle");
    failures += test_linux_resident_lifecycle(&h);
#endif

#if defined(_WIN32)
    /* MinGW DLL detach can block after QRNG/TDVP runtime initialisation.
     * This ABI smoke verifies load + symbol calls; Windows process teardown
     * will reclaim the module without making FreeLibrary part of the
     * downstream ABI contract. */
    (void)h;
#else
    if (h && dlclose(h) != 0) {
        fprintf(stderr, "final dlclose failed: %s\n", dlerror());
        failures++;
    }
#endif

    int exit_code = failures ? 1 : 0;
    if (failures) {
        fprintf(stderr, "ABI smoke test FAILED (%d failures)\n", failures);
    } else {
        fprintf(stdout, "ABI smoke test OK\n");
    }

#if defined(_WIN32)
    /* The Windows shared-library smoke can leave runtime cleanup in
     * DLL/process detach after QRNG and TDVP are initialized.  The ABI
     * contract under test is load + calls, so exit without making teardown
     * part of the release gate. */
    fflush(stdout);
    fflush(stderr);
    TerminateProcess(GetCurrentProcess(), (UINT)exit_code);
#endif

    return exit_code;
}
