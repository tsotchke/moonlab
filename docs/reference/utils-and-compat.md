# Utilities, Windows/MSVC Compatibility Shims, and Noise Channels — API reference

This reference covers the utility headers under `src/utils/config.h`,
`src/utils/constants.h`, `src/utils/entropy.h`, `src/utils/matrix_math.h`,
`src/utils/moonlab_status.h`, `src/utils/performance_monitor.h`,
`src/utils/quantum_entropy.h`, `src/utils/secure_memory.h`, and
`src/utils/validation.h`, the platform compatibility shims under
`src/compat/complex.h`, `src/compat/pthread.h`, `src/compat/time.h`,
and `src/compat/unistd.h`, and the pure-state Kraus noise-channel API in
`src/quantum/noise.h`.

## Shared-library visibility (`MOONLAB_API`)

`CMakeLists.txt` exposes QSIM_HIDDEN_VISIBILITY, which compiles
GCC and Clang builds with hidden symbol visibility when enabled; only
declarations tagged with `MOONLAB_API` (`src/applications/moonlab_api.h`)
remain exported from the shared library:

| Header | Export Visibility (`QSIM_HIDDEN_VISIBILITY=ON`) | Notes |
|--------|-------------------------------------------------|-------|
| `src/quantum/noise.h` | All 27 functions tagged `MOONLAB_API` | Full shared-library export |
| `src/utils/matrix_math.h` | All 6 functions tagged `MOONLAB_API` | Full shared-library export |
| `src/utils/moonlab_status.h` | `moonlab_status_to_string` tagged `MOONLAB_API`; `moonlab_status_ok` is `static inline` | See [error-codes.md](error-codes.md) |
| `src/utils/quantum_entropy.h` | `quantum_entropy_ctx_create_hw` and `quantum_entropy_ctx_destroy` tagged `MOONLAB_API`; 4 helpers are `static inline` | Hardware callback wrapper |
| `src/utils/entropy.h` | Only 4 functions tagged `MOONLAB_API` (`entropy_util_create_with_source`, `entropy_util_destroy`, `entropy_util_bytes`, `entropy_util_jitter_bytes`) | Remaining 21 `entropy_util_*` declarations are untagged and hidden under `QSIM_HIDDEN_VISIBILITY=ON` |
| `src/utils/config.h` | Untagged (0 `MOONLAB_API` declarations) | Hidden from shared library under `QSIM_HIDDEN_VISIBILITY=ON`; see [configuration-options.md](configuration-options.md) |
| `src/utils/performance_monitor.h` | Untagged (0 `MOONLAB_API` declarations) | Hidden from shared library under `QSIM_HIDDEN_VISIBILITY=ON` |
| `src/utils/validation.h`, `src/utils/constants.h`, `src/utils/secure_memory.h` | Header-only macros and `static inline` functions | Inlined into callers |
| `src/compat/complex.h`, `src/compat/pthread.h`, `src/compat/time.h`, `src/compat/unistd.h` | Header-only macros and `static inline` shims | Inlined on Windows/MSVC/clang-cl |

## Pure-state Kraus noise channels (`src/quantum/noise.h`)

`src/quantum/noise.h` (include guard `QUANTUM_NOISE_H`) implements
single-qubit and two-qubit CPTP Kraus channels for stochastic trajectory
simulation on quantum_state_t (`src/quantum/state.h`), all tagged
`MOONLAB_API` (`src/applications/moonlab_api.h`).

| Enum Constant | Channel Meaning | Parameter |
|---------------|-----------------|-----------|
| `NOISE_CHANNEL_DEPOLARIZING` | Isotropic single-qubit Pauli channel | probability `p` |
| `NOISE_CHANNEL_AMPLITUDE_DAMPING` | T1 energy relaxation | damping rate `gamma` |
| `NOISE_CHANNEL_PHASE_DAMPING` | Pure T2 dephasing | dephasing rate `lambda` |
| `NOISE_CHANNEL_BIT_FLIP` | Stochastic Pauli X channel | probability `p` |
| `NOISE_CHANNEL_PHASE_FLIP` | Stochastic Pauli Z channel | probability `p` |
| `NOISE_CHANNEL_BIT_PHASE_FLIP` | Stochastic Pauli Y channel | probability `p` |

`noise_kraus_completeness_deviation` in `src/quantum/noise.h` checks
Kraus completeness for any of the six channel identifiers, returning max
deviation from the identity matrix (expected near machine precision for
valid parameters).

| Group | Functions in `src/quantum/noise.h` |
|-------|------------------------------------|
| Model lifecycle | `noise_model_create`, `noise_model_destroy`, `noise_model_copy`, `noise_model_create_realistic` |
| Model setters | `noise_model_set_depolarizing`, `noise_model_set_amplitude_damping`, `noise_model_set_phase_damping`, `noise_model_set_thermal`, `noise_model_set_gate_time`, `noise_model_set_readout_error`, `noise_model_set_enabled` |
| Elementary channels | `noise_depolarizing_single`, `noise_depolarizing_two_qubit`, `noise_amplitude_damping`, `noise_phase_damping`, `noise_pure_dephasing`, `noise_bit_flip`, `noise_phase_flip`, `noise_bit_phase_flip`, `noise_thermal_relaxation`, `noise_readout_error` |
| Model dispatch | `noise_apply_model`, `noise_apply_model_two_qubit` |
| Validation & composite | `noise_kraus_completeness_deviation`, `noise_correlated_two_qubit_pauli`, `noise_convex_mixture_single`, `noise_composite_sequential_single` |

```c
#include "quantum/noise.h"

double dev = noise_kraus_completeness_deviation(NOISE_CHANNEL_DEPOLARIZING, 0.05);
noise_model_t* model = noise_model_create_realistic(50.0, 30.0, 0.001, 0.01);
```

## Input validation (`src/utils/validation.h`)

`src/utils/validation.h` (include guard `VALIDATION_H`) supplies twelve
early-return validation macros and six inline predicates.  When
ENABLE_VALIDATION_MESSAGES is defined, `VALIDATE_NOT_NULL_MSG` logs
to standard error before returning (`src/utils/validation.h`).

| Macro | Purpose in `src/utils/validation.h` |
|-------|-------------------------------------|
| `VALIDATE_NOT_NULL` | Return error code if pointer is NULL |
| `VALIDATE_NOT_NULL_MSG` | Return error code (and log if `ENABLE_VALIDATION_MESSAGES` is set) |
| `VALIDATE_RANGE` | Check signed/floating value lies in `[min, max]` |
| `VALIDATE_RANGE_U` | Check `uint64_t`-cast unsigned value lies in `[min, max]` |
| `VALIDATE_CONDITION` | Return error code if boolean condition is false |
| `VALIDATE_BUFFER` | Verify buffer pointer is non-NULL and size is non-zero |
| `VALIDATE_QUBIT` | Check qubit index is in `[0, state->num_qubits)` |
| `VALIDATE_QUBITS_UNIQUE` | Check qubit array is non-empty, in range, and pairwise distinct |
| `VALIDATE_QUANTUM_STATE` | Check state pointer, amplitudes pointer, and non-zero `state_dim` |
| `VALIDATE_BASIS_INDEX` | Check basis index is strictly less than `state->state_dim` |
| `VALIDATE_ENTROPY_CTX` | Check entropy context and `get_bytes` callback are non-NULL |
| `VALIDATE_ENTROPY_QUALITY` | Check min-entropy per byte lies in `(0.0, 8.0]` |

Inline validation functions in `src/utils/validation.h`:

- `validate_health_config`: checks RCT cutoff, APT cutoff, APT window
  size, and min-entropy bounds (`src/utils/validation.h`).
- `validate_matrix_dims`: checks matrix dimensions m, n, and k are
  between 1 and 65536 (`src/utils/validation.h`).
- `validate_num_qubits`: checks qubit count is positive and at most the
  supplied maximum (`src/utils/validation.h`).
- `is_power_of_2`: returns non-zero when an unsigned 64-bit integer is a
  strict power of two (`src/utils/validation.h`).
- `validate_array_indices`: checks all array indices fall in the valid
  half-open range (`src/utils/validation.h`).
- `validate_unique_indices`: checks that an integer index array contains
  no duplicates (`src/utils/validation.h`).

## Entropy utilities (`src/utils/entropy.h` and `src/utils/quantum_entropy.h`)

`src/utils/entropy.h` (include guard `UTILS_ENTROPY_H`) defines
struct `entropy_util_ctx` and platform entropy collection across
hardware RNG, OS entropy, and CPU timing-jitter fallback.

| Enumerator | Meaning in `src/utils/entropy.h` |
|------------|----------------------------------|
| `ENTROPY_UTIL_SOURCE_AUTO` | Automatic best available source |
| `ENTROPY_UTIL_SOURCE_HARDWARE` | CPU hardware RNG (RDRAND, RDSEED, or ARM RNDR) |
| `ENTROPY_UTIL_SOURCE_OS` | OS entropy (`/dev/urandom` or `CryptGenRandom`) |
| `ENTROPY_UTIL_SOURCE_JITTER` | CPU timing jitter fallback |
| `ENTROPY_UTIL_SOURCE_MIXED` | XOR mixture of multiple sources |
| `ENTROPY_UTIL_SOURCE_QUANTUM` | Quantum RNG source (when available) |

Note on extraction vs conditioning: `entropy_util_extract` in
`src/utils/entropy.h` is explicitly documented as a non-cryptographic
SplitMix64 + XorShift128+ folding helper rather than a strong
randomness extractor; `entropy_util_jitter_bytes` is a fallback sampler
used when platform RNG sources are unavailable.

| Category | Functions in `src/utils/entropy.h` | `MOONLAB_API` |
|----------|------------------------------------|---------------|
| Context lifecycle | `entropy_util_create`, `entropy_util_create_with_source`, `entropy_util_destroy`, `entropy_util_reseed` | `entropy_util_create_with_source`, `entropy_util_destroy` only |
| Stateful sampling | `entropy_util_byte`, `entropy_util_bytes`, `entropy_util_uint32`, `entropy_util_uint64`, `entropy_util_double` | `entropy_util_bytes` only |
| Direct sources | `entropy_util_hardware_available`, `entropy_util_hardware_bytes`, `entropy_util_hardware_name`, `entropy_util_os_bytes`, `entropy_util_os_source_name`, `entropy_util_jitter_bytes` | `entropy_util_jitter_bytes` only |
| Mixing & folding | `entropy_util_mix`, `entropy_util_extract` | None |
| Quality assessment | `entropy_util_assess_quality`, `entropy_util_test_data`, `entropy_util_estimate` | None |
| One-shot & info | `entropy_util_generate`, `entropy_util_random_uint64`, `entropy_util_seed`, `entropy_util_get_capabilities`, `entropy_util_source_name` | None |

`src/utils/quantum_entropy.h` (include guard `QUANTUM_ENTROPY_H`)
defines the callback-based entropy context consumed by quantum
measurement APIs:

- `quantum_entropy_init`, `quantum_entropy_get_bytes`,
  `quantum_entropy_get_double`, `quantum_entropy_get_uint64`: inline
  helpers operating on the callback context (`src/utils/quantum_entropy.h`).
- `quantum_entropy_ctx_create_hw`, `quantum_entropy_ctx_destroy`:
  `MOONLAB_API`-exported heap constructor and destructor backed by
  hardware entropy for FFI callers (`src/utils/quantum_entropy.h`).

## Constants, matrix math, secure memory, and performance monitor

- **Mathematical and physical constants (`src/utils/constants.h`)**:
  guarded by `QUANTUM_CONSTANTS_H`, `src/utils/constants.h` encodes
  exact IEEE-754 double bit patterns (`QC_PI_HEX`, `QC_SQRT2_HEX`,
  `QC_2SQRT2_HEX`, `QC_FINE_STRUCTURE_HEX`, `QC_PLANCK_HEX`,
  `QC_RYDBERG_HEX`, `QC_RYDBERG_EV_HEX`, `QC_ELECTRON_G_HEX`,
  `QC_GOLDEN_RATIO_HEX`, and internal bit-mixing patterns
  `QC_HEISENBERG_HEX`..`QC_PAULI_Z_HEX`) and converts them via strict
  aliasing-safe `qc_hex_to_double` into double macros (`QC_PI`,
  `QC_TSIRELSON_BOUND`, `QC_FINE_STRUCTURE`, `QC_ELECTRON_G`, etc.).
- **Hermitian eigensolver and matrix algebra (`src/utils/matrix_math.h`)**:
  guarded by `MATRIX_MATH_H`, all six functions carry `MOONLAB_API`:
  `hermitian_eigen_decomposition` (complex-Hermitian Jacobi),
  `matrix_multiply`, `matrix_trace`, `matrix_is_hermitian`,
  `matrix_conjugate_transpose`, and `matrix_frobenius_norm`.
- **Secure memory (`src/utils/secure_memory.h`)**: guarded by
  `SECURE_MEMORY_H`, provides `secure_memzero` (using C11 memset_s,
  Windows SecureZeroMemory, explicit_bzero, or a volatile loop with
  compiler memory barrier) and constant-time `secure_memcmp`.
- **Performance monitor (`src/utils/performance_monitor.h`)**: guarded
  by `PERFORMANCE_MONITOR_H` (all ten functions lack `MOONLAB_API`),
  tracks per-operation cycle counts, throughput, and logarithmic latency
  histograms for QRNG pipelines.

| Enumerator in `src/utils/performance_monitor.h` | Tracked Phase |
|-------------------------------------------------|---------------|
| `PERF_OP_ENTROPY_COLLECTION` | Raw entropy gathering |
| `PERF_OP_HEALTH_TEST` | SP 800-90B continuous health tests |
| `PERF_OP_QUANTUM_MIXING` | Conditioning / quantum mixing |
| `PERF_OP_OUTPUT_GENERATION` | Output buffer formatting |
| `PERF_OP_MAX` | Sentinel count |

```c
#include "utils/performance_monitor.h"

perf_monitor_ctx_t *mon = NULL;
if (perf_monitor_init(&mon) == 0) {
    perf_monitor_start_operation(mon, PERF_OP_ENTROPY_COLLECTION);
    perf_monitor_record_bytes(mon, 4096);
    perf_monitor_end_operation(mon);
    perf_monitor_free(mon);
}
```

Full function list in `src/utils/performance_monitor.h`:
`perf_monitor_init`, `perf_monitor_free`, `perf_monitor_reset`,
`perf_monitor_start_operation`, `perf_monitor_end_operation`,
`perf_monitor_record_bytes`, `perf_monitor_get_stats`,
`perf_monitor_fprint_stats`, `perf_monitor_print_stats`, and
`perf_monitor_get_overhead_percent`.

## Configuration header guard (`src/utils/config.h`)

`src/utils/config.h` uses the include guard `UTILS_CONFIG_H`; see
[configuration-options.md](configuration-options.md) for its structs,
presets, environment variables, and API functions.

## Windows / MSVC / clang-cl compatibility shims (src/compat/)

The four headers under `src/compat/complex.h`, `src/compat/pthread.h`,
`src/compat/time.h`, and `src/compat/unistd.h` bridge C99 complex
arithmetic and POSIX APIs on Windows while forwarding via include_next
on GCC/Clang/MinGW hosts:

- **`src/compat/complex.h`** (`QSIM_COMPLEX_COMPAT_H`): under Windows
  clang-cl in C mode, defines C99 complex helpers including `csqrt`
  and `cpow` (`src/compat/complex.h`) and links clang_rt.builtins;
  plain MSVC C builds fail fast with an #error directive because MSVC C
  lacks C99 complex arithmetic (`src/compat/complex.h`).
- **`src/compat/pthread.h`** (`QSIM_PTHREAD_COMPAT_H`): on non-MinGW
  Windows, maps POSIX mutex, condition variable, thread, and once types
  to Win32 primitives (`PTHREAD_MUTEX_INITIALIZER`, `PTHREAD_ONCE_INIT`)
  using internal helpers `qsim_pthread_mutex_init_once`,
  `qsim_pthread_mutex_ensure`, `qsim_pthread_entry`, and
  `qsim_pthread_once_callback` (`src/compat/pthread.h`).
- **`src/compat/time.h`** (`QSIM_TIME_COMPAT_H`): on non-MinGW Windows C
  builds, provides `clock_gettime` and `nanosleep` over struct timespec
  using Win32 timespec_get and Sleep (`src/compat/time.h`).
- **`src/compat/unistd.h`** (`QSIM_UNISTD_COMPAT_H`): on Windows, maps
  `getpid` to _getpid, defines _SC_* constants for `sysconf`, and
  provides `usleep` and `sleep` over Win32 Sleep (`src/compat/unistd.h`).

```c
#include "compat/complex.h"
#include "compat/pthread.h"
#include "compat/time.h"
#include "compat/unistd.h"

double _Complex z = csqrt(-1.0 + 0.0 * I);
double _Complex w = cpow(z, 2.0 + 0.0 * I);
struct timespec ts;
clock_gettime(CLOCK_MONOTONIC, &ts);
```

## See also

- [Configuration options](configuration-options.md) — full documentation
  of `src/utils/config.h` (`UTILS_CONFIG_H`).
- [Error codes](error-codes.md) — `src/utils/moonlab_status.h` and
  return-code conventions across subsystems.
- [MPDO API](mpdo-api.md) — tensor-network noisy density-matrix simulator
  sharing channel conventions with `src/quantum/noise.h`.
