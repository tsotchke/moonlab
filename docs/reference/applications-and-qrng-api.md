# Applications, QRNG, Entropy, and Frontier Domains API Reference

Moonlab organizes `src/applications/qrng.h`, `src/applications/health_tests.h`, `src/applications/hardware_entropy.h`, `src/applications/nist_sp800_22.h`, `src/applications/bell_test.h`, `src/applications/hep/lattice_z2_1d.h`, `src/applications/moonlab_export.h`, `src/applications/chip_fab_tcad.h`, and `src/applications/network_hep_bio.h` under two engineering tiers:

- **Tier 1 (Core Application, Entropy, and Stable ABI Modules):** `src/applications/qrng.h` (`src/applications/qrng.c`), `src/applications/health_tests.h` (`src/applications/health_tests.c`), `src/applications/hardware_entropy.h` (`src/applications/hardware_entropy.c`), `src/applications/nist_sp800_22.h` (`src/applications/nist_sp800_22.c`), `src/applications/bell_test.h` (`src/applications/bell_test.c`), `src/applications/hep/lattice_z2_1d.h` (`src/applications/hep/lattice_z2_1d.c`), `src/applications/moonlab_api.h`, and `src/applications/moonlab_export.h` (`src/applications/moonlab_qrng_export.c`, `src/applications/moonlab_export_lean.c`, `src/applications/moonlab_vqe_export.c`).
- **Tier 2 (v1.4.0 Frontier Prototypes):** `src/applications/chip_fab_tcad.h` (`src/applications/chip_fab_tcad.c`) and `src/applications/network_hep_bio.h` (`src/applications/network_hep_bio.c`), both omitting `MOONLAB_API` and implementing small-dimension exact solvers or analytical physical models.

> **Tier-1 Caveats and Visibility Gaps (`src/applications/qrng.c`, `src/applications/bell_test.h`, `src/applications/nist_sp800_22.h`):** (1) `src/applications/qrng.c` exhibits an allocation-failure lifetime defect at allocation fault points 21 through 26 under fault injection, and `qrng_v3_init` / `moonlab_qrng_bytes` implement a simulated hybrid quantum-plus-OS RNG rather than a physical device-independent QRNG or FIPS 140 validated module. (2) `src/applications/bell_test.h` omits `MOONLAB_API` on every function, `src/applications/nist_sp800_22.h` tags only 6 of 17 functions with `MOONLAB_API`, `src/applications/hardware_entropy.h` tags 6 of 17 functions with `MOONLAB_API`, and `src/applications/qrng.h` leaves 6 utility functions untagged, making untagged symbols invisible under hidden-visibility builds.

---

## Tier 1: Simulation-Backed Hybrid QRNG v3 and Stable Delivery

`src/applications/qrng.h` (guarded by `QUANTUM_SIM_H` and declaring `QUANTUM_RNG_V3_VERSION_MAJOR`, `QUANTUM_RNG_V3_VERSION_MINOR`, and `QUANTUM_RNG_V3_VERSION_PATCH`) implements a three-layer architecture built over `src/applications/entropy_pool.h`, `src/quantum/state.h`, `src/quantum/gates.h`, `src/algorithms/bell_tests.h`, and `src/algorithms/grover.h`. The stable ABI surface in `src/applications/moonlab_export.h` wraps this engine through `moonlab_qrng_bytes` and `moonlab_qrng_get_status` in `src/applications/moonlab_qrng_export.c`, adding domain-separated SHAKE256 conditioning and mutex serialization.

- `qrng_v3_get_default_config`, `qrng_v3_init`, `qrng_v3_init_with_config`, `qrng_v3_init_from_seed`, and `qrng_v3_free` manage context lifecycle, while `qrng_v3_init_with_config` in `src/applications/qrng.c` carries the known allocation fault-injection lifetime defect across fault points 21 through 26.
- `qrng_v3_bytes`, `qrng_v3_uint64`, `qrng_v3_double`, and `qrng_v3_range` deliver output in DIRECT, GROVER, or BELL_VERIFIED modes, with `qrng_v3_output_is_uniform` returning 0 in GROVER mode because Grover amplitude amplification intentionally biases the distribution.
- `qrng_v3_grover_sample`, `qrng_v3_grover_sample_distribution`, and `qrng_v3_grover_multi_target` expose Grover-assisted sampling over the simulated state in `src/applications/qrng.h`.
- `qrng_v3_verify_quantum`, `qrng_v3_get_entanglement_entropy`, `qrng_v3_set_mode`, `qrng_v3_get_mode`, and `qrng_v3_get_stats` carry `MOONLAB_API`, whereas `qrng_v3_is_quantum_verified`, `qrng_v3_print_stats`, `qrng_v3_get_bell_history`, `qrng_v3_version`, `qrng_v3_error_string`, and `qrng_v3_mode_string` lack `MOONLAB_API` in `src/applications/qrng.h`.
- `moonlab_qrng_bytes` and `moonlab_qrng_get_status` in `src/applications/moonlab_export.h` enforce BELL_VERIFIED mode with continuous SP 800-90B health testing, SHAKE256 conditioning, and fail-closed buffer zeroization, while `MOONLAB_QRNG_CAP_HARDWARE_OS_ENTROPY`, `MOONLAB_QRNG_CAP_CONTINUOUS_HEALTH_TESTS`, `MOONLAB_QRNG_CAP_SHAKE256_CONDITIONED`, `MOONLAB_QRNG_CAP_BELL_SIMULATION_GATED`, `MOONLAB_QRNG_CAP_THREAD_SAFE`, `MOONLAB_QRNG_CAP_BELL_EPOCH_CERTIFIED`, `MOONLAB_QRNG_CAP_DEVICE_INDEPENDENT_SOURCE`, and `MOONLAB_QRNG_CAP_FIPS140_VALIDATED` report the exact assurance boundary.

```c
#define QUANTUM_SIM_H
#define QUANTUM_RNG_V3_VERSION_MAJOR 3
#define QUANTUM_RNG_V3_VERSION_MINOR 0
#define QUANTUM_RNG_V3_VERSION_PATCH 0

typedef enum {
    QRNG_V3_MODE_DIRECT,
    QRNG_V3_MODE_GROVER,
    QRNG_V3_MODE_BELL_VERIFIED
} qrng_v3_mode_t;

typedef enum {
    QRNG_V3_SUCCESS = 0,
    QRNG_V3_ERROR_NULL_CONTEXT = -1,
    QRNG_V3_ERROR_NULL_BUFFER = -2,
    QRNG_V3_ERROR_INVALID_PARAM = -3,
    QRNG_V3_ERROR_ENTROPY_FAILURE = -4,
    QRNG_V3_ERROR_QUANTUM_INIT = -5,
    QRNG_V3_ERROR_BELL_TEST_FAILED = -6,
    QRNG_V3_ERROR_OUT_OF_MEMORY = -7,
    QRNG_V3_ERROR_NOT_INITIALIZED = -8
} qrng_v3_error_t;

typedef struct {
    size_t num_qubits;
    qrng_v3_mode_t mode;
    int enable_bell_monitoring;
    uint64_t bell_test_interval;
    double min_acceptable_chsh;
    int enable_grover_cache;
    size_t grover_cache_size;
    size_t entropy_pool_size;
    int enable_background_entropy;
    size_t output_buffer_size;
    int enable_simd;
    int enable_performance_monitoring;
} qrng_v3_config_t;

typedef struct {
    uint64_t bytes_generated;
    uint64_t quantum_measurements;
    uint64_t grover_searches;
    uint64_t bell_tests_performed;
    uint64_t bell_tests_passed;
    uint64_t bell_epochs_certified;
    double average_chsh;
    double min_chsh;
    double max_chsh;
    uint64_t hardware_entropy_consumed;
    double current_entanglement_entropy;
    double avg_measurement_latency_ns;
    double throughput_mbps;
} qrng_v3_stats_t;

typedef struct {
    qrng_v3_config_t config;
    quantum_state_t *quantum_state;
    quantum_entropy_ctx_t entropy_ctx;
    entropy_pool_ctx_t *entropy_pool;
    bell_test_monitor_t *bell_monitor;
    uint64_t bytes_since_bell_test;
    uint8_t *output_buffer;
    size_t output_buffer_size;
    size_t buffer_pos;
    size_t buffer_valid;
    uint64_t *grover_cache;
    size_t grover_cache_pos;
    perf_monitor_ctx_t *perf_monitor;
    qrng_v3_stats_t stats;
    int initialized;
} qrng_v3_ctx_t;

/* MOONLAB_API functions in src/applications/qrng.h */
MOONLAB_API void qrng_v3_get_default_config(qrng_v3_config_t *config);
MOONLAB_API qrng_v3_error_t qrng_v3_init(qrng_v3_ctx_t **ctx);
MOONLAB_API qrng_v3_error_t qrng_v3_init_with_config(qrng_v3_ctx_t **ctx,
                                                     const qrng_v3_config_t *config);
MOONLAB_API void qrng_v3_free(qrng_v3_ctx_t *ctx);
MOONLAB_API qrng_v3_error_t qrng_v3_bytes(qrng_v3_ctx_t *ctx, uint8_t *buffer, size_t size);
MOONLAB_API qrng_v3_error_t qrng_v3_uint64(qrng_v3_ctx_t *ctx, uint64_t *value);
MOONLAB_API qrng_v3_error_t qrng_v3_double(qrng_v3_ctx_t *ctx, double *value);
MOONLAB_API qrng_v3_error_t qrng_v3_range(qrng_v3_ctx_t *ctx, uint64_t min, uint64_t max, uint64_t *value);
MOONLAB_API qrng_v3_error_t qrng_v3_grover_sample(qrng_v3_ctx_t *ctx, uint64_t *value);
MOONLAB_API qrng_v3_error_t qrng_v3_grover_sample_distribution(qrng_v3_ctx_t *ctx,
                                                                 double (*target_distribution)(uint64_t),
                                                                 uint64_t *value);
MOONLAB_API qrng_v3_error_t qrng_v3_grover_multi_target(qrng_v3_ctx_t *ctx,
                                                        const uint64_t *targets,
                                                        size_t num_targets,
                                                        size_t *found_index,
                                                        uint64_t *value);
MOONLAB_API bell_test_result_t qrng_v3_verify_quantum(qrng_v3_ctx_t *ctx, size_t num_measurements);
MOONLAB_API double qrng_v3_get_entanglement_entropy(const qrng_v3_ctx_t *ctx);
MOONLAB_API qrng_v3_error_t qrng_v3_set_mode(qrng_v3_ctx_t *ctx, qrng_v3_mode_t mode);
MOONLAB_API qrng_v3_mode_t qrng_v3_get_mode(const qrng_v3_ctx_t *ctx);
MOONLAB_API int qrng_v3_output_is_uniform(const qrng_v3_ctx_t *ctx);
MOONLAB_API qrng_v3_error_t qrng_v3_get_stats(const qrng_v3_ctx_t *ctx, qrng_v3_stats_t *stats);
MOONLAB_API qrng_v3_error_t qrng_v3_init_from_seed(qrng_v3_ctx_t **ctx,
                                                   const uint8_t *seed, size_t seed_len);

/* Untagged utility functions in src/applications/qrng.h (no MOONLAB_API) */
int qrng_v3_is_quantum_verified(const qrng_v3_ctx_t *ctx);
void qrng_v3_print_stats(const qrng_v3_ctx_t *ctx);
const bell_test_monitor_t* qrng_v3_get_bell_history(const qrng_v3_ctx_t *ctx);
const char* qrng_v3_version(void);
const char* qrng_v3_error_string(qrng_v3_error_t error);
const char* qrng_v3_mode_string(qrng_v3_mode_t mode);

/* Stable ABI delivery surface in src/applications/moonlab_export.h */
typedef struct {
    uint32_t struct_size;
    uint32_t api_version;
    uint64_t capabilities;
    uint64_t conditioned_requests;
    uint64_t raw_bytes_generated;
    uint64_t bell_tests_performed;
    uint64_t bell_tests_passed;
    double average_chsh;
    double minimum_chsh;
} moonlab_qrng_status_t;

MOONLAB_API int moonlab_qrng_bytes(uint8_t* buf, size_t size);
MOONLAB_API int moonlab_qrng_get_status(moonlab_qrng_status_t* status);
```

| Constant / Enum Value | Header | Meaning |
|---|---|---|
| `QRNG_V3_MODE_DIRECT` / `QRNG_V3_MODE_GROVER` / `QRNG_V3_MODE_BELL_VERIFIED` | `src/applications/qrng.h` | QRNG v3 operation modes |
| `QRNG_V3_SUCCESS` | `src/applications/qrng.h` | Operation succeeded (0) |
| `QRNG_V3_ERROR_NULL_CONTEXT` / `QRNG_V3_ERROR_NULL_BUFFER` | `src/applications/qrng.h` | Null pointer argument (-1 / -2) |
| `QRNG_V3_ERROR_INVALID_PARAM` / `QRNG_V3_ERROR_ENTROPY_FAILURE` | `src/applications/qrng.h` | Invalid config or entropy pool failure (-3 / -4) |
| `QRNG_V3_ERROR_QUANTUM_INIT` / `QRNG_V3_ERROR_BELL_TEST_FAILED` | `src/applications/qrng.h` | State init or CHSH check failure (-5 / -6) |
| `QRNG_V3_ERROR_OUT_OF_MEMORY` / `QRNG_V3_ERROR_NOT_INITIALIZED` | `src/applications/qrng.h` | Allocation failure or uninitialized context (-7 / -8) |

---

## Tier 1: NIST SP 800-90B Health Tests

`src/applications/health_tests.h` (guarded by `HEALTH_TESTS_H`) implements NIST SP 800-90B Repetition Count Tests (RCT), Adaptive Proportion Tests (APT), and startup health checks in `src/applications/health_tests.c`. All functions except `health_get_recommended_config` carry `MOONLAB_API`; as noted in `src/applications/health_tests.h`, these routines are SP 800-90B health-test building blocks rather than a FIPS 140-3 validation.

- `health_tests_init`, `health_tests_init_custom`, `health_tests_free`, and `health_tests_reset` manage context lifetime with defaults tuned for at least 4 bits of min-entropy per sample (RCT cutoff 31, APT cutoff 354, APT window 512).
- `health_tests_startup`, `health_tests_run`, `health_tests_run_batch`, `health_test_rct`, and `health_test_apt` execute startup and continuous per-sample checks.
- `health_calculate_rct_cutoff`, `health_calculate_apt_cutoff`, `health_get_recommended_config`, and `health_validate_config` compute and verify SP 800-90B cutoff thresholds.
- `health_tests_get_stats`, `health_tests_startup_complete`, `health_tests_print_stats`, `health_tests_set_callback`, `health_tests_set_enabled`, and `health_error_string` provide monitoring, failure callbacks, and error formatting.

```c
#define HEALTH_TESTS_H

typedef enum {
    HEALTH_SUCCESS = 0,
    HEALTH_ERROR_RCT_FAILURE = -1,
    HEALTH_ERROR_APT_FAILURE = -2,
    HEALTH_ERROR_STARTUP_FAILURE = -3,
    HEALTH_ERROR_INVALID_PARAM = -4,
    HEALTH_ERROR_NOT_INITIALIZED = -5
} health_error_t;

typedef struct {
    uint32_t rct_cutoff;
    uint32_t apt_cutoff;
    uint32_t apt_window_size;
    uint32_t startup_test_samples;
    double min_entropy_estimate;
} health_test_config_t;

typedef struct {
    uint64_t rct_failures;
    uint64_t apt_failures;
    uint64_t startup_failures;
    uint64_t samples_tested;
    uint64_t total_failures;
    uint8_t rct_last_sample;
    uint32_t rct_current_count;
    uint8_t apt_first_sample;
    uint32_t apt_current_count;
    uint32_t apt_window_pos;
    uint8_t *apt_window_buffer;
    int startup_complete;
    int tests_enabled;
} health_test_stats_t;

typedef struct {
    health_test_config_t config;
    health_test_stats_t stats;
    void (*failure_callback)(health_error_t error, void *user_data);
    void *callback_user_data;
} health_test_ctx_t;

MOONLAB_API health_error_t health_tests_init(health_test_ctx_t *ctx);
MOONLAB_API health_error_t health_tests_init_custom(health_test_ctx_t *ctx, const health_test_config_t *config);
MOONLAB_API void health_tests_free(health_test_ctx_t *ctx);
MOONLAB_API void health_tests_reset(health_test_ctx_t *ctx);
MOONLAB_API health_error_t health_tests_startup(health_test_ctx_t *ctx, const uint8_t *samples, size_t num_samples);
MOONLAB_API health_error_t health_tests_run(health_test_ctx_t *ctx, uint8_t sample);
MOONLAB_API health_error_t health_tests_run_batch(health_test_ctx_t *ctx, const uint8_t *samples, size_t num_samples);
MOONLAB_API health_error_t health_test_rct(health_test_ctx_t *ctx, uint8_t sample);
MOONLAB_API health_error_t health_test_apt(health_test_ctx_t *ctx, uint8_t sample);
MOONLAB_API uint32_t health_calculate_rct_cutoff(double min_entropy);
MOONLAB_API uint32_t health_calculate_apt_cutoff(double min_entropy, uint32_t window_size);
void health_get_recommended_config(double min_entropy, health_test_config_t *config);
MOONLAB_API health_test_stats_t health_tests_get_stats(const health_test_ctx_t *ctx);
MOONLAB_API int health_tests_startup_complete(const health_test_ctx_t *ctx);
MOONLAB_API void health_tests_print_stats(const health_test_ctx_t *ctx);
MOONLAB_API void health_tests_set_callback(health_test_ctx_t *ctx,
                                           void (*callback)(health_error_t error, void *user_data),
                                           void *user_data);
MOONLAB_API void health_tests_set_enabled(health_test_ctx_t *ctx, int enabled);
MOONLAB_API const char* health_error_string(health_error_t error);
MOONLAB_API int health_validate_config(const health_test_config_t *config);
```

| Enum Constant | Value | Meaning in `src/applications/health_tests.h` |
|---|---:|---|
| `HEALTH_SUCCESS` | 0 | Health test passed |
| `HEALTH_ERROR_RCT_FAILURE` | -1 | Repetition Count Test failed |
| `HEALTH_ERROR_APT_FAILURE` | -2 | Adaptive Proportion Test failed |
| `HEALTH_ERROR_STARTUP_FAILURE` | -3 | Startup health test failed |
| `HEALTH_ERROR_INVALID_PARAM` | -4 | Invalid argument or configuration |
| `HEALTH_ERROR_NOT_INITIALIZED` | -5 | Health test context not initialized |

---

## Tier 1: Hardware Entropy Source Abstraction

`src/applications/hardware_entropy.h` (guarded by `HARDWARE_ENTROPY_H`) abstracts platform TRNGs and OS entropy pools across Intel RDSEED, RDRAND, getrandom, kernel random devices, and a last-resort CPU timing-jitter sampler in `src/applications/hardware_entropy.c`.

- `entropy_init`, `entropy_free`, `entropy_get_bytes`, `entropy_get_uint64`, `entropy_jitter`, and `entropy_source_name` carry `MOONLAB_API` in `src/applications/hardware_entropy.h`.
- `entropy_get_capabilities`, `entropy_get_bytes_from_source`, `rdrand_get_uint64`, `rdseed_get_uint64`, `rdrand_available`, `rdseed_available`, `entropy_getrandom`, `entropy_dev_random`, `entropy_dev_urandom`, `entropy_quality_estimate`, and `entropy_print_stats` lack `MOONLAB_API` in `src/applications/hardware_entropy.h`.
- As documented in `src/applications/hardware_entropy.h`, `entropy_jitter` is strictly a fallback when all hardware and OS entropy sources fail and must not replace `src/applications/entropy_pool.h` for primary entropy collection.

```c
#define HARDWARE_ENTROPY_H

typedef enum {
    ENTROPY_SOURCE_RDSEED,
    ENTROPY_SOURCE_RDRAND,
    ENTROPY_SOURCE_GETRANDOM,
    ENTROPY_SOURCE_DEV_RANDOM,
    ENTROPY_SOURCE_DEV_URANDOM,
    ENTROPY_SOURCE_JITTER,
    ENTROPY_SOURCE_FALLBACK,
    ENTROPY_SOURCE_NONE
} entropy_source_type_t;

typedef struct {
    int has_rdrand;
    int has_rdseed;
    int has_getrandom;
    int has_dev_random;
    int has_dev_urandom;
    int has_jitter;
    entropy_source_type_t preferred_source;
} entropy_capabilities_t;

typedef struct {
    entropy_capabilities_t caps;
    int dev_random_fd;
    int dev_urandom_fd;
    uint64_t rdrand_failures;
    uint64_t rdseed_failures;
    uint64_t total_bytes;
    entropy_source_type_t last_source;
} entropy_ctx_t;

typedef enum {
    ENTROPY_SUCCESS = 0,
    ENTROPY_ERROR_NO_SOURCE = -1,
    ENTROPY_ERROR_INSUFFICIENT = -2,
    ENTROPY_ERROR_SYSCALL = -3,
    ENTROPY_ERROR_TIMEOUT = -4,
    ENTROPY_ERROR_INVALID_PARAM = -5
} entropy_error_t;

/* MOONLAB_API functions */
MOONLAB_API entropy_error_t entropy_init(entropy_ctx_t *ctx);
MOONLAB_API void entropy_free(entropy_ctx_t *ctx);
MOONLAB_API entropy_error_t entropy_get_bytes(entropy_ctx_t *ctx, uint8_t *buffer, size_t size);
MOONLAB_API entropy_error_t entropy_get_uint64(entropy_ctx_t *ctx, uint64_t *value);
MOONLAB_API entropy_error_t entropy_jitter(uint8_t *buffer, size_t size);
MOONLAB_API const char* entropy_source_name(entropy_source_type_t source);

/* Untagged helpers (no MOONLAB_API) */
entropy_capabilities_t entropy_get_capabilities(const entropy_ctx_t *ctx);
entropy_error_t entropy_get_bytes_from_source(entropy_ctx_t *ctx, uint8_t *buffer, size_t size,
                                              entropy_source_type_t source);
int rdrand_get_uint64(uint64_t *value);
int rdseed_get_uint64(uint64_t *value);
int rdrand_available(void);
int rdseed_available(void);
ssize_t entropy_getrandom(uint8_t *buffer, size_t size, unsigned int flags);
ssize_t entropy_dev_random(entropy_ctx_t *ctx, uint8_t *buffer, size_t size, int blocking);
ssize_t entropy_dev_urandom(entropy_ctx_t *ctx, uint8_t *buffer, size_t size);
double entropy_quality_estimate(entropy_source_type_t source);
void entropy_print_stats(const entropy_ctx_t *ctx);
```

---

## Tier 1: NIST SP 800-22 Statistical Test Suite

`src/applications/nist_sp800_22.h` (guarded by `MOONLAB_NIST_SP800_22_H`) exposes all 15 SP 800-22 rev 1a statistical tests (splitting Cumulative Sums into forward and reverse plus Random Excursions and Variant) plus `sp800_22_run_all` in `src/applications/nist_sp800_22.c`. Every test expects one bit per byte in the input buffer, returns a p-value in [0, 1] (passing at alpha = 0.01), and returns -1.0 when input length is below the minimum requirement; `sp800_22_longest_run` falls back to a reduced M = 8 binning below 6,272 bits with reduced statistical power.

Only `sp800_22_monobit`, `sp800_22_block_frequency`, `sp800_22_runs`, `sp800_22_longest_run`, `sp800_22_serial`, and `sp800_22_cusum_forward` carry `MOONLAB_API` in `src/applications/nist_sp800_22.h`; the remaining eleven functions (`sp800_22_rank`, `sp800_22_dft`, `sp800_22_non_overlapping_template`, `sp800_22_overlapping_template`, `sp800_22_universal`, `sp800_22_linear_complexity`, `sp800_22_approximate_entropy`, `sp800_22_cusum_reverse`, `sp800_22_random_excursions`, `sp800_22_random_excursions_variant`, and `sp800_22_run_all`) are untagged.

```c
#define MOONLAB_NIST_SP800_22_H

/* Exported MOONLAB_API tests */
MOONLAB_API double sp800_22_monobit(const uint8_t *bits, size_t nbits);
MOONLAB_API double sp800_22_block_frequency(const uint8_t *bits, size_t nbits, size_t M);
MOONLAB_API double sp800_22_runs(const uint8_t *bits, size_t nbits);
MOONLAB_API double sp800_22_longest_run(const uint8_t *bits, size_t nbits);
MOONLAB_API double sp800_22_serial(const uint8_t *bits, size_t nbits, size_t m);
MOONLAB_API double sp800_22_cusum_forward(const uint8_t *bits, size_t nbits);

/* Untagged tests and battery runner (no MOONLAB_API) */
double sp800_22_rank(const uint8_t *bits, size_t nbits);
double sp800_22_dft(const uint8_t *bits, size_t nbits);
double sp800_22_non_overlapping_template(const uint8_t *bits, size_t nbits);
double sp800_22_overlapping_template(const uint8_t *bits, size_t nbits);
double sp800_22_universal(const uint8_t *bits, size_t nbits);
double sp800_22_linear_complexity(const uint8_t *bits, size_t nbits, size_t M);
double sp800_22_approximate_entropy(const uint8_t *bits, size_t nbits, size_t m);
double sp800_22_cusum_reverse(const uint8_t *bits, size_t nbits);
double sp800_22_random_excursions(const uint8_t *bits, size_t nbits);
double sp800_22_random_excursions_variant(const uint8_t *bits, size_t nbits);
int    sp800_22_run_all(const uint8_t *bits, size_t nbits, double out_pvalues[15]);
```

---

## Tier 1: CHSH Bell Inequality Tests

`src/applications/bell_test.h` (guarded by `APPLICATIONS_BELL_TEST_H`) provides Bell state preparation, concurrence verification, CHSH inequality trials, angle sweeps, and noisy threshold searches in `src/applications/bell_test.c`. None of the 15 functions in `src/applications/bell_test.h` carry `MOONLAB_API`, so none are exported under hidden-visibility builds.

- `bell_state_prepare`, `bell_state_verify_entanglement`, and `bell_state_name` prepare and inspect the four two-qubit Bell states.
- `bell_test_default_config`, `bell_test_run_chsh`, `bell_test_measure_correlation`, `bell_test_print_results`, `bell_test_is_violation_significant`, and `bell_test_theoretical_S` configure, run, and analyze CHSH experiments against the classical limit 2 and Tsirelson bound 2 * sqrt(2).
- `bell_test_all_states`, `bell_test_angle_sweep`, `bell_test_benchmark`, `bell_test_run_noisy`, `bell_test_find_noise_threshold`, and `bell_test_main` cover multi-state verification, depolarizing noise sweeps, and CLI execution.

```c
#define APPLICATIONS_BELL_TEST_H

typedef enum {
    BELL_STATE_PHI_PLUS,
    BELL_STATE_PHI_MINUS,
    BELL_STATE_PSI_PLUS,
    BELL_STATE_PSI_MINUS
} bell_state_type_t;

typedef struct {
    int num_trials;
    bell_state_type_t state;
    double alice_angle_1;
    double alice_angle_2;
    double bob_angle_1;
    double bob_angle_2;
    uint64_t seed;
} bell_test_config_t;

typedef struct {
    int pp_count;
    int pm_count;
    int mp_count;
    int mm_count;
    double E_a1b1;
    double E_a1b2;
    double E_a2b1;
    double E_a2b2;
    double S;
    double S_error;
    int violates_classical;
    double sigma_violation;
    int total_trials;
    double execution_time_ms;
} bell_test_results_t;

int bell_state_prepare(quantum_state_t* state, bell_state_type_t type);
double bell_state_verify_entanglement(const quantum_state_t* state);
const char* bell_state_name(bell_state_type_t type);
bell_test_config_t bell_test_default_config(void);
int bell_test_run_chsh(const bell_test_config_t* config, bell_test_results_t* results);
double bell_test_measure_correlation(quantum_state_t* state,
                                     double alice_angle, double bob_angle, int num_trials);
void bell_test_print_results(const bell_test_results_t* results);
int bell_test_is_violation_significant(const bell_test_results_t* results, double confidence_level);
double bell_test_theoretical_S(double a1, double a2, double b1, double b2);
int bell_test_all_states(int num_trials, bell_test_results_t* results);
int bell_test_angle_sweep(int angle_steps, double* S_values, int trials_per_angle);
double bell_test_benchmark(int num_trials);
int bell_test_run_noisy(const bell_test_config_t* config,
                        double depolarizing_rate, bell_test_results_t* results);
double bell_test_find_noise_threshold(double target_S, double precision);
int bell_test_main(int argc, char** argv);
```

| Enum Constant | State in `src/applications/bell_test.h` |
|---|---|
| `BELL_STATE_PHI_PLUS` | (|00> + |11>) / sqrt(2) |
| `BELL_STATE_PHI_MINUS` | (|00> - |11>) / sqrt(2) |
| `BELL_STATE_PSI_PLUS` | (|01> + |10>) / sqrt(2) |
| `BELL_STATE_PSI_MINUS` | (|01> - |10>) / sqrt(2) |

---

## Tier 1: 1+1D Z2 Lattice Gauge Theory and Stable Export Surface

`src/applications/hep/lattice_z2_1d.h` (guarded by `MOONLAB_LATTICE_Z2_1D_H`) constructs open-boundary 1+1D Z2 lattice gauge theory Hamiltonians on 2*N - 1 interleaved matter-and-link qubits, exporting all four functions with `MOONLAB_API`: `z2_lgt_1d_build_pauli_sum`, `z2_lgt_1d_num_qubits`, `z2_lgt_1d_gauss_law_pauli`, and `z2_lgt_1d_wilson_line_pauli`. The stable ABI in `src/applications/moonlab_export.h` mirrors the builder and Gauss-law helpers via `moonlab_z2_lgt_1d_build` and `moonlab_z2_lgt_1d_gauss_law`.

`src/applications/moonlab_export.h` (guarded by `MOONLAB_EXPORT_H`) also defines the opaque VQE solver handle struct `vqe_solver` (aliased to moonlab_vqe_solver_t) consumed by `moonlab_vqe_gradient`, `moonlab_vqe_qgt`, `moonlab_vqe_berry_curvature`, `moonlab_vqe_natural_gradient`, `moonlab_vqe_set_allow_stochastic_gradient`, and `moonlab_vqe_set_allow_approximate_gradient`, together with runtime discovery via `moonlab_abi_version`, `moonlab_get_runtime_capabilities`, `moonlab_status_string`, and the `MOONLAB_API` macro from `src/applications/moonlab_api.h` (`MOONLAB_API_H`).

```c
/* src/applications/hep/lattice_z2_1d.h */
#define MOONLAB_LATTICE_Z2_1D_H

typedef struct {
    uint32_t num_matter_sites;
    double   t_hop;
    double   h_link;
    double   mass;
    double   gauss_penalty;
} z2_lgt_config_t;

MOONLAB_API int z2_lgt_1d_build_pauli_sum(const z2_lgt_config_t* cfg,
                                          uint8_t** out_paulis,
                                          double**  out_coeffs,
                                          uint32_t* out_num_terms,
                                          uint32_t* out_num_qubits);
MOONLAB_API uint32_t z2_lgt_1d_num_qubits(const z2_lgt_config_t* cfg);
MOONLAB_API int z2_lgt_1d_gauss_law_pauli(const z2_lgt_config_t* cfg,
                                          uint32_t site_x,
                                          uint8_t* out_pauli);
MOONLAB_API int z2_lgt_1d_wilson_line_pauli(const z2_lgt_config_t* cfg,
                                            uint32_t link_start,
                                            uint32_t link_end,
                                            uint8_t* out_pauli);

/* src/applications/moonlab_export.h */
typedef struct vqe_solver moonlab_vqe_solver_t;

MOONLAB_API void moonlab_abi_version(int* major, int* minor, int* patch);
MOONLAB_API int moonlab_get_runtime_capabilities(moonlab_runtime_capabilities_v1* out);
MOONLAB_API int moonlab_z2_lgt_1d_build(uint32_t num_matter_sites,
                                        double t_hop, double h_link,
                                        double mass, double gauss_penalty,
                                        uint8_t** out_paulis, double** out_coeffs,
                                        uint32_t* out_num_terms, uint32_t* out_num_qubits);
MOONLAB_API int moonlab_z2_lgt_1d_gauss_law(uint32_t num_matter_sites,
                                            uint32_t site_x, uint8_t* out_pauli);
MOONLAB_API int moonlab_vqe_gradient(moonlab_vqe_solver_t* solver, const double* parameters,
                                     double* gradient_out, size_t num_parameters);
MOONLAB_API int moonlab_vqe_qgt(moonlab_vqe_solver_t* solver, const double* parameters,
                                double* qgt_out, size_t num_parameters);
MOONLAB_API int moonlab_vqe_berry_curvature(moonlab_vqe_solver_t* solver, const double* parameters,
                                            double* berry_out, size_t num_parameters);
MOONLAB_API int moonlab_vqe_natural_gradient(moonlab_vqe_solver_t* solver, const double* parameters,
                                             const double* gradient, double regularization,
                                             double* direction_out, size_t num_parameters);
MOONLAB_API int moonlab_vqe_set_allow_stochastic_gradient(moonlab_vqe_solver_t* solver, int allow);
MOONLAB_API int moonlab_vqe_set_allow_approximate_gradient(moonlab_vqe_solver_t* solver, int allow);
MOONLAB_API const char* moonlab_status_string(int module, int status);
```

---

## Tier 2 (Frontier Prototypes): Chip Fab TCAD and Multi-Modality Hardware (`src/applications/chip_fab_tcad.h`)

`src/applications/chip_fab_tcad.h` (guarded by `MOONLAB_CHIP_FAB_TCAD_H`) and `src/applications/chip_fab_tcad.c` implement small-dimension diagonalization and closed-form analytical models for superconducting, silicon spin, neutral-atom, trapped-ion, and photonic hardware. All ten functions in `src/applications/chip_fab_tcad.h` omit `MOONLAB_API`, so none are exported under hidden-visibility builds.

- `moonlab_tcad_transmon_solve` (struct `moonlab_transmon_spectrum`) diagonalizes the charge-basis transmon Hamiltonian via dense Jacobi iteration in `src/applications/chip_fab_tcad.c`, capped at charge cutoff 4 to 40.
- `moonlab_tcad_fluxonium_solve` (struct `moonlab_fluxonium_spectrum`) diagonalizes the Fock-basis fluxonium Hamiltonian via dense Jacobi iteration in `src/applications/chip_fab_tcad.c`, capped at 8 to 64 Fock states.
- `moonlab_tcad_pyepr_extract` (struct `moonlab_epr_result`) and `moonlab_tcad_tls_t1_budget` (struct `moonlab_tls_t1_budget`) evaluate closed-form energy-participation Kerr/Purcell and dielectric-loss budget equations rather than 2D/3D finite-element Maxwell solves.
- `moonlab_tcad_fab_yield_mc` (struct `moonlab_fab_yield_result`) simulates heavy-hex frequency collisions with a fixed 3-frequency lattice pattern and LASIQ trim residual spread.
- `moonlab_tcad_sige_valley_splitting` (struct `moonlab_sige_valley_result`) solves a 32-point 1D finite-difference effective-mass Schrodinger equation with Monte Carlo alloy-disorder valley splitting.
- `moonlab_hw_rydberg_blockade` (struct `moonlab_rydberg_result`) and `moonlab_hw_trapped_ion_ms_gate` (struct `moonlab_trapped_ion_result`) compute analytical van der Waals blockade and Sorensen-Molmer motional-heating fidelity estimates rather than pulse-level open-system dynamics.
- `moonlab_photonic_permanent_ryser` evaluates the exact Ryser complex permanent restricted to matrix dimension n up to 16 (passing and returning C99 complex values), while `moonlab_photonic_gkp_logical_error` evaluates a closed-form Gaussian erfc GKP error estimate.

```c
#define MOONLAB_CHIP_FAB_TCAD_H

typedef struct moonlab_transmon_spectrum {
    double freq_01_ghz;
    double freq_12_ghz;
    double anharmonicity_ghz;
    double charge_dispersion_ghz;
    double levels_ghz[6];
} moonlab_transmon_spectrum_t;

typedef struct moonlab_fluxonium_spectrum {
    double freq_01_ghz;
    double freq_12_ghz;
    double anharmonicity_ghz;
    double levels_ghz[6];
} moonlab_fluxonium_spectrum_t;

typedef struct moonlab_epr_result {
    double self_kerr_q_mhz;
    double self_kerr_r_mhz;
    double cross_kerr_chi_mhz;
    double purcell_t1_us;
} moonlab_epr_result_t;

typedef struct moonlab_tls_t1_budget {
    double total_t1_us;
    double q_total;
    double loss_ms;
    double loss_ma;
    double loss_sa;
    double loss_bulk;
    double loss_purcell;
} moonlab_tls_t1_budget_t;

typedef struct moonlab_fab_yield_result {
    size_t num_qubits;
    double collision_free_yield_raw;
    double collision_free_yield_lasiq;
    double avg_collisions_raw;
    double avg_collisions_lasiq;
} moonlab_fab_yield_result_t;

typedef struct moonlab_sige_valley_result {
    double ground_energy_mev;
    double mean_valley_splitting_uev;
    double min_valley_splitting_uev;
    double max_valley_splitting_uev;
} moonlab_sige_valley_result_t;

typedef struct moonlab_rydberg_result {
    double blockade_radius_um;
    double v_vdw_mhz;
    bool blockaded;
    double cz_fidelity_est;
} moonlab_rydberg_result_t;

typedef struct moonlab_trapped_ion_result {
    double motional_heating_quanta;
    double ms_gate_fidelity;
} moonlab_trapped_ion_result_t;

int moonlab_tcad_transmon_solve(double e_j_ghz, double e_c_ghz, double n_g,
                                size_t n_cut, moonlab_transmon_spectrum_t* out);
int moonlab_tcad_fluxonium_solve(double e_j_ghz, double e_c_ghz, double e_l_ghz,
                                 double phi_ext_rad, size_t n_fock,
                                 moonlab_fluxonium_spectrum_t* out);
int moonlab_tcad_pyepr_extract(double e_j_ghz, double f_q_ghz, double f_r_ghz,
                               double p_q, double p_r, double g_mhz, double kappa_mhz,
                               moonlab_epr_result_t* out);
int moonlab_tcad_tls_t1_budget(double f_01_ghz,
                               double p_ms, double tan_ms,
                               double p_ma, double tan_ma,
                               double p_sa, double tan_sa,
                               double p_bulk, double tan_bulk,
                               double purcell_t1_us,
                               moonlab_tls_t1_budget_t* out);
int moonlab_tcad_fab_yield_mc(size_t num_qubits, double target_f_ghz, double anharm_ghz,
                              double jj_sigma_pct, double lasiq_residual_pct,
                              size_t mc_chips, uint64_t seed,
                              moonlab_fab_yield_result_t* out);
int moonlab_tcad_sige_valley_splitting(double well_width_nm, double e_field_mv_m,
                                       double ge_interface_width_nm,
                                       size_t mc_realizations, uint64_t seed,
                                       moonlab_sige_valley_result_t* out);
int moonlab_hw_rydberg_blockade(double c6_ghz_um6, double rabi_mhz,
                                double atom_dist_um, double atom_loss_prob,
                                moonlab_rydberg_result_t* out);
int moonlab_hw_trapped_ion_ms_gate(double heating_rate_q_per_s, double gate_time_us,
                                   double lamb_dicke_eta, double shuttling_time_us,
                                   moonlab_trapped_ion_result_t* out);
double _Complex moonlab_photonic_permanent_ryser(size_t n, const double _Complex* mat);
double moonlab_photonic_gkp_logical_error(double squeezing_db, double photon_loss_prob);
```

---

## Tier 2 (Frontier Prototypes): Quantum Networking, HEP, and Quantum Biology (`src/applications/network_hep_bio.h`)

`src/applications/network_hep_bio.h` (guarded by `MOONLAB_NETWORK_HEP_BIO_H`) and `src/applications/network_hep_bio.c` implement analytical networking rate formulas and small-dimension dense evolution models. All six functions omit `MOONLAB_API`, so none are exported under hidden-visibility builds.

- `moonlab_net_repeater_chain` (struct `moonlab_repeater_result`) and `moonlab_net_qkd_rates` (struct `moonlab_qkd_rates`) evaluate closed-form Werner-state BBPSSW purification, entanglement-swapping, decoy-state BB84, PLOB bound, and Twin-Field QKD rate equations in `src/applications/network_hep_bio.c`.
- `moonlab_hep_neutrino_oscillations` (struct `moonlab_neutrino_result`) calls `moonlab_lindblad_evolve` (`src/algorithms/dynamics/open_systems.h`) on a dense collective two-flavor Hamiltonian restricted to 2 to 4 neutrinos.
- `moonlab_hep_syk_otoc` (struct `moonlab_otoc_result`) runs midpoint RK2 Heisenberg evolution on a dense random GUE Hermitian matrix restricted to 2 to 4 qubits rather than Majorana fermion SYK dynamics.
- `moonlab_bio_fmo_7site_transfer` (struct `moonlab_fmo_result`) evolves the 8-level single-exciton Adolphs-Renger FMO Hamiltonian under pure dephasing and a site-3 sink jump operator via `moonlab_lindblad_evolve`, while `moonlab_bio_quantum_battery` (struct `moonlab_battery_result`) evaluates closed-form Dicke superabsorption power scaling.

```c
#define MOONLAB_NETWORK_HEP_BIO_H

typedef struct moonlab_repeater_result {
    double raw_link_transmittance;
    double bbpssw_purified_fidelity;
    double bbpssw_success_prob;
    double end_to_end_fidelity;
    double entanglement_rate_hz;
} moonlab_repeater_result_t;

typedef struct moonlab_qkd_rates {
    double distance_km;
    double transmittance_eta;
    double plob_repeaterless_bound;
    double bb84_rate_bits_per_pulse;
    double tf_qkd_rate_bits_per_pulse;
} moonlab_qkd_rates_t;

typedef struct moonlab_neutrino_result {
    size_t num_neutrinos;
    double electron_survival_prob;
    double flavor_entanglement_s;
} moonlab_neutrino_result_t;

typedef struct moonlab_otoc_result {
    double otoc_t0;
    double otoc_final;
    double scrambling_drop;
} moonlab_otoc_result_t;

typedef struct moonlab_fmo_result {
    double site1_final_pop;
    double site3_target_pop;
    double trapped_sink_efficiency;
} moonlab_fmo_result_t;

typedef struct moonlab_battery_result {
    size_t num_cells;
    double max_stored_energy;
    double peak_charging_power_collective;
    double peak_charging_power_parallel;
    double quantum_power_advantage;
} moonlab_battery_result_t;

int moonlab_net_repeater_chain(double total_distance_km, size_t num_segments,
                               double fiber_att_db_per_km, double init_bell_fidelity,
                               bool use_bbpssw_purification, double source_rate_hz,
                               moonlab_repeater_result_t* out);
int moonlab_net_qkd_rates(double distance_km, double fiber_att_db_per_km,
                          double qber, double dark_count_prob,
                          moonlab_qkd_rates_t* out);
int moonlab_hep_neutrino_oscillations(size_t num_neutrinos, double omega_vac,
                                      double mu_coupling, double t_end, size_t steps,
                                      moonlab_neutrino_result_t* out);
int moonlab_hep_syk_otoc(size_t num_qubits, double coupling_j, double t_end,
                         size_t steps, uint64_t seed, moonlab_otoc_result_t* out);
int moonlab_bio_fmo_7site_transfer(double dephasing_rate_inv_ps, double sink_rate_inv_ps,
                                   double t_end_ps, size_t steps,
                                   moonlab_fmo_result_t* out);
int moonlab_bio_quantum_battery(size_t num_cells, double omega_0, double drive_g,
                                moonlab_battery_result_t* out);
```

---

## Cluster Coverage Summary

Every W4 `src/applications/qrng.h`, `src/applications/health_tests.h`, `src/applications/hardware_entropy.h`, `src/applications/nist_sp800_22.h`, `src/applications/bell_test.h`, `src/applications/hep/lattice_z2_1d.h`, `src/applications/moonlab_export.h`, `src/applications/chip_fab_tcad.h`, and `src/applications/network_hep_bio.h` cluster is summarized below.

| Cluster / Module | Header | Tier | Visibility Status |
|---|---|---|---|
| `src/applications/QRNG` | `src/applications/qrng.h` | Tier 1 (fault-inject defect 21..26) | 18 `MOONLAB_API`, 6 untagged |
| `src/applications/QUANTUM` | `src/applications/qrng.h` | Tier 1 | Version and guard macros |
| `src/applications/HEALTH` | `src/applications/health_tests.h` | Tier 1 | 18 `MOONLAB_API`, 1 untagged |
| `src/applications/HARDWARE` | `src/applications/hardware_entropy.h` | Tier 1 | 6 `MOONLAB_API`, 12 untagged (11 unconditional + 1 `MOONLAB_TESTING` aarch64 helper) |
| `src/applications/rdrand` | `src/applications/hardware_entropy.h` | Tier 1 | Untagged |
| `src/applications/rdseed` | `src/applications/hardware_entropy.h` | Tier 1 | Untagged |
| `src/applications/sp800` | `src/applications/nist_sp800_22.h` | Tier 1 | 6 `MOONLAB_API`, 11 untagged |
| `src/applications/bell` | `src/applications/bell_test.h` | Tier 1 | Zero `MOONLAB_API` tags |
| `src/applications/BELL` | `src/applications/bell_test.h` | Tier 1 | Enum constants |
| `src/applications/APPLICATIONS` | `src/applications/bell_test.h` | Tier 1 | Header guard |
| `src/applications/hep/MOONLAB` | `src/applications/hep/lattice_z2_1d.h` | Tier 1 | All 4 functions `MOONLAB_API` |
| `src/applications/vqe` | `src/applications/moonlab_export.h` | Tier 1 | `MOONLAB_API` ABI surface |
| `chip_fab_tcad` | `src/applications/chip_fab_tcad.h` | Tier 2 (Frontier prototype) | Zero `MOONLAB_API` tags |
| `network_hep_bio` | `src/applications/network_hep_bio.h` | Tier 2 (Frontier prototype) | Zero `MOONLAB_API` tags |
