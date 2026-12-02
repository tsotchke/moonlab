# Performance Profiler API Reference

[tools/profiler/profiler.h](../../tools/profiler/profiler.h) (`TOOLS_PROFILER_H`, implemented in [tools/profiler/profiler.c](../../tools/profiler/profiler.c)) provides high-precision region timing, hierarchical call-stack self-time tracking, memory allocation tracking, gate statistics, microbenchmarking, and JSON/CSV export.

## Build gating and symbol visibility

- **Macro gating via QSIM_ENABLE_PROFILING:** In `tools/profiler/profiler.h`, the instrumentation macros `PROFILER_REGION_START`, `PROFILER_REGION_END`, `PROFILER_FUNCTION`, and `PROFILER_FUNCTION_END` expand to active calls to `profiler_region_start` and `profiler_region_end` only when QSIM_ENABLE_PROFILING is defined at compile time, and compile out to no-op expressions otherwise.
- **No MOONLAB_API export macros:** `tools/profiler/profiler.h` does not include `src/applications/moonlab_api.h` or annotate any `profiler_init` through `profiler_scope_end` declaration with MOONLAB_API, so symbols remain internal to static builds or default-visibility targets and are not exported from hidden-visibility shared libraries.

## Configuration constants, macros, and types

The profiler configuration in `tools/profiler/profiler.h` fixes static limits (`PROFILER_MAX_REGIONS`, `PROFILER_MAX_NAME_LEN`, `PROFILER_MAX_DEPTH`) and defines flag bits for timing, memory, hardware counters, and call-graph tracking.

| Symbol | Kind | Header | Purpose |
|---|---|---|---|
| `TOOLS_PROFILER_H` | `#define` | `tools/profiler/profiler.h` | Header include guard |
| `PROFILER_MAX_REGIONS` | `#define` | `tools/profiler/profiler.h` | Maximum tracked regions (256) |
| `PROFILER_MAX_NAME_LEN` | `#define` | `tools/profiler/profiler.h` | Maximum region name buffer length (64) |
| `PROFILER_MAX_DEPTH` | `#define` | `tools/profiler/profiler.h` | Maximum hierarchical call-stack depth (32) |
| `PROFILER_REGION_START` | `#define` macro | `tools/profiler/profiler.h` | Starts named region when QSIM_ENABLE_PROFILING is defined |
| `PROFILER_REGION_END` | `#define` macro | `tools/profiler/profiler.h` | Ends matching named region when QSIM_ENABLE_PROFILING is defined |
| `PROFILER_FUNCTION` | `#define` macro | `tools/profiler/profiler.h` | Starts region named after enclosing function when QSIM_ENABLE_PROFILING is defined |
| `PROFILER_FUNCTION_END` | `#define` macro | `tools/profiler/profiler.h` | Ends enclosing function region when QSIM_ENABLE_PROFILING is defined |
| `profiler_flags_t` | `typedef enum` | `tools/profiler/profiler.h` | Bitmask selecting enabled profiler subsystems |
| `PROFILER_TIMING` | enum constant | `tools/profiler/profiler.h` | Enable region timing (`0x01`) |
| `PROFILER_MEMORY` | enum constant | `tools/profiler/profiler.h` | Enable allocation tracking (`0x02`) |
| `PROFILER_COUNTERS` | enum constant | `tools/profiler/profiler.h` | Enable hardware counters (`0x04`) |
| `PROFILER_CALL_GRAPH` | enum constant | `tools/profiler/profiler.h` | Enable hierarchical call-graph tracking (`0x08`) |
| `PROFILER_ALL` | enum constant | `tools/profiler/profiler.h` | Enable all profiler flags (`0x0F`) |
| `profiler_time_t` | `typedef struct` | `tools/profiler/profiler.h` | High-precision tick/nanosecond timestamp wrapper |
| `profiler_region_t` | `typedef struct` | `tools/profiler/profiler.h` | Per-region call count, min/max/total/self time, Welford variance, and parent ID |
| `profiler_memory_stats_t` | `typedef struct` | `tools/profiler/profiler.h` | Cumulative and peak allocation counters |
| `profiler_gate_stats_t` | `typedef struct` | `tools/profiler/profiler.h` | 1Q/2Q/multi-qubit, measurement, per-gate counts, and gate timing |
| `profiler_ctx_t` | `typedef struct` | `tools/profiler/profiler.h` | Global profiler state holding region table, call stack, memory stats, and gate stats |
| `benchmark_result_t` | `typedef struct` | `tools/profiler/profiler.h` | Mean, standard deviation, min, max, iterations, and throughput |
| `profiler_scope_t` | `typedef struct` | `tools/profiler/profiler.h` | Scope handle pairing region ID and start timestamp |

## Full C declarations (`tools/profiler/profiler.h`)

```c
typedef struct {
    uint64_t ticks;
} profiler_time_t;

typedef struct {
    char name[PROFILER_MAX_NAME_LEN];
    uint64_t call_count;
    uint64_t total_time;
    uint64_t min_time;
    uint64_t max_time;
    uint64_t self_time;
    double mean;
    double m2;
    int parent_id;
} profiler_region_t;

typedef struct {
    uint64_t total_allocated;
    uint64_t total_freed;
    uint64_t current_usage;
    uint64_t peak_usage;
    uint64_t allocation_count;
    uint64_t free_count;
    uint64_t realloc_count;
} profiler_memory_stats_t;

typedef struct {
    uint64_t single_qubit_gates;
    uint64_t two_qubit_gates;
    uint64_t multi_qubit_gates;
    uint64_t measurements;
    uint64_t hadamard_count;
    uint64_t pauli_x_count;
    uint64_t pauli_y_count;
    uint64_t pauli_z_count;
    uint64_t cnot_count;
    uint64_t cz_count;
    uint64_t swap_count;
    uint64_t rotation_count;
    uint64_t gate_time_total;
} profiler_gate_stats_t;

typedef struct {
    int enabled;
    profiler_flags_t flags;
    profiler_region_t regions[PROFILER_MAX_REGIONS];
    int num_regions;
    int call_stack[PROFILER_MAX_DEPTH];
    int stack_depth;
    profiler_memory_stats_t memory;
    profiler_gate_stats_t gates;
    profiler_time_t start_time;
    uint64_t total_runtime;
} profiler_ctx_t;

typedef struct {
    double mean_ns;
    double std_ns;
    double min_ns;
    double max_ns;
    int iterations;
    double ops_per_sec;
} benchmark_result_t;

typedef struct {
    int region_id;
    profiler_time_t start;
} profiler_scope_t;

int profiler_init(profiler_flags_t flags);
void profiler_shutdown(void);
void profiler_reset(void);
profiler_ctx_t* profiler_get_context(void);
void profiler_set_enabled(int enable);
int profiler_is_enabled(void);

profiler_time_t profiler_get_time(void);
uint64_t profiler_elapsed_ns(profiler_time_t start, profiler_time_t end);
int profiler_region_start(const char* name);
void profiler_region_end(int region_id);
const profiler_region_t* profiler_get_region(const char* name);

void profiler_track_alloc(size_t size);
void profiler_track_free(size_t size);
void profiler_track_realloc(size_t old_size, size_t new_size);
const profiler_memory_stats_t* profiler_get_memory_stats(void);

void profiler_track_gate(const char* gate_type, int num_qubits);
void profiler_track_measurement(void);
const profiler_gate_stats_t* profiler_get_gate_stats(void);

void profiler_print_summary(void);
void profiler_print_timing_report(void);
void profiler_print_memory_report(void);
void profiler_print_gate_report(void);
int profiler_export_json(const char* path);
int profiler_export_csv(const char* path);

int profiler_benchmark(void (*func)(void*), void* data, int warmup_iterations, int bench_iterations, benchmark_result_t* result);
void profiler_print_benchmark(const char* name, const benchmark_result_t* result);

profiler_scope_t profiler_scope_begin(const char* name);
void profiler_scope_end(profiler_scope_t* scope);
```

## API behavior by subsystem

- **Global lifecycle:** `profiler_init`, `profiler_shutdown`, `profiler_reset`, `profiler_get_context`, `profiler_set_enabled`, and `profiler_is_enabled` initialize, reset, and toggle the global context in `tools/profiler/profiler.c`.
- **High-precision timing and scoped regions:** `profiler_get_time`, `profiler_elapsed_ns`, `profiler_region_start`, `profiler_region_end`, `profiler_get_region`, `profiler_scope_begin`, and `profiler_scope_end` record nanosecond timings and maintain the hierarchical call stack up to `PROFILER_MAX_DEPTH` in `tools/profiler/profiler.h`.
- **Memory and gate counters:** `profiler_track_alloc`, `profiler_track_free`, `profiler_track_realloc`, `profiler_get_memory_stats`, `profiler_track_gate`, `profiler_track_measurement`, and `profiler_get_gate_stats` accumulate allocation watermarks and per-gate histograms in `tools/profiler/profiler.c`.
- **Reporting, export, and microbenchmarking:** `profiler_print_summary`, `profiler_print_timing_report`, `profiler_print_memory_report`, `profiler_print_gate_report`, `profiler_export_json`, `profiler_export_csv`, `profiler_benchmark`, and `profiler_print_benchmark` emit console reports, serialize JSON or CSV artifacts, and run warmup-plus-measurement loops in `tools/profiler/profiler.h`.
