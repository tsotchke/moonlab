# SIMD, Memory Alignment, Accelerate, Metal Bridge & Gate Fusion — API reference

[src/optimization/simd_dispatch.h](../../src/optimization/simd_dispatch.h), [src/optimization/simd_ops.h](../../src/optimization/simd_ops.h), [src/optimization/simd_avx512.h](../../src/optimization/simd_avx512.h), [src/optimization/simd_sve.h](../../src/optimization/simd_sve.h), [src/optimization/memory_align.h](../../src/optimization/memory_align.h), [src/optimization/accelerate_ops.h](../../src/optimization/accelerate_ops.h), [src/optimization/parallel_ops.h](../../src/optimization/parallel_ops.h), [src/optimization/gpu_metal.h](../../src/optimization/gpu_metal.h), and [src/optimization/fusion/fusion.h](../../src/optimization/fusion/fusion.h) provide CPU SIMD dispatch, aligned allocation, Apple Accelerate/AMX bindings, OpenMP parallel Grover batching, Metal GPU bridging, and single-qubit gate fusion.

## Implementation status and visibility caveats

- **AVX-512 1Q unitary kernels use scalar loops:** `avx512_apply_gate_2x2` and `avx512_batch_apply_gate_2x2` declared in `src/optimization/simd_avx512.h` fall back to scalar C loops in `src/optimization/simd_avx512.c` rather than emitting 512-bit vector instructions, whereas reductions and Hadamard pair kernels (`avx512_sum_squared_magnitudes`, `avx512_hadamard_pairs`) use AVX-512 intrinsics when `AVX512_AVAILABLE` is enabled.
- **Same-qubit 1Q run-length fusion only:** `fuse_compile` in `src/optimization/fusion/fusion.h` collapses contiguous single-qubit gates on the same qubit into a single 2x2 matrix and flushes accumulators at two-qubit barriers, without multi-qubit cache-blocked or permutation-based fusion.
- **Apple Metal bridge precision and shader caveats:** `metal_hadamard_all` in `src/optimization/gpu_metal.h` dispatches the FP32 Metal kernel in `src/optimization/kernels/quantum_kernels.metal` which carries the native GPU diagonal-scale hadamard_all defect, and `metal_grover_diffusion` relies on grover_diffusion_fused in `src/optimization/kernels/quantum_kernels.metal` with threadgroup-level barriers.
- **Partial MOONLAB_API visibility coverage:** `src/optimization/fusion/fusion.h` tags every function with MOONLAB_API and `src/optimization/gpu_metal.h` tags core lifecycle, buffer, and Grover entry points, whereas `src/optimization/simd_avx512.h`, `src/optimization/simd_sve.h`, `src/optimization/memory_align.h`, and `src/optimization/parallel_ops.h` omit MOONLAB_API completely, and `src/optimization/simd_dispatch.h`, `src/optimization/simd_ops.h`, and `src/optimization/accelerate_ops.h` export only a subset of functions under hidden symbol visibility.

| Header | Header Guard | MOONLAB_API Coverage | Implementation Source |
|---|---|---|---|
| `src/optimization/simd_dispatch.h` | `SIMD_DISPATCH_H` | Partial (3 of 16 functions) | `src/optimization/simd_dispatch.c` |
| `src/optimization/simd_ops.h` | `SIMD_OPS_H` | Partial (2 of 16 functions) | `src/optimization/simd_ops.c` |
| `src/optimization/simd_avx512.h` | `SIMD_AVX512_H` | None (0 of 14 functions) | `src/optimization/simd_avx512.c` |
| `src/optimization/simd_sve.h` | `SIMD_SVE_H` | None (0 of 22 functions) | `src/optimization/simd_sve.c` |
| `src/optimization/memory_align.h` | `MEMORY_ALIGN_H` | None (0 of 19 functions: 16 unconditional + 3 under `MEMORY_ALIGN_TRACK_STATS`) | `src/optimization/memory_align.c` |
| `src/optimization/accelerate_ops.h` | `ACCELERATE_OPS_H` | Partial (4 of 22 functions) | `src/optimization/accelerate_ops.c` |
| `src/optimization/parallel_ops.h` | `GROVER_PARALLEL_H` | None (0 of 9 functions) | `src/optimization/parallel_ops.c` |
| `src/optimization/gpu_metal.h` | `METAL_BRIDGE_H` | Partial (18 of 33 functions) | `src/optimization/gpu_metal.mm` |
| `src/optimization/fusion/fusion.h` | `MOONLAB_FUSION_H` | Full (28 of 28 functions) | `src/optimization/fusion/fusion.c` |

## Runtime SIMD dispatch (`src/optimization/simd_dispatch.h`)

Runtime feature detection in `src/optimization/simd_dispatch.h` probes x86-64 and ARM64 vector extensions and selects per-operation backends, honoring the MOONLAB_SIMD_FORCE_BASELINE environment override in `src/optimization/simd_dispatch.c` and CMake options QSIM_ENABLE_AVX512, QSIM_ENABLE_AVX2, QSIM_ENABLE_NEON, and QSIM_ENABLE_SVE. Compile-time architecture detection in `src/optimization/simd_dispatch.h` defines `SIMD_ARCH_X86`, `SIMD_ARCH_ARM64`, `SIMD_ARCH_ARM32`, `SIMD_ARCH_UNKNOWN`, and `SIMD_ARCH_NAME`.

### Dispatch constants and types

| Symbol | Kind | Header | Purpose |
|---|---|---|---|
| `SIMD_DISPATCH_H` | `#define` | `src/optimization/simd_dispatch.h` | Header include guard |
| `SIMD_ARCH_X86` | `#define` | `src/optimization/simd_dispatch.h` | Defined to 1 on x86/x86-64 targets |
| `SIMD_ARCH_ARM64` | `#define` | `src/optimization/simd_dispatch.h` | Defined to 1 on AArch64 targets |
| `SIMD_ARCH_ARM32` | `#define` | `src/optimization/simd_dispatch.h` | Defined to 1 on 32-bit ARM targets |
| `SIMD_ARCH_UNKNOWN` | `#define` | `src/optimization/simd_dispatch.h` | Defined to 1 on other architectures |
| `SIMD_ARCH_NAME` | `#define` | `src/optimization/simd_dispatch.h` | Architecture display string literal |
| `simd_capability_t` | `typedef enum` | `src/optimization/simd_dispatch.h` | Bitmask of CPU SIMD extensions |
| `SIMD_CAP_SSE2` | enum constant | `src/optimization/simd_dispatch.h` | x86 SSE2 bit `(1 << 0)` |
| `SIMD_CAP_SSE3` | enum constant | `src/optimization/simd_dispatch.h` | x86 SSE3 bit `(1 << 1)` |
| `SIMD_CAP_SSSE3` | enum constant | `src/optimization/simd_dispatch.h` | x86 SSSE3 bit `(1 << 2)` |
| `SIMD_CAP_SSE4_1` | enum constant | `src/optimization/simd_dispatch.h` | x86 SSE4.1 bit `(1 << 3)` |
| `SIMD_CAP_SSE4_2` | enum constant | `src/optimization/simd_dispatch.h` | x86 SSE4.2 bit `(1 << 4)` |
| `SIMD_CAP_AVX` | enum constant | `src/optimization/simd_dispatch.h` | x86 AVX bit `(1 << 5)` |
| `SIMD_CAP_AVX2` | enum constant | `src/optimization/simd_dispatch.h` | x86 AVX2 bit `(1 << 6)` |
| `SIMD_CAP_FMA` | enum constant | `src/optimization/simd_dispatch.h` | x86 FMA3 bit `(1 << 7)` |
| `SIMD_CAP_AVX512F` | enum constant | `src/optimization/simd_dispatch.h` | AVX-512 Foundation `(1 << 8)` |
| `SIMD_CAP_AVX512BW` | enum constant | `src/optimization/simd_dispatch.h` | AVX-512 Byte/Word `(1 << 9)` |
| `SIMD_CAP_AVX512DQ` | enum constant | `src/optimization/simd_dispatch.h` | AVX-512 Double/Quadword `(1 << 10)` |
| `SIMD_CAP_AVX512VL` | enum constant | `src/optimization/simd_dispatch.h` | AVX-512 Vector Length `(1 << 11)` |
| `SIMD_CAP_AVX512CD` | enum constant | `src/optimization/simd_dispatch.h` | AVX-512 Conflict Detection `(1 << 12)` |
| `SIMD_CAP_AVX512VNNI` | enum constant | `src/optimization/simd_dispatch.h` | AVX-512 VNNI `(1 << 13)` |
| `SIMD_CAP_NEON` | enum constant | `src/optimization/simd_dispatch.h` | ARM NEON bit `(1 << 16)` |
| `SIMD_CAP_SVE` | enum constant | `src/optimization/simd_dispatch.h` | ARM SVE bit `(1 << 17)` |
| `SIMD_CAP_SVE2` | enum constant | `src/optimization/simd_dispatch.h` | ARM SVE2 bit `(1 << 18)` |
| `SIMD_CAP_DOTPROD` | enum constant | `src/optimization/simd_dispatch.h` | ARM SDOT/UDOT bit `(1 << 19)` |
| `SIMD_CAP_AMX` | enum constant | `src/optimization/simd_dispatch.h` | Apple AMX bit `(1 << 24)` |
| `SIMD_CAP_INTEL_AMX` | enum constant | `src/optimization/simd_dispatch.h` | Intel AMX bit `(1 << 25)` |
| `simd_level_t` | `typedef enum` | `src/optimization/simd_dispatch.h` | Ordered SIMD capability level |
| `SIMD_LEVEL_SCALAR` | enum constant | `src/optimization/simd_dispatch.h` | Level 0 scalar fallback |
| `SIMD_LEVEL_SSE2` | enum constant | `src/optimization/simd_dispatch.h` | Level 1 (128-bit SSE2) |
| `SIMD_LEVEL_AVX` | enum constant | `src/optimization/simd_dispatch.h` | Level 2 (256-bit AVX) |
| `SIMD_LEVEL_AVX2` | enum constant | `src/optimization/simd_dispatch.h` | Level 3 (256-bit AVX2 + FMA) |
| `SIMD_LEVEL_AVX512` | enum constant | `src/optimization/simd_dispatch.h` | Level 4 (512-bit AVX-512) |
| `SIMD_LEVEL_NEON` | enum constant | `src/optimization/simd_dispatch.h` | Level 1 (128-bit ARM NEON) |
| `SIMD_LEVEL_SVE` | enum constant | `src/optimization/simd_dispatch.h` | Level 3 (variable-width ARM SVE) |
| `SIMD_LEVEL_SVE2` | enum constant | `src/optimization/simd_dispatch.h` | Level 4 (ARM SVE2) |
| `simd_operation_t` | `typedef enum` | `src/optimization/simd_dispatch.h` | Operation selector for dispatch queries |
| `SIMD_OP_SUM_SQUARED_MAG` | enum constant | `src/optimization/simd_dispatch.h` | Sum of squared magnitudes |
| `SIMD_OP_NORMALIZE` | enum constant | `src/optimization/simd_dispatch.h` | Amplitude normalization |
| `SIMD_OP_COMPLEX_SWAP` | enum constant | `src/optimization/simd_dispatch.h` | Pairwise complex swap |
| `SIMD_OP_COMPLEX_NEGATE` | enum constant | `src/optimization/simd_dispatch.h` | Complex negation |
| `SIMD_OP_APPLY_PHASE` | enum constant | `src/optimization/simd_dispatch.h` | Phase multiplication |
| `SIMD_OP_MULTIPLY_I` | enum constant | `src/optimization/simd_dispatch.h` | Multiplication by imaginary unit |
| `SIMD_OP_CUMULATIVE_PROB` | enum constant | `src/optimization/simd_dispatch.h` | Cumulative probability search |
| `SIMD_OP_MATRIX_VEC_2X2` | enum constant | `src/optimization/simd_dispatch.h` | 2x2 complex matrix-vector multiply |
| `SIMD_OP_XOR_BYTES` | enum constant | `src/optimization/simd_dispatch.h` | Byte buffer XOR |
| `SIMD_OP_COUNT` | enum constant | `src/optimization/simd_dispatch.h` | Operation enum count |
| `simd_backend_t` | `typedef enum` | `src/optimization/simd_dispatch.h` | Active SIMD backend identifier |
| `SIMD_BACKEND_SCALAR` | enum constant | `src/optimization/simd_dispatch.h` | Scalar C backend |
| `SIMD_BACKEND_SSE2` | enum constant | `src/optimization/simd_dispatch.h` | x86 SSE2 backend |
| `SIMD_BACKEND_AVX` | enum constant | `src/optimization/simd_dispatch.h` | x86 AVX backend |
| `SIMD_BACKEND_AVX2` | enum constant | `src/optimization/simd_dispatch.h` | x86 AVX2 backend |
| `SIMD_BACKEND_AVX512` | enum constant | `src/optimization/simd_dispatch.h` | x86 AVX-512 backend |
| `SIMD_BACKEND_NEON` | enum constant | `src/optimization/simd_dispatch.h` | ARM NEON backend |
| `SIMD_BACKEND_SVE` | enum constant | `src/optimization/simd_dispatch.h` | ARM SVE backend |
| `SIMD_BACKEND_SVE2` | enum constant | `src/optimization/simd_dispatch.h` | ARM SVE2 backend |
| `SIMD_BACKEND_ACCELERATE` | enum constant | `src/optimization/simd_dispatch.h` | Apple Accelerate backend |
| `simd_info_t` | `typedef struct` | `src/optimization/simd_dispatch.h` | Full CPU feature and cache struct |

### Dispatch functions

```c
int simd_runtime_has_avx512(void);
const simd_info_t* simd_detect_capabilities_full(void);
uint32_t simd_get_capability_flags(void);
int simd_has_capability(simd_capability_t cap);
simd_level_t simd_get_level(void);
const char* simd_get_capability_string(void);
MOONLAB_API simd_backend_t simd_get_backend(simd_operation_t op);
MOONLAB_API const char* simd_backend_name(simd_backend_t backend);
size_t simd_get_vector_width(void);
size_t simd_get_doubles_per_register(void);
size_t simd_get_complex_per_register(void);
size_t simd_get_unroll_factor(void);
size_t simd_get_min_array_size(void);
size_t simd_get_chunk_size(size_t element_size);
void simd_print_capabilities(void);
MOONLAB_API int simd_validate(void);
```

- `simd_detect_capabilities_full`, `simd_get_capability_flags`, `simd_has_capability`, `simd_get_level`, and `simd_get_capability_string` inspect cached CPU feature flags populated in `src/optimization/simd_dispatch.c`.
- `simd_runtime_has_avx512`, `simd_get_backend`, `simd_backend_name`, and `simd_validate` report whether AVX-512 execution is safe on the host CPU and map each operation selector to its active backend in `src/optimization/simd_dispatch.h`.
- `simd_get_vector_width`, `simd_get_doubles_per_register`, `simd_get_complex_per_register`, `simd_get_unroll_factor`, `simd_get_min_array_size`, `simd_get_chunk_size`, and `simd_print_capabilities` expose register geometry and L1-aware loop sizing from `src/optimization/simd_dispatch.h`.

## Portable SIMD kernels (`src/optimization/simd_ops.h`)

The baseline vectorized kernel header [src/optimization/simd_ops.h](../../src/optimization/simd_ops.h) (`SIMD_OPS_H`) provides SSE2, AVX2, NEON, and scalar state-vector primitives used by quantum gates, measurement sampling, and entropy mixing.

```c
typedef struct {
    int has_sse2;
    int has_sse3;
    int has_ssse3;
    int has_sse4_1;
    int has_avx;
    int has_avx2;
    int has_fma;
    int has_avx512f;
    int has_avx512dq;
    int has_arm_sve;
} simd_capabilities_t;

simd_capabilities_t simd_detect_capabilities(void);
const char* simd_capabilities_string(const simd_capabilities_t *caps);
MOONLAB_API double simd_sum_squared_magnitudes(const complex_t *amplitudes, size_t n);
void simd_normalize_amplitudes(complex_t *amplitudes, size_t n, double norm);
void simd_matrix2x2_vec_multiply(const complex_t matrix[4], const complex_t input[2], complex_t output[2]);
complex_t simd_complex_multiply(complex_t z1, complex_t z2);
MOONLAB_API void simd_compute_probabilities(const complex_t *amplitudes, double *probabilities, size_t n);
void simd_complex_swap(complex_t *amp0, complex_t *amp1, size_t n);
void simd_multiply_by_i(complex_t *amplitudes, size_t n, int negate);
void simd_negate(complex_t *amplitudes, size_t n);
void simd_apply_phase(complex_t *amplitudes, complex_t phase, size_t n);
void simd_hadamard_pair(complex_t *a0, complex_t *a1, size_t n);
void simd_xor_bytes(uint8_t *dest, const uint8_t *src, size_t n);
void simd_mix_entropy(const uint8_t *state, const uint8_t *entropy, uint8_t *output, size_t size);
uint64_t simd_cumulative_probability_search(const complex_t *amplitudes, size_t n, double random_threshold);
uint64_t simd_fast_measurement_sample(const complex_t *amplitudes, size_t n, double random_threshold);
```

- `simd_detect_capabilities` and `simd_capabilities_string` in `src/optimization/simd_ops.h` populate and format the legacy capability flags struct.
- `simd_sum_squared_magnitudes`, `simd_normalize_amplitudes`, `simd_compute_probabilities`, `simd_cumulative_probability_search`, and `simd_fast_measurement_sample` compute norm reductions, probability distributions, and Born-rule index searches in `src/optimization/simd_ops.c`.
- `simd_matrix2x2_vec_multiply`, `simd_complex_multiply`, `simd_complex_swap`, `simd_multiply_by_i`, `simd_negate`, `simd_apply_phase`, and `simd_hadamard_pair` execute single-qubit arithmetic and gate pair transforms in `src/optimization/simd_ops.h`.
- `simd_xor_bytes` and `simd_mix_entropy` perform SIMD XOR and entropy mixing for RNG buffers in `src/optimization/simd_ops.h`.

## AVX-512 kernels (`src/optimization/simd_avx512.h`)

The x86-64 AVX-512 backend in [src/optimization/simd_avx512.h](../../src/optimization/simd_avx512.h) (`SIMD_AVX512_H`) defines `AVX512_AVAILABLE` to 1 when compiled with AVX-512 Foundation support (-mavx512f -mavx512dq -mavx512bw -mavx512vl) and 0 otherwise.

```c
int avx512_is_available(void);
const char* avx512_get_features(void);
double avx512_sum_squared_magnitudes(const complex_t* amplitudes, size_t n);
void avx512_normalize_amplitudes(complex_t* amplitudes, size_t n, double norm);
void avx512_complex_swap(complex_t* amp0, complex_t* amp1, size_t n);
void avx512_negate(complex_t* amplitudes, size_t n);
void avx512_apply_phase(complex_t* amplitudes, complex_t phase, size_t n);
void avx512_multiply_by_i(complex_t* amplitudes, size_t n, int negate);
void avx512_compute_probabilities(const complex_t* amplitudes, double* probabilities, size_t n);
uint64_t avx512_cumulative_probability_search(const complex_t* amplitudes, size_t n, double random_threshold);
void avx512_apply_gate_2x2(const complex_t matrix[4], complex_t* amp0, complex_t* amp1);
void avx512_batch_apply_gate_2x2(const complex_t matrix[4], complex_t* amp0, complex_t* amp1, size_t n);
void avx512_hadamard_pairs(complex_t* amp0, complex_t* amp1, size_t n);
void avx512_xor_bytes(uint8_t* dest, const uint8_t* src, size_t n);
```

- `avx512_is_available` and `avx512_get_features` in `src/optimization/simd_avx512.h` probe runtime OSXSAVE and CPUID bits from the baseline-compiled dispatch unit.
- `avx512_sum_squared_magnitudes`, `avx512_normalize_amplitudes`, `avx512_complex_swap`, `avx512_negate`, `avx512_apply_phase`, `avx512_multiply_by_i`, `avx512_compute_probabilities`, `avx512_cumulative_probability_search`, `avx512_hadamard_pairs`, and `avx512_xor_bytes` implement 512-bit vector loops when `AVX512_AVAILABLE` is 1 in `src/optimization/simd_avx512.c`.
- `avx512_apply_gate_2x2` and `avx512_batch_apply_gate_2x2` in `src/optimization/simd_avx512.h` are implemented as scalar C loops in `src/optimization/simd_avx512.c` (Tier-2 scalar fallback inside an AVX-512 translation unit).

## ARM SVE and SVE2 kernels (`src/optimization/simd_sve.h`)

The Linux AArch64 Scalable Vector Extension backend in [src/optimization/simd_sve.h](../../src/optimization/simd_sve.h) (`SIMD_SVE_H`) defines `SVE_AVAILABLE` and `SVE2_AVAILABLE` to 1 only on non-Windows AArch64 builds with SVE/SVE2 compiler feature macros enabled.

```c
int sve_is_available(void);
int sve2_is_available(void);
uint32_t sve_get_vector_length(void);
size_t sve_get_doubles_per_register(void);
const char* sve_get_features(void);
double sve_sum_squared_magnitudes(const complex_t* amplitudes, size_t n);
void sve_normalize_amplitudes(complex_t* amplitudes, size_t n, double norm);
void sve_complex_swap(complex_t* amp0, complex_t* amp1, size_t n);
void sve_negate(complex_t* amplitudes, size_t n);
void sve_apply_phase(complex_t* amplitudes, complex_t phase, size_t n);
void sve_multiply_by_i(complex_t* amplitudes, size_t n, int negate);
void sve_compute_probabilities(const complex_t* amplitudes, double* probabilities, size_t n);
uint64_t sve_cumulative_probability_search(const complex_t* amplitudes, size_t n, double random_threshold);
void sve_hadamard_pairs(complex_t* amp0, complex_t* amp1, size_t n);
void sve_batch_apply_gate_2x2(const complex_t matrix[4], complex_t* amp0, complex_t* amp1, size_t n);
void sve_rotation_pairs(complex_t* amp0, complex_t* amp1, size_t n, double cos_half, double sin_half, char axis);
double sve_strided_sum_squared(const complex_t* amplitudes, size_t start, size_t stride, size_t count);
void sve_strided_swap(complex_t* amplitudes, size_t start0, size_t start1, size_t stride, size_t count);
void sve_strided_hadamard(complex_t* amplitudes, size_t start0, size_t start1, size_t stride, size_t count);
void sve_xor_bytes(uint8_t* dest, const uint8_t* src, size_t n);
void sve_mix_entropy(const uint8_t* state, const uint8_t* entropy, uint8_t* output, size_t size);
void sve_prefetch_amplitudes(const complex_t* amplitudes, size_t n, int write);
```

- `sve_is_available`, `sve2_is_available`, `sve_get_vector_length`, `sve_get_doubles_per_register`, and `sve_get_features` query Linux HWCAP flags and vector register width in `src/optimization/simd_sve.h`.
- `sve_sum_squared_magnitudes`, `sve_normalize_amplitudes`, `sve_complex_swap`, `sve_negate`, `sve_apply_phase`, `sve_multiply_by_i`, `sve_compute_probabilities`, and `sve_cumulative_probability_search` provide vector-length-agnostic predicated loops in `src/optimization/simd_sve.c`.
- `sve_hadamard_pairs`, `sve_batch_apply_gate_2x2`, `sve_rotation_pairs`, `sve_strided_sum_squared`, `sve_strided_swap`, `sve_strided_hadamard`, `sve_xor_bytes`, `sve_mix_entropy`, and `sve_prefetch_amplitudes` support contiguous and gather/scatter strided quantum gate updates, entropy mixing, and cache prefetching in `src/optimization/simd_sve.h`.

## Aligned memory allocator (`src/optimization/memory_align.h`)

The cross-platform aligned allocator in [src/optimization/memory_align.h](../../src/optimization/memory_align.h) (`MEMORY_ALIGN_H`) defines `SIMD_DEFAULT_ALIGNMENT` as 64 bytes and guards the complex_t typedef with `COMPLEX_T_DEFINED`.

| Symbol | Kind | Header | Purpose |
|---|---|---|---|
| `MEMORY_ALIGN_H` | `#define` | `src/optimization/memory_align.h` | Header include guard |
| `COMPLEX_T_DEFINED` | `#define` | `src/optimization/memory_align.h` | Guard preventing duplicate `complex_t` typedef |
| `SIMD_DEFAULT_ALIGNMENT` | `#define` | `src/optimization/memory_align.h` | Expands to `SIMD_ALIGN_64` |
| `simd_alignment_t` | `typedef enum` | `src/optimization/memory_align.h` | Supported SIMD alignment boundaries |
| `SIMD_ALIGN_16` | enum constant | `src/optimization/memory_align.h` | 16-byte alignment (SSE, NEON) |
| `SIMD_ALIGN_32` | enum constant | `src/optimization/memory_align.h` | 32-byte alignment (AVX, AVX2) |
| `SIMD_ALIGN_64` | enum constant | `src/optimization/memory_align.h` | 64-byte alignment (AVX-512, AMX) |
| `SIMD_ALIGN_128` | enum constant | `src/optimization/memory_align.h` | 128-byte alignment (ARM SVE) |
| `mem_alloc_stats_t` | `typedef struct` | `src/optimization/memory_align.h` | Debug allocation counter struct |
| `mem_platform_info_t` | `typedef struct` | `src/optimization/memory_align.h` | Host allocator and page-size metadata |

```c
void* simd_aligned_alloc(size_t size, size_t alignment);
void* simd_aligned_alloc_default(size_t size);
void simd_aligned_free(void* ptr, size_t size);
void* simd_aligned_realloc(void* ptr, size_t old_size, size_t new_size, size_t alignment);
complex_t* simd_alloc_complex_array(size_t num_elements);
void simd_free_complex_array(complex_t* ptr, size_t num_elements);
double* simd_alloc_double_array(size_t num_elements);
void simd_free_double_array(double* ptr, size_t num_elements);
uint64_t* simd_alloc_uint64_array(size_t num_elements);
void simd_free_uint64_array(uint64_t* ptr, size_t num_elements);
int simd_is_aligned(const void* ptr, size_t alignment);
size_t simd_get_optimal_alignment(void);
void simd_secure_zero(void* ptr, size_t size);
void simd_aligned_memcpy(void* dest, const void* src, size_t size, size_t alignment);
void simd_aligned_memset(void* ptr, int value, size_t size, size_t alignment);
mem_platform_info_t simd_get_platform_info(void);
/* Available when compiled with MEMORY_ALIGN_TRACK_STATS: */
void simd_get_alloc_stats(mem_alloc_stats_t* stats);
void simd_reset_alloc_stats(void);
void simd_print_alloc_stats(void);
```

- `simd_aligned_alloc`, `simd_aligned_alloc_default`, `simd_aligned_free`, `simd_aligned_realloc`, and `simd_secure_zero` zero-initialize new buffers and securely scrub freed buffers in `src/optimization/memory_align.c`.
- `simd_alloc_complex_array`, `simd_free_complex_array`, `simd_alloc_double_array`, `simd_free_double_array`, `simd_alloc_uint64_array`, and `simd_free_uint64_array` allocate typed arrays at 64-byte alignment via `src/optimization/memory_align.h`.
- `simd_is_aligned`, `simd_get_optimal_alignment`, `simd_aligned_memcpy`, `simd_aligned_memset`, and `simd_get_platform_info` query alignment and wrap standard memory transfer operations in `src/optimization/memory_align.c`.
- `simd_get_alloc_stats`, `simd_reset_alloc_stats`, and `simd_print_alloc_stats` are compiled in `src/optimization/memory_align.h` only when MEMORY_ALIGN_TRACK_STATS is defined.

## Apple Accelerate and AMX integration (`src/optimization/accelerate_ops.h`)

The macOS Accelerate wrapper in [src/optimization/accelerate_ops.h](../../src/optimization/accelerate_ops.h) (`ACCELERATE_OPS_H`) sets `HAS_ACCELERATE` to 1 on Apple platforms and falls back to portable SIMD or scalar code elsewhere in `src/optimization/accelerate_ops.c`.

```c
int accelerate_is_available(void);
const char* accelerate_get_capabilities(void);
void* accelerate_aligned_alloc(size_t size);
void accelerate_aligned_free(void* ptr);
MOONLAB_API complex_t* accelerate_alloc_complex_array(size_t num_elements);
MOONLAB_API void accelerate_free_complex_array(complex_t* ptr);
void accelerate_complex_multiply(const complex_t* a, const complex_t* b, complex_t* result, size_t n);
void accelerate_complex_add(const complex_t* a, const complex_t* b, complex_t* result, size_t n);
void accelerate_complex_subtract(const complex_t* a, const complex_t* b, complex_t* result, size_t n);
void accelerate_complex_magnitude(const complex_t* a, double* result, size_t n);
MOONLAB_API void accelerate_complex_magnitude_squared(const complex_t* a, double* result, size_t n);
void accelerate_complex_scale(const complex_t* a, complex_t scalar, complex_t* result, size_t n);
void accelerate_matrix_vector_multiply(size_t m, size_t n, complex_t alpha, const complex_t* A, const complex_t* x, complex_t beta, complex_t* y);
void accelerate_matrix_multiply(size_t m, size_t n, size_t k, complex_t alpha, const complex_t* A, const complex_t* B, complex_t beta, complex_t* C);
MOONLAB_API double accelerate_sum_squared_magnitudes(const complex_t* amplitudes, size_t n);
void accelerate_normalize_amplitudes(complex_t* amplitudes, size_t n, double norm_factor);
void accelerate_apply_2x2_gate(const complex_t matrix[2][2], complex_t* amplitudes, const uint64_t* indices, size_t num_pairs);
uint64_t accelerate_cumulative_probability_search(const complex_t* amplitudes, size_t n, double threshold);
void accelerate_convert_to_column_major(const complex_t* row_major, complex_t* col_major, size_t rows, size_t cols);
void accelerate_convert_to_row_major(const complex_t* col_major, complex_t* row_major, size_t rows, size_t cols);
double accelerate_benchmark_vs_simd(size_t num_qubits);
void accelerate_print_performance_stats(void);
```

- `accelerate_is_available`, `accelerate_get_capabilities`, `accelerate_aligned_alloc`, `accelerate_aligned_free`, `accelerate_alloc_complex_array`, and `accelerate_free_complex_array` manage 64-byte AMX-aligned buffers in `src/optimization/accelerate_ops.h`.
- `accelerate_complex_multiply`, `accelerate_complex_add`, `accelerate_complex_subtract`, `accelerate_complex_magnitude`, `accelerate_complex_magnitude_squared`, and `accelerate_complex_scale` dispatch element-wise complex operations through vDSP in `src/optimization/accelerate_ops.c`.
- `accelerate_matrix_vector_multiply`, `accelerate_matrix_multiply`, `accelerate_convert_to_column_major`, and `accelerate_convert_to_row_major` route Level 2 and Level 3 complex GEMV/GEMM through BLAS in `src/optimization/accelerate_ops.h`.
- `accelerate_sum_squared_magnitudes`, `accelerate_normalize_amplitudes`, `accelerate_apply_2x2_gate`, `accelerate_cumulative_probability_search`, `accelerate_benchmark_vs_simd`, and `accelerate_print_performance_stats` provide quantum state normalization, gate application, Born sampling, and benchmarking in `src/optimization/accelerate_ops.h`.

## OpenMP parallel Grover batching (`src/optimization/parallel_ops.h`)

The OpenMP batch Grover engine in [src/optimization/parallel_ops.h](../../src/optimization/parallel_ops.h) (`GROVER_PARALLEL_H`) runs independent or partitioned Grover searches across CPU threads.

```c
typedef struct {
    size_t num_parallel_searches;
    size_t num_qubits;
    int use_optimal_iterations;
    int pin_to_performance_cores;
} grover_parallel_config_t;

typedef struct {
    grover_result_t *results;
    size_t num_results;
    grover_result_t best_result;
    double total_time_seconds;
    double searches_per_second;
} grover_parallel_result_t;

typedef struct {
    double sequential_time;
    double parallel_time;
    double speedup;
    double efficiency;
    size_t num_cores_used;
} grover_parallel_benchmark_t;

grover_parallel_result_t grover_parallel_batch(const grover_parallel_config_t *config, const uint64_t *marked_states, quantum_entropy_ctx_t *entropy_pools);
grover_parallel_result_t grover_parallel_random_batch(size_t num_searches, size_t num_qubits, quantum_entropy_ctx_t *entropy_pool);
int grover_parallel_random_samples(size_t num_qubits, uint64_t *samples, size_t num_samples, quantum_entropy_ctx_t *entropy_pool);
grover_result_t grover_parallel_partitioned_search(size_t num_qubits, uint64_t marked_state, size_t num_partitions, quantum_entropy_ctx_t *entropy_pool);
grover_parallel_benchmark_t grover_parallel_benchmark(size_t num_searches, size_t num_qubits, quantum_entropy_ctx_t *entropy_pool);
void grover_parallel_print_benchmark(const grover_parallel_benchmark_t *benchmark);
void grover_parallel_free_result(grover_parallel_result_t *result);
size_t grover_parallel_get_optimal_batch_size(void);
void grover_parallel_print_config(const grover_parallel_config_t *config);
```

- `grover_parallel_batch`, `grover_parallel_random_batch`, `grover_parallel_random_samples`, and `grover_parallel_partitioned_search` execute parallel Grover searches in `src/optimization/parallel_ops.c`.
- `grover_parallel_benchmark`, `grover_parallel_print_benchmark`, `grover_parallel_free_result`, `grover_parallel_get_optimal_batch_size`, and `grover_parallel_print_config` measure multi-core scaling and manage configuration/result memory in `src/optimization/parallel_ops.h`.

## Apple Metal bridge (`src/optimization/gpu_metal.h`)

The macOS Metal bridge in [src/optimization/gpu_metal.h](../../src/optimization/gpu_metal.h) (`METAL_BRIDGE_H`) exposes opaque `metal_compute_ctx` and `metal_buffer` handles over unified memory (`src/optimization/gpu_metal.mm` and `src/optimization/gpu_metal_svd.c`). Because Metal shaders in `src/optimization/kernels/quantum_kernels.metal` operate in single-precision FP32, callers requiring FP64 accuracy must avoid treating Metal as double-precision despite `src/optimization/gpu/gpu_backend.c` setting double-precision support flags.

```c
typedef struct metal_compute_ctx metal_compute_ctx_t;
typedef struct metal_buffer metal_buffer_t;

MOONLAB_API metal_compute_ctx_t* metal_compute_init(void) MOONLAB_WEAK_IMPORT;
MOONLAB_API void metal_compute_free(metal_compute_ctx_t* ctx) MOONLAB_WEAK_IMPORT;
MOONLAB_API int metal_is_available(void);
MOONLAB_API void metal_get_device_info(metal_compute_ctx_t* ctx, char* name, uint32_t* max_threads, uint32_t* num_cores);
MOONLAB_API metal_buffer_t* metal_buffer_create(metal_compute_ctx_t* ctx, size_t size) MOONLAB_WEAK_IMPORT;
MOONLAB_API metal_buffer_t* metal_buffer_create_from_data(metal_compute_ctx_t* ctx, void* data, size_t size);
MOONLAB_API void* metal_buffer_contents(metal_buffer_t* buffer) MOONLAB_WEAK_IMPORT;
MOONLAB_API void metal_buffer_free(metal_buffer_t* buffer) MOONLAB_WEAK_IMPORT;
MOONLAB_API int metal_hadamard(metal_compute_ctx_t* ctx, metal_buffer_t* amplitudes, uint32_t qubit_index, uint32_t state_dim);
int metal_hadamard_all(metal_compute_ctx_t* ctx, metal_buffer_t* amplitudes, uint32_t num_qubits, uint32_t state_dim);
MOONLAB_API int metal_oracle(metal_compute_ctx_t* ctx, metal_buffer_t* amplitudes, uint32_t target_state, uint32_t state_dim);
int metal_oracle_multi(metal_compute_ctx_t* ctx, metal_buffer_t* amplitudes, const uint32_t* marked_states, uint32_t num_marked, uint32_t state_dim);
MOONLAB_API int metal_grover_diffusion(metal_compute_ctx_t* ctx, metal_buffer_t* amplitudes, uint32_t num_qubits, uint32_t state_dim);
MOONLAB_API int metal_pauli_x(metal_compute_ctx_t* ctx, metal_buffer_t* amplitudes, uint32_t qubit_index, uint32_t state_dim);
MOONLAB_API int metal_pauli_z(metal_compute_ctx_t* ctx, metal_buffer_t* amplitudes, uint32_t qubit_index, uint32_t state_dim);
int metal_compute_probabilities(metal_compute_ctx_t* ctx, metal_buffer_t* amplitudes, metal_buffer_t* probabilities, uint32_t state_dim);
int metal_normalize(metal_compute_ctx_t* ctx, metal_buffer_t* amplitudes, float norm, uint32_t state_dim);
MOONLAB_API int metal_grover_batch_search(metal_compute_ctx_t* ctx, metal_buffer_t* batch_states, const uint32_t* targets, uint32_t* results, uint32_t num_searches, uint32_t num_qubits, uint32_t num_iterations);
int metal_grover_iteration(metal_compute_ctx_t* ctx, metal_buffer_t* amplitudes, uint32_t target_state, uint32_t num_qubits, uint32_t state_dim);
MOONLAB_API int metal_grover_search(metal_compute_ctx_t* ctx, metal_buffer_t* amplitudes, uint32_t target_state, uint32_t num_qubits, uint32_t state_dim, uint32_t num_iterations);
MOONLAB_API void metal_wait_completion(metal_compute_ctx_t* ctx);
double metal_get_last_execution_time(metal_compute_ctx_t* ctx);
MOONLAB_API void metal_set_performance_monitoring(metal_compute_ctx_t* ctx, int enable);
MOONLAB_API void metal_print_device_info(metal_compute_ctx_t* ctx);
const char* metal_get_error(metal_compute_ctx_t* ctx);
int metal_mps_contract_2site(metal_compute_ctx_t* ctx, metal_buffer_t* A, metal_buffer_t* B, metal_buffer_t* theta, uint32_t chi_l, uint32_t chi_m, uint32_t chi_r);
int metal_mps_apply_gate_theta(metal_compute_ctx_t* ctx, metal_buffer_t* theta, metal_buffer_t* gate, uint32_t chi_l, uint32_t chi_r);
int metal_mps_apply_gate_2q(metal_compute_ctx_t* ctx, metal_buffer_t* A, metal_buffer_t* B, metal_buffer_t* gate, uint32_t chi_l_in, uint32_t chi_m_in, uint32_t chi_r_in, uint32_t max_bond, double cutoff, uint32_t* new_bond, double* trunc_error) MOONLAB_WEAK_IMPORT;
int metal_svd_truncate(metal_compute_ctx_t* ctx, metal_buffer_t* A, metal_buffer_t* U, metal_buffer_t* S, metal_buffer_t* Vt, uint32_t m, uint32_t n, uint32_t max_rank, double cutoff, uint32_t* actual_rank);
double metal_mps_expectation_z(metal_compute_ctx_t* ctx, metal_buffer_t** mps_tensors, const uint32_t* bond_dims, uint32_t num_sites, uint32_t site) MOONLAB_WEAK_IMPORT;
double metal_mps_expectation_zz(metal_compute_ctx_t* ctx, metal_buffer_t** mps_tensors, const uint32_t* bond_dims, uint32_t num_sites, uint32_t site_i, uint32_t site_j);
double metal_tensor_norm_squared(metal_compute_ctx_t* ctx, metal_buffer_t* tensor, uint32_t size);
int metal_tensor_scale(metal_compute_ctx_t* ctx, metal_buffer_t* tensor, uint32_t size, double scale);
```

- `metal_compute_init`, `metal_compute_free`, `metal_is_available`, `metal_get_device_info`, `metal_buffer_create`, `metal_buffer_create_from_data`, `metal_buffer_contents`, and `metal_buffer_free` manage `metal_compute_ctx` and `metal_buffer` instances over shared memory in `src/optimization/gpu_metal.h`.
- `metal_hadamard`, `metal_hadamard_all`, `metal_oracle`, `metal_oracle_multi`, `metal_grover_diffusion`, `metal_pauli_x`, `metal_pauli_z`, `metal_compute_probabilities`, `metal_normalize`, `metal_grover_batch_search`, `metal_grover_iteration`, and `metal_grover_search` execute state-vector gates and Grover sweeps via `src/optimization/gpu_metal.mm`.
- `metal_wait_completion`, `metal_get_last_execution_time`, `metal_set_performance_monitoring`, `metal_print_device_info`, and `metal_get_error` provide synchronization, timing, and error reporting in `src/optimization/gpu_metal.h`.
- `metal_mps_contract_2site`, `metal_mps_apply_gate_theta`, `metal_mps_apply_gate_2q`, `metal_svd_truncate`, `metal_mps_expectation_z`, `metal_mps_expectation_zz`, `metal_tensor_norm_squared`, and `metal_tensor_scale` accelerate MPS contractions and Jacobi SVD truncation in `src/optimization/gpu_metal_svd.c` and `src/optimization/kernels/tensor_kernels.metal`.

## Single-qubit gate fusion (`src/optimization/fusion/fusion.h`)

The gate fusion module in [src/optimization/fusion/fusion.h](../../src/optimization/fusion/fusion.h) (`MOONLAB_FUSION_H`) builds an abstract gate list (`fuse_circuit_t`), collapses contiguous single-qubit gates per qubit in `fuse_compile`, and dispatches the resulting fused schedule through `fuse_execute`.

### Gate kinds and data types

| Symbol | Kind | Header | Purpose |
|---|---|---|---|
| `MOONLAB_FUSION_H` | `#define` | `src/optimization/fusion/fusion.h` | Header include guard |
| `fuse_gate_kind_t` | `typedef enum` | `src/optimization/fusion/fusion.h` | Gate opcode enumeration |
| `FUSE_GATE_H` | enum constant | `src/optimization/fusion/fusion.h` | Hadamard gate |
| `FUSE_GATE_X` | enum constant | `src/optimization/fusion/fusion.h` | Pauli-X gate |
| `FUSE_GATE_Y` | enum constant | `src/optimization/fusion/fusion.h` | Pauli-Y gate |
| `FUSE_GATE_Z` | enum constant | `src/optimization/fusion/fusion.h` | Pauli-Z gate |
| `FUSE_GATE_S` | enum constant | `src/optimization/fusion/fusion.h` | Phase S gate |
| `FUSE_GATE_SDG` | enum constant | `src/optimization/fusion/fusion.h` | S-dagger gate |
| `FUSE_GATE_T` | enum constant | `src/optimization/fusion/fusion.h` | T gate |
| `FUSE_GATE_TDG` | enum constant | `src/optimization/fusion/fusion.h` | T-dagger gate |
| `FUSE_GATE_PHASE` | enum constant | `src/optimization/fusion/fusion.h` | Arbitrary phase rotation |
| `FUSE_GATE_RX` | enum constant | `src/optimization/fusion/fusion.h` | X-axis rotation |
| `FUSE_GATE_RY` | enum constant | `src/optimization/fusion/fusion.h` | Y-axis rotation |
| `FUSE_GATE_RZ` | enum constant | `src/optimization/fusion/fusion.h` | Z-axis rotation |
| `FUSE_GATE_U3` | enum constant | `src/optimization/fusion/fusion.h` | General U3 gate |
| `FUSE_GATE_FUSED_1Q` | enum constant | `src/optimization/fusion/fusion.h` | Pre-multiplied 2x2 single-qubit block |
| `FUSE_GATE_CNOT` | enum constant | `src/optimization/fusion/fusion.h` | Controlled-NOT barrier gate |
| `FUSE_GATE_CZ` | enum constant | `src/optimization/fusion/fusion.h` | Controlled-Z barrier gate |
| `FUSE_GATE_CY` | enum constant | `src/optimization/fusion/fusion.h` | Controlled-Y barrier gate |
| `FUSE_GATE_SWAP` | enum constant | `src/optimization/fusion/fusion.h` | SWAP barrier gate |
| `FUSE_GATE_CPHASE` | enum constant | `src/optimization/fusion/fusion.h` | Controlled-phase barrier gate |
| `FUSE_GATE_CRX` | enum constant | `src/optimization/fusion/fusion.h` | Controlled-RX barrier gate |
| `FUSE_GATE_CRY` | enum constant | `src/optimization/fusion/fusion.h` | Controlled-RY barrier gate |
| `FUSE_GATE_CRZ` | enum constant | `src/optimization/fusion/fusion.h` | Controlled-RZ barrier gate |
| `fuse_gate_t` | `typedef struct` | `src/optimization/fusion/fusion.h` | Gate record storing opcode, qubits, angles, and 2x2 matrix |
| `fuse_circuit_t` | `typedef struct` | `src/optimization/fusion/fusion.h` | Opaque fused circuit handle |
| `fuse_stats_t` | `typedef struct` | `src/optimization/fusion/fusion.h` | Gate counts before and after fusion |

### Fusion API functions

```c
MOONLAB_API fuse_circuit_t* fuse_circuit_create(size_t num_qubits);
MOONLAB_API void            fuse_circuit_free(fuse_circuit_t* c);
MOONLAB_API size_t          fuse_circuit_len(const fuse_circuit_t* c);
MOONLAB_API size_t          fuse_circuit_num_qubits(const fuse_circuit_t* c);
MOONLAB_API const fuse_gate_t* fuse_circuit_gate(const fuse_circuit_t* c, size_t i);
MOONLAB_API int fuse_append_h(fuse_circuit_t* c, int q);
MOONLAB_API int fuse_append_x(fuse_circuit_t* c, int q);
MOONLAB_API int fuse_append_y(fuse_circuit_t* c, int q);
MOONLAB_API int fuse_append_z(fuse_circuit_t* c, int q);
MOONLAB_API int fuse_append_s(fuse_circuit_t* c, int q);
MOONLAB_API int fuse_append_sdg(fuse_circuit_t* c, int q);
MOONLAB_API int fuse_append_t(fuse_circuit_t* c, int q);
MOONLAB_API int fuse_append_tdg(fuse_circuit_t* c, int q);
MOONLAB_API int fuse_append_phase(fuse_circuit_t* c, int q, double theta);
MOONLAB_API int fuse_append_rx(fuse_circuit_t* c, int q, double theta);
MOONLAB_API int fuse_append_ry(fuse_circuit_t* c, int q, double theta);
MOONLAB_API int fuse_append_rz(fuse_circuit_t* c, int q, double theta);
MOONLAB_API int fuse_append_u3(fuse_circuit_t* c, int q, double theta, double phi, double lambda);
MOONLAB_API int fuse_append_cnot(fuse_circuit_t* c, int ctrl, int tgt);
MOONLAB_API int fuse_append_cz(fuse_circuit_t* c, int ctrl, int tgt);
MOONLAB_API int fuse_append_cy(fuse_circuit_t* c, int ctrl, int tgt);
MOONLAB_API int fuse_append_swap(fuse_circuit_t* c, int a, int b);
MOONLAB_API int fuse_append_cphase(fuse_circuit_t* c, int ctrl, int tgt, double theta);
MOONLAB_API int fuse_append_crx(fuse_circuit_t* c, int ctrl, int tgt, double theta);
MOONLAB_API int fuse_append_cry(fuse_circuit_t* c, int ctrl, int tgt, double theta);
MOONLAB_API int fuse_append_crz(fuse_circuit_t* c, int ctrl, int tgt, double theta);
MOONLAB_API fuse_circuit_t* fuse_compile(const fuse_circuit_t* src, fuse_stats_t* stats);
MOONLAB_API qs_error_t fuse_execute(const fuse_circuit_t* c, quantum_state_t* state);
```

- `fuse_circuit_create`, `fuse_circuit_free`, `fuse_circuit_len`, `fuse_circuit_num_qubits`, and `fuse_circuit_gate` manage and inspect `fuse_circuit_t` records declared in `src/optimization/fusion/fusion.h`.
- `fuse_append_h`, `fuse_append_x`, `fuse_append_y`, `fuse_append_z`, `fuse_append_s`, `fuse_append_sdg`, `fuse_append_t`, `fuse_append_tdg`, `fuse_append_phase`, `fuse_append_rx`, `fuse_append_ry`, `fuse_append_rz`, and `fuse_append_u3` append single-qubit gates into per-qubit fusion runs in `src/optimization/fusion/fusion.c`.
- `fuse_append_cnot`, `fuse_append_cz`, `fuse_append_cy`, `fuse_append_swap`, `fuse_append_cphase`, `fuse_append_crx`, `fuse_append_cry`, and `fuse_append_crz` emit two-qubit gates that flush pending single-qubit accumulators on both participating qubits during `fuse_compile` (`src/optimization/fusion/fusion.c`).
- `fuse_execute` replays compiled or unfused gate records against a dense quantum state vector via `src/optimization/fusion/fusion.h`.
