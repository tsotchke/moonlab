# GPU Backends (Tier-1 CUDA Statevector & Tier-2 Unified GPU Dispatch) — API reference

Moonlab provides two distinct GPU layers across [src/backends/cuda_statevec.h](../../src/backends/cuda_statevec.h), [src/backends/cuda_tegra_probe.h](../../src/backends/cuda_tegra_probe.h), [src/optimization/gpu/gpu_backend.h](../../src/optimization/gpu/gpu_backend.h), [src/optimization/gpu/backends/gpu_cuquantum.h](../../src/optimization/gpu/backends/gpu_cuquantum.h), [src/optimization/gpu/backends/gpu_webgpu.h](../../src/optimization/gpu/backends/gpu_webgpu.h), [src/optimization/gpu/backends/gpu_eshkol.h](../../src/optimization/gpu/backends/gpu_eshkol.h), [src/optimization/gpu/backends/gpu_cuda.h](../../src/optimization/gpu/backends/gpu_cuda.h), [src/optimization/gpu/backends/gpu_opencl.h](../../src/optimization/gpu/backends/gpu_opencl.h), and [src/optimization/gpu/backends/gpu_vulkan.h](../../src/optimization/gpu/backends/gpu_vulkan.h).

## Tier-1 versus Tier-2 engineering status

- **Tier-1 production CUDA statevector:** `src/backends/cuda_statevec.h` and `src/backends/cuda_tegra_probe.h` (enabled with QSIM_ENABLE_CUDA; CUDA implementation listed in the table below) provide Jetson-first unified-memory and discrete-PCIe FP64 state-vector kernels (`moonlab_cuda_state_create` through `moonlab_cuda_synchronize`), with the verified caveat that `moonlab_cuda_apply_2q` stages its 4x4 matrix in global CUDA constant memory (k_apply_2q_M in the cuda_statevec CUDA kernel source), creating a data race if multiple states execute 2-qubit gates concurrently on separate streams.
- **Tier-2 legacy GPU backends and dispatcher:** `src/optimization/gpu/gpu_backend.c`, `src/optimization/gpu/backends/gpu_cuda.h`, `src/optimization/gpu/backends/gpu_cuquantum.h`, `src/optimization/gpu/backends/gpu_webgpu.c`, `src/optimization/gpu/backends/gpu_vulkan.c`, `src/optimization/gpu/backends/gpu_opencl.c`, `src/optimization/gpu_metal.mm`, and `src/optimization/gpu/backends/gpu_eshkol.h` (with exact implementation files mapped in the table below) carry verified defects in the current codebase and should be treated as Tier-2 prototypes with explicit constraints below.
- **Native GPU hadamard_all bug across all 4 shader backends:** `cuda_hadamard_all` (`src/optimization/gpu/backends/gpu_cuda.h`), `metal_hadamard_all` (`src/optimization/kernels/quantum_kernels.metal`), `vulkan_hadamard_all` (`src/optimization/gpu/backends/gpu_vulkan.h` / `src/optimization/gpu/backends/gpu_vulkan.c`), and `opencl_hadamard_all` (`src/optimization/gpu/backends/kernel_source_opencl.inc`) multiply amplitudes in-place by a diagonal sign/scale factor instead of computing the Walsh-Hadamard transform.
- **WebGPU FP32 precision, RZ sign inversion, and per-gate copy overhead:** `src/optimization/gpu/backends/gpu_webgpu.c` executes WGSL shaders in single-precision FP32 and copies/converts the entire state vector between host FP64 and device FP32 per gate, while its RZ shader (`webgpu_rz`) applies an inverted rotation sign relative to CPU rotations even though `src/optimization/gpu/gpu_backend.c` falsely reports double-precision support as enabled for WebGPU and Metal.
- **cuQuantum scope and wrong-free bug:** The cuQuantum backend declared in `src/optimization/gpu/backends/gpu_cuquantum.h` wraps cuStateVec only with zero cuTensorNet contraction calls, and the allocation error path in `src/optimization/gpu/gpu_backend.c` calls a nonexistent cuquantum_statevec_free symbol on a `cuquantum_buffer` allocation failure.
- **Legacy CUDA grid clamp and single-thread oracle:** The legacy CUDA implementation backing `src/optimization/gpu/backends/gpu_cuda.h` clamps grid blocks to 65535 without a grid-stride loop (silently skipping amplitudes above 24 qubits), and `cuda_oracle_single_target` launches a 1x1 grid/thread kernel that checks only thread zero.
- **Legacy Vulkan Grover opcodes:** `vulkan_grover_diffusion` and `vulkan_grover_search` in `src/optimization/gpu/backends/gpu_vulkan.c` dispatch unimplemented reduction and diffusion opcodes.
- **Eshkol GPU df64 precision ceiling and leak path:** `moonlab_eshkol_zgemm` (`src/optimization/gpu/backends/gpu_eshkol.h`) implements complex GEMM via four real eshkol_gpu_matmul_f64 dispatches, documents in `src/optimization/gpu/backends/gpu_eshkol.h` that the df64 HIGH tier achieves approximately 1.3e-7 relative error rather than full 48-bit precision, and can leak wrapped buffers if a mid-function dispatch fails.
- **MOONLAB_API visibility gaps:** `src/backends/cuda_statevec.h`, `src/backends/cuda_tegra_probe.h`, `src/optimization/gpu/backends/gpu_cuda.h`, `src/optimization/gpu/backends/gpu_cuquantum.h`, `src/optimization/gpu/backends/gpu_opencl.h`, `src/optimization/gpu/backends/gpu_vulkan.h`, and `src/optimization/gpu/backends/gpu_webgpu.h` omit MOONLAB_API exports, `src/optimization/gpu/gpu_backend.h` tags 10 of 48 functions (10 of 36 unconditional declarations, plus 12 untagged __EMSCRIPTEN__ _u32 wrappers), and `src/optimization/gpu/backends/gpu_eshkol.h` tags 4 of 5 functions (`moonlab_eshkol_init` untagged).

| Header | Header Guard | Tier | CMake Option | Implementation |
|---|---|---|---|---|
| `src/backends/cuda_statevec.h` | `MOONLAB_CUDA_STATEVEC_H` | Tier 1 | QSIM_ENABLE_CUDA | `src/backends/cuda_statevec.cu` |
| `src/backends/cuda_tegra_probe.h` | `MOONLAB_CUDA_TEGRA_PROBE_H` | Tier 1 | QSIM_ENABLE_CUDA | `src/backends/cuda_tegra_probe.c` |
| `src/optimization/gpu/gpu_backend.h` | `GPU_BACKEND_H` | Tier 2 | Auto-selected | `src/optimization/gpu/gpu_backend.c` |
| `src/optimization/gpu/backends/gpu_cuquantum.h` | `GPU_CUQUANTUM_H` | Tier 2 | QSIM_ENABLE_CUQUANTUM | `src/optimization/gpu/backends/gpu_cuquantum.cu` |
| `src/optimization/gpu/backends/gpu_webgpu.h` | `GPU_WEBGPU_H` | Tier 2 | Emscripten / WebGPU | `src/optimization/gpu/backends/gpu_webgpu.c` |
| `src/optimization/gpu/backends/gpu_eshkol.h` | `MOONLAB_GPU_ESHKOL_H` | Tier 2 | QSIM_ENABLE_ESHKOL | `src/optimization/gpu/backends/gpu_eshkol.cpp` |
| `src/optimization/gpu/backends/gpu_cuda.h` | `GPU_CUDA_H` | Tier 2 | QSIM_ENABLE_CUDA | `src/optimization/gpu/backends/gpu_cuda.cu` |
| `src/optimization/gpu/backends/gpu_opencl.h` | `GPU_OPENCL_H` | Tier 2 | QSIM_ENABLE_OPENCL | `src/optimization/gpu/backends/gpu_opencl.c` |
| `src/optimization/gpu/backends/gpu_vulkan.h` | `GPU_VULKAN_H` | Tier 2 | QSIM_ENABLE_VULKAN | `src/optimization/gpu/backends/gpu_vulkan.c`, `src/optimization/gpu/kernels/vulkan/quantum_kernels.comp` |

## Tier-1 CUDA statevector and Tegra probe (`src/backends/cuda_statevec.h`, `src/backends/cuda_tegra_probe.h`)

The Jetson-first CUDA statevector backend in [src/backends/cuda_statevec.h](../../src/backends/cuda_statevec.h) (`MOONLAB_CUDA_STATEVEC_H`) allocates `moonlab_cuda_state` in CUDA managed memory for 1 to 31 qubits, paired with [src/backends/cuda_tegra_probe.h](../../src/backends/cuda_tegra_probe.h) (`MOONLAB_CUDA_TEGRA_PROBE_H`) to distinguish Tegra unified memory from discrete PCIe GPUs.

### CUDA statevector and probe types

| Symbol | Kind | Header | Purpose |
|---|---|---|---|
| `MOONLAB_CUDA_STATEVEC_H` | `#define` | `src/backends/cuda_statevec.h` | Header include guard |
| `MOONLAB_CUDA_TEGRA_PROBE_H` | `#define` | `src/backends/cuda_tegra_probe.h` | Header include guard |
| `moonlab_cuda_state` | `struct` | `src/backends/cuda_statevec.h` | Opaque handle (`moonlab_cuda_state_t`) owning managed amps and CUDA stream |
| `moonlab_cuda_status_t` | `typedef enum` | `src/backends/cuda_statevec.h` | CUDA backend return status |
| `MOONLAB_CUDA_OK` | enum constant | `src/backends/cuda_statevec.h` | Success (`0`) |
| `MOONLAB_CUDA_ERR_OUT_OF_MEMORY` | enum constant | `src/backends/cuda_statevec.h` | Managed/device allocation failure (`-1`) |
| `MOONLAB_CUDA_ERR_NO_DEVICE` | enum constant | `src/backends/cuda_statevec.h` | No CUDA device detected (`-2`) |
| `MOONLAB_CUDA_ERR_DRIVER` | enum constant | `src/backends/cuda_statevec.h` | CUDA runtime/driver error (`-3`) |
| `MOONLAB_CUDA_ERR_INVALID_QUBIT` | enum constant | `src/backends/cuda_statevec.h` | Out-of-range or duplicate qubit index (`-4`) |
| `MOONLAB_CUDA_ERR_NUM_QUBITS` | enum constant | `src/backends/cuda_statevec.h` | Qubit count outside 1..31 (`-5`) |
| `moonlab_gpu_kind_t` | `typedef enum` | `src/backends/cuda_tegra_probe.h` | Host GPU memory architecture classification |
| `MOONLAB_GPU_KIND_UNKNOWN` | enum constant | `src/backends/cuda_tegra_probe.h` | Unprobed or reset probe state (`0`) |
| `MOONLAB_GPU_KIND_TEGRA` | enum constant | `src/backends/cuda_tegra_probe.h` | Unified-memory Jetson/Tegra SoC (`1`) |
| `MOONLAB_GPU_KIND_DISCRETE` | enum constant | `src/backends/cuda_tegra_probe.h` | Discrete PCIe GPU (`2`) |
| `MOONLAB_GPU_KIND_NONE` | enum constant | `src/backends/cuda_tegra_probe.h` | No CUDA device available (`3`) |

### CUDA statevector and probe functions

```c
moonlab_cuda_status_t moonlab_cuda_state_create(uint32_t n_qubits, moonlab_cuda_state_t **out_state);
void moonlab_cuda_state_free(moonlab_cuda_state_t *state);
uint32_t moonlab_cuda_state_n_qubits(const moonlab_cuda_state_t *state);
uint64_t moonlab_cuda_state_dim(const moonlab_cuda_state_t *state);
moonlab_cuda_status_t moonlab_cuda_apply_1q(moonlab_cuda_state_t *state, uint32_t target, const double m[8]);
moonlab_cuda_status_t moonlab_cuda_apply_cnot(moonlab_cuda_state_t *state, uint32_t control, uint32_t target);
moonlab_cuda_status_t moonlab_cuda_apply_2q(moonlab_cuda_state_t *state, uint32_t q0, uint32_t q1, const double m[32]);
moonlab_cuda_status_t moonlab_cuda_prob_z(const moonlab_cuda_state_t *state, uint32_t target, double *out_prob);
moonlab_cuda_status_t moonlab_cuda_norm(const moonlab_cuda_state_t *state, double *out_norm);
moonlab_cuda_status_t moonlab_cuda_apply_x(moonlab_cuda_state_t *state, uint32_t target);
moonlab_cuda_status_t moonlab_cuda_apply_h(moonlab_cuda_state_t *state, uint32_t target);
moonlab_cuda_status_t moonlab_cuda_state_copy_to_host(const moonlab_cuda_state_t *state, double *out);
moonlab_cuda_status_t moonlab_cuda_state_copy_from_host(moonlab_cuda_state_t *state, const double *in);
moonlab_cuda_status_t moonlab_cuda_apply_mcx(moonlab_cuda_state_t *state, uint64_t control_mask, uint32_t target);
moonlab_cuda_status_t moonlab_cuda_apply_mcz(moonlab_cuda_state_t *state, uint64_t all_mask);
moonlab_cuda_status_t moonlab_cuda_apply_fredkin(moonlab_cuda_state_t *state, uint32_t control, uint32_t t1, uint32_t t2);
moonlab_cuda_status_t moonlab_cuda_synchronize(moonlab_cuda_state_t *state);
moonlab_gpu_kind_t moonlab_gpu_probe_kind(void);
const char *moonlab_gpu_probe_kind_str(moonlab_gpu_kind_t k);
void moonlab_gpu_probe_force(moonlab_gpu_kind_t k);
```

- `moonlab_cuda_state_create`, `moonlab_cuda_state_free`, `moonlab_cuda_state_n_qubits`, `moonlab_cuda_state_dim`, `moonlab_cuda_state_copy_to_host`, `moonlab_cuda_state_copy_from_host`, and `moonlab_cuda_synchronize` manage `moonlab_cuda_state` memory and stream completion in `src/backends/cuda_statevec.h`.
- `moonlab_cuda_apply_1q`, `moonlab_cuda_apply_cnot`, `moonlab_cuda_apply_2q`, `moonlab_cuda_apply_x`, `moonlab_cuda_apply_h`, `moonlab_cuda_apply_mcx`, `moonlab_cuda_apply_mcz`, `moonlab_cuda_apply_fredkin`, `moonlab_cuda_prob_z`, and `moonlab_cuda_norm` implement FP64 state-vector gates and reductions in `src/backends/cuda_statevec.h`.
- `moonlab_gpu_probe_kind`, `moonlab_gpu_probe_kind_str`, and `moonlab_gpu_probe_force` detect and override Jetson versus discrete CUDA memory topology in `src/backends/cuda_tegra_probe.c`.

## Unified GPU dispatcher (`src/optimization/gpu/gpu_backend.h`)

The unified Tier-2 dispatcher in [src/optimization/gpu/gpu_backend.h](../../src/optimization/gpu/gpu_backend.h) (`GPU_BACKEND_H`) selects among Metal, WebGPU, OpenCL, Vulkan, CUDA, and cuQuantum behind opaque `gpu_context`, `gpu_buffer`, and gpu_kernel handles (`src/optimization/gpu/gpu_backend.c`).

### Unified GPU types and constants

| Symbol | Kind | Header | Purpose |
|---|---|---|---|
| `GPU_BACKEND_H` | `#define` | `src/optimization/gpu/gpu_backend.h` | Header include guard |
| `gpu_context` | `struct` | `src/optimization/gpu/gpu_backend.h` | Opaque context (`gpu_context_t`) |
| `gpu_buffer` | `struct` | `src/optimization/gpu/gpu_backend.h` | Opaque buffer (`gpu_buffer_t`) |
| `gpu_kernel` | `struct` | `src/optimization/gpu/gpu_backend.h` | Forward-declared kernel handle (`gpu_kernel_t`) |
| `gpu_capabilities_t` | `typedef struct` | `src/optimization/gpu/gpu_backend.h` | Device name, memory, compute units, precision flags |
| `gpu_backend_type_t` | `typedef enum` | `src/optimization/gpu/gpu_backend.h` | Backend selection enum |
| `GPU_BACKEND_NONE` | enum constant | `src/optimization/gpu/gpu_backend.h` | No GPU backend / CPU fallback (`0`) |
| `GPU_BACKEND_METAL` | enum constant | `src/optimization/gpu/gpu_backend.h` | Apple Metal backend |
| `GPU_BACKEND_WEBGPU` | enum constant | `src/optimization/gpu/gpu_backend.h` | Emscripten WebGPU backend |
| `GPU_BACKEND_OPENCL` | enum constant | `src/optimization/gpu/gpu_backend.h` | OpenCL backend |
| `GPU_BACKEND_VULKAN` | enum constant | `src/optimization/gpu/gpu_backend.h` | Vulkan compute backend |
| `GPU_BACKEND_CUDA` | enum constant | `src/optimization/gpu/gpu_backend.h` | Native CUDA backend |
| `GPU_BACKEND_CUQUANTUM` | enum constant | `src/optimization/gpu/gpu_backend.h` | NVIDIA cuQuantum backend |
| `GPU_BACKEND_AUTO` | enum constant | `src/optimization/gpu/gpu_backend.h` | Platform priority auto-selection |
| `gpu_error_t` | `typedef enum` | `src/optimization/gpu/gpu_backend.h` | Unified GPU status codes |
| `GPU_SUCCESS` | enum constant | `src/optimization/gpu/gpu_backend.h` | Operation succeeded (`0`) |
| `GPU_ERROR_NO_DEVICE` | enum constant | `src/optimization/gpu/gpu_backend.h` | No compatible GPU (`-1`) |
| `GPU_ERROR_INIT_FAILED` | enum constant | `src/optimization/gpu/gpu_backend.h` | Context initialization failure (`-2`) |
| `GPU_ERROR_COMPILE_FAILED` | enum constant | `src/optimization/gpu/gpu_backend.h` | Shader/kernel compilation failure (`-3`) |
| `GPU_ERROR_ALLOC_FAILED` | enum constant | `src/optimization/gpu/gpu_backend.h` | Device allocation failure (`-4`) |
| `GPU_ERROR_KERNEL_FAILED` | enum constant | `src/optimization/gpu/gpu_backend.h` | Kernel launch/execution failure (`-5`) |
| `GPU_ERROR_INVALID_PARAM` | enum constant | `src/optimization/gpu/gpu_backend.h` | Invalid argument (`-6`) |
| `GPU_ERROR_NOT_SUPPORTED` | enum constant | `src/optimization/gpu/gpu_backend.h` | Operation unsupported on active backend (`-7`) |
| `GPU_ERROR_TIMEOUT` | enum constant | `src/optimization/gpu/gpu_backend.h` | Synchronization timeout (`-8`) |

### Unified GPU dispatch functions

```c
MOONLAB_API gpu_context_t* gpu_compute_init(gpu_backend_type_t preferred);
MOONLAB_API void gpu_compute_free(gpu_context_t* ctx);
MOONLAB_API int gpu_is_available(void);
MOONLAB_API gpu_backend_type_t gpu_get_backend_type(gpu_context_t* ctx);
MOONLAB_API const char* gpu_backend_name(gpu_backend_type_t type);
int gpu_is_native_accelerated(gpu_context_t* ctx);
gpu_error_t gpu_get_capabilities(gpu_context_t* ctx, gpu_capabilities_t* caps);
void gpu_print_device_info(gpu_context_t* ctx);
MOONLAB_API gpu_buffer_t* gpu_buffer_create(gpu_context_t* ctx, size_t size);
gpu_buffer_t* gpu_buffer_create_from_data(gpu_context_t* ctx, void* data, size_t size);
void* gpu_buffer_contents(gpu_buffer_t* buffer);
MOONLAB_API gpu_error_t gpu_buffer_write(gpu_buffer_t* buffer, const void* data, size_t size, size_t offset);
MOONLAB_API gpu_error_t gpu_buffer_read(gpu_buffer_t* buffer, void* data, size_t size, size_t offset);
MOONLAB_API void gpu_buffer_free(gpu_buffer_t* buffer);
MOONLAB_API gpu_error_t gpu_hadamard(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint32_t qubit_index, uint64_t state_dim);
gpu_error_t gpu_hadamard_all(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint32_t num_qubits, uint64_t state_dim);
gpu_error_t gpu_pauli_x(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint32_t qubit_index, uint64_t state_dim);
gpu_error_t gpu_pauli_z(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint32_t qubit_index, uint64_t state_dim);
gpu_error_t gpu_phase(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint32_t qubit_index, double theta, uint64_t state_dim);
gpu_error_t gpu_cnot(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint32_t control, uint32_t target, uint64_t state_dim);
gpu_error_t gpu_rz(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint32_t qubit_index, double theta, uint64_t state_dim);
gpu_error_t gpu_cz(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint32_t control, uint32_t target, uint64_t state_dim);
gpu_error_t gpu_swap(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint32_t qubit_a, uint32_t qubit_b, uint64_t state_dim);
gpu_error_t gpu_oracle_single_target(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint64_t target_state, uint64_t state_dim);
gpu_error_t gpu_oracle_multi_target(gpu_context_t* ctx, gpu_buffer_t* amplitudes, const uint64_t* targets, uint32_t num_targets, uint64_t state_dim);
gpu_error_t gpu_grover_diffusion(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint32_t num_qubits, uint64_t state_dim);
gpu_error_t gpu_grover_iteration(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint64_t target_state, uint32_t num_qubits, uint64_t state_dim);
gpu_error_t gpu_grover_batch_search(gpu_context_t* ctx, gpu_buffer_t* batch_states, const uint64_t* targets, uint64_t* results, uint32_t num_searches, uint32_t num_qubits, uint32_t num_iterations);
gpu_error_t gpu_compute_probabilities(gpu_context_t* ctx, gpu_buffer_t* amplitudes, gpu_buffer_t* probabilities, uint64_t state_dim);
gpu_error_t gpu_normalize(gpu_context_t* ctx, gpu_buffer_t* amplitudes, double norm, uint64_t state_dim);
gpu_error_t gpu_sum_squared_magnitudes(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint64_t state_dim, double* result);
void gpu_wait_completion(gpu_context_t* ctx);
double gpu_get_last_execution_time(gpu_context_t* ctx);
void gpu_set_performance_monitoring(gpu_context_t* ctx, int enable);
const char* gpu_get_error_string(gpu_context_t* ctx);
const char* gpu_error_name(gpu_error_t error);
/* When __EMSCRIPTEN__ is defined: */
gpu_error_t gpu_hadamard_u32(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint32_t qubit_index, uint32_t state_dim);
gpu_error_t gpu_hadamard_all_u32(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint32_t num_qubits, uint32_t state_dim);
gpu_error_t gpu_pauli_x_u32(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint32_t qubit_index, uint32_t state_dim);
gpu_error_t gpu_pauli_z_u32(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint32_t qubit_index, uint32_t state_dim);
gpu_error_t gpu_phase_u32(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint32_t qubit_index, double theta, uint32_t state_dim);
gpu_error_t gpu_cnot_u32(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint32_t control, uint32_t target, uint32_t state_dim);
gpu_error_t gpu_rz_u32(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint32_t qubit_index, double theta, uint32_t state_dim);
gpu_error_t gpu_cz_u32(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint32_t control, uint32_t target, uint32_t state_dim);
gpu_error_t gpu_swap_u32(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint32_t qubit_a, uint32_t qubit_b, uint32_t state_dim);
gpu_error_t gpu_compute_probabilities_u32(gpu_context_t* ctx, gpu_buffer_t* amplitudes, gpu_buffer_t* probabilities, uint32_t state_dim);
gpu_error_t gpu_normalize_u32(gpu_context_t* ctx, gpu_buffer_t* amplitudes, double norm, uint32_t state_dim);
gpu_error_t gpu_sum_squared_magnitudes_u32(gpu_context_t* ctx, gpu_buffer_t* amplitudes, uint32_t state_dim, double* result);
```

- `gpu_compute_init`, `gpu_compute_free`, `gpu_is_available`, `gpu_get_backend_type`, `gpu_backend_name`, `gpu_is_native_accelerated`, `gpu_get_capabilities`, and `gpu_print_device_info` manage `gpu_context` selection in `src/optimization/gpu/gpu_backend.c`.
- `gpu_buffer_create`, `gpu_buffer_create_from_data`, `gpu_buffer_contents`, `gpu_buffer_write`, `gpu_buffer_read`, and `gpu_buffer_free` allocate and transfer `gpu_buffer` objects in `src/optimization/gpu/gpu_backend.h`.
- `gpu_hadamard`, `gpu_hadamard_all`, `gpu_pauli_x`, `gpu_pauli_z`, `gpu_phase`, `gpu_cnot`, `gpu_rz`, `gpu_cz`, `gpu_swap`, `gpu_oracle_single_target`, `gpu_oracle_multi_target`, `gpu_grover_diffusion`, `gpu_grover_iteration`, `gpu_grover_batch_search`, `gpu_compute_probabilities`, `gpu_normalize`, and `gpu_sum_squared_magnitudes` dispatch gate and measurement operations in `src/optimization/gpu/gpu_backend.c`, noting that `gpu_rz`, `gpu_cz`, and `gpu_swap` currently route via WebGPU only.
- `gpu_wait_completion`, `gpu_get_last_execution_time`, `gpu_set_performance_monitoring`, `gpu_get_error_string`, `gpu_error_name`, and the Emscripten `gpu_hadamard_u32` through `gpu_sum_squared_magnitudes_u32` wrappers provide synchronization, diagnostics, and 32-bit WASM ABI helpers in `src/optimization/gpu/gpu_backend.h`.

## cuQuantum backend (`src/optimization/gpu/backends/gpu_cuquantum.h`)

The NVIDIA cuQuantum wrapper in [src/optimization/gpu/backends/gpu_cuquantum.h](../../src/optimization/gpu/backends/gpu_cuquantum.h) (`GPU_CUQUANTUM_H`) exposes `cuquantum_compute_ctx` and `cuquantum_buffer` handles backed by cuStateVec (see the implementation table above), with no active cuTensorNet contractions.

```c
typedef struct cuquantum_compute_ctx cuquantum_compute_ctx_t;
typedef struct cuquantum_buffer cuquantum_buffer_t;
typedef struct {
    char device_name[256];
    int compute_capability_major;
    int compute_capability_minor;
    uint64_t global_memory;
    uint32_t multiprocessor_count;
    int supports_custatevec;
    int supports_cutensornet;
    int max_qubits;
    double memory_bandwidth_gbps;
} cuquantum_capabilities_t;

typedef struct {
    size_t workspace_size;
    int use_host_memory;
    int use_managed_memory;
} cuquantum_config_t;

int cuquantum_is_available(void);
cuquantum_compute_ctx_t* cuquantum_context_create(int device_id, const cuquantum_config_t* config);
void cuquantum_context_free(cuquantum_compute_ctx_t* ctx);
int cuquantum_get_capabilities(cuquantum_compute_ctx_t* ctx, cuquantum_capabilities_t* caps);
void cuquantum_get_device_info(cuquantum_compute_ctx_t* ctx, char* device_name, uint32_t* max_qubits, uint32_t* multiprocessor_count);
cuquantum_buffer_t* cuquantum_statevec_create(cuquantum_compute_ctx_t* ctx, uint32_t num_qubits);
int cuquantum_statevec_init_zero(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* buffer, uint32_t num_qubits);
int cuquantum_statevec_init_uniform(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* buffer, uint32_t num_qubits);
void* cuquantum_buffer_device_ptr(cuquantum_buffer_t* buffer);
int cuquantum_buffer_write(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* buffer, const void* data, size_t size);
int cuquantum_buffer_read(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* buffer, void* data, size_t size);
void cuquantum_buffer_free(cuquantum_buffer_t* buffer);
int cuquantum_apply_gate_1q(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* statevec, uint32_t num_qubits, uint32_t target, const void* matrix);
int cuquantum_apply_gate_2q(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* statevec, uint32_t num_qubits, uint32_t control, uint32_t target, const void* matrix);
int cuquantum_hadamard(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* statevec, uint32_t num_qubits, uint32_t target);
int cuquantum_hadamard_all(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* statevec, uint32_t num_qubits);
int cuquantum_pauli_x(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* statevec, uint32_t num_qubits, uint32_t target);
int cuquantum_pauli_y(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* statevec, uint32_t num_qubits, uint32_t target);
int cuquantum_pauli_z(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* statevec, uint32_t num_qubits, uint32_t target);
int cuquantum_phase_gate(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* statevec, uint32_t num_qubits, uint32_t target, double phase);
int cuquantum_cnot(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* statevec, uint32_t num_qubits, uint32_t control, uint32_t target);
int cuquantum_cz(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* statevec, uint32_t num_qubits, uint32_t control, uint32_t target);
int cuquantum_oracle_single_target(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* statevec, uint32_t num_qubits, uint64_t target);
int cuquantum_sparse_oracle(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* statevec, uint32_t num_qubits, const uint64_t* targets, uint32_t num_targets);
int cuquantum_grover_diffusion(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* statevec, uint32_t num_qubits);
int cuquantum_grover_iteration(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* statevec, uint32_t num_qubits, uint64_t target);
int cuquantum_grover_batch_search(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* batch_states, const uint64_t* targets, uint64_t* results, uint32_t num_searches, uint32_t num_qubits, uint32_t num_iterations);
int cuquantum_compute_probabilities(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* statevec, uint32_t num_qubits, double* probabilities);
int cuquantum_measure(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* statevec, uint32_t num_qubits, uint64_t* result);
int cuquantum_expectation_value(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* statevec, uint32_t num_qubits, const char* observable, double* result);
int cuquantum_normalize(cuquantum_compute_ctx_t* ctx, cuquantum_buffer_t* statevec, uint32_t num_qubits);
void cuquantum_synchronize(cuquantum_compute_ctx_t* ctx);
double cuquantum_get_last_execution_time(cuquantum_compute_ctx_t* ctx);
const char* cuquantum_get_error_string(cuquantum_compute_ctx_t* ctx);
```

- `cuquantum_is_available`, `cuquantum_context_create`, `cuquantum_context_free`, `cuquantum_get_capabilities`, `cuquantum_get_device_info`, `cuquantum_statevec_create`, `cuquantum_statevec_init_zero`, `cuquantum_statevec_init_uniform`, `cuquantum_buffer_device_ptr`, `cuquantum_buffer_write`, `cuquantum_buffer_read`, and `cuquantum_buffer_free` manage `cuquantum_compute_ctx` and `cuquantum_buffer` objects in `src/optimization/gpu/backends/gpu_cuquantum.h`.
- `cuquantum_apply_gate_1q`, `cuquantum_apply_gate_2q`, `cuquantum_hadamard`, `cuquantum_hadamard_all`, `cuquantum_pauli_x`, `cuquantum_pauli_y`, `cuquantum_pauli_z`, `cuquantum_phase_gate`, `cuquantum_cnot`, `cuquantum_cz`, `cuquantum_oracle_single_target`, `cuquantum_sparse_oracle`, `cuquantum_grover_diffusion`, `cuquantum_grover_iteration`, and `cuquantum_grover_batch_search` dispatch gate and Grover operations through cuStateVec in `src/optimization/gpu/backends/gpu_cuquantum.h`.
- `cuquantum_compute_probabilities`, `cuquantum_measure`, `cuquantum_expectation_value`, `cuquantum_normalize`, `cuquantum_synchronize`, `cuquantum_get_last_execution_time`, and `cuquantum_get_error_string` perform sampling, Pauli expectation values, normalization, and stream synchronization in `src/optimization/gpu/backends/gpu_cuquantum.h`.

## WebGPU backend (`src/optimization/gpu/backends/gpu_webgpu.h`)

The Emscripten WebGPU backend in [src/optimization/gpu/backends/gpu_webgpu.h](../../src/optimization/gpu/backends/gpu_webgpu.h) (`GPU_WEBGPU_H`) manages `webgpu_compute_ctx` and `webgpu_buffer` objects with WGSL compute dispatches and CPU fallbacks in `src/optimization/gpu/backends/gpu_webgpu.c`.

```c
typedef struct webgpu_compute_ctx webgpu_compute_ctx_t;
typedef struct webgpu_buffer webgpu_buffer_t;

int webgpu_is_available(void);
webgpu_compute_ctx_t* webgpu_compute_init(void);
void webgpu_compute_free(webgpu_compute_ctx_t* ctx);
void webgpu_get_device_info(webgpu_compute_ctx_t* ctx, char* name, uint32_t* max_work_group_size, uint32_t* compute_units);
const char* webgpu_last_error(const webgpu_compute_ctx_t* ctx);
webgpu_buffer_t* webgpu_buffer_create(webgpu_compute_ctx_t* ctx, size_t size);
webgpu_buffer_t* webgpu_buffer_create_from_data(webgpu_compute_ctx_t* ctx, const void* data, size_t size);
void* webgpu_buffer_contents(webgpu_buffer_t* buffer);
int webgpu_buffer_write(webgpu_compute_ctx_t* ctx, webgpu_buffer_t* buffer, const void* src, size_t size);
int webgpu_buffer_read(webgpu_compute_ctx_t* ctx, webgpu_buffer_t* buffer, void* dst, size_t size);
void webgpu_buffer_free(webgpu_buffer_t* buffer);
int webgpu_hadamard(webgpu_compute_ctx_t* ctx, webgpu_buffer_t* amplitudes, uint32_t qubit_index, uint64_t state_dim);
int webgpu_hadamard_all(webgpu_compute_ctx_t* ctx, webgpu_buffer_t* amplitudes, uint32_t num_qubits, uint64_t state_dim);
int webgpu_pauli_x(webgpu_compute_ctx_t* ctx, webgpu_buffer_t* amplitudes, uint32_t qubit_index, uint64_t state_dim);
int webgpu_pauli_z(webgpu_compute_ctx_t* ctx, webgpu_buffer_t* amplitudes, uint32_t qubit_index, uint64_t state_dim);
int webgpu_phase(webgpu_compute_ctx_t* ctx, webgpu_buffer_t* amplitudes, uint32_t qubit_index, double phase, uint64_t state_dim);
int webgpu_cnot(webgpu_compute_ctx_t* ctx, webgpu_buffer_t* amplitudes, uint32_t control, uint32_t target, uint64_t state_dim);
int webgpu_rz(webgpu_compute_ctx_t* ctx, webgpu_buffer_t* amplitudes, uint32_t qubit_index, double theta, uint64_t state_dim);
int webgpu_cz(webgpu_compute_ctx_t* ctx, webgpu_buffer_t* amplitudes, uint32_t control, uint32_t target, uint64_t state_dim);
int webgpu_swap(webgpu_compute_ctx_t* ctx, webgpu_buffer_t* amplitudes, uint32_t qubit_a, uint32_t qubit_b, uint64_t state_dim);
int webgpu_oracle(webgpu_compute_ctx_t* ctx, webgpu_buffer_t* amplitudes, uint64_t target, uint64_t state_dim);
int webgpu_oracle_multi(webgpu_compute_ctx_t* ctx, webgpu_buffer_t* amplitudes, const uint64_t* targets, uint32_t num_targets, uint64_t state_dim);
int webgpu_grover_diffusion(webgpu_compute_ctx_t* ctx, webgpu_buffer_t* amplitudes, uint32_t num_qubits, uint64_t state_dim);
int webgpu_grover_iteration(webgpu_compute_ctx_t* ctx, webgpu_buffer_t* amplitudes, uint64_t target, uint32_t num_qubits, uint64_t state_dim);
int webgpu_compute_probabilities(webgpu_compute_ctx_t* ctx, webgpu_buffer_t* amplitudes, webgpu_buffer_t* probabilities, uint64_t state_dim);
int webgpu_normalize(webgpu_compute_ctx_t* ctx, webgpu_buffer_t* amplitudes, double norm, uint64_t state_dim);
int webgpu_sum_squared_magnitudes(webgpu_compute_ctx_t* ctx, webgpu_buffer_t* amplitudes, uint64_t state_dim, double* result);
int webgpu_mps_apply_gate_theta(webgpu_compute_ctx_t* ctx, void* theta_host_ptr, const double complex* gate_4x4, uint32_t chi_l, uint32_t chi_r, int* used_native_out);
int webgpu_mps_expectation_z_canonical(webgpu_compute_ctx_t* ctx, const void* tensor_host_ptr, uint32_t chi_l, uint32_t chi_r, double* expectation_out, int* used_native_out);
void webgpu_wait_completion(webgpu_compute_ctx_t* ctx);
double webgpu_get_last_execution_time(webgpu_compute_ctx_t* ctx);
void webgpu_set_performance_monitoring(webgpu_compute_ctx_t* ctx, int enable);
int webgpu_native_compute_ready(const webgpu_compute_ctx_t* ctx);
```

- `webgpu_is_available`, `webgpu_compute_init`, `webgpu_compute_free`, `webgpu_get_device_info`, `webgpu_last_error`, `webgpu_buffer_create`, `webgpu_buffer_create_from_data`, `webgpu_buffer_contents`, `webgpu_buffer_write`, `webgpu_buffer_read`, and `webgpu_buffer_free` manage `webgpu_compute_ctx` and `webgpu_buffer` handles in `src/optimization/gpu/backends/gpu_webgpu.h`.
- `webgpu_hadamard`, `webgpu_hadamard_all`, `webgpu_pauli_x`, `webgpu_pauli_z`, `webgpu_phase`, `webgpu_cnot`, `webgpu_rz`, `webgpu_cz`, `webgpu_swap`, `webgpu_oracle`, `webgpu_oracle_multi`, `webgpu_grover_diffusion`, `webgpu_grover_iteration`, `webgpu_compute_probabilities`, `webgpu_normalize`, and `webgpu_sum_squared_magnitudes` dispatch WGSL FP32 compute passes or CPU fallbacks in `src/optimization/gpu/backends/gpu_webgpu.c`.
- `webgpu_mps_apply_gate_theta`, `webgpu_mps_expectation_z_canonical`, `webgpu_wait_completion`, `webgpu_get_last_execution_time`, `webgpu_set_performance_monitoring`, and `webgpu_native_compute_ready` provide MPS helpers, timing, and native WGSL readiness status in `src/optimization/gpu/backends/gpu_webgpu.h`.

## Eshkol GPU GEMM bridge (`src/optimization/gpu/backends/gpu_eshkol.h`)

The Eshkol GPU bridge in [src/optimization/gpu/backends/gpu_eshkol.h](../../src/optimization/gpu/backends/gpu_eshkol.h) (`MOONLAB_GPU_ESHKOL_H`) routes large complex GEMM calls through Eshkol's Metal/CUDA precision tiers (see the implementation table above) when built with QSIM_ENABLE_ESHKOL, and compiles a no-GPU stub (`src/optimization/gpu/backends/gpu_eshkol_stub.c`) otherwise.

| Symbol | Kind | Header | Purpose |
|---|---|---|---|
| `MOONLAB_GPU_ESHKOL_H` | `#define` | `src/optimization/gpu/backends/gpu_eshkol.h` | Header include guard |
| `moonlab_cplx_t` | `typedef` | `src/optimization/gpu/backends/gpu_eshkol.h` | Complex double element alias |
| `moonlab_eshkol_precision_t` | `typedef enum` | `src/optimization/gpu/backends/gpu_eshkol.h` | GPU precision tier selector |
| `MOONLAB_ESHKOL_PRECISION_EXACT` | enum constant | `src/optimization/gpu/backends/gpu_eshkol.h` | Tier 0 fp53/SF64 bit-exact fp64 |
| `MOONLAB_ESHKOL_PRECISION_HIGH` | enum constant | `src/optimization/gpu/backends/gpu_eshkol.h` | Tier 1 df64 (~1e-7 relative error in practice) |
| `MOONLAB_ESHKOL_PRECISION_FAST` | enum constant | `src/optimization/gpu/backends/gpu_eshkol.h` | Tier 2 native Metal fp32 |
| `MOONLAB_ESHKOL_PRECISION_ML` | enum constant | `src/optimization/gpu/backends/gpu_eshkol.h` | Tier 3 fp24 |
| `moonlab_eshkol_status_t` | `typedef enum` | `src/optimization/gpu/backends/gpu_eshkol.h` | Eshkol bridge status code |
| `MOONLAB_ESHKOL_OK` | enum constant | `src/optimization/gpu/backends/gpu_eshkol.h` | Success (`0`) |
| `MOONLAB_ESHKOL_NOT_BUILT` | enum constant | `src/optimization/gpu/backends/gpu_eshkol.h` | Built with QSIM_ENABLE_ESHKOL off (`-1`) |
| `MOONLAB_ESHKOL_NO_GPU` | enum constant | `src/optimization/gpu/backends/gpu_eshkol.h` | No active Eshkol GPU backend (`-2`) |
| `MOONLAB_ESHKOL_INVALID_ARGS` | enum constant | `src/optimization/gpu/backends/gpu_eshkol.h` | Null pointer or invalid leading dimension (`-3`) |
| `MOONLAB_ESHKOL_DISPATCH_FAILED` | enum constant | `src/optimization/gpu/backends/gpu_eshkol.h` | Host buffer wrap or GEMM dispatch failure (`-4`) |
| `MOONLAB_ESHKOL_OOM` | enum constant | `src/optimization/gpu/backends/gpu_eshkol.h` | Split-real scratch allocation failure (`-5`) |

```c
MOONLAB_API int moonlab_eshkol_available(void);
moonlab_eshkol_status_t moonlab_eshkol_init(void);
MOONLAB_API void moonlab_eshkol_set_precision(moonlab_eshkol_precision_t tier);
MOONLAB_API moonlab_eshkol_precision_t moonlab_eshkol_get_precision(void);
MOONLAB_API moonlab_eshkol_status_t moonlab_eshkol_zgemm(
    const moonlab_cplx_t* A, size_t lda,
    const moonlab_cplx_t* B, size_t ldb,
    moonlab_cplx_t*       C, size_t ldc,
    size_t M, size_t K, size_t N,
    moonlab_cplx_t alpha, moonlab_cplx_t beta);
```

- `moonlab_eshkol_available`, `moonlab_eshkol_init`, `moonlab_eshkol_set_precision`, `moonlab_eshkol_get_precision`, and `moonlab_eshkol_zgemm` manage Eshkol GPU initialization, runtime precision tier selection, and 4-real-GEMM complex matrix multiplication in `src/optimization/gpu/backends/gpu_eshkol.h`.

## Legacy native GPU backends (`src/optimization/gpu/backends/gpu_cuda.h`, `src/optimization/gpu/backends/gpu_opencl.h`, `src/optimization/gpu/backends/gpu_vulkan.h`)

The Tier-2 native GPU headers [src/optimization/gpu/backends/gpu_cuda.h](../../src/optimization/gpu/backends/gpu_cuda.h) (`GPU_CUDA_H`), [src/optimization/gpu/backends/gpu_opencl.h](../../src/optimization/gpu/backends/gpu_opencl.h) (`GPU_OPENCL_H`), and [src/optimization/gpu/backends/gpu_vulkan.h](../../src/optimization/gpu/backends/gpu_vulkan.h) (`GPU_VULKAN_H`) back the unified [src/optimization/gpu/gpu_backend.h](../../src/optimization/gpu/gpu_backend.h) dispatcher when compiled with QSIM_ENABLE_CUDA, QSIM_ENABLE_OPENCL, or QSIM_ENABLE_VULKAN.

### Legacy CUDA backend (`src/optimization/gpu/backends/gpu_cuda.h`)

```c
typedef struct cuda_compute_ctx cuda_compute_ctx_t;
typedef struct cuda_buffer cuda_buffer_t;
typedef struct {
    char device_name[256];
    int compute_capability_major;
    int compute_capability_minor;
    uint64_t global_memory;
    uint64_t shared_memory_per_block;
    uint32_t max_threads_per_block;
    uint32_t max_block_dim[3];
    uint32_t max_grid_dim[3];
    uint32_t warp_size;
    uint32_t multiprocessor_count;
    int supports_unified_memory;
    double memory_bandwidth_gbps;
} cuda_capabilities_t;

int cuda_is_available(void);
cuda_compute_ctx_t* cuda_context_create(int device_id);
void cuda_context_free(cuda_compute_ctx_t* ctx);
int cuda_get_capabilities(cuda_compute_ctx_t* ctx, cuda_capabilities_t* caps);
void cuda_get_device_info(cuda_compute_ctx_t* ctx, char* device_name, uint32_t* max_threads_per_block, uint32_t* multiprocessor_count);
cuda_buffer_t* cuda_buffer_create(cuda_compute_ctx_t* ctx, size_t size);
cuda_buffer_t* cuda_buffer_create_from_data(cuda_compute_ctx_t* ctx, void* data, size_t size);
void* cuda_buffer_contents(cuda_buffer_t* buffer);
int cuda_buffer_write(cuda_compute_ctx_t* ctx, cuda_buffer_t* buffer, const void* data, size_t size);
int cuda_buffer_read(cuda_compute_ctx_t* ctx, cuda_buffer_t* buffer, void* data, size_t size);
void cuda_buffer_free(cuda_buffer_t* buffer);
int cuda_hadamard(cuda_compute_ctx_t* ctx, cuda_buffer_t* amplitudes, uint32_t qubit_index, uint64_t state_dim);
int cuda_hadamard_all(cuda_compute_ctx_t* ctx, cuda_buffer_t* amplitudes, uint32_t num_qubits, uint64_t state_dim);
int cuda_pauli_x(cuda_compute_ctx_t* ctx, cuda_buffer_t* amplitudes, uint32_t qubit_index, uint64_t state_dim);
int cuda_pauli_y(cuda_compute_ctx_t* ctx, cuda_buffer_t* amplitudes, uint32_t qubit_index, uint64_t state_dim);
int cuda_pauli_z(cuda_compute_ctx_t* ctx, cuda_buffer_t* amplitudes, uint32_t qubit_index, uint64_t state_dim);
int cuda_phase_gate(cuda_compute_ctx_t* ctx, cuda_buffer_t* amplitudes, uint32_t qubit_index, double phase, uint64_t state_dim);
int cuda_cnot(cuda_compute_ctx_t* ctx, cuda_buffer_t* amplitudes, uint32_t control_qubit, uint32_t target_qubit, uint64_t state_dim);
int cuda_oracle_single_target(cuda_compute_ctx_t* ctx, cuda_buffer_t* amplitudes, uint64_t target, uint64_t state_dim);
int cuda_sparse_oracle(cuda_compute_ctx_t* ctx, cuda_buffer_t* amplitudes, const uint64_t* targets, uint32_t num_targets, uint64_t state_dim);
int cuda_grover_diffusion(cuda_compute_ctx_t* ctx, cuda_buffer_t* amplitudes, uint32_t num_qubits, uint64_t state_dim);
int cuda_grover_iteration(cuda_compute_ctx_t* ctx, cuda_buffer_t* amplitudes, uint64_t target, uint32_t num_qubits, uint64_t state_dim);
int cuda_grover_batch_search(cuda_compute_ctx_t* ctx, cuda_buffer_t* batch_states, const uint64_t* targets, uint64_t* results, uint32_t num_searches, uint32_t num_qubits, uint32_t num_iterations);
int cuda_compute_probabilities(cuda_compute_ctx_t* ctx, cuda_buffer_t* amplitudes, cuda_buffer_t* probabilities, uint64_t state_dim);
int cuda_normalize_state(cuda_compute_ctx_t* ctx, cuda_buffer_t* amplitudes, double norm, uint64_t state_dim);
int cuda_sum_squared_magnitudes(cuda_compute_ctx_t* ctx, cuda_buffer_t* amplitudes, uint64_t state_dim, double* result);
void cuda_synchronize(cuda_compute_ctx_t* ctx);
double cuda_get_last_execution_time(cuda_compute_ctx_t* ctx);
const char* cuda_get_error_string(cuda_compute_ctx_t* ctx);
```

- `cuda_is_available`, `cuda_context_create`, `cuda_context_free`, `cuda_get_capabilities`, `cuda_get_device_info`, `cuda_buffer_create`, `cuda_buffer_create_from_data`, `cuda_buffer_contents`, `cuda_buffer_write`, `cuda_buffer_read`, and `cuda_buffer_free` manage `cuda_compute_ctx` and `cuda_buffer` handles in `src/optimization/gpu/backends/gpu_cuda.h`.
- `cuda_hadamard`, `cuda_hadamard_all`, `cuda_pauli_x`, `cuda_pauli_y`, `cuda_pauli_z`, `cuda_phase_gate`, `cuda_cnot`, `cuda_oracle_single_target`, `cuda_sparse_oracle`, `cuda_grover_diffusion`, `cuda_grover_iteration`, `cuda_grover_batch_search`, `cuda_compute_probabilities`, `cuda_normalize_state`, `cuda_sum_squared_magnitudes`, `cuda_synchronize`, `cuda_get_last_execution_time`, and `cuda_get_error_string` wrap legacy CUDA kernels in `src/optimization/gpu/backends/gpu_cuda.h`.

### OpenCL backend (`src/optimization/gpu/backends/gpu_opencl.h`)

```c
typedef struct opencl_compute_ctx opencl_compute_ctx_t;
typedef struct opencl_buffer opencl_buffer_t;

int opencl_is_available(void);
opencl_compute_ctx_t* opencl_compute_init(void);
opencl_compute_ctx_t* opencl_compute_init_device(int platform_index, int device_index);
void opencl_compute_free(opencl_compute_ctx_t* ctx);
void opencl_get_device_info(opencl_compute_ctx_t* ctx, char* name, uint32_t* max_work_group_size, uint32_t* compute_units);
void opencl_print_device_info(opencl_compute_ctx_t* ctx);
opencl_buffer_t* opencl_buffer_create(opencl_compute_ctx_t* ctx, size_t size);
opencl_buffer_t* opencl_buffer_create_from_data(opencl_compute_ctx_t* ctx, const void* data, size_t size);
int opencl_buffer_read(opencl_compute_ctx_t* ctx, opencl_buffer_t* buffer, void* dst, size_t size);
int opencl_buffer_write(opencl_compute_ctx_t* ctx, opencl_buffer_t* buffer, const void* src, size_t size);
int opencl_buffer_read_offset(opencl_compute_ctx_t* ctx, opencl_buffer_t* buffer, void* dst, size_t size, size_t offset);
int opencl_buffer_write_offset(opencl_compute_ctx_t* ctx, opencl_buffer_t* buffer, const void* src, size_t size, size_t offset);
void opencl_buffer_free(opencl_buffer_t* buffer);
int opencl_hadamard(opencl_compute_ctx_t* ctx, opencl_buffer_t* amplitudes, uint32_t qubit_index, uint64_t state_dim);
int opencl_hadamard_all(opencl_compute_ctx_t* ctx, opencl_buffer_t* amplitudes, uint32_t num_qubits, uint64_t state_dim);
int opencl_pauli_x(opencl_compute_ctx_t* ctx, opencl_buffer_t* amplitudes, uint32_t qubit_index, uint64_t state_dim);
int opencl_pauli_y(opencl_compute_ctx_t* ctx, opencl_buffer_t* amplitudes, uint32_t qubit_index, uint64_t state_dim);
int opencl_pauli_z(opencl_compute_ctx_t* ctx, opencl_buffer_t* amplitudes, uint32_t qubit_index, uint64_t state_dim);
int opencl_phase(opencl_compute_ctx_t* ctx, opencl_buffer_t* amplitudes, uint32_t qubit_index, float phase, uint64_t state_dim);
int opencl_cnot(opencl_compute_ctx_t* ctx, opencl_buffer_t* amplitudes, uint32_t control_qubit, uint32_t target_qubit, uint64_t state_dim);
int opencl_oracle(opencl_compute_ctx_t* ctx, opencl_buffer_t* amplitudes, uint64_t target, uint64_t state_dim);
int opencl_oracle_multi(opencl_compute_ctx_t* ctx, opencl_buffer_t* amplitudes, const uint64_t* targets, uint32_t num_targets, uint64_t state_dim);
int opencl_grover_diffusion(opencl_compute_ctx_t* ctx, opencl_buffer_t* amplitudes, uint32_t num_qubits, uint64_t state_dim);
int opencl_grover_search(opencl_compute_ctx_t* ctx, opencl_buffer_t* amplitudes, uint64_t target, uint32_t num_qubits, uint32_t num_iterations);
int opencl_grover_batch_search(opencl_compute_ctx_t* ctx, opencl_buffer_t* batch_states, const uint64_t* targets, uint64_t* results, uint32_t num_searches, uint32_t num_qubits, uint32_t num_iterations);
int opencl_compute_probabilities(opencl_compute_ctx_t* ctx, opencl_buffer_t* amplitudes, opencl_buffer_t* probabilities, uint64_t state_dim);
int opencl_normalize(opencl_compute_ctx_t* ctx, opencl_buffer_t* amplitudes, float norm, uint64_t state_dim);
void opencl_wait_completion(opencl_compute_ctx_t* ctx);
double opencl_get_last_execution_time(opencl_compute_ctx_t* ctx);
void opencl_set_performance_monitoring(opencl_compute_ctx_t* ctx, int enable);
const char* opencl_get_error(opencl_compute_ctx_t* ctx);
```

- `opencl_is_available`, `opencl_compute_init`, `opencl_compute_init_device`, `opencl_compute_free`, `opencl_get_device_info`, `opencl_print_device_info`, `opencl_buffer_create`, `opencl_buffer_create_from_data`, `opencl_buffer_read`, `opencl_buffer_write`, `opencl_buffer_read_offset`, `opencl_buffer_write_offset`, and `opencl_buffer_free` manage `opencl_compute_ctx` and `opencl_buffer` objects in `src/optimization/gpu/backends/gpu_opencl.h`.
- `opencl_hadamard`, `opencl_hadamard_all`, `opencl_pauli_x`, `opencl_pauli_y`, `opencl_pauli_z`, `opencl_phase`, `opencl_cnot`, `opencl_oracle`, `opencl_oracle_multi`, `opencl_grover_diffusion`, `opencl_grover_search`, `opencl_grover_batch_search`, `opencl_compute_probabilities`, `opencl_normalize`, `opencl_wait_completion`, `opencl_get_last_execution_time`, `opencl_set_performance_monitoring`, and `opencl_get_error` dispatch OpenCL kernels from `src/optimization/gpu/backends/kernel_source_opencl.inc` (`src/optimization/gpu/backends/gpu_opencl.c`).

### Vulkan Compute backend (`src/optimization/gpu/backends/gpu_vulkan.h`)

```c
typedef struct vulkan_compute_ctx vulkan_compute_ctx_t;
typedef struct vulkan_buffer vulkan_buffer_t;

int vulkan_is_available(void);
vulkan_compute_ctx_t* vulkan_compute_init(void);
vulkan_compute_ctx_t* vulkan_compute_init_device(int device_index);
void vulkan_compute_free(vulkan_compute_ctx_t* ctx);
void vulkan_get_device_info(vulkan_compute_ctx_t* ctx, char* name, uint32_t* max_work_group_size, uint32_t* compute_units);
void vulkan_print_device_info(vulkan_compute_ctx_t* ctx);
vulkan_buffer_t* vulkan_buffer_create(vulkan_compute_ctx_t* ctx, size_t size);
vulkan_buffer_t* vulkan_buffer_create_from_data(vulkan_compute_ctx_t* ctx, const void* data, size_t size);
int vulkan_buffer_read(vulkan_buffer_t* buffer, void* dst, size_t size, size_t offset);
int vulkan_buffer_write(vulkan_buffer_t* buffer, const void* src, size_t size, size_t offset);
void vulkan_buffer_free(vulkan_buffer_t* buffer);
int vulkan_hadamard(vulkan_compute_ctx_t* ctx, vulkan_buffer_t* amplitudes, uint32_t qubit_index, uint64_t state_dim);
int vulkan_hadamard_all(vulkan_compute_ctx_t* ctx, vulkan_buffer_t* amplitudes, uint32_t num_qubits, uint64_t state_dim);
int vulkan_pauli_x(vulkan_compute_ctx_t* ctx, vulkan_buffer_t* amplitudes, uint32_t qubit_index, uint64_t state_dim);
int vulkan_pauli_y(vulkan_compute_ctx_t* ctx, vulkan_buffer_t* amplitudes, uint32_t qubit_index, uint64_t state_dim);
int vulkan_pauli_z(vulkan_compute_ctx_t* ctx, vulkan_buffer_t* amplitudes, uint32_t qubit_index, uint64_t state_dim);
int vulkan_phase(vulkan_compute_ctx_t* ctx, vulkan_buffer_t* amplitudes, uint32_t qubit_index, float phase, uint64_t state_dim);
int vulkan_cnot(vulkan_compute_ctx_t* ctx, vulkan_buffer_t* amplitudes, uint32_t control_qubit, uint32_t target_qubit, uint64_t state_dim);
int vulkan_oracle(vulkan_compute_ctx_t* ctx, vulkan_buffer_t* amplitudes, uint64_t target, uint64_t state_dim);
int vulkan_oracle_multi(vulkan_compute_ctx_t* ctx, vulkan_buffer_t* amplitudes, const uint64_t* targets, uint32_t num_targets, uint64_t state_dim);
int vulkan_grover_diffusion(vulkan_compute_ctx_t* ctx, vulkan_buffer_t* amplitudes, uint32_t num_qubits, uint64_t state_dim);
int vulkan_grover_search(vulkan_compute_ctx_t* ctx, vulkan_buffer_t* amplitudes, uint64_t target, uint32_t num_qubits, uint32_t num_iterations);
int vulkan_grover_batch_search(vulkan_compute_ctx_t* ctx, vulkan_buffer_t* batch_states, const uint64_t* targets, uint64_t* results, uint32_t num_searches, uint32_t num_qubits, uint32_t num_iterations);
int vulkan_compute_probabilities(vulkan_compute_ctx_t* ctx, vulkan_buffer_t* amplitudes, vulkan_buffer_t* probabilities, uint64_t state_dim);
int vulkan_normalize(vulkan_compute_ctx_t* ctx, vulkan_buffer_t* amplitudes, float norm, uint64_t state_dim);
void vulkan_wait_completion(vulkan_compute_ctx_t* ctx);
double vulkan_get_last_execution_time(vulkan_compute_ctx_t* ctx);
void vulkan_set_performance_monitoring(vulkan_compute_ctx_t* ctx, int enable);
const char* vulkan_get_error(vulkan_compute_ctx_t* ctx);
```

- `vulkan_is_available`, `vulkan_compute_init`, `vulkan_compute_init_device`, `vulkan_compute_free`, `vulkan_get_device_info`, `vulkan_print_device_info`, `vulkan_buffer_create`, `vulkan_buffer_create_from_data`, `vulkan_buffer_read`, `vulkan_buffer_write`, and `vulkan_buffer_free` manage `vulkan_compute_ctx` and `vulkan_buffer` objects in `src/optimization/gpu/backends/gpu_vulkan.h`.
- `vulkan_hadamard`, `vulkan_hadamard_all`, `vulkan_pauli_x`, `vulkan_pauli_y`, `vulkan_pauli_z`, `vulkan_phase`, `vulkan_cnot`, `vulkan_oracle`, `vulkan_oracle_multi`, `vulkan_grover_diffusion`, `vulkan_grover_search`, `vulkan_grover_batch_search`, `vulkan_compute_probabilities`, `vulkan_normalize`, `vulkan_wait_completion`, `vulkan_get_last_execution_time`, `vulkan_set_performance_monitoring`, and `vulkan_get_error` wrap Vulkan compute dispatches against the Vulkan compute shaders in `src/optimization/gpu/backends/gpu_vulkan.c`.
