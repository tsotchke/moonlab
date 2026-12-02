/**
 * @file  cuda_statevec.cu
 * @brief CUDA state-vector backend kernels + dispatch.
 *
 * Design notes (Jetson-first):
 *   - Allocations use cudaMallocManaged.  On Tegra SoCs this maps
 *     the same physical LPDDR pages into both CPU and GPU address
 *     spaces -- zero-copy across the host/device boundary.  On
 *     discrete GPUs the runtime still gives us a single pointer,
 *     and migrates pages lazily on access.  Same code, different
 *     bandwidth profile.
 *
 *   - Single-qubit gate kernel: each thread handles ONE pair of
 *     state indices that differ in the target bit.  The two
 *     amplitudes get a 2x2 matrix multiply.  Launch grid sized so
 *     that one thread runs per pair (total dim/2 pairs).
 *
 *   - CNOT kernel: each thread handles ONE pair where the control
 *     bit is 1.  Swap the target-bit-0 and target-bit-1 entries.
 *
 *   - Complex math: we use double2 to pack real/imag because
 *     cuComplex.h's cuDoubleComplex has the same layout but adds
 *     a wrapper dependency.  Our 2x2 multiply is inline.
 *
 *   - Error path: any cuda* failure returns
 *     MOONLAB_CUDA_ERR_DRIVER.  Caller can re-probe via the host's
 *     own logger; we don't propagate the cudaError_t enum to avoid
 *     exposing CUDA-runtime types in moonlab's C API.
 */

#include "cuda_statevec.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

/* ---------- internal types ---------- */

#define MOONLAB_CUDA_REDUCE_THREADS 256
#define MOONLAB_CUDA_REDUCE_MAX_BLOCKS 1024

struct moonlab_cuda_state {
    uint32_t        n_qubits;
    uint64_t        dim;
    double2        *amps;       /* device VRAM (discrete) or unified memory (Tegra) */
    double         *d_reduce;   /* pre-allocated reduction scratch (<= 1024 doubles) */
    double         *h_reduce;   /* host reduction scratch (<= 1024 doubles) */
    int             is_managed; /* 1 on integrated/Tegra SoCs, 0 on discrete PCIe GPUs */
    cudaStream_t    stream;
};

/* ---------- helpers ---------- */

#define CUDA_TRY(expr)                                              \
    do {                                                            \
        cudaError_t _e = (expr);                                    \
        if (_e != cudaSuccess) {                                    \
            fprintf(stderr,                                         \
                "moonlab_cuda: %s -> %s\n",                         \
                #expr, cudaGetErrorString(_e));                     \
            return MOONLAB_CUDA_ERR_DRIVER;                         \
        }                                                           \
    } while (0)

/* ---------- kernels ---------- */

/* 2x2 complex matmul:
 *   a0' = m00 * a0 + m01 * a1
 *   a1' = m10 * a0 + m11 * a1 */
__device__ static inline double2 cmul(double2 a, double2 b) {
    double2 r;
    r.x = a.x * b.x - a.y * b.y;
    r.y = a.x * b.y + a.y * b.x;
    return r;
}

__device__ static inline double2 cadd(double2 a, double2 b) {
    double2 r;
    r.x = a.x + b.x;
    r.y = a.y + b.y;
    return r;
}

/* Apply a 2x2 unitary M to qubit `target` of an n_qubits-state
 * vector.  Each thread handles ONE pair (i0, i1) where i0 has bit
 * `target` = 0 and i1 = i0 | (1 << target). */
__global__ void k_apply_1q(double2 * __restrict__ amps,
                           uint64_t              dim,
                           uint32_t              target,
                           double2 m00, double2 m01,
                           double2 m10, double2 m11)
{
    uint64_t pair = (uint64_t)blockIdx.x * (uint64_t)blockDim.x
                  +  (uint64_t)threadIdx.x;
    uint64_t n_pairs = dim >> 1;
    if (pair >= n_pairs) return;

    /* Map pair index -> i0 with bit `target` cleared.  We expand
     * `pair` over the bits below+above `target`, inserting a 0 at
     * position `target`.  Equivalent to:
     *   low  = pair & ((1 << target) - 1)
     *   high = pair >> target
     *   i0   = (high << (target + 1)) | low */
    uint64_t mask_lo = ((uint64_t)1 << target) - 1ULL;
    uint64_t low  = pair & mask_lo;
    uint64_t high = pair >> target;
    uint64_t i0   = (high << (target + 1)) | low;
    uint64_t i1   = i0 | ((uint64_t)1 << target);

    double2 a0 = amps[i0];
    double2 a1 = amps[i1];
    amps[i0] = cadd(cmul(m00, a0), cmul(m01, a1));
    amps[i1] = cadd(cmul(m10, a0), cmul(m11, a1));
}

/* CNOT(control, target): swap entries where control=1 differ in
 * target.  Launches exactly dim/4 threads (one per active swap pair)
 * using 2-bit insertion at lo=min(control,target), hi=max(control,target).
 * Zero skipped threads, zero warp divergence, 2x fewer blocks. */
__global__ void k_apply_cnot(double2 * __restrict__ amps,
                             uint64_t              dim,
                             uint32_t              lo,
                             uint32_t              hi,
                             uint64_t              ctrl_bit,
                             uint64_t              tgt_bit)
{
    uint64_t quad = (uint64_t)blockIdx.x * (uint64_t)blockDim.x
                  +  (uint64_t)threadIdx.x;
    uint64_t n_quads = dim >> 2;
    if (quad >= n_quads) return;

    uint64_t mask_lo  = ((uint64_t)1 << lo) - 1ULL;
    uint64_t mask_mid = (((uint64_t)1 << (hi - 1)) - 1ULL) & ~mask_lo;
    uint64_t a = quad & mask_lo;
    uint64_t b = (quad >> lo) & (mask_mid >> lo);
    uint64_t c = quad >> (hi - 1);

    uint64_t i0 = a | (b << (lo + 1)) | (c << (hi + 1)) | ctrl_bit;
    uint64_t i1 = i0 | tgt_bit;

    double2 tmp = amps[i0];
    amps[i0] = amps[i1];
    amps[i1] = tmp;
}

/* Apply an arbitrary 4x4 unitary M to qubits (q0, q1).  Basis
 * ordering: |q1 q0>, with q0 the low bit.  Each thread handles
 * one quadruple (i00, i01, i10, i11) -- four state indices that
 * share all other-qubit values and differ only in (q0, q1).
 *
 * Matrix is passed by value in a 256-byte kernel parameter struct
 * (mat4x4_c64) rather than a global __constant__ symbol so concurrent
 * streams on separate moonlab_cuda_state_t instances never race. */
typedef struct mat4x4_c64 {
    double2 m[16];
} mat4x4_c64_t;

__global__ void k_apply_2q(double2 * __restrict__ amps,
                           uint64_t              dim,
                           uint32_t              q0,
                           uint32_t              q1,
                           mat4x4_c64_t          M)
{
    uint64_t quad = (uint64_t)blockIdx.x * (uint64_t)blockDim.x
                  +  (uint64_t)threadIdx.x;
    uint64_t n_quads = dim >> 2;
    if (quad >= n_quads) return;

    /* Expand `quad` over the bits below/between/above (q0, q1),
     * inserting 0s at positions q0 and q1.  Assume q0 < q1 for
     * the bit-insertion math; the public dispatch swaps if needed. */
    uint32_t lo = q0, hi = q1;
    uint64_t mask_lo  = ((uint64_t)1 << lo) - 1ULL;
    uint64_t mask_mid = (((uint64_t)1 << (hi - 1)) - 1ULL) & ~mask_lo;
    uint64_t a = quad & mask_lo;
    uint64_t b = (quad >> lo) & ((mask_mid) >> lo);
    uint64_t c = quad >> (hi - 1);
    /* base has bits at q0 and q1 cleared; index in the basis
     * |q1 q0> by setting those bits. */
    uint64_t base = a | (b << (lo + 1)) | (c << (hi + 1));
    uint64_t bit0 = (uint64_t)1 << q0;
    uint64_t bit1 = (uint64_t)1 << q1;

    uint64_t i00 = base;
    uint64_t i01 = base | bit0;
    uint64_t i10 = base | bit1;
    uint64_t i11 = base | bit0 | bit1;

    double2 v0 = amps[i00];
    double2 v1 = amps[i01];
    double2 v2 = amps[i10];
    double2 v3 = amps[i11];

    /* M is a row-major 4x4 acting on (|00>, |01>, |10>, |11>). */
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        double2 sum = { 0.0, 0.0 };
        sum = cadd(sum, cmul(M.m[4*r + 0], v0));
        sum = cadd(sum, cmul(M.m[4*r + 1], v1));
        sum = cadd(sum, cmul(M.m[4*r + 2], v2));
        sum = cadd(sum, cmul(M.m[4*r + 3], v3));
        switch (r) {
            case 0: amps[i00] = sum; break;
            case 1: amps[i01] = sum; break;
            case 2: amps[i10] = sum; break;
            case 3: amps[i11] = sum; break;
        }
    }
}

/* Grid-stride + warp-shuffle reduction for P(qubit=1).
 * Bounded to <= MOONLAB_CUDA_REDUCE_MAX_BLOCKS (1024) partial sums so
 * high-qubit states (e.g. 30q = 16 GiB) require only 8 KB scratch. */
__device__ static inline double warp_reduce_sum(double val)
{
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__global__ void k_prob_z(const double2 * __restrict__ amps,
                         uint64_t                    dim,
                         uint32_t                    target,
                         double        * __restrict__ block_partials)
{
    __shared__ double warp_sums[MOONLAB_CUDA_REDUCE_THREADS / 32];
    uint64_t n_pairs = dim >> 1;
    uint64_t stride  = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    uint64_t mask_lo = ((uint64_t)1 << target) - 1ULL;
    uint64_t tgt_bit = (uint64_t)1 << target;

    double local = 0.0;
    for (uint64_t pair = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
         pair < n_pairs;
         pair += stride) {
        uint64_t low  = pair & mask_lo;
        uint64_t high = pair >> target;
        uint64_t i1   = (high << (target + 1)) | low | tgt_bit;
        double2 a = amps[i1];
        local += a.x * a.x + a.y * a.y;
    }

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    local = warp_reduce_sum(local);
    if (lane == 0) warp_sums[warp] = local;
    __syncthreads();

    if (warp == 0) {
        double v = (lane < (MOONLAB_CUDA_REDUCE_THREADS / 32)) ? warp_sums[lane] : 0.0;
        v = warp_reduce_sum(v);
        if (lane == 0) block_partials[blockIdx.x] = v;
    }
}

/* Grid-stride + warp-shuffle reduction for total state norm. */
__global__ void k_norm(const double2 * __restrict__ amps,
                       uint64_t                    dim,
                       double        * __restrict__ block_partials)
{
    __shared__ double warp_sums[MOONLAB_CUDA_REDUCE_THREADS / 32];
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;

    double local = 0.0;
    for (uint64_t k = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
         k < dim;
         k += stride) {
        double2 a = amps[k];
        local += a.x * a.x + a.y * a.y;
    }

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    local = warp_reduce_sum(local);
    if (lane == 0) warp_sums[warp] = local;
    __syncthreads();

    if (warp == 0) {
        double v = (lane < (MOONLAB_CUDA_REDUCE_THREADS / 32)) ? warp_sums[lane] : 0.0;
        v = warp_reduce_sum(v);
        if (lane == 0) block_partials[blockIdx.x] = v;
    }
}

/* Fast-path Pauli-X: swap the two halves of each (target=0,
 * target=1) pair.  No matmul. */
__global__ void k_apply_x(double2 * __restrict__ amps,
                          uint64_t              dim,
                          uint32_t              target)
{
    uint64_t pair = (uint64_t)blockIdx.x * (uint64_t)blockDim.x
                  +  (uint64_t)threadIdx.x;
    uint64_t n_pairs = dim >> 1;
    if (pair >= n_pairs) return;

    uint64_t mask_lo = ((uint64_t)1 << target) - 1ULL;
    uint64_t low  = pair & mask_lo;
    uint64_t high = pair >> target;
    uint64_t i0   = (high << (target + 1)) | low;
    uint64_t i1   = i0 | ((uint64_t)1 << target);

    double2 tmp = amps[i0];
    amps[i0] = amps[i1];
    amps[i1] = tmp;
}

/* Fast-path Hadamard: (1/sqrt(2)) [[1,1],[1,-1]] inline. */
__global__ void k_apply_h(double2 * __restrict__ amps,
                          uint64_t              dim,
                          uint32_t              target,
                          double                inv_sqrt2)
{
    uint64_t pair = (uint64_t)blockIdx.x * (uint64_t)blockDim.x
                  +  (uint64_t)threadIdx.x;
    uint64_t n_pairs = dim >> 1;
    if (pair >= n_pairs) return;

    uint64_t mask_lo = ((uint64_t)1 << target) - 1ULL;
    uint64_t low  = pair & mask_lo;
    uint64_t high = pair >> target;
    uint64_t i0   = (high << (target + 1)) | low;
    uint64_t i1   = i0 | ((uint64_t)1 << target);

    double2 a0 = amps[i0];
    double2 a1 = amps[i1];
    double2 out0 = { inv_sqrt2 * (a0.x + a1.x), inv_sqrt2 * (a0.y + a1.y) };
    double2 out1 = { inv_sqrt2 * (a0.x - a1.x), inv_sqrt2 * (a0.y - a1.y) };
    amps[i0] = out0;
    amps[i1] = out1;
}

/* Multi-control kernels.  Variable number of controls is encoded as
 * a bitmask: control_mask has bit set for each control qubit.  A
 * thread processes one state index k; the gate fires iff
 * (k & control_mask) == control_mask (all controls are 1). */

/* MCX: flip the target bit when all controls are 1.  Each thread
 * handles ONE PAIR (i_with_target_0, i_with_target_1), so dim/2
 * threads total.  We split the index space using the same
 * bit-insertion trick as the 1q apply_x kernel. */
__global__ void k_apply_mcx(double2 * __restrict__ amps,
                             uint64_t              dim,
                             uint64_t              control_mask,
                             uint32_t              target)
{
    uint64_t pair = (uint64_t)blockIdx.x * (uint64_t)blockDim.x
                  +  (uint64_t)threadIdx.x;
    uint64_t n_pairs = dim >> 1;
    if (pair >= n_pairs) return;

    uint64_t mask_lo = ((uint64_t)1 << target) - 1ULL;
    uint64_t low  = pair & mask_lo;
    uint64_t high = pair >> target;
    uint64_t i0   = (high << (target + 1)) | low;
    uint64_t i1   = i0 | ((uint64_t)1 << target);

    /* Both indices i0 and i1 differ ONLY in the target bit.  The
     * control mask shouldn't include the target.  We test the
     * controls on i0 (== controls on i1 since target isn't in mask). */
    if ((i0 & control_mask) != control_mask) return;

    double2 tmp = amps[i0];
    amps[i0] = amps[i1];
    amps[i1] = tmp;
}

/* MCZ: apply phase -1 when all controls AND target are 1 (i.e.,
 * the full "controls+target" bitmask matches the index).  No
 * pairing -- diagonal action, one thread per amplitude. */
__global__ void k_apply_mcz(double2 * __restrict__ amps,
                             uint64_t              dim,
                             uint64_t              all_mask)
{
    uint64_t k = (uint64_t)blockIdx.x * (uint64_t)blockDim.x
              +  (uint64_t)threadIdx.x;
    if (k >= dim) return;
    if ((k & all_mask) == all_mask) {
        amps[k].x = -amps[k].x;
        amps[k].y = -amps[k].y;
    }
}

/* Fredkin (CSWAP): when control bit is 1, swap target1 and target2
 * bits.  Launches exactly dim/8 threads using 3-bit insertion at
 * sorted bit positions (b0 < b1 < b2).  8x fewer blocks, zero warp
 * divergence. */
__global__ void k_apply_fredkin(double2 * __restrict__ amps,
                                 uint64_t              dim,
                                 uint32_t              b0,
                                 uint32_t              b1,
                                 uint32_t              b2,
                                 uint64_t              ctrl_bit,
                                 uint64_t              t1_bit,
                                 uint64_t              t2_bit)
{
    uint64_t oct = (uint64_t)blockIdx.x * (uint64_t)blockDim.x
                 +  (uint64_t)threadIdx.x;
    uint64_t n_octs = dim >> 3;
    if (oct >= n_octs) return;

    uint64_t m0 = ((uint64_t)1 << b0) - 1ULL;
    uint64_t m1 = (((uint64_t)1 << (b1 - 1)) - 1ULL) & ~m0;
    uint64_t m2 = (((uint64_t)1 << (b2 - 2)) - 1ULL) & ~(m0 | m1);

    uint64_t p0 = oct & m0;
    uint64_t p1 = (oct & m1) << 1;
    uint64_t p2 = (oct & m2) << 2;
    uint64_t p3 = (oct >> (b2 - 2)) << (b2 + 1);

    uint64_t base   = p0 | p1 | p2 | p3 | ctrl_bit;
    uint64_t k      = base | t2_bit;
    uint64_t k_swap = base | t1_bit;

    double2 tmp = amps[k];
    amps[k] = amps[k_swap];
    amps[k_swap] = tmp;
}

/* Runtime probe of "is there a discrete CUDA GPU?".
 * Called by cuda_tegra_probe.c when the device-tree check fails
 * (i.e. we're not on a Jetson but might be on a stock PCIe NVIDIA).
 * Returns 1=discrete present, 0=no devices, -1=integrated, -2=error.
 * Marked extern "C" so the C-side weak symbol resolves correctly. */
extern "C"
int moonlab_cuda_runtime_probe_discrete(void)
{
    int n = 0;
    cudaError_t err = cudaGetDeviceCount(&n);
    if (err != cudaSuccess) return -2;
    if (n <= 0) return 0;
    /* Look at device 0.  If it's integrated, return -1 so the
     * caller can decide.  If not, we have at least one discrete
     * GPU visible to the runtime. */
    cudaDeviceProp props;
    err = cudaGetDeviceProperties(&props, 0);
    if (err != cudaSuccess) return -2;
    return props.integrated ? -1 : 1;
}

/* Select one CUDA device per node-local MPI rank.  This is intentionally an
 * internal C ABI used by state_partition.c: it keeps CUDA runtime types out of
 * the distributed public headers while preventing every rank from defaulting
 * to device 0 on a multi-GPU host. */
extern "C"
int moonlab_cuda_select_device_for_rank(int local_rank,
                                        int *device_id,
                                        int *device_count)
{
    if (local_rank < 0 || !device_id || !device_count)
        return MOONLAB_CUDA_ERR_NO_DEVICE;

    int n_dev = 0;
    cudaError_t err = cudaGetDeviceCount(&n_dev);
    if (err != cudaSuccess || n_dev <= 0)
        return MOONLAB_CUDA_ERR_NO_DEVICE;

    const int selected = local_rank % n_dev;
    err = cudaSetDevice(selected);
    if (err != cudaSuccess)
        return MOONLAB_CUDA_ERR_DRIVER;

    *device_id = selected;
    *device_count = n_dev;
    return MOONLAB_CUDA_OK;
}

/* ---------- public dispatch ---------- */

extern "C"
moonlab_cuda_status_t
moonlab_cuda_state_create(uint32_t n_qubits, moonlab_cuda_state_t **out_state)
{
    if (!out_state) return MOONLAB_CUDA_ERR_NUM_QUBITS;
    if (n_qubits == 0 || n_qubits > 31)
        return MOONLAB_CUDA_ERR_NUM_QUBITS;

    int n_dev = 0;
    cudaError_t e = cudaGetDeviceCount(&n_dev);
    if (e != cudaSuccess || n_dev <= 0) return MOONLAB_CUDA_ERR_NO_DEVICE;

    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) cur_dev = 0;
    cudaDeviceProp props;
    int is_integrated = 0;
    if (cudaGetDeviceProperties(&props, cur_dev) == cudaSuccess) {
        is_integrated = props.integrated ? 1 : 0;
    }

    moonlab_cuda_state_t *s = (moonlab_cuda_state_t *)calloc(1, sizeof(*s));
    if (!s) return MOONLAB_CUDA_ERR_OUT_OF_MEMORY;
    s->n_qubits   = n_qubits;
    s->dim        = (uint64_t)1 << n_qubits;
    s->is_managed = is_integrated;

    size_t bytes = (size_t)s->dim * sizeof(double2);
    cudaError_t alloc_err = is_integrated
        ? cudaMallocManaged(&s->amps, bytes)
        : cudaMalloc(&s->amps, bytes);
    if (alloc_err != cudaSuccess) {
        free(s);
        return MOONLAB_CUDA_ERR_OUT_OF_MEMORY;
    }

    size_t red_bytes = (size_t)MOONLAB_CUDA_REDUCE_MAX_BLOCKS * sizeof(double);
    cudaError_t red_err = is_integrated
        ? cudaMallocManaged(&s->d_reduce, red_bytes)
        : cudaMalloc(&s->d_reduce, red_bytes);
    if (red_err != cudaSuccess) {
        cudaFree(s->amps);
        free(s);
        return MOONLAB_CUDA_ERR_OUT_OF_MEMORY;
    }
    if (!is_integrated) {
        s->h_reduce = (double *)malloc(red_bytes);
        if (!s->h_reduce) {
            cudaFree(s->d_reduce);
            cudaFree(s->amps);
            free(s);
            return MOONLAB_CUDA_ERR_OUT_OF_MEMORY;
        }
    }

    if (cudaStreamCreate(&s->stream) != cudaSuccess) {
        free(s->h_reduce);
        cudaFree(s->d_reduce);
        cudaFree(s->amps);
        free(s);
        return MOONLAB_CUDA_ERR_DRIVER;
    }

    /* Init to |0...0>: zero entire VRAM buffer asynchronously, then
     * write only element 0 (16 bytes) so discrete GPUs never fault
     * managed pages over PCIe. */
    CUDA_TRY(cudaMemsetAsync(s->amps, 0, bytes, s->stream));
    double2 one = { 1.0, 0.0 };
    if (is_integrated) {
        CUDA_TRY(cudaStreamSynchronize(s->stream));
        s->amps[0] = one;
    } else {
        CUDA_TRY(cudaMemcpyAsync(s->amps, &one, sizeof(double2),
                                 cudaMemcpyHostToDevice, s->stream));
        CUDA_TRY(cudaStreamSynchronize(s->stream));
    }

    *out_state = s;
    return MOONLAB_CUDA_OK;
}

extern "C"
void moonlab_cuda_state_free(moonlab_cuda_state_t *state)
{
    if (!state) return;
    if (state->amps)     cudaFree(state->amps);
    if (state->d_reduce) cudaFree(state->d_reduce);
    if (state->h_reduce) free(state->h_reduce);
    if (state->stream)   cudaStreamDestroy(state->stream);
    free(state);
}

extern "C"
uint32_t moonlab_cuda_state_n_qubits(const moonlab_cuda_state_t *state)
{
    return state ? state->n_qubits : 0;
}

extern "C"
uint64_t moonlab_cuda_state_dim(const moonlab_cuda_state_t *state)
{
    return state ? state->dim : 0;
}

extern "C"
moonlab_cuda_status_t
moonlab_cuda_apply_1q(moonlab_cuda_state_t *state,
                      uint32_t target,
                      const double m[8])
{
    if (!state || !m) return MOONLAB_CUDA_ERR_NUM_QUBITS;
    if (target >= state->n_qubits) return MOONLAB_CUDA_ERR_INVALID_QUBIT;

    double2 m00 = { m[0], m[1] };
    double2 m01 = { m[2], m[3] };
    double2 m10 = { m[4], m[5] };
    double2 m11 = { m[6], m[7] };

    uint64_t n_pairs = state->dim >> 1;
    int  threads = 256;
    uint64_t blocks_u = (n_pairs + threads - 1) / threads;
    /* Clamp to int range for grid dim X (CUDA limit 2^31 - 1). */
    if (blocks_u > (uint64_t)2147483647ULL) blocks_u = 2147483647ULL;
    int blocks = (int)blocks_u;
    if (blocks < 1) blocks = 1;

    k_apply_1q<<<blocks, threads, 0, state->stream>>>(
        state->amps, state->dim, target, m00, m01, m10, m11);
    CUDA_TRY(cudaGetLastError());
    return MOONLAB_CUDA_OK;
}

extern "C"
moonlab_cuda_status_t
moonlab_cuda_apply_cnot(moonlab_cuda_state_t *state,
                        uint32_t control,
                        uint32_t target)
{
    if (!state) return MOONLAB_CUDA_ERR_NUM_QUBITS;
    if (control >= state->n_qubits || target >= state->n_qubits)
        return MOONLAB_CUDA_ERR_INVALID_QUBIT;
    if (control == target) return MOONLAB_CUDA_ERR_INVALID_QUBIT;

    uint32_t lo = (control < target) ? control : target;
    uint32_t hi = (control < target) ? target  : control;
    uint64_t ctrl_bit = (uint64_t)1 << control;
    uint64_t tgt_bit  = (uint64_t)1 << target;

    uint64_t n_quads = state->dim >> 2;
    int  threads = 256;
    uint64_t blocks_u = (n_quads + threads - 1) / threads;
    if (blocks_u > (uint64_t)2147483647ULL) blocks_u = 2147483647ULL;
    int blocks = (int)blocks_u;
    if (blocks < 1) blocks = 1;

    k_apply_cnot<<<blocks, threads, 0, state->stream>>>(
        state->amps, state->dim, lo, hi, ctrl_bit, tgt_bit);
    CUDA_TRY(cudaGetLastError());
    return MOONLAB_CUDA_OK;
}

extern "C"
moonlab_cuda_status_t
moonlab_cuda_state_copy_to_host(const moonlab_cuda_state_t *state,
                                double *out)
{
    if (!state || !out) return MOONLAB_CUDA_ERR_NUM_QUBITS;
    size_t bytes = (size_t)state->dim * sizeof(double2);
    if (state->is_managed) {
        CUDA_TRY(cudaStreamSynchronize(state->stream));
        memcpy(out, state->amps, bytes);
    } else {
        CUDA_TRY(cudaMemcpyAsync(out, state->amps, bytes,
                                 cudaMemcpyDeviceToHost, state->stream));
        CUDA_TRY(cudaStreamSynchronize(state->stream));
    }
    return MOONLAB_CUDA_OK;
}

extern "C"
moonlab_cuda_status_t
moonlab_cuda_state_copy_from_host(moonlab_cuda_state_t *state,
                                  const double *in)
{
    if (!state || !in) return MOONLAB_CUDA_ERR_NUM_QUBITS;
    size_t bytes = (size_t)state->dim * sizeof(double2);
    if (state->is_managed) {
        CUDA_TRY(cudaStreamSynchronize(state->stream));
        memcpy(state->amps, in, bytes);
    } else {
        CUDA_TRY(cudaMemcpyAsync(state->amps, in, bytes,
                                 cudaMemcpyHostToDevice, state->stream));
        CUDA_TRY(cudaStreamSynchronize(state->stream));
    }
    return MOONLAB_CUDA_OK;
}

extern "C"
moonlab_cuda_status_t
moonlab_cuda_synchronize(moonlab_cuda_state_t *state)
{
    if (!state) return MOONLAB_CUDA_ERR_NUM_QUBITS;
    CUDA_TRY(cudaStreamSynchronize(state->stream));
    return MOONLAB_CUDA_OK;
}

/* ---------- new gates: apply_2q / apply_x / apply_h ---------- */

extern "C"
moonlab_cuda_status_t
moonlab_cuda_apply_2q(moonlab_cuda_state_t *state,
                      uint32_t q0,
                      uint32_t q1,
                      const double m[32])
{
    if (!state || !m) return MOONLAB_CUDA_ERR_NUM_QUBITS;
    if (q0 >= state->n_qubits || q1 >= state->n_qubits)
        return MOONLAB_CUDA_ERR_INVALID_QUBIT;
    if (q0 == q1) return MOONLAB_CUDA_ERR_INVALID_QUBIT;

    /* The kernel assumes q0 < q1 (used in bit-insertion math).
     * If caller passes them swapped, swap and reorder the matrix
     * accordingly.  Re-ordering swaps row/col bits of the basis
     * mapping: |q1 q0> -> |q0 q1> permutes rows/cols (0,1,2,3) ->
     * (0,2,1,3). */
    double m_ordered[32];
    if (q0 < q1) {
        for (int i = 0; i < 32; i++) m_ordered[i] = m[i];
    } else {
        const int perm[4] = {0, 2, 1, 3};  /* swap bits */
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) {
                int src = 8 * perm[r] + 2 * perm[c];
                int dst = 8 *      r  + 2 *      c;
                m_ordered[dst    ] = m[src    ];
                m_ordered[dst + 1] = m[src + 1];
            }
        }
        uint32_t tmp = q0; q0 = q1; q1 = tmp;
    }

    /* Pack matrix into a by-value kernel parameter struct (race-free across streams). */
    mat4x4_c64_t host_m;
    for (int i = 0; i < 16; i++) {
        host_m.m[i].x = m_ordered[2 * i];
        host_m.m[i].y = m_ordered[2 * i + 1];
    }

    uint64_t n_quads = state->dim >> 2;
    int  threads = 256;
    uint64_t blocks_u = (n_quads + threads - 1) / threads;
    if (blocks_u > (uint64_t)2147483647ULL) blocks_u = 2147483647ULL;
    int blocks = (int)blocks_u;
    if (blocks < 1) blocks = 1;

    k_apply_2q<<<blocks, threads, 0, state->stream>>>(
        state->amps, state->dim, q0, q1, host_m);
    CUDA_TRY(cudaGetLastError());
    return MOONLAB_CUDA_OK;
}

extern "C"
moonlab_cuda_status_t
moonlab_cuda_apply_x(moonlab_cuda_state_t *state, uint32_t target)
{
    if (!state) return MOONLAB_CUDA_ERR_NUM_QUBITS;
    if (target >= state->n_qubits) return MOONLAB_CUDA_ERR_INVALID_QUBIT;
    uint64_t n_pairs = state->dim >> 1;
    int  threads = 256;
    uint64_t blocks_u = (n_pairs + threads - 1) / threads;
    if (blocks_u > (uint64_t)2147483647ULL) blocks_u = 2147483647ULL;
    int blocks = (int)blocks_u;
    if (blocks < 1) blocks = 1;
    k_apply_x<<<blocks, threads, 0, state->stream>>>(state->amps, state->dim, target);
    CUDA_TRY(cudaGetLastError());
    return MOONLAB_CUDA_OK;
}

extern "C"
moonlab_cuda_status_t
moonlab_cuda_apply_h(moonlab_cuda_state_t *state, uint32_t target)
{
    if (!state) return MOONLAB_CUDA_ERR_NUM_QUBITS;
    if (target >= state->n_qubits) return MOONLAB_CUDA_ERR_INVALID_QUBIT;
    double inv_sqrt2 = 1.0 / sqrt(2.0);
    uint64_t n_pairs = state->dim >> 1;
    int  threads = 256;
    uint64_t blocks_u = (n_pairs + threads - 1) / threads;
    if (blocks_u > (uint64_t)2147483647ULL) blocks_u = 2147483647ULL;
    int blocks = (int)blocks_u;
    if (blocks < 1) blocks = 1;
    k_apply_h<<<blocks, threads, 0, state->stream>>>(
        state->amps, state->dim, target, inv_sqrt2);
    CUDA_TRY(cudaGetLastError());
    return MOONLAB_CUDA_OK;
}

/* ---------- reductions: prob_z / norm ---------- */

extern "C"
moonlab_cuda_status_t
moonlab_cuda_prob_z(const moonlab_cuda_state_t *state,
                    uint32_t target,
                    double *out_prob)
{
    if (!state || !out_prob) return MOONLAB_CUDA_ERR_NUM_QUBITS;
    if (target >= state->n_qubits) return MOONLAB_CUDA_ERR_INVALID_QUBIT;

    uint64_t n_pairs = state->dim >> 1;
    int  threads = MOONLAB_CUDA_REDUCE_THREADS;
    uint64_t blocks_u = (n_pairs + threads - 1) / threads;
    if (blocks_u > (uint64_t)MOONLAB_CUDA_REDUCE_MAX_BLOCKS) {
        blocks_u = (uint64_t)MOONLAB_CUDA_REDUCE_MAX_BLOCKS;
    }
    int blocks = (int)blocks_u;
    if (blocks < 1) blocks = 1;

    k_prob_z<<<blocks, threads, 0, state->stream>>>(
        state->amps, state->dim, target, state->d_reduce);
    CUDA_TRY(cudaGetLastError());

    const double *src = state->d_reduce;
    if (!state->is_managed) {
        CUDA_TRY(cudaMemcpyAsync(state->h_reduce, state->d_reduce,
                                 (size_t)blocks * sizeof(double),
                                 cudaMemcpyDeviceToHost, state->stream));
        src = state->h_reduce;
    }
    CUDA_TRY(cudaStreamSynchronize(state->stream));

    double sum = 0.0;
    for (int i = 0; i < blocks; i++) sum += src[i];
    *out_prob = sum;
    return MOONLAB_CUDA_OK;
}

extern "C"
moonlab_cuda_status_t
moonlab_cuda_norm(const moonlab_cuda_state_t *state, double *out_norm)
{
    if (!state || !out_norm) return MOONLAB_CUDA_ERR_NUM_QUBITS;

    int  threads = MOONLAB_CUDA_REDUCE_THREADS;
    uint64_t blocks_u = (state->dim + threads - 1) / threads;
    if (blocks_u > (uint64_t)MOONLAB_CUDA_REDUCE_MAX_BLOCKS) {
        blocks_u = (uint64_t)MOONLAB_CUDA_REDUCE_MAX_BLOCKS;
    }
    int blocks = (int)blocks_u;
    if (blocks < 1) blocks = 1;

    k_norm<<<blocks, threads, 0, state->stream>>>(
        state->amps, state->dim, state->d_reduce);
    CUDA_TRY(cudaGetLastError());

    const double *src = state->d_reduce;
    if (!state->is_managed) {
        CUDA_TRY(cudaMemcpyAsync(state->h_reduce, state->d_reduce,
                                 (size_t)blocks * sizeof(double),
                                 cudaMemcpyDeviceToHost, state->stream));
        src = state->h_reduce;
    }
    CUDA_TRY(cudaStreamSynchronize(state->stream));

    double sum = 0.0;
    for (int i = 0; i < blocks; i++) sum += src[i];
    *out_norm = sum;
    return MOONLAB_CUDA_OK;
}

/* ---------- multi-control public dispatch ---------- */

extern "C"
moonlab_cuda_status_t
moonlab_cuda_apply_mcx(moonlab_cuda_state_t *state,
                       uint64_t control_mask,
                       uint32_t target)
{
    if (!state) return MOONLAB_CUDA_ERR_NUM_QUBITS;
    if (target >= state->n_qubits) return MOONLAB_CUDA_ERR_INVALID_QUBIT;
    uint64_t valid_mask = state->dim - 1ULL;
    if (control_mask & ~valid_mask) return MOONLAB_CUDA_ERR_INVALID_QUBIT;
    /* Target bit must not be in control_mask. */
    if (control_mask & ((uint64_t)1 << target)) return MOONLAB_CUDA_ERR_INVALID_QUBIT;
    /* Pure 1q X when control_mask == 0 -- fall through to k_apply_x by
     * launching with mask 0 (the check (i0 & 0) == 0 is always true,
     * so this works correctly). */

    uint64_t n_pairs = state->dim >> 1;
    int  threads = 256;
    uint64_t blocks_u = (n_pairs + threads - 1) / threads;
    if (blocks_u > (uint64_t)2147483647ULL) blocks_u = 2147483647ULL;
    int blocks = (int)blocks_u;
    if (blocks < 1) blocks = 1;
    k_apply_mcx<<<blocks, threads, 0, state->stream>>>(
        state->amps, state->dim, control_mask, target);
    CUDA_TRY(cudaGetLastError());
    return MOONLAB_CUDA_OK;
}

extern "C"
moonlab_cuda_status_t
moonlab_cuda_apply_mcz(moonlab_cuda_state_t *state,
                       uint64_t all_mask)
{
    if (!state) return MOONLAB_CUDA_ERR_NUM_QUBITS;
    uint64_t valid_mask = state->dim - 1ULL;
    if (all_mask & ~valid_mask) return MOONLAB_CUDA_ERR_INVALID_QUBIT;

    int  threads = 256;
    uint64_t blocks_u = (state->dim + threads - 1) / threads;
    if (blocks_u > (uint64_t)2147483647ULL) blocks_u = 2147483647ULL;
    int blocks = (int)blocks_u;
    if (blocks < 1) blocks = 1;
    k_apply_mcz<<<blocks, threads, 0, state->stream>>>(
        state->amps, state->dim, all_mask);
    CUDA_TRY(cudaGetLastError());
    return MOONLAB_CUDA_OK;
}

extern "C"
moonlab_cuda_status_t
moonlab_cuda_apply_fredkin(moonlab_cuda_state_t *state,
                           uint32_t control,
                           uint32_t t1,
                           uint32_t t2)
{
    if (!state) return MOONLAB_CUDA_ERR_NUM_QUBITS;
    if (control >= state->n_qubits || t1 >= state->n_qubits || t2 >= state->n_qubits)
        return MOONLAB_CUDA_ERR_INVALID_QUBIT;
    if (control == t1 || control == t2 || t1 == t2)
        return MOONLAB_CUDA_ERR_INVALID_QUBIT;

    uint32_t b0 = control, b1 = t1, b2 = t2;
    if (b0 > b1) { uint32_t t = b0; b0 = b1; b1 = t; }
    if (b1 > b2) { uint32_t t = b1; b1 = b2; b2 = t; }
    if (b0 > b1) { uint32_t t = b0; b0 = b1; b1 = t; }

    uint64_t n_octs = state->dim >> 3;
    int  threads = 256;
    uint64_t blocks_u = (n_octs + threads - 1) / threads;
    if (blocks_u > (uint64_t)2147483647ULL) blocks_u = 2147483647ULL;
    int blocks = (int)blocks_u;
    if (blocks < 1) blocks = 1;
    k_apply_fredkin<<<blocks, threads, 0, state->stream>>>(
        state->amps, state->dim, b0, b1, b2,
        (uint64_t)1 << control, (uint64_t)1 << t1, (uint64_t)1 << t2);
    CUDA_TRY(cudaGetLastError());
    return MOONLAB_CUDA_OK;
}
