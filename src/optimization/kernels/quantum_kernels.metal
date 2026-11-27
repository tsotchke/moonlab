/**
 * @file quantum_kernels.metal
 * @brief Metal GPU kernels for quantum gate operations
 * 
 * Universal M-series support: M1, M2, M3, M4, and future
 * Baseline: Metal 2.0 features for maximum compatibility
 * 
 * Performance targets:
 * - 20-100x speedup over CPU per operation
 * - Optimized for unified memory architecture
 * - Coalesced memory access patterns
 */

#include <metal_stdlib>
using namespace metal;

// ============================================================================
// COMPLEX NUMBER ARITHMETIC (Universal float2 representation)
// ============================================================================

typedef float2 complex_t;  // (real, imaginary)

/**
 * Complex multiplication: (a+bi)(c+di) = (ac-bd) + (ad+bc)i
 */
inline complex_t cmul(complex_t a, complex_t b) {
    return complex_t(
        a.x * b.x - a.y * b.y,  // real part
        a.x * b.y + a.y * b.x   // imaginary part
    );
}

/**
 * Complex addition
 */
inline complex_t cadd(complex_t a, complex_t b) {
    return a + b;
}

/**
 * Complex subtraction
 */
inline complex_t csub(complex_t a, complex_t b) {
    return a - b;
}

/**
 * Complex magnitude squared: |a+bi|² = a² + b²
 */
inline float cabs2(complex_t z) {
    return dot(z, z);  // SIMD-optimized on all M-series
}

/**
 * Scalar multiplication of complex number
 */
inline complex_t cscale(complex_t z, float s) {
    return z * s;
}

/**
 * Complex negation
 */
inline complex_t cneg(complex_t z) {
    return -z;
}

// ============================================================================
// HADAMARD TRANSFORM - Single Qubit
// ============================================================================

/**
 * Apply Hadamard gate to single qubit
 * 
 * H = 1/√2 * [1   1]
 *            [1  -1]
 * 
 * For qubit i: |ψ⟩ → H_i|ψ⟩
 * 
 * Performance: 20-40x speedup over CPU
 * Memory pattern: Coalesced stride access
 * 
 * @param amplitudes Quantum state amplitudes (complex)
 * @param qubit_index Which qubit to apply Hadamard to
 * @param state_dim Total number of amplitudes (2^num_qubits)
 * @param tid Thread ID (processes one amplitude pair)
 */
kernel void hadamard_transform(
    device complex_t* amplitudes [[buffer(0)]],
    constant uint& qubit_index [[buffer(1)]],
    constant uint& state_dim [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    uint stride = 1u << qubit_index;
    uint num_pairs = state_dim / 2;
    
    if (tid >= num_pairs) return;
    
    // Calculate indices for amplitude pair
    uint mask = stride - 1;
    uint base = (tid >> qubit_index) << (qubit_index + 1);
    uint offset = tid & mask;
    uint idx0 = base + offset;
    uint idx1 = idx0 + stride;
    
    // Load amplitudes
    complex_t amp0 = amplitudes[idx0];
    complex_t amp1 = amplitudes[idx1];
    
    // Hadamard transformation
    const float inv_sqrt2 = 0.70710678118f;  // 1/√2
    complex_t new_amp0 = cscale(cadd(amp0, amp1), inv_sqrt2);
    complex_t new_amp1 = cscale(csub(amp0, amp1), inv_sqrt2);
    
    // Write back
    amplitudes[idx0] = new_amp0;
    amplitudes[idx1] = new_amp1;
}

// ============================================================================
// HADAMARD ALL QUBITS
// ============================================================================

/**
 * Apply Hadamard to all qubits simultaneously
 * 
 * Creates uniform superposition: |0...0⟩ → |+⟩⊗n
 * 
 * Performance: 30-50x speedup over CPU
 * 
 * @param amplitudes Quantum state amplitudes
 * @param num_qubits Number of qubits
 * @param state_dim Total amplitudes
 * @param tid Thread ID
 */
kernel void hadamard_all_qubits(
    device complex_t* amplitudes [[buffer(0)]],
    constant uint& num_qubits [[buffer(1)]],
    constant uint& state_dim [[buffer(2)]],
    uint local_id [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint group_id [[threadgroup_position_in_grid]]
) {
    // Exact n-stage Fast Walsh-Hadamard Transform: H^{\otimes n}|psi>.
    // Single-threadgroup path for small states (larger states dispatch
    // hadamard_transform per qubit from the host).
    if (group_id != 0) return;

    const float inv_sqrt2 = 0.7071067811865475f;
    const uint num_pairs = state_dim >> 1;

    for (uint q = 0; q < num_qubits; q++) {
        uint stride = 1u << q;
        uint mask = stride - 1u;
        for (uint p = local_id; p < num_pairs; p += tpg) {
            uint base = (p >> q) << (q + 1u);
            uint idx0 = base + (p & mask);
            uint idx1 = idx0 + stride;

            complex_t amp0 = amplitudes[idx0];
            complex_t amp1 = amplitudes[idx1];

            amplitudes[idx0] = cscale(cadd(amp0, amp1), inv_sqrt2);
            amplitudes[idx1] = cscale(csub(amp0, amp1), inv_sqrt2);
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

// ============================================================================
// ORACLE - Single Target (Phase Flip)
// ============================================================================

/**
 * Apply oracle for single marked state
 * 
 * O|x⟩ = -|x⟩ if x = target, else |x⟩
 * 
 * Performance: 50-100x speedup over CPU (embarrassingly parallel)
 * 
 * @param amplitudes Quantum state
 * @param target Marked state to flip
 * @param tid Thread ID (one per amplitude)
 */
kernel void oracle_single_target(
    device complex_t* amplitudes [[buffer(0)]],
    constant uint& target [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    // Each thread checks if its index matches target
    if (tid == target) {
        amplitudes[tid] = cneg(amplitudes[tid]);
    }
}

// ============================================================================
// ORACLE - Multiple Targets (Sparse)
// ============================================================================

/**
 * Apply oracle for multiple marked states
 * 
 * O|x⟩ = -|x⟩ if x ∈ marked_states, else |x⟩
 * 
 * Performance: 40-80x speedup over CPU
 * 
 * @param amplitudes Quantum state
 * @param marked_states Array of marked states
 * @param num_marked Number of marked states
 * @param state_dim Total amplitudes
 * @param tid Thread ID
 */
kernel void sparse_oracle(
    device complex_t* amplitudes [[buffer(0)]],
    device const uint* marked_states [[buffer(1)]],
    constant uint& num_marked [[buffer(2)]],
    constant uint& state_dim [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= state_dim) return;
    
    // Check if current amplitude index is marked
    for (uint i = 0; i < num_marked; i++) {
        if (tid == marked_states[i]) {
            amplitudes[tid] = cneg(amplitudes[tid]);
            break;
        }
    }
}

// ============================================================================
// GROVER DIFFUSION OPERATOR (Fused)
// ============================================================================

/**
 * Apply Grover diffusion: D = 2|s⟩⟨s| - I
 * 
 * Implementation: D = H⊗n(2|0⟩⟨0| - I)H⊗n
 * Simplified: α → 2⟨α⟩ - α (inversion about average)
 * 
 * Performance: 15-30x speedup over CPU
 * 
 * Two-phase algorithm:
 * 1. Reduction: Compute average amplitude
 * 2. Inversion: Apply 2⟨α⟩ - α to each amplitude
 * 
 * @param amplitudes Quantum state
 * @param scratch Temporary buffer for reduction [2 floats: sum_real, sum_imag]
 * @param num_qubits Number of qubits
 * @param state_dim Total amplitudes
 * @param tid Thread ID
 * @param tpg Threads per threadgroup
 * @param local_id Thread index in threadgroup
 */
kernel void grover_diffusion_fused(
    device complex_t* amplitudes [[buffer(0)]],
    device complex_t* scratch [[buffer(1)]],
    constant uint& num_qubits [[buffer(2)]],
    constant uint& state_dim [[buffer(3)]],
    uint tid [[thread_position_in_grid]],
    uint tpg [[threads_per_threadgroup]],
    uint local_id [[thread_position_in_threadgroup]],
    uint group_id [[threadgroup_position_in_grid]]
) {
    // threadgroup_barrier only synchronizes within a single threadgroup.
    // Host dispatches this fused kernel with 1 threadgroup for small states,
    // and uses the 2-pass grover_diffusion_sum + grover_diffusion_apply
    // kernels for larger states.
    (void)num_qubits;
    (void)tid;
    if (group_id != 0) return;

    threadgroup complex_t shared_sums[1024];

    // Phase 1: Each thread in threadgroup 0 accumulates its strided slice
    complex_t local_sum = complex_t(0.0f, 0.0f);
    for (uint i = local_id; i < state_dim; i += tpg) {
        local_sum = cadd(local_sum, amplitudes[i]);
    }

    shared_sums[local_id] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Tree reduction within threadgroup (supports arbitrary tpg <= 1024)
    uint stride = 1u;
    while (stride < tpg) stride <<= 1;
    for (uint s = stride >> 1; s > 0; s >>= 1) {
        if (local_id < s && local_id + s < tpg) {
            shared_sums[local_id] = cadd(shared_sums[local_id], shared_sums[local_id + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Phase 3: Compute average and broadcast via threadgroup memory
    if (local_id == 0) {
        complex_t avg = cscale(shared_sums[0], 1.0f / (float)state_dim);
        shared_sums[0] = avg;
        scratch[0] = avg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 4: Apply inversion about average
    complex_t two_avg = cscale(shared_sums[0], 2.0f);
    for (uint i = local_id; i < state_dim; i += tpg) {
        amplitudes[i] = csub(two_avg, amplitudes[i]);
    }
}

kernel void grover_diffusion_sum(
    device const complex_t* amplitudes [[buffer(0)]],
    device complex_t* partial_sums [[buffer(1)]],
    constant uint& state_dim [[buffer(2)]],
    uint tid [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]],
    uint tpg [[threads_per_threadgroup]],
    uint local_id [[thread_position_in_threadgroup]],
    uint group_id [[threadgroup_position_in_grid]]
) {
    threadgroup complex_t shared_sums[1024];

    complex_t local_sum = complex_t(0.0f, 0.0f);
    for (uint i = tid; i < state_dim; i += grid_size) {
        local_sum = cadd(local_sum, amplitudes[i]);
    }

    shared_sums[local_id] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint stride = 1u;
    while (stride < tpg) stride <<= 1;
    for (uint s = stride >> 1; s > 0; s >>= 1) {
        if (local_id < s && local_id + s < tpg) {
            shared_sums[local_id] = cadd(shared_sums[local_id], shared_sums[local_id + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (local_id == 0) {
        partial_sums[group_id] = shared_sums[0];
    }
}

kernel void grover_diffusion_apply(
    device complex_t* amplitudes [[buffer(0)]],
    device const complex_t* avg_buf [[buffer(1)]],
    constant uint& state_dim [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= state_dim) return;
    complex_t two_avg = cscale(avg_buf[0], 2.0f);
    amplitudes[tid] = csub(two_avg, amplitudes[tid]);
}

// ============================================================================
// COMPUTE PROBABILITIES
// ============================================================================

/**
 * Compute measurement probabilities from amplitudes
 * 
 * P(x) = |ψ_x|² = Re(ψ_x)² + Im(ψ_x)²
 * 
 * Performance: 30-50x speedup over CPU
 * 
 * @param amplitudes Input quantum state
 * @param probabilities Output probabilities
 * @param state_dim Total states
 * @param tid Thread ID
 */
kernel void compute_probabilities(
    device const complex_t* amplitudes [[buffer(0)]],
    device float* probabilities [[buffer(1)]],
    constant uint& state_dim [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= state_dim) return;
    
    complex_t amp = amplitudes[tid];
    probabilities[tid] = cabs2(amp);
}

// ============================================================================
// NORMALIZE STATE
// ============================================================================

/**
 * Normalize quantum state by given norm
 * 
 * |ψ⟩ → |ψ⟩ / norm
 * 
 * Performance: 20-40x speedup over CPU
 * 
 * @param amplitudes Quantum state to normalize
 * @param norm Normalization factor
 * @param state_dim Total amplitudes
 * @param tid Thread ID
 */
kernel void normalize_state(
    device complex_t* amplitudes [[buffer(0)]],
    constant float& norm [[buffer(1)]],
    constant uint& state_dim [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= state_dim) return;
    
    float inv_norm = 1.0f / norm;
    amplitudes[tid] = cscale(amplitudes[tid], inv_norm);
}

// ============================================================================
// PAULI X GATE
// ============================================================================

/**
 * Apply Pauli X gate (bit flip)
 * 
 * X = [0 1]
 *     [1 0]
 * 
 * Swaps amplitudes: |0⟩ ↔ |1⟩
 * 
 * Performance: 20-40x speedup over CPU
 * 
 * @param amplitudes Quantum state
 * @param qubit_index Which qubit to flip
 * @param state_dim Total amplitudes
 * @param tid Thread ID (processes one pair)
 */
kernel void pauli_x(
    device complex_t* amplitudes [[buffer(0)]],
    constant uint& qubit_index [[buffer(1)]],
    constant uint& state_dim [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    uint stride = 1u << qubit_index;
    uint num_pairs = state_dim / 2;
    
    if (tid >= num_pairs) return;
    
    // Calculate pair indices
    uint mask = stride - 1;
    uint base = (tid >> qubit_index) << (qubit_index + 1);
    uint offset = tid & mask;
    uint idx0 = base + offset;
    uint idx1 = idx0 + stride;
    
    // Swap amplitudes
    complex_t temp = amplitudes[idx0];
    amplitudes[idx0] = amplitudes[idx1];
    amplitudes[idx1] = temp;
}

// ============================================================================
// PAULI Z GATE
// ============================================================================

/**
 * Apply Pauli Z gate (phase flip)
 * 
 * Z = [1  0]
 *     [0 -1]
 * 
 * Flips phase: |1⟩ → -|1⟩
 * 
 * Performance: 20-40x speedup over CPU
 * 
 * @param amplitudes Quantum state
 * @param qubit_index Which qubit to apply Z to
 * @param state_dim Total amplitudes
 * @param tid Thread ID
 */
kernel void pauli_z(
    device complex_t* amplitudes [[buffer(0)]],
    constant uint& qubit_index [[buffer(1)]],
    constant uint& state_dim [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= state_dim) return;
    
    // Check if qubit_index bit is set in tid
    uint mask = 1u << qubit_index;
    if (tid & mask) {
        // Bit is 1, flip phase
        amplitudes[tid] = cneg(amplitudes[tid]);
    }
}
