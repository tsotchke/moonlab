/**
 * WASM Memory Management
 *
 * Handles allocation, deallocation, and data transfer between
 * JavaScript and WebAssembly linear memory.
 */

import type { Complex } from './complex';

/**
 * Memory manager for WASM allocations
 */
export class WasmMemory {
  private module: MoonlabModule;
  private allocations: Map<number, { size: number; type: string }> = new Map();

  constructor(module: MoonlabModule) {
    this.module = module;
  }

  /**
   * Allocate raw bytes
   */
  alloc(bytes: number): number {
    const ptr = this.module._malloc(bytes);
    if (ptr === 0) {
      throw new Error(`WASM memory allocation failed: ${bytes} bytes`);
    }
    this.allocations.set(ptr, { size: bytes, type: 'raw' });
    return ptr;
  }

  /**
   * Allocate memory for complex array (interleaved real/imag)
   * Each complex number is 16 bytes (2 × Float64)
   */
  allocComplexArray(length: number): number {
    const bytes = length * 16;
    const ptr = this.alloc(bytes);
    this.allocations.set(ptr, { size: bytes, type: 'complex[]' });
    return ptr;
  }

  /**
   * Allocate memory for Float64 array
   */
  allocFloat64Array(length: number): number {
    const bytes = length * 8;
    const ptr = this.alloc(bytes);
    this.allocations.set(ptr, { size: bytes, type: 'f64[]' });
    return ptr;
  }

  /**
   * Allocate memory for Int32 array
   */
  allocInt32Array(length: number): number {
    const bytes = length * 4;
    const ptr = this.alloc(bytes);
    this.allocations.set(ptr, { size: bytes, type: 'i32[]' });
    return ptr;
  }

  /**
   * Free allocated memory
   */
  free(ptr: number): void {
    if (this.allocations.has(ptr)) {
      this.module._free(ptr);
      this.allocations.delete(ptr);
    }
  }

  /**
   * Free all tracked allocations
   */
  freeAll(): void {
    for (const ptr of this.allocations.keys()) {
      this.module._free(ptr);
    }
    this.allocations.clear();
  }

  /**
   * Get allocation info for debugging
   */
  getAllocations(): Map<number, { size: number; type: string }> {
    return new Map(this.allocations);
  }

  /**
   * Read complex array from WASM memory
   */
  readComplexArray(ptr: number, length: number): Complex[] {
    const result: Complex[] = [];
    const heap = this.module.HEAPF64;
    const offset = ptr / 8;

    for (let i = 0; i < length; i++) {
      result.push({
        real: heap[offset + i * 2],
        imag: heap[offset + i * 2 + 1],
      });
    }
    return result;
  }

  /**
   * Write complex array to WASM memory
   */
  writeComplexArray(ptr: number, data: Complex[]): void {
    const heap = this.module.HEAPF64;
    const offset = ptr / 8;

    for (let i = 0; i < data.length; i++) {
      heap[offset + i * 2] = data[i].real;
      heap[offset + i * 2 + 1] = data[i].imag;
    }
  }

  /**
   * Read Float64 array from WASM memory (returns a copy)
   */
  readFloat64Array(ptr: number, length: number): Float64Array {
    const offset = ptr / 8;
    return new Float64Array(this.module.HEAPF64.buffer, offset * 8, length).slice();
  }

  /**
   * Write Float64 array to WASM memory
   */
  writeFloat64Array(ptr: number, data: Float64Array | number[]): void {
    const heap = this.module.HEAPF64;
    const offset = ptr / 8;

    for (let i = 0; i < data.length; i++) {
      heap[offset + i] = data[i];
    }
  }

  /**
   * Read Int32 array from WASM memory
   */
  readInt32Array(ptr: number, length: number): Int32Array {
    const offset = ptr / 4;
    return new Int32Array(this.module.HEAP32.buffer, offset * 4, length).slice();
  }

  /**
   * Write Int32 array to WASM memory
   */
  writeInt32Array(ptr: number, data: Int32Array | number[]): void {
    const heap = this.module.HEAP32;
    const offset = ptr / 4;

    for (let i = 0; i < data.length; i++) {
      heap[offset + i] = data[i];
    }
  }

  /**
   * Read a single Float64 value
   */
  readFloat64(ptr: number): number {
    return this.module.HEAPF64[ptr / 8];
  }

  /**
   * Write a single Float64 value
   */
  writeFloat64(ptr: number, value: number): void {
    this.module.HEAPF64[ptr / 8] = value;
  }

  /**
   * Read a single Int32 value
   */
  readInt32(ptr: number): number {
    return this.module.HEAP32[ptr / 4];
  }

  /**
   * Write a single Int32 value
   */
  writeInt32(ptr: number, value: number): void {
    this.module.HEAP32[ptr / 4] = value;
  }

  /**
   * Read a pointer value (depends on pointer size)
   */
  readPointer(ptr: number): number {
    // Assuming 32-bit pointers in WASM
    return this.module.HEAP32[ptr / 4];
  }

  /**
   * Copy bytes within WASM memory
   */
  copy(dest: number, src: number, bytes: number): void {
    const destArr = new Uint8Array(this.module.HEAP8.buffer, dest, bytes);
    const srcArr = new Uint8Array(this.module.HEAP8.buffer, src, bytes);
    destArr.set(srcArr);
  }

  /**
   * Zero out memory region
   */
  zero(ptr: number, bytes: number): void {
    const arr = new Uint8Array(this.module.HEAP8.buffer, ptr, bytes);
    arr.fill(0);
  }

  /**
   * Allocate memory for Uint8 array
   */
  allocUint8Array(length: number): number {
    const bytes = Math.max(1, length);
    const ptr = this.alloc(bytes);
    this.allocations.set(ptr, { size: bytes, type: 'u8[]' });
    return ptr;
  }

  /**
   * Allocate memory for Uint32 array
   */
  allocUint32Array(length: number): number {
    const bytes = Math.max(4, length * 4);
    const ptr = this.alloc(bytes);
    this.allocations.set(ptr, { size: bytes, type: 'u32[]' });
    return ptr;
  }

  /**
   * Allocate memory for BigUint64 array (8 bytes per element)
   */
  allocBigUint64Array(length: number): number {
    const bytes = Math.max(8, length * 8);
    const ptr = this.alloc(bytes);
    this.allocations.set(ptr, { size: bytes, type: 'u64[]' });
    return ptr;
  }

  /**
   * Write a NUL-terminated UTF-8 C string to WASM memory (caller frees ptr)
   */
  writeCString(str: string): number {
    const encoded = new TextEncoder().encode(str);
    const ptr = this.alloc(encoded.length + 1);
    this.allocations.set(ptr, { size: encoded.length + 1, type: 'cstr' });
    this.module.HEAPU8.set(encoded, ptr);
    this.module.HEAPU8[ptr + encoded.length] = 0;
    return ptr;
  }

  /**
   * Read a NUL-terminated UTF-8 C string from WASM memory
   */
  readCString(ptr: number, maxBytes?: number): string {
    if (ptr === 0) return '';
    if (typeof this.module.UTF8ToString === 'function') {
      return this.module.UTF8ToString(ptr, maxBytes);
    }
    const heap = this.module.HEAPU8;
    let end = ptr;
    const limit = maxBytes !== undefined ? ptr + maxBytes : heap.length;
    while (end < limit && heap[end] !== 0) end++;
    return new TextDecoder().decode(heap.slice(ptr, end));
  }

  /**
   * Read BigUint64Array from WASM memory (returns a copy; safe with SharedArrayBuffer)
   */
  readBigUint64Array(ptr: number, length: number): BigUint64Array {
    const out = new BigUint64Array(length);
    const view = new DataView(this.module.HEAPU8.buffer);
    for (let i = 0; i < length; i++) {
      out[i] = view.getBigUint64(ptr + i * 8, true);
    }
    return out;
  }

  /**
   * Write BigUint64Array to WASM memory (safe with SharedArrayBuffer)
   */
  writeBigUint64Array(ptr: number, data: BigUint64Array | bigint[]): void {
    const view = new DataView(this.module.HEAPU8.buffer);
    for (let i = 0; i < data.length; i++) {
      view.setBigUint64(ptr + i * 8, data[i], true);
    }
  }
}

/**
 * WASM Module type definition
 */
export interface MoonlabModule {
  // Memory
  HEAP8: Int8Array;
  HEAPU8: Uint8Array;
  HEAP16: Int16Array;
  HEAPU16: Uint16Array;
  HEAP32: Int32Array;
  HEAPU32: Uint32Array;
  HEAPF32: Float32Array;
  HEAPF64: Float64Array;
  HEAP64?: BigInt64Array;
  HEAPU64?: BigUint64Array;

  // Emscripten runtime helpers
  lengthBytesUTF8?: (str: string) => number;
  stringToUTF8?: (str: string, outPtr: number, maxBytesToWrite: number) => void;
  UTF8ToString?: (ptr: number, maxBytesToRead?: number) => string;
  addFunction?: (fn: (...args: any[]) => any, sig: string) => number;
  removeFunction?: (ptr: number) => void;
  PThread?: {
    terminateAllThreads?: () => void;
  };

  // Memory management
  _malloc(size: number): number;
  _free(ptr: number): void;

  // State management
  _quantum_state_init(statePtr: number, numQubits: number): number;
  _quantum_state_free(statePtr: number): void;
  _quantum_state_reset(statePtr: number): void;
  _quantum_state_clone(destPtr: number, srcPtr: number): number;
  _quantum_state_normalize(statePtr: number): number;
  _quantum_state_get_probability(statePtr: number, basisState: number): number;
  _quantum_state_entropy(statePtr: number): number;
  _quantum_state_purity(statePtr: number): number;
  _quantum_state_fidelity(state1Ptr: number, state2Ptr: number): number;

  // Single-qubit gates
  _gate_hadamard(statePtr: number, qubit: number): number;
  _gate_pauli_x(statePtr: number, qubit: number): number;
  _gate_pauli_y(statePtr: number, qubit: number): number;
  _gate_pauli_z(statePtr: number, qubit: number): number;
  _gate_s(statePtr: number, qubit: number): number;
  _gate_s_dagger(statePtr: number, qubit: number): number;
  _gate_t(statePtr: number, qubit: number): number;
  _gate_t_dagger(statePtr: number, qubit: number): number;
  _gate_rx(statePtr: number, qubit: number, angle: number): number;
  _gate_ry(statePtr: number, qubit: number, angle: number): number;
  _gate_rz(statePtr: number, qubit: number, angle: number): number;
  _gate_phase(statePtr: number, qubit: number, angle: number): number;
  _gate_u3(
    statePtr: number,
    qubit: number,
    theta: number,
    phi: number,
    lambda: number
  ): number;

  // Two-qubit gates
  _gate_cnot(statePtr: number, control: number, target: number): number;
  _gate_cz(statePtr: number, control: number, target: number): number;
  _gate_cy(statePtr: number, control: number, target: number): number;
  _gate_swap(statePtr: number, qubit1: number, qubit2: number): number;
  _gate_cphase(
    statePtr: number,
    control: number,
    target: number,
    angle: number
  ): number;
  _gate_crx(
    statePtr: number,
    control: number,
    target: number,
    angle: number
  ): number;
  _gate_cry(
    statePtr: number,
    control: number,
    target: number,
    angle: number
  ): number;
  _gate_crz(
    statePtr: number,
    control: number,
    target: number,
    angle: number
  ): number;

  // Multi-qubit gates
  _gate_toffoli(
    statePtr: number,
    control1: number,
    control2: number,
    target: number
  ): number;
  _gate_fredkin(
    statePtr: number,
    control: number,
    target1: number,
    target2: number
  ): number;
  _gate_qft(statePtr: number, qubitsPtr: number, numQubits: number): number;
  _gate_iqft(statePtr: number, qubitsPtr: number, numQubits: number): number;

  // Measurement
  _measurement_probability_one(statePtr: number, qubit: number): number;
  _measurement_probability_zero(statePtr: number, qubit: number): number;
  _measurement_all_probabilities(statePtr: number, probsPtr: number): void;
  _measurement_probability_distribution(statePtr: number, distPtr: number): void;
  _measurement_single_qubit(
    statePtr: number,
    qubit: number,
    randomValue: number
  ): number;
  _measurement_all_qubits(statePtr: number, randomValue: number): number | bigint;
  _measurement_expectation_z(statePtr: number, qubit: number): number;
  _measurement_expectation_x(statePtr: number, qubit: number): number;
  _measurement_expectation_y(statePtr: number, qubit: number): number;
  _measurement_correlation_zz(
    statePtr: number,
    qubit1: number,
    qubit2: number
  ): number;

  // Grover
  _grover_search(statePtr: number, configPtr: number, entropyPtr: number): number;
  _grover_optimal_iterations(numQubits: number): number;
  _grover_oracle(statePtr: number, markedState: number): number;
  _grover_diffusion(statePtr: number): number;
  _grover_iteration(statePtr: number, markedState: number): number;

  // Bell states
  _create_bell_state(
    statePtr: number,
    qubit1: number,
    qubit2: number,
    type: number
  ): number;
  _create_bell_state_phi_plus(
    statePtr: number,
    qubit1: number,
    qubit2: number
  ): number;
  _create_bell_state_phi_minus(
    statePtr: number,
    qubit1: number,
    qubit2: number
  ): number;
  _create_bell_state_psi_plus(
    statePtr: number,
    qubit1: number,
    qubit2: number
  ): number;
  _create_bell_state_psi_minus(
    statePtr: number,
    qubit1: number,
    qubit2: number
  ): number;

  // Tensor Network (MPS) core
  _tn_mps_create_zero(numQubits: number, configPtr: number): number;
  _tn_mps_create_basis(numQubits: number, basisState: number, configPtr: number): number;
  _tn_mps_copy(statePtr: number): number;
  _tn_mps_free(statePtr: number): void;
  _tn_mps_num_qubits(statePtr: number): number;
  _tn_mps_to_statevector(statePtr: number, amplitudesPtr: number): number;
  _tn_mps_amplitude(statePtr: number, basisState: number): number;
  _tn_mps_amplitudes(
    statePtr: number,
    basisStatesPtr: number,
    numStates: number,
    amplitudesPtr: number
  ): number;
  _tn_mps_normalize(statePtr: number): number;
  _tn_mps_left_canonicalize(statePtr: number): number;
  _tn_mps_right_canonicalize(statePtr: number): number;
  _tn_mps_mixed_canonicalize(statePtr: number, center: number): number;
  _tn_mps_move_center(statePtr: number, direction: number): number;
  _tn_mps_truncate(statePtr: number, maxBond: number, cutoff: number): number;
  _tn_mps_truncate_bond(statePtr: number, bond: number, maxBond: number, cutoff: number): number;
  _tn_mps_grow_bond(statePtr: number, bond: number, newDim: number): number;
  _tn_mps_fidelity(state1Ptr: number, state2Ptr: number): number;
  _tn_mps_overlap(state1Ptr: number, state2Ptr: number): number;

  // Tensor Network gates
  _tn_apply_x(statePtr: number, qubit: number): number;
  _tn_apply_y(statePtr: number, qubit: number): number;
  _tn_apply_z(statePtr: number, qubit: number): number;
  _tn_apply_h(statePtr: number, qubit: number): number;
  _tn_apply_s(statePtr: number, qubit: number): number;
  _tn_apply_t(statePtr: number, qubit: number): number;
  _tn_apply_rx(statePtr: number, qubit: number, theta: number): number;
  _tn_apply_ry(statePtr: number, qubit: number, theta: number): number;
  _tn_apply_rz(statePtr: number, qubit: number, theta: number): number;
  _tn_apply_cnot(statePtr: number, control: number, target: number): number;
  _tn_apply_cz(statePtr: number, control: number, target: number): number;
  _tn_apply_swap(statePtr: number, qubit1: number, qubit2: number): number;
  _tn_apply_rzz(statePtr: number, qubit1: number, qubit2: number, theta: number): number;
  _tn_apply_toffoli(
    statePtr: number,
    control1: number,
    control2: number,
    target: number
  ): number;

  // Tensor Network measurement
  _tn_measure_probability(
    statePtr: number,
    qubit: number,
    prob0Ptr: number,
    prob1Ptr: number
  ): number;
  _tn_measure_bitstring_probability(statePtr: number, bitstring: number): number;
  _tn_sample_auto(
    statePtr: number,
    numSamples: number,
    samplesPtr: number,
    seed: number,
    statsPtr: number
  ): number;

  // Tensor Network GPU backend introspection
  _tensor_gpu_available?(): number;
  _tensor_gpu_get_context?(): number;
  _tensor_gpu_backend_type?(ctxPtr: number): number;
  _tensor_gpu_webgpu_available?(): number;

  // Unified GPU backend (WASM WebGPU path)
  _gpu_compute_init?(preferred: number): number;
  _gpu_compute_free?(ctxPtr: number): void;
  _gpu_is_available?(): number;
  _gpu_get_backend_type?(ctxPtr: number): number;
  _gpu_is_native_accelerated?(ctxPtr: number): number;
  _gpu_buffer_create?(ctxPtr: number, size: number): number;
  _gpu_buffer_create_from_data?(ctxPtr: number, dataPtr: number, size: number): number;
  _gpu_buffer_write?(bufferPtr: number, dataPtr: number, size: number, offset: number): number;
  _gpu_buffer_read?(bufferPtr: number, dataPtr: number, size: number, offset: number): number;
  _gpu_buffer_free?(bufferPtr: number): void;
  _gpu_hadamard?(ctxPtr: number, bufferPtr: number, qubit: number, stateDim: bigint): number;
  _gpu_hadamard_all?(ctxPtr: number, bufferPtr: number, numQubits: number, stateDim: bigint): number;
  _gpu_pauli_x?(ctxPtr: number, bufferPtr: number, qubit: number, stateDim: bigint): number;
  _gpu_pauli_z?(ctxPtr: number, bufferPtr: number, qubit: number, stateDim: bigint): number;
  _gpu_phase?(ctxPtr: number, bufferPtr: number, qubit: number, theta: number, stateDim: bigint): number;
  _gpu_cnot?(ctxPtr: number, bufferPtr: number, control: number, target: number, stateDim: bigint): number;
  _gpu_rz?(ctxPtr: number, bufferPtr: number, qubit: number, theta: number, stateDim: bigint): number;
  _gpu_cz?(ctxPtr: number, bufferPtr: number, control: number, target: number, stateDim: bigint): number;
  _gpu_swap?(ctxPtr: number, bufferPtr: number, qubitA: number, qubitB: number, stateDim: bigint): number;
  _gpu_hadamard_u32?(ctxPtr: number, bufferPtr: number, qubit: number, stateDim: number): number;
  _gpu_hadamard_all_u32?(ctxPtr: number, bufferPtr: number, numQubits: number, stateDim: number): number;
  _gpu_pauli_x_u32?(ctxPtr: number, bufferPtr: number, qubit: number, stateDim: number): number;
  _gpu_pauli_z_u32?(ctxPtr: number, bufferPtr: number, qubit: number, stateDim: number): number;
  _gpu_phase_u32?(ctxPtr: number, bufferPtr: number, qubit: number, theta: number, stateDim: number): number;
  _gpu_cnot_u32?(ctxPtr: number, bufferPtr: number, control: number, target: number, stateDim: number): number;
  _gpu_rz_u32?(ctxPtr: number, bufferPtr: number, qubit: number, theta: number, stateDim: number): number;
  _gpu_cz_u32?(ctxPtr: number, bufferPtr: number, control: number, target: number, stateDim: number): number;
  _gpu_swap_u32?(ctxPtr: number, bufferPtr: number, qubitA: number, qubitB: number, stateDim: number): number;
  _gpu_compute_probabilities?(
    ctxPtr: number,
    amplitudesBufferPtr: number,
    probabilitiesBufferPtr: number,
    stateDim: bigint
  ): number;
  _gpu_compute_probabilities_u32?(
    ctxPtr: number,
    amplitudesBufferPtr: number,
    probabilitiesBufferPtr: number,
    stateDim: number
  ): number;
  _gpu_normalize?(ctxPtr: number, bufferPtr: number, norm: number, stateDim: bigint): number;
  _gpu_normalize_u32?(ctxPtr: number, bufferPtr: number, norm: number, stateDim: number): number;
  _gpu_sum_squared_magnitudes?(
    ctxPtr: number,
    bufferPtr: number,
    stateDim: bigint,
    resultPtr: number
  ): number;
  _gpu_sum_squared_magnitudes_u32?(
    ctxPtr: number,
    bufferPtr: number,
    stateDim: number,
    resultPtr: number
  ): number;

  // DMRG convenience
  _dmrg_tfim_ground_state(
    numSites: number,
    g: number,
    configPtr: number,
    resultOutPtr: number
  ): number;
  _dmrg_compute_energy(statePtr: number, mpoPtr: number): number;
  _dmrg_energy_variance(statePtr: number, mpoPtr: number): number;
  _dmrg_result_free(resultPtr: number): void;

  // Ready promise
  ready: Promise<MoonlabModule>;

  // Helpers from post.js
  getSecureRandom(): number;
  getSecureRandomBytes(count: number): Uint8Array;
  readComplexArray(ptr: number, length: number): Complex[];
  writeComplexArray(ptr: number, data: Complex[]): void;
  readFloat64Array(ptr: number, length: number): Float64Array;
  allocComplexArray(length: number): number;
  allocFloat64Array(length: number): number;

  // Version
  version: { core: string; wasm: boolean };
}
