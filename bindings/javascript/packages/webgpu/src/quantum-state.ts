/**
 * WebGPUQuantumState: Persistent GPU-Resident Statevector with Batched Command Encoding
 * and 512-byte-aligned Uniform Ring Buffer.
 */

import { ScratchBufferManager, UniformRingBuffer, type UniformSlot } from './buffer-pool';
import { createWebGPUDevice } from './device';
import {
  bytesPerAmplitude,
  normalizeAmplitudeInput,
  packAmplitudes,
  toComplexArray,
  unpackAmplitudes,
  writeDF64Complex,
  writeDF64Scalar,
  writeF32Complex,
  writeMatrixComplex,
} from './df64';
import {
  computeDispatchGrid,
  computeWorkgroupGrid,
  PipelineCache,
  type KernelEntryPoint,
} from './pipelines';
import type {
  AmplitudeInput,
  Complex,
  DispatchGrid,
  PrecisionMode,
  QuantumStateStats,
  ShotSampleResult,
  WebGPUDeviceContext,
  WebGPUQuantumStateOptions,
} from './types';

interface QueuedDispatch {
  entryPoint: KernelEntryPoint;
  slotByteOffset: number;
  grid: DispatchGrid;
  extraStateB?: GPUBuffer;
}

interface OwnedContextRef {
  refCount: number;
}

const INV_SQRT2 = Math.SQRT1_2;

export class WebGPUQuantumState {
  readonly numQubits: number;
  readonly stateDim: number;
  readonly precision: PrecisionMode;
  readonly deviceContext: WebGPUDeviceContext;
  readonly device: GPUDevice;

  private readonly ownedContextRef: OwnedContextRef | null;
  private readonly pipelineCache: PipelineCache;
  private readonly stateBuffer: GPUBuffer;
  private readonly uniformRing: UniformRingBuffer;
  private readonly scratchManager: ScratchBufferManager;
  private readonly bindGroupStateOnly: GPUBindGroup;
  private bindGroupStateScratch: GPUBindGroup | null = null;
  private boundScratchRef: GPUBuffer | null = null;

  private readonly queuedDispatches: QueuedDispatch[] = [];
  private readonly scratchMat2Q = new Float64Array(8);
  private readonly scratchMatCPhase = new Float64Array(2);
  private disposed = false;

  private readonly _stats: QuantumStateStats = {
    commandEncoderSubmits: 0,
    readbackCount: 0,
    intermediateReadbacks: 0,
    queuedGateCount: 0,
    ringFlushes: 0,
    totalDispatches: 0,
  };

  private constructor(
    numQubits: number,
    precision: PrecisionMode,
    deviceContext: WebGPUDeviceContext,
    ownedContextRef: OwnedContextRef | null,
    uniformRingSlots: number
  ) {
    this.numQubits = numQubits;
    this.stateDim = 1 << numQubits;
    this.precision = precision;
    this.deviceContext = deviceContext;
    this.device = deviceContext.device;
    this.ownedContextRef = ownedContextRef;
    this.pipelineCache = PipelineCache.forDevice(this.device);

    const ampBytes = bytesPerAmplitude(precision);
    const stateByteSize = this.stateDim * ampBytes;
    const maxBinding = deviceContext.capabilities.maxStorageBufferBindingSize;
    if (stateByteSize > maxBinding) {
      throw new RangeError(
        `State size (${stateByteSize} B for ${numQubits} qubits in ${precision}) exceeds device maxStorageBufferBindingSize (${maxBinding} B)`
      );
    }

    this.stateBuffer = this.device.createBuffer({
      label: `moonlab-state-q${numQubits}-${precision}`,
      size: stateByteSize,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    });

    this.uniformRing = new UniformRingBuffer(
      this.device,
      deviceContext.capabilities.minUniformBufferOffsetAlignment,
      uniformRingSlots,
      320
    );

    this.scratchManager = new ScratchBufferManager(this.device);

    this.bindGroupStateOnly = this.device.createBindGroup({
      label: 'moonlab-bg-state-only',
      layout: this.pipelineCache.getBindGroupLayout('stateOnly'),
      entries: [
        { binding: 0, resource: { buffer: this.stateBuffer } },
        {
          binding: 1,
          resource: {
            buffer: this.uniformRing.gpuBuffer,
            offset: 0,
            size: this.uniformRing.slotStride,
          },
        },
      ],
    });
  }

  static async create(
    numQubits: number,
    options: WebGPUQuantumStateOptions = {}
  ): Promise<WebGPUQuantumState> {
    if (!Number.isInteger(numQubits) || numQubits < 1 || numQubits > 30) {
      throw new RangeError(`numQubits must be an integer in [1, 30], got ${numQubits}`);
    }
    const precision: PrecisionMode = options.precision ?? 'df64';
    let deviceContext: WebGPUDeviceContext;
    let ownsContext = false;

    if (options.deviceContext) {
      deviceContext = options.deviceContext;
    } else if (options.device) {
      deviceContext = await createWebGPUDevice({ device: options.device });
      ownsContext = false;
    } else {
      deviceContext = await createWebGPUDevice();
      ownsContext = true;
    }

    const ownedRef: OwnedContextRef | null = ownsContext ? { refCount: 1 } : null;
    let state: WebGPUQuantumState;
    try {
      state = new WebGPUQuantumState(
        numQubits,
        precision,
        deviceContext,
        ownedRef,
        options.uniformRingSlots ?? 2048
      );
      state.reset();
      state.flush();
      return state;
    } catch (err) {
      if (ownsContext) {
        deviceContext.dispose();
      }
      throw err;
    }
  }

  static async fromAmplitudes(
    numQubits: number,
    amplitudes: AmplitudeInput,
    options: WebGPUQuantumStateOptions = {}
  ): Promise<WebGPUQuantumState> {
    const state = await WebGPUQuantumState.create(numQubits, options);
    try {
      state.upload(amplitudes);
      return state;
    } catch (err) {
      state.dispose();
      throw err;
    }
  }

  get isDisposed(): boolean {
    return this.disposed;
  }

  get stats(): Readonly<QuantumStateStats> {
    return { ...this._stats };
  }

  get gpuBuffer(): GPUBuffer {
    this.ensureNotDisposed();
    return this.stateBuffer;
  }

  get pendingQueueLength(): number {
    return this.queuedDispatches.length;
  }

  get uniformRingCapacity(): number {
    return this.uniformRing.slotCount;
  }

  private ensureNotDisposed(): void {
    if (this.disposed) {
      throw new Error('WebGPUQuantumState has been disposed');
    }
  }

  private checkQubit(qubit: number): void {
    if (!Number.isInteger(qubit) || qubit < 0 || qubit >= this.numQubits) {
      throw new RangeError(
        `Qubit index ${qubit} out of range [0, ${this.numQubits - 1}]`
      );
    }
  }

  private checkDistinctQubits(qubits: readonly number[]): void {
    const seen = new Set<number>();
    for (const q of qubits) {
      this.checkQubit(q);
      if (seen.has(q)) {
        throw new RangeError(`Duplicate qubit index ${q}`);
      }
      seen.add(q);
    }
  }

  private allocateUniformSlot(): UniformSlot {
    return this.uniformRing.allocateSlot(() => {
      this._stats.ringFlushes++;
      this.flush();
    });
  }

  private enqueueStateOnly(
    entryPoint: KernelEntryPoint,
    slot: UniformSlot,
    grid: DispatchGrid,
    isGate = true
  ): void {
    this.queuedDispatches.push({
      entryPoint,
      slotByteOffset: slot.byteOffset,
      grid,
    });
    if (isGate) {
      this._stats.queuedGateCount++;
    }
  }

  private getStateScratchBindGroup(scratchBuf: GPUBuffer): GPUBindGroup {
    if (this.bindGroupStateScratch && this.boundScratchRef === scratchBuf) {
      return this.bindGroupStateScratch;
    }
    this.boundScratchRef = scratchBuf;
    this.bindGroupStateScratch = this.device.createBindGroup({
      label: 'moonlab-bg-state-scratch',
      layout: this.pipelineCache.getBindGroupLayout('stateScratch'),
      entries: [
        { binding: 0, resource: { buffer: this.stateBuffer } },
        { binding: 1, resource: { buffer: scratchBuf } },
        {
          binding: 2,
          resource: {
            buffer: this.uniformRing.gpuBuffer,
            offset: 0,
            size: this.uniformRing.slotStride,
          },
        },
      ],
    });
    return this.bindGroupStateScratch;
  }

  private makeGrid(totalThreads: number, wgSize = 256): DispatchGrid {
    return computeDispatchGrid(
      totalThreads,
      wgSize,
      this.deviceContext.capabilities.maxComputeWorkgroupsPerDimension
    );
  }

  private writeRealParam(view: Float32Array, offset: number, val: number): void {
    if (this.precision === 'df64') {
      writeDF64Scalar(view, offset, val);
    } else {
      view[offset] = Math.fround(val);
    }
  }

  private writeComplexParam(
    view: Float32Array,
    offset: number,
    re: number,
    im: number
  ): void {
    writeMatrixComplex(view, offset, re, im, this.precision);
  }

  /**
   * Flush all queued compute dispatches onto a single GPUCommandEncoder submission.
   * Uses a single GPUComputePassEncoder across the batch (WebGPU guarantees per-dispatch
   * storage buffer synchronization within a compute pass) and caches the active pipeline
   * to avoid redundant encoder/pipeline switches.
   */
  flush(): this {
    this.ensureNotDisposed();
    if (this.queuedDispatches.length === 0) {
      return this;
    }

    this.uniformRing.uploadUsed();
    const encoder = this.device.createCommandEncoder({
      label: 'moonlab-batch-encoder',
    });

    const pass = encoder.beginComputePass({
      label: 'moonlab-batch-pass',
    });
    let lastPipeline: GPUComputePipeline | null = null;

    for (const op of this.queuedDispatches) {
      const pipeline = this.pipelineCache.getPipeline(
        op.entryPoint,
        this.precision
      );
      const layoutKind = this.pipelineCache.getBindLayoutKind(op.entryPoint);

      let bg: GPUBindGroup;
      if (layoutKind === 'stateOnly') {
        bg = this.bindGroupStateOnly;
      } else if (layoutKind === 'stateScratch') {
        const scratchBuf = this.scratchManager.currentScratch;
        if (!scratchBuf) {
          throw new Error('Scratch buffer missing for stateScratch dispatch');
        }
        bg = this.getStateScratchBindGroup(scratchBuf);
      } else if (layoutKind === 'stateStateScratch') {
        const scratchBuf = this.scratchManager.currentScratch;
        if (!scratchBuf || !op.extraStateB) {
          throw new Error('Buffers missing for stateStateScratch dispatch');
        }
        bg = this.device.createBindGroup({
          label: 'moonlab-bg-inner-product',
          layout: this.pipelineCache.getBindGroupLayout('stateStateScratch'),
          entries: [
            { binding: 0, resource: { buffer: this.stateBuffer } },
            { binding: 1, resource: { buffer: op.extraStateB } },
            { binding: 2, resource: { buffer: scratchBuf } },
            {
              binding: 3,
              resource: {
                buffer: this.uniformRing.gpuBuffer,
                offset: 0,
                size: this.uniformRing.slotStride,
              },
            },
          ],
        });
      } else {
        throw new Error(`Unsupported dispatch layout kind: ${layoutKind}`);
      }

      if (pipeline !== lastPipeline) {
        pass.setPipeline(pipeline);
        lastPipeline = pipeline;
      }
      pass.setBindGroup(0, bg, [op.slotByteOffset]);
      pass.dispatchWorkgroups(op.grid.wgX, op.grid.wgY, 1);
      this._stats.totalDispatches++;
    }

    pass.end();
    this.device.queue.submit([encoder.finish()]);
    this._stats.commandEncoderSubmits++;
    this.queuedDispatches.length = 0;
    this.uniformRing.reset();
    return this;
  }

  /**
   * Reset state to |0...0> directly on GPU without host-to-GPU array upload.
   */
  reset(): this {
    this.ensureNotDisposed();
    this.queuedDispatches.length = 0;
    this.uniformRing.reset();

    const grid = this.makeGrid(this.stateDim, 256);
    const slot = this.allocateUniformSlot();
    slot.u32[0] = this.stateDim;
    slot.u32[3] = grid.wgX;
    slot.u32[4] = 0; // basis_idx = 0
    this.writeComplexParam(slot.f32, 8, 1.0, 0.0);
    this.enqueueStateOnly('k_collapse_basis', slot, grid, false);
    return this;
  }

  upload(amplitudes: AmplitudeInput): this {
    this.ensureNotDisposed();
    this.queuedDispatches.length = 0;
    this.uniformRing.reset();
    const normalized = normalizeAmplitudeInput(amplitudes, this.stateDim);
    const packed = packAmplitudes(normalized, this.precision);
    this.device.queue.writeBuffer(
      this.stateBuffer,
      0,
      packed.buffer,
      packed.byteOffset,
      packed.byteLength
    );
    return this;
  }

  setAmplitudes(amplitudes: AmplitudeInput): this {
    return this.upload(amplitudes);
  }

  async download(): Promise<Float64Array> {
    this.ensureNotDisposed();
    this.flush();
    const ampBytes = bytesPerAmplitude(this.precision);
    const byteLength = this.stateDim * ampBytes;
    const readback = this.scratchManager.ensureReadback(byteLength);

    const enc = this.device.createCommandEncoder({
      label: 'moonlab-download-encoder',
    });
    enc.copyBufferToBuffer(this.stateBuffer, 0, readback, 0, byteLength);
    this.device.queue.submit([enc.finish()]);
    this._stats.commandEncoderSubmits++;
    this._stats.readbackCount++;

    await readback.mapAsync(GPUMapMode.READ, 0, byteLength);
    const mapped = new Float32Array(readback.getMappedRange(0, byteLength));
    const result = unpackAmplitudes(mapped, this.precision);
    readback.unmap();
    return result;
  }

  async getAmplitudes(): Promise<Complex[]> {
    const raw = await this.download();
    return toComplexArray(raw);
  }

  clone(): WebGPUQuantumState {
    this.ensureNotDisposed();
    this.flush();
    const cloned = new WebGPUQuantumState(
      this.numQubits,
      this.precision,
      this.deviceContext,
      this.ownedContextRef,
      this.uniformRing.slotCount
    );
    if (this.ownedContextRef) {
      this.ownedContextRef.refCount++;
    }
    const byteLength = this.stateDim * bytesPerAmplitude(this.precision);
    const enc = this.device.createCommandEncoder({
      label: 'moonlab-clone-encoder',
    });
    enc.copyBufferToBuffer(this.stateBuffer, 0, cloned.stateBuffer, 0, byteLength);
    this.device.queue.submit([enc.finish()]);
    this._stats.commandEncoderSubmits++;
    return cloned;
  }

  // ============================================================================
  // Single-Qubit Gates
  // ============================================================================

  private enqueue1Q(
    entryPoint: KernelEntryPoint,
    qubit: number,
    m00Re = 0,
    m00Im = 0,
    m01Re = 0,
    m01Im = 0,
    m10Re = 0,
    m10Im = 0,
    m11Re = 0,
    m11Im = 0
  ): this {
    this.ensureNotDisposed();
    this.checkQubit(qubit);
    const pairCount = this.stateDim >>> 1;
    const grid = this.makeGrid(pairCount, 256);
    const slot = this.allocateUniformSlot();
    slot.u32[0] = pairCount;
    slot.u32[1] = qubit;
    slot.u32[2] = grid.wgX;
    slot.u32[3] = 0;

    const stride = this.precision === 'df64' ? 4 : 2;
    this.writeComplexParam(slot.f32, 4, m00Re, m00Im);
    this.writeComplexParam(slot.f32, 4 + stride, m01Re, m01Im);
    this.writeComplexParam(slot.f32, 4 + stride * 2, m10Re, m10Im);
    this.writeComplexParam(slot.f32, 4 + stride * 3, m11Re, m11Im);

    this.enqueueStateOnly(entryPoint, slot, grid);
    return this;
  }

  h(qubit: number): this {
    return this.enqueue1Q('k_hadamard', qubit, INV_SQRT2, 0);
  }

  x(qubit: number): this {
    return this.enqueue1Q('k_pauli_x', qubit);
  }

  y(qubit: number): this {
    return this.enqueue1Q('k_pauli_y', qubit);
  }

  z(qubit: number): this {
    return this.enqueue1Q('k_pauli_z', qubit);
  }

  s(qubit: number): this {
    return this.enqueue1Q('k_phase_s', qubit);
  }

  sdg(qubit: number): this {
    return this.enqueue1Q('k_phase_sdg', qubit);
  }

  t(qubit: number): this {
    const c = Math.cos(Math.PI / 4);
    const s = Math.sin(Math.PI / 4);
    return this.enqueue1Q('k_phase_only', qubit, 1, 0, 0, 0, 0, 0, c, s);
  }

  tdg(qubit: number): this {
    const c = Math.cos(-Math.PI / 4);
    const s = Math.sin(-Math.PI / 4);
    return this.enqueue1Q('k_phase_only', qubit, 1, 0, 0, 0, 0, 0, c, s);
  }

  phase(qubit: number, theta: number): this {
    return this.enqueue1Q(
      'k_phase_only',
      qubit,
      1,
      0,
      0,
      0,
      0,
      0,
      Math.cos(theta),
      Math.sin(theta)
    );
  }

  rx(qubit: number, theta: number): this {
    const half = theta * 0.5;
    const c = Math.cos(half);
    const s = Math.sin(half);
    return this.enqueue1Q('k_apply_1q', qubit, c, 0, 0, -s, 0, -s, c, 0);
  }

  ry(qubit: number, theta: number): this {
    const half = theta * 0.5;
    const c = Math.cos(half);
    const s = Math.sin(half);
    return this.enqueue1Q('k_apply_1q', qubit, c, 0, -s, 0, s, 0, c, 0);
  }

  /**
   * RZ(theta) = diag(exp(-i*theta/2), exp(+i*theta/2)) matching src/quantum/gates.c:488-489
   */
  rz(qubit: number, theta: number): this {
    const half = theta * 0.5;
    const c = Math.cos(half);
    const s = Math.sin(half);
    return this.enqueue1Q('k_rz_gate', qubit, c, -s, 0, 0, 0, 0, c, s);
  }

  u3(qubit: number, theta: number, phi: number, lambda: number): this {
    const half = theta * 0.5;
    const c = Math.cos(half);
    const s = Math.sin(half);
    const m00Re = c;
    const m00Im = 0;
    const m01Re = -Math.cos(lambda) * s;
    const m01Im = -Math.sin(lambda) * s;
    const m10Re = Math.cos(phi) * s;
    const m10Im = Math.sin(phi) * s;
    const pl = phi + lambda;
    const m11Re = Math.cos(pl) * c;
    const m11Im = Math.sin(pl) * c;
    return this.enqueue1Q(
      'k_apply_1q',
      qubit,
      m00Re,
      m00Im,
      m01Re,
      m01Im,
      m10Re,
      m10Im,
      m11Re,
      m11Im
    );
  }

  apply1Q(qubit: number, matrix2x2: AmplitudeInput): this {
    const interleaved = normalizeAmplitudeInput(matrix2x2, 4);
    return this.enqueue1Q(
      'k_apply_1q',
      qubit,
      interleaved[0],
      interleaved[1],
      interleaved[2],
      interleaved[3],
      interleaved[4],
      interleaved[5],
      interleaved[6],
      interleaved[7]
    );
  }

  // ============================================================================
  // Two-Qubit Gates (bit 0 = q1/control, bit 1 = q2/target per gates.c:1417-1479)
  // ============================================================================

  private enqueue2Q(
    entryPoint: KernelEntryPoint,
    q1: number,
    q2: number,
    mat?: Float64Array
  ): this {
    this.ensureNotDisposed();
    this.checkDistinctQubits([q1, q2]);
    if (this.numQubits < 2) {
      throw new RangeError('Two-qubit gate requires at least 2 qubits');
    }
    const quadCount = this.stateDim >>> 2;
    const grid = this.makeGrid(quadCount, 256);
    const slot = this.allocateUniformSlot();
    slot.u32[0] = quadCount;
    slot.u32[1] = q1;
    slot.u32[2] = q2;
    slot.u32[3] = grid.wgX;

    if (mat) {
      const nEntries = mat.length >>> 1;
      for (let i = 0; i < nEntries; i++) {
        const re = mat[i * 2];
        const im = mat[i * 2 + 1];
        if (this.precision === 'df64') {
          writeDF64Complex(slot.f32, 4 + i * 4, re, im);
        } else {
          writeF32Complex(slot.f32, 4 + i * 4, re, im);
        }
      }
    }

    this.enqueueStateOnly(entryPoint, slot, grid);
    return this;
  }

  cnot(control: number, target: number): this {
    return this.enqueue2Q('k_cnot', control, target);
  }

  cx(control: number, target: number): this {
    return this.cnot(control, target);
  }

  cz(control: number, target: number): this {
    return this.enqueue2Q('k_cz', control, target);
  }

  cy(control: number, target: number): this {
    return this.enqueue2Q('k_cy', control, target);
  }

  swap(q1: number, q2: number): this {
    return this.enqueue2Q('k_swap', q1, q2);
  }

  cphase(control: number, target: number, theta: number): this {
    this.scratchMatCPhase[0] = Math.cos(theta);
    this.scratchMatCPhase[1] = Math.sin(theta);
    return this.enqueue2Q('k_cphase', control, target, this.scratchMatCPhase);
  }

  cp(control: number, target: number, theta: number): this {
    return this.cphase(control, target, theta);
  }

  crx(control: number, target: number, theta: number): this {
    const half = theta * 0.5;
    const c = Math.cos(half);
    const s = Math.sin(half);
    const m = this.scratchMat2Q;
    m[0] = c; m[1] = 0; m[2] = 0; m[3] = -s;
    m[4] = 0; m[5] = -s; m[6] = c; m[7] = 0;
    return this.enqueue2Q('k_controlled_1q', control, target, m);
  }

  cry(control: number, target: number, theta: number): this {
    const half = theta * 0.5;
    const c = Math.cos(half);
    const s = Math.sin(half);
    const m = this.scratchMat2Q;
    m[0] = c; m[1] = 0; m[2] = -s; m[3] = 0;
    m[4] = s; m[5] = 0; m[6] = c; m[7] = 0;
    return this.enqueue2Q('k_controlled_1q', control, target, m);
  }

  crz(control: number, target: number, theta: number): this {
    const half = theta * 0.5;
    const c = Math.cos(half);
    const s = Math.sin(half);
    const m = this.scratchMat2Q;
    m[0] = c; m[1] = -s; m[2] = 0; m[3] = 0;
    m[4] = 0; m[5] = 0; m[6] = c; m[7] = s;
    return this.enqueue2Q('k_controlled_1q', control, target, m);
  }

  apply2Q(q1: number, q2: number, matrix4x4: AmplitudeInput): this {
    const interleaved = normalizeAmplitudeInput(matrix4x4, 16);
    return this.enqueue2Q('k_apply_2q', q1, q2, interleaved);
  }

  // ============================================================================
  // Three-Qubit & Multi-Qubit Gates
  // ============================================================================

  toffoli(control1: number, control2: number, target: number): this {
    this.ensureNotDisposed();
    this.checkDistinctQubits([control1, control2, target]);
    if (this.numQubits < 3) {
      throw new RangeError('Toffoli gate requires at least 3 qubits');
    }
    const sorted = [control1, control2, target].sort((a, b) => a - b);
    const octCount = this.stateDim >>> 3;
    const grid = this.makeGrid(octCount, 256);
    const slot = this.allocateUniformSlot();
    slot.u32[0] = octCount;
    slot.u32[1] = control1;
    slot.u32[2] = control2;
    slot.u32[3] = target;
    slot.u32[4] = sorted[0];
    slot.u32[5] = sorted[1];
    slot.u32[6] = sorted[2];
    slot.u32[7] = grid.wgX;
    this.enqueueStateOnly('k_toffoli', slot, grid);
    return this;
  }

  ccx(control1: number, control2: number, target: number): this {
    return this.toffoli(control1, control2, target);
  }

  fredkin(control: number, target1: number, target2: number): this {
    this.ensureNotDisposed();
    this.checkDistinctQubits([control, target1, target2]);
    if (this.numQubits < 3) {
      throw new RangeError('Fredkin gate requires at least 3 qubits');
    }
    const sorted = [control, target1, target2].sort((a, b) => a - b);
    const octCount = this.stateDim >>> 3;
    const grid = this.makeGrid(octCount, 256);
    const slot = this.allocateUniformSlot();
    slot.u32[0] = octCount;
    slot.u32[1] = control;
    slot.u32[2] = target1;
    slot.u32[3] = target2;
    slot.u32[4] = sorted[0];
    slot.u32[5] = sorted[1];
    slot.u32[6] = sorted[2];
    slot.u32[7] = grid.wgX;
    this.enqueueStateOnly('k_fredkin', slot, grid);
    return this;
  }

  cswap(control: number, target1: number, target2: number): this {
    return this.fredkin(control, target1, target2);
  }

  mcx(controls: readonly number[], target: number): this {
    this.ensureNotDisposed();
    this.checkDistinctQubits([...controls, target]);
    if (controls.length === 0) {
      return this.x(target);
    }
    if (controls.length === 1) {
      return this.cnot(controls[0], target);
    }
    if (controls.length === 2) {
      return this.toffoli(controls[0], controls[1], target);
    }
    let mask = 0;
    for (const c of controls) {
      mask |= 1 << c;
    }
    const pairCount = this.stateDim >>> 1;
    const grid = this.makeGrid(pairCount, 256);
    const slot = this.allocateUniformSlot();
    slot.u32[0] = pairCount;
    slot.u32[1] = target;
    slot.u32[7] = grid.wgX;
    slot.u32[8] = mask >>> 0;
    this.enqueueStateOnly('k_mcx', slot, grid);
    return this;
  }

  mcz(qubits: readonly number[]): this {
    this.ensureNotDisposed();
    this.checkDistinctQubits(qubits);
    if (qubits.length === 0) return this;
    if (qubits.length === 1) return this.z(qubits[0]);
    if (qubits.length === 2) return this.cz(qubits[0], qubits[1]);

    let mask = 0;
    for (const q of qubits) {
      mask |= 1 << q;
    }
    const grid = this.makeGrid(this.stateDim, 256);
    const slot = this.allocateUniformSlot();
    slot.u32[0] = this.stateDim;
    slot.u32[7] = grid.wgX;
    slot.u32[8] = mask >>> 0;
    this.enqueueStateOnly('k_mcz', slot, grid);
    return this;
  }

  /**
   * True multi-qubit Walsh-Hadamard transform (H^{\otimes n}):
   * - Local workgroup shared-memory butterfly for qubits 0..min(n, 8)-1
   * - Global butterfly passes for qubits >= 8
   * All batched in one GPUCommandEncoder.
   */
  hadamardAll(): this {
    this.ensureNotDisposed();
    const blockQ = Math.min(this.numQubits, 8);
    const blockDim = 1 << blockQ;
    const numBlocks = this.stateDim >>> blockQ;
    const localScale = Math.pow(INV_SQRT2, blockQ);

    const localGrid = computeWorkgroupGrid(
      numBlocks,
      this.deviceContext.capabilities.maxComputeWorkgroupsPerDimension
    );
    const localSlot = this.allocateUniformSlot();
    localSlot.u32[0] = blockDim;
    localSlot.u32[1] = blockQ;
    localSlot.u32[7] = localGrid.wgX;
    localSlot.u32[9] = numBlocks;
    this.writeRealParam(localSlot.f32, 12, localScale);
    this.enqueueStateOnly('k_wht_local_block', localSlot, localGrid);

    for (let q = 8; q < this.numQubits; q++) {
      const pairCount = this.stateDim >>> 1;
      const gGrid = this.makeGrid(pairCount, 256);
      const gSlot = this.allocateUniformSlot();
      gSlot.u32[0] = pairCount;
      gSlot.u32[1] = q;
      gSlot.u32[7] = gGrid.wgX;
      this.writeRealParam(gSlot.f32, 12, INV_SQRT2);
      this.enqueueStateOnly('k_wht_global_qubit', gSlot, gGrid);
    }

    return this;
  }

  qft(qubits?: readonly number[]): this {
    this.ensureNotDisposed();
    const targets =
      qubits ?? Array.from({ length: this.numQubits }, (_, i) => i);
    this.checkDistinctQubits(targets);
    const k = targets.length;
    for (let i = 0; i < k; i++) {
      this.h(targets[i]);
      for (let j = i + 1; j < k; j++) {
        this.cphase(targets[j], targets[i], Math.PI / Math.pow(2, j - i));
      }
    }
    for (let i = 0; i < Math.floor(k / 2); i++) {
      this.swap(targets[i], targets[k - 1 - i]);
    }
    return this;
  }

  iqft(qubits?: readonly number[]): this {
    this.ensureNotDisposed();
    const targets =
      qubits ?? Array.from({ length: this.numQubits }, (_, i) => i);
    this.checkDistinctQubits(targets);
    const k = targets.length;
    for (let i = 0; i < Math.floor(k / 2); i++) {
      this.swap(targets[i], targets[k - 1 - i]);
    }
    for (let i = k - 1; i >= 0; i--) {
      for (let j = k - 1; j > i; j--) {
        this.cphase(targets[j], targets[i], -Math.PI / Math.pow(2, j - i));
      }
      this.h(targets[i]);
    }
    return this;
  }

  groverOracle(markedState: number): this {
    this.ensureNotDisposed();
    if (!Number.isInteger(markedState) || markedState < 0 || markedState >= this.stateDim) {
      throw new RangeError(
        `markedState ${markedState} out of range [0, ${this.stateDim - 1}]`
      );
    }
    const grid = computeWorkgroupGrid(1);
    const slot = this.allocateUniformSlot();
    slot.u32[0] = this.stateDim;
    slot.u32[1] = markedState >>> 0;
    slot.u32[7] = 1;
    this.enqueueStateOnly('k_grover_oracle', slot, grid);
    return this;
  }

  groverDiffusion(): this {
    this.ensureNotDisposed();
    this.hadamardAll();
    const grid = this.makeGrid(this.stateDim, 256);
    const slot = this.allocateUniformSlot();
    slot.u32[0] = this.stateDim;
    slot.u32[7] = grid.wgX;
    this.enqueueStateOnly('k_grover_negate_nonzero', slot, grid);
    this.hadamardAll();
    return this;
  }

  // ============================================================================
  // Reductions, Measurements & Properties
  // ============================================================================

  private async readbackScratchFloats(
    offsetBytes: number,
    floatCount: number,
    isIntermediate = false
  ): Promise<Float32Array> {
    const byteLength = floatCount * 4;
    const scratchBuf = this.scratchManager.currentScratch;
    if (!scratchBuf) {
      throw new Error('Scratch buffer missing during reduction readback');
    }
    const readback = this.scratchManager.ensureReadback(byteLength);
    const enc = this.device.createCommandEncoder({
      label: 'moonlab-reduce-readback',
    });
    enc.copyBufferToBuffer(scratchBuf, offsetBytes, readback, 0, byteLength);
    this.device.queue.submit([enc.finish()]);
    this._stats.commandEncoderSubmits++;
    this._stats.readbackCount++;
    if (isIntermediate) {
      this._stats.intermediateReadbacks++;
    }

    await readback.mapAsync(GPUMapMode.READ, 0, byteLength);
    const copy = new Float32Array(
      new Float32Array(readback.getMappedRange(0, byteLength))
    );
    readback.unmap();
    return copy;
  }

  private async runScalarReduction(
    entryPoint: KernelEntryPoint,
    itemCount: number,
    qubitA = 0,
    qubitB = 0,
    maskA = 0,
    maskB = 0,
    yMod4 = 0
  ): Promise<number> {
    this.ensureNotDisposed();
    // Flush any queued gates first (no readback yet).
    this.flush();

    const realFloats = this.precision === 'df64' ? 2 : 1;
    const realBytes = realFloats * 4;
    const stage1Grid = this.makeGrid(itemCount, 256);
    const stage1Count = stage1Grid.totalWorkgroups;

    // Ensure scratch buffer holds stage1 partials plus disjoint stage2 partials if needed.
    const stage2Max = stage1Count > 256 ? Math.ceil(stage1Count / 256) : 0;
    const neededFloats = (stage1Count + stage2Max) * realFloats;
    this.scratchManager.ensureScratch(neededFloats * 4);

    // Enqueue stage 1
    const slot1 = this.allocateUniformSlot();
    slot1.u32[0] = itemCount;
    slot1.u32[1] = qubitA;
    slot1.u32[2] = qubitB;
    slot1.u32[3] = stage1Grid.wgX;
    slot1.u32[4] = maskA >>> 0;
    slot1.u32[5] = maskB >>> 0;
    slot1.u32[6] = yMod4 >>> 0;
    slot1.u32[7] = 0;
    slot1.u32[8] = 0;
    slot1.u32[9] = stage1Count;
    this.queuedDispatches.push({
      entryPoint,
      slotByteOffset: slot1.byteOffset,
      grid: stage1Grid,
    });

    // Multi-pass GPU reduction until <= 256 partials remain
    let currentOffset = 0;
    let currentCount = stage1Count;
    let altOffset = stage1Count;

    while (currentCount > 256) {
      const nextGrid = this.makeGrid(currentCount, 256);
      const outOffset = currentOffset === 0 ? altOffset : 0;
      const slotN = this.allocateUniformSlot();
      slotN.u32[0] = currentCount;
      slotN.u32[3] = nextGrid.wgX;
      slotN.u32[7] = currentOffset;
      slotN.u32[8] = outOffset;
      slotN.u32[9] = nextGrid.totalWorkgroups;
      this.queuedDispatches.push({
        entryPoint: 'k_reduce_sum_scalars',
        slotByteOffset: slotN.byteOffset,
        grid: nextGrid,
      });
      currentOffset = outOffset;
      currentCount = nextGrid.totalWorkgroups;
    }

    this.flush();
    const partials = await this.readbackScratchFloats(
      currentOffset * realBytes,
      currentCount * realFloats
    );

    let sum = 0;
    if (this.precision === 'df64') {
      for (let i = 0; i < currentCount; i++) {
        sum += partials[i * 2] + partials[i * 2 + 1];
      }
    } else {
      for (let i = 0; i < currentCount; i++) {
        sum += partials[i];
      }
    }
    return sum;
  }

  async getProbabilities(): Promise<Float64Array> {
    this.ensureNotDisposed();
    this.flush();
    const realFloats = this.precision === 'df64' ? 2 : 1;
    this.scratchManager.ensureScratch(this.stateDim * realFloats * 4);

    const grid = this.makeGrid(this.stateDim, 256);
    const slot = this.allocateUniformSlot();
    slot.u32[0] = this.stateDim;
    slot.u32[3] = grid.wgX;
    this.queuedDispatches.push({
      entryPoint: 'k_probabilities',
      slotByteOffset: slot.byteOffset,
      grid,
    });
    this.flush();

    const raw = await this.readbackScratchFloats(0, this.stateDim * realFloats);
    const probs = new Float64Array(this.stateDim);
    if (this.precision === 'df64') {
      for (let i = 0; i < this.stateDim; i++) {
        probs[i] = raw[i * 2] + raw[i * 2 + 1];
      }
    } else {
      for (let i = 0; i < this.stateDim; i++) {
        probs[i] = raw[i];
      }
    }
    return probs;
  }

  async probability(basisState: number): Promise<number> {
    if (!Number.isInteger(basisState) || basisState < 0 || basisState >= this.stateDim) {
      throw new RangeError(`basisState ${basisState} out of range`);
    }
    const probs = await this.getProbabilities();
    return probs[basisState];
  }

  async normSq(): Promise<number> {
    return this.runScalarReduction('k_reduce_norm_sq', this.stateDim);
  }

  async probabilityOne(qubit: number): Promise<number> {
    this.checkQubit(qubit);
    return this.runScalarReduction(
      'k_reduce_prob_one',
      this.stateDim,
      qubit,
      0,
      1 << qubit
    );
  }

  async probabilityZero(qubit: number): Promise<number> {
    const p1 = await this.probabilityOne(qubit);
    return Math.max(0, 1 - p1);
  }

  async expectationZ(qubit: number): Promise<number> {
    const p1 = await this.probabilityOne(qubit);
    return 1.0 - 2.0 * p1;
  }

  async expectationX(qubit: number): Promise<number> {
    this.checkQubit(qubit);
    return this.runScalarReduction('k_reduce_exp_x', this.stateDim >>> 1, qubit);
  }

  async expectationY(qubit: number): Promise<number> {
    this.checkQubit(qubit);
    return this.runScalarReduction('k_reduce_exp_y', this.stateDim >>> 1, qubit);
  }

  async correlationZZ(qubit1: number, qubit2: number): Promise<number> {
    this.checkDistinctQubits([qubit1, qubit2]);
    return this.runScalarReduction(
      'k_reduce_corr_zz',
      this.stateDim,
      qubit1,
      qubit2,
      1 << qubit1,
      1 << qubit2
    );
  }

  async pauliExpectation(
    xMask: number,
    zMask: number,
    yCount = 0
  ): Promise<number> {
    return this.runScalarReduction(
      'k_reduce_pauli_exp',
      this.stateDim,
      0,
      0,
      xMask >>> 0,
      zMask >>> 0,
      yCount & 3
    );
  }

  async pauliStringExpectation(paulis: string): Promise<number> {
    if (paulis.length > this.numQubits) {
      throw new RangeError(
        `Pauli string length (${paulis.length}) exceeds numQubits (${this.numQubits})`
      );
    }
    let xMask = 0;
    let zMask = 0;
    let yCount = 0;
    for (let q = 0; q < paulis.length; q++) {
      const ch = paulis[q].toUpperCase();
      if (ch === 'X') {
        xMask |= 1 << q;
      } else if (ch === 'Z') {
        zMask |= 1 << q;
      } else if (ch === 'Y') {
        xMask |= 1 << q;
        zMask |= 1 << q;
        yCount++;
      } else if (ch !== 'I') {
        throw new Error(`Invalid Pauli character '${paulis[q]}' at qubit ${q}`);
      }
    }
    return this.pauliExpectation(xMask, zMask, yCount);
  }

  async innerProduct(other: WebGPUQuantumState): Promise<Complex> {
    this.ensureNotDisposed();
    other.ensureNotDisposed();
    if (other.numQubits !== this.numQubits) {
      throw new RangeError(
        `Qubit count mismatch: ${this.numQubits} vs ${other.numQubits}`
      );
    }
    if (other.precision !== this.precision) {
      throw new RangeError(
        `Precision mismatch: ${this.precision} vs ${other.precision}`
      );
    }

    this.flush();
    other.flush();

    const realFloats = this.precision === 'df64' ? 2 : 1;
    const grid = this.makeGrid(this.stateDim, 256);
    const wgCount = grid.totalWorkgroups;
    this.scratchManager.ensureScratch(wgCount * 2 * realFloats * 4);

    const slot = this.allocateUniformSlot();
    slot.u32[0] = this.stateDim;
    slot.u32[1] = grid.wgX;
    slot.u32[2] = wgCount;
    slot.u32[3] = 0;

    this.queuedDispatches.push({
      entryPoint: 'k_reduce_inner_product',
      slotByteOffset: slot.byteOffset,
      grid,
      extraStateB: other.stateBuffer,
    });
    this.flush();

    const raw = await this.readbackScratchFloats(0, wgCount * 2 * realFloats);
    let real = 0;
    let imag = 0;
    if (this.precision === 'df64') {
      for (let i = 0; i < wgCount; i++) {
        const base = i * 4;
        real += raw[base] + raw[base + 1];
        imag += raw[base + 2] + raw[base + 3];
      }
    } else {
      for (let i = 0; i < wgCount; i++) {
        const base = i * 2;
        real += raw[base];
        imag += raw[base + 1];
      }
    }
    return { real, imag };
  }

  async fidelity(other: WebGPUQuantumState): Promise<number> {
    const ip = await this.innerProduct(other);
    return ip.real * ip.real + ip.imag * ip.imag;
  }

  async normalize(): Promise<this> {
    const ns = await this.normSq();
    if (ns < 1e-15) {
      throw new Error('Cannot normalize zero-norm quantum state');
    }
    const invNorm = 1.0 / Math.sqrt(ns);
    const grid = this.makeGrid(this.stateDim, 256);
    const slot = this.allocateUniformSlot();
    slot.u32[0] = this.stateDim;
    slot.u32[3] = grid.wgX;
    const scaleOffset = this.precision === 'df64' ? 12 : 10;
    this.writeRealParam(slot.f32, scaleOffset, invNorm);
    this.enqueueStateOnly('k_normalize_state', slot, grid, false);
    this.flush();
    return this;
  }

  async measure(qubit: number, randomValue?: number): Promise<0 | 1> {
    this.checkQubit(qubit);
    if (
      randomValue !== undefined &&
      (!Number.isFinite(randomValue) || randomValue < 0 || randomValue > 1)
    ) {
      throw new RangeError(
        `randomValue must be a finite number in [0, 1], got ${randomValue}`
      );
    }
    const p1 = await this.probabilityOne(qubit);
    const p0 = Math.max(0, 1 - p1);
    const rv = Math.min(Math.max(randomValue ?? Math.random(), 0), 1 - 1e-15);
    let outcome: 0 | 1 = rv < p1 ? 1 : 0;
    let probOutcome = outcome === 1 ? p1 : p0;
    if (!(probOutcome > 1e-15)) {
      const altOutcome: 0 | 1 = outcome === 1 ? 0 : 1;
      const altProb = altOutcome === 1 ? p1 : p0;
      if (altProb > 1e-15) {
        outcome = altOutcome;
        probOutcome = altProb;
      } else {
        throw new Error(
          `Cannot collapse measurement on qubit ${qubit}: surviving norm ${probOutcome} is below threshold`
        );
      }
    }
    const invNorm = 1.0 / Math.sqrt(probOutcome);

    const grid = this.makeGrid(this.stateDim, 256);
    const slot = this.allocateUniformSlot();
    slot.u32[0] = this.stateDim;
    slot.u32[1] = qubit;
    slot.u32[2] = outcome;
    slot.u32[3] = grid.wgX;
    const scaleOffset = this.precision === 'df64' ? 12 : 10;
    this.writeRealParam(slot.f32, scaleOffset, invNorm);
    this.enqueueStateOnly('k_collapse_qubit', slot, grid, false);
    this.flush();
    return outcome;
  }

  async measureAll(randomValue?: number): Promise<number> {
    const probs = await this.getProbabilities();
    let totalProb = 0;
    let lastNonzero = 0;
    for (let i = 0; i < probs.length; i++) {
      totalProb += probs[i];
      if (probs[i] > 1e-15) lastNonzero = i;
    }

    const rv = (randomValue ?? Math.random()) * (totalProb > 0 ? totalProb : 1);
    let cumulative = 0;
    let outcome = lastNonzero;
    for (let i = 0; i < probs.length; i++) {
      cumulative += probs[i];
      if (rv < cumulative) {
        outcome = i;
        break;
      }
    }

    const grid = this.makeGrid(this.stateDim, 256);
    const slot = this.allocateUniformSlot();
    slot.u32[0] = this.stateDim;
    slot.u32[3] = grid.wgX;
    slot.u32[4] = outcome >>> 0;
    this.writeComplexParam(slot.f32, 8, 1.0, 0.0);
    this.enqueueStateOnly('k_collapse_basis', slot, grid, false);
    this.flush();
    return outcome;
  }

  async sampleShots(numShots: number, seed?: number): Promise<ShotSampleResult> {
    if (!Number.isInteger(numShots) || numShots < 1) {
      throw new RangeError(`numShots must be >= 1, got ${numShots}`);
    }
    const probs = await this.getProbabilities();
    const cdf = new Float64Array(probs.length);
    let acc = 0;
    for (let i = 0; i < probs.length; i++) {
      acc += probs[i];
      cdf[i] = acc;
    }
    if (acc > 0) {
      for (let i = 0; i < cdf.length; i++) {
        cdf[i] /= acc;
      }
    }
    cdf[cdf.length - 1] = 1.0;

    // Deterministic mulberry32 PRNG when seed is provided
    let s = (seed ?? ((Math.random() * 0xffffffff) >>> 0)) >>> 0;
    const nextRand = (): number => {
      if (seed === undefined) return Math.random();
      s = (s + 0x6d2b79f5) >>> 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };

    const samples = new Uint32Array(numShots);
    const counts = new Map<number, number>();
    for (let k = 0; k < numShots; k++) {
      const r = nextRand();
      let lo = 0;
      let hi = cdf.length - 1;
      while (lo < hi) {
        const mid = (lo + hi) >>> 1;
        if (cdf[mid] < r) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      samples[k] = lo;
      counts.set(lo, (counts.get(lo) ?? 0) + 1);
    }

    return { counts, samples };
  }

  async entropy(): Promise<number> {
    const probs = await this.getProbabilities();
    let h = 0;
    for (let i = 0; i < probs.length; i++) {
      const p = probs[i];
      if (p > 1e-15) {
        h -= p * Math.log2(p);
      }
    }
    return h;
  }

  async purity(): Promise<number> {
    const ns = await this.normSq();
    return ns * ns;
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.queuedDispatches.length = 0;
    this.stateBuffer.destroy();
    this.uniformRing.dispose();
    this.scratchManager.dispose();
    if (this.ownedContextRef) {
      this.ownedContextRef.refCount--;
      if (this.ownedContextRef.refCount <= 0) {
        this.deviceContext.dispose();
      }
    }
  }
}
