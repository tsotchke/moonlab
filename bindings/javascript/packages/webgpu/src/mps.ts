/**
 * WebGPUMpsKernels: K2 Tensor-Network GPU kernels matching
 * src/optimization/gpu/backends/gpu_webgpu.c:359-437 (df64 & f32).
 */

import { ScratchBufferManager } from './buffer-pool';
import {
  bytesPerAmplitude,
  normalizeAmplitudeInput,
  packAmplitudes,
  unpackAmplitudes,
} from './df64';
import { computeDispatchGrid, PipelineCache } from './pipelines';
import type {
  AmplitudeInput,
  MpsThetaResult,
  PrecisionMode,
  WebGPUDeviceContext,
} from './types';

export class WebGPUMpsKernels {
  readonly deviceContext: WebGPUDeviceContext;
  readonly device: GPUDevice;
  readonly precision: PrecisionMode;
  private readonly pipelineCache: PipelineCache;
  private readonly scratchManager: ScratchBufferManager;

  constructor(
    deviceContext: WebGPUDeviceContext,
    precision: PrecisionMode = 'df64'
  ) {
    this.deviceContext = deviceContext;
    this.device = deviceContext.device;
    this.precision = precision;
    this.pipelineCache = PipelineCache.forDevice(this.device);
    this.scratchManager = new ScratchBufferManager(this.device);
  }

  /**
   * Apply a 2-site 4x4 gate to an MPS two-site theta tensor of shape [chiL, 2, 2, chiR].
   * Matches gpu_webgpu.c:372-410 & tn_gates.c:487-493.
   */
  async applyGateTheta(
    theta: AmplitudeInput,
    gate4x4: AmplitudeInput,
    chiL: number,
    chiR: number
  ): Promise<MpsThetaResult> {
    if (chiL < 1 || chiR < 1) {
      throw new RangeError('chiL and chiR must be >= 1');
    }
    const pairs = chiL * chiR;
    const totalElems = pairs * 4;
    const thetaF64 = normalizeAmplitudeInput(theta, totalElems);
    const gateF64 = normalizeAmplitudeInput(gate4x4, 16);

    const packedTheta = packAmplitudes(thetaF64, this.precision);
    const packedGate = packAmplitudes(gateF64, this.precision);
    const ampBytes = bytesPerAmplitude(this.precision);
    const thetaBytes = totalElems * ampBytes;

    const srcBuf = this.device.createBuffer({
      label: 'moonlab-mps-theta-src',
      size: Math.max(16, thetaBytes),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const dstBuf = this.device.createBuffer({
      label: 'moonlab-mps-theta-dst',
      size: Math.max(16, thetaBytes),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const gateBuf = this.device.createBuffer({
      label: 'moonlab-mps-gate',
      size: packedGate.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const uniformBuf = this.device.createBuffer({
      label: 'moonlab-mps-params',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    try {
      const grid = computeDispatchGrid(
        pairs,
        256,
        this.deviceContext.capabilities.maxComputeWorkgroupsPerDimension
      );
      const params = new Uint32Array([chiL, chiR, grid.wgX, 0]);
      this.device.queue.writeBuffer(
        srcBuf,
        0,
        packedTheta.buffer,
        packedTheta.byteOffset,
        packedTheta.byteLength
      );
      this.device.queue.writeBuffer(
        gateBuf,
        0,
        packedGate.buffer,
        packedGate.byteOffset,
        packedGate.byteLength
      );
      this.device.queue.writeBuffer(uniformBuf, 0, params);

      const pipeline = this.pipelineCache.getPipeline(
        'k_mps_apply_gate_theta',
        this.precision
      );
      const bg = this.device.createBindGroup({
        label: 'moonlab-bg-mps-theta',
        layout: this.pipelineCache.getBindGroupLayout('mpsTheta'),
        entries: [
          { binding: 0, resource: { buffer: srcBuf } },
          { binding: 1, resource: { buffer: dstBuf } },
          { binding: 2, resource: { buffer: gateBuf } },
          { binding: 3, resource: { buffer: uniformBuf } },
        ],
      });

      const readback = this.scratchManager.ensureReadback(thetaBytes);
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(grid.wgX, grid.wgY, 1);
      pass.end();
      enc.copyBufferToBuffer(dstBuf, 0, readback, 0, thetaBytes);
      this.device.queue.submit([enc.finish()]);

      await readback.mapAsync(GPUMapMode.READ, 0, thetaBytes);
      const mapped = new Float32Array(readback.getMappedRange(0, thetaBytes));
      const out = unpackAmplitudes(mapped, this.precision);
      readback.unmap();

      return { theta: out, chiL, chiR };
    } finally {
      srcBuf.destroy();
      dstBuf.destroy();
      gateBuf.destroy();
      uniformBuf.destroy();
    }
  }

  /**
   * Compute canonical <Z> expectation from an MPS site tensor [chiL, 2, chiR].
   * Matches gpu_webgpu.c:424-437 & tn_measurement.c:164-171.
   */
  async expectationZCanonical(
    tensor: AmplitudeInput,
    chiL: number,
    chiR: number
  ): Promise<number> {
    if (chiL < 1 || chiR < 1) {
      throw new RangeError('chiL and chiR must be >= 1');
    }
    const pairs = chiL * chiR;
    const totalElems = pairs * 2;
    const tensorF64 = normalizeAmplitudeInput(tensor, totalElems);
    const packedTensor = packAmplitudes(tensorF64, this.precision);

    const ampBytes = bytesPerAmplitude(this.precision);
    const tensorBytes = totalElems * ampBytes;
    const realFloats = this.precision === 'df64' ? 2 : 1;
    const outFloats = pairs * 2 * realFloats;
    const outBytes = outFloats * 4;

    const tensorBuf = this.device.createBuffer({
      label: 'moonlab-mps-tensor',
      size: Math.max(16, tensorBytes),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const outBuf = this.device.createBuffer({
      label: 'moonlab-mps-pair-probs',
      size: Math.max(16, outBytes),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const uniformBuf = this.device.createBuffer({
      label: 'moonlab-mps-expect-params',
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    try {
      const grid = computeDispatchGrid(
        pairs,
        256,
        this.deviceContext.capabilities.maxComputeWorkgroupsPerDimension
      );
      const params = new Uint32Array([chiL, chiR, grid.wgX, 0]);
      this.device.queue.writeBuffer(
        tensorBuf,
        0,
        packedTensor.buffer,
        packedTensor.byteOffset,
        packedTensor.byteLength
      );
      this.device.queue.writeBuffer(uniformBuf, 0, params);

      const pipeline = this.pipelineCache.getPipeline(
        'k_mps_expectation_z_canonical',
        this.precision
      );
      const bg = this.device.createBindGroup({
        label: 'moonlab-bg-mps-expect',
        layout: this.pipelineCache.getBindGroupLayout('mpsExpect'),
        entries: [
          { binding: 0, resource: { buffer: tensorBuf } },
          { binding: 1, resource: { buffer: outBuf } },
          { binding: 2, resource: { buffer: uniformBuf } },
        ],
      });

      const readback = this.scratchManager.ensureReadback(outBytes);
      const enc = this.device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(grid.wgX, grid.wgY, 1);
      pass.end();
      enc.copyBufferToBuffer(outBuf, 0, readback, 0, outBytes);
      this.device.queue.submit([enc.finish()]);

      await readback.mapAsync(GPUMapMode.READ, 0, outBytes);
      const raw = new Float32Array(readback.getMappedRange(0, outBytes));

      let numerator = 0;
      let denominator = 0;
      if (this.precision === 'df64') {
        for (let i = 0; i < pairs; i++) {
          const base = i * 4;
          const p0 = raw[base] + raw[base + 1];
          const p1 = raw[base + 2] + raw[base + 3];
          numerator += p0 - p1;
          denominator += p0 + p1;
        }
      } else {
        for (let i = 0; i < pairs; i++) {
          const base = i * 2;
          const p0 = raw[base];
          const p1 = raw[base + 1];
          numerator += p0 - p1;
          denominator += p0 + p1;
        }
      }
      readback.unmap();
      return denominator > 1e-30 ? numerator / denominator : 0.0;
    } finally {
      tensorBuf.destroy();
      outBuf.destroy();
      uniformBuf.destroy();
    }
  }

  dispose(): void {
    this.scratchManager.dispose();
  }
}
