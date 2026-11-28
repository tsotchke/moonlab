import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import {
  computeDispatchGrid,
  computeWorkgroupGrid,
  createWebGPUDevice,
  WebGPUQuantumState,
  type WebGPUDeviceContext,
} from '../index';
import { CpuStateOracle, maxAmplitudeError } from './cpu-oracle';

describe('Persistent GPU Residency, Batched Encoding, Uniform Ring & 2D Dispatch', () => {
  let ctx: WebGPUDeviceContext;

  beforeAll(async () => {
    ctx = await createWebGPUDevice();
  });

  afterAll(() => {
    ctx?.dispose();
  });

  it('executes 100+ batched gates in 1 encoder submit with ZERO intermediate readbacks and ZERO per-gate buffer allocations', async () => {
    let mapAsyncCalls = 0;
    const origCreateBuffer = ctx.device.createBuffer.bind(ctx.device);
    const createBufferSpy = vi
      .spyOn(ctx.device, 'createBuffer')
      .mockImplementation((desc: GPUBufferDescriptor) => {
        const buf = origCreateBuffer(desc);
        const origMap = buf.mapAsync.bind(buf);
        vi.spyOn(buf, 'mapAsync').mockImplementation((...args: Parameters<GPUBuffer['mapAsync']>) => {
          mapAsyncCalls++;
          return origMap(...args);
        });
        return buf;
      });

    try {
      const numQubits = 6;
      const gpu = await WebGPUQuantumState.create(numQubits, {
        deviceContext: ctx,
        precision: 'df64',
      });
      const cpu = new CpuStateOracle(numQubits);

      try {
        const buffersAfterCreate = createBufferSpy.mock.calls.length;
        expect(buffersAfterCreate).toBe(2); // stateBuffer + uniformRing only
        expect(mapAsyncCalls).toBe(0);
        expect(gpu.stats.commandEncoderSubmits).toBe(1); // initial reset()

        // Enqueue 100 mixed 1Q, 2Q, 3Q, QFT, WHT gates with zero flush/readback
        for (let i = 0; i < 20; i++) {
          const q0 = i % numQubits;
          const q1 = (i + 1) % numQubits;
          const q2 = (i + 2) % numQubits;
          gpu.h(q0).rx(q1, 0.13 * (i + 1)).rz(q2, -0.21 * (i + 1)).cnot(q0, q1).toffoli(q0, q1, q2);
          cpu.h(q0).rx(q1, 0.13 * (i + 1)).rz(q2, -0.21 * (i + 1)).cnot(q0, q1).toffoli(q0, q1, q2);
        }
        gpu.qft([0, 1, 2, 3]).hadamardAll();
        cpu.qft([0, 1, 2, 3]).hadamardAll();

        // Still queued — 0 submits since create(), 0 buffer allocs, 0 mapAsync
        expect(createBufferSpy.mock.calls.length).toBe(buffersAfterCreate);
        expect(mapAsyncCalls).toBe(0);
        expect(gpu.stats.readbackCount).toBe(0);
        expect(gpu.stats.intermediateReadbacks).toBe(0);

        gpu.flush();

        // Exactly 1 additional encoder submit for all 100+ gates, STILL 0 readbacks & 0 new buffers
        expect(gpu.stats.commandEncoderSubmits).toBe(2);
        expect(createBufferSpy.mock.calls.length).toBe(buffersAfterCreate);
        expect(mapAsyncCalls).toBe(0);
        expect(gpu.stats.readbackCount).toBe(0);
        expect(gpu.stats.intermediateReadbacks).toBe(0);

        // Final download: 1 readback
        const amps = await gpu.download();
        expect(mapAsyncCalls).toBe(1);
        expect(gpu.stats.readbackCount).toBe(1);
        expect(gpu.stats.intermediateReadbacks).toBe(0);
        expect(maxAmplitudeError(amps, cpu.amp)).toBeLessThan(1e-11);
      } finally {
        gpu.dispose();
      }
    } finally {
      createBufferSpy.mockRestore();
    }
  });

  it('auto-flushes UniformRingBuffer cleanly on wrap-around without losing state accuracy', async () => {
    const numQubits = 4;
    const gpu = await WebGPUQuantumState.create(numQubits, {
      deviceContext: ctx,
      precision: 'df64',
      uniformRingSlots: 16,
    });
    const cpu = new CpuStateOracle(numQubits);

    try {
      expect(gpu.uniformRingCapacity).toBe(16);
      for (let i = 0; i < 60; i++) {
        const q0 = i % numQubits;
        const q1 = (i + 1) % numQubits;
        gpu.ry(q0, 0.17 * (i + 1)).cphase(q0, q1, 0.11 * (i + 1));
        cpu.ry(q0, 0.17 * (i + 1)).cphase(q0, q1, 0.11 * (i + 1));
      }
      expect(gpu.stats.ringFlushes).toBeGreaterThanOrEqual(7); // 120 ops across 16 slots

      const amps = await gpu.download();
      expect(maxAmplitudeError(amps, cpu.amp)).toBeLessThan(1e-11);
    } finally {
      gpu.dispose();
    }
  });

  it('computes 2D workgroup grids beyond 65535 and runs multi-stage GPU reductions at n = 17 qubits', async () => {
    const grid25 = computeDispatchGrid(1 << 24, 256, 65535);
    expect(grid25.totalWorkgroups).toBe(65536);
    expect(grid25.wgX).toBe(65535);
    expect(grid25.wgY).toBe(2);

    const gridLarge = computeWorkgroupGrid(200000, 65535);
    expect(gridLarge.wgX).toBe(65535);
    expect(gridLarge.wgY).toBe(4);

    // n = 17 -> 131,072 amplitudes -> 512 workgroups > 256 -> exercises 2-stage k_reduce_sum_scalars!
    const gpu = await WebGPUQuantumState.create(17, {
      deviceContext: ctx,
      precision: 'df64',
    });
    try {
      gpu.hadamardAll().rz(0, 0.42).cnot(0, 16);
      const ns = await gpu.normSq();
      const ez0 = await gpu.expectationZ(0);
      const ez16 = await gpu.expectationZ(16);
      const zz = await gpu.correlationZZ(0, 16);

      expect(Math.abs(ns - 1.0)).toBeLessThan(1e-11);
      expect(Math.abs(ez0)).toBeLessThan(1e-11);
      expect(Math.abs(ez16)).toBeLessThan(1e-11);
      expect(Math.abs(zz)).toBeLessThan(1e-11);
    } finally {
      gpu.dispose();
    }
  });

  it('exposes device limits, rejects oversized qubit allocations, and supports injected devices', async () => {
    expect(ctx.capabilities.maxBufferSize).toBeGreaterThanOrEqual(268435456);
    expect(ctx.capabilities.maxStorageBufferBindingSize).toBeGreaterThanOrEqual(134217728);
    expect(ctx.capabilities.minUniformBufferOffsetAlignment).toBeGreaterThanOrEqual(256);
    expect(ctx.capabilities.maxQubitsDF64).toBeGreaterThanOrEqual(23);
    expect(ctx.capabilities.maxQubitsF32).toBeGreaterThanOrEqual(24);

    await expect(
      WebGPUQuantumState.create(29, { deviceContext: ctx, precision: 'df64' })
    ).rejects.toThrow(RangeError);

    const injected = await createWebGPUDevice({
      device: ctx.device,
      adapter: ctx.adapter ?? undefined,
    });
    expect(injected.source).toBe('injected');
    expect(injected.device).toBe(ctx.device);
    injected.dispose();

    // Original device remains healthy after injected wrapper disposal
    const probe = await WebGPUQuantumState.create(2, { deviceContext: ctx });
    probe.h(0).cnot(0, 1);
    expect(await probe.correlationZZ(0, 1)).toBeCloseTo(1.0, 12);
    probe.dispose();
  });

  it('reference-counts owned deviceContext across clone() and disposes buffers on fromAmplitudes length error', async () => {
    // 1. Owned deviceContext (created without external deviceContext) must survive original.dispose() while clone is live
    const s1 = await WebGPUQuantumState.create(2);
    const destroySpy = vi.spyOn(s1.device, 'destroy');
    let s2: WebGPUQuantumState | null = null;
    try {
      s1.h(0).cnot(0, 1);
      s2 = s1.clone();
      s1.dispose();
      s1.dispose(); // idempotent double-dispose must only decrement refCount once
      expect(destroySpy).not.toHaveBeenCalled();
      expect(await s2.correlationZZ(0, 1)).toBeCloseTo(1.0, 12);
    } finally {
      s1.dispose();
      s2?.dispose();
    }
    expect(destroySpy).toHaveBeenCalledTimes(1);
    destroySpy.mockRestore();

    // 2. External deviceContext is never destroyed on clone/original dispose
    const extDestroySpy = vi.spyOn(ctx.device, 'destroy');
    const ext1 = await WebGPUQuantumState.create(2, { deviceContext: ctx });
    const ext2 = ext1.clone();
    ext1.dispose();
    ext2.dispose();
    expect(extDestroySpy).not.toHaveBeenCalled();
    extDestroySpy.mockRestore();

    // 3. fromAmplitudes destroys allocated GPUBuffers when upload() throws on wrong-length input
    const createdBuffers: GPUBuffer[] = [];
    const origCreate = ctx.device.createBuffer.bind(ctx.device);
    const createSpy = vi
      .spyOn(ctx.device, 'createBuffer')
      .mockImplementation((desc: GPUBufferDescriptor) => {
        const buf = origCreate(desc);
        vi.spyOn(buf, 'destroy');
        createdBuffers.push(buf);
        return buf;
      });
    try {
      await expect(
        WebGPUQuantumState.fromAmplitudes(2, new Float64Array(4), { deviceContext: ctx })
      ).rejects.toThrow(RangeError);
      expect(createdBuffers.length).toBeGreaterThan(0);
      for (const buf of createdBuffers) {
        expect(buf.destroy).toHaveBeenCalledTimes(1);
      }
    } finally {
      createSpy.mockRestore();
    }
  });
});
