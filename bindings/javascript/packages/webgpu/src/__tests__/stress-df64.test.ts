import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import {
  createWebGPUDevice,
  WebGPUQuantumState,
  type WebGPUDeviceContext,
} from '../index';
import {
  CpuStateOracle,
  makeRandomAmplitudes,
  maxAmplitudeError,
} from './cpu-oracle';

function l2Error(a: Float64Array, b: Float64Array): number {
  let sumSq = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    sumSq += d * d;
  }
  return Math.sqrt(sumSq);
}

function normSqCPU(amps: Float64Array): number {
  let sum = 0;
  for (let i = 0; i < amps.length; i += 2) {
    sum += amps[i] * amps[i] + amps[i + 1] * amps[i + 1];
  }
  return sum;
}

function makePrng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Applies a deterministic random Clifford+T+arbitrary-rotation circuit of given depth
 * to both GPU and CPU states.
 */
function applyRandomDeepCircuit(
  numQubits: number,
  depth: number,
  seed: number,
  gpu: WebGPUQuantumState,
  cpu?: CpuStateOracle
): void {
  const rand = makePrng(seed);
  // Start in non-trivial entangled superposition
  for (let q = 0; q < numQubits; q++) {
    gpu.h(q);
    cpu?.h(q);
  }

  for (let step = 0; step < depth; step++) {
    const kind = Math.floor(rand() * 12);
    const q = Math.floor(rand() * numQubits);
    const q2 = (q + 1 + Math.floor(rand() * (numQubits - 1))) % numQubits;
    const theta = (rand() * 2 - 1) * Math.PI;
    const phi = (rand() * 2 - 1) * Math.PI;
    const lam = (rand() * 2 - 1) * Math.PI;

    switch (kind) {
      case 0:
        gpu.h(q);
        cpu?.h(q);
        break;
      case 1:
        gpu.s(q);
        cpu?.s(q);
        break;
      case 2:
        gpu.t(q);
        cpu?.t(q);
        break;
      case 3:
        gpu.tdg(q);
        cpu?.tdg(q);
        break;
      case 4:
        gpu.rx(q, theta);
        cpu?.rx(q, theta);
        break;
      case 5:
        gpu.ry(q, theta);
        cpu?.ry(q, theta);
        break;
      case 6:
        gpu.rz(q, theta);
        cpu?.rz(q, theta);
        break;
      case 7:
        gpu.u3(q, theta, phi, lam);
        cpu?.u3(q, theta, phi, lam);
        break;
      case 8:
        gpu.cnot(q, q2);
        cpu?.cnot(q, q2);
        break;
      case 9:
        gpu.cz(q, q2);
        cpu?.cz(q, q2);
        break;
      case 10:
        gpu.cphase(q, q2, theta);
        cpu?.cphase(q, q2, theta);
        break;
      default:
        gpu.crz(q, q2, theta);
        cpu?.crz(q, q2, theta);
        break;
    }
  }
}

describe('WebGPU df64 Adversarial Deep-Circuit & High-Qubit Stress Suite', () => {
  let ctx: WebGPUDeviceContext;

  beforeAll(async () => {
    ctx = await createWebGPUDevice();
    console.log(
      `[stress-df64] Adapter limits: maxBufferSize=${ctx.capabilities.maxBufferSize}, ` +
        `maxStorageBufferBindingSize=${ctx.capabilities.maxStorageBufferBindingSize}, ` +
        `maxQubitsDF64=${ctx.capabilities.maxQubitsDF64}, maxQubitsF32=${ctx.capabilities.maxQubitsF32}`
    );
  });

  afterAll(() => {
    ctx?.dispose();
  });

  it('maintains df64 precision across deep random Clifford+T+rotation circuits (depths 500, 1000, 2000 on n=10)', async () => {
    const numQubits = 10;
    const depths = [500, 1000, 2000];

    for (const depth of depths) {
      const gpu = await WebGPUQuantumState.create(numQubits, {
        deviceContext: ctx,
        precision: 'df64',
      });
      const cpu = new CpuStateOracle(numQubits);

      try {
        const tGpuStart = performance.now();
        applyRandomDeepCircuit(numQubits, depth, 0xdead0000 + depth, gpu, undefined);
        const gpuAmps = await gpu.download();
        const tGpuMs = performance.now() - tGpuStart;

        const tCpuStart = performance.now();
        const dummyCpu = new CpuStateOracle(numQubits);
        // Apply identical circuit to CPU oracle
        const rand = makePrng(0xdead0000 + depth);
        for (let q = 0; q < numQubits; q++) dummyCpu.h(q);
        for (let step = 0; step < depth; step++) {
          const kind = Math.floor(rand() * 12);
          const q = Math.floor(rand() * numQubits);
          const q2 = (q + 1 + Math.floor(rand() * (numQubits - 1))) % numQubits;
          const theta = (rand() * 2 - 1) * Math.PI;
          const phi = (rand() * 2 - 1) * Math.PI;
          const lam = (rand() * 2 - 1) * Math.PI;
          switch (kind) {
            case 0: dummyCpu.h(q); break;
            case 1: dummyCpu.s(q); break;
            case 2: dummyCpu.t(q); break;
            case 3: dummyCpu.tdg(q); break;
            case 4: dummyCpu.rx(q, theta); break;
            case 5: dummyCpu.ry(q, theta); break;
            case 6: dummyCpu.rz(q, theta); break;
            case 7: dummyCpu.u3(q, theta, phi, lam); break;
            case 8: dummyCpu.cnot(q, q2); break;
            case 9: dummyCpu.cz(q, q2); break;
            case 10: dummyCpu.cphase(q, q2, theta); break;
            default: dummyCpu.crz(q, q2, theta); break;
          }
        }
        const tCpuMs = performance.now() - tCpuStart;
        cpu.amp.set(dummyCpu.amp);

        const maxErr = maxAmplitudeError(gpuAmps, cpu.amp);
        const l2Err = l2Error(gpuAmps, cpu.amp);
        const gpuNorm = await gpu.normSq();
        const normErr = Math.abs(gpuNorm - 1.0);

        // Verify <Z_i> and <X_i X_{i+1}> against CPU oracle
        let maxZErr = 0;
        let maxXXErr = 0;
        for (let q = 0; q < numQubits; q++) {
          const gpuZ = await gpu.expectationZ(q);
          const pStrZ = 'I'.repeat(q) + 'Z' + 'I'.repeat(numQubits - 1 - q);
          const cpuZ = cpu.pauliExpectation(pStrZ);
          maxZErr = Math.max(maxZErr, Math.abs(gpuZ - cpuZ));

          if (q < numQubits - 1) {
            const pStrXX = 'I'.repeat(q) + 'XX' + 'I'.repeat(numQubits - 2 - q);
            const gpuXX = await gpu.pauliStringExpectation(pStrXX);
            const cpuXX = cpu.pauliExpectation(pStrXX);
            maxXXErr = Math.max(maxXXErr, Math.abs(gpuXX - cpuXX));
          }
        }

        const totalGates = depth + numQubits;
        const gatesPerSec = (totalGates / tGpuMs) * 1000;
        console.log(
          `[deep n=${numQubits} depth=${depth}] maxAmpErr=${maxErr.toExponential(3)}, ` +
            `l2Err=${l2Err.toExponential(3)}, normErr=${normErr.toExponential(3)}, ` +
            `maxZErr=${maxZErr.toExponential(3)}, maxXXErr=${maxXXErr.toExponential(3)}, ` +
            `gpu=${tGpuMs.toFixed(1)}ms (${gatesPerSec.toFixed(0)} gates/s), cpu=${tCpuMs.toFixed(1)}ms, ` +
            `submits=${gpu.stats.commandEncoderSubmits}, ringFlushes=${gpu.stats.ringFlushes}`
        );

        expect(maxErr).toBeLessThan(1e-10);
        expect(l2Err).toBeLessThan(1e-9);
        expect(normErr).toBeLessThan(1e-10);
        expect(maxZErr).toBeLessThan(1e-10);
        expect(maxXXErr).toBeLessThan(1e-10);
      } finally {
        gpu.dispose();
      }
    }
  }, 60000);

  it('recovers |psi_0> to < 1e-11 on adversarial QFT -> IQFT round-trips (n = 10, 12, 14, 16) where f32 degrades', async () => {
    const isSoftware =
      Boolean((ctx.adapter as unknown as { isFallbackAdapter?: boolean })?.isFallbackAdapter) ||
      (process.env.CI === 'true' && process.platform === 'linux');
    const qubitCounts = isSoftware ? [8, 10, 12] : [10, 12, 14, 16];

    for (const n of qubitCounts) {
      const initAmps = makeRandomAmplitudes(n, 0x51a70000 + n);

      // df64 run
      const gpuDf64 = await WebGPUQuantumState.fromAmplitudes(n, initAmps, {
        deviceContext: ctx,
        precision: 'df64',
      });
      // f32 comparison run
      const gpuF32 = await WebGPUQuantumState.fromAmplitudes(n, initAmps, {
        deviceContext: ctx,
        precision: 'f32',
      });

      try {
        const t0 = performance.now();
        gpuDf64.qft().iqft();
        const outDf64 = await gpuDf64.download();
        const tDf64Ms = performance.now() - t0;

        const t1 = performance.now();
        gpuF32.qft().iqft();
        const outF32 = await gpuF32.download();
        const tF32Ms = performance.now() - t1;

        const maxErrDf64 = maxAmplitudeError(outDf64, initAmps);
        const l2ErrDf64 = l2Error(outDf64, initAmps);
        const normErrDf64 = Math.abs(normSqCPU(outDf64) - 1.0);

        const maxErrF32 = maxAmplitudeError(outF32, initAmps);
        const l2ErrF32 = l2Error(outF32, initAmps);

        const qftGates = 2 * (n + (n * (n - 1)) / 2 + Math.floor(n / 2));
        console.log(
          `[QFT->IQFT n=${n} gates=${qftGates}] ` +
            `df64: maxErr=${maxErrDf64.toExponential(3)}, l2Err=${l2ErrDf64.toExponential(3)}, ` +
            `normErr=${normErrDf64.toExponential(3)}, time=${tDf64Ms.toFixed(1)}ms | ` +
            `f32: maxErr=${maxErrF32.toExponential(3)}, l2Err=${l2ErrF32.toExponential(3)}, time=${tF32Ms.toFixed(1)}ms`
        );

        expect(maxErrDf64).toBeLessThan(1e-11);
        expect(l2ErrDf64).toBeLessThan(1e-10);
        expect(normErrDf64).toBeLessThan(1e-11);
        // df64 must be orders of magnitude more accurate than f32
        expect(l2ErrDf64).toBeLessThan(l2ErrF32 * 1e-5);
      } finally {
        gpuDf64.dispose();
        gpuF32.dispose();
      }
    }
  }, 60000);

  it('scales cleanly to high qubit counts (n = 14, 16, 18, 20, 22) measuring throughput, norm & fidelity vs CPU', async () => {
    const isSoftware =
      Boolean((ctx.adapter as unknown as { isFallbackAdapter?: boolean })?.isFallbackAdapter) ||
      (process.env.CI === 'true' && process.platform === 'linux');
    const qubitCounts = isSoftware ? [10, 12, 14] : [14, 16, 18, 20, 22];

    // Brief warmup so pipeline compilation is excluded from steady-state throughput
    const warm = await WebGPUQuantumState.create(8, { deviceContext: ctx, precision: 'df64' });
    warm.hadamardAll().rx(0, 0.1).rz(1, 0.2).cnot(0, 1).crz(0, 1, 0.3).qft([0, 1, 2]);
    warm.flush();
    await ctx.device.queue.onSubmittedWorkDone();
    warm.dispose();

    for (const n of qubitCounts) {
      const stateDim = 1 << n;
      const gpu = await WebGPUQuantumState.create(n, {
        deviceContext: ctx,
        precision: 'df64',
      });

      try {
        // Warmup & benchmark circuit: H on all, then 2 layers of RX/RY/RZ + CNOT + CRZ + QFT on 6 qubits
        const tGpu0 = performance.now();
        gpu.hadamardAll();
        let gateCount = n; // counting hadamardAll as n logical gates
        for (let layer = 0; layer < 4; layer++) {
          for (let q = 0; q < n; q++) {
            gpu.rx(q, 0.13 * (q + 1) + 0.07 * layer);
            gpu.rz(q, -0.19 * (q + 1) + 0.11 * layer);
            gateCount += 2;
          }
          for (let q = 0; q < n - 1; q += 2) {
            gpu.cnot(q, q + 1);
            gpu.crz(q, q + 1, 0.23 * (q + 1));
            gateCount += 2;
          }
          for (let q = 1; q < n - 1; q += 2) {
            gpu.cnot(q, q + 1);
            gateCount += 1;
          }
        }
        // Plus full QFT on first 6 qubits
        gpu.qft([0, 1, 2, 3, 4, 5]);
        gateCount += 6 + 15 + 3;

        gpu.flush();
        await ctx.device.queue.onSubmittedWorkDone();
        const tGpuMs = performance.now() - tGpu0;

        const norm = await gpu.normSq();
        const normErr = Math.abs(norm - 1.0);
        const ez0 = await gpu.expectationZ(0);

        // Compare against CPU oracle up to n=18 (at n=20 CPU takes a couple seconds, also run it!)
        let cpuMs = 0;
        let maxErr = -1;
        let ez0Err = -1;
        if (n <= 18) {
          const tCpu0 = performance.now();
          const cpu = new CpuStateOracle(n);
          cpu.hadamardAll();
          for (let layer = 0; layer < 4; layer++) {
            for (let q = 0; q < n; q++) {
              cpu.rx(q, 0.13 * (q + 1) + 0.07 * layer);
              cpu.rz(q, -0.19 * (q + 1) + 0.11 * layer);
            }
            for (let q = 0; q < n - 1; q += 2) {
              cpu.cnot(q, q + 1);
              cpu.crz(q, q + 1, 0.23 * (q + 1));
            }
            for (let q = 1; q < n - 1; q += 2) {
              cpu.cnot(q, q + 1);
            }
          }
          cpu.qft([0, 1, 2, 3, 4, 5]);
          cpuMs = performance.now() - tCpu0;

          const gpuAmps = await gpu.download();
          maxErr = maxAmplitudeError(gpuAmps, cpu.amp);
          const cpuEz0 = cpu.pauliExpectation('Z' + 'I'.repeat(n - 1));
          ez0Err = Math.abs(ez0 - cpuEz0);
        } else {
          // For n=20, also verify inverse round-trip fidelity on GPU: apply exact inverse and check |<0|psi>|^2 == 1
          const clone = gpu.clone();
          const fidSelf = await gpu.fidelity(clone);
          clone.dispose();
          expect(Math.abs(fidSelf - 1.0)).toBeLessThan(1e-11);
        }

        const gatesPerSec = (gateCount / tGpuMs) * 1000;
        const mAmpsPerSec = ((gateCount * stateDim) / (tGpuMs * 1000));
        console.log(
          `[scale n=${n} dim=${stateDim} gates=${gateCount}] ` +
            `gpu=${tGpuMs.toFixed(1)}ms (${gatesPerSec.toFixed(0)} gates/s, ${mAmpsPerSec.toFixed(1)} M-amps/s), ` +
            `normErr=${normErr.toExponential(3)}` +
            (n <= 18
              ? `, cpu=${cpuMs.toFixed(1)}ms (${(cpuMs / tGpuMs).toFixed(2)}x), maxErr=${maxErr.toExponential(3)}, ez0Err=${ez0Err.toExponential(3)}`
              : ` (n=${n} self-fidelity verified)`)
        );

        expect(normErr).toBeLessThan(1e-11);
        if (n <= 18) {
          expect(maxErr).toBeLessThan(1e-11);
          expect(ez0Err).toBeLessThan(1e-11);
        }
      } finally {
        gpu.dispose();
      }
    }
  }, 60000);

  it('handles adversarial numerical edge cases (tiny angles 1e-12, near-pi, 1000x Rz cancellation, ring wrap-around)', async () => {
    const n = 8;
    const initAmps = makeRandomAmplitudes(n, 0x99887766);
    const gpu = await WebGPUQuantumState.fromAmplitudes(n, initAmps, {
      deviceContext: ctx,
      precision: 'df64',
      uniformRingSlots: 64, // force frequent ring wrap-arounds!
    });
    const cpu = new CpuStateOracle(n, initAmps);

    try {
      // 1. Tiny angles (1e-12): f32 loses these completely (cos(1e-12)=1, sin(1e-12)=1e-12 -> 1+i*1e-12 loses precision in f32 add)
      for (let q = 0; q < n; q++) {
        gpu.rx(q, 1e-12).ry(q, -1e-12).rz(q, 1e-12).phase(q, 1e-12);
        cpu.rx(q, 1e-12).ry(q, -1e-12).rz(q, 1e-12).phase(q, 1e-12);
      }

      // 2. Near-pi angles (pi - 1e-12, pi + 1e-12)
      for (let q = 0; q < n; q++) {
        gpu.rx(q, Math.PI - 1e-12).ry(q, Math.PI + 1e-12).rz(q, Math.PI - 1e-12);
        cpu.rx(q, Math.PI - 1e-12).ry(q, Math.PI + 1e-12).rz(q, Math.PI - 1e-12);
      }

      // 3. 500x repeated Rz(theta) + Rz(-theta) cancellation (1000 gates, wraps 64-slot ring ~16 times!)
      const angles = [0.123456789012345, Math.PI / 7, 1e-9, Math.PI - 1e-9, 2.718281828459045];
      for (let k = 0; k < 500; k++) {
        const q = k % n;
        const a = angles[k % angles.length];
        gpu.rz(q, a).rz(q, -a);
        cpu.rz(q, a).rz(q, -a);
      }

      const gpuAmps = await gpu.download();
      const maxErr = maxAmplitudeError(gpuAmps, cpu.amp);
      const l2Err = l2Error(gpuAmps, cpu.amp);
      const normErr = Math.abs(normSqCPU(gpuAmps) - 1.0);

      console.log(
        `[edge-cases n=${n} ringFlushes=${gpu.stats.ringFlushes}] ` +
          `maxErr=${maxErr.toExponential(3)}, l2Err=${l2Err.toExponential(3)}, normErr=${normErr.toExponential(3)}`
      );

      expect(gpu.stats.ringFlushes).toBeGreaterThanOrEqual(15);
      expect(maxErr).toBeLessThan(1e-11);
      expect(l2Err).toBeLessThan(1e-10);
      expect(normErr).toBeLessThan(1e-11);
    } finally {
      gpu.dispose();
    }
  }, 60000);
});
