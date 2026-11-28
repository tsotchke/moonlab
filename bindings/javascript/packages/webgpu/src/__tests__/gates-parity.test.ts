import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import {
  createWebGPUDevice,
  WebGPUMpsKernels,
  WebGPUQuantumState,
  type WebGPUDeviceContext,
} from '../index';
import { CpuStateOracle, makeRandomAmplitudes, maxAmplitudeError } from './cpu-oracle';

describe('Full Gate, Reduction, Measurement & MPS Parity vs Float64 CPU Oracle', () => {
  let ctx: WebGPUDeviceContext;

  beforeAll(async () => {
    ctx = await createWebGPUDevice();
  });

  afterAll(() => {
    ctx?.dispose();
  });

  it('verifies RZ(+theta) sign matches src/quantum/gates.c:488-489 (diag(e^{-i*theta/2}, e^{+i*theta/2}))', async () => {
    const theta = Math.PI * 0.5; // +pi/2 -> |+> becomes (e^{-i pi/4}|0> + e^{+i pi/4}|1>)/sqrt(2)
    const gpu = await WebGPUQuantumState.create(1, { deviceContext: ctx, precision: 'df64' });
    const cpu = new CpuStateOracle(1);
    try {
      gpu.h(0).rz(0, theta);
      cpu.h(0).rz(0, theta);

      const amps = await gpu.download();
      expect(maxAmplitudeError(amps, cpu.amp)).toBeLessThan(1e-13);

      // Explicitly verify sign of imaginary parts (NOT negated!)
      // amp[0] = (cos(pi/4) - i*sin(pi/4))/sqrt(2) = 0.5 - 0.5i
      // amp[1] = (cos(pi/4) + i*sin(pi/4))/sqrt(2) = 0.5 + 0.5i
      expect(amps[0]).toBeCloseTo(0.5, 12);
      expect(amps[1]).toBeCloseTo(-0.5, 12);
      expect(amps[2]).toBeCloseTo(0.5, 12);
      expect(amps[3]).toBeCloseTo(0.5, 12);
    } finally {
      gpu.dispose();
    }
  });

  it('matches CPU oracle for all 1Q gates (H, X, Y, Z, S, Sdg, T, Tdg, RX, RY, RZ, Phase, U3, apply1Q)', async () => {
    const numQubits = 4;
    const init = makeRandomAmplitudes(numQubits, 101);
    const gpu = await WebGPUQuantumState.fromAmplitudes(numQubits, init, {
      deviceContext: ctx,
      precision: 'df64',
    });
    const cpu = new CpuStateOracle(numQubits, init);

    try {
      gpu.h(0).x(1).y(2).z(3);
      cpu.h(0).x(1).y(2).z(3);

      gpu.s(0).sdg(1).t(2).tdg(3);
      cpu.s(0).sdg(1).t(2).tdg(3);

      gpu.rx(0, 1.2345).ry(1, -0.8765).rz(2, 2.3456).phase(3, -1.1111);
      cpu.rx(0, 1.2345).ry(1, -0.8765).rz(2, 2.3456).phase(3, -1.1111);

      gpu.u3(1, 0.71, -1.42, 2.05);
      cpu.u3(1, 0.71, -1.42, 2.05);

      // Arbitrary unitary matrix (normalized rotation-like 2x2)
      const c = Math.cos(0.41);
      const s = Math.sin(0.41);
      const custom1q = new Float64Array([
        c, 0,
        0, -s,
        Math.sin(0.3) * s, -Math.cos(0.3) * s,
        Math.cos(0.3) * c, Math.sin(0.3) * c,
      ]);
      gpu.apply1Q(2, custom1q);
      cpu.apply1Q(2, custom1q[0], custom1q[1], custom1q[2], custom1q[3], custom1q[4], custom1q[5], custom1q[6], custom1q[7]);

      const gpuAmps = await gpu.download();
      expect(maxAmplitudeError(gpuAmps, cpu.amp)).toBeLessThan(1e-12);
    } finally {
      gpu.dispose();
    }
  });

  it('matches CPU oracle for all 2Q gates & apply2Q in BOTH q1 < q2 and q1 > q2 orderings (bit0=q1, bit1=q2)', async () => {
    const numQubits = 4;
    const init = makeRandomAmplitudes(numQubits, 202);
    const gpu = await WebGPUQuantumState.fromAmplitudes(numQubits, init, {
      deviceContext: ctx,
      precision: 'df64',
    });
    const cpu = new CpuStateOracle(numQubits, init);

    // Non-symmetric 4x4 unitary (permutes & rotates |01> vs |10> asymmetrically)
    const a = Math.SQRT1_2;
    const p = 0.63;
    const mat4x4 = new Float64Array(32);
    // Row 0: |00> -> |00>
    mat4x4[0] = 1;
    // Row 1 (q1=1, q2=0): a*|01> + a*e^{ip}|10>
    mat4x4[(1 * 4 + 1) * 2] = a;
    mat4x4[(1 * 4 + 2) * 2] = a * Math.cos(p);
    mat4x4[(1 * 4 + 2) * 2 + 1] = a * Math.sin(p);
    // Row 2 (q1=0, q2=1): a*|01> - a*e^{ip}|10>
    mat4x4[(2 * 4 + 1) * 2] = a;
    mat4x4[(2 * 4 + 2) * 2] = -a * Math.cos(p);
    mat4x4[(2 * 4 + 2) * 2 + 1] = -a * Math.sin(p);
    // Row 3: |11> -> i*|11>
    mat4x4[(3 * 4 + 3) * 2 + 1] = 1;

    try {
      // q1 < q2
      gpu.cnot(0, 3).cz(1, 2).cy(0, 2).swap(1, 3).cphase(0, 1, 0.77);
      cpu.cnot(0, 3).cz(1, 2).cy(0, 2).swap(1, 3).cphase(0, 1, 0.77);

      gpu.crx(0, 2, 0.51).cry(1, 3, -0.62).crz(0, 3, 1.15);
      cpu.crx(0, 2, 0.51).cry(1, 3, -0.62).crz(0, 3, 1.15);

      gpu.apply2Q(0, 2, mat4x4);
      cpu.apply2Q(0, 2, mat4x4);

      // q1 > q2 (strictly asymmetric test!)
      gpu.cnot(3, 0).cz(2, 1).cy(3, 1).swap(3, 0).cp(2, 0, -0.91);
      cpu.cnot(3, 0).cz(2, 1).cy(3, 1).swap(3, 0).cphase(2, 0, -0.91);

      gpu.crx(3, 1, -0.44).cry(2, 0, 0.88).crz(3, 0, -1.37);
      cpu.crx(3, 1, -0.44).cry(2, 0, 0.88).crz(3, 0, -1.37);

      gpu.apply2Q(3, 1, mat4x4);
      cpu.apply2Q(3, 1, mat4x4);

      const gpuAmps = await gpu.download();
      expect(maxAmplitudeError(gpuAmps, cpu.amp)).toBeLessThan(1e-12);
    } finally {
      gpu.dispose();
    }
  });

  it('matches CPU oracle for 3Q, MCX, MCZ, QFT/IQFT, and Grover search', async () => {
    const numQubits = 5;
    const init = makeRandomAmplitudes(numQubits, 303);
    const gpu = await WebGPUQuantumState.fromAmplitudes(numQubits, init, {
      deviceContext: ctx,
      precision: 'df64',
    });
    const cpu = new CpuStateOracle(numQubits, init);

    try {
      gpu.toffoli(4, 1, 2).ccx(0, 3, 1).fredkin(3, 0, 4).cswap(1, 4, 2);
      cpu.toffoli(4, 1, 2).toffoli(0, 3, 1).fredkin(3, 0, 4).fredkin(1, 4, 2);

      gpu.mcx([0, 2, 4], 1).mcz([1, 2, 3, 4]);
      cpu.mcx([0, 2, 4], 1).mcz([1, 2, 3, 4]);

      gpu.qft([4, 2, 0]);
      cpu.qft([4, 2, 0]);

      const afterQft = await gpu.download();
      expect(maxAmplitudeError(afterQft, cpu.amp)).toBeLessThan(1e-12);

      // IQFT must invert QFT
      gpu.iqft([4, 2, 0]);
      cpu.iqft([4, 2, 0]);
      const afterIqft = await gpu.download();
      expect(maxAmplitudeError(afterIqft, cpu.amp)).toBeLessThan(1e-12);
    } finally {
      gpu.dispose();
    }

    // Grover amplitude amplification on n = 4 (markedState = 11, 3 iterations -> P > 0.96)
    const grover = await WebGPUQuantumState.create(4, {
      deviceContext: ctx,
      precision: 'df64',
    });
    try {
      const marked = 11;
      grover.hadamardAll();
      for (let iter = 0; iter < 3; iter++) {
        grover.groverOracle(marked).groverDiffusion();
      }
      const pMarked = await grover.probability(marked);
      expect(pMarked).toBeGreaterThan(0.96);
    } finally {
      grover.dispose();
    }
  });

  it('verifies true Walsh-Hadamard hadamardAll uniform superposition & involution (H^n H^n = I) for n = 1..14', async () => {
    for (const n of [1, 2, 4, 8, 9, 12, 14]) {
      // 1. Uniform superposition from |0...0>
      const zeroState = await WebGPUQuantumState.create(n, {
        deviceContext: ctx,
        precision: 'df64',
      });
      try {
        zeroState.hadamardAll();
        const amps = await zeroState.download();
        const expected = Math.pow(Math.SQRT1_2, n);
        let maxSuperErr = 0;
        for (let i = 0; i < 1 << n; i++) {
          const err = Math.hypot(amps[i * 2] - expected, amps[i * 2 + 1]);
          if (err > maxSuperErr) maxSuperErr = err;
        }
        expect(maxSuperErr).toBeLessThan(1e-12);
      } finally {
        zeroState.dispose();
      }

      // 2. Involution on random complex amplitudes: H^{\otimes n} H^{\otimes n} |psi> == |psi>
      const init = makeRandomAmplitudes(n, 400 + n);
      const randState = await WebGPUQuantumState.fromAmplitudes(n, init, {
        deviceContext: ctx,
        precision: 'df64',
      });
      try {
        randState.hadamardAll().hadamardAll();
        const out = await randState.download();
        expect(maxAmplitudeError(out, init)).toBeLessThan(1e-12);
      } finally {
        randState.dispose();
      }
    }
  });

  it('matches CPU oracle for all reductions, Pauli expectations, innerProduct, normalize, measure & measureAll', async () => {
    const numQubits = 4;
    const init = makeRandomAmplitudes(numQubits, 505);
    const gpu = await WebGPUQuantumState.fromAmplitudes(numQubits, init, {
      deviceContext: ctx,
      precision: 'df64',
    });
    const cpu = new CpuStateOracle(numQubits, init);

    const otherInit = makeRandomAmplitudes(numQubits, 606);
    const gpuOther = await WebGPUQuantumState.fromAmplitudes(numQubits, otherInit, {
      deviceContext: ctx,
      precision: 'df64',
    });

    try {
      const probs = await gpu.getProbabilities();
      for (let i = 0; i < 1 << numQubits; i++) {
        const cpuP = cpu.amp[i * 2] ** 2 + cpu.amp[i * 2 + 1] ** 2;
        expect(Math.abs(probs[i] - cpuP)).toBeLessThan(1e-13);
      }
      expect(Math.abs((await gpu.probability(5)) - probs[5])).toBeLessThan(1e-15);
      expect(Math.abs((await gpu.normSq()) - 1.0)).toBeLessThan(1e-12);
      expect(Math.abs((await gpu.purity()) - 1.0)).toBeLessThan(1e-12);

      // Entropy
      let cpuEntropy = 0;
      for (let i = 0; i < probs.length; i++) {
        if (probs[i] > 1e-15) cpuEntropy -= probs[i] * Math.log2(probs[i]);
      }
      expect(Math.abs((await gpu.entropy()) - cpuEntropy)).toBeLessThan(1e-12);

      // Single-qubit expectations & probabilityOne/Zero
      for (let q = 0; q < numQubits; q++) {
        const pStrZ = 'I'.repeat(q) + 'Z' + 'I'.repeat(numQubits - 1 - q);
        const pStrX = 'I'.repeat(q) + 'X' + 'I'.repeat(numQubits - 1 - q);
        const pStrY = 'I'.repeat(q) + 'Y' + 'I'.repeat(numQubits - 1 - q);
        const ezCpu = cpu.pauliExpectation(pStrZ);
        const exCpu = cpu.pauliExpectation(pStrX);
        const eyCpu = cpu.pauliExpectation(pStrY);

        expect(Math.abs((await gpu.expectationZ(q)) - ezCpu)).toBeLessThan(1e-12);
        expect(Math.abs((await gpu.expectationX(q)) - exCpu)).toBeLessThan(1e-12);
        expect(Math.abs((await gpu.expectationY(q)) - eyCpu)).toBeLessThan(1e-12);
        expect(
          Math.abs((await gpu.probabilityOne(q)) + (await gpu.probabilityZero(q)) - 1.0)
        ).toBeLessThan(1e-12);
      }

      // correlationZZ & multi-Y Pauli strings (1, 2, 3, 4 Y's)
      expect(
        Math.abs((await gpu.correlationZZ(0, 3)) - cpu.pauliExpectation('ZIIZ'))
      ).toBeLessThan(1e-12);
      for (const pStr of ['YIXZ', 'YYIZ', 'YYYX', 'YYYY', 'XYZI']) {
        expect(
          Math.abs((await gpu.pauliStringExpectation(pStr)) - cpu.pauliExpectation(pStr))
        ).toBeLessThan(1e-12);
      }

      // innerProduct & fidelity
      let ipRe = 0;
      let ipIm = 0;
      for (let i = 0; i < 1 << numQubits; i++) {
        const ar = init[i * 2];
        const ai = init[i * 2 + 1];
        const br = otherInit[i * 2];
        const bi = otherInit[i * 2 + 1];
        ipRe += ar * br + ai * bi;
        ipIm += ar * bi - ai * br;
      }
      const gpuIp = await gpu.innerProduct(gpuOther);
      expect(Math.hypot(gpuIp.real - ipRe, gpuIp.imag - ipIm)).toBeLessThan(1e-12);
      expect(
        Math.abs((await gpu.fidelity(gpuOther)) - (ipRe * ipRe + ipIm * ipIm))
      ).toBeLessThan(1e-12);

      // normalize on scaled unnormalized state
      const scaled = new Float64Array(init.length);
      for (let i = 0; i < init.length; i++) scaled[i] = init[i] * 3.5;
      gpuOther.upload(scaled);
      await gpuOther.normalize();
      expect(maxAmplitudeError(await gpuOther.download(), init)).toBeLessThan(1e-12);

      // Deterministic measure(q, randomValue)
      const p1Q2 = await gpu.probabilityOne(2);
      const outcome = await gpu.measure(2, p1Q2 * 0.5); // forces outcome = 1
      expect(outcome).toBe(1);
      expect(await gpu.probabilityOne(2)).toBeCloseTo(1.0, 12);
      expect(await gpu.normSq()).toBeCloseTo(1.0, 12);

      // Seeded shot sampling & measureAll
      const bell = await WebGPUQuantumState.create(2, {
        deviceContext: ctx,
        precision: 'df64',
      });
      try {
        bell.h(0).cnot(0, 1);
        const shots = await bell.sampleShots(2000, 42);
        expect(shots.samples.length).toBe(2000);
        const c0 = shots.counts.get(0) ?? 0;
        const c3 = shots.counts.get(3) ?? 0;
        expect(c0 + c3).toBe(2000);
        expect(Math.abs(c0 / 2000 - 0.5)).toBeLessThan(0.05);

        const collapsed = await bell.measureAll(0.75);
        expect(collapsed).toBe(3);
        const finalProbs = await bell.getProbabilities();
        expect(finalProbs[3]).toBeCloseTo(1.0, 12);
        expect(finalProbs[0]).toBeCloseTo(0.0, 12);
      } finally {
        bell.dispose();
      }
    } finally {
      gpu.dispose();
      gpuOther.dispose();
    }
  });

  it('matches Float64 CPU reference for K2 MPS kernels (mpsApplyGateTheta & mpsExpectationZCanonical)', async () => {
    const mpsDf64 = new WebGPUMpsKernels(ctx, 'df64');
    const mpsF32 = new WebGPUMpsKernels(ctx, 'f32');
    try {
      const chiL = 3;
      const chiR = 4;
      const pairs = chiL * chiR;
      const theta = new Float64Array(pairs * 4 * 2);
      for (let i = 0; i < theta.length; i++) {
        theta[i] = Math.sin(0.31 * (i + 1)) * 0.5;
      }

      // Gate: CPHASE(0.73) * (H x I)
      const gate = new Float64Array(32);
      const s = Math.SQRT1_2;
      const c = Math.cos(0.73);
      const sn = Math.sin(0.73);
      // 4x4 row-major gate
      gate[0] = s; gate[4] = s;
      gate[8] = s; gate[12] = -s;
      gate[18] = s; gate[22] = s;
      gate[24] = s * c; gate[25] = s * sn;
      gate[30] = -s * c; gate[31] = -s * sn;

      // CPU oracle for theta contraction
      const cpuOut = new Float64Array(theta.length);
      for (let p = 0; p < pairs; p++) {
        const base = p * 4;
        for (let r = 0; r < 4; r++) {
          let sr = 0;
          let si = 0;
          for (let col = 0; col < 4; col++) {
            const gr = gate[(r * 4 + col) * 2];
            const gi = gate[(r * 4 + col) * 2 + 1];
            const tr = theta[(base + col) * 2];
            const ti = theta[(base + col) * 2 + 1];
            sr += gr * tr - gi * ti;
            si += gr * ti + gi * tr;
          }
          cpuOut[(base + r) * 2] = sr;
          cpuOut[(base + r) * 2 + 1] = si;
        }
      }

      const res64 = await mpsDf64.applyGateTheta(theta, gate, chiL, chiR);
      expect(maxAmplitudeError(res64.theta, cpuOut)).toBeLessThan(1e-13);

      const res32 = await mpsF32.applyGateTheta(theta, gate, chiL, chiR);
      expect(maxAmplitudeError(res32.theta, cpuOut)).toBeLessThan(1e-6);

      // Canonical <Z> on [chiL, 2, chiR] tensor
      const site = new Float64Array(pairs * 2 * 2);
      let num = 0;
      let den = 0;
      for (let p = 0; p < pairs; p++) {
        const a0r = Math.cos(0.27 * (p + 1));
        const a0i = Math.sin(0.19 * (p + 1));
        const a1r = 0.6 * Math.sin(0.41 * (p + 1));
        const a1i = -0.4 * Math.cos(0.13 * (p + 1));
        site[p * 4 + 0] = a0r;
        site[p * 4 + 1] = a0i;
        site[p * 4 + 2] = a1r;
        site[p * 4 + 3] = a1i;
        const p0 = a0r * a0r + a0i * a0i;
        const p1 = a1r * a1r + a1i * a1i;
        num += p0 - p1;
        den += p0 + p1;
      }
      const cpuExpZ = num / den;

      const gpuExp64 = await mpsDf64.expectationZCanonical(site, chiL, chiR);
      const gpuExp32 = await mpsF32.expectationZCanonical(site, chiL, chiR);
      expect(Math.abs(gpuExp64 - cpuExpZ)).toBeLessThan(1e-13);
      expect(Math.abs(gpuExp32 - cpuExpZ)).toBeLessThan(1e-6);
    } finally {
      mpsDf64.dispose();
      mpsF32.dispose();
    }
  });

  it('handles boundary measurement randomValue (0.0 on |0>, 1.0 on |1>) and rejects oversized Pauli strings', async () => {
    const s1 = await WebGPUQuantumState.create(1, { deviceContext: ctx, precision: 'df64' });
    try {
      s1.x(0); // |1>
      const outcomeOne = await s1.measure(0, 1.0);
      expect(outcomeOne).toBe(1);
      expect(await s1.normSq()).toBeCloseTo(1.0, 12);
      expect(await s1.probability(1)).toBeCloseTo(1.0, 12);

      s1.reset().flush(); // |0>
      const outcomeZero = await s1.measure(0, 0.0);
      expect(outcomeZero).toBe(0);
      expect(await s1.normSq()).toBeCloseTo(1.0, 12);
      expect(await s1.probability(0)).toBeCloseTo(1.0, 12);

      await expect(s1.measure(0, -0.1)).rejects.toThrow(RangeError);
      await expect(s1.measure(0, 1.1)).rejects.toThrow(RangeError);
      await expect(s1.measure(0, Number.NaN)).rejects.toThrow(RangeError);
      await expect(s1.pauliStringExpectation('ZZ')).rejects.toThrow(RangeError);
    } finally {
      s1.dispose();
    }
  });
});
