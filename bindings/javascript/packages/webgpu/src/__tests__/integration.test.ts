import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import {
  BatchCircuitExecutor,
  createHostDelegationAdapter,
  createWebGPUDevice,
  WebGPUStatevectorBackend,
  type CircuitOp,
  type PauliTerm,
  type WebGPUDeviceContext,
} from '../index';

describe('K0-K6 & D2-D11 Integration (Backend, BatchCircuitExecutor, VQE/QAOA/D4/D8/D11, K2/K3/K5, HostDelegation)', () => {
  let ctx: WebGPUDeviceContext;

  beforeAll(async () => {
    ctx = await createWebGPUDevice();
  });

  afterAll(() => {
    ctx?.dispose();
  });

  it('supports K0 WebGPUStatevectorBackend dense vtable operations', async () => {
    const exec = await BatchCircuitExecutor.create({ deviceContext: ctx, precision: 'df64' });
    const backend = new WebGPUStatevectorBackend(exec);
    const s1 = await backend.createState(3);
    const s2 = await backend.createState(3);

    try {
      const s = Math.SQRT1_2;
      backend.apply1Q(s1, 0, new Float64Array([s, 0, s, 0, s, 0, -s, 0])); // H(0)
      // CNOT(0, 1) as 4x4 matrix (bit0 = q1, bit1 = q2)
      const cnot4x4 = new Float64Array(32);
      cnot4x4[0] = 1;
      cnot4x4[(1 * 4 + 3) * 2] = 1;
      cnot4x4[(2 * 4 + 2) * 2] = 1;
      cnot4x4[(3 * 4 + 1) * 2] = 1;
      backend.apply2Q(s1, 0, 1, cnot4x4);
      backend.applyMcx(s1, [0, 1], 2); // GHZ |000> + |111>
      backend.flush(s1);

      expect(await backend.normSq(s1)).toBeCloseTo(1.0, 12);
      expect(await backend.expectationPauli(s1, 'ZZZ')).toBeCloseTo(0.0, 12);
      expect(await backend.expectationPauli(s1, 'ZZI')).toBeCloseTo(1.0, 12);
      expect(await backend.expectationPauli(s1, 'XXX')).toBeCloseTo(1.0, 12);

      const hSum = await backend.expectationPauliSum(s1, [
        { paulis: 'ZZI', coeffReal: 0.5 },
        { paulis: 'XXX', coeffReal: 0.5 },
      ]);
      expect(hSum).toBeCloseTo(1.0, 12);

      // Compare against identical circuit on s2 via executeCircuit
      await exec.executeCircuit(s2, [
        { type: 'h', qubit: 0 },
        { type: 'cnot', control: 0, target: 1 },
        { type: 'mcx', controls: [0, 1], target: 2 },
      ]);
      const ip = await backend.innerProduct(s1, s2);
      expect(Math.hypot(ip.real - 1.0, ip.imag)).toBeLessThan(1e-12);

      const shots = await backend.sample(s1, 1000, 77);
      const c0 = shots.counts.get(0) ?? 0;
      const c7 = shots.counts.get(7) ?? 0;
      expect(c0 + c7).toBe(1000);
      expect(c0).toBeGreaterThan(400);
      expect(c7).toBeGreaterThan(400);
    } finally {
      s1.dispose();
      s2.dispose();
      backend.dispose();
    }
  });

  it('executes K5 CircuitOp streams with mid-circuit measure, condCbit/condVal branching, and reset', async () => {
    const exec = await BatchCircuitExecutor.create({ deviceContext: ctx, precision: 'df64' });
    const state = await exec.createState(2);

    try {
      const ops: CircuitOp[] = [
        { type: 'h', qubit: 0 },
        { type: 'cnot', control: 0, target: 1 },
        { type: 'measure', qubit: 0, classicalBit: 0, randomValue: 0.25 }, // 0.25 < 0.5 -> forces outcome 1 -> state becomes |11>
        { type: 'x', qubit: 1, condCbit: 0, condVal: 1 }, // fires -> |10>
        { type: 'z', qubit: 1, condCbit: 0, condVal: 0 }, // skipped
        { type: 'reset', qubit: 0, randomValue: 0.25 }, // q0 is 1 -> resets to |00>
      ];

      const res = await exec.executeCircuit(state, ops);
      expect(res.classicalBits[0]).toBe(1);
      expect(res.measurements.length).toBe(1);
      expect(res.measurements[0].outcome).toBe(1);
      expect(await state.probability(0)).toBeCloseTo(1.0, 12);
    } finally {
      state.dispose();
      exec.dispose();
    }
  });

  it('evaluates VQE / D4 H2 chemistry Hamiltonian and parameter-shift gradients on persistent GPU state', async () => {
    const exec = await BatchCircuitExecutor.create({ deviceContext: ctx, precision: 'df64' });
    try {
      // Minimal 2-qubit H2-like STO-3G Hamiltonian: H = g0 II + g1 IZ + g2 ZI + g3 ZZ + g4 XX
      const hamiltonian: PauliTerm[] = [
        { paulis: 'II', coeffReal: -1.0523732 },
        { paulis: 'IZ', coeffReal: 0.3979374 },
        { paulis: 'ZI', coeffReal: -0.3979374 },
        { paulis: 'ZZ', coeffReal: -0.0112801 },
        { paulis: 'XX', coeffReal: 0.1809312 },
      ];

      // Hardware-efficient UCCSD-like 1-parameter ansatz: X(0) -> RY(theta, 1) -> CNOT(1, 0)
      const ansatz = (params: readonly number[]): CircuitOp[] => [
        { type: 'x', qubit: 0 },
        { type: 'ry', qubit: 1, param: params[0] },
        { type: 'cnot', control: 1, target: 0 },
      ];

      const batchEnergies = await exec.evaluateAnsatzBatch(
        2,
        [[0.0], [0.22], [-0.22]],
        ansatz,
        hamiltonian
      );
      expect(batchEnergies.length).toBe(3);
      // At theta ~ 0.22, energy approaches ~ -1.857 Hartree (Wait: with II=-1.052, IZ-ZI=0.796 -> around -1.85)
      // At theta = 0: |10> -> E = -1.0523732 + 0.3979374 - (-0.3979374) - (-0.0112801) = -0.245? Wait: Z on q0=1 is -1, q1=0 is +1.
      // Specifically verify parameter-shift gradient matches finite difference and lowers energy:
      let theta = 0.0;
      const e0 = (await exec.evaluateAnsatzBatch(2, [[theta]], ansatz, hamiltonian))[0];
      for (let step = 0; step < 3; step++) {
        const grads = await exec.parameterShiftGradient(2, [theta], ansatz, hamiltonian);
        if (step === 0) {
          // Verify analytic parameter-shift gradient against central difference
          const eps = 1e-4;
          const [ep, em] = await exec.evaluateAnsatzBatch(
            2,
            [[theta + eps], [theta - eps]],
            ansatz,
            hamiltonian
          );
          const fd = (ep - em) / (2 * eps);
          expect(Math.abs(grads[0] - fd)).toBeLessThan(1e-6);
        }
        theta -= 0.4 * grads[0];
      }
      const eFinal = (await exec.evaluateAnsatzBatch(2, [[theta]], ansatz, hamiltonian))[0];
      expect(eFinal).toBeLessThan(e0);
    } finally {
      exec.dispose();
    }
  });

  it('supports D11 QNN batched <Z> forward/gradients, D8 batched shot sampling, K3 trajectories & K2 MPS', async () => {
    const exec = await BatchCircuitExecutor.create({ deviceContext: ctx, precision: 'df64' });
    try {
      // D11 QNN batched expectationZBatch for 4 inputs
      const inputs = [0.0, Math.PI * 0.25, Math.PI * 0.5, Math.PI];
      const qnnCircuits: CircuitOp[][] = inputs.map((x) => [
        { type: 'ry', qubit: 0, param: x },
        { type: 'cnot', control: 0, target: 1 },
      ]);
      const zBatch = await exec.expectationZBatch(2, qnnCircuits, 0);
      for (let i = 0; i < inputs.length; i++) {
        expect(Math.abs(zBatch[i] - Math.cos(inputs[i]))).toBeLessThan(1e-12);
      }

      // D8 batched shot sampling (e.g. Classical Shadows / QAOA)
      const shotBatches = await exec.sampleBatchShots(2, qnnCircuits, 500, 123);
      expect(shotBatches.length).toBe(4);
      expect(shotBatches[0].counts.get(0)).toBe(500); // x=0 -> |00>
      expect(shotBatches[3].counts.get(3)).toBe(500); // x=pi -> |11>

      // K3 MCWF stochastic trajectories (random dephasing Z kicks with p=0.25)
      const trajectories: CircuitOp[][] = [];
      for (let t = 0; t < 12; t++) {
        const ops: CircuitOp[] = [{ type: 'h', qubit: 0 }];
        if (t % 4 === 0) ops.push({ type: 'z', qubit: 0 });
        trajectories.push(ops);
      }
      const trajResult = await exec.sampleTrajectories(1, trajectories, [{ paulis: 'X', coeffReal: 1 }]);
      // 9 trajectories have <X>=+1, 3 have <X>=-1 -> mean = 0.5
      expect(Math.abs(trajResult.mean - 0.5)).toBeLessThan(1e-12);
      expect(trajResult.stderr).toBeGreaterThan(0);

      // K2 MPS kernels from executor
      const mps = exec.createMpsKernels();
      const site = new Float64Array([1, 0, 0, 0]); // |0>
      expect(await mps.expectationZCanonical(site, 1, 1)).toBeCloseTo(1.0, 12);
      mps.dispose();
    } finally {
      exec.dispose();
    }
  });

  it('dispatches mcz via controls/target fallback and rejects invalid mcz, oversized Pauli, and non-zero coeffImag', async () => {
    const exec = await BatchCircuitExecutor.create({ deviceContext: ctx, precision: 'df64' });
    const state = await exec.createState(3);
    try {
      await exec.executeCircuit(state, [
        { type: 'hadamard_all' },
        { type: 'mcz', controls: [0, 1], target: 2 },
      ]);
      const amps = await state.download();
      const expectedMag = Math.pow(Math.SQRT1_2, 3);
      for (let i = 0; i < 7; i++) {
        expect(amps[i * 2]).toBeCloseTo(expectedMag, 12);
        expect(amps[i * 2 + 1]).toBeCloseTo(0, 12);
      }
      expect(amps[7 * 2]).toBeCloseTo(-expectedMag, 12);
      expect(amps[7 * 2 + 1]).toBeCloseTo(0, 12);

      await expect(
        exec.executeCircuit(state, [{ type: 'mcz', qubits: [0] }])
      ).rejects.toThrow(RangeError);
      await expect(
        exec.expectationPauliSum(state, [{ paulis: 'ZZZZ', coeffReal: 1.0 }])
      ).rejects.toThrow(RangeError);
      await expect(
        exec.expectationPauliSum(state, [{ paulis: 'ZZZ', coeffReal: 1.0, coeffImag: 0.5 }])
      ).rejects.toThrow(RangeError);
    } finally {
      state.dispose();
      exec.dispose();
    }
  });

  it('provides clean HostDelegationAdapter boundary for non-dense K0-K6 & D2-D10 solvers', async () => {
    const calls: string[] = [];
    const delegation = createHostDelegationAdapter({
      nondenseK0: {
        supportsBackend: (kind) => kind === 'SPARSE' || kind === 'LIMDD',
        execute: async (req) => {
          calls.push('k0');
          return { ok: true, req };
        },
      },
      pauliSparseK1: {
        commutator: async () => ({ terms: 1 }),
        evolveHeisenberg: async () => ({ steps: 4 }),
      },
      qecDecodersK4: {
        decodeLdpc: async () => ({ converged: true }),
        decodeMwpm: async () => ({ weight: 2 }),
      },
      pqcK6: {
        keygen: async () => ({ pk: new Uint8Array(4), sk: new Uint8Array(4) }),
        sign: async () => new Uint8Array([1, 2, 3]),
        verify: async () => true,
      },
      domainsD2toD10: {
        solveDomainTask: async (domain, task) => ({ domain, task, status: 'delegated' }),
      },
    });

    const backend = await WebGPUStatevectorBackend.create({
      deviceContext: ctx,
      delegation,
    });
    try {
      expect(backend.delegation.nondenseK0?.supportsBackend('SPARSE')).toBe(true);
      await backend.delegation.nondenseK0?.execute({ qubits: 100 });
      expect(calls).toEqual(['k0']);
      expect(await backend.delegation.pqcK6?.verify('ML-DSA', new Uint8Array(), new Uint8Array(), new Uint8Array())).toBe(true);
      expect(
        await backend.delegation.domainsD2toD10?.solveDomainTask('D4', 'fcidump', {})
      ).toEqual({ domain: 'D4', task: 'fcidump', status: 'delegated' });
    } finally {
      backend.dispose();
    }
  });
});
