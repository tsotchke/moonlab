import { describe, expect, it } from 'vitest';
import {
  CanonicalPauli,
  Circuit,
  NoiseChannelKind,
  NonDenseState,
  QuantumState,
  StateRep,
} from '../index.js';

describe('Dense QuantumState, Batched N-API & >26-Qubit Native Allocation', () => {
  it('allocates and operates on a 27-qubit (>2 GiB) native statevector beyond the WASM ceiling', () => {
    const state = QuantumState.createSync(27);
    try {
      expect(state.numQubits).toBe(27);
      expect(state.stateDim).toBe(2 ** 27);
      expect(state.stateDim).toBe(134_217_728);

      // Guard against materializing 2.15 GiB Complex[] / full probability vector in V8
      expect(() => state.getAmplitudes()).toThrow(/27 qubits/);
      expect(() => state.getProbabilities()).toThrow(/26 qubits/);

      // Prepare GHZ-like Bell pair across qubit 0 and qubit 26: (|0...0> + |10...01>)/sqrt(2)
      const circuit = new Circuit(27);
      circuit.h(0).cnot(0, 26);
      state.executeCircuit(circuit);

      const invSqrt2 = 1 / Math.sqrt(2);
      const a0 = state.getAmplitude(0n);
      const aBell = state.getAmplitude((1n << 26n) | 1n);
      const aOne = state.getAmplitude(1n);

      expect(a0.real).toBeCloseTo(invSqrt2, 12);
      expect(a0.imag).toBeCloseTo(0, 12);
      expect(aBell.real).toBeCloseTo(invSqrt2, 12);
      expect(aBell.imag).toBeCloseTo(0, 12);
      expect(aOne.real).toBeCloseTo(0, 12);

      expect(state.probability(0n)).toBeCloseTo(0.5, 12);
      expect(state.probability((1n << 26n) | 1n)).toBeCloseTo(0.5, 12);
      expect(state.expectationZ(0)).toBeCloseTo(0, 12);
      expect(state.expectationZ(26)).toBeCloseTo(0, 12);
      expect(state.correlationZZ(0, 26)).toBeCloseTo(1, 12);

      const slice = state.getAmplitudesSlice(0n, 4);
      expect(slice.length).toBe(8);
      expect(slice[0]).toBeCloseTo(invSqrt2, 12);
    } finally {
      state.dispose();
    }
  });

  it('matches single-gate execution, batched executeCircuit, expectationPauliBatch, and sampleBatch', () => {
    const nq = 6;
    const circuit = new Circuit(nq);
    const stateA = QuantumState.createSync(nq);
    const stateB = QuantumState.createSync(nq);
    try {
      // Build a 180-gate deterministic circuit across 1Q, 2Q, 3Q, QFT/IQFT, MCX
      for (let layer = 0; layer < 15; layer++) {
        for (let q = 0; q < nq; q++) {
          const theta = 0.17 * (layer + 1) + 0.11 * q;
          const phi = 0.23 * (q + 1);
          const lam = 0.31 * (layer + 1);
          circuit.h(q).rx(q, theta).ry(q, phi).rz(q, lam);
          stateA.h(q).rx(q, theta).ry(q, phi).rz(q, lam);
        }
        for (let q = 0; q < nq - 1; q++) {
          circuit.cnot(q, q + 1).crz(q, q + 1, 0.13 * (layer + 1));
          stateA.cnot(q, q + 1).crz(q, q + 1, 0.13 * (layer + 1));
        }
        circuit.toffoli(0, 1, 2).fredkin(3, 4, 5);
        stateA.toffoli(0, 1, 2).fredkin(3, 4, 5);
      }

      stateB.executeCircuit(circuit);
      expect(stateA.fidelity(stateB)).toBeGreaterThan(1 - 1e-12);
      expect(stateB.purity()).toBeCloseTo(1.0, 12);

      const batchExp = stateB.expectationPauliBatch([
        { qubits: [0], paulis: ['X'] },
        { qubits: [1], paulis: ['Y'] },
        { qubits: [2], paulis: [CanonicalPauli.Z] },
        { qubits: [0, 2], paulis: ['Z', 'Z'] },
      ]);
      expect(batchExp[0]).toBeCloseTo(stateA.expectationX(0), 12);
      expect(batchExp[1]).toBeCloseTo(stateA.expectationY(1), 12);
      expect(batchExp[2]).toBeCloseTo(stateA.expectationZ(2), 12);
      expect(batchExp[3]).toBeCloseTo(stateA.correlationZZ(0, 2), 12);
    } finally {
      stateA.dispose();
      stateB.dispose();
    }

    // Bell state sampleBatch and entanglement checks
    const bell = QuantumState.createSync(2);
    try {
      bell.h(0).cnot(0, 1);
      expect(bell.concurrence()).toBeCloseTo(1.0, 10);
      expect(bell.negativity()).toBeCloseTo(0.5, 10);
      expect(bell.schmidtRank([0])).toBe(2);
      expect(bell.entanglementEntropy([0])).toBeCloseTo(1.0, 10);
      expect(bell.mutualInformation([0], [1])).toBeCloseTo(2.0, 10);

      const shots = bell.sampleBatch(2000, { seed: 42n });
      expect(shots.length).toBe(2000);
      let count00 = 0;
      let count11 = 0;
      for (const s of shots) {
        if (s === 0n) count00++;
        else if (s === 3n) count11++;
        else throw new Error(`Unexpected Bell outcome ${s}`);
      }
      expect(count00 + count11).toBe(2000);
      expect(count00).toBeGreaterThan(850);
      expect(count11).toBeGreaterThan(850);

      const dev = QuantumState.noiseKrausCompletenessDeviation(NoiseChannelKind.DEPOLARIZING, 0.05);
      expect(dev).toBeLessThan(1e-12);
    } finally {
      bell.dispose();
    }
  });

  it('supports async create, executeCircuitAsync, and expectationPauliBatchAsync', async () => {
    const state = await QuantumState.create(4);
    try {
      const c = new Circuit(4).h(0).cnot(0, 1).cnot(1, 2).cnot(2, 3).measure(0, 0, 0.1);
      const cbits = await state.executeCircuitAsync(c, 99n);
      expect(cbits.length).toBe(1);
      const exps = await state.expectationPauliBatchAsync([
        { qubits: [0, 1, 2, 3], paulis: ['Z', 'Z', 'Z', 'Z'] },
      ]);
      expect(exps[0]).toBeCloseTo(1.0, 12);
    } finally {
      state.dispose();
    }
  });

  it('guards entanglement partitions, measure NaN, auxQubits > 32767, and supports Circuit.givens parity', () => {
    const st = QuantumState.createSync(3);
    try {
      expect(() => st.schmidtRank([])).toThrow();
      expect(() => st.schmidtRank([0, 1, 2])).toThrow();
      expect(() => st.schmidtRank([99])).toThrow();
      expect(() => st.schmidtRank([0, 0])).toThrow();
      expect(() => st.entanglementEntropy([99])).toThrow();
      expect(() => st.entanglementEntropy([1, 1])).toThrow();
      expect(() => st.mutualInformation([0], [0])).toThrow();
      expect(() => st.mutualInformation([0], [99])).toThrow();
      expect(() => st.measureQubit(0, Number.NaN)).toThrow(RangeError);
      expect(() => st.measureAll(Number.NaN)).toThrow(RangeError);
    } finally {
      st.dispose();
    }

    const denseG = QuantumState.createSync(2);
    const ndG = NonDenseState.create(2, StateRep.SPARSE);
    try {
      denseG.x(1);
      ndG.x(1);
      const gCirc = new Circuit(2).givens(0, 1, 0.4);
      denseG.executeCircuit(gCirc);
      ndG.givens(0, 1, 0.4);
      for (let i = 0; i < 4; i++) {
        const aD = denseG.getAmplitude(i);
        const aN = ndG.getAmplitude(i);
        expect(aD.real).toBeCloseTo(aN.real, 12);
        expect(aD.imag).toBeCloseTo(aN.imag, 12);
      }
    } finally {
      denseG.dispose();
      ndG.dispose();
    }

    const bigControls = Array.from({ length: 32768 }, () => 1);
    const cBig = new Circuit(4).mcx(bigControls, 0);
    expect(() => cBig.toBinaryBatch()).toThrow(RangeError);
  });
});
