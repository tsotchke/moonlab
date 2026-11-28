import { describe, expect, it } from 'vitest';
import { NdPauli, NonDenseState, StateRep } from '../index.js';

describe('K0 Non-Dense & Adaptive State Substrate', () => {
  it('simulates a 100-qubit sparse GHZ state with exact Pauli expectations and sampling', () => {
    const st = NonDenseState.create(100, StateRep.SPARSE);
    try {
      st.h(0);
      for (let q = 0; q < 10; q++) {
        st.cnot(q, q + 1);
      }
      st.flush();

      expect(st.normSq()).toBeCloseTo(1.0, 12);
      expect(st.expectationPauli([0, 10], [NdPauli.Z, NdPauli.Z])).toBeCloseTo(1.0, 12);
      expect(st.expectationPauli([0], [NdPauli.Z])).toBeCloseTo(0.0, 12);

      const batch = st.expectationPauliBatch([
        { qubits: [0, 5], paulis: ['Z', 'Z'] },
        { qubits: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], paulis: Array(11).fill('X') },
      ]);
      expect(batch[0]).toBeCloseTo(1.0, 12);
      expect(batch[1]).toBeCloseTo(1.0, 12);

      const tel = st.telemetry();
      expect(tel.numQubits).toBe(100);
      expect(tel.activeEntries).toBeGreaterThanOrEqual(2);

      const samples = st.sample(32, 7n);
      // For 100q, 2 uint64 words per shot => 64 words
      expect(samples.length).toBe(64);
    } finally {
      st.dispose();
    }
  });

  it('preserves U(1) particle sector under Givens rotations and tracks Adaptive telemetry', () => {
    const sector = NonDenseState.createSector(6, 2);
    try {
      sector.givens(0, 1, 0.7).givens(2, 3, 0.5).flush();
      expect(sector.normSq()).toBeCloseTo(1.0, 12);
      const tel = sector.telemetry();
      expect(tel.activeRep).toBe(StateRep.SYMMETRY_SECTOR);
      expect(tel.particleCount).toBe(2);
    } finally {
      sector.dispose();
    }

    const adaptive = NonDenseState.create(8, StateRep.ADAPTIVE);
    const cloned = adaptive.clone();
    try {
      adaptive.h(0).cnot(0, 1).flush();
      cloned.h(0).cnot(0, 1).flush();
      const ip = adaptive.innerProduct(cloned);
      expect(ip.real).toBeCloseTo(1.0, 12);
      expect(ip.imag).toBeCloseTo(0.0, 12);

      // Keep LIMDD on small Clifford state (pre-418958df safe bound)
      const cliff = NonDenseState.create(8, StateRep.LIMDD);
      try {
        cliff.h(0).cnot(0, 1).cnot(1, 2).flush();
        expect(cliff.expectationPauli([0, 2], [NdPauli.Z, NdPauli.Z])).toBeCloseTo(1.0, 12);
      } finally {
        cliff.dispose();
      }

      // Compressed OOC within pre-418958df safe bound (n <= 10, uint64 index)
      const comp = NonDenseState.create(4, StateRep.COMPRESSED);
      try {
        comp.h(0).cnot(0, 1).flush();
        expect(comp.expectationPauli([0, 1], [NdPauli.Z, NdPauli.Z])).toBeCloseTo(1.0, 10);
      } finally {
        comp.dispose();
      }
    } finally {
      adaptive.dispose();
      cloned.dispose();
    }
  });
});
