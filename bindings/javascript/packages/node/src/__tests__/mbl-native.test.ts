import { describe, expect, it } from 'vitest';
import {
  computeLevelStatistics,
  MblEvolutionMethod,
  MblInitialStateKind,
  prepareMblState,
  QuantumState,
  XxzHamiltonian,
} from '../index.js';

describe('Native-Only MBL (Many-Body Localization)', () => {
  it('diagonalizes disordered XXZ chain, computes level statistics, imbalance/entropy dynamics, LIOMs & time evolution', () => {
    const numSites = 4;
    const xxz = XxzHamiltonian.create(numSites, 1.0, 1.0, 8.0, false, 42n);
    const sparseH = xxz.buildSparse();
    const state = QuantumState.createSync(numSites);
    try {
      const evals = sparseH.diagonalize();
      expect(evals.length).toBe(16);

      const stats = computeLevelStatistics(evals, 0.1);
      expect(stats.numRatios).toBeGreaterThan(0);
      expect(stats.meanRatio).toBeGreaterThan(0.2);
      expect(stats.meanRatio).toBeLessThan(0.8);

      const imb = sparseH.simulateImbalanceDynamics(5.0, 10);
      expect(imb.times.length).toBe(10);
      expect(imb.initialImbalance).toBeGreaterThan(0.4);

      prepareMblState(state, MblInitialStateKind.NEEL, 42n);
      const ent = sparseH.simulateEntropyDynamics(state, [0, 1], 5.0, 10);
      expect(ent.times.length).toBe(10);

      const lioms = sparseH.constructLioms();
      expect(lioms.numLioms).toBe(numSites);
      expect(lioms.localizationLengths.length).toBe(numSites);
      expect(lioms.meanLocLength).toBeGreaterThan(0);

      sparseH.evolve(state, 1.0, MblEvolutionMethod.EXACT);
      const obs = sparseH.observables(state, 0, 1);
      expect(Number.isFinite(obs.energy)).toBe(true);
      expect(obs.energyVariance).toBeGreaterThanOrEqual(-1e-9);
    } finally {
      state.dispose();
      sparseH.dispose();
      xxz.dispose();
    }
  });

  it('throws RangeError on invalid MBL site counts, step counts, subsystem indices, or mismatched dimensions', () => {
    expect(() => XxzHamiltonian.create(0)).toThrow(RangeError);
    expect(() => XxzHamiltonian.create(32)).toThrow(RangeError);

    const xxz = XxzHamiltonian.create(3, 1.0, 1.0, 2.0, false, 7n);
    const sparseH = xxz.buildSparse();
    const state = QuantumState.createSync(3);
    const state2 = QuantumState.createSync(2);
    try {
      expect(() => sparseH.simulateImbalanceDynamics(1.0, 1)).toThrow(RangeError);
      expect(() => sparseH.simulateEntropyDynamics(state, [99], 1.0, 10)).toThrow(RangeError);
      expect(() => sparseH.simulateEntropyDynamics(state, [0, 1], 1.0, 1)).toThrow(RangeError);
      expect(() => sparseH.simulateEntropyDynamics(state, [0, 0], 1.0, 10)).toThrow(RangeError);
      expect(() => sparseH.simulateEntropyDynamics(state2, [0], 1.0, 10)).toThrow(RangeError);
      expect(() => sparseH.observables(state, 99, 0)).toThrow(RangeError);
    } finally {
      state2.dispose();
      state.dispose();
      sparseH.dispose();
      xxz.dispose();
    }
  });
});
