import { describe, expect, it } from 'vitest';
import { Ipeps, mpdoTruncatePositive, planContraction, Qtci } from '../index.js';

describe('K2 Tensor-Network Frontier', () => {
  it('plans hypergraph contraction, truncates MPDO positively, runs iPEPS+CTMRG, and integrates via QTCI', () => {
    // 1. 4-tensor chain contraction plan
    const plan = planContraction([2, 4, 4, 4, 2], [[0, 1], [1, 2], [2, 3], [3, 4]], [0, 4]);
    expect(plan.numSteps).toBe(3);
    expect(plan.totalFlops).toBeGreaterThan(0);
    expect(plan.peakBytes).toBeGreaterThan(0);

    // 2. MPDO positive truncation: 2x2 Bell Kraus factor (rank 2 -> target rank 1)
    const invSqrt2 = 1 / Math.sqrt(2);
    const mIn = new Float64Array([
      invSqrt2, 0, 0, 0,
      0, 0, invSqrt2, 0,
    ]);
    const trunc = mpdoTruncatePositive(2, 2, mIn, 1);
    expect(trunc.keptRank).toBe(1);
    expect(trunc.traceValue).toBeCloseTo(1.0, 12);
    expect(trunc.minEigenvalue).toBeGreaterThanOrEqual(-1e-13);

    // 3. 2D iPEPS + CTMRG (pre-418958df safe bound: chi * D * D = 4 * 2 * 2 = 16 <= 64)
    const ipeps = Ipeps.create(2, 4);
    try {
      ipeps.setProduct(0.0).simpleUpdateTfim(1.0, 0.5, 0.05, 5);
      const exp = ipeps.ctmrgExpect(1.0, 0.5, 6);
      expect(Number.isFinite(exp.energyPerSite)).toBe(true);
      expect(exp.energyPerSite).toBeLessThan(0);
    } finally {
      ipeps.dispose();
    }

    // 4. QTCI adaptive cross interpolation + O(N chi^2) Riemann quadrature: int_0^pi sin(x) dx = 2
    const qtci = Qtci.build((x) => Math.sin(x), 0, Math.PI, 10, 8, 1e-8);
    try {
      const info = qtci.info();
      expect(info.numBits).toBe(10);
      expect(info.evalCount).toBeGreaterThan(0);
      expect(qtci.integrate()).toBeCloseTo(2.0, 4);
      expect(qtci.evalIndex(512n)).toBeCloseTo(1.0, 3);
    } finally {
      qtci.dispose();
    }
  });

  it('throws TypeError when QTCI callback returns a non-numeric value', () => {
    expect(() =>
      Qtci.build((() => 'bad') as unknown as (x: number) => number, 0, 1, 4, 2, 1e-4)
    ).toThrow(TypeError);
  });

  it('throws RangeError on out-of-bounds, duplicate, or undersized hypergraph contraction inputs', () => {
    expect(() => planContraction([2, 2], [[0, 9999], [0, 1]], [0])).toThrow(RangeError);
    expect(() => planContraction([2, 2], [[0, 1], [0, 1]], [9999])).toThrow(RangeError);
    expect(() => planContraction([2, 2], [[0, 1], [0, 1]], [0, 0])).toThrow(RangeError);
    expect(() => planContraction([2, 2], [[0, 1]], [0])).toThrow(RangeError);
  });
});
