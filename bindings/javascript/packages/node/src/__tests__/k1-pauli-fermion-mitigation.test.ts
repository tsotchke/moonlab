import { describe, expect, it } from 'vitest';
import {
  buildFermionHamiltonian,
  eriDoubleFactorize,
  eriThcCompress,
  FermionMap,
  fermionOperator,
  PauliSum,
  peaAmplifiedRate,
  pecAggregate,
  pecCircuitOverhead,
  pecDecomposeDepolarizing1q,
  pecDecomposeDepolarizing2q,
  pecOneNormCost,
  pecSampleIndex,
  spdTfim2dQuench,
  zneExponential,
  zneExtrapolate,
  ZneMethod,
  zneMitigate,
  zneRichardson,
} from '../index.js';

describe('K1 Sparse Pauli Algebra, SPD, Fermion Maps & Mitigation', () => {
  it('verifies Y/Z Pauli mapping and Heisenberg SPD Clifford + rotation evolution', () => {
    const obs = PauliSum.create(4, 1024);
    try {
      obs.add([0], ['Z'], 1.0);
      // H Z H = X -> <0| X |0> == 0
      obs.spdH(0);
      expect(obs.spdExpectZero()).toBeCloseTo(0.0, 12);
      // Verify canonical Y vs Z distinctness under Heisenberg S gate: S^\dagger X S = -Y
      obs.spdS(0);
      expect(obs.get([0], ['Y']).real).toBeCloseTo(-1.0, 12);
      expect(obs.get([0], ['Z']).real).toBeCloseTo(0.0, 12);

      // Rotate back to Z using S^\dagger then H
      obs.spdSdg(0).spdH(0);
      expect(obs.spdExpectZero()).toBeCloseTo(1.0, 12);
    } finally {
      obs.dispose();
    }

    // 2D TFIM quench on 3x3 lattice (moderate steps avoiding tombstone saturation)
    const quench = spdTfim2dQuench(
      3,
      3,
      1.0,
      0.5,
      0.05,
      3,
      0.0,
      { qubits: [4], paulis: ['Z'] },
      { maxWeight: 4, maxTerms: 4096, coeffThreshold: 1e-6 }
    );
    expect(quench.expectation).toBeGreaterThan(0.5);
    expect(quench.expectation).toBeLessThanOrEqual(1.0 + 1e-9);
    expect(quench.finalTerms).toBeGreaterThanOrEqual(1);
  });

  it('builds fermion Hamiltonians, performs Z2 tapering, and compresses ERI tensors', () => {
    const n = 2;
    const h1 = new Float64Array([
      -1.2, 0.0,
      0.0, -0.5,
    ]);
    const h2 = new Float64Array(n * n * n * n);
    h2[0] = 0.65;

    const hamJw = buildFermionHamiltonian(n, 0.7, h1, h2, FermionMap.JORDAN_WIGNER, 1e-12);
    const hamBk = buildFermionHamiltonian(n, 0.7, h1, h2, FermionMap.BRAVYI_KITAEV, 1e-12);
    const fOp = fermionOperator(n, 0, true, FermionMap.PARITY);
    const tapered = hamJw.taperZ2(new Int32Array([1, 1]));
    try {
      expect(hamJw.info().numTerms).toBeGreaterThan(0);
      expect(hamBk.info().numTerms).toBeGreaterThan(0);
      expect(fOp.info().numTerms).toBeGreaterThan(0);
      expect(tapered.numRemoved).toBe(2);
      expect(tapered.hamiltonian.info().numTerms).toBeGreaterThanOrEqual(1);
    } finally {
      hamJw.dispose();
      hamBk.dispose();
      fOp.dispose();
      tapered.hamiltonian.dispose();
    }

    // Symmetric 2-orbital chemist ERI tensor V[p,q,r,s] = v[p,q] * v[r,s]
    const nOrb = 2;
    const eri = new Float64Array(nOrb ** 4);
    const v = [1.0, 0.25, 0.25, 0.8];
    for (let p = 0; p < nOrb; p++) {
      for (let q = 0; q < nOrb; q++) {
        for (let r = 0; r < nOrb; r++) {
          for (let s = 0; s < nOrb; s++) {
            eri[((p * nOrb + q) * nOrb + r) * nOrb + s] =
              v[p * nOrb + q] * v[r * nOrb + s];
          }
        }
      }
    }
    const df = eriDoubleFactorize(nOrb, eri, 1e-10);
    expect(df.rankL).toBeGreaterThanOrEqual(1);
    expect(df.frobeniusError).toBeLessThan(1e-8);

    const thc = eriThcCompress(nOrb, eri, 2);
    expect(thc.rankM).toBe(2);
    expect(Number.isFinite(thc.frobeniusError)).toBe(true);
  });

  it('computes PEC decompositions and ZNE Richardson/exponential extrapolations', () => {
    const p = 0.02;
    const qpd1 = pecDecomposeDepolarizing1q(p);
    expect(qpd1.gamma).toBeCloseTo((1 + 0.5 * p) / (1 - p), 12);
    expect(pecOneNormCost(qpd1.eta)).toBeCloseTo(qpd1.gamma, 12);

    const sample = pecSampleIndex(qpd1.eta, 0.1);
    expect([1, -1]).toContain(sample.sign);

    const qpd2 = pecDecomposeDepolarizing2q(0.01);
    expect(qpd2.eta.length).toBe(16);
    expect(qpd2.gamma).toBeGreaterThan(1.0);
    expect(pecCircuitOverhead(new Float64Array([qpd1.gamma, qpd2.gamma]))).toBeCloseTo(
      qpd1.gamma * qpd2.gamma,
      12
    );

    const agg = pecAggregate(new Float64Array([1, 1]), new Float64Array([0.5, 0.5]), 1.0);
    expect(agg.value).toBeCloseTo(0.5, 12);

    // Exact polynomial recovery: f(lambda) = 0.8 - 0.15*lambda + 0.02*lambda^2 => f(0) = 0.8
    const lambdas = new Float64Array([1, 2, 3]);
    const vals = new Float64Array([
      0.8 - 0.15 * 1 + 0.02 * 1,
      0.8 - 0.15 * 2 + 0.02 * 4,
      0.8 - 0.15 * 3 + 0.02 * 9,
    ]);
    const rich = zneRichardson(lambdas, vals);
    expect(rich.extrapolated).toBeCloseTo(0.8, 12);
    expect(zneExtrapolate(lambdas, vals, ZneMethod.RICHARDSON).value).toBeCloseTo(0.8, 12);

    // Pure exponential: y = 0.9 * exp(-0.2 * lambda) => y(0) = 0.9
    const expVals = new Float64Array([0.9 * Math.exp(-0.2), 0.9 * Math.exp(-0.4)]);
    expect(zneExponential(new Float64Array([1, 2]), expVals)).toBeCloseTo(0.9, 10);

    const mit = zneMitigate((l) => 0.75 - 0.1 * l, new Float64Array([1, 2, 3]), ZneMethod.LINEAR);
    expect(mit.value).toBeCloseTo(0.75, 12);
    expect(peaAmplifiedRate(0.01, 2.0)).toBeGreaterThan(0.01);
  });

  it('throws cleanly on undersized ERI buffers and non-numeric ZNE callbacks', () => {
    expect(() => eriThcCompress(4, new Float64Array(1), 2)).toThrow();
    expect(() =>
      zneMitigate(
        (() => 'bad') as unknown as (lambda: number) => number,
        new Float64Array([1, 2, 3]),
        ZneMethod.LINEAR
      )
    ).toThrow(TypeError);
  });
});
