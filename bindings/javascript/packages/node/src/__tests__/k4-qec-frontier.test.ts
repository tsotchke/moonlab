import { describe, expect, it } from 'vitest';
import {
  magicStateCultivationEstimate,
  MWPM_BOUNDARY,
  MwpmDecoder,
  MwpmKind,
  MwpmWeightMode,
  ParityMatrix,
  pauliFrame,
  PauliFrameOpKind,
  QldpcDecoderKind,
  StimCircuit,
  StimDem,
  UfDecoder,
} from '../index.js';

describe('K4 QEC Frontier (qLDPC, Cultivation, MWPM, UF, Stim, Pauli Frame)', () => {
  it('decodes single-bit and erasure errors on Steane [[7,1,3]] and Bivariate Bicycle [[72,12,6]]', () => {
    const steane = ParityMatrix.steane713();
    const bb72 = ParityMatrix.bivariateBicycle72126();
    try {
      const sInfo = steane.info();
      expect(sInfo.numChecks).toBe(3);
      expect(sInfo.numVars).toBe(7);

      const errVec = new Uint8Array(7);
      errVec[4] = 1;
      const syn = steane.syndrome(errVec);
      const priors = new Float64Array(7).fill(0.05);

      const bpOsd = steane.decode(syn, priors, { kind: QldpcDecoderKind.BP_OSD_CS });
      expect(bpOsd.converged).toBe(true);
      expect(bpOsd.weight).toBe(1);
      expect(bpOsd.correction[4]).toBe(1);

      const erasureMask = new Uint8Array(7);
      erasureMask[4] = 1;
      erasureMask[5] = 1;
      const erRes = steane.decodeErasure(syn, erasureMask);
      expect(erRes.converged).toBe(true);
      expect(erRes.correction[4]).toBe(1);

      const bbInfo = bb72.info();
      expect(bbInfo.numChecks).toBe(36);
      expect(bbInfo.numVars).toBe(72);

      const bbErr = new Uint8Array(72);
      bbErr[17] = 1;
      const bbSyn = bb72.syndrome(bbErr);
      const bbPriors = new Float64Array(72).fill(0.02);
      const bbDec = bb72.decode(bbSyn, bbPriors, { kind: QldpcDecoderKind.BP_LSD });
      expect(bbDec.converged).toBe(true);
      expect(bbDec.weight).toBe(1);
    } finally {
      steane.dispose();
      bb72.dispose();
    }

    const cult = magicStateCultivationEstimate(3, 1e-3, 500, 42n);
    expect(cult.codeDistance).toBe(3);
    expect(cult.survivalProbability).toBeGreaterThan(0);
    expect(cult.spacetimeSpeedup).toBeGreaterThan(0);
  });

  it('runs MWPM (dense/sparse, plain/degeneracy), UF, StimCircuit, StimDem, and PauliFrame', () => {
    // 3-detector repetition code line: boundary -- D0 -- D1 -- D2 -- boundary
    const edgeA = new Uint32Array([0, 0, 1, 2]);
    const edgeB = new Uint32Array([MWPM_BOUNDARY, 1, 2, MWPM_BOUNDARY]);
    const weights = new Float64Array([1.0, 1.0, 1.0, 1.0]);
    const obs = new BigUint64Array([1n, 0n, 0n, 0n]);

    const mwpm = MwpmDecoder.create(4, 1, edgeA, edgeB, weights, obs, { kind: MwpmKind.DENSE });
    const sparseMwpm = MwpmDecoder.createSparse(4, 1, edgeA, edgeB, weights, obs);
    const uf = UfDecoder.create(4, 1, edgeA, edgeB, weights, obs);
    try {
      mwpm.setWeightMode(MwpmWeightMode.PLAIN);
      sparseMwpm.setWeightMode(MwpmWeightMode.PLAIN);
      expect(mwpm.info().weightMode).toBe(MwpmWeightMode.PLAIN);
      expect(uf.numEdges()).toBe(4);

      // 1 shot with D0 lit -> matches to boundary via edge 0 (flips observable)
      const det = new Uint8Array([1, 0, 0, 0]);
      const rDense = mwpm.decodeBatch(det, 1, 1);
      const rSparse = sparseMwpm.decodeBatch(det, 1, 1);
      const rUf = uf.decodeBatch(det, 1, 1);

      expect(rDense.observables[0]).toBe(1);
      expect(rSparse.observables[0]).toBe(1);
      expect(rUf[0]).toBe(1);
      expect(rDense.weights[0]).toBeCloseTo(1.0, 8);
    } finally {
      mwpm.dispose();
      sparseMwpm.dispose();
      uf.dispose();
    }

    // StimCircuit parse & detector sampling
    const sc = StimCircuit.parse(
      [
        'X_ERROR(0.1) 0',
        'M 0',
        'DETECTOR rec[-1]',
        'OBSERVABLE_INCLUDE(0) rec[-1]',
      ].join('\n')
    );
    try {
      const info = sc.info();
      expect(info.numQubits).toBe(1);
      expect(info.numMeasurements).toBe(1);
      expect(info.numDetectors).toBe(1);
      expect(info.numObservables).toBe(1);
      expect(sc.toText(true)).toContain('M 0');

      const meas = sc.sampleMeasurements(100, 11n, 1);
      expect(meas.length).toBe(100);
      const dets = sc.sampleDetectors(100, 11n, 1);
      expect(dets.detectors.length).toBe(100);
      expect(dets.observables.length).toBe(100);
    } finally {
      sc.dispose();
    }

    // StimDem parse -> makeUfDecoder
    const dem = StimDem.parse('error(0.05) D0 L0\nerror(0.05) D0 D1\nerror(0.05) D1\n');
    try {
      const dInfo = dem.info();
      expect(dInfo.numDetectors).toBe(2);
      expect(dInfo.numObservables).toBe(1);
      expect(dInfo.numEdges).toBe(3);
      expect(dem.toText()).toContain('error(');
      const edges = dem.edges();
      expect(edges.edgeA.length).toBe(3);
      const demUf = dem.makeUfDecoder(false);
      try {
        const out = demUf.decodeBatch(new Uint8Array([1, 0]), 1, 1);
        expect(out[0]).toBe(1);
      } finally {
        demUf.dispose();
      }
    } finally {
      dem.dispose();
    }

    // PauliFrame batch sampler (pre-418958df safe: p < 1.0)
    const pfInfo = pauliFrame.simdInfo();
    expect(pfInfo.lanes).toBeGreaterThanOrEqual(1);
    const pfOut = pauliFrame.sampleCircuit(
      2,
      [
        { kind: PauliFrameOpKind.H, q0: 0 },
        { kind: PauliFrameOpKind.CNOT, q0: 0, q1: 1 },
        { kind: PauliFrameOpKind.X_ERROR, q0: 0, p: 0.1 },
        { kind: PauliFrameOpKind.MEASURE, q0: 0 },
        { kind: PauliFrameOpKind.MEASURE, q0: 1 },
      ],
      64,
      123n
    );
    expect(pfOut.length).toBe(128);
  });

  it('throws RangeError on out-of-bounds or non-monotonic PauliFrame detector offsets', () => {
    const ops = [
      { kind: PauliFrameOpKind.X_ERROR, q0: 0, p: 0.1 },
      { kind: PauliFrameOpKind.MEASURE, q0: 0 },
    ];
    expect(() =>
      pauliFrame.sampleDetectors(1, ops, new Uint32Array([0, 5]), new Uint32Array([0]), 8, 1n)
    ).toThrow(RangeError);
    expect(() =>
      pauliFrame.sampleDetectors(1, ops, new Uint32Array([2, 1]), new Uint32Array([0, 1]), 8, 1n)
    ).toThrow(RangeError);
  });

  it('throws RangeError/TypeError on out-of-bounds qubits, invalid ops, or invalid probabilities in PauliFrame', () => {
    expect(() =>
      pauliFrame.sampleCircuit(
        2,
        [
          { kind: PauliFrameOpKind.H, q0: 999999 },
          { kind: PauliFrameOpKind.MEASURE, q0: 0 },
        ],
        8,
        1n
      )
    ).toThrow(RangeError);
    expect(() =>
      pauliFrame.sampleCircuit(
        2,
        [
          { kind: PauliFrameOpKind.CNOT, q0: 0, q1: 0 },
          { kind: PauliFrameOpKind.MEASURE, q0: 0 },
        ],
        8,
        1n
      )
    ).toThrow(RangeError);
    expect(() =>
      pauliFrame.sampleCircuit(
        2,
        [
          { kind: 99 as PauliFrameOpKind, q0: 0 },
          { kind: PauliFrameOpKind.MEASURE, q0: 0 },
        ],
        8,
        1n
      )
    ).toThrow(RangeError);
    expect(() =>
      pauliFrame.sampleCircuit(
        2,
        [
          { kind: PauliFrameOpKind.X_ERROR, q0: 0, p: 1.5 },
          { kind: PauliFrameOpKind.MEASURE, q0: 0 },
        ],
        8,
        1n
      )
    ).toThrow(RangeError);
    expect(() =>
      pauliFrame.sampleCircuit(2, [null as unknown as { kind: PauliFrameOpKind; q0: number }], 8, 1n)
    ).toThrow(TypeError);
    expect(() =>
      pauliFrame.sampleDetectors(
        1,
        [
          { kind: PauliFrameOpKind.H, q0: 5 },
          { kind: PauliFrameOpKind.MEASURE, q0: 0 },
        ],
        new Uint32Array([0, 1]),
        new Uint32Array([0]),
        8,
        1n
      )
    ).toThrow(RangeError);
  });
});
