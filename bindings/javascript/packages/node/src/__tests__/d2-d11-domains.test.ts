import { describe, expect, it } from 'vitest';
import {
  buildFermionHamiltonian,
  chemistry,
  FermionMap,
  materials,
  ml,
  netHepBio,
  PauliSum,
  sciml,
  tcad,
  TrainabilityStatus,
} from '../index.js';

describe('D2, D3, D4, D8, D10 & D11 Domain Substrates', () => {
  it('D2: solves Transmon, Fluxonium, pyEPR, TLS T1, Fab Yield, SiGe valley, Rydberg, Trapped Ion & Photonic', () => {
    const tr = tcad.transmonSolve(15.0, 0.25, 0.0, 20);
    expect(tr.freq01Ghz).toBeGreaterThan(3.0);
    expect(tr.anharmonicityGhz).toBeLessThan(0);

    const fl = tcad.fluxoniumSolve(4.0, 1.0, 0.5, Math.PI, 30);
    expect(fl.freq01Ghz).toBeGreaterThan(0);

    const epr = tcad.pyeprExtract(15.0, 5.0, 7.0, 0.9, 0.05, 80.0, 1.0);
    expect(epr.purcellT1Us).toBeGreaterThan(0);

    const tls = tcad.tlsT1Budget(5.0, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-5, 500.0);
    expect(tls.totalT1Us).toBeGreaterThan(0);

    const yld = tcad.fabYieldMc(27, 5.0, -0.3, 2.0, 0.4, 50, 7n);
    expect(yld.collisionFreeYieldLasiq).toBeGreaterThanOrEqual(yld.collisionFreeYieldRaw);

    const sige = tcad.sigeValleySplitting(10.0, 5.0, 0.5, 20, 11n);
    expect(sige.meanValleySplittingUev).toBeGreaterThan(0);

    const ryd = tcad.rydbergBlockade(862.6, 5.0, 4.0, 0.01);
    expect(ryd.blockaded).toBe(true);
    expect(ryd.czFidelityEst).toBeGreaterThan(0.9);

    const ion = tcad.trappedIonMsGate(10.0, 100.0, 0.1, 50.0);
    expect(ion.msGateFidelity).toBeGreaterThan(0.9);

    // 2x2 identity permanent = 1
    const eye2 = new Float64Array([1, 0, 0, 0, 0, 0, 1, 0]);
    const perm = tcad.photonicPermanentRyser(2, eye2);
    expect(perm.real).toBeCloseTo(1.0, 12);

    const gkpErr = tcad.photonicGkpLogicalError(12.0, 0.01);
    expect(gkpErr).toBeGreaterThanOrEqual(0);
    expect(gkpErr).toBeLessThan(0.5);
  });

  it('D3: runs DMFT Mott transition, Wannier90 parser, flatband superfluid weight & Schwinger/SU(N) LGT', () => {
    const metal = materials.dmftHubbardBethe(0.5, 1.0, 20.0, 64, 30);
    const mott = materials.dmftHubbardBethe(6.0, 1.0, 20.0, 64, 30);
    expect(metal.quasiparticleWeightZ).toBeGreaterThan(mott.quasiparticleWeightZ);

    const hrDat = [
      'header',
      '2',
      '1',
      '1',
      '0 0 0 1 1 -1.0 0.0',
      '0 0 0 1 2 0.5 0.0',
    ].join('\n');
    const w90 = materials.parseWannier90HrDat(hrDat);
    expect(w90.numWann).toBe(2);
    expect(w90.numTerms).toBe(2);

    const fb = materials.flatbandSuperfluid(-1.0, 0.2, 16);
    expect(Math.abs(Math.round(fb.chernNumber))).toBe(1);
    expect(fb.superfluidWeightGeom).toBeGreaterThanOrEqual(fb.topologicalLowerBound - 1e-6);

    const sch = materials.lgtSchwingerExact(4, 0.5, 1.0, 1.0);
    expect(sch.massGap).toBeGreaterThan(0);

    const sun = materials.lgtSunPlaquette(2, 1.0);
    expect(Number.isFinite(sun.electricEnergy)).toBe(true);
  });

  it('D4: parses FCIDUMP, runs SQD, SKQD, AIMD nuclear force, ADAPT-VQE & vibronic Holstein', () => {
    const fciText = [
      '&FCI NORB=2,NELEC=2,MS2=0,',
      'ORBSYM=1,1,',
      'ISYM=1',
      '&END',
      '0.6745 1 1 1 1',
      '-1.2525 1 1 0 0',
      '-0.4759 2 2 0 0',
      '0.7151 0 0 0 0',
    ].join('\n');
    const fci = chemistry.parseFcidump(fciText);
    expect(fci.norb).toBe(2);
    expect(fci.nelec).toBe(2);

    const h1 = new Float64Array([-1.25, 0, 0, -0.47]);
    const h2 = new Float64Array(16);
    h2[0] = 0.67;
    const H = buildFermionHamiltonian(2, 0.71, h1, h2, FermionMap.JORDAN_WIGNER, 1e-12);
    try {
      const sqd = chemistry.sqdSolve(H, 1, new BigUint64Array([1n, 2n, 3n]));
      expect(sqd.subspaceDim).toBeGreaterThanOrEqual(1);
      const skqdE0 = chemistry.skqdSolve(H, 1n, 3);
      expect(Number.isFinite(skqdE0)).toBe(true);

      const psi = new Float64Array([0, 0, 1, 0, 0, 0, 0, 0]);
      const adapt = chemistry.adaptSelectOperator(
        H,
        [{ qubits: [0, 1], paulis: ['X', 'Y'] }],
        psi,
        1e-6
      );
      expect(adapt.bestPoolIdx).toBe(0);
    } finally {
      H.dispose();
    }

    // E(R) = (R - 1.4)^2 -> F(R=2.0) = -dE/dR = -1.2
    const force = chemistry.aimdNuclearForce((r) => (r - 1.4) ** 2, 2.0, 1e-4);
    expect(force).toBeCloseTo(-1.2, 6);

    const vib = chemistry.vibronicHolstein(0.1, 0.2, 0.3, 0.5, 4, 2.0, 20);
    expect(vib.finalDonorPop + vib.finalAcceptorPop).toBeCloseTo(1.0, 5);
  });

  it('D8: verifies QSP Chebyshev T_2, QSVT, Carleman/Schrodingerisation PDEs, IQAE, Shadows & GST', () => {
    // phases = [0, 0, 0] -> degree 2 Chebyshev T_2(x) = 2*x^2 - 1
    const phases = new Float64Array([0, 0, 0]);
    const x = 0.6;
    const val = sciml.qspEvalWx(x, phases);
    expect(val.real).toBeCloseTo(2 * x * x - 1, 10);

    const diagA = new Float64Array([0.5, 0, 0, -0.5]);
    const pa = sciml.qsvtApplyHermitian(2, diagA, phases);
    expect(pa[0]).toBeCloseTo(2 * 0.5 * 0.5 - 1, 8);

    const carl = sciml.pdeCarlemanBurgersOde(0.2, 1.0, 0.5, 0.5, 4);
    expect(carl.absError).toBeLessThan(1e-3);

    const uInit = new Float64Array([0, 0.5, 1.0, 0.5, 0, 0, 0, 0]);
    const uOut = sciml.pdeSchrodingerisationHeat1d(0.1, 0.05, uInit);
    expect(uOut.length).toBe(8);

    const iqae = sciml.iqaeEstimate(0.35, 0.02, 0.05, 42n);
    expect(Math.abs(iqae.estimatedAmpSq - 0.35)).toBeLessThan(0.05);

    // |00> state shadows -> <Z0> ~ 1.0
    const psi00 = new Float64Array([1, 0, 0, 0, 0, 0, 0, 0]);
    const samples = sciml.shadowsCollectPauli(2, psi00, 400, 123n);
    const predZ = sciml.shadowsPredictPauli(2, samples, 5, ['Z', 'I']);
    expect(Math.abs(predZ - 1.0)).toBeLessThan(0.35);

    const uId = new Float64Array([1, 0, 0, 0, 0, 0, 1, 0]);
    const gst = sciml.gstReconstruct1q(uId, uId, 0.02);
    expect(gst.processFidelity).toBeGreaterThan(0.95);
  });

  it('D10: runs Quantum Repeater, QKD (TF-QKD > PLOB), Neutrino, SYK OTOC, FMO & Quantum Battery', () => {
    const rep = netHepBio.netRepeaterChain(100, 4, 0.2, 0.95, true, 1e6);
    expect(rep.endToEndFidelity).toBeGreaterThan(0.5);

    const qkd = netHepBio.netQkdRates(350, 0.2, 0.02, 1e-7);
    expect(qkd.tfQkdRateBitsPerPulse).toBeGreaterThan(qkd.plobRepeaterlessBound);

    const nu = netHepBio.hepNeutrinoOscillations(4, 1.0, 0.5, 1.0, 20);
    expect(nu.electronSurvivalProb).toBeGreaterThanOrEqual(0);
    expect(nu.electronSurvivalProb).toBeLessThanOrEqual(1);

    const syk = netHepBio.hepSykOtoc(4, 1.0, 2.0, 20, 7n);
    expect(syk.scramblingDrop).toBeGreaterThan(0);

    const fmo = netHepBio.bioFmo7siteTransfer(1.0, 1.0, 5.0, 50);
    expect(fmo.trappedSinkEfficiency).toBeGreaterThan(0);

    const bat = netHepBio.bioQuantumBattery(4, 1.0, 0.5);
    expect(bat.quantumPowerAdvantage).toBeGreaterThan(1.0);
  });

  it('D11: verifies exact QNN adjoint gradients vs central finite-diff, HVP, TT-LoRA, BornMachine, PQK, EQNN, QRC & QBM', () => {
    const nq = 2;
    const depth = 2;
    const inputs = new Float64Array([0.3, -0.4]);
    // moonlab_ml_qnn_forward_backward_batch expects [depth * num_qubits * 2] params (RY + RZ per qubit/layer)
    const params = new Float64Array([0.2, 0.5, -0.3, 0.7, 0.1, -0.6, 0.4, -0.2]);
    const gradOut = new Float64Array([1.0, 1.0]);

    const res = ml.qnnForwardBackwardBatch(1, nq, depth, inputs, params, gradOut);
    expect(res.gradParams).toBeDefined();
    expect(res.gradInputs).toBeDefined();

    // Central finite-difference check on all params[0..7]
    const eps = 1e-6;
    for (let k = 0; k < params.length; k++) {
      const pPlus = new Float64Array(params);
      const pMinus = new Float64Array(params);
      pPlus[k] += eps;
      pMinus[k] -= eps;
      const fPlus = ml.qnnForwardBackwardBatch(1, nq, depth, inputs, pPlus);
      const fMinus = ml.qnnForwardBackwardBatch(1, nq, depth, inputs, pMinus);
      const lossPlus = fPlus.expectations[0] + fPlus.expectations[1];
      const lossMinus = fMinus.expectations[0] + fMinus.expectations[1];
      const fd = (lossPlus - lossMinus) / (2 * eps);
      expect(res.gradParams![k]).toBeCloseTo(fd, 6);
    }

    const hvp = ml.qnnHvp(nq, depth, inputs, params, new Float64Array([1, 0, 0, 0, 0, 0, 0, 0]));
    expect(hvp.length).toBe(params.length);

    // TT-LoRA compress + forward/backward
    const W = new Float64Array([1, 2, 3, 4, 2, 4, 6, 8]); // rank-1 2x4 matrix
    const comp = ml.ttLoraCompress(2, 4, 1, W);
    expect(comp.relFrobErr).toBeLessThan(1e-10);
    const loraFb = ml.ttLoraForwardBackward(
      1,
      2,
      4,
      1,
      new Float64Array([1, 0, 1, 0]),
      comp.A,
      comp.B,
      new Float64Array([1, 1])
    );
    expect(loraFb.gradA?.length).toBe(2);

    // BornMachine
    const bm = ml.BornMachine.create(4, 2, 19n);
    try {
      const p0 = bm.prob(0n);
      expect(p0).toBeGreaterThanOrEqual(0);
      expect(p0).toBeLessThanOrEqual(1);
      const samples = bm.sample(20, 31n);
      expect(samples.length).toBe(20);
    } finally {
      bm.dispose();
    }

    const train = ml.diagnoseTrainability(2, 1, 10, 5n);
    expect([
      TrainabilityStatus.OK,
      TrainabilityStatus.WARNING_FLAT,
      TrainabilityStatus.BARREN_PLATEAU,
    ]).toContain(train.status);

    const gram = ml.projectedQuantumKernel(
      2,
      2,
      1,
      new Float64Array([0.1, 0.2, 0.5, -0.3]),
      new Float64Array([0.3, 0.4, 0.1, 0.2]),
      1.0
    );
    // Diagonal entries K(x, x) = 1
    expect(gram[0]).toBeCloseTo(1.0, 12);
    expect(gram[3]).toBeCloseTo(1.0, 12);

    // Permutation-equivariant EQNN: swapping x[0] and x[1] swaps output[0] and output[1]
    const wShared = new Float64Array([0.4, 0.25]);
    const eq1 = ml.eqnnForward(2, 1, new Float64Array([0.2, 0.9]), wShared);
    const eq2 = ml.eqnnForward(2, 1, new Float64Array([0.9, 0.2]), wShared);
    expect(eq1[0]).toBeCloseTo(eq2[1], 10);
    expect(eq1[1]).toBeCloseTo(eq2[0], 10);

    const qrc = ml.qrcFeatures(3, new Float64Array([0.1, 0.5, 0.2]), 0.8, 3n);
    expect(qrc.length).toBe(9);

    const qbm = ml.qbmFreeEnergy(
      2,
      1.5,
      new Float64Array([0.5, -0.5]),
      new Float64Array([0.2, 0.2]),
      new Float64Array([0, 0.3, 0.3, 0])
    );
    expect(Number.isFinite(qbm.freeEnergy)).toBe(true);
    expect(qbm.zExpectations.length).toBe(2);
  });

  it('throws cleanly on undersized chemistry/ML TypedArrays and invalid callback returns', () => {
    const H = PauliSum.create(2);
    H.add([0], ['Z'], 1.0);
    try {
      expect(() =>
        chemistry.adaptSelectOperator(H, [{ qubits: [0], paulis: ['X'] }], new Float64Array(2))
      ).toThrow();
      expect(() =>
        chemistry.adaptSelectOperator(H, [{ qubits: [9], paulis: ['X'] }], new Float64Array(8))
      ).toThrow();
      expect(() => chemistry.skqdSolve(H, 999999n, 3)).toThrow(RangeError);
      expect(() => chemistry.sqdSolve(H, 10, new BigUint64Array([1n]))).toThrow(RangeError);
    } finally {
      H.dispose();
    }
    const psi00 = new Float64Array([1, 0, 0, 0, 0, 0, 0, 0]);
    const samples = sciml.shadowsCollectPauli(2, psi00, 10, 1n);
    expect(() => sciml.shadowsPredictPauli(100, samples, 1, new Uint8Array(100))).toThrow(RangeError);
    expect(() => sciml.shadowsPredictPauli(2, samples, 1, new Uint8Array([99, 0]))).toThrow(RangeError);
    expect(() =>
      chemistry.aimdNuclearForce((() => 'bad') as unknown as (bondR: number) => number, 1.4, 1e-4)
    ).toThrow(TypeError);
    expect(() =>
      ml.ttLoraForwardBackward(
        2,
        2,
        4,
        1,
        new Float64Array(1),
        new Float64Array(1),
        new Float64Array(1)
      )
    ).toThrow();
  });
});
