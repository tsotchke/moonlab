import { describe, expect, it } from 'vitest';
import {
  BornMachine,
  Fcidump,
  FermionMap,
  Wannier90Model,
  bioFmo7SiteTransfer,
  bioQuantumBattery,
  buildFermionHamiltonian,
  chemAimdNuclearForce,
  chemSkqdSolve,
  chemSqdSolve,
  chemVibronicHolstein,
  dmftHubbardBethe,
  gstReconstruct1q,
  hepNeutrinoOscillations,
  hepSykOtoc,
  hwRydbergBlockade,
  hwTrappedIonMsGate,
  iqaeEstimate,
  lgtSchwingerExact,
  lgtSunPlaquette,
  materialsFlatbandSuperfluid,
  mlDiagnoseTrainability,
  mlEqnnForward,
  mlProjectedQuantumKernel,
  mlQbmFreeEnergy,
  mlQnnForwardBackwardBatch,
  mlQnnHvp,
  mlQrcFeatures,
  mlTtLoraCompress,
  mlTtLoraForwardBackward,
  netQkdRates,
  netRepeaterChain,
  pdeCarlemanBurgersOde,
  photonicGkpLogicalError,
  photonicPermanentRyser,
  qspEvalWx,
  qsvtApplyHermitian,
  quantumVolumeRun,
  shadowsCollectPauli,
  shadowsPredictPauli,
  shorEcdlpEstimate,
  tcadFabYieldMc,
  tcadPyeprExtract,
  tcadSigeValleySplitting,
  tcadTlsT1Budget,
  tcadTransmonSolve,
} from '../index';

describe('Domains D2, D3, D4, D8, D10, D11 & Benchmarks WASM integration suite', () => {
  it('D2: solves Transmon spectrum, pyEPR, TLS T1, fab yield, SiGe valley, Rydberg, Ion, Ryser & GKP', async () => {
    const transmon = await tcadTransmonSolve(15.0, 0.3, 0.0, 12);
    expect(transmon.freq01Ghz).toBeGreaterThan(3.0);
    expect(transmon.anharmonicityGhz).toBeCloseTo(-0.33, 0);

    const epr = await tcadPyeprExtract(15.0, 5.0, 7.0, 0.9, 0.05, 80.0, 0.5);
    expect(epr.purcellT1Us).toBeGreaterThan(0);

    const tls = await tcadTlsT1Budget({
      f01Ghz: 5.0,
      pMs: 1e-3,
      tanMs: 1e-3,
      pMa: 1e-3,
      tanMa: 1e-3,
      pSa: 1e-3,
      tanSa: 1e-3,
      pBulk: 1e-2,
      tanBulk: 1e-6,
      purcellT1Us: 500,
    });
    expect(tls.totalT1Us).toBeGreaterThan(0);

    const fab = await tcadFabYieldMc(17, 5.0, -0.3, 2.0, 0.3, 100, BigInt(11));
    expect(fab.collisionFreeYieldLasiq).toBeGreaterThanOrEqual(fab.collisionFreeYieldRaw);

    const sige = await tcadSigeValleySplitting(10.0, 5.0, 0.5, 20, BigInt(13));
    expect(sige.meanValleySplittingUev).toBeGreaterThan(0);

    const ryd = await hwRydbergBlockade(860.0, 2.0, 3.0, 0.01);
    expect(ryd.blockaded).toBe(true);

    const ion = await hwTrappedIonMsGate(10.0, 50.0, 0.08, 100.0);
    expect(ion.msGateFidelity).toBeGreaterThan(0.95);

    // 2x2 permanent of [[1, 2], [3, 4]] = 1*4 + 2*3 = 10
    const perm = await photonicPermanentRyser(2, [
      { real: 1, imag: 0 },
      { real: 2, imag: 0 },
      { real: 3, imag: 0 },
      { real: 4, imag: 0 },
    ]);
    expect(perm.real).toBeCloseTo(10, 10);
    expect(perm.imag).toBeCloseTo(0, 10);

    const gkpErr = await photonicGkpLogicalError(12.0, 0.05);
    expect(gkpErr).toBeGreaterThan(0);
    expect(gkpErr).toBeLessThan(0.5);
  });

  it('D3: solves Bethe DMFT, Wannier90 parse, Flatband superfluid lower bound & LGT Schwinger/SU(N)', async () => {
    const dmftMetal = await dmftHubbardBethe(1.0, 1.0, 20.0, 64, 30);
    expect(dmftMetal.quasiparticleWeightZ).toBeGreaterThan(0.5);
    expect(dmftMetal.isMottInsulator).toBe(false);

    const hr = `test wannier90\n2\n1\n1\n0 0 0 1 2 -0.5 0.0\n0 0 0 2 1 -0.5 0.0\n`;
    const w90 = await Wannier90Model.parseHrDat(hr);
    try {
      expect(w90.info().numWann).toBe(2);
      expect(w90.terms().length).toBe(2);
    } finally {
      w90.dispose();
    }

    const fb = await materialsFlatbandSuperfluid(-1.0, 0.1, 16);
    expect(Math.abs(fb.chernNumber)).toBeCloseTo(1.0, 2);
    expect(fb.superfluidWeightGeom).toBeGreaterThanOrEqual(fb.topologicalLowerBound - 1e-6);

    const schw = await lgtSchwingerExact(4, 0.5, 1.0, 1.0);
    expect(schw.massGap).toBeGreaterThan(0);

    const sun = await lgtSunPlaquette(2, 1.0);
    expect(Number.isFinite(sun.electricEnergy)).toBe(true);
  });

  it('D4: parses FCIDUMP, runs SQD, SKQD, AIMD force & Holstein vibronic dynamics', async () => {
    const fciTxt = `&FCI NORB=2, NELEC=2, MS2=0, &END\n-1.25 1 1 0 0\n-0.47 2 2 0 0\n0.67 1 1 1 1\n0.71 0 0 0 0\n`;
    const fci = await Fcidump.parse(fciTxt);
    try {
      const data = fci.read();
      expect(data.norb).toBe(2);
      expect(data.nelec).toBe(2);
      expect(data.eCore).toBeCloseTo(0.71, 6);
    } finally {
      fci.dispose();
    }

    const h1 = new Float64Array([-1.0, -0.2, -0.2, -0.5]);
    const h2 = new Float64Array(16);
    const fermH = await buildFermionHamiltonian(2, 0.5, h1, h2, FermionMap.JORDAN_WIGNER, 1e-12);
    try {
      const sqd = await chemSqdSolve(fermH, 1, [BigInt(0b01), BigInt(0b10)]);
      expect(sqd.subspaceDim).toBe(2);
      expect(sqd.groundEnergy).toBeLessThan(0);

      const skqd = await chemSkqdSolve(fermH, BigInt(0b01), 2);
      expect(skqd).toBeLessThan(0);
    } finally {
      fermH.dispose();
    }

    const force = await chemAimdNuclearForce((r) => 0.5 * (r - 1.4) ** 2, 2.4, 1e-4);
    expect(force).toBeCloseTo(-1.0, 4);

    const vib = await chemVibronicHolstein(0.2, 0.5, 1.0, 0.3, 4, 2.0, 40);
    expect(vib.finalDonorPop + vib.finalAcceptorPop).toBeCloseTo(1.0, 6);
  });

  it('D8: evaluates QSP Chebyshev T_3(x), QSVT, Carleman Burgers, IQAE, Shadows & GST', async () => {
    const x = 0.6;
    const t3 = 4 * x ** 3 - 3 * x;
    const qsp = await qspEvalWx(x, [0, 0, 0, 0], 3);
    expect(qsp.real).toBeCloseTo(t3, 8);

    const qsvt = await qsvtApplyHermitian(2, [0.5, 0, 0, -0.5], [0, 0, 0], 2);
    expect(qsvt[0]).toBeCloseTo(2 * 0.5 * 0.5 - 1, 6);

    const carl = await pdeCarlemanBurgersOde(0.3, 1.0, 0.5, 0.5, 4);
    expect(carl.absError).toBeLessThan(1e-3);

    const iqae = await iqaeEstimate(0.25, 0.02, 0.05, BigInt(99));
    expect(Math.abs(iqae.estimatedAmpSq - 0.25)).toBeLessThan(0.05);

    // 2-qubit Bell state (|00> + |11>)/sqrt(2) -> <Z0 Z1> = 1
    const bellPsi = new Float64Array([Math.SQRT1_2, 0, 0, 0, 0, 0, Math.SQRT1_2, 0]);
    const shadows = await shadowsCollectPauli(2, bellPsi, 400, BigInt(7));
    const zzEst = await shadowsPredictPauli(shadows, [2, 2], 8);
    expect(zzEst).toBeGreaterThan(0.5);

    const eye2 = new Float64Array([1, 0, 0, 0, 0, 0, 1, 0]);
    const gst = await gstReconstruct1q(eye2, eye2, 0.0);
    expect(gst.processFidelity).toBeCloseTo(1.0, 6);
  });

  it('D10: models repeater chain, TF-QKD beating PLOB, neutrino, SYK OTOC, FMO & quantum battery', async () => {
    const rep = await netRepeaterChain(100, 4, 0.2, 0.95, true, 1e6);
    expect(rep.endToEndFidelity).toBeGreaterThan(0.5);

    const qkd = await netQkdRates(250, 0.2, 0.02, 1e-7);
    expect(qkd.tfQkdRateBitsPerPulse).toBeGreaterThan(qkd.plobRepeaterlessBound);

    const nu = await hepNeutrinoOscillations(3, 1.0, 0.5, 1.0, 20);
    expect(nu.electronSurvivalProb).toBeGreaterThanOrEqual(0);
    expect(nu.electronSurvivalProb).toBeLessThanOrEqual(1.0001);

    const otoc = await hepSykOtoc(4, 1.0, 2.0, 40, BigInt(5));
    expect(otoc.scramblingDrop).toBeGreaterThan(0);

    const fmo = await bioFmo7SiteTransfer(0.5, 0.5, 5.0, 100);
    expect(fmo.trappedSinkEfficiency).toBeGreaterThan(0);

    const bat = await bioQuantumBattery(4, 1.0, 1.0);
    expect(bat.quantumPowerAdvantage).toBeGreaterThan(1.0);
  });

  it('D11 & Benchmarks: runs QNN adjoint+HVP, TT-LoRA, BornMachine, trainability, PQK, QBM, Shor-ECDLP & QV', async () => {
    const inputs = new Float64Array([0.1, 0.2, 0.3, 0.4]);
    const params = new Float64Array([0.5, -0.3, 0.2, 0.7]);
    const gradOut = new Float64Array([1, 1, 1, 1]);
    const qnn = await mlQnnForwardBackwardBatch({
      batchSize: 2,
      numQubits: 2,
      depth: 1,
      inputs,
      params,
      gradOut,
    });
    expect(qnn.expectations.length).toBe(4);
    expect(qnn.gradParams?.length).toBe(4);

    const hvp = await mlQnnHvp(2, 1, [0.1, 0.2], params, [1, 0, 0, 0]);
    expect(hvp.length).toBe(4);

    const wDense = new Float64Array([1, 0, 0, 0, 1, 0]);
    const lora = await mlTtLoraCompress(2, 3, 2, wDense);
    expect(lora.relFrobErr).toBeLessThan(1e-10);

    const loraFb = await mlTtLoraForwardBackward({
      batchSize: 1,
      dOut: 2,
      dIn: 3,
      rank: 2,
      x: [1, 2, 3],
      A: lora.A,
      B: lora.B,
      gradY: [1, 1],
    });
    expect(loraFb.y[0]).toBeCloseTo(1, 6);
    expect(loraFb.y[1]).toBeCloseTo(2, 6);
    expect(loraFb.gradX?.length).toBe(3);

    const bm = await BornMachine.create(3, 2, BigInt(17));
    try {
      const p0 = bm.prob(BigInt(0));
      expect(p0).toBeGreaterThanOrEqual(0);
      expect(p0).toBeLessThanOrEqual(1);
      const samples = bm.sample(8, BigInt(23));
      expect(samples.length).toBe(8);
    } finally {
      bm.dispose();
    }

    const train = await mlDiagnoseTrainability(2, 2, 8, BigInt(31));
    expect(train.gradNormMean).toBeGreaterThan(0);

    const pk = await mlProjectedQuantumKernel(2, 2, 1, inputs, params, 1.0);
    expect(pk[0]).toBeCloseTo(1.0, 8);

    const eqnn = await mlEqnnForward(2, 1, [0.3, 0.7], [0.2, 0.4]);
    expect(eqnn.length).toBe(2);
    const qrc = await mlQrcFeatures(2, [0.1, 0.5, -0.2], 0.8, BigInt(9));
    expect(qrc.length).toBe(6);

    const qbm = await mlQbmFreeEnergy(2, 1.0, [0.5, -0.5], [0.2, 0.2], [0, 0.3, 0.3, 0]);
    expect(Number.isFinite(qbm.freeEnergy)).toBe(true);

    const shor = await shorEcdlpEstimate('secp256k1');
    expect(shor.logicalQubits).toBeLessThanOrEqual(1500);
    expect(shor.toffoliCount).toBeGreaterThan(BigInt(1000000));

    const qv = await quantumVolumeRun(3, 12, BigInt(42));
    expect(qv.passed).toBe(true);
    expect(qv.meanHop).toBeGreaterThan(2 / 3);
  });
});
