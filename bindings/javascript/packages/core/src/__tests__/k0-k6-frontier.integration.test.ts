import { describe, expect, it } from 'vitest';
import {
  NdPauli,
  NonDenseState,
  StateRep,
  FermionMap,
  PauliStr,
  PauliSum,
  SparsePauliOp,
  ZneMethod,
  buildFermionHamiltonian,
  eriDoubleFactorize,
  pecDecomposeDepolarizing1q,
  spdTfim2dQuench,
  taperZ2,
  zneMitigate,
  zneRichardson,
  Ipeps,
  Qtci,
  mpdoTruncatePositive,
  planContraction,
  grapeOptimize,
  lindbladEvolve,
  nvMagnetometryRamsey,
  qfiDensityMatrix,
  MWPM_BOUNDARY,
  MwpmDecoder,
  MwpmMode,
  ParityMatrix,
  QldpcDecoderKind,
  StimCircuit,
  StimDem,
  magicStateCultivationEstimate,
  CryptoTarget,
  IrCircuit,
  estimateCryptanalysis,
  synthesizeRzCliffordT,
  FndsaLevel,
  HqcLevel,
  MldsaLevel,
  MlkemLevel,
  SlhdsaLevel,
  eatDiqrngCertify,
  fndsaKeygen,
  fndsaSign,
  fndsaVerify,
  hqcDecaps,
  hqcEncaps,
  hqcKeygen,
  mldsaKeygen,
  mldsaSign,
  mldsaVerify,
  mlkemCheckDk,
  mlkemCheckEk,
  mlkemDecaps,
  mlkemEncaps,
  mlkemKeygen,
  qrngBytes,
  qrngDiMinEntropyFromChsh,
  qrngDiRawBytesForOutput,
  qrngDiToeplitzExtract,
  qrngProbeOsEntropy,
  slhdsaKeygen,
  slhdsaSign,
  slhdsaVerify,
} from '../index';

describe('K0-K6 Frontier WASM integration suite', () => {
  it('K0: simulates 100-qubit sparse GHZ, symmetry sector, LIMDD, compressed, and adaptive states', async () => {
    const ghz = await NonDenseState.create(100, StateRep.SPARSE);
    try {
      ghz.applyH(0);
      for (let q = 0; q < 99; q++) ghz.applyCnot(q, q + 1);
      ghz.flush();

      expect(ghz.normSq()).toBeCloseTo(1.0, 10);
      expect(
        ghz.expectationPauli([
          { qubit: 0, pauli: NdPauli.Z },
          { qubit: 99, pauli: NdPauli.Z },
        ])
      ).toBeCloseTo(1.0, 10);

      const ampAllZero = ghz.getAmplitude(BigInt(0));
      const ampAllOne = ghz.getAmplitude((BigInt(1) << BigInt(100)) - BigInt(1));
      expect(Math.hypot(ampAllZero.real, ampAllZero.imag)).toBeCloseTo(Math.SQRT1_2, 8);
      expect(Math.hypot(ampAllOne.real, ampAllOne.imag)).toBeCloseTo(Math.SQRT1_2, 8);

      const shots = ghz.sample(16, BigInt(42));
      expect(shots.length).toBe(16);
      const allOnes = (BigInt(1) << BigInt(100)) - BigInt(1);
      for (const s of shots) {
        expect(s === BigInt(0) || s === allOnes).toBe(true);
      }

      const tel = ghz.telemetry();
      expect(tel.activeRep).toBe(StateRep.SPARSE);
      expect(tel.numQubits).toBe(100);
    } finally {
      ghz.dispose();
    }

    const sector = await NonDenseState.createSector(6, 2);
    try {
      sector.setBasis(BigInt(0b000011));
      sector.applyGivens(1, 2, Math.PI / 2);
      expect(sector.normSq()).toBeCloseTo(1.0, 10);
      expect(sector.telemetry().particleCount).toBe(2);
    } finally {
      sector.dispose();
    }

    const limdd = await NonDenseState.create(8, StateRep.LIMDD);
    try {
      limdd.applyH(0).applyCnot(0, 1);
      expect(limdd.normSq()).toBeCloseTo(1.0, 8);
    } finally {
      limdd.dispose();
    }

    const comp = await NonDenseState.create(4, StateRep.COMPRESSED);
    try {
      comp.applyH(0).applyCnot(0, 1);
      expect(comp.normSq()).toBeCloseTo(1.0, 4);
    } finally {
      comp.dispose();
    }

    const adaptive = await NonDenseState.create(4, StateRep.ADAPTIVE);
    try {
      adaptive.applyH(0).applyCnot(0, 1);
      expect(adaptive.normSq()).toBeCloseTo(1.0, 8);
    } finally {
      adaptive.dispose();
    }
  });

  it('K1: exercises PauliSum, SPD TFIM quench, fermion Z2 tapering, DF-ERI, PEC, and ZNE', async () => {
    const sum = await PauliSum.create(4, 16);
    try {
      const z0 = PauliStr.fromMap({ 0: SparsePauliOp.Z });
      const x1 = PauliStr.fromMap({ 1: SparsePauliOp.X });
      sum.add(z0, { real: 0.5, imag: 0 });
      sum.add(x1, { real: 0.25, imag: 0 });
      expect(sum.get(z0).real).toBeCloseTo(0.5, 10);
      sum.scale({ real: 2, imag: 0 });
      expect(sum.l1Norm()).toBeCloseTo(1.5, 10);
      sum.applyH(1);
      expect(sum.expectZero()).toBeCloseTo(1.5, 10);
    } finally {
      sum.dispose();
    }

    const quench = await spdTfim2dQuench({
      rows: 2,
      cols: 2,
      J: 1.0,
      h: 0.5,
      dt: 0.05,
      trotterSteps: 3,
      observable: PauliStr.fromMap({ 0: SparsePauliOp.Z }),
      config: { maxWeight: 4, maxTerms: 256, coeffThreshold: 1e-6 },
    });
    expect(quench.expectation).toBeLessThanOrEqual(1.0001);
    expect(quench.expectation).toBeGreaterThan(-1.0001);

    // 2-orbital diagonal h1 -> Z2 symmetry tapering removes both qubits
    const h1 = new Float64Array([1.0, 0.0, 0.0, -0.5]);
    const h2 = new Float64Array(16);
    const fermH = await buildFermionHamiltonian(2, 0.0, h1, h2, FermionMap.JORDAN_WIGNER, 1e-12);
    try {
      const tapered = await taperZ2(fermH);
      try {
        expect(tapered.numRemoved).toBeGreaterThanOrEqual(1);
      } finally {
        tapered.hamiltonian.dispose();
      }
    } finally {
      fermH.dispose();
    }

    // Simple symmetric 2-orbital chemist ERI tensor V[p,q,r,s]
    const eri = new Float64Array(16);
    eri[0] = 0.75; // (00|00)
    eri[15] = 0.75; // (11|11)
    eri[3] = 0.25; // (00|11)
    eri[12] = 0.25; // (11|00)
    const df = await eriDoubleFactorize(2, eri, 1e-10);
    expect(df.rankL).toBeGreaterThanOrEqual(1);
    expect(df.frobeniusError).toBeLessThan(1e-8);

    const pec = await pecDecomposeDepolarizing1q(0.02);
    expect(pec.gamma).toBeCloseTo((1 + 0.01) / 0.98, 8);

    const rich = await zneRichardson([1.0, 2.0, 3.0], [0.8, 0.6, 0.4]);
    expect(rich.extrapolated).toBeCloseTo(1.0, 8);

    const mit = await zneMitigate([1.0, 2.0, 3.0], ZneMethod.LINEAR, (l) => 0.9 - 0.1 * l);
    expect(mit.extrapolated).toBeCloseTo(0.9, 8);
  });

  it('K2: plans hypergraph contractions, truncates MPDO positively, runs iPEPS (D=2, chi=4) & QTCI', async () => {
    const plan = await planContraction({
      indexDims: [4, 8, 4],
      tensors: [
        [0, 1],
        [1, 2],
      ],
      outputIndices: [0, 2],
    });
    expect(plan.numSteps).toBe(1);
    expect(plan.totalFlops).toBeGreaterThan(0);

    // 2x2 Kraus factor M = [[1/sqrt(2), 0], [0, 1/sqrt(2)]] -> rho = I/2
    const mIn = [
      { real: Math.SQRT1_2, imag: 0 },
      { real: 0, imag: 0 },
      { real: 0, imag: 0 },
      { real: Math.SQRT1_2, imag: 0 },
    ];
    const trunc = await mpdoTruncatePositive(2, 2, mIn, 2);
    expect(trunc.minEigenvalue).toBeGreaterThanOrEqual(-1e-12);
    expect(trunc.traceValue).toBeCloseTo(1.0, 10);

    // D=2, chi=4 -> chi*D*D = 16 <= 64 (safe for pre-merge ord[64])
    const ipeps = await Ipeps.create(2, 4);
    try {
      ipeps.setProduct(0.3);
      ipeps.simpleUpdateTfim(1.0, 2.5, 0.02, 5);
      const exp = ipeps.ctmrgExpect(1.0, 2.5, 6);
      expect(Number.isFinite(exp.energyPerSite)).toBe(true);
      expect(exp.energyPerSite).toBeLessThan(0);
    } finally {
      ipeps.dispose();
    }

    const qtci = await Qtci.build((x) => x * x, 0.0, 1.0, 8, 8, 1e-8);
    try {
      const integral = qtci.integrate();
      expect(integral).toBeCloseTo(1 / 3, 2);
    } finally {
      qtci.dispose();
    }
  });

  it('K3: evolves Lindblad amplitude damping, optimizes GRAPE X gate, computes QFI & NV sensitivity', async () => {
    // 2-level system: H = 0, collapse op sqrt(gamma)|0><1|
    const H = new Float64Array(8);
    const L = new Float64Array([0, 0, 1, 0, 0, 0, 0, 0]);
    const rho1 = new Float64Array([0, 0, 0, 0, 0, 0, 1, 0]);
    const rhoOut = await lindbladEvolve({
      dim: 2,
      hamiltonian: H,
      collapseOps: [L],
      rhoInit: rho1,
      dt: 0.1,
      numSteps: 60,
    });
    expect(rhoOut[0]).toBeGreaterThan(0.99); // relaxed to |0><0|

    // Optimize single-qubit X gate using control H_x = sigma_x / 2
    const sigmaXHalf = new Float64Array([0, 0, 0.5, 0, 0.5, 0, 0, 0]);
    const targetX = new Float64Array([0, 0, 1, 0, 1, 0, 0, 0]);
    const grape = await grapeOptimize({
      dim: 2,
      hDrift: H,
      hControls: [sigmaXHalf],
      uTarget: targetX,
      nSlices: 10,
      dt: 0.2,
      maxIters: 80,
      lr: 0.5,
      targetFidelity: 0.999,
      initialControls: new Float64Array(10).fill(0.5),
    });
    expect(grape.finalFidelity).toBeGreaterThan(0.99);

    // Pure |0><0| under G = sigma_x / 2 -> F_Q = 1.0
    const rho0 = new Float64Array([1, 0, 0, 0, 0, 0, 0, 0]);
    const qfi = await qfiDensityMatrix({ dim: 2, rho: rho0, generator: sigmaXHalf });
    expect(qfi.qfi).toBeCloseTo(1.0, 6);

    const nv = await nvMagnetometryRamsey({
      t2StarS: 2e-6,
      t2EchoS: 500e-6,
      contrast: 0.03,
      photonsPerShot: 0.1,
      overheadS: 1e-6,
      numNv: 1,
    });
    expect(nv.dcRamseyTPerRtHz).toBeGreaterThan(0);
    expect(nv.acCpmgTPerRtHz).toBeLessThan(nv.dcRamseyTPerRtHz);
  });

  it('K4: decodes Steane/BB qLDPC, MWPM, Stim circuits & DEMs, and estimates cultivation', async () => {
    const steane = await ParityMatrix.steane713();
    try {
      const err = new Uint8Array([0, 0, 1, 0, 0, 0, 0]);
      const syn = steane.syndrome(err);
      const priors = new Float64Array(7).fill(0.05);
      const dec = steane.decode(syn, priors, { kind: QldpcDecoderKind.BP_OSD_0 });
      expect(dec.converged).toBe(true);
      expect(dec.weight).toBe(1);
    } finally {
      steane.dispose();
    }

    const bb = await ParityMatrix.bivariateBicycle72126();
    try {
      expect(bb.info().numVars).toBe(72);
    } finally {
      bb.dispose();
    }

    const cult = await magicStateCultivationEstimate(3, 1e-3, 500, BigInt(7));
    expect(cult.survivalProbability).toBeGreaterThan(0);
    expect(cult.survivalProbability).toBeLessThanOrEqual(1);

    const mwpm = await MwpmDecoder.create(2, 1, [
      { a: 0, b: MWPM_BOUNDARY, weight: 1.0, observables: 1 },
      { a: 0, b: 1, weight: 1.0, observables: 0 },
      { a: 1, b: MWPM_BOUNDARY, weight: 1.0, observables: 0 },
    ]);
    try {
      mwpm.setWeightMode(MwpmMode.PLAIN);
      const det = new Uint8Array([1, 0, 0, 1]); // shot 0: D0 lit; shot 1: D1 lit
      const res = mwpm.decodeBatchWeights(det, 2);
      expect(res.observables[0]).toBe(1);
      expect(res.observables[1]).toBe(0);
    } finally {
      mwpm.dispose();
    }

    const stim = await StimCircuit.parse(
      `H 0\nCNOT 0 1\nX_ERROR(0.1) 0\nM 0 1\nDETECTOR rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]\n`
    );
    try {
      expect(stim.numQubits()).toBe(2);
      expect(stim.numDetectors()).toBe(1);
      const det = stim.sampleDetectors(32, BigInt(123));
      expect(det.detectors.length).toBe(32);
    } finally {
      stim.dispose();
    }

    const dem = await StimDem.parse(`error(0.05) D0 L0\nerror(0.05) D0 D1\nerror(0.05) D1\n`);
    try {
      expect(dem.numEdges()).toBe(3);
      const uf = dem.makeUfDecoder(false);
      try {
        const obs = uf.decodeBatch(new Uint8Array([1, 0]), 1);
        expect(obs[0]).toBe(1);
      } finally {
        uf.dispose();
      }
    } finally {
      dem.dispose();
    }
  });

  it('K5 + D1: parses OpenQASM3, emits QIR, executes K0, optimizes ZX, routes SABRE, checks QCEC & QRE', async () => {
    const qasm = `OPENQASM 3.0;\nqubit[2] q;\nbit[2] c;\nh q[0];\ncx q[0], q[1];\nc[0] = measure q[0];\nc[1] = measure q[1];\n`;
    const ir = await IrCircuit.parseQasm3(qasm);
    try {
      expect(ir.info().numQubits).toBe(2);
      expect(ir.ops().length).toBe(ir.info().numOps);
      const qir = ir.emitQir('bell');
      expect(qir).toContain('define');

      const nd = await NonDenseState.create(2, StateRep.SPARSE);
      try {
        const cbits = ir.executeK0(nd, BigInt(19));
        expect(cbits[0]).toBe(cbits[1]);
      } finally {
        nd.dispose();
      }

      // Unitary equivalence check on pure unitary subcircuit
      const u1 = await IrCircuit.create(2, 0);
      const u2 = await IrCircuit.create(2, 0);
      try {
        u1.h(0).t(0).tdg(0).cx(0, 1);
        u2.h(0).cx(0, 1);
        const zx = u1.optimizeZx();
        try {
          expect(zx.stats.tCountAfter).toBe(0);
          const eq = zx.circuit.checkEquivalence(u2);
          expect(eq.equivalent).toBe(true);
          expect(eq.processFidelity).toBeCloseTo(1.0, 6);
        } finally {
          zx.circuit.dispose();
        }

        const routed = u1.routeSabre(3, [[0, 1], [1, 2]], 0.01);
        try {
          expect(routed.circuit.info().numQubits).toBeGreaterThanOrEqual(2);
        } finally {
          routed.circuit.dispose();
        }

        const qre = u1.estimateResources(1e-3, 1.0, 1e-2);
        expect(qre.logicalQubits).toBe(2);
      } finally {
        u2.dispose();
        u1.dispose();
      }
    } finally {
      ir.dispose();
    }

    const rzSynth = await synthesizeRzCliffordT(0.25, 1e-4);
    expect(rzSynth.tCount).toBeGreaterThan(0);

    const rsaReport = await estimateCryptanalysis(CryptoTarget.SHOR_RSA, 2048, 64);
    expect(rsaReport.logicalQubits).toBeGreaterThan(2000);
    expect(rsaReport.log2TGates).toBeGreaterThan(20);
  });

  it('K6: runs ML-DSA, SLH-DSA, FN-DSA, HQC, ML-KEM-768, EAT DI-QRNG, OS entropy & Toeplitz', async () => {
    const seed32 = new Uint8Array(32).map((_, i) => (i * 17 + 3) & 0xff);
    const seed48 = new Uint8Array(48).map((_, i) => (i * 13 + 5) & 0xff);
    const msg = new TextEncoder().encode('moonlab-k6-pqc-test');

    const mldsa = await mldsaKeygen(MldsaLevel.MLDSA_44, seed32);
    const mldsaSig = await mldsaSign(mldsa.secretKey, msg);
    expect(await mldsaVerify(mldsa.publicKey, msg, mldsaSig)).toBe(true);
    const badMsg = new Uint8Array(msg);
    badMsg[0] ^= 1;
    expect(await mldsaVerify(mldsa.publicKey, badMsg, mldsaSig)).toBe(false);

    const slh = await slhdsaKeygen(SlhdsaLevel.SLHDSA_128F, seed48);
    const slhSig = await slhdsaSign(slh.secretKey, msg);
    expect(await slhdsaVerify(slh.publicKey, msg, slhSig)).toBe(true);

    const fndsa = await fndsaKeygen(FndsaLevel.FNDSA_512, seed32);
    const fndsaSig = await fndsaSign(fndsa.secretKey, msg);
    expect(await fndsaVerify(fndsa.publicKey, msg, fndsaSig)).toBe(true);

    const hqc = await hqcKeygen(HqcLevel.HQC_128, seed32);
    const hqcEnc = await hqcEncaps(hqc.publicKey, seed32);
    const hqcDec = await hqcDecaps(hqc.secretKey, hqcEnc.ciphertext);
    expect(Buffer.from(hqcDec).equals(Buffer.from(hqcEnc.sharedSecret))).toBe(true);

    const mlkem = await mlkemKeygen(MlkemLevel.MLKEM_768);
    expect(await mlkemCheckEk(MlkemLevel.MLKEM_768, mlkem.publicKey)).toBe(true);
    expect(await mlkemCheckDk(MlkemLevel.MLKEM_768, mlkem.secretKey)).toBe(true);
    const mkEnc = await mlkemEncaps(MlkemLevel.MLKEM_768, mlkem.publicKey);
    const mkDec = await mlkemDecaps(MlkemLevel.MLKEM_768, mlkem.secretKey, mkEnc.ciphertext);
    expect(Buffer.from(mkDec).equals(Buffer.from(mkEnc.sharedSecret))).toBe(true);

    const osEnt = await qrngProbeOsEntropy(512);
    expect(osEnt.bytes.length).toBe(512);
    expect(osEnt.shannonBitsPerByte).toBeGreaterThan(6.5);

    const qBytes = await qrngBytes(64);
    expect(qBytes.length).toBe(64);

    const eat = await eatDiqrngCertify(2.75, 100000);
    expect(eat.bellViolated).toBe(true);
    expect(eat.certifiedMinEntropyBits).toBeGreaterThan(0);

    const hMin = await qrngDiMinEntropyFromChsh(2.75);
    expect(hMin).toBeGreaterThan(0.5);
    const rawLen = await qrngDiRawBytesForOutput(2.75, 16, 32);
    expect(rawLen).toBeGreaterThan(16);

    const raw = await qrngBytes(rawLen);
    const seed = await qrngBytes(rawLen + 16);
    const extracted = await qrngDiToeplitzExtract(raw, seed, 16);
    expect(extracted.length).toBe(16);
  });
});
