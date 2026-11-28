import type { Complex } from './complex.js';
import { getNativeAddon } from './native-loader.js';
import type { PauliStringInput, PauliSum } from './pauli-sparse.js';
import { CanonicalPauli, type PauliLetter } from './quantum-state.js';

export enum TrainabilityStatus {
  OK = 0,
  WARNING_FLAT = 1,
  BARREN_PLATEAU = 2,
}

export interface TransmonSpectrum {
  freq01Ghz: number;
  freq12Ghz: number;
  anharmonicityGhz: number;
  chargeDispersionGhz: number;
  levelsGhz: Float64Array;
}

export interface FluxoniumSpectrum {
  freq01Ghz: number;
  freq12Ghz: number;
  anharmonicityGhz: number;
  levelsGhz: Float64Array;
}

export interface PyEprResult {
  selfKerrQMhz: number;
  selfKerrRMhz: number;
  crossKerrChiMhz: number;
  purcellT1Us: number;
}

export interface TlsT1Budget {
  totalT1Us: number;
  qTotal: number;
  lossMs: number;
  lossMa: number;
  lossSa: number;
  lossBulk: number;
  lossPurcell: number;
}

export interface FabYieldResult {
  numQubits: number;
  collisionFreeYieldRaw: number;
  collisionFreeYieldLasiq: number;
  avgCollisionsRaw: number;
  avgCollisionsLasiq: number;
}

export interface SigeValleyResult {
  groundEnergyMev: number;
  meanValleySplittingUev: number;
  minValleySplittingUev: number;
  maxValleySplittingUev: number;
}

export interface RydbergResult {
  blockadeRadiusUm: number;
  vVdwMhz: number;
  blockaded: boolean;
  czFidelityEst: number;
}

export interface TrappedIonResult {
  motionalHeatingQuanta: number;
  msGateFidelity: number;
}

export interface DmftResult {
  hubbardU: number;
  halfBandwidthD: number;
  quasiparticleWeightZ: number;
  doubleOccupancy: number;
  spectralDosFermi: number;
  selfConsistencyErr: number;
  itersUsed: number;
  isMottInsulator: boolean;
}

export interface Wannier90Term {
  rx: number;
  ry: number;
  rz: number;
  m: number;
  n: number;
  hop: Complex;
}

export interface Wannier90Model {
  numWann: number;
  numTerms: number;
  terms: Wannier90Term[];
}

export interface FlatbandGeomResult {
  chernNumber: number;
  integratedMetric: number;
  superfluidWeightGeom: number;
  topologicalLowerBound: number;
}

export interface SchwingerResult {
  numSites: number;
  groundEnergy: number;
  firstExcitedEnergy: number;
  massGap: number;
  chiralCondensate: number;
}

export interface FcidumpData {
  norb: number;
  nelec: number;
  ms2: number;
  eCore: number;
  h1: Float64Array;
  h2: Float64Array;
}

export interface SqdResult {
  subspaceDim: number;
  groundEnergy: number;
  firstExcitedEnergy: number;
  recoveredConfigs: number;
}

export interface AdaptSelectResult {
  bestPoolIdx: number;
  maxAbsGradient: number;
  prunedOperators: number;
  converged: boolean;
}

export interface VibronicResult {
  finalDonorPop: number;
  finalAcceptorPop: number;
  meanPhononNumber: number;
}

export interface CarlemanResult {
  finalU: number;
  analyticU: number;
  absError: number;
  carlemanDim: number;
}

export interface IqaeResult {
  estimatedAmpSq: number;
  ciLow: number;
  ciHigh: number;
  totalOracleCalls: number;
  maxGroverPowerK: number;
}

export interface GstResult {
  ptm: Float64Array;
  processFidelity: number;
  diamondEst: number;
}

export interface RepeaterResult {
  rawLinkTransmittance: number;
  bbpsswPurifiedFidelity: number;
  bbpsswSuccessProb: number;
  endToEndFidelity: number;
  entanglementRateHz: number;
}

export interface QkdRates {
  distanceKm: number;
  transmittanceEta: number;
  plobRepeaterlessBound: number;
  bb84RateBitsPerPulse: number;
  tfQkdRateBitsPerPulse: number;
}

export interface NeutrinoResult {
  numNeutrinos: number;
  electronSurvivalProb: number;
  flavorEntanglementS: number;
}

export interface SykOtocResult {
  otocT0: number;
  otocFinal: number;
  scramblingDrop: number;
}

export interface FmoResult {
  site1FinalPop: number;
  site3TargetPop: number;
  trappedSinkEfficiency: number;
}

export interface QuantumBatteryResult {
  numCells: number;
  maxStoredEnergy: number;
  peakChargingPowerCollective: number;
  peakChargingPowerParallel: number;
  quantumPowerAdvantage: number;
}

export interface QnnForwardBackwardResult {
  expectations: Float64Array;
  gradInputs?: Float64Array;
  gradParams?: Float64Array;
}

export interface TtLoraCompressResult {
  A: Float64Array;
  B: Float64Array;
  relFrobErr: number;
}

export interface TtLoraForwardBackwardResult {
  y: Float64Array;
  gradX?: Float64Array;
  gradA?: Float64Array;
  gradB?: Float64Array;
}

export interface TrainabilityReport {
  numQubits: number;
  depth: number;
  gradVarianceTheta0: number;
  gradNormMean: number;
  pqkFeatureVariance: number;
  estimatedQfiTrace: number;
  status: TrainabilityStatus;
}

export interface QbmFreeEnergyResult {
  freeEnergy: number;
  zExpectations: Float64Array;
}

function encodePauliArray(
  paulis: Array<PauliLetter | CanonicalPauli> | Uint8Array
): Uint8Array {
  if (paulis instanceof Uint8Array) return paulis;
  const out = new Uint8Array(paulis.length);
  for (let i = 0; i < paulis.length; i++) {
    const p = paulis[i];
    if (typeof p === 'number') {
      out[i] = p;
    } else {
      out[i] =
        p === 'X'
          ? CanonicalPauli.X
          : p === 'Y'
            ? CanonicalPauli.Y
            : p === 'Z'
              ? CanonicalPauli.Z
              : CanonicalPauli.I;
    }
  }
  return out;
}

// D2: TCAD & Multi-Modality Hardware
export const tcad = {
  transmonSolve(ejGhz: number, ecGhz: number, ng: number = 0, nCut: number = 25): TransmonSpectrum {
    return getNativeAddon().tcadTransmonSolve(ejGhz, ecGhz, ng, nCut) as TransmonSpectrum;
  },
  fluxoniumSolve(
    ejGhz: number,
    ecGhz: number,
    elGhz: number,
    phiExtRad: number,
    nFock: number = 40
  ): FluxoniumSpectrum {
    return getNativeAddon().tcadFluxoniumSolve(
      ejGhz,
      ecGhz,
      elGhz,
      phiExtRad,
      nFock
    ) as FluxoniumSpectrum;
  },
  pyeprExtract(
    ejGhz: number,
    fqGhz: number,
    frGhz: number,
    pq: number,
    pr: number,
    gMhz: number,
    kappaMhz: number
  ): PyEprResult {
    return getNativeAddon().tcadPyeprExtract(
      ejGhz,
      fqGhz,
      frGhz,
      pq,
      pr,
      gMhz,
      kappaMhz
    ) as PyEprResult;
  },
  tlsT1Budget(
    f01Ghz: number,
    pMs: number,
    tanMs: number,
    pMa: number,
    tanMa: number,
    pSa: number,
    tanSa: number,
    pBulk: number,
    tanBulk: number,
    purcellT1Us: number
  ): TlsT1Budget {
    return getNativeAddon().tcadTlsT1Budget(
      f01Ghz,
      pMs,
      tanMs,
      pMa,
      tanMa,
      pSa,
      tanSa,
      pBulk,
      tanBulk,
      purcellT1Us
    ) as TlsT1Budget;
  },
  fabYieldMc(
    numQubits: number,
    targetFGhz: number,
    anharmGhz: number,
    jjSigmaPct: number,
    lasiqResidualPct: number,
    mcChips: number,
    seed: bigint = 1n
  ): FabYieldResult {
    return getNativeAddon().tcadFabYieldMc(
      numQubits,
      targetFGhz,
      anharmGhz,
      jjSigmaPct,
      lasiqResidualPct,
      mcChips,
      seed
    ) as FabYieldResult;
  },
  sigeValleySplitting(
    wellWidthNm: number,
    eFieldMvM: number,
    geInterfaceWidthNm: number,
    mcRealizations: number,
    seed: bigint = 1n
  ): SigeValleyResult {
    return getNativeAddon().tcadSigeValleySplitting(
      wellWidthNm,
      eFieldMvM,
      geInterfaceWidthNm,
      mcRealizations,
      seed
    ) as SigeValleyResult;
  },
  rydbergBlockade(
    c6GhzUm6: number,
    rabiMhz: number,
    atomDistUm: number,
    atomLossProb: number = 0.01
  ): RydbergResult {
    return getNativeAddon().hwRydbergBlockade(
      c6GhzUm6,
      rabiMhz,
      atomDistUm,
      atomLossProb
    ) as RydbergResult;
  },
  trappedIonMsGate(
    heatingRateQPerS: number,
    gateTimeUs: number,
    lambDickeEta: number,
    shuttlingTimeUs: number
  ): TrappedIonResult {
    return getNativeAddon().hwTrappedIonMsGate(
      heatingRateQPerS,
      gateTimeUs,
      lambDickeEta,
      shuttlingTimeUs
    ) as TrappedIonResult;
  },
  photonicPermanentRyser(n: number, matInterleaved: Float64Array): Complex {
    return getNativeAddon().photonicPermanentRyser(n, matInterleaved) as Complex;
  },
  photonicGkpLogicalError(squeezingDb: number, photonLossProb: number): number {
    return getNativeAddon().photonicGkpLogicalError(squeezingDb, photonLossProb) as number;
  },
};

// D3: Correlated Materials & Lattice Gauge Theory
export const materials = {
  dmftHubbardBethe(
    hubbardU: number,
    hoppingT: number,
    beta: number,
    nMatsubara: number = 128,
    maxIters: number = 50
  ): DmftResult {
    return getNativeAddon().dmftHubbardBethe(
      hubbardU,
      hoppingT,
      beta,
      nMatsubara,
      maxIters
    ) as DmftResult;
  },
  parseWannier90HrDat(text: string): Wannier90Model {
    return getNativeAddon().wannier90ParseHrDat(text) as Wannier90Model;
  },
  flatbandSuperfluid(
    massM: number,
    pairingDelta: number,
    nkGrid: number = 16
  ): FlatbandGeomResult {
    return getNativeAddon().materialsFlatbandSuperfluid(
      massM,
      pairingDelta,
      nkGrid
    ) as FlatbandGeomResult;
  },
  lgtSchwingerExact(
    numSites: number,
    mass: number,
    couplingG: number,
    latticeA: number
  ): SchwingerResult {
    return getNativeAddon().lgtSchwingerExact(
      numSites,
      mass,
      couplingG,
      latticeA
    ) as SchwingerResult;
  },
  lgtSunPlaquette(
    gaugeN: number,
    couplingG: number
  ): { electricEnergy: number; plaquetteExp: number } {
    return getNativeAddon().lgtSunPlaquette(gaugeN, couplingG) as {
      electricEnergy: number;
      plaquetteExp: number;
    };
  },
};

// D4: Frontier Quantum Chemistry
export const chemistry = {
  parseFcidump(text: string): FcidumpData {
    return getNativeAddon().fcidumpParse(text) as FcidumpData;
  },
  sqdSolve(H: PauliSum, targetNelec: number, rawBitstrings: BigUint64Array): SqdResult {
    return getNativeAddon().chemSqdSolve(H._handle, targetNelec, rawBitstrings) as SqdResult;
  },
  skqdSolve(H: PauliSum, hfBitstring: bigint, krylovDim: number): number {
    return getNativeAddon().chemSkqdSolve(H._handle, hfBitstring, krylovDim) as number;
  },
  aimdNuclearForce(
    energyFn: (bondR: number) => number,
    bondR: number,
    dr: number = 1e-4
  ): number {
    return getNativeAddon().chemAimdNuclearForce(energyFn, bondR, dr) as number;
  },
  adaptSelectOperator(
    H: PauliSum,
    poolOps: PauliStringInput[],
    stateVecInterleaved: Float64Array,
    gradTol: number = 1e-4
  ): AdaptSelectResult {
    const encoded = poolOps.map((op) => ({
      qubits: op.qubits instanceof Uint32Array ? op.qubits : new Uint32Array(op.qubits),
      paulis: encodePauliArray(op.paulis),
    }));
    return getNativeAddon().chemAdaptSelectOperator(
      H._handle,
      encoded,
      stateVecInterleaved,
      gradTol
    ) as AdaptSelectResult;
  },
  vibronicHolstein(
    deltaE: number,
    vCouple: number,
    omegaVib: number,
    huangRhysG: number,
    nVibLevels: number,
    tEnd: number,
    steps: number
  ): VibronicResult {
    return getNativeAddon().chemVibronicHolstein(
      deltaE,
      vCouple,
      omegaVib,
      huangRhysG,
      nVibLevels,
      tEnd,
      steps
    ) as VibronicResult;
  },
};

// D8: Scientific Computing, QSP/QSVT, PDE, IQAE, Classical Shadows, GST
export const sciml = {
  qspEvalWx(x: number, phases: Float64Array): Complex {
    return getNativeAddon().qspEvalWx(x, phases) as Complex;
  },
  qsvtApplyHermitian(dim: number, aSym: Float64Array, phases: Float64Array): Float64Array {
    return getNativeAddon().qsvtApplyHermitian(dim, aSym, phases) as Float64Array;
  },
  pdeCarlemanBurgersOde(
    u0: number,
    nu: number,
    alpha: number,
    tEnd: number,
    carlemanOrder: number
  ): CarlemanResult {
    return getNativeAddon().pdeCarlemanBurgersOde(
      u0,
      nu,
      alpha,
      tEnd,
      carlemanOrder
    ) as CarlemanResult;
  },
  pdeSchrodingerisationHeat1d(
    diffD: number,
    tEnd: number,
    uInit: Float64Array
  ): Float64Array {
    return getNativeAddon().pdeSchrodingerisationHeat1d(diffD, tEnd, uInit) as Float64Array;
  },
  iqaeEstimate(
    trueProbA: number,
    epsTarget: number,
    alphaConf: number,
    seed: bigint = 1n
  ): IqaeResult {
    return getNativeAddon().iqaeEstimate(trueProbA, epsTarget, alphaConf, seed) as IqaeResult;
  },
  shadowsCollectPauli(
    numQubits: number,
    psiInterleaved: Float64Array,
    numSnapshots: number,
    seed: bigint = 1n
  ): Uint8Array {
    return getNativeAddon().shadowsCollectPauli(
      numQubits,
      psiInterleaved,
      numSnapshots,
      seed
    ) as Uint8Array;
  },
  shadowsPredictPauli(
    numQubits: number,
    samples: Uint8Array,
    numGroups: number,
    paulis: Array<PauliLetter | CanonicalPauli> | Uint8Array
  ): number {
    return getNativeAddon().shadowsPredictPauli(
      numQubits,
      samples,
      numGroups,
      encodePauliArray(paulis)
    ) as number;
  },
  gstReconstruct1q(
    uActualInterleaved: Float64Array,
    uIdealInterleaved: Float64Array,
    depolNoise: number
  ): GstResult {
    return getNativeAddon().gstReconstruct1q(
      uActualInterleaved,
      uIdealInterleaved,
      depolNoise
    ) as GstResult;
  },
};

// D10: Networking / QKD / HEP / Quantum Biology
export const netHepBio = {
  netRepeaterChain(
    totalDistanceKm: number,
    numSegments: number,
    fiberAttDbPerKm: number,
    initBellFidelity: number,
    useBbpsswPurification: boolean,
    sourceRateHz: number
  ): RepeaterResult {
    return getNativeAddon().netRepeaterChain(
      totalDistanceKm,
      numSegments,
      fiberAttDbPerKm,
      initBellFidelity,
      useBbpsswPurification,
      sourceRateHz
    ) as RepeaterResult;
  },
  netQkdRates(
    distanceKm: number,
    fiberAttDbPerKm: number,
    qber: number,
    darkCountProb: number
  ): QkdRates {
    return getNativeAddon().netQkdRates(
      distanceKm,
      fiberAttDbPerKm,
      qber,
      darkCountProb
    ) as QkdRates;
  },
  hepNeutrinoOscillations(
    numNeutrinos: number,
    omegaVac: number,
    muCoupling: number,
    tEnd: number,
    steps: number
  ): NeutrinoResult {
    return getNativeAddon().hepNeutrinoOscillations(
      numNeutrinos,
      omegaVac,
      muCoupling,
      tEnd,
      steps
    ) as NeutrinoResult;
  },
  hepSykOtoc(
    numQubits: number,
    couplingJ: number,
    tEnd: number,
    steps: number,
    seed: bigint = 1n
  ): SykOtocResult {
    return getNativeAddon().hepSykOtoc(
      numQubits,
      couplingJ,
      tEnd,
      steps,
      seed
    ) as SykOtocResult;
  },
  bioFmo7siteTransfer(
    dephasingRateInvPs: number,
    sinkRateInvPs: number,
    tEndPs: number,
    steps: number
  ): FmoResult {
    return getNativeAddon().bioFmo7siteTransfer(
      dephasingRateInvPs,
      sinkRateInvPs,
      tEndPs,
      steps
    ) as FmoResult;
  },
  bioQuantumBattery(numCells: number, omega0: number, driveG: number): QuantumBatteryResult {
    return getNativeAddon().bioQuantumBattery(
      numCells,
      omega0,
      driveG
    ) as QuantumBatteryResult;
  },
};

// D11: Quantum AI & ML Native Substrate
export class BornMachine {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  readonly _handle: any;

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private constructor(handle: any) {
    this._handle = handle;
  }

  static create(numBits: number, bondDim: number, seed: bigint = 1n): BornMachine {
    return new BornMachine(getNativeAddon().bornCreate(numBits, bondDim, seed));
  }

  dispose(): void {
    getNativeAddon().bornDispose(this._handle);
  }

  prob(bitstring: bigint | number): number {
    return getNativeAddon().bornProb(this._handle, BigInt(bitstring)) as number;
  }

  sample(numShots: number, seed: bigint = 1n): BigUint64Array {
    return getNativeAddon().bornSample(this._handle, numShots, seed) as BigUint64Array;
  }
}

export const ml = {
  BornMachine,
  qnnForwardBackwardBatch(
    batchSize: number,
    numQubits: number,
    depth: number,
    inputs: Float64Array,
    params: Float64Array,
    gradOut?: Float64Array
  ): QnnForwardBackwardResult {
    return getNativeAddon().mlQnnForwardBackwardBatch(
      batchSize,
      numQubits,
      depth,
      inputs,
      params,
      gradOut ?? null
    ) as QnnForwardBackwardResult;
  },
  qnnHvp(
    numQubits: number,
    depth: number,
    input: Float64Array,
    params: Float64Array,
    vecV: Float64Array
  ): Float64Array {
    return getNativeAddon().mlQnnHvp(numQubits, depth, input, params, vecV) as Float64Array;
  },
  ttLoraCompress(
    dOut: number,
    dIn: number,
    rank: number,
    wDense: Float64Array
  ): TtLoraCompressResult {
    return getNativeAddon().mlTtLoraCompress(dOut, dIn, rank, wDense) as TtLoraCompressResult;
  },
  ttLoraForwardBackward(
    batchSize: number,
    dOut: number,
    dIn: number,
    rank: number,
    x: Float64Array,
    A: Float64Array,
    B: Float64Array,
    gradY?: Float64Array
  ): TtLoraForwardBackwardResult {
    return getNativeAddon().mlTtLoraForwardBackward(
      batchSize,
      dOut,
      dIn,
      rank,
      x,
      A,
      B,
      gradY ?? null
    ) as TtLoraForwardBackwardResult;
  },
  diagnoseTrainability(
    numQubits: number,
    depth: number,
    numSamples: number,
    seed: bigint = 1n
  ): TrainabilityReport {
    return getNativeAddon().mlDiagnoseTrainability(
      numQubits,
      depth,
      numSamples,
      seed
    ) as TrainabilityReport;
  },
  projectedQuantumKernel(
    nSamples: number,
    numQubits: number,
    depth: number,
    X: Float64Array,
    params: Float64Array,
    gamma: number = 1.0
  ): Float64Array {
    return getNativeAddon().mlProjectedQuantumKernel(
      nSamples,
      numQubits,
      depth,
      X,
      params,
      gamma
    ) as Float64Array;
  },
  eqnnForward(
    numQubits: number,
    depth: number,
    x: Float64Array,
    sharedW: Float64Array
  ): Float64Array {
    return getNativeAddon().mlEqnnForward(numQubits, depth, x, sharedW) as Float64Array;
  },
  qrcFeatures(
    numQubits: number,
    timeSeries: Float64Array,
    couplingJ: number,
    seed: bigint = 1n
  ): Float64Array {
    return getNativeAddon().mlQrcFeatures(numQubits, timeSeries, couplingJ, seed) as Float64Array;
  },
  qbmFreeEnergy(
    numQubits: number,
    beta: number,
    fieldsZ: Float64Array,
    fieldsX: Float64Array,
    couplingsZz: Float64Array
  ): QbmFreeEnergyResult {
    return getNativeAddon().mlQbmFreeEnergy(
      numQubits,
      beta,
      fieldsZ,
      fieldsX,
      couplingsZz
    ) as QbmFreeEnergyResult;
  },
};
