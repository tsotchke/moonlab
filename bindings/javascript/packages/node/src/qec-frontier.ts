import { getNativeAddon } from './native-loader.js';

export const MWPM_BOUNDARY = 0xffffffff;
export const UF_BOUNDARY = 0xffffffff;

export enum QldpcDecoderKind {
  BP_ONLY = 0,
  BP_OSD_0 = 1,
  BP_OSD_CS = 2,
  BP_LSD = 3,
  RELAY_BP = 4,
  ERASURE_PEEL_GE = 5,
  QGT_GEOMETRIC = 6,
}

export enum MwpmWeightMode {
  DEGENERACY = 0,
  PLAIN = 1,
}

export enum MwpmKind {
  DENSE = 0,
  SPARSE = 1,
  CORRELATED = 2,
  SPARSE_CORRELATED = 3,
}

export enum PauliFrameOpKind {
  H = 0,
  S = 1,
  S_DAG = 2,
  X = 3,
  Y = 4,
  Z = 5,
  CNOT = 6,
  CZ = 7,
  SWAP = 8,
  RESET = 9,
  MEASURE = 10,
  X_ERROR = 11,
  Z_ERROR = 12,
  Y_ERROR = 13,
  DEPOLARIZE1 = 14,
  DEPOLARIZE2 = 15,
  MEASURE_NOISY = 16,
  PAULI_CHANNEL_1 = 17,
  PAULI_CHANNEL_2 = 18,
}

export interface QldpcDecodeConfig {
  kind?: QldpcDecoderKind;
  maxBpIters?: number;
  minSumScale?: number;
  osdOrder?: number;
  relayLegs?: number;
  qgtCurvatureGain?: number;
  seed?: bigint;
}

export interface QldpcDecodeResult {
  correction: Uint8Array;
  converged: boolean;
  bpItersUsed: number;
  weight: number;
  logLikelihoodCost: number;
}

export interface MagicStateCultivationResult {
  codeDistance: number;
  physicalErrorRate: number;
  survivalProbability: number;
  logicalTInfidelity: number;
  qubitCyclesPerTState: number;
  factory15to1QubitCycles: number;
  spacetimeSpeedup: number;
}

export interface PauliFrameOp {
  kind: PauliFrameOpKind;
  q0: number;
  q1?: number;
  p?: number;
}

export class ParityMatrix {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  readonly _handle: any;

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private constructor(handle: any) {
    this._handle = handle;
  }

  static fromDense(m: number, n: number, dense: Uint8Array): ParityMatrix {
    return new ParityMatrix(getNativeAddon().parityFromDense(m, n, dense));
  }

  static steane713(): ParityMatrix {
    return new ParityMatrix(getNativeAddon().paritySteane713());
  }

  static bivariateBicycle72126(): ParityMatrix {
    return new ParityMatrix(getNativeAddon().parityBivariateBicycle72126());
  }

  dispose(): void {
    getNativeAddon().parityDispose(this._handle);
  }

  info(): { numChecks: number; numVars: number; nnz: number } {
    return getNativeAddon().parityInfo(this._handle) as {
      numChecks: number;
      numVars: number;
      nnz: number;
    };
  }

  syndrome(errorVec: Uint8Array): Uint8Array {
    return getNativeAddon().paritySyndrome(this._handle, errorVec) as Uint8Array;
  }

  decode(
    syndrome: Uint8Array,
    priorProbs: Float64Array,
    config?: QldpcDecodeConfig,
    qgtMetricDiag?: Float64Array
  ): QldpcDecodeResult {
    return getNativeAddon().qldpcDecode(
      this._handle,
      syndrome,
      priorProbs,
      qgtMetricDiag ?? null,
      config
    ) as QldpcDecodeResult;
  }

  decodeErasure(syndrome: Uint8Array, erasureMask: Uint8Array): QldpcDecodeResult {
    return getNativeAddon().qldpcDecodeErasure(
      this._handle,
      syndrome,
      erasureMask
    ) as QldpcDecodeResult;
  }
}

export function qldpcDecode(
  H: ParityMatrix,
  syndrome: Uint8Array,
  priorProbs: Float64Array,
  config?: QldpcDecodeConfig,
  qgtMetricDiag?: Float64Array
): QldpcDecodeResult {
  return H.decode(syndrome, priorProbs, config, qgtMetricDiag);
}

export function qldpcDecodeErasure(
  H: ParityMatrix,
  syndrome: Uint8Array,
  erasureMask: Uint8Array
): QldpcDecodeResult {
  return H.decodeErasure(syndrome, erasureMask);
}

export function magicStateCultivationEstimate(
  dCultivate: number,
  physicalP: number,
  mcTrials: number,
  seed: bigint = 1n
): MagicStateCultivationResult {
  return getNativeAddon().magicStateCultivationEstimate(
    dCultivate,
    physicalP,
    mcTrials,
    seed
  ) as MagicStateCultivationResult;
}

export class MwpmDecoder {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  readonly _handle: any;

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private constructor(handle: any) {
    this._handle = handle;
  }

  static create(
    numDetectors: number,
    numObservables: number,
    edgeA: Uint32Array,
    edgeB: Uint32Array,
    edgeWeights: Float64Array | null,
    edgeObs: BigUint64Array,
    options: {
      kind?: MwpmKind;
      edgeProbs?: Float64Array;
      corrA?: Uint32Array;
      corrB?: Uint32Array;
      corrJointP?: Float64Array;
    } = {}
  ): MwpmDecoder {
    const kind = options.kind ?? MwpmKind.DENSE;
    return new MwpmDecoder(
      getNativeAddon().mwpmNew(
        kind,
        numDetectors,
        numObservables,
        edgeA,
        edgeB,
        edgeWeights,
        edgeObs,
        options.edgeProbs ?? null,
        options.corrA ?? null,
        options.corrB ?? null,
        options.corrJointP ?? null
      )
    );
  }

  static createSparse(
    numDetectors: number,
    numObservables: number,
    edgeA: Uint32Array,
    edgeB: Uint32Array,
    edgeWeights: Float64Array | null,
    edgeObs: BigUint64Array
  ): MwpmDecoder {
    return MwpmDecoder.create(numDetectors, numObservables, edgeA, edgeB, edgeWeights, edgeObs, {
      kind: MwpmKind.SPARSE,
    });
  }

  dispose(): void {
    getNativeAddon().mwpmDispose(this._handle);
  }

  setWeightMode(mode: MwpmWeightMode): this {
    getNativeAddon().mwpmSetWeightMode(this._handle, mode);
    return this;
  }

  info(): {
    weightMode: MwpmWeightMode;
    numEdges: number;
    numDetectors: number;
    numObservables: number;
  } {
    return getNativeAddon().mwpmInfo(this._handle) as {
      weightMode: MwpmWeightMode;
      numEdges: number;
      numDetectors: number;
      numObservables: number;
    };
  }

  decodeBatch(
    detectors: Uint8Array,
    numShots: number,
    numThreads: number = 0
  ): { observables: Uint8Array; weights: Float64Array } {
    return getNativeAddon().mwpmDecodeBatch(this._handle, detectors, numShots, numThreads) as {
      observables: Uint8Array;
      weights: Float64Array;
    };
  }
}

export class UfDecoder {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  readonly _handle: any;

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  constructor(handle: any) {
    this._handle = handle;
  }

  static create(
    numDetectors: number,
    numObservables: number,
    edgeA: Uint32Array,
    edgeB: Uint32Array,
    edgeWeights: Float64Array | null,
    edgeObs: BigUint64Array
  ): UfDecoder {
    return new UfDecoder(
      getNativeAddon().ufNew(false, numDetectors, numObservables, edgeA, edgeB, edgeWeights, edgeObs)
    );
  }

  static createCorrelated(
    numDetectors: number,
    numObservables: number,
    edgeA: Uint32Array,
    edgeB: Uint32Array,
    edgeWeights: Float64Array | null,
    edgeObs: BigUint64Array,
    edgeProbs: Float64Array,
    corrA?: Uint32Array,
    corrB?: Uint32Array,
    corrJointP?: Float64Array
  ): UfDecoder {
    return new UfDecoder(
      getNativeAddon().ufNew(
        true,
        numDetectors,
        numObservables,
        edgeA,
        edgeB,
        edgeWeights,
        edgeObs,
        edgeProbs,
        corrA ?? null,
        corrB ?? null,
        corrJointP ?? null
      )
    );
  }

  dispose(): void {
    getNativeAddon().ufDispose(this._handle);
  }

  numEdges(): number {
    return getNativeAddon().ufNumEdges(this._handle) as number;
  }

  decodeBatch(detectors: Uint8Array, numShots: number, numThreads: number = 0): Uint8Array {
    return getNativeAddon().ufDecodeBatch(this._handle, detectors, numShots, numThreads) as Uint8Array;
  }
}

export class StimCircuit {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  readonly _handle: any;

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private constructor(handle: any) {
    this._handle = handle;
  }

  static parse(text: string): StimCircuit {
    return new StimCircuit(getNativeAddon().stimCircuitParse(text));
  }

  dispose(): void {
    getNativeAddon().stimCircuitDispose(this._handle);
  }

  toText(flatten: boolean = false): string {
    return getNativeAddon().stimCircuitToText(this._handle, flatten) as string;
  }

  info(): {
    numQubits: number;
    numMeasurements: number;
    numDetectors: number;
    numObservables: number;
    numTicks: number;
    numOps: number;
  } {
    return getNativeAddon().stimCircuitInfo(this._handle) as {
      numQubits: number;
      numMeasurements: number;
      numDetectors: number;
      numObservables: number;
      numTicks: number;
      numOps: number;
    };
  }

  sampleMeasurements(numShots: number, seed: bigint = 1n, numThreads: number = 0): Uint8Array {
    return getNativeAddon().stimCircuitSampleMeasurements(
      this._handle,
      numShots,
      seed,
      numThreads
    ) as Uint8Array;
  }

  sampleDetectors(
    numShots: number,
    seed: bigint = 1n,
    numThreads: number = 0
  ): { detectors: Uint8Array; observables: Uint8Array } {
    return getNativeAddon().stimCircuitSampleDetectors(
      this._handle,
      numShots,
      seed,
      numThreads
    ) as { detectors: Uint8Array; observables: Uint8Array };
  }
}

export class StimDem {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  readonly _handle: any;

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private constructor(handle: any) {
    this._handle = handle;
  }

  static parse(text: string): StimDem {
    return new StimDem(getNativeAddon().stimDemParse(text));
  }

  dispose(): void {
    getNativeAddon().stimDemDispose(this._handle);
  }

  toText(): string {
    return getNativeAddon().stimDemToText(this._handle) as string;
  }

  info(): {
    numDetectors: number;
    numObservables: number;
    numEdges: number;
    numCorrelations: number;
    numHyperedges: number;
    numDetectorless: number;
  } {
    return getNativeAddon().stimDemInfo(this._handle) as {
      numDetectors: number;
      numObservables: number;
      numEdges: number;
      numCorrelations: number;
      numHyperedges: number;
      numDetectorless: number;
    };
  }

  edges(): {
    edgeA: Uint32Array;
    edgeB: Uint32Array;
    edgeWeights: Float64Array;
    edgeObs: BigUint64Array;
    edgeProbs: Float64Array;
  } {
    return getNativeAddon().stimDemEdges(this._handle) as {
      edgeA: Uint32Array;
      edgeB: Uint32Array;
      edgeWeights: Float64Array;
      edgeObs: BigUint64Array;
      edgeProbs: Float64Array;
    };
  }

  correlations(): {
    corrA: Uint32Array;
    corrB: Uint32Array;
    corrJointP: Float64Array;
  } {
    return getNativeAddon().stimDemCorrelations(this._handle) as {
      corrA: Uint32Array;
      corrB: Uint32Array;
      corrJointP: Float64Array;
    };
  }

  makeUfDecoder(correlated: boolean = false): UfDecoder {
    return new UfDecoder(getNativeAddon().stimDemMakeUfDecoder(this._handle, correlated));
  }
}

export const pauliFrame = {
  sampleCircuit(
    numQubits: number,
    ops: PauliFrameOp[],
    numShots: number,
    seed: bigint = 1n,
    chanArgs?: Float64Array,
    numThreads: number = 0
  ): Uint8Array {
    return getNativeAddon().pauliFrameSampleCircuit(
      numQubits,
      ops,
      chanArgs ?? null,
      numShots,
      seed,
      numThreads
    ) as Uint8Array;
  },

  sampleDetectors(
    numQubits: number,
    ops: PauliFrameOp[],
    detOffsets: Uint32Array,
    detIndices: Uint32Array,
    numShots: number,
    seed: bigint = 1n,
    chanArgs?: Float64Array,
    numThreads: number = 0
  ): Uint8Array {
    return getNativeAddon().pauliFrameSampleDetectors(
      numQubits,
      ops,
      chanArgs ?? null,
      detOffsets,
      detIndices,
      numShots,
      seed,
      numThreads
    ) as Uint8Array;
  },

  simdInfo(): { backend: string; lanes: number } {
    return getNativeAddon().pauliFrameSimdInfo() as { backend: string; lanes: number };
  },
};
