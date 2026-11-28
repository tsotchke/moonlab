import { getNativeAddon } from './native-loader.js';
import type { QuantumState } from './quantum-state.js';

export enum MblEvolutionMethod {
  EXACT = 0,
  KRYLOV = 1,
  TROTTER = 2,
}

export enum MblInitialStateKind {
  NEEL = 0,
  DOMAIN_WALL = 1,
  RANDOM_PRODUCT = 2,
}

export interface LevelStatistics {
  numRatios: number;
  meanRatio: number;
  stdRatio: number;
  poissonDistance: number;
  goeDistance: number;
  phase: number;
}

export interface ImbalanceDynamics {
  times: Float64Array;
  imbalance: Float64Array;
  initialImbalance: number;
  asymptoticImbalance: number;
  decayRate: number;
  phase: number;
}

export interface EntropyDynamics {
  times: Float64Array;
  entropies: Float64Array;
  saturationValue: number;
  growthExponent: number;
  logCoefficient: number;
  logFitQuality: number;
  linearFitQuality: number;
  logarithmicDominates: boolean;
}

export interface LiomSystemResult {
  numLioms: number;
  meanLocLength: number;
  maxOverlap: number;
  localizationLengths: Float64Array;
}

export interface MblObservables {
  szI: number;
  szTotal: number;
  corrSzSz: number;
  corrConnected: number;
  energy: number;
  energyVariance: number;
}

export class SparseHamiltonian {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  readonly _handle: any;

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  constructor(handle: any) {
    this._handle = handle;
  }

  dispose(): void {
    getNativeAddon().sparseHDispose(this._handle);
  }

  diagonalize(): Float64Array {
    return getNativeAddon().sparseHDiagonalize(this._handle) as Float64Array;
  }

  simulateImbalanceDynamics(tMax: number, numSteps: number): ImbalanceDynamics {
    return getNativeAddon().mblSimulateImbalance(this._handle, tMax, numSteps) as ImbalanceDynamics;
  }

  simulateEntropyDynamics(
    initialState: QuantumState,
    subsystemQubits: number[] | Uint32Array,
    tMax: number,
    numSteps: number
  ): EntropyDynamics {
    const sub =
      subsystemQubits instanceof Uint32Array ? subsystemQubits : new Uint32Array(subsystemQubits);
    return getNativeAddon().mblSimulateEntropy(
      this._handle,
      initialState._handle,
      sub,
      tMax,
      numSteps
    ) as EntropyDynamics;
  }

  constructLioms(): LiomSystemResult {
    return getNativeAddon().mblConstructLioms(this._handle) as LiomSystemResult;
  }

  evolve(
    state: QuantumState,
    time: number,
    method: MblEvolutionMethod = MblEvolutionMethod.EXACT
  ): void {
    getNativeAddon().mblTimeEvolve(state._handle, this._handle, time, method);
  }

  observables(state: QuantumState, siteI: number, siteJ: number): MblObservables {
    return getNativeAddon().mblObservables(
      state._handle,
      this._handle,
      siteI,
      siteJ
    ) as MblObservables;
  }
}

export class XxzHamiltonian {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  readonly _handle: any;
  readonly numSites: number;

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private constructor(handle: any, numSites: number) {
    this._handle = handle;
    this.numSites = numSites;
  }

  static create(
    numSites: number,
    J: number = 1.0,
    delta: number = 1.0,
    disorderStrength: number = 0.0,
    periodicBc: boolean = false,
    seed: bigint = 1n
  ): XxzHamiltonian {
    return new XxzHamiltonian(
      getNativeAddon().xxzCreate(numSites, J, delta, disorderStrength, periodicBc, seed),
      numSites
    );
  }

  dispose(): void {
    getNativeAddon().xxzDispose(this._handle);
  }

  buildSparse(): SparseHamiltonian {
    return new SparseHamiltonian(getNativeAddon().xxzBuildSparse(this._handle));
  }
}

export function computeLevelStatistics(
  eigenvalues: Float64Array,
  filterEdges: number = 0.1
): LevelStatistics {
  return getNativeAddon().mblLevelStatistics(eigenvalues, filterEdges) as LevelStatistics;
}

export function prepareMblState(
  state: QuantumState,
  kind: MblInitialStateKind,
  seed: bigint = 1n
): void {
  getNativeAddon().mblPrepareState(state._handle, kind, seed);
}
