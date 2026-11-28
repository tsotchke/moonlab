import { getNativeAddon } from './native-loader.js';
import type { NonDenseState } from './nondense.js';

export enum IrOpKind {
  H = 0,
  X = 1,
  Y = 2,
  Z = 3,
  S = 4,
  SDG = 5,
  T = 6,
  TDG = 7,
  RX = 8,
  RY = 9,
  RZ = 10,
  CX = 11,
  CZ = 12,
  SWAP = 13,
  CCX = 14,
  MEASURE = 15,
  RESET = 16,
}

export enum CryptoTarget {
  SHOR_RSA = 0,
  REGEV_RSA = 1,
  SHOR_ECDLP = 2,
  GROVER_AES = 3,
  GROVER_SHA = 4,
  BKZ_CORE_SVP = 5,
}

export interface IrOpInput {
  kind: IrOpKind;
  qubits: number[];
  angle?: number;
  cbit?: number;
  condCbit?: number;
  condVal?: number;
}

export interface OptStats {
  opsBefore: number;
  opsAfter: number;
  tCountBefore: number;
  tCountAfter: number;
  cancellations: number;
  phaseMerges: number;
}

export interface RzSynthResult {
  tCount: number;
  hCount: number;
  synthesisError: number;
}

export interface SabreRouteResult {
  circuit: IrCircuit;
  swapsInserted: number;
  cxDepthAfter: number;
  addedErrorOverhead: number;
  finalLayout: Uint32Array;
}

export interface EquivalenceResult {
  equivalent: boolean;
  processFidelity: number;
}

export interface FtqcResourceEstimate {
  logicalQubits: number;
  tCount: number;
  toffoliCount: number;
  cliffordCount: number;
  codeDistance: number;
  physQubitsSurface15to1: number;
  physQubitsCultivation: number;
  physQubitsQldpc: number;
  runtimeSecSurface: number;
  runtimeSecCultivation: number;
}

export interface CryptanalysisReport {
  target: CryptoTarget;
  bitSecurityParam: number;
  logicalQubits: number;
  log2TGates: number;
  log2TDepth: number;
  physQubits1e3: number;
  runtimeHours1e3: number;
  postQuantumBits: number;
}

export class IrCircuit {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  readonly _handle: any;

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private constructor(handle: any) {
    this._handle = handle;
  }

  static create(numQubits: number, numCbits: number = 0): IrCircuit {
    return new IrCircuit(getNativeAddon().irCreate(numQubits, numCbits));
  }

  static parseQasm3(qasmSrc: string): IrCircuit {
    return new IrCircuit(getNativeAddon().irParseQasm3(qasmSrc));
  }

  dispose(): void {
    getNativeAddon().irDispose(this._handle);
  }

  clone(): IrCircuit {
    return new IrCircuit(getNativeAddon().irClone(this._handle));
  }

  append(op: IrOpInput): this {
    getNativeAddon().irAppend(this._handle, op);
    return this;
  }

  info(): { numQubits: number; numCbits: number; numOps: number } {
    return getNativeAddon().irInfo(this._handle) as {
      numQubits: number;
      numCbits: number;
      numOps: number;
    };
  }

  emitQasm3(): string {
    return getNativeAddon().irEmitQasm3(this._handle) as string;
  }

  emitQir(entryName: string = 'main'): string {
    return getNativeAddon().irEmitQir(this._handle, entryName) as string;
  }

  executeK0(state: NonDenseState, seed: bigint = 1n): Uint8Array {
    return getNativeAddon().irExecuteK0(this._handle, state._handle, seed) as Uint8Array;
  }

  optimizeZx(): { circuit: IrCircuit; stats: OptStats } {
    const res = getNativeAddon().irOptimizeZx(this._handle) as {
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      circuit: any;
      stats: OptStats;
    };
    return {
      circuit: new IrCircuit(res.circuit),
      stats: res.stats,
    };
  }

  synthesizeRzCliffordT(theta: number, eps: number, targetQubit: number): RzSynthResult {
    return getNativeAddon().irSynthesizeRz(theta, eps, this._handle, targetQubit) as RzSynthResult;
  }

  routeSabre(
    numPhysQubits: number,
    edgesU: number[] | Uint32Array,
    edgesV: number[] | Uint32Array,
    twoQubitErrRate: number = 0.01
  ): SabreRouteResult {
    const eu = edgesU instanceof Uint32Array ? edgesU : new Uint32Array(edgesU);
    const ev = edgesV instanceof Uint32Array ? edgesV : new Uint32Array(edgesV);
    const res = getNativeAddon().irRouteSabre(
      this._handle,
      numPhysQubits,
      eu,
      ev,
      twoQubitErrRate
    ) as {
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      circuit: any;
      swapsInserted: number;
      cxDepthAfter: number;
      addedErrorOverhead: number;
      finalLayout: Uint32Array;
    };
    return {
      circuit: new IrCircuit(res.circuit),
      swapsInserted: res.swapsInserted,
      cxDepthAfter: res.cxDepthAfter,
      addedErrorOverhead: res.addedErrorOverhead,
      finalLayout: res.finalLayout,
    };
  }

  checkEquivalence(
    other: IrCircuit,
    permC2ToC1?: number[] | Uint32Array,
    tol: number = 1e-10
  ): EquivalenceResult {
    const perm = permC2ToC1
      ? permC2ToC1 instanceof Uint32Array
        ? permC2ToC1
        : new Uint32Array(permC2ToC1)
      : null;
    return getNativeAddon().irCheckEquivalence(
      this._handle,
      other._handle,
      perm,
      tol
    ) as EquivalenceResult;
  }

  estimateFtqcResources(
    physicalErrorRate: number,
    cycleTimeUs: number,
    targetAlgoErr: number
  ): FtqcResourceEstimate {
    return getNativeAddon().qreEstimateCircuit(
      this._handle,
      physicalErrorRate,
      cycleTimeUs,
      targetAlgoErr
    ) as FtqcResourceEstimate;
  }
}

export function synthesizeRzCliffordT(theta: number, eps: number): RzSynthResult {
  return getNativeAddon().irSynthesizeRz(theta, eps, null, 0) as RzSynthResult;
}

export function estimateCryptanalysis(
  target: CryptoTarget,
  paramBits: number,
  maxdepthLog2: number
): CryptanalysisReport {
  return getNativeAddon().cryptanalysisEstimate(
    target,
    paramBits,
    maxdepthLog2
  ) as CryptanalysisReport;
}
