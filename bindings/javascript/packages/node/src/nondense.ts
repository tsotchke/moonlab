import { BatchOpCode } from './circuit.js';
import type { Complex } from './complex.js';
import { getNativeAddon } from './native-loader.js';
import { CanonicalPauli, packPauliBatchCsr, type PauliBatchTerm, type PauliLetter } from './quantum-state.js';

export enum StateRep {
  DENSE = 0,
  SPARSE = 1,
  SYMMETRY_SECTOR = 2,
  LIMDD = 3,
  COMPRESSED = 4,
  ADAPTIVE = 5,
}

export enum NdPauli {
  I = 0,
  X = 1,
  Y = 2,
  Z = 3,
}

export interface NonDenseConfig {
  pruneThreshold?: number;
  maxNnz?: number;
  renormalizeAfterPrune?: boolean;
  enableDeferredGates?: boolean;
  memoryBudgetBytes?: number;
  maxL2Error?: number;
  compressBits?: number;
  densePromoteMaxQubits?: number;
}

export interface NonDenseTelemetry {
  activeRep: StateRep;
  numQubits: number;
  activeEntries: number;
  memoryBytes: number;
  cumulativeL2Error: number;
  migrationsCount: number;
  deferredGatesQueued: number;
  particleCount: number;
}

function encodeNdOp(
  op: BatchOpCode,
  q0: number,
  q1: number = -1,
  q2: number = -1,
  p0: number = 0,
  p1: number = 0,
  p2: number = 0
): Uint8Array {
  const buf = new ArrayBuffer(32);
  const v = new DataView(buf);
  v.setUint8(0, op);
  v.setUint8(1, 0);
  v.setInt16(2, q0, true);
  v.setInt16(4, q1, true);
  v.setInt16(6, q2, true);
  v.setFloat64(8, p0, true);
  v.setFloat64(16, p1, true);
  v.setFloat64(24, p2, true);
  return new Uint8Array(buf);
}

function encodeNdMultiOp(
  op: BatchOpCode,
  qubits: number[],
  q2: number = -1
): { ops: Uint8Array; auxInts: Int32Array } {
  const buf = new ArrayBuffer(32);
  const v = new DataView(buf);
  v.setUint8(0, op);
  v.setUint8(1, 0);
  v.setInt16(2, 0, true);
  v.setInt16(4, qubits.length, true);
  v.setInt16(6, q2, true);
  return { ops: new Uint8Array(buf), auxInts: new Int32Array(qubits) };
}

function toNdPauliArray(paulis: Array<PauliLetter | NdPauli | CanonicalPauli>): Uint8Array {
  const out = new Uint8Array(paulis.length);
  for (let i = 0; i < paulis.length; i++) {
    const p = paulis[i];
    if (typeof p === 'number') {
      out[i] = p;
    } else {
      out[i] = p === 'X' ? NdPauli.X : p === 'Y' ? NdPauli.Y : p === 'Z' ? NdPauli.Z : NdPauli.I;
    }
  }
  return out;
}

export class NonDenseState {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  readonly _handle: any;
  readonly numQubits: number;

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private constructor(handle: any, numQubits: number) {
    this._handle = handle;
    this.numQubits = numQubits;
  }

  static create(
    numQubits: number,
    rep: StateRep = StateRep.SPARSE,
    config?: NonDenseConfig
  ): NonDenseState {
    const handle = getNativeAddon().ndCreate(numQubits, rep, config);
    return new NonDenseState(handle, numQubits);
  }

  static createSector(
    numQubits: number,
    nParticles: number,
    options: { spinConserved?: boolean; nUp?: number; nDown?: number; config?: NonDenseConfig } = {}
  ): NonDenseState {
    const handle = getNativeAddon().ndCreateSector(
      numQubits,
      nParticles,
      options.spinConserved ?? false,
      options.nUp ?? 0,
      options.nDown ?? 0,
      options.config
    );
    return new NonDenseState(handle, numQubits);
  }

  dispose(): void {
    getNativeAddon().ndDispose(this._handle);
  }

  clone(): NonDenseState {
    return new NonDenseState(getNativeAddon().ndClone(this._handle), this.numQubits);
  }

  setBasis(basis: number | bigint | BigUint64Array): this {
    getNativeAddon().ndSetBasis(this._handle, basis);
    return this;
  }

  getAmplitude(basis: number | bigint | BigUint64Array): Complex {
    return getNativeAddon().ndGetAmplitude(this._handle, basis) as Complex;
  }

  x(q: number): this {
    getNativeAddon().ndApplyGateBatch(this._handle, encodeNdOp(BatchOpCode.X, q));
    return this;
  }
  y(q: number): this {
    getNativeAddon().ndApplyGateBatch(this._handle, encodeNdOp(BatchOpCode.Y, q));
    return this;
  }
  z(q: number): this {
    getNativeAddon().ndApplyGateBatch(this._handle, encodeNdOp(BatchOpCode.Z, q));
    return this;
  }
  h(q: number): this {
    getNativeAddon().ndApplyGateBatch(this._handle, encodeNdOp(BatchOpCode.H, q));
    return this;
  }
  s(q: number): this {
    getNativeAddon().ndApplyGateBatch(this._handle, encodeNdOp(BatchOpCode.S, q));
    return this;
  }
  sdg(q: number): this {
    getNativeAddon().ndApplyGateBatch(this._handle, encodeNdOp(BatchOpCode.SDG, q));
    return this;
  }
  t(q: number): this {
    getNativeAddon().ndApplyGateBatch(this._handle, encodeNdOp(BatchOpCode.T, q));
    return this;
  }
  tdg(q: number): this {
    getNativeAddon().ndApplyGateBatch(this._handle, encodeNdOp(BatchOpCode.TDG, q));
    return this;
  }
  phase(q: number, theta: number): this {
    getNativeAddon().ndApplyGateBatch(this._handle, encodeNdOp(BatchOpCode.PHASE, q, -1, -1, theta));
    return this;
  }
  rx(q: number, theta: number): this {
    getNativeAddon().ndApplyGateBatch(this._handle, encodeNdOp(BatchOpCode.RX, q, -1, -1, theta));
    return this;
  }
  ry(q: number, theta: number): this {
    getNativeAddon().ndApplyGateBatch(this._handle, encodeNdOp(BatchOpCode.RY, q, -1, -1, theta));
    return this;
  }
  rz(q: number, theta: number): this {
    getNativeAddon().ndApplyGateBatch(this._handle, encodeNdOp(BatchOpCode.RZ, q, -1, -1, theta));
    return this;
  }
  u3(q: number, theta: number, phi: number, lambda: number): this {
    getNativeAddon().ndApplyGateBatch(this._handle, encodeNdOp(BatchOpCode.U3, q, -1, -1, theta, phi, lambda));
    return this;
  }
  cnot(control: number, target: number): this {
    getNativeAddon().ndApplyGateBatch(this._handle, encodeNdOp(BatchOpCode.CNOT, control, target));
    return this;
  }
  cz(q0: number, q1: number): this {
    getNativeAddon().ndApplyGateBatch(this._handle, encodeNdOp(BatchOpCode.CZ, q0, q1));
    return this;
  }
  swap(q0: number, q1: number): this {
    getNativeAddon().ndApplyGateBatch(this._handle, encodeNdOp(BatchOpCode.SWAP, q0, q1));
    return this;
  }
  givens(q0: number, q1: number, theta: number): this {
    getNativeAddon().ndApplyGateBatch(this._handle, encodeNdOp(BatchOpCode.GIVENS, q0, q1, -1, theta));
    return this;
  }
  mcx(controls: number[], target: number): this {
    const { ops, auxInts } = encodeNdMultiOp(BatchOpCode.MCX, controls, target);
    getNativeAddon().ndApplyGateBatch(this._handle, ops, auxInts);
    return this;
  }

  applyGateBatch(ops: Uint8Array, auxInts?: Int32Array, flushAfter: boolean = false): this {
    getNativeAddon().ndApplyGateBatch(this._handle, ops, auxInts, flushAfter);
    return this;
  }

  async applyGateBatchAsync(
    ops: Uint8Array,
    auxInts?: Int32Array,
    flushAfter: boolean = false
  ): Promise<this> {
    await getNativeAddon().ndApplyGateBatchAsync(this._handle, ops, auxInts, flushAfter);
    return this;
  }

  flush(): this {
    getNativeAddon().ndFlush(this._handle);
    return this;
  }

  expectationPauli(
    qubits: number[] | Uint32Array,
    paulis: Array<PauliLetter | NdPauli | CanonicalPauli> | Uint8Array
  ): number {
    const qArr = qubits instanceof Uint32Array ? qubits : new Uint32Array(qubits);
    const pArr = paulis instanceof Uint8Array ? paulis : toNdPauliArray(paulis);
    return getNativeAddon().ndExpectationPauli(this._handle, qArr, pArr) as number;
  }

  expectationPauliBatch(terms: PauliBatchTerm[]): Float64Array {
    const { termOffsets, qubits, paulis } = packPauliBatchCsr(terms);
    const out = new Float64Array(terms.length);
    getNativeAddon().ndExpectationPauliBatch(this._handle, termOffsets, qubits, paulis, out);
    return out;
  }

  normSq(): number {
    return getNativeAddon().ndNormSq(this._handle) as number;
  }

  innerProduct(other: NonDenseState): Complex {
    return getNativeAddon().ndInnerProduct(this._handle, other._handle) as Complex;
  }

  sample(numShots: number, seed: bigint = 1n): BigUint64Array {
    return getNativeAddon().ndSampleBatch(this._handle, numShots, seed) as BigUint64Array;
  }

  convert(targetRep: StateRep): this {
    getNativeAddon().ndConvert(this._handle, targetRep);
    return this;
  }

  telemetry(): NonDenseTelemetry {
    return getNativeAddon().ndTelemetry(this._handle) as NonDenseTelemetry;
  }
}
