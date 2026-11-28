import { BatchOpCode, Circuit } from './circuit.js';
import type { Complex } from './complex.js';
import { getNativeAddon } from './native-loader.js';

export type PauliLetter = 'I' | 'X' | 'Y' | 'Z';

export enum CanonicalPauli {
  I = 0,
  X = 1,
  Y = 2,
  Z = 3,
}

export enum NoiseChannelKind {
  DEPOLARIZING = 0,
  AMPLITUDE_DAMPING = 1,
  PHASE_DAMPING = 2,
  BIT_FLIP = 3,
  PHASE_FLIP = 4,
  BIT_PHASE_FLIP = 5,
}

export interface PauliBatchTerm {
  qubits: number[];
  paulis: Array<PauliLetter | CanonicalPauli>;
}

export function packPauliBatchCsr(terms: PauliBatchTerm[]): {
  termOffsets: Uint32Array;
  qubits: Uint32Array;
  paulis: Uint8Array;
} {
  const termOffsets = new Uint32Array(terms.length + 1);
  let total = 0;
  for (let i = 0; i < terms.length; i++) {
    termOffsets[i] = total;
    if (terms[i].qubits.length !== terms[i].paulis.length) {
      throw new Error(`Pauli term ${i} qubits/paulis length mismatch`);
    }
    total += terms[i].qubits.length;
  }
  termOffsets[terms.length] = total;

  const qubits = new Uint32Array(total);
  const paulis = new Uint8Array(total);
  let pos = 0;
  for (const term of terms) {
    for (let k = 0; k < term.qubits.length; k++) {
      qubits[pos] = term.qubits[k];
      const p = term.paulis[k];
      if (typeof p === 'number') {
        paulis[pos] = p;
      } else {
        paulis[pos] =
          p === 'X' ? CanonicalPauli.X : p === 'Y' ? CanonicalPauli.Y : p === 'Z' ? CanonicalPauli.Z : CanonicalPauli.I;
      }
      pos++;
    }
  }
  return { termOffsets, qubits, paulis };
}

function encodeSingleOp(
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

function encodeMultiOp(op: BatchOpCode, qubits: number[], q2: number = -1): { ops: Uint8Array; auxInts: Int32Array } {
  const buf = new ArrayBuffer(32);
  const v = new DataView(buf);
  v.setUint8(0, op);
  v.setUint8(1, 0);
  v.setInt16(2, 0, true);
  v.setInt16(4, qubits.length, true);
  v.setInt16(6, q2, true);
  return { ops: new Uint8Array(buf), auxInts: new Int32Array(qubits) };
}

export class QuantumState {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  readonly _handle: any;
  readonly numQubits: number;
  readonly stateDim: number;

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private constructor(handle: any, numQubits: number) {
    this._handle = handle;
    this.numQubits = numQubits;
    this.stateDim = 2 ** numQubits;
  }

  static createSync(numQubits: number): QuantumState {
    const handle = getNativeAddon().denseCreate(numQubits);
    return new QuantumState(handle, numQubits);
  }

  static async create(numQubits: number): Promise<QuantumState> {
    const handle = await getNativeAddon().denseCreateAsync(numQubits);
    return new QuantumState(handle, numQubits);
  }

  static fromAmplitudes(numQubits: number, amplitudes: Float64Array | Complex[]): QuantumState {
    const st = QuantumState.createSync(numQubits);
    st.setAmplitudes(amplitudes);
    return st;
  }

  dispose(): void {
    getNativeAddon().denseDispose(this._handle);
  }

  reset(): this {
    getNativeAddon().denseReset(this._handle);
    return this;
  }

  clone(): QuantumState {
    const cloned = getNativeAddon().denseClone(this._handle);
    return new QuantumState(cloned, this.numQubits);
  }

  getAmplitude(basisIndex: number | bigint): Complex {
    return getNativeAddon().denseGetAmplitude(this._handle, basisIndex) as Complex;
  }

  probability(basisIndex: number | bigint): number {
    return getNativeAddon().denseGetProbability(this._handle, basisIndex) as number;
  }

  getAmplitudesSlice(offset: number | bigint, count: number): Float64Array {
    return getNativeAddon().denseGetAmplitudesSlice(this._handle, offset, count) as Float64Array;
  }

  getAmplitudes(): Float64Array {
    if (this.numQubits > 26) {
      throw new RangeError(
        `getAmplitudes() disabled for ${this.numQubits} qubits (>26); use getAmplitude() or getAmplitudesSlice()`
      );
    }
    return this.getAmplitudesSlice(0, this.stateDim);
  }

  setAmplitudes(amplitudes: Float64Array | Complex[]): this {
    let f64: Float64Array;
    if (amplitudes instanceof Float64Array) {
      f64 = amplitudes;
    } else {
      f64 = new Float64Array(amplitudes.length * 2);
      for (let i = 0; i < amplitudes.length; i++) {
        f64[i * 2] = amplitudes[i].real;
        f64[i * 2 + 1] = amplitudes[i].imag;
      }
    }
    getNativeAddon().denseSetAmplitudes(this._handle, f64);
    return this;
  }

  getProbabilities(): Float64Array {
    return getNativeAddon().denseGetProbabilities(this._handle) as Float64Array;
  }

  // ---- Single / Two / Three / Multi-qubit gates ----
  x(q: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.X, q)); return this; }
  y(q: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.Y, q)); return this; }
  z(q: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.Z, q)); return this; }
  h(q: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.H, q)); return this; }
  s(q: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.S, q)); return this; }
  sdg(q: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.SDG, q)); return this; }
  t(q: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.T, q)); return this; }
  tdg(q: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.TDG, q)); return this; }
  phase(q: number, theta: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.PHASE, q, -1, -1, theta)); return this; }
  rx(q: number, theta: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.RX, q, -1, -1, theta)); return this; }
  ry(q: number, theta: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.RY, q, -1, -1, theta)); return this; }
  rz(q: number, theta: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.RZ, q, -1, -1, theta)); return this; }
  u3(q: number, theta: number, phi: number, lambda: number): this {
    getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.U3, q, -1, -1, theta, phi, lambda));
    return this;
  }

  cnot(control: number, target: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.CNOT, control, target)); return this; }
  cz(q0: number, q1: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.CZ, q0, q1)); return this; }
  cy(control: number, target: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.CY, control, target)); return this; }
  swap(q0: number, q1: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.SWAP, q0, q1)); return this; }
  cphase(control: number, target: number, theta: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.CPHASE, control, target, -1, theta)); return this; }
  crx(control: number, target: number, theta: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.CRX, control, target, -1, theta)); return this; }
  cry(control: number, target: number, theta: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.CRY, control, target, -1, theta)); return this; }
  crz(control: number, target: number, theta: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.CRZ, control, target, -1, theta)); return this; }

  toffoli(c1: number, c2: number, target: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.TOFFOLI, c1, c2, target)); return this; }
  fredkin(c: number, t1: number, t2: number): this { getNativeAddon().denseApplyGateBatch(this._handle, encodeSingleOp(BatchOpCode.FREDKIN, c, t1, t2)); return this; }

  qft(qubits: number[]): this {
    const { ops, auxInts } = encodeMultiOp(BatchOpCode.QFT, qubits);
    getNativeAddon().denseApplyGateBatch(this._handle, ops, auxInts);
    return this;
  }
  iqft(qubits: number[]): this {
    const { ops, auxInts } = encodeMultiOp(BatchOpCode.IQFT, qubits);
    getNativeAddon().denseApplyGateBatch(this._handle, ops, auxInts);
    return this;
  }
  mcx(controls: number[], target: number): this {
    const { ops, auxInts } = encodeMultiOp(BatchOpCode.MCX, controls, target);
    getNativeAddon().denseApplyGateBatch(this._handle, ops, auxInts);
    return this;
  }
  mcz(controls: number[], target: number): this {
    const { ops, auxInts } = encodeMultiOp(BatchOpCode.MCZ, controls, target);
    getNativeAddon().denseApplyGateBatch(this._handle, ops, auxInts);
    return this;
  }

  // ---- Batched Execution ----
  applyGateBatch(ops: Uint8Array, auxInts?: Int32Array): this {
    getNativeAddon().denseApplyGateBatch(this._handle, ops, auxInts);
    return this;
  }

  async applyGateBatchAsync(ops: Uint8Array, auxInts?: Int32Array): Promise<this> {
    await getNativeAddon().denseApplyGateBatchAsync(this._handle, ops, auxInts);
    return this;
  }

  executeCircuit(circuit: Circuit, seed: bigint = 0n): Uint8Array {
    if (circuit.numQubits !== this.numQubits) {
      throw new Error(`Circuit has ${circuit.numQubits} qubits, state has ${this.numQubits}`);
    }
    const { ops, auxInts, numCbits } = circuit.toBinaryBatch();
    const cbitsOut = new Uint8Array(numCbits);
    getNativeAddon().denseApplyGateBatch(this._handle, ops, auxInts, cbitsOut, seed);
    return cbitsOut;
  }

  async executeCircuitAsync(circuit: Circuit, seed: bigint = 0n): Promise<Uint8Array> {
    if (circuit.numQubits !== this.numQubits) {
      throw new Error(`Circuit has ${circuit.numQubits} qubits, state has ${this.numQubits}`);
    }
    const { ops, auxInts, numCbits } = circuit.toBinaryBatch();
    const cbitsOut = new Uint8Array(numCbits);
    await getNativeAddon().denseApplyGateBatchAsync(this._handle, ops, auxInts, cbitsOut, seed);
    return cbitsOut;
  }

  // ---- Expectations & Sampling ----
  expectationZ(qubit: number): number { return getNativeAddon().denseExpectationZ(this._handle, qubit) as number; }
  expectationX(qubit: number): number { return getNativeAddon().denseExpectationX(this._handle, qubit) as number; }
  expectationY(qubit: number): number { return getNativeAddon().denseExpectationY(this._handle, qubit) as number; }
  correlationZZ(q1: number, q2: number): number { return getNativeAddon().denseCorrelationZZ(this._handle, q1, q2) as number; }

  expectationPauliBatch(terms: PauliBatchTerm[]): Float64Array {
    const { termOffsets, qubits, paulis } = packPauliBatchCsr(terms);
    const out = new Float64Array(terms.length);
    getNativeAddon().denseExpectationPauliBatch(this._handle, termOffsets, qubits, paulis, out);
    return out;
  }

  async expectationPauliBatchAsync(terms: PauliBatchTerm[]): Promise<Float64Array> {
    const { termOffsets, qubits, paulis } = packPauliBatchCsr(terms);
    const out = new Float64Array(terms.length);
    await getNativeAddon().denseExpectationPauliBatchAsync(this._handle, termOffsets, qubits, paulis, out);
    return out;
  }

  sampleBatch(numShots: number, options: { seed?: bigint; randomValues?: Float64Array } = {}): BigUint64Array {
    const seed = options.seed ?? 0n;
    const out = new BigUint64Array(numShots);
    getNativeAddon().denseSampleBatch(this._handle, numShots, seed, options.randomValues ?? null, out);
    return out;
  }

  measureQubit(qubit: number, randomValue?: number): number {
    return getNativeAddon().denseMeasureQubit(this._handle, qubit, randomValue) as number;
  }

  measureAll(randomValue?: number): bigint {
    return getNativeAddon().denseMeasureAll(this._handle, randomValue) as bigint;
  }

  // ---- State Metrics, Entanglement & Noise ----
  fidelity(other: QuantumState): number { return getNativeAddon().denseFidelity(this._handle, other._handle) as number; }
  purity(): number { return getNativeAddon().densePurity(this._handle) as number; }
  entropy(): number { return getNativeAddon().denseEntropy(this._handle) as number; }
  entanglementEntropy(subsystemQubits: number[]): number {
    return getNativeAddon().denseEntanglementEntropy(this._handle, new Int32Array(subsystemQubits)) as number;
  }
  concurrence(): number { return getNativeAddon().denseConcurrence(this._handle) as number; }
  negativity(): number { return getNativeAddon().denseNegativity(this._handle) as number; }
  mutualInformation(qubitsA: number[], qubitsB: number[]): number {
    return getNativeAddon().denseMutualInformation(this._handle, new Int32Array(qubitsA), new Int32Array(qubitsB)) as number;
  }
  schmidtRank(partitionA: number[], tolerance: number = 1e-12): number {
    return getNativeAddon().denseSchmidtRank(this._handle, new Int32Array(partitionA), tolerance) as number;
  }
  applyNoise(channel: NoiseChannelKind, qubit: number, param: number, randomValue: number): this {
    getNativeAddon().denseApplyNoise(this._handle, channel, qubit, param, randomValue);
    return this;
  }
  static noiseKrausCompletenessDeviation(channel: NoiseChannelKind, param: number): number {
    return getNativeAddon().noiseKrausCompletenessDeviation(channel, param) as number;
  }
}
