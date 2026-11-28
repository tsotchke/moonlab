export enum BatchOpCode {
  X = 0,
  Y = 1,
  Z = 2,
  H = 3,
  S = 4,
  SDG = 5,
  T = 6,
  TDG = 7,
  PHASE = 8,
  RX = 9,
  RY = 10,
  RZ = 11,
  U3 = 12,
  CNOT = 13,
  CZ = 14,
  CY = 15,
  SWAP = 16,
  CPHASE = 17,
  CRX = 18,
  CRY = 19,
  CRZ = 20,
  TOFFOLI = 21,
  FREDKIN = 22,
  BARRIER = 23,
  QFT = 24,
  IQFT = 25,
  MCX = 26,
  MCZ = 27,
  MEASURE = 28,
  RESET = 29,
  GIVENS = 30,
}

export interface CircuitOp {
  op: BatchOpCode;
  q0: number;
  q1: number;
  q2: number;
  p0: number;
  p1: number;
  p2: number;
  auxQubits?: number[];
}

export interface BinaryBatchPayload {
  ops: Uint8Array;
  auxInts: Int32Array;
  numCbits: number;
}

export class Circuit {
  readonly numQubits: number;
  private readonly _ops: CircuitOp[] = [];
  private _maxCbit = -1;

  constructor(numQubits: number) {
    if (!Number.isInteger(numQubits) || numQubits < 1 || numQubits > 1024) {
      throw new RangeError(`numQubits must be an integer in [1, 1024], got ${numQubits}`);
    }
    this.numQubits = numQubits;
  }

  private validateQubit(q: number): void {
    if (!Number.isInteger(q) || q < 0 || q >= this.numQubits) {
      throw new RangeError(`Qubit ${q} out of range [0, ${this.numQubits})`);
    }
  }

  get length(): number {
    return this._ops.length;
  }

  get operations(): readonly CircuitOp[] {
    return this._ops;
  }

  x(q: number): this { this.validateQubit(q); this._ops.push({ op: BatchOpCode.X, q0: q, q1: -1, q2: -1, p0: 0, p1: 0, p2: 0 }); return this; }
  y(q: number): this { this.validateQubit(q); this._ops.push({ op: BatchOpCode.Y, q0: q, q1: -1, q2: -1, p0: 0, p1: 0, p2: 0 }); return this; }
  z(q: number): this { this.validateQubit(q); this._ops.push({ op: BatchOpCode.Z, q0: q, q1: -1, q2: -1, p0: 0, p1: 0, p2: 0 }); return this; }
  h(q: number): this { this.validateQubit(q); this._ops.push({ op: BatchOpCode.H, q0: q, q1: -1, q2: -1, p0: 0, p1: 0, p2: 0 }); return this; }
  s(q: number): this { this.validateQubit(q); this._ops.push({ op: BatchOpCode.S, q0: q, q1: -1, q2: -1, p0: 0, p1: 0, p2: 0 }); return this; }
  sdg(q: number): this { this.validateQubit(q); this._ops.push({ op: BatchOpCode.SDG, q0: q, q1: -1, q2: -1, p0: 0, p1: 0, p2: 0 }); return this; }
  t(q: number): this { this.validateQubit(q); this._ops.push({ op: BatchOpCode.T, q0: q, q1: -1, q2: -1, p0: 0, p1: 0, p2: 0 }); return this; }
  tdg(q: number): this { this.validateQubit(q); this._ops.push({ op: BatchOpCode.TDG, q0: q, q1: -1, q2: -1, p0: 0, p1: 0, p2: 0 }); return this; }
  phase(q: number, theta: number): this { this.validateQubit(q); this._ops.push({ op: BatchOpCode.PHASE, q0: q, q1: -1, q2: -1, p0: theta, p1: 0, p2: 0 }); return this; }
  rx(q: number, theta: number): this { this.validateQubit(q); this._ops.push({ op: BatchOpCode.RX, q0: q, q1: -1, q2: -1, p0: theta, p1: 0, p2: 0 }); return this; }
  ry(q: number, theta: number): this { this.validateQubit(q); this._ops.push({ op: BatchOpCode.RY, q0: q, q1: -1, q2: -1, p0: theta, p1: 0, p2: 0 }); return this; }
  rz(q: number, theta: number): this { this.validateQubit(q); this._ops.push({ op: BatchOpCode.RZ, q0: q, q1: -1, q2: -1, p0: theta, p1: 0, p2: 0 }); return this; }
  u3(q: number, theta: number, phi: number, lambda: number): this {
    this.validateQubit(q);
    this._ops.push({ op: BatchOpCode.U3, q0: q, q1: -1, q2: -1, p0: theta, p1: phi, p2: lambda });
    return this;
  }

  cnot(control: number, target: number): this {
    this.validateQubit(control); this.validateQubit(target);
    this._ops.push({ op: BatchOpCode.CNOT, q0: control, q1: target, q2: -1, p0: 0, p1: 0, p2: 0 });
    return this;
  }
  cx(control: number, target: number): this { return this.cnot(control, target); }
  cz(q0: number, q1: number): this {
    this.validateQubit(q0); this.validateQubit(q1);
    this._ops.push({ op: BatchOpCode.CZ, q0, q1, q2: -1, p0: 0, p1: 0, p2: 0 });
    return this;
  }
  cy(control: number, target: number): this {
    this.validateQubit(control); this.validateQubit(target);
    this._ops.push({ op: BatchOpCode.CY, q0: control, q1: target, q2: -1, p0: 0, p1: 0, p2: 0 });
    return this;
  }
  swap(q0: number, q1: number): this {
    this.validateQubit(q0); this.validateQubit(q1);
    this._ops.push({ op: BatchOpCode.SWAP, q0, q1, q2: -1, p0: 0, p1: 0, p2: 0 });
    return this;
  }
  cphase(control: number, target: number, theta: number): this {
    this.validateQubit(control); this.validateQubit(target);
    this._ops.push({ op: BatchOpCode.CPHASE, q0: control, q1: target, q2: -1, p0: theta, p1: 0, p2: 0 });
    return this;
  }
  crx(control: number, target: number, theta: number): this {
    this.validateQubit(control); this.validateQubit(target);
    this._ops.push({ op: BatchOpCode.CRX, q0: control, q1: target, q2: -1, p0: theta, p1: 0, p2: 0 });
    return this;
  }
  cry(control: number, target: number, theta: number): this {
    this.validateQubit(control); this.validateQubit(target);
    this._ops.push({ op: BatchOpCode.CRY, q0: control, q1: target, q2: -1, p0: theta, p1: 0, p2: 0 });
    return this;
  }
  crz(control: number, target: number, theta: number): this {
    this.validateQubit(control); this.validateQubit(target);
    this._ops.push({ op: BatchOpCode.CRZ, q0: control, q1: target, q2: -1, p0: theta, p1: 0, p2: 0 });
    return this;
  }
  givens(q0: number, q1: number, theta: number): this {
    this.validateQubit(q0); this.validateQubit(q1);
    this._ops.push({ op: BatchOpCode.GIVENS, q0, q1, q2: -1, p0: theta, p1: 0, p2: 0 });
    return this;
  }

  toffoli(c1: number, c2: number, target: number): this {
    this.validateQubit(c1); this.validateQubit(c2); this.validateQubit(target);
    this._ops.push({ op: BatchOpCode.TOFFOLI, q0: c1, q1: c2, q2: target, p0: 0, p1: 0, p2: 0 });
    return this;
  }
  fredkin(c: number, t1: number, t2: number): this {
    this.validateQubit(c); this.validateQubit(t1); this.validateQubit(t2);
    this._ops.push({ op: BatchOpCode.FREDKIN, q0: c, q1: t1, q2: t2, p0: 0, p1: 0, p2: 0 });
    return this;
  }

  qft(qubits: number[]): this {
    qubits.forEach((q) => this.validateQubit(q));
    this._ops.push({ op: BatchOpCode.QFT, q0: 0, q1: qubits.length, q2: -1, p0: 0, p1: 0, p2: 0, auxQubits: [...qubits] });
    return this;
  }
  iqft(qubits: number[]): this {
    qubits.forEach((q) => this.validateQubit(q));
    this._ops.push({ op: BatchOpCode.IQFT, q0: 0, q1: qubits.length, q2: -1, p0: 0, p1: 0, p2: 0, auxQubits: [...qubits] });
    return this;
  }
  mcx(controls: number[], target: number): this {
    controls.forEach((q) => this.validateQubit(q));
    this.validateQubit(target);
    this._ops.push({ op: BatchOpCode.MCX, q0: 0, q1: controls.length, q2: target, p0: 0, p1: 0, p2: 0, auxQubits: [...controls] });
    return this;
  }
  mcz(controls: number[], target: number): this {
    controls.forEach((q) => this.validateQubit(q));
    this.validateQubit(target);
    this._ops.push({ op: BatchOpCode.MCZ, q0: 0, q1: controls.length, q2: target, p0: 0, p1: 0, p2: 0, auxQubits: [...controls] });
    return this;
  }

  measure(qubit: number, cbit: number = -1, randomValue: number = -1): this {
    this.validateQubit(qubit);
    if (cbit > this._maxCbit) this._maxCbit = cbit;
    this._ops.push({ op: BatchOpCode.MEASURE, q0: qubit, q1: cbit, q2: -1, p0: randomValue, p1: 0, p2: 0 });
    return this;
  }

  barrier(): this {
    this._ops.push({ op: BatchOpCode.BARRIER, q0: -1, q1: -1, q2: -1, p0: 0, p1: 0, p2: 0 });
    return this;
  }

  reset(): this {
    this._ops.push({ op: BatchOpCode.RESET, q0: -1, q1: -1, q2: -1, p0: 0, p1: 0, p2: 0 });
    return this;
  }

  toBinaryBatch(): BinaryBatchPayload {
    const opsBuf = new ArrayBuffer(this._ops.length * 32);
    const view = new DataView(opsBuf);
    const aux: number[] = [];

    for (let i = 0; i < this._ops.length; i++) {
      const op = this._ops[i];
      const base = i * 32;
      let q0 = op.q0;
      const q1 = op.q1;
      if (op.auxQubits) {
        if (aux.length > 32767 || op.auxQubits.length > 32767) {
          throw new RangeError(`Batch auxQubits offset/length exceeds int16_t max (32767)`);
        }
        q0 = aux.length;
        for (const q of op.auxQubits) aux.push(q);
      }
      view.setUint8(base + 0, op.op);
      view.setUint8(base + 1, 0);
      view.setInt16(base + 2, q0, true);
      view.setInt16(base + 4, q1, true);
      view.setInt16(base + 6, op.q2, true);
      view.setFloat64(base + 8, op.p0, true);
      view.setFloat64(base + 16, op.p1, true);
      view.setFloat64(base + 24, op.p2, true);
    }

    return {
      ops: new Uint8Array(opsBuf),
      auxInts: new Int32Array(aux),
      numCbits: Math.max(0, this._maxCbit + 1),
    };
  }
}
