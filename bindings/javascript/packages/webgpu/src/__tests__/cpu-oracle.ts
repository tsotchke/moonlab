/**
 * Pure Float64 CPU Reference Oracle for verifying WebGPU parity against src/quantum/{gates,measurement,state}.c
 */

export class CpuStateOracle {
  readonly numQubits: number;
  readonly stateDim: number;
  readonly amp: Float64Array; // interleaved [re0, im0, re1, im1, ...]

  constructor(numQubits: number, initial?: Float64Array) {
    this.numQubits = numQubits;
    this.stateDim = 1 << numQubits;
    this.amp = new Float64Array(this.stateDim * 2);
    if (initial) {
      this.amp.set(initial);
    } else {
      this.amp[0] = 1.0;
    }
  }

  apply1Q(
    qubit: number,
    m00Re: number,
    m00Im: number,
    m01Re: number,
    m01Im: number,
    m10Re: number,
    m10Im: number,
    m11Re: number,
    m11Im: number
  ): this {
    const stride = 1 << qubit;
    const blockSize = stride << 1;
    for (let base = 0; base < this.stateDim; base += blockSize) {
      for (let j = 0; j < stride; j++) {
        const i0 = (base + j) * 2;
        const i1 = (base + j + stride) * 2;
        const a0r = this.amp[i0];
        const a0i = this.amp[i0 + 1];
        const a1r = this.amp[i1];
        const a1i = this.amp[i1 + 1];
        this.amp[i0] =
          m00Re * a0r - m00Im * a0i + (m01Re * a1r - m01Im * a1i);
        this.amp[i0 + 1] =
          m00Re * a0i + m00Im * a0r + (m01Re * a1i + m01Im * a1r);
        this.amp[i1] =
          m10Re * a0r - m10Im * a0i + (m11Re * a1r - m11Im * a1i);
        this.amp[i1 + 1] =
          m10Re * a0i + m10Im * a0r + (m11Re * a1i + m11Im * a1r);
      }
    }
    return this;
  }

  h(q: number): this {
    const s = Math.SQRT1_2;
    return this.apply1Q(q, s, 0, s, 0, s, 0, -s, 0);
  }
  x(q: number): this {
    return this.apply1Q(q, 0, 0, 1, 0, 1, 0, 0, 0);
  }
  y(q: number): this {
    return this.apply1Q(q, 0, 0, 0, -1, 0, 1, 0, 0);
  }
  z(q: number): this {
    return this.apply1Q(q, 1, 0, 0, 0, 0, 0, -1, 0);
  }
  s(q: number): this {
    return this.apply1Q(q, 1, 0, 0, 0, 0, 0, 0, 1);
  }
  sdg(q: number): this {
    return this.apply1Q(q, 1, 0, 0, 0, 0, 0, 0, -1);
  }
  t(q: number): this {
    const c = Math.cos(Math.PI / 4);
    const s = Math.sin(Math.PI / 4);
    return this.apply1Q(q, 1, 0, 0, 0, 0, 0, c, s);
  }
  tdg(q: number): this {
    const c = Math.cos(-Math.PI / 4);
    const s = Math.sin(-Math.PI / 4);
    return this.apply1Q(q, 1, 0, 0, 0, 0, 0, c, s);
  }
  phase(q: number, theta: number): this {
    return this.apply1Q(
      q,
      1,
      0,
      0,
      0,
      0,
      0,
      Math.cos(theta),
      Math.sin(theta)
    );
  }
  rx(q: number, theta: number): this {
    const c = Math.cos(theta * 0.5);
    const s = Math.sin(theta * 0.5);
    return this.apply1Q(q, c, 0, 0, -s, 0, -s, c, 0);
  }
  ry(q: number, theta: number): this {
    const c = Math.cos(theta * 0.5);
    const s = Math.sin(theta * 0.5);
    return this.apply1Q(q, c, 0, -s, 0, s, 0, c, 0);
  }
  rz(q: number, theta: number): this {
    const c = Math.cos(theta * 0.5);
    const s = Math.sin(theta * 0.5);
    return this.apply1Q(q, c, -s, 0, 0, 0, 0, c, s);
  }
  u3(q: number, theta: number, phi: number, lambda: number): this {
    const c = Math.cos(theta * 0.5);
    const s = Math.sin(theta * 0.5);
    return this.apply1Q(
      q,
      c,
      0,
      -Math.cos(lambda) * s,
      -Math.sin(lambda) * s,
      Math.cos(phi) * s,
      Math.sin(phi) * s,
      Math.cos(phi + lambda) * c,
      Math.sin(phi + lambda) * c
    );
  }

  /**
   * Matches src/quantum/gates.c:1417-1479: bit 0 = q1, bit 1 = q2
   */
  apply2Q(q1: number, q2: number, mat4x4: Float64Array): this {
    const m1 = 1 << q1;
    const m2 = 1 << q2;
    for (let i = 0; i < this.stateDim; i++) {
      if ((i & m1) === 0 && (i & m2) === 0) {
        const idx = [i, i | m1, i | m2, i | m1 | m2];
        const inRe = [0, 0, 0, 0];
        const inIm = [0, 0, 0, 0];
        for (let k = 0; k < 4; k++) {
          inRe[k] = this.amp[idx[k] * 2];
          inIm[k] = this.amp[idx[k] * 2 + 1];
        }
        for (let r = 0; r < 4; r++) {
          let sr = 0;
          let si = 0;
          for (let c = 0; c < 4; c++) {
            const mr = mat4x4[(r * 4 + c) * 2];
            const mi = mat4x4[(r * 4 + c) * 2 + 1];
            sr += mr * inRe[c] - mi * inIm[c];
            si += mr * inIm[c] + mi * inRe[c];
          }
          this.amp[idx[r] * 2] = sr;
          this.amp[idx[r] * 2 + 1] = si;
        }
      }
    }
    return this;
  }

  cnot(ctrl: number, tgt: number): this {
    const m = new Float64Array(32);
    // |00>->|00>, |01>->|11> (idx 1 <-> idx 3), |10>->|10> (idx 2 -> idx 2)
    m[0 * 2] = 1;
    m[(1 * 4 + 3) * 2] = 1;
    m[(2 * 4 + 2) * 2] = 1;
    m[(3 * 4 + 1) * 2] = 1;
    return this.apply2Q(ctrl, tgt, m);
  }

  cz(ctrl: number, tgt: number): this {
    const m = new Float64Array(32);
    m[0] = 1;
    m[(1 * 4 + 1) * 2] = 1;
    m[(2 * 4 + 2) * 2] = 1;
    m[(3 * 4 + 3) * 2] = -1;
    return this.apply2Q(ctrl, tgt, m);
  }

  cy(ctrl: number, tgt: number): this {
    const m = new Float64Array(32);
    m[0] = 1;
    m[(2 * 4 + 2) * 2] = 1;
    // when ctrl=1 (bit 0 = 1): |01> (idx1) <-> |11> (idx3) with Y=[[0,-i],[i,0]]
    m[(1 * 4 + 3) * 2 + 1] = -1;
    m[(3 * 4 + 1) * 2 + 1] = 1;
    return this.apply2Q(ctrl, tgt, m);
  }

  swap(q1: number, q2: number): this {
    const m = new Float64Array(32);
    m[0] = 1;
    m[(1 * 4 + 2) * 2] = 1;
    m[(2 * 4 + 1) * 2] = 1;
    m[(3 * 4 + 3) * 2] = 1;
    return this.apply2Q(q1, q2, m);
  }

  cphase(ctrl: number, tgt: number, theta: number): this {
    const m = new Float64Array(32);
    m[0] = 1;
    m[(1 * 4 + 1) * 2] = 1;
    m[(2 * 4 + 2) * 2] = 1;
    m[(3 * 4 + 3) * 2] = Math.cos(theta);
    m[(3 * 4 + 3) * 2 + 1] = Math.sin(theta);
    return this.apply2Q(ctrl, tgt, m);
  }

  crx(ctrl: number, tgt: number, theta: number): this {
    const c = Math.cos(theta * 0.5);
    const s = Math.sin(theta * 0.5);
    const m = new Float64Array(32);
    m[0] = 1;
    m[(2 * 4 + 2) * 2] = 1;
    m[(1 * 4 + 1) * 2] = c;
    m[(1 * 4 + 3) * 2 + 1] = -s;
    m[(3 * 4 + 1) * 2 + 1] = -s;
    m[(3 * 4 + 3) * 2] = c;
    return this.apply2Q(ctrl, tgt, m);
  }

  cry(ctrl: number, tgt: number, theta: number): this {
    const c = Math.cos(theta * 0.5);
    const s = Math.sin(theta * 0.5);
    const m = new Float64Array(32);
    m[0] = 1;
    m[(2 * 4 + 2) * 2] = 1;
    m[(1 * 4 + 1) * 2] = c;
    m[(1 * 4 + 3) * 2] = -s;
    m[(3 * 4 + 1) * 2] = s;
    m[(3 * 4 + 3) * 2] = c;
    return this.apply2Q(ctrl, tgt, m);
  }

  crz(ctrl: number, tgt: number, theta: number): this {
    const c = Math.cos(theta * 0.5);
    const s = Math.sin(theta * 0.5);
    const m = new Float64Array(32);
    m[0] = 1;
    m[(2 * 4 + 2) * 2] = 1;
    m[(1 * 4 + 1) * 2] = c;
    m[(1 * 4 + 1) * 2 + 1] = -s;
    m[(3 * 4 + 3) * 2] = c;
    m[(3 * 4 + 3) * 2 + 1] = s;
    return this.apply2Q(ctrl, tgt, m);
  }

  mcx(controls: readonly number[], tgt: number): this {
    let mask = 0;
    for (const c of controls) mask |= 1 << c;
    const tMask = 1 << tgt;
    for (let i = 0; i < this.stateDim; i++) {
      if ((i & tMask) === 0 && (i & mask) === mask) {
        const j = i | tMask;
        const r = this.amp[i * 2];
        const im = this.amp[i * 2 + 1];
        this.amp[i * 2] = this.amp[j * 2];
        this.amp[i * 2 + 1] = this.amp[j * 2 + 1];
        this.amp[j * 2] = r;
        this.amp[j * 2 + 1] = im;
      }
    }
    return this;
  }

  mcz(qubits: readonly number[]): this {
    let mask = 0;
    for (const q of qubits) mask |= 1 << q;
    for (let i = 0; i < this.stateDim; i++) {
      if ((i & mask) === mask) {
        this.amp[i * 2] = -this.amp[i * 2];
        this.amp[i * 2 + 1] = -this.amp[i * 2 + 1];
      }
    }
    return this;
  }

  toffoli(c1: number, c2: number, tgt: number): this {
    return this.mcx([c1, c2], tgt);
  }

  fredkin(ctrl: number, t1: number, t2: number): this {
    const cm = 1 << ctrl;
    const m1 = 1 << t1;
    const m2 = 1 << t2;
    for (let i = 0; i < this.stateDim; i++) {
      if ((i & cm) !== 0 && (i & m1) !== 0 && (i & m2) === 0) {
        const j = (i & ~m1) | m2;
        const r = this.amp[i * 2];
        const im = this.amp[i * 2 + 1];
        this.amp[i * 2] = this.amp[j * 2];
        this.amp[i * 2 + 1] = this.amp[j * 2 + 1];
        this.amp[j * 2] = r;
        this.amp[j * 2 + 1] = im;
      }
    }
    return this;
  }

  hadamardAll(): this {
    for (let q = 0; q < this.numQubits; q++) {
      this.h(q);
    }
    return this;
  }

  qft(qubits?: readonly number[]): this {
    const qs = qubits ?? Array.from({ length: this.numQubits }, (_, i) => i);
    const k = qs.length;
    for (let i = 0; i < k; i++) {
      this.h(qs[i]);
      for (let j = i + 1; j < k; j++) {
        this.cphase(qs[j], qs[i], Math.PI / Math.pow(2, j - i));
      }
    }
    for (let i = 0; i < Math.floor(k / 2); i++) {
      this.swap(qs[i], qs[k - 1 - i]);
    }
    return this;
  }

  iqft(qubits?: readonly number[]): this {
    const qs = qubits ?? Array.from({ length: this.numQubits }, (_, i) => i);
    const k = qs.length;
    for (let i = 0; i < Math.floor(k / 2); i++) {
      this.swap(qs[i], qs[k - 1 - i]);
    }
    for (let i = k - 1; i >= 0; i--) {
      for (let j = k - 1; j > i; j--) {
        this.cphase(qs[j], qs[i], -Math.PI / Math.pow(2, j - i));
      }
      this.h(qs[i]);
    }
    return this;
  }

  pauliExpectation(paulis: string): number {
    let xMask = 0;
    let zMask = 0;
    let yCount = 0;
    for (let q = 0; q < Math.min(paulis.length, this.numQubits); q++) {
      const ch = paulis[q].toUpperCase();
      if (ch === 'X') xMask |= 1 << q;
      else if (ch === 'Z') zMask |= 1 << q;
      else if (ch === 'Y') {
        xMask |= 1 << q;
        zMask |= 1 << q;
        yCount++;
      }
    }
    let sum = 0;
    for (let i = 0; i < this.stateDim; i++) {
      const j = i ^ xMask;
      const ar = this.amp[j * 2];
      const ai = this.amp[j * 2 + 1];
      const br = this.amp[i * 2];
      const bi = this.amp[i * 2 + 1];
      // conj(a) * b
      const pr = ar * br + ai * bi;
      const pi = ar * bi - ai * br;
      let t = 0;
      const ym = yCount & 3;
      if (ym === 0) t = pr;
      else if (ym === 1) t = -pi;
      else if (ym === 2) t = -pr;
      else t = pi;
      let zBits = i & zMask;
      let pop = 0;
      while (zBits) {
        pop ^= zBits & 1;
        zBits >>>= 1;
      }
      if (pop === 1) t = -t;
      sum += t;
    }
    return sum;
  }
}

export function maxAmplitudeError(a: Float64Array, b: Float64Array): number {
  let maxErr = 0;
  for (let i = 0; i < a.length; i += 2) {
    const dr = a[i] - b[i];
    const di = a[i + 1] - b[i + 1];
    const err = Math.hypot(dr, di);
    if (err > maxErr) maxErr = err;
  }
  return maxErr;
}

export function makeRandomAmplitudes(numQubits: number, seed = 42): Float64Array {
  const dim = 1 << numQubits;
  const out = new Float64Array(dim * 2);
  let s = seed >>> 0;
  const rand = (): number => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let normSq = 0;
  for (let i = 0; i < dim; i++) {
    const re = rand() * 2 - 1;
    const im = rand() * 2 - 1;
    out[i * 2] = re;
    out[i * 2 + 1] = im;
    normSq += re * re + im * im;
  }
  const inv = 1 / Math.sqrt(normSq);
  for (let i = 0; i < out.length; i++) {
    out[i] *= inv;
  }
  return out;
}
