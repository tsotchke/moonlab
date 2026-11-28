import type { Complex } from './complex.js';
import { getNativeAddon } from './native-loader.js';
import { CanonicalPauli, type PauliLetter } from './quantum-state.js';

/**
 * K1 pauli_sparse.h enum order (Z=2, Y=3 — distinct from CanonicalPauli / K0 NdPauli).
 * The N-API C layer translates CanonicalPauli (0=I,1=X,2=Y,3=Z) to K1 automatically.
 */
export enum PauliCode {
  I = 0,
  X = 1,
  Z = 2,
  Y = 3,
}

export enum FermionMap {
  JORDAN_WIGNER = 0,
  PARITY = 1,
  BRAVYI_KITAEV = 2,
}

export enum ZneMethod {
  LINEAR = 0,
  RICHARDSON = 1,
  EXPONENTIAL = 2,
}

export interface SpdConfig {
  maxWeight?: number;
  maxTerms?: number;
  coeffThreshold?: number;
}

export interface PauliStringInput {
  qubits: number[] | Uint32Array;
  paulis: Array<PauliLetter | CanonicalPauli> | Uint8Array;
}

export interface PauliTermInfo {
  coeff: Complex;
  qubits: Uint32Array;
  paulis: Uint8Array;
}

export interface PauliSumInfo {
  numQubits: number;
  numTerms: number;
  l1Norm: number;
  truncL1Bound: number;
}

export interface SpdTfimQuenchResult {
  expectation: number;
  truncBound: number;
  finalTerms: number;
}

export interface EriDoubleFactorization {
  nOrb: number;
  rankL: number;
  totalInnerRank: number;
  frobeniusError: number;
  eigenvalues: Float64Array;
  factors: Float64Array;
}

export interface EriThcCompression {
  nOrb: number;
  rankM: number;
  frobeniusError: number;
  X: Float64Array;
  Z: Float64Array;
}

export interface Pec1qQpd {
  eta: Float64Array;
  probs: Float64Array;
  signs: number[];
  gamma: number;
}

function encodeCanonicalPauli(
  qubits: number[] | Uint32Array,
  paulis: Array<PauliLetter | CanonicalPauli> | Uint8Array
): { qArr: Uint32Array; pArr: Uint8Array } {
  const qArr = qubits instanceof Uint32Array ? qubits : new Uint32Array(qubits);
  let pArr: Uint8Array;
  if (paulis instanceof Uint8Array) {
    pArr = paulis;
  } else {
    pArr = new Uint8Array(paulis.length);
    for (let i = 0; i < paulis.length; i++) {
      const p = paulis[i];
      if (typeof p === 'number') {
        pArr[i] = p;
      } else {
        pArr[i] =
          p === 'X'
            ? CanonicalPauli.X
            : p === 'Y'
              ? CanonicalPauli.Y
              : p === 'Z'
                ? CanonicalPauli.Z
                : CanonicalPauli.I;
      }
    }
  }
  return { qArr, pArr };
}

export class PauliSum {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  readonly _handle: any;

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  constructor(handle: any) {
    this._handle = handle;
  }

  static create(numQubits: number, initialCap: number = 64): PauliSum {
    return new PauliSum(getNativeAddon().pauliSumCreate(numQubits, initialCap));
  }

  dispose(): void {
    getNativeAddon().pauliSumDispose(this._handle);
  }

  clone(): PauliSum {
    return new PauliSum(getNativeAddon().pauliSumClone(this._handle));
  }

  add(
    qubits: number[] | Uint32Array,
    paulis: Array<PauliLetter | CanonicalPauli> | Uint8Array,
    coeff: Complex | number
  ): this {
    const { qArr, pArr } = encodeCanonicalPauli(qubits, paulis);
    const re = typeof coeff === 'number' ? coeff : coeff.real;
    const im = typeof coeff === 'number' ? 0 : coeff.imag;
    getNativeAddon().pauliSumAdd(this._handle, qArr, pArr, re, im);
    return this;
  }

  get(
    qubits: number[] | Uint32Array,
    paulis: Array<PauliLetter | CanonicalPauli> | Uint8Array
  ): Complex {
    const { qArr, pArr } = encodeCanonicalPauli(qubits, paulis);
    return getNativeAddon().pauliSumGet(this._handle, qArr, pArr) as Complex;
  }

  scale(factor: Complex | number): this {
    const re = typeof factor === 'number' ? factor : factor.real;
    const im = typeof factor === 'number' ? 0 : factor.imag;
    getNativeAddon().pauliSumScale(this._handle, re, im);
    return this;
  }

  mul(other: PauliSum, dropTol: number = 1e-15): PauliSum {
    return new PauliSum(getNativeAddon().pauliSumMul(this._handle, other._handle, dropTol));
  }

  info(): PauliSumInfo {
    return getNativeAddon().pauliSumInfo(this._handle) as PauliSumInfo;
  }

  exportTerms(maxTerms?: number): PauliTermInfo[] {
    return getNativeAddon().pauliSumExport(this._handle, maxTerms) as PauliTermInfo[];
  }

  // ---- Heisenberg Sparse Pauli Dynamics (SPD) ----
  spdH(q: number): this { getNativeAddon().spdApplyGate(this._handle, 0, q); return this; }
  spdS(q: number): this { getNativeAddon().spdApplyGate(this._handle, 1, q); return this; }
  spdSdg(q: number): this { getNativeAddon().spdApplyGate(this._handle, 2, q); return this; }
  spdCnot(ctrl: number, target: number): this { getNativeAddon().spdApplyGate(this._handle, 3, ctrl, target); return this; }
  spdCz(q0: number, q1: number): this { getNativeAddon().spdApplyGate(this._handle, 4, q0, q1); return this; }
  spdDepolarizing(q: number, p: number): this { getNativeAddon().spdApplyGate(this._handle, 5, q, p); return this; }
  spdDephasing(q: number, p: number): this { getNativeAddon().spdApplyGate(this._handle, 6, q, p); return this; }
  spdAmplitudeDamping(q: number, gamma: number): this { getNativeAddon().spdApplyGate(this._handle, 7, q, gamma); return this; }

  spdPauliRot(
    qubits: number[] | Uint32Array,
    paulis: Array<PauliLetter | CanonicalPauli> | Uint8Array,
    theta: number,
    config?: SpdConfig
  ): this {
    const { qArr, pArr } = encodeCanonicalPauli(qubits, paulis);
    getNativeAddon().spdApplyPauliRot(this._handle, qArr, pArr, theta, config);
    return this;
  }

  spdExpectZero(): number {
    return getNativeAddon().spdExpectZero(this._handle) as number;
  }

  temInvertDepolarizingSpd(qubit: number, p: number): number {
    return getNativeAddon().temInvertDepolarizingSpd(this._handle, qubit, p) as number;
  }

  taperZ2(sectorZEigs?: Int32Array): {
    hamiltonian: PauliSum;
    taperedMask: bigint;
    numRemoved: number;
  } {
    const res = getNativeAddon().fermionTaperZ2(this._handle, sectorZEigs) as {
      // eslint-disable-next-line @typescript-eslint/no-explicit-any
      hamiltonian: any;
      taperedMask: bigint;
      numRemoved: number;
    };
    return {
      hamiltonian: new PauliSum(res.hamiltonian),
      taperedMask: res.taperedMask,
      numRemoved: res.numRemoved,
    };
  }
}

export function spdTfim2dQuench(
  rows: number,
  cols: number,
  J: number,
  h: number,
  dt: number,
  trotterSteps: number,
  depolP: number,
  observable: PauliStringInput,
  config?: SpdConfig
): SpdTfimQuenchResult {
  const { qArr, pArr } = encodeCanonicalPauli(observable.qubits, observable.paulis);
  return getNativeAddon().spdTfim2dQuench(
    rows,
    cols,
    J,
    h,
    dt,
    trotterSteps,
    depolP,
    qArr,
    pArr,
    config
  ) as SpdTfimQuenchResult;
}

export function buildFermionHamiltonian(
  numSpinOrbitals: number,
  coreEnergy: number,
  h1: Float64Array,
  h2: Float64Array,
  map: FermionMap = FermionMap.JORDAN_WIGNER,
  dropTol: number = 1e-12
): PauliSum {
  return new PauliSum(
    getNativeAddon().fermionBuildHamiltonian(numSpinOrbitals, coreEnergy, h1, h2, map, dropTol)
  );
}

export function fermionOperator(
  numSpinOrbitals: number,
  orbitalIdx: number,
  isDag: boolean,
  map: FermionMap = FermionMap.JORDAN_WIGNER
): PauliSum {
  return new PauliSum(getNativeAddon().fermionOperator(numSpinOrbitals, orbitalIdx, isDag, map));
}

export function eriDoubleFactorize(
  nOrb: number,
  eriChemist: Float64Array,
  tol: number = 1e-8
): EriDoubleFactorization {
  return getNativeAddon().eriDoubleFactorize(nOrb, eriChemist, tol) as EriDoubleFactorization;
}

export function eriThcCompress(
  nOrb: number,
  eriChemist: Float64Array,
  targetRank: number
): EriThcCompression {
  return getNativeAddon().eriThcCompress(nOrb, eriChemist, targetRank) as EriThcCompression;
}

export function pecDecomposeDepolarizing1q(p: number): Pec1qQpd {
  return getNativeAddon().pecDecomposeDepolarizing1q(p) as Pec1qQpd;
}

export function pecDecomposeDepolarizing2q(p: number): { eta: Float64Array; gamma: number } {
  return getNativeAddon().pecDecomposeDepolarizing2q(p) as { eta: Float64Array; gamma: number };
}

export function pecCircuitOverhead(gateGammas: Float64Array): number {
  return getNativeAddon().pecCircuitOverhead(gateGammas) as number;
}

export function zneRichardson(
  lambdas: Float64Array,
  values: Float64Array
): { extrapolated: number; varianceFactor: number } {
  return getNativeAddon().zneRichardson(lambdas, values) as {
    extrapolated: number;
    varianceFactor: number;
  };
}

export function zneExponential(lambdas: Float64Array, values: Float64Array): number {
  return getNativeAddon().zneExponential(lambdas, values) as number;
}

export function peaAmplifiedRate(baseDepolP: number, lambda: number): number {
  return getNativeAddon().peaAmplifiedRate(baseDepolP, lambda) as number;
}

export function zneExtrapolate(
  scales: Float64Array,
  expectations: Float64Array,
  method: ZneMethod = ZneMethod.RICHARDSON
): { value: number; stderr: number } {
  return getNativeAddon().zneExtrapolate(scales, expectations, method) as {
    value: number;
    stderr: number;
  };
}

export function zneMitigate(
  fn: (lambda: number) => number,
  scales: Float64Array,
  method: ZneMethod = ZneMethod.RICHARDSON
): { value: number; stderr: number } {
  return getNativeAddon().zneMitigate(fn, scales, method) as { value: number; stderr: number };
}

export function pecOneNormCost(etas: Float64Array): number {
  return getNativeAddon().pecOneNormCost(etas) as number;
}

export function pecSampleIndex(
  etas: Float64Array,
  uniform: number
): { index: number; sign: number } {
  return getNativeAddon().pecSampleIndex(etas, uniform) as { index: number; sign: number };
}

export function pecAggregate(
  signs: Float64Array,
  measurements: Float64Array,
  gamma: number
): { value: number; stderr: number } {
  return getNativeAddon().pecAggregate(signs, measurements, gamma) as {
    value: number;
    stderr: number;
  };
}
