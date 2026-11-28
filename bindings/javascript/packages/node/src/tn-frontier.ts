import { getNativeAddon } from './native-loader.js';

export interface TnContractionStep {
  a: number;
  b: number;
  stepFlops: number;
  resultElements: number;
}

export interface TnContractionPlan {
  numSteps: number;
  numSliced: number;
  sliceFactor: number;
  totalFlops: number;
  naiveLinearFlops: number;
  peakElements: number;
  peakBytes: number;
  steps: TnContractionStep[];
  slicedIndices: Uint32Array;
}

export interface MpdoTruncateResult {
  rhoOut: Float64Array;
  keptRank: number;
  traceNormError: number;
  minEigenvalue: number;
  traceValue: number;
}

export interface IpepsExpectation {
  magZ: number;
  magX: number;
  energyPerSite: number;
}

export interface QtciInfo {
  numBits: number;
  xMin: number;
  xMax: number;
  evalCount: number;
  maxPivotErr: number;
  ranks: Uint32Array;
}

export function planContraction(
  indexDims: number[] | Uint32Array,
  tensorIndices: Array<number[] | Uint32Array>,
  outputIndices: number[] | Uint32Array = [],
  options: { memoryLimitBytes?: bigint | number; seed?: bigint | number } = {}
): TnContractionPlan {
  const dims = indexDims instanceof Uint32Array ? indexDims : new Uint32Array(indexDims);
  const ranks = new Uint32Array(tensorIndices.length);
  const flat: number[] = [];
  for (let i = 0; i < tensorIndices.length; i++) {
    ranks[i] = tensorIndices[i].length;
    for (let j = 0; j < tensorIndices[i].length; j++) {
      flat.push(tensorIndices[i][j]);
    }
  }
  const outIdx = outputIndices instanceof Uint32Array ? outputIndices : new Uint32Array(outputIndices);
  const memLimit = BigInt(options.memoryLimitBytes ?? 0);
  const seed = BigInt(options.seed ?? 1);
  return getNativeAddon().tnPlanContraction(
    dims,
    ranks,
    new Uint32Array(flat),
    outIdx,
    memLimit,
    seed
  ) as TnContractionPlan;
}

export function mpdoTruncatePositive(
  dim: number,
  krausRank: number,
  mInInterleaved: Float64Array,
  targetRank: number
): MpdoTruncateResult {
  return getNativeAddon().mpdoTruncatePositive(
    dim,
    krausRank,
    mInInterleaved,
    targetRank
  ) as MpdoTruncateResult;
}

export class Ipeps {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  readonly _handle: any;
  readonly D: number;
  readonly chi: number;

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private constructor(handle: any, D: number, chi: number) {
    this._handle = handle;
    this.D = D;
    this.chi = chi;
  }

  static create(D: number, chi: number): Ipeps {
    return new Ipeps(getNativeAddon().ipepsCreate(D, chi), D, chi);
  }

  dispose(): void {
    getNativeAddon().ipepsDispose(this._handle);
  }

  setProduct(theta: number): this {
    getNativeAddon().ipepsSetProduct(this._handle, theta);
    return this;
  }

  simpleUpdateTfim(J: number, h: number, tau: number, steps: number): this {
    getNativeAddon().ipepsSimpleUpdateTfim(this._handle, J, h, tau, steps);
    return this;
  }

  ctmrgExpect(J: number, h: number, ctmrgIters: number): IpepsExpectation {
    return getNativeAddon().ipepsCtmrgExpect(this._handle, J, h, ctmrgIters) as IpepsExpectation;
  }
}

export class Qtci {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  readonly _handle: any;

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  private constructor(handle: any) {
    this._handle = handle;
  }

  static build(
    fn: (x: number) => number,
    xMin: number,
    xMax: number,
    numBits: number,
    maxBondDim: number,
    tol: number = 1e-8
  ): Qtci {
    return new Qtci(getNativeAddon().qtciBuild(fn, xMin, xMax, numBits, maxBondDim, tol));
  }

  dispose(): void {
    getNativeAddon().qtciDispose(this._handle);
  }

  evalIndex(idx: number | bigint): number {
    return getNativeAddon().qtciEvalIndex(this._handle, BigInt(idx)) as number;
  }

  integrate(): number {
    return getNativeAddon().qtciIntegrate(this._handle) as number;
  }

  info(): QtciInfo {
    return getNativeAddon().qtciInfo(this._handle) as QtciInfo;
  }
}
