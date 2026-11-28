/**
 * K2 Tensor-Network Frontier Primitives (`tn_frontier.h`):
 * - Hypergraph Contraction Path Planner + Dynamic Index Slicing
 * - Purity-Preserving Open-System MPDO Truncation
 * - 2D Infinite PEPS (iPEPS) + CTMRG Engine
 * - Adaptive Quantics Tensor Cross Interpolation (QTCI) + O(N chi^2) Quadrature
 */

import type { Complex } from './complex';
import { getModule, type LoadOptions } from './wasm-loader';
import {
  createFinalizerRegistry,
  dv,
  mallocOrThrow,
  readF64,
  readU32,
  writeF64,
  writeUint32Array,
  type WasmAnyModule,
} from './_wasm-helpers';

export class TnFrontierError extends Error {
  readonly rc: number;
  constructor(message: string, rc: number) {
    super(message);
    this.name = 'TnFrontierError';
    this.rc = rc;
  }
}

function assertPositiveInt(name: string, val: number): void {
  if (!Number.isInteger(val) || val < 1 || val > 0x7fffffff) {
    throw new TnFrontierError(`${name} (${val}) must be a positive integer <= 0x7fffffff`, -1);
  }
}

function assertMaxBytes(name: string, count: number, elemBytes: number): number {
  if (!Number.isSafeInteger(count) || count < 0 || count > Math.floor(0x7fffffff / elemBytes)) {
    throw new TnFrontierError(
      `${name} allocation (${count} * ${elemBytes} bytes) exceeds 32-bit WASM limit`,
      -1
    );
  }
  return count * elemBytes;
}

export interface TnContractionStep {
  a: number;
  b: number;
  stepFlops: number;
  resultElements: number;
}

export interface TnContractionPlan {
  numSteps: number;
  steps: TnContractionStep[];
  slicedIndices: number[];
  sliceFactor: number;
  totalFlops: number;
  naiveLinearFlops: number;
  peakElements: number;
  peakBytes: number;
}

export async function planContraction(options: {
  indexDims: readonly number[];
  tensors: ReadonlyArray<readonly number[]>;
  outputIndices?: readonly number[];
  memoryLimitBytes?: number;
  seed?: bigint | number;
  loadOptions?: LoadOptions;
}): Promise<TnContractionPlan> {
  const outputIndices = options.outputIndices ?? [];
  assertMaxBytes('indexDims', options.indexDims.length, 4);
  assertMaxBytes('outputIndices', outputIndices.length, 4);
  for (let t = 0; t < options.tensors.length; t++) {
    assertMaxBytes(`tensors[${t}]`, options.tensors[t].length, 4);
  }
  const mod = (await getModule(options.loadOptions)) as WasmAnyModule;
  const hgSize = mod._moonlab_wasm_sizeof_tn_hypergraph();
  const planSize = mod._moonlab_wasm_sizeof_tn_plan();
  let hgPtr = 0;
  let planPtr = 0;
  let dimsPtr = 0;
  let outIdxPtr = 0;
  let metaPtr = 0;
  let planAllocated = false;
  try {
    hgPtr = mallocOrThrow(mod, hgSize);
    planPtr = mallocOrThrow(mod, planSize);
    dimsPtr = options.indexDims.length > 0 ? writeUint32Array(mod, options.indexDims) : 0;
    outIdxPtr = outputIndices.length > 0 ? writeUint32Array(mod, outputIndices) : 0;
    metaPtr = mallocOrThrow(mod, 48);
    mod._moonlab_wasm_tn_hypergraph_init(
      hgPtr,
      options.tensors.length,
      options.indexDims.length,
      dimsPtr,
      outputIndices.length,
      outIdxPtr
    );

    for (let t = 0; t < options.tensors.length; t++) {
      const idxArr = options.tensors[t];
      const tPtr = idxArr.length > 0 ? writeUint32Array(mod, idxArr) : 0;
      try {
        mod._moonlab_wasm_tn_hypergraph_set_tensor(hgPtr, t, idxArr.length, tPtr);
      } finally {
        if (tPtr) mod._free(tPtr);
      }
    }

    const rc = mod._moonlab_tn_plan_contraction(
      hgPtr,
      options.memoryLimitBytes ?? 0,
      BigInt(options.seed ?? 1),
      planPtr
    );
    if (rc !== 0) {
      throw new TnFrontierError(`moonlab_tn_plan_contraction failed (${rc})`, rc);
    }
    planAllocated = true;

    mod._moonlab_wasm_tn_plan_read(
      planPtr,
      metaPtr,
      metaPtr + 4,
      metaPtr + 8,
      metaPtr + 16,
      metaPtr + 24,
      metaPtr + 32,
      metaPtr + 36
    );

    const numSteps = readU32(mod, metaPtr);
    const numSliced = readU32(mod, metaPtr + 4);
    const sliceFactor = readF64(mod, metaPtr + 8);
    const totalFlops = readF64(mod, metaPtr + 16);
    const naiveLinearFlops = readF64(mod, metaPtr + 24);
    const peakElements = readU32(mod, metaPtr + 32);
    const peakBytes = readU32(mod, metaPtr + 36);

    const stepsArrPtr = readU32(mod, planPtr + 4);
    const slicedArrPtr = readU32(mod, planPtr + 12);
    const pairSize = mod._moonlab_wasm_sizeof_tn_pair();

    const steps: TnContractionStep[] = [];
    if (stepsArrPtr && numSteps > 0) {
      for (let i = 0; i < numSteps; i++) {
        const base = stepsArrPtr + i * pairSize;
        steps.push({
          a: readU32(mod, base),
          b: readU32(mod, base + 4),
          stepFlops: readF64(mod, base + 8),
          resultElements: readU32(mod, base + 16),
        });
      }
    }

    const slicedIndices: number[] = [];
    if (slicedArrPtr && numSliced > 0) {
      for (let i = 0; i < numSliced; i++) {
        slicedIndices.push(readU32(mod, slicedArrPtr + i * 4));
      }
    }

    return {
      numSteps,
      steps,
      slicedIndices,
      sliceFactor,
      totalFlops,
      naiveLinearFlops,
      peakElements,
      peakBytes,
    };
  } finally {
    if (planAllocated) mod._moonlab_tn_plan_free(planPtr);
    if (metaPtr) mod._free(metaPtr);
    if (outIdxPtr) mod._free(outIdxPtr);
    if (dimsPtr) mod._free(dimsPtr);
    if (planPtr) mod._free(planPtr);
    if (hgPtr) mod._free(hgPtr);
  }
}

export interface MpdoTruncateResult {
  rhoOut: Float64Array;
  keptRank: number;
  traceNormError: number;
  minEigenvalue: number;
  traceValue: number;
}

export async function mpdoTruncatePositive(
  dim: number,
  krausRank: number,
  mIn: Float64Array | readonly Complex[],
  targetRank: number,
  loadOptions?: LoadOptions
): Promise<MpdoTruncateResult> {
  assertPositiveInt('dim', dim);
  assertPositiveInt('krausRank', krausRank);
  assertPositiveInt('targetRank', targetRank);
  const expectedComplex = dim * krausRank;
  const mBytes = assertMaxBytes('mIn', expectedComplex, 16);
  const rhoBytes = assertMaxBytes('rhoOut', dim * dim, 16);
  if (mIn instanceof Float64Array) {
    if (mIn.length !== expectedComplex * 2) {
      throw new TnFrontierError('mIn Float64Array length mismatch', -1);
    }
  } else if (mIn.length !== expectedComplex) {
    throw new TnFrontierError('mIn Complex[] length mismatch', -1);
  }
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let mPtr = 0;
  let rhoPtr = 0;
  let infoPtr = 0;
  try {
    mPtr = mallocOrThrow(mod, mBytes);
    rhoPtr = mallocOrThrow(mod, rhoBytes);
    const infoSize = mod._moonlab_wasm_sizeof_mpdo_trunc_result();
    infoPtr = mallocOrThrow(mod, infoSize);
    if (mIn instanceof Float64Array) {
      for (let i = 0; i < mIn.length; i++) {
        writeF64(mod, mPtr + i * 8, mIn[i]);
      }
    } else {
      for (let i = 0; i < mIn.length; i++) {
        writeF64(mod, mPtr + i * 16, mIn[i].real);
        writeF64(mod, mPtr + i * 16 + 8, mIn[i].imag);
      }
    }

    const rc = mod._moonlab_mpdo_truncate_positive(
      dim,
      krausRank,
      mPtr,
      targetRank,
      rhoPtr,
      infoPtr
    );
    if (rc !== 0) {
      throw new TnFrontierError(`moonlab_mpdo_truncate_positive failed (${rc})`, rc);
    }

    const rhoOut = new Float64Array(dim * dim * 2);
    const view = dv(mod);
    for (let i = 0; i < rhoOut.length; i++) {
      rhoOut[i] = view.getFloat64(rhoPtr + i * 8, true);
    }

    return {
      rhoOut,
      keptRank: readU32(mod, infoPtr),
      traceNormError: readF64(mod, infoPtr + 8),
      minEigenvalue: readF64(mod, infoPtr + 16),
      traceValue: readF64(mod, infoPtr + 24),
    };
  } finally {
    if (infoPtr) mod._free(infoPtr);
    if (rhoPtr) mod._free(rhoPtr);
    if (mPtr) mod._free(mPtr);
  }
}

interface HandleCleanup {
  ptr: number;
  freeFn: (ptr: number) => void;
}

const tnHandleRegistry = createFinalizerRegistry<HandleCleanup>(({ ptr, freeFn }) => {
  if (ptr) freeFn(ptr);
});

export class Ipeps {
  private ptr: number;
  private mod: WasmAnyModule;
  private disposed = false;

  private constructor(ptr: number, mod: WasmAnyModule) {
    this.ptr = ptr;
    this.mod = mod;
    tnHandleRegistry?.register(
      this,
      { ptr, freeFn: (p) => mod._moonlab_ipeps_free(p) },
      this
    );
  }

  static async create(
    D: number,
    chi: number,
    loadOptions?: LoadOptions
  ): Promise<Ipeps> {
    assertPositiveInt('D', D);
    assertPositiveInt('chi', chi);
    const mod = (await getModule(loadOptions)) as WasmAnyModule;
    const ptr = mod._moonlab_ipeps_create(D, chi);
    if (!ptr) {
      throw new TnFrontierError(`moonlab_ipeps_create(${D}, ${chi}) failed`, -1);
    }
    return new Ipeps(ptr, mod);
  }

  private ensureLive(): void {
    if (this.disposed || !this.ptr) {
      throw new TnFrontierError('Ipeps has been disposed', -1);
    }
  }

  dims(): { D: number; chi: number } {
    this.ensureLive();
    const buf = mallocOrThrow(this.mod, 8);
    try {
      this.mod._moonlab_wasm_ipeps_read(this.ptr, buf, buf + 4);
      return {
        D: readU32(this.mod, buf),
        chi: readU32(this.mod, buf + 4),
      };
    } finally {
      this.mod._free(buf);
    }
  }

  setProduct(theta: number): this {
    this.ensureLive();
    this.mod._moonlab_ipeps_set_product(this.ptr, theta);
    return this;
  }

  simpleUpdateTfim(J: number, h: number, tau: number, steps: number): this {
    this.ensureLive();
    const rc = this.mod._moonlab_ipeps_simple_update_tfim(this.ptr, J, h, tau, steps);
    if (rc !== 0) {
      throw new TnFrontierError(`moonlab_ipeps_simple_update_tfim failed (${rc})`, rc);
    }
    return this;
  }

  ctmrgExpect(
    J: number,
    h: number,
    ctmrgIters: number
  ): { magZ: number; magX: number; energyPerSite: number } {
    this.ensureLive();
    const out = mallocOrThrow(this.mod, 24);
    try {
      const rc = this.mod._moonlab_ipeps_ctmrg_expect(
        this.ptr,
        J,
        h,
        ctmrgIters,
        out,
        out + 8,
        out + 16
      );
      if (rc !== 0) {
        throw new TnFrontierError(`moonlab_ipeps_ctmrg_expect failed (${rc})`, rc);
      }
      return {
        magZ: readF64(this.mod, out),
        magX: readF64(this.mod, out + 8),
        energyPerSite: readF64(this.mod, out + 16),
      };
    } finally {
      this.mod._free(out);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    tnHandleRegistry?.unregister(this);
    if (this.ptr) {
      this.mod._moonlab_ipeps_free(this.ptr);
      this.ptr = 0;
    }
  }

  free(): void {
    this.dispose();
  }
}

export class Qtci {
  private ptr: number;
  private mod: WasmAnyModule;
  private disposed = false;

  private constructor(ptr: number, mod: WasmAnyModule) {
    this.ptr = ptr;
    this.mod = mod;
    tnHandleRegistry?.register(
      this,
      { ptr, freeFn: (p) => mod._moonlab_qtci_free(p) },
      this
    );
  }

  static async build(
    fn: (x: number) => number,
    xMin: number,
    xMax: number,
    numBits: number,
    maxBondDim: number,
    tol: number,
    loadOptions?: LoadOptions
  ): Promise<Qtci> {
    assertPositiveInt('numBits', numBits);
    assertPositiveInt('maxBondDim', maxBondDim);
    const mod = (await getModule(loadOptions)) as WasmAnyModule;
    if (typeof mod.addFunction !== 'function' || typeof mod.removeFunction !== 'function') {
      throw new TnFrontierError('Emscripten addFunction/removeFunction unavailable', -1);
    }
    const cbPtr = mod.addFunction((x: number, _ctx: number) => fn(x), 'ddi');
    try {
      const ptr = mod._moonlab_qtci_build(cbPtr, 0, xMin, xMax, numBits, maxBondDim, tol);
      if (!ptr) {
        throw new TnFrontierError('moonlab_qtci_build failed', -1);
      }
      return new Qtci(ptr, mod);
    } finally {
      mod.removeFunction(cbPtr);
    }
  }

  private ensureLive(): void {
    if (this.disposed || !this.ptr) {
      throw new TnFrontierError('Qtci has been disposed', -1);
    }
  }

  info(): {
    numBits: number;
    xMin: number;
    xMax: number;
    evalCount: number;
    maxPivotErr: number;
    ranks: Uint32Array;
  } {
    this.ensureLive();
    const meta = mallocOrThrow(this.mod, 40);
    const numBitsPtr = meta;
    const xMinPtr = meta + 8;
    const xMaxPtr = meta + 16;
    const evalPtr = meta + 24;
    const errPtr = meta + 32;
    try {
      this.mod._moonlab_wasm_qtci_read(
        this.ptr,
        numBitsPtr,
        xMinPtr,
        xMaxPtr,
        evalPtr,
        errPtr,
        0
      );
      const numBits = readU32(this.mod, numBitsPtr);
      const ranksPtr = mallocOrThrow(this.mod, (numBits + 1) * 4);
      try {
        this.mod._moonlab_wasm_qtci_read(this.ptr, 0, 0, 0, 0, 0, ranksPtr);
        const ranks = new Uint32Array(numBits + 1);
        for (let i = 0; i <= numBits; i++) {
          ranks[i] = readU32(this.mod, ranksPtr + i * 4);
        }
        return {
          numBits,
          xMin: readF64(this.mod, xMinPtr),
          xMax: readF64(this.mod, xMaxPtr),
          evalCount: readU32(this.mod, evalPtr),
          maxPivotErr: readF64(this.mod, errPtr),
          ranks,
        };
      } finally {
        this.mod._free(ranksPtr);
      }
    } finally {
      this.mod._free(meta);
    }
  }

  evalIndex(idx: number | bigint): number {
    this.ensureLive();
    return this.mod._moonlab_qtci_eval_index(this.ptr, BigInt(idx));
  }

  integrate(): number {
    this.ensureLive();
    return this.mod._moonlab_qtci_integrate(this.ptr);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    tnHandleRegistry?.unregister(this);
    if (this.ptr) {
      this.mod._moonlab_qtci_free(this.ptr);
      this.ptr = 0;
    }
  }

  free(): void {
    this.dispose();
  }
}
