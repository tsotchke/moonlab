/**
 * K4 QEC Frontier: qLDPC Decoders (BP-OSD, BP-LSD, Relay-BP, Erasure, QGT),
 * Magic State Cultivation, Exact/Sparse/Correlated MWPM, and Stim Circuit/DEM.
 * (`qldpc_decoders.h`, `mwpm_decoder.h`, `stim_circuit.h`, `stim_dem.h`)
 */

import { getModule, type LoadOptions } from './wasm-loader';
import {
  createFinalizerRegistry,
  dv,
  mallocOrThrow,
  readBigUint64Array,
  readCString,
  readF64,
  readFloat64Array,
  readI32,
  readU32,
  writeBigUint64Array,
  writeCString,
  writeFloat64Array,
  writeUint32Array,
  writeUint8Array,
  type WasmAnyModule,
} from './_wasm-helpers';

export const MWPM_BOUNDARY = 0xffffffff;

export enum QldpcDecoderKind {
  BP_ONLY = 0,
  BP_OSD_0 = 1,
  BP_OSD_CS = 2,
  BP_LSD = 3,
  RELAY_BP = 4,
  ERASURE_PEEL_GE = 5,
  QGT_GEOMETRIC = 6,
}

export enum MwpmMode {
  DEGENERACY = 0,
  PLAIN = 1,
}

export class QecFrontierError extends Error {
  readonly rc: number;
  constructor(message: string, rc: number) {
    super(message);
    this.name = 'QecFrontierError';
    this.rc = rc;
  }
}

export class StimParseError extends QecFrontierError {
  readonly line: number;
  constructor(message: string, rc: number, line: number) {
    super(message, rc);
    this.name = 'StimParseError';
    this.line = line;
  }
}

function assertPositiveInt(name: string, val: number): void {
  if (!Number.isInteger(val) || val < 1 || val > 0x7fffffff) {
    throw new QecFrontierError(`${name} (${val}) must be a positive integer <= 0x7fffffff`, -1);
  }
}

function assertNonNegativeInt(name: string, val: number): void {
  if (!Number.isInteger(val) || val < 0 || val > 0x7fffffff) {
    throw new QecFrontierError(
      `${name} (${val}) must be a non-negative integer <= 0x7fffffff`,
      -1
    );
  }
}

function assertMaxBytes(name: string, count: number, elemBytes: number): number {
  if (!Number.isSafeInteger(count) || count < 0 || count > Math.floor(0x7fffffff / elemBytes)) {
    throw new QecFrontierError(
      `${name} allocation (${count} * ${elemBytes} bytes) exceeds 32-bit WASM limit`,
      -1
    );
  }
  return count * elemBytes;
}

export interface QldpcDecodeOptions {
  kind?: QldpcDecoderKind;
  maxBpIters?: number;
  minSumScale?: number;
  osdOrder?: number;
  relayLegs?: number;
  qgtGain?: number;
  seed?: bigint | number;
  qgtMetricDiag?: Float64Array | readonly number[];
}

export interface QldpcDecodeResult {
  correction: Uint8Array;
  converged: boolean;
  bpItersUsed: number;
  weight: number;
  logLikelihoodCost: number;
}

export interface CultivationResult {
  codeDistance: number;
  physicalErrorRate: number;
  survivalProbability: number;
  logicalTInfidelity: number;
  qubitCyclesPerTState: number;
  factory15to1QubitCycles: number;
  spacetimeSpeedup: number;
}

export interface MwpmEdge {
  a: number;
  b: number;
  weight?: number;
  observables?: number | bigint;
  prob?: number;
}

export interface CorrelationLink {
  a: number;
  b: number;
  jointP: number;
}

interface HandleCleanup {
  ptr: number;
  freeFn: (ptr: number) => void;
}

const qecRegistry = createFinalizerRegistry<HandleCleanup>(({ ptr, freeFn }) => {
  if (ptr) freeFn(ptr);
});

export class ParityMatrix {
  private ptr: number;
  private mod: WasmAnyModule;
  private disposed = false;

  private constructor(ptr: number, mod: WasmAnyModule) {
    this.ptr = ptr;
    this.mod = mod;
    qecRegistry?.register(
      this,
      { ptr, freeFn: (p) => mod._moonlab_parity_free(p) },
      this
    );
  }

  static async fromDense(
    m: number,
    n: number,
    hDense: Uint8Array | readonly number[],
    loadOptions?: LoadOptions
  ): Promise<ParityMatrix> {
    assertPositiveInt('m', m);
    assertPositiveInt('n', n);
    assertMaxBytes('hDense', m * n, 1);
    if (hDense.length !== m * n) {
      throw new QecFrontierError(`hDense length ${hDense.length} != ${m * n}`, -1);
    }
    const mod = (await getModule(loadOptions)) as WasmAnyModule;
    let hPtr = 0;
    try {
      hPtr = writeUint8Array(mod, hDense);
      const ptr = mod._moonlab_parity_from_dense(m, n, hPtr);
      if (!ptr) throw new QecFrontierError('moonlab_parity_from_dense failed', -1);
      return new ParityMatrix(ptr, mod);
    } finally {
      if (hPtr) mod._free(hPtr);
    }
  }

  static async steane713(loadOptions?: LoadOptions): Promise<ParityMatrix> {
    const mod = (await getModule(loadOptions)) as WasmAnyModule;
    const ptr = mod._moonlab_parity_steane_7_1_3();
    if (!ptr) throw new QecFrontierError('moonlab_parity_steane_7_1_3 failed', -1);
    return new ParityMatrix(ptr, mod);
  }

  static async bivariateBicycle72126(loadOptions?: LoadOptions): Promise<ParityMatrix> {
    const mod = (await getModule(loadOptions)) as WasmAnyModule;
    const ptr = mod._moonlab_parity_bivariate_bicycle_72_12_6();
    if (!ptr) {
      throw new QecFrontierError('moonlab_parity_bivariate_bicycle_72_12_6 failed', -1);
    }
    return new ParityMatrix(ptr, mod);
  }

  private ensureLive(): void {
    if (this.disposed || !this.ptr) {
      throw new QecFrontierError('ParityMatrix has been disposed', -1);
    }
  }

  info(): { numChecks: number; numVars: number; nnz: number } {
    this.ensureLive();
    const buf = mallocOrThrow(this.mod, 12);
    try {
      this.mod._moonlab_wasm_parity_info(this.ptr, buf, buf + 4, buf + 8);
      return {
        numChecks: readU32(this.mod, buf),
        numVars: readU32(this.mod, buf + 4),
        nnz: readU32(this.mod, buf + 8),
      };
    } finally {
      this.mod._free(buf);
    }
  }

  syndrome(errorVec: Uint8Array | readonly number[]): Uint8Array {
    this.ensureLive();
    const { numChecks, numVars } = this.info();
    if (errorVec.length !== numVars) {
      throw new QecFrontierError(
        `errorVec length (${errorVec.length}) != numVars (${numVars})`,
        -1
      );
    }
    let errPtr = 0;
    let synPtr = 0;
    try {
      errPtr = writeUint8Array(modOr(this.mod), errorVec);
      synPtr = mallocOrThrow(this.mod, numChecks);
      const rc = this.mod._moonlab_parity_syndrome(this.ptr, errPtr, synPtr);
      if (rc !== 0) throw new QecFrontierError(`moonlab_parity_syndrome failed (${rc})`, rc);
      return this.mod.HEAPU8.slice(synPtr, synPtr + numChecks);
    } finally {
      if (synPtr) this.mod._free(synPtr);
      if (errPtr) this.mod._free(errPtr);
    }
  }

  decode(
    syndrome: Uint8Array | readonly number[],
    priorProbs: Float64Array | readonly number[],
    options?: QldpcDecodeOptions
  ): QldpcDecodeResult {
    this.ensureLive();
    const { numChecks, numVars } = this.info();
    if (syndrome.length !== numChecks) {
      throw new QecFrontierError(`syndrome length (${syndrome.length}) != ${numChecks}`, -1);
    }
    if (priorProbs.length !== numVars) {
      throw new QecFrontierError(`priorProbs length (${priorProbs.length}) != ${numVars}`, -1);
    }
    if (options?.qgtMetricDiag) {
      assertMaxBytes('qgtMetricDiag', options.qgtMetricDiag.length, 8);
    }

    let synPtr = 0;
    let priorPtr = 0;
    let qgtPtr = 0;
    let corrPtr = 0;
    let outBuf = 0;

    try {
      synPtr = writeUint8Array(this.mod, syndrome);
      priorPtr = writeFloat64Array(this.mod, priorProbs);
      qgtPtr = options?.qgtMetricDiag
        ? writeFloat64Array(this.mod, options.qgtMetricDiag)
        : 0;
      corrPtr = mallocOrThrow(this.mod, numVars);
      outBuf = mallocOrThrow(this.mod, 24);
      const rc = this.mod._moonlab_wasm_qldpc_decode_simple(
        this.ptr,
        synPtr,
        priorPtr,
        qgtPtr,
        options?.kind ?? QldpcDecoderKind.BP_OSD_0,
        options?.maxBpIters ?? 0,
        options?.minSumScale ?? 0.0,
        options?.osdOrder ?? 0,
        options?.relayLegs ?? 0,
        options?.qgtGain ?? 0.0,
        BigInt(options?.seed ?? 1),
        corrPtr,
        outBuf,
        outBuf + 4,
        outBuf + 8,
        outBuf + 16
      );
      if (rc !== 0) throw new QecFrontierError(`moonlab_qldpc_decode failed (${rc})`, rc);
      return {
        correction: this.mod.HEAPU8.slice(corrPtr, corrPtr + numVars),
        converged: readI32(this.mod, outBuf) !== 0,
        bpItersUsed: readU32(this.mod, outBuf + 4),
        weight: readU32(this.mod, outBuf + 8),
        logLikelihoodCost: readF64(this.mod, outBuf + 16),
      };
    } finally {
      if (outBuf) this.mod._free(outBuf);
      if (corrPtr) this.mod._free(corrPtr);
      if (qgtPtr) this.mod._free(qgtPtr);
      if (priorPtr) this.mod._free(priorPtr);
      if (synPtr) this.mod._free(synPtr);
    }
  }

  decodeErasure(
    syndrome: Uint8Array | readonly number[],
    erasureMask: Uint8Array | readonly number[]
  ): QldpcDecodeResult {
    this.ensureLive();
    const { numChecks, numVars } = this.info();
    if (syndrome.length !== numChecks || erasureMask.length !== numVars) {
      throw new QecFrontierError('syndrome/erasureMask dimension mismatch', -1);
    }
    let synPtr = 0;
    let maskPtr = 0;
    let corrPtr = 0;
    let outBuf = 0;
    try {
      synPtr = writeUint8Array(this.mod, syndrome);
      maskPtr = writeUint8Array(this.mod, erasureMask);
      corrPtr = mallocOrThrow(this.mod, numVars);
      outBuf = mallocOrThrow(this.mod, 24);
      const rc = this.mod._moonlab_wasm_qldpc_decode_erasure_simple(
        this.ptr,
        synPtr,
        maskPtr,
        corrPtr,
        outBuf,
        outBuf + 4,
        outBuf + 8,
        outBuf + 16
      );
      if (rc !== 0) {
        throw new QecFrontierError(`moonlab_qldpc_decode_erasure failed (${rc})`, rc);
      }
      return {
        correction: this.mod.HEAPU8.slice(corrPtr, corrPtr + numVars),
        converged: readI32(this.mod, outBuf) !== 0,
        bpItersUsed: readU32(this.mod, outBuf + 4),
        weight: readU32(this.mod, outBuf + 8),
        logLikelihoodCost: readF64(this.mod, outBuf + 16),
      };
    } finally {
      if (outBuf) this.mod._free(outBuf);
      if (corrPtr) this.mod._free(corrPtr);
      if (maskPtr) this.mod._free(maskPtr);
      if (synPtr) this.mod._free(synPtr);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    qecRegistry?.unregister(this);
    if (this.ptr) {
      this.mod._moonlab_parity_free(this.ptr);
      this.ptr = 0;
    }
  }

  free(): void {
    this.dispose();
  }
}

function modOr(m: WasmAnyModule): WasmAnyModule {
  return m;
}

export async function magicStateCultivationEstimate(
  dCultivate: number,
  physicalP: number,
  mcTrials: number,
  seed: bigint | number = BigInt(1),
  loadOptions?: LoadOptions
): Promise<CultivationResult> {
  assertPositiveInt('dCultivate', dCultivate);
  assertPositiveInt('mcTrials', mcTrials);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const sz = mod._moonlab_wasm_sizeof_cultivation_result();
  const ptr = mallocOrThrow(mod, sz);
  try {
    const rc = mod._moonlab_magic_state_cultivation_estimate(
      dCultivate,
      physicalP,
      mcTrials,
      BigInt(seed),
      ptr
    );
    if (rc !== 0) {
      throw new QecFrontierError(
        `moonlab_magic_state_cultivation_estimate failed (${rc})`,
        rc
      );
    }
    return {
      codeDistance: readU32(mod, ptr),
      physicalErrorRate: readF64(mod, ptr + 8),
      survivalProbability: readF64(mod, ptr + 16),
      logicalTInfidelity: readF64(mod, ptr + 24),
      qubitCyclesPerTState: readF64(mod, ptr + 32),
      factory15to1QubitCycles: readF64(mod, ptr + 40),
      spacetimeSpeedup: readF64(mod, ptr + 48),
    };
  } finally {
    mod._free(ptr);
  }
}

export class MwpmDecoder {
  private ptr: number;
  private mod: WasmAnyModule;
  readonly numDetectors: number;
  readonly numObservables: number;
  private disposed = false;

  private constructor(
    ptr: number,
    mod: WasmAnyModule,
    numDetectors: number,
    numObservables: number
  ) {
    this.ptr = ptr;
    this.mod = mod;
    this.numDetectors = numDetectors;
    this.numObservables = numObservables;
    qecRegistry?.register(
      this,
      { ptr, freeFn: (p) => mod._moonlab_mwpm_decoder_free(p) },
      this
    );
  }

  private static async createInternal(
    fnName: string,
    numDetectors: number,
    numObservables: number,
    edges: readonly MwpmEdge[],
    correlations?: readonly CorrelationLink[],
    loadOptions?: LoadOptions
  ): Promise<MwpmDecoder> {
    assertNonNegativeInt('numDetectors', numDetectors);
    assertNonNegativeInt('numObservables', numObservables);
    assertMaxBytes('edges', edges.length, 8);
    if (correlations !== undefined) {
      assertMaxBytes('correlations', correlations.length, 8);
    }
    const mod = (await getModule(loadOptions)) as WasmAnyModule;
    const n = edges.length;
    const hasWeights = edges.some((e) => e.weight !== undefined);
    let aPtr = 0;
    let bPtr = 0;
    let wPtr = 0;
    let obsPtr = 0;
    let pPtr = 0;
    let caPtr = 0;
    let cbPtr = 0;
    let cpPtr = 0;
    try {
      aPtr = writeUint32Array(mod, edges.map((e) => e.a >>> 0));
      bPtr = writeUint32Array(mod, edges.map((e) => e.b >>> 0));
      wPtr = hasWeights
        ? writeFloat64Array(mod, edges.map((e) => e.weight ?? 1.0))
        : 0;
      obsPtr = writeBigUint64Array(mod, edges.map((e) => BigInt(e.observables ?? 0)));
      let ptr = 0;
      if (correlations !== undefined) {
        pPtr = writeFloat64Array(mod, edges.map((e) => e.prob ?? 0.01));
        caPtr = correlations.length > 0 ? writeUint32Array(mod, correlations.map((c) => c.a)) : 0;
        cbPtr = correlations.length > 0 ? writeUint32Array(mod, correlations.map((c) => c.b)) : 0;
        cpPtr =
          correlations.length > 0
            ? writeFloat64Array(mod, correlations.map((c) => c.jointP))
            : 0;
        ptr = mod[fnName](
          numDetectors,
          numObservables,
          aPtr,
          bPtr,
          wPtr,
          obsPtr,
          n,
          pPtr,
          caPtr,
          cbPtr,
          cpPtr,
          correlations.length
        );
      } else {
        ptr = mod[fnName](numDetectors, numObservables, aPtr, bPtr, wPtr, obsPtr, n);
      }
      if (!ptr) throw new QecFrontierError(`${fnName} returned NULL`, -1);
      return new MwpmDecoder(ptr, mod, numDetectors, numObservables);
    } finally {
      if (cpPtr) mod._free(cpPtr);
      if (cbPtr) mod._free(cbPtr);
      if (caPtr) mod._free(caPtr);
      if (pPtr) mod._free(pPtr);
      if (obsPtr) mod._free(obsPtr);
      if (wPtr) mod._free(wPtr);
      if (bPtr) mod._free(bPtr);
      if (aPtr) mod._free(aPtr);
    }
  }

  static create(
    numDetectors: number,
    numObservables: number,
    edges: readonly MwpmEdge[],
    loadOptions?: LoadOptions
  ): Promise<MwpmDecoder> {
    return MwpmDecoder.createInternal(
      '_moonlab_mwpm_decoder_new',
      numDetectors,
      numObservables,
      edges,
      undefined,
      loadOptions
    );
  }

  static createSparse(
    numDetectors: number,
    numObservables: number,
    edges: readonly MwpmEdge[],
    loadOptions?: LoadOptions
  ): Promise<MwpmDecoder> {
    return MwpmDecoder.createInternal(
      '_moonlab_mwpm_decoder_new_sparse',
      numDetectors,
      numObservables,
      edges,
      undefined,
      loadOptions
    );
  }

  static createCorrelated(
    numDetectors: number,
    numObservables: number,
    edges: readonly MwpmEdge[],
    correlations: readonly CorrelationLink[],
    loadOptions?: LoadOptions
  ): Promise<MwpmDecoder> {
    return MwpmDecoder.createInternal(
      '_moonlab_mwpm_decoder_new_correlated',
      numDetectors,
      numObservables,
      edges,
      correlations,
      loadOptions
    );
  }

  static createSparseCorrelated(
    numDetectors: number,
    numObservables: number,
    edges: readonly MwpmEdge[],
    correlations: readonly CorrelationLink[],
    loadOptions?: LoadOptions
  ): Promise<MwpmDecoder> {
    return MwpmDecoder.createInternal(
      '_moonlab_mwpm_decoder_new_sparse_correlated',
      numDetectors,
      numObservables,
      edges,
      correlations,
      loadOptions
    );
  }

  private ensureLive(): void {
    if (this.disposed || !this.ptr) {
      throw new QecFrontierError('MwpmDecoder has been disposed', -1);
    }
  }

  setWeightMode(mode: MwpmMode): this {
    this.ensureLive();
    const rc = this.mod._moonlab_mwpm_decoder_set_weight_mode(this.ptr, mode);
    if (rc !== 0) {
      throw new QecFrontierError(`moonlab_mwpm_decoder_set_weight_mode failed (${rc})`, rc);
    }
    return this;
  }

  weightMode(): MwpmMode {
    this.ensureLive();
    return this.mod._moonlab_mwpm_decoder_weight_mode(this.ptr) as MwpmMode;
  }

  numEdges(): number {
    this.ensureLive();
    return this.mod._moonlab_mwpm_decoder_num_edges(this.ptr);
  }

  decodeBatch(detectors: Uint8Array, numShots: number, numThreads = 1): Uint8Array {
    this.ensureLive();
    assertNonNegativeInt('numShots', numShots);
    assertPositiveInt('numThreads', numThreads);
    const outCount = this.numObservables * numShots;
    assertMaxBytes('obsOut', outCount, 1);
    if (detectors.length !== this.numDetectors * numShots) {
      throw new QecFrontierError(
        `detectors length (${detectors.length}) != ${this.numDetectors * numShots}`,
        -1
      );
    }
    let detPtr = 0;
    let obsPtr = 0;
    try {
      detPtr = writeUint8Array(this.mod, detectors);
      const outLen = Math.max(1, outCount);
      obsPtr = mallocOrThrow(this.mod, outLen);
      const rc = this.mod._moonlab_mwpm_decode_batch(
        this.ptr,
        detPtr,
        numShots,
        numThreads,
        obsPtr
      );
      if (rc < 0) throw new QecFrontierError(`moonlab_mwpm_decode_batch failed (${rc})`, rc);
      return this.mod.HEAPU8.slice(obsPtr, obsPtr + outCount);
    } finally {
      if (obsPtr) this.mod._free(obsPtr);
      if (detPtr) this.mod._free(detPtr);
    }
  }

  decodeBatchWeights(
    detectors: Uint8Array,
    numShots: number,
    numThreads = 1
  ): { observables: Uint8Array; weights: Float64Array } {
    this.ensureLive();
    assertNonNegativeInt('numShots', numShots);
    assertPositiveInt('numThreads', numThreads);
    const outCount = this.numObservables * numShots;
    assertMaxBytes('obsOut', outCount, 1);
    assertMaxBytes('weightsOut', numShots, 8);
    if (detectors.length !== this.numDetectors * numShots) {
      throw new QecFrontierError(
        `detectors length (${detectors.length}) != ${this.numDetectors * numShots}`,
        -1
      );
    }
    let detPtr = 0;
    let obsPtr = 0;
    let wPtr = 0;
    try {
      detPtr = writeUint8Array(this.mod, detectors);
      obsPtr = mallocOrThrow(this.mod, Math.max(1, outCount));
      wPtr = mallocOrThrow(this.mod, Math.max(8, numShots * 8));
      const rc = this.mod._moonlab_mwpm_decode_batch_weights(
        this.ptr,
        detPtr,
        numShots,
        numThreads,
        obsPtr,
        wPtr
      );
      if (rc < 0) {
        throw new QecFrontierError(`moonlab_mwpm_decode_batch_weights failed (${rc})`, rc);
      }
      return {
        observables: this.mod.HEAPU8.slice(obsPtr, obsPtr + outCount),
        weights: readFloat64Array(this.mod, wPtr, numShots),
      };
    } finally {
      if (wPtr) this.mod._free(wPtr);
      if (obsPtr) this.mod._free(obsPtr);
      if (detPtr) this.mod._free(detPtr);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    qecRegistry?.unregister(this);
    if (this.ptr) {
      this.mod._moonlab_mwpm_decoder_free(this.ptr);
      this.ptr = 0;
    }
  }

  free(): void {
    this.dispose();
  }
}

function readStimError(mod: WasmAnyModule, errPtr: number): {
  code: number;
  line: number;
  message: string;
} {
  return {
    code: readI32(mod, errPtr),
    line: readU32(mod, errPtr + 4),
    message: readCString(mod, errPtr + 8, 256),
  };
}

export class StimCircuit {
  private ptr: number;
  private mod: WasmAnyModule;
  private disposed = false;

  private constructor(ptr: number, mod: WasmAnyModule) {
    this.ptr = ptr;
    this.mod = mod;
    qecRegistry?.register(
      this,
      { ptr, freeFn: (p) => mod._moonlab_stim_circuit_free(p) },
      this
    );
  }

  static async parse(text: string, loadOptions?: LoadOptions): Promise<StimCircuit> {
    const mod = (await getModule(loadOptions)) as WasmAnyModule;
    let textPtr = 0;
    let errPtr = 0;
    try {
      textPtr = writeCString(mod, text);
      const errSize = mod._moonlab_wasm_sizeof_stim_error();
      errPtr = mallocOrThrow(mod, errSize);
      mod.HEAPU8.fill(0, errPtr, errPtr + errSize);
      const ptr = mod._moonlab_stim_circuit_parse(textPtr, errPtr);
      if (!ptr) {
        const e = readStimError(mod, errPtr);
        throw new StimParseError(
          `Stim parse error at line ${e.line}: ${e.message}`,
          e.code,
          e.line
        );
      }
      return new StimCircuit(ptr, mod);
    } finally {
      if (errPtr) mod._free(errPtr);
      if (textPtr) mod._free(textPtr);
    }
  }

  private ensureLive(): void {
    if (this.disposed || !this.ptr) {
      throw new QecFrontierError('StimCircuit has been disposed', -1);
    }
  }

  toText(flatten = false): string {
    this.ensureLive();
    const txtPtr = this.mod._moonlab_stim_circuit_to_text(this.ptr, flatten ? 1 : 0);
    if (!txtPtr) throw new QecFrontierError('moonlab_stim_circuit_to_text failed', -1);
    try {
      return readCString(this.mod, txtPtr);
    } finally {
      this.mod._moonlab_stim_text_free(txtPtr);
    }
  }

  numQubits(): number {
    this.ensureLive();
    return this.mod._moonlab_stim_circuit_num_qubits(this.ptr);
  }
  numMeasurements(): number {
    this.ensureLive();
    return this.mod._moonlab_stim_circuit_num_measurements(this.ptr);
  }
  numDetectors(): number {
    this.ensureLive();
    return this.mod._moonlab_stim_circuit_num_detectors(this.ptr);
  }
  numObservables(): number {
    this.ensureLive();
    return this.mod._moonlab_stim_circuit_num_observables(this.ptr);
  }
  numTicks(): number {
    this.ensureLive();
    return this.mod._moonlab_stim_circuit_num_ticks(this.ptr);
  }

  qubitCoords(qubit: number): Float64Array {
    this.ensureLive();
    const arity = this.mod._moonlab_stim_circuit_qubit_coords(this.ptr, qubit, 0, 0);
    if (arity <= 0) return new Float64Array(0);
    const outPtr = mallocOrThrow(this.mod, arity * 8);
    try {
      this.mod._moonlab_stim_circuit_qubit_coords(this.ptr, qubit, outPtr, arity);
      return readFloat64Array(this.mod, outPtr, arity);
    } finally {
      this.mod._free(outPtr);
    }
  }

  detectorCoords(detector: number): Float64Array {
    this.ensureLive();
    const arity = this.mod._moonlab_stim_circuit_detector_coords(this.ptr, detector, 0, 0);
    if (arity <= 0) return new Float64Array(0);
    const outPtr = mallocOrThrow(this.mod, arity * 8);
    try {
      this.mod._moonlab_stim_circuit_detector_coords(this.ptr, detector, outPtr, arity);
      return readFloat64Array(this.mod, outPtr, arity);
    } finally {
      this.mod._free(outPtr);
    }
  }

  sampleMeasurements(
    numShots: number,
    seed: bigint | number = BigInt(1),
    numThreads = 1
  ): Uint8Array {
    this.ensureLive();
    assertNonNegativeInt('numShots', numShots);
    assertPositiveInt('numThreads', numThreads);
    const nMeas = this.numMeasurements();
    const totalBytes = assertMaxBytes('measurements', nMeas * numShots, 1);
    const outPtr = mallocOrThrow(this.mod, Math.max(1, totalBytes));
    try {
      const rc = this.mod._moonlab_stim_circuit_sample_measurements(
        this.ptr,
        numShots,
        BigInt(seed),
        numThreads,
        outPtr
      );
      if (rc < 0) {
        throw new QecFrontierError(`stim_circuit_sample_measurements failed (${rc})`, rc);
      }
      return this.mod.HEAPU8.slice(outPtr, outPtr + totalBytes);
    } finally {
      this.mod._free(outPtr);
    }
  }

  sampleDetectors(
    numShots: number,
    seed: bigint | number = BigInt(1),
    numThreads = 1
  ): { detectors: Uint8Array; observables: Uint8Array } {
    this.ensureLive();
    assertNonNegativeInt('numShots', numShots);
    assertPositiveInt('numThreads', numThreads);
    const nDet = this.numDetectors();
    const nObs = this.numObservables();
    const detBytes = assertMaxBytes('detectors', nDet * numShots, 1);
    const obsBytes = assertMaxBytes('observables', nObs * numShots, 1);
    let detPtr = 0;
    let obsPtr = 0;
    try {
      detPtr = mallocOrThrow(this.mod, Math.max(1, detBytes));
      obsPtr = mallocOrThrow(this.mod, Math.max(1, obsBytes));
      const rc = this.mod._moonlab_stim_circuit_sample_detectors(
        this.ptr,
        numShots,
        BigInt(seed),
        numThreads,
        detPtr,
        obsPtr
      );
      if (rc < 0) {
        throw new QecFrontierError(`stim_circuit_sample_detectors failed (${rc})`, rc);
      }
      return {
        detectors: this.mod.HEAPU8.slice(detPtr, detPtr + detBytes),
        observables: this.mod.HEAPU8.slice(obsPtr, obsPtr + obsBytes),
      };
    } finally {
      if (obsPtr) this.mod._free(obsPtr);
      if (detPtr) this.mod._free(detPtr);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    qecRegistry?.unregister(this);
    if (this.ptr) {
      this.mod._moonlab_stim_circuit_free(this.ptr);
      this.ptr = 0;
    }
  }

  free(): void {
    this.dispose();
  }
}

export class DemUfDecoder {
  private ptr: number;
  private mod: WasmAnyModule;
  readonly numDetectors: number;
  readonly numObservables: number;
  private disposed = false;

  /** @internal */
  constructor(
    ptr: number,
    mod: WasmAnyModule,
    numDetectors: number,
    numObservables: number
  ) {
    this.ptr = ptr;
    this.mod = mod;
    this.numDetectors = numDetectors;
    this.numObservables = numObservables;
    qecRegistry?.register(
      this,
      { ptr, freeFn: (p) => mod._moonlab_uf_decoder_free(p) },
      this
    );
  }

  private ensureLive(): void {
    if (this.disposed || !this.ptr) {
      throw new QecFrontierError('DemUfDecoder has been disposed', -1);
    }
  }

  numEdges(): number {
    this.ensureLive();
    return this.mod._moonlab_uf_decoder_num_edges(this.ptr);
  }

  decodeBatch(detectors: Uint8Array, numShots: number, numThreads = 1): Uint8Array {
    this.ensureLive();
    assertNonNegativeInt('numShots', numShots);
    assertPositiveInt('numThreads', numThreads);
    const outCount = this.numObservables * numShots;
    assertMaxBytes('obsOut', outCount, 1);
    if (detectors.length !== this.numDetectors * numShots) {
      throw new QecFrontierError(
        `detectors length (${detectors.length}) != ${this.numDetectors * numShots}`,
        -1
      );
    }
    let detPtr = 0;
    let obsPtr = 0;
    try {
      detPtr = writeUint8Array(this.mod, detectors);
      obsPtr = mallocOrThrow(this.mod, Math.max(1, outCount));
      const rc = this.mod._moonlab_uf_decode_batch(
        this.ptr,
        detPtr,
        numShots,
        numThreads,
        obsPtr
      );
      if (rc < 0) throw new QecFrontierError(`moonlab_uf_decode_batch failed (${rc})`, rc);
      return this.mod.HEAPU8.slice(obsPtr, obsPtr + outCount);
    } finally {
      if (obsPtr) this.mod._free(obsPtr);
      if (detPtr) this.mod._free(detPtr);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    qecRegistry?.unregister(this);
    if (this.ptr) {
      this.mod._moonlab_uf_decoder_free(this.ptr);
      this.ptr = 0;
    }
  }

  free(): void {
    this.dispose();
  }
}

export class StimDem {
  private ptr: number;
  private mod: WasmAnyModule;
  private disposed = false;

  private constructor(ptr: number, mod: WasmAnyModule) {
    this.ptr = ptr;
    this.mod = mod;
    qecRegistry?.register(
      this,
      { ptr, freeFn: (p) => mod._moonlab_dem_free(p) },
      this
    );
  }

  static async parse(text: string, loadOptions?: LoadOptions): Promise<StimDem> {
    const mod = (await getModule(loadOptions)) as WasmAnyModule;
    let textPtr = 0;
    let errPtr = 0;
    try {
      textPtr = writeCString(mod, text);
      const errSize = mod._moonlab_wasm_sizeof_stim_error();
      errPtr = mallocOrThrow(mod, errSize);
      mod.HEAPU8.fill(0, errPtr, errPtr + errSize);
      const ptr = mod._moonlab_dem_parse(textPtr, errPtr);
      if (!ptr) {
        const e = readStimError(mod, errPtr);
        throw new StimParseError(
          `DEM parse error at line ${e.line}: ${e.message}`,
          e.code,
          e.line
        );
      }
      return new StimDem(ptr, mod);
    } finally {
      if (errPtr) mod._free(errPtr);
      if (textPtr) mod._free(textPtr);
    }
  }

  static async textFromEdges(
    numDetectors: number,
    numObservables: number,
    edges: ReadonlyArray<{ a: number; b: number; prob: number; observables?: number | bigint }>,
    correlations: readonly CorrelationLink[] = [],
    loadOptions?: LoadOptions
  ): Promise<string> {
    assertNonNegativeInt('numDetectors', numDetectors);
    assertNonNegativeInt('numObservables', numObservables);
    assertMaxBytes('edges', edges.length, 8);
    assertMaxBytes('correlations', correlations.length, 8);
    const mod = (await getModule(loadOptions)) as WasmAnyModule;
    let aPtr = 0;
    let bPtr = 0;
    let pPtr = 0;
    let obsPtr = 0;
    let caPtr = 0;
    let cbPtr = 0;
    let cpPtr = 0;
    let errPtr = 0;
    try {
      aPtr = writeUint32Array(mod, edges.map((e) => e.a >>> 0));
      bPtr = writeUint32Array(mod, edges.map((e) => e.b >>> 0));
      pPtr = writeFloat64Array(mod, edges.map((e) => e.prob));
      obsPtr = writeBigUint64Array(mod, edges.map((e) => BigInt(e.observables ?? 0)));
      caPtr = correlations.length ? writeUint32Array(mod, correlations.map((c) => c.a)) : 0;
      cbPtr = correlations.length ? writeUint32Array(mod, correlations.map((c) => c.b)) : 0;
      cpPtr = correlations.length
        ? writeFloat64Array(mod, correlations.map((c) => c.jointP))
        : 0;
      const errSize = mod._moonlab_wasm_sizeof_stim_error();
      errPtr = mallocOrThrow(mod, errSize);
      mod.HEAPU8.fill(0, errPtr, errPtr + errSize);
      const txtPtr = mod._moonlab_dem_text_from_edges(
        numDetectors,
        numObservables,
        aPtr,
        bPtr,
        pPtr,
        obsPtr,
        edges.length,
        caPtr,
        cbPtr,
        cpPtr,
        correlations.length,
        errPtr
      );
      if (!txtPtr) {
        const e = readStimError(mod, errPtr);
        throw new StimParseError(e.message || 'moonlab_dem_text_from_edges failed', e.code, e.line);
      }
      try {
        return readCString(mod, txtPtr);
      } finally {
        mod._moonlab_stim_text_free(txtPtr);
      }
    } finally {
      if (errPtr) mod._free(errPtr);
      if (cpPtr) mod._free(cpPtr);
      if (cbPtr) mod._free(cbPtr);
      if (caPtr) mod._free(caPtr);
      if (obsPtr) mod._free(obsPtr);
      if (pPtr) mod._free(pPtr);
      if (bPtr) mod._free(bPtr);
      if (aPtr) mod._free(aPtr);
    }
  }

  private ensureLive(): void {
    if (this.disposed || !this.ptr) {
      throw new QecFrontierError('StimDem has been disposed', -1);
    }
  }

  toText(): string {
    this.ensureLive();
    const txtPtr = this.mod._moonlab_dem_to_text(this.ptr);
    if (!txtPtr) throw new QecFrontierError('moonlab_dem_to_text failed', -1);
    try {
      return readCString(this.mod, txtPtr);
    } finally {
      this.mod._moonlab_stim_text_free(txtPtr);
    }
  }

  numDetectors(): number {
    this.ensureLive();
    return this.mod._moonlab_dem_num_detectors(this.ptr);
  }
  numObservables(): number {
    this.ensureLive();
    return this.mod._moonlab_dem_num_observables(this.ptr);
  }
  numEdges(): number {
    this.ensureLive();
    return this.mod._moonlab_dem_num_edges(this.ptr);
  }
  numCorrelations(): number {
    this.ensureLive();
    return this.mod._moonlab_dem_num_correlations(this.ptr);
  }
  numHyperedges(): number {
    this.ensureLive();
    return this.mod._moonlab_dem_num_hyperedges(this.ptr);
  }
  numDetectorless(): number {
    this.ensureLive();
    return this.mod._moonlab_dem_num_detectorless(this.ptr);
  }

  edges(): Array<{ a: number; b: number; weight: number; observables: bigint; prob: number }> {
    this.ensureLive();
    const n = this.numEdges();
    if (n === 0) return [];
    assertMaxBytes('demEdges', n, 8);
    let aPtr = 0;
    let bPtr = 0;
    let wPtr = 0;
    let obsPtr = 0;
    let pPtr = 0;
    try {
      aPtr = mallocOrThrow(this.mod, n * 4);
      bPtr = mallocOrThrow(this.mod, n * 4);
      wPtr = mallocOrThrow(this.mod, n * 8);
      obsPtr = mallocOrThrow(this.mod, n * 8);
      pPtr = mallocOrThrow(this.mod, n * 8);
      const count = this.mod._moonlab_dem_edges(this.ptr, aPtr, bPtr, wPtr, obsPtr, pPtr, n);
      if (count < 0) throw new QecFrontierError(`moonlab_dem_edges failed (${count})`, count);
      const weights = readFloat64Array(this.mod, wPtr, count);
      const probs = readFloat64Array(this.mod, pPtr, count);
      const obs = readBigUint64Array(this.mod, obsPtr, count);
      const out = [];
      for (let i = 0; i < count; i++) {
        out.push({
          a: readU32(this.mod, aPtr + i * 4),
          b: readU32(this.mod, bPtr + i * 4),
          weight: weights[i],
          observables: obs[i],
          prob: probs[i],
        });
      }
      return out;
    } finally {
      if (pPtr) this.mod._free(pPtr);
      if (obsPtr) this.mod._free(obsPtr);
      if (wPtr) this.mod._free(wPtr);
      if (bPtr) this.mod._free(bPtr);
      if (aPtr) this.mod._free(aPtr);
    }
  }

  correlations(): CorrelationLink[] {
    this.ensureLive();
    const n = this.numCorrelations();
    if (n === 0) return [];
    assertMaxBytes('demCorrelations', n, 8);
    let aPtr = 0;
    let bPtr = 0;
    let pPtr = 0;
    try {
      aPtr = mallocOrThrow(this.mod, n * 4);
      bPtr = mallocOrThrow(this.mod, n * 4);
      pPtr = mallocOrThrow(this.mod, n * 8);
      const count = this.mod._moonlab_dem_correlations(this.ptr, aPtr, bPtr, pPtr, n);
      if (count < 0) {
        throw new QecFrontierError(`moonlab_dem_correlations failed (${count})`, count);
      }
      const probs = readFloat64Array(this.mod, pPtr, count);
      const out: CorrelationLink[] = [];
      for (let i = 0; i < count; i++) {
        out.push({
          a: readU32(this.mod, aPtr + i * 4),
          b: readU32(this.mod, bPtr + i * 4),
          jointP: probs[i],
        });
      }
      return out;
    } finally {
      if (pPtr) this.mod._free(pPtr);
      if (bPtr) this.mod._free(bPtr);
      if (aPtr) this.mod._free(aPtr);
    }
  }

  makeUfDecoder(correlated = false): DemUfDecoder {
    this.ensureLive();
    const ptr = this.mod._moonlab_dem_make_uf_decoder(this.ptr, correlated ? 1 : 0);
    if (!ptr) throw new QecFrontierError('moonlab_dem_make_uf_decoder failed', -1);
    return new DemUfDecoder(ptr, this.mod, this.numDetectors(), this.numObservables());
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    qecRegistry?.unregister(this);
    if (this.ptr) {
      this.mod._moonlab_dem_free(this.ptr);
      this.ptr = 0;
    }
  }

  free(): void {
    this.dispose();
  }
}
