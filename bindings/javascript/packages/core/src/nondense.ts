/**
 * K0 Unified Non-Dense & Adaptive State-Vector Substrate (`state_backend.h`)
 */

import type { Complex } from './complex';
import { getModule, type LoadOptions } from './wasm-loader';
import {
  createFinalizerRegistry,
  dv,
  mallocOrThrow,
  readF64,
  readU32,
  readU64,
  writeF64,
  writeUint32Array,
  type WasmAnyModule,
} from './_wasm-helpers';

export enum StateRep {
  DENSE = 0,
  SPARSE = 1,
  SYMMETRY_SECTOR = 2,
  LIMDD = 3,
  COMPRESSED = 4,
  ADAPTIVE = 5,
}

export enum NdStatus {
  OK = 0,
  ERR_INVALID = -1,
  ERR_OOM = -2,
  ERR_QUBIT = -3,
  ERR_SECTOR_VIOLATION = -4,
  ERR_CAPACITY = -5,
  ERR_UNSUPPORTED = -6,
}

export enum NdPauli {
  I = 0,
  X = 1,
  Y = 2,
  Z = 3,
}

export class NonDenseError extends Error {
  readonly rc: number;
  constructor(message: string, rc: number) {
    super(message);
    this.name = 'NonDenseError';
    this.rc = rc;
  }
}

export interface NonDenseConfig {
  pruneThreshold?: number;
  maxNnz?: number;
  renormalizeAfterPrune?: boolean;
  enableDeferredGates?: boolean;
  memoryBudgetBytes?: number;
  maxL2Error?: number;
  compressBits?: 8 | 16;
  densePromoteMaxQubits?: number;
}

export interface NonDenseTelemetry {
  activeRep: StateRep;
  numQubits: number;
  activeEntries: number;
  memoryBytes: number;
  cumulativeL2Error: number;
  migrationsCount: bigint;
  deferredGatesQueued: number;
  particleCount: number;
}

export const BITVEC_BYTES = 128;
const BITVEC_WORDS = 16;
const MASK64 = (BigInt(1) << BigInt(64)) - BigInt(1);

/** Encode a non-negative bigint (up to 1024 bits) into 128-byte little-endian `moonlab_bitvec_t` bytes. */
export function bitvecFromBigInt(value: bigint | number): Uint8Array {
  let v = typeof value === 'bigint' ? value : BigInt(value);
  if (v < BigInt(0)) {
    throw new NonDenseError('bitvec value must be non-negative', NdStatus.ERR_INVALID);
  }
  const buf = new Uint8Array(BITVEC_BYTES);
  const view = new DataView(buf.buffer);
  for (let w = 0; w < BITVEC_WORDS; w++) {
    view.setBigUint64(w * 8, v & MASK64, true);
    v >>= BigInt(64);
  }
  return buf;
}

/** Decode a 128-byte `moonlab_bitvec_t` (16 x uint64 little-endian) into a `bigint`. */
export function bitvecToBigInt(bytes: Uint8Array, offset = 0): bigint {
  if (bytes.byteLength - offset < BITVEC_BYTES) {
    throw new NonDenseError('bitvec buffer shorter than 128 bytes', NdStatus.ERR_INVALID);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset + offset, BITVEC_BYTES);
  let out = BigInt(0);
  for (let w = BITVEC_WORDS - 1; w >= 0; w--) {
    out = (out << BigInt(64)) | view.getBigUint64(w * 8, true);
  }
  return out;
}

function assertFiniteScalar(name: string, val: number): void {
  if (!Number.isFinite(val)) {
    throw new NonDenseError(`${name} must be a finite number, got ${val}`, NdStatus.ERR_INVALID);
  }
}

function assertPositiveInt(name: string, val: number): void {
  if (!Number.isInteger(val) || val < 1 || val > 0x7fffffff) {
    throw new NonDenseError(
      `${name} (${val}) must be a positive integer <= 0x7fffffff`,
      NdStatus.ERR_INVALID
    );
  }
}

function assertNonNegativeInt(name: string, val: number): void {
  if (!Number.isInteger(val) || val < 0 || val > 0x7fffffff) {
    throw new NonDenseError(
      `${name} (${val}) must be a non-negative integer <= 0x7fffffff`,
      NdStatus.ERR_INVALID
    );
  }
}

function assertMaxBytes(name: string, count: number, elemBytes: number): number {
  if (!Number.isSafeInteger(count) || count < 0 || count > Math.floor(0x7fffffff / elemBytes)) {
    throw new NonDenseError(
      `${name} allocation (${count} * ${elemBytes} bytes) exceeds 32-bit WASM limit`,
      NdStatus.ERR_INVALID
    );
  }
  return count * elemBytes;
}

function allocAndWriteBitvec(mod: WasmAnyModule, basis: bigint | number): number {
  const bytes = bitvecFromBigInt(basis);
  const ptr = mallocOrThrow(mod, BITVEC_BYTES);
  mod.HEAPU8.set(bytes, ptr);
  return ptr;
}

function buildNdConfigPtr(mod: WasmAnyModule, cfg?: NonDenseConfig): number {
  if (!cfg) return 0;
  const sz = mod._moonlab_wasm_sizeof_nd_config();
  const ptr = mallocOrThrow(mod, sz);
  mod._moonlab_wasm_nd_config_init(
    ptr,
    cfg.pruneThreshold ?? -1.0,
    cfg.maxNnz ?? 0,
    cfg.renormalizeAfterPrune ? 1 : 0,
    cfg.enableDeferredGates === false ? 0 : 1,
    cfg.memoryBudgetBytes ?? 0,
    cfg.maxL2Error ?? -1.0,
    cfg.compressBits ?? 16,
    cfg.densePromoteMaxQubits ?? 20
  );
  return ptr;
}

interface NdCleanup {
  ptr: number;
  mod: WasmAnyModule;
}

const ndRegistry = createFinalizerRegistry<NdCleanup>(({ ptr, mod }) => {
  if (ptr) mod._moonlab_nd_state_free(ptr);
});

export class NonDenseState {
  private ptr: number;
  private mod: WasmAnyModule;
  private disposed = false;

  private constructor(ptr: number, mod: WasmAnyModule) {
    this.ptr = ptr;
    this.mod = mod;
    ndRegistry?.register(this, { ptr, mod }, this);
  }

  static async create(
    numQubits: number,
    rep: StateRep = StateRep.SPARSE,
    config?: NonDenseConfig,
    loadOptions?: LoadOptions
  ): Promise<NonDenseState> {
    assertPositiveInt('numQubits', numQubits);
    const mod = (await getModule(loadOptions)) as WasmAnyModule;
    let cfgPtr = 0;
    try {
      cfgPtr = buildNdConfigPtr(mod, config);
      const ptr = mod._moonlab_nd_state_create(numQubits, rep, cfgPtr);
      if (!ptr) {
        throw new NonDenseError(
          `Failed to create NonDenseState(numQubits=${numQubits}, rep=${rep})`,
          NdStatus.ERR_INVALID
        );
      }
      return new NonDenseState(ptr, mod);
    } finally {
      if (cfgPtr) mod._free(cfgPtr);
    }
  }

  static async createSector(
    numQubits: number,
    numParticles: number,
    options?: {
      spinConserved?: boolean;
      nUp?: number;
      nDown?: number;
      config?: NonDenseConfig;
      loadOptions?: LoadOptions;
    }
  ): Promise<NonDenseState> {
    assertPositiveInt('numQubits', numQubits);
    assertNonNegativeInt('numParticles', numParticles);
    if (options?.nUp !== undefined) assertNonNegativeInt('nUp', options.nUp);
    if (options?.nDown !== undefined) assertNonNegativeInt('nDown', options.nDown);
    const mod = (await getModule(options?.loadOptions)) as WasmAnyModule;
    let cfgPtr = 0;
    try {
      cfgPtr = buildNdConfigPtr(mod, options?.config);
      const ptr = mod._moonlab_nd_state_create_sector(
        numQubits,
        numParticles,
        options?.spinConserved ? 1 : 0,
        options?.nUp ?? 0,
        options?.nDown ?? 0,
        cfgPtr
      );
      if (!ptr) {
        throw new NonDenseError(
          `Failed to create symmetry-sector state(numQubits=${numQubits}, nParticles=${numParticles})`,
          NdStatus.ERR_SECTOR_VIOLATION
        );
      }
      return new NonDenseState(ptr, mod);
    } finally {
      if (cfgPtr) mod._free(cfgPtr);
    }
  }

  /** @internal */
  get handle(): number {
    this.ensureLive();
    return this.ptr;
  }

  private ensureLive(): void {
    if (this.disposed || !this.ptr) {
      throw new NonDenseError('NonDenseState has been disposed', NdStatus.ERR_INVALID);
    }
  }

  private checkRc(rc: number, op: string): this {
    if (rc !== NdStatus.OK) {
      throw new NonDenseError(`${op} failed with status ${rc}`, rc);
    }
    return this;
  }

  clone(): NonDenseState {
    this.ensureLive();
    const cloned = this.mod._moonlab_nd_state_clone(this.ptr);
    if (!cloned) {
      throw new NonDenseError('moonlab_nd_state_clone failed', NdStatus.ERR_OOM);
    }
    return new NonDenseState(cloned, this.mod);
  }

  setBasis(basis: bigint | number): this {
    this.ensureLive();
    const bvPtr = allocAndWriteBitvec(this.mod, basis);
    try {
      return this.checkRc(this.mod._moonlab_nd_set_basis(this.ptr, bvPtr), 'moonlab_nd_set_basis');
    } finally {
      this.mod._free(bvPtr);
    }
  }

  getAmplitude(basis: bigint | number): Complex {
    this.ensureLive();
    bitvecFromBigInt(basis);
    let bvPtr = 0;
    let outPtr = 0;
    try {
      bvPtr = allocAndWriteBitvec(this.mod, basis);
      outPtr = mallocOrThrow(this.mod, 16);
      this.checkRc(
        this.mod._moonlab_nd_get_amplitude(this.ptr, bvPtr, outPtr),
        'moonlab_nd_get_amplitude'
      );
      return {
        real: readF64(this.mod, outPtr),
        imag: readF64(this.mod, outPtr + 8),
      };
    } finally {
      if (outPtr) this.mod._free(outPtr);
      if (bvPtr) this.mod._free(bvPtr);
    }
  }

  apply1q(q: number, u00: Complex, u01: Complex, u10: Complex, u11: Complex): this {
    this.ensureLive();
    assertFiniteScalar('apply1q(u00.real)', u00.real);
    assertFiniteScalar('apply1q(u00.imag)', u00.imag);
    assertFiniteScalar('apply1q(u01.real)', u01.real);
    assertFiniteScalar('apply1q(u01.imag)', u01.imag);
    assertFiniteScalar('apply1q(u10.real)', u10.real);
    assertFiniteScalar('apply1q(u10.imag)', u10.imag);
    assertFiniteScalar('apply1q(u11.real)', u11.real);
    assertFiniteScalar('apply1q(u11.imag)', u11.imag);
    const rc = this.mod._moonlab_wasm_nd_apply_1q(
      this.ptr,
      q,
      u00.real,
      u00.imag,
      u01.real,
      u01.imag,
      u10.real,
      u10.imag,
      u11.real,
      u11.imag
    );
    return this.checkRc(rc, 'moonlab_nd_apply_1q');
  }

  apply2q(q0: number, q1: number, u4: Complex[] | Float64Array): this {
    this.ensureLive();
    if (u4 instanceof Float64Array) {
      if (u4.length !== 32) {
        throw new NonDenseError('u4 Float64Array must have length 32', NdStatus.ERR_INVALID);
      }
    } else if (u4.length !== 16) {
      throw new NonDenseError('u4 Complex[] must have length 16', NdStatus.ERR_INVALID);
    }
    let u4Ptr = 0;
    try {
      u4Ptr = mallocOrThrow(this.mod, 16 * 16);
      if (u4 instanceof Float64Array) {
        for (let i = 0; i < 32; i++) {
          writeF64(this.mod, u4Ptr + i * 8, u4[i]);
        }
      } else {
        for (let i = 0; i < 16; i++) {
          writeF64(this.mod, u4Ptr + i * 16, u4[i].real);
          writeF64(this.mod, u4Ptr + i * 16 + 8, u4[i].imag);
        }
      }
      return this.checkRc(
        this.mod._moonlab_nd_apply_2q(this.ptr, q0, q1, u4Ptr),
        'moonlab_nd_apply_2q'
      );
    } finally {
      if (u4Ptr) this.mod._free(u4Ptr);
    }
  }

  applyX(q: number): this {
    this.ensureLive();
    return this.checkRc(this.mod._moonlab_nd_apply_x(this.ptr, q), 'moonlab_nd_apply_x');
  }
  applyY(q: number): this {
    this.ensureLive();
    return this.checkRc(this.mod._moonlab_nd_apply_y(this.ptr, q), 'moonlab_nd_apply_y');
  }
  applyZ(q: number): this {
    this.ensureLive();
    return this.checkRc(this.mod._moonlab_nd_apply_z(this.ptr, q), 'moonlab_nd_apply_z');
  }
  applyH(q: number): this {
    this.ensureLive();
    return this.checkRc(this.mod._moonlab_nd_apply_h(this.ptr, q), 'moonlab_nd_apply_h');
  }
  applyS(q: number): this {
    this.ensureLive();
    return this.checkRc(this.mod._moonlab_nd_apply_s(this.ptr, q), 'moonlab_nd_apply_s');
  }
  applyT(q: number): this {
    this.ensureLive();
    return this.checkRc(this.mod._moonlab_nd_apply_t(this.ptr, q), 'moonlab_nd_apply_t');
  }
  applyRx(q: number, theta: number): this {
    this.ensureLive();
    assertFiniteScalar('applyRx(theta)', theta);
    return this.checkRc(this.mod._moonlab_nd_apply_rx(this.ptr, q, theta), 'moonlab_nd_apply_rx');
  }
  applyRy(q: number, theta: number): this {
    this.ensureLive();
    assertFiniteScalar('applyRy(theta)', theta);
    return this.checkRc(this.mod._moonlab_nd_apply_ry(this.ptr, q, theta), 'moonlab_nd_apply_ry');
  }
  applyRz(q: number, theta: number): this {
    this.ensureLive();
    assertFiniteScalar('applyRz(theta)', theta);
    return this.checkRc(this.mod._moonlab_nd_apply_rz(this.ptr, q, theta), 'moonlab_nd_apply_rz');
  }
  applyCnot(ctrl: number, target: number): this {
    this.ensureLive();
    return this.checkRc(
      this.mod._moonlab_nd_apply_cnot(this.ptr, ctrl, target),
      'moonlab_nd_apply_cnot'
    );
  }
  applyCz(q0: number, q1: number): this {
    this.ensureLive();
    return this.checkRc(this.mod._moonlab_nd_apply_cz(this.ptr, q0, q1), 'moonlab_nd_apply_cz');
  }
  applySwap(q0: number, q1: number): this {
    this.ensureLive();
    return this.checkRc(
      this.mod._moonlab_nd_apply_swap(this.ptr, q0, q1),
      'moonlab_nd_apply_swap'
    );
  }
  applyGivens(q0: number, q1: number, theta: number): this {
    this.ensureLive();
    assertFiniteScalar('applyGivens(theta)', theta);
    return this.checkRc(
      this.mod._moonlab_nd_apply_givens(this.ptr, q0, q1, theta),
      'moonlab_nd_apply_givens'
    );
  }
  applyMcx(ctrls: readonly number[], target: number): this {
    this.ensureLive();
    const ctrlsPtr = writeUint32Array(this.mod, ctrls);
    try {
      return this.checkRc(
        this.mod._moonlab_nd_apply_mcx(this.ptr, ctrlsPtr, ctrls.length, target),
        'moonlab_nd_apply_mcx'
      );
    } finally {
      this.mod._free(ctrlsPtr);
    }
  }

  flush(): this {
    this.ensureLive();
    return this.checkRc(this.mod._moonlab_nd_flush(this.ptr), 'moonlab_nd_flush');
  }

  expectationPauli(terms: ReadonlyArray<{ qubit: number; pauli: NdPauli }>): number {
    this.ensureLive();
    assertMaxBytes('terms', terms.length, 4);
    let opsPtr = 0;
    let qubitsPtr = 0;
    let outPtr = 0;
    try {
      opsPtr = writeUint32Array(
        this.mod,
        terms.map((t) => t.pauli)
      );
      qubitsPtr = writeUint32Array(
        this.mod,
        terms.map((t) => t.qubit)
      );
      outPtr = mallocOrThrow(this.mod, 8);
      this.checkRc(
        this.mod._moonlab_nd_expectation_pauli(this.ptr, opsPtr, qubitsPtr, terms.length, outPtr),
        'moonlab_nd_expectation_pauli'
      );
      return readF64(this.mod, outPtr);
    } finally {
      if (outPtr) this.mod._free(outPtr);
      if (qubitsPtr) this.mod._free(qubitsPtr);
      if (opsPtr) this.mod._free(opsPtr);
    }
  }

  normSq(): number {
    this.ensureLive();
    const outPtr = mallocOrThrow(this.mod, 8);
    try {
      this.checkRc(this.mod._moonlab_nd_norm_sq(this.ptr, outPtr), 'moonlab_nd_norm_sq');
      return readF64(this.mod, outPtr);
    } finally {
      this.mod._free(outPtr);
    }
  }

  innerProduct(other: NonDenseState): Complex {
    this.ensureLive();
    other.ensureLive();
    const outPtr = mallocOrThrow(this.mod, 16);
    try {
      this.checkRc(
        this.mod._moonlab_nd_inner_product(this.ptr, other.ptr, outPtr),
        'moonlab_nd_inner_product'
      );
      return {
        real: readF64(this.mod, outPtr),
        imag: readF64(this.mod, outPtr + 8),
      };
    } finally {
      this.mod._free(outPtr);
    }
  }

  sample(numShots: number, seed: bigint | number = BigInt(1)): bigint[] {
    this.ensureLive();
    const maxShots = Math.floor(0x7fffffff / BITVEC_BYTES);
    if (!Number.isInteger(numShots) || numShots < 0 || numShots > maxShots) {
      throw new NonDenseError(
        `numShots (${numShots}) must be a non-negative integer <= ${maxShots}`,
        NdStatus.ERR_INVALID
      );
    }
    if (numShots === 0) return [];
    let outPtr = 0;
    try {
      outPtr = mallocOrThrow(this.mod, numShots * BITVEC_BYTES);
      this.checkRc(
        this.mod._moonlab_nd_sample(this.ptr, numShots, BigInt(seed), outPtr),
        'moonlab_nd_sample'
      );
      const heapView = dv(this.mod);
      const results: bigint[] = [];
      for (let s = 0; s < numShots; s++) {
        const base = outPtr + s * BITVEC_BYTES;
        let acc = BigInt(0);
        for (let w = BITVEC_WORDS - 1; w >= 0; w--) {
          acc = (acc << BigInt(64)) | heapView.getBigUint64(base + w * 8, true);
        }
        results.push(acc);
      }
      return results;
    } finally {
      if (outPtr) this.mod._free(outPtr);
    }
  }

  convert(targetRep: StateRep): this {
    this.ensureLive();
    return this.checkRc(
      this.mod._moonlab_nd_convert(this.ptr, targetRep),
      'moonlab_nd_convert'
    );
  }

  telemetry(): NonDenseTelemetry {
    this.ensureLive();
    const buf = mallocOrThrow(this.mod, 48);
    try {
      const repPtr = buf;
      const nqPtr = buf + 4;
      const entriesPtr = buf + 8;
      const memPtr = buf + 12;
      const l2Ptr = buf + 16;
      const migPtr = buf + 24;
      const defPtr = buf + 32;
      const partPtr = buf + 36;
      this.checkRc(
        this.mod._moonlab_wasm_nd_telemetry_read(
          this.ptr,
          repPtr,
          nqPtr,
          entriesPtr,
          memPtr,
          l2Ptr,
          migPtr,
          defPtr,
          partPtr
        ),
        'moonlab_nd_telemetry'
      );
      return {
        activeRep: readU32(this.mod, repPtr) as StateRep,
        numQubits: readU32(this.mod, nqPtr),
        activeEntries: readU32(this.mod, entriesPtr),
        memoryBytes: readU32(this.mod, memPtr),
        cumulativeL2Error: readF64(this.mod, l2Ptr),
        migrationsCount: readU64(this.mod, migPtr),
        deferredGatesQueued: readU32(this.mod, defPtr),
        particleCount: readU32(this.mod, partPtr),
      };
    } finally {
      this.mod._free(buf);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    ndRegistry?.unregister(this);
    if (this.ptr) {
      this.mod._moonlab_nd_state_free(this.ptr);
      this.ptr = 0;
    }
  }

  free(): void {
    this.dispose();
  }
}
