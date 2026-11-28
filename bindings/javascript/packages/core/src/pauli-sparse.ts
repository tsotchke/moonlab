/**
 * K1 Wide Symplectic Sparse Pauli Algebra, Heisenberg SPD, Fermion Maps & Mitigation
 * (`pauli_sparse.h`, `fermion_maps.h`, `primitive_mitigation.h`, `zne.h`)
 */

import type { Complex } from './complex';
import { getModule, type LoadOptions } from './wasm-loader';
import {
  createFinalizerRegistry,
  dv,
  mallocOrThrow,
  readF64,
  readFloat64Array,
  readI32,
  readU32,
  readU64,
  writeF64,
  writeFloat64Array,
  type WasmAnyModule,
} from './_wasm-helpers';

export const PAULI_MAX_QUBITS = 1024;
export const PAULI_WORDS = 16;
export const PAULI_STR_BYTES = 256;

export enum SparsePauliOp {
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

export class PauliSparseError extends Error {
  readonly rc: number;
  constructor(message: string, rc: number) {
    super(message);
    this.name = 'PauliSparseError';
    this.rc = rc;
  }
}

function assertPositiveInt(name: string, val: number): void {
  if (!Number.isInteger(val) || val < 1 || val > 0x7fffffff) {
    throw new PauliSparseError(`${name} (${val}) must be a positive integer <= 0x7fffffff`, -1);
  }
}

function assertNonNegativeInt(name: string, val: number): void {
  if (!Number.isInteger(val) || val < 0 || val > 0x7fffffff) {
    throw new PauliSparseError(
      `${name} (${val}) must be a non-negative integer <= 0x7fffffff`,
      -1
    );
  }
}

function assertMaxBytes(name: string, count: number, elemBytes: number): number {
  if (!Number.isSafeInteger(count) || count < 0 || count > Math.floor(0x7fffffff / elemBytes)) {
    throw new PauliSparseError(
      `${name} allocation (${count} * ${elemBytes} bytes) exceeds 32-bit WASM limit`,
      -1
    );
  }
  return count * elemBytes;
}

export interface SpdConfig {
  maxWeight?: number;
  maxTerms?: number;
  coeffThreshold?: number;
}

/** 1024-qubit symplectic Pauli string (x_q, z_q): (0,0)=I, (1,0)=X, (0,1)=Z, (1,1)=Y. */
export class PauliStr {
  readonly x = new BigUint64Array(PAULI_WORDS);
  readonly z = new BigUint64Array(PAULI_WORDS);

  static identity(): PauliStr {
    return new PauliStr();
  }

  static fromOps(ops: ReadonlyArray<SparsePauliOp>): PauliStr {
    const p = new PauliStr();
    for (let q = 0; q < ops.length; q++) {
      p.set(q, ops[q]);
    }
    return p;
  }

  static fromMap(ops: Record<number, SparsePauliOp>): PauliStr {
    const p = new PauliStr();
    for (const [qStr, op] of Object.entries(ops)) {
      p.set(Number(qStr), op);
    }
    return p;
  }

  static fromBytes(bytes: Uint8Array, offset = 0): PauliStr {
    if (bytes.byteLength - offset < PAULI_STR_BYTES) {
      throw new PauliSparseError('PauliStr buffer shorter than 256 bytes', -1);
    }
    const p = new PauliStr();
    const view = new DataView(bytes.buffer, bytes.byteOffset + offset, PAULI_STR_BYTES);
    for (let i = 0; i < PAULI_WORDS; i++) {
      p.x[i] = view.getBigUint64(i * 8, true);
      p.z[i] = view.getBigUint64(128 + i * 8, true);
    }
    return p;
  }

  set(q: number, op: SparsePauliOp): this {
    if (!Number.isInteger(q) || q < 0 || q >= PAULI_MAX_QUBITS) {
      throw new PauliSparseError(`Qubit ${q} out of [0, ${PAULI_MAX_QUBITS})`, -1);
    }
    const w = q >> 6;
    const bit = BigInt(1) << BigInt(q & 63);
    if (op === SparsePauliOp.X || op === SparsePauliOp.Y) {
      this.x[w] |= bit;
    } else {
      this.x[w] &= ~bit;
    }
    if (op === SparsePauliOp.Z || op === SparsePauliOp.Y) {
      this.z[w] |= bit;
    } else {
      this.z[w] &= ~bit;
    }
    return this;
  }

  get(q: number): SparsePauliOp {
    if (!Number.isInteger(q) || q < 0 || q >= PAULI_MAX_QUBITS) {
      throw new PauliSparseError(`Qubit ${q} out of [0, ${PAULI_MAX_QUBITS})`, -1);
    }
    const w = q >> 6;
    const shift = BigInt(q & 63);
    const xb = Number((this.x[w] >> shift) & BigInt(1));
    const zb = Number((this.z[w] >> shift) & BigInt(1));
    return (xb | (zb << 1)) as SparsePauliOp;
  }

  weight(): number {
    let w = 0;
    for (let i = 0; i < PAULI_WORDS; i++) {
      let combined = this.x[i] | this.z[i];
      while (combined !== BigInt(0)) {
        w += Number(combined & BigInt(1));
        combined >>= BigInt(1);
      }
    }
    return w;
  }

  isDiagonal(): boolean {
    for (let i = 0; i < PAULI_WORDS; i++) {
      if (this.x[i] !== BigInt(0)) return false;
    }
    return true;
  }

  commutes(other: PauliStr): boolean {
    let parity = BigInt(0);
    for (let i = 0; i < PAULI_WORDS; i++) {
      let overlap = (this.x[i] & other.z[i]) ^ (this.z[i] & other.x[i]);
      while (overlap !== BigInt(0)) {
        parity ^= overlap & BigInt(1);
        overlap >>= BigInt(1);
      }
    }
    return parity === BigInt(0);
  }

  toBytes(): Uint8Array {
    const buf = new Uint8Array(PAULI_STR_BYTES);
    const view = new DataView(buf.buffer);
    for (let i = 0; i < PAULI_WORDS; i++) {
      view.setBigUint64(i * 8, this.x[i], true);
      view.setBigUint64(128 + i * 8, this.z[i], true);
    }
    return buf;
  }
}

function allocPauliStr(mod: WasmAnyModule, p: PauliStr): number {
  const ptr = mallocOrThrow(mod, PAULI_STR_BYTES);
  mod.HEAPU8.set(p.toBytes(), ptr);
  return ptr;
}

function allocSpdConfig(mod: WasmAnyModule, cfg?: SpdConfig): number {
  if (!cfg) return 0;
  const sz = mod._moonlab_wasm_sizeof_spd_config();
  const ptr = mallocOrThrow(mod, sz);
  mod._moonlab_spd_config_default(ptr);
  const view = dv(mod);
  if (cfg.maxWeight !== undefined) view.setUint32(ptr, cfg.maxWeight >>> 0, true);
  if (cfg.maxTerms !== undefined) view.setUint32(ptr + 4, cfg.maxTerms >>> 0, true);
  if (cfg.coeffThreshold !== undefined) view.setFloat64(ptr + 8, cfg.coeffThreshold, true);
  return ptr;
}

interface PauliSumCleanup {
  ptr: number;
  mod: WasmAnyModule;
}

const pauliSumRegistry = createFinalizerRegistry<PauliSumCleanup>(({ ptr, mod }) => {
  if (ptr) mod._moonlab_pauli_sum_free(ptr);
});

export class PauliSum {
  private ptr: number;
  private mod: WasmAnyModule;
  private disposed = false;

  /** @internal */
  constructor(ptr: number, mod: WasmAnyModule) {
    this.ptr = ptr;
    this.mod = mod;
    pauliSumRegistry?.register(this, { ptr, mod }, this);
  }

  static async create(
    numQubits: number,
    initialCap = 64,
    loadOptions?: LoadOptions
  ): Promise<PauliSum> {
    assertPositiveInt('numQubits', numQubits);
    assertNonNegativeInt('initialCap', initialCap);
    const mod = (await getModule(loadOptions)) as WasmAnyModule;
    const ptr = mod._moonlab_pauli_sum_create(numQubits, initialCap);
    if (!ptr) {
      throw new PauliSparseError(
        `moonlab_pauli_sum_create(${numQubits}, ${initialCap}) failed`,
        -1
      );
    }
    return new PauliSum(ptr, mod);
  }

  /** @internal */
  get handle(): number {
    this.ensureLive();
    return this.ptr;
  }

  private ensureLive(): void {
    if (this.disposed || !this.ptr) {
      throw new PauliSparseError('PauliSum has been disposed', -1);
    }
  }

  private checkRc(rc: number, op: string): this {
    if (rc !== 0) {
      throw new PauliSparseError(`${op} failed with rc=${rc}`, rc);
    }
    return this;
  }

  clone(): PauliSum {
    this.ensureLive();
    const cloned = this.mod._moonlab_pauli_sum_clone(this.ptr);
    if (!cloned) throw new PauliSparseError('moonlab_pauli_sum_clone failed', -1);
    return new PauliSum(cloned, this.mod);
  }

  info(): { numQubits: number; count: number; truncL1Bound: number } {
    this.ensureLive();
    const buf = mallocOrThrow(this.mod, 16);
    try {
      this.mod._moonlab_wasm_pauli_sum_info(this.ptr, buf, buf + 4, buf + 8);
      return {
        numQubits: readU32(this.mod, buf),
        count: readU32(this.mod, buf + 4),
        truncL1Bound: readF64(this.mod, buf + 8),
      };
    } finally {
      this.mod._free(buf);
    }
  }

  add(p: PauliStr, coeff: Complex): this {
    this.ensureLive();
    const pPtr = allocPauliStr(this.mod, p);
    try {
      return this.checkRc(
        this.mod._moonlab_wasm_pauli_sum_add(this.ptr, pPtr, coeff.real, coeff.imag),
        'moonlab_pauli_sum_add'
      );
    } finally {
      this.mod._free(pPtr);
    }
  }

  get(p: PauliStr): Complex {
    this.ensureLive();
    let pPtr = 0;
    let outPtr = 0;
    try {
      pPtr = allocPauliStr(this.mod, p);
      outPtr = mallocOrThrow(this.mod, 16);
      this.mod._moonlab_wasm_pauli_sum_get(this.ptr, pPtr, outPtr, outPtr + 8);
      return {
        real: readF64(this.mod, outPtr),
        imag: readF64(this.mod, outPtr + 8),
      };
    } finally {
      if (outPtr) this.mod._free(outPtr);
      if (pPtr) this.mod._free(pPtr);
    }
  }

  scale(factor: Complex): this {
    this.ensureLive();
    return this.checkRc(
      this.mod._moonlab_wasm_pauli_sum_scale(this.ptr, factor.real, factor.imag),
      'moonlab_pauli_sum_scale'
    );
  }

  mul(other: PauliSum, dropTol = 1e-12): PauliSum {
    this.ensureLive();
    other.ensureLive();
    const ptr = this.mod._moonlab_pauli_sum_mul(this.ptr, other.ptr, dropTol);
    if (!ptr) throw new PauliSparseError('moonlab_pauli_sum_mul failed', -1);
    return new PauliSum(ptr, this.mod);
  }

  l1Norm(): number {
    this.ensureLive();
    return this.mod._moonlab_pauli_sum_l1_norm(this.ptr);
  }

  exportTerms(maxTerms?: number): Array<{ key: PauliStr; coeff: Complex }> {
    this.ensureLive();
    if (maxTerms !== undefined) assertNonNegativeInt('maxTerms', maxTerms);
    const { count } = this.info();
    const cap = maxTerms ?? count;
    if (cap <= 0) return [];
    const termSize = this.mod._moonlab_wasm_sizeof_pauli_term();
    const bytes = assertMaxBytes('exportTerms', cap, termSize);
    const buf = mallocOrThrow(this.mod, bytes);
    try {
      const written = this.mod._moonlab_pauli_sum_export(this.ptr, buf, cap);
      const terms: Array<{ key: PauliStr; coeff: Complex }> = [];
      for (let i = 0; i < written; i++) {
        const base = buf + i * termSize;
        const key = PauliStr.fromBytes(this.mod.HEAPU8, base);
        const real = readF64(this.mod, base + PAULI_STR_BYTES);
        const imag = readF64(this.mod, base + PAULI_STR_BYTES + 8);
        terms.push({ key, coeff: { real, imag } });
      }
      return terms;
    } finally {
      this.mod._free(buf);
    }
  }

  applyH(q: number): this {
    this.ensureLive();
    return this.checkRc(this.mod._moonlab_spd_apply_h(this.ptr, q), 'moonlab_spd_apply_h');
  }
  applyS(q: number): this {
    this.ensureLive();
    return this.checkRc(this.mod._moonlab_spd_apply_s(this.ptr, q), 'moonlab_spd_apply_s');
  }
  applySdg(q: number): this {
    this.ensureLive();
    return this.checkRc(this.mod._moonlab_spd_apply_sdg(this.ptr, q), 'moonlab_spd_apply_sdg');
  }
  applyCnot(ctrl: number, target: number): this {
    this.ensureLive();
    return this.checkRc(
      this.mod._moonlab_spd_apply_cnot(this.ptr, ctrl, target),
      'moonlab_spd_apply_cnot'
    );
  }
  applyCz(q0: number, q1: number): this {
    this.ensureLive();
    return this.checkRc(
      this.mod._moonlab_spd_apply_cz(this.ptr, q0, q1),
      'moonlab_spd_apply_cz'
    );
  }
  applyPauliRot(generator: PauliStr, theta: number, config?: SpdConfig): this {
    this.ensureLive();
    let gPtr = 0;
    let cPtr = 0;
    try {
      gPtr = allocPauliStr(this.mod, generator);
      cPtr = allocSpdConfig(this.mod, config);
      return this.checkRc(
        this.mod._moonlab_spd_apply_pauli_rot(this.ptr, gPtr, theta, cPtr),
        'moonlab_spd_apply_pauli_rot'
      );
    } finally {
      if (cPtr) this.mod._free(cPtr);
      if (gPtr) this.mod._free(gPtr);
    }
  }
  applyDepolarizing(q: number, p: number): this {
    this.ensureLive();
    return this.checkRc(
      this.mod._moonlab_spd_apply_depolarizing(this.ptr, q, p),
      'moonlab_spd_apply_depolarizing'
    );
  }
  applyDephasing(q: number, p: number): this {
    this.ensureLive();
    return this.checkRc(
      this.mod._moonlab_spd_apply_dephasing(this.ptr, q, p),
      'moonlab_spd_apply_dephasing'
    );
  }
  applyAmplitudeDamping(q: number, gamma: number): this {
    this.ensureLive();
    return this.checkRc(
      this.mod._moonlab_spd_apply_amplitude_damping(this.ptr, q, gamma),
      'moonlab_spd_apply_amplitude_damping'
    );
  }

  expectZero(): number {
    this.ensureLive();
    return this.mod._moonlab_spd_expect_zero(this.ptr);
  }

  temInvertDepolarizing(q: number, p: number): number {
    this.ensureLive();
    const ampPtr = mallocOrThrow(this.mod, 8);
    writeF64(this.mod, ampPtr, 1.0);
    try {
      this.checkRc(
        this.mod._moonlab_tem_invert_depolarizing_spd(this.ptr, q, p, ampPtr),
        'moonlab_tem_invert_depolarizing_spd'
      );
      return readF64(this.mod, ampPtr);
    } finally {
      this.mod._free(ampPtr);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    pauliSumRegistry?.unregister(this);
    if (this.ptr) {
      this.mod._moonlab_pauli_sum_free(this.ptr);
      this.ptr = 0;
    }
  }

  free(): void {
    this.dispose();
  }
}

export async function spdTfim2dQuench(options: {
  rows: number;
  cols: number;
  J: number;
  h: number;
  dt: number;
  trotterSteps: number;
  depolP?: number;
  observable: PauliStr;
  config?: SpdConfig;
  loadOptions?: LoadOptions;
}): Promise<{ expectation: number; truncBound: number; finalTerms: number }> {
  assertPositiveInt('rows', options.rows);
  assertPositiveInt('cols', options.cols);
  assertPositiveInt('trotterSteps', options.trotterSteps);
  if (!Number.isFinite(options.dt) || options.dt <= 0) {
    throw new PauliSparseError(`dt (${options.dt}) must be a positive finite number`, -1);
  }
  const mod = (await getModule(options.loadOptions)) as WasmAnyModule;
  let obsPtr = 0;
  let cfgPtr = 0;
  let outPtr = 0;
  try {
    obsPtr = allocPauliStr(mod, options.observable);
    cfgPtr = allocSpdConfig(mod, options.config);
    outPtr = mallocOrThrow(mod, 24);
    const rc = mod._moonlab_spd_tfim_2d_quench(
      options.rows,
      options.cols,
      options.J,
      options.h,
      options.dt,
      options.trotterSteps,
      options.depolP ?? 0.0,
      obsPtr,
      cfgPtr,
      outPtr,
      outPtr + 8,
      outPtr + 16
    );
    if (rc !== 0) {
      throw new PauliSparseError(`moonlab_spd_tfim_2d_quench failed (${rc})`, rc);
    }
    return {
      expectation: readF64(mod, outPtr),
      truncBound: readF64(mod, outPtr + 8),
      finalTerms: readU32(mod, outPtr + 16),
    };
  } finally {
    if (outPtr) mod._free(outPtr);
    if (cfgPtr) mod._free(cfgPtr);
    if (obsPtr) mod._free(obsPtr);
  }
}

export async function buildFermionHamiltonian(
  numSpinOrbitals: number,
  coreEnergy: number,
  h1: Float64Array | readonly number[],
  h2: Float64Array | readonly number[] | null,
  map: FermionMap = FermionMap.JORDAN_WIGNER,
  dropTol = 1e-12,
  loadOptions?: LoadOptions
): Promise<PauliSum> {
  assertPositiveInt('numSpinOrbitals', numSpinOrbitals);
  const n2 = numSpinOrbitals * numSpinOrbitals;
  assertMaxBytes('h1', n2, 8);
  if (h1.length !== n2) {
    throw new PauliSparseError(
      `h1 length (${h1.length}) must equal numSpinOrbitals^2 (${n2})`,
      -1
    );
  }
  if (h2 !== null) {
    const n4 = n2 * n2;
    assertMaxBytes('h2', n4, 8);
    if (h2.length !== n4) {
      throw new PauliSparseError(
        `h2 length (${h2.length}) must equal numSpinOrbitals^4 (${n4})`,
        -1
      );
    }
  }
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let h1Ptr = 0;
  let h2Ptr = 0;
  try {
    h1Ptr = writeFloat64Array(mod, h1);
    h2Ptr = h2 ? writeFloat64Array(mod, h2) : 0;
    const ptr = mod._moonlab_fermion_build_hamiltonian(
      numSpinOrbitals,
      coreEnergy,
      h1Ptr,
      h2Ptr,
      map,
      dropTol
    );
    if (!ptr) throw new PauliSparseError('moonlab_fermion_build_hamiltonian failed', -1);
    return new PauliSum(ptr, mod);
  } finally {
    if (h2Ptr) mod._free(h2Ptr);
    if (h1Ptr) mod._free(h1Ptr);
  }
}

export async function fermionOperator(
  numSpinOrbitals: number,
  orbitalIdx: number,
  isDag: boolean,
  map: FermionMap = FermionMap.JORDAN_WIGNER,
  loadOptions?: LoadOptions
): Promise<PauliSum> {
  assertPositiveInt('numSpinOrbitals', numSpinOrbitals);
  assertNonNegativeInt('orbitalIdx', orbitalIdx);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mod._moonlab_fermion_operator(
    numSpinOrbitals,
    orbitalIdx,
    isDag ? 1 : 0,
    map
  );
  if (!ptr) throw new PauliSparseError('moonlab_fermion_operator failed', -1);
  return new PauliSum(ptr, mod);
}

export async function taperZ2(
  hamiltonian: PauliSum,
  sectorZEigs?: readonly number[],
  loadOptions?: LoadOptions
): Promise<{ hamiltonian: PauliSum; taperedMask: bigint; numRemoved: number }> {
  if (sectorZEigs) assertMaxBytes('sectorZEigs', sectorZEigs.length, 4);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let eigPtr = 0;
  let outBuf = 0;
  try {
    if (sectorZEigs && sectorZEigs.length > 0) {
      eigPtr = mallocOrThrow(mod, sectorZEigs.length * 4);
      const view = dv(mod);
      for (let i = 0; i < sectorZEigs.length; i++) {
        view.setInt32(eigPtr + i * 4, sectorZEigs[i] | 0, true);
      }
    }
    outBuf = mallocOrThrow(mod, 16);
    const ptr = mod._moonlab_fermion_taper_z2(
      hamiltonian.handle,
      eigPtr,
      outBuf,
      outBuf + 8
    );
    if (!ptr) throw new PauliSparseError('moonlab_fermion_taper_z2 failed', -1);
    return {
      hamiltonian: new PauliSum(ptr, mod),
      taperedMask: readU64(mod, outBuf),
      numRemoved: readU32(mod, outBuf + 8),
    };
  } finally {
    if (outBuf) mod._free(outBuf);
    if (eigPtr) mod._free(eigPtr);
  }
}

export async function eriDoubleFactorize(
  nOrb: number,
  eriChemist: Float64Array | readonly number[],
  tol = 1e-8,
  loadOptions?: LoadOptions
): Promise<{
  nOrb: number;
  rankL: number;
  eigenvalues: Float64Array;
  factors: Float64Array;
  totalInnerRank: number;
  frobeniusError: number;
}> {
  assertPositiveInt('nOrb', nOrb);
  const nOrb2 = nOrb * nOrb;
  assertMaxBytes('nOrb^2', nOrb2, 8);
  const expectedLen = nOrb2 * nOrb2;
  assertMaxBytes('eriChemist', expectedLen, 8);
  if (eriChemist.length !== expectedLen) {
    throw new PauliSparseError(
      `eriChemist length (${eriChemist.length}) must equal nOrb^4 (${expectedLen})`,
      -1
    );
  }
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let eriPtr = 0;
  let dfPtr = 0;
  let metaPtr = 0;
  try {
    eriPtr = writeFloat64Array(mod, eriChemist);
    const dfSize = mod._moonlab_wasm_sizeof_eri_df();
    dfPtr = mallocOrThrow(mod, dfSize);
    mod.HEAPU8.fill(0, dfPtr, dfPtr + dfSize);
    metaPtr = mallocOrThrow(mod, 32);
    const rc = mod._moonlab_eri_double_factorize(nOrb, eriPtr, tol, dfPtr);
    if (rc !== 0) throw new PauliSparseError(`moonlab_eri_double_factorize failed (${rc})`, rc);
    mod._moonlab_wasm_eri_df_read(
      dfPtr,
      metaPtr,
      metaPtr + 4,
      metaPtr + 8,
      metaPtr + 12,
      metaPtr + 16,
      metaPtr + 24
    );
    const outNOrb = readU32(mod, metaPtr);
    const rankL = readU32(mod, metaPtr + 4);
    const eigPtr = readU32(mod, metaPtr + 8);
    const facPtr = readU32(mod, metaPtr + 12);
    const totalInnerRank = readU32(mod, metaPtr + 16);
    const frobeniusError = readF64(mod, metaPtr + 24);
    const eigenvalues = eigPtr ? readFloat64Array(mod, eigPtr, rankL) : new Float64Array(0);
    const factors = facPtr
      ? readFloat64Array(mod, facPtr, rankL * outNOrb * outNOrb)
      : new Float64Array(0);
    return { nOrb: outNOrb, rankL, eigenvalues, factors, totalInnerRank, frobeniusError };
  } finally {
    if (dfPtr) {
      mod._moonlab_eri_df_free(dfPtr);
      mod._free(dfPtr);
    }
    if (metaPtr) mod._free(metaPtr);
    if (eriPtr) mod._free(eriPtr);
  }
}

export async function eriThcCompress(
  nOrb: number,
  eriChemist: Float64Array | readonly number[],
  targetRank: number,
  loadOptions?: LoadOptions
): Promise<{
  nOrb: number;
  rankM: number;
  X: Float64Array;
  Z: Float64Array;
  frobeniusError: number;
}> {
  assertPositiveInt('nOrb', nOrb);
  assertPositiveInt('targetRank', targetRank);
  const nOrb2 = nOrb * nOrb;
  assertMaxBytes('nOrb^2', nOrb2, 8);
  const expectedLen = nOrb2 * nOrb2;
  assertMaxBytes('eriChemist', expectedLen, 8);
  if (eriChemist.length !== expectedLen) {
    throw new PauliSparseError(
      `eriChemist length (${eriChemist.length}) must equal nOrb^4 (${expectedLen})`,
      -1
    );
  }
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let eriPtr = 0;
  let thcPtr = 0;
  let metaPtr = 0;
  try {
    eriPtr = writeFloat64Array(mod, eriChemist);
    const thcSize = mod._moonlab_wasm_sizeof_eri_thc();
    thcPtr = mallocOrThrow(mod, thcSize);
    mod.HEAPU8.fill(0, thcPtr, thcPtr + thcSize);
    metaPtr = mallocOrThrow(mod, 24);
    const rc = mod._moonlab_eri_thc_compress(nOrb, eriPtr, targetRank, thcPtr);
    if (rc !== 0) throw new PauliSparseError(`moonlab_eri_thc_compress failed (${rc})`, rc);
    mod._moonlab_wasm_eri_thc_read(
      thcPtr,
      metaPtr,
      metaPtr + 4,
      metaPtr + 8,
      metaPtr + 12,
      metaPtr + 16
    );
    const outNOrb = readU32(mod, metaPtr);
    const rankM = readU32(mod, metaPtr + 4);
    const xPtr = readU32(mod, metaPtr + 8);
    const zPtr = readU32(mod, metaPtr + 12);
    const frobeniusError = readF64(mod, metaPtr + 16);
    return {
      nOrb: outNOrb,
      rankM,
      X: xPtr ? readFloat64Array(mod, xPtr, outNOrb * rankM) : new Float64Array(0),
      Z: zPtr ? readFloat64Array(mod, zPtr, rankM * rankM) : new Float64Array(0),
      frobeniusError,
    };
  } finally {
    if (thcPtr) {
      mod._moonlab_eri_thc_free(thcPtr);
      mod._free(thcPtr);
    }
    if (metaPtr) mod._free(metaPtr);
    if (eriPtr) mod._free(eriPtr);
  }
}

export async function pecDecomposeDepolarizing1q(
  p: number,
  loadOptions?: LoadOptions
): Promise<{ eta: Float64Array; probs: Float64Array; signs: Int32Array; gamma: number }> {
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const sz = mod._moonlab_wasm_sizeof_pec_1q_qpd();
  const ptr = mallocOrThrow(mod, sz);
  try {
    const rc = mod._moonlab_pec_decompose_depolarizing_1q(p, ptr);
    if (rc !== 0) throw new PauliSparseError(`pec_decompose_depolarizing_1q failed (${rc})`, rc);
    const eta = readFloat64Array(mod, ptr, 4);
    const probs = readFloat64Array(mod, ptr + 32, 4);
    const signs = new Int32Array(4);
    for (let i = 0; i < 4; i++) signs[i] = readI32(mod, ptr + 64 + i * 4);
    const gamma = readF64(mod, ptr + 80);
    return { eta, probs, signs, gamma };
  } finally {
    mod._free(ptr);
  }
}

export async function pecDecomposeDepolarizing2q(
  p: number,
  loadOptions?: LoadOptions
): Promise<{ eta: Float64Array; gamma: number }> {
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let etaPtr = 0;
  let gamPtr = 0;
  try {
    etaPtr = mallocOrThrow(mod, 16 * 8);
    gamPtr = mallocOrThrow(mod, 8);
    const rc = mod._moonlab_pec_decompose_depolarizing_2q(p, etaPtr, gamPtr);
    if (rc !== 0) throw new PauliSparseError(`pec_decompose_depolarizing_2q failed (${rc})`, rc);
    return {
      eta: readFloat64Array(mod, etaPtr, 16),
      gamma: readF64(mod, gamPtr),
    };
  } finally {
    if (gamPtr) mod._free(gamPtr);
    if (etaPtr) mod._free(etaPtr);
  }
}

export async function pecCircuitOverhead(
  gateGammas: Float64Array | readonly number[],
  loadOptions?: LoadOptions
): Promise<number> {
  assertMaxBytes('gateGammas', gateGammas.length, 8);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = writeFloat64Array(mod, gateGammas);
  try {
    return mod._moonlab_pec_circuit_overhead(ptr, gateGammas.length);
  } finally {
    mod._free(ptr);
  }
}

export async function zneRichardson(
  lambdas: Float64Array | readonly number[],
  values: Float64Array | readonly number[],
  loadOptions?: LoadOptions
): Promise<{ extrapolated: number; varFactor: number }> {
  if (lambdas.length !== values.length) {
    throw new PauliSparseError('lambdas and values must have the same length', -1);
  }
  assertMaxBytes('lambdas', lambdas.length, 8);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let lPtr = 0;
  let vPtr = 0;
  let outPtr = 0;
  try {
    lPtr = writeFloat64Array(mod, lambdas);
    vPtr = writeFloat64Array(mod, values);
    outPtr = mallocOrThrow(mod, 16);
    const rc = mod._moonlab_zne_richardson(lPtr, vPtr, lambdas.length, outPtr, outPtr + 8);
    if (rc !== 0) throw new PauliSparseError(`moonlab_zne_richardson failed (${rc})`, rc);
    return {
      extrapolated: readF64(mod, outPtr),
      varFactor: readF64(mod, outPtr + 8),
    };
  } finally {
    if (outPtr) mod._free(outPtr);
    if (vPtr) mod._free(vPtr);
    if (lPtr) mod._free(lPtr);
  }
}

export async function zneExponential(
  lambdas: Float64Array | readonly number[],
  values: Float64Array | readonly number[],
  loadOptions?: LoadOptions
): Promise<number> {
  if (lambdas.length !== values.length) {
    throw new PauliSparseError('lambdas and values must have the same length', -1);
  }
  assertMaxBytes('lambdas', lambdas.length, 8);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let lPtr = 0;
  let vPtr = 0;
  let outPtr = 0;
  try {
    lPtr = writeFloat64Array(mod, lambdas);
    vPtr = writeFloat64Array(mod, values);
    outPtr = mallocOrThrow(mod, 8);
    const rc = mod._moonlab_zne_exponential(lPtr, vPtr, lambdas.length, outPtr);
    if (rc !== 0) throw new PauliSparseError(`moonlab_zne_exponential failed (${rc})`, rc);
    return readF64(mod, outPtr);
  } finally {
    if (outPtr) mod._free(outPtr);
    if (vPtr) mod._free(vPtr);
    if (lPtr) mod._free(lPtr);
  }
}

export async function peaAmplifiedRate(
  baseDepolP: number,
  lambda: number,
  loadOptions?: LoadOptions
): Promise<number> {
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  return mod._moonlab_pea_amplified_rate(baseDepolP, lambda);
}

export async function zneExtrapolate(
  scales: Float64Array | readonly number[],
  expectations: Float64Array | readonly number[],
  method: ZneMethod = ZneMethod.RICHARDSON,
  loadOptions?: LoadOptions
): Promise<{ extrapolated: number; stderr: number }> {
  if (scales.length !== expectations.length) {
    throw new PauliSparseError('scales and expectations must have the same length', -1);
  }
  assertMaxBytes('scales', scales.length, 8);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let sPtr = 0;
  let ePtr = 0;
  let errPtr = 0;
  try {
    sPtr = writeFloat64Array(mod, scales);
    ePtr = writeFloat64Array(mod, expectations);
    errPtr = mallocOrThrow(mod, 8);
    writeF64(mod, errPtr, 0);
    const extrapolated = mod._zne_extrapolate(sPtr, ePtr, scales.length, method, errPtr);
    const stderr = readF64(mod, errPtr);
    if (stderr < 0) throw new PauliSparseError(`zne_extrapolate error (${stderr})`, -1);
    return { extrapolated, stderr };
  } finally {
    if (errPtr) mod._free(errPtr);
    if (ePtr) mod._free(ePtr);
    if (sPtr) mod._free(sPtr);
  }
}

export async function zneMitigate(
  scales: Float64Array | readonly number[],
  method: ZneMethod,
  fn: (lambda: number) => number,
  loadOptions?: LoadOptions
): Promise<{ extrapolated: number; stderr: number }> {
  assertMaxBytes('scales', scales.length, 8);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  if (typeof mod.addFunction !== 'function' || typeof mod.removeFunction !== 'function') {
    throw new PauliSparseError('Emscripten addFunction/removeFunction unavailable', -1);
  }
  let sPtr = 0;
  let errPtr = 0;
  let cbPtr = 0;
  try {
    sPtr = writeFloat64Array(mod, scales);
    errPtr = mallocOrThrow(mod, 8);
    writeF64(mod, errPtr, 0);
    cbPtr = mod.addFunction((lambda: number, _user: number) => fn(lambda), 'ddi');
    const extrapolated = mod._zne_mitigate(cbPtr, 0, sPtr, scales.length, method, errPtr);
    const stderr = readF64(mod, errPtr);
    if (stderr < 0) throw new PauliSparseError(`zne_mitigate error (${stderr})`, -1);
    return { extrapolated, stderr };
  } finally {
    if (cbPtr) mod.removeFunction(cbPtr);
    if (errPtr) mod._free(errPtr);
    if (sPtr) mod._free(sPtr);
  }
}
