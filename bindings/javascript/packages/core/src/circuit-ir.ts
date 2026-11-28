/**
 * K5 OpenQASM 3 Parser/Emitter, QIR LLVM Emitter, ZX Optimizer, Clifford+T
 * Synthesizer, SABRE Router, QCEC Equivalence Checker, FTQC Resource Estimator
 * & D1 Quantum Cryptanalysis (`circuit_ir.h`)
 */

import type { NonDenseState } from './nondense';
import { getModule, type LoadOptions } from './wasm-loader';
import {
  createFinalizerRegistry,
  mallocOrThrow,
  readCString,
  readF64,
  readI32,
  readU32,
  writeCString,
  writeUint32Array,
  type WasmAnyModule,
} from './_wasm-helpers';

export enum IrOpKind {
  H = 0,
  X = 1,
  Y = 2,
  Z = 3,
  S = 4,
  SDG = 5,
  T = 6,
  TDG = 7,
  RX = 8,
  RY = 9,
  RZ = 10,
  CX = 11,
  CZ = 12,
  SWAP = 13,
  CCX = 14,
  MEASURE = 15,
  RESET = 16,
}

export enum CryptoTarget {
  SHOR_RSA = 0,
  REGEV_RSA = 1,
  SHOR_ECDLP = 2,
  GROVER_AES = 3,
  GROVER_SHA = 4,
  BKZ_CORE_SVP = 5,
}

export class IrError extends Error {
  readonly rc: number;
  constructor(message: string, rc: number) {
    super(message);
    this.name = 'IrError';
    this.rc = rc;
  }
}

function assertPositiveInt(name: string, val: number): void {
  if (!Number.isInteger(val) || val < 1 || val > 0x7fffffff) {
    throw new IrError(`${name} (${val}) must be a positive integer <= 0x7fffffff`, -1);
  }
}

function assertNonNegativeInt(name: string, val: number): void {
  if (!Number.isInteger(val) || val < 0 || val > 0x7fffffff) {
    throw new IrError(`${name} (${val}) must be a non-negative integer <= 0x7fffffff`, -1);
  }
}

function assertMaxBytes(name: string, count: number, elemBytes: number): number {
  if (!Number.isSafeInteger(count) || count < 0 || count > Math.floor(0x7fffffff / elemBytes)) {
    throw new IrError(
      `${name} allocation (${count} * ${elemBytes} bytes) exceeds 32-bit WASM limit`,
      -1
    );
  }
  return count * elemBytes;
}

export interface IrOp {
  kind: IrOpKind;
  qubits: number[];
  angle?: number;
  cbit?: number;
  condCbit?: number;
  condVal?: number;
}

export interface OptStats {
  opsBefore: number;
  opsAfter: number;
  tCountBefore: number;
  tCountAfter: number;
  cancellations: number;
  phaseMerges: number;
}

export interface RzSynthResult {
  tCount: number;
  hCount: number;
  synthesisError: number;
}

export interface SabreResult {
  circuit: IrCircuit;
  swapsInserted: number;
  cxDepthAfter: number;
  addedErrorOverhead: number;
  finalLayout: number[];
}

export interface FtqcResourceEst {
  logicalQubits: number;
  tCount: number;
  toffoliCount: number;
  cliffordCount: number;
  codeDistance: number;
  physQubitsSurface15to1: number;
  physQubitsCultivation: number;
  physQubitsQldpc: number;
  runtimeSecSurface: number;
  runtimeSecCultivation: number;
}

export interface CryptanalysisReport {
  target: CryptoTarget;
  bitSecurityParam: number;
  logicalQubits: number;
  log2TGates: number;
  log2TDepth: number;
  physQubits1e3: number;
  runtimeHours1e3: number;
  postQuantumBits: number;
}

interface IrCleanup {
  ptr: number;
  mod: WasmAnyModule;
}

const irRegistry = createFinalizerRegistry<IrCleanup>(({ ptr, mod }) => {
  if (ptr) mod._moonlab_ir_free(ptr);
});

export class IrCircuit {
  private ptr: number;
  private mod: WasmAnyModule;
  private disposed = false;

  private constructor(ptr: number, mod: WasmAnyModule) {
    this.ptr = ptr;
    this.mod = mod;
    irRegistry?.register(this, { ptr, mod }, this);
  }

  static async create(
    numQubits: number,
    numCbits = 0,
    loadOptions?: LoadOptions
  ): Promise<IrCircuit> {
    assertPositiveInt('numQubits', numQubits);
    assertNonNegativeInt('numCbits', numCbits);
    const mod = (await getModule(loadOptions)) as WasmAnyModule;
    const ptr = mod._moonlab_ir_create(numQubits, numCbits);
    if (!ptr) {
      throw new IrError(`moonlab_ir_create(${numQubits}, ${numCbits}) failed`, -1);
    }
    return new IrCircuit(ptr, mod);
  }

  static async parseQasm3(
    qasmSrc: string,
    loadOptions?: LoadOptions
  ): Promise<IrCircuit> {
    const mod = (await getModule(loadOptions)) as WasmAnyModule;
    const srcPtr = writeCString(mod, qasmSrc);
    try {
      const ptr = mod._moonlab_ir_parse_qasm3(srcPtr);
      if (!ptr) throw new IrError('moonlab_ir_parse_qasm3 failed', -1);
      return new IrCircuit(ptr, mod);
    } finally {
      mod._free(srcPtr);
    }
  }

  private ensureLive(): void {
    if (this.disposed || !this.ptr) {
      throw new IrError('IrCircuit has been disposed', -1);
    }
  }

  info(): { numQubits: number; numCbits: number; numOps: number } {
    this.ensureLive();
    const buf = mallocOrThrow(this.mod, 12);
    try {
      this.mod._moonlab_wasm_ir_circuit_info(this.ptr, buf, buf + 4, buf + 8);
      return {
        numQubits: readU32(this.mod, buf),
        numCbits: readU32(this.mod, buf + 4),
        numOps: readU32(this.mod, buf + 8),
      };
    } finally {
      this.mod._free(buf);
    }
  }

  ops(): IrOp[] {
    return this.readOps();
  }

  readOps(): IrOp[] {
    this.ensureLive();
    const { numOps } = this.info();
    if (numOps === 0) return [];
    const buf = mallocOrThrow(this.mod, 48);
    try {
      const result: IrOp[] = [];
      for (let i = 0; i < numOps; i++) {
        const rc = this.mod._moonlab_wasm_ir_op_read(
          this.ptr,
          i,
          buf,
          buf + 4,
          buf + 8,
          buf + 12,
          buf + 16,
          buf + 24,
          buf + 32,
          buf + 36,
          buf + 40
        );
        if (rc !== 0) throw new IrError(`moonlab_wasm_ir_op_read(${i}) failed`, rc);
        const nq = readU32(this.mod, buf + 16);
        const qubits: number[] = [];
        for (let k = 0; k < Math.min(3, nq); k++) {
          qubits.push(readU32(this.mod, buf + 4 + k * 4));
        }
        result.push({
          kind: readI32(this.mod, buf) as IrOpKind,
          qubits,
          angle: readF64(this.mod, buf + 24),
          cbit: readU32(this.mod, buf + 32),
          condCbit: readI32(this.mod, buf + 36),
          condVal: readI32(this.mod, buf + 40),
        });
      }
      return result;
    } finally {
      this.mod._free(buf);
    }
  }

  clone(): IrCircuit {
    this.ensureLive();
    const ptr = this.mod._moonlab_ir_clone(this.ptr);
    if (!ptr) throw new IrError('moonlab_ir_clone failed', -1);
    return new IrCircuit(ptr, this.mod);
  }

  append(op: IrOp): this {
    this.ensureLive();
    const rc = this.mod._moonlab_wasm_ir_append_op(
      this.ptr,
      op.kind,
      op.qubits[0] ?? 0,
      op.qubits[1] ?? 0,
      op.qubits[2] ?? 0,
      op.qubits.length,
      op.angle ?? 0.0,
      op.cbit ?? 0,
      op.condCbit ?? -1,
      op.condVal ?? 0
    );
    if (rc !== 0) throw new IrError(`moonlab_ir_append failed (${rc})`, rc);
    return this;
  }

  h(q: number): this {
    return this.append({ kind: IrOpKind.H, qubits: [q] });
  }
  x(q: number): this {
    return this.append({ kind: IrOpKind.X, qubits: [q] });
  }
  y(q: number): this {
    return this.append({ kind: IrOpKind.Y, qubits: [q] });
  }
  z(q: number): this {
    return this.append({ kind: IrOpKind.Z, qubits: [q] });
  }
  s(q: number): this {
    return this.append({ kind: IrOpKind.S, qubits: [q] });
  }
  sdg(q: number): this {
    return this.append({ kind: IrOpKind.SDG, qubits: [q] });
  }
  t(q: number): this {
    return this.append({ kind: IrOpKind.T, qubits: [q] });
  }
  tdg(q: number): this {
    return this.append({ kind: IrOpKind.TDG, qubits: [q] });
  }
  rx(q: number, angle: number): this {
    return this.append({ kind: IrOpKind.RX, qubits: [q], angle });
  }
  ry(q: number, angle: number): this {
    return this.append({ kind: IrOpKind.RY, qubits: [q], angle });
  }
  rz(q: number, angle: number): this {
    return this.append({ kind: IrOpKind.RZ, qubits: [q], angle });
  }
  cx(ctrl: number, target: number): this {
    return this.append({ kind: IrOpKind.CX, qubits: [ctrl, target] });
  }
  cz(q0: number, q1: number): this {
    return this.append({ kind: IrOpKind.CZ, qubits: [q0, q1] });
  }
  swap(q0: number, q1: number): this {
    return this.append({ kind: IrOpKind.SWAP, qubits: [q0, q1] });
  }
  ccx(c0: number, c1: number, target: number): this {
    return this.append({ kind: IrOpKind.CCX, qubits: [c0, c1, target] });
  }
  measure(q: number, cbit: number): this {
    return this.append({ kind: IrOpKind.MEASURE, qubits: [q], cbit });
  }
  reset(q: number): this {
    return this.append({ kind: IrOpKind.RESET, qubits: [q] });
  }

  emitQasm3(): string {
    this.ensureLive();
    const ptr = this.mod._moonlab_ir_emit_qasm3(this.ptr);
    if (!ptr) throw new IrError('moonlab_ir_emit_qasm3 failed', -1);
    try {
      return readCString(this.mod, ptr);
    } finally {
      this.mod._free(ptr);
    }
  }

  emitQir(entryName = 'main'): string {
    this.ensureLive();
    const namePtr = writeCString(this.mod, entryName);
    try {
      const ptr = this.mod._moonlab_ir_emit_qir(this.ptr, namePtr);
      if (!ptr) throw new IrError('moonlab_ir_emit_qir failed', -1);
      try {
        return readCString(this.mod, ptr);
      } finally {
        this.mod._free(ptr);
      }
    } finally {
      this.mod._free(namePtr);
    }
  }

  executeK0(state: NonDenseState, seed: bigint | number = BigInt(1)): Uint8Array {
    this.ensureLive();
    const { numCbits } = this.info();
    assertMaxBytes('cbits', numCbits, 1);
    let cbitsPtr = 0;
    try {
      cbitsPtr = mallocOrThrow(this.mod, Math.max(1, numCbits));
      this.mod.HEAPU8.fill(0, cbitsPtr, cbitsPtr + Math.max(1, numCbits));
      const rc = this.mod._moonlab_ir_execute_k0(
        this.ptr,
        state.handle,
        cbitsPtr,
        BigInt(seed)
      );
      if (rc !== 0) throw new IrError(`moonlab_ir_execute_k0 failed (${rc})`, rc);
      return this.mod.HEAPU8.slice(cbitsPtr, cbitsPtr + numCbits);
    } finally {
      if (cbitsPtr) this.mod._free(cbitsPtr);
    }
  }

  optimizeZx(): { circuit: IrCircuit; stats: OptStats } {
    this.ensureLive();
    const sz = this.mod._moonlab_wasm_sizeof_opt_stats();
    const statsPtr = mallocOrThrow(this.mod, sz);
    try {
      const ptr = this.mod._moonlab_ir_optimize_zx(this.ptr, statsPtr);
      if (!ptr) throw new IrError('moonlab_ir_optimize_zx failed', -1);
      const stats: OptStats = {
        opsBefore: readU32(this.mod, statsPtr),
        opsAfter: readU32(this.mod, statsPtr + 4),
        tCountBefore: readU32(this.mod, statsPtr + 8),
        tCountAfter: readU32(this.mod, statsPtr + 12),
        cancellations: readU32(this.mod, statsPtr + 16),
        phaseMerges: readU32(this.mod, statsPtr + 20),
      };
      return { circuit: new IrCircuit(ptr, this.mod), stats };
    } finally {
      this.mod._free(statsPtr);
    }
  }

  synthesizeRzCliffordT(targetQubit: number, theta: number, eps = 1e-6): RzSynthResult {
    this.ensureLive();
    const sz = this.mod._moonlab_wasm_sizeof_rz_synth_result();
    const outPtr = mallocOrThrow(this.mod, sz);
    try {
      const rc = this.mod._moonlab_ir_synthesize_rz_clifford_t(
        theta,
        eps,
        this.ptr,
        targetQubit,
        outPtr
      );
      if (rc !== 0) {
        throw new IrError(`moonlab_ir_synthesize_rz_clifford_t failed (${rc})`, rc);
      }
      return {
        tCount: readU32(this.mod, outPtr),
        hCount: readU32(this.mod, outPtr + 4),
        synthesisError: readF64(this.mod, outPtr + 8),
      };
    } finally {
      this.mod._free(outPtr);
    }
  }

  routeSabre(
    numPhysQubits: number,
    edges: ReadonlyArray<readonly [number, number]>,
    twoQubitErrRate = 0.01
  ): SabreResult {
    this.ensureLive();
    assertPositiveInt('numPhysQubits', numPhysQubits);
    assertMaxBytes('edges', edges.length, 4);
    let uPtr = 0;
    let vPtr = 0;
    let outBuf = 0;
    let layoutPtr = 0;
    try {
      uPtr = writeUint32Array(this.mod, edges.map((e) => e[0]));
      vPtr = writeUint32Array(this.mod, edges.map((e) => e[1]));
      outBuf = mallocOrThrow(this.mod, 16);
      layoutPtr = mallocOrThrow(this.mod, 64 * 4);
      const routedPtr = this.mod._moonlab_wasm_ir_route_sabre_simple(
        this.ptr,
        numPhysQubits,
        uPtr,
        vPtr,
        edges.length,
        twoQubitErrRate,
        outBuf,
        outBuf + 4,
        outBuf + 8,
        layoutPtr
      );
      if (!routedPtr) throw new IrError('moonlab_ir_route_sabre failed', -1);
      const { numQubits } = this.info();
      const layoutLen = Math.min(64, Math.max(numQubits, numPhysQubits));
      const finalLayout: number[] = [];
      for (let i = 0; i < layoutLen; i++) {
        finalLayout.push(readU32(this.mod, layoutPtr + i * 4));
      }
      return {
        circuit: new IrCircuit(routedPtr, this.mod),
        swapsInserted: readU32(this.mod, outBuf),
        cxDepthAfter: readU32(this.mod, outBuf + 4),
        addedErrorOverhead: readF64(this.mod, outBuf + 8),
        finalLayout,
      };
    } finally {
      if (layoutPtr) this.mod._free(layoutPtr);
      if (outBuf) this.mod._free(outBuf);
      if (vPtr) this.mod._free(vPtr);
      if (uPtr) this.mod._free(uPtr);
    }
  }

  checkEquivalence(
    other: IrCircuit,
    options?: { perm?: readonly number[]; tol?: number }
  ): { equivalent: boolean; processFidelity: number } {
    this.ensureLive();
    other.ensureLive();
    if (options?.perm) assertMaxBytes('perm', options.perm.length, 4);
    let permPtr = 0;
    let eqPtr = 0;
    let fidPtr = 0;
    try {
      permPtr = options?.perm ? writeUint32Array(this.mod, options.perm) : 0;
      eqPtr = mallocOrThrow(this.mod, 4);
      fidPtr = mallocOrThrow(this.mod, 8);
      this.mod.HEAPU8[eqPtr] = 0;
      const rc = this.mod._moonlab_ir_check_equivalence(
        this.ptr,
        other.ptr,
        permPtr,
        options?.tol ?? 1e-8,
        eqPtr,
        fidPtr
      );
      if (rc !== 0) {
        throw new IrError(`moonlab_ir_check_equivalence failed (${rc})`, rc);
      }
      return {
        equivalent: this.mod.HEAPU8[eqPtr] !== 0,
        processFidelity: readF64(this.mod, fidPtr),
      };
    } finally {
      if (fidPtr) this.mod._free(fidPtr);
      if (eqPtr) this.mod._free(eqPtr);
      if (permPtr) this.mod._free(permPtr);
    }
  }

  estimateResources(
    physicalErrorRate = 1e-3,
    cycleTimeUs = 1.0,
    targetAlgoErr = 1e-2
  ): FtqcResourceEst {
    this.ensureLive();
    const sz = this.mod._moonlab_wasm_sizeof_ftqc_resource_est();
    const outPtr = mallocOrThrow(this.mod, sz);
    try {
      const rc = this.mod._moonlab_qre_estimate_circuit(
        this.ptr,
        physicalErrorRate,
        cycleTimeUs,
        targetAlgoErr,
        outPtr
      );
      if (rc !== 0) throw new IrError(`moonlab_qre_estimate_circuit failed (${rc})`, rc);
      return {
        logicalQubits: readU32(this.mod, outPtr),
        tCount: readU32(this.mod, outPtr + 4),
        toffoliCount: readU32(this.mod, outPtr + 8),
        cliffordCount: readU32(this.mod, outPtr + 12),
        codeDistance: readU32(this.mod, outPtr + 16),
        physQubitsSurface15to1: readU32(this.mod, outPtr + 20),
        physQubitsCultivation: readU32(this.mod, outPtr + 24),
        physQubitsQldpc: readU32(this.mod, outPtr + 28),
        runtimeSecSurface: readF64(this.mod, outPtr + 32),
        runtimeSecCultivation: readF64(this.mod, outPtr + 40),
      };
    } finally {
      this.mod._free(outPtr);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    irRegistry?.unregister(this);
    if (this.ptr) {
      this.mod._moonlab_ir_free(this.ptr);
      this.ptr = 0;
    }
  }

  free(): void {
    this.dispose();
  }
}

export async function synthesizeRzCliffordT(
  theta: number,
  eps = 1e-6,
  loadOptions?: LoadOptions
): Promise<RzSynthResult> {
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const sz = mod._moonlab_wasm_sizeof_rz_synth_result();
  const outPtr = mallocOrThrow(mod, sz);
  try {
    const rc = mod._moonlab_ir_synthesize_rz_clifford_t(theta, eps, 0, 0, outPtr);
    if (rc !== 0) {
      throw new IrError(`moonlab_ir_synthesize_rz_clifford_t failed (${rc})`, rc);
    }
    return {
      tCount: readU32(mod, outPtr),
      hCount: readU32(mod, outPtr + 4),
      synthesisError: readF64(mod, outPtr + 8),
    };
  } finally {
    mod._free(outPtr);
  }
}

export async function estimateCryptanalysis(
  target: CryptoTarget,
  paramBits: number,
  maxdepthLog2 = 64.0,
  loadOptions?: LoadOptions
): Promise<CryptanalysisReport> {
  assertPositiveInt('paramBits', paramBits);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const sz = mod._moonlab_wasm_sizeof_cryptanalysis_report();
  const outPtr = mallocOrThrow(mod, sz);
  try {
    const rc = mod._moonlab_cryptanalysis_estimate(target, paramBits, maxdepthLog2, outPtr);
    if (rc !== 0) {
      throw new IrError(`moonlab_cryptanalysis_estimate failed (${rc})`, rc);
    }
    return {
      target: readU32(mod, outPtr) as CryptoTarget,
      bitSecurityParam: readU32(mod, outPtr + 4),
      logicalQubits: readU32(mod, outPtr + 8),
      log2TGates: readF64(mod, outPtr + 16),
      log2TDepth: readF64(mod, outPtr + 24),
      physQubits1e3: readF64(mod, outPtr + 32),
      runtimeHours1e3: readF64(mod, outPtr + 40),
      postQuantumBits: readF64(mod, outPtr + 48),
    };
  } finally {
    mod._free(outPtr);
  }
}
