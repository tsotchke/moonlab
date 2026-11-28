/**
 * K3 Unified Open-System Dynamics, Pulse Optimal Control & Quantum Metrology
 * (`open_systems.h`)
 */

import type { Complex } from './complex';
import { getModule, type LoadOptions } from './wasm-loader';
import {
  dv,
  mallocOrThrow,
  readF64,
  readFloat64Array,
  readU32,
  writeF64,
  writeFloat64Array,
  writeU32,
  type WasmAnyModule,
} from './_wasm-helpers';

export class OpenSystemsError extends Error {
  readonly rc: number;
  constructor(message: string, rc: number) {
    super(message);
    this.name = 'OpenSystemsError';
    this.rc = rc;
  }
}

export type ComplexBufferInput = Float64Array | readonly Complex[] | readonly number[];

function allocComplexBuffer(
  mod: WasmAnyModule,
  data: ComplexBufferInput,
  expectedComplexCount: number
): number {
  const ptr = mallocOrThrow(mod, Math.max(1, expectedComplexCount) * 16);
  if (data instanceof Float64Array) {
    if (data.length !== expectedComplexCount * 2) {
      mod._free(ptr);
      throw new OpenSystemsError(
        `Expected ${expectedComplexCount * 2} floats, got ${data.length}`,
        -1
      );
    }
    for (let i = 0; i < data.length; i++) {
      writeF64(mod, ptr + i * 8, data[i]);
    }
  } else if (data.length > 0 && typeof data[0] === 'number') {
    const nums = data as readonly number[];
    if (nums.length !== expectedComplexCount * 2) {
      mod._free(ptr);
      throw new OpenSystemsError(
        `Expected ${expectedComplexCount * 2} numbers, got ${nums.length}`,
        -1
      );
    }
    for (let i = 0; i < nums.length; i++) {
      writeF64(mod, ptr + i * 8, nums[i]);
    }
  } else {
    const cArr = data as readonly Complex[];
    if (cArr.length !== expectedComplexCount) {
      mod._free(ptr);
      throw new OpenSystemsError(
        `Expected ${expectedComplexCount} Complex elements, got ${cArr.length}`,
        -1
      );
    }
    for (let i = 0; i < cArr.length; i++) {
      writeF64(mod, ptr + i * 16, cArr[i].real);
      writeF64(mod, ptr + i * 16 + 8, cArr[i].imag);
    }
  }
  return ptr;
}

function allocComplexPointerArray(
  mod: WasmAnyModule,
  matrices: ReadonlyArray<ComplexBufferInput>,
  elementsPerMatrix: number
): { arrayPtr: number; itemPtrs: number[] } {
  const itemPtrs: number[] = [];
  const arrayPtr = matrices.length > 0 ? mallocOrThrow(mod, matrices.length * 4) : 0;
  try {
    for (let i = 0; i < matrices.length; i++) {
      const p = allocComplexBuffer(mod, matrices[i], elementsPerMatrix);
      itemPtrs.push(p);
      writeU32(mod, arrayPtr + i * 4, p);
    }
    return { arrayPtr, itemPtrs };
  } catch (err) {
    for (const p of itemPtrs) mod._free(p);
    if (arrayPtr) mod._free(arrayPtr);
    throw err;
  }
}

function freePointerArray(
  mod: WasmAnyModule,
  allocated: { arrayPtr: number; itemPtrs: number[] }
): void {
  for (const p of allocated.itemPtrs) mod._free(p);
  if (allocated.arrayPtr) mod._free(allocated.arrayPtr);
}

function assertPositiveInt(name: string, val: number): void {
  if (!Number.isInteger(val) || val < 1 || val > 0x7fffffff) {
    throw new OpenSystemsError(`${name} (${val}) must be a positive integer <= 0x7fffffff`, -1);
  }
}

function assertNonNegativeInt(name: string, val: number): void {
  if (!Number.isInteger(val) || val < 0 || val > 0x7fffffff) {
    throw new OpenSystemsError(`${name} (${val}) must be a non-negative integer <= 0x7fffffff`, -1);
  }
}

function assertMaxBytes(name: string, count: number, elemBytes: number): number {
  if (!Number.isSafeInteger(count) || count < 0 || count > Math.floor(0x7fffffff / elemBytes)) {
    throw new OpenSystemsError(
      `${name} allocation (${count} * ${elemBytes} bytes) exceeds 32-bit WASM limit`,
      -1
    );
  }
  return count * elemBytes;
}

function assertComplexBufferLength(
  data: ComplexBufferInput,
  expectedComplexCount: number
): void {
  if (data instanceof Float64Array) {
    if (data.length !== expectedComplexCount * 2) {
      throw new OpenSystemsError(
        `Expected ${expectedComplexCount * 2} floats, got ${data.length}`,
        -1
      );
    }
  } else if (data.length > 0 && typeof data[0] === 'number') {
    if (data.length !== expectedComplexCount * 2) {
      throw new OpenSystemsError(
        `Expected ${expectedComplexCount * 2} numbers, got ${data.length}`,
        -1
      );
    }
  } else {
    if (data.length !== expectedComplexCount) {
      throw new OpenSystemsError(
        `Expected ${expectedComplexCount} Complex elements, got ${data.length}`,
        -1
      );
    }
  }
}

export async function lindbladEvolve(options: {
  dim: number;
  hamiltonian: ComplexBufferInput;
  collapseOps: ReadonlyArray<ComplexBufferInput>;
  rhoInit: ComplexBufferInput;
  dt: number;
  numSteps: number;
  loadOptions?: LoadOptions;
}): Promise<Float64Array> {
  assertPositiveInt('dim', options.dim);
  assertPositiveInt('numSteps', options.numSteps);
  if (!Number.isFinite(options.dt) || options.dt <= 0) {
    throw new OpenSystemsError(`dt (${options.dt}) must be a positive finite number`, -1);
  }
  const dimSq = options.dim * options.dim;
  const rhoBytes = assertMaxBytes('dimSq', dimSq, 16);
  assertMaxBytes('collapseOps', options.collapseOps.length, 4);
  assertComplexBufferLength(options.hamiltonian, dimSq);
  assertComplexBufferLength(options.rhoInit, dimSq);
  for (let i = 0; i < options.collapseOps.length; i++) {
    assertComplexBufferLength(options.collapseOps[i], dimSq);
  }
  const mod = (await getModule(options.loadOptions)) as WasmAnyModule;
  let hPtr = 0;
  let rhoInPtr = 0;
  let rhoOutPtr = 0;
  let ops: { arrayPtr: number; itemPtrs: number[] } | null = null;
  try {
    hPtr = allocComplexBuffer(mod, options.hamiltonian, dimSq);
    rhoInPtr = allocComplexBuffer(mod, options.rhoInit, dimSq);
    rhoOutPtr = mallocOrThrow(mod, rhoBytes);
    ops = allocComplexPointerArray(mod, options.collapseOps, dimSq);
    const rc = mod._moonlab_lindblad_evolve(
      options.dim,
      hPtr,
      ops.arrayPtr,
      options.collapseOps.length,
      rhoInPtr,
      options.dt,
      options.numSteps,
      rhoOutPtr
    );
    if (rc !== 0) throw new OpenSystemsError(`moonlab_lindblad_evolve failed (${rc})`, rc);
    return readFloat64Array(mod, rhoOutPtr, dimSq * 2);
  } finally {
    if (ops) freePointerArray(mod, ops);
    if (rhoOutPtr) mod._free(rhoOutPtr);
    if (rhoInPtr) mod._free(rhoInPtr);
    if (hPtr) mod._free(hPtr);
  }
}

export async function mcwfEvolve(options: {
  dim: number;
  hamiltonian: ComplexBufferInput;
  collapseOps: ReadonlyArray<ComplexBufferInput>;
  psiInit: ComplexBufferInput;
  dt: number;
  numSteps: number;
  numTrajectories: number;
  seed?: bigint | number;
  loadOptions?: LoadOptions;
}): Promise<Float64Array> {
  assertPositiveInt('dim', options.dim);
  assertPositiveInt('numSteps', options.numSteps);
  assertPositiveInt('numTrajectories', options.numTrajectories);
  if (!Number.isFinite(options.dt) || options.dt <= 0) {
    throw new OpenSystemsError(`dt (${options.dt}) must be a positive finite number`, -1);
  }
  const dimSq = options.dim * options.dim;
  const rhoBytes = assertMaxBytes('dimSq', dimSq, 16);
  assertMaxBytes('collapseOps', options.collapseOps.length, 4);
  assertComplexBufferLength(options.hamiltonian, dimSq);
  assertComplexBufferLength(options.psiInit, options.dim);
  for (let i = 0; i < options.collapseOps.length; i++) {
    assertComplexBufferLength(options.collapseOps[i], dimSq);
  }
  const mod = (await getModule(options.loadOptions)) as WasmAnyModule;
  let hPtr = 0;
  let psiPtr = 0;
  let rhoOutPtr = 0;
  let ops: { arrayPtr: number; itemPtrs: number[] } | null = null;
  try {
    hPtr = allocComplexBuffer(mod, options.hamiltonian, dimSq);
    psiPtr = allocComplexBuffer(mod, options.psiInit, options.dim);
    rhoOutPtr = mallocOrThrow(mod, rhoBytes);
    ops = allocComplexPointerArray(mod, options.collapseOps, dimSq);
    const rc = mod._moonlab_mcwf_evolve(
      options.dim,
      hPtr,
      ops.arrayPtr,
      options.collapseOps.length,
      psiPtr,
      options.dt,
      options.numSteps,
      options.numTrajectories,
      BigInt(options.seed ?? 1),
      rhoOutPtr
    );
    if (rc !== 0) throw new OpenSystemsError(`moonlab_mcwf_evolve failed (${rc})`, rc);
    return readFloat64Array(mod, rhoOutPtr, dimSq * 2);
  } finally {
    if (ops) freePointerArray(mod, ops);
    if (rhoOutPtr) mod._free(rhoOutPtr);
    if (psiPtr) mod._free(psiPtr);
    if (hPtr) mod._free(hPtr);
  }
}

export async function heomEvolve(options: {
  dim: number;
  hSys: ComplexBufferInput;
  qCouple: ComplexBufferInput;
  cRe: number;
  cIm: number;
  gamma: number;
  tierDepth: number;
  rhoInit: ComplexBufferInput;
  dt: number;
  numSteps: number;
  loadOptions?: LoadOptions;
}): Promise<Float64Array> {
  assertPositiveInt('dim', options.dim);
  assertPositiveInt('tierDepth', options.tierDepth);
  assertPositiveInt('numSteps', options.numSteps);
  if (!Number.isFinite(options.dt) || options.dt <= 0) {
    throw new OpenSystemsError(`dt (${options.dt}) must be a positive finite number`, -1);
  }
  const dimSq = options.dim * options.dim;
  const rhoBytes = assertMaxBytes('dimSq', dimSq, 16);
  assertComplexBufferLength(options.hSys, dimSq);
  assertComplexBufferLength(options.qCouple, dimSq);
  assertComplexBufferLength(options.rhoInit, dimSq);
  const mod = (await getModule(options.loadOptions)) as WasmAnyModule;
  let hPtr = 0;
  let qPtr = 0;
  let rhoInPtr = 0;
  let rhoOutPtr = 0;
  try {
    hPtr = allocComplexBuffer(mod, options.hSys, dimSq);
    qPtr = allocComplexBuffer(mod, options.qCouple, dimSq);
    rhoInPtr = allocComplexBuffer(mod, options.rhoInit, dimSq);
    rhoOutPtr = mallocOrThrow(mod, rhoBytes);
    const rc = mod._moonlab_heom_evolve(
      options.dim,
      hPtr,
      qPtr,
      options.cRe,
      options.cIm,
      options.gamma,
      options.tierDepth,
      rhoInPtr,
      options.dt,
      options.numSteps,
      rhoOutPtr
    );
    if (rc !== 0) throw new OpenSystemsError(`moonlab_heom_evolve failed (${rc})`, rc);
    return readFloat64Array(mod, rhoOutPtr, dimSq * 2);
  } finally {
    if (rhoOutPtr) mod._free(rhoOutPtr);
    if (rhoInPtr) mod._free(rhoInPtr);
    if (qPtr) mod._free(qPtr);
    if (hPtr) mod._free(hPtr);
  }
}

export async function tempoSpinBoson(options: {
  eps: number;
  delta: number;
  alpha: number;
  wc: number;
  beta: number;
  dt: number;
  numSteps: number;
  memorySteps: number;
  rhoInit: ComplexBufferInput;
  loadOptions?: LoadOptions;
}): Promise<Float64Array> {
  assertPositiveInt('numSteps', options.numSteps);
  assertNonNegativeInt('memorySteps', options.memorySteps);
  if (!Number.isFinite(options.eps)) {
    throw new OpenSystemsError(`eps (${options.eps}) must be a finite number`, -1);
  }
  if (!Number.isFinite(options.delta)) {
    throw new OpenSystemsError(`delta (${options.delta}) must be a finite number`, -1);
  }
  if (!Number.isFinite(options.alpha) || options.alpha < 0) {
    throw new OpenSystemsError(`alpha (${options.alpha}) must be a non-negative finite number`, -1);
  }
  if (!Number.isFinite(options.wc) || options.wc <= 0) {
    throw new OpenSystemsError(`wc (${options.wc}) must be a positive finite number`, -1);
  }
  if (!Number.isFinite(options.beta) || options.beta <= 0) {
    throw new OpenSystemsError(`beta (${options.beta}) must be a positive finite number`, -1);
  }
  if (!Number.isFinite(options.dt) || options.dt <= 0) {
    throw new OpenSystemsError(`dt (${options.dt}) must be a positive finite number`, -1);
  }
  assertComplexBufferLength(options.rhoInit, 4);
  const mod = (await getModule(options.loadOptions)) as WasmAnyModule;
  let rhoInPtr = 0;
  let rhoOutPtr = 0;
  try {
    rhoInPtr = allocComplexBuffer(mod, options.rhoInit, 4);
    rhoOutPtr = mallocOrThrow(mod, 4 * 16);
    const rc = mod._moonlab_tempo_spin_boson(
      options.eps,
      options.delta,
      options.alpha,
      options.wc,
      options.beta,
      options.dt,
      options.numSteps,
      options.memorySteps,
      rhoInPtr,
      rhoOutPtr
    );
    if (rc !== 0) throw new OpenSystemsError(`moonlab_tempo_spin_boson failed (${rc})`, rc);
    return readFloat64Array(mod, rhoOutPtr, 8);
  } finally {
    if (rhoOutPtr) mod._free(rhoOutPtr);
    if (rhoInPtr) mod._free(rhoInPtr);
  }
}

export interface GrapeResult {
  controls: Float64Array;
  finalFidelity: number;
  iterationsUsed: number;
  gradNorm: number;
}

export async function grapeOptimize(options: {
  dim: number;
  hDrift: ComplexBufferInput;
  hControls: ReadonlyArray<ComplexBufferInput>;
  uTarget: ComplexBufferInput;
  nSlices: number;
  dt: number;
  maxIters: number;
  lr: number;
  targetFidelity: number;
  initialControls?: Float64Array | readonly number[];
  loadOptions?: LoadOptions;
}): Promise<GrapeResult> {
  assertPositiveInt('dim', options.dim);
  assertPositiveInt('nSlices', options.nSlices);
  assertPositiveInt('maxIters', options.maxIters);
  const numControls = options.hControls.length;
  if (numControls < 1) {
    throw new OpenSystemsError(`hControls must be non-empty (got ${numControls})`, -1);
  }
  if (!Number.isFinite(options.dt) || options.dt <= 0) {
    throw new OpenSystemsError(`dt (${options.dt}) must be a positive finite number`, -1);
  }
  if (!Number.isFinite(options.lr) || options.lr <= 0) {
    throw new OpenSystemsError(`lr (${options.lr}) must be a positive finite number`, -1);
  }
  if (
    !Number.isFinite(options.targetFidelity) ||
    options.targetFidelity <= 0 ||
    options.targetFidelity > 1
  ) {
    throw new OpenSystemsError(
      `targetFidelity (${options.targetFidelity}) must be a finite number in (0, 1]`,
      -1
    );
  }
  const dimSq = options.dim * options.dim;
  assertMaxBytes('dimSq', dimSq, 16);
  assertMaxBytes('hControls', numControls, 4);
  const totalU = numControls * options.nSlices;
  assertMaxBytes('controls', totalU, 8);
  assertComplexBufferLength(options.hDrift, dimSq);
  assertComplexBufferLength(options.uTarget, dimSq);
  for (let i = 0; i < numControls; i++) {
    assertComplexBufferLength(options.hControls[i], dimSq);
  }
  if (options.initialControls !== undefined && options.initialControls.length !== totalU) {
    throw new OpenSystemsError(
      `initialControls length (${options.initialControls.length}) must equal numControls * nSlices (${totalU})`,
      -1
    );
  }
  const initU = options.initialControls ?? new Float64Array(totalU);
  const mod = (await getModule(options.loadOptions)) as WasmAnyModule;

  let hdPtr = 0;
  let utPtr = 0;
  let ctrls: { arrayPtr: number; itemPtrs: number[] } | null = null;
  let uPtr = 0;
  let resPtr = 0;
  try {
    hdPtr = allocComplexBuffer(mod, options.hDrift, dimSq);
    utPtr = allocComplexBuffer(mod, options.uTarget, dimSq);
    ctrls = allocComplexPointerArray(mod, options.hControls, dimSq);
    uPtr = writeFloat64Array(mod, initU);
    const resSize = mod._moonlab_wasm_sizeof_grape_result();
    resPtr = mallocOrThrow(mod, resSize);
    const rc = mod._moonlab_grape_optimize(
      options.dim,
      hdPtr,
      ctrls.arrayPtr,
      numControls,
      utPtr,
      options.nSlices,
      options.dt,
      options.maxIters,
      options.lr,
      options.targetFidelity,
      uPtr,
      resPtr
    );
    if (rc !== 0) throw new OpenSystemsError(`moonlab_grape_optimize failed (${rc})`, rc);
    return {
      controls: readFloat64Array(mod, uPtr, totalU),
      finalFidelity: readF64(mod, resPtr),
      iterationsUsed: readU32(mod, resPtr + 8),
      gradNorm: readF64(mod, resPtr + 16),
    };
  } finally {
    if (resPtr) mod._free(resPtr);
    if (uPtr) mod._free(uPtr);
    if (ctrls) freePointerArray(mod, ctrls);
    if (utPtr) mod._free(utPtr);
    if (hdPtr) mod._free(hdPtr);
  }
}

export async function grapeEvalGrad(options: {
  dim: number;
  hDrift: ComplexBufferInput;
  hControls: ReadonlyArray<ComplexBufferInput>;
  uTarget: ComplexBufferInput;
  nSlices: number;
  dt: number;
  controls: Float64Array | readonly number[];
  loadOptions?: LoadOptions;
}): Promise<{ fidelity: number; grad: Float64Array }> {
  assertPositiveInt('dim', options.dim);
  assertPositiveInt('nSlices', options.nSlices);
  const numControls = options.hControls.length;
  if (numControls < 1) {
    throw new OpenSystemsError(`hControls must be non-empty (got ${numControls})`, -1);
  }
  if (!Number.isFinite(options.dt) || options.dt <= 0) {
    throw new OpenSystemsError(`dt (${options.dt}) must be a positive finite number`, -1);
  }
  const dimSq = options.dim * options.dim;
  assertMaxBytes('dimSq', dimSq, 16);
  assertMaxBytes('hControls', numControls, 4);
  const totalU = numControls * options.nSlices;
  const gradBytes = assertMaxBytes('controls', totalU, 8);
  assertComplexBufferLength(options.hDrift, dimSq);
  assertComplexBufferLength(options.uTarget, dimSq);
  for (let i = 0; i < numControls; i++) {
    assertComplexBufferLength(options.hControls[i], dimSq);
  }
  if (options.controls.length !== totalU) {
    throw new OpenSystemsError(
      `controls length (${options.controls.length}) must equal numControls * nSlices (${totalU})`,
      -1
    );
  }
  const mod = (await getModule(options.loadOptions)) as WasmAnyModule;
  let hdPtr = 0;
  let utPtr = 0;
  let ctrls: { arrayPtr: number; itemPtrs: number[] } | null = null;
  let uPtr = 0;
  let fidPtr = 0;
  let gradPtr = 0;
  try {
    hdPtr = allocComplexBuffer(mod, options.hDrift, dimSq);
    utPtr = allocComplexBuffer(mod, options.uTarget, dimSq);
    ctrls = allocComplexPointerArray(mod, options.hControls, dimSq);
    uPtr = writeFloat64Array(mod, options.controls);
    fidPtr = mallocOrThrow(mod, 8);
    gradPtr = mallocOrThrow(mod, Math.max(8, gradBytes));
    const rc = mod._moonlab_grape_eval_grad(
      options.dim,
      hdPtr,
      ctrls.arrayPtr,
      numControls,
      utPtr,
      options.nSlices,
      options.dt,
      uPtr,
      fidPtr,
      gradPtr
    );
    if (rc !== 0) throw new OpenSystemsError(`moonlab_grape_eval_grad failed (${rc})`, rc);
    return {
      fidelity: readF64(mod, fidPtr),
      grad: readFloat64Array(mod, gradPtr, totalU),
    };
  } finally {
    if (gradPtr) mod._free(gradPtr);
    if (fidPtr) mod._free(fidPtr);
    if (uPtr) mod._free(uPtr);
    if (ctrls) freePointerArray(mod, ctrls);
    if (utPtr) mod._free(utPtr);
    if (hdPtr) mod._free(hdPtr);
  }
}

export async function krotovOptimize(options: {
  dim: number;
  hDrift: ComplexBufferInput;
  hControls: ReadonlyArray<ComplexBufferInput>;
  psiInit: ComplexBufferInput;
  psiTarget: ComplexBufferInput;
  nSlices: number;
  dt: number;
  maxIters: number;
  lambdaA: number;
  initialControls?: Float64Array | readonly number[];
  loadOptions?: LoadOptions;
}): Promise<{ controls: Float64Array; fidelity: number }> {
  assertPositiveInt('dim', options.dim);
  assertPositiveInt('nSlices', options.nSlices);
  assertPositiveInt('maxIters', options.maxIters);
  const numControls = options.hControls.length;
  if (numControls < 1) {
    throw new OpenSystemsError(`hControls must be non-empty (got ${numControls})`, -1);
  }
  if (!Number.isFinite(options.dt) || options.dt <= 0) {
    throw new OpenSystemsError(`dt (${options.dt}) must be a positive finite number`, -1);
  }
  if (!Number.isFinite(options.lambdaA) || options.lambdaA <= 0) {
    throw new OpenSystemsError(`lambdaA (${options.lambdaA}) must be a positive finite number`, -1);
  }
  const dimSq = options.dim * options.dim;
  assertMaxBytes('dimSq', dimSq, 16);
  assertMaxBytes('hControls', numControls, 4);
  const totalU = numControls * options.nSlices;
  assertMaxBytes('controls', totalU, 8);
  assertComplexBufferLength(options.hDrift, dimSq);
  assertComplexBufferLength(options.psiInit, options.dim);
  assertComplexBufferLength(options.psiTarget, options.dim);
  for (let i = 0; i < numControls; i++) {
    assertComplexBufferLength(options.hControls[i], dimSq);
  }
  if (options.initialControls !== undefined && options.initialControls.length !== totalU) {
    throw new OpenSystemsError(
      `initialControls length (${options.initialControls.length}) must equal numControls * nSlices (${totalU})`,
      -1
    );
  }
  const initU = options.initialControls ?? new Float64Array(totalU);
  const mod = (await getModule(options.loadOptions)) as WasmAnyModule;
  let hdPtr = 0;
  let psi0Ptr = 0;
  let psiTPtr = 0;
  let ctrls: { arrayPtr: number; itemPtrs: number[] } | null = null;
  let uPtr = 0;
  let fidPtr = 0;
  try {
    hdPtr = allocComplexBuffer(mod, options.hDrift, dimSq);
    psi0Ptr = allocComplexBuffer(mod, options.psiInit, options.dim);
    psiTPtr = allocComplexBuffer(mod, options.psiTarget, options.dim);
    ctrls = allocComplexPointerArray(mod, options.hControls, dimSq);
    uPtr = writeFloat64Array(mod, initU);
    fidPtr = mallocOrThrow(mod, 8);
    const rc = mod._moonlab_krotov_optimize(
      options.dim,
      hdPtr,
      ctrls.arrayPtr,
      numControls,
      psi0Ptr,
      psiTPtr,
      options.nSlices,
      options.dt,
      options.maxIters,
      options.lambdaA,
      uPtr,
      fidPtr
    );
    if (rc !== 0) throw new OpenSystemsError(`moonlab_krotov_optimize failed (${rc})`, rc);
    return {
      controls: readFloat64Array(mod, uPtr, totalU),
      fidelity: readF64(mod, fidPtr),
    };
  } finally {
    if (fidPtr) mod._free(fidPtr);
    if (uPtr) mod._free(uPtr);
    if (ctrls) freePointerArray(mod, ctrls);
    if (psiTPtr) mod._free(psiTPtr);
    if (psi0Ptr) mod._free(psi0Ptr);
    if (hdPtr) mod._free(hdPtr);
  }
}

export async function qfiDensityMatrix(options: {
  dim: number;
  rho: ComplexBufferInput;
  generator: ComplexBufferInput;
  loadOptions?: LoadOptions;
}): Promise<{ qfi: number; qcrbSingleShot: number }> {
  assertPositiveInt('dim', options.dim);
  const dimSq = options.dim * options.dim;
  assertMaxBytes('dimSq', dimSq, 16);
  assertComplexBufferLength(options.rho, dimSq);
  assertComplexBufferLength(options.generator, dimSq);
  const mod = (await getModule(options.loadOptions)) as WasmAnyModule;
  let rhoPtr = 0;
  let genPtr = 0;
  let outPtr = 0;
  try {
    rhoPtr = allocComplexBuffer(mod, options.rho, dimSq);
    genPtr = allocComplexBuffer(mod, options.generator, dimSq);
    outPtr = mallocOrThrow(mod, 16);
    const rc = mod._moonlab_qfi_density_matrix(
      options.dim,
      rhoPtr,
      genPtr,
      outPtr,
      outPtr + 8
    );
    if (rc !== 0) throw new OpenSystemsError(`moonlab_qfi_density_matrix failed (${rc})`, rc);
    return {
      qfi: readF64(mod, outPtr),
      qcrbSingleShot: readF64(mod, outPtr + 8),
    };
  } finally {
    if (outPtr) mod._free(outPtr);
    if (genPtr) mod._free(genPtr);
    if (rhoPtr) mod._free(rhoPtr);
  }
}

export async function spinSqueezingWineland(
  numSpins: number,
  meanJNorm: number,
  minVarJPerp: number,
  loadOptions?: LoadOptions
): Promise<number> {
  assertPositiveInt('numSpins', numSpins);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  return mod._moonlab_spin_squeezing_wineland(numSpins, meanJNorm, minVarJPerp);
}

export interface NvSensitivity {
  dcRamseyTPerRtHz: number;
  acCpmgTPerRtHz: number;
  optimalTauDcS: number;
  optimalTauAcS: number;
}

export async function nvMagnetometryRamsey(options: {
  t2StarS: number;
  t2EchoS: number;
  contrast: number;
  photonsPerShot: number;
  overheadS: number;
  numNv: number;
  loadOptions?: LoadOptions;
}): Promise<NvSensitivity> {
  assertPositiveInt('numNv', options.numNv);
  if (!Number.isFinite(options.t2StarS) || options.t2StarS <= 0) {
    throw new OpenSystemsError(`t2StarS (${options.t2StarS}) must be a positive finite number`, -1);
  }
  if (!Number.isFinite(options.t2EchoS) || options.t2EchoS <= 0) {
    throw new OpenSystemsError(`t2EchoS (${options.t2EchoS}) must be a positive finite number`, -1);
  }
  if (!Number.isFinite(options.contrast) || options.contrast <= 0) {
    throw new OpenSystemsError(`contrast (${options.contrast}) must be a positive finite number`, -1);
  }
  if (!Number.isFinite(options.photonsPerShot) || options.photonsPerShot <= 0) {
    throw new OpenSystemsError(
      `photonsPerShot (${options.photonsPerShot}) must be a positive finite number`,
      -1
    );
  }
  const mod = (await getModule(options.loadOptions)) as WasmAnyModule;
  let outPtr = 0;
  try {
    outPtr = mallocOrThrow(mod, 32);
    const rc = mod._moonlab_nv_magnetometry_ramsey(
      options.t2StarS,
      options.t2EchoS,
      options.contrast,
      options.photonsPerShot,
      options.overheadS,
      options.numNv,
      outPtr
    );
    if (rc !== 0) throw new OpenSystemsError(`moonlab_nv_magnetometry_ramsey failed (${rc})`, rc);
    const view = dv(mod);
    return {
      dcRamseyTPerRtHz: view.getFloat64(outPtr, true),
      acCpmgTPerRtHz: view.getFloat64(outPtr + 8, true),
      optimalTauDcS: view.getFloat64(outPtr + 16, true),
      optimalTauAcS: view.getFloat64(outPtr + 24, true),
    };
  } finally {
    if (outPtr) mod._free(outPtr);
  }
}
