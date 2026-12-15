/**
 * PeerCompute task-module adapter for `@tsotchkecorp/moonlab`.
 *
 * Exposes a browser-safe, zero-Node-builtin subpath (`@tsotchkecorp/moonlab/peercompute`)
 * so PeerCompute hosts and downstream applications (such as ULG) can execute Moonlab
 * quantum circuit tiles through `ComputeManager` / `registerBuiltinTaskModule` without
 * vendoring Moonlab WASM binaries into `peercompute/src/`.
 *
 * Guarantees:
 * - Fail-closed statevector byte footprint estimation (`16 * 2^numQubits` complex128)
 * - Fail-closed budget & optional policy/ResourceLeaseBroker admission before WASM allocation
 * - Strict gate & qubit-index validation prior to state allocation
 * - Guaranteed `state.dispose()` cleanup in `try / finally` (zero WASM heap leaks)
 * - Post-execution unitarity verification (`|sum(p_i) - 1| <= unitarityTolerance`)
 */

import { QuantumState } from './quantum-state';

export const PEERCOMPUTE_MOONLAB_SCHEMA = 'moonlab.peercompute.quantum-tile.v1';
export const PEERCOMPUTE_MOONLAB_TASK_MODULE = 'moonlab:quantum-tile';
export const MOONLAB_PEERCOMPUTE_VERSION = '1.4.0';
export const DEFAULT_MOONLAB_MAX_QUBITS = 30;
export const DEFAULT_UNITARITY_TOLERANCE = 1e-8;

export interface MoonlabPeerBudget {
  vramBudgetBytes: number;
  hostRamBudgetBytes: number;
  maxBufferBytes: number;
}

export const DEFAULT_MOONLAB_PEER_BUDGET: Readonly<MoonlabPeerBudget> = Object.freeze({
  vramBudgetBytes: 512 * 1024 * 1024,
  hostRamBudgetBytes: 1024 * 1024 * 1024,
  maxBufferBytes: 256 * 1024 * 1024,
});

export interface MoonlabGateInstruction {
  op: string;
  target?: number;
  control?: number;
  angle?: number;
  a?: number;
  b?: number;
  c1?: number;
  c2?: number;
  target1?: number;
  target2?: number;
}

export interface MoonlabTileAdmissionRequest {
  numQubits: number;
  requiredBytes: number;
  requiredVramBytes: number;
  requiredBufferBytes: number;
  budget: MoonlabPeerBudget;
}

export interface MoonlabTileAdmissionDecision {
  admitted: boolean;
  reason?: string;
  blockMask?: number;
}

export type MoonlabTileAdmitter = (
  request: MoonlabTileAdmissionRequest,
) => MoonlabTileAdmissionDecision | Promise<MoonlabTileAdmissionDecision>;

export interface MoonlabQuantumStateLike {
  h(qubit: number): unknown;
  x(qubit: number): unknown;
  y(qubit: number): unknown;
  z(qubit: number): unknown;
  s(qubit: number): unknown;
  sdg?(qubit: number): unknown;
  t(qubit: number): unknown;
  tdg?(qubit: number): unknown;
  rx(qubit: number, angle: number): unknown;
  ry(qubit: number, angle: number): unknown;
  rz(qubit: number, angle: number): unknown;
  phase?(qubit: number, angle: number): unknown;
  cnot(control: number, target: number): unknown;
  cz(control: number, target: number): unknown;
  cy?(control: number, target: number): unknown;
  swap(qubit1: number, qubit2: number): unknown;
  cphase?(control: number, target: number, angle: number): unknown;
  crx?(control: number, target: number, angle: number): unknown;
  cry?(control: number, target: number, angle: number): unknown;
  crz?(control: number, target: number, angle: number): unknown;
  toffoli(control1: number, control2: number, target: number): unknown;
  fredkin?(control: number, target1: number, target2: number): unknown;
  getProbabilities(): Float64Array | ArrayLike<number>;
  dispose(): void;
}

export interface MoonlabTileRequest {
  numQubits: number;
  gates?: MoonlabGateInstruction[];
  budget?: Partial<MoonlabPeerBudget>;
  peerCaps?: Partial<MoonlabPeerBudget>;
  unitarityTolerance?: number;
  maxQubits?: number;
}

export interface MoonlabTileExecutionOptions {
  admitTile?: MoonlabTileAdmitter | null;
  defaultBudget?: Partial<MoonlabPeerBudget>;
  maxQubits?: number;
  unitarityTolerance?: number;
  createState?: (options: { numQubits: number }) => Promise<MoonlabQuantumStateLike>;
  version?: string;
}

export interface MoonlabTileResult {
  schema: typeof PEERCOMPUTE_MOONLAB_SCHEMA;
  admitted: boolean;
  reason?: string;
  blockMask?: number;
  version: string;
  numQubits: number;
  requiredBytes: number;
  probabilities?: Float64Array;
  unitarityError?: number;
  elapsedMs?: number;
}

export interface PeerComputeTaskContext {
  signal?: AbortSignal;
  budget?: Partial<MoonlabPeerBudget>;
}

export interface PeerComputeTaskRegistryLike {
  registerBuiltinTaskModule?: (
    moduleId: string,
    handler: (payload: MoonlabTileRequest | Uint8Array, context?: PeerComputeTaskContext) => Promise<MoonlabTileResult>,
  ) => unknown;
  registerTaskModule?: (
    moduleId: string,
    handler: (payload: MoonlabTileRequest | Uint8Array, context?: PeerComputeTaskContext) => Promise<MoonlabTileResult>,
  ) => unknown;
}

const SINGLE_QUBIT_OPS = new Set(['h', 'x', 'y', 'z', 's', 'sdg', 't', 'tdg']);
const ROTATION_OPS = new Set(['rx', 'ry', 'rz', 'phase']);
const TWO_QUBIT_CTRL_OPS = new Set(['cnot', 'cx', 'cz', 'cy']);
const TWO_QUBIT_ROT_CTRL_OPS = new Set(['cphase', 'crx', 'cry', 'crz']);
const SWAP_OPS = new Set(['swap']);
const TOFFOLI_OPS = new Set(['toffoli', 'ccx']);
const FREDKIN_OPS = new Set(['fredkin', 'cswap']);

function isNonNegativeSafeInteger(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

function isValidQubitIndex(index: unknown, numQubits: number): index is number {
  return typeof index === 'number' && Number.isInteger(index) && index >= 0 && index < numQubits;
}

function isFiniteAngle(angle: unknown): angle is number {
  return typeof angle === 'number' && Number.isFinite(angle);
}

/**
 * Exact complex128 dense statevector footprint in bytes: `16 * 2^numQubits`.
 * Fails closed (returns `Infinity`) for invalid or out-of-range qubit counts.
 */
export function estimateQuantumTileBytes(
  numQubits: number,
  maxQubits: number = DEFAULT_MOONLAB_MAX_QUBITS,
): number {
  const cap = Number.isInteger(maxQubits) && maxQubits >= 1
    ? Math.min(maxQubits, DEFAULT_MOONLAB_MAX_QUBITS)
    : DEFAULT_MOONLAB_MAX_QUBITS;
  if (!Number.isInteger(numQubits) || numQubits < 1 || numQubits > cap) {
    return Number.POSITIVE_INFINITY;
  }
  return 16 * (2 ** numQubits);
}

/**
 * Validate every gate instruction before allocating WASM memory.
 * Throws a descriptive Error on invalid opcode, non-finite angle, out-of-bounds qubit,
 * or colliding control/target indices.
 */
export function validateMoonlabGateList(
  gates: readonly MoonlabGateInstruction[],
  numQubits: number,
): void {
  if (!Array.isArray(gates)) {
    throw new TypeError('gates must be an array of gate instructions');
  }
  for (let i = 0; i < gates.length; i += 1) {
    const g = gates[i];
    if (!g || typeof g !== 'object') {
      throw new Error(`Invalid gate instruction at index ${i}`);
    }
    const op = String(g.op || '').trim().toLowerCase();
    if (SINGLE_QUBIT_OPS.has(op)) {
      if (!isValidQubitIndex(g.target, numQubits)) {
        throw new Error(`Gate ${op} at index ${i} has out-of-range target qubit: ${String(g.target)}`);
      }
      continue;
    }
    if (ROTATION_OPS.has(op)) {
      if (!isValidQubitIndex(g.target, numQubits)) {
        throw new Error(`Gate ${op} at index ${i} has out-of-range target qubit: ${String(g.target)}`);
      }
      if (!isFiniteAngle(g.angle)) {
        throw new Error(`Gate ${op} at index ${i} requires a finite angle`);
      }
      continue;
    }
    if (TWO_QUBIT_CTRL_OPS.has(op)) {
      if (!isValidQubitIndex(g.control, numQubits) || !isValidQubitIndex(g.target, numQubits)) {
        throw new Error(`Gate ${op} at index ${i} has out-of-range control/target qubits`);
      }
      if (g.control === g.target) {
        throw new Error(`Gate ${op} at index ${i} control and target qubits must differ`);
      }
      continue;
    }
    if (TWO_QUBIT_ROT_CTRL_OPS.has(op)) {
      if (!isValidQubitIndex(g.control, numQubits) || !isValidQubitIndex(g.target, numQubits)) {
        throw new Error(`Gate ${op} at index ${i} has out-of-range control/target qubits`);
      }
      if (g.control === g.target) {
        throw new Error(`Gate ${op} at index ${i} control and target qubits must differ`);
      }
      if (!isFiniteAngle(g.angle)) {
        throw new Error(`Gate ${op} at index ${i} requires a finite angle`);
      }
      continue;
    }
    if (SWAP_OPS.has(op)) {
      if (!isValidQubitIndex(g.a, numQubits) || !isValidQubitIndex(g.b, numQubits)) {
        throw new Error(`Gate swap at index ${i} has out-of-range qubits`);
      }
      if (g.a === g.b) {
        throw new Error(`Gate swap at index ${i} qubits must differ`);
      }
      continue;
    }
    if (TOFFOLI_OPS.has(op)) {
      if (
        !isValidQubitIndex(g.c1, numQubits) ||
        !isValidQubitIndex(g.c2, numQubits) ||
        !isValidQubitIndex(g.target, numQubits)
      ) {
        throw new Error(`Gate ${op} at index ${i} has out-of-range control/target qubits`);
      }
      if (new Set([g.c1, g.c2, g.target]).size !== 3) {
        throw new Error(`Gate ${op} at index ${i} requires three distinct qubits`);
      }
      continue;
    }
    if (FREDKIN_OPS.has(op)) {
      const t1 = g.target1 ?? g.a;
      const t2 = g.target2 ?? g.b;
      if (
        !isValidQubitIndex(g.control, numQubits) ||
        !isValidQubitIndex(t1, numQubits) ||
        !isValidQubitIndex(t2, numQubits)
      ) {
        throw new Error(`Gate ${op} at index ${i} has out-of-range qubits`);
      }
      if (new Set([g.control, t1, t2]).size !== 3) {
        throw new Error(`Gate ${op} at index ${i} requires three distinct qubits`);
      }
      continue;
    }
    throw new Error(`Unsupported Moonlab gate op at index ${i}: ${String(g.op)}`);
  }
}

function applyGate(state: MoonlabQuantumStateLike, g: MoonlabGateInstruction): void {
  const op = String(g.op || '').trim().toLowerCase();
  switch (op) {
    case 'h': state.h(g.target!); break;
    case 'x': state.x(g.target!); break;
    case 'y': state.y(g.target!); break;
    case 'z': state.z(g.target!); break;
    case 's': state.s(g.target!); break;
    case 'sdg':
      if (!state.sdg) throw new Error('Moonlab state does not support sdg');
      state.sdg(g.target!);
      break;
    case 't': state.t(g.target!); break;
    case 'tdg':
      if (!state.tdg) throw new Error('Moonlab state does not support tdg');
      state.tdg(g.target!);
      break;
    case 'rx': state.rx(g.target!, g.angle!); break;
    case 'ry': state.ry(g.target!, g.angle!); break;
    case 'rz': state.rz(g.target!, g.angle!); break;
    case 'phase':
      if (!state.phase) throw new Error('Moonlab state does not support phase');
      state.phase(g.target!, g.angle!);
      break;
    case 'cnot':
    case 'cx':
      state.cnot(g.control!, g.target!);
      break;
    case 'cz': state.cz(g.control!, g.target!); break;
    case 'cy':
      if (!state.cy) throw new Error('Moonlab state does not support cy');
      state.cy(g.control!, g.target!);
      break;
    case 'swap': state.swap(g.a!, g.b!); break;
    case 'cphase':
      if (!state.cphase) throw new Error('Moonlab state does not support cphase');
      state.cphase(g.control!, g.target!, g.angle!);
      break;
    case 'crx':
      if (!state.crx) throw new Error('Moonlab state does not support crx');
      state.crx(g.control!, g.target!, g.angle!);
      break;
    case 'cry':
      if (!state.cry) throw new Error('Moonlab state does not support cry');
      state.cry(g.control!, g.target!, g.angle!);
      break;
    case 'crz':
      if (!state.crz) throw new Error('Moonlab state does not support crz');
      state.crz(g.control!, g.target!, g.angle!);
      break;
    case 'toffoli':
    case 'ccx':
      state.toffoli(g.c1!, g.c2!, g.target!);
      break;
    case 'fredkin':
    case 'cswap':
      if (!state.fredkin) throw new Error('Moonlab state does not support fredkin');
      state.fredkin(g.control!, (g.target1 ?? g.a)!, (g.target2 ?? g.b)!);
      break;
    default:
      throw new Error(`Unsupported Moonlab gate op: ${String(g.op)}`);
  }
}

function resolveBudget(
  request: MoonlabTileRequest,
  options: MoonlabTileExecutionOptions,
): MoonlabPeerBudget | null {
  const merged = {
    ...DEFAULT_MOONLAB_PEER_BUDGET,
    ...(options.defaultBudget || {}),
    ...(request.peerCaps || {}),
    ...(request.budget || {}),
  };
  if (
    !isNonNegativeSafeInteger(merged.vramBudgetBytes) ||
    !isNonNegativeSafeInteger(merged.hostRamBudgetBytes) ||
    !isNonNegativeSafeInteger(merged.maxBufferBytes)
  ) {
    return null;
  }
  return merged;
}

/**
 * Execute a fail-closed, budget-admitted quantum circuit tile on Moonlab WASM.
 *
 * Designed to be invoked directly from browser workers, Node 24 tests, or
 * PeerCompute `ComputeManager` task handlers with zero Node-only imports.
 */
export async function executeMoonlabTile(
  request: MoonlabTileRequest,
  options: MoonlabTileExecutionOptions = {},
): Promise<MoonlabTileResult> {
  const version = options.version || MOONLAB_PEERCOMPUTE_VERSION;
  const maxQubits = request?.maxQubits ?? options.maxQubits ?? DEFAULT_MOONLAB_MAX_QUBITS;
  const numQubits = request?.numQubits;
  const requiredBytes = estimateQuantumTileBytes(numQubits, maxQubits);

  if (!Number.isFinite(requiredBytes)) {
    return {
      schema: PEERCOMPUTE_MOONLAB_SCHEMA,
      admitted: false,
      reason: 'invalid_qubit_count',
      blockMask: 1,
      version,
      numQubits: Number.isInteger(numQubits) ? numQubits : -1,
      requiredBytes,
    };
  }

  const budget = resolveBudget(request, options);
  if (!budget) {
    return {
      schema: PEERCOMPUTE_MOONLAB_SCHEMA,
      admitted: false,
      reason: 'invalid_peer_budget',
      blockMask: 1,
      version,
      numQubits,
      requiredBytes,
    };
  }

  const gates = request.gates ?? [];
  validateMoonlabGateList(gates, numQubits);

  if (options.admitTile) {
    const decision = await options.admitTile({
      numQubits,
      requiredBytes,
      requiredVramBytes: requiredBytes,
      requiredBufferBytes: requiredBytes,
      budget,
    });
    if (!decision || decision.admitted !== true) {
      return {
        schema: PEERCOMPUTE_MOONLAB_SCHEMA,
        admitted: false,
        reason: decision?.reason || 'admission_rejected',
        blockMask: decision?.blockMask ?? 0x20,
        version,
        numQubits,
        requiredBytes,
      };
    }
  } else if (
    requiredBytes > budget.vramBudgetBytes ||
    requiredBytes > budget.hostRamBudgetBytes ||
    requiredBytes > budget.maxBufferBytes
  ) {
    return {
      schema: PEERCOMPUTE_MOONLAB_SCHEMA,
      admitted: false,
      reason: 'peer_budget_exceeded',
      blockMask: requiredBytes > budget.maxBufferBytes ? 0x40 : 0x20,
      version,
      numQubits,
      requiredBytes,
    };
  }

  const tolerance = request.unitarityTolerance ?? options.unitarityTolerance ?? DEFAULT_UNITARITY_TOLERANCE;
  const factory = options.createState || ((opts) => QuantumState.create(opts));
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const state = await factory({ numQubits });
  try {
    for (const gate of gates) {
      applyGate(state, gate);
    }
    const probabilities = Float64Array.from(state.getProbabilities());
    let sum = 0;
    for (let i = 0; i < probabilities.length; i += 1) {
      const p = probabilities[i];
      if (!Number.isFinite(p) || p < -1e-12) {
        throw new Error(`Non-physical probability at index ${i}: ${p}`);
      }
      sum += p;
    }
    const unitarityError = Math.abs(sum - 1.0);
    if (!Number.isFinite(unitarityError) || unitarityError > tolerance) {
      throw new Error(`Quantum unitarity violation: sum=${sum}, err=${unitarityError}`);
    }
    const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    return {
      schema: PEERCOMPUTE_MOONLAB_SCHEMA,
      admitted: true,
      version,
      numQubits,
      requiredBytes,
      probabilities,
      unitarityError,
      elapsedMs: Math.max(0, t1 - t0),
    };
  } finally {
    state.dispose();
  }
}

function decodePayload(payload: MoonlabTileRequest | Uint8Array): MoonlabTileRequest {
  if (payload instanceof Uint8Array) {
    const text = new TextDecoder('utf-8', { fatal: true }).decode(payload);
    const parsed = JSON.parse(text);
    if (!parsed || typeof parsed !== 'object') {
      throw new Error('Decoded Moonlab opaque task payload must be a JSON object');
    }
    return parsed as MoonlabTileRequest;
  }
  if (!payload || typeof payload !== 'object') {
    throw new TypeError('Moonlab task payload must be an object or UTF-8 JSON Uint8Array');
  }
  return payload;
}

/**
 * Create a PeerCompute `ComputeManager` / `registerBuiltinTaskModule` task handler
 * for executing Moonlab quantum circuit tiles without vendoring Moonlab into PeerCompute.
 */
export function createPeerComputeMoonlabTaskHandler(
  defaults: MoonlabTileExecutionOptions = {},
): (payload: MoonlabTileRequest | Uint8Array, context?: PeerComputeTaskContext) => Promise<MoonlabTileResult> {
  return async function moonlabPeerComputeTaskHandler(
    payload: MoonlabTileRequest | Uint8Array,
    context?: PeerComputeTaskContext,
  ): Promise<MoonlabTileResult> {
    if (context?.signal?.aborted) {
      throw new Error('Moonlab quantum tile task aborted before execution');
    }
    const request = decodePayload(payload);
    const mergedRequest: MoonlabTileRequest = context?.budget
      ? { ...request, budget: { ...context.budget, ...(request.budget || {}) } }
      : request;
    return executeMoonlabTile(mergedRequest, defaults);
  };
}

/**
 * Register the `@tsotchkecorp/moonlab/peercompute` task module onto a PeerCompute
 * core registry (`registerBuiltinTaskModule`) or `ComputeManager` (`registerTaskModule`).
 */
export function registerMoonlabWithPeerCompute(
  registry: PeerComputeTaskRegistryLike,
  options: MoonlabTileExecutionOptions & { moduleId?: string } = {},
): string {
  const moduleId = options.moduleId || PEERCOMPUTE_MOONLAB_TASK_MODULE;
  const handler = createPeerComputeMoonlabTaskHandler(options);
  if (typeof registry?.registerBuiltinTaskModule === 'function') {
    registry.registerBuiltinTaskModule(moduleId, handler);
    return moduleId;
  }
  if (typeof registry?.registerTaskModule === 'function') {
    registry.registerTaskModule(moduleId, handler);
    return moduleId;
  }
  throw new TypeError(
    'Registry must expose registerBuiltinTaskModule(id, handler) or registerTaskModule(id, handler)',
  );
}
