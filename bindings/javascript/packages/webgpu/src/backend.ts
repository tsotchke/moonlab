/**
 * K0-K6 & D2-D10 WebGPU Statevector Backend, Batch Circuit Executor & Host Delegation Adapter
 */

import { createWebGPUDevice } from './device';
import { WebGPUMpsKernels } from './mps';
import { WebGPUQuantumState } from './quantum-state';
import type {
  AmplitudeInput,
  CircuitExecutionResult,
  CircuitOp,
  Complex,
  HostDelegationAdapter,
  MeasurementRecord,
  PauliTerm,
  PrecisionMode,
  ShotSampleResult,
  WebGPUDeviceContext,
  WebGPUDeviceOptions,
} from './types';

function parsePauliMasks(
  term: PauliTerm,
  numQubits: number
): { xMask: number; zMask: number; yCount: number } {
  if (term.paulis !== undefined) {
    if (term.paulis.length > numQubits) {
      throw new RangeError(
        `Pauli string length (${term.paulis.length}) exceeds numQubits (${numQubits})`
      );
    }
    let xMask = 0;
    let zMask = 0;
    let yCount = 0;
    for (let q = 0; q < term.paulis.length; q++) {
      const ch = term.paulis[q].toUpperCase();
      if (ch === 'X') {
        xMask |= 1 << q;
      } else if (ch === 'Z') {
        zMask |= 1 << q;
      } else if (ch === 'Y') {
        xMask |= 1 << q;
        zMask |= 1 << q;
        yCount++;
      } else if (ch !== 'I') {
        throw new Error(`Invalid Pauli operator '${term.paulis[q]}'`);
      }
    }
    return { xMask, zMask, yCount };
  }
  return {
    xMask: (term.xMask ?? 0) >>> 0,
    zMask: (term.zMask ?? 0) >>> 0,
    yCount: term.yCount ?? 0,
  };
}

/**
 * BatchCircuitExecutor: Executes K5 CircuitOp streams (with classical control condCbit/condVal),
 * batched parameter sweeps (VQE/QAOA/D4/D8/D11), and K3 stochastic trajectories over
 * persistent GPU-resident WebGPUQuantumState instances.
 */
export class BatchCircuitExecutor {
  readonly deviceContext: WebGPUDeviceContext;
  readonly precision: PrecisionMode;
  readonly delegation: HostDelegationAdapter;
  private readonly ownsDeviceContext: boolean;

  private constructor(
    deviceContext: WebGPUDeviceContext,
    ownsDeviceContext: boolean,
    precision: PrecisionMode,
    delegation: HostDelegationAdapter
  ) {
    this.deviceContext = deviceContext;
    this.ownsDeviceContext = ownsDeviceContext;
    this.precision = precision;
    this.delegation = delegation;
  }

  static async create(
    options: WebGPUDeviceOptions & {
      deviceContext?: WebGPUDeviceContext;
      precision?: PrecisionMode;
      delegation?: HostDelegationAdapter;
    } = {}
  ): Promise<BatchCircuitExecutor> {
    let ctx: WebGPUDeviceContext;
    let owns = false;
    if (options.deviceContext) {
      ctx = options.deviceContext;
    } else {
      ctx = await createWebGPUDevice(options);
      owns = true;
    }
    return new BatchCircuitExecutor(
      ctx,
      owns,
      options.precision ?? 'df64',
      options.delegation ?? {}
    );
  }

  async createState(
    numQubits: number,
    precision: PrecisionMode = this.precision
  ): Promise<WebGPUQuantumState> {
    return WebGPUQuantumState.create(numQubits, {
      deviceContext: this.deviceContext,
      precision,
    });
  }

  createMpsKernels(
    precision: PrecisionMode = this.precision
  ): WebGPUMpsKernels {
    return new WebGPUMpsKernels(this.deviceContext, precision);
  }

  /**
   * Execute a single K5 IR gate stream onto a persistent WebGPUQuantumState.
   * Consecutive unitary gates batch with ZERO host readback; mid-circuit measurements
   * flush only at the measurement point and update classicalBits for condCbit guards.
   */
  async executeCircuit(
    state: WebGPUQuantumState,
    ops: readonly CircuitOp[],
    options: { flushAtEnd?: boolean } = {}
  ): Promise<CircuitExecutionResult> {
    const classicalBits: Record<number, 0 | 1> = {};
    const measurements: MeasurementRecord[] = [];

    for (const op of ops) {
      if (op.condCbit !== undefined) {
        const expected = (op.condVal ?? 1) ? 1 : 0;
        const actual = classicalBits[op.condCbit] ?? 0;
        if (actual !== expected) {
          continue;
        }
      }

      switch (op.type) {
        case 'h':
          state.h(op.qubit!);
          break;
        case 'x':
          state.x(op.qubit!);
          break;
        case 'y':
          state.y(op.qubit!);
          break;
        case 'z':
          state.z(op.qubit!);
          break;
        case 's':
          state.s(op.qubit!);
          break;
        case 'sdg':
          state.sdg(op.qubit!);
          break;
        case 't':
          state.t(op.qubit!);
          break;
        case 'tdg':
          state.tdg(op.qubit!);
          break;
        case 'rx':
          state.rx(op.qubit!, op.params?.[0] ?? op.param ?? 0);
          break;
        case 'ry':
          state.ry(op.qubit!, op.params?.[0] ?? op.param ?? 0);
          break;
        case 'rz':
          state.rz(op.qubit!, op.params?.[0] ?? op.param ?? 0);
          break;
        case 'phase':
          state.phase(op.qubit!, op.params?.[0] ?? op.param ?? 0);
          break;
        case 'u3': {
          const p = op.params ?? [0, 0, 0];
          state.u3(op.qubit!, p[0] ?? 0, p[1] ?? 0, p[2] ?? 0);
          break;
        }
        case 'apply1q':
          state.apply1Q(op.qubit!, op.matrix!);
          break;
        case 'cnot':
        case 'cx':
          state.cnot(op.control!, op.target!);
          break;
        case 'cz':
          state.cz(op.control!, op.target!);
          break;
        case 'cy':
          state.cy(op.control!, op.target!);
          break;
        case 'swap':
          state.swap(op.control ?? op.qubits![0], op.target ?? op.qubits![1]);
          break;
        case 'cphase':
        case 'cp':
          state.cphase(op.control!, op.target!, op.param ?? op.params?.[0] ?? 0);
          break;
        case 'crx':
          state.crx(op.control!, op.target!, op.param ?? op.params?.[0] ?? 0);
          break;
        case 'cry':
          state.cry(op.control!, op.target!, op.param ?? op.params?.[0] ?? 0);
          break;
        case 'crz':
          state.crz(op.control!, op.target!, op.param ?? op.params?.[0] ?? 0);
          break;
        case 'apply2q':
          state.apply2Q(op.control ?? op.qubits![0], op.target ?? op.qubits![1], op.matrix!);
          break;
        case 'toffoli':
        case 'ccx': {
          const qs = op.qubits!;
          state.toffoli(qs[0], qs[1], qs[2]);
          break;
        }
        case 'fredkin':
        case 'cswap': {
          const qs = op.qubits!;
          state.fredkin(qs[0], qs[1], qs[2]);
          break;
        }
        case 'mcx':
          state.mcx(op.controls ?? [], op.target!);
          break;
        case 'mcz': {
          const qubits =
            op.qubits ??
            [
              ...(op.controls ?? []),
              ...(op.target !== undefined ? [op.target] : []),
            ];
          if (qubits.length < 2) {
            throw new RangeError(
              `mcz requires at least 2 qubits, got ${qubits.length}`
            );
          }
          state.mcz(qubits);
          break;
        }
        case 'hadamard_all':
          state.hadamardAll();
          break;
        case 'qft':
          state.qft(op.qubits);
          break;
        case 'iqft':
          state.iqft(op.qubits);
          break;
        case 'grover_oracle':
          state.groverOracle(op.markedState ?? 0);
          break;
        case 'grover_diffusion':
          state.groverDiffusion();
          break;
        case 'measure': {
          const q = op.qubit!;
          const cbit = op.classicalBit ?? q;
          const outcome = await state.measure(q, op.randomValue);
          classicalBits[cbit] = outcome;
          measurements.push({ qubit: q, classicalBit: cbit, outcome });
          break;
        }
        case 'reset': {
          const q = op.qubit!;
          const outcome = await state.measure(q, op.randomValue);
          if (outcome === 1) {
            state.x(q);
          }
          break;
        }
        case 'barrier':
          break;
      }
    }

    if (options.flushAtEnd !== false) {
      state.flush();
    }

    return {
      classicalBits,
      measurements,
      stats: state.stats,
    };
  }

  /**
   * Compute weighted Hamiltonian expectation <psi | sum_k c_k P_k | psi>
   * for VQE, QAOA, D4 frontier chemistry, and D8 verification workflows.
   */
  async expectationPauliSum(
    state: WebGPUQuantumState,
    terms: readonly PauliTerm[]
  ): Promise<number> {
    let total = 0;
    for (const term of terms) {
      if (term.coeffImag !== undefined && term.coeffImag !== 0) {
        throw new RangeError(
          `expectationPauliSum requires real coefficients (coeffImag must be 0 or undefined), got ${term.coeffImag}`
        );
      }
      const coeff = term.coeffReal ?? 1.0;
      if (Math.abs(coeff) < 1e-18) continue;
      const { xMask, zMask, yCount } = parsePauliMasks(term, state.numQubits);
      const expVal = await state.pauliExpectation(xMask, zMask, yCount);
      total += coeff * expVal;
    }
    return total;
  }

  /**
   * Batched circuit evaluation for VQE parameter sweeps, D11 QNN forward/gradients,
   * D8 Classical Shadows / IQAE, and K3 MCWF quantum trajectories.
   */
  async executeBatchExpectation(
    numQubits: number,
    circuits: readonly (readonly CircuitOp[])[],
    hamiltonian: readonly PauliTerm[],
    precision: PrecisionMode = this.precision
  ): Promise<number[]> {
    const state = await this.createState(numQubits, precision);
    const results: number[] = new Array(circuits.length);
    try {
      for (let i = 0; i < circuits.length; i++) {
        if (i > 0) {
          state.reset();
        }
        await this.executeCircuit(state, circuits[i], { flushAtEnd: true });
        results[i] = await this.expectationPauliSum(state, hamiltonian);
      }
      return results;
    } finally {
      state.dispose();
    }
  }

  /**
   * K3 MCWF / Lindblad stochastic trajectory sampler over a persistent GPU state.
   */
  async sampleTrajectories(
    numQubits: number,
    trajectories: readonly (readonly CircuitOp[])[],
    observable: readonly PauliTerm[],
    precision: PrecisionMode = this.precision
  ): Promise<{ mean: number; stderr: number; values: number[] }> {
    const values = await this.executeBatchExpectation(
      numQubits,
      trajectories,
      observable,
      precision
    );
    const n = values.length;
    if (n === 0) return { mean: 0, stderr: 0, values: [] };
    let sum = 0;
    for (const v of values) sum += v;
    const mean = sum / n;
    let varSum = 0;
    for (const v of values) {
      const d = v - mean;
      varSum += d * d;
    }
    const stderr = n > 1 ? Math.sqrt(varSum / (n * (n - 1))) : 0;
    return { mean, stderr, values };
  }

  /**
   * D11 QNN batched <Z> expectation evaluation over a persistent GPU state.
   */
  async expectationZBatch(
    numQubits: number,
    circuits: readonly (readonly CircuitOp[])[],
    targetQubit = 0,
    precision: PrecisionMode = this.precision
  ): Promise<number[]> {
    const state = await this.createState(numQubits, precision);
    const out: number[] = new Array(circuits.length);
    try {
      for (let i = 0; i < circuits.length; i++) {
        if (i > 0) {
          state.reset();
        }
        await this.executeCircuit(state, circuits[i], { flushAtEnd: true });
        out[i] = await state.expectationZ(targetQubit);
      }
      return out;
    } finally {
      state.dispose();
    }
  }

  /**
   * VQE / QAOA / D4 / D11 batched parameterized circuit expectation evaluation.
   */
  async evaluateAnsatzBatch(
    numQubits: number,
    parameterSets: readonly (readonly number[])[],
    buildCircuit: (params: readonly number[]) => readonly CircuitOp[],
    hamiltonian: readonly PauliTerm[],
    precision: PrecisionMode = this.precision
  ): Promise<number[]> {
    const circuits = parameterSets.map((p) => buildCircuit(p));
    return this.executeBatchExpectation(numQubits, circuits, hamiltonian, precision);
  }

  /**
   * Exact parameter-shift gradient for variational circuits (VQE, QAOA, D11 QNN).
   */
  async parameterShiftGradient(
    numQubits: number,
    params: readonly number[],
    buildCircuit: (params: readonly number[]) => readonly CircuitOp[],
    hamiltonian: readonly PauliTerm[],
    shift = Math.PI * 0.5,
    precision: PrecisionMode = this.precision
  ): Promise<number[]> {
    const denom = 2.0 * Math.sin(shift);
    if (Math.abs(denom) < 1e-12) {
      throw new RangeError(`Invalid parameter-shift angle ${shift}: sin(shift) too small`);
    }
    const batchParams: number[][] = [];
    for (let k = 0; k < params.length; k++) {
      const plus = params.slice();
      plus[k] += shift;
      const minus = params.slice();
      minus[k] -= shift;
      batchParams.push(plus, minus);
    }
    const vals = await this.evaluateAnsatzBatch(
      numQubits,
      batchParams,
      buildCircuit,
      hamiltonian,
      precision
    );
    const grads = new Array<number>(params.length);
    for (let k = 0; k < params.length; k++) {
      grads[k] = (vals[2 * k] - vals[2 * k + 1]) / denom;
    }
    return grads;
  }

  /**
   * D8 Classical Shadows / IQAE / QAOA batched shot sampling over a persistent GPU state.
   */
  async sampleBatchShots(
    numQubits: number,
    circuits: readonly (readonly CircuitOp[])[],
    numShots: number,
    seed?: number,
    precision: PrecisionMode = this.precision
  ): Promise<ShotSampleResult[]> {
    const state = await this.createState(numQubits, precision);
    const results: ShotSampleResult[] = new Array(circuits.length);
    try {
      for (let i = 0; i < circuits.length; i++) {
        if (i > 0) {
          state.reset();
        }
        await this.executeCircuit(state, circuits[i], { flushAtEnd: true });
        const itemSeed = seed === undefined ? undefined : (seed + i * 1000003) >>> 0;
        results[i] = await state.sampleShots(numShots, itemSeed);
      }
      return results;
    } finally {
      state.dispose();
    }
  }

  dispose(): void {
    if (this.ownsDeviceContext) {
      this.deviceContext.dispose();
    }
  }
}

/**
 * K0 Dense Statevector Backend implementing Moonlab's state_backend_t vtable semantics
 * (apply_1q, apply_2q, apply_mcx, flush, expectation_pauli, norm_sq, sample)
 * plus optional HostDelegationAdapter forwarding for non-dense K0-K6 / D2-D10 solvers.
 */
export class WebGPUStatevectorBackend {
  readonly kind = 'DENSE_WEBGPU' as const;
  readonly executor: BatchCircuitExecutor;

  constructor(executor: BatchCircuitExecutor) {
    this.executor = executor;
  }

  static async create(
    options: WebGPUDeviceOptions & {
      deviceContext?: WebGPUDeviceContext;
      precision?: PrecisionMode;
      delegation?: HostDelegationAdapter;
    } = {}
  ): Promise<WebGPUStatevectorBackend> {
    const exec = await BatchCircuitExecutor.create(options);
    return new WebGPUStatevectorBackend(exec);
  }

  createState(
    numQubits: number,
    precision?: PrecisionMode
  ): Promise<WebGPUQuantumState> {
    return this.executor.createState(numQubits, precision);
  }

  apply1Q(
    state: WebGPUQuantumState,
    qubit: number,
    matrix2x2: AmplitudeInput
  ): void {
    state.apply1Q(qubit, matrix2x2);
  }

  apply2Q(
    state: WebGPUQuantumState,
    q1: number,
    q2: number,
    matrix4x4: AmplitudeInput
  ): void {
    state.apply2Q(q1, q2, matrix4x4);
  }

  applyMcx(
    state: WebGPUQuantumState,
    controls: readonly number[],
    target: number
  ): void {
    state.mcx(controls, target);
  }

  flush(state: WebGPUQuantumState): void {
    state.flush();
  }

  expectationPauli(state: WebGPUQuantumState, paulis: string): Promise<number> {
    return state.pauliStringExpectation(paulis);
  }

  expectationPauliSum(
    state: WebGPUQuantumState,
    terms: readonly PauliTerm[]
  ): Promise<number> {
    return this.executor.expectationPauliSum(state, terms);
  }

  normSq(state: WebGPUQuantumState): Promise<number> {
    return state.normSq();
  }

  innerProduct(
    a: WebGPUQuantumState,
    b: WebGPUQuantumState
  ): Promise<Complex> {
    return a.innerProduct(b);
  }

  sample(
    state: WebGPUQuantumState,
    numShots: number,
    seed?: number
  ): Promise<ShotSampleResult> {
    return state.sampleShots(numShots, seed);
  }

  get delegation(): HostDelegationAdapter {
    return this.executor.delegation;
  }

  dispose(): void {
    this.executor.dispose();
  }
}

export function createHostDelegationAdapter(
  delegates: Partial<HostDelegationAdapter> = {}
): HostDelegationAdapter {
  return { ...delegates };
}
