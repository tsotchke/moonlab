/**
 * @tsotchkecorp/moonlab-webgpu public types and K0-K6 / D2-D10 contracts
 */

export type PrecisionMode = 'df64' | 'f32';

export interface Complex {
  real: number;
  imag: number;
}

export type AmplitudeInput = Float64Array | readonly Complex[];

export interface WebGPUAdapterMetadata {
  vendor: string;
  architecture: string;
  device: string;
  description: string;
}

export interface WebGPUCapabilities {
  maxBufferSize: number;
  maxStorageBufferBindingSize: number;
  minUniformBufferOffsetAlignment: number;
  minStorageBufferOffsetAlignment: number;
  maxComputeWorkgroupStorageSize: number;
  maxComputeInvocationsPerWorkgroup: number;
  maxComputeWorkgroupSizeX: number;
  maxComputeWorkgroupsPerDimension: number;
  maxQubitsDF64: number;
  maxQubitsF32: number;
  features: string[];
  adapterInfo: WebGPUAdapterMetadata;
}

export interface WebGPUDeviceOptions {
  adapter?: GPUAdapter;
  device?: GPUDevice;
  powerPreference?: GPUPowerPreference;
  forceDawnNode?: boolean;
  dawnArgs?: string[];
}

export interface WebGPUDeviceContext {
  device: GPUDevice;
  adapter: GPUAdapter | null;
  source: 'injected' | 'navigator' | 'dawn-node';
  capabilities: WebGPUCapabilities;
  dispose(): void;
}

export interface WebGPUQuantumStateOptions {
  deviceContext?: WebGPUDeviceContext;
  device?: GPUDevice;
  precision?: PrecisionMode;
  uniformRingSlots?: number;
}

export interface QuantumStateStats {
  commandEncoderSubmits: number;
  readbackCount: number;
  intermediateReadbacks: number;
  queuedGateCount: number;
  ringFlushes: number;
  totalDispatches: number;
}

export interface DispatchGrid {
  wgX: number;
  wgY: number;
  totalWorkgroups: number;
}

export type SingleQubitGateName =
  | 'h'
  | 'x'
  | 'y'
  | 'z'
  | 's'
  | 'sdg'
  | 't'
  | 'tdg';

export type ParameterizedGateName = 'rx' | 'ry' | 'rz' | 'phase' | 'u3';

export type TwoQubitGateName =
  | 'cnot'
  | 'cx'
  | 'cz'
  | 'cy'
  | 'swap'
  | 'cphase'
  | 'cp'
  | 'crx'
  | 'cry'
  | 'crz';

export type ThreeQubitGateName = 'toffoli' | 'ccx' | 'fredkin' | 'cswap';

export type MultiQubitGateName =
  | 'mcx'
  | 'mcz'
  | 'hadamard_all'
  | 'qft'
  | 'iqft';

export interface CircuitOp {
  type:
    | SingleQubitGateName
    | ParameterizedGateName
    | TwoQubitGateName
    | ThreeQubitGateName
    | MultiQubitGateName
    | 'apply1q'
    | 'apply2q'
    | 'grover_oracle'
    | 'grover_diffusion'
    | 'measure'
    | 'reset'
    | 'barrier';
  qubit?: number;
  control?: number;
  target?: number;
  controls?: number[];
  qubits?: number[];
  params?: number[];
  param?: number;
  matrix?: Float64Array | readonly Complex[];
  markedState?: number;
  classicalBit?: number;
  condCbit?: number;
  condVal?: number;
  randomValue?: number;
}

export interface MeasurementRecord {
  qubit: number;
  classicalBit: number;
  outcome: 0 | 1;
}

export interface CircuitExecutionResult {
  classicalBits: Record<number, 0 | 1>;
  measurements: MeasurementRecord[];
  stats: QuantumStateStats;
}

export interface PauliTerm {
  /** Pauli string ordered qubit 0..n-1 or sparse operator map */
  paulis?: string;
  xMask?: number;
  zMask?: number;
  yCount?: number;
  coeffReal?: number;
  coeffImag?: number;
}

export interface ShotSampleResult {
  counts: Map<number, number>;
  samples: Uint32Array;
}

export interface MpsThetaResult {
  theta: Float64Array;
  chiL: number;
  chiR: number;
}

/**
 * Clean host-delegation boundary for symbolic, sparse, QEC decoder,
 * compiler IR, PQC, and domain-specific K0-K6 / D2-D10 solvers
 * (implemented by @tsotchkecorp/moonlab WASM or @tsotchkecorp/moonlab-node).
 */
export interface HostDelegationAdapter {
  nondenseK0?: {
    supportsBackend(kind: string): boolean;
    execute(request: unknown): Promise<unknown>;
  };
  pauliSparseK1?: {
    commutator(a: unknown, b: unknown): Promise<unknown>;
    evolveHeisenberg(request: unknown): Promise<unknown>;
  };
  tnFrontierK2?: {
    contractHypergraph(request: unknown): Promise<unknown>;
    planContraction(request: unknown): Promise<unknown>;
  };
  openSystemsK3?: {
    lindbladStep(request: unknown): Promise<unknown>;
    computeQfi(request: unknown): Promise<unknown>;
  };
  qecDecodersK4?: {
    decodeLdpc(request: unknown): Promise<unknown>;
    decodeMwpm(request: unknown): Promise<unknown>;
  };
  circuitIrK5?: {
    parseOpenQasm3(source: string): Promise<CircuitOp[]>;
    optimizeZx(ops: CircuitOp[]): Promise<CircuitOp[]>;
  };
  pqcK6?: {
    keygen(algorithm: string): Promise<unknown>;
    sign(algorithm: string, msg: Uint8Array, sk: Uint8Array): Promise<Uint8Array>;
    verify(algorithm: string, msg: Uint8Array, sig: Uint8Array, pk: Uint8Array): Promise<boolean>;
  };
  domainsD2toD10?: {
    solveDomainTask(domain: string, task: string, payload: unknown): Promise<unknown>;
  };
}
