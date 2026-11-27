import {
  QuantumState,
  PauliHamiltonian,
  VqeSolver,
  OptimizerType,
  resolveOptimizer,
  type OptimizerName,
  type AnsatzName,
  type MoonlabModule,
} from '@tsotchkecorp/moonlab';

export type TopState = {
  index: number;
  bitstring: string;
  probability: number;
};

export type GroverOptions = {
  numQubits: number;
  markedState: number;
  iterations?: number;
};

export type GroverResult = {
  foundState: number;
  markedState: number;
  successProbability: number;
  iterations: number;
  oracleCalls: number;
  probabilities: Float64Array;
  topStates: TopState[];
};

type GroverWasmModule = MoonlabModule & {
  _grover_optimal_iterations: (numQubits: number) => number;
  _grover_iteration?: (statePtr: number, markedState: bigint) => number;
  _grover_oracle?: (statePtr: number, markedState: bigint) => number;
  _grover_diffusion?: (statePtr: number) => number;
};

type VqeApplyWasmModule = MoonlabModule & {
  _vqe_create_hardware_efficient_ansatz: (numQubits: number, numLayers: number) => number;
  _vqe_create_uccsd_ansatz: (numQubits: number, numElectrons: number) => number;
  _vqe_ansatz_free: (ansatzPtr: number) => void;
  _vqe_apply_ansatz: (statePtr: number, ansatzPtr: number) => number;
  HEAPF64: Float64Array;
  HEAPU32: Uint32Array;
};

// wasm32 struct field offsets pinned to src/algorithms/vqe.h:
//   pauli_hamiltonian_t:
//     0  size_t   num_qubits
//     4  size_t   num_terms
//     8  ptr      terms
//    16  double   nuclear_repulsion
//    24  ptr      molecule_name
//    32  double   bond_distance
//    40  uint64_t hf_reference
//   vqe_ansatz_t:
//    12  size_t   num_parameters
//    16  double*  parameters
const HAM_OFF_NUCLEAR_REPULSION = 16;
const HAM_OFF_HF_REFERENCE = 40;
const ANSATZ_OFF_NUM_PARAMETERS = 12;
const ANSATZ_OFF_PARAMETERS = 16;

const MAX_WASM_QUBITS = 26;
const HARTREE_TO_KCAL_MOL = 627.5094740631;

function validateQubitCount(numQubits: number): void {
  if (!Number.isInteger(numQubits) || numQubits < 1 || numQubits > MAX_WASM_QUBITS) {
    throw new Error(`numQubits must be an integer between 1 and ${MAX_WASM_QUBITS}`);
  }
}

function validateBasisState(label: string, basisState: number, stateDim: number): void {
  if (!Number.isInteger(basisState) || basisState < 0 || basisState >= stateDim) {
    throw new Error(`${label} must be an integer between 0 and ${stateDim - 1}`);
  }
}

function bitstring(index: number, numQubits: number): string {
  return index.toString(2).padStart(numQubits, '0');
}

function topStates(probabilities: Float64Array | number[], numQubits: number, limit = 8): TopState[] {
  return Array.from(probabilities, (probability, index) => ({
    index,
    bitstring: bitstring(index, numQubits),
    probability,
  }))
    .sort((a, b) => b.probability - a.probability)
    .slice(0, limit);
}

function maxProbabilityState(probabilities: Float64Array): number {
  let best = 0;
  for (let i = 1; i < probabilities.length; i++) {
    if (probabilities[i] > probabilities[best]) best = i;
  }
  return best;
}

export class Grover {
  private state: QuantumState;
  private wasm: GroverWasmModule;

  private constructor(
    private readonly numQubits: number,
    private readonly markedState: number,
    private readonly configuredIterations: number | undefined,
    state: QuantumState,
    wasm: GroverWasmModule
  ) {
    this.state = state;
    this.wasm = wasm;
  }

  static async create(options: GroverOptions): Promise<Grover> {
    validateQubitCount(options.numQubits);
    const stateDim = 2 ** options.numQubits;
    validateBasisState('markedState', options.markedState, stateDim);
    if (
      options.iterations !== undefined &&
      (!Number.isInteger(options.iterations) || options.iterations < 0)
    ) {
      throw new Error('iterations must be a non-negative integer');
    }

    const state = await QuantumState.create({ numQubits: options.numQubits });
    const wasm = state._internal_module() as unknown as GroverWasmModule;
    return new Grover(options.numQubits, options.markedState, options.iterations, state, wasm);
  }

  /**
   * Execute Grover search natively inside the WASM statevector with zero
   * per-iteration WASM<->JS amplitude copies.
   */
  search(): GroverResult {
    const iterations =
      this.configuredIterations ??
      Math.max(1, this.wasm._grover_optimal_iterations(this.numQubits));

    this.state.reset();
    for (let qubit = 0; qubit < this.numQubits; qubit++) {
      this.state.h(qubit);
    }

    const statePtr = this.state._internal_state_pointer();
    const marked = BigInt(this.markedState);
    for (let step = 0; step < iterations; step++) {
      if (typeof this.wasm._grover_iteration === 'function') {
        const err = this.wasm._grover_iteration(statePtr, marked);
        if (err !== 0) {
          throw new Error(`grover_iteration failed with error code ${err}`);
        }
      } else if (
        typeof this.wasm._grover_oracle === 'function' &&
        typeof this.wasm._grover_diffusion === 'function'
      ) {
        const oracleErr = this.wasm._grover_oracle(statePtr, marked);
        if (oracleErr !== 0) {
          throw new Error(`grover_oracle failed with error code ${oracleErr}`);
        }
        const diffErr = this.wasm._grover_diffusion(statePtr);
        if (diffErr !== 0) {
          throw new Error(`grover_diffusion failed with error code ${diffErr}`);
        }
      } else {
        throw new Error('WASM module is missing native Grover exports (_grover_iteration/_grover_oracle/_grover_diffusion)');
      }
    }

    const probabilities = this.state.getProbabilities();
    return {
      foundState: maxProbabilityState(probabilities),
      markedState: this.markedState,
      successProbability: probabilities[this.markedState],
      iterations,
      oracleCalls: iterations,
      probabilities,
      topStates: topStates(probabilities, this.numQubits),
    };
  }

  dispose(): void {
    this.state.dispose();
  }
}

export type PauliTerm = {
  pauli: string;
  coefficient: number;
};

export type PauliHamiltonianSpec = {
  numQubits?: number;
  terms: PauliTerm[];
  nuclearRepulsion?: number;
  referenceEnergyHartree?: number;
  hfReference?: number;
  molecule?: string;
  bondDistance?: number;
  basis?: string;
  /** @internal Use built-in C molecular Hamiltonian constructor when true. */
  useNativeMolecular?: boolean;
};

export type MolecularHamiltonian = {
  molecule: 'H2' | 'LiH' | 'H2O' | (string & {});
  numQubits?: number;
  bondDistance: number;
  basis: string;
  nuclearRepulsion: number;
  referenceEnergyHartree: number;
  hfReference?: number;
  terms: PauliTerm[];
  useNativeMolecular?: boolean;
};

export type H2HamiltonianOptions = {
  bondDistance?: number;
  basis?: 'sto-3g';
};

export function createH2Hamiltonian(options: H2HamiltonianOptions = {}): MolecularHamiltonian {
  const bondDistance = options.bondDistance ?? 0.74;
  const basis = options.basis ?? 'sto-3g';
  if (basis !== 'sto-3g') {
    throw new Error('Only the sto-3g basis is currently available for H2');
  }
  if (!Number.isFinite(bondDistance) || bondDistance <= 0) {
    throw new Error('bondDistance must be a positive finite number');
  }

  const stretch = bondDistance - 0.7414;
  const referenceEnergyHartree = -1.1372838344885023 + 0.65 * stretch * stretch;
  const nuclearRepulsion = (0.715104339 * 0.7414) / bondDistance;

  return {
    molecule: 'H2',
    numQubits: 2,
    bondDistance,
    basis,
    nuclearRepulsion,
    referenceEnergyHartree,
    hfReference: 0x2,
    useNativeMolecular: true,
    terms: [
      { pauli: 'II', coefficient: -1.0523732 },
      { pauli: 'IZ', coefficient: 0.39793742 },
      { pauli: 'ZI', coefficient: -0.39793742 },
      { pauli: 'ZZ', coefficient: -0.0112801 },
      { pauli: 'XX', coefficient: 0.1809312 },
    ],
  };
}

export function createLiHHamiltonian(bondDistance = 1.5949): MolecularHamiltonian {
  if (!Number.isFinite(bondDistance) || bondDistance <= 0) {
    throw new Error('bondDistance must be a positive finite number');
  }
  return {
    molecule: 'LiH',
    numQubits: 4,
    bondDistance,
    basis: '6-31g',
    nuclearRepulsion: 0.995317634356 * (1.5949 / bondDistance),
    referenceEnergyHartree: -7.88168,
    hfReference: 0x7,
    useNativeMolecular: true,
    terms: [],
  };
}

export function createH2OHamiltonian(): MolecularHamiltonian {
  return {
    molecule: 'H2O',
    numQubits: 8,
    bondDistance: 0.9584,
    basis: 'sto-3g',
    nuclearRepulsion: 9.18953443,
    referenceEnergyHartree: -75.01298,
    hfReference: 0x0,
    useNativeMolecular: true,
    terms: [],
  };
}

export function createPauliHamiltonian(
  terms: PauliTerm[],
  options: Omit<PauliHamiltonianSpec, 'terms'> = {}
): PauliHamiltonianSpec {
  if (!Array.isArray(terms) || terms.length === 0) {
    throw new Error('Pauli Hamiltonian requires at least one term');
  }
  const numQubits = options.numQubits ?? terms[0].pauli.length;
  validateQubitCount(numQubits);
  for (const term of terms) {
    if (typeof term.pauli !== 'string' || term.pauli.length !== numQubits) {
      throw new Error(`Every Pauli string must have length ${numQubits}`);
    }
    if (!/^[IXYZ]+$/.test(term.pauli)) {
      throw new Error(`Invalid Pauli string '${term.pauli}'; only I, X, Y, Z are permitted`);
    }
    if (!Number.isFinite(term.coefficient)) {
      throw new Error('Pauli term coefficients must be finite numbers');
    }
  }
  return {
    ...options,
    numQubits,
    terms,
    useNativeMolecular: false,
  };
}

export type VQEOptimizerOption = OptimizerName | OptimizerType | 'grid';

export type VQEOptions = {
  hamiltonian: MolecularHamiltonian | PauliHamiltonianSpec;
  ansatz?: AnsatzName;
  numLayers?: number;
  numElectrons?: number;
  optimizer?: VQEOptimizerOption;
  maxIterations?: number;
  tolerance?: number;
  learningRate?: number;
};

export type VQEResult = {
  energy: number;
  energyHartree: number;
  referenceEnergyHartree: number;
  chemicalAccuracy: number;
  chemicalAccuracyKcalMol: number;
  convergedToChemicalAccuracy: boolean;
  converged: boolean;
  iterations: number;
  evaluations: number;
  parameters: Float64Array;
  probabilities: Float64Array;
  topStates: TopState[];
};

function mapOptimizerOption(opt: VQEOptimizerOption | undefined): OptimizerType {
  if (opt === undefined) return OptimizerType.Adam;
  if (typeof opt === 'string' && opt.trim().toLowerCase() === 'grid') {
    // Preserve backward compatibility with callers passing legacy 'grid' by
    // delegating to WASM COBYLA (gradient-free) optimization.
    return OptimizerType.Cobyla;
  }
  return resolveOptimizer(opt as OptimizerType | OptimizerName);
}

function defaultHfReference(numQubits: number, numElectrons: number): number {
  const occ = Math.max(0, Math.min(numQubits, numElectrons));
  return occ >= 31 ? 0x7fffffff : (1 << occ) - 1;
}

export class VQE {
  private disposed = false;

  private constructor(
    private readonly numQubits: number,
    private readonly ansatzName: 'uccsd' | 'hardware_efficient',
    private readonly numLayers: number,
    private readonly numElectrons: number,
    private readonly hfReference: number,
    private readonly referenceEnergyHartree: number,
    private readonly wasmHamiltonian: PauliHamiltonian,
    private readonly solver: VqeSolver,
    private readonly state: QuantumState,
    private readonly wasm: VqeApplyWasmModule
  ) {}

  static async create(options: VQEOptions): Promise<VQE> {
    const spec = options.hamiltonian;
    if (!spec) {
      throw new Error('hamiltonian is required');
    }
    const maxIterations = options.maxIterations ?? 200;
    if (!Number.isInteger(maxIterations) || maxIterations < 1) {
      throw new Error('maxIterations must be a positive integer');
    }

    const rawAnsatz = (options.ansatz ?? (spec.molecule ? 'uccsd' : 'hardware_efficient'))
      .trim()
      .toLowerCase();
    const ansatzName: 'uccsd' | 'hardware_efficient' =
      rawAnsatz === 'uccsd' ? 'uccsd' : 'hardware_efficient';
    if (
      rawAnsatz !== 'uccsd' &&
      rawAnsatz !== 'hardware_efficient' &&
      rawAnsatz !== 'hardware-efficient' &&
      rawAnsatz !== 'hea'
    ) {
      throw new Error(`Unknown ansatz '${options.ansatz}'. Valid: 'hardware-efficient', 'uccsd'`);
    }

    let wasmHamiltonian: PauliHamiltonian;
    let numQubits: number;
    let hfReference = spec.hfReference ?? 0;

    if (spec.useNativeMolecular && spec.molecule === 'H2') {
      wasmHamiltonian = await PauliHamiltonian.h2(spec.bondDistance ?? 0.74);
      numQubits = wasmHamiltonian.numQubits;
      hfReference = spec.hfReference ?? 0x2;
    } else if (spec.useNativeMolecular && spec.molecule === 'LiH') {
      wasmHamiltonian = await PauliHamiltonian.lih(spec.bondDistance ?? 1.5949);
      numQubits = wasmHamiltonian.numQubits;
      hfReference = spec.hfReference ?? 0x7;
    } else if (spec.useNativeMolecular && spec.molecule === 'H2O') {
      wasmHamiltonian = await PauliHamiltonian.h2o();
      numQubits = wasmHamiltonian.numQubits;
      hfReference = spec.hfReference ?? 0x0;
    } else {
      if (!Array.isArray(spec.terms) || spec.terms.length === 0) {
        throw new Error('Custom Pauli Hamiltonian requires a non-empty terms array');
      }
      numQubits = spec.numQubits ?? spec.terms[0].pauli.length;
      validateQubitCount(numQubits);
      const builder = await PauliHamiltonian.builder(numQubits, spec.terms.length);
      for (const term of spec.terms) {
        if (term.pauli.length !== numQubits) {
          throw new Error(`Pauli term '${term.pauli}' length does not match numQubits=${numQubits}`);
        }
        builder.addTerm(term.coefficient, term.pauli);
      }
      wasmHamiltonian = builder.build();
    }

    const numLayers = options.numLayers ?? 2;
    const numElectrons = options.numElectrons ?? Math.max(1, Math.floor(numQubits / 2));

    // For custom Hamiltonians using UCCSD without an explicit hfReference,
    // populate the low-orbital occupation bitstring so Givens excitations act
    // inside the requested particle-number sector instead of |0...0>.
    if (ansatzName === 'uccsd' && !spec.useNativeMolecular && spec.hfReference === undefined) {
      hfReference = defaultHfReference(numQubits, numElectrons);
    }

    const state = await QuantumState.create({ numQubits });
    const wasm = state._internal_module() as unknown as VqeApplyWasmModule;

    if (!spec.useNativeMolecular) {
      const hamPtr = wasmHamiltonian._internal_ptr();
      if (spec.nuclearRepulsion !== undefined) {
        wasm.HEAPF64[(hamPtr + HAM_OFF_NUCLEAR_REPULSION) >> 3] = spec.nuclearRepulsion;
      }
      if (hfReference !== 0) {
        const hfBig = BigInt(hfReference);
        wasm.HEAPU32[(hamPtr + HAM_OFF_HF_REFERENCE) >> 2] = Number(hfBig & 0xffffffffn);
        wasm.HEAPU32[(hamPtr + HAM_OFF_HF_REFERENCE + 4) >> 2] = Number((hfBig >> 32n) & 0xffffffffn);
      }
    }

    const optimizer = mapOptimizerOption(options.optimizer);
    let solver: VqeSolver;
    try {
      solver = await VqeSolver.create(wasmHamiltonian, {
        ansatz: ansatzName,
        numLayers,
        numElectrons,
        optimizer,
        maxIterations,
        tolerance: options.tolerance,
        learningRate: options.learningRate,
      });
    } catch (err) {
      state.dispose();
      wasmHamiltonian.dispose();
      throw err;
    }

    let referenceEnergyHartree = spec.referenceEnergyHartree;
    if (referenceEnergyHartree === undefined || !Number.isFinite(referenceEnergyHartree)) {
      referenceEnergyHartree =
        numQubits <= 10 ? wasmHamiltonian.exactGroundStateEnergy() : Number.NaN;
    }

    return new VQE(
      numQubits,
      ansatzName,
      numLayers,
      numElectrons,
      hfReference,
      referenceEnergyHartree,
      wasmHamiltonian,
      solver,
      state,
      wasm
    );
  }

  /**
   * Run the N-qubit variational optimization natively in WASM and compute
   * final state probabilities at the converged parameters.
   */
  solve(): VQEResult {
    if (this.disposed) {
      throw new Error('VQE instance has been disposed');
    }

    const solved = this.solver.solve();
    const probabilities = this.evaluateProbabilities(solved.optimalParameters);
    const refEnergy = Number.isFinite(this.referenceEnergyHartree)
      ? this.referenceEnergyHartree
      : solved.groundStateEnergy;
    const chemicalAccuracyKcalMol =
      Math.abs(solved.groundStateEnergy - refEnergy) * HARTREE_TO_KCAL_MOL;

    return {
      energy: solved.groundStateEnergy,
      energyHartree: solved.groundStateEnergy,
      referenceEnergyHartree: refEnergy,
      chemicalAccuracy: chemicalAccuracyKcalMol,
      chemicalAccuracyKcalMol,
      convergedToChemicalAccuracy: chemicalAccuracyKcalMol <= 1.0,
      converged: solved.converged,
      iterations: solved.iterations,
      evaluations: Math.max(1, solved.iterations),
      parameters: solved.optimalParameters,
      probabilities,
      topStates: topStates(probabilities, this.numQubits),
    };
  }

  /**
   * Evaluate `<psi(parameters) | H | psi(parameters)>` directly in WASM.
   */
  computeEnergy(parameters: Float64Array): number {
    if (this.disposed) {
      throw new Error('VQE instance has been disposed');
    }
    return this.solver.computeEnergy(parameters);
  }

  private evaluateProbabilities(parameters: Float64Array): Float64Array {
    this.state.reset();
    for (let q = 0; q < this.numQubits; q++) {
      if ((this.hfReference >> q) & 1) {
        this.state.x(q);
      }
    }

    const ansatzPtr =
      this.ansatzName === 'uccsd'
        ? this.wasm._vqe_create_uccsd_ansatz(this.numQubits, this.numElectrons)
        : this.wasm._vqe_create_hardware_efficient_ansatz(this.numQubits, this.numLayers);

    if (!ansatzPtr) {
      throw new Error('Failed to construct WASM ansatz for final state evaluation');
    }

    try {
      const nParams = this.wasm.HEAPU32[(ansatzPtr + ANSATZ_OFF_NUM_PARAMETERS) >> 2];
      const paramsPtr = this.wasm.HEAPU32[(ansatzPtr + ANSATZ_OFF_PARAMETERS) >> 2];
      const count = Math.min(nParams, parameters.length);
      const base = paramsPtr >> 3;
      for (let i = 0; i < count; i++) {
        this.wasm.HEAPF64[base + i] = parameters[i];
      }
      const err = this.wasm._vqe_apply_ansatz(this.state._internal_state_pointer(), ansatzPtr);
      if (err !== 0) {
        throw new Error(`vqe_apply_ansatz failed with error code ${err}`);
      }
      return this.state.getProbabilities();
    } finally {
      this.wasm._vqe_ansatz_free(ansatzPtr);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.state.dispose();
    this.solver.dispose();
    this.wasmHamiltonian.dispose();
  }
}

export const VERSION = '1.4.0';
