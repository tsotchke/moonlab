import { describe, expect, it } from 'vitest';
import {
  Grover,
  VQE,
  createH2Hamiltonian,
  createPauliHamiltonian,
} from '../index';

describe('Grover', () => {
  it('amplifies the marked state natively in WASM', async () => {
    const grover = await Grover.create({ numQubits: 3, markedState: 5 });
    try {
      const result = grover.search();
      expect(result.markedState).toBe(5);
      expect(result.foundState).toBe(5);
      expect(result.oracleCalls).toBe(result.iterations);
      expect(result.successProbability).toBeGreaterThan(0.9);
      expect(result.topStates[0].index).toBe(5);
    } finally {
      grover.dispose();
    }
  });

  it('amplifies a 4-qubit marked state', async () => {
    const grover = await Grover.create({ numQubits: 4, markedState: 11 });
    try {
      const result = grover.search();
      expect(result.markedState).toBe(11);
      expect(result.foundState).toBe(11);
      expect(result.successProbability).toBeGreaterThan(0.9);
      expect(result.probabilities).toHaveLength(16);
    } finally {
      grover.dispose();
    }
  });

  it('rejects invalid marked states', async () => {
    await expect(Grover.create({ numQubits: 3, markedState: 8 })).rejects.toThrow();
  });
});

describe('VQE', () => {
  it('builds an H2 Hamiltonian and optimizes a variational ansatz in WASM', async () => {
    const hamiltonian = createH2Hamiltonian({ bondDistance: 0.74, basis: 'sto-3g' });
    expect(hamiltonian.terms.length).toBeGreaterThan(0);

    const vqe = await VQE.create({
      hamiltonian,
      ansatz: 'uccsd',
      optimizer: 'cobyla',
      maxIterations: 80,
    });

    try {
      const result = vqe.solve();
      expect(result.energy).toBeLessThan(-1.1);
      expect(result.evaluations).toBeGreaterThan(0);
      expect(result.parameters).toHaveLength(1);
      expect(result.probabilities).toHaveLength(4);
      expect(result.topStates.length).toBeGreaterThan(0);
    } finally {
      vqe.dispose();
    }
  });

  it('optimizes an arbitrary 3-qubit Pauli Hamiltonian via WASM VqeSolver', async () => {
    const hamiltonian = createPauliHamiltonian([
      { pauli: 'ZZI', coefficient: -1.0 },
      { pauli: 'IZZ', coefficient: -1.0 },
      { pauli: 'XII', coefficient: -0.5 },
      { pauli: 'IXI', coefficient: -0.5 },
      { pauli: 'IIX', coefficient: -0.5 },
    ]);

    const vqe = await VQE.create({
      hamiltonian,
      ansatz: 'hardware-efficient',
      numLayers: 2,
      optimizer: 'adam',
      learningRate: 0.1,
      maxIterations: 150,
    });

    try {
      const result = vqe.solve();
      expect(result.energy).toBeLessThan(-2.0);
      expect(result.probabilities).toHaveLength(8);
      expect(result.parameters.length).toBe(12);
      expect(result.topStates.length).toBeGreaterThan(0);
    } finally {
      vqe.dispose();
    }
  });
});
