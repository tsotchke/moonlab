import { describe, expect, it } from 'vitest';
import {
  CryptoTarget,
  estimateCryptanalysis,
  IrCircuit,
  IrOpKind,
  NonDenseState,
  StateRep,
  synthesizeRzCliffordT,
} from '../index.js';

describe('K5 Circuit IR, QASM3, QIR, ZX, Gridsynth, SABRE, QCEC, FTQC QRE & D1', () => {
  it('parses/emits OpenQASM 3, emits LLVM QIR, and executes dynamic mid-circuit control on K0', () => {
    const qasm = [
      'OPENQASM 3.0;',
      'qubit[2] q;',
      'bit[2] c;',
      'x q[0];',
      'c[0] = measure q[0];',
      'if (c[0] == 1) x q[1];',
      'c[1] = measure q[1];',
    ].join('\n');

    const ir = IrCircuit.parseQasm3(qasm);
    const nd = NonDenseState.create(2, StateRep.SPARSE);
    try {
      expect(ir.info().numQubits).toBe(2);
      const emittedQasm = ir.emitQasm3();
      expect(emittedQasm).toContain('OPENQASM 3.0');
      const qir = ir.emitQir('bell_dyn');
      expect(qir).toContain('define');
      expect(qir).toContain('ret');

      const cbits = ir.executeK0(nd, 42n);
      expect(cbits[0]).toBe(1);
      expect(cbits[1]).toBe(1);
    } finally {
      ir.dispose();
      nd.dispose();
    }
  });

  it('optimizes T gates via ZX, synthesizes Rz to Clifford+T, routes SABRE, checks equivalence, and estimates QRE/D1', () => {
    const c1 = IrCircuit.create(3, 0);
    c1.append({ kind: IrOpKind.H, qubits: [0] })
      .append({ kind: IrOpKind.T, qubits: [0] })
      .append({ kind: IrOpKind.TDG, qubits: [0] })
      .append({ kind: IrOpKind.Z, qubits: [0] })
      .append({ kind: IrOpKind.H, qubits: [0] })
      .append({ kind: IrOpKind.CX, qubits: [0, 2] });

    const c2 = IrCircuit.create(3, 0);
    c2.append({ kind: IrOpKind.X, qubits: [0] })
      .append({ kind: IrOpKind.CX, qubits: [0, 2] });

    try {
      const opt = c1.optimizeZx();
      try {
        expect(opt.stats.tCountBefore).toBe(2);
        expect(opt.stats.tCountAfter).toBe(0);
        expect(opt.stats.cancellations).toBeGreaterThanOrEqual(1);
      } finally {
        opt.circuit.dispose();
      }

      // Check equivalence: H T Tdg Z H == X (3 qubits <= 10 safe bound)
      const eq = c1.checkEquivalence(c2);
      expect(eq.equivalent).toBe(true);
      expect(eq.processFidelity).toBeCloseTo(1.0, 8);

      // SABRE routing on 3-qubit line 0-1-2 (<= 64 safe bound)
      const routed = c1.routeSabre(3, [0, 1], [1, 2], 0.005);
      try {
        expect(routed.finalLayout.length).toBe(3);
      } finally {
        routed.circuit.dispose();
      }

      const qre = c1.estimateFtqcResources(1e-3, 1.0, 1e-6);
      expect(qre.logicalQubits).toBeGreaterThanOrEqual(3);
      expect(qre.codeDistance).toBeGreaterThanOrEqual(3);
      expect(qre.physQubitsSurface15to1).toBeGreaterThan(0);
    } finally {
      c1.dispose();
      c2.dispose();
    }

    const rz = synthesizeRzCliffordT(0.37, 1e-4);
    expect(rz.tCount).toBeGreaterThan(0);
    expect(rz.synthesisError).toBeLessThanOrEqual(1e-4);

    const rsa2048 = estimateCryptanalysis(CryptoTarget.SHOR_RSA, 2048, 40);
    expect(rsa2048.logicalQubits).toBeGreaterThan(4000);
    expect(rsa2048.physQubits1e3).toBeGreaterThan(1e6);
  });

  it('throws RangeError on out-of-bounds IR qubits, invalid arity, invalid SABRE topology, and invalid equivalence permutations', () => {
    const a = IrCircuit.create(3, 1);
    const b = IrCircuit.create(3, 1);
    try {
      expect(() => a.append({ kind: IrOpKind.H, qubits: [999] })).toThrow(RangeError);
      expect(() => a.append({ kind: IrOpKind.CX, qubits: [0, 0] })).toThrow(RangeError);
      expect(() => a.append({ kind: IrOpKind.CX, qubits: [0] })).toThrow(RangeError);
      expect(() => a.append({ kind: IrOpKind.MEASURE, qubits: [0], cbit: 5 })).toThrow(RangeError);

      expect(() => a.routeSabre(2, [0], [1])).toThrow(RangeError);
      expect(() => a.routeSabre(3, [0, 1], [1, 99])).toThrow(RangeError);

      expect(() => a.checkEquivalence(b, [0])).toThrow(RangeError);
      expect(() => a.checkEquivalence(b, [99999, 0, 1])).toThrow(RangeError);
      expect(() => a.checkEquivalence(b, [0, 0, 1])).toThrow(RangeError);
    } finally {
      a.dispose();
      b.dispose();
    }
  });
});
