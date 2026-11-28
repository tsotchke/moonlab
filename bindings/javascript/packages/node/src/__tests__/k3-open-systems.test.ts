import { describe, expect, it } from 'vitest';
import {
  grapeEvalGrad,
  grapeOptimize,
  heomEvolve,
  krotovOptimize,
  lindbladEvolve,
  mcwfEvolve,
  nvMagnetometryRamsey,
  qfiDensityMatrix,
  spinSqueezingWineland,
  tempoSpinBoson,
} from '../index.js';

describe('K3 Open-System Dynamics, Pulse Control & Quantum Metrology', () => {
  it('evolves 1Q amplitude damping under Lindblad and MCWF with matching decay', () => {
    const H = new Float64Array(8); // zero Hamiltonian
    const gamma = 0.5;
    const sqrtGamma = Math.sqrt(gamma);
    // L = sqrt(gamma) |0><1| (row 0, col 1)
    const cOp = new Float64Array([
      0, 0, sqrtGamma, 0,
      0, 0, 0, 0,
    ]);
    // |1><1|
    const rhoInit = new Float64Array([
      0, 0, 0, 0,
      0, 0, 1, 0,
    ]);
    const dt = 0.02;
    const steps = 50; // t = 1.0 => exp(-0.5 * 1.0) = 0.60653
    const rhoLind = lindbladEvolve(2, H, [cOp], rhoInit, dt, steps);
    const expectedExcited = Math.exp(-gamma * dt * steps);
    expect(rhoLind[6]).toBeCloseTo(expectedExcited, 3);
    expect(rhoLind[0] + rhoLind[6]).toBeCloseTo(1.0, 10);

    const psiInit = new Float64Array([0, 0, 1, 0]); // |1>
    const rhoMcwf = mcwfEvolve(2, H, [cOp], psiInit, dt, steps, 400, 42n);
    expect(rhoMcwf[0] + rhoMcwf[6]).toBeCloseTo(1.0, 6);
    expect(Math.abs(rhoMcwf[6] - expectedExcited)).toBeLessThan(0.08);
  });

  it('runs non-Markovian HEOM & TEMPO spin-boson solvers', () => {
    const H = new Float64Array([
      0.5, 0, 0, 0,
      0, 0, -0.5, 0,
    ]);
    const Q = new Float64Array([
      0.5, 0, 0, 0,
      0, 0, -0.5, 0,
    ]);
    const rhoInit = new Float64Array([
      1, 0, 0, 0,
      0, 0, 0, 0,
    ]);
    const rhoHeom = heomEvolve(2, H, Q, 0.05, -0.01, 1.0, 2, rhoInit, 0.05, 10);
    expect(rhoHeom[0] + rhoHeom[6]).toBeCloseTo(1.0, 4);

    const rhoTempo = tempoSpinBoson(0.0, 1.0, 0.05, 5.0, 2.0, 0.05, 10, 4, rhoInit);
    expect(rhoTempo[0] + rhoTempo[6]).toBeCloseTo(1.0, 4);
  });

  it('optimizes 1Q X gate via GRAPE & state transfer via Krotov, and evaluates QFI/Wineland/NV metrology', () => {
    const Hdrift = new Float64Array(8);
    // Pauli X control Hamiltonian: 0.5 * X
    const Hx = new Float64Array([
      0, 0, 0.5, 0,
      0.5, 0, 0, 0,
    ]);
    // Target X gate
    const Ux = new Float64Array([
      0, 0, 1, 0,
      1, 0, 0, 0,
    ]);
    const nSlices = 10;
    const dt = 0.2;
    const uGrape = new Float64Array(nSlices).fill(0.5);
    const gradCheck = grapeEvalGrad(2, Hdrift, [Hx], Ux, nSlices, dt, uGrape);
    expect(gradCheck.grad.length).toBe(nSlices);
    expect(gradCheck.fidelity).toBeGreaterThanOrEqual(0);

    const opt = grapeOptimize(2, Hdrift, [Hx], Ux, nSlices, dt, 80, 1.0, 0.999, uGrape);
    expect(opt.finalFidelity).toBeGreaterThan(0.99);

    const psi0 = new Float64Array([1, 0, 0, 0]);
    const psi1 = new Float64Array([0, 0, 1, 0]);
    const uKrotov = new Float64Array(nSlices).fill(0.4);
    const kFid = krotovOptimize(2, Hdrift, [Hx], psi0, psi1, nSlices, dt, 40, 0.5, uKrotov);
    expect(kFid).toBeGreaterThan(0.95);

    // QFI of |+> with generator 0.5 * Z -> F_Q = 1.0
    const rhoPlus = new Float64Array([
      0.5, 0, 0.5, 0,
      0.5, 0, 0.5, 0,
    ]);
    const genZ = new Float64Array([
      0.5, 0, 0, 0,
      0, 0, -0.5, 0,
    ]);
    const qfi = qfiDensityMatrix(2, rhoPlus, genZ);
    expect(qfi.qfi).toBeCloseTo(1.0, 8);
    expect(qfi.qcrbSingleShot).toBeCloseTo(1.0, 8);

    // Wineland squeezing < 1 when var < N/4
    expect(spinSqueezingWineland(100, 50, 10)).toBeCloseTo((100 * 10) / (50 * 50), 12);

    const nv = nvMagnetometryRamsey(2e-6, 200e-6, 0.03, 0.05, 5e-6, 1);
    expect(nv.dcRamseyTPerRtHz).toBeGreaterThan(0);
    expect(nv.acCpmgTPerRtHz).toBeLessThan(nv.dcRamseyTPerRtHz);
  });

  it('throws cleanly on undersized GRAPE buffers instead of over-reading', () => {
    const Hx = new Float64Array([0, 0, 0.5, 0, 0.5, 0, 0, 0]);
    expect(() =>
      grapeEvalGrad(2, new Float64Array(1), [Hx], new Float64Array(1), 2, 0.1, new Float64Array(2))
    ).toThrow();
  });
});
