import { describe, expect, it } from 'vitest';
import { Circuit, QuantumState } from '../index.js';

describe('Per-Handle Single-Writer Lock (MOONLAB_ERR_BUSY)', () => {
  it('rejects overlapping sync and async operations while async work is in flight', async () => {
    const state = QuantumState.createSync(14);
    try {
      const c = new Circuit(14);
      for (let layer = 0; layer < 40; layer++) {
        for (let q = 0; q < 14; q++) {
          c.rx(q, 0.1 * (layer + 1));
        }
        for (let q = 0; q < 13; q++) {
          c.cnot(q, q + 1);
        }
      }
      const batch = c.toBinaryBatch();

      const inflight = state.applyGateBatchAsync(batch.ops, batch.auxInts);

      expect(() => state.h(0)).toThrow(/busy|in flight/i);
      expect(() => state.dispose()).toThrow(/busy|in flight/i);
      expect(() => state.getAmplitude(0n)).toThrow(/busy|in flight/i);
      await expect(state.applyGateBatchAsync(batch.ops, batch.auxInts)).rejects.toThrow(
        /busy|in flight/i
      );

      await inflight;

      // Once settled, handle lock is released cleanly
      state.h(0);
      expect(Math.abs(state.getAmplitude(0n).real)).toBeGreaterThanOrEqual(0);
    } finally {
      state.dispose();
    }
  });

  it('allows concurrent async readers during expectationPauliBatchAsync while blocking writers', async () => {
    const state = QuantumState.createSync(14);
    try {
      state.h(0).cnot(0, 1);
      const terms = [
        { qubits: [0, 1], paulis: ['Z' as const, 'Z' as const] },
        { qubits: [0, 1], paulis: ['X' as const, 'X' as const] },
      ];
      const r1 = state.expectationPauliBatchAsync(terms);
      const r2 = state.expectationPauliBatchAsync(terms);

      // Sync read is allowed while readers are active, sync write/dispose are blocked
      expect(state.expectationZ(0)).toBeCloseTo(0, 12);
      expect(() => state.h(0)).toThrow(/busy|in flight/i);
      expect(() => state.dispose()).toThrow(/busy|in flight/i);

      const [res1, res2] = await Promise.all([r1, r2]);
      expect(res1[0]).toBeCloseTo(1, 12);
      expect(res2[1]).toBeCloseTo(1, 12);
    } finally {
      state.dispose();
    }
  });
});
