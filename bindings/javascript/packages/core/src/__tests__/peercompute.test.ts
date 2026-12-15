import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it, vi } from 'vitest';
import {
  PEERCOMPUTE_MOONLAB_SCHEMA,
  PEERCOMPUTE_MOONLAB_TASK_MODULE,
  createPeerComputeMoonlabTaskHandler,
  estimateQuantumTileBytes,
  executeMoonlabTile,
  registerMoonlabWithPeerCompute,
  validateMoonlabGateList,
  type MoonlabQuantumStateLike,
} from '../peercompute';

function makeMockBellState(probs: number[], opts: { failOnOp?: string } = {}) {
  const calls: string[] = [];
  const dispose = vi.fn();
  const state: MoonlabQuantumStateLike = {
    h: (q) => { if (opts.failOnOp === 'h') throw new Error('h fault'); calls.push(`h:${q}`); },
    x: (q) => { calls.push(`x:${q}`); },
    y: (q) => { calls.push(`y:${q}`); },
    z: (q) => { calls.push(`z:${q}`); },
    s: (q) => { calls.push(`s:${q}`); },
    t: (q) => { calls.push(`t:${q}`); },
    rx: (q, a) => { calls.push(`rx:${q}:${a}`); },
    ry: (q, a) => { calls.push(`ry:${q}:${a}`); },
    rz: (q, a) => { calls.push(`rz:${q}:${a}`); },
    cnot: (c, t) => { if (opts.failOnOp === 'cnot') throw new Error('cnot fault'); calls.push(`cnot:${c}:${t}`); },
    cz: (c, t) => { calls.push(`cz:${c}:${t}`); },
    swap: (a, b) => { calls.push(`swap:${a}:${b}`); },
    toffoli: (c1, c2, t) => { calls.push(`toffoli:${c1}:${c2}:${t}`); },
    getProbabilities: () => Float64Array.from(probs),
    dispose,
  };
  return { state, calls, dispose };
}

describe('@tsotchkecorp/moonlab/peercompute', () => {
  it('estimates complex128 statevector bytes accurately and fails closed on invalid qubit counts', () => {
    expect(estimateQuantumTileBytes(1)).toBe(32);
    expect(estimateQuantumTileBytes(4)).toBe(256);
    expect(estimateQuantumTileBytes(20)).toBe(16 * (2 ** 20));
    expect(estimateQuantumTileBytes(30)).toBe(16 * (2 ** 30));
    expect(estimateQuantumTileBytes(0)).toBe(Number.POSITIVE_INFINITY);
    expect(estimateQuantumTileBytes(-3)).toBe(Number.POSITIVE_INFINITY);
    expect(estimateQuantumTileBytes(2.5)).toBe(Number.POSITIVE_INFINITY);
    expect(estimateQuantumTileBytes(31)).toBe(Number.POSITIVE_INFINITY);
    expect(estimateQuantumTileBytes(Number.NaN)).toBe(Number.POSITIVE_INFINITY);
    expect(estimateQuantumTileBytes(12, 10)).toBe(Number.POSITIVE_INFINITY);
  });

  it('validates gate instructions fail-closed before WASM allocation', () => {
    expect(() =>
      validateMoonlabGateList(
        [
          { op: 'h', target: 0 },
          { op: 'rx', target: 1, angle: Math.PI / 2 },
          { op: 'cnot', control: 0, target: 1 },
          { op: 'swap', a: 0, b: 2 },
          { op: 'toffoli', c1: 0, c2: 1, target: 2 },
        ],
        3,
      ),
    ).not.toThrow();

    expect(() => validateMoonlabGateList([{ op: 'h', target: 3 }], 3)).toThrow(/out-of-range/);
    expect(() => validateMoonlabGateList([{ op: 'cnot', control: 1, target: 1 }], 3)).toThrow(/must differ/);
    expect(() => validateMoonlabGateList([{ op: 'rx', target: 0, angle: Number.NaN }], 3)).toThrow(/finite angle/);
    expect(() => validateMoonlabGateList([{ op: 'toffoli', c1: 0, c2: 0, target: 2 }], 3)).toThrow(/three distinct/);
    expect(() => validateMoonlabGateList([{ op: 'bogus', target: 0 }], 3)).toThrow(/Unsupported Moonlab gate op/);
  });

  it('rejects over-budget and invalid-budget tiles before creating QuantumState', async () => {
    const createState = vi.fn();

    const tooBig = await executeMoonlabTile(
      {
        numQubits: 28,
        gates: [{ op: 'h', target: 0 }],
        budget: {
          vramBudgetBytes: 512 * 1024 * 1024,
          hostRamBudgetBytes: 1024 * 1024 * 1024,
          maxBufferBytes: 256 * 1024 * 1024,
        },
      },
      { createState },
    );
    expect(tooBig.admitted).toBe(false);
    expect(tooBig.reason).toBe('peer_budget_exceeded');
    expect(createState).not.toHaveBeenCalled();

    const badBudget = await executeMoonlabTile(
      {
        numQubits: 4,
        budget: { vramBudgetBytes: -1 },
      },
      { createState },
    );
    expect(badBudget.admitted).toBe(false);
    expect(badBudget.reason).toBe('invalid_peer_budget');
    expect(createState).not.toHaveBeenCalled();
  });

  it('honors an external admitTile callback (e.g. PeerCompute ResourceLeaseBroker)', async () => {
    const createState = vi.fn();
    const admitTile = vi.fn().mockResolvedValue({ admitted: false, reason: 'lease_denied', blockMask: 0x20 });
    const res = await executeMoonlabTile(
      { numQubits: 4, gates: [{ op: 'h', target: 0 }] },
      { admitTile, createState },
    );
    expect(admitTile).toHaveBeenCalledTimes(1);
    expect(res.admitted).toBe(false);
    expect(res.reason).toBe('lease_denied');
    expect(res.blockMask).toBe(0x20);
    expect(createState).not.toHaveBeenCalled();
  });

  it('executes gates, verifies unitarity, and guarantees dispose() even on error', async () => {
    const good = makeMockBellState([0.5, 0, 0, 0.5]);
    const res = await executeMoonlabTile(
      {
        numQubits: 2,
        gates: [
          { op: 'h', target: 0 },
          { op: 'cnot', control: 0, target: 1 },
        ],
      },
      { createState: async () => good.state },
    );
    expect(res.schema).toBe(PEERCOMPUTE_MOONLAB_SCHEMA);
    expect(res.admitted).toBe(true);
    expect(res.requiredBytes).toBe(64);
    expect(Array.from(res.probabilities!)).toEqual([0.5, 0, 0, 0.5]);
    expect(res.unitarityError).toBeLessThan(1e-12);
    expect(good.calls).toEqual(['h:0', 'cnot:0:1']);
    expect(good.dispose).toHaveBeenCalledTimes(1);

    const faulty = makeMockBellState([0.5, 0, 0, 0.5], { failOnOp: 'cnot' });
    await expect(
      executeMoonlabTile(
        { numQubits: 2, gates: [{ op: 'h', target: 0 }, { op: 'cnot', control: 0, target: 1 }] },
        { createState: async () => faulty.state },
      ),
    ).rejects.toThrow('cnot fault');
    expect(faulty.dispose).toHaveBeenCalledTimes(1);

    const nonUnitary = makeMockBellState([0.5, 0, 0, 0.2]);
    await expect(
      executeMoonlabTile(
        { numQubits: 2, gates: [{ op: 'h', target: 0 }] },
        { createState: async () => nonUnitary.state },
      ),
    ).rejects.toThrow(/unitarity violation/i);
    expect(nonUnitary.dispose).toHaveBeenCalledTimes(1);
  });

  it('registers with PeerCompute and accepts both JSON objects and opaque Uint8Array payloads', async () => {
    const registered = new Map<string, ReturnType<typeof createPeerComputeMoonlabTaskHandler>>();
    const moduleId = registerMoonlabWithPeerCompute(
      {
        registerBuiltinTaskModule: (id, fn) => {
          registered.set(id, fn);
        },
      },
      {
        createState: async () => makeMockBellState([0.5, 0, 0, 0.5]).state,
      },
    );
    expect(moduleId).toBe(PEERCOMPUTE_MOONLAB_TASK_MODULE);
    const handler = registered.get(moduleId)!;

    const encoded = new TextEncoder().encode(
      JSON.stringify({ numQubits: 2, gates: [{ op: 'h', target: 0 }, { op: 'cnot', control: 0, target: 1 }] }),
    );
    const res = await handler(encoded);
    expect(res.admitted).toBe(true);
    expect(res.probabilities?.[0]).toBe(0.5);
    expect(res.probabilities?.[3]).toBe(0.5);

    const ac = new AbortController();
    ac.abort();
    await expect(handler({ numQubits: 2, gates: [] }, { signal: ac.signal })).rejects.toThrow(/aborted/i);
  });

  it('keeps peercompute.ts free of Node.js builtins and Buffer for browser bundling', () => {
    const __dirname = path.dirname(fileURLToPath(import.meta.url));
    const source = fs.readFileSync(path.resolve(__dirname, '../peercompute.ts'), 'utf8');
    expect(source).not.toMatch(/from\s+['"]node:/);
    expect(source).not.toMatch(/\bBuffer\./);
  });
});
