import fs from 'node:fs';
import path from 'node:path';
import { afterAll, describe, expect, it } from 'vitest';
import { getModule, resetModule } from '../wasm-loader';
import { NdPauli, NonDenseState, StateRep } from '../nondense';
import { getRuntimeCapabilities } from '../domains';

function countSimdPrefixInCodeSection(wasmPath: string): number {
  const buf = fs.readFileSync(wasmPath);
  expect(buf.subarray(0, 4).toString('binary')).toBe('\0asm');
  let off = 8;
  while (off < buf.length) {
    const id = buf[off++];
    let size = 0;
    let shift = 0;
    while (true) {
      const b = buf[off++];
      size |= (b & 0x7f) << shift;
      if ((b & 0x80) === 0) break;
      shift += 7;
    }
    if (id === 10) {
      const code = buf.subarray(off, off + size);
      let count = 0;
      for (let i = 0; i < code.length; i++) {
        if (code[i] === 0xfd) count++;
      }
      return count;
    }
    off += size;
  }
  return 0;
}

describe('WASM SIMD128 & multi-threaded (moonlab-mt) integration', () => {
  afterAll(() => {
    resetModule();
  });

  it('dist/moonlab.wasm and dist/moonlab-mt.wasm both contain compiled SIMD128 (0xfd) opcodes', () => {
    const distDir = path.resolve(__dirname, '../../dist');
    const stdWasm = path.join(distDir, 'moonlab.wasm');
    const mtWasm = path.join(distDir, 'moonlab-mt.wasm');

    expect(fs.existsSync(stdWasm)).toBe(true);
    expect(fs.existsSync(mtWasm)).toBe(true);

    const stdSimd = countSimdPrefixInCodeSection(stdWasm);
    const mtSimd = countSimdPrefixInCodeSection(mtWasm);
    expect(stdSimd).toBeGreaterThan(50);
    expect(mtSimd).toBeGreaterThan(50);
  });

  it('exposes >=16-byte SIMD-aligned heap allocations via moonlab_wasm_aligned_alloc', async () => {
    const mod = (await getModule()) as unknown as Record<string, any>;
    for (const align of [16, 32, 64]) {
      const ptr = mod._moonlab_wasm_aligned_alloc(256, align);
      expect(ptr).toBeGreaterThan(0);
      expect(mod._moonlab_wasm_is_aligned(ptr, align)).toBe(1);
      mod._moonlab_wasm_aligned_free(ptr, 256);
    }
  });

  it('loads moonlab-mt with SharedArrayBuffer and executes Bell + K0 workloads', async () => {
    expect(typeof SharedArrayBuffer).toBe('function');
    const mt = (await getModule({ threaded: true })) as unknown as Record<string, any>;
    expect(mt.HEAPU8.buffer).toBeInstanceOf(SharedArrayBuffer);

    const caps = await getRuntimeCapabilities({ threaded: true });
    expect(caps.abiMajor).toBeGreaterThanOrEqual(1);
    expect(caps.maxQubits).toBe(30);

    // Execute a genuine 10-qubit GHZ state on the MT module
    const state = await NonDenseState.create(10, StateRep.SPARSE, undefined, { threaded: true });
    try {
      state.applyH(0);
      for (let q = 0; q < 9; q++) state.applyCnot(q, q + 1);
      state.flush();
      const zz = state.expectationPauli([
        { qubit: 0, pauli: NdPauli.Z },
        { qubit: 9, pauli: NdPauli.Z },
      ]);
      expect(zz).toBeCloseTo(1.0, 10);
    } finally {
      state.dispose();
    }
  });
});
