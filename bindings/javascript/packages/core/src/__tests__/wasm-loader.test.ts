import { afterEach, describe, expect, it, vi } from 'vitest';
import { getModule, isLoaded, resetModule } from '../wasm-loader';
import { WasmMemory, type MoonlabModule } from '../memory';

describe('wasm-loader flavor caching & WasmMemory helpers', () => {
  afterEach(() => {
    resetModule();
  });

  it('tracks standard and threaded flavors independently and terminates pthreads on reset', async () => {
    expect(isLoaded(false)).toBe(false);
    expect(isLoaded(true)).toBe(false);

    const terminateSpy = vi.fn();
    const g = globalThis as Record<string, unknown>;
    const stdFake = { _malloc: () => 0 } as unknown as MoonlabModule;
    const mtFake = {
      _malloc: () => 0,
      PThread: { terminateAllThreads: terminateSpy },
    } as unknown as MoonlabModule;

    g.__moonlabModuleInstance = stdFake;
    g.__moonlabModuleInstanceMt = mtFake;

    expect(isLoaded(false)).toBe(true);
    expect(isLoaded(true)).toBe(true);
    expect(await getModule()).toBe(stdFake);
    expect(await getModule({ threaded: false })).toBe(stdFake);
    expect(await getModule({ threaded: true })).toBe(mtFake);

    resetModule();
    expect(terminateSpy).toHaveBeenCalledTimes(1);
    expect(isLoaded(false)).toBe(false);
    expect(isLoaded(true)).toBe(false);
  });

  it('marshals BigUint64Array and UTF-8 C strings via WasmMemory', () => {
    const buf = new ArrayBuffer(4096);
    let bump = 64;
    const fakeMod = {
      HEAP8: new Int8Array(buf),
      HEAPU8: new Uint8Array(buf),
      HEAP16: new Int16Array(buf),
      HEAPU16: new Uint16Array(buf),
      HEAP32: new Int32Array(buf),
      HEAPU32: new Uint32Array(buf),
      HEAPF32: new Float32Array(buf),
      HEAPF64: new Float64Array(buf),
      _malloc(size: number) {
        const ptr = bump;
        bump = (bump + size + 7) & ~7;
        return ptr;
      },
      _free() {},
    } as unknown as MoonlabModule;

    const mem = new WasmMemory(fakeMod);
    const u64Ptr = mem.allocBigUint64Array(2);
    const expected = [BigInt('0x0123456789abcdef'), BigInt('0xfedcba9876543210')];
    mem.writeBigUint64Array(u64Ptr, expected);
    const readBack = mem.readBigUint64Array(u64Ptr, 2);
    expect(Array.from(readBack)).toEqual(expected);

    const strPtr = mem.writeCString('moonlab-wasm-k0-k6');
    expect(mem.readCString(strPtr)).toBe('moonlab-wasm-k0-k6');
    mem.freeAll();
  });
});
