/**
 * Internal WASM marshaling and lifecycle helpers (wasm32 ABI).
 * @internal
 */

import type { MoonlabModule } from './memory';

export interface FinalizerRegistry<T> {
  register(target: object, heldValue: T, unregisterToken?: object): void;
  unregister(unregisterToken: object): boolean;
}

type FinalizationRegistryConstructor = new <T>(
  cleanupCallback: (heldValue: T) => void
) => FinalizerRegistry<T>;

export function createFinalizerRegistry<T>(
  cleanupCallback: (heldValue: T) => void
): FinalizerRegistry<T> | null {
  const ctor = (
    globalThis as unknown as { FinalizationRegistry?: FinalizationRegistryConstructor }
  ).FinalizationRegistry;
  if (typeof ctor !== 'function') return null;
  return new ctor<T>(cleanupCallback);
}

export type WasmAnyModule = MoonlabModule & Record<string, any>;

export function dv(mod: WasmAnyModule): DataView {
  return new DataView(mod.HEAPU8.buffer);
}

export function writeU32(mod: WasmAnyModule, ptr: number, val: number): void {
  dv(mod).setUint32(ptr, val >>> 0, true);
}

export function readU32(mod: WasmAnyModule, ptr: number): number {
  return dv(mod).getUint32(ptr, true);
}

export function writeI32(mod: WasmAnyModule, ptr: number, val: number): void {
  dv(mod).setInt32(ptr, val | 0, true);
}

export function readI32(mod: WasmAnyModule, ptr: number): number {
  return dv(mod).getInt32(ptr, true);
}

export function writeU64(mod: WasmAnyModule, ptr: number, val: number | bigint): void {
  dv(mod).setBigUint64(ptr, BigInt(val), true);
}

export function readU64(mod: WasmAnyModule, ptr: number): bigint {
  return dv(mod).getBigUint64(ptr, true);
}

export function writeF64(mod: WasmAnyModule, ptr: number, val: number): void {
  dv(mod).setFloat64(ptr, val, true);
}

export function readF64(mod: WasmAnyModule, ptr: number): number {
  return dv(mod).getFloat64(ptr, true);
}

export function mallocOrThrow(mod: WasmAnyModule, bytes: number): number {
  if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > 0x7fffffff) {
    throw new RangeError(`Invalid WASM allocation size: ${bytes}`);
  }
  const size = Math.max(1, bytes);
  const ptr = mod._malloc(size);
  if (!ptr) {
    throw new Error(`WASM _malloc(${size}) returned NULL`);
  }
  return ptr;
}

export function writeCString(mod: WasmAnyModule, str: string): number {
  const encoded = new TextEncoder().encode(str);
  const ptr = mallocOrThrow(mod, encoded.length + 1);
  mod.HEAPU8.set(encoded, ptr);
  mod.HEAPU8[ptr + encoded.length] = 0;
  return ptr;
}

export function readCString(mod: WasmAnyModule, ptr: number, maxBytes?: number): string {
  if (!ptr) return '';
  if (typeof mod.UTF8ToString === 'function') {
    return mod.UTF8ToString(ptr, maxBytes);
  }
  const heap = mod.HEAPU8;
  let end = ptr;
  const limit = maxBytes !== undefined ? ptr + maxBytes : heap.length;
  while (end < limit && heap[end] !== 0) end++;
  return new TextDecoder().decode(heap.slice(ptr, end));
}

export function writeFloat64Array(
  mod: WasmAnyModule,
  arr: Float64Array | readonly number[]
): number {
  const bytes = Math.max(8, arr.length * 8);
  const ptr = mallocOrThrow(mod, bytes);
  const view = dv(mod);
  for (let i = 0; i < arr.length; i++) {
    view.setFloat64(ptr + i * 8, arr[i], true);
  }
  return ptr;
}

export function readFloat64Array(mod: WasmAnyModule, ptr: number, len: number): Float64Array {
  const out = new Float64Array(len);
  const view = dv(mod);
  for (let i = 0; i < len; i++) {
    out[i] = view.getFloat64(ptr + i * 8, true);
  }
  return out;
}

export function writeUint32Array(
  mod: WasmAnyModule,
  arr: Uint32Array | readonly number[]
): number {
  const bytes = Math.max(4, arr.length * 4);
  const ptr = mallocOrThrow(mod, bytes);
  const view = dv(mod);
  for (let i = 0; i < arr.length; i++) {
    view.setUint32(ptr + i * 4, arr[i] >>> 0, true);
  }
  return ptr;
}

export function writeUint8Array(
  mod: WasmAnyModule,
  arr: Uint8Array | readonly number[]
): number {
  const bytes = Math.max(1, arr.length);
  const ptr = mallocOrThrow(mod, bytes);
  if (arr instanceof Uint8Array) {
    mod.HEAPU8.set(arr, ptr);
  } else {
    for (let i = 0; i < arr.length; i++) {
      mod.HEAPU8[ptr + i] = arr[i] & 0xff;
    }
  }
  return ptr;
}

export function writeBigUint64Array(
  mod: WasmAnyModule,
  arr: BigUint64Array | readonly (number | bigint)[]
): number {
  const bytes = Math.max(8, arr.length * 8);
  const ptr = mallocOrThrow(mod, bytes);
  const view = dv(mod);
  for (let i = 0; i < arr.length; i++) {
    view.setBigUint64(ptr + i * 8, BigInt(arr[i]), true);
  }
  return ptr;
}

export function readBigUint64Array(mod: WasmAnyModule, ptr: number, len: number): BigUint64Array {
  const out = new BigUint64Array(len);
  const view = dv(mod);
  for (let i = 0; i < len; i++) {
    out[i] = view.getBigUint64(ptr + i * 8, true);
  }
  return out;
}

export function zeroAndFree(mod: WasmAnyModule, ptr: number, byteLen: number): void {
  if (!ptr) return;
  if (byteLen > 0) {
    mod.HEAPU8.fill(0, ptr, ptr + byteLen);
  }
  mod._free(ptr);
}
