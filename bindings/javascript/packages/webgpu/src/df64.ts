/**
 * Double-Float (df64) and Float32 (f32) packing & unpacking helpers.
 *
 * A float64 scalar x is split losslessly into (hi, lo) where:
 *   hi = Math.fround(x)
 *   lo = Math.fround(x - hi)
 * giving ~48 bits of mantissa (~1e-14..1e-15 relative precision).
 */

import type { AmplitudeInput, Complex, PrecisionMode } from './types';

export function splitF64(x: number): [number, number] {
  const hi = Math.fround(x);
  const lo = Math.fround(x - hi);
  return [hi, lo];
}

export function combineDF64(hi: number, lo: number): number {
  return hi + lo;
}

export function bytesPerAmplitude(precision: PrecisionMode): number {
  return precision === 'df64' ? 16 : 8;
}

export function floatsPerAmplitude(precision: PrecisionMode): number {
  return precision === 'df64' ? 4 : 2;
}

export function writeDF64Scalar(
  view: Float32Array,
  floatOffset: number,
  x: number
): void {
  const hi = Math.fround(x);
  const lo = Math.fround(x - hi);
  view[floatOffset] = hi;
  view[floatOffset + 1] = lo;
}

export function writeDF64Complex(
  view: Float32Array,
  floatOffset: number,
  re: number,
  im: number
): void {
  const reHi = Math.fround(re);
  const reLo = Math.fround(re - reHi);
  const imHi = Math.fround(im);
  const imLo = Math.fround(im - imHi);
  view[floatOffset] = reHi;
  view[floatOffset + 1] = reLo;
  view[floatOffset + 2] = imHi;
  view[floatOffset + 3] = imLo;
}

export function writeF32Complex(
  view: Float32Array,
  floatOffset: number,
  re: number,
  im: number
): void {
  view[floatOffset] = Math.fround(re);
  view[floatOffset + 1] = Math.fround(im);
}

export function writeMatrixComplex(
  view: Float32Array,
  floatOffset: number,
  re: number,
  im: number,
  precision: PrecisionMode
): void {
  if (precision === 'df64') {
    writeDF64Complex(view, floatOffset, re, im);
  } else {
    writeF32Complex(view, floatOffset, re, im);
  }
}

export function normalizeAmplitudeInput(
  input: AmplitudeInput,
  expectedLength?: number
): Float64Array {
  if (input instanceof Float64Array) {
    if (expectedLength !== undefined && input.length !== expectedLength * 2) {
      throw new RangeError(
        `Expected Float64Array of length ${expectedLength * 2}, got ${input.length}`
      );
    }
    return input;
  }
  if (expectedLength !== undefined && input.length !== expectedLength) {
    throw new RangeError(
      `Expected Complex[] of length ${expectedLength}, got ${input.length}`
    );
  }
  const out = new Float64Array(input.length * 2);
  for (let i = 0; i < input.length; i++) {
    out[i * 2] = input[i].real;
    out[i * 2 + 1] = input[i].imag;
  }
  return out;
}

export function packComplexDF64(
  input: AmplitudeInput,
  out?: Float32Array
): Float32Array {
  const interleaved = normalizeAmplitudeInput(input);
  const count = interleaved.length >> 1;
  const targetBuf = out ?? new Float32Array(count * 4);
  if (targetBuf.length < count * 4) {
    throw new RangeError('Output Float32Array too small for df64 pack');
  }
  for (let i = 0; i < count; i++) {
    const re = interleaved[i * 2];
    const im = interleaved[i * 2 + 1];
    const reHi = Math.fround(re);
    const reLo = Math.fround(re - reHi);
    const imHi = Math.fround(im);
    const imLo = Math.fround(im - imHi);
    const base = i * 4;
    targetBuf[base] = reHi;
    targetBuf[base + 1] = reLo;
    targetBuf[base + 2] = imHi;
    targetBuf[base + 3] = imLo;
  }
  return targetBuf;
}

export function unpackComplexDF64(
  buf: Float32Array,
  out?: Float64Array
): Float64Array {
  if (buf.length % 4 !== 0) {
    throw new RangeError('df64 Float32Array length must be a multiple of 4');
  }
  const count = buf.length >> 2;
  const targetBuf = out ?? new Float64Array(count * 2);
  if (targetBuf.length < count * 2) {
    throw new RangeError('Output Float64Array too small for df64 unpack');
  }
  for (let i = 0; i < count; i++) {
    const base = i * 4;
    targetBuf[i * 2] = buf[base] + buf[base + 1];
    targetBuf[i * 2 + 1] = buf[base + 2] + buf[base + 3];
  }
  return targetBuf;
}

export function packComplexF32(
  input: AmplitudeInput,
  out?: Float32Array
): Float32Array {
  const interleaved = normalizeAmplitudeInput(input);
  const count = interleaved.length >> 1;
  const targetBuf = out ?? new Float32Array(count * 2);
  if (targetBuf.length < count * 2) {
    throw new RangeError('Output Float32Array too small for f32 pack');
  }
  for (let i = 0; i < count; i++) {
    targetBuf[i * 2] = Math.fround(interleaved[i * 2]);
    targetBuf[i * 2 + 1] = Math.fround(interleaved[i * 2 + 1]);
  }
  return targetBuf;
}

export function unpackComplexF32(
  buf: Float32Array,
  out?: Float64Array
): Float64Array {
  if (buf.length % 2 !== 0) {
    throw new RangeError('f32 Float32Array length must be a multiple of 2');
  }
  const count = buf.length >> 1;
  const targetBuf = out ?? new Float64Array(count * 2);
  if (targetBuf.length < count * 2) {
    throw new RangeError('Output Float64Array too small for f32 unpack');
  }
  for (let i = 0; i < count; i++) {
    targetBuf[i * 2] = buf[i * 2];
    targetBuf[i * 2 + 1] = buf[i * 2 + 1];
  }
  return targetBuf;
}

export function packAmplitudes(
  input: AmplitudeInput,
  precision: PrecisionMode,
  out?: Float32Array
): Float32Array {
  return precision === 'df64'
    ? packComplexDF64(input, out)
    : packComplexF32(input, out);
}

export function unpackAmplitudes(
  buf: Float32Array,
  precision: PrecisionMode,
  out?: Float64Array
): Float64Array {
  return precision === 'df64'
    ? unpackComplexDF64(buf, out)
    : unpackComplexF32(buf, out);
}

export function toComplexArray(interleaved: Float64Array): Complex[] {
  const count = interleaved.length >> 1;
  const out = new Array<Complex>(count);
  for (let i = 0; i < count; i++) {
    out[i] = {
      real: interleaved[i * 2],
      imag: interleaved[i * 2 + 1],
    };
  }
  return out;
}

export function fromComplexArray(amps: readonly Complex[]): Float64Array {
  const out = new Float64Array(amps.length * 2);
  for (let i = 0; i < amps.length; i++) {
    out[i * 2] = amps[i].real;
    out[i * 2 + 1] = amps[i].imag;
  }
  return out;
}
