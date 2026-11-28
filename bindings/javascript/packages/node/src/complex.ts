export interface Complex {
  real: number;
  imag: number;
}

export function complex(real: number, imag: number = 0): Complex {
  return { real, imag };
}

export const ZERO: Complex = { real: 0, imag: 0 };
export const ONE: Complex = { real: 1, imag: 0 };
export const I: Complex = { real: 0, imag: 1 };

export function magnitude(c: Complex): number {
  return Math.sqrt(c.real * c.real + c.imag * c.imag);
}

export function magnitudeSquared(c: Complex): number {
  return c.real * c.real + c.imag * c.imag;
}

export function phase(c: Complex): number {
  return Math.atan2(c.imag, c.real);
}

export function conjugate(c: Complex): Complex {
  return { real: c.real, imag: c.imag === 0 ? 0 : -c.imag };
}

export function add(a: Complex, b: Complex): Complex {
  return { real: a.real + b.real, imag: a.imag + b.imag };
}

export function subtract(a: Complex, b: Complex): Complex {
  return { real: a.real - b.real, imag: a.imag - b.imag };
}

export function multiply(a: Complex, b: Complex): Complex {
  return {
    real: a.real * b.real - a.imag * b.imag,
    imag: a.real * b.imag + a.imag * b.real,
  };
}

export function scale(c: Complex, s: number): Complex {
  return { real: c.real * s, imag: c.imag * s };
}

export function divide(a: Complex, b: Complex): Complex {
  const denom = b.real * b.real + b.imag * b.imag;
  if (denom === 0) throw new Error('Division by zero');
  return {
    real: (a.real * b.real + a.imag * b.imag) / denom,
    imag: (a.imag * b.real - a.real * b.imag) / denom,
  };
}

export function exp(theta: number): Complex {
  return { real: Math.cos(theta), imag: Math.sin(theta) };
}

export function fromPolar(r: number, theta: number): Complex {
  return { real: r * Math.cos(theta), imag: r * Math.sin(theta) };
}

export function toPolar(c: Complex): [number, number] {
  return [magnitude(c), phase(c)];
}

export function equals(a: Complex, b: Complex, tolerance: number = 1e-10): boolean {
  return Math.abs(a.real - b.real) < tolerance && Math.abs(a.imag - b.imag) < tolerance;
}

export function toString(c: Complex, precision: number = 4): string {
  const r = c.real.toFixed(precision);
  const i = Math.abs(c.imag).toFixed(precision);
  const sign = c.imag >= 0 ? '+' : '-';
  return `${r} ${sign} ${i}i`;
}

export function fromInterleaved(arr: Float64Array): Complex[] {
  const result: Complex[] = [];
  for (let i = 0; i < arr.length; i += 2) {
    result.push({ real: arr[i], imag: arr[i + 1] });
  }
  return result;
}

export function toInterleaved(complexArray: Complex[]): Float64Array {
  const result = new Float64Array(complexArray.length * 2);
  for (let i = 0; i < complexArray.length; i++) {
    result[i * 2] = complexArray[i].real;
    result[i * 2 + 1] = complexArray[i].imag;
  }
  return result;
}
