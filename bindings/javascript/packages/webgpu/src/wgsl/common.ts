/**
 * Shared WGSL math & indexing preludes for df64 (fma-protected) and f32 precision modes,
 * plus the WGSL reserved-word guard list.
 */

import type { PrecisionMode } from '../types';

export const WGSL_RESERVED_WORDS: readonly string[] = [
  'target',
  'module',
  'filter',
  'precision',
  'meta',
  'sample',
  'layout',
  'handle',
  'resource',
  'common',
  'attribute',
  'partition',
  'interface',
  'namespace',
  'new',
  'null',
  'self',
  'super',
  'this',
  'using',
  'unless',
  'yield',
  'static',
  'public',
  'private',
  'protected',
  'export',
  'import',
  'macro',
  'typedef',
  'union',
  'virtual',
  'volatile',
  'where',
  'with',
  'writeonly',
  'readonly',
  'NULL',
  'Self',
  'abstract',
  'active',
  'alignas',
  'alignof',
  'as',
  'asm',
  'asm_fragment',
  'async',
  'auto',
  'await',
  'become',
  'cast',
  'catch',
  'class',
  'co_await',
  'co_return',
  'co_yield',
  'coherent',
  'column_major',
  'compile',
  'compile_fragment',
  'concept',
  'const_cast',
  'consteval',
  'constexpr',
  'constinit',
  'crate',
  'debugger',
  'decltype',
  'delete',
  'demote',
  'demote_to_helper',
  'do',
  'dynamic_cast',
  'enum',
  'explicit',
  'extends',
  'extern',
  'external',
  'fallthrough',
  'final',
  'finally',
  'friend',
  'from',
  'fxgroup',
  'get',
  'goto',
  'groupshared',
  'highp',
  'impl',
  'implements',
  'inline',
  'instanceof',
  'internal',
  'lowp',
  'match',
  'mediump',
  'mutable',
  'noinline',
  'nointerpolation',
  'noperspective',
  'offsetof',
  'operator',
  'package',
  'packoffset',
  'pass',
  'patch',
  'pixelfragment',
  'precise',
  'premerge',
  'pub',
  'ref',
  'register',
  'reinterpret_cast',
  'require',
  'requires',
  'restricted',
  'row_major',
  'sampled',
  'sealed',
  'set',
  'shared',
  'signed',
  'sizeof',
  'smooth',
  'snorm',
  'static_assert',
  'static_cast',
  'std',
  'subroutine',
  'template',
  'thread_local',
  'throw',
  'trait',
  'try',
  'type',
  'typeid',
  'typename',
  'typeof',
  'unorm',
  'unsafe',
  'unsigned',
  'vec',
  'wchar_t',
];

export const DF64_MATH_WGSL = /* wgsl */ `
fn df_quick_two_sum(a: f32, b: f32) -> vec2<f32> {
  let s = fma(a, 1.0, b);
  let e = fma(b, 1.0, -fma(s, 1.0, -a));
  return vec2<f32>(s, e);
}

fn df_two_sum(a: f32, b: f32) -> vec2<f32> {
  let s = fma(a, 1.0, b);
  let v = fma(s, 1.0, -a);
  let e = fma(fma(a, 1.0, -fma(s, 1.0, -v)), 1.0, fma(b, 1.0, -v));
  return vec2<f32>(s, e);
}

fn df_two_prod(a: f32, b: f32) -> vec2<f32> {
  let p = a * b;
  return vec2<f32>(p, fma(a, b, -p));
}

fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  let s = df_two_sum(a.x, b.x);
  let t = df_two_sum(a.y, b.y);
  let c = fma(s.y, 1.0, t.x);
  let v = df_quick_two_sum(s.x, c);
  let w = fma(t.y, 1.0, v.y);
  return df_quick_two_sum(v.x, w);
}

fn df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return df_add(a, -b);
}

fn df_neg(a: vec2<f32>) -> vec2<f32> {
  return -a;
}

fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  let p = df_two_prod(a.x, b.x);
  let e = fma(a.x, b.y, fma(a.y, b.x, p.y));
  return df_quick_two_sum(p.x, e);
}

fn df_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  let q1 = a.x / b.x;
  let p1 = df_mul(vec2<f32>(q1, 0.0), b);
  let r1 = df_sub(a, p1);
  let q2 = r1.x / b.x;
  let p2 = df_mul(vec2<f32>(q2, 0.0), b);
  let r2 = df_sub(r1, p2);
  let q3 = r2.x / b.x;
  let q12 = df_quick_two_sum(q1, q2);
  return df_add(q12, vec2<f32>(q3, 0.0));
}

fn df_sqrt(a: vec2<f32>) -> vec2<f32> {
  if (a.x <= 0.0) {
    return vec2<f32>(0.0, 0.0);
  }
  let x0 = inverseSqrt(a.x);
  let ax = a.x * x0;
  let ax_sq = df_two_prod(ax, ax);
  let diff = df_sub(a, ax_sq);
  let corr = diff.x * (x0 * 0.5);
  return df_quick_two_sum(ax, corr);
}

fn r_zero() -> vec2<f32> {
  return vec2<f32>(0.0, 0.0);
}

fn r_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return df_add(a, b);
}

fn r_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return df_sub(a, b);
}

fn r_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return df_mul(a, b);
}

fn r_neg(a: vec2<f32>) -> vec2<f32> {
  return -a;
}

fn c_zero() -> vec4<f32> {
  return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}

fn c_add(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  let re = df_add(a.xy, b.xy);
  let im = df_add(a.zw, b.zw);
  return vec4<f32>(re.x, re.y, im.x, im.y);
}

fn c_sub(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  let re = df_sub(a.xy, b.xy);
  let im = df_sub(a.zw, b.zw);
  return vec4<f32>(re.x, re.y, im.x, im.y);
}

fn c_neg(a: vec4<f32>) -> vec4<f32> {
  return -a;
}

fn c_conj(a: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(a.x, a.y, -a.z, -a.w);
}

fn c_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  let ar_br = df_mul(a.xy, b.xy);
  let ai_bi = df_mul(a.zw, b.zw);
  let ar_bi = df_mul(a.xy, b.zw);
  let ai_br = df_mul(a.zw, b.xy);
  let re = df_sub(ar_br, ai_bi);
  let im = df_add(ar_bi, ai_br);
  return vec4<f32>(re.x, re.y, im.x, im.y);
}

fn c_mul_i(a: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(-a.z, -a.w, a.x, a.y);
}

fn c_mul_neg_i(a: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(a.z, a.w, -a.x, -a.y);
}

fn c_scale(a: vec4<f32>, s: vec2<f32>) -> vec4<f32> {
  let re = df_mul(a.xy, s);
  let im = df_mul(a.zw, s);
  return vec4<f32>(re.x, re.y, im.x, im.y);
}

fn c_norm_sq(a: vec4<f32>) -> vec2<f32> {
  return df_add(df_mul(a.xy, a.xy), df_mul(a.zw, a.zw));
}

fn c_inner(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return c_mul(c_conj(a), b);
}

fn c_re(a: vec4<f32>) -> vec2<f32> {
  return a.xy;
}

fn c_im(a: vec4<f32>) -> vec2<f32> {
  return a.zw;
}
`;

export const F32_MATH_WGSL = /* wgsl */ `
fn r_zero() -> f32 {
  return 0.0;
}

fn r_add(a: f32, b: f32) -> f32 {
  return a + b;
}

fn r_sub(a: f32, b: f32) -> f32 {
  return a - b;
}

fn r_mul(a: f32, b: f32) -> f32 {
  return a * b;
}

fn r_neg(a: f32) -> f32 {
  return -a;
}

fn c_zero() -> vec2<f32> {
  return vec2<f32>(0.0, 0.0);
}

fn c_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return a + b;
}

fn c_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return a - b;
}

fn c_neg(a: vec2<f32>) -> vec2<f32> {
  return -a;
}

fn c_conj(a: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(a.x, -a.y);
}

fn c_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

fn c_mul_i(a: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(-a.y, a.x);
}

fn c_mul_neg_i(a: vec2<f32>) -> vec2<f32> {
  return vec2<f32>(a.y, -a.x);
}

fn c_scale(a: vec2<f32>, s: f32) -> vec2<f32> {
  return a * s;
}

fn c_norm_sq(a: vec2<f32>) -> f32 {
  return a.x * a.x + a.y * a.y;
}

fn c_inner(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return c_mul(c_conj(a), b);
}

fn c_re(a: vec2<f32>) -> f32 {
  return a.x;
}

fn c_im(a: vec2<f32>) -> f32 {
  return a.y;
}
`;

export const INDEX_HELPERS_WGSL = /* wgsl */ `
fn flat_gid(gid: vec3<u32>, wg_x: u32, wg_size: u32) -> u32 {
  return gid.y * (wg_x * wg_size) + gid.x;
}

fn insert_zero_bit(val: u32, bit_pos: u32) -> u32 {
  let low_mask = (1u << bit_pos) - 1u;
  return ((val & ~low_mask) << 1u) | (val & low_mask);
}
`;

export function complexTypeFor(precision: PrecisionMode): string {
  return precision === 'df64' ? 'vec4<f32>' : 'vec2<f32>';
}

export function realTypeFor(precision: PrecisionMode): string {
  return precision === 'df64' ? 'vec2<f32>' : 'f32';
}

export function wgslPrelude(precision: PrecisionMode): string {
  const math = precision === 'df64' ? DF64_MATH_WGSL : F32_MATH_WGSL;
  return `${math}\n${INDEX_HELPERS_WGSL}`;
}
