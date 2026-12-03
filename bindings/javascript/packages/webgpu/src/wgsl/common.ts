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
// Zero-initialized workgroup atomic provides a runtime-opaque 1.0 so aggressive
// GPU compilers (notably Apple Metal -ffast-math) cannot constant-fold fma(a, 1.0, b)
// into a + b and reassociate (a + b) - a -> b, which would drop the df64 error word.
var<workgroup> df_wg_zero: atomic<u32>;

fn df_one() -> f32 {
  return f32(atomicLoad(&df_wg_zero) + 1u);
}

fn df_quick_two_sum_1(a: f32, b: f32, one: f32) -> vec2<f32> {
  let s = fma(a, one, b);
  let e = fma(b, one, -fma(s, one, -a));
  return vec2<f32>(s, e);
}

fn df_two_sum_1(a: f32, b: f32, one: f32) -> vec2<f32> {
  let s = fma(a, one, b);
  let v = fma(s, one, -a);
  let e = fma(fma(a, one, -fma(s, one, -v)), one, fma(b, one, -v));
  return vec2<f32>(s, e);
}

fn df_quick_two_sum(a: f32, b: f32) -> vec2<f32> {
  return df_quick_two_sum_1(a, b, df_one());
}

fn df_two_sum(a: f32, b: f32) -> vec2<f32> {
  return df_two_sum_1(a, b, df_one());
}

fn df_split_1(a: f32, one: f32) -> vec2<f32> {
  // Veltkamp binary32 split (2^12 + 1 = 4097.0) with runtime-opaque one
  // so Dekker two_prod stays exact even on drivers whose fma() is emulated
  // without single-rounding hardware FMA (e.g. Mesa Lavapipe software Vulkan).
  let c = 4097.0 * a;
  let big = fma(c, one, -a);
  let hi = fma(c, one, -big);
  let lo = fma(a, one, -hi);
  return vec2<f32>(hi, lo);
}

fn df_two_prod_1(a: f32, b: f32, one: f32) -> vec2<f32> {
  let p = a * b;
  let sa = df_split_1(a, one);
  let sb = df_split_1(b, one);
  let err = fma(sa.y, sb.y,
            fma(sa.y, sb.x,
            fma(sa.x, sb.y,
            fma(sa.x, sb.x, -p))));
  return vec2<f32>(p, err);
}

fn df_two_prod(a: f32, b: f32) -> vec2<f32> {
  return df_two_prod_1(a, b, df_one());
}

fn df_add_1(a: vec2<f32>, b: vec2<f32>, one: f32) -> vec2<f32> {
  let s = df_two_sum_1(a.x, b.x, one);
  let t = df_two_sum_1(a.y, b.y, one);
  let c = fma(s.y, one, t.x);
  let v = df_quick_two_sum_1(s.x, c, one);
  let w = fma(t.y, one, v.y);
  return df_quick_two_sum_1(v.x, w, one);
}

fn df_sub_1(a: vec2<f32>, b: vec2<f32>, one: f32) -> vec2<f32> {
  return df_add_1(a, -b, one);
}

fn df_mul_1(a: vec2<f32>, b: vec2<f32>, one: f32) -> vec2<f32> {
  let p = df_two_prod_1(a.x, b.x, one);
  let e = fma(a.x, b.y, fma(a.y, b.x, p.y));
  return df_quick_two_sum_1(p.x, e, one);
}

fn df_add(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return df_add_1(a, b, df_one());
}

fn df_sub(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return df_add_1(a, -b, df_one());
}

fn df_neg(a: vec2<f32>) -> vec2<f32> {
  return -a;
}

fn df_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  return df_mul_1(a, b, df_one());
}

fn df_div(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
  let one = df_one();
  let q1 = a.x / b.x;
  let p1 = df_mul_1(vec2<f32>(q1, 0.0), b, one);
  let r1 = df_sub_1(a, p1, one);
  let q2 = r1.x / b.x;
  let p2 = df_mul_1(vec2<f32>(q2, 0.0), b, one);
  let r2 = df_sub_1(r1, p2, one);
  let q3 = r2.x / b.x;
  let q12 = df_quick_two_sum_1(q1, q2, one);
  return df_add_1(q12, vec2<f32>(q3, 0.0), one);
}

fn df_sqrt(a: vec2<f32>) -> vec2<f32> {
  if (a.x <= 0.0) {
    return vec2<f32>(0.0, 0.0);
  }
  let one = df_one();
  let x0 = sqrt(a.x);
  let x0_sq = df_two_prod_1(x0, x0, one);
  let diff = df_sub_1(a, x0_sq, one);
  let corr = diff.x / (2.0 * x0);
  return df_quick_two_sum_1(x0, corr, one);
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
  let one = df_one();
  let re = df_add_1(a.xy, b.xy, one);
  let im = df_add_1(a.zw, b.zw, one);
  return vec4<f32>(re.x, re.y, im.x, im.y);
}

fn c_sub(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  let one = df_one();
  let re = df_sub_1(a.xy, b.xy, one);
  let im = df_sub_1(a.zw, b.zw, one);
  return vec4<f32>(re.x, re.y, im.x, im.y);
}

fn c_neg(a: vec4<f32>) -> vec4<f32> {
  return -a;
}

fn c_conj(a: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(a.x, a.y, -a.z, -a.w);
}

fn c_mul(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  let one = df_one();
  let ar_br = df_mul_1(a.xy, b.xy, one);
  let ai_bi = df_mul_1(a.zw, b.zw, one);
  let ar_bi = df_mul_1(a.xy, b.zw, one);
  let ai_br = df_mul_1(a.zw, b.xy, one);
  let re = df_sub_1(ar_br, ai_bi, one);
  let im = df_add_1(ar_bi, ai_br, one);
  return vec4<f32>(re.x, re.y, im.x, im.y);
}

fn c_mul_i(a: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(-a.z, -a.w, a.x, a.y);
}

fn c_mul_neg_i(a: vec4<f32>) -> vec4<f32> {
  return vec4<f32>(a.z, a.w, -a.x, -a.y);
}

fn c_scale(a: vec4<f32>, s: vec2<f32>) -> vec4<f32> {
  let one = df_one();
  let re = df_mul_1(a.xy, s, one);
  let im = df_mul_1(a.zw, s, one);
  return vec4<f32>(re.x, re.y, im.x, im.y);
}

fn c_norm_sq(a: vec4<f32>) -> vec2<f32> {
  let one = df_one();
  return df_add_1(df_mul_1(a.xy, a.xy, one), df_mul_1(a.zw, a.zw, one), one);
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
