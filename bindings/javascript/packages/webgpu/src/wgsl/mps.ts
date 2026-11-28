/**
 * Tensor Network / K2 MPS WGSL Kernels (df64 & f32)
 *
 * Parity contracts matching src/optimization/gpu/backends/gpu_webgpu.c:359-437:
 * - mps_apply_gate_theta_kernel: [chi_l, 2, 2, chi_r] stride 4 per pair, 4x4 row-major gate
 * - mps_expectation_z_canonical_kernel: [chi_l, 2, chi_r] stride 2 per pair -> (p0, p1)
 *
 * ZERO WGSL reserved words.
 */

import type { PrecisionMode } from '../types';
import { complexTypeFor, realTypeFor, wgslPrelude } from './common';

export function buildMpsWgsl(precision: PrecisionMode): string {
  const cType = complexTypeFor(precision);
  const rType = realTypeFor(precision);
  const prelude = wgslPrelude(precision);

  return /* wgsl */ `
${prelude}

struct MpsParams {
  chi_l: u32,
  chi_r: u32,
  wg_x: u32,
  pad_a: u32,
};

@group(0) @binding(0) var<storage, read> mps_theta_src: array<${cType}>;
@group(0) @binding(1) var<storage, read_write> mps_theta_dst: array<${cType}>;
@group(0) @binding(2) var<storage, read> mps_gate: array<${cType}>;
@group(0) @binding(3) var<uniform> u_mps: MpsParams;

@compute @workgroup_size(256)
fn k_mps_apply_gate_theta(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pair_idx = flat_gid(gid, u_mps.wg_x, 256u);
  let total_pairs = u_mps.chi_l * u_mps.chi_r;
  if (pair_idx >= total_pairs) {
    return;
  }

  let base = pair_idx * 4u;
  let t0 = mps_theta_src[base + 0u];
  let t1 = mps_theta_src[base + 1u];
  let t2 = mps_theta_src[base + 2u];
  let t3 = mps_theta_src[base + 3u];

  let g00 = mps_gate[0u];
  let g01 = mps_gate[1u];
  let g02 = mps_gate[2u];
  let g03 = mps_gate[3u];
  let g10 = mps_gate[4u];
  let g11 = mps_gate[5u];
  let g12 = mps_gate[6u];
  let g13 = mps_gate[7u];
  let g20 = mps_gate[8u];
  let g21 = mps_gate[9u];
  let g22 = mps_gate[10u];
  let g23 = mps_gate[11u];
  let g30 = mps_gate[12u];
  let g31 = mps_gate[13u];
  let g32 = mps_gate[14u];
  let g33 = mps_gate[15u];

  mps_theta_dst[base + 0u] = c_add(
    c_add(c_mul(g00, t0), c_mul(g01, t1)),
    c_add(c_mul(g02, t2), c_mul(g03, t3))
  );
  mps_theta_dst[base + 1u] = c_add(
    c_add(c_mul(g10, t0), c_mul(g11, t1)),
    c_add(c_mul(g12, t2), c_mul(g13, t3))
  );
  mps_theta_dst[base + 2u] = c_add(
    c_add(c_mul(g20, t0), c_mul(g21, t1)),
    c_add(c_mul(g22, t2), c_mul(g23, t3))
  );
  mps_theta_dst[base + 3u] = c_add(
    c_add(c_mul(g30, t0), c_mul(g31, t1)),
    c_add(c_mul(g32, t2), c_mul(g33, t3))
  );
}
`;
}

export function buildMpsExpectWgsl(precision: PrecisionMode): string {
  const cType = complexTypeFor(precision);
  const rType = realTypeFor(precision);
  const prelude = wgslPrelude(precision);

  return /* wgsl */ `
${prelude}

struct MpsExpectParams {
  chi_l: u32,
  chi_r: u32,
  wg_x: u32,
  pad_a: u32,
};

@group(0) @binding(0) var<storage, read> mps_tensor: array<${cType}>;
@group(0) @binding(1) var<storage, read_write> mps_pair_probs: array<${rType}>;
@group(0) @binding(2) var<uniform> u_mps: MpsExpectParams;

@compute @workgroup_size(256)
fn k_mps_expectation_z_canonical(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pair_idx = flat_gid(gid, u_mps.wg_x, 256u);
  let total_pairs = u_mps.chi_l * u_mps.chi_r;
  if (pair_idx >= total_pairs) {
    return;
  }

  let base = pair_idx * 2u;
  let a0 = mps_tensor[base + 0u];
  let a1 = mps_tensor[base + 1u];
  let p0 = c_norm_sq(a0);
  let p1 = c_norm_sq(a1);
  mps_pair_probs[pair_idx * 2u] = p0;
  mps_pair_probs[pair_idx * 2u + 1u] = p1;
}
`;
}
