/**
 * Two-Qubit Gate WGSL Kernels (df64 & f32)
 *
 * Parity contract:
 * - apply_two_qubit_gate(q1, q2, matrix[4][4]) matches src/quantum/gates.c:1417-1479:
 *   bit 0 (LSB) = q1 (control), bit 1 (MSB) = q2 (target), identical for q1 < q2 and q1 > q2.
 */

import type { PrecisionMode } from '../types';
import { complexTypeFor, wgslPrelude } from './common';

export function buildGates2qWgsl(precision: PrecisionMode): string {
  const cType = complexTypeFor(precision);
  const prelude = wgslPrelude(precision);
  const matRead = (idx: number): string =>
    precision === 'df64' ? `u_param.mat[${idx}u]` : `u_param.mat[${idx}u].xy`;

  // Uniform size:
  //   16 bytes header + 16 * 16 bytes (array<vec4<f32>, 16>, 16B stride required by WGSL uniform layout) = 272 bytes
  return /* wgsl */ `
${prelude}

struct Params2Q {
  quad_count: u32,
  q1_idx: u32,
  q2_idx: u32,
  wg_x: u32,
  mat: array<vec4<f32>, 16>,
};

@group(0) @binding(0) var<storage, read_write> state_buf: array<${cType}>;
@group(0) @binding(1) var<uniform> u_param: Params2Q;

@compute @workgroup_size(256)
fn k_apply_2q(@builtin(global_invocation_id) gid: vec3<u32>) {
  let quad_idx = flat_gid(gid, u_param.wg_x, 256u);
  if (quad_idx >= u_param.quad_count) {
    return;
  }
  let low_q = min(u_param.q1_idx, u_param.q2_idx);
  let high_q = max(u_param.q1_idx, u_param.q2_idx);
  let t1 = insert_zero_bit(quad_idx, low_q);
  let idx_00 = insert_zero_bit(t1, high_q);
  let idx_01 = idx_00 | (1u << u_param.q1_idx);
  let idx_10 = idx_00 | (1u << u_param.q2_idx);
  let idx_11 = idx_01 | (1u << u_param.q2_idx);

  let a0 = state_buf[idx_00];
  let a1 = state_buf[idx_01];
  let a2 = state_buf[idx_10];
  let a3 = state_buf[idx_11];

  state_buf[idx_00] = c_add(
    c_add(c_mul(${matRead(0)}, a0), c_mul(${matRead(1)}, a1)),
    c_add(c_mul(${matRead(2)}, a2), c_mul(${matRead(3)}, a3))
  );
  state_buf[idx_01] = c_add(
    c_add(c_mul(${matRead(4)}, a0), c_mul(${matRead(5)}, a1)),
    c_add(c_mul(${matRead(6)}, a2), c_mul(${matRead(7)}, a3))
  );
  state_buf[idx_10] = c_add(
    c_add(c_mul(${matRead(8)}, a0), c_mul(${matRead(9)}, a1)),
    c_add(c_mul(${matRead(10)}, a2), c_mul(${matRead(11)}, a3))
  );
  state_buf[idx_11] = c_add(
    c_add(c_mul(${matRead(12)}, a0), c_mul(${matRead(13)}, a1)),
    c_add(c_mul(${matRead(14)}, a2), c_mul(${matRead(15)}, a3))
  );
}

@compute @workgroup_size(256)
fn k_cnot(@builtin(global_invocation_id) gid: vec3<u32>) {
  let quad_idx = flat_gid(gid, u_param.wg_x, 256u);
  if (quad_idx >= u_param.quad_count) {
    return;
  }
  let low_q = min(u_param.q1_idx, u_param.q2_idx);
  let high_q = max(u_param.q1_idx, u_param.q2_idx);
  let t1 = insert_zero_bit(quad_idx, low_q);
  let idx_00 = insert_zero_bit(t1, high_q);
  let idx_10_ctrl = idx_00 | (1u << u_param.q1_idx);
  let idx_11 = idx_10_ctrl | (1u << u_param.q2_idx);

  let a10 = state_buf[idx_10_ctrl];
  state_buf[idx_10_ctrl] = state_buf[idx_11];
  state_buf[idx_11] = a10;
}

@compute @workgroup_size(256)
fn k_cz(@builtin(global_invocation_id) gid: vec3<u32>) {
  let quad_idx = flat_gid(gid, u_param.wg_x, 256u);
  if (quad_idx >= u_param.quad_count) {
    return;
  }
  let low_q = min(u_param.q1_idx, u_param.q2_idx);
  let high_q = max(u_param.q1_idx, u_param.q2_idx);
  let t1 = insert_zero_bit(quad_idx, low_q);
  let idx_00 = insert_zero_bit(t1, high_q);
  let idx_11 = idx_00 | (1u << u_param.q1_idx) | (1u << u_param.q2_idx);
  state_buf[idx_11] = c_neg(state_buf[idx_11]);
}

@compute @workgroup_size(256)
fn k_cy(@builtin(global_invocation_id) gid: vec3<u32>) {
  let quad_idx = flat_gid(gid, u_param.wg_x, 256u);
  if (quad_idx >= u_param.quad_count) {
    return;
  }
  let low_q = min(u_param.q1_idx, u_param.q2_idx);
  let high_q = max(u_param.q1_idx, u_param.q2_idx);
  let t1 = insert_zero_bit(quad_idx, low_q);
  let idx_00 = insert_zero_bit(t1, high_q);
  let idx_10_ctrl = idx_00 | (1u << u_param.q1_idx);
  let idx_11 = idx_10_ctrl | (1u << u_param.q2_idx);

  let a0 = state_buf[idx_10_ctrl];
  let a1 = state_buf[idx_11];
  state_buf[idx_10_ctrl] = c_mul_neg_i(a1);
  state_buf[idx_11] = c_mul_i(a0);
}

@compute @workgroup_size(256)
fn k_swap(@builtin(global_invocation_id) gid: vec3<u32>) {
  let quad_idx = flat_gid(gid, u_param.wg_x, 256u);
  if (quad_idx >= u_param.quad_count) {
    return;
  }
  let low_q = min(u_param.q1_idx, u_param.q2_idx);
  let high_q = max(u_param.q1_idx, u_param.q2_idx);
  let t1 = insert_zero_bit(quad_idx, low_q);
  let idx_00 = insert_zero_bit(t1, high_q);
  let idx_01 = idx_00 | (1u << u_param.q1_idx);
  let idx_10 = idx_00 | (1u << u_param.q2_idx);

  let a01 = state_buf[idx_01];
  state_buf[idx_01] = state_buf[idx_10];
  state_buf[idx_10] = a01;
}

@compute @workgroup_size(256)
fn k_cphase(@builtin(global_invocation_id) gid: vec3<u32>) {
  let quad_idx = flat_gid(gid, u_param.wg_x, 256u);
  if (quad_idx >= u_param.quad_count) {
    return;
  }
  let low_q = min(u_param.q1_idx, u_param.q2_idx);
  let high_q = max(u_param.q1_idx, u_param.q2_idx);
  let t1 = insert_zero_bit(quad_idx, low_q);
  let idx_00 = insert_zero_bit(t1, high_q);
  let idx_11 = idx_00 | (1u << u_param.q1_idx) | (1u << u_param.q2_idx);
  state_buf[idx_11] = c_mul(${matRead(0)}, state_buf[idx_11]);
}

@compute @workgroup_size(256)
fn k_controlled_1q(@builtin(global_invocation_id) gid: vec3<u32>) {
  let quad_idx = flat_gid(gid, u_param.wg_x, 256u);
  if (quad_idx >= u_param.quad_count) {
    return;
  }
  let low_q = min(u_param.q1_idx, u_param.q2_idx);
  let high_q = max(u_param.q1_idx, u_param.q2_idx);
  let t1 = insert_zero_bit(quad_idx, low_q);
  let idx_00 = insert_zero_bit(t1, high_q);
  let idx_10_ctrl = idx_00 | (1u << u_param.q1_idx);
  let idx_11 = idx_10_ctrl | (1u << u_param.q2_idx);

  let a0 = state_buf[idx_10_ctrl];
  let a1 = state_buf[idx_11];
  state_buf[idx_10_ctrl] = c_add(c_mul(${matRead(0)}, a0), c_mul(${matRead(1)}, a1));
  state_buf[idx_11] = c_add(c_mul(${matRead(2)}, a0), c_mul(${matRead(3)}, a1));
}
`;
}
