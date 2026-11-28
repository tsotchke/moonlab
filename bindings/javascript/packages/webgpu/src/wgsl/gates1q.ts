/**
 * Single-Qubit Gate WGSL Kernels (df64 & f32)
 *
 * Parity contracts:
 * - RZ(theta) = diag(exp(-i*theta/2), exp(+i*theta/2)) matching src/quantum/gates.c:488-489
 * - apply1Q(q, m00, m01, m10, m11) row-major 2x2 unitary matching src/quantum/gates.c:1354-1393
 *
 * ZERO WGSL reserved words used anywhere in identifiers or struct fields.
 */

import type { PrecisionMode } from '../types';
import { complexTypeFor, realTypeFor, wgslPrelude } from './common';

export function buildGates1qWgsl(precision: PrecisionMode): string {
  const cType = complexTypeFor(precision);
  const rType = realTypeFor(precision);
  const prelude = wgslPrelude(precision);

  // Uniform struct padded cleanly to 16-byte alignment (max 96 bytes in df64).
  return /* wgsl */ `
${prelude}

struct Params1Q {
  pair_count: u32,
  qubit_idx: u32,
  wg_x: u32,
  flag_u32: u32,
  m00: ${cType},
  m01: ${cType},
  m10: ${cType},
  m11: ${cType},
};

@group(0) @binding(0) var<storage, read_write> state_buf: array<${cType}>;
@group(0) @binding(1) var<uniform> u_param: Params1Q;

@compute @workgroup_size(256)
fn k_apply_1q(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pair_idx = flat_gid(gid, u_param.wg_x, 256u);
  if (pair_idx >= u_param.pair_count) {
    return;
  }
  let i0 = insert_zero_bit(pair_idx, u_param.qubit_idx);
  let i1 = i0 | (1u << u_param.qubit_idx);
  let a0 = state_buf[i0];
  let a1 = state_buf[i1];
  state_buf[i0] = c_add(c_mul(u_param.m00, a0), c_mul(u_param.m01, a1));
  state_buf[i1] = c_add(c_mul(u_param.m10, a0), c_mul(u_param.m11, a1));
}

@compute @workgroup_size(256)
fn k_apply_1q_diag(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pair_idx = flat_gid(gid, u_param.wg_x, 256u);
  if (pair_idx >= u_param.pair_count) {
    return;
  }
  let i0 = insert_zero_bit(pair_idx, u_param.qubit_idx);
  let i1 = i0 | (1u << u_param.qubit_idx);
  state_buf[i0] = c_mul(u_param.m00, state_buf[i0]);
  state_buf[i1] = c_mul(u_param.m11, state_buf[i1]);
}

@compute @workgroup_size(256)
fn k_hadamard(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pair_idx = flat_gid(gid, u_param.wg_x, 256u);
  if (pair_idx >= u_param.pair_count) {
    return;
  }
  let i0 = insert_zero_bit(pair_idx, u_param.qubit_idx);
  let i1 = i0 | (1u << u_param.qubit_idx);
  let a0 = state_buf[i0];
  let a1 = state_buf[i1];
  let inv_sqrt2: ${rType} = c_re(u_param.m00);
  state_buf[i0] = c_scale(c_add(a0, a1), inv_sqrt2);
  state_buf[i1] = c_scale(c_sub(a0, a1), inv_sqrt2);
}

@compute @workgroup_size(256)
fn k_pauli_x(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pair_idx = flat_gid(gid, u_param.wg_x, 256u);
  if (pair_idx >= u_param.pair_count) {
    return;
  }
  let i0 = insert_zero_bit(pair_idx, u_param.qubit_idx);
  let i1 = i0 | (1u << u_param.qubit_idx);
  let a0 = state_buf[i0];
  state_buf[i0] = state_buf[i1];
  state_buf[i1] = a0;
}

@compute @workgroup_size(256)
fn k_pauli_y(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pair_idx = flat_gid(gid, u_param.wg_x, 256u);
  if (pair_idx >= u_param.pair_count) {
    return;
  }
  let i0 = insert_zero_bit(pair_idx, u_param.qubit_idx);
  let i1 = i0 | (1u << u_param.qubit_idx);
  let a0 = state_buf[i0];
  let a1 = state_buf[i1];
  state_buf[i0] = c_mul_neg_i(a1);
  state_buf[i1] = c_mul_i(a0);
}

@compute @workgroup_size(256)
fn k_pauli_z(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pair_idx = flat_gid(gid, u_param.wg_x, 256u);
  if (pair_idx >= u_param.pair_count) {
    return;
  }
  let i0 = insert_zero_bit(pair_idx, u_param.qubit_idx);
  let i1 = i0 | (1u << u_param.qubit_idx);
  state_buf[i1] = c_neg(state_buf[i1]);
}

@compute @workgroup_size(256)
fn k_phase_s(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pair_idx = flat_gid(gid, u_param.wg_x, 256u);
  if (pair_idx >= u_param.pair_count) {
    return;
  }
  let i0 = insert_zero_bit(pair_idx, u_param.qubit_idx);
  let i1 = i0 | (1u << u_param.qubit_idx);
  state_buf[i1] = c_mul_i(state_buf[i1]);
}

@compute @workgroup_size(256)
fn k_phase_sdg(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pair_idx = flat_gid(gid, u_param.wg_x, 256u);
  if (pair_idx >= u_param.pair_count) {
    return;
  }
  let i0 = insert_zero_bit(pair_idx, u_param.qubit_idx);
  let i1 = i0 | (1u << u_param.qubit_idx);
  state_buf[i1] = c_mul_neg_i(state_buf[i1]);
}

@compute @workgroup_size(256)
fn k_phase_only(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pair_idx = flat_gid(gid, u_param.wg_x, 256u);
  if (pair_idx >= u_param.pair_count) {
    return;
  }
  let i0 = insert_zero_bit(pair_idx, u_param.qubit_idx);
  let i1 = i0 | (1u << u_param.qubit_idx);
  state_buf[i1] = c_mul(u_param.m11, state_buf[i1]);
}

@compute @workgroup_size(256)
fn k_rz_gate(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pair_idx = flat_gid(gid, u_param.wg_x, 256u);
  if (pair_idx >= u_param.pair_count) {
    return;
  }
  let i0 = insert_zero_bit(pair_idx, u_param.qubit_idx);
  let i1 = i0 | (1u << u_param.qubit_idx);
  // m00 = exp(-i*theta/2), m11 = exp(+i*theta/2) per gates.c:488-489
  state_buf[i0] = c_mul(u_param.m00, state_buf[i0]);
  state_buf[i1] = c_mul(u_param.m11, state_buf[i1]);
}
`;
}
