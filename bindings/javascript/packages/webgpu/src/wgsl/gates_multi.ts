/**
 * Three-Qubit, Multi-Qubit, Walsh-Hadamard Butterfly & Grover WGSL Kernels (df64 & f32)
 *
 * ZERO WGSL reserved words.
 */

import type { PrecisionMode } from '../types';
import { complexTypeFor, realTypeFor, wgslPrelude } from './common';

export function buildGatesMultiWgsl(precision: PrecisionMode): string {
  const cType = complexTypeFor(precision);
  const rType = realTypeFor(precision);
  const prelude = wgslPrelude(precision);

  // wht_local_block uses 256 shared amplitudes:
  //   df64: 256 * 16 bytes = 4096 bytes (<= 16384 B Dawn limit)
  //   f32:  256 * 8 bytes  = 2048 bytes
  return /* wgsl */ `
${prelude}

struct ParamsMulti {
  item_count: u32,
  q_a: u32,
  q_b: u32,
  q_c: u32,
  s_0: u32,
  s_1: u32,
  s_2: u32,
  wg_x: u32,
  mask_u32: u32,
  aux_u32: u32,
  pad_a: u32,
  pad_b: u32,
  scale_val: ${rType},
  pad_r: ${rType},
};

@group(0) @binding(0) var<storage, read_write> state_buf: array<${cType}>;
@group(0) @binding(1) var<uniform> u_param: ParamsMulti;

var<workgroup> wht_tile: array<${cType}, 256>;

@compute @workgroup_size(256)
fn k_toffoli(@builtin(global_invocation_id) gid: vec3<u32>) {
  let oct_idx = flat_gid(gid, u_param.wg_x, 256u);
  if (oct_idx >= u_param.item_count) {
    return;
  }
  let t1 = insert_zero_bit(oct_idx, u_param.s_0);
  let t2 = insert_zero_bit(t1, u_param.s_1);
  let base_000 = insert_zero_bit(t2, u_param.s_2);
  let i0 = base_000 | (1u << u_param.q_a) | (1u << u_param.q_b);
  let i1 = i0 | (1u << u_param.q_c);
  let a0 = state_buf[i0];
  state_buf[i0] = state_buf[i1];
  state_buf[i1] = a0;
}

@compute @workgroup_size(256)
fn k_fredkin(@builtin(global_invocation_id) gid: vec3<u32>) {
  let oct_idx = flat_gid(gid, u_param.wg_x, 256u);
  if (oct_idx >= u_param.item_count) {
    return;
  }
  let t1 = insert_zero_bit(oct_idx, u_param.s_0);
  let t2 = insert_zero_bit(t1, u_param.s_1);
  let base_000 = insert_zero_bit(t2, u_param.s_2);
  let ctrl_base = base_000 | (1u << u_param.q_a);
  let i0 = ctrl_base | (1u << u_param.q_b);
  let i1 = ctrl_base | (1u << u_param.q_c);
  let a0 = state_buf[i0];
  state_buf[i0] = state_buf[i1];
  state_buf[i1] = a0;
}

@compute @workgroup_size(256)
fn k_mcx(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pair_idx = flat_gid(gid, u_param.wg_x, 256u);
  if (pair_idx >= u_param.item_count) {
    return;
  }
  let i0 = insert_zero_bit(pair_idx, u_param.q_a);
  if ((i0 & u_param.mask_u32) == u_param.mask_u32) {
    let i1 = i0 | (1u << u_param.q_a);
    let a0 = state_buf[i0];
    state_buf[i0] = state_buf[i1];
    state_buf[i1] = a0;
  }
}

@compute @workgroup_size(256)
fn k_mcz(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = flat_gid(gid, u_param.wg_x, 256u);
  if (idx >= u_param.item_count) {
    return;
  }
  if ((idx & u_param.mask_u32) == u_param.mask_u32) {
    state_buf[idx] = c_neg(state_buf[idx]);
  }
}

@compute @workgroup_size(256)
fn k_grover_oracle(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x == 0u && gid.y == 0u) {
    let idx = u_param.q_a;
    if (idx < u_param.item_count) {
      state_buf[idx] = c_neg(state_buf[idx]);
    }
  }
}

@compute @workgroup_size(256)
fn k_grover_negate_nonzero(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = flat_gid(gid, u_param.wg_x, 256u);
  if (idx >= u_param.item_count || idx == 0u) {
    return;
  }
  state_buf[idx] = c_neg(state_buf[idx]);
}

@compute @workgroup_size(128)
fn k_wht_local_block(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let block_idx = wg_id.y * u_param.wg_x + wg_id.x;
  if (block_idx >= u_param.aux_u32) {
    return;
  }
  let block_dim = u_param.item_count;
  let block_q = u_param.q_a;
  let tid = lid.x;
  let half_dim = block_dim >> 1u;
  let is_participant = tid < half_dim;

  let base = block_idx * block_dim;
  let idx_a = tid * 2u;
  let idx_b = idx_a + 1u;
  if (is_participant) {
    wht_tile[idx_a] = state_buf[base + idx_a];
    wht_tile[idx_b] = state_buf[base + idx_b];
  }
  workgroupBarrier();

  for (var stage_q: u32 = 0u; stage_q < block_q; stage_q = stage_q + 1u) {
    var i0: u32 = 0u;
    var i1: u32 = 0u;
    var v0: ${cType} = c_zero();
    var v1: ${cType} = c_zero();
    if (is_participant) {
      i0 = insert_zero_bit(tid, stage_q);
      i1 = i0 | (1u << stage_q);
      v0 = wht_tile[i0];
      v1 = wht_tile[i1];
    }
    workgroupBarrier();
    if (is_participant) {
      wht_tile[i0] = c_add(v0, v1);
      wht_tile[i1] = c_sub(v0, v1);
    }
    workgroupBarrier();
  }

  if (is_participant) {
    state_buf[base + idx_a] = c_scale(wht_tile[idx_a], u_param.scale_val);
    state_buf[base + idx_b] = c_scale(wht_tile[idx_b], u_param.scale_val);
  }
}

@compute @workgroup_size(256)
fn k_wht_global_qubit(@builtin(global_invocation_id) gid: vec3<u32>) {
  let pair_idx = flat_gid(gid, u_param.wg_x, 256u);
  if (pair_idx >= u_param.item_count) {
    return;
  }
  let i0 = insert_zero_bit(pair_idx, u_param.q_a);
  let i1 = i0 | (1u << u_param.q_a);
  let a0 = state_buf[i0];
  let a1 = state_buf[i1];
  state_buf[i0] = c_scale(c_add(a0, a1), u_param.scale_val);
  state_buf[i1] = c_scale(c_sub(a0, a1), u_param.scale_val);
}
`;
}
