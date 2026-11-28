/**
 * Reduction, Measurement, Normalization & State-Mutation WGSL Kernels (df64 & f32)
 *
 * ZERO WGSL reserved words.
 */

import type { PrecisionMode } from '../types';
import { complexTypeFor, realTypeFor, wgslPrelude } from './common';

export function buildReductionsWgsl(precision: PrecisionMode): string {
  const cType = complexTypeFor(precision);
  const rType = realTypeFor(precision);
  const prelude = wgslPrelude(precision);

  // Uses ParamsReduce (64 bytes in df64, 48 bytes in f32 -> padded to 64).
  return /* wgsl */ `
${prelude}

struct ParamsReduce {
  item_count: u32,
  qubit_a: u32,
  qubit_b: u32,
  wg_x: u32,
  mask_a: u32,
  mask_b: u32,
  y_mod4: u32,
  in_offset: u32,
  out_offset: u32,
  total_wgs: u32,
  pad_b: u32,
  pad_c: u32,
  scalar_val: ${rType},
  pad_r: ${rType},
};

@group(0) @binding(0) var<storage, read> state_ro: array<${cType}>;
@group(0) @binding(1) var<storage, read_write> scratch_rw: array<${rType}>;
@group(0) @binding(2) var<uniform> u_param: ParamsReduce;

var<workgroup> wg_r: array<${rType}, 256>;

fn workgroup_reduce_real(tid: u32, wg_idx: u32, out_base: u32) {
  workgroupBarrier();
  var stride_wg: u32 = 128u;
  while (stride_wg > 0u) {
    if (tid < stride_wg) {
      wg_r[tid] = r_add(wg_r[tid], wg_r[tid + stride_wg]);
    }
    workgroupBarrier();
    stride_wg = stride_wg >> 1u;
  }
  if (tid == 0u) {
    scratch_rw[out_base + wg_idx] = wg_r[0u];
  }
}

@compute @workgroup_size(256)
fn k_probabilities(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = flat_gid(gid, u_param.wg_x, 256u);
  if (idx >= u_param.item_count) {
    return;
  }
  scratch_rw[idx] = c_norm_sq(state_ro[idx]);
}

@compute @workgroup_size(256)
fn k_reduce_norm_sq(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let idx = flat_gid(gid, u_param.wg_x, 256u);
  let wg_idx = wg_id.y * u_param.wg_x + wg_id.x;
  if (wg_idx >= u_param.total_wgs) {
    return;
  }
  var acc: ${rType} = r_zero();
  if (idx < u_param.item_count) {
    acc = c_norm_sq(state_ro[idx]);
  }
  wg_r[lid.x] = acc;
  workgroup_reduce_real(lid.x, wg_idx, u_param.out_offset);
}

@compute @workgroup_size(256)
fn k_reduce_prob_one(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let idx = flat_gid(gid, u_param.wg_x, 256u);
  let wg_idx = wg_id.y * u_param.wg_x + wg_id.x;
  if (wg_idx >= u_param.total_wgs) {
    return;
  }
  var acc: ${rType} = r_zero();
  if (idx < u_param.item_count) {
    if ((idx & u_param.mask_a) != 0u) {
      acc = c_norm_sq(state_ro[idx]);
    }
  }
  wg_r[lid.x] = acc;
  workgroup_reduce_real(lid.x, wg_idx, u_param.out_offset);
}

@compute @workgroup_size(256)
fn k_reduce_exp_x(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let pair_idx = flat_gid(gid, u_param.wg_x, 256u);
  let wg_idx = wg_id.y * u_param.wg_x + wg_id.x;
  if (wg_idx >= u_param.total_wgs) {
    return;
  }
  var acc: ${rType} = r_zero();
  if (pair_idx < u_param.item_count) {
    let i0 = insert_zero_bit(pair_idx, u_param.qubit_a);
    let i1 = i0 | (1u << u_param.qubit_a);
    let inner = c_inner(state_ro[i0], state_ro[i1]);
    let re = c_re(inner);
    acc = r_add(re, re);
  }
  wg_r[lid.x] = acc;
  workgroup_reduce_real(lid.x, wg_idx, u_param.out_offset);
}

@compute @workgroup_size(256)
fn k_reduce_exp_y(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let pair_idx = flat_gid(gid, u_param.wg_x, 256u);
  let wg_idx = wg_id.y * u_param.wg_x + wg_id.x;
  if (wg_idx >= u_param.total_wgs) {
    return;
  }
  var acc: ${rType} = r_zero();
  if (pair_idx < u_param.item_count) {
    let i0 = insert_zero_bit(pair_idx, u_param.qubit_a);
    let i1 = i0 | (1u << u_param.qubit_a);
    let inner = c_inner(state_ro[i0], state_ro[i1]);
    let im = c_im(inner);
    acc = r_add(im, im);
  }
  wg_r[lid.x] = acc;
  workgroup_reduce_real(lid.x, wg_idx, u_param.out_offset);
}

@compute @workgroup_size(256)
fn k_reduce_corr_zz(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let idx = flat_gid(gid, u_param.wg_x, 256u);
  let wg_idx = wg_id.y * u_param.wg_x + wg_id.x;
  if (wg_idx >= u_param.total_wgs) {
    return;
  }
  var acc: ${rType} = r_zero();
  if (idx < u_param.item_count) {
    let p = c_norm_sq(state_ro[idx]);
    let b1 = (idx & u_param.mask_a) != 0u;
    let b2 = (idx & u_param.mask_b) != 0u;
    if (b1 == b2) {
      acc = p;
    } else {
      acc = r_neg(p);
    }
  }
  wg_r[lid.x] = acc;
  workgroup_reduce_real(lid.x, wg_idx, u_param.out_offset);
}

@compute @workgroup_size(256)
fn k_reduce_pauli_exp(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let idx = flat_gid(gid, u_param.wg_x, 256u);
  let wg_idx = wg_id.y * u_param.wg_x + wg_id.x;
  if (wg_idx >= u_param.total_wgs) {
    return;
  }
  var acc: ${rType} = r_zero();
  if (idx < u_param.item_count) {
    let partner = idx ^ u_param.mask_a;
    let prod = c_inner(state_ro[partner], state_ro[idx]);
    var term: ${rType} = r_zero();
    if (u_param.y_mod4 == 0u) {
      term = c_re(prod);
    } else if (u_param.y_mod4 == 1u) {
      term = r_neg(c_im(prod));
    } else if (u_param.y_mod4 == 2u) {
      term = r_neg(c_re(prod));
    } else {
      term = c_im(prod);
    }
    let z_parity = countOneBits(idx & u_param.mask_b) & 1u;
    if (z_parity == 1u) {
      term = r_neg(term);
    }
    acc = term;
  }
  wg_r[lid.x] = acc;
  workgroup_reduce_real(lid.x, wg_idx, u_param.out_offset);
}

@compute @workgroup_size(256)
fn k_reduce_sum_scalars(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let idx = flat_gid(gid, u_param.wg_x, 256u);
  let wg_idx = wg_id.y * u_param.wg_x + wg_id.x;
  if (wg_idx >= u_param.total_wgs) {
    return;
  }
  var acc: ${rType} = r_zero();
  if (idx < u_param.item_count) {
    acc = scratch_rw[u_param.in_offset + idx];
  }
  wg_r[lid.x] = acc;
  workgroup_reduce_real(lid.x, wg_idx, u_param.out_offset);
}
`;
}

export function buildInnerProductWgsl(precision: PrecisionMode): string {
  const cType = complexTypeFor(precision);
  const rType = realTypeFor(precision);
  const prelude = wgslPrelude(precision);

  return /* wgsl */ `
${prelude}

struct ParamsInner {
  item_count: u32,
  wg_x: u32,
  total_wgs: u32,
  out_offset: u32,
};

@group(0) @binding(0) var<storage, read> state_a: array<${cType}>;
@group(0) @binding(1) var<storage, read> state_b: array<${cType}>;
@group(0) @binding(2) var<storage, read_write> scratch_rw: array<${rType}>;
@group(0) @binding(3) var<uniform> u_param: ParamsInner;

var<workgroup> wg_c: array<${cType}, 256>;

fn workgroup_reduce_complex(tid: u32, wg_idx: u32, out_base: u32) {
  workgroupBarrier();
  var stride_wg: u32 = 128u;
  while (stride_wg > 0u) {
    if (tid < stride_wg) {
      wg_c[tid] = c_add(wg_c[tid], wg_c[tid + stride_wg]);
    }
    workgroupBarrier();
    stride_wg = stride_wg >> 1u;
  }
  if (tid == 0u) {
    let v = wg_c[0u];
    let dst = out_base + wg_idx * 2u;
    scratch_rw[dst] = c_re(v);
    scratch_rw[dst + 1u] = c_im(v);
  }
}

@compute @workgroup_size(256)
fn k_reduce_inner_product(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let idx = flat_gid(gid, u_param.wg_x, 256u);
  let wg_idx = wg_id.y * u_param.wg_x + wg_id.x;
  if (wg_idx >= u_param.total_wgs) {
    return;
  }
  var acc: ${cType} = c_zero();
  if (idx < u_param.item_count) {
    acc = c_inner(state_a[idx], state_b[idx]);
  }
  wg_c[lid.x] = acc;
  workgroup_reduce_complex(lid.x, wg_idx, u_param.out_offset);
}
`;
}

export function buildStateMutationWgsl(precision: PrecisionMode): string {
  const cType = complexTypeFor(precision);
  const rType = realTypeFor(precision);
  const prelude = wgslPrelude(precision);

  return /* wgsl */ `
${prelude}

struct ParamsMutate {
  item_count: u32,
  qubit_idx: u32,
  outcome_u32: u32,
  wg_x: u32,
  basis_idx: u32,
  pad_a: u32,
  pad_b: u32,
  pad_c: u32,
  unit_one: ${cType},
  scale_val: ${rType},
  pad_r: ${rType},
};

@group(0) @binding(0) var<storage, read_write> state_buf: array<${cType}>;
@group(0) @binding(1) var<uniform> u_param: ParamsMutate;

@compute @workgroup_size(256)
fn k_normalize_state(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = flat_gid(gid, u_param.wg_x, 256u);
  if (idx >= u_param.item_count) {
    return;
  }
  state_buf[idx] = c_scale(state_buf[idx], u_param.scale_val);
}

@compute @workgroup_size(256)
fn k_collapse_qubit(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = flat_gid(gid, u_param.wg_x, 256u);
  if (idx >= u_param.item_count) {
    return;
  }
  let bit_val = (idx >> u_param.qubit_idx) & 1u;
  if (bit_val == u_param.outcome_u32) {
    state_buf[idx] = c_scale(state_buf[idx], u_param.scale_val);
  } else {
    state_buf[idx] = c_zero();
  }
}

@compute @workgroup_size(256)
fn k_collapse_basis(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = flat_gid(gid, u_param.wg_x, 256u);
  if (idx >= u_param.item_count) {
    return;
  }
  if (idx == u_param.basis_idx) {
    state_buf[idx] = u_param.unit_one;
  } else {
    state_buf[idx] = c_zero();
  }
}
`;
}
