/**
 * @tsotchkecorp/moonlab-webgpu
 * Persistent GPU-resident WebGPU quantum simulation backend with fma-protected df64 precision.
 */

export * from './types';
export * from './df64';
export * from './device';
export * from './buffer-pool';
export * from './pipelines';
export * from './quantum-state';
export * from './mps';
export * from './backend';
export {
  WGSL_RESERVED_WORDS,
  DF64_MATH_WGSL,
  F32_MATH_WGSL,
  wgslPrelude,
} from './wgsl/common';
export { buildGates1qWgsl } from './wgsl/gates1q';
export { buildGates2qWgsl } from './wgsl/gates2q';
export { buildGatesMultiWgsl } from './wgsl/gates_multi';
export {
  buildReductionsWgsl,
  buildInnerProductWgsl,
  buildStateMutationWgsl,
} from './wgsl/reductions';
export { buildMpsWgsl, buildMpsExpectWgsl } from './wgsl/mps';
