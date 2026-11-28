/**
 * Dawn-Safe Explicit WebGPU Pipeline Cache & 2D Dispatch Grid Calculator.
 *
 * CRITICAL HARDWARE INVARIANT:
 * - Always uses explicit createBindGroupLayout + createPipelineLayout + synchronous createComputePipeline.
 * - Never uses layout: 'auto', createComputePipelineAsync, or @builtin(num_workgroups),
 *   which crash dawn.node (tpp.c:83 / std::system_error).
 * - Scales beyond 65,535 workgroups via 2D dispatch (wgX = min(totalWgs, 65535), wgY = ceil(totalWgs / 65535))
 *   with wg_x passed in uniform parameters.
 */

import type { DispatchGrid, PrecisionMode } from './types';
import { buildGates1qWgsl } from './wgsl/gates1q';
import { buildGates2qWgsl } from './wgsl/gates2q';
import { buildGatesMultiWgsl } from './wgsl/gates_multi';
import {
  buildInnerProductWgsl,
  buildReductionsWgsl,
  buildStateMutationWgsl,
} from './wgsl/reductions';
import { buildMpsExpectWgsl, buildMpsWgsl } from './wgsl/mps';

export type BindLayoutKind =
  | 'stateOnly'
  | 'stateScratch'
  | 'stateStateScratch'
  | 'mpsTheta'
  | 'mpsExpect';

export type ShaderModuleKey =
  | 'gates1q'
  | 'gates2q'
  | 'gatesMulti'
  | 'reductions'
  | 'innerProduct'
  | 'stateMutation'
  | 'mpsTheta'
  | 'mpsExpect';

export type KernelEntryPoint =
  // gates1q
  | 'k_apply_1q'
  | 'k_apply_1q_diag'
  | 'k_hadamard'
  | 'k_pauli_x'
  | 'k_pauli_y'
  | 'k_pauli_z'
  | 'k_phase_s'
  | 'k_phase_sdg'
  | 'k_phase_only'
  | 'k_rz_gate'
  // gates2q
  | 'k_apply_2q'
  | 'k_cnot'
  | 'k_cz'
  | 'k_cy'
  | 'k_swap'
  | 'k_cphase'
  | 'k_controlled_1q'
  // gatesMulti
  | 'k_toffoli'
  | 'k_fredkin'
  | 'k_mcx'
  | 'k_mcz'
  | 'k_grover_oracle'
  | 'k_grover_negate_nonzero'
  | 'k_wht_local_block'
  | 'k_wht_global_qubit'
  // reductions
  | 'k_probabilities'
  | 'k_reduce_norm_sq'
  | 'k_reduce_prob_one'
  | 'k_reduce_exp_x'
  | 'k_reduce_exp_y'
  | 'k_reduce_corr_zz'
  | 'k_reduce_pauli_exp'
  | 'k_reduce_sum_scalars'
  // innerProduct
  | 'k_reduce_inner_product'
  // stateMutation
  | 'k_normalize_state'
  | 'k_collapse_qubit'
  | 'k_collapse_basis'
  // mpsTheta & mpsExpect
  | 'k_mps_apply_gate_theta'
  | 'k_mps_expectation_z_canonical';

export interface ShaderDescriptor {
  moduleKey: ShaderModuleKey;
  precision: PrecisionMode;
  code: string;
  entryPoints: KernelEntryPoint[];
}

const KERNEL_SPEC: Record<
  KernelEntryPoint,
  { moduleKey: ShaderModuleKey; layoutKind: BindLayoutKind }
> = {
  k_apply_1q: { moduleKey: 'gates1q', layoutKind: 'stateOnly' },
  k_apply_1q_diag: { moduleKey: 'gates1q', layoutKind: 'stateOnly' },
  k_hadamard: { moduleKey: 'gates1q', layoutKind: 'stateOnly' },
  k_pauli_x: { moduleKey: 'gates1q', layoutKind: 'stateOnly' },
  k_pauli_y: { moduleKey: 'gates1q', layoutKind: 'stateOnly' },
  k_pauli_z: { moduleKey: 'gates1q', layoutKind: 'stateOnly' },
  k_phase_s: { moduleKey: 'gates1q', layoutKind: 'stateOnly' },
  k_phase_sdg: { moduleKey: 'gates1q', layoutKind: 'stateOnly' },
  k_phase_only: { moduleKey: 'gates1q', layoutKind: 'stateOnly' },
  k_rz_gate: { moduleKey: 'gates1q', layoutKind: 'stateOnly' },

  k_apply_2q: { moduleKey: 'gates2q', layoutKind: 'stateOnly' },
  k_cnot: { moduleKey: 'gates2q', layoutKind: 'stateOnly' },
  k_cz: { moduleKey: 'gates2q', layoutKind: 'stateOnly' },
  k_cy: { moduleKey: 'gates2q', layoutKind: 'stateOnly' },
  k_swap: { moduleKey: 'gates2q', layoutKind: 'stateOnly' },
  k_cphase: { moduleKey: 'gates2q', layoutKind: 'stateOnly' },
  k_controlled_1q: { moduleKey: 'gates2q', layoutKind: 'stateOnly' },

  k_toffoli: { moduleKey: 'gatesMulti', layoutKind: 'stateOnly' },
  k_fredkin: { moduleKey: 'gatesMulti', layoutKind: 'stateOnly' },
  k_mcx: { moduleKey: 'gatesMulti', layoutKind: 'stateOnly' },
  k_mcz: { moduleKey: 'gatesMulti', layoutKind: 'stateOnly' },
  k_grover_oracle: { moduleKey: 'gatesMulti', layoutKind: 'stateOnly' },
  k_grover_negate_nonzero: { moduleKey: 'gatesMulti', layoutKind: 'stateOnly' },
  k_wht_local_block: { moduleKey: 'gatesMulti', layoutKind: 'stateOnly' },
  k_wht_global_qubit: { moduleKey: 'gatesMulti', layoutKind: 'stateOnly' },

  k_probabilities: { moduleKey: 'reductions', layoutKind: 'stateScratch' },
  k_reduce_norm_sq: { moduleKey: 'reductions', layoutKind: 'stateScratch' },
  k_reduce_prob_one: { moduleKey: 'reductions', layoutKind: 'stateScratch' },
  k_reduce_exp_x: { moduleKey: 'reductions', layoutKind: 'stateScratch' },
  k_reduce_exp_y: { moduleKey: 'reductions', layoutKind: 'stateScratch' },
  k_reduce_corr_zz: { moduleKey: 'reductions', layoutKind: 'stateScratch' },
  k_reduce_pauli_exp: { moduleKey: 'reductions', layoutKind: 'stateScratch' },
  k_reduce_sum_scalars: { moduleKey: 'reductions', layoutKind: 'stateScratch' },

  k_reduce_inner_product: {
    moduleKey: 'innerProduct',
    layoutKind: 'stateStateScratch',
  },

  k_normalize_state: { moduleKey: 'stateMutation', layoutKind: 'stateOnly' },
  k_collapse_qubit: { moduleKey: 'stateMutation', layoutKind: 'stateOnly' },
  k_collapse_basis: { moduleKey: 'stateMutation', layoutKind: 'stateOnly' },

  k_mps_apply_gate_theta: { moduleKey: 'mpsTheta', layoutKind: 'mpsTheta' },
  k_mps_expectation_z_canonical: {
    moduleKey: 'mpsExpect',
    layoutKind: 'mpsExpect',
  },
};

export function buildShaderCode(
  moduleKey: ShaderModuleKey,
  precision: PrecisionMode
): string {
  switch (moduleKey) {
    case 'gates1q':
      return buildGates1qWgsl(precision);
    case 'gates2q':
      return buildGates2qWgsl(precision);
    case 'gatesMulti':
      return buildGatesMultiWgsl(precision);
    case 'reductions':
      return buildReductionsWgsl(precision);
    case 'innerProduct':
      return buildInnerProductWgsl(precision);
    case 'stateMutation':
      return buildStateMutationWgsl(precision);
    case 'mpsTheta':
      return buildMpsWgsl(precision);
    case 'mpsExpect':
      return buildMpsExpectWgsl(precision);
  }
}

export function getAllShaderDescriptors(): ShaderDescriptor[] {
  const precisions: PrecisionMode[] = ['df64', 'f32'];
  const moduleKeys: ShaderModuleKey[] = [
    'gates1q',
    'gates2q',
    'gatesMulti',
    'reductions',
    'innerProduct',
    'stateMutation',
    'mpsTheta',
    'mpsExpect',
  ];

  const out: ShaderDescriptor[] = [];
  for (const precision of precisions) {
    for (const moduleKey of moduleKeys) {
      const entryPoints = (Object.keys(KERNEL_SPEC) as KernelEntryPoint[]).filter(
        (ep) => KERNEL_SPEC[ep].moduleKey === moduleKey
      );
      out.push({
        moduleKey,
        precision,
        code: buildShaderCode(moduleKey, precision),
        entryPoints,
      });
    }
  }
  return out;
}

export function computeWorkgroupGrid(
  totalWorkgroups: number,
  maxWorkgroupsPerDim = 65535
): DispatchGrid {
  const safeTotal = Math.max(1, totalWorkgroups);
  const wgX = Math.min(safeTotal, maxWorkgroupsPerDim);
  const wgY = Math.ceil(safeTotal / maxWorkgroupsPerDim);
  return {
    wgX,
    wgY,
    totalWorkgroups: safeTotal,
  };
}

export function computeDispatchGrid(
  totalThreads: number,
  workgroupSize = 256,
  maxWorkgroupsPerDim = 65535
): DispatchGrid {
  const totalWorkgroups = Math.max(1, Math.ceil(totalThreads / workgroupSize));
  return computeWorkgroupGrid(totalWorkgroups, maxWorkgroupsPerDim);
}

export class PipelineCache {
  private static readonly perDevice = new WeakMap<GPUDevice, PipelineCache>();

  readonly device: GPUDevice;
  private readonly bindGroupLayouts = new Map<BindLayoutKind, GPUBindGroupLayout>();
  private readonly pipelineLayouts = new Map<BindLayoutKind, GPUPipelineLayout>();
  private readonly shaderModules = new Map<string, GPUShaderModule>();
  private readonly pipelines = new Map<string, GPUComputePipeline>();

  private constructor(device: GPUDevice) {
    this.device = device;
  }

  static forDevice(device: GPUDevice): PipelineCache {
    let cache = PipelineCache.perDevice.get(device);
    if (!cache) {
      cache = new PipelineCache(device);
      PipelineCache.perDevice.set(device, cache);
    }
    return cache;
  }

  getBindGroupLayout(kind: BindLayoutKind): GPUBindGroupLayout {
    let bgl = this.bindGroupLayouts.get(kind);
    if (bgl) return bgl;

    switch (kind) {
      case 'stateOnly':
        bgl = this.device.createBindGroupLayout({
          label: 'moonlab-bgl-state-only',
          entries: [
            {
              binding: 0,
              visibility: GPUShaderStage.COMPUTE,
              buffer: { type: 'storage' },
            },
            {
              binding: 1,
              visibility: GPUShaderStage.COMPUTE,
              buffer: { type: 'uniform', hasDynamicOffset: true },
            },
          ],
        });
        break;
      case 'stateScratch':
        bgl = this.device.createBindGroupLayout({
          label: 'moonlab-bgl-state-scratch',
          entries: [
            {
              binding: 0,
              visibility: GPUShaderStage.COMPUTE,
              buffer: { type: 'read-only-storage' },
            },
            {
              binding: 1,
              visibility: GPUShaderStage.COMPUTE,
              buffer: { type: 'storage' },
            },
            {
              binding: 2,
              visibility: GPUShaderStage.COMPUTE,
              buffer: { type: 'uniform', hasDynamicOffset: true },
            },
          ],
        });
        break;
      case 'stateStateScratch':
        bgl = this.device.createBindGroupLayout({
          label: 'moonlab-bgl-state-state-scratch',
          entries: [
            {
              binding: 0,
              visibility: GPUShaderStage.COMPUTE,
              buffer: { type: 'read-only-storage' },
            },
            {
              binding: 1,
              visibility: GPUShaderStage.COMPUTE,
              buffer: { type: 'read-only-storage' },
            },
            {
              binding: 2,
              visibility: GPUShaderStage.COMPUTE,
              buffer: { type: 'storage' },
            },
            {
              binding: 3,
              visibility: GPUShaderStage.COMPUTE,
              buffer: { type: 'uniform', hasDynamicOffset: true },
            },
          ],
        });
        break;
      case 'mpsTheta':
        bgl = this.device.createBindGroupLayout({
          label: 'moonlab-bgl-mps-theta',
          entries: [
            {
              binding: 0,
              visibility: GPUShaderStage.COMPUTE,
              buffer: { type: 'read-only-storage' },
            },
            {
              binding: 1,
              visibility: GPUShaderStage.COMPUTE,
              buffer: { type: 'storage' },
            },
            {
              binding: 2,
              visibility: GPUShaderStage.COMPUTE,
              buffer: { type: 'read-only-storage' },
            },
            {
              binding: 3,
              visibility: GPUShaderStage.COMPUTE,
              buffer: { type: 'uniform', hasDynamicOffset: false },
            },
          ],
        });
        break;
      case 'mpsExpect':
        bgl = this.device.createBindGroupLayout({
          label: 'moonlab-bgl-mps-expect',
          entries: [
            {
              binding: 0,
              visibility: GPUShaderStage.COMPUTE,
              buffer: { type: 'read-only-storage' },
            },
            {
              binding: 1,
              visibility: GPUShaderStage.COMPUTE,
              buffer: { type: 'storage' },
            },
            {
              binding: 2,
              visibility: GPUShaderStage.COMPUTE,
              buffer: { type: 'uniform', hasDynamicOffset: false },
            },
          ],
        });
        break;
    }

    this.bindGroupLayouts.set(kind, bgl);
    return bgl;
  }

  getPipelineLayout(kind: BindLayoutKind): GPUPipelineLayout {
    let pl = this.pipelineLayouts.get(kind);
    if (!pl) {
      pl = this.device.createPipelineLayout({
        label: `moonlab-pl-${kind}`,
        bindGroupLayouts: [this.getBindGroupLayout(kind)],
      });
      this.pipelineLayouts.set(kind, pl);
    }
    return pl;
  }

  getShaderModule(
    moduleKey: ShaderModuleKey,
    precision: PrecisionMode
  ): GPUShaderModule {
    const key = `${moduleKey}:${precision}`;
    let mod = this.shaderModules.get(key);
    if (!mod) {
      mod = this.device.createShaderModule({
        label: `moonlab-sm-${key}`,
        code: buildShaderCode(moduleKey, precision),
      });
      this.shaderModules.set(key, mod);
    }
    return mod;
  }

  getPipeline(
    entryPoint: KernelEntryPoint,
    precision: PrecisionMode
  ): GPUComputePipeline {
    const key = `${entryPoint}:${precision}`;
    let pipe = this.pipelines.get(key);
    if (!pipe) {
      const spec = KERNEL_SPEC[entryPoint];
      const module = this.getShaderModule(spec.moduleKey, precision);
      const layout = this.getPipelineLayout(spec.layoutKind);
      pipe = this.device.createComputePipeline({
        label: `moonlab-cp-${key}`,
        layout,
        compute: {
          module,
          entryPoint,
        },
      });
      this.pipelines.set(key, pipe);
    }
    return pipe;
  }

  getBindLayoutKind(entryPoint: KernelEntryPoint): BindLayoutKind {
    return KERNEL_SPEC[entryPoint].layoutKind;
  }
}
