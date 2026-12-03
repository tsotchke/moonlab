/**
 * WebGPU Device & Adapter Acquisition (Browser navigator.gpu + Node Dawn webgpu)
 */

import type {
  WebGPUAdapterMetadata,
  WebGPUCapabilities,
  WebGPUDeviceContext,
  WebGPUDeviceOptions,
} from './types';

// Process-lifetime cache of Dawn Node GPU instances keyed by dawnArgs.
// Retaining the GPU (wgpu::Instance) handle prevents V8 from garbage-collecting
// Dawn's C++ AsyncRunner while GPUDevices are still active, which otherwise
// causes SIGSEGV (exit 139) during mapAsync / onSubmittedWorkDone callbacks.
const dawnGpuCache = new Map<string, GPU>();

function createIdempotentDisposer(device: GPUDevice): () => void {
  let disposed = false;
  return () => {
    if (!disposed) {
      disposed = true;
      device.destroy();
    }
  };
}

function extractCapabilities(
  device: GPUDevice,
  adapter: GPUAdapter | null
): WebGPUCapabilities {
  const limits = device.limits;
  const maxBufferSize = Number(limits.maxBufferSize);
  const maxStorageBufferBindingSize = Number(limits.maxStorageBufferBindingSize);
  const minUniformBufferOffsetAlignment = Number(
    limits.minUniformBufferOffsetAlignment
  );
  const minStorageBufferOffsetAlignment = Number(
    limits.minStorageBufferOffsetAlignment
  );
  const maxComputeWorkgroupStorageSize = Number(
    limits.maxComputeWorkgroupStorageSize
  );
  const maxComputeInvocationsPerWorkgroup = Number(
    limits.maxComputeInvocationsPerWorkgroup
  );
  const maxComputeWorkgroupSizeX = Number(limits.maxComputeWorkgroupSizeX);
  const maxComputeWorkgroupsPerDimension = Number(
    limits.maxComputeWorkgroupsPerDimension
  );

  // WGSL u32 indexing caps amplitudes at 2^30 (29 qubits in df64, 30 in f32)
  // and binding size caps at floor(log2(maxStorageBufferBindingSize / bytesPerAmp)).
  const maxByBindingDF64 = Math.floor(
    Math.log2(Math.max(16, maxStorageBufferBindingSize) / 16)
  );
  const maxByBindingF32 = Math.floor(
    Math.log2(Math.max(8, maxStorageBufferBindingSize) / 8)
  );

  const infoObj = (adapter as unknown as { info?: Partial<GPUAdapterInfo> })
    ?.info;
  const adapterInfo: WebGPUAdapterMetadata = {
    vendor: infoObj?.vendor ?? 'unknown',
    architecture: infoObj?.architecture ?? 'unknown',
    device: infoObj?.device ?? 'unknown',
    description: infoObj?.description ?? 'unknown',
  };

  return {
    maxBufferSize,
    maxStorageBufferBindingSize,
    minUniformBufferOffsetAlignment,
    minStorageBufferOffsetAlignment,
    maxComputeWorkgroupStorageSize,
    maxComputeInvocationsPerWorkgroup,
    maxComputeWorkgroupSizeX,
    maxComputeWorkgroupsPerDimension,
    maxQubitsDF64: Math.min(29, maxByBindingDF64),
    maxQubitsF32: Math.min(30, maxByBindingF32),
    features: Array.from(device.features),
    adapterInfo,
  };
}

async function requestDeviceFromAdapter(
  adapter: GPUAdapter
): Promise<GPUDevice> {
  const requiredLimits: Record<string, number> = {
    maxBufferSize: Number(adapter.limits.maxBufferSize),
    maxStorageBufferBindingSize: Number(
      adapter.limits.maxStorageBufferBindingSize
    ),
  };

  return adapter.requestDevice({
    requiredLimits,
  });
}

export async function createWebGPUDevice(
  options: WebGPUDeviceOptions = {}
): Promise<WebGPUDeviceContext> {
  if (options.device) {
    const adapter = options.adapter ?? null;
    return {
      device: options.device,
      adapter,
      source: 'injected',
      capabilities: extractCapabilities(options.device, adapter),
      dispose: () => {
        // Caller-owned injected device is not destroyed automatically.
      },
    };
  }

  if (options.adapter) {
    const device = await requestDeviceFromAdapter(options.adapter);
    return {
      device,
      adapter: options.adapter,
      source: 'injected',
      capabilities: extractCapabilities(device, options.adapter),
      dispose: createIdempotentDisposer(device),
    };
  }

  const navGpu =
    !options.forceDawnNode &&
    typeof globalThis !== 'undefined' &&
    (globalThis as unknown as { navigator?: { gpu?: GPU } }).navigator?.gpu
      ? (globalThis as unknown as { navigator: { gpu: GPU } }).navigator.gpu
      : null;

  if (navGpu) {
    const adapter = await navGpu.requestAdapter({
      powerPreference: options.powerPreference ?? 'high-performance',
    });
    if (!adapter) {
      throw new Error('Failed to acquire WebGPU adapter from navigator.gpu');
    }
    const device = await requestDeviceFromAdapter(adapter);
    return {
      device,
      adapter,
      source: 'navigator',
      capabilities: extractCapabilities(device, adapter),
      dispose: createIdempotentDisposer(device),
    };
  }

  // Node.js fallback via Dawn (`webgpu` optional peer/dev dependency)
  let dawnMod: {
    create?: (args: string[]) => GPU;
    globals?: Record<string, unknown>;
  };
  try {
    dawnMod = (await import('webgpu')) as typeof dawnMod;
  } catch (err) {
    throw new Error(
      `WebGPU unavailable: navigator.gpu not found and failed to load 'webgpu' Node module (${
        err instanceof Error ? err.message : String(err)
      })`
    );
  }

  if (typeof dawnMod.create !== 'function') {
    throw new Error("Loaded 'webgpu' module does not export create()");
  }

  // Expose Dawn WebGPU constants (GPUBufferUsage, GPUMapMode, GPUShaderStage) if absent globally
  if (dawnMod.globals && typeof globalThis !== 'undefined') {
    const g = globalThis as Record<string, unknown>;
    for (const [k, v] of Object.entries(dawnMod.globals)) {
      if (g[k] === undefined) {
        g[k] = v;
      }
    }
  }

  const dawnArgs = options.dawnArgs ?? [];
  const cacheKey = JSON.stringify(dawnArgs);
  let gpu = dawnGpuCache.get(cacheKey);
  if (!gpu) {
    gpu = dawnMod.create(dawnArgs);
    dawnGpuCache.set(cacheKey, gpu);
  }

  let adapter = await gpu.requestAdapter({
    powerPreference: options.powerPreference ?? 'high-performance',
  });
  if (!adapter) {
    adapter = await gpu.requestAdapter({ forceFallbackAdapter: true });
  }
  if (!adapter) {
    throw new Error('Failed to acquire WebGPU adapter from Dawn Node create([])');
  }

  const device = await requestDeviceFromAdapter(adapter);
  return {
    device,
    adapter,
    source: 'dawn-node',
    capabilities: extractCapabilities(device, adapter),
    dispose: createIdempotentDisposer(device),
  };
}
