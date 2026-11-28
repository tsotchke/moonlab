import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

declare const __MOONLAB_MODULE_URL__: string | undefined;

export interface RuntimeFeatures {
  fp64Complex128: boolean;
  openmp: boolean;
  accelerate: boolean;
  metal: boolean;
  cuda: boolean;
  mpi: boolean;
  simdNeon: boolean;
  simdAvx2: boolean;
  simdAvx512: boolean;
  annealV2: boolean;
  vqeQgt: boolean;
  tdvpAdaptive: boolean;
  qrngStatus: boolean;
  qgtlCcx: boolean;
  nondenseK0: boolean;
  sparsePauli: boolean;
  tnFrontier: boolean;
  openSystems: boolean;
  qldpcDecoders: boolean;
  openqasm3Qir: boolean;
  pqcSuite: boolean;
  mlAdjointDlpack: boolean;
}

export interface RuntimeCapabilities {
  structSize: number;
  apiVersion: number;
  abiMajor: number;
  abiMinor: number;
  abiPatch: number;
  stateDtype: number;
  maxQubits: number;
  featureFlags: bigint;
  features: RuntimeFeatures;
}

export interface HardwareInfo {
  backend: string;
  simd: string;
  threads: number;
  recommendedMaxQubits: number;
  compiledMaxQubits: number;
}

export interface AbiVersion {
  major: number;
  minor: number;
  patch: number;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type NativeAddon = Record<string, any>;

const GLOBAL_KEY = '__moonlabNodeAddonSingleton';

function resolveBaseDir(): { baseDir: string; req: NodeRequire } {
  const modUrl = typeof __MOONLAB_MODULE_URL__ !== 'undefined' ? __MOONLAB_MODULE_URL__ : undefined;
  if (modUrl) {
    const filename = fileURLToPath(modUrl);
    return {
      baseDir: path.dirname(filename),
      req: createRequire(modUrl),
    };
  }

  // Vitest / ts-node / native Node ESM fallback when bundled define wasn't applied
  if (typeof __dirname !== 'undefined' && typeof require !== 'undefined') {
    return { baseDir: __dirname, req: require };
  }

  const fallbackUrl = import.meta.url;
  return {
    baseDir: path.dirname(fileURLToPath(fallbackUrl)),
    req: createRequire(fallbackUrl),
  };
}

function findAddonPath(baseDir: string): string {
  const candidates: string[] = [];
  if (process.env.MOONLAB_NODE_ADDON_PATH) {
    candidates.push(path.resolve(process.env.MOONLAB_NODE_ADDON_PATH));
  }
  candidates.push(
    path.resolve(baseDir, 'moonlab_node.node'),
    path.resolve(baseDir, '../dist/moonlab_node.node'),
    path.resolve(baseDir, '../build/moonlab_node.node'),
    path.resolve(baseDir, '../build/Release/moonlab_node.node'),
    path.resolve(baseDir, '../../dist/moonlab_node.node')
  );

  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }

  throw new Error(
    `Moonlab native addon moonlab_node.node not found. Searched: ${candidates.join(', ')}. Run "pnpm build:native".`
  );
}

export function getNativeAddon(): NativeAddon {
  const g = globalThis as Record<string, unknown>;
  if (g[GLOBAL_KEY]) {
    return g[GLOBAL_KEY] as NativeAddon;
  }
  const { baseDir, req } = resolveBaseDir();
  const addonPath = findAddonPath(baseDir);
  const loaded = req(addonPath) as NativeAddon;
  g[GLOBAL_KEY] = loaded;
  return loaded;
}

export function getRuntimeCapabilities(): RuntimeCapabilities {
  return getNativeAddon().getRuntimeCapabilities() as RuntimeCapabilities;
}

export function detectHardware(): HardwareInfo {
  return getNativeAddon().detectHardware() as HardwareInfo;
}

export function abiVersion(): AbiVersion {
  return getNativeAddon().abiVersion() as AbiVersion;
}
