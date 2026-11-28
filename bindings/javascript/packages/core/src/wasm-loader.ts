/**
 * WASM Module Loader
 *
 * Handles loading the Moonlab WASM module (standard Asyncify+SIMD128 or
 * multi-threaded pthreads+SharedArrayBuffer+SIMD128) in both browser and
 * Node.js/Deno environments.
 */

import type { MoonlabModule } from './memory';

/* tsup substitutes this with import.meta.url for ESM and undefined for CJS.
 * Keeping import.meta out of the shared source prevents a broken/empty value
 * from being emitted into the CommonJS runtime. */
declare const __MOONLAB_MODULE_URL__: string | undefined;

type ModuleFlavor = 'standard' | 'threaded';

// Flavor-separated module caches
const modulePromises: Record<ModuleFlavor, Promise<MoonlabModule> | null> = {
  standard: null,
  threaded: null,
};
const moduleInstances: Record<ModuleFlavor, MoonlabModule | null> = {
  standard: null,
  threaded: null,
};

const globalScope =
  typeof globalThis !== 'undefined'
    ? (globalThis as Record<string, unknown>)
    : typeof window !== 'undefined'
      ? (window as unknown as Record<string, unknown>)
      : {};

function globalKeys(flavor: ModuleFlavor): { instance: string; promise: string } {
  return flavor === 'threaded'
    ? { instance: '__moonlabModuleInstanceMt', promise: '__moonlabModulePromiseMt' }
    : { instance: '__moonlabModuleInstance', promise: '__moonlabModulePromise' };
}

/**
 * Load options for the WASM module
 */
export interface LoadOptions {
  /**
   * Custom path to the WASM file
   * Default: auto-detected based on environment
   */
  wasmPath?: string;

  /**
   * Custom path to the JS glue code
   * Default: auto-detected based on environment
   */
  jsPath?: string;

  /**
   * Whether to use streaming instantiation (browser only)
   * Default: true
   */
  streaming?: boolean;

  /**
   * Load the multi-threaded Emscripten pthreads + SharedArrayBuffer build
   * (`moonlab-mt.js` / `moonlab-mt.wasm`) instead of the default Asyncify build.
   * Default: false
   */
  threaded?: boolean;
}

/**
 * Get the WASM module, loading it if necessary
 */
export async function getModule(options?: LoadOptions): Promise<MoonlabModule> {
  const flavor: ModuleFlavor = options?.threaded ? 'threaded' : 'standard';
  const keys = globalKeys(flavor);

  if (globalScope[keys.instance] && typeof globalScope[keys.instance] === 'object') {
    const inst = globalScope[keys.instance] as MoonlabModule;
    moduleInstances[flavor] = inst;
    return inst;
  }

  if (moduleInstances[flavor]) {
    return moduleInstances[flavor]!;
  }

  if (globalScope[keys.promise] instanceof Promise) {
    modulePromises[flavor] = globalScope[keys.promise] as Promise<MoonlabModule>;
  }

  if (!modulePromises[flavor]) {
    modulePromises[flavor] = loadModule(options, flavor);
    globalScope[keys.promise] = modulePromises[flavor];
  }

  try {
    const instance = await modulePromises[flavor]!;
    moduleInstances[flavor] = instance;
    globalScope[keys.instance] = instance;
    return instance;
  } catch (err) {
    modulePromises[flavor] = null;
    delete globalScope[keys.promise];
    throw err;
  }
}

/**
 * Check if the module (or specified flavor) is loaded
 */
export function isLoaded(threaded = false): boolean {
  const flavor: ModuleFlavor = threaded ? 'threaded' : 'standard';
  const keys = globalKeys(flavor);
  return moduleInstances[flavor] !== null || Boolean(globalScope[keys.instance]);
}

/**
 * Reset the module caches (for testing purposes).
 * Terminates Emscripten pthread workers on the threaded flavor if active.
 */
export function resetModule(): void {
  const mt =
    moduleInstances.threaded ??
    (globalScope.__moonlabModuleInstanceMt as MoonlabModule | undefined);
  try {
    mt?.PThread?.terminateAllThreads?.();
  } catch {
    // Ignore errors during worker teardown
  }

  moduleInstances.standard = null;
  moduleInstances.threaded = null;
  modulePromises.standard = null;
  modulePromises.threaded = null;

  delete globalScope.__moonlabModuleInstance;
  delete globalScope.__moonlabModulePromise;
  delete globalScope.__moonlabModuleInstanceMt;
  delete globalScope.__moonlabModulePromiseMt;
}

/**
 * Load the WASM module
 */
async function loadModule(options: LoadOptions | undefined, flavor: ModuleFlavor): Promise<MoonlabModule> {
  const isNode =
    typeof process !== 'undefined' &&
    process.versions != null &&
    process.versions.node != null;
  const isDeno = isDenoRuntime();

  if (isNode || isDeno) {
    return loadServerModule(options, flavor);
  } else {
    return loadBrowserModule(options, flavor);
  }
}

/**
 * Load module in Node.js/Deno environment
 */
async function loadServerModule(options: LoadOptions | undefined, flavor: ModuleFlavor): Promise<MoonlabModule> {
  const path = await import('node:path');
  const url = await import('node:url');

  const filename = flavor === 'threaded' ? 'moonlab-mt.js' : 'moonlab.js';
  const candidates: string[] = [];

  if (options?.jsPath) {
    if (options.jsPath.startsWith('file://') || options.jsPath.startsWith('http://') || options.jsPath.startsWith('https://')) {
      candidates.push(options.jsPath);
    } else {
      candidates.push(url.pathToFileURL(path.resolve(options.jsPath)).href);
    }
  } else {
    const metaUrl = typeof __MOONLAB_MODULE_URL__ === 'string'
      ? __MOONLAB_MODULE_URL__
      : null;

    if (metaUrl) {
      candidates.push(new URL(`../dist/${filename}`, metaUrl).href);
      candidates.push(new URL(`./${filename}`, metaUrl).href);
      candidates.push(new URL(`../emscripten/build/${filename}`, metaUrl).href);
    }

    if (typeof __dirname === 'string') {
      candidates.push(url.pathToFileURL(path.resolve(__dirname, filename)).href);
      candidates.push(url.pathToFileURL(path.resolve(__dirname, `../dist/${filename}`)).href);
      candidates.push(url.pathToFileURL(path.resolve(__dirname, `../emscripten/build/${filename}`)).href);
    }
  }

  let lastError: unknown = null;
  for (const candidate of candidates) {
    try {
      const imported = await import(/* @vite-ignore */ candidate) as Record<string, unknown>;
      let MoonlabModuleFactory = getMoonlabFactory(imported);
      if (!MoonlabModuleFactory && isDenoRuntime()) {
        MoonlabModuleFactory = await loadDenoCommonJsFactory(candidate);
      }

      if (typeof MoonlabModuleFactory !== 'function') {
        throw new Error(`Module factory missing in ${candidate}`);
      }

      const candidateDir = candidate.startsWith('file://')
        ? path.dirname(url.fileURLToPath(candidate))
        : '';

      const moduleConfig: Record<string, unknown> = {
        locateFile: (file: string, scriptDirectory: string) => {
          if (file.endsWith('.wasm') && options?.wasmPath) {
            return options.wasmPath;
          }
          if (scriptDirectory) {
            return scriptDirectory + file;
          }
          if (candidateDir) {
            return path.join(candidateDir, file);
          }
          return file;
        },
      };

      const module = await MoonlabModuleFactory(moduleConfig);
      await (module as MoonlabModule).ready;
      return module as MoonlabModule;
    } catch (error) {
      lastError = error;
    }
  }

  const tried = candidates.join(', ');
  throw new Error(
    `Failed to load Moonlab WASM module (${flavor}) in server runtime. Tried: ${tried}. Last error: ${lastError instanceof Error ? lastError.message : String(lastError)}`
  );
}

function isDenoRuntime(): boolean {
  return typeof globalThis !== 'undefined' && 'Deno' in globalThis;
}

function getMoonlabFactory(imported: Record<string, unknown>): ((config?: unknown) => Promise<unknown>) | null {
  const factory =
    (imported.default as ((config?: unknown) => Promise<unknown>) | undefined) ??
    (imported.MoonlabModule as ((config?: unknown) => Promise<unknown>) | undefined) ??
    (typeof imported === 'function' ? (imported as unknown as (config?: unknown) => Promise<unknown>) : undefined);

  return typeof factory === 'function' ? factory : null;
}

async function loadDenoCommonJsFactory(candidate: string): Promise<((config?: unknown) => Promise<unknown>) | null> {
  const url = await import('node:url');
  const path = await import('node:path');
  const fs = await import('node:fs/promises');
  const moduleApi = await import('node:module');
  const processModule = await import('node:process');

  const modulePath = candidate.startsWith('file:')
    ? url.fileURLToPath(candidate)
    : candidate;

  const source = await fs.readFile(modulePath, 'utf8');
  const moduleShim: { exports: unknown } = { exports: {} };
  const exportsShim = moduleShim.exports;
  const require = moduleApi.createRequire(url.pathToFileURL(modulePath).href);

  const globalRecord = globalThis as Record<string, unknown>;
  const previousProcess = globalRecord.process;
  globalRecord.process = (processModule.default ?? processModule) as unknown;
  try {
    const evaluator = new Function(
      'module',
      'exports',
      'require',
      '__filename',
      '__dirname',
      source
    );
    evaluator(moduleShim, exportsShim, require, modulePath, path.dirname(modulePath));
  } finally {
    if (typeof previousProcess === 'undefined') {
      delete globalRecord.process;
    } else {
      globalRecord.process = previousProcess;
    }
  }

  if (typeof moduleShim.exports === 'function') {
    return moduleShim.exports as (config?: unknown) => Promise<unknown>;
  }

  if (moduleShim.exports && typeof moduleShim.exports === 'object') {
    const fromDefault = (moduleShim.exports as Record<string, unknown>).default;
    if (typeof fromDefault === 'function') {
      return fromDefault as (config?: unknown) => Promise<unknown>;
    }
  }

  return null;
}

/**
 * Load module in browser environment
 */
async function loadBrowserModule(options: LoadOptions | undefined, flavor: ModuleFlavor): Promise<MoonlabModule> {
  const keys = globalKeys(flavor);
  const filename = flavor === 'threaded' ? 'moonlab-mt.js' : 'moonlab.js';

  try {
    if (globalScope[keys.instance] && typeof globalScope[keys.instance] === 'object') {
      return globalScope[keys.instance] as MoonlabModule;
    }
    if (globalScope[keys.promise] instanceof Promise) {
      const cached = await globalScope[keys.promise];
      globalScope[keys.instance] = cached;
      return cached as MoonlabModule;
    }

    let MoonlabModuleFactory: (config?: unknown) => Promise<unknown>;
    const win = typeof window !== 'undefined' ? (window as unknown as Record<string, unknown>) : null;
    const loadedFlavor = win?.__moonlabLoadedScriptFlavor as ModuleFlavor | undefined;

    if (win?.MoonlabModule && (!loadedFlavor || loadedFlavor === flavor) && !options?.jsPath) {
      MoonlabModuleFactory = win.MoonlabModule as typeof MoonlabModuleFactory;
    } else if (options?.jsPath) {
      MoonlabModuleFactory = await loadScript(options.jsPath, flavor);
    } else {
      const baseUrl = getBaseUrl();
      const jsUrl = `${baseUrl}/${filename}`;
      MoonlabModuleFactory = await loadScript(jsUrl, flavor);
    }

    const moduleConfig: Record<string, unknown> = {};
    moduleConfig.locateFile = (file: string, scriptDirectory: string) => {
      if (file.endsWith('.wasm') && options?.wasmPath) {
        return options.wasmPath;
      }
      if (scriptDirectory) {
        return scriptDirectory + file;
      }
      return getBaseUrl() + '/' + file;
    };

    if (typeof MoonlabModuleFactory !== 'function') {
      throw new Error('MoonlabModuleFactory is not available');
    }

    const loadingPromise = MoonlabModuleFactory(moduleConfig) as Promise<MoonlabModule>;
    globalScope[keys.promise] = loadingPromise;

    const module = await loadingPromise;
    await (module as MoonlabModule).ready;

    globalScope[keys.instance] = module;
    return module as MoonlabModule;
  } catch (error) {
    throw new Error(
      `Failed to load Moonlab WASM module (${flavor}) in browser: ${error instanceof Error ? error.message : String(error)}`
    );
  }
}

/**
 * Get the base URL for loading module files
 */
function getBaseUrl(): string {
  if (typeof document !== 'undefined') {
    const scripts = document.getElementsByTagName('script');
    for (let i = scripts.length - 1; i >= 0; i--) {
      const src = scripts[i].src;
      if (src.includes('moonlab')) {
        return src.substring(0, src.lastIndexOf('/'));
      }
    }
  }

  if (typeof window !== 'undefined') {
    return window.location.origin;
  }

  return '.';
}

/**
 * Load a script dynamically and return its default export
 */
async function loadScript(url: string, flavor: ModuleFlavor): Promise<(config?: unknown) => Promise<unknown>> {
  const win = typeof window !== 'undefined' ? (window as unknown as Record<string, unknown>) : null;
  if (win?.MoonlabModule && win.__moonlabLoadedScriptFlavor === flavor) {
    return win.MoonlabModule as (config?: unknown) => Promise<unknown>;
  }

  return new Promise((resolve, reject) => {
    const script = document.createElement('script');
    script.src = url;
    script.async = true;

    script.onload = () => {
      if (win?.MoonlabModule) {
        win.__moonlabLoadedScriptFlavor = flavor;
        resolve(win.MoonlabModule as (config?: unknown) => Promise<unknown>);
      } else {
        reject(new Error('MoonlabModule not found after script load'));
      }
    };

    script.onerror = () => {
      reject(new Error(`Failed to load script: ${url}`));
    };

    document.head.appendChild(script);
  });
}

/**
 * Preload the WASM module (call early to reduce latency)
 */
export function preload(options?: LoadOptions): Promise<MoonlabModule> {
  return getModule(options);
}
