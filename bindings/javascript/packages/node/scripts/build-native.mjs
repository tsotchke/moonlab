import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const pkgRoot = path.resolve(__dirname, '..');
const nativeDir = path.join(pkgRoot, 'native');
const buildDir = path.join(pkgRoot, 'build');
const distDir = path.join(pkgRoot, 'dist');

function resolveNodeApiIncludeDir() {
  if (process.env.NODE_API_INCLUDE_DIR) {
    const candidate = path.resolve(process.env.NODE_API_INCLUDE_DIR);
    if (fs.existsSync(path.join(candidate, 'node_api.h'))) {
      return candidate;
    }
    throw new Error(`NODE_API_INCLUDE_DIR=${candidate} does not contain node_api.h`);
  }

  try {
    const require = createRequire(import.meta.url);
    const pkgJson = require.resolve('node-api-headers/package.json');
    const candidate = path.join(path.dirname(pkgJson), 'include');
    if (fs.existsSync(path.join(candidate, 'node_api.h'))) {
      return candidate;
    }
  } catch {
    // Fall through to execPath lookup
  }

  const execInclude = path.resolve(process.execPath, '../../include/node');
  if (fs.existsSync(path.join(execInclude, 'node_api.h'))) {
    return execInclude;
  }

  throw new Error(
    'Unable to locate node_api.h. Set NODE_API_INCLUDE_DIR or install node-api-headers.'
  );
}

function run(cmd, args) {
  execFileSync(cmd, args, {
    cwd: pkgRoot,
    stdio: 'inherit',
  });
}

const nodeApiIncludeDir = resolveNodeApiIncludeDir();
const buildType = process.env.MOONLAB_BUILD_TYPE || 'Release';
// CMake honors an explicit caller-supplied build budget when --parallel is omitted.
const parallelArgs = process.env.CMAKE_BUILD_PARALLEL_LEVEL === undefined
  ? ['--parallel', String(Math.max(1, os.cpus().length))]
  : [];

const cmakeArgs = [
  '-S',
  nativeDir,
  '-B',
  buildDir,
  `-DCMAKE_BUILD_TYPE=${buildType}`,
  `-DNODE_API_INCLUDE_DIR=${nodeApiIncludeDir}`,
];

if (process.env.MOONLAB_PREBUILT_LIB) {
  cmakeArgs.push(`-DMOONLAB_PREBUILT_LIB=${path.resolve(process.env.MOONLAB_PREBUILT_LIB)}`);
}
if (process.env.MOONLAB_BUILD_INCLUDE_DIR) {
  cmakeArgs.push(
    `-DMOONLAB_BUILD_INCLUDE_DIR=${path.resolve(process.env.MOONLAB_BUILD_INCLUDE_DIR)}`
  );
}
if (process.env.CMAKE_C_COMPILER) {
  cmakeArgs.push(`-DCMAKE_C_COMPILER=${process.env.CMAKE_C_COMPILER}`);
}
if (process.env.CMAKE_CXX_COMPILER) {
  cmakeArgs.push(`-DCMAKE_CXX_COMPILER=${process.env.CMAKE_CXX_COMPILER}`);
}

console.log(`[moonlab-node] Configuring CMake with NODE_API_INCLUDE_DIR=${nodeApiIncludeDir}`);
run('cmake', cmakeArgs);

console.log('[moonlab-node] Building moonlab_node...');
run('cmake', ['--build', buildDir, '--target', 'moonlab_node', ...parallelArgs]);

const builtAddon = [
  path.join(buildDir, 'moonlab_node.node'),
  path.join(buildDir, buildType, 'moonlab_node.node'),
].find((p) => fs.existsSync(p));

if (!builtAddon) {
  throw new Error(`Built moonlab_node.node not found in ${buildDir}`);
}

fs.mkdirSync(distDir, { recursive: true });
const destAddon = path.join(distDir, 'moonlab_node.node');
fs.copyFileSync(builtAddon, destAddon);
console.log(`[moonlab-node] Copied native addon to ${destAddon}`);
