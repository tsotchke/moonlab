import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const pkgRoot = path.resolve(__dirname, '../..');
const distEsm = path.join(pkgRoot, 'dist/index.mjs');
const distCjs = path.join(pkgRoot, 'dist/index.js');
const distDts = path.join(pkgRoot, 'dist/index.d.ts');
const distAddon = path.join(pkgRoot, 'dist/moonlab_node.node');

describe('ESM & CommonJS Subprocess Interop', () => {
  it('verifies built dist artifacts exist and execute identically under ESM and CJS', () => {
    expect(fs.existsSync(distAddon)).toBe(true);
    expect(fs.existsSync(distEsm)).toBe(true);
    expect(fs.existsSync(distCjs)).toBe(true);
    expect(fs.existsSync(distDts)).toBe(true);

    const esmOut = execFileSync(
      process.execPath,
      [
        '--input-type=module',
        '-e',
        `import { getRuntimeCapabilities, QuantumState } from ${JSON.stringify(distEsm)};
         const caps = getRuntimeCapabilities();
         const st = QuantumState.createSync(2);
         st.h(0).cnot(0, 1);
         const zz = st.correlationZZ(0, 1);
         st.dispose();
         console.log(JSON.stringify({ maxQubits: caps.maxQubits, zz }));`,
      ],
      { encoding: 'utf8' }
    ).trim();

    const cjsOut = execFileSync(
      process.execPath,
      [
        '-e',
        `const { getRuntimeCapabilities, QuantumState } = require(${JSON.stringify(distCjs)});
         const caps = getRuntimeCapabilities();
         const st = QuantumState.createSync(2);
         st.h(0).cnot(0, 1);
         const zz = st.correlationZZ(0, 1);
         st.dispose();
         console.log(JSON.stringify({ maxQubits: caps.maxQubits, zz }));`,
      ],
      { encoding: 'utf8' }
    ).trim();

    const esmJson = JSON.parse(esmOut) as { maxQubits: number; zz: number };
    const cjsJson = JSON.parse(cjsOut) as { maxQubits: number; zz: number };

    expect(esmJson.maxQubits).toBe(32);
    expect(cjsJson.maxQubits).toBe(32);
    expect(esmJson.zz).toBeCloseTo(1, 12);
    expect(cjsJson.zz).toBeCloseTo(1, 12);
  });
});
