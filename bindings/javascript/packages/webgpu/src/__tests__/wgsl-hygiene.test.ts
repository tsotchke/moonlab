import { describe, expect, it } from 'vitest';
// @ts-expect-error wgsl_reflect subpath has package.json type=module with CJS main; module.js is ESM
import { WgslReflect } from 'wgsl_reflect/wgsl_reflect.module.js';
import {
  createWebGPUDevice,
  getAllShaderDescriptors,
  PipelineCache,
  WGSL_RESERVED_WORDS,
} from '../index';

describe('WGSL Hygiene, wgsl_reflect AST Parse & Dawn Shader Compilation', () => {
  const shaders = getAllShaderDescriptors();
  const reservedSet = new Set(WGSL_RESERVED_WORDS);

  it('produces all 16 shader modules (8 modules x df64/f32)', () => {
    expect(shaders.length).toBe(16);
  });

  it('contains zero WGSL reserved words in identifiers, structs, fields, or functions', () => {
    for (const shader of shaders) {
      const identifiers = [
        ...[...shader.code.matchAll(/^\s*(\w+)\s*:/gm)].map((m) => m[1]),
        ...[...shader.code.matchAll(/\b(?:let|var|const|fn|struct)\s+(\w+)/g)].map(
          (m) => m[1]
        ),
        ...[...shader.code.matchAll(/\bvar\s*<[^>]+>\s+(\w+)/g)].map(
          (m) => m[1]
        ),
        ...[...shader.code.matchAll(/\(([^)]*)\)/g)]
          .flatMap((m) => m[1].split(','))
          .map((arg) => arg.trim().match(/^(\w+)\s*:/)?.[1])
          .filter((x): x is string => Boolean(x)),
        ...[...shader.code.matchAll(/\.(\w+)/g)].map((m) => m[1]),
      ];

      const hits = identifiers.filter((id) => reservedSet.has(id));
      expect(
        hits,
        `Reserved WGSL words found in ${shader.moduleKey}:${shader.precision}: ${hits.join(', ')}`
      ).toEqual([]);
    }
  });

  it('parses every WGSL shader cleanly with wgsl_reflect and exposes every entryPoint', () => {
    for (const shader of shaders) {
      const reflect = new WgslReflect(shader.code);
      const computeNames = new Set(
        (reflect.entry?.compute ?? []).map((e: { name: string }) => e.name)
      );
      for (const ep of shader.entryPoints) {
        expect(
          computeNames.has(ep),
          `wgsl_reflect missing compute entryPoint '${ep}' in ${shader.moduleKey}:${shader.precision}`
        ).toBe(true);
      }
      expect(reflect.storage.length).toBeGreaterThan(0);
      expect(reflect.uniforms.length).toBeGreaterThan(0);
    }
  });

  it('compiles every WGSL module (0 messages) and creates all ComputePipelines on live Dawn', async () => {
    const ctx = await createWebGPUDevice();
    try {
      const cache = PipelineCache.forDevice(ctx.device);
      for (const shader of shaders) {
        const mod = cache.getShaderModule(shader.moduleKey, shader.precision);
        const info = await mod.getCompilationInfo();
        const errorsOrWarnings = info.messages.filter(
          (m: { type: string }) => m.type === 'error' || m.type === 'warning'
        );
        expect(
          errorsOrWarnings,
          `Dawn compilation messages for ${shader.moduleKey}:${shader.precision}: ${JSON.stringify(
            errorsOrWarnings
          )}`
        ).toEqual([]);

        for (const ep of shader.entryPoints) {
          const pipe = cache.getPipeline(ep, shader.precision);
          expect(pipe).toBeDefined();
        }
      }
    } finally {
      ctx.dispose();
    }
  });
});
