import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import {
  combineDF64,
  createWebGPUDevice,
  DF64_MATH_WGSL,
  packComplexDF64,
  splitF64,
  unpackComplexDF64,
  WebGPUQuantumState,
  type WebGPUDeviceContext,
} from '../index';
import { CpuStateOracle, maxAmplitudeError } from './cpu-oracle';

describe('df64 Precision & Dawn FMA-Contraction Safety', () => {
  let ctx: WebGPUDeviceContext;

  beforeAll(async () => {
    ctx = await createWebGPUDevice();
  });

  afterAll(() => {
    ctx?.dispose();
  });

  it('losslessly splits Float64 scalars and complex arrays to ~48-bit mantissa', () => {
    const samples = [Math.PI, Math.E, Math.SQRT1_2, 123456.78901234567, -1e-10, 0];
    for (const x of samples) {
      const [hi, lo] = splitF64(x);
      const recon = combineDF64(hi, lo);
      expect(Math.abs(recon - x)).toBeLessThanOrEqual(Math.abs(x) * 1e-14 + 1e-17);
    }

    const input = new Float64Array([Math.PI, -Math.E, Math.SQRT2, -Math.SQRT1_2]);
    const packed = packComplexDF64(input);
    const unpacked = unpackComplexDF64(packed);
    for (let i = 0; i < input.length; i++) {
      expect(Math.abs(unpacked[i] - input[i])).toBeLessThan(1e-14);
    }
  });

  it('executes fma-guarded df_two_sum, df_quick_two_sum, df_two_prod, df_div, df_sqrt accurately on live Dawn', async () => {
    const shaderCode = /* wgsl */ `
${DF64_MATH_WGSL}

struct DfPairIn {
  a: vec2<f32>,
  b: vec2<f32>,
};

@group(0) @binding(0) var<storage, read> pairs_in: array<DfPairIn>;
@group(0) @binding(1) var<storage, read_write> results_out: array<vec2<f32>>;

@compute @workgroup_size(64)
fn k_probe_df64(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= arrayLength(&pairs_in)) {
    return;
  }
  let p = pairs_in[idx];
  let sum_v = df_add(p.a, p.b);
  let prod_v = df_mul(p.a, p.b);
  let div_v = df_div(p.a, p.b);
  let sqrt_v = df_sqrt(vec2<f32>(abs(p.a.x), select(-p.a.y, p.a.y, p.a.x >= 0.0)));
  let raw_ts = df_two_sum(p.a.x, p.b.x);
  let raw_tp = df_two_prod(p.a.x, p.b.x);

  let base = idx * 6u;
  results_out[base + 0u] = sum_v;
  results_out[base + 1u] = prod_v;
  results_out[base + 2u] = div_v;
  results_out[base + 3u] = sqrt_v;
  results_out[base + 4u] = raw_ts;
  results_out[base + 5u] = raw_tp;
}
`;

    const device = ctx.device;
    const mod = device.createShaderModule({ code: shaderCode });
    const info = await mod.getCompilationInfo();
    expect(info.messages.filter((m: { type: string }) => m.type === 'error')).toEqual([]);

    const bgl = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const pl = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
    const pipe = device.createComputePipeline({
      layout: pl,
      compute: { module: mod, entryPoint: 'k_probe_df64' },
    });

    const cases: Array<[number, number]> = [
      [1.0, 1e-10],
      [Math.PI, Math.E],
      [123456.789, -0.000123456],
      [Math.SQRT2, Math.SQRT1_2],
      [7.1234567890123, 2.9876543210987],
    ];

    const inData = new Float32Array(cases.length * 4);
    for (let i = 0; i < cases.length; i++) {
      const [aHi, aLo] = splitF64(cases[i][0]);
      const [bHi, bLo] = splitF64(cases[i][1]);
      inData[i * 4 + 0] = aHi;
      inData[i * 4 + 1] = aLo;
      inData[i * 4 + 2] = bHi;
      inData[i * 4 + 3] = bLo;
    }

    const outBytes = cases.length * 6 * 2 * 4;
    const inBuf = device.createBuffer({
      size: inData.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    const outBuf = device.createBuffer({
      size: outBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const readBuf = device.createBuffer({
      size: outBytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    try {
      device.queue.writeBuffer(inBuf, 0, inData);
      const bg = device.createBindGroup({
        layout: bgl,
        entries: [
          { binding: 0, resource: { buffer: inBuf } },
          { binding: 1, resource: { buffer: outBuf } },
        ],
      });
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(1, 1, 1);
      pass.end();
      enc.copyBufferToBuffer(outBuf, 0, readBuf, 0, outBytes);
      device.queue.submit([enc.finish()]);

      await readBuf.mapAsync(GPUMapMode.READ, 0, outBytes);
      const out = new Float32Array(readBuf.getMappedRange(0, outBytes));

      for (let i = 0; i < cases.length; i++) {
        const [a, b] = cases[i];
        const [aHi] = splitF64(a);
        const [bHi] = splitF64(b);
        const base = i * 12;

        const gpuAdd = out[base + 0] + out[base + 1];
        const gpuMul = out[base + 2] + out[base + 3];
        const gpuDiv = out[base + 4] + out[base + 5];
        const gpuSqrt = out[base + 6] + out[base + 7];
        const gpuRawTwoSum = out[base + 8] + out[base + 9];
        const gpuRawTwoProd = out[base + 10] + out[base + 11];

        const relScaleAdd = Math.max(1, Math.abs(a + b));
        const expectedSqrt = Math.sqrt(Math.abs(a));
        expect(Math.abs(gpuAdd - (a + b)) / relScaleAdd).toBeLessThan(1e-13);
        expect(Math.abs(gpuMul - a * b) / Math.max(1, Math.abs(a * b))).toBeLessThan(1e-13);
        expect(Math.abs(gpuDiv - a / b) / Math.max(1, Math.abs(a / b))).toBeLessThan(1e-13);
        expect(Math.abs(gpuSqrt - expectedSqrt) / Math.max(1, expectedSqrt)).toBeLessThan(1e-13);
        // Exact single-float two_sum & two_prod must retain error word (no contraction to 0)
        expect(Math.abs(gpuRawTwoSum - (aHi + bHi))).toBeLessThan(1e-15);
        expect(Math.abs(gpuRawTwoProd - aHi * bHi)).toBeLessThan(1e-15);
      }

      readBuf.unmap();
    } finally {
      inBuf.destroy();
      outBuf.destroy();
      readBuf.destroy();
    }
  });

  it('matches Float64 CPU oracle to < 1e-11 max amplitude error across a 50-gate random circuit (n = 8)', async () => {
    const numQubits = 8;
    const gpu = await WebGPUQuantumState.create(numQubits, {
      deviceContext: ctx,
      precision: 'df64',
    });
    const cpu = new CpuStateOracle(numQubits);

    // Deterministic PRNG for reproducible 50-gate circuit
    let s = 0x13572468;
    const rand = (): number => {
      s = (s + 0x6d2b79f5) >>> 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };

    try {
      for (let step = 0; step < 50; step++) {
        const kind = step % 5;
        const q = Math.floor(rand() * numQubits);
        const theta = (rand() * 2 - 1) * Math.PI;
        const phi = (rand() * 2 - 1) * Math.PI;
        const lam = (rand() * 2 - 1) * Math.PI;

        if (kind === 0) {
          gpu.rx(q, theta);
          cpu.rx(q, theta);
        } else if (kind === 1) {
          gpu.ry(q, theta);
          cpu.ry(q, theta);
        } else if (kind === 2) {
          gpu.rz(q, theta);
          cpu.rz(q, theta);
        } else if (kind === 3) {
          gpu.u3(q, theta, phi, lam);
          cpu.u3(q, theta, phi, lam);
        } else {
          const q2 = (q + 1 + Math.floor(rand() * (numQubits - 1))) % numQubits;
          gpu.cnot(q, q2);
          cpu.cnot(q, q2);
        }
      }

      const gpuAmps = await gpu.download();
      const maxErr = maxAmplitudeError(gpuAmps, cpu.amp);
      expect(maxErr).toBeLessThan(1e-11);
    } finally {
      gpu.dispose();
    }
  });

  it('supports f32 high-throughput mode cleanly with expected f32 accuracy', async () => {
    const numQubits = 6;
    const gpu = await WebGPUQuantumState.create(numQubits, {
      deviceContext: ctx,
      precision: 'f32',
    });
    const cpu = new CpuStateOracle(numQubits);

    try {
      for (let q = 0; q < numQubits; q++) {
        gpu.h(q).rz(q, 0.37 * (q + 1));
        cpu.h(q).rz(q, 0.37 * (q + 1));
      }
      for (let q = 0; q < numQubits - 1; q++) {
        gpu.cnot(q, q + 1).ry(q + 1, 0.25 * (q + 1));
        cpu.cnot(q, q + 1).ry(q + 1, 0.25 * (q + 1));
      }

      const gpuAmps = await gpu.download();
      const maxErr = maxAmplitudeError(gpuAmps, cpu.amp);
      expect(maxErr).toBeLessThan(1e-5);
    } finally {
      gpu.dispose();
    }
  });
});
