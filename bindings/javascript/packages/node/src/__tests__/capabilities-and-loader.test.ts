import { describe, expect, it } from 'vitest';
import {
  abiVersion,
  detectHardware,
  getNativeAddon,
  getRuntimeCapabilities,
  VERSION,
} from '../index.js';

describe('Runtime Capabilities & Native Loader', () => {
  it('loads the native addon singleton and exposes ABI version and hardware info', () => {
    const addon = getNativeAddon();
    expect(addon).toBeTruthy();
    expect(typeof addon.getRuntimeCapabilities).toBe('function');
    expect(VERSION).toBe('1.4.0');

    const abi = abiVersion();
    expect(abi.major).toBeGreaterThanOrEqual(1);
    expect(abi.minor).toBeGreaterThanOrEqual(0);
    expect(abi.patch).toBeGreaterThanOrEqual(0);

    const hw = detectHardware();
    expect(hw.compiledMaxQubits).toBe(32);
    expect(hw.threads).toBeGreaterThanOrEqual(1);
    expect(hw.backend.length).toBeGreaterThan(0);
    expect(hw.simd.length).toBeGreaterThan(0);
  });

  it('reports 64-bit native maxQubits === 32 and full K0-K6 + D11 capabilities', () => {
    const caps = getRuntimeCapabilities();
    expect(caps.structSize).toBe(40);
    expect(caps.stateDtype).toBe(1);
    expect(caps.maxQubits).toBe(32);
    expect(caps.features.fp64Complex128).toBe(true);
    expect(caps.features.nondenseK0).toBe(true);
    expect(caps.features.sparsePauli).toBe(true);
    expect(caps.features.tnFrontier).toBe(true);
    expect(caps.features.openSystems).toBe(true);
    expect(caps.features.qldpcDecoders).toBe(true);
    expect(caps.features.openqasm3Qir).toBe(true);
    expect(caps.features.pqcSuite).toBe(true);
    expect(caps.features.mlAdjointDlpack).toBe(true);
  });
});
