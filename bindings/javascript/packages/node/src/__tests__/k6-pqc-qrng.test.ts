import { describe, expect, it } from 'vitest';
import {
  eatDiqrngCertify,
  FnDsa,
  Hqc,
  MlDsa,
  MlKem,
  qrngBytes,
  qrngDiMinEntropyFromChsh,
  qrngDiRawBytesForOutput,
  qrngDiToeplitzExtract,
  qrngGetStatus,
  qrngProbeOsEntropy,
  SlhDsa,
  SlhDsaLevel,
} from '../index.js';

describe('K6 Post-Quantum Cryptography & EAT DI-QRNG Suite', () => {
  it('verifies FIPS 203 ML-KEM 512/768/1024 keygen/encaps/decaps and key checks', () => {
    const d = new Uint8Array(32).fill(0x11);
    const z = new Uint8Array(32).fill(0x22);
    const m = new Uint8Array(32).fill(0x33);

    for (const level of [512, 768, 1024] as const) {
      const kp = MlKem.keygen(level, d, z);
      expect(MlKem.checkEk(level, kp.publicKey)).toBe(true);
      expect(MlKem.checkDk(level, kp.secretKey)).toBe(true);

      const enc = MlKem.encaps(level, kp.publicKey, m);
      const ss = MlKem.decaps(level, enc.ciphertext, kp.secretKey);
      expect(Buffer.from(ss).equals(Buffer.from(enc.sharedSecret))).toBe(true);

      // Tampered ciphertext triggers implicit rejection (different shared secret)
      const badCt = new Uint8Array(enc.ciphertext);
      badCt[0] ^= 0xff;
      const badSs = MlKem.decaps(level, badCt, kp.secretKey);
      expect(Buffer.from(badSs).equals(Buffer.from(enc.sharedSecret))).toBe(false);
    }

    // QRNG-backed ML-KEM-768
    const kpQrng = MlKem.keygen(768);
    const encQrng = MlKem.encaps(768, kpQrng.publicKey);
    const ssQrng = MlKem.decaps(768, encQrng.ciphertext, kpQrng.secretKey);
    expect(Buffer.from(ssQrng).equals(Buffer.from(encQrng.sharedSecret))).toBe(true);
  });

  it('verifies baseline ML-DSA, SLH-DSA, FN-DSA, and HQC roundtrips & tamper rejection', () => {
    const seed32 = new Uint8Array(32).fill(0x42);
    const seed48 = new Uint8Array(48).fill(0x55);
    const coins = new Uint8Array(32).fill(0x77);
    const msg = new TextEncoder().encode('moonlab-node-pqc-test');
    const badMsg = new TextEncoder().encode('moonlab-node-pqc-tampered');

    const mldsa = MlDsa.keygen(44, seed32);
    const mldsaSig = MlDsa.sign(mldsa.secretKey, msg);
    expect(MlDsa.verify(mldsa.publicKey, msg, mldsaSig)).toBe(true);
    expect(MlDsa.verify(mldsa.publicKey, badMsg, mldsaSig)).toBe(false);

    const slh = SlhDsa.keygen(SlhDsaLevel.SLHDSA_128F, seed48);
    const slhSig = SlhDsa.sign(slh.secretKey, msg);
    expect(SlhDsa.verify(slh.publicKey, msg, slhSig)).toBe(true);
    expect(SlhDsa.verify(slh.publicKey, badMsg, slhSig)).toBe(false);

    const fndsa = FnDsa.keygen(512, seed32);
    const fndsaSig = FnDsa.sign(fndsa.secretKey, msg);
    expect(FnDsa.verify(fndsa.publicKey, msg, fndsaSig)).toBe(true);
    expect(FnDsa.verify(fndsa.publicKey, badMsg, fndsaSig)).toBe(false);

    const hqc = Hqc.keygen(128, seed32);
    const hqcEnc = Hqc.encaps(hqc.publicKey, coins);
    const hqcSs = Hqc.decaps(hqc.secretKey, hqcEnc.ciphertext);
    expect(Buffer.from(hqcSs).equals(Buffer.from(hqcEnc.sharedSecret))).toBe(true);
  });

  it('verifies EAT DI-QRNG certification, Toeplitz extraction, OS entropy probe & conditioned QRNG', () => {
    const report = eatDiqrngCertify(2.7, 1_000_000, 1e-6, 1e-6);
    expect(report.bellViolated).toBe(true);
    expect(report.certifiedMinEntropyBits).toBeGreaterThan(0);
    expect(report.extractableBits).toBeGreaterThan(0);

    const hMin = qrngDiMinEntropyFromChsh(2.7);
    expect(hMin).toBeGreaterThan(0.3);
    const rawBytesNeeded = qrngDiRawBytesForOutput(2.7, 16, 32);
    expect(rawBytesNeeded).toBeGreaterThan(16);

    const raw = new Uint8Array(rawBytesNeeded);
    const seed = new Uint8Array(rawBytesNeeded + 16);
    for (let i = 0; i < raw.length; i++) raw[i] = (i * 73 + 19) & 0xff;
    for (let i = 0; i < seed.length; i++) seed[i] = (i * 137 + 7) & 0xff;
    const extracted = qrngDiToeplitzExtract(raw, seed, 16);
    expect(extracted.length).toBe(16);

    const probe = qrngProbeOsEntropy(64);
    expect(probe.bytes.length).toBe(64);
    expect(probe.shannonBitsPerByte).toBeGreaterThan(3.0);

    const rnd = qrngBytes(32);
    expect(rnd.length).toBe(32);
    expect(rnd.some((b) => b !== 0)).toBe(true);

    const status = qrngGetStatus();
    expect(status.conditionedRequests).toBeGreaterThanOrEqual(1);
    expect(status.averageChsh).toBeGreaterThan(2.0);
  });
});
