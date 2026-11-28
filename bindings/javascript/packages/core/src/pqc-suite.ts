/**
 * K6 Post-Quantum Cryptography Suite (ML-DSA, SLH-DSA, FN-DSA, HQC, ML-KEM),
 * EAT DI-QRNG Certification, OS Entropy Probe, Toeplitz Extractor & SHA-3/SHAKE
 * (`pqc_suite.h`, `mlkem.h`, `qrng_di.h`, `sha3.h`)
 */

import { getModule, type LoadOptions } from './wasm-loader';
import {
  mallocOrThrow,
  readF64,
  readU32,
  writeUint8Array,
  zeroAndFree,
  type WasmAnyModule,
} from './_wasm-helpers';

export enum MldsaLevel {
  MLDSA_44 = 44,
  MLDSA_65 = 65,
  MLDSA_87 = 87,
}

export enum SlhdsaLevel {
  SLHDSA_128S = 0,
  SLHDSA_128F = 1,
  SLHDSA_256S = 2,
}

export enum FndsaLevel {
  FNDSA_512 = 512,
  FNDSA_1024 = 1024,
}

export enum HqcLevel {
  HQC_128 = 128,
  HQC_192 = 192,
  HQC_256 = 256,
}

export enum MlkemLevel {
  MLKEM_512 = 512,
  MLKEM_768 = 768,
  MLKEM_1024 = 1024,
}

export class PqcError extends Error {
  readonly rc: number;
  constructor(message: string, rc: number) {
    super(message);
    this.name = 'PqcError';
    this.rc = rc;
  }
}

export interface PqcKeyPair {
  publicKey: Uint8Array;
  secretKey: Uint8Array;
}

export interface KemEncapsResult {
  ciphertext: Uint8Array;
  sharedSecret: Uint8Array;
}

export interface EatDiqrngReport {
  chshValue: number;
  numRounds: number;
  asymptoticRatePerRound: number;
  finiteSizePenaltyBits: number;
  certifiedMinEntropyBits: number;
  extractableBits: number;
  bellViolated: boolean;
}

function toBytes(input: Uint8Array | string): Uint8Array {
  return typeof input === 'string' ? new TextEncoder().encode(input) : input;
}

function assertPositiveInt(name: string, val: number): void {
  if (!Number.isInteger(val) || val < 1 || val > 0x7fffffff) {
    throw new PqcError(`${name} (${val}) must be a positive integer <= 0x7fffffff`, -1);
  }
}

function assertNonNegativeInt(name: string, val: number): void {
  if (!Number.isInteger(val) || val < 0 || val > 0x7fffffff) {
    throw new PqcError(`${name} (${val}) must be a non-negative integer <= 0x7fffffff`, -1);
  }
}

function assertMaxBytes(name: string, count: number, elemBytes: number): number {
  if (!Number.isSafeInteger(count) || count < 0 || count > Math.floor(0x7fffffff / elemBytes)) {
    throw new PqcError(
      `${name} allocation (${count} * ${elemBytes} bytes) exceeds 32-bit WASM limit`,
      -1
    );
  }
  return count * elemBytes;
}

/* =========================================================================
 * ML-DSA (FIPS 204 reference)
 * ========================================================================= */

export async function mldsaKeygen(
  level: MldsaLevel,
  seed32: Uint8Array,
  loadOptions?: LoadOptions
): Promise<PqcKeyPair> {
  if (seed32.length !== 32) {
    throw new PqcError(`mldsaKeygen requires 32-byte seed, got ${seed32.length}`, -1);
  }
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const pkSize = mod._moonlab_wasm_sizeof_mldsa_pk();
  const skSize = mod._moonlab_wasm_sizeof_mldsa_sk();
  let seedPtr = 0;
  let pkPtr = 0;
  let skPtr = 0;
  try {
    seedPtr = writeUint8Array(mod, seed32);
    pkPtr = mallocOrThrow(mod, pkSize);
    skPtr = mallocOrThrow(mod, skSize);
    const rc = mod._moonlab_mldsa_keygen(level, seedPtr, pkPtr, skPtr);
    if (rc !== 0) throw new PqcError(`moonlab_mldsa_keygen failed (${rc})`, rc);
    return {
      publicKey: mod.HEAPU8.slice(pkPtr, pkPtr + pkSize),
      secretKey: mod.HEAPU8.slice(skPtr, skPtr + skSize),
    };
  } finally {
    zeroAndFree(mod, skPtr, skSize);
    if (pkPtr) mod._free(pkPtr);
    zeroAndFree(mod, seedPtr, 32);
  }
}

export async function mldsaSign(
  secretKey: Uint8Array,
  message: Uint8Array | string,
  loadOptions?: LoadOptions
): Promise<Uint8Array> {
  const msgBytes = toBytes(message);
  assertMaxBytes('message', msgBytes.length, 1);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const skSize = mod._moonlab_wasm_sizeof_mldsa_sk();
  const sigSize = mod._moonlab_wasm_sizeof_mldsa_sig();
  if (secretKey.length !== skSize) {
    throw new PqcError(`secretKey length (${secretKey.length}) != ${skSize}`, -1);
  }
  let skPtr = 0;
  let msgPtr = 0;
  let sigPtr = 0;
  try {
    skPtr = writeUint8Array(mod, secretKey);
    msgPtr = writeUint8Array(mod, msgBytes);
    sigPtr = mallocOrThrow(mod, sigSize);
    const rc = mod._moonlab_mldsa_sign(skPtr, msgPtr, msgBytes.length, sigPtr);
    if (rc !== 0) throw new PqcError(`moonlab_mldsa_sign failed (${rc})`, rc);
    return mod.HEAPU8.slice(sigPtr, sigPtr + sigSize);
  } finally {
    if (sigPtr) mod._free(sigPtr);
    if (msgPtr) mod._free(msgPtr);
    zeroAndFree(mod, skPtr, skSize);
  }
}

export async function mldsaVerify(
  publicKey: Uint8Array,
  message: Uint8Array | string,
  signature: Uint8Array,
  loadOptions?: LoadOptions
): Promise<boolean> {
  const msgBytes = toBytes(message);
  assertMaxBytes('message', msgBytes.length, 1);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const pkSize = mod._moonlab_wasm_sizeof_mldsa_pk();
  const sigSize = mod._moonlab_wasm_sizeof_mldsa_sig();
  if (publicKey.length !== pkSize || signature.length !== sigSize) {
    throw new PqcError('mldsaVerify key/signature size mismatch', -1);
  }
  let pkPtr = 0;
  let msgPtr = 0;
  let sigPtr = 0;
  try {
    pkPtr = writeUint8Array(mod, publicKey);
    msgPtr = writeUint8Array(mod, msgBytes);
    sigPtr = writeUint8Array(mod, signature);
    return mod._moonlab_mldsa_verify(pkPtr, msgPtr, msgBytes.length, sigPtr) !== 0;
  } finally {
    if (sigPtr) mod._free(sigPtr);
    if (msgPtr) mod._free(msgPtr);
    if (pkPtr) mod._free(pkPtr);
  }
}

/* =========================================================================
 * SLH-DSA (FIPS 205 reference)
 * ========================================================================= */

export async function slhdsaKeygen(
  level: SlhdsaLevel,
  seed48: Uint8Array,
  loadOptions?: LoadOptions
): Promise<PqcKeyPair> {
  if (seed48.length !== 48) {
    throw new PqcError(`slhdsaKeygen requires 48-byte seed, got ${seed48.length}`, -1);
  }
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const pkSize = mod._moonlab_wasm_sizeof_slhdsa_pk();
  const skSize = mod._moonlab_wasm_sizeof_slhdsa_sk();
  let seedPtr = 0;
  let pkPtr = 0;
  let skPtr = 0;
  try {
    seedPtr = writeUint8Array(mod, seed48);
    pkPtr = mallocOrThrow(mod, pkSize);
    skPtr = mallocOrThrow(mod, skSize);
    const rc = mod._moonlab_slhdsa_keygen(level, seedPtr, pkPtr, skPtr);
    if (rc !== 0) throw new PqcError(`moonlab_slhdsa_keygen failed (${rc})`, rc);
    return {
      publicKey: mod.HEAPU8.slice(pkPtr, pkPtr + pkSize),
      secretKey: mod.HEAPU8.slice(skPtr, skPtr + skSize),
    };
  } finally {
    zeroAndFree(mod, skPtr, skSize);
    if (pkPtr) mod._free(pkPtr);
    zeroAndFree(mod, seedPtr, 48);
  }
}

export async function slhdsaSign(
  secretKey: Uint8Array,
  message: Uint8Array | string,
  loadOptions?: LoadOptions
): Promise<Uint8Array> {
  const msgBytes = toBytes(message);
  assertMaxBytes('message', msgBytes.length, 1);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const skSize = mod._moonlab_wasm_sizeof_slhdsa_sk();
  const sigSize = mod._moonlab_wasm_sizeof_slhdsa_sig();
  if (secretKey.length !== skSize) {
    throw new PqcError(`secretKey length (${secretKey.length}) != ${skSize}`, -1);
  }
  let skPtr = 0;
  let msgPtr = 0;
  let sigPtr = 0;
  try {
    skPtr = writeUint8Array(mod, secretKey);
    msgPtr = writeUint8Array(mod, msgBytes);
    sigPtr = mallocOrThrow(mod, sigSize);
    const rc = mod._moonlab_slhdsa_sign(skPtr, msgPtr, msgBytes.length, sigPtr);
    if (rc !== 0) throw new PqcError(`moonlab_slhdsa_sign failed (${rc})`, rc);
    return mod.HEAPU8.slice(sigPtr, sigPtr + sigSize);
  } finally {
    if (sigPtr) mod._free(sigPtr);
    if (msgPtr) mod._free(msgPtr);
    zeroAndFree(mod, skPtr, skSize);
  }
}

export async function slhdsaVerify(
  publicKey: Uint8Array,
  message: Uint8Array | string,
  signature: Uint8Array,
  loadOptions?: LoadOptions
): Promise<boolean> {
  const msgBytes = toBytes(message);
  assertMaxBytes('message', msgBytes.length, 1);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const pkSize = mod._moonlab_wasm_sizeof_slhdsa_pk();
  const sigSize = mod._moonlab_wasm_sizeof_slhdsa_sig();
  if (publicKey.length !== pkSize || signature.length !== sigSize) {
    throw new PqcError('slhdsaVerify key/signature size mismatch', -1);
  }
  let pkPtr = 0;
  let msgPtr = 0;
  let sigPtr = 0;
  try {
    pkPtr = writeUint8Array(mod, publicKey);
    msgPtr = writeUint8Array(mod, msgBytes);
    sigPtr = writeUint8Array(mod, signature);
    return mod._moonlab_slhdsa_verify(pkPtr, msgPtr, msgBytes.length, sigPtr) !== 0;
  } finally {
    if (sigPtr) mod._free(sigPtr);
    if (msgPtr) mod._free(msgPtr);
    if (pkPtr) mod._free(pkPtr);
  }
}

/* =========================================================================
 * FN-DSA (FIPS 206 reference)
 * ========================================================================= */

export async function fndsaKeygen(
  level: FndsaLevel,
  seed32: Uint8Array,
  loadOptions?: LoadOptions
): Promise<PqcKeyPair> {
  if (seed32.length !== 32) {
    throw new PqcError(`fndsaKeygen requires 32-byte seed, got ${seed32.length}`, -1);
  }
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const pkSize = mod._moonlab_wasm_sizeof_fndsa_pk();
  const skSize = mod._moonlab_wasm_sizeof_fndsa_sk();
  let seedPtr = 0;
  let pkPtr = 0;
  let skPtr = 0;
  try {
    seedPtr = writeUint8Array(mod, seed32);
    pkPtr = mallocOrThrow(mod, pkSize);
    skPtr = mallocOrThrow(mod, skSize);
    const rc = mod._moonlab_fndsa_keygen(level, seedPtr, pkPtr, skPtr);
    if (rc !== 0) throw new PqcError(`moonlab_fndsa_keygen failed (${rc})`, rc);
    return {
      publicKey: mod.HEAPU8.slice(pkPtr, pkPtr + pkSize),
      secretKey: mod.HEAPU8.slice(skPtr, skPtr + skSize),
    };
  } finally {
    zeroAndFree(mod, skPtr, skSize);
    if (pkPtr) mod._free(pkPtr);
    zeroAndFree(mod, seedPtr, 32);
  }
}

export async function fndsaSign(
  secretKey: Uint8Array,
  message: Uint8Array | string,
  loadOptions?: LoadOptions
): Promise<Uint8Array> {
  const msgBytes = toBytes(message);
  assertMaxBytes('message', msgBytes.length, 1);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const skSize = mod._moonlab_wasm_sizeof_fndsa_sk();
  const sigSize = mod._moonlab_wasm_sizeof_fndsa_sig();
  if (secretKey.length !== skSize) {
    throw new PqcError(`secretKey length (${secretKey.length}) != ${skSize}`, -1);
  }
  let skPtr = 0;
  let msgPtr = 0;
  let sigPtr = 0;
  try {
    skPtr = writeUint8Array(mod, secretKey);
    msgPtr = writeUint8Array(mod, msgBytes);
    sigPtr = mallocOrThrow(mod, sigSize);
    const rc = mod._moonlab_fndsa_sign(skPtr, msgPtr, msgBytes.length, sigPtr);
    if (rc !== 0) throw new PqcError(`moonlab_fndsa_sign failed (${rc})`, rc);
    return mod.HEAPU8.slice(sigPtr, sigPtr + sigSize);
  } finally {
    if (sigPtr) mod._free(sigPtr);
    if (msgPtr) mod._free(msgPtr);
    zeroAndFree(mod, skPtr, skSize);
  }
}

export async function fndsaVerify(
  publicKey: Uint8Array,
  message: Uint8Array | string,
  signature: Uint8Array,
  loadOptions?: LoadOptions
): Promise<boolean> {
  const msgBytes = toBytes(message);
  assertMaxBytes('message', msgBytes.length, 1);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const pkSize = mod._moonlab_wasm_sizeof_fndsa_pk();
  const sigSize = mod._moonlab_wasm_sizeof_fndsa_sig();
  if (publicKey.length !== pkSize || signature.length !== sigSize) {
    throw new PqcError('fndsaVerify key/signature size mismatch', -1);
  }
  let pkPtr = 0;
  let msgPtr = 0;
  let sigPtr = 0;
  try {
    pkPtr = writeUint8Array(mod, publicKey);
    msgPtr = writeUint8Array(mod, msgBytes);
    sigPtr = writeUint8Array(mod, signature);
    return mod._moonlab_fndsa_verify(pkPtr, msgPtr, msgBytes.length, sigPtr) !== 0;
  } finally {
    if (sigPtr) mod._free(sigPtr);
    if (msgPtr) mod._free(msgPtr);
    if (pkPtr) mod._free(pkPtr);
  }
}

/* =========================================================================
 * HQC (Compact Reference KEM)
 * ========================================================================= */

export async function hqcKeygen(
  level: HqcLevel,
  seed32: Uint8Array,
  loadOptions?: LoadOptions
): Promise<PqcKeyPair> {
  if (seed32.length !== 32) {
    throw new PqcError(`hqcKeygen requires 32-byte seed, got ${seed32.length}`, -1);
  }
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const pkSize = mod._moonlab_wasm_sizeof_hqc_pk();
  const skSize = mod._moonlab_wasm_sizeof_hqc_sk();
  let seedPtr = 0;
  let pkPtr = 0;
  let skPtr = 0;
  try {
    seedPtr = writeUint8Array(mod, seed32);
    pkPtr = mallocOrThrow(mod, pkSize);
    skPtr = mallocOrThrow(mod, skSize);
    const rc = mod._moonlab_hqc_keygen(level, seedPtr, pkPtr, skPtr);
    if (rc !== 0) throw new PqcError(`moonlab_hqc_keygen failed (${rc})`, rc);
    return {
      publicKey: mod.HEAPU8.slice(pkPtr, pkPtr + pkSize),
      secretKey: mod.HEAPU8.slice(skPtr, skPtr + skSize),
    };
  } finally {
    zeroAndFree(mod, skPtr, skSize);
    if (pkPtr) mod._free(pkPtr);
    zeroAndFree(mod, seedPtr, 32);
  }
}

export async function hqcEncaps(
  publicKey: Uint8Array,
  coins32: Uint8Array,
  loadOptions?: LoadOptions
): Promise<KemEncapsResult> {
  if (coins32.length !== 32) {
    throw new PqcError(`hqcEncaps requires 32-byte coins, got ${coins32.length}`, -1);
  }
  assertMaxBytes('publicKey', publicKey.length, 1);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const pkSize = mod._moonlab_wasm_sizeof_hqc_pk();
  const ctSize = mod._moonlab_wasm_sizeof_hqc_ct();
  if (publicKey.length !== pkSize) {
    throw new PqcError(`hqcEncaps publicKey length (${publicKey.length}) != ${pkSize}`, -1);
  }
  let pkPtr = 0;
  let coinsPtr = 0;
  let ctPtr = 0;
  let ssPtr = 0;
  try {
    pkPtr = writeUint8Array(mod, publicKey);
    coinsPtr = writeUint8Array(mod, coins32);
    ctPtr = mallocOrThrow(mod, ctSize);
    ssPtr = mallocOrThrow(mod, 32);
    const rc = mod._moonlab_hqc_encaps(pkPtr, coinsPtr, ctPtr, ssPtr);
    if (rc !== 0) throw new PqcError(`moonlab_hqc_encaps failed (${rc})`, rc);
    return {
      ciphertext: mod.HEAPU8.slice(ctPtr, ctPtr + ctSize),
      sharedSecret: mod.HEAPU8.slice(ssPtr, ssPtr + 32),
    };
  } finally {
    zeroAndFree(mod, ssPtr, 32);
    if (ctPtr) mod._free(ctPtr);
    zeroAndFree(mod, coinsPtr, 32);
    if (pkPtr) mod._free(pkPtr);
  }
}

export async function hqcDecaps(
  secretKey: Uint8Array,
  ciphertext: Uint8Array,
  loadOptions?: LoadOptions
): Promise<Uint8Array> {
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const skSize = mod._moonlab_wasm_sizeof_hqc_sk();
  const ctSize = mod._moonlab_wasm_sizeof_hqc_ct();
  if (secretKey.length !== skSize || ciphertext.length !== ctSize) {
    throw new PqcError('hqcDecaps key/ciphertext size mismatch', -1);
  }
  let skPtr = 0;
  let ctPtr = 0;
  let ssPtr = 0;
  try {
    skPtr = writeUint8Array(mod, secretKey);
    ctPtr = writeUint8Array(mod, ciphertext);
    ssPtr = mallocOrThrow(mod, 32);
    const rc = mod._moonlab_hqc_decaps(skPtr, ctPtr, ssPtr);
    if (rc !== 0) throw new PqcError(`moonlab_hqc_decaps failed (${rc})`, rc);
    return mod.HEAPU8.slice(ssPtr, ssPtr + 32);
  } finally {
    zeroAndFree(mod, ssPtr, 32);
    if (ctPtr) mod._free(ctPtr);
    zeroAndFree(mod, skPtr, skSize);
  }
}

/* =========================================================================
 * ML-KEM (FIPS 203 Exact)
 * ========================================================================= */

function mlkemSizes(level: MlkemLevel): { ek: number; dk: number; ct: number; prefix: string } {
  switch (level) {
    case MlkemLevel.MLKEM_512:
      return { ek: 800, dk: 1632, ct: 768, prefix: '_moonlab_mlkem512' };
    case MlkemLevel.MLKEM_768:
      return { ek: 1184, dk: 2400, ct: 1088, prefix: '_moonlab_mlkem768' };
    case MlkemLevel.MLKEM_1024:
      return { ek: 1568, dk: 3168, ct: 1568, prefix: '_moonlab_mlkem1024' };
    default:
      throw new PqcError(`Unsupported ML-KEM level: ${String(level)}`, -1);
  }
}

export async function mlkemKeygen(
  level: MlkemLevel,
  d32?: Uint8Array,
  z32?: Uint8Array,
  loadOptions?: LoadOptions
): Promise<PqcKeyPair> {
  const sizes = mlkemSizes(level);
  if ((d32 !== undefined) !== (z32 !== undefined)) {
    throw new PqcError('ML-KEM keygen requires both d32 and z32 when providing deterministic seeds', -1);
  }
  if (d32 && z32 && (d32.length !== 32 || z32.length !== 32)) {
    throw new PqcError('ML-KEM seeds d and z must each be 32 bytes', -1);
  }
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let ekPtr = 0;
  let dkPtr = 0;
  try {
    ekPtr = mallocOrThrow(mod, sizes.ek);
    dkPtr = mallocOrThrow(mod, sizes.dk);
    if (d32 && z32) {
      let dPtr = 0;
      let zPtr = 0;
      try {
        dPtr = writeUint8Array(mod, d32);
        zPtr = writeUint8Array(mod, z32);
        mod[`${sizes.prefix}_keygen`](ekPtr, dkPtr, dPtr, zPtr);
      } finally {
        zeroAndFree(mod, zPtr, 32);
        zeroAndFree(mod, dPtr, 32);
      }
    } else {
      const rc = mod[`${sizes.prefix}_keygen_qrng`](ekPtr, dkPtr);
      if (rc !== 0) throw new PqcError(`${sizes.prefix}_keygen_qrng failed (${rc})`, rc);
    }
    return {
      publicKey: mod.HEAPU8.slice(ekPtr, ekPtr + sizes.ek),
      secretKey: mod.HEAPU8.slice(dkPtr, dkPtr + sizes.dk),
    };
  } finally {
    zeroAndFree(mod, dkPtr, sizes.dk);
    if (ekPtr) mod._free(ekPtr);
  }
}

export async function mlkemEncaps(
  level: MlkemLevel,
  ek: Uint8Array,
  m32?: Uint8Array,
  loadOptions?: LoadOptions
): Promise<KemEncapsResult> {
  const sizes = mlkemSizes(level);
  if (ek.length !== sizes.ek) {
    throw new PqcError(`ML-KEM-${level} ek length (${ek.length}) != ${sizes.ek}`, -1);
  }
  if (m32 && m32.length !== 32) {
    throw new PqcError('ML-KEM m seed must be 32 bytes', -1);
  }
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let ekPtr = 0;
  let ctPtr = 0;
  let ssPtr = 0;
  try {
    ekPtr = writeUint8Array(mod, ek);
    ctPtr = mallocOrThrow(mod, sizes.ct);
    ssPtr = mallocOrThrow(mod, 32);
    if (m32) {
      let mPtr = 0;
      try {
        mPtr = writeUint8Array(mod, m32);
        mod[`${sizes.prefix}_encaps`](ctPtr, ssPtr, ekPtr, mPtr);
      } finally {
        zeroAndFree(mod, mPtr, 32);
      }
    } else {
      const rc = mod[`${sizes.prefix}_encaps_qrng`](ctPtr, ssPtr, ekPtr);
      if (rc !== 0) throw new PqcError(`${sizes.prefix}_encaps_qrng failed (${rc})`, rc);
    }
    return {
      ciphertext: mod.HEAPU8.slice(ctPtr, ctPtr + sizes.ct),
      sharedSecret: mod.HEAPU8.slice(ssPtr, ssPtr + 32),
    };
  } finally {
    zeroAndFree(mod, ssPtr, 32);
    if (ctPtr) mod._free(ctPtr);
    if (ekPtr) mod._free(ekPtr);
  }
}

export async function mlkemDecaps(
  level: MlkemLevel,
  dk: Uint8Array,
  ct: Uint8Array,
  loadOptions?: LoadOptions
): Promise<Uint8Array> {
  const sizes = mlkemSizes(level);
  if (dk.length !== sizes.dk || ct.length !== sizes.ct) {
    throw new PqcError(`ML-KEM-${level} dk/ct size mismatch`, -1);
  }
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let dkPtr = 0;
  let ctPtr = 0;
  let ssPtr = 0;
  try {
    dkPtr = writeUint8Array(mod, dk);
    ctPtr = writeUint8Array(mod, ct);
    ssPtr = mallocOrThrow(mod, 32);
    mod[`${sizes.prefix}_decaps`](ssPtr, ctPtr, dkPtr);
    return mod.HEAPU8.slice(ssPtr, ssPtr + 32);
  } finally {
    zeroAndFree(mod, ssPtr, 32);
    if (ctPtr) mod._free(ctPtr);
    zeroAndFree(mod, dkPtr, sizes.dk);
  }
}

export async function mlkemCheckEk(
  level: MlkemLevel,
  ek: Uint8Array,
  loadOptions?: LoadOptions
): Promise<boolean> {
  const sizes = mlkemSizes(level);
  if (ek.length !== sizes.ek) return false;
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ekPtr = writeUint8Array(mod, ek);
  try {
    return mod[`${sizes.prefix}_check_ek`](ekPtr) === 1;
  } finally {
    mod._free(ekPtr);
  }
}

export async function mlkemCheckDk(
  level: MlkemLevel,
  dk: Uint8Array,
  loadOptions?: LoadOptions
): Promise<boolean> {
  const sizes = mlkemSizes(level);
  if (dk.length !== sizes.dk) return false;
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const dkPtr = writeUint8Array(mod, dk);
  try {
    return mod[`${sizes.prefix}_check_dk`](dkPtr) === 1;
  } finally {
    zeroAndFree(mod, dkPtr, sizes.dk);
  }
}

/* =========================================================================
 * EAT DI-QRNG, OS Entropy Probe, Toeplitz Extractor & SHA-3/SHAKE256
 * ========================================================================= */

export async function eatDiqrngCertify(
  observedChshS: number,
  numRounds: number,
  epsSmooth = 1e-6,
  epsEa = 1e-6,
  loadOptions?: LoadOptions
): Promise<EatDiqrngReport> {
  assertPositiveInt('numRounds', numRounds);
  if (!Number.isFinite(observedChshS)) {
    throw new PqcError(`observedChshS (${observedChshS}) must be finite`, -1);
  }
  if (!Number.isFinite(epsSmooth) || epsSmooth <= 0) {
    throw new PqcError(`epsSmooth (${epsSmooth}) must be positive and finite`, -1);
  }
  if (!Number.isFinite(epsEa) || epsEa <= 0) {
    throw new PqcError(`epsEa (${epsEa}) must be positive and finite`, -1);
  }
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const sz = mod._moonlab_wasm_sizeof_eat_diqrng_report();
  const ptr = mallocOrThrow(mod, sz);
  try {
    const rc = mod._moonlab_eat_diqrng_certify(
      observedChshS,
      numRounds,
      epsSmooth,
      epsEa,
      ptr
    );
    if (rc !== 0) throw new PqcError(`moonlab_eat_diqrng_certify failed (${rc})`, rc);
    return {
      chshValue: readF64(mod, ptr),
      numRounds: readU32(mod, ptr + 8),
      asymptoticRatePerRound: readF64(mod, ptr + 16),
      finiteSizePenaltyBits: readF64(mod, ptr + 24),
      certifiedMinEntropyBits: readF64(mod, ptr + 32),
      extractableBits: readF64(mod, ptr + 40),
      bellViolated: mod.HEAPU8[ptr + 48] !== 0,
    };
  } finally {
    mod._free(ptr);
  }
}

export async function qrngProbeOsEntropy(
  len: number,
  loadOptions?: LoadOptions
): Promise<{ bytes: Uint8Array; shannonBitsPerByte: number }> {
  assertPositiveInt('len', len);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let bufPtr = 0;
  let hPtr = 0;
  try {
    bufPtr = mallocOrThrow(mod, len);
    hPtr = mallocOrThrow(mod, 8);
    const rc = mod._moonlab_wasm_qrng_probe_os_entropy(bufPtr, len, hPtr);
    if (rc !== 0) throw new PqcError(`moonlab_wasm_qrng_probe_os_entropy failed (${rc})`, rc);
    return {
      bytes: mod.HEAPU8.slice(bufPtr, bufPtr + len),
      shannonBitsPerByte: readF64(mod, hPtr),
    };
  } finally {
    if (hPtr) mod._free(hPtr);
    zeroAndFree(mod, bufPtr, len);
  }
}

export async function qrngBytes(size: number, loadOptions?: LoadOptions): Promise<Uint8Array> {
  if (size === 0) return new Uint8Array(0);
  assertPositiveInt('size', size);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, size);
  try {
    const rc = mod._moonlab_qrng_bytes(ptr, size);
    if (rc !== 0) throw new PqcError(`moonlab_qrng_bytes failed (${rc})`, rc);
    return mod.HEAPU8.slice(ptr, ptr + size);
  } finally {
    zeroAndFree(mod, ptr, size);
  }
}

export async function qrngDiMinEntropyFromChsh(
  chsh: number,
  loadOptions?: LoadOptions
): Promise<number> {
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  return mod._qrng_di_min_entropy_from_chsh(chsh);
}

export async function qrngDiToeplitzExtract(
  raw: Uint8Array,
  seed: Uint8Array,
  outLen: number,
  loadOptions?: LoadOptions
): Promise<Uint8Array> {
  assertPositiveInt('outLen', outLen);
  assertMaxBytes('raw', raw.length, 1);
  assertMaxBytes('seed', seed.length, 1);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let rawPtr = 0;
  let seedPtr = 0;
  let outPtr = 0;
  try {
    rawPtr = writeUint8Array(mod, raw);
    seedPtr = writeUint8Array(mod, seed);
    outPtr = mallocOrThrow(mod, outLen);
    const rc = mod._qrng_di_toeplitz_extract(
      rawPtr,
      raw.length,
      seedPtr,
      seed.length,
      outPtr,
      outLen
    );
    if (rc !== 0) throw new PqcError(`qrng_di_toeplitz_extract failed (${rc})`, rc);
    return mod.HEAPU8.slice(outPtr, outPtr + outLen);
  } finally {
    zeroAndFree(mod, outPtr, outLen);
    zeroAndFree(mod, seedPtr, seed.length);
    zeroAndFree(mod, rawPtr, raw.length);
  }
}

export async function qrngDiRawBytesForOutput(
  chsh: number,
  outLen: number,
  epsilonBits = 32,
  loadOptions?: LoadOptions
): Promise<number> {
  assertNonNegativeInt('outLen', outLen);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  return mod._qrng_di_raw_bytes_for_output(chsh, outLen, epsilonBits);
}

export async function sha3_256(
  data: Uint8Array | string,
  loadOptions?: LoadOptions
): Promise<Uint8Array> {
  const bytes = toBytes(data);
  assertMaxBytes('data', bytes.length, 1);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let inPtr = 0;
  let outPtr = 0;
  try {
    inPtr = writeUint8Array(mod, bytes);
    outPtr = mallocOrThrow(mod, 32);
    mod._sha3_256(inPtr, bytes.length, outPtr);
    return mod.HEAPU8.slice(outPtr, outPtr + 32);
  } finally {
    if (outPtr) mod._free(outPtr);
    if (inPtr) mod._free(inPtr);
  }
}

export async function shake256(
  data: Uint8Array | string,
  outLen: number,
  loadOptions?: LoadOptions
): Promise<Uint8Array> {
  assertNonNegativeInt('outLen', outLen);
  const bytes = toBytes(data);
  assertMaxBytes('data', bytes.length, 1);
  if (outLen === 0) return new Uint8Array(0);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let inPtr = 0;
  let outPtr = 0;
  try {
    inPtr = writeUint8Array(mod, bytes);
    outPtr = mallocOrThrow(mod, outLen);
    mod._shake256(inPtr, bytes.length, outPtr, outLen);
    return mod.HEAPU8.slice(outPtr, outPtr + outLen);
  } finally {
    if (outPtr) mod._free(outPtr);
    if (inPtr) mod._free(inPtr);
  }
}
