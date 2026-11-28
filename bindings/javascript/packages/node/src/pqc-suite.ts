import { getNativeAddon } from './native-loader.js';

export type MlDsaLevel = 44 | 65 | 87;

export enum SlhDsaLevel {
  SLHDSA_128S = 0,
  SLHDSA_128F = 1,
  SLHDSA_256S = 2,
}

export type FnDsaLevel = 512 | 1024;
export type HqcLevel = 128 | 192 | 256;
export type MlKemLevel = 512 | 768 | 1024;

export interface KeyPair {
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

export interface QrngStatus {
  capabilities: bigint;
  conditionedRequests: number;
  rawBytesGenerated: number;
  bellTestsPerformed: number;
  bellTestsPassed: number;
  averageChsh: number;
  minimumChsh: number;
}

export const MlDsa = {
  keygen(level: MlDsaLevel, seed: Uint8Array): KeyPair {
    return getNativeAddon().mldsaKeygen(level, seed) as KeyPair;
  },
  sign(secretKey: Uint8Array, message: Uint8Array): Uint8Array {
    return getNativeAddon().mldsaSign(secretKey, message) as Uint8Array;
  },
  verify(publicKey: Uint8Array, message: Uint8Array, signature: Uint8Array): boolean {
    return getNativeAddon().mldsaVerify(publicKey, message, signature) as boolean;
  },
};

export const SlhDsa = {
  keygen(level: SlhDsaLevel, seed: Uint8Array): KeyPair {
    return getNativeAddon().slhdsaKeygen(level, seed) as KeyPair;
  },
  sign(secretKey: Uint8Array, message: Uint8Array): Uint8Array {
    return getNativeAddon().slhdsaSign(secretKey, message) as Uint8Array;
  },
  verify(publicKey: Uint8Array, message: Uint8Array, signature: Uint8Array): boolean {
    return getNativeAddon().slhdsaVerify(publicKey, message, signature) as boolean;
  },
};

export const FnDsa = {
  keygen(level: FnDsaLevel, seed: Uint8Array): KeyPair {
    return getNativeAddon().fndsaKeygen(level, seed) as KeyPair;
  },
  sign(secretKey: Uint8Array, message: Uint8Array): Uint8Array {
    return getNativeAddon().fndsaSign(secretKey, message) as Uint8Array;
  },
  verify(publicKey: Uint8Array, message: Uint8Array, signature: Uint8Array): boolean {
    return getNativeAddon().fndsaVerify(publicKey, message, signature) as boolean;
  },
};

export const Hqc = {
  keygen(level: HqcLevel, seed: Uint8Array): KeyPair {
    return getNativeAddon().hqcKeygen(level, seed) as KeyPair;
  },
  encaps(publicKey: Uint8Array, coins: Uint8Array): KemEncapsResult {
    return getNativeAddon().hqcEncaps(publicKey, coins) as KemEncapsResult;
  },
  decaps(secretKey: Uint8Array, ciphertext: Uint8Array): Uint8Array {
    return getNativeAddon().hqcDecaps(secretKey, ciphertext) as Uint8Array;
  },
};

export const MlKem = {
  keygen(level: MlKemLevel, d?: Uint8Array, z?: Uint8Array): KeyPair {
    return getNativeAddon().mlkemKeygen(level, d ?? null, z ?? null) as KeyPair;
  },
  encaps(level: MlKemLevel, publicKey: Uint8Array, m?: Uint8Array): KemEncapsResult {
    return getNativeAddon().mlkemEncaps(level, publicKey, m ?? null) as KemEncapsResult;
  },
  decaps(level: MlKemLevel, ciphertext: Uint8Array, secretKey: Uint8Array): Uint8Array {
    return getNativeAddon().mlkemDecaps(level, ciphertext, secretKey) as Uint8Array;
  },
  checkEk(level: MlKemLevel, publicKey: Uint8Array): boolean {
    return getNativeAddon().mlkemCheckEk(level, publicKey) as boolean;
  },
  checkDk(level: MlKemLevel, secretKey: Uint8Array): boolean {
    return getNativeAddon().mlkemCheckDk(level, secretKey) as boolean;
  },
};

export function eatDiqrngCertify(
  chshS: number,
  numRounds: number | bigint,
  epsSmooth: number = 1e-6,
  epsEa: number = 1e-6
): EatDiqrngReport {
  return getNativeAddon().eatDiqrngCertify(
    chshS,
    BigInt(numRounds),
    epsSmooth,
    epsEa
  ) as EatDiqrngReport;
}

export function qrngProbeOsEntropy(len: number): {
  bytes: Uint8Array;
  shannonBitsPerByte: number;
} {
  return getNativeAddon().qrngProbeOsEntropy(len) as {
    bytes: Uint8Array;
    shannonBitsPerByte: number;
  };
}

export function qrngDiMinEntropyFromChsh(chsh: number): number {
  return getNativeAddon().qrngDiMinEntropyFromChsh(chsh) as number;
}

export function qrngDiRawBytesForOutput(
  chsh: number,
  nOut: number,
  epsilonBits: number = 32
): number {
  return getNativeAddon().qrngDiRawBytesForOutput(chsh, nOut, epsilonBits) as number;
}

export function qrngDiToeplitzExtract(
  raw: Uint8Array,
  seed: Uint8Array,
  nOut: number
): Uint8Array {
  return getNativeAddon().qrngDiToeplitzExtract(raw, seed, nOut) as Uint8Array;
}

export function qrngBytes(size: number): Uint8Array {
  return getNativeAddon().qrngBytes(size) as Uint8Array;
}

export function qrngGetStatus(): QrngStatus {
  return getNativeAddon().qrngGetStatus() as QrngStatus;
}
