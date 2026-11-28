import { getNativeAddon } from './native-loader.js';

export interface GrapeOptimizeResult {
  finalFidelity: number;
  iterationsUsed: number;
  gradNorm: number;
}

export interface GrapeGradResult {
  fidelity: number;
  grad: Float64Array;
}

export interface QfiResult {
  qfi: number;
  qcrbSingleShot: number;
}

export interface NvSensitivityResult {
  dcRamseyTPerRtHz: number;
  acCpmgTPerRtHz: number;
  optimalTauDcS: number;
  optimalTauAcS: number;
}

export function lindbladEvolve(
  dim: number,
  H: Float64Array,
  collapseOps: Float64Array[],
  rhoInit: Float64Array,
  dt: number,
  numSteps: number
): Float64Array {
  return getNativeAddon().lindbladEvolve(
    dim,
    H,
    collapseOps,
    rhoInit,
    dt,
    numSteps
  ) as Float64Array;
}

export function mcwfEvolve(
  dim: number,
  H: Float64Array,
  collapseOps: Float64Array[],
  psiInit: Float64Array,
  dt: number,
  numSteps: number,
  numTrajectories: number,
  seed: bigint = 1n
): Float64Array {
  return getNativeAddon().mcwfEvolve(
    dim,
    H,
    collapseOps,
    psiInit,
    dt,
    numSteps,
    numTrajectories,
    seed
  ) as Float64Array;
}

export function heomEvolve(
  dim: number,
  Hsys: Float64Array,
  Qcouple: Float64Array,
  cRe: number,
  cIm: number,
  gamma: number,
  tierDepth: number,
  rhoInit: Float64Array,
  dt: number,
  numSteps: number
): Float64Array {
  return getNativeAddon().heomEvolve(
    dim,
    Hsys,
    Qcouple,
    cRe,
    cIm,
    gamma,
    tierDepth,
    rhoInit,
    dt,
    numSteps
  ) as Float64Array;
}

export function tempoSpinBoson(
  eps: number,
  delta: number,
  alpha: number,
  wc: number,
  beta: number,
  dt: number,
  numSteps: number,
  memorySteps: number,
  rhoInit: Float64Array
): Float64Array {
  return getNativeAddon().tempoSpinBoson(
    eps,
    delta,
    alpha,
    wc,
    beta,
    dt,
    numSteps,
    memorySteps,
    rhoInit
  ) as Float64Array;
}

export function grapeOptimize(
  dim: number,
  Hdrift: Float64Array,
  Hctrl: Float64Array[],
  Utarget: Float64Array,
  nSlices: number,
  dt: number,
  maxIters: number,
  lr: number,
  targetFidelity: number,
  uInOut: Float64Array
): GrapeOptimizeResult {
  return getNativeAddon().grapeOptimize(
    dim,
    Hdrift,
    Hctrl,
    Utarget,
    nSlices,
    dt,
    maxIters,
    lr,
    targetFidelity,
    uInOut
  ) as GrapeOptimizeResult;
}

export function grapeEvalGrad(
  dim: number,
  Hdrift: Float64Array,
  Hctrl: Float64Array[],
  Utarget: Float64Array,
  nSlices: number,
  dt: number,
  u: Float64Array
): GrapeGradResult {
  return getNativeAddon().grapeEvalGrad(
    dim,
    Hdrift,
    Hctrl,
    Utarget,
    nSlices,
    dt,
    u
  ) as GrapeGradResult;
}

export function krotovOptimize(
  dim: number,
  Hdrift: Float64Array,
  Hctrl: Float64Array[],
  psiInit: Float64Array,
  psiTarget: Float64Array,
  nSlices: number,
  dt: number,
  maxIters: number,
  lambdaA: number,
  uInOut: Float64Array
): number {
  return getNativeAddon().krotovOptimize(
    dim,
    Hdrift,
    Hctrl,
    psiInit,
    psiTarget,
    nSlices,
    dt,
    maxIters,
    lambdaA,
    uInOut
  ) as number;
}

export function qfiDensityMatrix(
  dim: number,
  rho: Float64Array,
  generator: Float64Array
): QfiResult {
  return getNativeAddon().qfiDensityMatrix(dim, rho, generator) as QfiResult;
}

export function spinSqueezingWineland(
  numSpins: number,
  meanJNorm: number,
  minVarJPerp: number
): number {
  return getNativeAddon().spinSqueezingWineland(numSpins, meanJNorm, minVarJPerp) as number;
}

export function nvMagnetometryRamsey(
  t2StarS: number,
  t2EchoS: number,
  contrast: number,
  photonsPerShot: number,
  overheadS: number,
  numNv: number
): NvSensitivityResult {
  return getNativeAddon().nvMagnetometryRamsey(
    t2StarS,
    t2EchoS,
    contrast,
    photonsPerShot,
    overheadS,
    numNv
  ) as NvSensitivityResult;
}
