/**
 * Frontier Application Domains D2, D3, D4, D8, D10, D11 & Runtime Capabilities
 * (`chip_fab_tcad.h`, `materials_frontier.h`, `chemistry_frontier.h`,
 *  `qsp_pde_verify.h`, `network_hep_bio.h`, `quantum_ml_substrate.h`,
 *  `shor_ecdlp.h`, `quantum_volume.h`, `nist_sp800_22.h`, `moonlab_export.h`)
 */

import type { Complex } from './complex';
import type { PauliStr, PauliSum } from './pauli-sparse';
import { PAULI_STR_BYTES } from './pauli-sparse';
import { getModule, type LoadOptions } from './wasm-loader';
import {
  createFinalizerRegistry,
  dv,
  mallocOrThrow,
  readBigUint64Array,
  readF64,
  readFloat64Array,
  readI32,
  readU32,
  readU64,
  writeBigUint64Array,
  writeCString,
  writeF64,
  writeFloat64Array,
  writeU32,
  writeUint8Array,
  type WasmAnyModule,
} from './_wasm-helpers';

export class DomainError extends Error {
  readonly rc: number;
  constructor(message: string, rc: number) {
    super(message);
    this.name = 'DomainError';
    this.rc = rc;
  }
}

export interface RuntimeCapabilities {
  abiMajor: number;
  abiMinor: number;
  abiPatch: number;
  stateDtype: number;
  maxQubits: number;
  featureFlags: bigint;
}

export async function getRuntimeCapabilities(
  loadOptions?: LoadOptions
): Promise<RuntimeCapabilities> {
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const buf = mallocOrThrow(mod, 32);
  try {
    const rc = mod._moonlab_wasm_runtime_capabilities_read(
      buf,
      buf + 4,
      buf + 8,
      buf + 12,
      buf + 16,
      buf + 24
    );
    if (rc !== 0) {
      throw new DomainError(`moonlab_get_runtime_capabilities failed (${rc})`, rc);
    }
    return {
      abiMajor: readI32(mod, buf),
      abiMinor: readI32(mod, buf + 4),
      abiPatch: readI32(mod, buf + 8),
      stateDtype: readU32(mod, buf + 12),
      maxQubits: readU32(mod, buf + 16),
      featureFlags: readU64(mod, buf + 24),
    };
  } finally {
    mod._free(buf);
  }
}

function assertPositiveInt(name: string, val: number): void {
  if (!Number.isInteger(val) || val < 1 || val > 0x7fffffff) {
    throw new DomainError(`${name} (${val}) must be a positive integer <= 0x7fffffff`, -1);
  }
}

function assertNonNegativeInt(name: string, val: number): void {
  if (!Number.isInteger(val) || val < 0 || val > 0x7fffffff) {
    throw new DomainError(`${name} (${val}) must be a non-negative integer <= 0x7fffffff`, -1);
  }
}

function assertMaxBytes(name: string, count: number, elemBytes: number): number {
  if (!Number.isSafeInteger(count) || count < 0 || count > Math.floor(0x7fffffff / elemBytes)) {
    throw new DomainError(
      `${name} allocation (${count} * ${elemBytes} bytes) exceeds 32-bit WASM limit`,
      -1
    );
  }
  return count * elemBytes;
}

function assertComplexInputLength(
  data: Float64Array | readonly Complex[],
  expectedComplex: number
): void {
  if (data instanceof Float64Array) {
    if (data.length !== expectedComplex * 2) {
      throw new DomainError(`Expected ${expectedComplex * 2} floats, got ${data.length}`, -1);
    }
  } else if (data.length !== expectedComplex) {
    throw new DomainError(`Expected ${expectedComplex} Complex values, got ${data.length}`, -1);
  }
}

function writeComplexInput(
  mod: WasmAnyModule,
  data: Float64Array | readonly Complex[],
  expectedComplex: number
): number {
  const ptr = mallocOrThrow(mod, Math.max(1, expectedComplex) * 16);
  if (data instanceof Float64Array) {
    if (data.length !== expectedComplex * 2) {
      mod._free(ptr);
      throw new DomainError(`Expected ${expectedComplex * 2} floats, got ${data.length}`, -1);
    }
    for (let i = 0; i < data.length; i++) writeF64(mod, ptr + i * 8, data[i]);
  } else {
    if (data.length !== expectedComplex) {
      mod._free(ptr);
      throw new DomainError(`Expected ${expectedComplex} Complex values, got ${data.length}`, -1);
    }
    for (let i = 0; i < data.length; i++) {
      writeF64(mod, ptr + i * 16, data[i].real);
      writeF64(mod, ptr + i * 16 + 8, data[i].imag);
    }
  }
  return ptr;
}

interface HandleCleanup {
  ptr: number;
  freeFn: (ptr: number) => void;
}

const domainRegistry = createFinalizerRegistry<HandleCleanup>(({ ptr, freeFn }) => {
  if (ptr) freeFn(ptr);
});

/* =========================================================================
 * D2: Quantum Chip Fabrication TCAD & Multi-Modality Hardware
 * ========================================================================= */

export interface TransmonSpectrum {
  freq01Ghz: number;
  freq12Ghz: number;
  anharmonicityGhz: number;
  chargeDispersionGhz: number;
  levelsGhz: Float64Array;
}

export async function tcadTransmonSolve(
  ejGhz: number,
  ecGhz: number,
  ng = 0.0,
  nCut = 15,
  loadOptions?: LoadOptions
): Promise<TransmonSpectrum> {
  assertPositiveInt('nCut', nCut);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_transmon_spectrum());
  try {
    const rc = mod._moonlab_tcad_transmon_solve(ejGhz, ecGhz, ng, nCut, ptr);
    if (rc !== 0) throw new DomainError(`moonlab_tcad_transmon_solve failed (${rc})`, rc);
    return {
      freq01Ghz: readF64(mod, ptr),
      freq12Ghz: readF64(mod, ptr + 8),
      anharmonicityGhz: readF64(mod, ptr + 16),
      chargeDispersionGhz: readF64(mod, ptr + 24),
      levelsGhz: readFloat64Array(mod, ptr + 32, 6),
    };
  } finally {
    mod._free(ptr);
  }
}

export async function tcadFluxoniumSolve(
  ejGhz: number,
  ecGhz: number,
  elGhz: number,
  phiExtRad: number,
  nFock = 32,
  loadOptions?: LoadOptions
): Promise<{ freq01Ghz: number; freq12Ghz: number; anharmonicityGhz: number; levelsGhz: Float64Array }> {
  assertPositiveInt('nFock', nFock);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_fluxonium_spectrum());
  try {
    const rc = mod._moonlab_tcad_fluxonium_solve(ejGhz, ecGhz, elGhz, phiExtRad, nFock, ptr);
    if (rc !== 0) throw new DomainError(`moonlab_tcad_fluxonium_solve failed (${rc})`, rc);
    return {
      freq01Ghz: readF64(mod, ptr),
      freq12Ghz: readF64(mod, ptr + 8),
      anharmonicityGhz: readF64(mod, ptr + 16),
      levelsGhz: readFloat64Array(mod, ptr + 24, 6),
    };
  } finally {
    mod._free(ptr);
  }
}

export async function tcadPyeprExtract(
  ejGhz: number,
  fqGhz: number,
  frGhz: number,
  pq: number,
  pr: number,
  gMhz: number,
  kappaMhz: number,
  loadOptions?: LoadOptions
): Promise<{ selfKerrQMhz: number; selfKerrRMhz: number; crossKerrChiMhz: number; purcellT1Us: number }> {
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_epr_result());
  try {
    const rc = mod._moonlab_tcad_pyepr_extract(ejGhz, fqGhz, frGhz, pq, pr, gMhz, kappaMhz, ptr);
    if (rc !== 0) throw new DomainError(`moonlab_tcad_pyepr_extract failed (${rc})`, rc);
    return {
      selfKerrQMhz: readF64(mod, ptr),
      selfKerrRMhz: readF64(mod, ptr + 8),
      crossKerrChiMhz: readF64(mod, ptr + 16),
      purcellT1Us: readF64(mod, ptr + 24),
    };
  } finally {
    mod._free(ptr);
  }
}

export async function tcadTlsT1Budget(options: {
  f01Ghz: number;
  pMs: number;
  tanMs: number;
  pMa: number;
  tanMa: number;
  pSa: number;
  tanSa: number;
  pBulk: number;
  tanBulk: number;
  purcellT1Us: number;
  loadOptions?: LoadOptions;
}): Promise<{
  totalT1Us: number;
  qTotal: number;
  lossMs: number;
  lossMa: number;
  lossSa: number;
  lossBulk: number;
  lossPurcell: number;
}> {
  const mod = (await getModule(options.loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_tls_t1_budget());
  try {
    const rc = mod._moonlab_tcad_tls_t1_budget(
      options.f01Ghz,
      options.pMs,
      options.tanMs,
      options.pMa,
      options.tanMa,
      options.pSa,
      options.tanSa,
      options.pBulk,
      options.tanBulk,
      options.purcellT1Us,
      ptr
    );
    if (rc !== 0) throw new DomainError(`moonlab_tcad_tls_t1_budget failed (${rc})`, rc);
    return {
      totalT1Us: readF64(mod, ptr),
      qTotal: readF64(mod, ptr + 8),
      lossMs: readF64(mod, ptr + 16),
      lossMa: readF64(mod, ptr + 24),
      lossSa: readF64(mod, ptr + 32),
      lossBulk: readF64(mod, ptr + 40),
      lossPurcell: readF64(mod, ptr + 48),
    };
  } finally {
    mod._free(ptr);
  }
}

export async function tcadFabYieldMc(
  numQubits: number,
  targetFGhz: number,
  anharmGhz: number,
  jjSigmaPct: number,
  lasiqResidualPct: number,
  mcChips: number,
  seed: bigint | number = BigInt(1),
  loadOptions?: LoadOptions
): Promise<{
  numQubits: number;
  collisionFreeYieldRaw: number;
  collisionFreeYieldLasiq: number;
  avgCollisionsRaw: number;
  avgCollisionsLasiq: number;
}> {
  assertPositiveInt('numQubits', numQubits);
  assertPositiveInt('mcChips', mcChips);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_fab_yield_result());
  try {
    const rc = mod._moonlab_tcad_fab_yield_mc(
      numQubits,
      targetFGhz,
      anharmGhz,
      jjSigmaPct,
      lasiqResidualPct,
      mcChips,
      BigInt(seed),
      ptr
    );
    if (rc !== 0) throw new DomainError(`moonlab_tcad_fab_yield_mc failed (${rc})`, rc);
    return {
      numQubits: readU32(mod, ptr),
      collisionFreeYieldRaw: readF64(mod, ptr + 8),
      collisionFreeYieldLasiq: readF64(mod, ptr + 16),
      avgCollisionsRaw: readF64(mod, ptr + 24),
      avgCollisionsLasiq: readF64(mod, ptr + 32),
    };
  } finally {
    mod._free(ptr);
  }
}

export async function tcadSigeValleySplitting(
  wellWidthNm: number,
  eFieldMvM: number,
  geInterfaceWidthNm: number,
  mcRealizations: number,
  seed: bigint | number = BigInt(1),
  loadOptions?: LoadOptions
): Promise<{
  groundEnergyMev: number;
  meanValleySplittingUev: number;
  minValleySplittingUev: number;
  maxValleySplittingUev: number;
}> {
  assertPositiveInt('mcRealizations', mcRealizations);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_sige_valley_result());
  try {
    const rc = mod._moonlab_tcad_sige_valley_splitting(
      wellWidthNm,
      eFieldMvM,
      geInterfaceWidthNm,
      mcRealizations,
      BigInt(seed),
      ptr
    );
    if (rc !== 0) throw new DomainError(`moonlab_tcad_sige_valley_splitting failed (${rc})`, rc);
    return {
      groundEnergyMev: readF64(mod, ptr),
      meanValleySplittingUev: readF64(mod, ptr + 8),
      minValleySplittingUev: readF64(mod, ptr + 16),
      maxValleySplittingUev: readF64(mod, ptr + 24),
    };
  } finally {
    mod._free(ptr);
  }
}

export async function hwRydbergBlockade(
  c6GhzUm6: number,
  rabiMhz: number,
  atomDistUm: number,
  atomLossProb: number,
  loadOptions?: LoadOptions
): Promise<{ blockadeRadiusUm: number; vVdwMhz: number; blockaded: boolean; czFidelityEst: number }> {
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_rydberg_result());
  try {
    const rc = mod._moonlab_hw_rydberg_blockade(c6GhzUm6, rabiMhz, atomDistUm, atomLossProb, ptr);
    if (rc !== 0) throw new DomainError(`moonlab_hw_rydberg_blockade failed (${rc})`, rc);
    return {
      blockadeRadiusUm: readF64(mod, ptr),
      vVdwMhz: readF64(mod, ptr + 8),
      blockaded: mod.HEAPU8[ptr + 16] !== 0,
      czFidelityEst: readF64(mod, ptr + 24),
    };
  } finally {
    mod._free(ptr);
  }
}

export async function hwTrappedIonMsGate(
  heatingRateQPerS: number,
  gateTimeUs: number,
  lambDickeEta: number,
  shuttlingTimeUs: number,
  loadOptions?: LoadOptions
): Promise<{ motionalHeatingQuanta: number; msGateFidelity: number }> {
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_trapped_ion_result());
  try {
    const rc = mod._moonlab_hw_trapped_ion_ms_gate(
      heatingRateQPerS,
      gateTimeUs,
      lambDickeEta,
      shuttlingTimeUs,
      ptr
    );
    if (rc !== 0) throw new DomainError(`moonlab_hw_trapped_ion_ms_gate failed (${rc})`, rc);
    return {
      motionalHeatingQuanta: readF64(mod, ptr),
      msGateFidelity: readF64(mod, ptr + 8),
    };
  } finally {
    mod._free(ptr);
  }
}

export async function photonicPermanentRyser(
  n: number,
  matrix: Float64Array | readonly Complex[],
  loadOptions?: LoadOptions
): Promise<Complex> {
  assertPositiveInt('n', n);
  const nSq = n * n;
  assertMaxBytes('matrix', nSq, 16);
  assertComplexInputLength(matrix, nSq);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let matPtr = 0;
  let outPtr = 0;
  try {
    matPtr = writeComplexInput(mod, matrix, nSq);
    outPtr = mallocOrThrow(mod, 16);
    mod._moonlab_wasm_photonic_permanent_ryser(n, matPtr, outPtr, outPtr + 8);
    return {
      real: readF64(mod, outPtr),
      imag: readF64(mod, outPtr + 8),
    };
  } finally {
    if (outPtr) mod._free(outPtr);
    if (matPtr) mod._free(matPtr);
  }
}

export async function photonicGkpLogicalError(
  squeezingDb: number,
  photonLossProb: number,
  loadOptions?: LoadOptions
): Promise<number> {
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  return mod._moonlab_photonic_gkp_logical_error(squeezingDb, photonLossProb);
}

/* =========================================================================
 * D3: Correlated Materials, Wannier90, Flat-Band & Lattice Gauge Theory
 * ========================================================================= */

export async function dmftHubbardBethe(
  hubbardU: number,
  hoppingT: number,
  beta: number,
  nMatsubara: number,
  maxIters: number,
  loadOptions?: LoadOptions
): Promise<{
  hubbardU: number;
  halfBandwidthD: number;
  quasiparticleWeightZ: number;
  doubleOccupancy: number;
  spectralDosFermi: number;
  selfConsistencyErr: number;
  itersUsed: number;
  isMottInsulator: boolean;
}> {
  assertPositiveInt('nMatsubara', nMatsubara);
  assertPositiveInt('maxIters', maxIters);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_dmft_result());
  try {
    const rc = mod._moonlab_dmft_hubbard_bethe(
      hubbardU,
      hoppingT,
      beta,
      nMatsubara,
      maxIters,
      ptr
    );
    if (rc !== 0) throw new DomainError(`moonlab_dmft_hubbard_bethe failed (${rc})`, rc);
    return {
      hubbardU: readF64(mod, ptr),
      halfBandwidthD: readF64(mod, ptr + 8),
      quasiparticleWeightZ: readF64(mod, ptr + 16),
      doubleOccupancy: readF64(mod, ptr + 24),
      spectralDosFermi: readF64(mod, ptr + 32),
      selfConsistencyErr: readF64(mod, ptr + 40),
      itersUsed: readU32(mod, ptr + 48),
      isMottInsulator: mod.HEAPU8[ptr + 52] !== 0,
    };
  } finally {
    mod._free(ptr);
  }
}

export interface Wannier90Term {
  rx: number;
  ry: number;
  rz: number;
  m: number;
  n: number;
  hop: Complex;
}

export class Wannier90Model {
  private ptr: number;
  private mod: WasmAnyModule;
  private disposed = false;

  private constructor(ptr: number, mod: WasmAnyModule) {
    this.ptr = ptr;
    this.mod = mod;
    domainRegistry?.register(
      this,
      { ptr, freeFn: (p) => mod._moonlab_wannier90_free(p) },
      this
    );
  }

  static async parseHrDat(text: string, loadOptions?: LoadOptions): Promise<Wannier90Model> {
    const mod = (await getModule(loadOptions)) as WasmAnyModule;
    const textPtr = writeCString(mod, text);
    try {
      const ptr = mod._moonlab_wannier90_parse_hr_dat(textPtr);
      if (!ptr) throw new DomainError('moonlab_wannier90_parse_hr_dat failed', -1);
      return new Wannier90Model(ptr, mod);
    } finally {
      mod._free(textPtr);
    }
  }

  private ensureLive(): void {
    if (this.disposed || !this.ptr) {
      throw new DomainError('Wannier90Model has been disposed', -1);
    }
  }

  info(): { numWann: number; numTerms: number } {
    this.ensureLive();
    const buf = mallocOrThrow(this.mod, 8);
    try {
      this.mod._moonlab_wasm_wannier90_info(this.ptr, buf, buf + 4);
      return {
        numWann: readU32(this.mod, buf),
        numTerms: readU32(this.mod, buf + 4),
      };
    } finally {
      this.mod._free(buf);
    }
  }

  terms(): Wannier90Term[] {
    this.ensureLive();
    const { numTerms } = this.info();
    const buf = mallocOrThrow(this.mod, 40);
    try {
      const out: Wannier90Term[] = [];
      for (let i = 0; i < numTerms; i++) {
        const rc = this.mod._moonlab_wasm_wannier90_term(
          this.ptr,
          i,
          buf,
          buf + 4,
          buf + 8,
          buf + 12,
          buf + 16,
          buf + 24,
          buf + 32
        );
        if (rc !== 0) throw new DomainError(`wannier90_term(${i}) failed`, rc);
        out.push({
          rx: readI32(this.mod, buf),
          ry: readI32(this.mod, buf + 4),
          rz: readI32(this.mod, buf + 8),
          m: readU32(this.mod, buf + 12),
          n: readU32(this.mod, buf + 16),
          hop: { real: readF64(this.mod, buf + 24), imag: readF64(this.mod, buf + 32) },
        });
      }
      return out;
    } finally {
      this.mod._free(buf);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    domainRegistry?.unregister(this);
    if (this.ptr) {
      this.mod._moonlab_wannier90_free(this.ptr);
      this.ptr = 0;
    }
  }

  free(): void {
    this.dispose();
  }
}

export async function materialsFlatbandSuperfluid(
  massM: number,
  pairingDelta: number,
  nkGrid: number,
  loadOptions?: LoadOptions
): Promise<{
  chernNumber: number;
  integratedMetric: number;
  superfluidWeightGeom: number;
  topologicalLowerBound: number;
}> {
  assertPositiveInt('nkGrid', nkGrid);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_flatband_geom_result());
  try {
    const rc = mod._moonlab_materials_flatband_superfluid(massM, pairingDelta, nkGrid, ptr);
    if (rc !== 0) {
      throw new DomainError(`moonlab_materials_flatband_superfluid failed (${rc})`, rc);
    }
    return {
      chernNumber: readF64(mod, ptr),
      integratedMetric: readF64(mod, ptr + 8),
      superfluidWeightGeom: readF64(mod, ptr + 16),
      topologicalLowerBound: readF64(mod, ptr + 24),
    };
  } finally {
    mod._free(ptr);
  }
}

export async function lgtSchwingerExact(
  numSites: number,
  mass: number,
  couplingG: number,
  latticeA: number,
  loadOptions?: LoadOptions
): Promise<{
  numSites: number;
  groundEnergy: number;
  firstExcitedEnergy: number;
  massGap: number;
  chiralCondensate: number;
}> {
  assertPositiveInt('numSites', numSites);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_schwinger_result());
  try {
    const rc = mod._moonlab_lgt_schwinger_exact(numSites, mass, couplingG, latticeA, ptr);
    if (rc !== 0) throw new DomainError(`moonlab_lgt_schwinger_exact failed (${rc})`, rc);
    return {
      numSites: readU32(mod, ptr),
      groundEnergy: readF64(mod, ptr + 8),
      firstExcitedEnergy: readF64(mod, ptr + 16),
      massGap: readF64(mod, ptr + 24),
      chiralCondensate: readF64(mod, ptr + 32),
    };
  } finally {
    mod._free(ptr);
  }
}

export async function lgtSunPlaquette(
  gaugeN: number,
  couplingG: number,
  loadOptions?: LoadOptions
): Promise<{ electricEnergy: number; plaquetteExp: number }> {
  assertPositiveInt('gaugeN', gaugeN);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const buf = mallocOrThrow(mod, 16);
  try {
    const rc = mod._moonlab_lgt_sun_plaquette(gaugeN, couplingG, buf, buf + 8);
    if (rc !== 0) throw new DomainError(`moonlab_lgt_sun_plaquette failed (${rc})`, rc);
    return {
      electricEnergy: readF64(mod, buf),
      plaquetteExp: readF64(mod, buf + 8),
    };
  } finally {
    mod._free(buf);
  }
}

/* =========================================================================
 * D4: Frontier Quantum Chemistry (FCIDUMP, SQD, SKQD, AIMD, ADAPT, Vibronic)
 * ========================================================================= */

export class Fcidump {
  private ptr: number;
  private mod: WasmAnyModule;
  private disposed = false;

  private constructor(ptr: number, mod: WasmAnyModule) {
    this.ptr = ptr;
    this.mod = mod;
    domainRegistry?.register(
      this,
      { ptr, freeFn: (p) => mod._moonlab_fcidump_free(p) },
      this
    );
  }

  static async parse(text: string, loadOptions?: LoadOptions): Promise<Fcidump> {
    const mod = (await getModule(loadOptions)) as WasmAnyModule;
    const textPtr = writeCString(mod, text);
    try {
      const ptr = mod._moonlab_fcidump_parse(textPtr);
      if (!ptr) throw new DomainError('moonlab_fcidump_parse failed', -1);
      return new Fcidump(ptr, mod);
    } finally {
      mod._free(textPtr);
    }
  }

  private ensureLive(): void {
    if (this.disposed || !this.ptr) {
      throw new DomainError('Fcidump has been disposed', -1);
    }
  }

  read(): {
    norb: number;
    nelec: number;
    ms2: number;
    eCore: number;
    h1: Float64Array;
    h2: Float64Array;
  } {
    this.ensureLive();
    const buf = mallocOrThrow(this.mod, 32);
    try {
      this.mod._moonlab_wasm_fcidump_read(
        this.ptr,
        buf,
        buf + 4,
        buf + 8,
        buf + 16,
        buf + 24,
        buf + 28
      );
      const norb = readU32(this.mod, buf);
      const nelec = readU32(this.mod, buf + 4);
      const ms2 = readI32(this.mod, buf + 8);
      const eCore = readF64(this.mod, buf + 16);
      const h1Ptr = readU32(this.mod, buf + 24);
      const h2Ptr = readU32(this.mod, buf + 28);
      return {
        norb,
        nelec,
        ms2,
        eCore,
        h1: h1Ptr ? readFloat64Array(this.mod, h1Ptr, norb * norb) : new Float64Array(0),
        h2: h2Ptr ? readFloat64Array(this.mod, h2Ptr, norb ** 4) : new Float64Array(0),
      };
    } finally {
      this.mod._free(buf);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    domainRegistry?.unregister(this);
    if (this.ptr) {
      this.mod._moonlab_fcidump_free(this.ptr);
      this.ptr = 0;
    }
  }

  free(): void {
    this.dispose();
  }
}

export async function chemSqdSolve(
  hamiltonian: PauliSum,
  targetNelec: number,
  rawBitstrings: BigUint64Array | readonly (number | bigint)[],
  loadOptions?: LoadOptions
): Promise<{
  subspaceDim: number;
  groundEnergy: number;
  firstExcitedEnergy: number;
  recoveredConfigs: number;
}> {
  assertNonNegativeInt('targetNelec', targetNelec);
  if (rawBitstrings.length < 1) {
    throw new DomainError('chemSqdSolve requires non-empty rawBitstrings', -1);
  }
  assertMaxBytes('rawBitstrings', rawBitstrings.length, 8);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let bitsPtr = 0;
  let outPtr = 0;
  try {
    bitsPtr = writeBigUint64Array(mod, rawBitstrings);
    outPtr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_sqd_result());
    const rc = mod._moonlab_chem_sqd_solve(
      hamiltonian.handle,
      targetNelec,
      bitsPtr,
      rawBitstrings.length,
      outPtr
    );
    if (rc !== 0) throw new DomainError(`moonlab_chem_sqd_solve failed (${rc})`, rc);
    return {
      subspaceDim: readU32(mod, outPtr),
      groundEnergy: readF64(mod, outPtr + 8),
      firstExcitedEnergy: readF64(mod, outPtr + 16),
      recoveredConfigs: readU32(mod, outPtr + 24),
    };
  } finally {
    if (outPtr) mod._free(outPtr);
    if (bitsPtr) mod._free(bitsPtr);
  }
}

export async function chemSkqdSolve(
  hamiltonian: PauliSum,
  hfBitstring: bigint | number,
  krylovDim: number,
  loadOptions?: LoadOptions
): Promise<number> {
  assertPositiveInt('krylovDim', krylovDim);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let outPtr = 0;
  try {
    outPtr = mallocOrThrow(mod, 8);
    const rc = mod._moonlab_chem_skqd_solve(
      hamiltonian.handle,
      BigInt(hfBitstring),
      krylovDim,
      outPtr
    );
    if (rc !== 0) throw new DomainError(`moonlab_chem_skqd_solve failed (${rc})`, rc);
    return readF64(mod, outPtr);
  } finally {
    if (outPtr) mod._free(outPtr);
  }
}

export async function chemAimdNuclearForce(
  energyFn: (bondR: number) => number,
  bondR: number,
  dr = 1e-4,
  loadOptions?: LoadOptions
): Promise<number> {
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  if (typeof mod.addFunction !== 'function' || typeof mod.removeFunction !== 'function') {
    throw new DomainError('Emscripten addFunction/removeFunction unavailable', -1);
  }
  const cbPtr = mod.addFunction((r: number, _ctx: number) => energyFn(r), 'ddi');
  try {
    return mod._moonlab_chem_aimd_nuclear_force(cbPtr, 0, bondR, dr);
  } finally {
    mod.removeFunction(cbPtr);
  }
}

export async function chemAdaptSelectOperator(
  hamiltonian: PauliSum,
  poolOps: readonly PauliStr[],
  stateVec: Float64Array | readonly Complex[],
  gradTol = 1e-4,
  loadOptions?: LoadOptions
): Promise<{
  bestPoolIdx: number;
  maxAbsGradient: number;
  prunedOperators: number;
  converged: boolean;
}> {
  const { numQubits } = hamiltonian.info();
  assertPositiveInt('numQubits', numQubits);
  if (numQubits > 27) {
    throw new DomainError(`numQubits (${numQubits}) exceeds state vector 32-bit limit`, -1);
  }
  const dim = 2 ** numQubits;
  assertMaxBytes('stateVec', dim, 16);
  assertMaxBytes('poolOps', poolOps.length, PAULI_STR_BYTES);
  assertComplexInputLength(stateVec, dim);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let poolPtr = 0;
  let psiPtr = 0;
  let outPtr = 0;
  try {
    poolPtr = mallocOrThrow(mod, Math.max(1, poolOps.length) * PAULI_STR_BYTES);
    for (let i = 0; i < poolOps.length; i++) {
      mod.HEAPU8.set(poolOps[i].toBytes(), poolPtr + i * PAULI_STR_BYTES);
    }
    psiPtr = writeComplexInput(mod, stateVec, dim);
    outPtr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_adapt_select());
    const rc = mod._moonlab_chem_adapt_select_operator(
      hamiltonian.handle,
      poolPtr,
      poolOps.length,
      psiPtr,
      gradTol,
      outPtr
    );
    if (rc !== 0) {
      throw new DomainError(`moonlab_chem_adapt_select_operator failed (${rc})`, rc);
    }
    return {
      bestPoolIdx: readU32(mod, outPtr),
      maxAbsGradient: readF64(mod, outPtr + 8),
      prunedOperators: readU32(mod, outPtr + 16),
      converged: mod.HEAPU8[outPtr + 20] !== 0,
    };
  } finally {
    if (outPtr) mod._free(outPtr);
    if (psiPtr) mod._free(psiPtr);
    if (poolPtr) mod._free(poolPtr);
  }
}

export async function chemVibronicHolstein(
  deltaE: number,
  vCouple: number,
  omegaVib: number,
  huangRhysG: number,
  nVibLevels: number,
  tEnd: number,
  steps: number,
  loadOptions?: LoadOptions
): Promise<{ finalDonorPop: number; finalAcceptorPop: number; meanPhononNumber: number }> {
  assertPositiveInt('nVibLevels', nVibLevels);
  assertPositiveInt('steps', steps);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_vibronic_result());
  try {
    const rc = mod._moonlab_chem_vibronic_holstein(
      deltaE,
      vCouple,
      omegaVib,
      huangRhysG,
      nVibLevels,
      tEnd,
      steps,
      ptr
    );
    if (rc !== 0) throw new DomainError(`moonlab_chem_vibronic_holstein failed (${rc})`, rc);
    return {
      finalDonorPop: readF64(mod, ptr),
      finalAcceptorPop: readF64(mod, ptr + 8),
      meanPhononNumber: readF64(mod, ptr + 16),
    };
  } finally {
    mod._free(ptr);
  }
}

/* =========================================================================
 * D8: Scientific Computing (QSP/QSVT, Carleman, Schrodingerisation, IQAE, Shadows, GST)
 * ========================================================================= */

export async function qspEvalWx(
  x: number,
  phases: Float64Array | readonly number[],
  degree?: number,
  loadOptions?: LoadOptions
): Promise<Complex> {
  if (!Number.isFinite(x)) {
    throw new DomainError(`x (${x}) must be a finite number`, -1);
  }
  if (phases.length < 1) {
    throw new DomainError('qspEvalWx requires non-empty phases', -1);
  }
  assertMaxBytes('phases', phases.length, 8);
  const deg = degree ?? phases.length - 1;
  assertNonNegativeInt('degree', deg);
  if (deg >= phases.length) {
    throw new DomainError(`degree (${deg}) must be < phases.length (${phases.length})`, -1);
  }
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let pPtr = 0;
  let outPtr = 0;
  try {
    pPtr = writeFloat64Array(mod, phases);
    outPtr = mallocOrThrow(mod, 16);
    mod._moonlab_wasm_qsp_eval_wx(x, pPtr, deg, outPtr, outPtr + 8);
    return { real: readF64(mod, outPtr), imag: readF64(mod, outPtr + 8) };
  } finally {
    if (outPtr) mod._free(outPtr);
    if (pPtr) mod._free(pPtr);
  }
}

export async function qsvtApplyHermitian(
  dim: number,
  aSym: Float64Array | readonly number[],
  phases: Float64Array | readonly number[],
  degree?: number,
  loadOptions?: LoadOptions
): Promise<Float64Array> {
  assertPositiveInt('dim', dim);
  const dimSq = dim * dim;
  const outBytes = assertMaxBytes('aSym', dimSq, 8);
  if (aSym.length !== dimSq) {
    throw new DomainError(`aSym length (${aSym.length}) != ${dimSq}`, -1);
  }
  if (phases.length < 1) {
    throw new DomainError('qsvtApplyHermitian requires non-empty phases', -1);
  }
  assertMaxBytes('phases', phases.length, 8);
  const deg = degree ?? phases.length - 1;
  assertNonNegativeInt('degree', deg);
  if (deg >= phases.length) {
    throw new DomainError(`degree (${deg}) must be < phases.length (${phases.length})`, -1);
  }
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let aPtr = 0;
  let pPtr = 0;
  let outPtr = 0;
  try {
    aPtr = writeFloat64Array(mod, aSym);
    pPtr = writeFloat64Array(mod, phases);
    outPtr = mallocOrThrow(mod, outBytes);
    const rc = mod._moonlab_qsvt_apply_hermitian(dim, aPtr, pPtr, deg, outPtr);
    if (rc !== 0) throw new DomainError(`moonlab_qsvt_apply_hermitian failed (${rc})`, rc);
    return readFloat64Array(mod, outPtr, dimSq);
  } finally {
    if (outPtr) mod._free(outPtr);
    if (pPtr) mod._free(pPtr);
    if (aPtr) mod._free(aPtr);
  }
}

export async function pdeCarlemanBurgersOde(
  u0: number,
  nu: number,
  alpha: number,
  tEnd: number,
  carlemanOrder: number,
  loadOptions?: LoadOptions
): Promise<{ finalU: number; analyticU: number; absError: number; carlemanDim: number }> {
  assertPositiveInt('carlemanOrder', carlemanOrder);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_carleman_result());
  try {
    const rc = mod._moonlab_pde_carleman_burgers_ode(u0, nu, alpha, tEnd, carlemanOrder, ptr);
    if (rc !== 0) {
      throw new DomainError(`moonlab_pde_carleman_burgers_ode failed (${rc})`, rc);
    }
    return {
      finalU: readF64(mod, ptr),
      analyticU: readF64(mod, ptr + 8),
      absError: readF64(mod, ptr + 16),
      carlemanDim: readU32(mod, ptr + 24),
    };
  } finally {
    mod._free(ptr);
  }
}

export async function pdeSchrodingerisationHeat1d(
  diffD: number,
  tEnd: number,
  uInit: Float64Array | readonly number[],
  loadOptions?: LoadOptions
): Promise<Float64Array> {
  const nx = uInit.length;
  if (nx < 4) {
    throw new DomainError(`pdeSchrodingerisationHeat1d requires uInit.length >= 4 (got ${nx})`, -1);
  }
  const outBytes = assertMaxBytes('uInit', nx, 8);
  if (!Number.isFinite(diffD) || diffD < 0) {
    throw new DomainError(`diffD (${diffD}) must be a non-negative finite number`, -1);
  }
  if (!Number.isFinite(tEnd) || tEnd < 0) {
    throw new DomainError(`tEnd (${tEnd}) must be a non-negative finite number`, -1);
  }
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let inPtr = 0;
  let outPtr = 0;
  try {
    inPtr = writeFloat64Array(mod, uInit);
    outPtr = mallocOrThrow(mod, outBytes);
    const rc = mod._moonlab_pde_schrodingerisation_heat_1d(nx, diffD, tEnd, inPtr, outPtr);
    if (rc !== 0) {
      throw new DomainError(`moonlab_pde_schrodingerisation_heat_1d failed (${rc})`, rc);
    }
    return readFloat64Array(mod, outPtr, nx);
  } finally {
    if (outPtr) mod._free(outPtr);
    if (inPtr) mod._free(inPtr);
  }
}

export async function iqaeEstimate(
  trueProbA: number,
  epsTarget: number,
  alphaConf = 0.05,
  seed: bigint | number = BigInt(1),
  loadOptions?: LoadOptions
): Promise<{
  estimatedAmpSq: number;
  ciLow: number;
  ciHigh: number;
  totalOracleCalls: number;
  maxGroverPowerK: number;
}> {
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_iqae_result());
  try {
    const rc = mod._moonlab_iqae_estimate(
      trueProbA,
      epsTarget,
      alphaConf,
      BigInt(seed),
      ptr
    );
    if (rc !== 0) throw new DomainError(`moonlab_iqae_estimate failed (${rc})`, rc);
    return {
      estimatedAmpSq: readF64(mod, ptr),
      ciLow: readF64(mod, ptr + 8),
      ciHigh: readF64(mod, ptr + 16),
      totalOracleCalls: readU32(mod, ptr + 24),
      maxGroverPowerK: readU32(mod, ptr + 28),
    };
  } finally {
    mod._free(ptr);
  }
}

export interface PauliShadowsData {
  numQubits: number;
  numSnapshots: number;
  rawSamples: Uint8Array;
}

export async function shadowsCollectPauli(
  numQubits: number,
  psi: Float64Array | readonly Complex[],
  numSnapshots: number,
  seed: bigint | number = BigInt(1),
  loadOptions?: LoadOptions
): Promise<PauliShadowsData> {
  assertPositiveInt('numQubits', numQubits);
  assertPositiveInt('numSnapshots', numSnapshots);
  if (numQubits > 27) {
    throw new DomainError(`numQubits (${numQubits}) exceeds state vector 32-bit limit`, -1);
  }
  const dim = 2 ** numQubits;
  assertMaxBytes('psi', dim, 16);
  assertComplexInputLength(psi, dim);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let psiPtr = 0;
  let outPtr = 0;
  try {
    psiPtr = writeComplexInput(mod, psi, dim);
    const sampleSize = mod._moonlab_wasm_sizeof_pauli_shadow_sample();
    const outBytes = assertMaxBytes('shadowsOut', numSnapshots, sampleSize);
    outPtr = mallocOrThrow(mod, Math.max(1, outBytes));
    const rc = mod._moonlab_shadows_collect_pauli(
      numQubits,
      psiPtr,
      numSnapshots,
      BigInt(seed),
      outPtr
    );
    if (rc !== 0) throw new DomainError(`moonlab_shadows_collect_pauli failed (${rc})`, rc);
    return {
      numQubits,
      numSnapshots,
      rawSamples: mod.HEAPU8.slice(outPtr, outPtr + outBytes),
    };
  } finally {
    if (outPtr) mod._free(outPtr);
    if (psiPtr) mod._free(psiPtr);
  }
}

export async function shadowsPredictPauli(
  shadows: PauliShadowsData,
  pauliOps: Uint8Array | readonly number[],
  numGroups = 8,
  loadOptions?: LoadOptions
): Promise<number> {
  assertPositiveInt('numQubits', shadows.numQubits);
  assertPositiveInt('numSnapshots', shadows.numSnapshots);
  assertNonNegativeInt('numGroups', numGroups);
  if (pauliOps.length !== shadows.numQubits) {
    throw new DomainError(
      `pauliOps length (${pauliOps.length}) != numQubits (${shadows.numQubits})`,
      -1
    );
  }
  assertMaxBytes('rawSamples', shadows.rawSamples.length, 1);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let samplesPtr = 0;
  let opsPtr = 0;
  try {
    samplesPtr = writeUint8Array(mod, shadows.rawSamples);
    opsPtr = writeUint8Array(mod, pauliOps);
    return mod._moonlab_shadows_predict_pauli(
      shadows.numQubits,
      samplesPtr,
      shadows.numSnapshots,
      numGroups,
      opsPtr
    );
  } finally {
    if (opsPtr) mod._free(opsPtr);
    if (samplesPtr) mod._free(samplesPtr);
  }
}

export async function gstReconstruct1q(
  uActual: Float64Array | readonly Complex[],
  uIdeal: Float64Array | readonly Complex[],
  depolNoise = 0.0,
  loadOptions?: LoadOptions
): Promise<{ ptm: Float64Array; processFidelity: number; diamondEst: number }> {
  assertComplexInputLength(uActual, 4);
  assertComplexInputLength(uIdeal, 4);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let actPtr = 0;
  let idPtr = 0;
  let outPtr = 0;
  try {
    actPtr = writeComplexInput(mod, uActual, 4);
    idPtr = writeComplexInput(mod, uIdeal, 4);
    outPtr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_gst_result());
    const rc = mod._moonlab_gst_reconstruct_1q(actPtr, idPtr, depolNoise, outPtr);
    if (rc !== 0) throw new DomainError(`moonlab_gst_reconstruct_1q failed (${rc})`, rc);
    return {
      ptm: readFloat64Array(mod, outPtr, 16),
      processFidelity: readF64(mod, outPtr + 128),
      diamondEst: readF64(mod, outPtr + 136),
    };
  } finally {
    if (outPtr) mod._free(outPtr);
    if (idPtr) mod._free(idPtr);
    if (actPtr) mod._free(actPtr);
  }
}

/* =========================================================================
 * D10: Quantum Networking, QKD, HEP & Quantum Biology
 * ========================================================================= */

export async function netRepeaterChain(
  totalDistanceKm: number,
  numSegments: number,
  fiberAttDbPerKm: number,
  initBellFidelity: number,
  useBbpsswPurification: boolean,
  sourceRateHz: number,
  loadOptions?: LoadOptions
): Promise<{
  rawLinkTransmittance: number;
  bbpsswPurifiedFidelity: number;
  bbpsswSuccessProb: number;
  endToEndFidelity: number;
  entanglementRateHz: number;
}> {
  assertPositiveInt('numSegments', numSegments);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_repeater_result());
  try {
    const rc = mod._moonlab_net_repeater_chain(
      totalDistanceKm,
      numSegments,
      fiberAttDbPerKm,
      initBellFidelity,
      useBbpsswPurification ? 1 : 0,
      sourceRateHz,
      ptr
    );
    if (rc !== 0) throw new DomainError(`moonlab_net_repeater_chain failed (${rc})`, rc);
    return {
      rawLinkTransmittance: readF64(mod, ptr),
      bbpsswPurifiedFidelity: readF64(mod, ptr + 8),
      bbpsswSuccessProb: readF64(mod, ptr + 16),
      endToEndFidelity: readF64(mod, ptr + 24),
      entanglementRateHz: readF64(mod, ptr + 32),
    };
  } finally {
    mod._free(ptr);
  }
}

export async function netQkdRates(
  distanceKm: number,
  fiberAttDbPerKm: number,
  qber: number,
  darkCountProb: number,
  loadOptions?: LoadOptions
): Promise<{
  distanceKm: number;
  transmittanceEta: number;
  plobRepeaterlessBound: number;
  bb84RateBitsPerPulse: number;
  tfQkdRateBitsPerPulse: number;
}> {
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_qkd_rates());
  try {
    const rc = mod._moonlab_net_qkd_rates(
      distanceKm,
      fiberAttDbPerKm,
      qber,
      darkCountProb,
      ptr
    );
    if (rc !== 0) throw new DomainError(`moonlab_net_qkd_rates failed (${rc})`, rc);
    return {
      distanceKm: readF64(mod, ptr),
      transmittanceEta: readF64(mod, ptr + 8),
      plobRepeaterlessBound: readF64(mod, ptr + 16),
      bb84RateBitsPerPulse: readF64(mod, ptr + 24),
      tfQkdRateBitsPerPulse: readF64(mod, ptr + 32),
    };
  } finally {
    mod._free(ptr);
  }
}

export async function hepNeutrinoOscillations(
  numNeutrinos: number,
  omegaVac: number,
  muCoupling: number,
  tEnd: number,
  steps: number,
  loadOptions?: LoadOptions
): Promise<{ numNeutrinos: number; electronSurvivalProb: number; flavorEntanglementS: number }> {
  assertPositiveInt('numNeutrinos', numNeutrinos);
  assertPositiveInt('steps', steps);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_neutrino_result());
  try {
    const rc = mod._moonlab_hep_neutrino_oscillations(
      numNeutrinos,
      omegaVac,
      muCoupling,
      tEnd,
      steps,
      ptr
    );
    if (rc !== 0) throw new DomainError(`moonlab_hep_neutrino_oscillations failed (${rc})`, rc);
    return {
      numNeutrinos: readU32(mod, ptr),
      electronSurvivalProb: readF64(mod, ptr + 8),
      flavorEntanglementS: readF64(mod, ptr + 16),
    };
  } finally {
    mod._free(ptr);
  }
}

export async function hepSykOtoc(
  numQubits: number,
  couplingJ: number,
  tEnd: number,
  steps: number,
  seed: bigint | number = BigInt(1),
  loadOptions?: LoadOptions
): Promise<{ otocT0: number; otocFinal: number; scramblingDrop: number }> {
  assertPositiveInt('numQubits', numQubits);
  assertPositiveInt('steps', steps);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_otoc_result());
  try {
    const rc = mod._moonlab_hep_syk_otoc(
      numQubits,
      couplingJ,
      tEnd,
      steps,
      BigInt(seed),
      ptr
    );
    if (rc !== 0) throw new DomainError(`moonlab_hep_syk_otoc failed (${rc})`, rc);
    return {
      otocT0: readF64(mod, ptr),
      otocFinal: readF64(mod, ptr + 8),
      scramblingDrop: readF64(mod, ptr + 16),
    };
  } finally {
    mod._free(ptr);
  }
}

export async function bioFmo7SiteTransfer(
  dephasingRateInvPs: number,
  sinkRateInvPs: number,
  tEndPs: number,
  steps: number,
  loadOptions?: LoadOptions
): Promise<{ site1FinalPop: number; site3TargetPop: number; trappedSinkEfficiency: number }> {
  assertPositiveInt('steps', steps);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_fmo_result());
  try {
    const rc = mod._moonlab_bio_fmo_7site_transfer(
      dephasingRateInvPs,
      sinkRateInvPs,
      tEndPs,
      steps,
      ptr
    );
    if (rc !== 0) throw new DomainError(`moonlab_bio_fmo_7site_transfer failed (${rc})`, rc);
    return {
      site1FinalPop: readF64(mod, ptr),
      site3TargetPop: readF64(mod, ptr + 8),
      trappedSinkEfficiency: readF64(mod, ptr + 16),
    };
  } finally {
    mod._free(ptr);
  }
}

export async function bioQuantumBattery(
  numCells: number,
  omega0: number,
  driveG: number,
  loadOptions?: LoadOptions
): Promise<{
  numCells: number;
  maxStoredEnergy: number;
  peakChargingPowerCollective: number;
  peakChargingPowerParallel: number;
  quantumPowerAdvantage: number;
}> {
  assertPositiveInt('numCells', numCells);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_battery_result());
  try {
    const rc = mod._moonlab_bio_quantum_battery(numCells, omega0, driveG, ptr);
    if (rc !== 0) throw new DomainError(`moonlab_bio_quantum_battery failed (${rc})`, rc);
    return {
      numCells: readU32(mod, ptr),
      maxStoredEnergy: readF64(mod, ptr + 8),
      peakChargingPowerCollective: readF64(mod, ptr + 16),
      peakChargingPowerParallel: readF64(mod, ptr + 24),
      quantumPowerAdvantage: readF64(mod, ptr + 32),
    };
  } finally {
    mod._free(ptr);
  }
}

/* =========================================================================
 * D11: Quantum AI & ML Substrate (`quantum_ml_substrate.h`)
 * ========================================================================= */

export enum TrainabilityStatus {
  OK = 0,
  WARNING_FLAT = 1,
  BARREN_PLATEAU = 2,
}

export async function mlQnnForwardBackwardBatch(options: {
  batchSize: number;
  numQubits: number;
  depth: number;
  inputs: Float64Array | readonly number[];
  params: Float64Array | readonly number[];
  gradOut?: Float64Array | readonly number[];
  loadOptions?: LoadOptions;
}): Promise<{
  expectations: Float64Array;
  gradInputs?: Float64Array;
  gradParams?: Float64Array;
}> {
  const { batchSize, numQubits, depth } = options;
  assertPositiveInt('batchSize', batchSize);
  assertPositiveInt('numQubits', numQubits);
  assertPositiveInt('depth', depth);
  const expectedInputs = batchSize * numQubits;
  const expectedParams = depth * numQubits * 2;
  const expBytes = assertMaxBytes('expectations', expectedInputs, 8);
  const paramBytes = assertMaxBytes('params', expectedParams, 8);
  if (options.inputs.length !== expectedInputs) {
    throw new DomainError(
      `inputs length (${options.inputs.length}) must equal batchSize * numQubits (${expectedInputs})`,
      -1
    );
  }
  if (options.params.length !== expectedParams) {
    throw new DomainError(
      `params length (${options.params.length}) must equal depth * numQubits * 2 (${expectedParams})`,
      -1
    );
  }
  if (options.gradOut !== undefined && options.gradOut.length !== expectedInputs) {
    throw new DomainError(
      `gradOut length (${options.gradOut.length}) must equal batchSize * numQubits (${expectedInputs})`,
      -1
    );
  }
  const mod = (await getModule(options.loadOptions)) as WasmAnyModule;
  let inPtr = 0;
  let pPtr = 0;
  let gOutPtr = 0;
  let expPtr = 0;
  let gInPtr = 0;
  let gParamPtr = 0;
  try {
    inPtr = writeFloat64Array(mod, options.inputs);
    pPtr = writeFloat64Array(mod, options.params);
    gOutPtr = options.gradOut ? writeFloat64Array(mod, options.gradOut) : 0;
    expPtr = mallocOrThrow(mod, expBytes);
    gInPtr = options.gradOut ? mallocOrThrow(mod, expBytes) : 0;
    gParamPtr = options.gradOut ? mallocOrThrow(mod, paramBytes) : 0;
    const rc = mod._moonlab_ml_qnn_forward_backward_batch(
      batchSize,
      numQubits,
      depth,
      inPtr,
      pPtr,
      gOutPtr,
      expPtr,
      gInPtr,
      gParamPtr
    );
    if (rc !== 0) {
      throw new DomainError(`moonlab_ml_qnn_forward_backward_batch failed (${rc})`, rc);
    }
    return {
      expectations: readFloat64Array(mod, expPtr, expectedInputs),
      gradInputs: gInPtr ? readFloat64Array(mod, gInPtr, expectedInputs) : undefined,
      gradParams: gParamPtr ? readFloat64Array(mod, gParamPtr, expectedParams) : undefined,
    };
  } finally {
    if (gParamPtr) mod._free(gParamPtr);
    if (gInPtr) mod._free(gInPtr);
    if (expPtr) mod._free(expPtr);
    if (gOutPtr) mod._free(gOutPtr);
    if (pPtr) mod._free(pPtr);
    if (inPtr) mod._free(inPtr);
  }
}

export async function mlQnnHvp(
  numQubits: number,
  depth: number,
  input: Float64Array | readonly number[],
  params: Float64Array | readonly number[],
  vecV: Float64Array | readonly number[],
  loadOptions?: LoadOptions
): Promise<Float64Array> {
  assertPositiveInt('numQubits', numQubits);
  assertPositiveInt('depth', depth);
  const nParams = depth * numQubits * 2;
  assertMaxBytes('input', numQubits, 8);
  const outBytes = assertMaxBytes('hvpOut', nParams, 8);
  if (input.length !== numQubits) {
    throw new DomainError(
      `input length (${input.length}) must equal numQubits (${numQubits})`,
      -1
    );
  }
  if (params.length !== nParams) {
    throw new DomainError(
      `params length (${params.length}) must equal depth * numQubits * 2 (${nParams})`,
      -1
    );
  }
  if (vecV.length !== nParams) {
    throw new DomainError(
      `vecV length (${vecV.length}) must equal depth * numQubits * 2 (${nParams})`,
      -1
    );
  }
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let inPtr = 0;
  let pPtr = 0;
  let vPtr = 0;
  let outPtr = 0;
  try {
    inPtr = writeFloat64Array(mod, input);
    pPtr = writeFloat64Array(mod, params);
    vPtr = writeFloat64Array(mod, vecV);
    outPtr = mallocOrThrow(mod, outBytes);
    const rc = mod._moonlab_ml_qnn_hvp(numQubits, depth, inPtr, pPtr, vPtr, outPtr);
    if (rc !== 0) throw new DomainError(`moonlab_ml_qnn_hvp failed (${rc})`, rc);
    return readFloat64Array(mod, outPtr, nParams);
  } finally {
    if (outPtr) mod._free(outPtr);
    if (vPtr) mod._free(vPtr);
    if (pPtr) mod._free(pPtr);
    if (inPtr) mod._free(inPtr);
  }
}

export async function mlTtLoraCompress(
  dOut: number,
  dIn: number,
  rank: number,
  wDense: Float64Array | readonly number[],
  loadOptions?: LoadOptions
): Promise<{ A: Float64Array; B: Float64Array; relFrobErr: number }> {
  assertPositiveInt('dOut', dOut);
  assertPositiveInt('dIn', dIn);
  assertPositiveInt('rank', rank);
  const effRank = Math.min(rank, dOut, dIn);
  const wLen = dOut * dIn;
  assertMaxBytes('wDense', wLen, 8);
  const aBytes = assertMaxBytes('A', dOut * effRank, 8);
  const bBytes = assertMaxBytes('B', effRank * dIn, 8);
  if (wDense.length !== wLen) {
    throw new DomainError(
      `wDense length (${wDense.length}) must equal dOut * dIn (${wLen})`,
      -1
    );
  }
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let wPtr = 0;
  let aPtr = 0;
  let bPtr = 0;
  let errPtr = 0;
  try {
    wPtr = writeFloat64Array(mod, wDense);
    aPtr = mallocOrThrow(mod, aBytes);
    bPtr = mallocOrThrow(mod, bBytes);
    errPtr = mallocOrThrow(mod, 8);
    const rc = mod._moonlab_ml_tt_lora_compress(dOut, dIn, effRank, wPtr, aPtr, bPtr, errPtr);
    if (rc !== 0) throw new DomainError(`moonlab_ml_tt_lora_compress failed (${rc})`, rc);
    return {
      A: readFloat64Array(mod, aPtr, dOut * effRank),
      B: readFloat64Array(mod, bPtr, effRank * dIn),
      relFrobErr: readF64(mod, errPtr),
    };
  } finally {
    if (errPtr) mod._free(errPtr);
    if (bPtr) mod._free(bPtr);
    if (aPtr) mod._free(aPtr);
    if (wPtr) mod._free(wPtr);
  }
}

export async function mlTtLoraForwardBackward(options: {
  batchSize: number;
  dOut: number;
  dIn: number;
  rank: number;
  x: Float64Array | readonly number[];
  A: Float64Array | readonly number[];
  B: Float64Array | readonly number[];
  gradY?: Float64Array | readonly number[];
  loadOptions?: LoadOptions;
}): Promise<{
  y: Float64Array;
  gradX?: Float64Array;
  gradA?: Float64Array;
  gradB?: Float64Array;
}> {
  const { batchSize, dOut, dIn, rank } = options;
  assertPositiveInt('batchSize', batchSize);
  assertPositiveInt('dOut', dOut);
  assertPositiveInt('dIn', dIn);
  assertPositiveInt('rank', rank);
  const xLen = batchSize * dIn;
  const aLen = dOut * rank;
  const bLen = rank * dIn;
  const yLen = batchSize * dOut;
  const gxBytes = assertMaxBytes('x', xLen, 8);
  const gaBytes = assertMaxBytes('A', aLen, 8);
  const gbBytes = assertMaxBytes('B', bLen, 8);
  const yBytes = assertMaxBytes('y', yLen, 8);
  if (options.x.length !== xLen) {
    throw new DomainError(
      `x length (${options.x.length}) must equal batchSize * dIn (${xLen})`,
      -1
    );
  }
  if (options.A.length !== aLen) {
    throw new DomainError(
      `A length (${options.A.length}) must equal dOut * rank (${aLen})`,
      -1
    );
  }
  if (options.B.length !== bLen) {
    throw new DomainError(
      `B length (${options.B.length}) must equal rank * dIn (${bLen})`,
      -1
    );
  }
  if (options.gradY !== undefined && options.gradY.length !== yLen) {
    throw new DomainError(
      `gradY length (${options.gradY.length}) must equal batchSize * dOut (${yLen})`,
      -1
    );
  }
  const mod = (await getModule(options.loadOptions)) as WasmAnyModule;
  let xPtr = 0;
  let aPtr = 0;
  let bPtr = 0;
  let gyPtr = 0;
  let yPtr = 0;
  let gxPtr = 0;
  let gaPtr = 0;
  let gbPtr = 0;
  try {
    xPtr = writeFloat64Array(mod, options.x);
    aPtr = writeFloat64Array(mod, options.A);
    bPtr = writeFloat64Array(mod, options.B);
    gyPtr = options.gradY ? writeFloat64Array(mod, options.gradY) : 0;
    yPtr = mallocOrThrow(mod, yBytes);
    gxPtr = options.gradY ? mallocOrThrow(mod, gxBytes) : 0;
    gaPtr = options.gradY ? mallocOrThrow(mod, gaBytes) : 0;
    gbPtr = options.gradY ? mallocOrThrow(mod, gbBytes) : 0;
    const rc = mod._moonlab_ml_tt_lora_forward_backward(
      batchSize,
      dOut,
      dIn,
      rank,
      xPtr,
      aPtr,
      bPtr,
      gyPtr,
      yPtr,
      gxPtr,
      gaPtr,
      gbPtr
    );
    if (rc !== 0) {
      throw new DomainError(`moonlab_ml_tt_lora_forward_backward failed (${rc})`, rc);
    }
    return {
      y: readFloat64Array(mod, yPtr, yLen),
      gradX: gxPtr ? readFloat64Array(mod, gxPtr, xLen) : undefined,
      gradA: gaPtr ? readFloat64Array(mod, gaPtr, aLen) : undefined,
      gradB: gbPtr ? readFloat64Array(mod, gbPtr, bLen) : undefined,
    };
  } finally {
    if (gbPtr) mod._free(gbPtr);
    if (gaPtr) mod._free(gaPtr);
    if (gxPtr) mod._free(gxPtr);
    if (yPtr) mod._free(yPtr);
    if (gyPtr) mod._free(gyPtr);
    if (bPtr) mod._free(bPtr);
    if (aPtr) mod._free(aPtr);
    if (xPtr) mod._free(xPtr);
  }
}

export class BornMachine {
  private ptr: number;
  private mod: WasmAnyModule;
  private disposed = false;

  private constructor(ptr: number, mod: WasmAnyModule) {
    this.ptr = ptr;
    this.mod = mod;
    domainRegistry?.register(
      this,
      { ptr, freeFn: (p) => mod._moonlab_ml_born_free(p) },
      this
    );
  }

  static async create(
    numBits: number,
    bondDim: number,
    seed: bigint | number = BigInt(1),
    loadOptions?: LoadOptions
  ): Promise<BornMachine> {
    assertPositiveInt('numBits', numBits);
    assertPositiveInt('bondDim', bondDim);
    const mod = (await getModule(loadOptions)) as WasmAnyModule;
    const ptr = mod._moonlab_ml_born_create(numBits, bondDim, BigInt(seed));
    if (!ptr) throw new DomainError('moonlab_ml_born_create failed', -1);
    return new BornMachine(ptr, mod);
  }

  private ensureLive(): void {
    if (this.disposed || !this.ptr) {
      throw new DomainError('BornMachine has been disposed', -1);
    }
  }

  info(): { numBits: number; bondDim: number; logZ: number } {
    this.ensureLive();
    const buf = mallocOrThrow(this.mod, 16);
    try {
      this.mod._moonlab_wasm_born_info(this.ptr, buf, buf + 4, buf + 8);
      return {
        numBits: readU32(this.mod, buf),
        bondDim: readU32(this.mod, buf + 4),
        logZ: readF64(this.mod, buf + 8),
      };
    } finally {
      this.mod._free(buf);
    }
  }

  prob(bitstring: bigint | number): number {
    this.ensureLive();
    return this.mod._moonlab_ml_born_prob(this.ptr, BigInt(bitstring));
  }

  sample(numShots: number, seed: bigint | number = BigInt(1)): BigUint64Array {
    this.ensureLive();
    assertPositiveInt('numShots', numShots);
    const outBytes = assertMaxBytes('sample', numShots, 8);
    const outPtr = mallocOrThrow(this.mod, Math.max(8, outBytes));
    try {
      const rc = this.mod._moonlab_ml_born_sample(this.ptr, numShots, BigInt(seed), outPtr);
      if (rc !== 0) throw new DomainError(`moonlab_ml_born_sample failed (${rc})`, rc);
      return readBigUint64Array(this.mod, outPtr, numShots);
    } finally {
      this.mod._free(outPtr);
    }
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    domainRegistry?.unregister(this);
    if (this.ptr) {
      this.mod._moonlab_ml_born_free(this.ptr);
      this.ptr = 0;
    }
  }

  free(): void {
    this.dispose();
  }
}

export async function mlDiagnoseTrainability(
  numQubits: number,
  depth: number,
  numSamples: number,
  seed: bigint | number = BigInt(1),
  loadOptions?: LoadOptions
): Promise<{
  numQubits: number;
  depth: number;
  gradVarianceTheta0: number;
  gradNormMean: number;
  pqkFeatureVariance: number;
  estimatedQfiTrace: number;
  status: TrainabilityStatus;
}> {
  assertPositiveInt('numQubits', numQubits);
  assertPositiveInt('depth', depth);
  assertPositiveInt('numSamples', numSamples);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  const ptr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_trainability_report());
  try {
    const rc = mod._moonlab_ml_diagnose_trainability(
      numQubits,
      depth,
      numSamples,
      BigInt(seed),
      ptr
    );
    if (rc !== 0) throw new DomainError(`moonlab_ml_diagnose_trainability failed (${rc})`, rc);
    return {
      numQubits: readU32(mod, ptr),
      depth: readU32(mod, ptr + 4),
      gradVarianceTheta0: readF64(mod, ptr + 8),
      gradNormMean: readF64(mod, ptr + 16),
      pqkFeatureVariance: readF64(mod, ptr + 24),
      estimatedQfiTrace: readF64(mod, ptr + 32),
      status: readI32(mod, ptr + 40) as TrainabilityStatus,
    };
  } finally {
    mod._free(ptr);
  }
}

export async function mlProjectedQuantumKernel(
  nSamples: number,
  numQubits: number,
  depth: number,
  X: Float64Array | readonly number[],
  params: Float64Array | readonly number[],
  gamma: number,
  loadOptions?: LoadOptions
): Promise<Float64Array> {
  assertPositiveInt('nSamples', nSamples);
  assertPositiveInt('numQubits', numQubits);
  assertPositiveInt('depth', depth);
  if (!Number.isFinite(gamma) || gamma < 0) {
    throw new DomainError(`gamma (${gamma}) must be a non-negative finite number`, -1);
  }
  const expectedX = nSamples * numQubits;
  const expectedParams = depth * numQubits * 2;
  assertMaxBytes('X', expectedX, 8);
  assertMaxBytes('params', expectedParams, 8);
  const outBytes = assertMaxBytes('kernelMatrix', nSamples * nSamples, 8);
  if (X.length !== expectedX) {
    throw new DomainError(
      `X length (${X.length}) must equal nSamples * numQubits (${expectedX})`,
      -1
    );
  }
  if (params.length !== expectedParams) {
    throw new DomainError(
      `params length (${params.length}) must equal depth * numQubits * 2 (${expectedParams})`,
      -1
    );
  }
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let xPtr = 0;
  let pPtr = 0;
  let outPtr = 0;
  try {
    xPtr = writeFloat64Array(mod, X);
    pPtr = writeFloat64Array(mod, params);
    outPtr = mallocOrThrow(mod, outBytes);
    const rc = mod._moonlab_ml_projected_quantum_kernel(
      nSamples,
      numQubits,
      depth,
      xPtr,
      pPtr,
      gamma,
      outPtr
    );
    if (rc !== 0) {
      throw new DomainError(`moonlab_ml_projected_quantum_kernel failed (${rc})`, rc);
    }
    return readFloat64Array(mod, outPtr, nSamples * nSamples);
  } finally {
    if (outPtr) mod._free(outPtr);
    if (pPtr) mod._free(pPtr);
    if (xPtr) mod._free(xPtr);
  }
}

export async function mlEqnnForward(
  numQubits: number,
  depth: number,
  x: Float64Array | readonly number[],
  sharedW: Float64Array | readonly number[],
  loadOptions?: LoadOptions
): Promise<Float64Array> {
  assertPositiveInt('numQubits', numQubits);
  assertPositiveInt('depth', depth);
  const outBytes = assertMaxBytes('eqnnOut', numQubits, 8);
  assertMaxBytes('sharedW', depth * 2, 8);
  if (x.length !== numQubits) {
    throw new DomainError(
      `x length (${x.length}) must equal numQubits (${numQubits})`,
      -1
    );
  }
  if (sharedW.length !== depth * 2) {
    throw new DomainError(
      `sharedW length (${sharedW.length}) must equal depth * 2 (${depth * 2})`,
      -1
    );
  }
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let xPtr = 0;
  let wPtr = 0;
  let outPtr = 0;
  try {
    xPtr = writeFloat64Array(mod, x);
    wPtr = writeFloat64Array(mod, sharedW);
    outPtr = mallocOrThrow(mod, outBytes);
    const rc = mod._moonlab_ml_eqnn_forward(numQubits, depth, xPtr, wPtr, outPtr);
    if (rc !== 0) throw new DomainError(`moonlab_ml_eqnn_forward failed (${rc})`, rc);
    return readFloat64Array(mod, outPtr, numQubits);
  } finally {
    if (outPtr) mod._free(outPtr);
    if (wPtr) mod._free(wPtr);
    if (xPtr) mod._free(xPtr);
  }
}

export async function mlQrcFeatures(
  numQubits: number,
  timeSeries: Float64Array | readonly number[],
  couplingJ: number,
  seed: bigint | number = BigInt(1),
  loadOptions?: LoadOptions
): Promise<Float64Array> {
  assertPositiveInt('numQubits', numQubits);
  const seqLen = timeSeries.length;
  if (seqLen < 1) {
    throw new DomainError(
      `mlQrcFeatures requires non-empty timeSeries (got ${seqLen})`,
      -1
    );
  }
  assertMaxBytes('timeSeries', seqLen, 8);
  const outBytes = assertMaxBytes('qrcFeatures', seqLen * numQubits, 8);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let tsPtr = 0;
  let outPtr = 0;
  try {
    tsPtr = writeFloat64Array(mod, timeSeries);
    outPtr = mallocOrThrow(mod, Math.max(8, outBytes));
    const rc = mod._moonlab_ml_qrc_features(
      numQubits,
      seqLen,
      tsPtr,
      couplingJ,
      BigInt(seed),
      outPtr
    );
    if (rc !== 0) throw new DomainError(`moonlab_ml_qrc_features failed (${rc})`, rc);
    return readFloat64Array(mod, outPtr, seqLen * numQubits);
  } finally {
    if (outPtr) mod._free(outPtr);
    if (tsPtr) mod._free(tsPtr);
  }
}

export async function mlQbmFreeEnergy(
  numQubits: number,
  beta: number,
  fieldsZ: Float64Array | readonly number[],
  fieldsX: Float64Array | readonly number[],
  couplingsZz: Float64Array | readonly number[],
  loadOptions?: LoadOptions
): Promise<{ freeEnergy: number; zExpectations: Float64Array }> {
  assertPositiveInt('numQubits', numQubits);
  if (!Number.isFinite(beta) || beta <= 0) {
    throw new DomainError(`beta (${beta}) must be a positive finite number`, -1);
  }
  const zExpBytes = assertMaxBytes('zExpectations', numQubits, 8);
  assertMaxBytes('couplingsZz', numQubits * numQubits, 8);
  if (fieldsZ.length !== numQubits) {
    throw new DomainError(
      `fieldsZ length (${fieldsZ.length}) must equal numQubits (${numQubits})`,
      -1
    );
  }
  if (fieldsX.length !== numQubits) {
    throw new DomainError(
      `fieldsX length (${fieldsX.length}) must equal numQubits (${numQubits})`,
      -1
    );
  }
  if (couplingsZz.length !== numQubits * numQubits) {
    throw new DomainError(
      `couplingsZz length (${couplingsZz.length}) must equal numQubits^2 (${numQubits * numQubits})`,
      -1
    );
  }
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let fzPtr = 0;
  let fxPtr = 0;
  let zzPtr = 0;
  let fePtr = 0;
  let zExpPtr = 0;
  try {
    fzPtr = writeFloat64Array(mod, fieldsZ);
    fxPtr = writeFloat64Array(mod, fieldsX);
    zzPtr = writeFloat64Array(mod, couplingsZz);
    fePtr = mallocOrThrow(mod, 8);
    zExpPtr = mallocOrThrow(mod, zExpBytes);
    const rc = mod._moonlab_ml_qbm_free_energy(
      numQubits,
      beta,
      fzPtr,
      fxPtr,
      zzPtr,
      fePtr,
      zExpPtr
    );
    if (rc !== 0) throw new DomainError(`moonlab_ml_qbm_free_energy failed (${rc})`, rc);
    return {
      freeEnergy: readF64(mod, fePtr),
      zExpectations: readFloat64Array(mod, zExpPtr, numQubits),
    };
  } finally {
    if (zExpPtr) mod._free(zExpPtr);
    if (fePtr) mod._free(fePtr);
    if (zzPtr) mod._free(zzPtr);
    if (fxPtr) mod._free(fxPtr);
    if (fzPtr) mod._free(fzPtr);
  }
}

/* =========================================================================
 * Extra Native Benchmarks (Shor-ECDLP, Quantum Volume, NIST SP 800-22)
 * ========================================================================= */

export async function shorEcdlpEstimate(
  curve: 'secp256k1' | 'p256' | 'curve25519',
  loadOptions?: LoadOptions
): Promise<{
  logicalQubits: number;
  toffoliCount: bigint;
  cnotCount: bigint;
  tCount: bigint;
  measurementCount: bigint;
  circuitDepthToffolis: number;
  successProbability: number;
}> {
  if (curve !== 'secp256k1' && curve !== 'p256' && curve !== 'curve25519') {
    throw new DomainError(`Unsupported ECDLP curve: ${String(curve)}`, -1);
  }
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let pPtr = 0;
  let outPtr = 0;
  try {
    pPtr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_shor_ecdlp_params());
    outPtr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_shor_ecdlp_resources());
    if (curve === 'secp256k1') mod._shor_ecdlp_params_secp256k1(pPtr);
    else if (curve === 'p256') mod._shor_ecdlp_params_p256(pPtr);
    else mod._shor_ecdlp_params_curve25519(pPtr);
    const rc = mod._shor_ecdlp_estimate(pPtr, outPtr);
    if (rc !== 0) throw new DomainError(`shor_ecdlp_estimate failed (${rc})`, rc);
    const view = dv(mod);
    return {
      logicalQubits: readU32(mod, outPtr),
      toffoliCount: view.getBigUint64(outPtr + 8, true),
      cnotCount: view.getBigUint64(outPtr + 16, true),
      tCount: view.getBigUint64(outPtr + 24, true),
      measurementCount: view.getBigUint64(outPtr + 32, true),
      circuitDepthToffolis: view.getFloat64(outPtr + 40, true),
      successProbability: view.getFloat64(outPtr + 48, true),
    };
  } finally {
    if (outPtr) mod._free(outPtr);
    if (pPtr) mod._free(pPtr);
  }
}

export async function quantumVolumeRun(
  width: number,
  numTrials: number,
  seed: bigint | number = BigInt(1),
  loadOptions?: LoadOptions
): Promise<{
  width: number;
  numTrials: number;
  meanHop: number;
  stddevHop: number;
  lowerCi97p5: number;
  passed: boolean;
}> {
  assertPositiveInt('width', width);
  assertPositiveInt('numTrials', numTrials);
  const mod = (await getModule(loadOptions)) as WasmAnyModule;
  let outPtr = 0;
  try {
    outPtr = mallocOrThrow(mod, mod._moonlab_wasm_sizeof_qv_result());
    const rc = mod._quantum_volume_run(width, numTrials, BigInt(seed), outPtr);
    if (rc !== 0) throw new DomainError(`quantum_volume_run failed (${rc})`, rc);
    return {
      width: readU32(mod, outPtr),
      numTrials: readU32(mod, outPtr + 4),
      meanHop: readF64(mod, outPtr + 8),
      stddevHop: readF64(mod, outPtr + 16),
      lowerCi97p5: readF64(mod, outPtr + 24),
      passed: readI32(mod, outPtr + 32) !== 0,
    };
  } finally {
    if (outPtr) mod._free(outPtr);
  }
}
