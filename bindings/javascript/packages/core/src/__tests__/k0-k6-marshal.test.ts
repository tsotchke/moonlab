import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  BITVEC_BYTES,
  NonDenseError,
  NonDenseState,
  StateRep,
  bitvecFromBigInt,
  bitvecToBigInt,
} from '../nondense';
import {
  PAULI_STR_BYTES,
  PauliSparseError,
  PauliStr,
  SparsePauliOp,
  eriDoubleFactorize,
  eriThcCompress,
  pecDecomposeDepolarizing1q,
  pecDecomposeDepolarizing2q,
} from '../pauli-sparse';
import { mallocOrThrow, type WasmAnyModule } from '../_wasm-helpers';
import {
  OpenSystemsError,
  grapeEvalGrad,
  grapeOptimize,
  heomEvolve,
  krotovOptimize,
  lindbladEvolve,
  mcwfEvolve,
  qfiDensityMatrix,
  tempoSpinBoson,
} from '../open-systems';
import {
  BornMachine,
  DomainError,
  mlDiagnoseTrainability,
  mlEqnnForward,
  mlProjectedQuantumKernel,
  mlQbmFreeEnergy,
  mlQnnForwardBackwardBatch,
  mlQnnHvp,
  mlQrcFeatures,
  mlTtLoraCompress,
  mlTtLoraForwardBackward,
  photonicPermanentRyser,
  qsvtApplyHermitian,
  shorEcdlpEstimate,
} from '../domains';
import { PqcError, MldsaLevel, mldsaKeygen, mldsaSign } from '../pqc-suite';
import { QuantumState } from '../quantum-state';
import { resetModule } from '../wasm-loader';

describe('K0-K6 marshaling, bitvec/PauliStr algebra & security zeroing', () => {
  afterEach(() => {
    resetModule();
  });

  it('round-trips 1024-bit BigInts through moonlab_bitvec_t encoding', () => {
    const bit999 = BigInt(1) << BigInt(999);
    const bit0 = BigInt(1);
    const val = bit999 | (BigInt('0xdeadbeefcafebabe') << BigInt(128)) | bit0;
    const encoded = bitvecFromBigInt(val);
    expect(encoded.length).toBe(BITVEC_BYTES);
    expect(bitvecToBigInt(encoded)).toBe(val);
    expect(() => bitvecFromBigInt(BigInt(-1))).toThrow(NonDenseError);
  });

  it('encodes 1024-qubit PauliStr symplectic words and checks commutation', () => {
    const x900 = PauliStr.fromMap({ 0: SparsePauliOp.X, 900: SparsePauliOp.Y });
    const z900 = PauliStr.fromMap({ 900: SparsePauliOp.Z });
    const x0z1 = PauliStr.fromMap({ 0: SparsePauliOp.X, 1: SparsePauliOp.Z });

    expect(x900.get(0)).toBe(SparsePauliOp.X);
    expect(x900.get(900)).toBe(SparsePauliOp.Y);
    expect(x900.weight()).toBe(2);
    expect(x900.isDiagonal()).toBe(false);
    expect(z900.isDiagonal()).toBe(true);
    expect(x900.commutes(z900)).toBe(false);
    expect(x900.commutes(x0z1)).toBe(true);

    const bytes = x900.toBytes();
    expect(bytes.length).toBe(PAULI_STR_BYTES);
    const decoded = PauliStr.fromBytes(bytes);
    expect(decoded.get(900)).toBe(SparsePauliOp.Y);
    expect(() => PauliStr.identity().set(1024, SparsePauliOp.X)).toThrow(PauliSparseError);
  });

  it('enforces post-dispose guards and zeroes secret key buffers in WASM heap', async () => {
    const buf = new ArrayBuffer(131072);
    const heapU8 = new Uint8Array(buf);
    let bump = 1024;
    const allocatedRanges: Array<{ ptr: number; size: number }> = [];
    const freeSpy = vi.fn();
    const ndFreeSpy = vi.fn();

    const g = globalThis as Record<string, unknown>;
    g.__moonlabModuleInstance = {
      HEAP8: new Int8Array(buf),
      HEAPU8: heapU8,
      HEAPU32: new Uint32Array(buf),
      HEAPF64: new Float64Array(buf),
      _malloc(size: number) {
        const ptr = bump;
        bump = (bump + size + 15) & ~15;
        allocatedRanges.push({ ptr, size });
        return ptr;
      },
      _free: freeSpy,
      _moonlab_nd_state_create: () => 4096,
      _moonlab_nd_state_free: ndFreeSpy,
      _moonlab_nd_apply_h: () => 0,
      _moonlab_wasm_sizeof_mldsa_pk: () => 64,
      _moonlab_wasm_sizeof_mldsa_sk: () => 128,
      _moonlab_wasm_sizeof_mldsa_sig: () => 96,
      _moonlab_mldsa_keygen(
        _level: number,
        _seedPtr: number,
        pkPtr: number,
        skPtr: number
      ) {
        heapU8.fill(0xaa, pkPtr, pkPtr + 64);
        heapU8.fill(0x55, skPtr, skPtr + 128);
        return 0;
      },
      _moonlab_mldsa_sign(_skPtr: number, _msgPtr: number, _len: number, sigPtr: number) {
        heapU8.fill(0x33, sigPtr, sigPtr + 96);
        return 0;
      },
    };

    const nd = await NonDenseState.create(10, StateRep.SPARSE);
    nd.dispose();
    expect(ndFreeSpy).toHaveBeenCalledWith(4096);
    expect(() => nd.applyH(0)).toThrow(NonDenseError);

    const kp = await mldsaKeygen(MldsaLevel.MLDSA_44, new Uint8Array(32).fill(7));
    expect(kp.publicKey.length).toBe(64);
    expect(kp.secretKey.length).toBe(128);
    expect(kp.secretKey[0]).toBe(0x55);

    // The WASM heap region that held skPtr must have been zeroed before _free
    const skRange = allocatedRanges.find((r) => r.size === 128)!;
    expect(Array.from(heapU8.subarray(skRange.ptr, skRange.ptr + 128)).every((b) => b === 0)).toBe(
      true
    );

    const sig = await mldsaSign(kp.secretKey, 'test-msg');
    expect(sig.length).toBe(96);
    await expect(mldsaKeygen(MldsaLevel.MLDSA_44, new Uint8Array(16))).rejects.toThrow(PqcError);
  });

  it('marshals eriDoubleFactorize, eriThcCompress, pecDecomposeDepolarizing1q, and pecDecomposeDepolarizing2q via readFloat64Array', async () => {
    const buf = new ArrayBuffer(131072);
    const heapU8 = new Uint8Array(buf);
    const view = new DataView(buf);
    let bump = 1024;
    const alloc = (size: number) => {
      const ptr = bump;
      bump = (bump + Math.max(8, size) + 15) & ~15;
      return ptr;
    };

    const g = globalThis as Record<string, unknown>;
    g.__moonlabModuleInstance = {
      HEAP8: new Int8Array(buf),
      HEAPU8: heapU8,
      HEAPU32: new Uint32Array(buf),
      HEAPF64: new Float64Array(buf),
      _malloc: alloc,
      _free: () => {},
      _moonlab_wasm_sizeof_eri_df: () => 32,
      _moonlab_eri_double_factorize: (_nOrb: number, _eriPtr: number, _tol: number, _dfPtr: number) =>
        0,
      _moonlab_wasm_eri_df_read(
        _dfPtr: number,
        nOrbPtr: number,
        rankLPtr: number,
        eigPtrOut: number,
        facPtrOut: number,
        innerRankPtr: number,
        frobErrPtr: number
      ) {
        const eigPtr = alloc(2 * 8);
        view.setFloat64(eigPtr, 1.25, true);
        view.setFloat64(eigPtr + 8, -0.5, true);
        const facPtr = alloc(2 * 2 * 2 * 8);
        for (let i = 0; i < 8; i++) view.setFloat64(facPtr + i * 8, (i + 1) * 0.1, true);
        view.setUint32(nOrbPtr, 2, true);
        view.setUint32(rankLPtr, 2, true);
        view.setUint32(eigPtrOut, eigPtr, true);
        view.setUint32(facPtrOut, facPtr, true);
        view.setUint32(innerRankPtr, 3, true);
        view.setFloat64(frobErrPtr, 1e-11, true);
      },
      _moonlab_eri_df_free: () => {},
      _moonlab_wasm_sizeof_eri_thc: () => 32,
      _moonlab_eri_thc_compress: (_nOrb: number, _eriPtr: number, _rank: number, _thcPtr: number) =>
        0,
      _moonlab_wasm_eri_thc_read(
        _thcPtr: number,
        nOrbPtr: number,
        rankMPtr: number,
        xPtrOut: number,
        zPtrOut: number,
        frobErrPtr: number
      ) {
        const xPtr = alloc(2 * 3 * 8);
        for (let i = 0; i < 6; i++) view.setFloat64(xPtr + i * 8, 0.25 * (i + 1), true);
        const zPtr = alloc(3 * 3 * 8);
        for (let i = 0; i < 9; i++) view.setFloat64(zPtr + i * 8, 0.5 * (i + 1), true);
        view.setUint32(nOrbPtr, 2, true);
        view.setUint32(rankMPtr, 3, true);
        view.setUint32(xPtrOut, xPtr, true);
        view.setUint32(zPtrOut, zPtr, true);
        view.setFloat64(frobErrPtr, 2.5e-7, true);
      },
      _moonlab_eri_thc_free: () => {},
      _moonlab_wasm_sizeof_pec_1q_qpd: () => 96,
      _moonlab_pec_decompose_depolarizing_1q(_p: number, ptr: number) {
        const eta = [1.02, -0.005, -0.005, -0.005];
        const probs = [0.98, 0.006, 0.007, 0.007];
        const signs = [1, -1, -1, -1];
        for (let i = 0; i < 4; i++) {
          view.setFloat64(ptr + i * 8, eta[i], true);
          view.setFloat64(ptr + 32 + i * 8, probs[i], true);
          view.setInt32(ptr + 64 + i * 4, signs[i], true);
        }
        view.setFloat64(ptr + 80, 1.035, true);
        return 0;
      },
      _moonlab_pec_decompose_depolarizing_2q(_p: number, etaPtr: number, gamPtr: number) {
        for (let i = 0; i < 16; i++) view.setFloat64(etaPtr + i * 8, i === 0 ? 1.04 : -0.002, true);
        view.setFloat64(gamPtr, 1.07, true);
        return 0;
      },
    };

    const df = await eriDoubleFactorize(2, new Float64Array(16).fill(0.5), 1e-8);
    expect(df.nOrb).toBe(2);
    expect(df.rankL).toBe(2);
    expect(df.totalInnerRank).toBe(3);
    expect(df.frobeniusError).toBeCloseTo(1e-11, 14);
    expect(Array.from(df.eigenvalues)).toEqual([1.25, -0.5]);
    expect(df.factors.length).toBe(8);
    expect(df.factors[7]).toBeCloseTo(0.8, 12);

    const thc = await eriThcCompress(2, new Float64Array(16).fill(0.25), 3);
    expect(thc.nOrb).toBe(2);
    expect(thc.rankM).toBe(3);
    expect(thc.X.length).toBe(6);
    expect(thc.Z.length).toBe(9);
    expect(thc.X[5]).toBeCloseTo(1.5, 12);
    expect(thc.Z[8]).toBeCloseTo(4.5, 12);
    expect(thc.frobeniusError).toBeCloseTo(2.5e-7, 12);

    const pec1 = await pecDecomposeDepolarizing1q(0.02);
    expect(Array.from(pec1.eta)).toEqual([1.02, -0.005, -0.005, -0.005]);
    expect(Array.from(pec1.probs)).toEqual([0.98, 0.006, 0.007, 0.007]);
    expect(Array.from(pec1.signs)).toEqual([1, -1, -1, -1]);
    expect(pec1.gamma).toBeCloseTo(1.035, 12);

    const pec2 = await pecDecomposeDepolarizing2q(0.02);
    expect(pec2.eta.length).toBe(16);
    expect(pec2.eta[0]).toBeCloseTo(1.04, 12);
    expect(pec2.eta[15]).toBeCloseTo(-0.002, 12);
    expect(pec2.gamma).toBeCloseTo(1.07, 12);
  });

  it('preserves C default renormalizeAfterPrune=false on partial NonDenseConfig and honors explicit overrides', async () => {
    const buf = new ArrayBuffer(16384);
    let bump = 256;
    const initSpy = vi.fn();

    const g = globalThis as Record<string, unknown>;
    g.__moonlabModuleInstance = {
      HEAP8: new Int8Array(buf),
      HEAPU8: new Uint8Array(buf),
      HEAPU32: new Uint32Array(buf),
      HEAPF64: new Float64Array(buf),
      _malloc(size: number) {
        const ptr = bump;
        bump = (bump + size + 15) & ~15;
        return ptr;
      },
      _free: () => {},
      _moonlab_wasm_sizeof_nd_config: () => 64,
      _moonlab_wasm_nd_config_init: initSpy,
      _moonlab_nd_state_create: () => 4096,
      _moonlab_nd_state_free: () => {},
    };

    const ndDefault = await NonDenseState.create(8, StateRep.SPARSE, { maxNnz: 100 });
    ndDefault.dispose();
    expect(initSpy).toHaveBeenCalledTimes(1);
    const defaultArgs = initSpy.mock.calls[0];
    expect(defaultArgs[2]).toBe(100);
    expect(defaultArgs[3]).toBe(0); // renorm === 0 (false default matching adaptive_router.c:33)
    expect(defaultArgs[4]).toBe(1); // defer === 1 (true default matching adaptive_router.c:34)

    const ndOverride = await NonDenseState.create(8, StateRep.SPARSE, {
      renormalizeAfterPrune: true,
      enableDeferredGates: false,
    });
    ndOverride.dispose();
    expect(initSpy).toHaveBeenCalledTimes(2);
    const overrideArgs = initSpy.mock.calls[1];
    expect(overrideArgs[3]).toBe(1); // renorm === 1
    expect(overrideArgs[4]).toBe(0); // defer === 0
  });

  it('rejects undersized/mismatched D11, krotovOptimize, and ERI arrays before calling _malloc', async () => {
    const buf = new ArrayBuffer(16384);
    const mallocSpy = vi.fn(() => 1024);
    const g = globalThis as Record<string, unknown>;
    g.__moonlabModuleInstance = {
      HEAP8: new Int8Array(buf),
      HEAPU8: new Uint8Array(buf),
      HEAPU32: new Uint32Array(buf),
      HEAPF64: new Float64Array(buf),
      _malloc: mallocSpy,
      _free: () => {},
    };

    await expect(
      mlQnnForwardBackwardBatch({
        batchSize: 2,
        numQubits: 2,
        depth: 1,
        inputs: new Float64Array(3),
        params: new Float64Array(4),
      })
    ).rejects.toThrow(DomainError);
    await expect(
      mlQnnForwardBackwardBatch({
        batchSize: 2,
        numQubits: 2,
        depth: 1,
        inputs: new Float64Array(4),
        params: new Float64Array(2),
      })
    ).rejects.toThrow(DomainError);
    await expect(
      mlQnnForwardBackwardBatch({
        batchSize: 2,
        numQubits: 2,
        depth: 1,
        inputs: new Float64Array(4),
        params: new Float64Array(4),
        gradOut: new Float64Array(3),
      })
    ).rejects.toThrow(DomainError);

    await expect(
      mlQnnHvp(2, 1, [0.1], new Float64Array(4), new Float64Array(4))
    ).rejects.toThrow(DomainError);
    await expect(
      mlQnnHvp(2, 1, [0.1, 0.2], new Float64Array(3), new Float64Array(4))
    ).rejects.toThrow(DomainError);
    await expect(
      mlQnnHvp(2, 1, [0.1, 0.2], new Float64Array(4), new Float64Array(3))
    ).rejects.toThrow(DomainError);

    await expect(mlTtLoraCompress(2, 3, 2, new Float64Array(5))).rejects.toThrow(DomainError);

    await expect(
      mlTtLoraForwardBackward({
        batchSize: 1,
        dOut: 2,
        dIn: 3,
        rank: 2,
        x: [1, 2],
        A: new Float64Array(4),
        B: new Float64Array(6),
      })
    ).rejects.toThrow(DomainError);
    await expect(
      mlTtLoraForwardBackward({
        batchSize: 1,
        dOut: 2,
        dIn: 3,
        rank: 2,
        x: [1, 2, 3],
        A: new Float64Array(3),
        B: new Float64Array(6),
      })
    ).rejects.toThrow(DomainError);
    await expect(
      mlTtLoraForwardBackward({
        batchSize: 1,
        dOut: 2,
        dIn: 3,
        rank: 2,
        x: [1, 2, 3],
        A: new Float64Array(4),
        B: new Float64Array(5),
      })
    ).rejects.toThrow(DomainError);
    await expect(
      mlTtLoraForwardBackward({
        batchSize: 1,
        dOut: 2,
        dIn: 3,
        rank: 2,
        x: [1, 2, 3],
        A: new Float64Array(4),
        B: new Float64Array(6),
        gradY: [1],
      })
    ).rejects.toThrow(DomainError);

    await expect(
      mlProjectedQuantumKernel(2, 2, 1, new Float64Array(3), new Float64Array(4), 1.0)
    ).rejects.toThrow(DomainError);
    await expect(
      mlProjectedQuantumKernel(2, 2, 1, new Float64Array(4), new Float64Array(3), 1.0)
    ).rejects.toThrow(DomainError);

    await expect(mlEqnnForward(2, 1, [0.1], [0.2, 0.4])).rejects.toThrow(DomainError);
    await expect(mlEqnnForward(2, 1, [0.1, 0.2], [0.2])).rejects.toThrow(DomainError);

    await expect(mlQrcFeatures(2, [], 0.8)).rejects.toThrow(DomainError);
    await expect(mlQrcFeatures(0, [0.1, 0.2], 0.8)).rejects.toThrow(DomainError);

    await expect(
      mlQbmFreeEnergy(2, 1.0, [0.5], [0.2, 0.2], [0, 0.3, 0.3, 0])
    ).rejects.toThrow(DomainError);
    await expect(
      mlQbmFreeEnergy(2, 1.0, [0.5, -0.5], [0.2], [0, 0.3, 0.3, 0])
    ).rejects.toThrow(DomainError);
    await expect(
      mlQbmFreeEnergy(2, 1.0, [0.5, -0.5], [0.2, 0.2], [0, 0.3, 0.3])
    ).rejects.toThrow(DomainError);

    await expect(
      krotovOptimize({
        dim: 2,
        hDrift: new Float64Array(8),
        hControls: [new Float64Array(8)],
        psiInit: new Float64Array(4),
        psiTarget: new Float64Array(4),
        nSlices: 5,
        dt: 0.1,
        maxIters: 10,
        lambdaA: 1.0,
        initialControls: new Float64Array(4),
      })
    ).rejects.toThrow(OpenSystemsError);

    await expect(eriDoubleFactorize(2, new Float64Array(15))).rejects.toThrow(PauliSparseError);
    await expect(eriThcCompress(2, new Float64Array(15), 2)).rejects.toThrow(PauliSparseError);

    expect(mallocSpy).not.toHaveBeenCalled();
  });

  it('rejects negative, zero, fractional, and non-finite dimension scalars in D11 and open-systems before _malloc', async () => {
    const buf = new ArrayBuffer(16384);
    const mallocSpy = vi.fn(() => 1024);
    const g = globalThis as Record<string, unknown>;
    g.__moonlabModuleInstance = {
      HEAP8: new Int8Array(buf),
      HEAPU8: new Uint8Array(buf),
      HEAPU32: new Uint32Array(buf),
      HEAPF64: new Float64Array(buf),
      _malloc: mallocSpy,
      _free: () => {},
    };

    // mlTtLoraCompress: negative rank, negative pair (-2,-2), fractional rank/dims
    await expect(mlTtLoraCompress(2, 2, -1, [1, 2, 3, 4])).rejects.toThrow(DomainError);
    await expect(mlTtLoraCompress(-2, -2, 2, [1, 2, 3, 4])).rejects.toThrow(DomainError);
    await expect(mlTtLoraCompress(2, 2, 1.5, [1, 2, 3, 4])).rejects.toThrow(DomainError);
    await expect(mlTtLoraCompress(1.5, 2, 1, [1, 2, 3])).rejects.toThrow(DomainError);
    await expect(mlTtLoraCompress(2, 2, NaN, [1, 2, 3, 4])).rejects.toThrow(DomainError);
    await expect(mlTtLoraCompress(2, 2, 0, [1, 2, 3, 4])).rejects.toThrow(DomainError);

    // mlTtLoraForwardBackward: negative pairs (-2) and fractional dimensions
    await expect(
      mlTtLoraForwardBackward({
        batchSize: -2,
        dOut: -2,
        dIn: -2,
        rank: -2,
        x: [1, 2, 3, 4],
        A: [1, 2, 3, 4],
        B: [1, 2, 3, 4],
      })
    ).rejects.toThrow(DomainError);
    await expect(
      mlTtLoraForwardBackward({
        batchSize: 2,
        dOut: 1.5,
        dIn: 2,
        rank: 2,
        x: [1, 2, 3, 4],
        A: [1, 2, 3],
        B: [1, 2, 3, 4],
      })
    ).rejects.toThrow(DomainError);

    // mlQrcFeatures: NaN, Infinity, 1.5, 0, -1
    for (const badQ of [NaN, Infinity, -Infinity, 1.5, 0, -1]) {
      await expect(mlQrcFeatures(badQ, [0.1, 0.2], 0.5)).rejects.toThrow(DomainError);
    }

    // Other D11 fractional / zero / negative dimensions
    await expect(
      mlQnnForwardBackwardBatch({
        batchSize: 1.5,
        numQubits: 2,
        depth: 1,
        inputs: [1, 2, 3],
        params: [1, 2, 3, 4],
      })
    ).rejects.toThrow(DomainError);
    await expect(
      mlQnnForwardBackwardBatch({
        batchSize: 0,
        numQubits: 2,
        depth: 1,
        inputs: [],
        params: [1, 2, 3, 4],
      })
    ).rejects.toThrow(DomainError);
    await expect(
      mlQnnHvp(2, 1.5, [0.1, 0.2], new Float64Array(6), new Float64Array(6))
    ).rejects.toThrow(DomainError);
    await expect(
      mlProjectedQuantumKernel(1.5, 2, 1, [1, 2, 3], [1, 2, 3, 4], 1.0)
    ).rejects.toThrow(DomainError);
    await expect(mlEqnnForward(2, 1.5, [0.1, 0.2], [0.1, 0.2, 0.3])).rejects.toThrow(DomainError);

    // mlQbmFreeEnergy: NaN/Infinity/0/-1 beta and fractional/invalid numQubits
    for (const badBeta of [NaN, Infinity, -Infinity, 0, -1]) {
      await expect(
        mlQbmFreeEnergy(2, badBeta, [0.5, -0.5], [0.2, 0.2], [0, 0.3, 0.3, 0])
      ).rejects.toThrow(DomainError);
    }
    await expect(mlQbmFreeEnergy(1.5, 1.0, [0.5], [0.2], [0])).rejects.toThrow(DomainError);

    // krotovOptimize, grapeOptimize, grapeEvalGrad: invalid nSlices / dim / maxIters / empty hControls
    const h2 = new Float64Array(8);
    const psi2 = new Float64Array(4);
    for (const badSlices of [-1, 0, 1.5, NaN, Infinity]) {
      await expect(
        krotovOptimize({
          dim: 2,
          hDrift: h2,
          hControls: [h2],
          psiInit: psi2,
          psiTarget: psi2,
          nSlices: badSlices,
          dt: 0.1,
          maxIters: 5,
          lambdaA: 1.0,
        })
      ).rejects.toThrow(OpenSystemsError);
      await expect(
        grapeOptimize({
          dim: 2,
          hDrift: h2,
          hControls: [h2],
          uTarget: h2,
          nSlices: badSlices,
          dt: 0.1,
          maxIters: 5,
          lr: 0.1,
          targetFidelity: 0.99,
        })
      ).rejects.toThrow(OpenSystemsError);
      await expect(
        grapeEvalGrad({
          dim: 2,
          hDrift: h2,
          hControls: [h2],
          uTarget: h2,
          nSlices: badSlices,
          dt: 0.1,
          controls: [],
        })
      ).rejects.toThrow(OpenSystemsError);
    }
    for (const badDim of [0, -1, 1.5, NaN]) {
      await expect(
        krotovOptimize({
          dim: badDim,
          hDrift: h2,
          hControls: [h2],
          psiInit: psi2,
          psiTarget: psi2,
          nSlices: 2,
          dt: 0.1,
          maxIters: 5,
          lambdaA: 1.0,
        })
      ).rejects.toThrow(OpenSystemsError);
      await expect(
        grapeOptimize({
          dim: badDim,
          hDrift: h2,
          hControls: [h2],
          uTarget: h2,
          nSlices: 2,
          dt: 0.1,
          maxIters: 5,
          lr: 0.1,
          targetFidelity: 0.99,
        })
      ).rejects.toThrow(OpenSystemsError);
      await expect(
        grapeEvalGrad({
          dim: badDim,
          hDrift: h2,
          hControls: [h2],
          uTarget: h2,
          nSlices: 2,
          dt: 0.1,
          controls: [0, 0],
        })
      ).rejects.toThrow(OpenSystemsError);
    }

    expect(mallocSpy).not.toHaveBeenCalled();
  });

  it('rejects >=2GiB / 2^32 overflows, invalid lr/gamma/targetFidelity, clamps mlTtLoraCompress effRank, and never leaks WASM heap', async () => {
    const buf = new ArrayBuffer(1024 * 1024);
    const heapU8 = new Uint8Array(buf);
    heapU8.fill(0x41);
    const view = new DataView(buf);
    let bump = 1024;
    const activeAllocs = new Map<number, number>();
    let totalAllocs = 0;

    const trackedMod: WasmAnyModule = {
      HEAP8: new Int8Array(buf),
      HEAPU8: heapU8,
      HEAPU32: new Uint32Array(buf),
      HEAPF64: new Float64Array(buf),
      _malloc(size: number) {
        totalAllocs++;
        const ptr = bump;
        bump = (bump + Math.max(8, size) + 15) & ~15;
        activeAllocs.set(ptr, size);
        return ptr;
      },
      _free(ptr: number) {
        activeAllocs.delete(ptr);
      },
      _moonlab_ml_born_create: () => 4096,
      _moonlab_ml_born_free: () => {},
      _moonlab_ml_born_sample: () => 0,
      _moonlab_ml_tt_lora_compress(
        dOut: number,
        dIn: number,
        rank: number,
        _wPtr: number,
        aPtr: number,
        bPtr: number,
        errPtr: number
      ) {
        const effRank = Math.min(rank, dOut, dIn);
        for (let i = 0; i < dOut * effRank; i++) view.setFloat64(aPtr + i * 8, 0.5, true);
        for (let i = 0; i < effRank * dIn; i++) view.setFloat64(bPtr + i * 8, 0.25, true);
        view.setFloat64(errPtr, 0.0, true);
        return 0;
      },
    } as unknown as WasmAnyModule;

    const g = globalThis as Record<string, unknown>;
    g.__moonlabModuleInstance = trackedMod;

    // 1. mallocOrThrow rejects >= 2^31, NaN, negative, fractional, Infinity without calling _malloc
    for (const badBytes of [0x80000000, 0x100000000, NaN, -1, 1.5, Infinity]) {
      expect(() => mallocOrThrow(trackedMod, badBytes)).toThrow(RangeError);
    }
    expect(totalAllocs).toBe(0);

    // 2. 2^32 dimension wraparound rejected before _malloc
    await expect(mlTtLoraCompress(2, 2, 4294967296, [1, 0, 0, 1])).rejects.toThrow(DomainError);
    await expect(mlDiagnoseTrainability(4294967296, 1, 4)).rejects.toThrow(DomainError);
    await expect(BornMachine.create(4294967296, 2)).rejects.toThrow(DomainError);
    await expect(mlQrcFeatures(4294967298, [0.1], 0.5)).rejects.toThrow(DomainError);
    const h2 = new Float64Array(8);
    const psi2 = new Float64Array(4);
    await expect(
      grapeOptimize({
        dim: 2,
        hDrift: h2,
        hControls: [h2],
        uTarget: h2,
        nSlices: 2,
        dt: 0.1,
        maxIters: 4294967296,
        lr: 0.1,
        targetFidelity: 0.99,
      })
    ).rejects.toThrow(OpenSystemsError);
    expect(totalAllocs).toBe(0);

    // 3. Multi-GiB D11 output buffers rejected pre-_malloc
    await expect(
      mlProjectedQuantumKernel(16385, 1, 1, new Float64Array(16385), [0, 0], 1.0)
    ).rejects.toThrow(DomainError);
    await expect(mlProjectedQuantumKernel(2, 1, 1, [0, 0], [0, 0], -0.5)).rejects.toThrow(
      DomainError
    );
    await expect(mlProjectedQuantumKernel(2, 1, 1, [0, 0], [0, 0], NaN)).rejects.toThrow(
      DomainError
    );
    await expect(mlQrcFeatures(20000, new Float64Array(15000), 0.5)).rejects.toThrow(DomainError);
    expect(totalAllocs).toBe(0);

    const bm = await BornMachine.create(2, 2);
    try {
      expect(() => bm.sample(268435456)).toThrow(DomainError);
      expect(totalAllocs).toBe(0);
    } finally {
      bm.dispose();
    }

    // 4. mlTtLoraCompress with rank > min(dOut, dIn) clamps effRank and reads zero uninitialized heap
    const lora4 = await mlTtLoraCompress(2, 2, 4, [1, 0, 0, 1]);
    expect(lora4.A.length).toBe(4);
    expect(lora4.B.length).toBe(4);
    expect(Array.from(lora4.A)).toEqual([0.5, 0.5, 0.5, 0.5]);
    expect(Array.from(lora4.B)).toEqual([0.25, 0.25, 0.25, 0.25]);
    expect(activeAllocs.size).toBe(0);

    const loraHugeRank = await mlTtLoraCompress(2, 2, 268435456, [1, 0, 0, 1]);
    expect(loraHugeRank.A.length).toBe(4);
    expect(loraHugeRank.B.length).toBe(4);
    expect(activeAllocs.size).toBe(0);

    // 5. open-systems.ts mismatched inputs, invalid lr/targetFidelity, and untouched solvers reject pre-_malloc
    totalAllocs = 0;
    await expect(
      grapeOptimize({
        dim: 2,
        hDrift: h2,
        hControls: [h2],
        uTarget: new Float64Array(2),
        nSlices: 2,
        dt: 0.1,
        maxIters: 5,
        lr: 0.1,
        targetFidelity: 0.99,
      })
    ).rejects.toThrow(OpenSystemsError);
    await expect(
      grapeOptimize({
        dim: 2,
        hDrift: h2,
        hControls: [h2, new Float64Array(2)],
        uTarget: h2,
        nSlices: 2,
        dt: 0.1,
        maxIters: 5,
        lr: 0.1,
        targetFidelity: 0.99,
      })
    ).rejects.toThrow(OpenSystemsError);
    await expect(
      krotovOptimize({
        dim: 2,
        hDrift: h2,
        hControls: [h2],
        psiInit: new Float64Array(2),
        psiTarget: psi2,
        nSlices: 2,
        dt: 0.1,
        maxIters: 5,
        lambdaA: 1.0,
      })
    ).rejects.toThrow(OpenSystemsError);
    for (const badLr of [NaN, 0, -0.1, Infinity]) {
      await expect(
        grapeOptimize({
          dim: 2,
          hDrift: h2,
          hControls: [h2],
          uTarget: h2,
          nSlices: 2,
          dt: 0.1,
          maxIters: 5,
          lr: badLr,
          targetFidelity: 0.99,
        })
      ).rejects.toThrow(OpenSystemsError);
    }
    for (const badTf of [NaN, 0, -0.5, 1.01, Infinity]) {
      await expect(
        grapeOptimize({
          dim: 2,
          hDrift: h2,
          hControls: [h2],
          uTarget: h2,
          nSlices: 2,
          dt: 0.1,
          maxIters: 5,
          lr: 0.1,
          targetFidelity: badTf,
        })
      ).rejects.toThrow(OpenSystemsError);
    }
    await expect(
      lindbladEvolve({
        dim: -1,
        hamiltonian: [0, 0],
        collapseOps: [],
        rhoInit: [0, 0],
        dt: 0.1,
        numSteps: 1,
      })
    ).rejects.toThrow(OpenSystemsError);
    await expect(
      lindbladEvolve({
        dim: 2,
        hamiltonian: h2,
        collapseOps: [new Float64Array(2)],
        rhoInit: h2,
        dt: 0.1,
        numSteps: 1,
      })
    ).rejects.toThrow(OpenSystemsError);
    await expect(
      mcwfEvolve({
        dim: 2,
        hamiltonian: h2,
        collapseOps: [],
        psiInit: new Float64Array(2),
        dt: 0.1,
        numSteps: 1,
        numTrajectories: 1,
      })
    ).rejects.toThrow(OpenSystemsError);
    await expect(
      heomEvolve({
        dim: 2,
        hSys: h2,
        qCouple: h2,
        cRe: 1,
        cIm: 0,
        gamma: 1,
        tierDepth: 0,
        rhoInit: h2,
        dt: 0.1,
        numSteps: 1,
      })
    ).rejects.toThrow(OpenSystemsError);
    await expect(
      qfiDensityMatrix({
        dim: 2,
        rho: h2,
        generator: new Float64Array(2),
      })
    ).rejects.toThrow(OpenSystemsError);
    expect(totalAllocs).toBe(0);
    expect(activeAllocs.size).toBe(0);

    // 6. Mid-flight OOM inside try/finally cleans up all previously allocated pointers (leaked === 0)
    let oomCount = 0;
    trackedMod._malloc = (size: number) => {
      oomCount++;
      if (oomCount >= 3) return 0;
      const ptr = bump;
      bump = (bump + Math.max(8, size) + 15) & ~15;
      activeAllocs.set(ptr, size);
      return ptr;
    };
    await expect(
      grapeOptimize({
        dim: 2,
        hDrift: h2,
        hControls: [h2],
        uTarget: h2,
        nSlices: 2,
        dt: 0.1,
        maxIters: 5,
        lr: 0.1,
        targetFidelity: 0.99,
      })
    ).rejects.toThrow(/returned NULL/);
    expect(activeAllocs.size).toBe(0);
  });

  it('rejects tempoSpinBoson, NonDenseState.sample, and D2-D10 invalid scalars pre-_malloc and leaks 0 on step-by-step mid-flight OOM', async () => {
    const buf = new ArrayBuffer(1024 * 1024);
    const heapU8 = new Uint8Array(buf);
    heapU8.fill(0x41);
    let bump = 1024;
    const activeAllocs = new Map<number, number>();
    let totalAllocs = 0;
    let failAtAlloc = 0;

    const trackedMod: WasmAnyModule = {
      HEAP8: new Int8Array(buf),
      HEAPU8: heapU8,
      HEAP32: new Int32Array(buf),
      HEAPU32: new Uint32Array(buf),
      HEAPF64: new Float64Array(buf),
      _malloc(size: number) {
        totalAllocs++;
        if (failAtAlloc > 0 && totalAllocs >= failAtAlloc) return 0;
        const ptr = bump;
        bump = (bump + Math.max(8, size) + 15) & ~15;
        activeAllocs.set(ptr, size);
        return ptr;
      },
      _free(ptr: number) {
        activeAllocs.delete(ptr);
      },
      _moonlab_nd_state_create: () => 4096,
      _moonlab_nd_state_free: () => {},
      _moonlab_nd_sample: () => 0,
      _moonlab_tempo_spin_boson: () => 0,
      _moonlab_wasm_sizeof_shor_ecdlp_params: () => 32,
      _moonlab_wasm_sizeof_shor_ecdlp_resources: () => 64,
      _shor_ecdlp_params_secp256k1: () => {},
      _shor_ecdlp_estimate: () => 0,
      _moonlab_wasm_sizeof_eri_df: () => 32,
      _moonlab_eri_double_factorize: () => 0,
      _moonlab_eri_df_free: (ptr: number) => {
        // Verify dfPtr was zero-initialized before _moonlab_eri_df_free can be called on OOM
        const view = new DataView(buf);
        expect(view.getUint32(ptr + 8, true)).toBe(0);
      },
      _moonlab_wasm_sizeof_mldsa_pk: () => 64,
      _moonlab_wasm_sizeof_mldsa_sk: () => 128,
      _moonlab_mldsa_keygen: () => 0,
      _moonlab_qsvt_apply_hermitian: () => 0,
      _moonlab_wasm_photonic_permanent_ryser: () => {},
    } as unknown as WasmAnyModule;

    const g = globalThis as Record<string, unknown>;
    g.__moonlabModuleInstance = trackedMod;

    // 1. tempoSpinBoson bounds (numSteps, memorySteps, beta, wc, alpha, eps, delta)
    const rho4 = new Float64Array(8);
    const badTempoCases = [
      { numSteps: -1, memorySteps: 2, beta: 1, wc: 5, alpha: 0.1, eps: 0, delta: 1, dt: 0.1 },
      { numSteps: 0, memorySteps: 2, beta: 1, wc: 5, alpha: 0.1, eps: 0, delta: 1, dt: 0.1 },
      { numSteps: 4294967296, memorySteps: 2, beta: 1, wc: 5, alpha: 0.1, eps: 0, delta: 1, dt: 0.1 },
      { numSteps: 1.5, memorySteps: 2, beta: 1, wc: 5, alpha: 0.1, eps: 0, delta: 1, dt: 0.1 },
      { numSteps: 5, memorySteps: -1, beta: 1, wc: 5, alpha: 0.1, eps: 0, delta: 1, dt: 0.1 },
      { numSteps: 5, memorySteps: 4294967296, beta: 1, wc: 5, alpha: 0.1, eps: 0, delta: 1, dt: 0.1 },
      { numSteps: 5, memorySteps: 1.5, beta: 1, wc: 5, alpha: 0.1, eps: 0, delta: 1, dt: 0.1 },
      { numSteps: 5, memorySteps: 2, beta: 0, wc: 5, alpha: 0.1, eps: 0, delta: 1, dt: 0.1 },
      { numSteps: 5, memorySteps: 2, beta: -1, wc: 5, alpha: 0.1, eps: 0, delta: 1, dt: 0.1 },
      { numSteps: 5, memorySteps: 2, beta: NaN, wc: 5, alpha: 0.1, eps: 0, delta: 1, dt: 0.1 },
      { numSteps: 5, memorySteps: 2, beta: 1, wc: 0, alpha: 0.1, eps: 0, delta: 1, dt: 0.1 },
      { numSteps: 5, memorySteps: 2, beta: 1, wc: 5, alpha: -0.1, eps: 0, delta: 1, dt: 0.1 },
      { numSteps: 5, memorySteps: 2, beta: 1, wc: 5, alpha: 0.1, eps: NaN, delta: 1, dt: 0.1 },
      { numSteps: 5, memorySteps: 2, beta: 1, wc: 5, alpha: 0.1, eps: 0, delta: Infinity, dt: 0.1 },
    ];
    for (const tc of badTempoCases) {
      await expect(tempoSpinBoson({ ...tc, rhoInit: rho4 })).rejects.toThrow(OpenSystemsError);
    }
    expect(totalAllocs).toBe(0);

    // memorySteps=0 is explicitly supported in open_systems.c (Markovian limit)
    const tempoMarkov = await tempoSpinBoson({
      eps: 0,
      delta: 1,
      alpha: 0.1,
      wc: 5,
      beta: 1,
      dt: 0.1,
      numSteps: 5,
      memorySteps: 0,
      rhoInit: rho4,
    });
    expect(tempoMarkov.length).toBe(8);
    expect(activeAllocs.size).toBe(0);

    // 2. NonDenseState.sample fractional, negative, NaN, overflow rejected pre-_malloc; 0 -> []
    totalAllocs = 0;
    const nd = await NonDenseState.create(8, StateRep.SPARSE);
    try {
      expect(nd.sample(0)).toEqual([]);
      for (const badShots of [1.5, -1, NaN, Infinity, 4294967296, 16777216]) {
        expect(() => nd.sample(badShots)).toThrow(NonDenseError);
      }
      expect(totalAllocs).toBe(0);
    } finally {
      nd.dispose();
    }

    // 3. qsvtApplyHermitian & photonicPermanentRyser invalid dimensions rejected pre-_malloc
    totalAllocs = 0;
    await expect(qsvtApplyHermitian(-1, [1], [0])).rejects.toThrow(DomainError);
    await expect(qsvtApplyHermitian(0, [], [0])).rejects.toThrow(DomainError);
    await expect(qsvtApplyHermitian(1.5, [1], [0])).rejects.toThrow(DomainError);
    await expect(qsvtApplyHermitian(1, [1], [0], 5)).rejects.toThrow(DomainError);
    await expect(photonicPermanentRyser(-1, new Float64Array([1, 0]))).rejects.toThrow(DomainError);
    await expect(photonicPermanentRyser(0, [])).rejects.toThrow(DomainError);
    await expect(photonicPermanentRyser(1.5, new Float64Array([1, 0]))).rejects.toThrow(DomainError);
    expect(totalAllocs).toBe(0);

    // 4. Step-by-step mid-flight OOM across multi-alloc wrappers leaks 0 pointers
    const oomProbes: Array<{ name: string; steps: number; run: () => Promise<unknown> }> = [
      {
        name: 'qsvtApplyHermitian',
        steps: 3,
        run: () => qsvtApplyHermitian(1, [0.5], [0]),
      },
      {
        name: 'photonicPermanentRyser',
        steps: 2,
        run: () => photonicPermanentRyser(1, new Float64Array([1, 0])),
      },
      {
        name: 'shorEcdlpEstimate',
        steps: 2,
        run: () => shorEcdlpEstimate('secp256k1'),
      },
      {
        name: 'eriDoubleFactorize',
        steps: 3,
        run: () => eriDoubleFactorize(1, new Float64Array([1])),
      },
      {
        name: 'mldsaKeygen',
        steps: 3,
        run: () => mldsaKeygen(MldsaLevel.MLDSA_44, new Uint8Array(32).fill(9)),
      },
    ];

    for (const probe of oomProbes) {
      for (let step = 1; step <= probe.steps; step++) {
        totalAllocs = 0;
        failAtAlloc = step;
        await expect(probe.run()).rejects.toThrow(/returned NULL/);
        expect(activeAllocs.size).toBe(0);
      }
    }
    failAtAlloc = 0;
  });

  it('validates finite angles and checks C gate error codes in QuantumState (T2-F03-02)', async () => {
    const buf = new ArrayBuffer(16384);
    let bump = 1024;
    const activeAllocs = new Map<number, number>();
    let gateRc = 0;

    const g = globalThis as Record<string, unknown>;
    g.__moonlabModuleInstance = {
      HEAP8: new Int8Array(buf),
      HEAPU8: new Uint8Array(buf),
      HEAP32: new Int32Array(buf),
      HEAPU32: new Uint32Array(buf),
      HEAPF64: new Float64Array(buf),
      _malloc(size: number) {
        const ptr = bump;
        bump = (bump + Math.max(8, size) + 15) & ~15;
        activeAllocs.set(ptr, size);
        return ptr;
      },
      _free(ptr: number) {
        activeAllocs.delete(ptr);
      },
      _quantum_state_init: () => 0,
      _quantum_state_free: () => {},
      _quantum_state_normalize: () => gateRc,
      _gate_hadamard: () => gateRc,
      _gate_rx: () => gateRc,
      _gate_ry: () => gateRc,
      _gate_rz: () => gateRc,
      _gate_phase: () => gateRc,
      _gate_u3: () => gateRc,
      _gate_cnot: () => gateRc,
      _gate_cphase: () => gateRc,
      _gate_crx: () => gateRc,
      _gate_cry: () => gateRc,
      _gate_crz: () => gateRc,
      _gate_toffoli: () => gateRc,
      _gate_qft: () => gateRc,
      _gate_iqft: () => gateRc,
    };

    const st = await QuantumState.create({ numQubits: 3 });
    try {
      // Valid finite angles succeed when C returns 0
      st.rx(0, 0.5).ry(0, 0.5).rz(0, 0.5).phase(0, 0.5).u3(0, 0.1, 0.2, 0.3);
      st.cphase(0, 1, 0.5).crx(0, 1, 0.5).cry(0, 1, 0.5).crz(0, 1, 0.5);

      // Non-finite angles rejected before C call
      for (const badAngle of [NaN, Infinity, -Infinity]) {
        expect(() => st.rx(0, badAngle)).toThrow(/finite number/);
        expect(() => st.ry(0, badAngle)).toThrow(/finite number/);
        expect(() => st.rz(0, badAngle)).toThrow(/finite number/);
        expect(() => st.phase(0, badAngle)).toThrow(/finite number/);
        expect(() => st.u3(0, badAngle, 0, 0)).toThrow(/finite number/);
        expect(() => st.u3(0, 0, badAngle, 0)).toThrow(/finite number/);
        expect(() => st.u3(0, 0, 0, badAngle)).toThrow(/finite number/);
        expect(() => st.cphase(0, 1, badAngle)).toThrow(/finite number/);
        expect(() => st.crx(0, 1, badAngle)).toThrow(/finite number/);
        expect(() => st.cry(0, 1, badAngle)).toThrow(/finite number/);
        expect(() => st.crz(0, 1, badAngle)).toThrow(/finite number/);
      }

      // Non-zero C return code throws and qft/iqft still free temporary array
      gateRc = -3;
      expect(() => st.rx(0, 0.5)).toThrow(/failed with error -3/);
      expect(() => st.ry(0, 0.5)).toThrow(/failed with error -3/);
      expect(() => st.rz(0, 0.5)).toThrow(/failed with error -3/);
      expect(() => st.phase(0, 0.5)).toThrow(/failed with error -3/);
      expect(() => st.u3(0, 0.1, 0.2, 0.3)).toThrow(/failed with error -3/);
      expect(() => st.cphase(0, 1, 0.5)).toThrow(/failed with error -3/);
      expect(() => st.crx(0, 1, 0.5)).toThrow(/failed with error -3/);
      expect(() => st.cry(0, 1, 0.5)).toThrow(/failed with error -3/);
      expect(() => st.crz(0, 1, 0.5)).toThrow(/failed with error -3/);
      expect(() => st.h(0)).toThrow(/failed with error -3/);
      expect(() => st.cnot(0, 1)).toThrow(/failed with error -3/);
      expect(() => st.toffoli(0, 1, 2)).toThrow(/failed with error -3/);
      expect(() => st.normalize()).toThrow(/failed with error -3/);
      expect(() => st.qft([0, 1])).toThrow(/failed with error -3/);
      expect(() => st.iqft([0, 1])).toThrow(/failed with error -3/);
      gateRc = 0;
    } finally {
      st.dispose();
    }
    expect(activeAllocs.size).toBe(0);
  });
});
