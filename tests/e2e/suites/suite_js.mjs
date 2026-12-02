#!/usr/bin/env node
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { createRequire } from 'node:module';
import { Worker } from 'node:worker_threads';

const require = createRequire(import.meta.url);

function parseArgs(argv) {
  const out = { mode: 'pre-merge', test: null, root: null };
  for (let i = 2; i < argv.length; i++) {
    if (argv[i] === '--mode' && i + 1 < argv.length) out.mode = argv[++i];
    else if (argv[i] === '--test' && i + 1 < argv.length) out.test = argv[++i];
    else if (argv[i] === '--root' && i + 1 < argv.length) out.root = path.resolve(argv[++i]);
  }
  if (!out.root) out.root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..', '..', '..');
  return out;
}

function gateMissing(mode, detail) {
  if (mode === 'full') {
    return { status: 'FAIL', detail: `STRICT_FULL_MISSING: ${detail}` };
  }
  return { status: 'PENDING_MERGE', detail };
}

function approx(a, b, tol = 1e-10) {
  return Number.isFinite(a) && Math.abs(a - b) <= tol;
}

function assert(cond, msg) {
  if (!cond) throw new Error(msg);
}

function assertClose(actual, expected, tol, label) {
  if (!approx(actual, expected, tol)) {
    throw new Error(`${label}: expected ${expected} (+/- ${tol}), got ${actual}`);
  }
}

function requireExport(mod, name, expectedType = 'function', pkgName = 'module') {
  const val = mod?.[name];
  if (expectedType === 'any') {
    if (val === undefined) {
      throw new Error(`${pkgName} missing required export '${name}'`);
    }
    return val;
  }
  if (typeof val !== expectedType) {
    throw new Error(`${pkgName} missing required ${expectedType} export '${name}' (got ${typeof val})`);
  }
  return val;
}

async function assertThrowsMatch(fn, pattern, label) {
  let caught = null;
  try {
    await fn();
  } catch (err) {
    caught = err;
  }
  if (!caught) {
    throw new Error(`${label}: expected error to be thrown/rejected`);
  }
  const msg = String(caught?.message ?? caught);
  if (pattern && !pattern.test(msg)) {
    throw new Error(`${label}: error "${msg}" did not match ${pattern}`);
  }
  return caught;
}

async function acquireWebGpuDevice(mod, mode) {
  const createDev = requireExport(mod, 'createWebGPUDevice', 'function', '@tsotchkecorp/moonlab-webgpu');
  try {
    return { unsupported: false, ctx: await createDev() };
  } catch (err) {
    const msg = String(err?.message ?? err);
    if (
      mode !== 'full' &&
      process.env.MOONLAB_E2E_ALLOW_NO_GPU === '1' &&
      /WebGPU unavailable|Failed to acquire WebGPU adapter|does not export create/i.test(msg)
    ) {
      return { unsupported: true, reason: msg };
    }
    throw err;
  }
}

async function runCoreTest(id, mode, coreDir) {
  const distMjs = path.join(coreDir, 'dist', 'index.mjs');
  const distWasm = path.join(coreDir, 'dist', 'moonlab.wasm');
  if (!fs.existsSync(distMjs) || !fs.existsSync(distWasm)) {
    return gateMissing(mode, '@tsotchkecorp/moonlab dist/index.mjs or dist/moonlab.wasm not built (Lane 2)');
  }
  const mod = await import(pathToFileURL(distMjs).href);

  switch (id) {
    case 'T1-F03-01': {
      const QuantumState = requireExport(mod, 'QuantumState', 'function', '@tsotchkecorp/moonlab');
      const st = await QuantumState.create({ numQubits: 2 });
      try {
        st.h(0).cnot(0, 1);
        const probs = Array.from(st.getProbabilities());
        const sum = probs.reduce((a, b) => a + b, 0);
        assertClose(probs[0], 0.5, 1e-12, 'Bell p00');
        assertClose(probs[1], 0.0, 1e-12, 'Bell p01');
        assertClose(probs[2], 0.0, 1e-12, 'Bell p10');
        assertClose(probs[3], 0.5, 1e-12, 'Bell p11');
        assertClose(sum, 1.0, 1e-12, 'Bell norm');
        assertClose(st.expectationZ(0), 0.0, 1e-12, 'Bell <Z0>');
        assertClose(st.correlationZZ(0, 1), 1.0, 1e-12, 'Bell <Z0Z1>');

        // Phase-sign sensitive RZ(+pi/3) -> RX(pi/2): <Z0> = +sin(pi/3)
        st.reset().h(0).rz(0, Math.PI / 3).rx(0, Math.PI / 2);
        assertClose(st.expectationZ(0), Math.sin(Math.PI / 3), 1e-10, 'RZ(+pi/3) RX(pi/2) <Z0>');
        return { status: 'PASS', detail: 'WASM Bell state + RZ(+pi/3) phase-sign sensitivity verified' };
      } finally {
        st.dispose();
      }
    }

    case 'T1-F03-02': {
      const QuantumState = requireExport(mod, 'QuantumState', 'function', '@tsotchkecorp/moonlab');
      const getRuntimeCapabilities = requireExport(mod, 'getRuntimeCapabilities', 'function', '@tsotchkecorp/moonlab');
      const getModule = requireExport(mod, 'getModule', 'function', '@tsotchkecorp/moonlab');
      const mtWasm = path.join(coreDir, 'dist', 'moonlab-mt.wasm');
      const cmakePath = path.join(coreDir, 'emscripten', 'CMakeLists.txt');
      const cmakeText = fs.existsSync(cmakePath) ? fs.readFileSync(cmakePath, 'utf8') : '';
      if (!cmakeText.includes('msimd128') || !fs.existsSync(mtWasm)) {
        return gateMissing(mode, 'packages/core missing -msimd128 or dist/moonlab-mt.wasm (Lane 2)');
      }

      const caps = await getRuntimeCapabilities();
      assert(Number.isInteger(caps.abiMajor) && caps.abiMajor >= 1, `unexpected ABI major ${caps.abiMajor}`);
      assert(caps.maxQubits >= 20, `unexpected maxQubits ${caps.maxQubits}`);

      const wasmBytes = fs.readFileSync(distWasm);
      const st = await QuantumState.create({ numQubits: 14 });
      try {
        st.h(0);
        for (let q = 1; q < 14; q++) st.cnot(0, q);
        const probs = st.getProbabilities();
        assertClose(probs[0], 0.5, 1e-10, '14q GHZ p0');
        assertClose(probs[(1 << 14) - 1], 0.5, 1e-10, '14q GHZ p_last');
      } finally {
        st.dispose();
      }

      if (typeof globalThis.SharedArrayBuffer === 'undefined') {
        if (mode === 'full') {
          return {
            status: 'FAIL',
            detail: `SIMD128 WASM (${wasmBytes.length}B) 14q GHZ ok, but SharedArrayBuffer is unavailable in full mode (pthreads/SAB unverified)`,
          };
        }
        return {
          status: 'UNSUPPORTED_PLATFORM',
          detail: `SIMD128 WASM (${wasmBytes.length}B) 14q GHZ ok, but SharedArrayBuffer is unavailable on this runtime (pthreads/SAB unverified)`,
        };
      }
      const mtMod = await getModule({ threaded: true });
      assert(typeof mtMod._quantum_state_init === 'function', 'threaded WASM module missing _quantum_state_init');
      const NonDenseState = requireExport(mod, 'NonDenseState', 'function', '@tsotchkecorp/moonlab');
      const StateRep = requireExport(mod, 'StateRep', 'object', '@tsotchkecorp/moonlab');
      const ndMt = await NonDenseState.create(4, StateRep.SPARSE, undefined, { threaded: true });
      let mtDetail;
      try {
        ndMt.applyH(0).applyCnot(0, 1).applyCnot(1, 2).applyCnot(2, 3);
        assertClose(ndMt.normSq(), 1.0, 1e-10, 'mt 4q GHZ normSq');
        mtDetail = `mt-wasm(${fs.statSync(mtWasm).size}B) 4q GHZ ok`;
      } finally {
        ndMt.dispose();
      }
      return { status: 'PASS', detail: `SIMD128 WASM (${wasmBytes.length}B) 14q GHZ + ${mtDetail}` };
    }

    case 'T1-F03-03': {
      const k02Names = [
        ['NonDenseState', 'function'],
        ['StateRep', 'object'],
        ['NdPauli', 'object'],
        ['PauliStr', 'function'],
        ['PauliSum', 'function'],
        ['SparsePauliOp', 'object'],
        ['spdTfim2dQuench', 'function'],
        ['dmrgTFIMGroundState', 'function'],
        ['TdvpEngine', 'function'],
        ['Ipeps', 'function'],
        ['Qtci', 'function'],
      ];
      const missing = k02Names.filter(([n, t]) => typeof mod[n] !== t).map(([n]) => n);
      if (missing.length > 0) {
        return gateMissing(mode, `packages/core missing K0-K2 exports: ${missing.join(', ')}`);
      }

      const nd = await mod.NonDenseState.create(6, mod.StateRep.SPARSE);
      try {
        nd.applyH(0).applyCnot(0, 1);
        assertClose(nd.normSq(), 1.0, 1e-10, 'NonDenseState 6q Bell normSq');
        const zz = nd.expectationPauli([
          { qubit: 0, pauli: mod.NdPauli.Z },
          { qubit: 1, pauli: mod.NdPauli.Z },
        ]);
        assertClose(zz, 1.0, 1e-10, 'NonDenseState <Z0Z1>');
      } finally {
        nd.dispose();
      }

      const dmrg = await mod.dmrgTFIMGroundState({ numSites: 4, g: 1.0 });
      try {
        assert(Number.isFinite(dmrg.energy) && dmrg.energy < -4.0, `DMRG TFIM(4,1.0) invalid energy=${dmrg.energy}`);
      } finally {
        dmrg.state.dispose();
      }

      const obsZ0 = mod.PauliStr.identity().set(0, mod.SparsePauliOp.Z);
      const qRes = await mod.spdTfim2dQuench({
        rows: 2,
        cols: 2,
        J: 1.0,
        h: 0.5,
        dt: 0.05,
        trotterSteps: 2,
        depolP: 0.0,
        observable: obsZ0,
      });
      assert(Number.isFinite(qRes.expectation), `spdTfim2dQuench non-finite expectation: ${qRes.expectation}`);

      const qtci = await mod.Qtci.build((x) => Math.sin(x), 0.0, Math.PI, 6, 8, 1e-5);
      try {
        assertClose(qtci.integrate(), 2.0, 1e-2, 'Qtci integral sin(x) [0,pi]');
      } finally {
        qtci.dispose();
      }

      const ip = await mod.Ipeps.create(2, 2);
      try {
        ip.setProduct(0.0);
        const ipEx = ip.ctmrgExpect(1.0, 0.5, 2);
        assert(Number.isFinite(ipEx.energyPerSite), `Ipeps energyPerSite non-finite: ${ipEx.energyPerSite}`);
      } finally {
        ip.dispose();
      }

      const tdvp = await mod.TdvpEngine.createTfim({
        numSites: 4,
        J: 1.0,
        h: 1.0,
        initialBondDim: 4,
        maxBondDim: 8,
        dt: 0.05,
      });
      try {
        tdvp.step();
        assert(Number.isFinite(tdvp.currentEnergy), `TdvpEngine currentEnergy non-finite: ${tdvp.currentEnergy}`);
      } finally {
        tdvp.dispose();
      }

      return {
        status: 'PASS',
        detail: `K0-K2 WASM verified (DMRG E=${dmrg.energy.toFixed(4)}, SPD=<Z0>=${qRes.expectation.toFixed(4)})`,
      };
    }

    case 'T1-F03-04': {
      const k36Names = [
        ['lindbladEvolve', 'function'],
        ['qfiDensityMatrix', 'function'],
        ['ParityMatrix', 'function'],
        ['QldpcDecoderKind', 'object'],
        ['MwpmDecoder', 'function'],
        ['StimDem', 'function'],
        ['IrCircuit', 'function'],
        ['NonDenseState', 'function'],
        ['StateRep', 'object'],
        ['qrngBytes', 'function'],
        ['mlkemKeygen', 'function'],
        ['mlkemEncaps', 'function'],
        ['mlkemDecaps', 'function'],
        ['MlkemLevel', 'object'],
        ['mldsaKeygen', 'function'],
        ['mldsaSign', 'function'],
        ['mldsaVerify', 'function'],
        ['MldsaLevel', 'object'],
        ['eatDiqrngCertify', 'function'],
      ];
      const missing = k36Names.filter(([n, t]) => typeof mod[n] !== t).map(([n]) => n);
      if (missing.length > 0) {
        return gateMissing(mode, `packages/core missing K3-K6 exports: ${missing.join(', ')}`);
      }

      const pm = await mod.ParityMatrix.steane713();
      try {
        const errVec = new Uint8Array([0, 0, 1, 0, 0, 0, 0]);
        const syn = pm.syndrome(errVec);
        const dec = pm.decode(syn, new Float64Array(7).fill(0.05), { kind: mod.QldpcDecoderKind.BP_OSD_0 });
        assert(dec.converged && dec.correction[2] === 1, 'Steane [[7,1,3]] qLDPC decode failed');
      } finally {
        pm.dispose();
      }

      const dem = await mod.StimDem.parse('error(0.01) D0\nerror(0.01) D0 D1 L0\n');
      try {
        const mwpm = await mod.MwpmDecoder.create(dem.numDetectors(), dem.numObservables(), dem.edges());
        try {
          const mw = mwpm.decodeBatchWeights(new Uint8Array([1, 1]), 1, 1);
          assert(mw.weights[0] > 0.0, `MWPM weight invalid: ${mw.weights[0]}`);
        } finally {
          mwpm.dispose();
        }
      } finally {
        dem.dispose();
      }

      const ir = await mod.IrCircuit.parseQasm3('OPENQASM 3.0; qubit[2] q; h q[0]; cx q[0], q[1]; t q[0]; tdg q[0];');
      const opt = ir.optimizeZx();
      const nd = await mod.NonDenseState.create(2, mod.StateRep.SPARSE);
      try {
        opt.circuit.executeK0(nd);
        assertClose(nd.normSq(), 1.0, 1e-10, 'IrCircuit executeK0 normSq');
        const eq = ir.checkEquivalence(opt.circuit);
        assert(eq.equivalent === true, 'ZX-optimized circuit failed equivalence check');
      } finally {
        nd.dispose();
        opt.circuit.dispose();
        ir.dispose();
      }

      const rho0 = new Float64Array([0, 0, 0, 0, 0, 0, 1, 0]);
      const H0 = new Float64Array(8);
      const L0 = new Float64Array([0, 0, Math.sqrt(0.3), 0, 0, 0, 0, 0]);
      const rho1 = await mod.lindbladEvolve({ dim: 2, hamiltonian: H0, collapseOps: [L0], rhoInit: rho0, dt: 0.05, numSteps: 10 });
      assertClose(rho1[0] + rho1[6], 1.0, 1e-8, 'Lindblad trace');
      const qfi = await mod.qfiDensityMatrix({
        dim: 2,
        rho: new Float64Array([0.5, 0, 0.5, 0, 0.5, 0, 0.5, 0]),
        generator: new Float64Array([0.5, 0, 0, 0, 0, 0, -0.5, 0]),
      });
      assert(qfi.qfi > 0.5, `QFI expected > 0.5, got ${qfi.qfi}`);

      const kpKem = await mod.mlkemKeygen(mod.MlkemLevel.MLKEM_768);
      const enc = await mod.mlkemEncaps(mod.MlkemLevel.MLKEM_768, kpKem.publicKey);
      const ssDec = await mod.mlkemDecaps(mod.MlkemLevel.MLKEM_768, kpKem.secretKey, enc.ciphertext);
      assert(Buffer.from(enc.sharedSecret).equals(Buffer.from(ssDec)), 'ML-KEM-768 shared secret mismatch');

      const seed32 = new Uint8Array(32).fill(7);
      const kpDsa = await mod.mldsaKeygen(mod.MldsaLevel.MLDSA_65, seed32);
      const sig = await mod.mldsaSign(kpDsa.secretKey, 'moonlab-e2e');
      assert((await mod.mldsaVerify(kpDsa.publicKey, 'moonlab-e2e', sig)) === true, 'ML-DSA-65 verify failed');

      const rnd = await mod.qrngBytes(32);
      assert(rnd.length === 32 && rnd.some((b) => b !== 0), 'qrngBytes(32) invalid');
      const eat = await mod.eatDiqrngCertify(2.8, 100000, 1e-6, 1e-6);
      assert(eat.bellViolated === true && eat.certifiedMinEntropyBits > 0, 'eatDiqrngCertify failed');

      return { status: 'PASS', detail: 'K3-K6 WASM verified (Steane, Stim+MWPM, ZX+K0, Lindblad/QFI, ML-KEM/ML-DSA, QRNG/EAT)' };
    }

    case 'T1-F03-05': {
      const dNames = [
        ['tcadTransmonSolve', 'function'],
        ['dmftHubbardBethe', 'function'],
        ['chemSqdSolve', 'function'],
        ['qspEvalWx', 'function'],
        ['qsvtApplyHermitian', 'function'],
        ['netQkdRates', 'function'],
        ['mlQnnForwardBackwardBatch', 'function'],
        ['mlQnnHvp', 'function'],
        ['PauliSum', 'function'],
        ['PauliStr', 'function'],
        ['SparsePauliOp', 'object'],
      ];
      const missing = dNames.filter(([n, t]) => typeof mod[n] !== t).map(([n]) => n);
      if (missing.length > 0) {
        return gateMissing(mode, `packages/core missing D2-D10 exports: ${missing.join(', ')}`);
      }

      const tr = await mod.tcadTransmonSolve(20.0, 0.25, 0.0, 15);
      assert(Number.isFinite(tr.anharmonicityGhz) && tr.anharmonicityGhz < 0, `transmon alpha=${tr.anharmonicityGhz}`);

      const dm = await mod.dmftHubbardBethe(0.5, 1.0, 20.0, 64, 30);
      assert(Number.isFinite(dm.quasiparticleWeightZ) && dm.quasiparticleWeightZ > 0.5, `DMFT Z=${dm.quasiparticleWeightZ}`);

      const H = await mod.PauliSum.create(2, 4);
      try {
        H.add(mod.PauliStr.identity(), { real: -0.5, imag: 0 });
        H.add(mod.PauliStr.identity().set(0, mod.SparsePauliOp.Z), { real: 0.4, imag: 0 });
        H.add(mod.PauliStr.identity().set(1, mod.SparsePauliOp.Z), { real: -0.4, imag: 0 });
        const sqd = await mod.chemSqdSolve(H, 1, [1n, 2n]);
        assert(Number.isFinite(sqd.groundEnergy), `chemSqdSolve non-finite energy: ${sqd.groundEnergy}`);
      } finally {
        H.dispose();
      }

      const qsp = await mod.qspEvalWx(0.5, [0, 0, 0], 2);
      assertClose(qsp.real, -0.5, 1e-10, 'qspEvalWx T2(0.5)');
      const qsvt = await mod.qsvtApplyHermitian(2, [0.5, 0, 0, -0.5], [0, 0, 0], 2);
      assert(qsvt.length === 4 && Number.isFinite(qsvt[0]), 'qsvtApplyHermitian invalid output');

      const qkd = await mod.netQkdRates(10.0, 0.2, 0.01, 1e-6);
      assert(Number.isFinite(qkd.plobRepeaterlessBound) && qkd.plobRepeaterlessBound > 0, `QKD PLOB=${qkd.plobRepeaterlessBound}`);

      const inputs = [0.3, -0.2];
      const params = [0.1, 0.2, 0.3, 0.4];
      const qnn = await mod.mlQnnForwardBackwardBatch({
        batchSize: 1,
        numQubits: 2,
        depth: 1,
        inputs,
        params,
        gradOut: [1.0, 0.5],
      });
      assert(qnn.expectations.length === 2 && qnn.gradParams && qnn.gradParams.length === 4, 'mlQnnForwardBackwardBatch invalid');
      const hvp = await mod.mlQnnHvp(2, 1, inputs, params, [1.0, 0.0, 0.0, 0.0]);
      assert(hvp.length === 4 && Number.isFinite(hvp[0]), 'mlQnnHvp invalid');

      return { status: 'PASS', detail: `D2-D10 WASM verified (transmon alpha=${tr.anharmonicityGhz.toFixed(3)}, DMFT Z=${dm.quasiparticleWeightZ.toFixed(3)})` };
    }

    case 'T2-F03-01': {
      const QuantumState = requireExport(mod, 'QuantumState', 'function', '@tsotchkecorp/moonlab');
      for (const badN of [0, -1, 31]) {
        await assertThrowsMatch(async () => {
          const s = await QuantumState.create({ numQubits: badN });
          s.dispose();
        }, /numQubits|between|range/i, `QuantumState.create(${badN})`);
      }
      return { status: 'PASS', detail: 'QuantumState.create rejected 0, -1, 31 cleanly' };
    }

    case 'T2-F03-02': {
      const QuantumState = requireExport(mod, 'QuantumState', 'function', '@tsotchkecorp/moonlab');
      const st = await QuantumState.create({ numQubits: 2 });
      try {
        await assertThrowsMatch(() => st.h(-1), /qubit|range/i, 'h(-1)');
        await assertThrowsMatch(() => st.h(2), /qubit|range/i, 'h(2)');
        await assertThrowsMatch(() => st.cnot(0, 0), /different|qubit/i, 'cnot(0,0)');
        await assertThrowsMatch(() => st.cnot(0, 5), /qubit|range/i, 'cnot(0,5)');
        await assertThrowsMatch(() => st.rx(0, Number.NaN), /finite|nan|angle|invalid/i, 'rx(0, NaN)');
        await assertThrowsMatch(() => st.ry(0, Number.POSITIVE_INFINITY), /finite|inf|angle|invalid/i, 'ry(0, Inf)');
        const sum = Array.from(st.getProbabilities()).reduce((a, b) => a + b, 0);
        assertClose(sum, 1.0, 1e-12, 'norm after rejected invalid gates');
        return { status: 'PASS', detail: 'WASM gate bounds and NaN/Inf angles rejected without corrupting norm' };
      } finally {
        st.dispose();
      }
    }

    case 'T2-F03-03': {
      const QuantumState = requireExport(mod, 'QuantumState', 'function', '@tsotchkecorp/moonlab');
      const st = await QuantumState.create({ numQubits: 2 });
      st.dispose();
      assert(st.isDisposed === true, 'isDisposed should be true after dispose()');
      st.dispose();
      await assertThrowsMatch(() => st.h(0), /disposed/i, 'post-dispose h(0)');
      await assertThrowsMatch(() => st.reset(), /disposed/i, 'post-dispose reset()');
      await assertThrowsMatch(() => st.getProbabilities(), /disposed/i, 'post-dispose getProbabilities()');
      return { status: 'PASS', detail: 'double-dispose no-op & post-dispose guard verified' };
    }

    case 'T2-F03-04': {
      const required = [
        ['IrCircuit', 'function'],
        ['mlkemKeygen', 'function'],
        ['mlkemEncaps', 'function'],
        ['mlkemDecaps', 'function'],
        ['MlkemLevel', 'object'],
        ['mldsaKeygen', 'function'],
        ['mldsaSign', 'function'],
        ['mldsaVerify', 'function'],
        ['MldsaLevel', 'object'],
        ['lindbladEvolve', 'function'],
      ];
      const missing = required.filter(([n, t]) => typeof mod[n] !== t).map(([n]) => n);
      if (missing.length > 0) {
        return gateMissing(mode, `packages/core K4/K5/K6 exports missing: ${missing.join(', ')}`);
      }

      for (const badQasm of ['', 'INVALID GARBAGE;;;']) {
        await assertThrowsMatch(() => mod.IrCircuit.parseQasm3(badQasm), /./, `parseQasm3("${badQasm}")`);
      }

      const kpKem = await mod.mlkemKeygen(mod.MlkemLevel.MLKEM_768);
      const enc = await mod.mlkemEncaps(mod.MlkemLevel.MLKEM_768, kpKem.publicKey);
      const badCt = new Uint8Array(enc.ciphertext);
      badCt[0] ^= 0xff;
      const ssBad = await mod.mlkemDecaps(mod.MlkemLevel.MLKEM_768, kpKem.secretKey, badCt);
      assert(!Buffer.from(enc.sharedSecret).equals(Buffer.from(ssBad)), 'ML-KEM FO implicit rejection failed');

      const kpDsa = await mod.mldsaKeygen(mod.MldsaLevel.MLDSA_65, new Uint8Array(32).fill(9));
      const sig = await mod.mldsaSign(kpDsa.secretKey, 'tamper-test');
      const badSig = new Uint8Array(sig);
      badSig[0] ^= 0x01;
      assert((await mod.mldsaVerify(kpDsa.publicKey, 'tamper-test', badSig)) === false, 'ML-DSA accepted tampered signature');

      const rho0 = new Float64Array([1, 0, 0, 0, 0, 0, 0, 0]);
      const H0 = new Float64Array(8);
      const rhoOut = await mod.lindbladEvolve({ dim: 2, hamiltonian: H0, collapseOps: [], rhoInit: rho0, dt: 0.05, numSteps: 5 });
      assertClose(rhoOut[0], 1.0, 1e-12, 'gamma=0 purity preservation');
      await assertThrowsMatch(
        () => mod.lindbladEvolve({ dim: 2, hamiltonian: H0, collapseOps: [], rhoInit: rho0, dt: -0.1, numSteps: 5 }),
        /./,
        'negative dt lindbladEvolve'
      );
      return { status: 'PASS', detail: 'WASM K4/K5/K6 invalid QASM3, tampered ML-KEM/ML-DSA, and gamma=0/dt<0 verified' };
    }

    case 'T2-F03-05': {
      const QuantumState = requireExport(mod, 'QuantumState', 'function', '@tsotchkecorp/moonlab');
      const getModule = requireExport(mod, 'getModule', 'function', '@tsotchkecorp/moonlab');
      const moonlabJs = path.join(coreDir, 'dist', 'moonlab.js');
      const moonlabMtJs = path.join(coreDir, 'dist', 'moonlab-mt.js');
      assert(fs.existsSync(moonlabJs) && fs.existsSync(moonlabMtJs), 'dist/moonlab.js and dist/moonlab-mt.js must both exist');
      const origDesc = Object.getOwnPropertyDescriptor(globalThis, 'SharedArrayBuffer');
      let st = null;
      try {
        Object.defineProperty(globalThis, 'SharedArrayBuffer', { value: undefined, configurable: true, writable: true });
        mod.resetModule?.();
        await getModule({ threaded: false });
        st = await QuantumState.create({ numQubits: 2 });
        st.h(0).cnot(0, 1);
        const probs = Array.from(st.getProbabilities());
        assert(probs.length === 4, `expected 4 probabilities, got ${probs.length}`);
        assertClose(probs[0], 0.5, 1e-12, 'SAB-disabled Bell p0');
        assertClose(probs[1], 0.0, 1e-12, 'SAB-disabled Bell p1');
        assertClose(probs[2], 0.0, 1e-12, 'SAB-disabled Bell p2');
        assertClose(probs[3], 0.5, 1e-12, 'SAB-disabled Bell p3');
        const norm = probs.reduce((a, b) => a + b, 0);
        assertClose(norm, 1.0, 1e-12, 'SAB-disabled Bell norm');
        await assertThrowsMatch(() => getModule({ threaded: true }), /./, 'threaded WASM without SharedArrayBuffer');
        return { status: 'PASS', detail: 'WASM single-thread fallback & threaded SAB guard verified' };
      } finally {
        if (st) st.dispose();
        if (origDesc) Object.defineProperty(globalThis, 'SharedArrayBuffer', origDesc);
        mod.resetModule?.();
      }
    }

    default:
      return { status: 'FAIL', detail: `Unknown core JS test id ${id}` };
  }
}

async function runWebGpuTest(id, mode, webgpuDir) {
  if (!fs.existsSync(webgpuDir)) {
    return gateMissing(mode, 'bindings/javascript/packages/webgpu does not exist yet (Lane 2)');
  }
  const distMjs = path.join(webgpuDir, 'dist', 'index.mjs');
  const distJs = path.join(webgpuDir, 'dist', 'index.js');
  const entry = fs.existsSync(distMjs) ? distMjs : (fs.existsSync(distJs) ? distJs : null);
  if (!entry) {
    return gateMissing(mode, '@tsotchkecorp/moonlab-webgpu dist/ not built yet');
  }
  const mod = await import(pathToFileURL(entry).href);

  switch (id) {
    case 'T1-F04-01': {
      const WebGPUQuantumState = requireExport(mod, 'WebGPUQuantumState', 'function', '@tsotchkecorp/moonlab-webgpu');
      const dev = await acquireWebGpuDevice(mod, mode);
      if (dev.unsupported) return { status: 'UNSUPPORTED_PLATFORM', detail: dev.reason };
      const st = await WebGPUQuantumState.create(4, { deviceContext: dev.ctx });
      try {
        st.h(0).cnot(0, 1).cnot(1, 2).cnot(2, 3);
        assert(st.stats.intermediateReadbacks === 0, `unexpected intermediateReadbacks=${st.stats.intermediateReadbacks}`);
        const probs = await st.getProbabilities();
        assertClose(probs[0], 0.5, 1e-10, 'WebGPU 4q GHZ p0');
        assertClose(probs[15], 0.5, 1e-10, 'WebGPU 4q GHZ p15');
        return { status: 'PASS', detail: 'WebGPU 4q GHZ persistent buffer lifecycle (0 intermediate readbacks) verified' };
      } finally {
        st.dispose();
        dev.ctx.dispose();
      }
    }

    case 'T1-F04-02': {
      const splitF64 = requireExport(mod, 'splitF64', 'function', '@tsotchkecorp/moonlab-webgpu');
      const combineDF64 = requireExport(mod, 'combineDF64', 'function', '@tsotchkecorp/moonlab-webgpu');
      const packComplexDF64 = requireExport(mod, 'packComplexDF64', 'function', '@tsotchkecorp/moonlab-webgpu');
      const unpackComplexDF64 = requireExport(mod, 'unpackComplexDF64', 'function', '@tsotchkecorp/moonlab-webgpu');
      const WebGPUQuantumState = requireExport(mod, 'WebGPUQuantumState', 'function', '@tsotchkecorp/moonlab-webgpu');

      for (const x of [Math.PI, -Math.SQRT1_2, 1e-9]) {
        const [hi, lo] = splitF64(x);
        assertClose(combineDF64(hi, lo), x, 1e-14, `df64 split/combine(${x})`);
      }
      const packed = packComplexDF64([{ real: Math.PI / 4, imag: -Math.E / 7 }]);
      const unpacked = unpackComplexDF64(packed);
      assertClose(unpacked[0], Math.PI / 4, 1e-14, 'packComplexDF64 re');
      assertClose(unpacked[1], -Math.E / 7, 1e-14, 'packComplexDF64 im');

      const dev = await acquireWebGpuDevice(mod, mode);
      if (dev.unsupported) return { status: 'UNSUPPORTED_PLATFORM', detail: `df64 CPU ok; GPU adapter unavailable: ${dev.reason}` };
      const st = await WebGPUQuantumState.create(10, { deviceContext: dev.ctx, precision: 'df64' });
      try {
        for (let layer = 0; layer < 20; layer++) {
          for (let q = 0; q < 10; q++) st.rx(q, 0.13 + 0.01 * q).rz(q, -0.21 + 0.02 * layer);
          for (let q = 0; q < 9; q++) st.cnot(q, q + 1);
        }
        const nsq = await st.normSq();
        assertClose(nsq, 1.0, 1e-10, '10q 20-layer df64 normSq');
        return { status: 'PASS', detail: `WebGPU 10q df64 20-layer normSq=${nsq.toFixed(12)} verified` };
      } finally {
        st.dispose();
        dev.ctx.dispose();
      }
    }

    case 'T1-F04-03': {
      const WebGPUQuantumState = requireExport(mod, 'WebGPUQuantumState', 'function', '@tsotchkecorp/moonlab-webgpu');
      const dev = await acquireWebGpuDevice(mod, mode);
      if (dev.unsupported) return { status: 'UNSUPPORTED_PLATFORM', detail: dev.reason };
      const st = await WebGPUQuantumState.create(3, { deviceContext: dev.ctx, precision: 'df64' });
      try {
        st.x(0).y(1).z(2).h(0).s(0).sdg(0).t(1).tdg(1).rx(0, 0.5).ry(1, -0.4).rz(2, 0.3).phase(0, 0.2)
          .u3(1, 0.2, 0.3, 0.4).cnot(0, 1).cz(1, 2).cy(0, 2).swap(0, 2).cphase(0, 1, 0.7)
          .toffoli(0, 1, 2).fredkin(0, 1, 2).mcx([0, 1], 2).mcz([0, 1, 2]).hadamardAll().qft([0, 1, 2]).iqft([0, 1, 2]);
        const nsq = await st.normSq();
        assertClose(nsq, 1.0, 1e-10, 'full 1Q/2Q/3Q gate set normSq');
        st.reset().x(0).x(1).toffoli(0, 1, 2);
        const probs = await st.getProbabilities();
        assertClose(probs[7], 1.0, 1e-10, 'Toffoli |110> -> |111>');
        return { status: 'PASS', detail: 'WebGPU full 1Q/2Q/3Q gate set & Toffoli parity verified' };
      } finally {
        st.dispose();
        dev.ctx.dispose();
      }
    }

    case 'T1-F04-04': {
      const WebGPUQuantumState = requireExport(mod, 'WebGPUQuantumState', 'function', '@tsotchkecorp/moonlab-webgpu');
      requireExport(mod, 'BatchCircuitExecutor', 'function', '@tsotchkecorp/moonlab-webgpu');
      requireExport(mod, 'WebGPUMpsKernels', 'function', '@tsotchkecorp/moonlab-webgpu');
      requireExport(mod, 'PipelineCache', 'function', '@tsotchkecorp/moonlab-webgpu');
      requireExport(mod, 'getAllShaderDescriptors', 'function', '@tsotchkecorp/moonlab-webgpu');
      requireExport(mod, 'DF64_MATH_WGSL', 'string', '@tsotchkecorp/moonlab-webgpu');
      requireExport(mod, 'splitF64', 'function', '@tsotchkecorp/moonlab-webgpu');
      requireExport(mod, 'combineDF64', 'function', '@tsotchkecorp/moonlab-webgpu');
      requireExport(mod, 'packComplexDF64', 'function', '@tsotchkecorp/moonlab-webgpu');
      requireExport(mod, 'unpackComplexDF64', 'function', '@tsotchkecorp/moonlab-webgpu');

      const dev = await acquireWebGpuDevice(mod, mode);
      if (dev.unsupported) return { status: 'UNSUPPORTED_PLATFORM', detail: dev.reason };
      const st = await WebGPUQuantumState.create(3, { deviceContext: dev.ctx, precision: 'df64' });
      try {
        st.x(0).qft([0, 1, 2]).iqft([0, 1, 2]);
        const probs = await st.getProbabilities();
        assertClose(probs[1], 1.0, 1e-10, 'QFT/IQFT roundtrip on |001>');
        st.reset().h(0).cnot(0, 1);
        const shots = await st.sampleShots(1024, 42);
        assert(shots.samples.length === 1024, 'sampleShots length mismatch');
        const pur = await st.purity();
        assertClose(pur, 1.0, 1e-10, 'Bell state purity');
        const ent = await st.entropy();
        assert(Number.isFinite(ent) && ent >= 0.9, `Bell basis entropy=${ent}`);
        return { status: 'PASS', detail: 'WebGPU exports, QFT/IQFT roundtrip, sampleShots, entropy, purity verified' };
      } finally {
        st.dispose();
        dev.ctx.dispose();
      }
    }

    case 'T1-F04-05': {
      const getAllShaderDescriptors = requireExport(mod, 'getAllShaderDescriptors', 'function', '@tsotchkecorp/moonlab-webgpu');
      const reservedArr = requireExport(mod, 'WGSL_RESERVED_WORDS', 'object', '@tsotchkecorp/moonlab-webgpu');
      requireExport(mod, 'DF64_MATH_WGSL', 'string', '@tsotchkecorp/moonlab-webgpu');
      requireExport(mod, 'buildGates1qWgsl', 'function', '@tsotchkecorp/moonlab-webgpu');

      const pkgRequire = createRequire(entry);
      const { WgslReflect } = pkgRequire('wgsl_reflect/wgsl_reflect.module.js');
      const descriptors = getAllShaderDescriptors();
      assert(Array.isArray(descriptors) && descriptors.length >= 16, `expected >= 16 shader descriptors, got ${descriptors?.length}`);
      const reservedSet = new Set(reservedArr);
      for (const shader of descriptors) {
        assert(typeof shader.code === 'string' && shader.code.length > 100, `empty WGSL for ${shader.moduleKey}`);
        const reflect = new WgslReflect(shader.code);
        const computeNames = new Set((reflect.entry?.compute ?? []).map((e) => e.name));
        for (const ep of shader.entryPoints) {
          assert(computeNames.has(ep), `wgsl_reflect missing entryPoint ${ep} in ${shader.moduleKey}:${shader.precision}`);
        }
        const declIds = [
          ...[...shader.code.matchAll(/\b(?:let|var|const|fn|struct)\s+(\w+)/g)].map((m) => m[1]),
          ...[...shader.code.matchAll(/\bvar\s*<[^>]+>\s+(\w+)/g)].map((m) => m[1]),
        ];
        const hits = declIds.filter((idName) => reservedSet.has(idName));
        assert(hits.length === 0, `WGSL reserved keyword collisions in ${shader.moduleKey}: ${hits.join(',')}`);
      }
      return { status: 'PASS', detail: `WGSL AST verified (${descriptors.length} modules via wgsl_reflect, 0 reserved collisions)` };
    }

    case 'T2-F04-01': {
      const createWebGPUDevice = requireExport(mod, 'createWebGPUDevice', 'function', '@tsotchkecorp/moonlab-webgpu');
      requireExport(mod, 'WebGPUQuantumState', 'function', '@tsotchkecorp/moonlab-webgpu');
      requireExport(mod, 'BatchCircuitExecutor', 'function', '@tsotchkecorp/moonlab-webgpu');
      const getAllShaderDescriptors = requireExport(mod, 'getAllShaderDescriptors', 'function', '@tsotchkecorp/moonlab-webgpu');
      requireExport(mod, 'DF64_MATH_WGSL', 'string', '@tsotchkecorp/moonlab-webgpu');
      const splitF64 = requireExport(mod, 'splitF64', 'function', '@tsotchkecorp/moonlab-webgpu');
      const descriptors = getAllShaderDescriptors();
      assert(Array.isArray(descriptors) && descriptors.length >= 16, `expected >= 16 shader descriptors, got ${descriptors?.length}`);
      const sp = splitF64(Math.PI);
      assert(Array.isArray(sp) || (sp && typeof sp.hi === 'number'), 'splitF64 returned invalid shape');
      const origNavDesc = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
      try {
        Object.defineProperty(globalThis, 'navigator', { value: undefined, configurable: true, writable: true });
        try {
          const ctx = await createWebGPUDevice({ forceDawnNode: false });
          ctx.dispose();
          // If Dawn Node is installed on this host, verify an unserviceable adapter config still throws cleanly
          await assertThrowsMatch(
            () => createWebGPUDevice({ forceDawnNode: true, dawnArgs: ['--enable-dawn-features=nonexistent_e2e_flag_check'] }),
            /WebGPU|adapter|dawn|error/i,
            'createWebGPUDevice error contract'
          );
          return { status: 'PASS', detail: 'createWebGPUDevice fallback & missing-adapter Error contract verified' };
        } catch (err) {
          const msg = String(err?.message ?? err);
          assert(/WebGPU unavailable|navigator\.gpu|Failed to acquire WebGPU adapter/i.test(msg), `unexpected error: ${msg}`);
          return { status: 'PASS', detail: `createWebGPUDevice missing-adapter Error verified (${msg.slice(0, 80)})` };
        }
      } finally {
        if (origNavDesc) Object.defineProperty(globalThis, 'navigator', origNavDesc);
      }
    }

    case 'T2-F04-02': {
      const WebGPUQuantumState = requireExport(mod, 'WebGPUQuantumState', 'function', '@tsotchkecorp/moonlab-webgpu');
      for (const badN of [0, -1, 31]) {
        await assertThrowsMatch(() => WebGPUQuantumState.create(badN), /numQubits|range/i, `WebGPUQuantumState.create(${badN})`);
      }
      const dev = await acquireWebGpuDevice(mod, mode);
      if (dev.unsupported) return { status: 'UNSUPPORTED_PLATFORM', detail: dev.reason };
      const st = await WebGPUQuantumState.create(2, { deviceContext: dev.ctx, precision: 'df64' });
      try {
        await assertThrowsMatch(() => st.h(-1), /out of range/i, 'webgpu h(-1)');
        await assertThrowsMatch(() => st.h(2), /out of range/i, 'webgpu h(2)');
        await assertThrowsMatch(() => st.cnot(0, 0), /Duplicate qubit/i, 'webgpu cnot(0,0)');
        if ((1 << 29) * 16 > dev.ctx.capabilities.maxStorageBufferBindingSize) {
          await assertThrowsMatch(
            () => WebGPUQuantumState.create(29, { deviceContext: dev.ctx, precision: 'df64' }),
            /maxStorageBufferBindingSize|range/i,
            'webgpu oversized state'
          );
        }
        return { status: 'PASS', detail: 'WebGPU invalid qubit & storage-binding bounds rejected cleanly' };
      } finally {
        st.dispose();
        dev.ctx.dispose();
      }
    }

    case 'T2-F04-03': {
      const WebGPUQuantumState = requireExport(mod, 'WebGPUQuantumState', 'function', '@tsotchkecorp/moonlab-webgpu');
      const dev = await acquireWebGpuDevice(mod, mode);
      if (dev.unsupported) return { status: 'UNSUPPORTED_PLATFORM', detail: dev.reason };
      const st = await WebGPUQuantumState.create(4, { deviceContext: dev.ctx, precision: 'df64' });
      try {
        st.hadamardAll();
        const amps = await st.getAmplitudes();
        for (let i = 0; i < 16; i++) {
          assertClose(amps[i].real, 0.25, 1e-6, `hadamardAll amp[${i}].re`);
          assertClose(amps[i].imag, 0.0, 1e-6, `hadamardAll amp[${i}].im`);
        }
        const st2 = await WebGPUQuantumState.create(2, { deviceContext: dev.ctx, precision: 'df64' });
        try {
          st2.h(0).rz(0, Math.PI / 3).rx(0, Math.PI / 2);
          const p0 = (await st2.getProbabilities())[0];
          assertClose(p0, (1.0 + Math.sin(Math.PI / 3)) * 0.5, 1e-6, 'WebGPU RZ(+pi/3) RX(pi/2) p0');
        } finally {
          st2.dispose();
        }
        return { status: 'PASS', detail: 'WebGPU hadamardAll + RZ(+pi/3) sign sensitivity verified' };
      } finally {
        st.dispose();
        dev.ctx.dispose();
      }
    }

    case 'T2-F04-04': {
      const WebGPUQuantumState = requireExport(mod, 'WebGPUQuantumState', 'function', '@tsotchkecorp/moonlab-webgpu');
      const dev = await acquireWebGpuDevice(mod, mode);
      if (dev.unsupported) return { status: 'UNSUPPORTED_PLATFORM', detail: dev.reason };
      const st = await WebGPUQuantumState.create(4, { deviceContext: dev.ctx, precision: 'df64' });
      try {
        for (let i = 0; i < 1000; i++) {
          st.rx(0, 0.0137).ry(0, -0.0211);
        }
        const nsq = await st.normSq();
        const pur = await st.purity();
        assertClose(nsq, 1.0, 1e-10, '1000-rotation df64 normSq');
        assertClose(pur, 1.0, 1e-10, '1000-rotation df64 purity');
        return { status: 'PASS', detail: `WebGPU df64 1000-rotation normSq=${nsq.toFixed(12)} verified` };
      } finally {
        st.dispose();
        dev.ctx.dispose();
      }
    }

    case 'T2-F04-05': {
      const WebGPUQuantumState = requireExport(mod, 'WebGPUQuantumState', 'function', '@tsotchkecorp/moonlab-webgpu');
      const dev = await acquireWebGpuDevice(mod, mode);
      if (dev.unsupported) return { status: 'UNSUPPORTED_PLATFORM', detail: dev.reason };
      try {
        for (let i = 0; i < 50; i++) {
          const st = await WebGPUQuantumState.create(4, { deviceContext: dev.ctx });
          st.h(0).cnot(0, 1);
          const probs = await st.getProbabilities();
          assertClose(probs[0], 0.5, 1e-10, `session ${i} p0`);
          st.dispose();
          st.dispose();
          await assertThrowsMatch(() => st.h(0), /disposed/i, `session ${i} post-dispose h(0)`);
        }
        return { status: 'PASS', detail: 'WebGPU 50-session dispose loop, double-dispose & UAF guard verified' };
      } finally {
        dev.ctx.dispose();
      }
    }

    default:
      return { status: 'FAIL', detail: `Unknown WebGPU JS test id ${id}` };
  }
}

async function runNodeTest(id, mode, nodeDir) {
  if (!fs.existsSync(nodeDir)) {
    return gateMissing(mode, 'bindings/javascript/packages/node does not exist yet (Lane 2)');
  }
  const distJs = path.join(nodeDir, 'dist', 'index.js');
  const distMjs = path.join(nodeDir, 'dist', 'index.mjs');
  const entry = fs.existsSync(distJs) ? distJs : (fs.existsSync(distMjs) ? distMjs : null);
  if (!entry) {
    return gateMissing(mode, '@tsotchkecorp/moonlab-node dist/ or .node addon not built yet');
  }
  let mod;
  try {
    mod = entry.endsWith('.mjs') ? await import(pathToFileURL(entry).href) : require(entry);
  } catch (err) {
    return gateMissing(mode, `moonlab-node native addon load failed: ${err.message}`);
  }

  switch (id) {
    case 'T1-F05-01': {
      const QuantumState = requireExport(mod, 'QuantumState', 'function', '@tsotchkecorp/moonlab-node');
      const st = QuantumState.createSync(3);
      try {
        st.h(0).cnot(0, 1).rx(2, 0.7).rz(2, -0.4).h(2);
        const amps = st.getAmplitudes();
        assert(amps instanceof Float64Array && amps.length === 16, 'getAmplitudes must return Float64Array(16)');
        // Verify exact analytical probabilities & correlationZZ(0,1)=1
        assertClose(st.correlationZZ(0, 1), 1.0, 1e-12, 'Node Bell <Z0Z1>');
        assertClose(st.expectationZ(0), 0.0, 1e-12, 'Node Bell <Z0>');
        const cl = st.clone();
        try {
          assertClose(st.fidelity(cl), 1.0, 1e-12, 'Node fidelity(clone)');
        } finally {
          cl.dispose();
        }
        // Verify RZ phase sensitivity via X/Y on qubit 2
        const st2 = QuantumState.createSync(1);
        try {
          st2.h(0).rz(0, Math.PI / 3).rx(0, Math.PI / 2);
          assertClose(st2.expectationZ(0), Math.sin(Math.PI / 3), 1e-12, 'Node RZ(+pi/3) RX(pi/2)');
        } finally {
          st2.dispose();
        }
        return { status: 'PASS', detail: 'Node QuantumState complex128 amplitudes, fidelity & RZ phase verified' };
      } finally {
        st.dispose();
      }
    }

    case 'T1-F05-02': {
      const QuantumState = requireExport(mod, 'QuantumState', 'function', '@tsotchkecorp/moonlab-node');
      const getRuntimeCapabilities = requireExport(mod, 'getRuntimeCapabilities', 'function', '@tsotchkecorp/moonlab-node');
      const caps = getRuntimeCapabilities();
      assert(caps.maxQubits >= 27, `expected native maxQubits >= 27, got ${caps.maxQubits}`);
      const freeRam = os.freemem();
      const nq = freeRam > 9 * 1024 ** 3 ? 28 : 27;
      if (freeRam < 3.0 * 1024 ** 3) {
        return { status: 'FAIL', detail: `Insufficient free RAM (${(freeRam / 1024 ** 3).toFixed(2)} GiB) for >2GB native state allocation` };
      }
      const st = QuantumState.createSync(nq);
      try {
        st.h(0).cnot(0, nq - 1);
        assertClose(st.probability(0n), 0.5, 1e-12, `${nq}q GHZ p0`);
        assertClose(st.probability((1n << BigInt(nq)) - 1n), 0.5, 1e-12, `${nq}q GHZ p_last`);
        await assertThrowsMatch(() => st.getAmplitudes(), RangeError, 'getAmplitudes > 26q');
        return { status: 'PASS', detail: `Node ${nq}q native state (>${(1 << (nq - 26))} GiB) allocated & verified` };
      } finally {
        st.dispose();
      }
    }

    case 'T1-F05-03': {
      const req = [
        ['NonDenseState', 'function'],
        ['StateRep', 'object'],
        ['PauliSum', 'function'],
        ['spdTfim2dQuench', 'function'],
        ['planContraction', 'function'],
        ['mpdoTruncatePositive', 'function'],
        ['Ipeps', 'function'],
        ['Qtci', 'function'],
      ];
      for (const [n, t] of req) requireExport(mod, n, t, '@tsotchkecorp/moonlab-node');

      const nd = mod.NonDenseState.create(6, mod.StateRep.SPARSE);
      try {
        nd.h(0).cnot(0, 1);
        assertClose(nd.normSq(), 1.0, 1e-10, 'Node NonDenseState normSq');
        assertClose(nd.expectationPauli([0, 1], ['Z', 'Z']), 1.0, 1e-10, 'Node NonDenseState <Z0Z1>');
      } finally {
        nd.dispose();
      }

      const qRes = mod.spdTfim2dQuench(2, 2, 1.0, 0.5, 0.05, 2, 0.0, { qubits: [0], paulis: ['Z'] });
      assert(Number.isFinite(qRes.expectation), `Node spdTfim2dQuench non-finite: ${qRes.expectation}`);

      const plan = mod.planContraction([2, 2, 2], [[0, 1], [1, 2]], [0, 2]);
      assert(plan.totalFlops > 0 && plan.numSteps >= 1, 'Node planContraction failed');

      const trunc = mod.mpdoTruncatePositive(2, 2, new Float64Array([1, 0, 0, 0, 0, 0, 0, 0]), 2);
      assertClose(trunc.traceValue, 1.0, 1e-10, 'Node mpdoTruncatePositive trace');

      const ip = mod.Ipeps.create(2, 2);
      try {
        ip.setProduct(0.0);
        const ex = ip.ctmrgExpect(1.0, 0.5, 2);
        assert(Number.isFinite(ex.energyPerSite), 'Node Ipeps energyPerSite non-finite');
      } finally {
        ip.dispose();
      }

      const qtci = mod.Qtci.build((x) => Math.sin(x), 0.0, Math.PI, 6, 8, 1e-5);
      try {
        assertClose(qtci.integrate(), 2.0, 1e-2, 'Node Qtci sin integral');
      } finally {
        qtci.dispose();
      }

      return { status: 'PASS', detail: 'Node K0-K2 native N-API exports verified' };
    }

    case 'T1-F05-04': {
      const req = [
        ['lindbladEvolve', 'function'],
        ['grapeOptimize', 'function'],
        ['qfiDensityMatrix', 'function'],
        ['ParityMatrix', 'function'],
        ['QldpcDecoderKind', 'object'],
        ['MwpmDecoder', 'function'],
        ['StimDem', 'function'],
        ['IrCircuit', 'function'],
        ['NonDenseState', 'function'],
        ['StateRep', 'object'],
        ['MlKem', 'object'],
        ['MlDsa', 'object'],
        ['SlhDsa', 'object'],
        ['SlhDsaLevel', 'object'],
        ['FnDsa', 'object'],
        ['Hqc', 'object'],
        ['eatDiqrngCertify', 'function'],
        ['qrngBytes', 'function'],
        ['qrngGetStatus', 'function'],
      ];
      for (const [n, t] of req) requireExport(mod, n, t, '@tsotchkecorp/moonlab-node');

      const pm = mod.ParityMatrix.steane713();
      try {
        const syn = pm.syndrome(new Uint8Array([0, 0, 1, 0, 0, 0, 0]));
        const dec = pm.decode(syn, new Float64Array(7).fill(0.05), { kind: mod.QldpcDecoderKind.BP_OSD_0 });
        assert(dec.converged && dec.correction[2] === 1, 'Node Steane decode failed');
      } finally {
        pm.dispose();
      }

      const dem = mod.StimDem.parse('error(0.01) D0\nerror(0.01) D0 D1 L0\n');
      try {
        const info = dem.info();
        const edges = dem.edges();
        const mwpm = mod.MwpmDecoder.create(info.numDetectors, info.numObservables, edges.edgeA, edges.edgeB, edges.edgeWeights, edges.edgeObs);
        try {
          const mw = mwpm.decodeBatch(new Uint8Array([1, 1]), 1, 1);
          assert(mw.weights[0] > 0.0, 'Node MWPM weight invalid');
        } finally {
          mwpm.dispose();
        }
      } finally {
        dem.dispose();
      }

      const ir = mod.IrCircuit.parseQasm3('OPENQASM 3.0; qubit[2] q; h q[0]; cx q[0], q[1]; t q[0]; tdg q[0];');
      const opt = ir.optimizeZx();
      const nd = mod.NonDenseState.create(2, mod.StateRep.SPARSE);
      try {
        opt.circuit.executeK0(nd);
        assertClose(nd.normSq(), 1.0, 1e-10, 'Node IrCircuit executeK0');
        assert(ir.checkEquivalence(opt.circuit).equivalent === true, 'Node QCEC failed');
      } finally {
        nd.dispose();
        opt.circuit.dispose();
        ir.dispose();
      }

      const kpKem = mod.MlKem.keygen(768);
      const encKem = mod.MlKem.encaps(768, kpKem.publicKey);
      const ssKem = mod.MlKem.decaps(768, encKem.ciphertext, kpKem.secretKey);
      assert(Buffer.from(encKem.sharedSecret).equals(Buffer.from(ssKem)), 'Node ML-KEM-768 mismatch');

      const msg = Buffer.from('moonlab-node-pqc');
      const kpDsa = mod.MlDsa.keygen(65, new Uint8Array(32).fill(5));
      const sigDsa = mod.MlDsa.sign(kpDsa.secretKey, msg);
      assert(mod.MlDsa.verify(kpDsa.publicKey, msg, sigDsa) === true, 'Node ML-DSA-65 verify failed');

      const kpSlh = mod.SlhDsa.keygen(mod.SlhDsaLevel.SLHDSA_128F, new Uint8Array(48).fill(3));
      const sigSlh = mod.SlhDsa.sign(kpSlh.secretKey, msg);
      assert(mod.SlhDsa.verify(kpSlh.publicKey, msg, sigSlh) === true, 'Node SLH-DSA verify failed');

      const kpFn = mod.FnDsa.keygen(512, new Uint8Array(32).fill(4));
      const sigFn = mod.FnDsa.sign(kpFn.secretKey, msg);
      assert(mod.FnDsa.verify(kpFn.publicKey, msg, sigFn) === true, 'Node FN-DSA verify failed');

      const kpHqc = mod.Hqc.keygen(128, new Uint8Array(32).fill(6));
      const encHqc = mod.Hqc.encaps(kpHqc.publicKey, new Uint8Array(32).fill(8));
      const ssHqc = mod.Hqc.decaps(kpHqc.secretKey, encHqc.ciphertext);
      assert(Buffer.from(encHqc.sharedSecret).equals(Buffer.from(ssHqc)), 'Node HQC-128 mismatch');

      const rnd = mod.qrngBytes(32);
      assert(rnd.length === 32 && rnd.some((b) => b !== 0), 'Node qrngBytes invalid');
      const qst = mod.qrngGetStatus();
      assert(typeof qst.conditionedRequests === 'number', 'Node qrngGetStatus invalid');
      const eat = mod.eatDiqrngCertify(2.8, 100000, 1e-6, 1e-6);
      assert(eat.bellViolated === true && eat.certifiedMinEntropyBits > 0, 'Node EAT DI-QRNG failed');

      return { status: 'PASS', detail: 'Node K3-K6 native N-API exports verified (QEC, IR/ZX, ML-KEM, ML/SLH/FN-DSA, HQC, QRNG/EAT)' };
    }

    case 'T1-F05-05': {
      for (const ns of ['tcad', 'materials', 'chemistry', 'sciml', 'netHepBio', 'ml']) {
        requireExport(mod, ns, 'object', '@tsotchkecorp/moonlab-node');
      }
      const PauliSum = requireExport(mod, 'PauliSum', 'function', '@tsotchkecorp/moonlab-node');

      const tr = mod.tcad.transmonSolve(20.0, 0.25, 0.0, 15);
      assert(Number.isFinite(tr.anharmonicityGhz) && tr.anharmonicityGhz < 0, 'Node transmonSolve invalid');

      const dm = mod.materials.dmftHubbardBethe(0.5, 1.0, 20.0, 64, 30);
      assert(Number.isFinite(dm.quasiparticleWeightZ) && dm.quasiparticleWeightZ > 0.5, 'Node dmftHubbardBethe invalid');

      const H = PauliSum.create(2, 4);
      try {
        H.add([], [], -0.5).add([0], ['Z'], 0.4).add([1], ['Z'], -0.4);
        const sqd = mod.chemistry.sqdSolve(H, 1, new BigUint64Array([1n, 2n]));
        assert(Number.isFinite(sqd.groundEnergy), 'Node sqdSolve invalid');
      } finally {
        H.dispose();
      }

      const qsp = mod.sciml.qspEvalWx(0.5, new Float64Array([0, 0, 0]));
      assertClose(qsp.real, -0.5, 1e-10, 'Node qspEvalWx');

      const qkd = mod.netHepBio.netQkdRates(10.0, 0.2, 0.01, 1e-6);
      assert(Number.isFinite(qkd.plobRepeaterlessBound) && qkd.plobRepeaterlessBound > 0, 'Node netQkdRates invalid');

      const qnn = mod.ml.qnnForwardBackwardBatch(
        1, 2, 1,
        new Float64Array([0.3, -0.2]),
        new Float64Array([0.1, 0.2, 0.3, 0.4]),
        new Float64Array([1.0, 0.5])
      );
      assert(qnn.expectations.length === 2 && qnn.gradParams && qnn.gradParams.length === 4, 'Node qnnForwardBackwardBatch invalid');
      const hvp = mod.ml.qnnHvp(2, 1, new Float64Array([0.3, -0.2]), new Float64Array([0.1, 0.2, 0.3, 0.4]), new Float64Array([1, 0, 0, 0]));
      assert(hvp.length === 4 && Number.isFinite(hvp[0]), 'Node qnnHvp invalid');

      return { status: 'PASS', detail: 'Node D2-D11 native N-API namespaces verified' };
    }

    case 'T2-F05-01': {
      const QuantumState = requireExport(mod, 'QuantumState', 'function', '@tsotchkecorp/moonlab-node');
      for (const bad of [0, -1, 33, 'abc']) {
        await assertThrowsMatch(() => QuantumState.createSync(bad), /./, `QuantumState.createSync(${bad})`);
      }
      const st = QuantumState.createSync(2);
      try {
        await assertThrowsMatch(() => st.h(-1), /./, 'Node h(-1)');
        await assertThrowsMatch(() => st.h(99), /./, 'Node h(99)');
        await assertThrowsMatch(() => st.cnot(0, 0), /./, 'Node cnot(0,0)');
        await assertThrowsMatch(() => st.expectationZ('bad'), /./, 'Node expectationZ("bad")');
        return { status: 'PASS', detail: 'Node QuantumState invalid qubit & type args rejected' };
      } finally {
        st.dispose();
      }
    }

    case 'T2-F05-02': {
      const QuantumState = requireExport(mod, 'QuantumState', 'function', '@tsotchkecorp/moonlab-node');
      const st = QuantumState.createSync(2);
      try {
        await assertThrowsMatch(() => st.setAmplitudes(new Float64Array(6)), RangeError, 'setAmplitudes length 6 != 8');
        await assertThrowsMatch(() => st.setAmplitudes(new Int32Array(8)), TypeError, 'setAmplitudes Int32Array');
        await assertThrowsMatch(
          () => st.sampleBatch(10, { randomValues: new Float64Array(5) }),
          /RangeError|TypeError|length|random/i,
          'sampleBatch mismatched randomValues'
        );
        return { status: 'PASS', detail: 'Node TypedArray length & type mismatch rejections verified' };
      } finally {
        st.dispose();
      }
    }

    case 'T2-F05-03': {
      const QuantumState = requireExport(mod, 'QuantumState', 'function', '@tsotchkecorp/moonlab-node');
      const NoiseChannelKind = requireExport(mod, 'NoiseChannelKind', 'object', '@tsotchkecorp/moonlab-node');
      const eatDiqrngCertify = requireExport(mod, 'eatDiqrngCertify', 'function', '@tsotchkecorp/moonlab-node');
      const st = QuantumState.createSync(2);
      try {
        await assertThrowsMatch(() => st.measureQubit(0, Number.NaN), RangeError, 'measureQubit(0, NaN)');
        await assertThrowsMatch(() => st.measureAll(Number.NaN), RangeError, 'measureAll(NaN)');
        await assertThrowsMatch(() => eatDiqrngCertify(2.8, 100000, 1.5, 1e-6), /./, 'eatDiqrngCertify eps>=1');
        await assertThrowsMatch(() => eatDiqrngCertify(Number.NaN, 100000, 1e-6, 1e-6), /./, 'eatDiqrngCertify NaN');
        await assertThrowsMatch(() => st.applyNoise(999, 0, 0.1, 0.5), RangeError, 'applyNoise invalid channel');
        await assertThrowsMatch(() => st.applyNoise(NoiseChannelKind.DEPOLARIZING, 0, 1.5, 0.5), /./, 'applyNoise p=1.5');
        return { status: 'PASS', detail: 'Node NaN/Inf, invalid channel & p>=1.0 boundary handling verified' };
      } finally {
        st.dispose();
      }
    }

    case 'T2-F05-04': {
      const QuantumState = requireExport(mod, 'QuantumState', 'function', '@tsotchkecorp/moonlab-node');
      for (let i = 0; i < 1000; i++) {
        const s = QuantumState.createSync(4);
        s.h(0);
        if (i % 2 === 0) {
          s.dispose();
          s.dispose();
          await assertThrowsMatch(() => s.h(0), /disposed|invalid/i, `iter ${i} post-dispose h(0)`);
        }
      }
      if (typeof globalThis.gc === 'function') globalThis.gc();
      return { status: 'PASS', detail: '1000 Node QuantumState GC/dispose/double-free/UAF safety verified' };
    }

    case 'T2-F05-05': {
      requireExport(mod, 'QuantumState', 'function', '@tsotchkecorp/moonlab-node');
      requireExport(mod, 'MlKem', 'object', '@tsotchkecorp/moonlab-node');
      requireExport(mod, 'qrngBytes', 'function', '@tsotchkecorp/moonlab-node');

      const workerCode = `
        const { parentPort, workerData } = require('node:worker_threads');
        const mod = require(workerData.entry);
        const { QuantumState, MlKem, qrngBytes } = mod;
        for (let i = 0; i < 50; i++) {
          const st = QuantumState.createSync(5);
          st.h(0).cnot(0, 1).cnot(1, 2).cnot(2, 3).cnot(3, 4);
          const zz = st.correlationZZ(0, 4);
          st.dispose();
          if (Math.abs(zz - 1.0) > 1e-12) throw new Error('GHZ zz=' + zz);
          const kp = MlKem.keygen(768);
          const enc = MlKem.encaps(768, kp.publicKey);
          const ss = MlKem.decaps(768, enc.ciphertext, kp.secretKey);
          if (!Buffer.from(enc.sharedSecret).equals(Buffer.from(ss))) throw new Error('ML-KEM mismatch');
          const rnd = qrngBytes(64);
          if (!rnd || rnd.length !== 64 || !rnd.some((b) => b !== 0)) throw new Error('qrngBytes invalid');
        }
        parentPort.postMessage({ ok: true, iters: 50 });
      `;
      const workers = Array.from({ length: 4 }, () => new Promise((resolve, reject) => {
        const w = new Worker(workerCode, { eval: true, workerData: { entry } });
        w.on('message', resolve);
        w.on('error', reject);
        w.on('exit', (code) => {
          if (code !== 0) reject(new Error(`worker exited with code ${code}`));
        });
      }));
      const res = await Promise.all(workers);
      assert(res.length === 4 && res.every((r) => r && r.ok), 'worker_threads check failed');
      return { status: 'PASS', detail: '4 concurrent worker_threads x 50 QRNG/ML-KEM/5q-GHZ iterations verified' };
    }

    default:
      return { status: 'FAIL', detail: `Unknown Node JS test id ${id}` };
  }
}

async function main() {
  const args = parseArgs(process.argv);
  const pkgBase = path.join(args.root, 'bindings', 'javascript', 'packages');
  let res;
  if (!args.test) {
    res = { status: 'FAIL', detail: 'missing --test argument' };
  } else if (args.test.startsWith('T1-F03-') || args.test.startsWith('T2-F03-')) {
    res = await runCoreTest(args.test, args.mode, path.join(pkgBase, 'core'));
  } else if (args.test.startsWith('T1-F04-') || args.test.startsWith('T2-F04-')) {
    res = await runWebGpuTest(args.test, args.mode, path.join(pkgBase, 'webgpu'));
  } else if (args.test.startsWith('T1-F05-') || args.test.startsWith('T2-F05-')) {
    res = await runNodeTest(args.test, args.mode, path.join(pkgBase, 'node'));
  } else {
    res = { status: 'FAIL', detail: `unknown JS test id ${args.test}` };
  }
  console.log(JSON.stringify(res));
  process.exit(res.status === 'FAIL' ? 1 : 0);
}

main().catch((err) => {
  console.log(JSON.stringify({ status: 'FAIL', detail: String(err && err.stack ? err.stack : err) }));
  process.exit(1);
});
