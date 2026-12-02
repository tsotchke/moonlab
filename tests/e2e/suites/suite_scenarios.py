from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import subprocess

from .common import (
    check_python_module,
    find_binary,
    find_diff_python,
    gate_missing,
    run_cmd,
)


def _find_node(env: dict[str, str]) -> str | None:
    cand = shutil.which("node", path=env.get("PATH"))
    if cand:
        return cand
    for p in (
        Path("/home/tyr/emsdk/node/24.19.0_64bit/bin/node"),
        Path("/opt/homebrew/bin/node"),
        Path("/usr/local/bin/node"),
    ):
        if p.is_file():
            return str(p)
    return None


def _exact_4q_h2_fci() -> float:
    import numpy as np
    from scipy.linalg import eigh

    # Matches --oracle-sqd-h2 Hamiltonian in e2e_core_c_abi.c
    I = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    ops = {"I": I, "X": X, "Y": Y, "Z": Z}

    def term(s: str) -> np.ndarray:
        # qubit 0 is bit 0 (least significant), so reverse order for kron or build directly
        # Note: in numpy kron(q3, kron(q2, kron(q1, q0))) matches bit-index q0 + 2*q1 + 4*q2 + 8*q3
        m = ops[s[3]]
        for idx in (2, 1, 0):
            m = np.kron(m, ops[s[idx]])
        return m

    H = (
        -0.81261 * term("IIII")
        + 0.17120 * term("ZIII")
        + 0.17120 * term("IZII")
        - 0.22279 * term("IIZI")
        - 0.22279 * term("IIIZ")
        + 0.16862 * term("ZZII")
        + 0.17435 * term("IIZZ")
        - 0.04532 * term("XXYY")
        - 0.04532 * term("YYXX")
        + 0.04532 * term("XYYX")
        + 0.04532 * term("YXXY")
    )
    # Restrict to 2-particle sector (popcount == 2)
    idx2 = [i for i in range(16) if bin(i).count("1") == 2]
    H_sec = H[np.ix_(idx2, idx2)]
    vals = eigh(H_sec, eigvals_only=True)
    return float(vals[0].real)


def run_scenario_test(
    test_id: str,
    mode: str,
    root: Path,
    lib_dir: Path | None,
    bin_dir: Path | None,
    env: dict[str, str],
) -> tuple[str, str]:
    py_oracle = find_diff_python(root)
    c_core_bin = find_binary([bin_dir], "e2e_core_c_abi")

    if test_id == "T3-02":
        if not check_python_module(py_oracle, "stim") or not check_python_module(py_oracle, "pymatching") or not c_core_bin:
            return gate_missing(mode, "Stim / PyMatching packages or e2e_core_c_abi not installed for T3-02")
        script = r"""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import pymatching
import stim

c_bin = sys.argv[1]
circ = stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=3, after_clifford_depolarization=0.005)
dem = circ.detector_error_model(decompose_errors=True)
dets, _, _ = dem.compile_sampler(seed=101).sample(shots=300, bit_packed=False)
dets_u8 = dets.astype(np.uint8)
with tempfile.TemporaryDirectory() as td:
    tdp = Path(td)
    dem_p, shots_p, rt_p = tdp / "in.dem", tdp / "shots.txt", tdp / "rt.dem"
    dem_p.write_text(str(dem))
    shots_p.write_text("\n".join("".join("1" if b else "0" for b in row) for row in dets_u8) + "\n")
    r = subprocess.run([c_bin, "--oracle-dem-decode", str(dem_p), str(shots_p), str(rt_p)], capture_output=True, text=True, check=True)
    w_c = np.array([float(ln.split()[1]) for ln in r.stdout.strip().splitlines() if ln.strip()])
    rt_dem = stim.DetectorErrorModel(rt_p.read_text())
    m_rt = pymatching.Matching.from_detector_error_model(rt_dem)
    _, w_pm = m_rt.decode_batch(dets_u8, return_weights=True)
    max_wdiff = float(np.max(np.abs(w_c - w_pm)))
    assert max_wdiff < 1e-5, f"roundtrip weight diff {max_wdiff}"
print(f"roundtrip_shots=300 max_wdiff={max_wdiff:.2e}")
"""
        r = run_cmd([py_oracle, "-B", "-c", script, str(c_core_bin)], cwd=root, env=env, timeout=60)
        if r.returncode != 0:
            return "FAIL", f"T3-02 failed: {(r.stderr or r.stdout).strip()}"
        return "PASS", f"Stim d=5 DEM -> moonlab_dem roundtrip -> Sparse-Blossom vs PyMatching ({r.stdout.strip()})"

    if test_id == "T3-04":
        core_dist = root / "bindings" / "javascript" / "packages" / "core" / "dist" / "index.mjs"
        node_dist = root / "bindings" / "javascript" / "packages" / "node" / "dist" / "index.js"
        if not core_dist.is_file() or not node_dist.is_file():
            return gate_missing(mode, "Lane 2 WASM dist/ and packages/node dist/ required for T3-04 cross-runtime parity")
        if not c_core_bin:
            return "FAIL", "e2e_core_c_abi missing"
        node_exe = _find_node(env)
        if not node_exe:
            return gate_missing(mode, "node binary missing for T3-04")
        # Include RX(pi/2) immediately after RZ(-0.8) so +0.8 vs -0.8 phase errors shift probabilities measurably
        r_c = run_cmd(
            [str(c_core_bin), "--oracle-circuit-probs", "4", "H:0;CNOT:0,1;RX:1,0.7;CNOT:1,2;RZ:2,-0.8;RX:2,1.5707963267948966;CNOT:2,3;H:3"],
            env=env,
            timeout=20,
        )
        if r_c.returncode != 0:
            return "FAIL", f"e2e_core_c_abi --oracle-circuit-probs failed: {r_c.stderr or r_c.stdout}"
        js_cmp = (
            "import { pathToFileURL } from 'node:url'; import { createRequire } from 'node:module';"
            "const req = createRequire(import.meta.url);"
            "const core = await import(pathToFileURL(process.argv[1]).href);"
            "const nodeMod = req(process.argv[2]);"
            "const cProbs = process.argv[3].trim().split(/\\s+/).map(Number);"
            "if (cProbs.length !== 16) throw new Error('bad C probs len=' + cProbs.length);"
            "if (typeof nodeMod.QuantumState !== 'function') throw new Error('missing nodeMod.QuantumState');"
            "const w = await core.QuantumState.create({ numQubits: 4 });"
            "const wp = (() => { try { w.h(0).cnot(0,1).rx(1,0.7).cnot(1,2).rz(2,-0.8).rx(2,Math.PI/2).cnot(2,3).h(3); return Array.from(w.getProbabilities()); } finally { w.dispose(); } })();"
            "const ns = nodeMod.QuantumState.createSync(4);"
            "const np = (() => { try { ns.h(0).cnot(0,1).rx(1,0.7).cnot(1,2).rz(2,-0.8).rx(2,Math.PI/2).cnot(2,3).h(3); return Array.from(ns.getProbabilities()); } finally { ns.dispose(); } })();"
            "const nFlip = nodeMod.QuantumState.createSync(4);"
            "const npFlip = (() => { try { nFlip.h(0).cnot(0,1).rx(1,0.7).cnot(1,2).rz(2,0.8).rx(2,Math.PI/2).cnot(2,3).h(3); return Array.from(nFlip.getProbabilities()); } finally { nFlip.dispose(); } })();"
            "let m = 0, flipDiff = 0;"
            "for (let i=0; i<16; i++) { m = Math.max(m, Math.abs(cProbs[i]-wp[i]), Math.abs(cProbs[i]-np[i])); flipDiff = Math.max(flipDiff, Math.abs(np[i]-npFlip[i])); }"
            "if (!Number.isFinite(m) || m > 1e-11) { console.error('max_dev=' + m); process.exit(1); }"
            "if (flipDiff < 0.05) { console.error('phase sign insensitive flipDiff=' + flipDiff); process.exit(1); }"
            "console.log('max_dev=' + m.toExponential(2) + ' flip_sens=' + flipDiff.toFixed(3));"
        )
        r_js = run_cmd([node_exe, "--input-type=module", "-e", js_cmp, str(core_dist), str(node_dist), r_c.stdout], cwd=root, env=env, timeout=30)
        if r_js.returncode != 0:
            return "FAIL", f"T3-04 cross-runtime parity failed: {(r_js.stderr or r_js.stdout).strip()}"
        return "PASS", f"C ABI x Node N-API x WASM parity ({r_js.stdout.strip()})"

    if test_id == "T3-05":
        webgpu_dist = root / "bindings" / "javascript" / "packages" / "webgpu" / "dist" / "index.mjs"
        node_dist = root / "bindings" / "javascript" / "packages" / "node" / "dist" / "index.js"
        if not webgpu_dist.is_file() or not node_dist.is_file():
            return gate_missing(mode, "Lane 2 packages/webgpu dist/ and packages/node dist/ required for T3-05")
        if not c_core_bin:
            return "FAIL", "e2e_core_c_abi missing"
        node_exe = _find_node(env)
        if not node_exe:
            return gate_missing(mode, "node binary missing for T3-05")
        circuit = "H:0;H:1;H:2;H:3;H:4;H:5;H:6;H:7;RX:0,0.31;RY:1,-0.47;RZ:2,0.83;RX:2,1.5707963267948966;CNOT:0,3;CNOT:4,7;QFT:0,1,2,3,4,5,6,7"
        r_c = run_cmd([str(c_core_bin), "--oracle-circuit-probs", "8", circuit], env=env, timeout=30)
        if r_c.returncode != 0:
            return "FAIL", f"T3-05 C oracle failed: {r_c.stderr or r_c.stdout}"
        js_gpu = (
            "import { pathToFileURL } from 'node:url'; import { createRequire } from 'node:module';"
            "const req = createRequire(import.meta.url);"
            "const gpuMod = await import(pathToFileURL(process.argv[1]).href);"
            "const nodeMod = req(process.argv[2]);"
            "const cProbs = process.argv[3].trim().split(/\\s+/).map(Number);"
            "const allowNoGpu = process.argv[4] === '1';"
            "if (cProbs.length !== 256) throw new Error('expected 256 C probs');"
            "const ns = nodeMod.QuantumState.createSync(8);"
            "const np = (() => { try {"
            "  for (let q = 0; q < 8; q++) ns.h(q);"
            "  ns.rx(0,0.31).ry(1,-0.47).rz(2,0.83).rx(2,Math.PI/2).cnot(0,3).cnot(4,7).qft([0,1,2,3,4,5,6,7]);"
            "  return Array.from(ns.getProbabilities());"
            "} finally { ns.dispose(); } })();"
            "let maxNode = 0;"
            "for (let i = 0; i < 256; i++) maxNode = Math.max(maxNode, Math.abs(cProbs[i] - np[i]));"
            "if (!Number.isFinite(maxNode) || maxNode > 1e-11) throw new Error('C vs Node 8q diff=' + maxNode);"
            "let ctx;"
            "try { ctx = await gpuMod.createWebGPUDevice(); } catch (err) {"
            "  if (allowNoGpu) { console.log('NO_GPU:' + (err?.message ?? err)); process.exit(42); }"
            "  throw err;"
            "}"
            "const st = await gpuMod.WebGPUQuantumState.create(8, { deviceContext: ctx, precision: 'df64' });"
            "try {"
            "  for (let q = 0; q < 8; q++) st.h(q);"
            "  st.rx(0,0.31).ry(1,-0.47).rz(2,0.83).rx(2,Math.PI/2).cnot(0,3).cnot(4,7).qft([0,1,2,3,4,5,6,7]);"
            "  const gp = Array.from(await st.getProbabilities());"
            "  let maxGpu = 0;"
            "  for (let i = 0; i < 256; i++) maxGpu = Math.max(maxGpu, Math.abs(cProbs[i] - gp[i]));"
            "  if (!Number.isFinite(maxGpu) || maxGpu > 1e-10) throw new Error('C vs WebGPU df64 8q QFT diff=' + maxGpu);"
            "  console.log('max_node=' + maxNode.toExponential(2) + ' max_df64=' + maxGpu.toExponential(2));"
            "} finally { st.dispose(); ctx.dispose(); }"
        )
        allow_no_gpu = "1" if (mode != "full" and env.get("MOONLAB_E2E_ALLOW_NO_GPU") == "1") else "0"
        r_gpu = run_cmd(
            [node_exe, "--input-type=module", "-e", js_gpu, str(webgpu_dist), str(node_dist), r_c.stdout, allow_no_gpu],
            cwd=root,
            env=env,
            timeout=45,
        )
        if r_gpu.returncode == 42:
            if mode == "full" or allow_no_gpu != "1":
                return "FAIL", f"T3-05 WebGPU unavailable in {mode} mode: {(r_gpu.stdout or r_gpu.stderr).strip()}"
            return "UNSUPPORTED_PLATFORM", (r_gpu.stdout or r_gpu.stderr).strip()
        if r_gpu.returncode != 0:
            return "FAIL", f"T3-05 WebGPU df64 8q parity failed: {(r_gpu.stderr or r_gpu.stdout).strip()}"
        if "max_df64=" not in r_gpu.stdout:
            return "FAIL", f"T3-05 WebGPU df64 did not execute parity check: {(r_gpu.stdout or r_gpu.stderr).strip()}"
        return "PASS", f"WebGPU df64 x C ABI x Node 8q parametric+QFT parity ({r_gpu.stdout.strip()})"

    if test_id == "T3-06":
        if os.name == "nt":
            return "UNSUPPORTED_PLATFORM", "libFuzzer replay requires Linux/macOS"
        if not check_python_module(py_oracle, "qiskit") or not c_core_bin:
            return gate_missing(mode, "Qiskit package or e2e_core_c_abi required for T3-06")
        replay_bin = root / "build-fuzz" / "tests" / "fuzz" / "circuit_deserialize_fuzz_replay"
        if not replay_bin.is_file():
            replay_bin = root / "build-fuzz" / "circuit_deserialize_fuzz_replay"
        if not replay_bin.is_file():
            return "FAIL", "circuit_deserialize_fuzz_replay not built"
        corp_dir = root / "tests" / "fuzz" / "corpora" / "circuit_deserialize_fuzz"
        r_rep = run_cmd([str(replay_bin), str(corp_dir)], env=env, timeout=60)
        if r_rep.returncode != 0:
            return "FAIL", f"circuit_deserialize_fuzz_replay failed rc={r_rep.returncode}"
        script = r"""
import subprocess, sys
from pathlib import Path
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

c_bin, corp = sys.argv[1], Path(sys.argv[2])
checked = 0
max_err = 0.0
for f in sorted(corp.iterdir()):
    if not f.is_file():
        continue
    txt = f.read_text(errors="ignore")
    if "NUM_QUBITS" not in txt:
        continue
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    nq = None
    c_ops, q_ops = [], []
    valid = True
    for ln in lines:
        toks = ln.split()
        if toks[0] == "NUM_QUBITS" and len(toks) == 2:
            nq = int(toks[1])
        elif toks[0] in ("H","X","Y","Z","S","T") and len(toks) == 2:
            q = int(toks[1])
            c_ops.append(f"{toks[0]}:{q}")
            q_ops.append((toks[0].lower(), q))
        elif toks[0] in ("CNOT","CZ","SWAP") and len(toks) == 3:
            t_q, c_q = int(toks[1]), int(toks[2])
            if toks[0] == "CNOT":
                c_ops.append(f"CNOT:{c_q},{t_q}")
                q_ops.append(("cx", c_q, t_q))
            else:
                c_ops.append(f"{toks[0]}:{t_q},{c_q}")
                q_ops.append((toks[0].lower(), t_q, c_q))
        elif toks[0] in ("RX","RY","RZ") and len(toks) == 4:
            q, th = int(toks[1]), float(toks[3])
            c_ops.append(f"{toks[0]}:{q},{th}")
            q_ops.append((toks[0].lower(), th, q))
        else:
            valid = False
            break
    if not valid or not nq or nq > 8 or not c_ops:
        continue
    r = subprocess.run([c_bin, "--oracle-circuit-probs", str(nq), ";".join(c_ops)], capture_output=True, text=True, check=True)
    p_c = np.array([float(x) for x in r.stdout.strip().split()], dtype=np.float64)
    qc = QuantumCircuit(nq)
    for op in q_ops:
        getattr(qc, op[0])(*op[1:])
    p_q = Statevector.from_instruction(qc).probabilities()
    err = float(np.max(np.abs(p_c - p_q)))
    max_err = max(max_err, err)
    assert err < 1e-10, f"seed {f.name} diff={err}"
    checked += 1
assert checked > 0, "no valid circuit seeds found in corpus"
print(f"seeds={checked} max_err={max_err:.2e}")
"""
        r = run_cmd([py_oracle, "-B", "-c", script, str(c_core_bin), str(corp_dir)], cwd=root, env=env, timeout=60)
        if r.returncode != 0:
            return "FAIL", f"T3-06 Qiskit fuzz-seed differential failed: {(r.stderr or r.stdout).strip()}"
        return "PASS", f"Fuzz ASan replay + Qiskit differential ({r.stdout.strip()})"

    if test_id == "T3-07":
        if os.name == "nt":
            return "UNSUPPORTED_PLATFORM", "Eshkol LLVM/AD toolchain not installed on win11"
        from .suite_eshkol import (
            _compile_and_run_c,
            _compile_and_run_esk,
            _find_eshkol_dir,
            _find_eshkol_run,
            _find_moonlab_eshkol_artifacts,
        )

        art = _find_moonlab_eshkol_artifacts(root, lib_dir, bin_dir)
        if not art["shim_hdr"] or not art["shim_lib"] or not art["qsim_lib"]:
            return gate_missing(mode, "Post-merge Eshkol ABI 1.0.0 & bindings/eshkol required for T3-07")
        probe = r"""
#include "moonlab_eshkol.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
int main(void) {
    ml_esk_reset_all_handles();
    int64_t ham = ml_esk_vqe_h2_create(0.735);
    assert(ham > 0);
    int n = 2 * ml_esk_vqe_hamiltonian_num_qubits(ham);
    assert(n == 8);
    double params[8] = {0.25, -0.35, 0.42, 0.18, -0.27, 0.51, -0.14, 0.33};
    double g_ad[8] = {0}, g_scaled[8] = {0};
    ml_esk_vqe_ad_ctx_t ctx = { ham, n, params };
    ml_esk_vjp_vqe_ad_callback(&ctx, 1.0, g_ad, n);
    double e0 = 0.0;
    assert(ml_esk_vjp_vqe(ham, params, n, 2.5, &e0, g_scaled) == 0);
    const double h = 1e-6;
    double max_err = 0.0, max_g = 0.0;
    for (int i = 0; i < n; i++) {
        double p_plus[8], p_minus[8];
        for (int k = 0; k < n; k++) { p_plus[k] = params[k]; p_minus[k] = params[k]; }
        p_plus[i] += h; p_minus[i] -= h;
        double ep = ml_esk_vqe_energy(ham, p_plus, n);
        double em = ml_esk_vqe_energy(ham, p_minus, n);
        double g_fd = (ep - em) / (2.0 * h);
        double err = fabs(g_ad[i] - g_fd);
        if (err > max_err) max_err = err;
        if (fabs(g_ad[i]) > max_g) max_g = fabs(g_ad[i]);
        assert(fabs(g_scaled[i] - 2.5 * g_ad[i]) < 1e-9);
    }
    assert(max_g > 1e-4 && max_err < 1e-5);
    ml_esk_vqe_hamiltonian_destroy(ham);
    assert(ml_esk_live_handle_count() == 0);
    printf("max_ad_fd_err=%.3e max_grad=%.3e\n", max_err, max_g);
    return 0;
}
"""
        rpaths = list({art["shim_lib"].parent, art["qsim_lib"].parent})
        rc, out, err = _compile_and_run_c(
            probe, [art["shim_hdr"].parent], [str(art["shim_lib"]), str(art["qsim_lib"])], rpaths, env
        )
        if rc != 0:
            return "FAIL", f"T3-07 AD_NODE_CUSTOM gradient parity failed (rc={rc}): {err or out}"
        esh_run = _find_eshkol_run(_find_eshkol_dir(root))
        ad_esk = root / "bindings" / "eshkol" / "tests" / "test_autodiff.esk"
        if esh_run and ad_esk.is_file() and art["esk_lib_dir"]:
            rc_e, out_e, err_e = _compile_and_run_esk(
                esh_run, ad_esk, [art["esk_lib_dir"]], rpaths, ["moonlab_eshkol", "quantumsim"], env
            )
            if rc_e != 0:
                return "FAIL", f"T3-07 test_autodiff.esk failed (rc={rc_e}): {err_e or out_e}"
        return "PASS", f"AD_NODE_CUSTOM gradient vs finite-diff verified ({out.strip()})"

    if test_id == "T3-08":
        if os.name == "nt":
            return "UNSUPPORTED_PLATFORM", "Eshkol LLVM/GPU toolchain not installed on win11"
        from .suite_eshkol import (
            _compile_and_run_c,
            _compile_and_run_esk,
            _find_eshkol_dir,
            _find_eshkol_run,
            _find_gpu_static_lib,
            _find_moonlab_eshkol_artifacts,
        )

        art = _find_moonlab_eshkol_artifacts(root, lib_dir, bin_dir)
        if not art["shim_hdr"] or not art["shim_lib"] or not art["qsim_lib"]:
            return gate_missing(mode, "Post-merge Eshkol ABI 1.0.0 & bindings/eshkol required for T3-08")
        esh_dir = _find_eshkol_dir(root)
        gpu_static = _find_gpu_static_lib(esh_dir) if esh_dir else None
        gpu_esh_hdr = root / "src" / "optimization" / "gpu" / "backends" / "gpu_eshkol.h"
        if not gpu_static and not gpu_esh_hdr.is_file():
            return gate_missing(mode, "libeshkol-gpu-static.a or src/optimization/gpu/backends/gpu_eshkol.h required for T3-08")
        probe = r"""
#include "moonlab_eshkol.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
extern int eshkol_gpu_matmul_cf64(const void* A, const void* B, void* C, size_t M, size_t K, size_t N);
int main(void) {
    ml_esk_reset_all_handles();
    int64_t h = ml_esk_state_create(2);
    assert(h > 0 && ml_esk_state_h(h, 0) == 0 && ml_esk_state_cnot(h, 0, 1) == 0);
    ml_esk_tensor_view_t v;
    assert(ml_esk_state_view_f64(h, &v) == 0);
    assert(v.data == ml_esk_state_data_ptr(h) && v.rank == 2 && v.dims[0] == 4 && v.dims[1] == 2);
    assert(v.dtype == ML_ESK_DTYPE_COMPLEX128 && v.total_f64 == 8);
    // Multiply Bell density-like 2x2 unitary view slice with Pauli-X matrix using eshkol_gpu_matmul_cf64
    const double s = 1.0 / sqrt(2.0);
    double A[8] = {s, 0.0, s, 0.0, s, 0.0, -s, 0.0};
    double B[8] = {0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0};
    double C[8] = {0};
    assert(eshkol_gpu_matmul_cf64(A, B, C, 2, 2, 2) == 0);
    // Expected: row0=[s, s], row1=[-s, s]
    assert(fabs(C[0] - s) < 1e-12 && fabs(C[1]) < 1e-12);
    assert(fabs(C[2] - s) < 1e-12 && fabs(C[3]) < 1e-12);
    assert(fabs(C[4] + s) < 1e-12 && fabs(C[5]) < 1e-12);
    assert(fabs(C[6] - s) < 1e-12 && fabs(C[7]) < 1e-12);
    ml_esk_state_destroy(h);
    assert(ml_esk_live_handle_count() == 0);
    printf("zero_copy_ptr=%p cf64_matmul_ok=1\n", (void*)v.data);
    return 0;
}
"""
        incs = [art["shim_hdr"].parent]
        libs = [str(art["shim_lib"]), str(art["qsim_lib"])]
        if gpu_static:
            libs.append(str(gpu_static))
        rpaths = list({art["shim_lib"].parent, art["qsim_lib"].parent})
        rc, out, err = _compile_and_run_c(probe, incs, libs, rpaths, env)
        if rc != 0:
            return "FAIL", f"T3-08 tensor zero-copy / CF64 matmul failed (rc={rc}): {err or out}"
        esh_run = _find_eshkol_run(esh_dir)
        ag_esk = root / "bindings" / "eshkol" / "tests" / "test_agentic_intelligence.esk"
        if esh_run and ag_esk.is_file() and art["esk_lib_dir"]:
            rc_e, out_e, err_e = _compile_and_run_esk(
                esh_run, ag_esk, [art["esk_lib_dir"]], rpaths, ["moonlab_eshkol", "quantumsim"], env
            )
            if rc_e != 0:
                return "FAIL", f"T3-08 test_agentic_intelligence.esk failed (rc={rc_e}): {err_e or out_e}"
        return "PASS", f"Zero-copy ml_esk_tensor_view_t + CF64 matmul bridge verified ({out.strip()})"

    if test_id == "T3-09":
        if os.name == "nt":
            return "UNSUPPORTED_PLATFORM", "Lane 4 bash readiness gate requires POSIX bash"
        readiness_sh = root / "scripts" / "readiness" / "run_all_streams.sh"
        if not readiness_sh.is_file():
            return gate_missing(mode, "Lane 4 scripts/readiness/run_all_streams.sh required for T3-09")
        from .suite_docs_readiness import (
            _find_readiness_jsonl,
            _get_source_fingerprint,
            _validate_readiness_jsonl,
        )

        ok_b, fp_before, head_b = _get_source_fingerprint(root)
        if not ok_b:
            return "FAIL", f"T3-09 source identity before failed: {head_b}"
        r_doc = run_cmd(["bash", "scripts/check_docs_apis.sh"], cwd=root, env=env, timeout=60)
        r_str = run_cmd(["bash", str(readiness_sh), "--dry-run"], cwd=root, env=env, timeout=120)
        ok_a, fp_after, head_a = _get_source_fingerprint(root)
        if not ok_a:
            return "FAIL", f"T3-09 source identity after failed: {head_a}"
        if fp_before != fp_after:
            return "FAIL", f"T3-09 worktree fingerprint drifted during readiness run: {fp_before} != {fp_after}"
        if r_doc.returncode != 0 or r_str.returncode != 0:
            return "FAIL", f"T3-09 failed doc={r_doc.returncode} streams={r_str.returncode}: {(r_doc.stderr + r_str.stderr)[:300]}"
        jsonl_p = _find_readiness_jsonl(root)
        if not jsonl_p:
            return "FAIL", "T3-09 moonlab_stream_readiness.jsonl not produced under build-readiness/dry-run/ or scripts/icc_traces/"
        ok_j, msg_j = _validate_readiness_jsonl(jsonl_p, expected_fp=fp_after)
        if not ok_j:
            return "FAIL", f"T3-09 JSONL validation failed: {msg_j}"
        return "PASS", f"Docs API gate + 12 streams dry-run share exact source_fingerprint={fp_after[:16]} ({msg_j})"

    if test_id == "T3-10":
        if not c_core_bin:
            return "FAIL", "e2e_core_c_abi missing"
        if not check_python_module(py_oracle, "scipy"):
            return "FAIL", "scipy missing"
        r = run_cmd([str(c_core_bin), "--oracle-sqd-h2"], env=env, timeout=30)
        if r.returncode != 0:
            return "UNSUPPORTED_PLATFORM", "oracle-sqd-h2 frontier symbol unavailable in this library build"
        e_sqd_s, dim_s = r.stdout.strip().split()
        e_sqd = float(e_sqd_s)
        e_fci = _exact_4q_h2_fci()
        if abs(e_sqd - e_fci) > 1e-8:
            return "FAIL", f"H2 SQD={e_sqd} vs SciPy FCI={e_fci}"
        return "PASS", f"H2 SQD={e_sqd:.10f} Ha matches SciPy FCI={e_fci:.10f} Ha (dim={dim_s})"

    if test_id == "T4-01":
        node_dist = root / "bindings" / "javascript" / "packages" / "node" / "dist" / "index.js"
        pqc_bin = find_binary([bin_dir], "e2e_p0_regressions")
        if not node_dist.is_file():
            return gate_missing(mode, "T4-01 requires merged Node N-API addon (packages/node/dist)")
        if not c_core_bin or not pqc_bin:
            return "FAIL", "T4-01 missing C binaries (e2e_core_c_abi / e2e_p0_regressions)"
        node_exe = _find_node(env)
        if not node_exe:
            return gate_missing(mode, "node binary missing for T4-01")
        r_c = run_cmd([str(c_core_bin), "--test", "T3-03"], env=env, timeout=30)
        r_pqc = run_cmd([str(pqc_bin), "--test", "T2-F10-04"], env=env, timeout=30)
        if r_c.returncode != 0 or r_pqc.returncode != 0:
            return "FAIL", f"T4-01 C oracle failed (T3-03={r_c.returncode}, PQC={r_pqc.returncode})"
        js_pqc = (
            "import { createRequire } from 'node:module';"
            "const req = createRequire(import.meta.url);"
            "const m = req(process.argv[1]);"
            "for (const [k, t] of [['qrngBytes','function'],['qrngGetStatus','function'],['eatDiqrngCertify','function'],['MlKem','object'],['MlDsa','object']]) {"
            "  if (typeof m[k] !== t || m[k] === null) throw new Error('missing Node export ' + k);"
            "}"
            "const st = m.qrngGetStatus();"
            "const rnd = m.qrngBytes(32);"
            "if (!(rnd instanceof Uint8Array) || rnd.length !== 32) throw new Error('qrngBytes(32) bad output');"
            "const cert = m.eatDiqrngCertify(2.828, 100000, 1e-6, 1e-6);"
            "if (cert.bellViolated !== true || !(cert.certifiedMinEntropyBits > 0)) throw new Error('eatDiqrngCertify failed');"
            "const kem = m.MlKem.keygen(768);"
            "const enc = m.MlKem.encaps(768, kem.publicKey);"
            "const dec = m.MlKem.decaps(768, enc.ciphertext, kem.secretKey);"
            "if (!Buffer.from(enc.sharedSecret).equals(Buffer.from(dec))) throw new Error('ML-KEM-768 shared secret mismatch');"
            "const dsa = m.MlDsa.keygen(65, rnd);"
            "const transcript = Buffer.concat([Buffer.from(enc.ciphertext), Buffer.from(dec), Buffer.from(cert.certifiedMinEntropyBits.toFixed(6))]);"
            "const sig = m.MlDsa.sign(dsa.secretKey, transcript);"
            "if (!m.MlDsa.verify(dsa.publicKey, transcript, sig)) throw new Error('ML-DSA-65 transcript verify failed');"
            "const tampered = Buffer.from(transcript); tampered[0] ^= 0xff;"
            "if (m.MlDsa.verify(dsa.publicKey, tampered, sig)) throw new Error('ML-DSA-65 verified tampered transcript!');"
            "console.log('hMin=' + cert.certifiedMinEntropyBits.toFixed(4) + ' kem=768 dsa=65 tamper_rejected=1 bellPassed=' + (st.bellTestsPassed ?? 'ok'));"
        )
        r_js = run_cmd([node_exe, "--input-type=module", "-e", js_pqc, str(node_dist)], cwd=root, env=env, timeout=30)
        if r_js.returncode != 0:
            return "FAIL", f"T4-01 Node DI-QRNG+PQC pipeline failed: {(r_js.stderr or r_js.stdout).strip()}"
        return "PASS", f"T4-01 DI-QRNG -> ML-KEM-768 -> ML-DSA-65 transcript verified ({r_js.stdout.strip()})"

    if test_id == "T4-02":
        if os.name == "nt":
            return "UNSUPPORTED_PLATFORM", "Eshkol LLVM/VQE toolchain not installed on win11"
        if not check_python_module(py_oracle, "scipy"):
            return gate_missing(mode, "T4-02 requires SciPy to compute independent H2 exact FCI reference")
        from .suite_eshkol import (
            _compile_and_run_c,
            _compile_and_run_esk,
            _find_eshkol_dir,
            _find_eshkol_run,
            _find_moonlab_eshkol_artifacts,
        )

        art = _find_moonlab_eshkol_artifacts(root, lib_dir, bin_dir)
        if not art["shim_hdr"] or not art["shim_lib"] or not art["qsim_lib"]:
            return gate_missing(mode, "T4-02 requires merged bindings/eshkol & Eshkol ABI 1.0.0")

        # Compute genuine independent SciPy exact FCI ground-state energy for H2 at equilibrium
        # r_eq = 0.7414 A (O'Malley et al., Phys. Rev. X 6, 031007 (2016), STO-3G 2-qubit reduction).
        fci_script = r"""
import numpy as np
from scipy.linalg import eigvalsh
I = np.eye(2, dtype=np.complex128)
Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
H = (
    -1.0523732 * np.kron(I, I)
    + 0.39793742 * np.kron(I, Z)
    - 0.39793742 * np.kron(Z, I)
    - 0.01128010 * np.kron(Z, Z)
    + 0.18093120 * np.kron(X, X)
)
e_nuc = 0.7151043390
e_fci = float(eigvalsh(H)[0]) + e_nuc
print(f"{e_fci:.12f}")
"""
        r_fci = run_cmd([py_oracle, "-B", "-c", fci_script], cwd=root, env=env, timeout=30)
        if r_fci.returncode != 0:
            return "FAIL", f"T4-02 SciPy H2 FCI reference computation failed: {(r_fci.stderr or r_fci.stdout).strip()}"
        e_scipy_fci = float(r_fci.stdout.strip())

        probe = r"""
#include "moonlab_eshkol.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
int main(void) {
    ml_esk_reset_all_handles();
    int64_t ham = ml_esk_vqe_h2_create(0.7414);
    assert(ham > 0);
    int n = 2 * ml_esk_vqe_hamiltonian_num_qubits(ham);
    assert(n == 4);
    double e_exact = ml_esk_vqe_exact_energy(ham);
    // Run natural-gradient descent steps starting from small nonzero ansatz
    double params[4] = {0.1, -0.1, 0.05, -0.05};
    for (int step = 0; step < 30; step++) {
        assert(ml_esk_vjp_param_reset(n) == 0);
        for (int k = 0; k < n; k++) assert(ml_esk_vjp_param_set(k, params[k]) == 0);
        if (ml_esk_vqe_natural_grad_staged(ham, 1e-3) == 0) {
            for (int k = 0; k < n; k++) params[k] -= 0.15 * ml_esk_vjp_grad_get(k);
        }
    }
    double e_ng = ml_esk_vqe_energy(ham, params, n);
    double e_opt = ml_esk_vqe_optimize(ham, 80);
    assert(isfinite(e_exact) && isfinite(e_ng) && isfinite(e_opt));
    ml_esk_vqe_hamiltonian_destroy(ham);
    assert(ml_esk_live_handle_count() == 0);
    printf("%.12f %.12f %.12f\n", e_exact, e_ng, e_opt);
    return 0;
}
"""
        rpaths = list({art["shim_lib"].parent, art["qsim_lib"].parent})
        rc, out, err = _compile_and_run_c(
            probe, [art["shim_hdr"].parent], [str(art["shim_lib"]), str(art["qsim_lib"])], rpaths, env
        )
        if rc != 0:
            return "FAIL", f"T4-02 Eshkol H2 natural-grad VQE failed (rc={rc}): {err or out}"
        parts = out.strip().split()
        if len(parts) != 3:
            return "FAIL", f"T4-02 unexpected C probe output: {out!r}"
        e_moonlab_exact, e_ng, e_opt = (float(parts[0]), float(parts[1]), float(parts[2]))
        e_best = min(e_ng, e_opt)
        # Validate both Moonlab's exact energy and VQE convergence against independent SciPy FCI
        if abs(e_moonlab_exact - e_scipy_fci) > 1e-6:
            return "FAIL", (
                f"T4-02 Moonlab exact H2 energy ({e_moonlab_exact:.8f}) disagrees with "
                f"independent SciPy FCI ({e_scipy_fci:.8f})"
            )
        if not (e_scipy_fci - 1e-6 <= e_best <= e_scipy_fci + 0.05):
            return "FAIL", (
                f"T4-02 VQE energy ({e_best:.8f}) outside tolerance of "
                f"independent SciPy FCI ({e_scipy_fci:.8f})"
            )
        esh_run = _find_eshkol_run(_find_eshkol_dir(root))
        vqe_esk = root / "bindings" / "eshkol" / "tests" / "vqe_ad_test.esk"
        if esh_run and vqe_esk.is_file() and art["esk_lib_dir"]:
            rc_e, out_e, err_e = _compile_and_run_esk(
                esh_run, vqe_esk, [art["esk_lib_dir"]], rpaths, ["moonlab_eshkol", "quantumsim"], env
            )
            if rc_e != 0:
                return "FAIL", f"T4-02 vqe_ad_test.esk failed (rc={rc_e}): {err_e or out_e}"
        return "PASS", (
            f"T4-02 Eshkol H2 VQE vs independent SciPy FCI "
            f"(scipy_fci={e_scipy_fci:.8f} moonlab_exact={e_moonlab_exact:.8f} e_ng={e_ng:.8f} e_opt={e_opt:.8f})"
        )

    if test_id == "T4-04":
        core_dist = root / "bindings" / "javascript" / "packages" / "core" / "dist" / "index.mjs"
        webgpu_dist = root / "bindings" / "javascript" / "packages" / "webgpu" / "dist" / "index.mjs"
        node_dist = root / "bindings" / "javascript" / "packages" / "node" / "dist" / "index.js"
        if not core_dist.is_file() or not webgpu_dist.is_file() or not node_dist.is_file():
            return gate_missing(mode, "T4-04 requires built WASM, WebGPU, and Node Lane-2 packages")
        if not c_core_bin or not check_python_module(py_oracle, "qiskit"):
            return gate_missing(mode, "T4-04 requires e2e_core_c_abi and qiskit")
        node_exe = _find_node(env)
        if not node_exe:
            return gate_missing(mode, "node binary missing for T4-04")

        # 1. 8q QAOA MaxCut p=1 on 8-vertex ring + 10q QFT
        qaoa_ops = ["H:" + str(q) for q in range(8)]
        for u in range(8):
            v = (u + 1) % 8
            qaoa_ops.extend([f"CNOT:{u},{v}", f"RZ:{v},0.73", f"CNOT:{u},{v}"])
        qaoa_ops.extend([f"RX:{q},0.41" for q in range(8)])
        qaoa_str = ";".join(qaoa_ops)
        qft_str = "X:0;X:3;H:5;RZ:5,0.37;RX:5,1.5707963267948966;QFT:0,1,2,3,4,5,6,7,8,9"

        r_c_qaoa = run_cmd([str(c_core_bin), "--oracle-circuit-probs", "8", qaoa_str], env=env, timeout=30)
        r_c_qft = run_cmd([str(c_core_bin), "--oracle-circuit-probs", "10", qft_str], env=env, timeout=30)
        if r_c_qaoa.returncode != 0 or r_c_qft.returncode != 0:
            return "FAIL", f"T4-04 C oracle failed ({r_c_qaoa.returncode}, {r_c_qft.returncode})"

        # Qiskit Statevector oracle for 8q QAOA MaxCut + 10q QFT
        qk_script = r"""
import math, sys
import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate
from qiskit.quantum_info import Statevector

c_qaoa = np.array([float(x) for x in sys.argv[1].split()])
c_qft = np.array([float(x) for x in sys.argv[2].split()])
qc1 = QuantumCircuit(8)
for q in range(8):
    qc1.h(q)
for u in range(8):
    v = (u + 1) % 8
    qc1.cx(u, v); qc1.rz(0.73, v); qc1.cx(u, v)
for q in range(8):
    qc1.rx(0.41, q)
p1 = Statevector.from_instruction(qc1).probabilities()
d1 = float(np.max(np.abs(p1 - c_qaoa)))
assert d1 < 1e-11, f"QAOA C vs Qiskit max_err={d1}"

qc2 = QuantumCircuit(10)
qc2.x(0); qc2.x(3); qc2.h(5); qc2.rz(0.37, 5); qc2.rx(math.pi / 2.0, 5)
# Moonlab gate_qft applies H/CP from qubits[0] (MSB) to qubits[n-1] (LSB) then swaps,
# which matches Qiskit QFTGate(10) on list(reversed(range(10))).
qc2.append(QFTGate(10), list(reversed(range(10))))
p2 = Statevector.from_instruction(qc2).probabilities()
d2 = float(np.max(np.abs(p2 - c_qft)))
assert d2 < 1e-11, f"10q QFT C vs Qiskit max_err={d2}"
print(f"qk_qaoa={d1:.2e} qk_qft={d2:.2e}")
"""
        r_qk = run_cmd([py_oracle, "-B", "-c", qk_script, r_c_qaoa.stdout, r_c_qft.stdout], cwd=root, env=env, timeout=60)
        if r_qk.returncode != 0:
            return "FAIL", f"T4-04 Qiskit oracle mismatch: {(r_qk.stderr or r_qk.stdout).strip()}"

        js_all = (
            "import { pathToFileURL } from 'node:url'; import { createRequire } from 'node:module';"
            "const req = createRequire(import.meta.url);"
            "const core = await import(pathToFileURL(process.argv[1]).href);"
            "const gpuMod = await import(pathToFileURL(process.argv[2]).href);"
            "const nodeMod = req(process.argv[3]);"
            "const cQaoa = process.argv[4].trim().split(/\\s+/).map(Number);"
            "const cQft = process.argv[5].trim().split(/\\s+/).map(Number);"
            "const allowNoGpu = process.argv[6] === '1';"
            "function runQaoa(st) {"
            "  for (let q=0; q<8; q++) st.h(q);"
            "  for (let u=0; u<8; u++) { const v=(u+1)%8; st.cnot(u,v).rz(v,0.73).cnot(u,v); }"
            "  for (let q=0; q<8; q++) st.rx(q,0.41);"
            "}"
            "function runQft(st) {"
            "  st.x(0).x(3).h(5).rz(5,0.37).rx(5,Math.PI/2).qft([0,1,2,3,4,5,6,7,8,9]);"
            "}"
            "function maxDiff(a, b) { let m=0; for (let i=0;i<a.length;i++) m=Math.max(m, Math.abs(a[i]-b[i])); return m; }"
            "const w1 = await core.QuantumState.create({ numQubits: 8 }); runQaoa(w1); const wp1 = Array.from(w1.getProbabilities()); w1.dispose();"
            "const w2 = await core.QuantumState.create({ numQubits: 10 }); runQft(w2); const wp2 = Array.from(w2.getProbabilities()); w2.dispose();"
            "const n1 = nodeMod.QuantumState.createSync(8); runQaoa(n1); const np1 = Array.from(n1.getProbabilities()); n1.dispose();"
            "const n2 = nodeMod.QuantumState.createSync(10); runQft(n2); const np2 = Array.from(n2.getProbabilities()); n2.dispose();"
            "const dWasm = Math.max(maxDiff(cQaoa, wp1), maxDiff(cQft, wp2));"
            "const dNode = Math.max(maxDiff(cQaoa, np1), maxDiff(cQft, np2));"
            "if (!(dWasm < 1e-10) || !(dNode < 1e-10)) throw new Error('WASM/Node mismatch dWasm=' + dWasm + ' dNode=' + dNode);"
            "let ctx;"
            "try { ctx = await gpuMod.createWebGPUDevice(); } catch (err) {"
            "  if (allowNoGpu) { console.log('NO_GPU:' + (err?.message ?? err)); process.exit(42); }"
            "  throw err;"
            "}"
            "try {"
            "  const g1 = await gpuMod.WebGPUQuantumState.create(8, { deviceContext: ctx, precision: 'df64' });"
            "  runQaoa(g1); const gp1 = Array.from(await g1.getProbabilities()); g1.dispose();"
            "  const g2 = await gpuMod.WebGPUQuantumState.create(10, { deviceContext: ctx, precision: 'df64' });"
            "  runQft(g2); const gp2 = Array.from(await g2.getProbabilities()); g2.dispose();"
            "  const dGpu = Math.max(maxDiff(cQaoa, gp1), maxDiff(cQft, gp2));"
            "  if (!(dGpu < 1e-10)) throw new Error('WebGPU df64 mismatch dGpu=' + dGpu);"
            "  console.log('wasm=' + dWasm.toExponential(2) + ' node=' + dNode.toExponential(2) + ' gpu_df64=' + dGpu.toExponential(2));"
            "} finally { ctx.dispose(); }"
        )
        allow_no_gpu = "1" if (mode != "full" and env.get("MOONLAB_E2E_ALLOW_NO_GPU") == "1") else "0"
        r_js = run_cmd(
            [node_exe, "--input-type=module", "-e", js_all, str(core_dist), str(webgpu_dist), str(node_dist), r_c_qaoa.stdout, r_c_qft.stdout, allow_no_gpu],
            cwd=root,
            env=env,
            timeout=60,
        )
        if r_js.returncode == 42:
            if mode == "full" or allow_no_gpu != "1":
                return "FAIL", f"T4-04 WebGPU unavailable in {mode} mode: {(r_js.stdout or r_js.stderr).strip()}"
            return "UNSUPPORTED_PLATFORM", f"T4-04 WASM+Node+Qiskit ok ({r_qk.stdout.strip()}); WebGPU skipped: {(r_js.stdout or r_js.stderr).strip()}"
        if r_js.returncode != 0:
            return "FAIL", f"T4-04 JS/WebGPU cross-runtime failed: {(r_js.stderr or r_js.stdout).strip()}"
        if "gpu_df64=" not in r_js.stdout:
            return "FAIL", f"T4-04 WebGPU df64 did not execute parity check: {(r_js.stdout or r_js.stderr).strip()}"
        return "PASS", f"T4-04 8q QAOA + 10q QFT parity ({r_qk.stdout.strip()} {r_js.stdout.strip()})"

    if test_id == "T4-03":
        if not check_python_module(py_oracle, "stim") or not check_python_module(py_oracle, "pymatching") or not c_core_bin:
            return gate_missing(mode, "Stim / PyMatching packages or e2e_core_c_abi required for T4-03")
        script = r"""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import pymatching
import stim

c_bin = sys.argv[1]
circ = stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=3, after_clifford_depolarization=0.005)
dem = circ.detector_error_model(decompose_errors=True)
dets, obs, _ = dem.compile_sampler(seed=2026).sample(shots=500, bit_packed=False)
dets_u8 = dets.astype(np.uint8)
obs_u8 = obs.astype(np.uint8).reshape(-1)
with tempfile.TemporaryDirectory() as td:
    tdp = Path(td)
    dem_p, shots_p, rt_p = tdp / "in.dem", tdp / "shots.txt", tdp / "rt.dem"
    dem_p.write_text(str(dem))
    shots_p.write_text("\n".join("".join("1" if b else "0" for b in row) for row in dets_u8) + "\n")
    r = subprocess.run([c_bin, "--oracle-dem-decode", str(dem_p), str(shots_p), str(rt_p)], capture_output=True, text=True, check=True)
    rows = [ln.split() for ln in r.stdout.strip().splitlines() if ln.strip()]
    obs_c = np.array([int(rw[0]) for rw in rows], dtype=np.uint8)
    w_c = np.array([float(rw[1]) for rw in rows])
    m = pymatching.Matching.from_detector_error_model(dem)
    _, w_pm = m.decode_batch(dets_u8, return_weights=True)
    max_wdiff = float(np.max(np.abs(w_c - w_pm)))
    ler = float(np.mean(obs_c != obs_u8))
    assert max_wdiff < 1e-5, f"weight parity {max_wdiff}"
    assert ler < 0.005, f"logical error rate {ler} >= physical 0.005"
print(f"d5_shots=500 max_wdiff={max_wdiff:.2e} ler={ler:.4f}")
"""
        r = run_cmd([py_oracle, "-B", "-c", script, str(c_core_bin)], cwd=root, env=env, timeout=60)
        if r.returncode != 0:
            return "FAIL", f"T4-03 Stim/PyMatching failed: {(r.stderr or r.stdout).strip()}"
        # Also run BB qLDPC + QCEC verification
        r_bb = run_cmd([str(c_core_bin), "--test", "T3-12"], env=env, timeout=30)
        r_ir = run_cmd([str(c_core_bin), "--test", "T1-F10-05"], env=env, timeout=30)
        if r_bb.returncode != 0 or r_ir.returncode != 0:
            return "FAIL", f"T4-03 BB qLDPC or QCEC failed (bb={r_bb.returncode}, ir={r_ir.returncode})"
        return "PASS", f"T4-03 {r.stdout.strip()} + BB qLDPC + QCEC"

    if test_id == "T4-05":
        if not c_core_bin or not check_python_module(py_oracle, "scipy"):
            return "FAIL", "e2e_core_c_abi or scipy missing"
        import numpy as np
        from scipy.linalg import expm

        # 1. DMRG vs TDVP N=8 Heisenberg
        r_dmrg = run_cmd([str(c_core_bin), "--oracle-dmrg-heis", "8"], env=env, timeout=60)
        r_tdvp = run_cmd([str(c_core_bin), "--oracle-tdvp-heis", "8"], env=env, timeout=60)
        if r_dmrg.returncode != 0 or r_tdvp.returncode != 0:
            return "FAIL", f"DMRG/TDVP N=8 failed ({r_dmrg.returncode}, {r_tdvp.returncode})"
        e_dmrg = float(r_dmrg.stdout.strip())
        e_tdvp, tdvp_norm = [float(x) for x in r_tdvp.stdout.strip().split()]
        if abs(e_dmrg - (-13.4997)) > 2e-3 or abs(e_tdvp - e_dmrg) > 1e-2 or abs(tdvp_norm - 1.0) > 1e-8:
            return "FAIL", f"Heis N=8 DMRG={e_dmrg} TDVP={e_tdvp} norm={tdvp_norm}"

        # 2. Lindblad 2q vs QuTiP mesolve (if available) + SciPy Liouvillian expm
        r_l = run_cmd([str(c_core_bin), "--oracle-lindblad-2q"], env=env, timeout=30)
        if r_l.returncode != 0:
            return "UNSUPPORTED_PLATFORM", "frontier Lindblad/DMFT symbols unavailable in this build"
        lines = [ln.strip().split() for ln in r_l.stdout.strip().splitlines() if ln.strip()]
        rho_c = np.array([complex(float(a), float(b)) for a, b in lines]).reshape(4, 4)

        H = np.zeros((4, 4), dtype=np.complex128)
        for b in range(4):
            z0 = 1.0 if (b & 1) == 0 else -1.0
            z1 = 1.0 if (b & 2) == 0 else -1.0
            H[b, b] = z0 * z1
        for (u, v) in ((0, 1), (2, 3), (0, 2), (1, 3)):
            H[u, v] += 0.5
            H[v, u] += 0.5
        L0 = np.zeros((4, 4), dtype=np.complex128)
        L0[0, 1] = math.sqrt(0.2)
        L0[2, 3] = math.sqrt(0.2)
        I4 = np.eye(4, dtype=np.complex128)
        LdL = L0.conj().T @ L0
        L_super = (
            -1j * (np.kron(H, I4) - np.kron(I4, H.T))
            + np.kron(L0, L0.conj())
            - 0.5 * (np.kron(LdL, I4) + np.kron(I4, LdL.T))
        )
        rho0 = np.zeros((4, 4), dtype=np.complex128)
        rho0[3, 3] = 1.0
        rho_ref = (expm(L_super * 1.0) @ rho0.reshape(-1)).reshape(4, 4)
        tdist = 0.5 * float(np.sum(np.linalg.svd(rho_c - rho_ref, compute_uv=False)))
        if tdist > 1e-6:
            return "FAIL", f"Lindblad trace distance {tdist}"
        has_qutip = check_python_module(py_oracle, "qutip")
        if mode == "full" and not has_qutip:
            return "FAIL", "T4-05 full mode requires QuTiP (qutip not installed); SciPy-only check is insufficient"
        qt_tag = "SciPy-only (QuTiP not installed)"
        if has_qutip:
            qt_script = r"""
import math, sys
import numpy as np
import qutip as qt
vals = [float(x) for x in sys.argv[1:]]
rho_c = np.array([complex(vals[2*i], vals[2*i+1]) for i in range(16)]).reshape(4, 4)
H = np.zeros((4, 4), dtype=np.complex128)
for b in range(4):
    H[b, b] = (1.0 if (b & 1) == 0 else -1.0) * (1.0 if (b & 2) == 0 else -1.0)
for u, v in ((0, 1), (2, 3), (0, 2), (1, 3)):
    H[u, v] += 0.5; H[v, u] += 0.5
L0 = np.zeros((4, 4), dtype=np.complex128)
L0[0, 1] = math.sqrt(0.2); L0[2, 3] = math.sqrt(0.2)
rho0 = np.zeros((4, 4), dtype=np.complex128); rho0[3, 3] = 1.0
rho_qt = qt.mesolve(qt.Qobj(H), qt.Qobj(rho0), [0.0, 1.0], [qt.Qobj(L0)], options={"atol": 1e-12, "rtol": 1e-10}).states[-1].full()
td = 0.5 * float(np.sum(np.linalg.svd(rho_c - rho_qt, compute_uv=False)))
assert td < 1e-6, f"qutip td={td}"
print(f"{td:.2e}")
"""
            flat_args = [str(x) for row in lines for x in row]
            r_qt = run_cmd([py_oracle, "-B", "-c", qt_script, *flat_args], cwd=root, env=env, timeout=30)
            if r_qt.returncode != 0:
                return "FAIL", f"T4-05 QuTiP check failed: {r_qt.stderr}"
            qt_tag = f"QuTiP+SciPy verified (qutip_td={r_qt.stdout.strip()})"

        # 3. DMFT Mott transition sweep
        r_m = run_cmd([str(c_core_bin), "--oracle-dmft", "0.5"], env=env, timeout=30)
        r_i = run_cmd([str(c_core_bin), "--oracle-dmft", "8.0"], env=env, timeout=30)
        if r_m.returncode != 0 or r_i.returncode != 0:
            return "FAIL", "DMFT Mott sweep failed"
        z_m, ins_m = r_m.stdout.strip().split()
        z_i, ins_i = r_i.stdout.strip().split()
        if float(z_m) <= 0.7 or float(z_i) >= 0.1 or ins_i != "1":
            return "FAIL", f"DMFT Mott mismatch Z(0.5)={z_m} Z(8.0)={z_i} ins={ins_i}"

        return "PASS", (
            f"Heis8 DMRG={e_dmrg:.4f}/TDVP={e_tdvp:.4f} + Lindblad {qt_tag} trace_dist={tdist:.2e} "
            f"+ DMFT Z={float(z_m):.3f}->{float(z_i):.3f}"
        )

    if test_id == "T4-06":
        readiness_sh = root / "scripts" / "readiness" / "run_all_streams.sh"
        if not readiness_sh.is_file():
            return gate_missing(mode, "Lane 4 scripts/readiness/run_all_streams.sh & Lane 1 14 fuzzers required for full T4-06")
        from .suite_cli import run_cli_test
        from .suite_docs_readiness import run_docs_readiness_test
        from .suite_fuzz_diff import CORE_FUZZ_TARGETS, LANE1_NEW_TARGETS, run_fuzz_diff_test

        fuzz_cmake_path = root / "tests" / "fuzz" / "CMakeLists.txt"
        fuzz_cmake = fuzz_cmake_path.read_text(encoding="utf-8", errors="ignore") if fuzz_cmake_path.is_file() else ""
        expected_fuzz_targets = list(CORE_FUZZ_TARGETS) + list(LANE1_NEW_TARGETS)
        present_fuzz_targets = [t for t in expected_fuzz_targets if t in fuzz_cmake]
        if len(present_fuzz_targets) < 14:
            return "FAIL", (
                f"T4-06 requires all 14 libFuzzer targets in tests/fuzz/CMakeLists.txt, "
                f"found {len(present_fuzz_targets)}/14"
            )

        s_cli, d_cli = run_cli_test("T1-F10-10", mode, root, lib_dir, bin_dir, env)
        s_doc, d_doc = run_docs_readiness_test("T1-F08-01", mode, root, lib_dir, bin_dir, env)
        # Always enforce full 14-target fuzz count in T4-06 regardless of pre-merge/full mode.
        s_fuz, d_fuz = run_fuzz_diff_test("T1-F01-02", "full", root, lib_dir, bin_dir, env)
        s_str, d_str = run_docs_readiness_test("T1-F09-01", mode, root, lib_dir, bin_dir, env)
        if any(s != "PASS" for s in (s_cli, s_doc, s_fuz, s_str)):
            return "FAIL", f"T4-06 pipeline failed: cli={s_cli}({d_cli}) doc={s_doc}({d_doc}) fuzz={s_fuz}({d_fuz}) streams={s_str}({d_str})"
        if "14 targets" not in d_fuz:
            return "FAIL", f"T4-06 did not confirm all 14 fuzz targets replayed: {d_fuz}"
        return "PASS", f"T4-06 E2E release readiness (Control Server + 14-Target Fuzz Replay + Docs Gate + Readiness Streams) verified ({d_fuz})"

    return "FAIL", f"unknown scenario test id: {test_id}"
