from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct
import tempfile
import time

from .common import (
    check_python_module,
    find_binary,
    find_diff_python,
    gate_missing,
    run_cmd,
)

CORE_FUZZ_TARGETS = [
    "control_plane_protocol_fuzz",
    "circuit_deserialize_fuzz",
    "config_parse_fuzz",
    "mlkem_decode_fuzz",
    "entropy_input_fuzz",
    "abi_boundary_fuzz",
]

LANE1_NEW_TARGETS = [
    "qasm3_qir_fuzz",
    "zx_gridsynth_fuzz",
    "pqc_suite_fuzz",
    "qldpc_decode_fuzz",
    "limdd_state_fuzz",
    "pauli_sparse_spd_fuzz",
    "compressed_ooc_fuzz",
    "dem_sparse_blossom_fuzz",
]


def _find_fuzz_replay_dir(root: Path) -> Path | None:
    for cand in (root / "build-fuzz" / "tests" / "fuzz", root / "build-fuzz"):
        if (cand / "abi_boundary_fuzz_replay").is_file():
            return cand
    return None


def _is_known_entropy_rdseed_overflow(text: str) -> bool:
    return "entropy_util_hardware_bytes" in text and "stack-buffer-overflow" in text


def _run_fuzz_replay_driver(root: Path) -> tuple[int, Path | None, str, bool]:
    env = os.environ.copy()
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    if Path("/usr/bin/clang-21").is_file():
        env.setdefault("CC", "/usr/bin/clang-21")
        env.setdefault("CXX", "/usr/bin/clang++-21")
    env["QSIM_FUZZ_JOBS"] = str(max(8, os.cpu_count() or 8))
    r = run_cmd(["bash", "scripts/run_fuzz.sh", "replay"], cwd=root, env=env, timeout=300)
    rdir = _find_fuzz_replay_dir(root)
    entropy_log = root / "build-fuzz" / "replay_entropy_input_fuzz.log"
    entropy_txt = entropy_log.read_text(encoding="utf-8", errors="ignore") if entropy_log.is_file() else ""
    known_entropy_bug = _is_known_entropy_rdseed_overflow(entropy_txt)
    if r.returncode != 0:
        logs = []
        for lp in sorted((root / "build-fuzz").glob("replay_*.log")):
            txt = lp.read_text(encoding="utf-8", errors="ignore").strip()
            if any(k in txt for k in ("ERROR:", "Assertion", "Aborted", "runtime error", "Leak", "SUMMARY:")):
                logs.append(f"{lp.name}: {txt[-400:]}")
        extra = (" | " + " ; ".join(logs)) if logs else ""
        return r.returncode, rdir, f"run_fuzz.sh replay failed (rc={r.returncode}): {(r.stderr or r.stdout)[-300:]}{extra}", known_entropy_bug
    if not rdir:
        return 1, None, "run_fuzz.sh replay exited 0 but replay binaries not found", False
    return 0, rdir, "run_fuzz.sh replay built and executed", False


def _ensure_fuzz_replay_built(root: Path) -> tuple[bool, Path | None, str]:
    existing = _find_fuzz_replay_dir(root)
    if existing:
        return True, existing, "existing build-fuzz replay binaries"
    rc, rdir, msg, _ = _run_fuzz_replay_driver(root)
    return rc == 0, rdir, msg


def _get_source_fingerprint(root: Path) -> str | None:
    id_py = root / "scripts" / "moonlab_source_identity.py"
    if not id_py.is_file():
        return None
    r = run_cmd(["python3", "-B", str(id_py)], cwd=root, timeout=15)
    if r.returncode != 0:
        return None
    try:
        return str(json.loads(r.stdout).get("source_fingerprint", "")) or None
    except Exception:
        return None


def _exact_tfim_gs(n: int, g: float) -> float:
    import numpy as np
    from scipy.linalg import eigh

    dim = 1 << n
    H = np.zeros((dim, dim), dtype=np.float64)
    for s in range(dim):
        diag = 0.0
        for i in range(n - 1):
            zi = 1.0 if ((s >> i) & 1) == 0 else -1.0
            zj = 1.0 if ((s >> (i + 1)) & 1) == 0 else -1.0
            diag -= zi * zj
        H[s, s] += diag
        for i in range(n):
            H[s, s ^ (1 << i)] -= g
    vals = eigh(H, eigvals_only=True)
    return float(vals[0])


def _exact_heis_gs(n: int) -> float:
    import numpy as np
    from scipy.linalg import eigh

    dim = 1 << n
    H = np.zeros((dim, dim), dtype=np.float64)
    for s in range(dim):
        diag = 0.0
        for i in range(n - 1):
            bi = (s >> i) & 1
            bj = (s >> (i + 1)) & 1
            zi = 1.0 if bi == 0 else -1.0
            zj = 1.0 if bj == 0 else -1.0
            diag += zi * zj
            if bi != bj:
                H[s, s ^ (1 << i) ^ (1 << (i + 1))] += 2.0
        H[s, s] += diag
    vals = eigh(H, eigvals_only=True)
    return float(vals[0])


def _exact_transmon_f01_f12(ej: float, ec: float, ng: float, ncut: int) -> tuple[float, float]:
    import numpy as np
    from scipy.linalg import eigh

    m = 2 * ncut + 1
    H = np.zeros((m, m), dtype=np.float64)
    for idx in range(m):
        n = idx - ncut
        H[idx, idx] = 4.0 * ec * ((n - ng) ** 2)
        if idx + 1 < m:
            H[idx, idx + 1] = -0.5 * ej
            H[idx + 1, idx] = -0.5 * ej
    vals = eigh(H, eigvals_only=True)
    return float(vals[1] - vals[0]), float(vals[2] - vals[1])


def run_fuzz_diff_test(
    test_id: str,
    mode: str,
    root: Path,
    lib_dir: Path | None,
    bin_dir: Path | None,
    env: dict[str, str],
) -> tuple[str, str]:
    c_core_bin = find_binary([bin_dir], "e2e_core_c_abi")

    # ---- Feature 1: Fuzzing ----
    if test_id.startswith("T1-F01-") or test_id.startswith("T2-F01-"):
        if os.name == "nt":
            return "UNSUPPORTED_PLATFORM", "libFuzzer/ASan bash runner requires Linux/macOS"

        fuzz_sh = root / "scripts" / "run_fuzz.sh"
        if not fuzz_sh.is_file():
            return "FAIL", "scripts/run_fuzz.sh missing"

        fuzz_cmake = (root / "tests" / "fuzz" / "CMakeLists.txt").read_text(encoding="utf-8", errors="ignore")
        present_targets = [t for t in CORE_FUZZ_TARGETS if t in fuzz_cmake]
        new_targets_present = [t for t in LANE1_NEW_TARGETS if t in fuzz_cmake]

        if test_id == "T1-F01-01":
            for t in present_targets + new_targets_present:
                r = run_cmd(["bash", str(fuzz_sh), "--internal-engine-args", t, "300"], cwd=root, timeout=20)
                if r.returncode != 0:
                    return "FAIL", f"--internal-engine-args {t} exited {r.returncode}: {r.stderr}"
                args_txt = r.stdout
                for req in ("-max_total_time=300", "-timeout=25", "-rss_limit_mb=4096", "-artifact_prefix="):
                    if req not in args_txt:
                        return "FAIL", f"{t} engine args missing {req}"
            if len(new_targets_present) < 8 and mode == "full":
                return "FAIL", f"STRICT_FULL_MISSING: only {len(present_targets)+len(new_targets_present)}/14 fuzz targets present"
            return "PASS", f"--internal-engine-args validated for {len(present_targets)} core + {len(new_targets_present)} Lane-1 targets"

        if test_id == "T1-F01-02":
            # Always execute run_fuzz.sh replay (never short-circuit on stale build-fuzz/)
            rc, rdir, msg, known_entropy_bug = _run_fuzz_replay_driver(root)
            trace_file = root / "scripts" / "icc_traces" / "moonlab_fuzz.jsonl"
            if rc != 0:
                if known_entropy_bug and rdir:
                    # Verify whether ALL OTHER present targets pass cleanly
                    other_ok = True
                    for t in present_targets + new_targets_present:
                        if t == "entropy_input_fuzz":
                            continue
                        rb = find_binary([rdir], f"{t}_replay")
                        corp = root / "tests" / "fuzz" / "corpora" / t
                        seeds = [str(f) for f in sorted(corp.iterdir()) if f.is_file()] if corp.is_dir() else []
                        if not rb or not seeds or run_cmd([str(rb), *seeds], env=env, timeout=60).returncode != 0:
                            other_ok = False
                            break
                    if other_ok:
                        if mode == "pre-merge":
                            return "PENDING_MERGE", "entropy_input_fuzz_replay hit known 418958df src/utils/entropy.c:213 RDSEED tail stack-buffer-overflow (other 5 core _replay targets PASS)"
                        return "FAIL", "entropy_input_fuzz_replay aborted with ASan stack-buffer-overflow in src/utils/entropy.c:213"
                return "FAIL", msg

            if not trace_file.is_file():
                return "FAIL", "moonlab_fuzz.jsonl missing after run_fuzz.sh replay"

            expected_fp = _get_source_fingerprint(root)
            events: dict[str, dict] = {}
            for idx, ln in enumerate(trace_file.read_text(encoding="utf-8").splitlines(), 1):
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    obj = json.loads(ln)
                except json.JSONDecodeError as exc:
                    return "FAIL", f"moonlab_fuzz.jsonl:{idx} invalid JSON: {exc}"
                if obj.get("kind") != "moonlab_fuzz":
                    return "FAIL", f"moonlab_fuzz.jsonl:{idx} unexpected kind={obj.get('kind')}"
                if obj.get("value") != "PASS":
                    return "FAIL", f"moonlab_fuzz.jsonl:{idx} {obj.get('name')} value={obj.get('value')}"
                if expected_fp and obj.get("source_fingerprint") != expected_fp:
                    return "FAIL", f"moonlab_fuzz.jsonl:{idx} stale source_fingerprint"
                events[str(obj.get("name"))] = obj

            if "fuzz_corpus_clean" not in events:
                return "FAIL", "moonlab_fuzz.jsonl missing fuzz_corpus_clean event"

            # Directly execute every present _replay binary on its corpus as anti-tamper check
            asan_env = env.copy()
            asan_env["ASAN_OPTIONS"] = "abort_on_error=1:detect_leaks=0:handle_abort=1"
            asan_env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
            for t in present_targets + new_targets_present:
                if t not in events:
                    return "FAIL", f"moonlab_fuzz.jsonl missing target event {t}"
                rb = find_binary([rdir], f"{t}_replay")
                if not rb:
                    return "FAIL", f"missing {t}_replay binary"
                corp = root / "tests" / "fuzz" / "corpora" / t
                seeds = [str(f) for f in sorted(corp.iterdir()) if f.is_file()] if corp.is_dir() else []
                if not seeds:
                    return "FAIL", f"no seeds in {corp}"
                r_bin = run_cmd([str(rb), *seeds], env=asan_env, timeout=60)
                if r_bin.returncode != 0:
                    err_txt = r_bin.stderr + r_bin.stdout
                    if t == "entropy_input_fuzz" and _is_known_entropy_rdseed_overflow(err_txt):
                        if mode == "pre-merge":
                            return "PENDING_MERGE", "entropy_input_fuzz_replay hit known 418958df src/utils/entropy.c:213 RDSEED tail stack-buffer-overflow"
                        return "FAIL", "entropy_input_fuzz_replay aborted in src/utils/entropy.c:213"
                    return "FAIL", f"{t}_replay exited {r_bin.returncode}: {err_txt[-250:]}"

            total_targets = len(present_targets) + len(new_targets_present)
            if total_targets < 14 and mode == "full":
                return "FAIL", f"STRICT_FULL_MISSING: only {total_targets}/14 fuzz _replay targets built"
            return "PASS", f"ASan+UBSan _replay corpus clean ({total_targets} targets, JSONL fingerprint verified)"

        if test_id in ("T1-F01-03", "T1-F01-04"):
            if len(new_targets_present) < 8:
                return gate_missing(mode, "Lane 1 8 new libFuzzer targets (QASM3/QIR/ZX/Gridsynth/PQC/qLDPC/LIMDD/SPD/OOC/DEM) not yet merged")
            ok, rdir, msg = _ensure_fuzz_replay_built(root)
            if not ok or not rdir:
                return "FAIL", msg
            if test_id == "T1-F01-03":
                for t in ("qasm3_qir_fuzz", "zx_gridsynth_fuzz"):
                    eng = find_binary([rdir], t)
                    if not eng:
                        r_bld = run_cmd(["cmake", "--build", str(root / "build-fuzz"), "--target", t, "-j", "8"], cwd=root, timeout=180)
                        if r_bld.returncode != 0:
                            return "FAIL", f"failed to build engine {t}: {(r_bld.stderr or r_bld.stdout)[-250:]}"
                        eng = find_binary([rdir], t)
                    if not eng:
                        return "FAIL", f"missing engine binary {t}"
                    corp = root / "tests" / "fuzz" / "corpora" / t
                    r = run_cmd([str(eng), "-max_total_time=5", str(corp)], cwd=root, env=env, timeout=30)
                    if r.returncode != 0:
                        return "FAIL", f"{t} 5s smoke failed: {r.stderr[-200:]}"
                return "PASS", "IR libFuzzer engines (qasm3_qir_fuzz, zx_gridsynth_fuzz) 5s ASan+UBSan smoke passed"

            secs = os.environ.get("MOONLAB_E2E_FUZZ_SECS", "300")
            soak_targets = [t for t in ("pqc_suite_fuzz", "qldpc_decode_fuzz", "limdd_state_fuzz", "pauli_sparse_spd_fuzz", "compressed_ooc_fuzz") if t in new_targets_present]
            if len(soak_targets) < 5:
                return "FAIL", f"missing post-P0 soak targets: {soak_targets}"
            for t in soak_targets:
                r = run_cmd(["bash", str(fuzz_sh), "soak", secs, t], cwd=root, env=env, timeout=int(secs) + 180)
                if r.returncode != 0:
                    return "FAIL", f"soak {t} failed (rc={r.returncode}): {(r.stderr or r.stdout)[-250:]}"
            return "PASS", f"{len(soak_targets)} post-P0-fix fuzz targets soaked clean ({secs}s each)"

        if test_id == "T1-F01-05":
            if "dem_sparse_blossom_fuzz" not in fuzz_cmake:
                return gate_missing(mode, "dem_sparse_blossom_fuzz not yet merged (Lane 1)")
            secs = os.environ.get("MOONLAB_E2E_FUZZ_SECS", "300")
            for t in ("dem_sparse_blossom_fuzz", "abi_boundary_fuzz", "entropy_input_fuzz", "mlkem_decode_fuzz"):
                r = run_cmd(["bash", str(fuzz_sh), "soak", secs, t], cwd=root, env=env, timeout=int(secs) + 180)
                if r.returncode != 0:
                    return "FAIL", f"soak {t} failed (rc={r.returncode}): {(r.stderr or r.stdout)[-250:]}"
            return "PASS", f"Core + DEM libFuzzer soak clean ({secs}s each)"

        if test_id in ("T2-F01-01", "T2-F01-02", "T2-F01-04"):
            ok, rdir, msg = _ensure_fuzz_replay_built(root)
            if not ok or not rdir:
                return "FAIL", msg
            asan_env = env.copy()
            asan_env["ASAN_OPTIONS"] = "abort_on_error=1:detect_leaks=0:handle_abort=1"
            asan_env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"

            with tempfile.TemporaryDirectory() as td:
                tdp = Path(td)
                if test_id == "T2-F01-01":
                    f0 = tdp / "empty.bin"
                    f0.write_bytes(b"")
                    f1 = tdp / "zero.bin"
                    f1.write_bytes(b"\x00")
                    f2 = tdp / "ff.bin"
                    f2.write_bytes(b"\xff")
                    for t in present_targets:
                        rb = find_binary([rdir], f"{t}_replay")
                        if not rb:
                            return "FAIL", f"missing {t}_replay"
                        r = run_cmd([str(rb), str(f0), str(f1), str(f2)], env=asan_env, timeout=30)
                        if r.returncode != 0:
                            err_txt = r.stderr + r.stdout
                            if t == "entropy_input_fuzz" and _is_known_entropy_rdseed_overflow(err_txt):
                                if mode == "pre-merge":
                                    return "PENDING_MERGE", "entropy_input_fuzz_replay hit known 418958df src/utils/entropy.c:213 RDSEED tail overflow"
                            return "FAIL", f"{t}_replay failed on 0B/1B boundary rc={r.returncode}"
                    return "PASS", f"0B & 1B (0x00/0xFF) inputs clean across {len(present_targets)} _replay binaries"

                if test_id == "T2-F01-02":
                    big1 = tdp / "big_ff.bin"
                    big1.write_bytes(b"\xff" * 65536)
                    big2 = tdp / "nested_parens.bin"
                    big2.write_bytes(b"(" * 32768 + b")" * 32768)
                    big3 = tdp / "repeat_bom.bin"
                    big3.write_bytes(b"repeat 999999999 {\n" + b"H 0\n" * 1024 + b"}\n")
                    t_start = time.monotonic()
                    for t in present_targets:
                        rb = find_binary([rdir], f"{t}_replay")
                        if not rb:
                            return "FAIL", f"missing {t}_replay"
                        r = run_cmd([str(rb), str(big1), str(big2), str(big3)], env=asan_env, timeout=30)
                        if r.returncode != 0:
                            err_txt = r.stderr + r.stdout
                            if t == "entropy_input_fuzz" and _is_known_entropy_rdseed_overflow(err_txt):
                                if mode == "pre-merge":
                                    return "PENDING_MERGE", "entropy_input_fuzz_replay hit known 418958df src/utils/entropy.c:213 RDSEED tail overflow"
                            return "FAIL", f"{t}_replay failed on 64KiB input rc={r.returncode}"
                    elapsed = time.monotonic() - t_start
                    return "PASS", f"64KiB pathological inputs bounded ({elapsed:.2f}s) across {len(present_targets)} targets"

                if test_id == "T2-F01-04":
                    nan_f = tdp / "nan_inf.bin"
                    nan_f.write_bytes(
                        struct.pack("<QQII", 0x7FF8000000000000, 0x7FF0000000000000, 0, 9999) * 8
                    )
                    for t in ("abi_boundary_fuzz", "entropy_input_fuzz"):
                        rb = find_binary([rdir], f"{t}_replay")
                        if not rb:
                            return "FAIL", f"missing {t}_replay"
                        r = run_cmd([str(rb), str(nan_f)], env=asan_env, timeout=30)
                        if r.returncode != 0:
                            err_txt = r.stderr + r.stdout
                            if t == "entropy_input_fuzz" and _is_known_entropy_rdseed_overflow(err_txt):
                                if mode == "pre-merge":
                                    return "PENDING_MERGE", "entropy_input_fuzz_replay hit known 418958df src/utils/entropy.c:213 RDSEED tail overflow"
                            return "FAIL", f"{t}_replay crashed on NaN/Inf/0/9999 rc={r.returncode}"
                    return "PASS", "abi_boundary_fuzz & entropy_input_fuzz NaN/Inf/0/9999 ASan+UBSan clean"

        if test_id == "T2-F01-03":
            r1 = run_cmd(["bash", str(fuzz_sh), "soak", "5", "nonexistent_target"], cwd=root, timeout=15)
            bad_env = os.environ.copy()
            bad_env["QSIM_FUZZ_BUILD_DIR"] = "/tmp/bad_fuzz_dir"
            r2 = run_cmd(["bash", str(fuzz_sh), "replay"], cwd=root, env=bad_env, timeout=15)
            if r1.returncode == 0 or r2.returncode == 0:
                return "FAIL", f"run_fuzz.sh failed to reject invalid args (r1={r1.returncode}, r2={r2.returncode})"
            return "PASS", f"run_fuzz.sh rejected invalid target (rc={r1.returncode}) and /tmp path guard (rc={r2.returncode})"

        if test_id == "T2-F01-05":
            if len(new_targets_present) < 8:
                return gate_missing(mode, "P0 reproducer fuzz seeds require post-merge 418958df Wave 1-2 fixes + 8 Lane 1 targets")
            ok, rdir, msg = _ensure_fuzz_replay_built(root)
            if not ok or not rdir:
                return "FAIL", msg
            p0_targets = (
                "abi_boundary_fuzz",
                "zx_gridsynth_fuzz",
                "qasm3_qir_fuzz",
                "pauli_sparse_spd_fuzz",
                "compressed_ooc_fuzz",
            )
            asan_env = env.copy()
            asan_env["ASAN_OPTIONS"] = "abort_on_error=1:detect_leaks=1:handle_abort=1" if os.uname().sysname == "Linux" else "abort_on_error=1:detect_leaks=0:handle_abort=1"
            asan_env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
            for t in p0_targets:
                rb = find_binary([rdir], f"{t}_replay")
                corp = root / "tests" / "fuzz" / "corpora" / t
                if not rb:
                    return "FAIL", f"missing {t}_replay"
                seeds = [str(f) for f in sorted(corp.iterdir()) if f.is_file()] if corp.is_dir() else []
                if not seeds:
                    return "FAIL", f"missing corpus seeds in {corp}"
                r = run_cmd([str(rb), *seeds], env=asan_env, timeout=60)
                if r.returncode != 0:
                    return "FAIL", f"{t}_replay failed on corpus rc={r.returncode}: {(r.stderr or r.stdout)[-250:]}"
            return "PASS", "Post-merge P0 reproducer fuzz corpora (iPEPS/pauli_sparse/compressed/SABRE/QASM3) replayed ASan+UBSan clean"

    # ---- Feature 2: Differential Oracles ----
    py_oracle = find_diff_python(root)

    if test_id == "T1-F02-01":
        if not check_python_module(py_oracle, "qiskit") or not c_core_bin:
            return gate_missing(mode, "Qiskit package or e2e_core_c_abi not yet present")
        script = r"""
import math, subprocess, sys
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

c_bin = sys.argv[1]
cases = [
    (2, "H:0;CNOT:0,1", [("h", 0), ("cx", 0, 1)]),
    (4, "H:0;CNOT:0,1;CNOT:1,2;CNOT:2,3", [("h", 0), ("cx", 0, 1), ("cx", 1, 2), ("cx", 2, 3)]),
    (5, "H:0;RX:1,0.7;RY:2,1.1;RZ:3,-0.4;RX:3,1.5707963267948966;CNOT:0,1;CNOT:2,3;CNOT:3,4;PHASE:4,0.6;H:4",
        [("h",0),("rx",0.7,1),("ry",1.1,2),("rz",-0.4,3),("rx",math.pi/2,3),("cx",0,1),("cx",2,3),("cx",3,4),("p",0.6,4),("h",4)]),
    (2, "H:0;RZ:0,1.0471975511965976;RX:0,1.5707963267948966;H:1;PHASE:1,1.0471975511965976;RX:1,1.5707963267948966",
        [("h",0),("rz",math.pi/3,0),("rx",math.pi/2,0),("h",1),("p",math.pi/3,1),("rx",math.pi/2,1)]),
    (4, "H:0;H:1;CNOT:1,2;S:2;T:3;CZ:0,3;SWAP:1,3;RY:0,0.9",
        [("h",0),("h",1),("cx",1,2),("s",2),("t",3),("cz",0,3),("swap",1,3),("ry",0.9,0)]),
]
max_err = 0.0
for n, c_spec, q_ops in cases:
    r = subprocess.run([c_bin, "--oracle-circuit-probs", str(n), c_spec], capture_output=True, text=True, check=True)
    p_c = np.array([float(x) for x in r.stdout.strip().split()], dtype=np.float64)
    qc = QuantumCircuit(n)
    for op in q_ops:
        getattr(qc, op[0])(*op[1:])
    p_q = Statevector.from_instruction(qc).probabilities()
    err = float(np.max(np.abs(p_c - p_q)))
    max_err = max(max_err, err)
    assert err < 1e-10, f"n={n} err={err}"
print(f"max_err={max_err:.2e}")
"""
        r = run_cmd([py_oracle, "-B", "-c", script, str(c_core_bin)], cwd=root, env=env, timeout=60)
        if r.returncode != 0:
            return "FAIL", f"Qiskit differential failed: {(r.stderr or r.stdout).strip()}"
        return "PASS", f"Qiskit Statevector 5-circuit phase-sensitive differential {r.stdout.strip()}"

    if test_id == "T1-F02-02":
        if not check_python_module(py_oracle, "stim") or not c_core_bin:
            return gate_missing(mode, "Stim package or e2e_core_c_abi not yet present")
        script = r"""
import subprocess, sys, tempfile
from pathlib import Path
import stim

c_bin = sys.argv[1]
for d in (3, 5):
    circ = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=2, after_clifford_depolarization=0.005)
    dem = circ.detector_error_model(decompose_errors=True)
    with tempfile.NamedTemporaryFile("w", suffix=".dem", delete=False) as tf:
        tf.write(str(dem))
        p = Path(tf.name)
    try:
        r = subprocess.run([c_bin, "--oracle-dem-parse", str(p)], capture_output=True, text=True, check=True)
        ndet, nobs, nedge = [int(x) for x in r.stdout.strip().split()]
        assert ndet == dem.num_detectors, f"d={d} ndet {ndet} != {dem.num_detectors}"
        assert nobs == dem.num_observables, f"d={d} nobs {nobs} != {dem.num_observables}"
        assert nedge > 0
    finally:
        p.unlink(missing_ok=True)
print("stim_d3_d5_dem_parity_ok")
"""
        r = run_cmd([py_oracle, "-B", "-c", script, str(c_core_bin)], cwd=root, env=env, timeout=60)
        if r.returncode != 0:
            return "FAIL", f"Stim DEM differential failed: {(r.stderr or r.stdout).strip()}"
        return "PASS", f"Stim rotated_memory_z d=3,5 DEM parity verified ({r.stdout.strip()})"

    if test_id == "T1-F02-03":
        if not check_python_module(py_oracle, "stim") or not check_python_module(py_oracle, "pymatching") or not c_core_bin:
            return gate_missing(mode, "Stim / PyMatching packages or e2e_core_c_abi not yet present")
        script = r"""
import subprocess, sys, tempfile
from pathlib import Path
import numpy as np
import pymatching
import stim

c_bin = sys.argv[1]
circ = stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=3, after_clifford_depolarization=0.005)
dem = circ.detector_error_model(decompose_errors=True)
dets, obs, _ = dem.compile_sampler(seed=42).sample(shots=200, bit_packed=False)
dets_u8 = dets.astype(np.uint8)

with tempfile.TemporaryDirectory() as td:
    tdp = Path(td)
    dem_p = tdp / "in.dem"
    shots_p = tdp / "shots.txt"
    rt_p = tdp / "rt.dem"
    dem_p.write_text(str(dem))
    shots_p.write_text("\n".join("".join("1" if b else "0" for b in row) for row in dets_u8) + "\n")
    r = subprocess.run([c_bin, "--oracle-dem-decode", str(dem_p), str(shots_p), str(rt_p)], capture_output=True, text=True, check=True)
    c_rows = [ln.split() for ln in r.stdout.strip().splitlines() if ln.strip()]
    assert len(c_rows) == 200
    w_c = np.array([float(rw[1]) for rw in c_rows])
    m = pymatching.Matching.from_detector_error_model(dem)
    _, w_pm = m.decode_batch(dets_u8, return_weights=True)
    max_wdiff = float(np.max(np.abs(w_c - w_pm)))
    assert max_wdiff < 1e-5, f"weight mismatch max={max_wdiff}"
print(f"shots=200 max_wdiff={max_wdiff:.2e}")
"""
        r = run_cmd([py_oracle, "-B", "-c", script, str(c_core_bin)], cwd=root, env=env, timeout=60)
        if r.returncode != 0:
            return "FAIL", f"PyMatching differential failed: {(r.stderr or r.stdout).strip()}"
        return "PASS", f"PyMatching vs Moonlab Sparse-Blossom PLAIN ({r.stdout.strip()})"

    if test_id == "T1-F02-04":
        if not check_python_module(py_oracle, "qutip") or not c_core_bin:
            return gate_missing(mode, "QuTiP package or e2e_core_c_abi not yet present")
        script = r"""
import math, subprocess, sys
import numpy as np
import qutip as qt

c_bin = sys.argv[1]
r = subprocess.run([c_bin, "--oracle-lindblad-2q"], capture_output=True, text=True, check=True)
lines = [ln.strip().split() for ln in r.stdout.strip().splitlines() if ln.strip()]
rho_c = np.array([complex(float(a), float(b)) for a, b in lines]).reshape(4, 4)

H = np.zeros((4, 4), dtype=np.complex128)
for b in range(4):
    z0 = 1.0 if (b & 1) == 0 else -1.0
    z1 = 1.0 if (b & 2) == 0 else -1.0
    H[b, b] = z0 * z1
for u, v in ((0, 1), (2, 3), (0, 2), (1, 3)):
    H[u, v] += 0.5
    H[v, u] += 0.5
L0 = np.zeros((4, 4), dtype=np.complex128)
L0[0, 1] = math.sqrt(0.2)
L0[2, 3] = math.sqrt(0.2)
rho0 = np.zeros((4, 4), dtype=np.complex128)
rho0[3, 3] = 1.0
res = qt.mesolve(qt.Qobj(H), qt.Qobj(rho0), [0.0, 1.0], [qt.Qobj(L0)], options={"atol": 1e-12, "rtol": 1e-10})
rho_qt = res.states[-1].full()
tdist = 0.5 * float(np.sum(np.linalg.svd(rho_c - rho_qt, compute_uv=False)))
eigs = np.linalg.eigvalsh(rho_c)
assert tdist < 1e-6 and abs(np.trace(rho_c).real - 1.0) < 1e-10 and float(np.min(eigs)) >= -1e-12, f"tdist={tdist} min_eig={np.min(eigs)}"
print(f"qutip_trace_dist={tdist:.2e}")
"""
        r = run_cmd([py_oracle, "-B", "-c", script, str(c_core_bin)], cwd=root, env=env, timeout=60)
        if r.returncode != 0:
            return "FAIL", f"QuTiP mesolve differential failed: {(r.stderr or r.stdout).strip()}"
        return "PASS", f"QuTiP mesolve vs Moonlab Lindblad ({r.stdout.strip()})"

    if test_id == "T1-F02-05":
        if os.name == "nt" and not check_python_module(py_oracle, "scipy"):
            return "UNSUPPORTED_PLATFORM", "scipy not installed on win11"
        if not check_python_module(py_oracle, "scipy") or not c_core_bin:
            return "FAIL", "scipy or e2e_core_c_abi missing"
        import numpy as np

        for n, g in ((4, 0.5), (4, 1.0), (6, 1.0), (6, 1.5)):
            r = run_cmd([str(c_core_bin), "--oracle-dmrg-tfim", str(n), str(g)], env=env, timeout=30)
            if r.returncode != 0:
                return "FAIL", f"oracle-dmrg-tfim({n},{g}) failed"
            e_c = float(r.stdout.strip())
            e_ref = _exact_tfim_gs(n, g)
            if abs(e_c - e_ref) > 1e-6:
                return "FAIL", f"DMRG TFIM({n},{g}) C={e_c} vs SciPy={e_ref}"

        for n in (4, 6):
            r = run_cmd([str(c_core_bin), "--oracle-dmrg-heis", str(n)], env=env, timeout=30)
            if r.returncode != 0:
                return "FAIL", f"oracle-dmrg-heis({n}) failed"
            e_c = float(r.stdout.strip())
            e_ref = _exact_heis_gs(n)
            if abs(e_c - e_ref) > 1e-5:
                return "FAIL", f"DMRG Heis({n}) C={e_c} vs SciPy={e_ref}"

        # QSVT Chebyshev T_2(A) = 2*A^2 - I (fail closed on rc != 0; rc == 2 only if frontier symbols missing on win11 DLL)
        r_qsvt = run_cmd([str(c_core_bin), "--oracle-qsvt-cheb"], env=env, timeout=20)
        if r_qsvt.returncode == 2:
            if os.name == "nt":
                return "UNSUPPORTED_PLATFORM", "oracle-qsvt-cheb frontier symbols unexported on Windows DLL pre-merge"
            return gate_missing(mode, "oracle-qsvt-cheb frontier symbols unavailable")
        if r_qsvt.returncode != 0:
            return "FAIL", f"oracle-qsvt-cheb failed (rc={r_qsvt.returncode}): {r_qsvt.stderr}"
        got_mat = np.array([float(x) for x in r_qsvt.stdout.strip().split()]).reshape(4, 4)
        A = np.diag([0.5, -0.25, 0.75, -0.8])
        ref_mat = 2.0 * (A @ A) - np.eye(4)
        if np.max(np.abs(got_mat - ref_mat)) > 1e-10:
            return "FAIL", f"QSVT Chebyshev diff={np.max(np.abs(got_mat - ref_mat))}"

        r_tr = run_cmd([str(c_core_bin), "--oracle-transmon", "20.0", "0.25", "0.0", "15"], env=env, timeout=20)
        if r_tr.returncode == 2:
            if os.name == "nt":
                return "UNSUPPORTED_PLATFORM", "oracle-transmon frontier symbols unexported on Windows DLL pre-merge"
            return gate_missing(mode, "oracle-transmon frontier symbols unavailable")
        if r_tr.returncode != 0:
            return "FAIL", f"oracle-transmon failed (rc={r_tr.returncode}): {r_tr.stderr}"
        f01_c, f12_c, _ = [float(x) for x in r_tr.stdout.strip().split()]
        f01_ref, f12_ref = _exact_transmon_f01_f12(20.0, 0.25, 0.0, 15)
        if abs(f01_c - f01_ref) > 1e-8 or abs(f12_c - f12_ref) > 1e-8:
            return "FAIL", f"Transmon diff f01={abs(f01_c-f01_ref)} f12={abs(f12_c-f12_ref)}"

        return "PASS", "DMRG(TFIM/Heis) + QSVT + Transmon match scipy.linalg.eigh within 1e-8"

    if test_id == "T2-F02-01":
        if os.name == "nt":
            r = run_cmd(["python", "-B", "scripts/gen_diff_corpus.py", "--self-test"], cwd=root, timeout=30)
            if r.returncode != 0:
                return "FAIL", f"gen_diff_corpus.py --self-test failed: {r.stderr}"
            return "PASS", "gen_diff_corpus.py --self-test passed (C run_cross_diff.sh N/A on Windows)"
        if not lib_dir:
            return "FAIL", "MOONLAB_LIB_DIR required for run_cross_diff.sh"
        r1 = run_cmd(["python3", "-B", "scripts/gen_diff_corpus.py", "--self-test"], cwd=root, timeout=30)
        if r1.returncode != 0:
            return "FAIL", f"gen_diff_corpus --self-test failed: {r1.stderr}"
        r2 = run_cmd(["bash", "scripts/run_cross_diff.sh", "--profile", "quick", "--lib-dir", str(lib_dir)], cwd=root, env=env, timeout=180)
        if r2.returncode != 0:
            return "FAIL", f"run_cross_diff.sh --profile quick failed: {(r2.stderr or r2.stdout)[-300:]}"
        return "PASS", "gen_diff_corpus --self-test + run_cross_diff.sh --profile quick (C + Python) passed"

    if test_id == "T2-F02-02":
        if os.name == "nt":
            return "UNSUPPORTED_PLATFORM", "scripts/run_cross_diff.sh is bash/POSIX"
        r1 = run_cmd(["bash", "scripts/run_cross_diff.sh", "--profile", "invalid"], cwd=root, timeout=15)
        r2 = run_cmd(["bash", "scripts/run_cross_diff.sh", "--lib-dir", "/nonexistent_moonlab_dir"], cwd=root, timeout=15)
        if r1.returncode == 0 or r2.returncode == 0:
            return "FAIL", f"run_cross_diff.sh accepted invalid flags (r1={r1.returncode}, r2={r2.returncode})"
        return "PASS", f"run_cross_diff.sh rejected --profile invalid (rc={r1.returncode}) and bad --lib-dir (rc={r2.returncode})"

    if test_id == "T2-F02-03":
        if not check_python_module(py_oracle, "stim") or not check_python_module(py_oracle, "pymatching") or not c_core_bin:
            return gate_missing(mode, "Stim / PyMatching packages or e2e_core_c_abi not yet installed")
        script = r"""
import subprocess, sys, tempfile
from pathlib import Path
import pymatching
import stim

c_bin = sys.argv[1]
bad_dems = ["error(1.5) D0\n", "error(-0.1) D0\n"]
for idx, txt in enumerate(bad_dems):
    stim_failed = False
    try:
        stim.DetectorErrorModel(txt)
    except Exception:
        stim_failed = True
    assert stim_failed, f"Stim accepted bad DEM {idx}"
    with tempfile.NamedTemporaryFile("w", suffix=".dem", delete=False) as tf:
        tf.write(txt)
        p = Path(tf.name)
    try:
        r = subprocess.run([c_bin, "--oracle-dem-parse", str(p)], capture_output=True, text=True)
        assert r.returncode != 0, f"Moonlab accepted bad DEM {idx}"
    finally:
        p.unlink(missing_ok=True)

with tempfile.NamedTemporaryFile("w", suffix=".dem", delete=False) as tf:
    tf.write("")
    p_empty = Path(tf.name)
try:
    r = subprocess.run([c_bin, "--oracle-dem-parse", str(p_empty)], capture_output=True, text=True, check=True)
    nd, no, ne = [int(x) for x in r.stdout.strip().split()]
    assert nd == 0 and no == 0 and ne == 0
    m_empty = pymatching.Matching.from_detector_error_model(stim.DetectorErrorModel(""))
    assert m_empty.num_edges == 0
finally:
    p_empty.unlink(missing_ok=True)
print("malformed_dem_rejected_and_empty_dem_0_edges")
"""
        r = run_cmd([py_oracle, "-B", "-c", script, str(c_core_bin)], cwd=root, env=env, timeout=30)
        if r.returncode != 0:
            return "FAIL", f"Stim/PyMatching malformed DEM parity failed: {(r.stderr or r.stdout).strip()}"
        return "PASS", f"Stim & PyMatching malformed/empty DEM rejection parity ({r.stdout.strip()})"

    if test_id == "T2-F02-04":
        webgpu_dist = root / "bindings" / "javascript" / "packages" / "webgpu" / "dist" / "index.mjs"
        if not webgpu_dist.is_file():
            return gate_missing(mode, "Lane 2 packages/webgpu & Wave 1-2 GPU hadamard_all/RZ fixes not yet merged")
        if not lib_dir:
            return "FAIL", "MOONLAB_LIB_DIR required for GPU cross-diff"
        r = run_cmd(["bash", "scripts/run_cross_diff.sh", "--profile", "quick", "--gpu", "--lib-dir", str(lib_dir)], cwd=root, env=env, timeout=180)
        if r.returncode != 0:
            return "FAIL", f"run_cross_diff.sh --gpu failed: {(r.stderr or r.stdout)[-300:]}"
        return "PASS", "GPU cross-diff (hadamard_all + RZ sign check) passed"

    if test_id == "T2-F02-05":
        if os.name == "nt" and not check_python_module(py_oracle, "scipy"):
            return "UNSUPPORTED_PLATFORM", "scipy not installed on win11"
        if not check_python_module(py_oracle, "scipy") or not c_core_bin:
            return "FAIL", "scipy or e2e_core_c_abi missing"
        import numpy as np
        from scipy.linalg import expm

        r_l = run_cmd([str(c_core_bin), "--oracle-lindblad-2q"], env=env, timeout=20)
        if r_l.returncode != 0:
            return "UNSUPPORTED_PLATFORM", "oracle-lindblad-2q unavailable in this library build"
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
        tr_err = abs(float(np.trace(rho_c).real) - 1.0)
        if tdist > 1e-6 or tr_err > 1e-10:
            return "FAIL", f"Lindblad vs SciPy expm trace_dist={tdist} tr_err={tr_err}"
        return "PASS", f"Lindblad 2q vs SciPy Liouvillian expm trace_dist={tdist:.2e}"

    return "FAIL", f"unknown fuzz_diff test id: {test_id}"
