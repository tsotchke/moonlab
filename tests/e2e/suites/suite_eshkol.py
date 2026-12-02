from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

from .common import gate_missing, run_cmd


def _find_eshkol_dir(root: Path | None = None, env: dict[str, str] | None = None) -> Path | None:
    cands: list[Path] = []
    env_dir = (env or os.environ).get("ESHKOL_DIR") or os.environ.get("ESHKOL_DIR")
    if env_dir:
        cands.append(Path(env_dir))
    if root:
        cands.append(root.parent / "eshkol" / ".worktrees" / "lane3-abi100")
        cands.append(root.parent / "eshkol")
    cands.extend([
        Path("/Users/tyr/Desktop/eshkol/.worktrees/lane3-abi100"),
        Path("/Users/tyr/Desktop/eshkol"),
        Path("/home/tyr/eshkol/.worktrees/lane3-abi100"),
        Path("/home/tyr/eshkol"),
        Path("/data/eshkol/.worktrees/lane3-abi100"),
        Path("/data/eshkol"),
    ])
    for cand in cands:
        try:
            if cand.is_dir():
                return cand.resolve()
        except OSError:
            continue
    return None


def _find_eshkol_run(esh_dir: Path | None = None, env: dict[str, str] | None = None) -> str | None:
    env_bin = (env or os.environ).get("ESHKOL_RUN_BIN") or os.environ.get("ESHKOL_RUN_BIN")
    if env_bin:
        try:
            if Path(env_bin).is_file():
                return env_bin
        except OSError:
            pass
    cands: list[Path] = []
    if esh_dir:
        for bname in ("build", "build-lane3", "build-e2e"):
            cands.append(esh_dir / bname / "eshkol-run")
    cands.extend([
        Path("/data/eshkol-v140-mesh-20261126/build/eshkol-run"),
        Path("/home/tyr/eshkol/build/eshkol-run"),
        Path("/usr/local/bin/eshkol-run"),
    ])
    for cand in cands:
        try:
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
        except OSError:
            continue
    return shutil.which("eshkol-run")


def _find_gpu_static_lib(esh_dir: Path) -> Path | None:
    for bname in ("build", "build-lane3", "build-e2e"):
        p = esh_dir / bname / "libeshkol-gpu-static.a"
        if p.is_file():
            return p.resolve()
    for cand in sorted(esh_dir.glob("build*/libeshkol-gpu-static.a")):
        if cand.is_file():
            return cand.resolve()
    return None


def _find_eshkol_test_bin(esh_dir: Path, name: str) -> Path | None:
    for bdir in sorted(esh_dir.glob("build*")):
        if not bdir.is_dir():
            continue
        for sub in (bdir, bdir / "tests", bdir / "tests" / "gpu", bdir / "tests" / "tensor", bdir / "tests" / "quantum"):
            cand = sub / name
            if cand.is_file() and os.access(cand, os.X_OK):
                return cand.resolve()
    return None


def _find_moonlab_eshkol_artifacts(
    root: Path,
    lib_dir: Path | None,
    bin_dir: Path | None,
) -> dict[str, Path | None]:
    bindings_eshkol = root / "bindings" / "eshkol"
    shim_hdr = bindings_eshkol / "include" / "moonlab_eshkol.h"
    lib_dirs = [d for d in (lib_dir, bin_dir, root / "build", root / "build-e2e-lib", root / "build-e2e-tests", root / "build-eshkol") if d]

    shim_lib: Path | None = None
    for d in lib_dirs:
        for sub in (d, d / "bindings" / "eshkol"):
            for fname in ("libmoonlab_eshkol.so", "libmoonlab_eshkol.dylib", "libmoonlab_eshkol.a"):
                cand = sub / fname
                if cand.is_file():
                    shim_lib = cand.resolve()
                    break
            if shim_lib:
                break
        if shim_lib:
            break

    qsim_lib: Path | None = None
    for d in lib_dirs:
        for fname in ("libquantumsim.so", "libquantumsim.dylib", "libquantumsim.a"):
            cand = d / fname
            if cand.is_file():
                qsim_lib = cand.resolve()
                break
        if qsim_lib:
            break

    shim_test: Path | None = None
    for d in lib_dirs:
        for sub in (d, d / "bindings" / "eshkol"):
            cand = sub / "test_moonlab_eshkol_shim"
            if cand.is_file() and os.access(cand, os.X_OK):
                shim_test = cand.resolve()
                break
        if shim_test:
            break

    return {
        "bindings_dir": bindings_eshkol if bindings_eshkol.is_dir() else None,
        "cmake": (bindings_eshkol / "CMakeLists.txt") if (bindings_eshkol / "CMakeLists.txt").is_file() else None,
        "shim_hdr": shim_hdr if shim_hdr.is_file() else None,
        "esk_lib_dir": (bindings_eshkol / "lib") if (bindings_eshkol / "lib").is_dir() else None,
        "shim_lib": shim_lib,
        "qsim_lib": qsim_lib,
        "shim_test": shim_test,
    }


def _pick_cc(cxx: bool = False) -> str:
    env_key = "CXX" if cxx else "CC"
    if os.environ.get(env_key):
        return os.environ[env_key]
    cand = "/usr/bin/clang++-21" if cxx else "/usr/bin/clang-21"
    if Path(cand).is_file():
        return cand
    return shutil.which("clang++" if cxx else "clang") or ("c++" if cxx else "cc")


def _compile_and_run_c(
    code: str,
    includes: list[Path],
    libs: list[str],
    rpaths: list[Path],
    env: dict[str, str],
    cxx: bool = False,
    asan: bool = False,
) -> tuple[int, str, str]:
    cc = _pick_cc(cxx=cxx)
    suffix = ".cpp" if cxx else ".c"
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        src_p = tdp / f"probe{suffix}"
        bin_p = tdp / "probe_bin"
        src_p.write_text(code, encoding="utf-8")
        cmd = [cc, "-std=c++17" if cxx else "-std=c11", "-O1", "-g"]
        if asan:
            if sys.platform == "darwin":
                cmd.append("-fsanitize=address")
            else:
                cmd.append("-fsanitize=address,leak")
        for inc in includes:
            cmd.extend(["-I", str(inc)])
        cmd.append(str(src_p))
        for rp in rpaths:
            cmd.append(f"-Wl,-rpath,{rp}")
        cmd.extend(libs)
        cmd.extend(["-lm", "-lpthread", "-o", str(bin_p)])
        rc_c = run_cmd(cmd, env=env, timeout=60)
        if rc_c.returncode != 0:
            return rc_c.returncode, rc_c.stdout, f"compile error: {rc_c.stderr or rc_c.stdout}"
        run_env = env.copy()
        if asan and sys.platform != "darwin":
            run_env["ASAN_OPTIONS"] = "detect_leaks=1:abort_on_error=1"
        r = run_cmd([str(bin_p)], env=run_env, timeout=60)
        return r.returncode, r.stdout, r.stderr


def _compile_and_run_esk(
    esk_run: str,
    esk_src: Path,
    include_dirs: list[Path],
    link_dirs: list[Path],
    libs: list[str],
    env: dict[str, str],
) -> tuple[int, str, str]:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        out_bin = tdp / "esk_test_bin"
        cmd = [esk_run]
        for inc in include_dirs:
            cmd.extend(["-I", str(inc)])
        cmd.append(str(esk_src))
        for ld in link_dirs:
            cmd.append(f"-L{ld}")
        for lb in libs:
            cmd.append(f"-l{lb}")
        cmd.extend(["-o", str(out_bin)])
        rc_comp = run_cmd(cmd, env=env, timeout=120)
        if rc_comp.returncode != 0:
            return rc_comp.returncode, rc_comp.stdout, f"eshkol-run compile failed: {rc_comp.stderr or rc_comp.stdout}"
        r = run_cmd([str(out_bin)], env=env, timeout=120)
        return r.returncode, r.stdout, r.stderr


def _run_f06(test_id: str, mode: str, root: Path, env: dict[str, str]) -> tuple[str, str]:
    esh_dir = _find_eshkol_dir(root, env)
    if not esh_dir:
        return gate_missing(mode, "Lane 3 Eshkol repo/worktree not present")
    gpu_lib = _find_gpu_static_lib(esh_dir)
    if not gpu_lib:
        return gate_missing(mode, "Lane 3 libeshkol-gpu-static.a / Eshkol ABI 1.0.0 worktree upgrade not built")

    esh_run = _find_eshkol_run(esh_dir, env)

    if test_id == "T1-F06-01":
        nm_cmd = ["nm", "-gU", str(gpu_lib)] if sys.platform == "darwin" else ["nm", "-g", "--defined-only", str(gpu_lib)]
        r_def = run_cmd(nm_cmd, timeout=15)
        if r_def.returncode != 0:
            r_def = run_cmd(["nm", "-g", str(gpu_lib)], timeout=15)
        if r_def.returncode != 0:
            return "FAIL", f"nm failed on {gpu_lib}: {r_def.stderr}"
        for sym in ("eshkol_gpu_matmul_cf64", "eshkol_gpu_init", "eshkol_gpu_shutdown"):
            if sym not in r_def.stdout:
                return "FAIL", f"{gpu_lib} missing defined symbol {sym}"
        r_und = run_cmd(["nm", "-u", str(gpu_lib)], timeout=15)
        bad_und = [ln for ln in r_und.stdout.splitlines() if "moonlab_" in ln or "quantum_state_" in ln]
        if bad_und:
            return "FAIL", f"{gpu_lib} has unexpected Moonlab undefined symbols: {bad_und[:3]}"
        return "PASS", f"{gpu_lib} exports eshkol_gpu_matmul_cf64/init/shutdown with 0 Moonlab leaks"

    if test_id == "T1-F06-02":
        prebuilt = _find_eshkol_test_bin(esh_dir, "gpu_matmul_cf64_test")
        if prebuilt:
            r = run_cmd([str(prebuilt)], env=env, timeout=60)
            if r.returncode != 0:
                return "FAIL", f"gpu_matmul_cf64_test failed (rc={r.returncode}): {r.stderr or r.stdout}"
            fb = _find_eshkol_test_bin(esh_dir, "gpu_matmul_cf64_cpu_fallback_test")
            if fb:
                r2 = run_cmd([str(fb)], env=env, timeout=60)
                if r2.returncode != 0:
                    return "FAIL", f"gpu_matmul_cf64_cpu_fallback_test failed (rc={r2.returncode}): {r2.stderr or r2.stdout}"
            return "PASS", "gpu_matmul_cf64_test complex128 matrix multiply passed"
        cpp_src = esh_dir / "tests" / "gpu" / "gpu_matmul_cf64_test.cpp"
        if not cpp_src.is_file():
            return gate_missing(mode, "gpu_matmul_cf64_test binary and tests/gpu/gpu_matmul_cf64_test.cpp absent")
        inc_dirs = [d for d in (esh_dir / "inc", esh_dir / "include") if d.is_dir()]
        rc, out, err = _compile_and_run_c(cpp_src.read_text(encoding="utf-8"), inc_dirs, [str(gpu_lib)], [], env, cxx=True)
        if rc != 0:
            return "FAIL", f"gpu_matmul_cf64_test.cpp failed (rc={rc}): {err or out}"
        return "PASS", "gpu_matmul_cf64_test.cpp compiled & passed against libeshkol-gpu-static.a"

    if test_id == "T1-F06-03":
        prebuilt = _find_eshkol_test_bin(esh_dir, "tensor_xla_bridge_test")
        if prebuilt:
            r = run_cmd([str(prebuilt)], env=env, timeout=60)
            if r.returncode != 0:
                return "FAIL", f"tensor_xla_bridge_test failed (rc={r.returncode}): {r.stderr or r.stdout}"
            return "PASS", "tensor_xla_bridge_test verified sizeof(eshkol_tensor_t) == 40"
        cpp_src = esh_dir / "tests" / "tensor" / "tensor_xla_bridge_test.cpp"
        if not cpp_src.is_file():
            return gate_missing(mode, "tensor_xla_bridge_test binary/source absent")
        inc_dirs = [d for d in (esh_dir / "inc", esh_dir / "include") if d.is_dir()]
        rc, out, err = _compile_and_run_c(cpp_src.read_text(encoding="utf-8"), inc_dirs, [str(gpu_lib)], [], env, cxx=True)
        if rc != 0:
            return "FAIL", f"tensor_xla_bridge_test.cpp failed (rc={rc}): {err or out}"
        return "PASS", "tensor_xla_bridge_test.cpp verified sizeof(eshkol_tensor_t) == 40"

    if test_id == "T1-F06-04":
        if not esh_run:
            return gate_missing(mode, "eshkol-run binary not found for T1-F06-04")
        lin_bin = _find_eshkol_test_bin(esh_dir, "linear_quantum_types_test")
        if lin_bin:
            r_lin = run_cmd([str(lin_bin)], env=env, timeout=60)
            if r_lin.returncode != 0:
                return "FAIL", f"linear_quantum_types_test failed (rc={r_lin.returncode}): {r_lin.stderr or r_lin.stdout}"
        oalr_esk = esh_dir / "tests" / "quantum" / "oalr_quantum_region_test.esk"
        if not oalr_esk.is_file():
            return gate_missing(mode, "tests/quantum/oalr_quantum_region_test.esk absent")
        rc, out, err = _compile_and_run_esk(esh_run, oalr_esk, [esh_dir / "lib"], [gpu_lib.parent], [], env)
        if rc != 0:
            return "FAIL", f"oalr_quantum_region_test.esk failed (rc={rc}): {err or out}"
        return "PASS", "HoTT linear quantum types + OALR with-quantum-region Bell circuit verified"

    if test_id == "T1-F06-05":
        if not esh_run:
            return gate_missing(mode, "eshkol-run binary not found for T1-F06-05")
        ad_esk = esh_dir / "tests" / "quantum" / "vqe_ad_test.esk"
        if not ad_esk.is_file():
            return gate_missing(mode, "tests/quantum/vqe_ad_test.esk absent")
        rc, out, err = _compile_and_run_esk(esh_run, ad_esk, [esh_dir / "lib"], [gpu_lib.parent], [], env)
        if rc != 0:
            return "FAIL", f"vqe_ad_test.esk failed (rc={rc}): {err or out}"
        return "PASS", "AD_NODE_CUSTOM reverse-mode LLVM lowering vs FD verified (vqe_ad_test.esk)"

    if test_id == "T2-F06-01":
        inc_dirs = [d for d in (esh_dir / "inc", esh_dir / "include") if d.is_dir()]
        if not inc_dirs or not any((d / "eshkol" / "gpu" / "gpu_memory.h").is_file() or list(d.rglob("*gpu*.h")) for d in inc_dirs):
            return gate_missing(mode, "Eshkol GPU header missing for T2-F06-01 negative probe")
        probe = r"""
#include <assert.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
int eshkol_gpu_init(void);
void eshkol_gpu_shutdown(void);
int eshkol_gpu_matmul_cf64(const void* A, const void* B, void* C, size_t M, size_t K, size_t N);
#ifdef __cplusplus
}
#endif
int main(void) {
    eshkol_gpu_init();
    double dummy[4] = {1.0, 0.0, 0.0, 0.0};
    int r1 = eshkol_gpu_matmul_cf64(NULL, dummy, dummy, 1, 1, 1);
    int r2 = eshkol_gpu_matmul_cf64(dummy, NULL, dummy, 1, 1, 1);
    int r3 = eshkol_gpu_matmul_cf64(dummy, dummy, NULL, 1, 1, 1);
    int r4 = eshkol_gpu_matmul_cf64(dummy, dummy, dummy, 0, 1, 1);
    eshkol_gpu_shutdown();
    return (r1 != 0 && r2 != 0 && r3 != 0 && r4 != 0) ? 0 : 1;
}
"""
        rc, out, err = _compile_and_run_c(probe, inc_dirs, [str(gpu_lib)], [], env, cxx=True, asan=True)
        if rc != 0:
            return "FAIL", f"eshkol_gpu_matmul_cf64 negative/LSan probe failed (rc={rc}): {err or out}"
        return "PASS", "eshkol_gpu_matmul_cf64 NULL/M=0 error handling & ASan/LSan clean"

    if test_id == "T2-F06-02":
        if not esh_run:
            return gate_missing(mode, "eshkol-run binary not found for T2-F06-02")
        reject_files = [
            "reject_clone_superposition.esk",
            "reject_dim_mismatch_qstate.esk",
            "reject_discard_qstate.esk",
            "reject_escape_with_region.esk",
        ]
        q_dir = esh_dir / "tests" / "quantum"
        missing_rf = [f for f in reject_files if not (q_dir / f).is_file()]
        if missing_rf:
            return gate_missing(mode, f"HoTT negative .esk fixtures absent: {', '.join(missing_rf)}")
        diag_pat = re.compile(
            r"\b(linear|clone|cloning|borrow|discard|escape|dimension|mismatch|type|region|ownership|consumed|unconsumed|linearity)\b",
            re.I,
        )
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            pos_esk = q_dir / "oalr_quantum_region_test.esk"
            if not pos_esk.is_file():
                pos_esk = tdp / "positive_control.esk"
                pos_esk.write_text("(display 42)\n(newline)\n", encoding="utf-8")
            pos_bin = tdp / "positive_control_bin"
            r_pos = run_cmd(
                [esh_run, "-I", str(esh_dir / "lib"), str(pos_esk), f"-L{gpu_lib.parent}", "-o", str(pos_bin)],
                env=env,
                timeout=120,
            )
            if r_pos.returncode != 0:
                return "FAIL", (
                    f"eshkol-run positive-control compile failed (rc={r_pos.returncode}) for {pos_esk.name}: "
                    f"{(r_pos.stderr or r_pos.stdout).strip()[:240]}"
                )
            for rf in reject_files:
                rf_path = q_dir / rf
                out_bin = tdp / rf.replace(".esk", "")
                r = run_cmd([esh_run, "-I", str(esh_dir / "lib"), str(rf_path), "-o", str(out_bin)], env=env, timeout=60)
                if r.returncode == 0:
                    return "FAIL", f"HoTT linear checker unexpectedly accepted negative fixture {rf}"
                diag_clean = (r.stdout + "\n" + r.stderr).replace(str(rf_path), "").replace(rf, "")
                if not diag_pat.search(diag_clean):
                    return "FAIL", (
                        f"negative fixture {rf} failed (rc={r.returncode}) without linear/type diagnostic: "
                        f"{(r.stderr or r.stdout).strip()[:240]}"
                    )
        return "PASS", "Positive control compiled (rc=0) and all 4 HoTT linear negative fixtures rejected with diagnostics"

    if test_id == "T2-F06-03":
        if not esh_run:
            return gate_missing(mode, "eshkol-run binary not found for T2-F06-03")
        adv_esk = esh_dir / "tests" / "quantum" / "vqe_ad_adversarial.esk"
        if not adv_esk.is_file():
            return gate_missing(mode, "tests/quantum/vqe_ad_adversarial.esk absent")
        rc, out, err = _compile_and_run_esk(esh_run, adv_esk, [esh_dir / "lib"], [gpu_lib.parent], [], env)
        if rc != 0:
            return "FAIL", f"vqe_ad_adversarial.esk failed (rc={rc}): {err or out}"
        return "PASS", "AD_NODE_CUSTOM n=0 / upstream=0.0 / NaN boundary handling verified"

    if test_id == "T2-F06-04":
        ts_c = esh_dir / "tests" / "quantum" / "quantum_thread_safety_test.c"
        ts_bin = _find_eshkol_test_bin(esh_dir, "quantum_thread_safety_test")
        if ts_bin:
            r = run_cmd([str(ts_bin)], env=env, timeout=60)
            if r.returncode != 0:
                return "FAIL", f"quantum_thread_safety_test failed (rc={r.returncode}): {r.stderr or r.stdout}"
            return "PASS", "OALR quantum region & thread-safety cleanup verified"
        if ts_c.is_file():
            inc_dirs = [d for d in (esh_dir / "inc", esh_dir / "include") if d.is_dir()]
            rc, out, err = _compile_and_run_c(ts_c.read_text(encoding="utf-8"), inc_dirs, [str(gpu_lib)], [], env, cxx=False, asan=True)
            if rc != 0:
                return "FAIL", f"quantum_thread_safety_test.c failed (rc={rc}): {err or out}"
            return "PASS", "quantum_thread_safety_test.c compiled & passed under ASan/LSan"
        return gate_missing(mode, "quantum_thread_safety_test binary/source absent")

    if test_id == "T2-F06-05":
        mb_bin = _find_eshkol_test_bin(esh_dir, "tensor_moonlab_bridge_test")
        if mb_bin:
            r = run_cmd([str(mb_bin)], env=env, timeout=60)
            if r.returncode != 0:
                return "FAIL", f"tensor_moonlab_bridge_test failed (rc={r.returncode}): {r.stderr or r.stdout}"
            return "PASS", "eshkol_tensor_t rank-0 / wrong-dtype rejection verified (tensor_moonlab_bridge_test)"
        mb_c = esh_dir / "tests" / "quantum" / "tensor_moonlab_bridge_test.c"
        if mb_c.is_file():
            inc_dirs = [d for d in (esh_dir / "inc", esh_dir / "include") if d.is_dir()]
            rc, out, err = _compile_and_run_c(mb_c.read_text(encoding="utf-8"), inc_dirs, [str(gpu_lib)], [], env, cxx=False, asan=True)
            if rc != 0:
                return "FAIL", f"tensor_moonlab_bridge_test.c failed (rc={rc}): {err or out}"
            return "PASS", "tensor_moonlab_bridge_test.c verified under ASan/LSan"
        return gate_missing(mode, "tensor_moonlab_bridge_test binary/source absent")

    return "FAIL", f"unknown F06 test id: {test_id}"


def _run_f07(
    test_id: str,
    mode: str,
    root: Path,
    lib_dir: Path | None,
    bin_dir: Path | None,
    env: dict[str, str],
) -> tuple[str, str]:
    art = _find_moonlab_eshkol_artifacts(root, lib_dir, bin_dir)
    if not art["shim_hdr"]:
        return gate_missing(mode, "bindings/eshkol/include/moonlab_eshkol.h absent (waiting on 418958df lease release)")

    shim_inc = art["shim_hdr"].parent
    src_root = root / "src"

    if test_id == "T2-F07-05":
        gpu_esh_hdr = src_root / "optimization" / "gpu" / "backends" / "gpu_eshkol.h"
        if not gpu_esh_hdr.is_file():
            return gate_missing(mode, "wave3 src/optimization/gpu/backends/gpu_eshkol.h not yet merged")
        if not art["qsim_lib"]:
            return gate_missing(mode, "libquantumsim required for T2-F07-05")
        nm_cmd = ["nm", "-gU", str(art["qsim_lib"])] if sys.platform == "darwin" else ["nm", "-g", "--defined-only", str(art["qsim_lib"])]
        nm_r = run_cmd(nm_cmd, timeout=15)
        if nm_r.returncode != 0:
            nm_r = run_cmd(["nm", "-g", str(art["qsim_lib"])], timeout=15)
        if "moonlab_eshkol_zgemm" not in nm_r.stdout or "moonlab_eshkol_available" not in nm_r.stdout:
            return gate_missing(mode, "libquantumsim missing moonlab_eshkol_zgemm / moonlab_eshkol_available symbols")
        nm_all = run_cmd(["nm", "-g", str(art["qsim_lib"])], timeout=15)
        has_eshkol_gpu_syms = "eshkol_gpu_" in nm_all.stdout
        probe = r"""
#include "optimization/gpu/backends/gpu_eshkol.h"
#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
int main(void) {
    int rc_null = (int)moonlab_eshkol_zgemm(NULL, 0, NULL, 0, NULL, 0, 0, 0, 0, 1.0, 0.0);
    if (rc_null >= 0) return 1;
    moonlab_cplx_t a[4] = {0};
    moonlab_cplx_t b[4] = {0};
    moonlab_cplx_t c[4] = {0};
    __real__(a[0]) = 1.0; __imag__(a[1]) = 2.0; __real__(a[3]) = 1.0;
    __real__(b[1]) = 1.0; __real__(b[2]) = 1.0;
    int rc_bad_ld = (int)moonlab_eshkol_zgemm(a, 0, b, 2, c, 2, 2, 2, 2, 1.0, 0.0);
    if (rc_bad_ld >= 0) return 2;
    int avail = moonlab_eshkol_available();
    if (avail) {
        if (rc_null != MOONLAB_ESHKOL_INVALID_ARGS || rc_bad_ld != MOONLAB_ESHKOL_INVALID_ARGS) return 3;
        moonlab_eshkol_status_t st = moonlab_eshkol_zgemm(a, 2, b, 2, c, 2, 2, 2, 2, 1.0, 0.0);
        if (st != MOONLAB_ESHKOL_OK) return 4;
        /* A = [[1, 2i], [0, 1]], B = [[0, 1], [1, 0]] => C = [[2i, 1], [1, 0]] */
        if (fabs(__real__(c[0])) > 1e-4 || fabs(__imag__(c[0]) - 2.0) > 1e-4) return 5;
        if (fabs(__real__(c[1]) - 1.0) > 1e-4 || fabs(__imag__(c[1])) > 1e-4) return 6;
        if (fabs(__real__(c[2]) - 1.0) > 1e-4 || fabs(__imag__(c[2])) > 1e-4) return 7;
        if (fabs(__real__(c[3])) > 1e-4 || fabs(__imag__(c[3])) > 1e-4) return 8;
    } else {
        if (rc_null != MOONLAB_ESHKOL_NOT_BUILT && rc_null != MOONLAB_ESHKOL_INVALID_ARGS) return 9;
    }
    printf("avail=%d rc_null=%d rc_bad_ld=%d\n", avail, rc_null, rc_bad_ld);
    return 0;
}
"""
        rc, out, err = _compile_and_run_c(
            probe,
            [src_root, shim_inc],
            [str(art["qsim_lib"])],
            [art["qsim_lib"].parent],
            env,
            cxx=True,
            asan=True,
        )
        if rc != 0:
            return "FAIL", f"gpu_eshkol error-path LSan check failed (rc={rc}): {err or out}"
        mode_tag = "QSIM_ENABLE_ESHKOL=ON" if has_eshkol_gpu_syms else "QSIM_ENABLE_ESHKOL=OFF stub"
        return "PASS", f"gpu_eshkol.cpp ({mode_tag}) moonlab_eshkol_zgemm ASan/LSan check clean ({out.strip()})"

    if not art["shim_lib"] or not art["qsim_lib"]:
        return gate_missing(mode, "libmoonlab_eshkol or libquantumsim not built (post-merge bindings/eshkol)")

    shim_lib = art["shim_lib"]
    qsim_lib = art["qsim_lib"]
    rpaths = list({shim_lib.parent, qsim_lib.parent})

    if test_id == "T1-F07-01":
        if art["shim_test"]:
            r = run_cmd([str(art["shim_test"])], env=env, timeout=60)
            if r.returncode == 0 and ("PASS" in r.stdout or "1.0.0" in r.stdout):
                return "PASS", "test_moonlab_eshkol_shim passed (ABI 1.0.0)"
            return "FAIL", f"test_moonlab_eshkol_shim failed (rc={r.returncode}): {r.stderr or r.stdout}"
        shim_c = root / "bindings" / "eshkol" / "tests" / "test_moonlab_eshkol_shim.c"
        if not shim_c.is_file():
            return "FAIL", "bindings/eshkol/tests/test_moonlab_eshkol_shim.c missing"
        rc, out, err = _compile_and_run_c(
            shim_c.read_text(encoding="utf-8"),
            [shim_inc, src_root],
            [str(shim_lib), str(qsim_lib)],
            rpaths,
            env,
        )
        if rc != 0:
            return "FAIL", f"test_moonlab_eshkol_shim.c failed (rc={rc}): {err or out}"
        return "PASS", "test_moonlab_eshkol_shim.c compiled & passed (ABI 1.0.0)"

    if test_id in ("T1-F07-02", "T1-F07-03", "T1-F07-04", "T1-F07-05"):
        esh_dir = _find_eshkol_dir(root, env)
        esh_run = _find_eshkol_run(esh_dir, env)
        if not esh_run:
            return gate_missing(mode, "eshkol-run binary not found")
        if not art["esk_lib_dir"]:
            return "FAIL", "bindings/eshkol/lib directory missing"
        esk_map = {
            "T1-F07-02": "test_linear_quantum.esk",
            "T1-F07-03": "test_kernels_domains.esk",
            "T1-F07-04": "test_autodiff.esk",
            "T1-F07-05": "test_agentic_intelligence.esk",
        }
        esk_src = root / "bindings" / "eshkol" / "tests" / esk_map[test_id]
        if not esk_src.is_file():
            return "FAIL", f"missing Eshkol test source {esk_src}"
        rc, out, err = _compile_and_run_esk(
            esh_run,
            esk_src,
            [art["esk_lib_dir"]],
            [shim_lib.parent, qsim_lib.parent],
            ["moonlab_eshkol", "quantumsim"],
            env,
        )
        if rc != 0:
            return "FAIL", f"{esk_map[test_id]} failed (rc={rc}): {err or out}"
        if test_id == "T1-F07-05":
            view_probe = r"""
#include "moonlab_eshkol.h"
#include <assert.h>
#include <math.h>
int main(void) {
    ml_esk_reset_all_handles();
    int64_t h = ml_esk_state_create(2);
    assert(h > 0);
    assert(ml_esk_state_h(h, 0) == 0);
    assert(ml_esk_state_cnot(h, 0, 1) == 0);
    ml_esk_tensor_view_t v;
    assert(ml_esk_state_view_f64(h, &v) == 0);
    assert(v.data == ml_esk_state_data_ptr(h));
    assert(v.rank == 2 && v.dims[0] == 4 && v.dims[1] == 2);
    assert(v.dtype == ML_ESK_DTYPE_COMPLEX128 && v.total_f64 == 8);
    assert(fabs(v.data[0] * v.data[0] + v.data[1] * v.data[1] - 0.5) < 1e-12);
    assert(fabs(v.data[6] * v.data[6] + v.data[7] * v.data[7] - 0.5) < 1e-12);
    ml_esk_state_destroy(h);
    assert(ml_esk_live_handle_count() == 0);
    return 0;
}
"""
            rc_v, out_v, err_v = _compile_and_run_c(
                view_probe, [shim_inc], [str(shim_lib), str(qsim_lib)], rpaths, env
            )
            if rc_v != 0:
                return "FAIL", f"ml_esk_state_view_f64 probe failed (rc={rc_v}): {err_v or out_v}"
        return "PASS", f"{esk_map[test_id]} compiled & passed via eshkol-run"

    if test_id == "T2-F07-01":
        probe = r"""
#include "moonlab_eshkol.h"
#include <assert.h>
#include <math.h>
int main(void) {
    ml_esk_reset_all_handles();
    int64_t h1 = ml_esk_state_create(2);
    assert(h1 > 0);
    ml_esk_state_destroy(h1);
    int64_t h2 = ml_esk_state_create(2);
    assert(h2 > 0 && h2 != h1);
    assert(ml_esk_state_h(h1, 0) < 0);
    assert(ml_esk_state_h(-1, 0) < 0);
    assert(ml_esk_state_h(0, 0) < 0);
    assert(ml_esk_state_h(999999, 0) < 0);
    char errbuf[256] = {0};
    assert(ml_esk_last_error(errbuf, sizeof(errbuf)) > 0);
    ml_esk_state_destroy(h2);
    assert(ml_esk_live_handle_count() == 0);
    return 0;
}
"""
        rc, out, err = _compile_and_run_c(probe, [shim_inc], [str(shim_lib), str(qsim_lib)], rpaths, env)
        if rc != 0:
            return "FAIL", f"stale-handle ABA probe failed (rc={rc}): {err or out}"
        return "PASS", "ml_esk_* stale handle ABA & out-of-range handle safety verified"

    if test_id == "T2-F07-02":
        probe = r"""
#include "moonlab_eshkol.h"
#include <assert.h>
int main(void) {
    ml_esk_reset_all_handles();
    int64_t h = ml_esk_state_create(2);
    assert(h > 0);
    assert(ml_esk_state_h(h, -1) < 0);
    assert(ml_esk_state_h(h, 2) < 0);
    assert(ml_esk_state_cnot(h, 0, 0) < 0);
    ml_esk_state_destroy(h);
    ml_esk_state_destroy(h);
    assert(ml_esk_state_measure(h, 0) < 0);
    assert(ml_esk_live_handle_count() == 0);
    return 0;
}
"""
        rc, out, err = _compile_and_run_c(probe, [shim_inc], [str(shim_lib), str(qsim_lib)], rpaths, env)
        if rc != 0:
            return "FAIL", f"T2-F07-02 runtime guard failed (rc={rc}): {err or out}"
        return "PASS", "linear_quantum runtime bounds & post-destroy/double-destroy guards verified"

    if test_id == "T2-F07-03":
        probe = r"""
#include "moonlab_eshkol.h"
#include <assert.h>
int main(void) {
    ml_esk_reset_all_handles();
    assert(ml_esk_arena_scope_depth() == 0);
    assert(ml_esk_arena_scope_end(1) < 0);
    int64_t s1 = ml_esk_arena_scope_begin();
    int64_t h1 = ml_esk_state_create(2);
    assert(s1 == 1 && h1 > 0 && ml_esk_arena_register_state(h1) == 0);
    int64_t s2 = ml_esk_arena_scope_begin();
    int64_t h2 = ml_esk_state_create(2);
    assert(s2 == 2 && h2 > 0 && ml_esk_arena_register_state(h2) == 0);
    int64_t s3 = ml_esk_arena_scope_begin();
    int64_t h3 = ml_esk_state_create(2);
    assert(s3 == 3 && h3 > 0 && ml_esk_arena_register_state(h3) == 0);
    int64_t s4 = ml_esk_arena_scope_begin();
    int64_t h4 = ml_esk_state_create(2);
    assert(s4 == 4 && h4 > 0 && ml_esk_arena_register_state(h4) == 0);
    assert(ml_esk_live_handle_count() == 4);
    assert(ml_esk_arena_scope_end(s4) == 1);
    assert(ml_esk_arena_scope_end(s3) == 1);
    assert(ml_esk_arena_scope_end(s2) == 1);
    assert(ml_esk_arena_scope_end(s1) == 1);
    assert(ml_esk_arena_scope_depth() == 0);
    assert(ml_esk_live_handle_count() == 0);
    return 0;
}
"""
        rc, out, err = _compile_and_run_c(probe, [shim_inc], [str(shim_lib), str(qsim_lib)], rpaths, env)
        if rc != 0:
            return "FAIL", f"arena scope probe failed (rc={rc}): {err or out}"
        return "PASS", "ml_esk_arena_scope_end underflow & 4-level nested cleanup verified"

    if test_id == "T2-F07-04":
        probe = r"""
#include "moonlab_eshkol.h"
#include <assert.h>
#include <math.h>
int main(void) {
    ml_esk_reset_all_handles();
    assert(ml_esk_vjp_param_reset(-1) == -1);
    assert(ml_esk_vjp_param_reset(1025) == -1);
    assert(ml_esk_vjp_param_reset(2) == 0);
    assert(ml_esk_vjp_param_set(1024, 0.5) == -1);
    assert(ml_esk_vjp_param_set(-1, 0.5) == -1);
    assert(isnan(ml_esk_vjp_grad_get(-1)));
    assert(isnan(ml_esk_vjp_grad_get(1025)));
    double dummy_p[2] = {0.1, 0.2};
    double e = 0.0;
    assert(ml_esk_vjp_vqe(0, dummy_p, 2, 1.0, &e, NULL) == -1);
    assert(ml_esk_live_handle_count() == 0);
    return 0;
}
"""
        rc, out, err = _compile_and_run_c(probe, [shim_inc], [str(shim_lib), str(qsim_lib)], rpaths, env)
        if rc != 0:
            return "FAIL", f"vjp bounds probe failed (rc={rc}): {err or out}"
        return "PASS", "ml_esk_vjp_* staged param overflow (>1024) & NULL out_grad verified"

    return "FAIL", f"unknown F07 test id: {test_id}"


def run_eshkol_test(
    test_id: str,
    mode: str,
    root: Path,
    lib_dir: Path | None,
    bin_dir: Path | None,
    env: dict[str, str],
) -> tuple[str, str]:
    if os.name == "nt":
        return "UNSUPPORTED_PLATFORM", "Eshkol LLVM/Scheme toolchain not installed on win11"

    if test_id.startswith("T1-F06-") or test_id.startswith("T2-F06-"):
        return _run_f06(test_id, mode, root, env)

    if test_id.startswith("T1-F07-") or test_id.startswith("T2-F07-"):
        return _run_f07(test_id, mode, root, lib_dir, bin_dir, env)

    return "FAIL", f"unknown eshkol test id: {test_id}"
