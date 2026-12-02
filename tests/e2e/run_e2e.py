#!/usr/bin/env python3
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import base64
import datetime as dt
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import time
import uuid
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from suites.common import (  # noqa: E402
    build_runtime_env,
    find_binary,
    find_e2e_bin_dir,
    find_lib_dir,
    gate_missing,
    make_result,
    run_c_binary_case,
    run_cmd,
)
from suites.suite_cli import run_cli_test  # noqa: E402
from suites.suite_docs_readiness import run_docs_readiness_test  # noqa: E402
from suites.suite_eshkol import run_eshkol_test  # noqa: E402
from suites.suite_fuzz_diff import run_fuzz_diff_test  # noqa: E402
from suites.suite_scenarios import run_scenario_test  # noqa: E402


def _evaluate_exit_gate(mode: str, results: list[dict[str, Any]], counts: dict[str, int]) -> bool:
    ok = counts.get("FAIL", 0) == 0 and counts.get("PASS", 0) > 0 and len(results) > 0
    if mode == "full":
        ok = (
            ok
            and counts.get("PENDING_MERGE", 0) == 0
            and counts.get("UNSUPPORTED_PLATFORM", 0) == 0
            and counts.get("PASS", 0) == len(results)
        )
    return ok


def _collect_leased_docs_baseline(repo_root: Path) -> str | None:
    if not (repo_root / ".git").exists():
        return None
    r_subj = subprocess.run(
        ["git", "-C", str(repo_root), "log", "-1", "--format=%s"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    if r_subj.returncode != 0 or r_subj.stdout.strip() == "e2e-stage":
        return None
    r_head = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    if r_head.returncode != 0:
        return None
    leased = ["docs/STABLE_ABI.md", "docs/PARITY_MATRIX.md"]
    r_st = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain=v1", "--untracked-files=all", "--", *leased],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    r_diff = subprocess.run(
        ["git", "-C", str(repo_root), "diff", "--name-only", "HEAD", "--", *leased],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    dirty_lines = [ln for ln in (r_st.stdout.splitlines() + r_diff.stdout.splitlines()) if ln.strip()]
    head_sha256: dict[str, str] = {}
    for rel in leased:
        r_blob = subprocess.run(
            ["git", "-C", str(repo_root), "show", f"HEAD:{rel}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if r_blob.returncode == 0:
            head_sha256[rel] = hashlib.sha256(r_blob.stdout).hexdigest()
    payload = {
        "head": r_head.stdout.strip(),
        "dirty": sorted(set(dirty_lines)),
        "head_sha256": head_sha256,
    }
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def _parse_tiers(tier_arg: str) -> set[int]:
    if tier_arg.strip().lower() == "all":
        return {1, 2, 3, 4}
    out: set[int] = set()
    for part in tier_arg.split(","):
        part = part.strip()
        if not part:
            continue
        t = int(part)
        if t not in (1, 2, 3, 4):
            raise ValueError(f"invalid tier: {t}")
        out.add(t)
    if not out:
        raise ValueError("empty --tier selection")
    return out


def _load_manifest() -> list[dict[str, Any]]:
    data = json.loads((THIS_DIR / "manifest.json").read_text(encoding="utf-8"))
    tests = data.get("tests", [])
    if len(tests) != 132:
        raise RuntimeError(f"manifest.json expected 132 tests, found {len(tests)}")
    return tests


def _run_js_test(test_id: str, mode: str, root: Path, env: dict[str, str]) -> tuple[str, str]:
    node_exe = shutil.which("node", path=env.get("PATH"))
    if not node_exe:
        for cand in ("/home/tyr/emsdk/node/24.19.0_64bit/bin/node", "/opt/homebrew/bin/node", "/usr/local/bin/node"):
            if Path(cand).is_file():
                node_exe = cand
                break
    if not node_exe:
        if os.name == "nt":
            return "UNSUPPORTED_PLATFORM", "Node.js not installed on win11"
        return gate_missing(mode, "node binary not found in PATH")
    r = run_cmd(
        [node_exe, str(THIS_DIR / "suites" / "suite_js.mjs"), "--mode", mode, "--test", test_id, "--root", str(root)],
        cwd=root,
        env=env,
        timeout=60,
    )
    for line in reversed(r.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                obj = json.loads(line)
                return str(obj.get("status", "FAIL")), str(obj.get("detail", ""))
            except json.JSONDecodeError:
                pass
    return "FAIL", (r.stderr or r.stdout or f"node exit {r.returncode}").strip()


def _execute_local(
    mode: str,
    tiers: set[int],
    lib_dir_arg: str | None,
    bin_dir_arg: str | None,
    json_out: Path | None,
    inject_failure: bool = False,
) -> int:
    tests = _load_manifest()
    lib_dir = find_lib_dir(REPO_ROOT, lib_dir_arg)
    bin_dir = find_e2e_bin_dir(REPO_ROOT, bin_dir_arg)
    env = build_runtime_env(lib_dir)

    dlopen_bin = find_binary([bin_dir], "e2e_dlopen_abi")
    core_bin = find_binary([bin_dir], "e2e_core_c_abi")
    p0_bin = find_binary([bin_dir], "e2e_p0_regressions")

    results: list[dict[str, Any]] = []
    selected = [t for t in tests if int(t["tier"]) in tiers]

    for idx, entry in enumerate(selected):
        tid = entry["id"]
        feat = entry["feature"]
        tier = int(entry["tier"])
        avail = entry["availability"]
        suite = entry["suite"]

        t0 = time.monotonic()
        if inject_failure and idx == 0:
            status, detail = "FAIL", "injected self-test assertion failure"
        elif avail == "POST_MERGE" and mode == "pre-merge":
            status, detail = "PENDING_MERGE", f"POST_MERGE test ({entry['title']}); gated in pre-merge mode"
        elif suite == "c_dlopen":
            if not dlopen_bin:
                status, detail = "FAIL", "e2e_dlopen_abi binary not built"
            else:
                status, detail = run_c_binary_case(dlopen_bin, tid, env)
        elif suite == "c_core":
            if not core_bin:
                status, detail = "FAIL", "e2e_core_c_abi binary not built"
            else:
                status, detail = run_c_binary_case(core_bin, tid, env)
        elif suite == "c_composite":
            if not dlopen_bin or not core_bin:
                status, detail = "FAIL", "e2e_dlopen_abi or e2e_core_c_abi binary not built"
            else:
                s1, d1 = run_c_binary_case(dlopen_bin, tid, env)
                s2, d2 = run_c_binary_case(core_bin, tid, env)
                if s1 == "FAIL" or s2 == "FAIL":
                    status, detail = "FAIL", f"dlopen({s1}: {d1}) | core({s2}: {d2})"
                elif s1 == "PASS" and s2 == "PASS":
                    status, detail = "PASS", f"dlopen({d1}) | core({d2})"
                else:
                    status, detail = (s1 if s1 != "PASS" else s2), f"dlopen({s1}: {d1}) | core({s2}: {d2})"
        elif suite == "c_p0":
            if not p0_bin:
                status, detail = "FAIL", "e2e_p0_regressions binary not built"
            else:
                status, detail = run_c_binary_case(p0_bin, tid, env)
        elif suite == "cli":
            status, detail = run_cli_test(tid, mode, REPO_ROOT, lib_dir, bin_dir, env)
        elif suite == "fuzz_diff":
            status, detail = run_fuzz_diff_test(tid, mode, REPO_ROOT, lib_dir, bin_dir, env)
        elif suite == "js":
            status, detail = _run_js_test(tid, mode, REPO_ROOT, env)
        elif suite == "eshkol":
            status, detail = run_eshkol_test(tid, mode, REPO_ROOT, lib_dir, bin_dir, env)
        elif suite == "docs_readiness":
            status, detail = run_docs_readiness_test(tid, mode, REPO_ROOT, lib_dir, bin_dir, env)
        elif suite == "scenarios":
            status, detail = run_scenario_test(tid, mode, REPO_ROOT, lib_dir, bin_dir, env)
        else:
            status, detail = "FAIL", f"unknown suite {suite}"

        dur_ms = (time.monotonic() - t0) * 1000.0
        if mode == "full" and status == "PENDING_MERGE":
            status = "FAIL"
            detail = f"STRICT_FULL_FORBIDS_PENDING_MERGE: {detail}"

        rec = make_result(tid, feat, tier, avail, status, dur_ms, detail)
        results.append(rec)
        print(f"[{status:20s}] {tid:10s} (T{tier} {feat:12s}) {dur_ms:7.1f}ms  {rec['detail']}")
        sys.stdout.flush()

    counts: dict[str, int] = {"PASS": 0, "FAIL": 0, "PENDING_MERGE": 0, "UNSUPPORTED_PLATFORM": 0}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1

    tier_breakdown: dict[str, dict[str, int]] = {}
    for t in sorted(tiers):
        sub = [r for r in results if r["tier"] == t]
        tier_breakdown[f"tier{t}"] = {
            "total": len(sub),
            "PASS": sum(1 for r in sub if r["status"] == "PASS"),
            "FAIL": sum(1 for r in sub if r["status"] == "FAIL"),
            "PENDING_MERGE": sum(1 for r in sub if r["status"] == "PENDING_MERGE"),
            "UNSUPPORTED_PLATFORM": sum(1 for r in sub if r["status"] == "UNSUPPORTED_PLATFORM"),
        }

    ok = _evaluate_exit_gate(mode, results, counts)

    summary = {
        "schema": "moonlab_e2e_report_v1",
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": mode,
        "tiers": sorted(tiers),
        "lib_dir": str(lib_dir) if lib_dir else None,
        "bin_dir": str(bin_dir) if bin_dir else None,
        "total_selected": len(results),
        "counts": counts,
        "tier_breakdown": tier_breakdown,
        "exit_code": 0 if ok else 1,
        "results": results,
    }

    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n=== E2E SUMMARY (mode={mode}): total={len(results)} "
        f"PASS={counts['PASS']} PENDING_MERGE={counts['PENDING_MERGE']} "
        f"UNSUPPORTED_PLATFORM={counts['UNSUPPORTED_PLATFORM']} FAIL={counts['FAIL']} ==="
    )
    return 0 if ok else 1


def _pack_workspace_tar(dest_tar: Path) -> None:
    ls = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    ).stdout
    files: list[str] = []
    for raw in ls.split(b"\0"):
        if not raw:
            continue
        rel = raw.decode("utf-8", "surrogateescape")
        if rel.startswith(("build/", "build-", "build_", ".worktrees/", "node_modules/", "scripts/icc_traces/")):
            continue
        if "/node_modules/" in rel or "/__pycache__/" in rel or rel.startswith("__pycache__/") or rel.endswith((".pyc", ".pyo")):
            continue
        if (REPO_ROOT / rel).exists():
            files.append(rel)

    list_file = dest_tar.with_suffix(".filelist")
    list_file.write_bytes(b"\0".join(p.encode("utf-8", "surrogateescape") for p in files))
    try:
        env = os.environ.copy()
        env["COPYFILE_DISABLE"] = "1"
        tar_cmd = ["tar"]
        if sys.platform == "darwin":
            tar_cmd.extend(["--no-xattrs", "--no-mac-metadata"])
        tar_cmd.extend(["-C", str(REPO_ROOT), "--null", "-T", str(list_file), "-czf", str(dest_tar)])
        subprocess.run(tar_cmd, env=env, check=True)
    finally:
        list_file.unlink(missing_ok=True)


def _run_remote_old_donkey(
    mode: str,
    tier_arg: str,
    json_out: Path | None,
    self_test: bool,
) -> int:
    run_id = uuid.uuid4().hex[:10]
    remote_dir = f"/data/moonlab-e2e-{run_id}"
    remote_json = f"{remote_dir}/e2e_report.json"

    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / f"moonlab-e2e-{run_id}.tar.gz"
        _pack_workspace_tar(tar_path)
        sz_mb = tar_path.stat().st_size / (1024 * 1024)
        print(f"[e2e] Syncing workspace ({sz_mb:.1f} MiB) to old-donkey:{remote_dir} ...")

        with tar_path.open("rb") as tf:
            p_stage = subprocess.run(
                [
                    "ssh", "-o", "BatchMode=yes", "old-donkey",
                    (
                        f"mkdir -p {shlex.quote(remote_dir)} && "
                        f"tar -xzf - -C {shlex.quote(remote_dir)} && "
                        f"cd {shlex.quote(remote_dir)} && "
                        f"git init -q && git config user.email e2e@local && git config user.name e2e && "
                        f"git add -A && git commit -q -m e2e-stage"
                    ),
                ],
                stdin=tf,
                check=False,
            )
        if p_stage.returncode != 0:
            print("[e2e] ERROR: failed to sync workspace to old-donkey", file=sys.stderr)
            return 1

    leased_baseline = _collect_leased_docs_baseline(REPO_ROOT)
    baseline_export = (
        f"export MOONLAB_E2E_LEASED_DOCS_BASELINE={shlex.quote(leased_baseline)}; "
        if leased_baseline
        else ""
    )

    try:
        if self_test:
            remote_cmd = (
                f'export PATH="/home/tyr/emsdk/node/24.19.0_64bit/bin:$PATH"; '
                f'export PYTHONDONTWRITEBYTECODE=1; '
                f"{baseline_export}"
                f"cd {shlex.quote(remote_dir)} && python3 -B tests/e2e/run_e2e.py --self-test --remote local"
            )
            r = subprocess.run(["ssh", "-o", "BatchMode=yes", "old-donkey", remote_cmd], check=False)
            return r.returncode

        remote_cmd = (
            f'export PATH="/home/tyr/emsdk/node/24.19.0_64bit/bin:$PATH"; '
            f'export PYTHONDONTWRITEBYTECODE=1; '
            f'export CC=/usr/bin/clang-21 CXX=/usr/bin/clang++-21; '
            f"{baseline_export}"
            f"cd {shlex.quote(remote_dir)} && "
            f"cmake -S . -B build-e2e-lib -G Ninja "
            f"-DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/usr/bin/clang-21 -DCMAKE_CXX_COMPILER=/usr/bin/clang++-21 "
            f"-DQSIM_BUILD_TESTS=OFF -DQSIM_BUILD_EXAMPLES=OFF -DQSIM_BUILD_BENCHMARKS=OFF "
            f"-DQSIM_ENABLE_FUZZING=OFF -DQSIM_WERROR=OFF && "
            f"cmake --build build-e2e-lib --target quantumsim hw_rng_probe moonlab-control-server -j 16 && "
            f"cmake -S tests/e2e -B build-e2e-tests -G Ninja "
            f"-DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/usr/bin/clang-21 -DCMAKE_CXX_COMPILER=/usr/bin/clang++-21 "
            f"-DMOONLAB_LIB_DIR={shlex.quote(remote_dir + '/build-e2e-lib')} && "
            f"cmake --build build-e2e-tests -j 16 && "
            f"python3 -B tests/e2e/run_e2e.py --remote local --mode {shlex.quote(mode)} --tier {shlex.quote(tier_arg)} "
            f"--lib-dir build-e2e-lib --bin-dir build-e2e-tests --json-out {shlex.quote(remote_json)}"
        )
        r = subprocess.run(["ssh", "-o", "BatchMode=yes", "old-donkey", remote_cmd], check=False)
        if json_out:
            json_out.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["scp", "-q", "-o", "BatchMode=yes", f"old-donkey:{remote_json}", str(json_out)],
                check=False,
            )
        return r.returncode
    finally:
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "old-donkey", f"rm -rf {shlex.quote(remote_dir)}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )


def _run_remote_win11(mode: str, tier_arg: str, json_out: Path | None) -> int:
    run_id = uuid.uuid4().hex[:10]
    remote_rel = f"src\\moonlab-e2e-{run_id}"
    remote_tar = f"src\\moonlab-e2e-{run_id}.tar.gz"

    with tempfile.TemporaryDirectory() as td:
        tar_path = Path(td) / f"moonlab-e2e-{run_id}.tar.gz"
        _pack_workspace_tar(tar_path)
        sz_mb = tar_path.stat().st_size / (1024 * 1024)
        print(f"[e2e] Syncing workspace ({sz_mb:.1f} MiB) to win11:%USERPROFILE%\\{remote_rel} ...")
        subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "win11", f"powershell -NoProfile -Command \"New-Item -ItemType Directory -Force -Path $env:USERPROFILE\\{remote_rel} | Out-Null\""],
            check=True,
        )
        subprocess.run(
            ["scp", "-q", "-o", "BatchMode=yes", str(tar_path), f"win11:{remote_tar.replace(chr(92), '/')}"],
            check=True,
        )

    leased_baseline = _collect_leased_docs_baseline(REPO_ROOT)
    baseline_ps = ""
    if leased_baseline:
        b64_baseline = base64.b64encode(leased_baseline.encode("utf-8")).decode("ascii")
        baseline_ps = f"$env:MOONLAB_E2E_LEASED_DOCS_BASELINE_B64 = '{b64_baseline}'; "

    try:
        ps_cmd = (
            f"$env:PYTHONDONTWRITEBYTECODE = '1'; "
            f"{baseline_ps}"
            f"$ws = Join-Path $env:USERPROFILE '{remote_rel}'; "
            f"$tgz = Join-Path $env:USERPROFILE '{remote_tar}'; "
            f"tar -xzf $tgz -C $ws; "
            f"if ($LASTEXITCODE -ne 0) {{ exit $LASTEXITCODE }}; "
            f"& (Join-Path $ws 'tests\\e2e\\win11_smoke.ps1') -WorkspaceDir $ws -Mode '{mode}' -Tier '{tier_arg}' -JsonOut (Join-Path $ws 'e2e_win11_smoke.json'); "
            f"exit $LASTEXITCODE"
        )
        r = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "win11", f"powershell -NoProfile -ExecutionPolicy Bypass -Command \"{ps_cmd}\""],
            check=False,
        )
        if json_out:
            json_out.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["scp", "-q", "-o", "BatchMode=yes", f"win11:{remote_rel.replace(chr(92), '/')}/e2e_win11_smoke.json", str(json_out)],
                check=False,
            )
        return r.returncode
    finally:
        subprocess.run(
            [
                "ssh", "-o", "BatchMode=yes", "win11",
                f"powershell -NoProfile -Command \"Remove-Item -Recurse -Force -ErrorAction SilentlyContinue (Join-Path $env:USERPROFILE '{remote_rel}'), (Join-Path $env:USERPROFILE '{remote_tar}')\"",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )


def _run_self_test() -> int:
    print("[self-test] 1/4: Verifying manifest.json coverage invariants & zero rsync usage...")
    tests = _load_manifest()
    ids = [t["id"] for t in tests]
    if len(ids) != len(set(ids)) or len(ids) != 132:
        print(f"[self-test] FAIL: duplicate or non-132 IDs in manifest.json ({len(ids)}/{len(set(ids))})", file=sys.stderr)
        return 1
    by_tier = {1: 0, 2: 0, 3: 0, 4: 0}
    for t in tests:
        by_tier[int(t["tier"])] += 1
    if by_tier[1] < 50 or by_tier[2] < 50 or by_tier[3] < 10 or by_tier[4] < 5:
        print(f"[self-test] FAIL: tier counts below threshold: {by_tier}", file=sys.stderr)
        return 1
    for p in THIS_DIR.rglob("*"):
        if p.is_file() and p.suffix in (".py", ".sh", ".mjs", ".ps1") and p.name != "run_e2e.py":
            if "rsync" in p.read_text(encoding="utf-8", errors="ignore"):
                print(f"[self-test] FAIL: forbidden rsync reference in {p}", file=sys.stderr)
                return 1
    print(f"[self-test] PASS: manifest 132 unique IDs {by_tier}, zero rsync")

    py_env = os.environ.copy()
    py_env["PYTHONDONTWRITEBYTECODE"] = "1"

    print("[self-test] 2/4: Verifying --mode full rejects absent lane deliverables (fail-closed)...")
    r_full = subprocess.run(
        [sys.executable, "-B", str(Path(__file__).resolve()), "--remote", "local", "--mode", "full", "--tier", "4"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=py_env,
        check=False,
    )
    if r_full.returncode == 0:
        print("[self-test] FAIL: --mode full unexpectedly exited 0 when lane deliverables are absent!", file=sys.stderr)
        return 1
    print(f"[self-test] PASS: --mode full failed closed (rc={r_full.returncode})")

    print("[self-test] 3/4: Verifying injected assertion failure causes nonzero exit...")
    r_inj = subprocess.run(
        [
            sys.executable, "-B", str(Path(__file__).resolve()),
            "--remote", "local", "--mode", "pre-merge", "--tier", "4", "--inject-failure",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=py_env,
        check=False,
    )
    if r_inj.returncode == 0:
        print("[self-test] FAIL: --inject-failure unexpectedly exited 0!", file=sys.stderr)
        return 1
    print(f"[self-test] PASS: injected assertion failure caught (rc={r_inj.returncode})")

    print("[self-test] 4/4: Verifying --mode full rejects UNSUPPORTED_PLATFORM...")
    bad_gate = _evaluate_exit_gate(
        "full",
        [{"status": "PASS"}, {"status": "UNSUPPORTED_PLATFORM"}],
        {"PASS": 1, "FAIL": 0, "PENDING_MERGE": 0, "UNSUPPORTED_PLATFORM": 1},
    )
    good_gate = _evaluate_exit_gate(
        "full",
        [{"status": "PASS"}],
        {"PASS": 1, "FAIL": 0, "PENDING_MERGE": 0, "UNSUPPORTED_PLATFORM": 0},
    )
    if bad_gate or not good_gate:
        print(f"[self-test] FAIL: exit gate check broken (bad_gate={bad_gate}, good_gate={good_gate})", file=sys.stderr)
        return 1
    print("[self-test] PASS: --mode full rejects UNSUPPORTED_PLATFORM and enforces 100% PASS")
    print("=== SELF-TEST PASS (fail-closed verified) ===")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Moonlab Opaque-Box E2E Test Runner")
    ap.add_argument("--mode", choices=["pre-merge", "full"], default="pre-merge")
    ap.add_argument("--strict-full", action="store_true", help="Alias for --mode full")
    ap.add_argument("--tier", default="all", help="1|2|3|4|all or comma list (e.g. 1,2)")
    ap.add_argument("--remote", choices=["local", "old-donkey", "win11"], default="local")
    ap.add_argument("--lib-dir", default=None)
    ap.add_argument("--bin-dir", default=None)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--inject-failure", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    mode = "full" if args.strict_full else args.mode
    json_out = Path(args.json_out).resolve() if args.json_out else None

    if args.self_test:
        if args.remote == "old-donkey":
            return _run_remote_old_donkey(mode, args.tier, json_out, self_test=True)
        return _run_self_test()

    if args.remote == "old-donkey":
        return _run_remote_old_donkey(mode, args.tier, json_out, self_test=False)
    if args.remote == "win11":
        return _run_remote_win11(mode, args.tier, json_out)

    tiers = _parse_tiers(args.tier)
    return _execute_local(mode, tiers, args.lib_dir, args.bin_dir, json_out, inject_failure=args.inject_failure)


if __name__ == "__main__":
    sys.exit(main())
