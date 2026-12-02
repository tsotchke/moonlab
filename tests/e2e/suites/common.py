from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any


def repo_root_from_file(here: str | Path) -> Path:
    return Path(here).resolve().parents[3]


def find_lib_dir(root: Path, explicit: str | None = None) -> Path | None:
    cands: list[Path] = []
    if explicit:
        cands.append(Path(explicit))
    env_dir = os.environ.get("MOONLAB_LIB_DIR")
    if env_dir:
        cands.append(Path(env_dir))
    cands.extend([
        root / "build-e2e-lib",
        root / "build",
        root / "build_release",
    ])
    for d in cands:
        if not d.is_dir():
            continue
        for pat in ("libquantumsim.*", "quantumsim.*"):
            if list(d.glob(pat)):
                return d.resolve()
    return None


def find_e2e_bin_dir(root: Path, explicit: str | None = None) -> Path | None:
    cands: list[Path] = []
    if explicit:
        cands.append(Path(explicit))
    env_dir = os.environ.get("MOONLAB_E2E_BIN_DIR")
    if env_dir:
        cands.append(Path(env_dir))
    cands.extend([
        root / "build-e2e-tests",
        root / "tests" / "e2e" / "build",
    ])
    for d in cands:
        if d.is_dir():
            return d.resolve()
    return None


def find_binary(search_dirs: list[Path | None], name: str) -> Path | None:
    exts = ("", ".exe") if os.name == "nt" else ("",)
    for d in search_dirs:
        if not d:
            continue
        for ext in exts:
            p = d / f"{name}{ext}"
            if p.is_file():
                return p
    return None


def find_diff_python(root: Path) -> str:
    for cand in (
        Path("/data/moonlab-diff-venv/bin/python"),
        root / ".venv-diff" / "bin" / "python",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return sys.executable


def check_python_module(py_exe: str, mod: str) -> bool:
    try:
        r = subprocess.run(
            [py_exe, "-c", f"import {mod}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
        return r.returncode == 0
    except Exception:
        return False


def gate_missing(mode: str, detail: str) -> tuple[str, str]:
    if mode == "full":
        return "FAIL", f"STRICT_FULL_MISSING: {detail}"
    return "PENDING_MERGE", detail


def make_result(
    test_id: str,
    feature: str,
    tier: int,
    availability: str,
    status: str,
    duration_ms: float,
    detail: str,
) -> dict[str, Any]:
    return {
        "id": test_id,
        "feature": feature,
        "tier": tier,
        "availability": availability,
        "status": status,
        "duration_ms": round(duration_ms, 2),
        "detail": detail.replace("\n", " ").strip(),
    }


def run_cmd(
    argv: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int = 120,
) -> subprocess.CompletedProcess[str]:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    return subprocess.run(
        argv,
        cwd=str(cwd) if cwd else None,
        env=merged_env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )


def build_runtime_env(lib_dir: Path | None) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    if lib_dir:
        ld = str(lib_dir)
        env["MOONLAB_LIB_DIR"] = ld
        if sys.platform == "darwin":
            prev = env.get("DYLD_LIBRARY_PATH", "")
            env["DYLD_LIBRARY_PATH"] = f"{ld}:{prev}" if prev else ld
        elif os.name != "nt":
            prev = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{ld}:{prev}" if prev else ld
        else:
            prev = env.get("PATH", "")
            env["PATH"] = f"{ld};{prev}" if prev else ld
        for cand in ("libquantumsim.so", "libquantumsim.dylib", "quantumsim.dll", "libquantumsim.dll"):
            p = lib_dir / cand
            if p.is_file():
                env["MOONLAB_QUANTUMSIM_LIBRARY"] = str(p)
                break
    return env


def run_c_binary_case(
    bin_path: Path,
    test_id: str,
    env: dict[str, str],
    timeout: int = 120,
) -> tuple[str, str]:
    proc = run_cmd([str(bin_path), "--test", test_id], env=env, timeout=timeout)
    for line in proc.stdout.splitlines():
        if line.startswith("E2E_CASE "):
            # E2E_CASE id=... status=... detail="..."
            parts = line.split(" status=", 1)
            if len(parts) == 2:
                st_part, rest = parts[1].split(" detail=", 1)
                detail = rest.strip().strip('"')
                return st_part.strip(), detail
    err = (proc.stderr or proc.stdout).strip()
    return ("PASS" if proc.returncode == 0 else "FAIL"), (err or f"exit={proc.returncode}")
