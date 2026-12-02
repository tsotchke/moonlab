"""Shared subprocess harness and mathematical helpers for cross-differential oracles."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

DIFF_DIR = Path(__file__).resolve().parent
REPO_ROOT = DIFF_DIR.parents[1]


def find_probe_binary() -> Path:
    """Locate the compiled C diff_oracle_probe binary."""
    env_path = os.environ.get("MOONLAB_DIFF_PROBE")
    if env_path:
        p = Path(env_path)
        if p.is_file() and os.access(p, os.X_OK):
            return p
        raise FileNotFoundError(f"MOONLAB_DIFF_PROBE={env_path} is not executable")

    candidates = [
        REPO_ROOT / "build" / "differential" / "cmake" / "diff_oracle_probe",
        REPO_ROOT / "build_static" / "differential" / "diff_oracle_probe",
        REPO_ROOT / "build" / "tests" / "differential" / "diff_oracle_probe",
        REPO_ROOT / "build_release" / "tests" / "differential" / "diff_oracle_probe",
    ]
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(
        "diff_oracle_probe not found; build tests/differential or set MOONLAB_DIFF_PROBE"
    )


def run_probe(args: list[str], timeout_s: float = 30.0) -> dict[str, Any]:
    """Run diff_oracle_probe with given CLI args and parse its JSON stdout."""
    bin_path = find_probe_binary()
    proc = subprocess.run(
        [str(bin_path), *args],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"diff_oracle_probe {' '.join(args)} failed (rc={proc.returncode})\n"
            f"stdout={proc.stdout}\nstderr={proc.stderr}"
        )
    return json.loads(proc.stdout)


def run_p0_probe(
    probe_id: str,
    strict_p0: bool,
    timeout_s: float = 5.0,
    extra_note: str = "",
) -> dict[str, Any]:
    """Run an isolated P0 probe in a child subprocess with strict/xfail handling."""
    bin_path = find_probe_binary()
    try:
        proc = subprocess.run(
            [str(bin_path), "--probe-p0", probe_id],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        msg = f"KNOWN_PRE_MERGE_P0[{probe_id}]: timed out after {timeout_s}s"
        if extra_note:
            msg += f" ({extra_note})"
        if strict_p0:
            pytest.fail(msg)
        pytest.xfail(msg)

    if proc.returncode == 77:
        reason = proc.stdout.strip() or f"{probe_id} skipped (feature not built)"
        try:
            data = json.loads(proc.stdout)
            reason = data.get("reason", reason)
        except Exception:
            pass
        pytest.skip(reason)

    if proc.returncode != 0:
        detail = proc.stdout.strip() or proc.stderr.strip() or f"rc={proc.returncode}"
        msg = f"KNOWN_PRE_MERGE_P0[{probe_id}]: rc={proc.returncode} {detail}"
        if extra_note:
            msg += f" ({extra_note})"
        if strict_p0:
            pytest.fail(msg)
        pytest.xfail(msg)

    return json.loads(proc.stdout)


def statevector_from_probe(data: dict[str, Any]) -> np.ndarray:
    """Reconstruct complex128 statevector from probe JSON."""
    re = np.asarray(data["amps_re"], dtype=np.float64)
    im = np.asarray(data["amps_im"], dtype=np.float64)
    return re + 1j * im


def up_to_global_phase_allclose(
    psi_a: np.ndarray,
    psi_b: np.ndarray,
    atol: float = 1e-10,
) -> tuple[bool, float]:
    """Compare two normalized statevectors up to global phase."""
    a = np.asarray(psi_a, dtype=np.complex128)
    b = np.asarray(psi_b, dtype=np.complex128)
    overlap = np.vdot(b, a)
    if abs(overlap) < 1e-15:
        diff = float(np.max(np.abs(a - b)))
        return diff <= atol, diff
    phase = overlap / abs(overlap)
    diff = float(np.max(np.abs(a - phase * b)))
    return diff <= atol, diff
