"""Oracle 3: Cross-differential verification against PyMatching (MWPM + Sparse Blossom + qLDPC)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pymatching
import pytest
import stim

from diff_oracle_common import run_probe


def _write_shots_file(path: Path, det_shots: np.ndarray) -> None:
    nshots, ndet = det_shots.shape
    lines = [str(nshots)]
    for s in range(nshots):
        lines.append(" ".join(str(int(x)) for x in det_shots[s]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.parametrize("distance,rounds", [(3, 3), (5, 3)])
@pytest.mark.parametrize("impl", ["dense", "sparse"])
def test_pymatching_mwpm_plain_exact_weights_and_ler(
    tmp_path: Path, distance: int, rounds: int, impl: str
) -> None:
    circ = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=0.015,
        before_measure_flip_probability=0.015,
    )
    dem = circ.detector_error_model(decompose_errors=True)
    dem_file = tmp_path / f"surf_{distance}.dem"
    dem_file.write_text(str(dem), encoding="utf-8")

    nshots = 512
    det_shots, obs_actual = circ.compile_detector_sampler(seed=4242).sample(
        shots=nshots, separate_observables=True
    )
    shots_file = tmp_path / f"shots_{distance}.txt"
    _write_shots_file(shots_file, det_shots)

    pm = pymatching.Matching.from_detector_error_model(dem)
    pm_obs, pm_weights = pm.decode_batch(det_shots, return_weights=True)

    m_res = run_probe(
        [
            "--probe",
            "mwpm",
            "--dem-file",
            str(dem_file),
            "--shots-file",
            str(shots_file),
            "--mode",
            "plain",
            "--impl",
            impl,
        ]
    )
    assert m_res["rc"] == nshots
    m_obs = np.asarray(m_res["obs"], dtype=np.uint8)
    m_weights = np.asarray(m_res["weights"], dtype=np.float64)

    max_w_diff = float(np.max(np.abs(m_weights - pm_weights)))
    assert max_w_diff < 5e-4, (
        f"MWPM plain ({impl}) objective weight diverged from PyMatching: max_diff={max_w_diff:.6f}"
    )

    ler_moonlab = float(np.mean(np.any(m_obs != obs_actual, axis=1)))
    ler_pm = float(np.mean(np.any(pm_obs != obs_actual, axis=1)))
    assert abs(ler_moonlab - ler_pm) < 0.02


def test_pymatching_mwpm_degeneracy_and_correlated(tmp_path: Path) -> None:
    circ = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=3,
        after_clifford_depolarization=0.02,
        before_measure_flip_probability=0.02,
    )
    dem = circ.detector_error_model(decompose_errors=True)
    dem_file = tmp_path / "surf_corr.dem"
    dem_file.write_text(str(dem), encoding="utf-8")

    nshots = 1000
    det_shots, obs_actual = circ.compile_detector_sampler(seed=9001).sample(
        shots=nshots, separate_observables=True
    )
    shots_file = tmp_path / "shots_corr.txt"
    _write_shots_file(shots_file, det_shots)

    pm = pymatching.Matching.from_detector_error_model(dem)
    pm_obs = pm.decode_batch(det_shots)
    ler_pm = float(np.mean(np.any(pm_obs != obs_actual, axis=1)))

    for impl in ("dense", "correlated", "sparse_correlated"):
        m_res = run_probe(
            [
                "--probe",
                "mwpm",
                "--dem-file",
                str(dem_file),
                "--shots-file",
                str(shots_file),
                "--mode",
                "degeneracy",
                "--impl",
                impl,
            ]
        )
        assert m_res["rc"] == nshots
        m_obs = np.asarray(m_res["obs"], dtype=np.uint8)
        ler_m = float(np.mean(np.any(m_obs != obs_actual, axis=1)))
        # Correlated / degeneracy decoding should stay at or below plain PyMatching LER (+small finite-sample margin)
        assert ler_m <= ler_pm + 0.02, f"{impl} LER {ler_m:.4f} exceeded PyMatching {ler_pm:.4f}"


@pytest.mark.parametrize("kind", ["bp_osd_0", "bp_osd_cs", "relay_bp"])
def test_qldpc_steane_weight1_exact_recovery(kind: str) -> None:
    for q in range(7):
        res = run_probe(
            [
                "--probe",
                "qldpc",
                "--code",
                "steane",
                "--kind",
                kind,
                "--error",
                str(q),
                "--p",
                "0.05",
            ]
        )
        assert res["rc"] == 0
        assert res["converged"] is True
        assert res["syndrome_match"] is True
        assert res["weight"] == 1
        assert res["correction"][q] == 1


@pytest.mark.parametrize("kind", ["bp_only", "qgt"])
def test_qldpc_steane_syndrome_convergence(kind: str) -> None:
    for q in range(7):
        res = run_probe(
            [
                "--probe",
                "qldpc",
                "--code",
                "steane",
                "--kind",
                kind,
                "--error",
                str(q),
                "--p",
                "0.05",
            ]
        )
        assert res["rc"] == 0
        assert res["converged"] is True
        assert res["syndrome_match"] is True
        H = np.zeros((res["m"], res["n"]), dtype=np.uint8)
        for r, cols in enumerate(res["H_rows"]):
            H[r, cols] = 1
        corr = np.asarray(res["correction"], dtype=np.uint8)
        syn = np.asarray(res["syndrome"], dtype=np.uint8)
        assert np.array_equal((H @ corr) % 2, syn)


def test_qldpc_steane_erasure_and_bb72_decoding() -> None:
    # Steane [[7,1,3]] guarantees correcting any d - 1 = 2 erasures
    res_era = run_probe(
        [
            "--probe",
            "qldpc",
            "--code",
            "steane",
            "--kind",
            "erasure",
            "--error",
            "1,4",
            "--erasure",
            "1,4",
        ]
    )
    assert res_era["rc"] == 0
    assert res_era["converged"] is True
    assert res_era["syndrome_match"] is True

    # BB [[72,12,6]] weight-2 error & weight-4 erasure (both < d=6)
    res_bb = run_probe(
        [
            "--probe",
            "qldpc",
            "--code",
            "bb72",
            "--kind",
            "bp_osd_cs",
            "--error",
            "3,41",
            "--p",
            "0.03",
        ]
    )
    assert res_bb["rc"] == 0
    assert res_bb["converged"] is True
    assert res_bb["syndrome_match"] is True

    # Verify syndrome algebra H @ corr (mod 2) == syndrome independently in NumPy
    H = np.zeros((res_bb["m"], res_bb["n"]), dtype=np.uint8)
    for r, cols in enumerate(res_bb["H_rows"]):
        H[r, cols] = 1
    corr = np.asarray(res_bb["correction"], dtype=np.uint8)
    syn = np.asarray(res_bb["syndrome"], dtype=np.uint8)
    assert np.array_equal((H @ corr) % 2, syn)

    res_bb_era = run_probe(
        [
            "--probe",
            "qldpc",
            "--code",
            "bb72",
            "--kind",
            "erasure",
            "--error",
            "2,17,33,58",
            "--erasure",
            "2,17,33,58",
        ]
    )
    assert res_bb_era["rc"] == 0
    assert res_bb_era["converged"] is True
    assert res_bb_era["syndrome_match"] is True

    res_bb_relay = run_probe(
        [
            "--probe",
            "qldpc",
            "--code",
            "bb72",
            "--kind",
            "relay_bp",
            "--error",
            "3,41",
            "--p",
            "0.03",
        ]
    )
    assert res_bb_relay["rc"] == 0
    assert res_bb_relay["converged"] is True
    assert res_bb_relay["syndrome_match"] is True
    corr_relay = np.asarray(res_bb_relay["correction"], dtype=np.uint8)
    assert np.array_equal((H @ corr_relay) % 2, syn)
