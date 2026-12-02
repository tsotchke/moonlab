"""Oracle 2: Cross-differential verification against Stim (Clifford, Pauli frame, DEM)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import stim

from diff_oracle_common import run_probe


def _apply_clifford_ops_stim(n: int, ops: list[tuple]) -> stim.TableauSimulator:
    sim = stim.TableauSimulator()
    sim.do(stim.Circuit(f"I {n - 1}"))
    for op in ops:
        name = op[0]
        if name == "hadamard_all":
            for q in range(n):
                sim.h(q)
        elif name == "h":
            sim.h(op[1])
        elif name == "s":
            sim.s(op[1])
        elif name == "sdg":
            sim.s_dag(op[1])
        elif name == "x":
            sim.x(op[1])
        elif name == "y":
            sim.y(op[1])
        elif name == "z":
            sim.z(op[1])
        elif name == "cx":
            sim.cx(op[1], op[2])
        elif name == "cz":
            sim.cz(op[1], op[2])
        elif name == "swap":
            sim.swap(op[1], op[2])
        else:
            raise ValueError(f"unsupported clifford op {op}")
    return sim


def test_stim_clifford_tableau_expectations_and_sampling() -> None:
    rng = np.random.default_rng(1337)
    n = 10
    ops: list[tuple] = []
    for _ in range(40):
        kind = int(rng.integers(0, 7))
        q0, q1 = rng.choice(n, size=2, replace=False).tolist()
        if kind == 0:
            ops.append(("h", q0))
        elif kind == 1:
            ops.append(("s", q0))
        elif kind == 2:
            ops.append(("sdg", q0))
        elif kind == 3:
            ops.append(("x", q0))
        elif kind == 4:
            ops.append(("y", q0))
        elif kind == 5:
            ops.append(("cx", q0, q1))
        else:
            ops.append(("cz", q0, q1))

    sim = _apply_clifford_ops_stim(n, ops)

    paulis = []
    for q in range(n):
        s = ["I"] * n
        s[q] = "Z"
        paulis.append("".join(s))
    for _ in range(12):
        paulis.append("".join(rng.choice(["I", "X", "Y", "Z"], size=n).tolist()))

    ops_cli = ";".join(" ".join(str(x) for x in op) for op in ops)
    data = run_probe(
        [
            "--probe",
            "clifford",
            "--n",
            str(n),
            "--ops",
            ops_cli,
            "--paulis",
            ",".join(paulis),
            "--shots",
            "4000",
            "--seed",
            "999",
        ]
    )

    for p, m_ev in zip(paulis, data["expvals"]):
        st_p = stim.PauliString(p)
        s_ev = float(sim.peek_observable_expectation(st_p))
        assert m_ev == s_ev, f"Clifford <{p}> Moonlab={m_ev} != Stim={s_ev}"

    # Verify measurement marginal rates: deterministic qubits exact, random qubits ~0.5
    for q in range(n):
        pz = sim.peek_z(q)  # +1 -> always 0, -1 -> always 1, 0 -> 50/50
        rate = data["meas_ones"][q] / 4000.0
        if pz == 1:
            assert rate == 0.0
        elif pz == -1:
            assert rate == 1.0
        else:
            assert abs(rate - 0.5) < 0.04


@pytest.mark.parametrize(
    "kind,p,expected_rate",
    [
        ("bitflip", 0.12, 0.12),
        ("depol1", 0.18, 0.12),  # X or Y flips Z-measurement => (2/3)*p = 0.12
        ("meas_noisy", 0.25, 0.25),
        ("depol2_circuit", 0.30, 0.16),  # 8 of 15 non-II two-qubit Paulis have X or Y on q0 => (8/15)*0.30 = 0.16
    ],
)
def test_stim_pauli_frame_batch_channel_rates(
    kind: str, p: float, expected_rate: float
) -> None:
    shots = 20000
    data = run_probe(
        [
            "--probe",
            "pauli_frame_batch",
            "--n",
            "2",
            "--shots",
            str(shots),
            "--kind",
            kind,
            "--p",
            str(p),
            "--seed",
            "2026",
        ]
    )
    se = math.sqrt(expected_rate * (1.0 - expected_rate) / shots)
    for c in data["counts"]:
        rate = c / shots
        assert abs(rate - expected_rate) < max(5.0 * se, 0.015), (
            f"pauli_frame_batch {kind} p={p}: got {rate:.4f}, expected {expected_rate:.4f}"
        )


def test_stim_circuit_measurement_and_detector_parity(tmp_path: Path) -> None:
    circ = stim.Circuit.generated(
        "repetition_code:memory",
        distance=5,
        rounds=3,
        after_clifford_depolarization=0.02,
        before_measure_flip_probability=0.015,
        after_reset_flip_probability=0.01,
    )
    stim_file = tmp_path / "rep_d5.stim"
    stim_file.write_text(str(circ), encoding="utf-8")

    shots = 20000
    d_meas = run_probe(
        [
            "--probe",
            "stim_circuit",
            "--stim-file",
            str(stim_file),
            "--shots",
            str(shots),
            "--seed",
            "555",
        ]
    )
    assert d_meas["n_qubits"] == circ.num_qubits
    assert d_meas["n_meas"] == circ.num_measurements
    assert d_meas["n_det"] == circ.num_detectors
    assert d_meas["n_obs"] == circ.num_observables

    s_meas = circ.compile_sampler(seed=555).sample(shots=shots)
    m_rates = np.asarray(d_meas["meas_ones"], dtype=np.float64) / shots
    s_rates = np.mean(s_meas, axis=0)
    max_meas_diff = float(np.max(np.abs(m_rates - s_rates)))
    assert max_meas_diff < 0.025, f"measurement marginals diverged: {max_meas_diff:.4f}"

    d_det = run_probe(
        [
            "--probe",
            "stim_circuit",
            "--stim-file",
            str(stim_file),
            "--shots",
            str(shots),
            "--seed",
            "555",
            "--detectors",
        ]
    )
    s_det, s_obs = circ.compile_detector_sampler(seed=555).sample(
        shots=shots, separate_observables=True
    )
    det_m = np.asarray(d_det["det_ones"], dtype=np.float64) / shots
    det_s = np.mean(s_det, axis=0)
    obs_m = np.asarray(d_det["obs_ones"], dtype=np.float64) / shots
    obs_s = np.mean(s_obs, axis=0)
    assert float(np.max(np.abs(det_m - det_s))) < 0.02
    assert float(np.max(np.abs(obs_m - obs_s))) < 0.02

    # Verify serialized circuit round-trips cleanly back into Stim
    rt_circ = stim.Circuit(d_meas["to_text"])
    assert rt_circ.num_detectors == circ.num_detectors
    assert rt_circ.num_measurements == circ.num_measurements


def test_stim_circuit_pauli_channels_1_and_2(tmp_path: Path) -> None:
    circ = stim.Circuit(
        """
        PAULI_CHANNEL_1(0.05, 0.07, 0.11) 0
        PAULI_CHANNEL_2(0.01,0.01,0.01, 0.02,0.01,0.01,0.01, 0.01,0.01,0.02,0.01, 0.01,0.01,0.01,0.02) 1 2
        M 0 1 2
        """
    )
    stim_file = tmp_path / "pauli_ch.stim"
    stim_file.write_text(str(circ), encoding="utf-8")

    shots = 30000
    d_meas = run_probe(
        [
            "--probe",
            "stim_circuit",
            "--stim-file",
            str(stim_file),
            "--shots",
            str(shots),
            "--seed",
            "77",
        ]
    )
    s_meas = circ.compile_sampler(seed=77).sample(shots=shots)
    m_rates = np.asarray(d_meas["meas_ones"], dtype=np.float64) / shots
    s_rates = np.mean(s_meas, axis=0)
    assert float(np.max(np.abs(m_rates - s_rates))) < 0.015


def test_stim_dem_parse_edges_correlations_roundtrip(tmp_path: Path) -> None:
    circ = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=2,
        after_clifford_depolarization=0.01,
        before_measure_flip_probability=0.01,
    )
    dem = circ.detector_error_model(decompose_errors=True)
    dem_file = tmp_path / "surf_d3.dem"
    dem_file.write_text(str(dem), encoding="utf-8")

    data = run_probe(["--probe", "stim_dem", "--dem-file", str(dem_file)])
    assert data["num_detectors"] == dem.num_detectors
    assert data["num_observables"] == dem.num_observables
    assert data["num_hyperedges"] == 0
    assert data["num_edges"] > 0
    assert data["num_correlations"] > 0

    for a, b, w, obs, p in data["edges"]:
        assert 0 < p < 1.0
        assert abs(w - math.log((1.0 - p) / p)) < 1e-10

    rt_dem = stim.DetectorErrorModel(data["emitted"])
    assert rt_dem.num_detectors == dem.num_detectors
    assert rt_dem.num_observables == dem.num_observables
