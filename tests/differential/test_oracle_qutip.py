"""Oracle 4: Cross-differential verification against QuTiP (open systems, GRAPE, QFI)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import qutip as qt
from scipy.linalg import expm

from diff_oracle_common import run_probe


def _write_complex_matrix(lines: list[str], mat: np.ndarray) -> None:
    flat = np.asarray(mat, dtype=np.complex128).ravel()
    for v in flat:
        lines.append(f"{v.real:.17g} {v.imag:.17g}")


def _rho_from_probe(res: dict) -> np.ndarray:
    d = int(res["dim"])
    re = np.asarray(res["rho_re"], dtype=np.float64)
    im = np.asarray(res["rho_im"], dtype=np.float64)
    return (re + 1j * im).reshape((d, d))


def test_qutip_lindblad_1q_and_2q_spin_chain(tmp_path: Path) -> None:
    # 1-qubit driven Rabi + amplitude damping + pure dephasing
    sx = qt.sigmax().full()
    sz = qt.sigmaz().full()
    sm = qt.destroy(2).full()

    H1 = 0.75 * sz + 0.45 * sx
    c_ops1 = [math.sqrt(0.3) * sm, math.sqrt(0.15) * sz]
    psi0_1 = np.array([1.0 / math.sqrt(3.0), math.sqrt(2.0 / 3.0) * np.exp(0.4j)], dtype=np.complex128)
    rho0_1 = np.outer(psi0_1, psi0_1.conj())
    dt = 0.01
    steps = 120

    lines = [f"2 {len(c_ops1)} {dt:.17g} {steps}"]
    _write_complex_matrix(lines, H1)
    for c in c_ops1:
        _write_complex_matrix(lines, c)
    _write_complex_matrix(lines, rho0_1)
    in1 = tmp_path / "lindblad1.txt"
    in1.write_text("\n".join(lines) + "\n", encoding="utf-8")

    m1 = run_probe(["--probe", "open_systems", "--sub", "lindblad", "--input-file", str(in1)])
    assert m1["rc"] == 0
    rho_m1 = _rho_from_probe(m1)

    tlist = np.linspace(0.0, dt * steps, steps + 1)
    q_res1 = qt.mesolve(
        qt.Qobj(H1),
        qt.Qobj(rho0_1),
        tlist,
        c_ops=[qt.Qobj(c) for c in c_ops1],
        options={"atol": 1e-12, "rtol": 1e-10, "nsteps": 20000},
    )
    rho_q1 = q_res1.states[-1].full()

    assert abs(np.trace(rho_m1) - 1.0) < 1e-10
    assert np.allclose(rho_m1, rho_m1.conj().T, atol=1e-11)
    assert np.min(np.linalg.eigvalsh(rho_m1)) >= -1e-11
    max_diff1 = float(np.max(np.abs(rho_m1 - rho_q1)))
    assert max_diff1 < 1e-8, f"1Q Lindblad diverged from QuTiP: {max_diff1:.3e}"

    # 2-qubit Heisenberg XX + local damping
    I2 = np.eye(2, dtype=np.complex128)
    sy = qt.sigmay().full()
    H2 = 0.5 * (np.kron(sx, sx) + np.kron(sy, sy)) + 0.3 * np.kron(sz, I2) - 0.2 * np.kron(I2, sz)
    c_ops2 = [math.sqrt(0.2) * np.kron(sm, I2), math.sqrt(0.15) * np.kron(I2, sz)]
    psi0_2 = np.array([1.0, 0.5j, -0.3, 0.7], dtype=np.complex128)
    psi0_2 /= np.linalg.norm(psi0_2)
    rho0_2 = np.outer(psi0_2, psi0_2.conj())

    lines2 = [f"4 {len(c_ops2)} {dt:.17g} {steps}"]
    _write_complex_matrix(lines2, H2)
    for c in c_ops2:
        _write_complex_matrix(lines2, c)
    _write_complex_matrix(lines2, rho0_2)
    in2 = tmp_path / "lindblad2.txt"
    in2.write_text("\n".join(lines2) + "\n", encoding="utf-8")

    m2 = run_probe(["--probe", "open_systems", "--sub", "lindblad", "--input-file", str(in2)])
    assert m2["rc"] == 0
    rho_m2 = _rho_from_probe(m2)

    q_res2 = qt.mesolve(
        qt.Qobj(H2),
        qt.Qobj(rho0_2),
        tlist,
        c_ops=[qt.Qobj(c) for c in c_ops2],
        options={"atol": 1e-12, "rtol": 1e-10, "nsteps": 20000},
    )
    rho_q2 = q_res2.states[-1].full()
    max_diff2 = float(np.max(np.abs(rho_m2 - rho_q2)))
    assert max_diff2 < 1e-8, f"2Q Lindblad diverged from QuTiP: {max_diff2:.3e}"


def test_qutip_mcwf_converges_to_mesolve(tmp_path: Path) -> None:
    sx = qt.sigmax().full()
    sz = qt.sigmaz().full()
    sm = qt.destroy(2).full()
    H = 0.6 * sz + 0.5 * sx
    c_ops = [math.sqrt(0.35) * sm]
    psi0 = np.array([0.0, 1.0], dtype=np.complex128)
    rho0 = np.outer(psi0, psi0.conj())
    dt = 0.005
    steps = 160
    ntraj = 5000

    lines = [f"2 {len(c_ops)} {dt:.17g} {steps} {ntraj} 2026"]
    _write_complex_matrix(lines, H)
    for c in c_ops:
        _write_complex_matrix(lines, c)
    _write_complex_matrix(lines, psi0)
    in_file = tmp_path / "mcwf.txt"
    in_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    res = run_probe(["--probe", "open_systems", "--sub", "mcwf", "--input-file", str(in_file)])
    assert res["rc"] == 0
    rho_mc = _rho_from_probe(res)

    tlist = np.linspace(0.0, dt * steps, steps + 1)
    q_res = qt.mesolve(
        qt.Qobj(H),
        qt.Qobj(rho0),
        tlist,
        c_ops=[qt.Qobj(c) for c in c_ops],
        options={"atol": 1e-12, "rtol": 1e-10},
    )
    rho_q = q_res.states[-1].full()
    max_diff = float(np.max(np.abs(rho_mc - rho_q)))
    assert max_diff < 0.03, f"MCWF diverged from QuTiP mesolve: {max_diff:.4f}"


def test_qutip_heom_pure_dephasing_and_tempo_physicality(tmp_path: Path) -> None:
    # Pure dephasing: H = (omega/2) Z, Q = 0.5 * Z (commutes with H), c_im = 0
    # Exact coherence decay: |rho_01(t)| = |rho_01(0)| * exp(-4 * 0.25 * \int_0^t ds \int_0^s du c_r e^{-gamma (s-u)})
    # Wait: with Q = 0.5*Z, commutator [Q, rho_01 |0><1|] = +1 * rho_01 |0><1|, so double commutator [Q,[Q,rho]] = 1 * rho_01!
    sz = qt.sigmaz().full()
    omega = 1.2
    H = 0.5 * omega * sz
    Q = 0.5 * sz
    c_re = 0.4
    c_im = 0.0
    gamma = 1.5
    tier = 6
    dt = 0.01
    steps = 100
    T = dt * steps
    rho0 = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)

    lines = [f"2 {c_re:.17g} {c_im:.17g} {gamma:.17g} {tier} {dt:.17g} {steps}"]
    _write_complex_matrix(lines, H)
    _write_complex_matrix(lines, Q)
    _write_complex_matrix(lines, rho0)
    heom_file = tmp_path / "heom.txt"
    heom_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    res_h = run_probe(["--probe", "open_systems", "--sub", "heom", "--input-file", str(heom_file)])
    assert res_h["rc"] == 0
    rho_h = _rho_from_probe(res_h)
    assert abs(np.trace(rho_h) - 1.0) < 1e-10
    assert np.min(np.linalg.eigvalsh(rho_h)) >= -1e-10

    # Analytic Kubo-Anderson decay for [Q,[Q,rho]] with Q=0.5*Z => (lambda_+ - lambda_-)^2 = 1:
    decay_exp = (c_re / (gamma * gamma)) * (gamma * T - 1.0 + math.exp(-gamma * T))
    expected_abs_01 = 0.5 * math.exp(-decay_exp)
    assert abs(abs(rho_h[0, 1]) - expected_abs_01) < 1e-6
    assert abs(rho_h[0, 0] - 0.5) < 1e-10

    # TEMPO spin-boson physicality & non-trivial dynamics
    t_lines = ["0.2 1.0 0.05 4.0 2.0 0.1 8 4"]
    _write_complex_matrix(t_lines, np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128))
    tempo_file = tmp_path / "tempo.txt"
    tempo_file.write_text("\n".join(t_lines) + "\n", encoding="utf-8")

    res_t = run_probe(["--probe", "open_systems", "--sub", "tempo", "--input-file", str(tempo_file)])
    assert res_t["rc"] == 0
    rho_t = _rho_from_probe(res_t)
    assert abs(np.trace(rho_t) - 1.0) < 1e-10
    assert np.allclose(rho_t, rho_t.conj().T, atol=1e-10)
    assert np.min(np.linalg.eigvalsh(rho_t)) >= -1e-9
    assert 0.05 < float(np.real(rho_t[1, 1])) < 0.95

    # TEMPO alpha=0.0 free-evolution exact check against expm(-1j * Hs * T)
    eps_u, delta_u, dt_u, nsteps_u, mem_u = 0.2, 1.0, 0.1, 8, 4
    rho0_u = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    tu_lines = [f"{eps_u} {delta_u} 0.0 4.0 2.0 {dt_u} {nsteps_u} {mem_u}"]
    _write_complex_matrix(tu_lines, rho0_u)
    tempo_u_file = tmp_path / "tempo_free.txt"
    tempo_u_file.write_text("\n".join(tu_lines) + "\n", encoding="utf-8")

    res_tu = run_probe(["--probe", "open_systems", "--sub", "tempo", "--input-file", str(tempo_u_file)])
    assert res_tu["rc"] == 0
    rho_tu = _rho_from_probe(res_tu)
    Hs = 0.5 * eps_u * sz + 0.5 * delta_u * qt.sigmax().full()
    U_ref = expm(-1j * Hs * (dt_u * nsteps_u))
    rho_tu_ref = U_ref @ rho0_u @ U_ref.conj().T
    max_diff_tu = float(np.max(np.abs(rho_tu - rho_tu_ref)))
    assert max_diff_tu < 1e-11, f"TEMPO alpha=0.0 diverged from expm: {max_diff_tu:.3e}"


def test_qutip_grape_gradient_and_qfi(tmp_path: Path) -> None:
    sx = qt.sigmax().full()
    sy = qt.sigmay().full()
    sz = qt.sigmaz().full()
    H_drift = 0.4 * sz
    H_ctrl = [0.5 * sx, 0.5 * sy]
    U_target = sx  # Target X gate
    n_slices = 4
    dt = 0.25
    u = np.array([0.3, -0.5, 0.8, 0.2, -0.4, 0.6, -0.1, 0.7], dtype=np.float64)

    lines = [f"2 {len(H_ctrl)} {n_slices} {dt:.17g}"]
    _write_complex_matrix(lines, H_drift)
    for hc in H_ctrl:
        _write_complex_matrix(lines, hc)
    _write_complex_matrix(lines, U_target)
    lines.extend(f"{val:.17g}" for val in u)
    grape_file = tmp_path / "grape.txt"
    grape_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    res_g = run_probe(["--probe", "open_systems", "--sub", "grape", "--input-file", str(grape_file)])
    assert res_g["rc"] == 0

    def grape_fid(u_vec: np.ndarray) -> float:
        U = np.eye(2, dtype=np.complex128)
        for j in range(n_slices):
            H = H_drift.copy()
            for k, hc in enumerate(H_ctrl):
                H += u_vec[k * n_slices + j] * hc
            U = expm(-1j * dt * H) @ U
        chi = np.trace(U_target.conj().T @ U)
        return float((abs(chi) ** 2) / 4.0)

    ref_fid = grape_fid(u)
    assert abs(res_g["fidelity"] - ref_fid) < 1e-11

    eps = 1e-7
    fd_grad = np.zeros_like(u)
    for idx in range(len(u)):
        up = u.copy()
        um = u.copy()
        up[idx] += eps
        um[idx] -= eps
        fd_grad[idx] = (grape_fid(up) - grape_fid(um)) / (2.0 * eps)

    m_grad = np.asarray(res_g["grad"], dtype=np.float64)
    assert np.max(np.abs(m_grad - fd_grad)) < 1e-7

    # Exact SLD Quantum Fisher Information check against eigenbasis formula
    rho = np.array([[0.72, 0.18 - 0.11j], [0.18 + 0.11j, 0.28]], dtype=np.complex128)
    G = 0.5 * sx + 0.3 * sz
    q_lines = ["2"]
    _write_complex_matrix(q_lines, rho)
    _write_complex_matrix(q_lines, G)
    qfi_file = tmp_path / "qfi.txt"
    qfi_file.write_text("\n".join(q_lines) + "\n", encoding="utf-8")

    res_q = run_probe(["--probe", "open_systems", "--sub", "qfi", "--input-file", str(qfi_file)])
    assert res_q["rc"] == 0

    evals, evecs = np.linalg.eigh(rho)
    G_eig = evecs.conj().T @ G @ evecs
    ref_qfi = 0.0
    for i in range(2):
        for j in range(2):
            denom = evals[i] + evals[j]
            if denom > 1e-14:
                ref_qfi += 2.0 * ((evals[i] - evals[j]) ** 2 / denom) * (abs(G_eig[i, j]) ** 2)

    assert abs(res_q["qfi"] - ref_qfi) < 1e-10
    assert abs(res_q["qcrb"] - 1.0 / math.sqrt(ref_qfi)) < 1e-10
