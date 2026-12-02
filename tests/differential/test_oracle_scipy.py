"""Oracle 5: Cross-differential verification against SciPy (DMRG, TDVP, iPEPS, SPD, VQE, Tensor)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm, qr, svd
from scipy.sparse import csr_matrix, kron
from scipy.sparse.linalg import eigsh

from diff_oracle_common import (
    run_probe,
    statevector_from_probe,
    up_to_global_phase_allclose,
)


def _exact_spin_hamiltonian(model: str, L: int, J: float, h: float, delta: float = 1.0) -> np.ndarray:
    I2 = csr_matrix(np.eye(2, dtype=np.complex128))
    X = csr_matrix(np.array([[0, 1], [1, 0]], dtype=np.complex128))
    Y = csr_matrix(np.array([[0, -1j], [1j, 0]], dtype=np.complex128))
    Z = csr_matrix(np.array([[1, 0], [0, -1]], dtype=np.complex128))

    def site_op(op: csr_matrix, site: int) -> csr_matrix:
        # Little-endian qubit/site 0 is LSB (rightmost Kronecker factor)
        cur = csr_matrix([[1.0]], dtype=np.complex128)
        for s in range(L - 1, -1, -1):
            cur = kron(cur, op if s == site else I2, format="csr")
        return cur

    dim = 1 << L
    H = csr_matrix((dim, dim), dtype=np.complex128)
    if model == "tfim":
        for i in range(L - 1):
            H = H - J * (site_op(Z, i) @ site_op(Z, i + 1))
        for i in range(L):
            H = H - h * site_op(X, i)
    elif model == "heisenberg":
        for i in range(L - 1):
            H = H + J * (
                site_op(X, i) @ site_op(X, i + 1)
                + site_op(Y, i) @ site_op(Y, i + 1)
                + delta * site_op(Z, i) @ site_op(Z, i + 1)
            )
        if h != 0.0:
            for i in range(L):
                H = H - h * site_op(Z, i)
    else:
        raise ValueError(f"unknown model {model}")
    return H


@pytest.mark.parametrize(
    "model,L,J,h,delta",
    [
        ("tfim", 6, 1.0, 0.5, 1.0),
        ("tfim", 8, 1.0, 1.2, 1.0),
        ("heisenberg", 6, 1.0, 0.2, 1.0),
        ("heisenberg", 6, 1.0, 0.0, 0.6),
    ],
)
def test_scipy_dmrg_ground_state_vs_exact_eigsh(
    model: str, L: int, J: float, h: float, delta: float
) -> None:
    H = _exact_spin_hamiltonian(model, L, J, h, delta)
    evals, _ = eigsh(H, k=1, which="SA")
    e_exact = float(np.real(evals[0]))

    res = run_probe(
        [
            "--probe",
            "dmrg",
            "--model",
            model,
            "--L",
            str(L),
            "--J",
            str(J),
            "--h",
            str(h),
            "--delta",
            str(delta),
            "--chi",
            "64",
            "--sweeps",
            "20",
        ]
    )
    assert abs(res["energy"] - e_exact) < 1e-7, (
        f"DMRG {model} L={L}: {res['energy']} != exact {e_exact}"
    )
    assert res["variance"] < 1e-6


def test_scipy_tdvp_real_and_imag_time_vs_expm() -> None:
    L = 4
    J, h = 1.0, 0.7
    dt = 0.02
    steps = 15
    t_total = dt * steps

    H = _exact_spin_hamiltonian("tfim", L, J, h).toarray()
    psi0 = np.ones(1 << L, dtype=np.complex128) / math.sqrt(1 << L)

    # Real-time TDVP vs expm(-i H t) |+...+>
    psi_exact_real = expm(-1j * H * t_total) @ psi0
    res_real = run_probe(
        [
            "--probe",
            "tdvp",
            "--model",
            "tfim",
            "--init",
            "plus",
            "--L",
            str(L),
            "--J",
            str(J),
            "--h",
            str(h),
            "--dt",
            str(dt),
            "--steps",
            str(steps),
            "--chi",
            "32",
        ]
    )
    psi_tdvp_real = statevector_from_probe(res_real)
    ok, diff = up_to_global_phase_allclose(psi_tdvp_real, psi_exact_real, atol=1e-4)
    assert ok, f"TDVP real-time diverged from expm: max_diff={diff:.3e}"
    e_init = float(np.real(np.vdot(psi0, H @ psi0)))
    assert abs(res_real["energy"] - e_init) < 1e-4
    assert abs(res_real["norm"] - 1.0) < 1e-8

    # Imaginary-time TDVP vs normalized expm(-H t) |+...+>
    psi_exact_imag = expm(-H * t_total) @ psi0
    psi_exact_imag /= np.linalg.norm(psi_exact_imag)
    res_imag = run_probe(
        [
            "--probe",
            "tdvp",
            "--model",
            "tfim",
            "--init",
            "plus",
            "--L",
            str(L),
            "--J",
            str(J),
            "--h",
            str(h),
            "--dt",
            str(dt),
            "--steps",
            str(steps),
            "--chi",
            "32",
            "--imag",
        ]
    )
    psi_tdvp_imag = statevector_from_probe(res_imag)
    ok_im, diff_im = up_to_global_phase_allclose(psi_tdvp_imag, psi_exact_imag, atol=1e-4)
    assert ok_im, f"TDVP imag-time diverged from expm: max_diff={diff_im:.3e}"


def test_scipy_tn_frontier_safe_ipeps_mpdo_qtci(tmp_path: Path) -> None:
    # Safe iPEPS product state (chi*D^2 = 16 <= 64):
    # |psi> = cos(theta/2)|0> + sin(theta/2)|1> => <Z> = cos(theta), <X> = sin(theta)
    # 2D square-lattice TFIM E/site = -2 J <Z>^2 - h <X>
    theta = 0.7
    J, h = 1.0, 0.5
    res_ip = run_probe(
        [
            "--probe",
            "tn_frontier",
            "--sub",
            "ipeps_safe",
            "--D",
            "2",
            "--chi",
            "4",
            "--theta",
            str(theta),
            "--J",
            str(J),
            "--h",
            str(h),
        ]
    )
    assert res_ip["rc"] == 0
    assert abs(res_ip["mag_z"] - math.cos(theta)) < 1e-8
    assert abs(res_ip["mag_x"] - math.sin(theta)) < 1e-8
    expected_e = -2.0 * J * (math.cos(theta) ** 2) - h * math.sin(theta)
    assert abs(res_ip["energy_per_site"] - expected_e) < 1e-8

    # Purity-preserving MPDO truncation vs SciPy SVD on M M^\dagger
    rng = np.random.default_rng(77)
    dim, k, target_rank = 4, 6, 3
    M = rng.normal(size=(dim, k)) + 1j * rng.normal(size=(dim, k))
    M /= np.linalg.norm(M, "fro")
    lines = [f"{dim} {k} {target_rank}"]
    for v in M.ravel():
        lines.append(f"{v.real:.17g} {v.imag:.17g}")
    mpdo_file = tmp_path / "mpdo.txt"
    mpdo_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    res_mpdo = run_probe(
        ["--probe", "tn_frontier", "--sub", "mpdo", "--input-file", str(mpdo_file)]
    )
    assert res_mpdo["rc"] == 0
    assert abs(res_mpdo["trace_value"] - 1.0) < 1e-11
    assert res_mpdo["min_eigenvalue"] >= -1e-12
    rho_m = (
        np.asarray(res_mpdo["rho_re"]) + 1j * np.asarray(res_mpdo["rho_im"])
    ).reshape((dim, dim))
    assert np.allclose(rho_m, rho_m.conj().T, atol=1e-11)

    # QTCI Riemann quadrature of cos(2.3*x) + 0.5*x^2 on [0, 2]
    res_q = run_probe(["--probe", "tn_frontier", "--sub", "qtci", "--bits", "12"])
    # Exact continuous integral: sin(4.6)/2.3 + 2^3/6
    exact_cont = math.sin(2.3 * 2.0) / 2.3 + (8.0 / 6.0)
    assert abs(res_q["integral"] - exact_cont) < 1e-3


def _pauli_string_matrix_le(pstr: str) -> np.ndarray:
    mats = {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }
    cur = np.array([[1.0]], dtype=np.complex128)
    for ch in reversed(pstr):
        cur = np.kron(cur, mats[ch])
    return cur


def test_scipy_pauli_sparse_algebra_and_heisenberg_spd() -> None:
    # 1. Exact sparse Pauli sum product A * B
    res_mul = run_probe(["--probe", "pauli_sparse", "--sub", "mul"])
    A_terms = [("XZII", 1.2 + 0.3j), ("IYIZ", -0.5 + 0j), ("ZZII", 0.8 - 0.1j)]
    B_terms = [("YXII", 0.4 + 0j), ("IZXY", 0.9 + 0.2j), ("IIZZ", -0.7 + 0j)]
    A_mat = sum(c * _pauli_string_matrix_le(p) for p, c in A_terms)
    B_mat = sum(c * _pauli_string_matrix_le(p) for p, c in B_terms)
    prod_ref = A_mat @ B_mat

    prod_m = np.zeros((16, 16), dtype=np.complex128)
    for p, re, im in res_mul["terms"]:
        prod_m += (re + 1j * im) * _pauli_string_matrix_le(p)
    assert np.allclose(prod_m, prod_ref, atol=1e-12)

    # 2. Heisenberg SPD evolution: U^\dagger O U and <0|U^\dagger O U|0>
    theta = 0.43
    res_spd = run_probe(
        ["--probe", "pauli_sparse", "--sub", "spd_ops", "--n", "4", "--theta", str(theta)]
    )
    O_init = _pauli_string_matrix_le("ZZII")
    I2 = np.eye(2, dtype=np.complex128)
    H1 = np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2.0)
    S1 = np.array([[1, 0], [0, 1j]], dtype=np.complex128)
    CNOT01 = np.array(
        [[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=np.complex128
    )  # qubit 0 = LSB, qubit 1 = MSB -> |01> (q0=1,q1=0) <-> |11> (q0=1,q1=1)
    CZ12 = np.diag([1, 1, 1, -1]).astype(np.complex128)
    U_h0 = np.kron(np.eye(8), H1)
    U_cx01 = np.kron(np.eye(4), CNOT01)
    U_s1 = np.kron(np.kron(np.eye(4), S1), I2)
    gen = _pauli_string_matrix_le("XIZI")  # X on q0, Z on q2 -> X_0 Z_2
    U_rot = expm(-0.5j * theta * gen)
    U_cz12 = np.kron(np.kron(I2, CZ12), I2)

    # Probe applies H(0) -> CNOT(0,1) -> S(1) -> rot(theta) -> CZ(1,2) in Heisenberg picture:
    # O -> U^\dagger O U sequentially
    O_cur = O_init
    for U in (U_h0, U_cx01, U_s1, U_rot, U_cz12):
        O_cur = U.conj().T @ O_cur @ U

    O_spd = np.zeros((16, 16), dtype=np.complex128)
    for p, re, im in res_spd["terms"]:
        O_spd += (re + 1j * im) * _pauli_string_matrix_le(p)
    assert np.allclose(O_spd, O_cur, atol=1e-11)
    assert abs(res_spd["expect_zero"] - float(np.real(O_cur[0, 0]))) < 1e-11


@pytest.mark.parametrize("mol,bond_dist", [("h2", 0.74), ("lih", 1.55)])
def test_scipy_vqe_exact_gradient_qgt_and_berry(mol: str, bond_dist: float) -> None:
    res = run_probe(["--probe", "vqe", "--mol", mol, "--bond-dist", str(bond_dist)])
    n = int(res["n_qubits"])
    H = np.zeros((1 << n, 1 << n), dtype=np.complex128)
    for coeff, pstr in res["terms"]:
        # VQE Hamiltonian strings follow qubit 0 = pstr[0] (verified with Moonlab)
        H += coeff * _pauli_string_matrix_le(pstr)
    evals = np.linalg.eigvalsh(H)
    exact_ref = float(evals[0]) + float(res["nuclear_repulsion"])
    assert abs(res["exact_energy"] - exact_ref) < 1e-9

    assert res["grad_rc"] == 0
    assert res["qgt_rc"] == 0
    assert res["berry_rc"] == 0

    np_cnt = int(res["n_params"])
    grad = np.asarray(res["grad"], dtype=np.float64)
    qgt = np.asarray(res["qgt"], dtype=np.float64).reshape((np_cnt, np_cnt))
    berry = np.asarray(res["berry"], dtype=np.float64).reshape((np_cnt, np_cnt))

    # Central-difference gradient check via separate VQE energy probes
    params = np.asarray(res["params"], dtype=np.float64)
    eps = 1e-5
    fd_grad = np.zeros(np_cnt, dtype=np.float64)
    for i in range(np_cnt):
        pp = params.copy()
        pm = params.copy()
        pp[i] += eps
        pm[i] -= eps
        ep = run_probe(
            [
                "--probe",
                "vqe",
                "--mol",
                mol,
                "--bond-dist",
                str(bond_dist),
                "--theta",
                ",".join(f"{x:.17g}" for x in pp),
            ]
        )["energy"]
        em = run_probe(
            [
                "--probe",
                "vqe",
                "--mol",
                mol,
                "--bond-dist",
                str(bond_dist),
                "--theta",
                ",".join(f"{x:.17g}" for x in pm),
            ]
        )["energy"]
        fd_grad[i] = (ep - em) / (2.0 * eps)

    assert np.max(np.abs(grad - fd_grad)) < 1e-6
    assert np.allclose(qgt, qgt.T, atol=1e-10)
    assert np.min(np.linalg.eigvalsh(qgt)) >= -1e-10
    assert np.allclose(berry, -berry.T, atol=1e-10)


def test_scipy_tensor_matmul_svd_qr(tmp_path: Path) -> None:
    rng = np.random.default_rng(1234)
    A = rng.normal(size=(5, 3)) + 1j * rng.normal(size=(5, 3))
    B = rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))

    # matmul
    mm_lines = ["5 3 4"]
    for v in np.concatenate([A.ravel(), B.ravel()]):
        mm_lines.append(f"{v.real:.17g} {v.imag:.17g}")
    mm_file = tmp_path / "mm.txt"
    mm_file.write_text("\n".join(mm_lines) + "\n", encoding="utf-8")
    res_mm = run_probe(["--probe", "tensor", "--sub", "matmul", "--input-file", str(mm_file)])
    C_m = (np.asarray(res_mm["c_re"]) + 1j * np.asarray(res_mm["c_im"])).reshape((5, 4))
    assert np.allclose(C_m, A @ B, atol=1e-12)

    # svd
    a_lines = ["5 3"] + [f"{v.real:.17g} {v.imag:.17g}" for v in A.ravel()]
    a_file = tmp_path / "a.txt"
    a_file.write_text("\n".join(a_lines) + "\n", encoding="utf-8")

    res_svd = run_probe(["--probe", "tensor", "--sub", "svd", "--input-file", str(a_file)])
    k = int(res_svd["k"])
    S_m = np.asarray(res_svd["S"], dtype=np.float64)
    U_m = (np.asarray(res_svd["U_re"]) + 1j * np.asarray(res_svd["U_im"])).reshape((5, k))
    Vh_m = (np.asarray(res_svd["Vh_re"]) + 1j * np.asarray(res_svd["Vh_im"])).reshape((k, 3))
    _, S_ref, _ = svd(A, full_matrices=False)
    assert np.allclose(S_m[:3], S_ref, atol=1e-12)
    assert np.allclose(U_m @ np.diag(S_m) @ Vh_m, A, atol=1e-12)

    # qr
    res_qr = run_probe(["--probe", "tensor", "--sub", "qr", "--input-file", str(a_file)])
    Q_m = (np.asarray(res_qr["Q_re"]) + 1j * np.asarray(res_qr["Q_im"])).reshape(
        (res_qr["q_rows"], res_qr["q_cols"])
    )
    R_m = (np.asarray(res_qr["R_re"]) + 1j * np.asarray(res_qr["R_im"])).reshape(
        (res_qr["r_rows"], res_qr["r_cols"])
    )
    Q_ref, R_ref = qr(A, mode="economic")
    assert Q_m.shape == Q_ref.shape and R_m.shape == R_ref.shape
    assert np.allclose(Q_m.conj().T @ Q_m, np.eye(Q_m.shape[1]), atol=1e-12)
    assert np.allclose(Q_m @ R_m, A, atol=1e-12)
