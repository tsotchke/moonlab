"""Oracle 1: Cross-differential verification against Qiskit & Qiskit Aer."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from qiskit import QuantumCircuit, qasm3
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Pauli, Statevector
from qiskit_aer import AerSimulator

from diff_oracle_common import (
    run_probe,
    statevector_from_probe,
    up_to_global_phase_allclose,
)


def _apply_ops_to_qiskit(n: int, ops: list[tuple]) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    for op in ops:
        name = op[0]
        if name == "hadamard_all":
            qc.h(range(n))
        elif name == "h":
            qc.h(op[1])
        elif name == "x":
            qc.x(op[1])
        elif name == "y":
            qc.y(op[1])
        elif name == "z":
            qc.z(op[1])
        elif name == "s":
            qc.s(op[1])
        elif name == "sdg":
            qc.sdg(op[1])
        elif name == "t":
            qc.t(op[1])
        elif name == "tdg":
            qc.tdg(op[1])
        elif name == "rx":
            qc.rx(op[2], op[1])
        elif name == "ry":
            qc.ry(op[2], op[1])
        elif name == "rz":
            qc.rz(op[2], op[1])
        elif name == "p":
            qc.p(op[2], op[1])
        elif name == "u3":
            qc.u(op[2], op[3], op[4], op[1])
        elif name == "cx":
            qc.cx(op[1], op[2])
        elif name == "cz":
            qc.cz(op[1], op[2])
        elif name == "cy":
            qc.cy(op[1], op[2])
        elif name == "swap":
            qc.swap(op[1], op[2])
        elif name == "cp":
            qc.cp(op[3], op[1], op[2])
        elif name == "crx":
            qc.crx(op[3], op[1], op[2])
        elif name == "cry":
            qc.cry(op[3], op[1], op[2])
        elif name == "crz":
            qc.crz(op[3], op[1], op[2])
        elif name == "ccx":
            qc.ccx(op[1], op[2], op[3])
        elif name == "cswap":
            qc.cswap(op[1], op[2], op[3])
        elif name == "givens":
            th = op[3]
            c, s = math.cos(th), math.sin(th)
            # Moonlab apply_2q(q0, q1, u4) treats q0 as MSB (bit 1) and q1 as LSB (bit 0).
            # Qiskit UnitaryGate([q1, q0]) has q1 as LSB and q0 as MSB!
            mat = np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, c, -s, 0.0],
                    [0.0, s, c, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.complex128,
            )
            qc.append(UnitaryGate(mat), [op[2], op[1]])
        else:
            raise ValueError(f"unsupported op {op}")
    return qc


def _ops_to_cli(ops: list[tuple]) -> str:
    return ";".join(" ".join(str(x) for x in op) for op in ops)


def _qiskit_sv_and_aer(qc: QuantumCircuit) -> tuple[np.ndarray, np.ndarray]:
    sv = np.asarray(Statevector.from_instruction(qc).data, dtype=np.complex128)
    sim = AerSimulator(method="statevector")
    qc_aer = qc.copy()
    qc_aer.save_statevector()
    res = sim.run(qc_aer).result()
    aer_sv = np.asarray(res.get_statevector(qc_aer).data, dtype=np.complex128)
    return sv, aer_sv


@pytest.mark.parametrize("theta", [0.73, -1.19, 2.41])
def test_qiskit_dense_rz_sign_and_asymmetric_2q(theta: float) -> None:
    ops = [
        ("h", 0),
        ("h", 1),
        ("h", 2),
        ("h", 3),
        ("rz", 0, theta),
        ("rz", 2, -0.5 * theta),
        ("cx", 3, 0),
        ("cy", 2, 0),
        ("cp", 3, 1, 0.61 * theta),
        ("crx", 2, 0, 0.42),
        ("cry", 3, 1, -0.37),
        ("crz", 2, 1, theta),
        ("ccx", 3, 1, 0),
        ("cswap", 3, 2, 0),
    ]
    qc = _apply_ops_to_qiskit(4, ops)
    q_sv, aer_sv = _qiskit_sv_and_aer(qc)
    assert np.allclose(q_sv, aer_sv, atol=1e-12)

    data = run_probe(["--probe", "dense", "--n", "4", "--ops", _ops_to_cli(ops)])
    m_sv = statevector_from_probe(data)
    ok, diff = up_to_global_phase_allclose(m_sv, q_sv, atol=1e-10)
    assert ok, f"dense diverged from Qiskit: max_diff={diff:.3e}"
    assert np.max(np.abs(np.abs(m_sv) ** 2 - np.abs(q_sv) ** 2)) < 1e-11


def test_qiskit_random_universal_dense_and_tn_mps() -> None:
    rng = np.random.default_rng(20260401)
    for n in (3, 4, 5):
        ops: list[tuple] = []
        for _ in range(14):
            q0, q1 = rng.choice(n, size=2, replace=False).tolist()
            kind = int(rng.integers(0, 8))
            ang = float(rng.uniform(-math.pi, math.pi))
            if kind == 0:
                ops.append(("h", q0))
            elif kind == 1:
                ops.append(("rx", q0, ang))
            elif kind == 2:
                ops.append(("ry", q0, ang))
            elif kind == 3:
                ops.append(("rz", q0, ang))
            elif kind == 4:
                ops.append(("u3", q0, ang, 0.31, -0.77))
            elif kind == 5:
                ops.append(("cx", q0, q1))
            elif kind == 6:
                ops.append(("cp", q0, q1, ang))
            else:
                ops.append(("crz", q0, q1, ang))

        qc = _apply_ops_to_qiskit(n, ops)
        q_sv, _ = _qiskit_sv_and_aer(qc)

        d_sv = statevector_from_probe(
            run_probe(["--probe", "dense", "--n", str(n), "--ops", _ops_to_cli(ops)])
        )
        ok_d, diff_d = up_to_global_phase_allclose(d_sv, q_sv, atol=1e-10)
        assert ok_d, f"dense n={n} diverged: {diff_d:.3e}"

        mps_sv = statevector_from_probe(
            run_probe(["--probe", "tn_mps", "--n", str(n), "--chi", "64", "--ops", _ops_to_cli(ops)])
        )
        ok_m, diff_m = up_to_global_phase_allclose(mps_sv, q_sv, atol=1e-9)
        assert ok_m, f"tn_mps n={n} diverged: {diff_m:.3e}"


def test_qiskit_hadamard_all_cpu_and_mps() -> None:
    n = 4
    qc = _apply_ops_to_qiskit(n, [("hadamard_all",)])
    q_sv = Statevector.from_instruction(qc)

    for probe_name in ("dense", "tn_mps"):
        args = ["--probe", probe_name, "--n", str(n), "--ops", "hadamard_all"]
        if probe_name == "tn_mps":
            args += ["--chi", "16"]
        m_sv = statevector_from_probe(run_probe(args))
        ok, diff = up_to_global_phase_allclose(m_sv, np.asarray(q_sv.data), atol=1e-10)
        assert ok, f"{probe_name} hadamard_all diverged: {diff:.3e}"


def test_qiskit_ca_mps_expectations_and_marginals() -> None:
    ops = [
        ("h", 0),
        ("s", 1),
        ("cx", 0, 1),
        ("t", 0),
        ("rx", 2, 0.83),
        ("cx", 2, 3),
        ("ry", 3, -0.57),
        ("cz", 1, 3),
        ("rz", 1, 1.12),
        ("ccx", 0, 1, 2),
    ]
    qc = _apply_ops_to_qiskit(4, ops)
    sv = Statevector.from_instruction(qc)

    paulis = ["ZIII", "IZII", "IIZI", "IIIZ", "ZZII", "XXII", "YYII", "XYZI", "ZIXY"]
    data = run_probe(
        [
            "--probe",
            "ca_mps",
            "--n",
            "4",
            "--chi",
            "32",
            "--ops",
            _ops_to_cli(ops),
            "--paulis",
            ",".join(paulis),
        ]
    )
    assert abs(data["norm"] - 1.0) < 1e-10
    for q in range(4):
        p_str = ["I"] * 4
        p_str[q] = "Z"
        exp_z = float(np.real(sv.expectation_value(Pauli("".join(p_str)[::-1]))))
        expected_pz = 0.5 * (1.0 + exp_z)
        assert abs(data["prob_z"][q] - expected_pz) < 1e-10

    for p, m_val in zip(paulis, data["expvals"]):
        # Qiskit Pauli("ABCD") places D on qubit 0, A on qubit 3; ca_mps places p[q] on qubit q.
        q_val = float(np.real(sv.expectation_value(Pauli(p[::-1]))))
        assert abs(m_val - q_val) < 1e-10, f"ca_mps <{p}>={m_val} != qiskit {q_val}"


def test_qiskit_circuit_ir_qasm3_roundtrip_and_execute_k0(tmp_path: Path) -> None:
    qasm_src = """OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
h q[0];
rx(0.75) q[1];
cx q[0], q[1];
rz(-0.42) q[1];
cz q[2], q[0];
ry(1.1) q[2];
ccx q[0], q[1], q[2];
t q[0];
tdg q[1];
s q[2];
sdg q[2];
swap q[0], q[2];
"""
    qasm_file = tmp_path / "circ.qasm"
    qasm_file.write_text(qasm_src, encoding="utf-8")

    qc_in = qasm3.loads(qasm_src)
    sv_in = np.asarray(Statevector.from_instruction(qc_in).data, dtype=np.complex128)

    data = run_probe(["--probe", "qasm3", "--qasm-file", str(qasm_file), "--rep", "sparse"])
    assert data["exec_rc"] == 0
    assert abs(data["norm_sq"] - 1.0) < 1e-10
    m_sv = statevector_from_probe(data)
    ok, diff = up_to_global_phase_allclose(m_sv, sv_in, atol=1e-10)
    assert ok, f"circuit_ir execute_k0 diverged from Qiskit: {diff:.3e}"

    qc_emitted = qasm3.loads(data["emitted"])
    sv_emitted = np.asarray(Statevector.from_instruction(qc_emitted).data, dtype=np.complex128)
    ok_rt, diff_rt = up_to_global_phase_allclose(sv_emitted, sv_in, atol=1e-10)
    assert ok_rt, f"circuit_ir QASM3 emit roundtrip diverged: {diff_rt:.3e}"


@pytest.mark.parametrize(
    "rep,atol",
    [
        ("sparse", 1e-10),
        ("limdd", 1e-10),
        ("adaptive", 1e-10),
        ("compressed16", 2e-4),
        ("compressed8", 0.02),
    ],
)
def test_qiskit_k0_nondense_backends(rep: str, atol: float) -> None:
    ops = [
        ("h", 0),
        ("rx", 1, 0.71),
        ("cx", 0, 2),
        ("ry", 3, -0.84),
        ("cz", 3, 1),
        ("rz", 2, 1.33),
        ("cx", 3, 0),
        ("p", 1, 0.45),
    ]
    qc = _apply_ops_to_qiskit(4, ops)
    q_sv = np.asarray(Statevector.from_instruction(qc).data, dtype=np.complex128)

    data = run_probe(["--probe", "nondense", "--rep", rep, "--n", "4", "--ops", _ops_to_cli(ops)])
    m_sv = statevector_from_probe(data)
    ok, diff = up_to_global_phase_allclose(m_sv, q_sv, atol=atol)
    assert ok, f"nondense rep={rep} diverged: {diff:.3e} (atol={atol})"


def test_qiskit_k0_symmetry_sector_particle_conserving() -> None:
    # Sector initializes at lowest combinadic rank: qubits 0 and 1 occupied => |0011> (idx 3 in LE)
    ops = [
        ("x", 0),
        ("x", 1),
        ("givens", 0, 2, 0.63),
        ("givens", 1, 3, -0.47),
        ("cz", 0, 1),
        ("rz", 2, 0.91),
        ("swap", 1, 2),
        ("cp", 3, 0, 0.52),
    ]
    qc = _apply_ops_to_qiskit(4, ops)
    q_sv = np.asarray(Statevector.from_instruction(qc).data, dtype=np.complex128)

    # For moonlab sector, omit the initial x 0; x 1 since sector starts in |0011>
    sector_ops = ops[2:]
    data = run_probe(
        [
            "--probe",
            "nondense",
            "--rep",
            "sector",
            "--n",
            "4",
            "--particles",
            "2",
            "--ops",
            _ops_to_cli(sector_ops),
        ]
    )
    assert data["active_rep"] == 2
    assert abs(data["norm_sq"] - 1.0) < 1e-10
    m_sv = statevector_from_probe(data)
    ok, diff = up_to_global_phase_allclose(m_sv, q_sv, atol=1e-10)
    assert ok, f"symmetry_sector diverged from Qiskit: {diff:.3e}"


def test_qiskit_circuit_ir_zx_optimize_and_qcec(tmp_path: Path) -> None:
    qasm_src = """OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
h q[0];
t q[0];
cx q[0], q[1];
t q[0];
h q[2];
h q[2];
tdg q[1];
t q[1];
cx q[1], q[2];
s q[2];
s q[2];
"""
    f1 = tmp_path / "zx1.qasm"
    f1.write_text(qasm_src, encoding="utf-8")

    data = run_probe(
        [
            "--probe",
            "ir_zx_qcec",
            "--qasm-file",
            str(f1),
            "--tol",
            "1e-9",
        ]
    )
    assert data["ops_after"] < data["ops_before"]
    assert data["t_after"] < data["t_before"]
    assert data["rc_opt"] == 0 and data["eq_opt"] is True
    assert abs(data["fid_opt"] - 1.0) < 1e-10
    assert data["rc_neq"] == 0 and data["eq_neq"] is False
    assert data["fid_neq"] < 0.9
    assert data["has_perm"] is False

    sv_orig = np.asarray(Statevector.from_instruction(qasm3.loads(qasm_src)).data, dtype=np.complex128)
    sv_opt = np.asarray(
        Statevector.from_instruction(qasm3.loads(data["opt_emitted"])).data, dtype=np.complex128
    )
    ok, diff = up_to_global_phase_allclose(sv_opt, sv_orig, atol=1e-10)
    assert ok, f"ZX-optimized QASM3 diverged from Qiskit: {diff:.3e}"


@pytest.mark.parametrize("n", [18, 20])
def test_qiskit_limdd_shared_dag_scaling(n: int) -> None:
    # Check exact 2-qubit block (q0, q1) + final H(0) in Qiskit against n=18..20 LIMDD shared DAG
    qc = QuantumCircuit(2)
    qc.ry(0.41, 0)
    qc.rx(-0.33, 1)
    qc.cx(0, 1)
    qc.rz(0.52, 0)
    qc.cz(0, 1)
    qc.h(0)
    sv = Statevector.from_instruction(qc)

    exp_z0 = float(np.real(sv.expectation_value(Pauli("IZ"))))
    exp_x0 = float(np.real(sv.expectation_value(Pauli("IX"))))
    exp_z0z1 = float(np.real(sv.expectation_value(Pauli("ZZ"))))
    exp_x0x1 = float(np.real(sv.expectation_value(Pauli("XX"))))

    data = run_probe(["--probe", "limdd_dag", "--n", str(n)], timeout_s=30.0)
    assert abs(data["norm_sq"] - 1.0) < 1e-10
    # Shared DAG must stay polynomial (<< 2^n)
    assert 0 < data["active_entries"] < 512
    assert abs(data["exp_z0"] - exp_z0) < 1e-10
    assert abs(data["exp_x0"] - exp_x0) < 1e-10
    assert abs(data["exp_z0z1"] - exp_z0z1) < 1e-10
    assert abs(data["exp_x0x1"] - exp_x0x1) < 1e-10
