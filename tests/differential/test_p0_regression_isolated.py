"""Isolated subprocess P0 regression probes for pre-merge 33115942 defects.

Every C probe executes in a fresh short-lived child process via diff_oracle_probe
--probe-p0 <id> with a hard timeout so crashes (SIGSEGV/SIGABRT/stack-chk) or
infinite loops never contaminate other tests.

Default mode marks confirmed pre-merge 33115942 defects as xfail
(KNOWN_PRE_MERGE_P0); passing --strict-p0 or MOONLAB_STRICT_P0=1 makes them
strict failures.
"""

from __future__ import annotations

import re

import pytest

from diff_oracle_common import REPO_ROOT, run_p0_probe


@pytest.mark.known_pre_merge_p0
def test_p0_tn_frontier_d3_chi8_stack_overflow(strict_p0: bool) -> None:
    run_p0_probe(
        "tn_frontier_d3_chi8",
        strict_p0=strict_p0,
        timeout_s=5.0,
        extra_note="tn_frontier.c:649 ord[64] overflow at D=3,chi=8",
    )


@pytest.mark.known_pre_merge_p0
def test_p0_pauli_sparse_tombstone_infinite_loop(strict_p0: bool) -> None:
    run_p0_probe(
        "pauli_sparse_tombstone",
        strict_p0=strict_p0,
        timeout_s=3.0,
        extra_note="pauli_sparse.c:180-198,211 tombstone saturation infinite loop",
    )


@pytest.mark.known_pre_merge_p0
def test_p0_clifford_n65_sample_all_shift_ub(strict_p0: bool) -> None:
    run_p0_probe(
        "clifford_n64_sample",
        strict_p0=strict_p0,
        timeout_s=5.0,
        extra_note="clifford.c:686 1ULL << q UB when n >= 65",
    )


@pytest.mark.known_pre_merge_p0
def test_p0_pauli_frame_p1_overflow_and_depol2_loop(strict_p0: bool) -> None:
    run_p0_probe(
        "pauli_frame_p1",
        strict_p0=strict_p0,
        timeout_s=3.0,
        extra_note="pauli_frame.c:452 depol2 p=1 loop & :622/:706 2^64->uint64_t overflow",
    )


@pytest.mark.known_pre_merge_p0
def test_p0_compressed_ooc_wide_bitvec_truncation(strict_p0: bool) -> None:
    run_p0_probe(
        "compressed_ooc_wide",
        strict_p0=strict_p0,
        timeout_s=5.0,
        extra_note="compressed_ooc.c:175,188 ignores basis->words[1..15]",
    )


@pytest.mark.known_pre_merge_p0
def test_p0_circuit_ir_qasm3_qir_gridsynth_gaps(strict_p0: bool) -> None:
    run_p0_probe(
        "circuit_ir_gaps",
        strict_p0=strict_p0,
        timeout_s=5.0,
        extra_note="circuit_ir.c QIR missing declare/if, Gridsynth emits RZ, QASM3 drops p/cp",
    )


@pytest.mark.known_pre_merge_p0
def test_p0_qldpc_bplsd_alias_to_osd1(strict_p0: bool) -> None:
    run_p0_probe(
        "qldpc_bplsd_relay_distinct",
        strict_p0=strict_p0,
        timeout_s=5.0,
        extra_note="qldpc_decoders.c:426-428 BP_LSD aliased to run_osd_gf2(..., ord=1)",
    )


@pytest.mark.known_pre_merge_p0
def test_p0_cuda_hadamard_all_runtime_gated(strict_p0: bool) -> None:
    run_p0_probe(
        "cuda_hadamard_all",
        strict_p0=strict_p0,
        timeout_s=5.0,
        extra_note="gpu_cuda.cu:84-101 diagonal (-1)^popcount instead of H^{\\otimes n}",
    )


@pytest.mark.known_pre_merge_p0
def test_p0_mpi_dist_cnot_asymmetric_order(strict_p0: bool) -> None:
    run_p0_probe(
        "mpi_dist_cnot_order",
        strict_p0=strict_p0,
        timeout_s=5.0,
        extra_note="distributed_gates.c:398-400 q1>q2 swap without 4x4 matrix perm",
    )


@pytest.mark.known_pre_merge_p0
def test_p0_webgpu_wgsl_rz_kernel_sign_check(strict_p0: bool) -> None:
    """Read-only static WGSL check on gpu_webgpu.c rz_kernel (not compiled into native Linux .a)."""
    src_path = REPO_ROOT / "src" / "optimization" / "gpu" / "backends" / "gpu_webgpu.c"
    text = src_path.read_text(encoding="utf-8")
    m = re.search(r"fn rz_kernel\b[^\n]*\{(?P<body>.*?)\n\}", text, re.DOTALL)
    assert m is not None, "rz_kernel not found in gpu_webgpu.c"
    body = m.group("body")

    # CPU gate_rz applies e^{-i theta/2} on |0> and e^{+i theta/2} on |1>.
    # In (cos - i*s*sin) * v, |0> needs s = +1 and |1> needs s = -1, OR (cos + i*s*sin) with s = select(-1, 1, bit).
    # Pre-merge 33115942 has BOTH `select(-1.0, 1.0, bit)` AND `c * v.x + ssin * v.y` (inverted sign!).
    has_inverted_sign = (
        "select(-1.0, 1.0, bit)" in body
        and "c * v.x + ssin * v.y" in body
        and "c * v.y - ssin * v.x" in body
    )
    if has_inverted_sign:
        msg = "KNOWN_PRE_MERGE_P0[webgpu_wgsl_rz_sign]: gpu_webgpu.c:234-241 applies RZ(-theta) instead of RZ(+theta)"
        if strict_p0:
            pytest.fail(msg)
        pytest.xfail(msg)


@pytest.mark.known_pre_merge_p0
def test_p0_pqc_suite_slhdsa_malformed_nbytes_and_fips_gap(strict_p0: bool) -> None:
    run_p0_probe(
        "pqc_suite_slhdsa_kat_gap",
        strict_p0=strict_p0,
        timeout_s=8.0,
        extra_note="pqc_suite.c SLH-DSA unvalidated n_bytes overflow & non-FIPS FN-DSA deterministic/loose-bound",
    )


@pytest.mark.known_pre_merge_p0
def test_p0_limdd_shared_dag_exponential_blowup(strict_p0: bool) -> None:
    run_p0_probe(
        "limdd_shared_dag",
        strict_p0=strict_p0,
        timeout_s=5.0,
        extra_note="limdd.c unmemoized O(2^n) traversal + O(V^2) unique-table scan on n=22 shared DAG",
    )


@pytest.mark.known_pre_merge_p0
def test_p0_circuit_ir_qcec_scalable_n16(strict_p0: bool) -> None:
    run_p0_probe(
        "circuit_ir_qcec_n16",
        strict_p0=strict_p0,
        timeout_s=5.0,
        extra_note="circuit_ir.c:710 QCEC hard-capped at n<=10 pre-merge",
    )


@pytest.mark.known_pre_merge_p0
def test_p0_circuit_ir_qcec_qubit_permutation(strict_p0: bool) -> None:
    run_p0_probe(
        "circuit_ir_qcec_perm",
        strict_p0=strict_p0,
        timeout_s=5.0,
        extra_note="src/ir/circuit_ir.c:721 passes unpermuted bv to s2, yielding fid=0.25 on master",
    )
