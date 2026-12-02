#!/usr/bin/env python3
"""Shared readiness runner for Moonlab's 12 ICC release streams.

Default mode is ``--dry-run`` (lightweight Atlas-safe metadata, surface, and
syntax checks; never fakes ``PASS``). Live builds, CTest suites, benchmarks, and
examples run via ``--live --remote <host>`` (e.g. ``old-donkey``) in an
isolated ``/tmp/moonlab-readiness-<run_id>`` snapshot.
"""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
from dataclasses import dataclass, field
import datetime as dt
import hashlib
import json
from pathlib import Path
import platform
import py_compile
import shlex
import shutil
import socket
import subprocess
import tempfile
import tomllib
from typing import Any, Sequence


REPO_ROOT = Path(__file__).resolve().parents[3]
IDENTITY_SCRIPT = REPO_ROOT / "scripts" / "moonlab_source_identity.py"
DEFAULT_DRY_RUN_OUT = REPO_ROOT / "build-readiness" / "dry-run"
DEFAULT_LIVE_OUT = REPO_ROOT / "scripts" / "icc_traces"
DEFAULT_LOG_ROOT = REPO_ROOT / "build-readiness" / "logs"

IGNORE_INVENTORY_PARTS = frozenset({".git", "node_modules", "target", "__pycache__"})


@dataclass(frozen=True)
class StreamSpec:
    id: str
    name: str
    description: str
    path_prefixes: tuple[str, ...]
    exclude_path_prefixes: tuple[str, ...] = ()
    required_paths: tuple[str, ...] = ()
    py_compile_dirs: tuple[str, ...] = ()
    py_compile_files: tuple[str, ...] = ()
    json_dirs: tuple[str, ...] = ()
    toml_files: tuple[str, ...] = ()
    shell_syntax_files: tuple[str, ...] = ()
    run_version_tool: bool = False
    run_python_metadata: bool = False
    ctest_regex: str | None = None
    ctest_full_regex: str | None = None
    ctest_labels: tuple[str, ...] = ()
    ctest_exclude_labels: tuple[str, ...] = ()
    cmake_flags: tuple[str, ...] = ()
    extra_build_targets: tuple[str, ...] = ()
    needs_loopback: bool = False
    needs_mpi: bool = False
    binding_checks: bool = False
    benchmark_smokes: bool = False


STREAM_SPECS: tuple[StreamSpec, ...] = (
    StreamSpec(
        id="surface-bindings",
        name="Feature surface: bindings",
        description="Language bindings (Python, Rust, JS/WASM/Node, Eshkol/docs) and version/ABI sync",
        path_prefixes=("bindings",),
        required_paths=(
            "scripts/version_tool.py",
            "scripts/check_python_metadata.py",
            "tools/check_binding_versions.sh",
            "bindings/python/pyproject.toml",
            "bindings/python/moonlab/__init__.py",
            "bindings/rust/Cargo.toml",
            "bindings/rust/moonlab/Cargo.toml",
            "bindings/rust/moonlab-sys/Cargo.toml",
            "bindings/javascript/package.json",
            "bindings/javascript/pnpm-workspace.yaml",
            "bindings/javascript/packages/core/package.json",
        ),
        py_compile_dirs=("bindings/python/moonlab", "bindings/python/tests"),
        py_compile_files=("tests/python/test_bindings_smoke.py",),
        json_dirs=("bindings/javascript",),
        toml_files=(
            "bindings/python/pyproject.toml",
            "bindings/rust/Cargo.toml",
            "bindings/rust/moonlab/Cargo.toml",
            "bindings/rust/moonlab-sys/Cargo.toml",
            "bindings/rust/moonlab-tui/Cargo.toml",
        ),
        shell_syntax_files=("tools/check_binding_versions.sh",),
        run_version_tool=True,
        run_python_metadata=True,
        ctest_labels=("bindings", "abi"),
        binding_checks=True,
    ),
    StreamSpec(
        id="surface-src-algorithms",
        name="Feature surface: src/algorithms",
        description="Quantum algorithms, tensor networks, CA-MPS/CA-PEPS, topology, chemistry, QML, and diff",
        path_prefixes=("src/algorithms",),
        required_paths=(
            "CMakeLists.txt",
            "cmake/tests.cmake",
            "cmake/quantum_annealing_tests.cmake",
            "src/algorithms/grover.c",
            "src/algorithms/qaoa.c",
            "src/algorithms/vqe.c",
            "src/algorithms/quantum_annealing.c",
            "src/algorithms/tensor_network/tn_frontier.c",
            "src/algorithms/quantum_geometry/qgt.c",
            "tests/unit/test_grover.c",
            "tests/unit/test_k2_tn_frontier.c",
            "tests/unit/test_k3_dynamics_control_metrology.c",
        ),
        ctest_regex=(
            "^(unit_(grover|qaoa|qaoa_gradient|qpe|vqe|vqe_gradient_contract|"
            "chemistry|quantum_volume|kagome_ed|shor_ecdlp|mbl|"
            "mbl_smoke|k1_pauli_spd_mitigation|k2_tn_frontier|"
            "k3_dynamics_control_metrology|domains_fab_materials_chem|"
            "domains_qsp_net_hep_bio|d11_ml_substrate|tensor_network|"
            "tn_dead_code_smoke|tn_mps_from_statevector|tn_mps_deep_forward|"
            "tn_mps_interior_gate|tn_gate_order|lattice_2d|tdvp_validation|"
            "tdvp_bulk_site|tdvp_adaptive_.*|ca_mps_.*|ca_peps|svd_.*|"
            "chern_.*|qgt(|_.*)|topological|skyrmion|mpo_kpm|bell_variants|"
            "z2_lgt_pauli_sum|gauge_warmstart|imag_pauli_2q_smoke|"
            "quantum_annealing)|dmrg|mps_vs_exact|tensor_adversarial|"
            "differentiable|bell_test)$"
        ),
        ctest_full_regex=(
            "^(unit_(grover|qaoa|qaoa_gradient|qpe|vqe|vqe_gradient_contract|"
            "chemistry|quantum_volume|kagome_ed|kagome_ed_large|shor_ecdlp|"
            "mbl|mbl_smoke|k1_pauli_spd_mitigation|"
            "k2_tn_frontier|k3_dynamics_control_metrology|"
            "domains_fab_materials_chem|domains_qsp_net_hep_bio|"
            "d11_ml_substrate|tensor_network|tn_dead_code_smoke|"
            "tn_mps_from_statevector|tn_mps_deep_forward|"
            "tn_mps_interior_gate|tn_gate_order|lattice_2d|tdvp_validation|"
            "tdvp_bulk_site|tdvp_adaptive_.*|ca_mps_.*|ca_peps|svd_.*|"
            "chern_.*|qgt(|_.*)|topological|skyrmion|mpo_kpm|bell_variants|"
            "z2_lgt_pauli_sum|gauge_warmstart|imag_pauli_2q_smoke|"
            "quantum_annealing)|dmrg|mps_vs_exact|tensor_adversarial|"
            "differentiable|bell_test)$"
        ),
        ctest_exclude_labels=("long", "memory_heavy", "aarch64_flake"),
    ),
    StreamSpec(
        id="surface-src-optimization",
        name="Feature surface: src/optimization",
        description="SIMD dispatch, aligned memory, gate fusion, and GPU backend/kernel execution",
        path_prefixes=("src/optimization",),
        required_paths=(
            "CMakeLists.txt",
            "cmake/tests.cmake",
            "src/optimization/memory_align.c",
            "src/optimization/simd_dispatch.c",
            "src/optimization/simd_ops.c",
            "src/optimization/fusion/fusion.c",
            "src/optimization/gpu/gpu_backend.c",
            "src/optimization/gpu/backends/gpu_cuda.cu",
            "src/optimization/gpu/backends/gpu_opencl.c",
            "src/optimization/gpu/backends/gpu_vulkan.c",
            "src/optimization/gpu/backends/gpu_webgpu.c",
            "tests/unit/test_simd_dispatch.c",
            "tests/unit/test_fusion.c",
        ),
        ctest_regex=(
            "^(unit_(memory_align|simd_dispatch|simd_dispatch_portability|"
            "simd_parity|fusion|metal_parity)|gpu_backend_discovery|"
            "gpu_sync_contract|gpu_metal_mps_parity|"
            "integration_gpu_backend_correctness|unit_gpu_eshkol)$"
        ),
    ),
    StreamSpec(
        id="surface-benchmarks",
        name="Feature surface: benchmarks",
        description="Performance, decoder shootout, surface-code scaling, dominance, and fleet benchmarks",
        path_prefixes=("benchmarks",),
        required_paths=(
            "CMakeLists.txt",
            "cmake/tests.cmake",
            "cmake/quantum_annealing_tests.cmake",
            "benchmarks/decoder_shootout.c",
            "benchmarks/quantum_annealing_bench.c",
            "benchmarks/surface_code_scale.c",
            "benchmarks/control_plane_loadtest.c",
            "benchmarks/v1_comparison/sv_random_bench.c",
            "benchmarks/v1_comparison/ca_mps_kagome_bench.c",
            "benchmarks/v1_comparison/surface_threshold_bench.c",
            "benchmarks/mpi_scaling/run_scaling.sh",
        ),
        py_compile_dirs=("benchmarks",),
        json_dirs=("benchmarks/fleet",),
        shell_syntax_files=("benchmarks/mpi_scaling/run_scaling.sh",),
        cmake_flags=(
            "-DQSIM_BUILD_BENCHMARKS=ON",
            "-DQSIM_ENABLE_CONTROL_PLANE=ON",
            "-DQSIM_ENABLE_TLS=ON",
        ),
        extra_build_targets=(
            "decoder_shootout",
            "ca_mps_kagome_bench",
            "surface_threshold_bench",
            "sv_random_bench",
            "surface_code_scale",
            "grover_parallel_benchmark",
            "bench_quantum_annealing",
            "bench_state_operations",
            "bench_clifford",
            "bench_fusion",
            "control_plane_loadtest",
        ),
        benchmark_smokes=True,
    ),
    StreamSpec(
        id="surface-examples",
        name="Feature surface: examples",
        description="C, CUDA, and Python quantum computing examples and CTest smoke targets",
        path_prefixes=("examples",),
        required_paths=(
            "CMakeLists.txt",
            "cmake/examples.cmake",
            "examples/quantum/grover_hash_collision.c",
            "examples/quantum/phase3_phase4_benchmark.c",
            "examples/tensor_network/quantum_spin_chain.c",
            "examples/applications/vqe_h2_molecule.c",
            "examples/applications/qaoa_maxcut.c",
            "examples/applications/quantum_annealing_demo.c",
            "examples/tensor_network/ca_peps_2d_tfim.c",
            "examples/extensions/open_core_overlay_demo.c",
        ),
        py_compile_dirs=("examples",),
        cmake_flags=("-DQSIM_BUILD_EXAMPLES=ON",),
        ctest_labels=("examples",),
        extra_build_targets=(
            "vqe_h2_molecule",
            "qaoa_maxcut",
            "quantum_annealing_demo",
            "grover_hash_collision",
            "quantum_spin_chain",
            "phase3_phase4_benchmark",
            "example_ca_peps_2d_tfim",
            "example_open_core_overlay_demo",
        ),
    ),
    StreamSpec(
        id="surface-src-applications",
        name="Feature surface: src/applications",
        description="QRNG, Bell certification, stable ABI exports, QGTL, PQC/ML-KEM, and domain applications",
        path_prefixes=("src/applications",),
        required_paths=(
            "CMakeLists.txt",
            "cmake/tests.cmake",
            "src/applications/moonlab_export.h",
            "src/applications/qrng.c",
            "src/applications/qrng_di.c",
            "src/applications/bell_test.c",
            "src/applications/health_tests.c",
            "src/applications/moonlab_qgtl_backend.c",
            "src/applications/pymatching_bridge.py",
            "tests/abi/test_moonlab_export_abi.c",
        ),
        py_compile_files=("src/applications/pymatching_bridge.py",),
        ctest_regex=(
            "^(abi_moonlab_export|health_tests|bell_test|unit_(qrng_di|"
            "qrng_thread_safety|qrng_delivery|qrng_bell_certified_output|"
            "entropy_pool|entropy_jitter|entropy_sources|"
            "hardware_entropy_probe|moonlab_status|qgtl_backend|"
            "qgtl_circuit_io|bell_variants|quantum_volume|decoder_bench|"
            "vendor_noise_backend|z2_lgt_pauli_sum|domains_fab_materials_chem|"
            "domains_qsp_net_hep_bio|k6_pqc_suite|mlkem|mlkem_nist_kat|"
            "mlkem_acvp|mlkem_poly|aes_drbg|sha3|quantum_annealing))$"
        ),
        ctest_full_regex=(
            "^(abi_moonlab_export|health_tests|bell_test|unit_(qrng_di|"
            "qrng_statistics|qrng_thread_safety|qrng_delivery|"
            "qrng_bell_certified_output|entropy_pool|entropy_jitter|"
            "entropy_sources|hardware_entropy_probe|moonlab_status|"
            "qgtl_backend|qgtl_circuit_io|bell_variants|quantum_volume|"
            "decoder_bench|vendor_noise_backend|z2_lgt_pauli_sum|"
            "domains_fab_materials_chem|domains_qsp_net_hep_bio|"
            "k6_pqc_suite|mlkem|mlkem_nist_kat|mlkem_acvp|mlkem_poly|"
            "aes_drbg|sha3|quantum_annealing))$"
        ),
        extra_build_targets=("hw_rng_probe",),
    ),
    StreamSpec(
        id="surface-src-backends",
        name="Feature surface: src/backends",
        description="Clifford tableau, Pauli frame, sparse/symmetry/LIMDD/OOC nondense backends, and CUDA statevec",
        path_prefixes=("src/backends",),
        required_paths=(
            "CMakeLists.txt",
            "cmake/tests.cmake",
            "src/backends/clifford/clifford.c",
            "src/backends/clifford/pauli_frame.c",
            "src/backends/nondense/state_backend.h",
            "src/backends/nondense/sparse_bitstring.c",
            "src/backends/nondense/symmetry_sector.c",
            "src/backends/nondense/limdd.c",
            "src/backends/nondense/compressed_ooc.c",
            "src/backends/nondense/adaptive_router.c",
            "tests/unit/test_nondense_backends.c",
            "tests/unit/test_clifford.c",
        ),
        ctest_regex=(
            "^(unit_(nondense_backends|k1_pauli_spd_mitigation|clifford|"
            "clifford_rowsum|clifford_pauli_api|pauli_frame|"
            "surface_code_clifford)|gpu_backend_discovery|gpu_sync_contract|"
            "integration_gpu_backend_correctness)$"
        ),
        ctest_full_regex=(
            "^(unit_(nondense_backends|k1_pauli_spd_mitigation|clifford|"
            "clifford_rowsum|clifford_pauli_api|pauli_frame|"
            "surface_code_clifford|noise_marginals)|gpu_backend_discovery|"
            "gpu_sync_contract|integration_gpu_backend_correctness)$"
        ),
    ),
    StreamSpec(
        id="surface-src-quantum",
        name="Feature surface: src/quantum",
        description="Core dense statevector, quantum gates, measurement, entanglement, noise/MPDO, and GPU routing",
        path_prefixes=("src/quantum",),
        required_paths=(
            "CMakeLists.txt",
            "cmake/tests.cmake",
            "src/quantum/state.c",
            "src/quantum/gates.c",
            "src/quantum/measurement.c",
            "src/quantum/entanglement.c",
            "src/quantum/noise.c",
            "src/quantum/noise_mpdo.c",
            "src/quantum/gpu_route_cpu_unavailable.c",
            "src/quantum/state_gpu.cu",
            "tests/unit/test_quantum_state.c",
            "tests/unit/test_quantum_gates.c",
        ),
        ctest_regex=(
            "^(unit_(quantum_state|quantum_gates|measurement|"
            "measurement_edge|entanglement|noise|composite_noise|mpdo_smoke|"
            "povm|povm_cache|mutual_info|correctness_properties)|gate_test|"
            "correlation_test|fast_measurement|comprehensive|"
            "gpu_sync_contract)$"
        ),
    ),
    StreamSpec(
        id="surface-src-utils",
        name="Feature surface: src/utils",
        description="Entropy pool, matrix/eigen math, manifest, token bucket, audit buffer, config, and status codes",
        path_prefixes=("src/utils",),
        required_paths=(
            "CMakeLists.txt",
            "cmake/tests.cmake",
            "src/utils/audit_buffer.c",
            "src/utils/config.c",
            "src/utils/entropy.c",
            "src/utils/manifest.c",
            "src/utils/matrix_math.c",
            "src/utils/moonlab_status.c",
            "src/utils/performance_monitor.c",
            "src/utils/quantum_entropy.c",
            "src/utils/token_bucket.c",
            "tests/unit/test_matrix_math.c",
        ),
        ctest_regex=(
            "^(unit_(constants|token_bucket|audit_buffer|"
            "correctness_properties|manifest|matrix_math|hermitian_eigen|"
            "moonlab_status|entropy_pool|entropy_jitter|entropy_sources|"
            "hardware_entropy_probe))$"
        ),
    ),
    StreamSpec(
        id="surface-src-distributed",
        name="Feature surface: src/distributed",
        description="Distributed scheduler, MPI bridge, partitioned state, collective ops, and vendor noise",
        path_prefixes=("src/distributed",),
        required_paths=(
            "CMakeLists.txt",
            "cmake/tests.cmake",
            "src/distributed/scheduler.c",
            "src/distributed/mpi_bridge.c",
            "src/distributed/state_partition.c",
            "src/distributed/distributed_gates.c",
            "src/distributed/collective_ops.c",
            "tests/unit/test_scheduler.c",
            "tests/unit/test_distributed_gates.c",
            "tests/integration/test_platform_integration.c",
        ),
        cmake_flags=("-DQSIM_ENABLE_MPI=ON",),
        ctest_regex=(
            "^(unit_(scheduler|vendor_noise_backend|scheduler_mpi|"
            "partitioned_state)|integration_platform|distributed_gates)$"
        ),
        needs_mpi=True,
    ),
    StreamSpec(
        id="surface-src-qec",
        name="Feature surface: src/qec",
        description="DEM graph, MWPM, sparse blossom, union-find, Stim circuit/DEM, and qLDPC decoders",
        path_prefixes=("src/qec",),
        required_paths=(
            "CMakeLists.txt",
            "cmake/tests.cmake",
            "src/qec/dem_graph.c",
            "src/qec/mwpm_decoder.c",
            "src/qec/qldpc_decoders.c",
            "src/qec/sparse_blossom.c",
            "src/qec/stim_circuit.c",
            "src/qec/stim_dem.c",
            "src/qec/uf_decoder.c",
            "tests/unit/test_mwpm_decoder.c",
            "tests/unit/test_k4_qldpc_cultivation.c",
        ),
        ctest_regex=(
            "^(unit_(uf_decoder|stim_circuit|stim_dem|mwpm_decoder|"
            "k4_qldpc_cultivation|decoder_bench|decoder_shootout_logical|"
            "surface_code_clifford|pauli_frame))$"
        ),
    ),
    StreamSpec(
        id="surface-src-control",
        name="Feature surface: src/control",
        description="HTTP/TLS/mTLS control plane server, auth/tenant isolation, metrics, and rate limiting",
        path_prefixes=("src/control",),
        required_paths=(
            "CMakeLists.txt",
            "cmake/tests.cmake",
            "src/control/control_plane.c",
            "src/control/control_plane.h",
            "tools/moonlab-control-server.c",
            "tests/integration/test_control_plane.c",
        ),
        cmake_flags=(
            "-DQSIM_ENABLE_CONTROL_PLANE=ON",
            "-DQSIM_ENABLE_TLS=ON",
        ),
        ctest_labels=("control_plane",),
        extra_build_targets=("moonlab-control-server",),
        needs_loopback=True,
    ),
    StreamSpec(
        id="surface-src-crypto",
        name="Feature surface: src/crypto",
        description="Post-quantum cryptography (ML-KEM, ML-DSA, SLH-DSA, FN-DSA, HQC), SHA3, AES, and DRBG",
        path_prefixes=("src/crypto",),
        required_paths=(
            "CMakeLists.txt",
            "cmake/tests.cmake",
            "src/crypto/pqc_suite.c",
            "src/crypto/pqc_suite.h",
            "tests/unit/test_mlkem.c",
            "tests/unit/test_k6_pqc_suite.c",
            "tests/unit/test_sha3.c",
            "tests/unit/test_aes_drbg.c",
        ),
        ctest_regex=(
            "^test_(mlkem(_acvp|_nist_kat|_poly)?|k6_pqc_suite|"
            "wave2_pqc_fips|sha3|aes_drbg)$"
        ),
    ),
)

STREAMS_BY_ID: dict[str, StreamSpec] = {spec.id: spec for spec in STREAM_SPECS}
STREAM_IDS: tuple[str, ...] = tuple(spec.id for spec in STREAM_SPECS)


def utc_now() -> str:
    return (
        dt.datetime.now(dt.timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def run_source_identity(repo_root: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [sys.executable, "-B", str(IDENTITY_SCRIPT), "--repo-root", str(repo_root)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return json.loads(proc.stdout)


def check_loopback_listener() -> tuple[bool, str]:
    sock = socket.socket()
    try:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return True, "loopback bind/listen succeeded"
    except OSError as exc:
        return False, f"cannot bind loopback listener: {exc}"
    finally:
        sock.close()


def inventory_surface_files(repo_root: Path, prefixes: tuple[str, ...]) -> list[str]:
    files: list[str] = []
    for prefix in prefixes:
        base = repo_root / prefix
        if not base.exists():
            continue
        if base.is_file():
            files.append(prefix)
            continue
        for root, dirs, filenames in os.walk(base):
            dirs[:] = sorted(
                d for d in dirs if d not in IGNORE_INVENTORY_PARTS and not d.startswith("build")
            )
            for fname in sorted(filenames):
                full = Path(root) / fname
                files.append(full.relative_to(repo_root).as_posix())
    return files


def py_compile_check(repo_root: Path, files: list[Path], cache_root: Path) -> list[str]:
    errors: list[str] = []
    for path in files:
        rel = path.relative_to(repo_root).as_posix()
        cfile = cache_root / f"{rel}.pyc"
        cfile.parent.mkdir(parents=True, exist_ok=True)
        try:
            py_compile.compile(str(path), cfile=str(cfile), doraise=True)
        except py_compile.PyCompileError as exc:
            errors.append(f"{rel}: {exc.msg}")
    return errors


def planned_commands_for_stream(
    spec: StreamSpec,
    remote_host: str,
    full: bool,
    cuda: bool,
    werror: bool = True,
    c_compiler: str = "",
    cxx_compiler: str = "",
) -> list[str]:
    cmds: list[str] = []
    flags = [
        "-G Ninja",
        "-DCMAKE_BUILD_TYPE=RelWithDebInfo",
        "-DQSIM_BUILD_SHARED=ON",
        "-DQSIM_BUILD_TESTS=ON",
        "-DQSIM_ENABLE_OPENMP=ON",
        "-DQSIM_ENABLE_LTO=OFF",
        f"-DQSIM_WERROR={'ON' if werror else 'OFF'}",
        *spec.cmake_flags,
    ]
    if c_compiler:
        flags.append(f"-DCMAKE_C_COMPILER={c_compiler}")
    if cxx_compiler:
        flags.append(f"-DCMAKE_CXX_COMPILER={cxx_compiler}")
    if cuda:
        flags.append("-DQSIM_ENABLE_CUDA=ON")
    target_hint = remote_host or "linux-build-host"
    cmds.append(f"[{target_hint}] cmake -S <src> -B <build> {' '.join(flags)}")
    if spec.extra_build_targets:
        cmds.append(f"[{target_hint}] cmake --build <build> --target {' '.join(spec.extra_build_targets)}")
    regex = spec.ctest_full_regex if (full and spec.ctest_full_regex) else spec.ctest_regex
    ctest_parts = ["ctest", "--test-dir", "<build>", "--output-on-failure"]
    if spec.ctest_labels:
        ctest_parts.extend(["-L", f"^({'|'.join(spec.ctest_labels)})$"])
    if spec.ctest_exclude_labels and not full:
        ctest_parts.extend(["-LE", f"^({'|'.join(spec.ctest_exclude_labels)})$"])
    if regex:
        ctest_parts.extend(["-R", regex])
    if spec.ctest_labels or regex:
        cmds.append(f"[{target_hint}] {' '.join(ctest_parts)}")
    if spec.run_version_tool:
        cmds.append("python3 scripts/version_tool.py check")
    if spec.run_python_metadata:
        cmds.append("python3 scripts/check_python_metadata.py")
    if spec.binding_checks:
        cmds.append(f"[{target_hint}] probe cargo/pnpm toolchains & run pytest/cargo/pnpm if present")
    if spec.benchmark_smokes:
        cmds.append(f"[{target_hint}] run bounded benchmark smokes (decoder_shootout, bench_quantum_annealing, surface_code_scale, sv_random_bench, bench_clifford)")
    return cmds


def run_dry_stream(
    spec: StreamSpec,
    repo_root: Path,
    identity: dict[str, Any],
    output_dir: Path,
    remote_host: str,
    full: bool,
    cuda: bool,
) -> tuple[dict[str, Any], int]:
    checks_planned = planned_commands_for_stream(spec, remote_host, full, cuda)
    surface_files = inventory_surface_files(repo_root, spec.path_prefixes)
    missing_paths = [p for p in spec.required_paths if not (repo_root / p).exists()]

    checks_passed = 0
    checks_failed = 0
    failures: list[str] = []
    advisories: list[str] = []

    if surface_files:
        checks_passed += 1
    else:
        checks_failed += 1
        failures.append(f"no files discovered under {spec.path_prefixes}")

    if not missing_paths:
        checks_passed += 1
    else:
        checks_failed += 1
        failures.append(f"missing required paths: {', '.join(missing_paths)}")

    # Lightweight Python syntax validation (cache outside repo worktree)
    py_targets: list[Path] = []
    for rel_dir in spec.py_compile_dirs:
        base = repo_root / rel_dir
        if base.is_dir():
            for root, dirs, fnames in os.walk(base):
                dirs[:] = sorted(d for d in dirs if d not in IGNORE_INVENTORY_PARTS)
                for fn in sorted(fnames):
                    if fn.endswith(".py"):
                        py_targets.append(Path(root) / fn)
    for rel_file in spec.py_compile_files:
        p = repo_root / rel_file
        if p.exists():
            py_targets.append(p)
    if py_targets:
        with tempfile.TemporaryDirectory(prefix="moonlab-pycompile-") as tmpdir:
            py_errors = py_compile_check(repo_root, py_targets, Path(tmpdir))
        if py_errors:
            checks_failed += 1
            failures.extend(py_errors)
        else:
            checks_passed += 1

    # Lightweight JSON validation
    json_targets: list[Path] = []
    for rel_dir in spec.json_dirs:
        base = repo_root / rel_dir
        if base.is_dir():
            for root, dirs, fnames in os.walk(base):
                dirs[:] = sorted(d for d in dirs if d not in IGNORE_INVENTORY_PARTS)
                for fn in sorted(fnames):
                    if fn.endswith(".json"):
                        json_targets.append(Path(root) / fn)
    if json_targets:
        json_errors: list[str] = []
        for jp in json_targets:
            try:
                json.loads(jp.read_text(encoding="utf-8"))
            except Exception as exc:
                json_errors.append(f"{jp.relative_to(repo_root).as_posix()}: {exc}")
        if json_errors:
            checks_failed += 1
            failures.extend(json_errors)
        else:
            checks_passed += 1

    # Lightweight TOML validation
    if spec.toml_files:
        toml_errors: list[str] = []
        for rel_toml in spec.toml_files:
            tp = repo_root / rel_toml
            if tp.exists():
                try:
                    tomllib.loads(tp.read_text(encoding="utf-8"))
                except Exception as exc:
                    toml_errors.append(f"{rel_toml}: {exc}")
        if toml_errors:
            checks_failed += 1
            failures.extend(toml_errors)
        else:
            checks_passed += 1

    # Lightweight shell syntax checks
    for rel_sh in spec.shell_syntax_files:
        sp = repo_root / rel_sh
        if sp.exists():
            proc = subprocess.run(
                ["bash", "-n", str(sp)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            if proc.returncode == 0:
                checks_passed += 1
            else:
                checks_failed += 1
                failures.append(f"bash -n {rel_sh}: {proc.stderr.strip()}")

    if spec.run_version_tool:
        # Advisory only in --dry-run (e.g. docs/getting-started.md owned by M4.1);
        # --live mode still treats version_tool.py check as a real hard check.
        proc = subprocess.run(
            [sys.executable, "-B", str(repo_root / "scripts" / "version_tool.py"), "check"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc.returncode == 0:
            checks_passed += 1
        else:
            msg = (proc.stderr.strip() or proc.stdout.strip()).splitlines()
            summary = " | ".join(line.strip() for line in msg[:4] if line.strip())
            advisories.append(f"version_tool check advisory (exit {proc.returncode}): {summary}")

    if spec.run_python_metadata:
        proc = subprocess.run(
            [sys.executable, "-B", str(repo_root / "scripts" / "check_python_metadata.py")],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if proc.returncode == 0:
            checks_passed += 1
        else:
            checks_failed += 1
            failures.append(f"check_python_metadata failed: {proc.stderr.strip() or proc.stdout.strip()}")

    dry_ok = checks_failed == 0
    now = utc_now()
    advisory_suffix = f"; advisories: {'; '.join(advisories)}" if advisories else ""
    detail = (
        f"dry-run verified {len(surface_files)} surface files and {checks_passed} "
        f"lightweight metadata/syntax checks; no live build/test executed{advisory_suffix}"
        if dry_ok
        else f"dry-run preflight failed: {'; '.join(failures)}"
    )
    record = {
        "kind": "moonlab_stream_readiness",
        "name": f"stream_readiness_{spec.id.replace('-', '_')}",
        "stream_id": spec.id,
        "path_prefixes": list(spec.path_prefixes),
        "mode": "dry_run",
        "dry_run": True,
        "status": "DRY_RUN" if dry_ok else "FAIL",
        "value": "DRY_RUN" if dry_ok else "FAIL",
        "execution_host": platform.node() or "atlas",
        "target_host": remote_host or "old-donkey",
        "surface_file_count": len(surface_files),
        "checks_planned": checks_planned,
        "checks_passed": checks_passed,
        "checks_failed": checks_failed,
        "checks_skipped": 0,
        "detail": detail,
        "git_head": identity["git_head"],
        "git_tree": identity["git_tree"],
        "dirty": bool(identity["dirty"]),
        "source_fingerprint": identity["source_fingerprint"],
        "captured_at": identity["captured_at"],
        "generated_at": now,
        "artifact_path": "",
        "artifact_sha256": "",
    }
    if advisories:
        record["advisories"] = advisories
    write_stream_jsonl(output_dir, spec.id, record)
    print(f"[{record['value']}] {spec.id} ({len(surface_files)} files) -> {detail}")
    for cmd in checks_planned:
        print(f"    planned: {cmd}")
    return record, (0 if dry_ok else 1)


def write_stream_jsonl(output_dir: Path, stream_id: str, record: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
    per_stream = output_dir / f"moonlab_stream_{stream_id}.jsonl"
    combined = output_dir / "moonlab_stream_readiness.jsonl"
    with per_stream.open("w", encoding="utf-8") as fh:
        fh.write(line)
    with combined.open("a", encoding="utf-8") as fh:
        fh.write(line)


# Remote Python worker executed on old-donkey (or Linux build host) via `python3 -`.
# Kept completely free of shell-variable redirects or bash -lc.
REMOTE_STREAM_WORKER = r'''
import json
import os
from pathlib import Path
import py_compile
import re
import shutil
import socket
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

payload = json.loads(sys.stdin.read())
src_dir = Path(payload["src_dir"])
build_dir = Path(payload["build_dir"])
stream = payload["stream"]
full = bool(payload["full"])
cuda = bool(payload["cuda"])

logs = []
def log(msg):
    logs.append(msg)
    print(msg, flush=True)

def run_cmd(cmd, cwd=None, env=None, timeout=600):
    log(f"+ {' '.join(shlex_quote(c) for c in cmd)}")
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )
    if proc.stdout:
        for ln in proc.stdout.splitlines():
            logs.append(ln)
    return proc.returncode, proc.stdout

def shlex_quote(s):
    import shlex
    return shlex.quote(str(s))

def ctest_is_green(output):
    if "100% tests passed" not in output:
        return False
    for bad in ("Not Run", "***Skipped", "The following tests did not run:"):
        if bad in output:
            return False
    return True

def get_ninja_targets():
    rc, out = run_cmd(["ninja", "-C", str(build_dir), "-t", "targets", "all"])
    if rc != 0:
        return set()
    targets = set()
    for line in out.splitlines():
        if ":" in line:
            targets.add(line.split(":", 1)[0].strip())
    return targets

def discover_ctest_tests(ctest_args, available_targets):
    rc, out = run_cmd(["ctest", "--test-dir", str(build_dir), "-N", "-V", *ctest_args])
    if rc != 0:
        return [], [], f"ctest -N -V failed ({rc}): {out[-400:]}"
    tests = []
    targets = []
    for line in out.splitlines():
        m_missing = re.search(r"Could not find executable\s+(\S+)", line)
        if m_missing:
            exe_name = Path(m_missing.group(1)).name
            if exe_name and (not available_targets or exe_name in available_targets):
                targets.append(exe_name)
        m_cmd = re.search(r"Test command:\s+(.+)$", line)
        if m_cmd:
            import shlex as _shlex
            try:
                cmd = _shlex.split(m_cmd.group(1))
            except ValueError:
                cmd = m_cmd.group(1).split()
            for idx, arg in enumerate(cmd):
                arg_str = str(arg)
                exe_name = Path(arg_str).name
                if not exe_name or exe_name.endswith((".py", ".sh", ".mjs")):
                    continue
                if (available_targets and exe_name in available_targets) or (idx == 0 and str(build_dir) in arg_str):
                    targets.append(exe_name)
        m_test = re.match(r"^\s*Test\s+#\d+:\s+(\S+)", line)
        if m_test:
            tests.append(m_test.group(1))
    return tests, targets, ""

checks_passed = 0
checks_failed = 0
checks_skipped = 0
missing_toolchains = []
failures = []
details = []

# 1. Loopback preflight for control plane
if stream.get("needs_loopback"):
    sock = socket.socket()
    try:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        checks_passed += 1
        details.append("loopback_preflight=PASS")
    except OSError as exc:
        checks_failed += 1
        failures.append(f"loopback listener preflight failed: {exc}")
        sock.close()
        print("__MOONLAB_RESULT__:" + json.dumps({
            "status": "FAIL",
            "value": "FAIL",
            "checks_passed": checks_passed,
            "checks_failed": checks_failed,
            "checks_skipped": checks_skipped,
            "missing_toolchains": missing_toolchains,
            "detail": "; ".join(failures),
            "log": "\n".join(logs),
        }))
        sys.exit(0)
    finally:
        try:
            sock.close()
        except OSError as close_err:
            details.append(f"loopback close warning: {close_err}")

# 2. MPI check for distributed stream
if stream.get("needs_mpi"):
    mpirun_path = shutil.which("mpirun")
    cache_path = build_dir / "CMakeCache.txt"
    cache_text = cache_path.read_text(encoding="utf-8", errors="replace") if cache_path.exists() else ""
    if not mpirun_path or "QSIM_HAS_MPI:INTERNAL=1" not in cache_text and "QSIM_ENABLE_MPI:BOOL=ON" not in cache_text:
        if not mpirun_path:
            missing_toolchains.append("mpirun")
            checks_failed += 1
            failures.append("missing mpirun toolchain")

# 3. Discover CTest tests and build needed Ninja targets
ctest_args = []
if stream.get("ctest_labels"):
    ctest_args.extend(["-L", "^(" + "|".join(stream["ctest_labels"]) + ")$"])
if stream.get("ctest_exclude_labels") and not full:
    ctest_args.extend(["-LE", "^(" + "|".join(stream["ctest_exclude_labels"]) + ")$"])
regex = stream.get("ctest_full_regex") if (full and stream.get("ctest_full_regex")) else stream.get("ctest_regex")
if regex:
    ctest_args.extend(["-R", regex])

available_targets = get_ninja_targets()
matched_tests = []
build_targets = ["quantumsim"]
if stream.get("extra_build_targets"):
    build_targets.extend(stream["extra_build_targets"])

if ctest_args:
    matched_tests, test_targets, err = discover_ctest_tests(ctest_args, available_targets)
    if err:
        checks_failed += 1
        failures.append(err)
    elif not matched_tests:
        checks_failed += 1
        failures.append(f"ctest filter matched 0 tests: {ctest_args}")
    else:
        build_targets.extend(test_targets)

filtered_targets = []
seen_t = set()
for t in build_targets:
    if t not in seen_t and (not available_targets or t in available_targets):
        seen_t.add(t)
        filtered_targets.append(t)

if filtered_targets and checks_failed == 0:
    rc, out = run_cmd(["cmake", "--build", str(build_dir), "--target", *filtered_targets], timeout=900)
    if rc == 0:
        checks_passed += 1
        details.append(f"built {len(filtered_targets)} target(s)")
    else:
        checks_failed += 1
        failures.append(f"cmake --build failed (exit {rc})")

# 4. Run CTest if tests matched and build succeeded
if ctest_args and matched_tests and checks_failed == 0:
    rc, out = run_cmd(["ctest", "--test-dir", str(build_dir), "--output-on-failure", *ctest_args], timeout=900)
    if rc == 0 and ctest_is_green(out):
        checks_passed += len(matched_tests)
        details.append(f"ctest {len(matched_tests)}/{len(matched_tests)} passed")
    else:
        checks_failed += 1
        failures.append(f"ctest failed or had skipped/unrun tests (exit {rc})")

# 5. Stream-specific extra runtime checks
if stream["id"] == "surface-bindings" and checks_failed == 0:
    for script_name in ("scripts/version_tool.py", "scripts/check_python_metadata.py"):
        args = [sys.executable, "-B", str(src_dir / script_name)]
        if script_name.endswith("version_tool.py"):
            args.append("check")
        rc, out = run_cmd(args, cwd=src_dir)
        if rc == 0:
            checks_passed += 1
        else:
            checks_failed += 1
            failures.append(f"{script_name} failed ({rc})")

    # Fallback Python pytest check if CTest did not already run python_bindings_pytest
    if "python_bindings_pytest" not in matched_tests:
        py_env = dict(os.environ)
        py_env["PYTHONDONTWRITEBYTECODE"] = "1"
        py_env["PYTHONPATH"] = str(src_dir / "bindings" / "python")
        py_env["LD_LIBRARY_PATH"] = f"{build_dir}:{py_env.get('LD_LIBRARY_PATH', '')}"
        py_env["MOONLAB_LIB_DIR"] = str(build_dir)
        rc_np, _ = run_cmd([sys.executable, "-B", "-c", "import numpy, pytest"], env=py_env)
        if rc_np == 0:
            rc_pt, _ = run_cmd([sys.executable, "-B", "-m", "pytest", "-q", "bindings/python/tests"], cwd=src_dir, env=py_env)
            if rc_pt == 0:
                checks_passed += 1
                details.append("python pytest=PASS")
            else:
                checks_failed += 1
                failures.append(f"python pytest failed ({rc_pt})")
        else:
            missing_toolchains.append("python:numpy/pytest")
            checks_skipped += 1

    # Honest Rust / JS toolchain checks (never fake PASS when absent)
    if shutil.which("cargo"):
        rust_env = dict(os.environ)
        rust_env["MOONLAB_LIB_DIR"] = str(build_dir)
        rust_env["LD_LIBRARY_PATH"] = f"{build_dir}:{rust_env.get('LD_LIBRARY_PATH', '')}"
        rc_rs, _ = run_cmd(["cargo", "test", "--manifest-path", str(src_dir / "bindings/rust/Cargo.toml"), "--", "--test-threads=1"], env=rust_env)
        if rc_rs == 0:
            checks_passed += 1
            details.append("cargo test=PASS")
        else:
            checks_failed += 1
            failures.append(f"cargo test failed ({rc_rs})")
    else:
        missing_toolchains.append("cargo")
        checks_skipped += 1

    if shutil.which("pnpm"):
        js_dir = src_dir / "bindings/javascript"
        js_ok = True
        if not (js_dir / "node_modules").exists():
            rc_inst, _ = run_cmd(["pnpm", "-C", str(js_dir), "install", "--frozen-lockfile", "--ignore-scripts"])
            if rc_inst != 0:
                checks_failed += 1
                failures.append(f"pnpm install failed ({rc_inst})")
                js_ok = False
        if js_ok:
            rc_js, _ = run_cmd(["pnpm", "-C", str(js_dir), "-r", "test"])
            if rc_js == 0:
                checks_passed += 1
                details.append("pnpm test=PASS")
            else:
                checks_failed += 1
                failures.append(f"pnpm test failed ({rc_js})")
    else:
        missing_toolchains.append("pnpm")
        checks_skipped += 1

if stream.get("benchmark_smokes") and checks_failed == 0:
    with tempfile.TemporaryDirectory(prefix="moonlab-bench-smoke-") as btmp:
        smoke_cmds = [
            [str(build_dir / "decoder_shootout"), "3", "20"],
            [str(build_dir / "bench_quantum_annealing"), "6", "20"],
            [str(build_dir / "surface_code_scale"), "--d", "3", "--shots", "100", "--verify"],
            [str(build_dir / "sv_random_bench"), str(Path(btmp) / "sv_random.json"), "--qubits", "6", "--depth", "4", "--shots", "32"],
            [str(build_dir / "bench_clifford")],
        ]
        for scmd in smoke_cmds:
            rc, _ = run_cmd(scmd, cwd=btmp, timeout=180)
            if rc == 0:
                checks_passed += 1
            else:
                checks_failed += 1
                failures.append(f"benchmark smoke {Path(scmd[0]).name} failed ({rc})")
        # Also py_compile benchmarks/**/*.py
        py_files = [
            pf for pf in sorted((src_dir / "benchmarks").rglob("*.py"))
            if not pf.name.startswith("._")
        ]
        for pf in py_files:
            try:
                py_compile.compile(str(pf), cfile=str(Path(btmp) / f"{pf.name}.pyc"), doraise=True)
            except py_compile.PyCompileError as exc:
                checks_failed += 1
                failures.append(f"py_compile {pf.name}: {exc.msg}")
                break
        else:
            checks_passed += 1
            details.append(f"compiled {len(py_files)} benchmark py files")

if stream["id"] == "surface-examples" and checks_failed == 0:
    with tempfile.TemporaryDirectory(prefix="moonlab-ex-py-") as etmp:
        py_files = [
            pf for pf in sorted((src_dir / "examples").rglob("*.py"))
            if not pf.name.startswith("._")
        ]
        for pf in py_files:
            try:
                py_compile.compile(str(pf), cfile=str(Path(etmp) / f"{pf.name}.pyc"), doraise=True)
            except py_compile.PyCompileError as exc:
                checks_failed += 1
                failures.append(f"py_compile {pf.name}: {exc.msg}")
                break
        else:
            checks_passed += 1
            details.append(f"compiled {len(py_files)} example py files")

if checks_failed > 0:
    status = "FAIL"
    value = "FAIL"
    detail = "; ".join(failures)
elif missing_toolchains:
    status = "MISSING_TOOLCHAIN"
    value = "FAIL"
    detail = (
        f"partial checks passed ({'; '.join(details)}), but missing toolchains prevent full certification: "
        + ", ".join(missing_toolchains)
    )
else:
    status = "PASS"
    value = "PASS"
    detail = "; ".join(details) if details else "all checks passed"

print("__MOONLAB_RESULT__:" + json.dumps({
    "status": status,
    "value": value,
    "checks_passed": checks_passed,
    "checks_failed": checks_failed,
    "checks_skipped": checks_skipped,
    "missing_toolchains": missing_toolchains,
    "detail": detail,
    "log": "\n".join(logs),
}))
'''


def _git_package_paths(repo_root: Path) -> list[str]:
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo_root),
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            ".",
            ":(exclude)scripts/icc_traces/**",
        ],
        check=True,
        stdout=subprocess.PIPE,
    )
    paths: list[str] = []
    for raw in proc.stdout.split(b"\0"):
        if not raw:
            continue
        rel = raw.decode("utf-8", "surrogateescape")
        first = rel.split("/", 1)[0]
        if first.startswith("build") or "/node_modules/" in f"/{rel}/":
            continue
        if (repo_root / rel).exists() or (repo_root / rel).is_symlink():
            paths.append(rel)
    return paths


def _ssh_base(remote_host: str) -> list[str]:
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        remote_host,
    ]


def _stage_remote_workspace(
    repo_root: Path,
    remote_host: str,
    remote_src: str,
) -> None:
    rel_paths = _git_package_paths(repo_root)
    null_manifest = b"\0".join(p.encode("utf-8", "surrogateescape") for p in rel_paths) + b"\0"

    tar_cmd = ["tar"]
    if platform.system() == "Darwin":
        tar_cmd.extend(["--no-mac-metadata", "--no-xattrs"])
    tar_cmd.extend(["-C", str(repo_root), "--null", "-T", "-", "-cf", "-"])
    tar_env = dict(os.environ)
    tar_env["COPYFILE_DISABLE"] = "1"

    tar_proc = subprocess.Popen(
        tar_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=tar_env,
    )
    ssh_cmd = [
        *_ssh_base(remote_host),
        f"mkdir -p {shlex.quote(remote_src)} && tar -xf - -C {shlex.quote(remote_src)}",
    ]
    ssh_proc = subprocess.Popen(
        ssh_cmd,
        stdin=tar_proc.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert tar_proc.stdin is not None
    assert tar_proc.stdout is not None
    tar_proc.stdout.close()
    tar_proc.stdin.write(null_manifest)
    tar_proc.stdin.close()

    ssh_out, ssh_err = ssh_proc.communicate(timeout=300)
    tar_rc = tar_proc.wait(timeout=60)
    tar_err = tar_proc.stderr.read().decode("utf-8", "replace") if tar_proc.stderr else ""
    if tar_rc != 0:
        raise RuntimeError(f"local tar packaging failed ({tar_rc}): {tar_err}")
    if ssh_proc.returncode != 0:
        raise RuntimeError(
            f"remote workspace staging failed ({ssh_proc.returncode}): "
            f"{ssh_err.decode('utf-8', 'replace')} {ssh_out.decode('utf-8', 'replace')}"
        )


def _configure_remote_build(
    remote_host: str,
    remote_src: str,
    remote_build: str,
    selected_specs: list[StreamSpec],
    cuda: bool,
    c_compiler: str = "",
    cxx_compiler: str = "",
    werror: bool = True,
) -> tuple[bool, str]:
    flags = [
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=RelWithDebInfo",
        "-DQSIM_BUILD_SHARED=ON",
        "-DQSIM_BUILD_TESTS=ON",
        "-DQSIM_ENABLE_OPENMP=ON",
        "-DQSIM_ENABLE_LTO=OFF",
        f"-DQSIM_WERROR={'ON' if werror else 'OFF'}",
    ]
    if c_compiler:
        flags.append(f"-DCMAKE_C_COMPILER={c_compiler}")
    if cxx_compiler:
        flags.append(f"-DCMAKE_CXX_COMPILER={cxx_compiler}")
    merged_extra: list[str] = []
    seen_flags: set[str] = set()
    for spec in selected_specs:
        for flag in spec.cmake_flags:
            if flag not in seen_flags:
                seen_flags.add(flag)
                merged_extra.append(flag)
    flags.extend(merged_extra)
    if cuda:
        flags.append("-DQSIM_ENABLE_CUDA=ON")

    remote_script = (
        "import json, subprocess, sys\n"
        "p = json.loads(sys.stdin.read())\n"
        "cmd = ['cmake', '-S', p['src'], '-B', p['build'], *p['flags']]\n"
        "proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)\n"
        "print(proc.stdout)\n"
        "raise SystemExit(proc.returncode)\n"
    )
    proc = subprocess.run(
        [
            *_ssh_base(remote_host),
            f"python3 -B -c {shlex.quote(remote_script)}",
        ],
        input=json.dumps({"src": remote_src, "build": remote_build, "flags": flags}),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=300,
    )
    return proc.returncode == 0, proc.stdout


def _run_remote_stream(
    remote_host: str,
    remote_src: str,
    remote_build: str,
    spec: StreamSpec,
    full: bool,
    cuda: bool,
) -> dict[str, Any]:
    payload = {
        "src_dir": remote_src,
        "build_dir": remote_build,
        "full": full,
        "cuda": cuda,
        "stream": {
            "id": spec.id,
            "ctest_regex": spec.ctest_regex,
            "ctest_full_regex": spec.ctest_full_regex,
            "ctest_labels": list(spec.ctest_labels),
            "ctest_exclude_labels": list(spec.ctest_exclude_labels),
            "extra_build_targets": list(spec.extra_build_targets),
            "needs_loopback": spec.needs_loopback,
            "needs_mpi": spec.needs_mpi,
            "benchmark_smokes": spec.benchmark_smokes,
        },
    }
    # Quote the inline Python script for the remote SSH shell; stdin carries JSON payload cleanly.
    proc = subprocess.run(
        [*_ssh_base(remote_host), f"python3 -B -c {shlex.quote(REMOTE_STREAM_WORKER)}"],
        input=json.dumps(payload),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=1200,
    )
    marker = "__MOONLAB_RESULT__:"
    parsed: dict[str, Any] | None = None
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            parsed = json.loads(line[len(marker):])
            break
    if parsed is None:
        return {
            "status": "FAIL",
            "value": "FAIL",
            "checks_passed": 0,
            "checks_failed": 1,
            "checks_skipped": 0,
            "missing_toolchains": [],
            "detail": f"remote runner exited {proc.returncode} without result payload",
            "log": proc.stdout,
        }
    return parsed


def _cleanup_remote_dir(remote_host: str, remote_root: str) -> None:
    if not remote_root.startswith("/tmp/moonlab-readiness-"):
        return
    cleanup_code = "import shutil, sys; shutil.rmtree(sys.argv[1], ignore_errors=True)"
    subprocess.run(
        [
            *_ssh_base(remote_host),
            f"python3 -B -c {shlex.quote(cleanup_code)} {shlex.quote(remote_root)}",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
    )


def run_live_remote(
    specs: list[StreamSpec],
    repo_root: Path,
    remote_host: str,
    output_dir: Path,
    full: bool,
    cuda: bool,
    keep_remote: bool,
    c_compiler: str = "",
    cxx_compiler: str = "",
    werror: bool = True,
) -> int:
    start_identity = run_source_identity(repo_root)
    run_id = (
        dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        + f"-{start_identity['source_fingerprint'][:8]}-{os.getpid()}"
    )
    remote_root = f"/tmp/moonlab-readiness-{run_id}"
    remote_src = f"{remote_root}/src"
    remote_build = f"{remote_root}/build"
    log_dir = DEFAULT_LOG_ROOT / run_id
    log_dir.mkdir(parents=True, exist_ok=True)

    overall_rc = 0
    try:
        print(f"Staging clean worktree snapshot to {remote_host}:{remote_src} ...")
        _stage_remote_workspace(repo_root, remote_host, remote_src)

        print(f"Configuring CMake once on {remote_host}:{remote_build} ...")
        cfg_ok, cfg_out = _configure_remote_build(
            remote_host,
            remote_src,
            remote_build,
            specs,
            cuda,
            c_compiler=c_compiler,
            cxx_compiler=cxx_compiler,
            werror=werror,
        )
        cfg_log = log_dir / "cmake_configure.log"
        cfg_log.write_text(cfg_out, encoding="utf-8")
        if not cfg_ok:
            cfg_sha = hashlib.sha256(cfg_log.read_bytes()).hexdigest()
            for spec in specs:
                rec = {
                    "kind": "moonlab_stream_readiness",
                    "name": f"stream_readiness_{spec.id.replace('-', '_')}",
                    "stream_id": spec.id,
                    "path_prefixes": list(spec.path_prefixes),
                    "mode": "remote_live",
                    "dry_run": False,
                    "status": "FAIL",
                    "value": "FAIL",
                    "execution_host": remote_host,
                    "target_host": remote_host,
                    "checks_planned": planned_commands_for_stream(
                        spec,
                        remote_host,
                        full,
                        cuda,
                        werror=werror,
                        c_compiler=c_compiler,
                        cxx_compiler=cxx_compiler,
                    ),
                    "checks_passed": 0,
                    "checks_failed": 1,
                    "checks_skipped": 0,
                    "detail": f"remote CMake configure failed; see {cfg_log}",
                    "git_head": start_identity["git_head"],
                    "git_tree": start_identity["git_tree"],
                    "dirty": bool(start_identity["dirty"]),
                    "source_fingerprint": start_identity["source_fingerprint"],
                    "captured_at": start_identity["captured_at"],
                    "generated_at": utc_now(),
                    "artifact_path": cfg_log.relative_to(repo_root).as_posix(),
                    "artifact_sha256": cfg_sha,
                }
                write_stream_jsonl(output_dir, spec.id, rec)
            print(f"[FAIL] CMake configure failed on {remote_host}; log: {cfg_log}", file=sys.stderr)
            return 1

        for spec in specs:
            print(f"Running live readiness stream '{spec.id}' on {remote_host} ...")
            res = _run_remote_stream(remote_host, remote_src, remote_build, spec, full, cuda)
            end_identity = run_source_identity(repo_root)
            if end_identity["source_fingerprint"] != start_identity["source_fingerprint"]:
                res["status"] = "FAIL"
                res["value"] = "FAIL"
                res["checks_failed"] = int(res.get("checks_failed", 0)) + 1
                prev_detail = str(res.get("detail", "")).strip()
                mut_msg = (
                    f"source_fingerprint mutated mid-run "
                    f"({start_identity['source_fingerprint'][:12]} -> "
                    f"{end_identity['source_fingerprint'][:12]})"
                )
                res["detail"] = f"{mut_msg}; prior_detail={prev_detail}" if prev_detail else mut_msg

            log_path = log_dir / f"{spec.id}.log"
            log_path.write_text(res.get("log", ""), encoding="utf-8")
            log_sha = hashlib.sha256(log_path.read_bytes()).hexdigest()

            rec = {
                "kind": "moonlab_stream_readiness",
                "name": f"stream_readiness_{spec.id.replace('-', '_')}",
                "stream_id": spec.id,
                "path_prefixes": list(spec.path_prefixes),
                "mode": "remote_live",
                "dry_run": False,
                "status": res["status"],
                "value": res["value"],
                "execution_host": remote_host,
                "target_host": remote_host,
                "checks_planned": planned_commands_for_stream(
                    spec,
                    remote_host,
                    full,
                    cuda,
                    werror=werror,
                    c_compiler=c_compiler,
                    cxx_compiler=cxx_compiler,
                ),
                "checks_passed": int(res.get("checks_passed", 0)),
                "checks_failed": int(res.get("checks_failed", 0)),
                "checks_skipped": int(res.get("checks_skipped", 0)),
                "detail": res["detail"],
                "git_head": start_identity["git_head"],
                "git_tree": start_identity["git_tree"],
                "dirty": bool(start_identity["dirty"]),
                "source_fingerprint": start_identity["source_fingerprint"],
                "captured_at": start_identity["captured_at"],
                "generated_at": utc_now(),
                "artifact_path": log_path.relative_to(repo_root).as_posix(),
                "artifact_sha256": log_sha,
            }
            if res.get("missing_toolchains"):
                rec["missing_toolchains"] = res["missing_toolchains"]
            write_stream_jsonl(output_dir, spec.id, rec)
            print(f"[{rec['status']}] {spec.id} -> {rec['detail']}")
            if rec["value"] != "PASS":
                overall_rc = 1
    finally:
        if keep_remote:
            print(f"Keeping remote workspace at {remote_host}:{remote_root}")
        else:
            _cleanup_remote_dir(remote_host, remote_root)
    return overall_rc


def run_live_local_linux(
    specs: list[StreamSpec],
    repo_root: Path,
    build_dir: Path,
    output_dir: Path,
    full: bool,
    cuda: bool,
    c_compiler: str = "",
    cxx_compiler: str = "",
    werror: bool = True,
) -> int:
    start_identity = run_source_identity(repo_root)
    flags = [
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=RelWithDebInfo",
        "-DQSIM_BUILD_SHARED=ON",
        "-DQSIM_BUILD_TESTS=ON",
        "-DQSIM_ENABLE_OPENMP=ON",
        "-DQSIM_ENABLE_LTO=OFF",
        f"-DQSIM_WERROR={'ON' if werror else 'OFF'}",
    ]
    if c_compiler:
        flags.append(f"-DCMAKE_C_COMPILER={c_compiler}")
    if cxx_compiler:
        flags.append(f"-DCMAKE_CXX_COMPILER={cxx_compiler}")
    seen_flags: set[str] = set()
    for spec in specs:
        for flag in spec.cmake_flags:
            if flag not in seen_flags:
                seen_flags.add(flag)
                flags.append(flag)
    if cuda:
        flags.append("-DQSIM_ENABLE_CUDA=ON")

    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_dir = DEFAULT_LOG_ROOT / f"local-{run_id}"
    log_dir.mkdir(parents=True, exist_ok=True)

    cfg = subprocess.run(
        ["cmake", "-S", str(repo_root), "-B", str(build_dir), *flags],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    (log_dir / "cmake_configure.log").write_text(cfg.stdout, encoding="utf-8")
    if cfg.returncode != 0:
        print(f"[FAIL] local CMake configure failed ({cfg.returncode})", file=sys.stderr)
        return 1

    rc_total = 0
    host_name = platform.node() or "local"
    for spec in specs:
        payload = {
            "src_dir": str(repo_root),
            "build_dir": str(build_dir),
            "full": full,
            "cuda": cuda,
            "stream": {
                "id": spec.id,
                "ctest_regex": spec.ctest_regex,
                "ctest_full_regex": spec.ctest_full_regex,
                "ctest_labels": list(spec.ctest_labels),
                "ctest_exclude_labels": list(spec.ctest_exclude_labels),
                "extra_build_targets": list(spec.extra_build_targets),
                "needs_loopback": spec.needs_loopback,
                "needs_mpi": spec.needs_mpi,
                "benchmark_smokes": spec.benchmark_smokes,
            },
        }
        proc = subprocess.run(
            [sys.executable, "-B", "-c", REMOTE_STREAM_WORKER],
            input=json.dumps(payload),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        marker = "__MOONLAB_RESULT__:"
        res: dict[str, Any] | None = None
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(marker):
                res = json.loads(line[len(marker):])
                break
        if res is None:
            res = {
                "status": "FAIL",
                "value": "FAIL",
                "checks_passed": 0,
                "checks_failed": 1,
                "checks_skipped": 0,
                "detail": f"local runner exited {proc.returncode}",
                "log": proc.stdout,
            }
        end_identity = run_source_identity(repo_root)
        if end_identity["source_fingerprint"] != start_identity["source_fingerprint"]:
            res["status"] = "FAIL"
            res["value"] = "FAIL"
            res["detail"] = "source_fingerprint mutated mid-run"
        log_path = log_dir / f"{spec.id}.log"
        log_path.write_text(res.get("log", ""), encoding="utf-8")
        log_sha = hashlib.sha256(log_path.read_bytes()).hexdigest()
        rec = {
            "kind": "moonlab_stream_readiness",
            "name": f"stream_readiness_{spec.id.replace('-', '_')}",
            "stream_id": spec.id,
            "path_prefixes": list(spec.path_prefixes),
            "mode": "live",
            "dry_run": False,
            "status": res["status"],
            "value": res["value"],
            "execution_host": host_name,
            "target_host": host_name,
            "checks_planned": planned_commands_for_stream(
                spec,
                host_name,
                full,
                cuda,
                werror=werror,
                c_compiler=c_compiler,
                cxx_compiler=cxx_compiler,
            ),
            "checks_passed": int(res.get("checks_passed", 0)),
            "checks_failed": int(res.get("checks_failed", 0)),
            "checks_skipped": int(res.get("checks_skipped", 0)),
            "detail": res["detail"],
            "git_head": start_identity["git_head"],
            "git_tree": start_identity["git_tree"],
            "dirty": bool(start_identity["dirty"]),
            "source_fingerprint": start_identity["source_fingerprint"],
            "captured_at": start_identity["captured_at"],
            "generated_at": utc_now(),
            "artifact_path": log_path.relative_to(repo_root).as_posix(),
            "artifact_sha256": log_sha,
        }
        write_stream_jsonl(output_dir, spec.id, rec)
        print(f"[{rec['status']}] {spec.id} -> {rec['detail']}")
        if rec["value"] != "PASS":
            rc_total = 1
    return rc_total


def parse_stream_selection(raw_values: list[str] | None) -> list[StreamSpec]:
    if not raw_values:
        return list(STREAM_SPECS)
    selected: list[StreamSpec] = []
    seen: set[str] = set()
    for item in raw_values:
        for part in item.split(","):
            sid = part.strip()
            if not sid:
                continue
            if sid not in STREAMS_BY_ID:
                valid = ", ".join(STREAM_IDS)
                raise SystemExit(f"Unknown stream id {sid!r}. Valid streams: {valid}")
            if sid not in seen:
                seen.add(sid)
                selected.append(STREAMS_BY_ID[sid])
    if not selected:
        raise SystemExit("No valid --stream IDs selected.")
    return selected


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Moonlab 12 release stream readiness runner"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate surface files, scripts, and metadata without heavy builds (default).",
    )
    mode_group.add_argument(
        "--live",
        action="store_true",
        help="Execute real CMake/CTest/smoke checks (requires --remote <host> on macOS/Atlas).",
    )
    parser.add_argument(
        "--remote",
        default="",
        help="SSH host for isolated remote --live execution (e.g. old-donkey).",
    )
    parser.add_argument(
        "--stream",
        action="append",
        help="Stream id to run (repeatable or comma-separated). Defaults to all 12 streams.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Include long/memory-heavy CTest cases in live mode.",
    )
    parser.add_argument(
        "--cuda",
        action="store_true",
        help="Enable -DQSIM_ENABLE_CUDA=ON during live CMake configure.",
    )
    parser.add_argument(
        "--keep-remote",
        action="store_true",
        help="Keep remote /tmp/moonlab-readiness-<run_id> directory after completion.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for emitted moonlab_stream_*.jsonl records.",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        default=None,
        help="Build directory for non-remote Linux --live execution.",
    )
    parser.add_argument(
        "--c-compiler",
        default="",
        help="Optional CMAKE_C_COMPILER for remote --live configure (e.g. /usr/bin/clang-21).",
    )
    parser.add_argument(
        "--cxx-compiler",
        default="",
        help="Optional CMAKE_CXX_COMPILER for remote --live configure (e.g. /usr/bin/clang++-21).",
    )
    parser.add_argument(
        "--no-werror",
        action="store_true",
        help="Pass -DQSIM_WERROR=OFF during live CMake configure (default is ON).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    specs = parse_stream_selection(args.stream)
    is_live = bool(args.live)

    if not is_live:
        output_dir = (args.output_dir or DEFAULT_DRY_RUN_OUT).resolve()
        identity = run_source_identity(REPO_ROOT)
        rc = 0
        for spec in specs:
            _rec, stream_rc = run_dry_stream(
                spec=spec,
                repo_root=REPO_ROOT,
                identity=identity,
                output_dir=output_dir,
                remote_host=args.remote,
                full=args.full,
                cuda=args.cuda,
            )
            if stream_rc != 0:
                rc = 1
        return rc

    # Live mode safety gate: refuse heavy local CMake/CTest builds on macOS/Atlas!
    if platform.system() == "Darwin" and not args.remote:
        print(
            "Refusing heavy --live CMake/CTest execution locally on Darwin/Atlas. "
            "Pass --remote old-donkey (or use --dry-run).",
            file=sys.stderr,
        )
        return 2

    output_dir = (args.output_dir or DEFAULT_LIVE_OUT).resolve()
    if args.remote:
        return run_live_remote(
            specs=specs,
            repo_root=REPO_ROOT,
            remote_host=args.remote,
            output_dir=output_dir,
            full=args.full,
            cuda=args.cuda,
            keep_remote=args.keep_remote,
            c_compiler=args.c_compiler,
            cxx_compiler=args.cxx_compiler,
            werror=not args.no_werror,
        )

    build_dir = (args.build_dir or (REPO_ROOT / "build-readiness" / "live")).resolve()
    return run_live_local_linux(
        specs=specs,
        repo_root=REPO_ROOT,
        build_dir=build_dir,
        output_dir=output_dir,
        full=args.full,
        cuda=args.cuda,
        c_compiler=args.c_compiler,
        cxx_compiler=args.cxx_compiler,
        werror=not args.no_werror,
    )


if __name__ == "__main__":
    raise SystemExit(main())
