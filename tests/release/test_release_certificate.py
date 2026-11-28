#!/usr/bin/env python3
"""Adversarial tests for the Moonlab release-certificate trust boundary."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from validate_release_certificate import (  # noqa: E402
    EXPECTED_EVENTS,
    PORTABILITY_ARTIFACT_FILES,
    RELEASE_ARTIFACT_SPECS,
    release_artifact_specs,
    REQUIRED_HOSTED_RAW_JOBS,
    REQUIRED_RELEASE_ARTIFACT_KINDS,
    REQUIRED_RUNTIME_KINDS,
    CertificateError,
    _verdict,
    _tag_release_evidence_binding,
    source_identity,
    produce_certificate,
    validate_certificate,
)

# The differential lane records structured counter objects as its ``value`` --
# this mirrors what scripts/run_cross_diff.sh actually writes to
# scripts/icc_traces/moonlab_differential.jsonl, so the fixture exercises the
# real record shape instead of string-only values.
STRUCTURED_DIFFERENTIAL_VALUES = {
    "cross_backend_differential": {
        "checks": 65, "failed": 0, "quarantined": 0, "skipped": 0, "cases": 50,
        "backends": {"dense": 50, "tn_mps": 50, "clifford": 15, "gpu": 0},
    },
    "reference_oracle_agreement": {
        "checks": 330, "failed": 0, "quarantined": 0, "skipped": 0, "cases": 50,
    },
    "cross_binding_python": {"cases": 50, "failed": 0, "reason": "ok"},
    "cross_binding_rust": {"cases": 50, "failed": 0, "reason": "ok"},
    "cross_binding_js": {"cases": 50, "failed": 0, "reason": "ok"},
    "moonlab_differential": {
        "profile": "quick", "bindings_exercised": 3, "bindings_skipped": 0, "corpus_cases": 50,
    },
    "corpus_artifacts_validated": {
        "artifacts": ["corpus.txt", "corpus.json"], "cases": 50, "snippet": "corpus ok",
    },
}


def _run(repo: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *arguments],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout.strip()


def _binding(path: Path, root: Path) -> dict:
    data = path.read_bytes()
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(data).hexdigest(),
        "size_bytes": len(data),
    }


class CertificateFixture:
    def __init__(self, version: str = "1.2.1") -> None:
        self.version = version
        self.temporary = tempfile.TemporaryDirectory()
        self.repo = Path(self.temporary.name) / "repo"
        self.repo.mkdir()
        _run(self.repo, "init", "-q")
        _run(self.repo, "config", "user.email", "release-test@example.invalid")
        _run(self.repo, "config", "user.name", "Release Test")
        (self.repo / "README.md").write_text("Moonlab release fixture\n", encoding="utf-8")
        (self.repo / "VERSION.txt").write_text(version + "\n", encoding="ascii")
        _run(self.repo, "add", "README.md", "VERSION.txt")
        _run(self.repo, "commit", "-q", "-m", "fixture")
        candidate_head = _run(self.repo, "rev-parse", "HEAD")
        _run(
            self.repo,
            "tag",
            "-a",
            f"v{self.version}",
            "-m",
            f"Moonlab v{self.version}\n\nMoonlab-Release-Candidate-Run: 12345\n"
            f"Moonlab-Release-Candidate-Head: {candidate_head}\n"
            f"Moonlab-Release-Evidence-Branch: release-evidence/v{self.version}\n"
            f"Moonlab-Release-Evidence-Commit: {'e' * 40}\n"
            f"Moonlab-Release-Certificate-SHA256: {'f' * 64}",
        )
        self.evidence_root = self.repo / "scripts/icc_traces/release-certificate"
        self.evidence_root.mkdir(parents=True)
        self.certificate_path = self.evidence_root / "certificate.json"
        self.source = source_identity(self.repo)
        self.icc_index = self.evidence_root / "icc-index.json"
        icc_files = []
        for filename in ("README.md", "VERSION.txt"):
            data = (self.repo / filename).read_bytes()
            icc_files.append({
                "path": filename,
                "size_bytes": len(data),
                "sha1": hashlib.sha1(data).hexdigest(),
                "skipped": None,
                "temporal_class": "source",
            })
        fingerprint_rows = [
            {key: item.get(key) for key in ("path", "size_bytes", "sha1", "skipped")}
            for item in icc_files
        ]
        icc_fingerprint = hashlib.sha256(
            json.dumps(fingerprint_rows, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.icc_index.write_text(
            json.dumps(
                {
                    "source_fingerprint": icc_fingerprint,
                    "git_head_sha": self.source["git_head"],
                    "files": icc_files,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        self.icc_drift = self.evidence_root / "icc-source-drift.json"
        self.icc_drift.write_text(
            json.dumps({
                "ok": True,
                "repo": "moonlab",
                "index": str(self.icc_index),
                "stale": False,
                "staleness": {
                    "index_git_sha": self.source["git_head"],
                    "current_git_sha": self.source["git_head"],
                    "git_sha_stale": False,
                    "index_source_fingerprint": "e" * 64,
                    "current_source_fingerprint": "e" * 64,
                    "source_fingerprint_stale": False,
                    "is_stale": False,
                },
                "summary": {
                    "changed_file_count": 0,
                    "added_file_count": 0,
                    "modified_file_count": 0,
                    "deleted_file_count": 0,
                },
            }, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        self.aggregate_path, bundles = self._portability()
        runtime = [self._runtime_entry(kind) for kind in sorted(REQUIRED_RUNTIME_KINDS)]
        mpi = next(item for item in runtime if item["kind"] == "mpi")
        mpi_hash = mpi["artifacts"][0]["file"]["sha256"]
        mpi["assertions"] = {
            "expected_event_count": 1,
            "expected_event_names": ["mpi_sharded_gpu_works"],
            "exact_n": 33,
            "routine_n": 12,
            "ranks": 4,
            "hosts": 2,
            "slots": "2+2",
            "gpu_endpoints": 2,
            "halo_swaps": 1,
            "local_qubits": 31,
            "executable_sha256": mpi_hash,
            "rank_local_executable_sha256": [mpi_hash] * 4,
        }
        hosted_run = self.evidence_root / "github-run.json"
        hosted_run.write_text(json.dumps({
            "databaseId": 12345,
            "url": "https://github.com/tsotchke/moonlab/actions/runs/12345",
            "headSha": self.source["git_head"],
            "conclusion": "success",
            "event": "workflow_dispatch",
            "workflowName": "Release",
            "jobs": [
                {"name": name, "conclusion": "success"}
                for name in sorted(REQUIRED_HOSTED_RAW_JOBS)
            ],
        }, sort_keys=True) + "\n", encoding="utf-8")
        self.document = {
            "schema": "moonlab.release_certificate.v1",
            "version": self.version,
            "generated_at": "2026-07-19T01:00:00Z",
            "source": self.source,
            "icc": {
                "index": _binding(self.icc_index, self.evidence_root),
                "source_drift": _binding(self.icc_drift, self.evidence_root),
            },
            "portability": {
                "aggregate": _binding(self.aggregate_path, self.evidence_root),
                "bundles": bundles,
            },
            "runtime_evidence": runtime,
            "release_artifacts": self._release_artifacts(),
            "mesh": self._mesh(),
            "hosted_ci": {"run": _binding(hosted_run, self.evidence_root)},
            "tag": {
                "name": f"v{self.version}",
                "annotated": True,
                "target": self.source["git_head"],
                "candidate_run_id": 12345,
                "candidate_head": self.source["git_head"],
            },
        }
        self.write()
        certificate_sha256 = hashlib.sha256(self.certificate_path.read_bytes()).hexdigest()
        _run(
            self.repo,
            "tag",
            "-a",
            "-f",
            f"v{self.version}",
            "-m",
            f"Moonlab v{self.version}\n\nMoonlab-Release-Candidate-Run: 12345\n"
            f"Moonlab-Release-Candidate-Head: {candidate_head}\n"
            f"Moonlab-Release-Evidence-Branch: release-evidence/v{self.version}\n"
            f"Moonlab-Release-Evidence-Commit: {'e' * 40}\n"
            f"Moonlab-Release-Certificate-SHA256: {certificate_sha256}",
        )

    def close(self) -> None:
        self.temporary.cleanup()

    def write(self) -> None:
        self.certificate_path.write_text(
            json.dumps(self.document, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        certificate_sha256 = hashlib.sha256(self.certificate_path.read_bytes()).hexdigest()
        message = _run(self.repo, "for-each-ref", "--format=%(contents)", "refs/tags/v1.2.1")
        message = re.sub(
            r"(?m)^Moonlab-Release-Certificate-SHA256: [0-9a-f]{64}$",
            f"Moonlab-Release-Certificate-SHA256: {certificate_sha256}",
            message,
        )
        _run(self.repo, "tag", "-a", "-f", f"v{self.version}", "-m", message)

    def rebind(self, binding: dict, path: Path) -> None:
        binding.clear()
        binding.update(_binding(path, self.evidence_root))

    def records(self, entry: dict) -> list[dict]:
        path = self.evidence_root / entry["manifest"]["path"]
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def rewrite_records(self, entry: dict, records: list[dict]) -> None:
        path = self.evidence_root / entry["manifest"]["path"]
        path.write_text(
            "\n".join(
                json.dumps(record, sort_keys=True, separators=(",", ":")) for record in records
            )
            + "\n",
            encoding="utf-8",
        )
        self.rebind(entry["manifest"], path)

    def entry(self, kind: str) -> dict:
        return next(item for item in self.document["runtime_evidence"] if item["kind"] == kind)

    def hosted_bundle_entries(
        self, profile_id: str, extra: tuple = ()
    ) -> list[tuple[tarfile.TarInfo, bytes | None]]:
        """Members exactly as `tar -czf ... -C <lane dir> .` writes them in CI."""
        directory = tarfile.TarInfo(".")
        directory.type = tarfile.DIRTYPE
        directory.mode = 0o755
        directory.mtime = 0
        entries: list[tuple[tarfile.TarInfo, bytes | None]] = [(directory, None)]
        for name, data in sorted(self.bundle_members[profile_id].items()):
            info = tarfile.TarInfo(f"./{name}")
            info.size = len(data)
            info.mtime = 0
            entries.append((info, data))
        return entries + list(extra)

    def write_bundle(
        self, profile_id: str, entries: list[tuple[tarfile.TarInfo, bytes | None]]
    ) -> None:
        path = self.bundle_paths[profile_id]
        with tarfile.open(path, "w:gz") as archive:
            for info, data in entries:
                if data is None:
                    archive.addfile(info)
                else:
                    archive.addfile(info, io.BytesIO(data))
        bundle = next(
            item
            for item in self.document["portability"]["bundles"]
            if item["profile_id"] == profile_id
        )
        self.rebind(bundle["file"], path)

    def _portability(self) -> tuple[Path, list[dict]]:
        profiles = json.loads(
            (ROOT / "release/linux_portability_profiles.v1.json").read_text(encoding="utf-8")
        )["profiles"]
        lanes: list[dict] = []
        bundles: list[dict] = []
        self.bundle_members: dict[str, dict[str, bytes]] = {}
        self.bundle_paths: dict[str, Path] = {}
        for index, profile in enumerate(profiles):
            members = {
                filename: f"{profile['id']}:{name}\n".encode()
                for name, filename in PORTABILITY_ARTIFACT_FILES.items()
            }
            lane = {
                "schema": "moonlab.linux_portability.lane.v1",
                "profile": {key: profile[key] for key in ("id", "distribution", "release", "architecture")},
                "image": {"reference": profile["image"], "digest": "sha256:" + f"{index + 1:064x}"},
                "source": self.source,
                "status": "PASS",
                "tests": {"total": 2, "passed": 2, "failed": 0, "skipped": 0},
                "checks": {name: True for name in (
                    "configure", "build", "focused_correctness", "abi", "health", "install",
                    "package", "cmake_consumer", "pkg_config_consumer",
                )},
                "artifacts": [
                    {
                        "name": name,
                        "sha256": hashlib.sha256(members[filename]).hexdigest(),
                        "size_bytes": len(members[filename]),
                    }
                    for name, filename in sorted(PORTABILITY_ARTIFACT_FILES.items())
                ],
            }
            lanes.append(lane)
            members["test-results.xml"] = (
                b'<testsuite tests="2" failures="0" skipped="0">'
                b'<testcase name="health_tests"/><testcase name="abi_moonlab_export"/></testsuite>\n'
            )
            manifest_name = f"lane-{profile['id']}.json"
            members[manifest_name] = (
                json.dumps(lane, sort_keys=True, separators=(",", ":")) + "\n"
            ).encode()
            bundle_path = self.evidence_root / f"bundle-{profile['id']}.tar.gz"
            with tarfile.open(bundle_path, "w:gz") as archive:
                for name, data in sorted(members.items()):
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    info.mtime = 0
                    archive.addfile(info, io.BytesIO(data))
            self.bundle_members[profile["id"]] = members
            self.bundle_paths[profile["id"]] = bundle_path
            bundles.append({"profile_id": profile["id"], "file": _binding(bundle_path, self.evidence_root)})
        aggregate = {
            "schema": "moonlab.linux_portability.aggregate.v1",
            "status": "PASS",
            "profile_set_sha256": "e" * 64,
            "profile_count": 10,
            "profiles_passed": 10,
            "failed": 0,
            "skipped": 0,
            "source_identical": True,
            "image_digests_resolved": True,
            "install_consumers_passed": True,
            "native_cuda_mpi_separate": True,
            "source": self.source,
            "lanes": lanes,
        }
        path = self.evidence_root / "portability-aggregate.json"
        path.write_text(json.dumps(aggregate, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
        return path, bundles

    def _runtime_entry(self, kind: str) -> dict:
        artifact = self.evidence_root / f"{kind}.artifact"
        artifact.write_bytes(f"{kind} artifact\n".encode())
        artifact_binding = _binding(artifact, self.evidence_root)
        manifest = self.evidence_root / f"{kind}.jsonl"
        records = []
        for name in sorted(EXPECTED_EVENTS[kind]):
            record = {
                    "kind": kind,
                    "name": name,
                    "value": "PASS",
                    **self.source,
                    "artifact_sha256": artifact_binding["sha256"],
                }
            if kind == "differential":
                record["status"] = "PASS"
                record["value"] = STRUCTURED_DIFFERENTIAL_VALUES[name]
            if kind == "mpi":
                record.update({
                    "n": 33,
                    "routine_n": 12,
                    "ranks": 4,
                    "hosts": 2,
                    "host_slots_2x2": 1,
                    "gpu_endpoints": 2,
                    "halo_swaps": 1,
                    "local_qubits": 31,
                    "executable_sha256": artifact_binding["sha256"],
                    "rank_hash_count": 4,
                    "rank_hash_host_count": 2,
                    "rank_local_executable_sha256": [artifact_binding["sha256"]] * 4,
                })
            if kind == "mesh":
                record.update({
                    "source_snapshot_sha256": artifact_binding["sha256"],
                    "expected_target_count": 5,
                    "target_count": 5,
                    "targets": [
                        {
                            "target": target,
                            "status": "PASS",
                            "log": f"{target}.log",
                            "log_sha256": artifact_binding["sha256"],
                        }
                        for target in ("atlas", "enki", "xavier", "cosbox", "old-donkey")
                    ],
                })
            records.append(json.dumps(record, sort_keys=True, separators=(",", ":")))
        manifest.write_text("\n".join(records) + "\n", encoding="utf-8")
        return {
            "kind": kind,
            "status": "PASS",
            "source": self.source,
            "manifest": _binding(manifest, self.evidence_root),
            "artifacts": [{"name": f"{kind}_artifact", "file": artifact_binding}],
            "assertions": {
                "expected_event_count": len(EXPECTED_EVENTS[kind]),
                "expected_event_names": sorted(EXPECTED_EVENTS[kind]),
            },
        }

    def _release_artifacts(self) -> list[dict]:
        artifacts = []
        for kind in sorted(REQUIRED_RELEASE_ARTIFACT_KINDS):
            platform, package, pattern = release_artifact_specs(self.version)[kind]
            examples = {
                "wheel-linux-x64-manylinux": f"moonlab-{self.version}-py3-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
                "wheel-linux-x64-musllinux": f"moonlab-{self.version}-py3-none-musllinux_1_2_x86_64.whl",
                "wheel-linux-arm64-manylinux": f"moonlab-{self.version}-py3-none-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl",
                "wheel-linux-arm64-musllinux": f"moonlab-{self.version}-py3-none-musllinux_1_2_aarch64.whl",
                "wheel-macos-arm64": f"moonlab-{self.version}-py3-none-macosx_11_0_arm64.whl",
                "wheel-macos-x64": f"moonlab-{self.version}-py3-none-macosx_10_15_x86_64.whl",
                "wheel-windows-x64": f"moonlab-{self.version}-py3-none-win_amd64.whl",
                "wheel-windows-arm64": f"moonlab-{self.version}-py3-none-win_arm64.whl",
            }
            filename = examples.get(kind)
            if filename is None:
                literal = pattern.pattern.removeprefix("^").removesuffix("$")
                filename = literal.replace(r"\.", ".")
            path = self.evidence_root / filename
            path.write_bytes(f"release {kind}\n".encode())
            artifacts.append({
                "kind": kind,
                "platform": platform,
                "package": package,
                "version": self.version,
                "file": _binding(path, self.evidence_root),
            })
        return artifacts

    def _mesh(self) -> dict:
        entry = self._runtime_entry("mesh")
        return {
            "status": "PASS",
            "source": entry["source"],
            "manifest": entry["manifest"],
            "artifacts": entry["artifacts"],
            "nodes_total": 5,
            "nodes_passed": 5,
            "node_ids": ["atlas", "enki", "xavier", "cosbox", "old-donkey"],
        }


class ReleaseCertificateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fixture = CertificateFixture()

    def tearDown(self) -> None:
        self.fixture.close()

    def validate(self) -> dict:
        return validate_certificate(
            self.fixture.certificate_path,
            self.fixture.repo,
            self.fixture.icc_index,
        )

    def assert_rejected(self, contains: str) -> None:
        self.fixture.write()
        with self.assertRaisesRegex(CertificateError, contains):
            self.validate()

    def test_complete_certificate_passes(self) -> None:
        document = self.validate()
        self.assertEqual(document["version"], "1.2.1")

    def test_v140_certificate_binds_version_artifacts_and_annotated_tag(self) -> None:
        fixture = CertificateFixture("1.4.0")
        self.addCleanup(fixture.close)
        result = validate_certificate(fixture.certificate_path, fixture.repo, fixture.icc_index)
        self.assertEqual(result["tag"]["name"], "v1.4.0")
        fixture.document["version"] = "1.2.1"
        fixture.write()
        with self.assertRaisesRegex(CertificateError, "schema/version"):
            validate_certificate(fixture.certificate_path, fixture.repo, fixture.icc_index)

    def test_invalid_draft_preserves_previously_valid_certificate(self) -> None:
        original = self.fixture.certificate_path.read_bytes()
        draft = self.fixture.evidence_root / "invalid-draft.json"
        self.fixture.document["mesh"]["nodes_passed"] = 0
        draft.write_text(json.dumps(self.fixture.document), encoding="utf-8")
        with self.assertRaises(CertificateError):
            produce_certificate(draft, self.fixture.certificate_path, self.fixture.repo, self.fixture.icc_index)
        self.assertEqual(self.fixture.certificate_path.read_bytes(), original)
        self.validate()

    def test_prerelease_filenames_follow_each_package_ecosystem(self) -> None:
        specs = release_artifact_specs("1.4.0-rc.2")
        wheel = specs["wheel-windows-x64"][2]
        crate = specs["rust-moonlab"][2]
        self.assertIsNotNone(wheel.fullmatch("moonlab-1.4.0rc2-py3-none-win_amd64.whl"))
        self.assertIsNone(wheel.fullmatch("moonlab-1.4.0-py3-none-win_amd64.whl"))
        self.assertIsNotNone(crate.fullmatch("moonlab-1.4.0-rc.2.crate"))
        self.assertIsNone(crate.fullmatch("moonlab-1.4.0rc2.crate"))

    def test_emit_from_prepares_without_a_local_tag(self) -> None:
        draft = self.fixture.evidence_root / "draft.json"
        draft.write_text(
            json.dumps(self.fixture.document, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        _run(self.fixture.repo, "tag", "-d", "v1.2.1")
        prepared_path = self.fixture.evidence_root / "prepared.json"
        prepared = produce_certificate(
            draft,
            prepared_path,
            self.fixture.repo,
            self.fixture.icc_index,
        )
        self.assertEqual(prepared["tag"]["annotated"], True)
        self.assertNotIn("object", prepared["tag"])
        self.assertEqual(prepared["tag"]["candidate_run_id"], 12345)
        self.assertEqual(prepared["tag"]["candidate_head"], self.fixture.source["git_head"])

    def test_tag_evidence_binding_is_exact_and_unique(self) -> None:
        self.assertEqual(
            _tag_release_evidence_binding(self.fixture.repo, "v1.2.1"),
            (
                "release-evidence/v1.2.1",
                "e" * 40,
                hashlib.sha256(self.fixture.certificate_path.read_bytes()).hexdigest(),
            ),
        )

    def test_final_tag_certificate_digest_must_match_exact_bytes(self) -> None:
        self.fixture.write()
        _run(
            self.fixture.repo,
            "tag",
            "-a",
            "-f",
            "v1.2.1",
            "-m",
            "Moonlab v1.2.1\n\nMoonlab-Release-Candidate-Run: 12345\n"
            f"Moonlab-Release-Candidate-Head: {self.fixture.source['git_head']}\n"
            "Moonlab-Release-Evidence-Branch: release-evidence/v1.2.1\n"
            f"Moonlab-Release-Evidence-Commit: {'e' * 40}\n"
            f"Moonlab-Release-Certificate-SHA256: {'f' * 64}",
        )
        with self.assertRaisesRegex(CertificateError, "certificate digest"):
            self.validate()

    def test_v121_runtime_lanes_require_their_exact_event_contracts(self) -> None:
        self.assertEqual(
            EXPECTED_EVENTS["seeded_shots"],
            {"local_bit_replay", "protocol_fuzz_clean", "cross_host_bit_replay"},
        )
        self.assertEqual(
            EXPECTED_EVENTS["quantum_annealing"],
            {"rk4_oracle", "qubo_ising_parity", "abi_080", "binding_parity", "asan_ubsan_clean"},
        )
        self.assertEqual(
            EXPECTED_EVENTS["eshkol_compatibility"],
            {"eshkol_v134_quantum_consumer"},
        )
        for kind in ("seeded_shots", "quantum_annealing"):
            entry = self.fixture.entry(kind)
            self.assertEqual(entry["assertions"]["expected_event_names"], sorted(EXPECTED_EVENTS[kind]))
            records = self.fixture.records(entry)
            self.assertEqual({record["name"] for record in records}, EXPECTED_EVENTS[kind])

    def test_runtime_producer_event_sets_match_the_validator_contract(self) -> None:
        def script(path: str) -> str:
            return (ROOT / path).read_text(encoding="utf-8")

        oracle_text = script("scripts/run_moonlab_oracles.sh")
        oracle_events = set(
            re.findall(r'^\s*"[^|]+\|[^|]+\|([a-z][a-z0-9_]+)"', oracle_text, re.MULTILINE)
        )
        oracle_events.update(
            re.findall(r'"name":"([a-z][a-z0-9_]+)"', oracle_text)
        )
        self.assertEqual(oracle_events, EXPECTED_EVENTS["oracles"])

        tsan_text = script("scripts/run_tsan.sh")
        tsan_events = set(re.findall(r'"([a-z][a-z0-9_]+)\|[01]\|', tsan_text))
        tsan_events.update(re.findall(r'regress "([a-z][a-z0-9_]+)"', tsan_text))
        tsan_events.update(
            re.findall(r'emit\s+"([a-z][a-z0-9_]+)"\s+"(?:PASS|FAIL|SKIP)"', tsan_text)
        )
        self.assertEqual(tsan_events, EXPECTED_EVENTS["tsan"])

        seeded_local = script("scripts/run_seeded_shots_local_gate.sh")
        seeded_mesh = script("scripts/run_seeded_shots_mesh_gate.sh")
        seeded_events = set(re.findall(r'\bemit\s+([a-z][a-z0-9_]+)', seeded_local))
        seeded_events.update(re.findall(r'"name"\s*:\s*"([a-z][a-z0-9_]+)"', seeded_mesh))
        self.assertEqual(seeded_events, EXPECTED_EVENTS["seeded_shots"])

        annealing_text = script("scripts/run_quantum_annealing_gate.sh")
        annealing_events = set(re.findall(r'\bemit\s+([a-z][a-z0-9_]+)', annealing_text))
        self.assertEqual(annealing_events, EXPECTED_EVENTS["quantum_annealing"])

        eshkol_scripts = sorted(
            path for path in (ROOT / "scripts").glob("*eshkol*") if path.is_file()
        )
        if not eshkol_scripts:
            self.skipTest("eshkol compatibility producer is supplied by a separate task")
        eshkol_text = "\n".join(path.read_text(encoding="utf-8") for path in eshkol_scripts)
        eshkol_events = set(
            re.findall(r'"name"\s*:\s*"(eshkol_[a-z0-9_]+)"', eshkol_text)
        )
        self.assertEqual(eshkol_events, EXPECTED_EVENTS["eshkol_compatibility"])

        release_smoke_text = script("scripts/run_moonlab_release_smoke.sh")
        release_smoke_events = set(
            re.findall(r'\bemit\s+([a-z][a-z0-9_]+)\s+(?:PASS|FAIL)', release_smoke_text)
        )
        release_smoke_events.update(
            re.findall(r'check_ctest_gate\s+([a-z][a-z0-9_]+)', release_smoke_text)
        )
        release_smoke_events.update(
            re.findall(r'check_deep_hunt\s+\S+\s+([a-z][a-z0-9_]+)', release_smoke_text)
        )
        self.assertEqual(release_smoke_events, EXPECTED_EVENTS["release_smoke"])

    def test_dirty_source_is_rejected(self) -> None:
        (self.fixture.repo / "dirty.txt").write_text("dirty\n", encoding="utf-8")
        self.assert_rejected("exact current clean source")

    def test_stale_head_tree_and_fingerprint_are_rejected(self) -> None:
        for key, value in (
            ("git_head", "a" * 40),
            ("git_tree", "b" * 40),
            ("source_fingerprint", "c" * 64),
        ):
            with self.subTest(key=key):
                original = self.fixture.document["source"][key]
                self.fixture.document["source"][key] = value
                self.assert_rejected("exact current clean source")
                self.fixture.document["source"][key] = original

    def test_missing_and_hash_mismatched_artifacts_are_rejected(self) -> None:
        entry = self.fixture.document["runtime_evidence"][0]
        path = self.fixture.evidence_root / entry["artifacts"][0]["file"]["path"]
        path.unlink()
        self.assert_rejected("cannot open")

    def test_artifact_content_hash_mismatch_is_rejected(self) -> None:
        entry = self.fixture.document["runtime_evidence"][0]
        path = self.fixture.evidence_root / entry["artifacts"][0]["file"]["path"]
        path.write_bytes(b"tampered artifact\n")
        self.assert_rejected("content hash or size")

    def test_wrong_portability_lane_count_is_rejected(self) -> None:
        aggregate = json.loads(self.fixture.aggregate_path.read_text(encoding="utf-8"))
        aggregate["profile_count"] = 9
        self.fixture.aggregate_path.write_text(json.dumps(aggregate) + "\n", encoding="utf-8")
        self.fixture.rebind(self.fixture.document["portability"]["aggregate"], self.fixture.aggregate_path)
        self.assert_rejected("ten-profile")

    def test_hosted_ci_head_mismatch_is_rejected(self) -> None:
        binding = self.fixture.document["hosted_ci"]["run"]
        path = self.fixture.evidence_root / binding["path"]
        run = json.loads(path.read_text(encoding="utf-8"))
        run["headSha"] = "a" * 40
        path.write_text(json.dumps(run) + "\n", encoding="utf-8")
        self.fixture.rebind(binding, path)
        self.assert_rejected("hosted CI")

    def test_hosted_ci_repository_and_exact_job_matrix_are_enforced(self) -> None:
        binding = self.fixture.document["hosted_ci"]["run"]
        path = self.fixture.evidence_root / binding["path"]
        run = json.loads(path.read_text(encoding="utf-8"))
        run["url"] = f"https://github.com/attacker/moonlab/actions/runs/{run['databaseId']}"
        path.write_text(json.dumps(run) + "\n", encoding="utf-8")
        self.fixture.rebind(binding, path)
        self.assert_rejected("hosted CI")

        self.fixture.close()
        self.fixture = CertificateFixture()
        binding = self.fixture.document["hosted_ci"]["run"]
        path = self.fixture.evidence_root / binding["path"]
        run = json.loads(path.read_text(encoding="utf-8"))
        run["jobs"].pop()
        path.write_text(json.dumps(run) + "\n", encoding="utf-8")
        self.fixture.rebind(binding, path)
        self.assert_rejected("job matrix mismatch")

    def test_mesh_node_count_mismatch_is_rejected(self) -> None:
        self.fixture.document["mesh"]["nodes_passed"] = 4
        self.assert_rejected("mesh evidence")

    def test_mesh_self_assertion_cannot_override_manifest_targets(self) -> None:
        binding = self.fixture.document["mesh"]["manifest"]
        path = self.fixture.evidence_root / binding["path"]
        record = json.loads(path.read_text(encoding="utf-8"))
        record["targets"][0]["target"] = "imposter"
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        self.fixture.rebind(binding, path)
        self.assert_rejected("node IDs")

    def test_mpi_topology_mismatch_is_rejected(self) -> None:
        mpi = next(item for item in self.fixture.document["runtime_evidence"] if item["kind"] == "mpi")
        mpi["assertions"]["ranks"] = 3
        self.assert_rejected("MPI topology")

    def test_mpi_self_assertion_cannot_override_manifest_topology(self) -> None:
        mpi = next(item for item in self.fixture.document["runtime_evidence"] if item["kind"] == "mpi")
        binding = mpi["manifest"]
        path = self.fixture.evidence_root / binding["path"]
        record = json.loads(path.read_text(encoding="utf-8"))
        record["n"] = 32
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        self.fixture.rebind(binding, path)
        self.assert_rejected("content-bound fleet manifest")

    def test_same_head_stale_icc_fingerprint_is_rejected(self) -> None:
        drift = json.loads(self.fixture.icc_drift.read_text(encoding="utf-8"))
        drift["staleness"]["current_source_fingerprint"] = "d" * 64
        drift["staleness"]["source_fingerprint_stale"] = True
        drift["staleness"]["is_stale"] = True
        drift["stale"] = True
        self.fixture.icc_drift.write_text(json.dumps(drift) + "\n", encoding="utf-8")
        self.fixture.rebind(self.fixture.document["icc"]["source_drift"], self.fixture.icc_drift)
        self.assert_rejected("ICC index/source-drift proof")

    def test_release_artifact_identity_and_filename_are_enforced(self) -> None:
        artifact = self.fixture.document["release_artifacts"][0]
        artifact["platform"] = "wrong"
        self.assert_rejected("wrong identity or filename")

    def test_tag_target_mismatch_is_rejected(self) -> None:
        self.fixture.document["tag"]["target"] = "a" * 40
        self.assert_rejected("candidate/tag identity")

    def test_structured_lane_values_are_carried_by_an_authoritative_status(self) -> None:
        entry = self.fixture.entry("differential")
        records = self.fixture.records(entry)
        self.assertTrue(any(isinstance(record["value"], dict) for record in records))
        document = self.validate()
        self.assertEqual(document["version"], "1.2.1")

    def test_structured_lane_value_alone_is_not_a_passing_verdict(self) -> None:
        for structured in ({"checks": 65, "failed": 0}, [{"checks": 65}], []):
            with self.subTest(value=structured):
                self.fixture.close()
                self.fixture = CertificateFixture()
                entry = self.fixture.entry("differential")
                records = self.fixture.records(entry)
                records[0].pop("status")
                records[0]["value"] = structured
                self.fixture.rewrite_records(entry, records)
                self.assert_rejected("non-passing record")

    def test_failing_status_beside_a_structured_value_is_rejected(self) -> None:
        for status in ("FAIL", "ERROR", False):
            with self.subTest(status=status):
                self.fixture.close()
                self.fixture = CertificateFixture()
                entry = self.fixture.entry("differential")
                records = self.fixture.records(entry)
                records[0]["status"] = status
                self.fixture.rewrite_records(entry, records)
                self.assert_rejected("failing record")

    def test_verdict_classification_never_hashes_structured_values(self) -> None:
        for value in ("PASS", True, 1):
            with self.subTest(value=value):
                self.assertIs(_verdict(value), True)
        for value in ("FAIL", "ERROR", False, 0):
            with self.subTest(value=value):
                self.assertIs(_verdict(value), False)
        for value in ({"checks": 65, "failed": 0}, [1, 2], {"nested": {"failed": 0}}, None, "SKIP"):
            with self.subTest(value=value):
                self.assertIsNone(_verdict(value))

    def test_hosted_bundle_layout_with_a_directory_member_is_accepted(self) -> None:
        profile_id = self.fixture.document["portability"]["bundles"][0]["profile_id"]
        self.fixture.write_bundle(profile_id, self.fixture.hosted_bundle_entries(profile_id))
        self.fixture.write()
        document = self.validate()
        self.assertEqual(document["version"], "1.2.1")

    def test_unsafe_bundle_members_are_still_rejected(self) -> None:
        def directory(name: str) -> tuple[tarfile.TarInfo, None]:
            info = tarfile.TarInfo(name)
            info.type = tarfile.DIRTYPE
            info.mode = 0o755
            info.mtime = 0
            return info, None

        def symlink(name: str, target: str) -> tuple[tarfile.TarInfo, None]:
            info = tarfile.TarInfo(name)
            info.type = tarfile.SYMTYPE
            info.linkname = target
            info.mtime = 0
            return info, None

        def regular(name: str, data: bytes) -> tuple[tarfile.TarInfo, bytes]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = 0
            return info, data

        cases = {
            "traversing_directory": directory("../escape"),
            "absolute_directory": directory("/etc"),
            "nested_traversal": directory("./lane/../../escape"),
            "symlink": symlink("./package.tar.gz.link", "/etc/passwd"),
            "traversing_file": regular("../escape.log", b"escape\n"),
            "nested_file": regular("./nested/build.log", b"nested\n"),
            "duplicate_file": regular("./build.log", b"duplicate\n"),
        }
        for label, extra in cases.items():
            with self.subTest(member=label):
                self.fixture.close()
                self.fixture = CertificateFixture()
                profile_id = self.fixture.document["portability"]["bundles"][0]["profile_id"]
                self.fixture.write_bundle(
                    profile_id, self.fixture.hosted_bundle_entries(profile_id, (extra,))
                )
                self.assert_rejected("unsafe or duplicate member")

    def test_certificate_must_be_external_and_untracked(self) -> None:
        _run(
            self.fixture.repo,
            "add",
            "-f",
            self.fixture.certificate_path.relative_to(self.fixture.repo).as_posix(),
        )
        with self.assertRaisesRegex(CertificateError, "must be untracked"):
            self.validate()


class ReleaseCertificateSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = json.loads(
            (ROOT / "release/release_certificate.schema.v1.json").read_text(encoding="utf-8")
        )

    def test_release_artifact_bounds_track_the_spec_table(self) -> None:
        expected = len(RELEASE_ARTIFACT_SPECS)
        self.assertEqual(expected, len(REQUIRED_RELEASE_ARTIFACT_KINDS))
        artifacts = self.schema["properties"]["release_artifacts"]
        self.assertEqual(artifacts["minItems"], expected)
        self.assertEqual(artifacts["maxItems"], expected)

    def test_runtime_evidence_bounds_and_kinds_track_the_lane_contract(self) -> None:
        runtime = self.schema["properties"]["runtime_evidence"]
        self.assertEqual(runtime["minItems"], len(REQUIRED_RUNTIME_KINDS))
        self.assertEqual(runtime["maxItems"], len(REQUIRED_RUNTIME_KINDS))
        kinds = self.schema["$defs"]["evidence"]["properties"]["kind"]["enum"]
        self.assertEqual(len(kinds), len(set(kinds)))
        self.assertEqual(set(kinds), set(REQUIRED_RUNTIME_KINDS))


if __name__ == "__main__":
    unittest.main(verbosity=2)
