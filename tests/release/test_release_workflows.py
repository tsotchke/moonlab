#!/usr/bin/env python3
"""Static fail-closed contracts for candidate-build and release-promotion workflows."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from validate_release_certificate import (  # noqa: E402
    REQUIRED_HOSTED_LINUX_JOBS,
    REQUIRED_HOSTED_RAW_JOBS,
)


class ReleaseWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.release_text = (ROOT / ".github/workflows/release.yml").read_text(encoding="utf-8")
        cls.linux_text = (ROOT / ".github/workflows/linux-compatibility.yml").read_text(
            encoding="utf-8"
        )
        cls.smoke_text = (ROOT / "scripts/run_moonlab_release_smoke.sh").read_text(
            encoding="utf-8"
        )
        cls.release = yaml.safe_load(cls.release_text)
        cls.linux = yaml.safe_load(cls.linux_text)

    def test_workflow_has_candidate_and_tag_promotion_entrypoints(self) -> None:
        self.assertRegex(self.release_text, r"(?m)^  workflow_dispatch:$")
        self.assertRegex(self.release_text, r"(?m)^  push:$")
        self.assertIn("candidate-seal", self.release["jobs"])
        self.assertIn("promotion-verify", self.release["jobs"])

    def test_preflight_executes_against_the_version_in_source(self) -> None:
        version = (ROOT / "VERSION.txt").read_text(encoding="ascii").strip()
        step = next(step for step in self.release["jobs"]["preflight"]["steps"] if step.get("id") == "classify")
        cases = [
            ("workflow_dispatch", version, "unused", True),
            ("push", "", f"v{version}", True),
            ("workflow_dispatch", "0.0.0", "unused", False),
            ("push", "", "v0.0.0", False),
        ]
        for event, dispatch, ref, valid in cases:
            with self.subTest(event=event, dispatch=dispatch, ref=ref), tempfile.TemporaryDirectory() as tmp:
                output = Path(tmp) / "output"
                result = subprocess.run(
                    ["bash", "-c", step["run"]], cwd=ROOT, capture_output=True, text=True,
                    env={**os.environ, "EVENT_NAME": event, "REF_NAME": ref,
                         "DISPATCH_VERSION": dispatch, "GITHUB_OUTPUT": str(output)},
                )
                self.assertEqual(result.returncode == 0, valid, result.stderr)
                if valid:
                    values = dict(line.split("=", 1) for line in output.read_text().splitlines())
                    self.assertEqual(values["tag"], f"v{version}")
                    self.assertEqual(values["version"], version)
                else:
                    self.assertFalse(output.exists())

    def test_version_bound_certificate_is_required_before_publication(self) -> None:
        self.assertIn('python3 scripts/version_tool.py check --tag "$tag"', self.release_text)
        self.assertNotIn('[[ "$version" == "1.2.1" ]]', self.release_text)
        verifier = self.release["jobs"]["release-certificate-verify"]
        self.assertIn("promotion-verify", verifier["needs"])
        self.assertEqual(verifier["permissions"]["actions"], "read")
        self.assertEqual(verifier["permissions"]["contents"], "read")
        self.assertEqual(verifier["env"]["RELEASE_TAG"], "${{ needs.preflight.outputs.tag }}")
        self.assertIn("moonlab-${RELEASE_TAG}-release-certificate.json", str(verifier))
        self.assertIn("release-evidence/$RELEASE_TAG", str(verifier))
        self.assertIn("git fetch --no-tags origin", str(verifier))
        self.assertIn("git archive --format=tar", str(verifier))
        self.assertIn("linux-portability-aggregate", str(verifier))
        self.assertIn("materialize_release_evidence.py", str(verifier))
        self.assertIn("promotion/candidate", str(verifier))
        self.assertIn("promotion/portability", str(verifier))
        self.assertIn("certificate_sha256", str(verifier))
        self.assertIn("validate_release_certificate.py", str(verifier))
        readiness = self.release["jobs"]["publication-readiness"]
        self.assertIn("release-certificate-verify", readiness["needs"])

    def test_candidate_builders_cannot_publish(self) -> None:
        self.assertEqual(self.release["permissions"]["contents"], "read")
        candidate_jobs = {
            "native-unix", "native-windows", "debian", "python-wheels",
            "python-compatibility", "npm-packages", "rust-crates",
            "linux-compatibility", "candidate-seal",
        }
        for name in candidate_jobs:
            with self.subTest(job=name):
                self.assertEqual(
                    self.release["jobs"][name].get("if"),
                    "github.event_name == 'workflow_dispatch'",
                )
                self.assertNotEqual(
                    self.release["jobs"][name].get("permissions", {}).get("contents"),
                    "write",
                )
        cargo_publish = [
            line.strip()
            for line in self.release_text.splitlines()
            if "cargo publish" in line and not line.lstrip().startswith("#")
        ]
        self.assertTrue(cargo_publish)
        self.assertTrue(all("--dry-run" in line or "echo" in line for line in cargo_publish))

    def test_promotion_queries_github_and_reuses_exact_candidate_bytes(self) -> None:
        promotion = self.release["jobs"]["promotion-verify"]
        rendered = str(promotion)
        for required in (
            "gh run view",
            "databaseId,url,headSha,conclusion,event,workflowName,jobs",
            "verify-run",
            "gh run download",
            "verify_release_candidate.py verify",
            "promoted-release-artifacts",
        ):
            self.assertIn(required, rendered)
        self.assertIn("steps.candidate.outputs.run-id", rendered)
        self.assertIn("github.sha", rendered)

    def test_every_external_mutation_is_downstream_of_fail_closed_readiness(self) -> None:
        jobs = self.release["jobs"]

        def needs(name: str) -> set[str]:
            raw = jobs[name].get("needs", [])
            return {raw} if isinstance(raw, str) else set(raw)

        def ancestors(name: str) -> set[str]:
            result: set[str] = set()
            pending = list(needs(name))
            while pending:
                parent = pending.pop()
                if parent not in result:
                    result.add(parent)
                    pending.extend(needs(parent))
            return result

        mutating = {
            "draft-release", "publish-python", "publish-npm", "publish-rust",
            "update-homebrew", "finalize-release",
        }
        for name in mutating:
            with self.subTest(job=name):
                self.assertIn("publication-readiness", ancestors(name))
        readiness = str(jobs["publication-readiness"])
        self.assertIn("exit 1", readiness)
        self.assertIn("prebuilt .crate", readiness)

    def test_hosted_linux_job_contract_matches_entire_live_matrix(self) -> None:
        matrix = self.linux["jobs"]["linux-matrix"]["strategy"]["matrix"]["include"]
        workflow_jobs = {
            "linux-portability-evidence-contract",
            "linux-portability-aggregate",
            *(f"linux-{entry['name']}" for entry in matrix),
        }
        self.assertEqual(workflow_jobs, set(REQUIRED_HOSTED_LINUX_JOBS))
        self.assertEqual(len(matrix), 17)

    def test_hosted_candidate_job_contract_matches_release_matrix(self) -> None:
        jobs = self.release["jobs"]
        native_unix = {
            f"native-{entry['name']}"
            for entry in jobs["native-unix"]["strategy"]["matrix"]["include"]
        }
        native_windows = {
            f"native-{entry['name']}"
            for entry in jobs["native-windows"]["strategy"]["matrix"]["include"]
        }
        debian = {
            f"debian-{entry['arch']}"
            for entry in jobs["debian"]["strategy"]["matrix"]["include"]
        }
        wheels = {
            f"wheel-{entry['name']}"
            for entry in jobs["python-wheels"]["strategy"]["matrix"]["include"]
        }
        exact = {
            "preflight", "npm-packages", "rust-crates", "candidate-seal",
            "python-compatibility-3.9", "python-compatibility-3.10",
            "python-compatibility-3.11", "python-compatibility-3.12",
            *native_unix,
            *native_windows,
            *debian,
            *wheels,
            *(f"linux-compatibility / {name}" for name in REQUIRED_HOSTED_LINUX_JOBS),
        }
        self.assertEqual(exact, set(REQUIRED_HOSTED_RAW_JOBS))

    def test_python_compatibility_gate_is_read_only_and_is_required_by_seal(self) -> None:
        gate = self.release["jobs"]["python-compatibility"]
        self.assertEqual(set(gate["needs"]), {"preflight", "python-wheels"})
        self.assertEqual(gate["env"]["PYTHON_RELEASE_VERSION"], "${{ needs.preflight.outputs.python-version }}")
        self.assertEqual(gate["strategy"]["matrix"]["python-version"], ["3.9", "3.10", "3.11", "3.12"])
        rendered = str(gate)
        self.assertIn("actions/download-artifact@v7", rendered)
        self.assertIn("--no-index --find-links wheelhouse", rendered)
        self.assertNotIn("actions/upload-artifact", rendered)
        self.assertIn("QuantumState(2)", rendered)
        self.assertIn("state.probabilities()", rendered)
        self.assertIn("numpy as np", rendered)
        self.assertIn("python-compatibility", self.release["jobs"]["candidate-seal"]["needs"])

    def test_release_smoke_is_safe_from_an_isolated_candidate_worktree(self) -> None:
        self.assertIn('ICC_REPO="${MOONLAB_ICC_REPO:-moonlab}"', self.smoke_text)
        self.assertIn('phantom-api --repo "$ICC_REPO"', self.smoke_text)
        self.assertIn('odr-audit --repo "$ICC_REPO"', self.smoke_text)
        self.assertIn("-DQSIM_BUILD_BENCHMARKS=OFF", self.smoke_text)
        self.assertIn("-DQSIM_BUILD_EXAMPLES=OFF", self.smoke_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
