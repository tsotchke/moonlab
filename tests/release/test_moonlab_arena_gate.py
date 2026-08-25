#!/usr/bin/env python3
"""Contract tests for the local ICC arena evidence producer."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
GATE = ROOT / "scripts" / "run_moonlab_arena_gate.sh"
TRACE = ROOT / "scripts" / "icc_traces" / "moonlab_arena.jsonl"


class ArenaGateTests(unittest.TestCase):
    def test_gate_emits_bound_pass_events_for_every_local_claim(self) -> None:
        self.assertTrue(GATE.stat().st_mode & 0o111)
        with self.subTest("failure path emits FAIL and cleans temporary files"), tempfile.TemporaryDirectory() as temporary:
            environment = {**os.environ, "TMPDIR": temporary, "MOONLAB_ARENA_INJECT_FAILURE": "1"}
            failed = subprocess.run(
                [str(GATE)], cwd=ROOT, check=False, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
            )
            self.assertEqual(failed.returncode, 97)
            failure_events = [json.loads(line) for line in TRACE.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(failure_events[-1]["name"], "arena_completion")
            self.assertEqual(failure_events[-1]["value"], "FAIL")
            self.assertEqual(list(Path(temporary).iterdir()), [])

        with self.subTest("success path emits only PASS and cleans temporary files"), tempfile.TemporaryDirectory() as temporary:
            environment = {**os.environ, "TMPDIR": temporary}
            subprocess.run([str(GATE)], cwd=ROOT, check=True, env=environment, stdout=subprocess.PIPE, text=True)
            self.assertEqual(list(Path(temporary).iterdir()), [])
        expected = {
            "arena_ir_indexed",
            "strict_admission_tests",
            "cpu_haldane_verifier",
            "grid_16_half_step",
            "physics_gates",
            "gate_depth_accounting",
            "replay_equality",
            "cli_challenge_verify",
            "malformed_inputs_rejected",
            "arena_completion",
        }
        events = [json.loads(line) for line in TRACE.read_text(encoding="utf-8").splitlines()]
        self.assertEqual({event["name"] for event in events}, expected)
        self.assertTrue(all(event["kind"] == "moonlab_arena" for event in events))
        self.assertTrue(all(event["status"] == event["value"] == "PASS" for event in events))
        self.assertTrue(all(event["dirty"] is False for event in events))
        self.assertEqual({event["git_head"] for event in events}, {self._head()})
        self.assertTrue(all(re.fullmatch(r"[0-9a-f]{64}", event["source_fingerprint"]) for event in events))

    @staticmethod
    def _head() -> str:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True
        ).stdout.strip()


if __name__ == "__main__":
    unittest.main()
