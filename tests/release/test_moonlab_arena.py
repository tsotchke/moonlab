#!/usr/bin/env python3
"""Focused tests for the local verifier-first state-preparation arena."""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from moonlab_arena import (  # noqa: E402
    ArenaError,
    VerificationRejected,
    default_challenge,
    load_json,
    sha256,
    validate_challenge,
    validate_proposal,
    verify,
)


def const(value: float) -> dict:
    return {"op": "const", "value": value}


def input_expr(name: str) -> dict:
    return {"op": "input", "name": name, "scale": 1.0, "offset": 0.0}


def binary(op: str, left: dict, right: dict) -> dict:
    return {"op": op, "left": left, "right": right}


def unary(op: str, arg: dict) -> dict:
    return {"op": op, "arg": arg}


def atan2(y: dict, x: dict) -> dict:
    return {"op": "atan2", "y": y, "x": x}


def exact_haldane_proposal(challenge: dict) -> dict:
    kx, ky = input_expr("kx"), input_expr("ky")
    dx = binary(
        "add",
        binary("add", unary("cos", kx), unary("cos", binary("sub", kx, ky))),
        unary("cos", ky),
    )
    dy = binary(
        "add",
        binary("add", unary("sin", kx), unary("sin", binary("sub", kx, ky))),
        unary("sin", ky),
    )
    dz = binary(
        "add",
        const(0.2),
        binary(
            "mul",
            const(-0.6),
            binary("mul", unary("sin", ky), binary("add", const(1), binary("mul", const(2), unary("cos", kx)))),
        ),
    )
    radius = unary(
        "sqrt",
        binary("add", binary("add", binary("mul", dx, dx), binary("mul", dy, dy)), binary("mul", dz, dz)),
    )
    theta = binary("sub", const(math.pi), unary("acos", binary("div", dz, radius)))
    phase = binary("add", atan2(dy, dx), const(math.pi))
    return {
        "schema": "moonlab.arena.proposal.v1",
        "version": 1,
        "challenge_id": challenge["challenge_id"],
        "challenge_sha256": sha256(challenge),
        "parameters": [],
        "ansatz": {
            "qubits": 1,
            "operations": [
                {"gate": "ry", "targets": [0], "angle": theta},
                {"gate": "rz", "targets": [0], "angle": phase},
            ],
        },
    }


class ArenaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.challenge = default_challenge()
        self.proposal = exact_haldane_proposal(self.challenge)

    def test_positive_verification_is_deterministic_and_replayable(self) -> None:
        first = verify(self.challenge, self.proposal)
        second = verify(self.challenge, self.proposal)
        self.assertTrue(first["accepted"])
        self.assertEqual(first, second)
        self.assertEqual(first["metrics"]["chern"], 1)
        self.assertEqual(first["metrics"]["measured_gate_count"], 2)
        self.assertLess(first["metrics"]["max_energy_residual"], 1e-7)

    def test_cli_emits_canonical_challenge_and_verification(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            challenge_path = root / "challenge.json"
            proposal_path = root / "proposal.json"
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/moonlab_arena.py"), "challenge", "--output", str(challenge_path)],
                check=True,
                stdout=subprocess.PIPE,
                text=True,
            )
            challenge = json.loads(challenge_path.read_text(encoding="utf-8"))
            proposal = exact_haldane_proposal(challenge)
            proposal_path.write_text(json.dumps(proposal, sort_keys=True), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/moonlab_arena.py"), "verify", "--challenge", str(challenge_path), "--proposal", str(proposal_path), "--replay"],
                check=True,
                stdout=subprocess.PIPE,
                text=True,
            )
            self.assertTrue(json.loads(result.stdout)["accepted"])

    def test_unknown_duplicate_nonfinite_and_budget_inputs_reject(self) -> None:
        unknown = json.loads(json.dumps(self.proposal))
        unknown["ansatz"]["operations"][0]["gate"] = "magic"
        with self.assertRaises(ArenaError):
            validate_proposal(unknown, self.challenge)

        duplicate = json.dumps(self.proposal).replace('"version": 1,', '"version": 1, "version": 1,', 1)
        with tempfile.NamedTemporaryFile("w", suffix=".json") as handle:
            handle.write(duplicate)
            handle.flush()
            with self.assertRaises(ArenaError):
                load_json(Path(handle.name))

        nonfinite = json.loads(json.dumps(self.proposal))
        nonfinite["parameters"] = [float("nan")]
        with self.assertRaises(ArenaError):
            validate_proposal(nonfinite, self.challenge)

        over_budget = json.loads(json.dumps(self.proposal))
        over_budget["ansatz"]["operations"] *= 5
        with self.assertRaises(ArenaError):
            validate_proposal(over_budget, self.challenge)

    def test_tampered_challenge_hash_and_chern_target_fail_before_score(self) -> None:
        tampered = json.loads(json.dumps(self.proposal))
        tampered["challenge_sha256"] = "0" * 64
        with self.assertRaises(ArenaError):
            verify(self.challenge, tampered)

        wrong_target = json.loads(json.dumps(self.challenge))
        wrong_target["target"]["chern"] = 0
        wrong_target_proposal = json.loads(json.dumps(self.proposal))
        wrong_target_proposal["challenge_sha256"] = sha256(wrong_target)
        with self.assertRaises(VerificationRejected):
            verify(wrong_target, wrong_target_proposal)

    def test_challenge_rejects_unknown_keys_and_bad_limits(self) -> None:
        unknown = json.loads(json.dumps(self.challenge))
        unknown["unexpected"] = True
        with self.assertRaises(ArenaError):
            validate_challenge(unknown)
        bad = json.loads(json.dumps(self.challenge))
        bad["limits"]["operations"] = 0
        with self.assertRaises(ArenaError):
            validate_challenge(bad)
        noninteger = json.loads(json.dumps(self.challenge))
        noninteger["limits"]["operations"] = 8.0
        with self.assertRaises(ArenaError):
            validate_challenge(noninteger)


if __name__ == "__main__":
    unittest.main(verbosity=2)
