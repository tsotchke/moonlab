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
    circuit_depth,
    default_challenge,
    grid_points,
    haldane_d,
    lower_state_from_d,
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
        self.assertEqual(first["metrics"]["chern"], -1)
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

    def test_all_allowed_gate_shapes_validate_and_angle_contract_is_strict(self) -> None:
        nonparameterized = {"h", "x", "y", "z", "s", "sdg"}
        for gate in nonparameterized:
            proposal = json.loads(json.dumps(self.proposal))
            proposal["ansatz"]["operations"] = [{"gate": gate, "targets": [0]}]
            self.assertEqual(validate_proposal(proposal, self.challenge)["ansatz"]["operations"][0]["gate"], gate)
        for gate in {"rx", "ry", "rz", "phase"}:
            proposal = json.loads(json.dumps(self.proposal))
            proposal["ansatz"]["operations"] = [{"gate": gate, "targets": [0]}]
            with self.assertRaises(ArenaError):
                validate_proposal(proposal, self.challenge)
            proposal["ansatz"]["operations"][0]["angle"] = const(0.0)
            validate_proposal(proposal, self.challenge)
        proposal = json.loads(json.dumps(self.proposal))
        proposal["ansatz"]["operations"] = [{"gate": "h", "targets": [0], "angle": const(0.0)}]
        with self.assertRaises(ArenaError):
            validate_proposal(proposal, self.challenge)
        for gate in {"cnot", "cz", "swap"}:
            proposal = json.loads(json.dumps(self.proposal))
            proposal["ansatz"]["operations"] = [{"gate": gate, "targets": [0, 0]}]
            with self.assertRaisesRegex(ArenaError, "distinct"):
                validate_proposal(proposal, self.challenge)

    def test_one_qubit_and_depth_contracts(self) -> None:
        bad = json.loads(json.dumps(self.challenge))
        bad["limits"]["qubits"] = 2
        with self.assertRaises(ArenaError):
            validate_challenge(bad)
        self.assertEqual(circuit_depth([{"targets": [0]}, {"targets": [0, 1]}, {"targets": [1]}]), 3)
        self.assertEqual(circuit_depth([{"targets": [0]}, {"targets": [1]}]), 1)
        self.assertEqual(circuit_depth([{"targets": [0, 1]}, {"targets": [0]}]), 2)
        self.assertEqual(len(grid_points(16)), 256)
        self.assertAlmostEqual(grid_points(16)[0][0], math.pi / 16)

    def test_haldane_source_formula_and_poles(self) -> None:
        model = self.challenge["model"]
        kx, ky = 0.37, 1.11
        dx, dy, dz, identity = haldane_d(kx, ky, model)
        self.assertAlmostEqual(dx, math.cos(kx) + math.cos(kx - ky) + math.cos(ky), places=14)
        self.assertAlmostEqual(dy, math.sin(kx) + math.sin(kx - ky) + math.sin(ky), places=14)
        self.assertAlmostEqual(dz, 0.2 - 0.6 * math.sin(ky) * (1 + 2 * math.cos(kx)), places=14)
        self.assertAlmostEqual(identity, 0.0, places=14)
        north = lower_state_from_d(0.0, 0.0, 1.0)
        south = lower_state_from_d(0.0, 0.0, -1.0)
        self.assertAlmostEqual(abs(north[0]), 0.0, places=14)
        self.assertAlmostEqual(abs(north[1]), 1.0, places=14)
        self.assertAlmostEqual(abs(south[0]), 1.0, places=14)
        self.assertAlmostEqual(abs(south[1]), 0.0, places=14)
        self.assertAlmostEqual(north[2], -1.0, places=14)
        self.assertAlmostEqual(south[2], -1.0, places=14)

    def test_physics_threshold_domains_reject_impossible_challenges(self) -> None:
        for key, value in (("fidelity_min", -0.1), ("fidelity_min", 1.1), ("overlap_min", -0.1), ("overlap_min", 1.1), ("energy_residual_max", 0.0)):
            bad = json.loads(json.dumps(self.challenge))
            bad["target"][key] = value
            with self.assertRaises(ArenaError):
                validate_challenge(bad)

    def test_cli_rejects_oversized_and_domain_invalid_numbers_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            challenge_path = root / "challenge.json"
            proposal_path = root / "proposal.json"
            challenge_path.write_text(json.dumps(self.challenge), encoding="utf-8")
            proposal_path.write_text(json.dumps(self.proposal), encoding="utf-8")
            for proposal in (
                {**self.proposal, "ansatz": {**self.proposal["ansatz"], "operations": [{"gate": "ry", "targets": [0], "angle": {"op": "const", "value": 1.0}}]}},
                {**self.proposal, "ansatz": {**self.proposal["ansatz"], "operations": [{"gate": "ry", "targets": [0], "angle": {"op": "sqrt", "arg": const(-1.0)}}]}},
            ):
                encoded = json.dumps(proposal)
                if proposal["ansatz"]["operations"][0]["angle"].get("op") == "const" and proposal["ansatz"]["operations"][0]["angle"].get("value") == 1.0:
                    encoded = encoded.replace('"value": 1.0', '"value": 1e100000', 1)
                proposal_path.write_text(encoded, encoding="utf-8")
                result = subprocess.run(
                    [sys.executable, str(ROOT / "scripts/moonlab_arena.py"), "verify", "--challenge", str(challenge_path), "--proposal", str(proposal_path)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("Traceback", result.stderr)
            oversized = json.dumps(self.challenge).replace('"seed": 1301', '"seed": ' + '9' * 5000, 1)
            challenge_path.write_text(oversized, encoding="utf-8")
            proposal_path.write_text(json.dumps(self.proposal), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/moonlab_arena.py"), "verify", "--challenge", str(challenge_path), "--proposal", str(proposal_path)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn("Traceback", result.stderr)

    def test_tampered_challenge_hash_and_chern_target_fail_before_score(self) -> None:
        tampered = json.loads(json.dumps(self.proposal))
        tampered["challenge_sha256"] = "0" * 64
        with self.assertRaises(ArenaError):
            verify(self.challenge, tampered)

        wrong_target = json.loads(json.dumps(self.challenge))
        wrong_target["target"]["chern"] = 0
        wrong_target_proposal = json.loads(json.dumps(self.proposal))
        wrong_target_proposal["challenge_sha256"] = sha256(wrong_target)
        with self.assertRaises(ArenaError):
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
