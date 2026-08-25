#!/usr/bin/env python3
"""Verifier-first local arena for bounded Haldane state-preparation proposals.

This v1.3.0 slice accepts only declarative JSON: a bounded gate list and a
small, typed arithmetic expression AST.  It never imports or executes
submission code.  The CPU verifier is the authority; future hardware adapters
may consume an accepted proposal but cannot change its score.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any


SCHEMA = "moonlab.arena.challenge.v1"
PROPOSAL_SCHEMA = "moonlab.arena.proposal.v1"
CHALLENGE_ID = "haldane-lower-band-v1"
ALLOWED_GATES = {"h", "x", "y", "z", "s", "sdg", "rx", "ry", "rz", "phase", "cnot", "cz", "swap"}
SINGLE_GATES = {"h", "x", "y", "z", "s", "sdg", "rx", "ry", "rz", "phase"}
TWO_GATES = {"cnot", "cz", "swap"}
EXPR_FIELDS = {
    "const": {"op", "value"},
    "input": {"op", "name", "scale", "offset"},
    "parameter": {"op", "index", "scale", "offset"},
    "add": {"op", "left", "right"},
    "sub": {"op", "left", "right"},
    "mul": {"op", "left", "right"},
    "div": {"op", "left", "right"},
    "sin": {"op", "arg"},
    "cos": {"op", "arg"},
    "sqrt": {"op", "arg"},
    "acos": {"op", "arg"},
    "atan2": {"op", "y", "x"},
}
MAX_EXPR_DEPTH = 32
MAX_JSON_BYTES = 4 * 1024 * 1024
PARAMETERIZED_GATES = {"rx", "ry", "rz", "phase"}
MAX_SEED = (1 << 64) - 1


class ArenaError(ValueError):
    """A malformed challenge/proposal or a failed verification gate."""


class VerificationRejected(ArenaError):
    """A proposal failed a pre-score verifier gate."""


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ArenaError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def load_json(path: Path) -> dict[str, Any]:
    try:
        info = path.stat()
        if not path.is_file() or info.st_size <= 0 or info.st_size > MAX_JSON_BYTES:
            raise ArenaError(f"JSON file must be a bounded nonempty regular file: {path}")
        data = path.read_bytes()
        value = json.loads(data.decode("utf-8"), object_pairs_hook=_reject_duplicate_keys)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ArenaError(f"invalid JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ArenaError(f"JSON root must be an object: {path}")
    return value


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode()


def sha256(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def finite(value: object, label: str) -> float:
    try:
        converted = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ArenaError(f"{label} must be finite") from exc
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(converted):
        raise ArenaError(f"{label} must be finite")
    return converted


def exact(value: object, keys: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise ArenaError(f"{label} must contain exactly {sorted(keys)}")
    return value


def default_challenge() -> dict[str, Any]:
    return {
        "schema": SCHEMA,
        "version": 1,
        "challenge_id": CHALLENGE_ID,
        "model": {"name": "haldane", "t1": 1.0, "t2": 0.3, "phi": math.pi / 2.0, "m_stagger": 0.2},
        "grid": {"size": 16},
        "target": {"chern": -1, "energy_residual_max": 1e-7, "fidelity_min": 1.0 - 1e-7, "overlap_min": 1e-8},
        "limits": {"qubits": 1, "parameters": 8, "operations": 8, "expression_depth": MAX_EXPR_DEPTH},
        "weights": {"energy": 0.45, "fidelity": 0.35, "overlap": 0.10, "chern": 0.05, "operations": 0.03, "depth": 0.02},
        "seed": 1301,
    }


def validate_challenge(document: dict[str, Any]) -> dict[str, Any]:
    exact(document, {"schema", "version", "challenge_id", "model", "grid", "target", "limits", "weights", "seed"}, "challenge")
    if document["schema"] != SCHEMA or document["version"] != 1 or document["challenge_id"] != CHALLENGE_ID:
        raise ArenaError("unsupported challenge identity")
    model = exact(document["model"], {"name", "t1", "t2", "phi", "m_stagger"}, "challenge model")
    if model["name"] != "haldane":
        raise ArenaError("challenge model must be haldane")
    for key in ("t1", "t2", "phi", "m_stagger"):
        finite(model[key], f"model.{key}")
    grid = exact(document["grid"], {"size"}, "challenge grid")
    if isinstance(grid["size"], bool) or not isinstance(grid["size"], int) or not 4 <= grid["size"] <= 128:
        raise ArenaError("grid.size must be an integer in [4,128]")
    target = exact(document["target"], {"chern", "energy_residual_max", "fidelity_min", "overlap_min"}, "challenge target")
    if target["chern"] not in {-1, 0, 1}:
        raise ArenaError("target.chern must be -1, 0, or 1")
    if finite(target["energy_residual_max"], "target.energy_residual_max") <= 0:
        raise ArenaError("target.energy_residual_max must be positive")
    for key in ("fidelity_min", "overlap_min"):
        value = finite(target[key], f"target.{key}")
        if not 0.0 <= value <= 1.0:
            raise ArenaError(f"target.{key} must be in [0,1]")
    limits = exact(document["limits"], {"qubits", "parameters", "operations", "expression_depth"}, "challenge limits")
    if any(isinstance(limits[key], bool) or not isinstance(limits[key], int) or limits[key] <= 0 for key in limits):
        raise ArenaError("challenge limits must be positive integers")
    if limits["qubits"] != 1:
        raise ArenaError("haldane-lower-band-v1 requires exactly one qubit")
    if limits["parameters"] > 64 or limits["operations"] > 256 or limits["expression_depth"] > MAX_EXPR_DEPTH:
        raise ArenaError("challenge limits exceed arena maxima")
    weights = exact(document["weights"], {"energy", "fidelity", "overlap", "chern", "operations", "depth"}, "challenge weights")
    if any(finite(weights[key], f"weights.{key}") < 0 for key in weights) or sum(float(v) for v in weights.values()) <= 0:
        raise ArenaError("challenge weights must be non-negative with positive total")
    if isinstance(document["seed"], bool) or not isinstance(document["seed"], int) or not 0 <= document["seed"] <= MAX_SEED:
        raise ArenaError("challenge.seed must be an integer in [0,2^64-1]")
    gap, canonical_chern = canonical_grid_metrics(document)
    if gap <= 1e-9:
        raise ArenaError("challenge model is not gapped on its configured grid")
    if target["chern"] == 0 or canonical_chern != target["chern"]:
        raise ArenaError("challenge model/target is not a gapped topological phase")
    return document


def _validate_expr(expr: object, depth: int, limits: dict[str, Any]) -> None:
    if depth > limits["expression_depth"]:
        raise ArenaError("expression depth exceeds challenge limit")
    if not isinstance(expr, dict) or "op" not in expr or not isinstance(expr["op"], str):
        raise ArenaError("expression must be a typed object")
    op = expr["op"]
    if op not in EXPR_FIELDS or set(expr) != EXPR_FIELDS[op]:
        raise ArenaError(f"unknown or malformed expression op {op!r}")
    if op == "const":
        finite(expr["value"], "constant")
    elif op == "input":
        if expr["name"] not in {"kx", "ky"}:
            raise ArenaError("input name must be kx or ky")
        finite(expr["scale"], "input scale")
        finite(expr["offset"], "input offset")
    elif op == "parameter":
        if isinstance(expr["index"], bool) or not isinstance(expr["index"], int) or not 0 <= expr["index"] < limits["parameters"]:
            raise ArenaError("parameter index exceeds challenge limit")
        finite(expr["scale"], "parameter scale")
        finite(expr["offset"], "parameter offset")
    elif op == "atan2":
        _validate_expr(expr["y"], depth + 1, limits)
        _validate_expr(expr["x"], depth + 1, limits)
    elif op in {"sin", "cos", "sqrt", "acos"}:
        _validate_expr(expr["arg"], depth + 1, limits)
    else:
        _validate_expr(expr["left"], depth + 1, limits)
        _validate_expr(expr["right"], depth + 1, limits)


def _eval_expr(expr: dict[str, Any], inputs: dict[str, float], parameters: list[float]) -> float:
    op = expr["op"]
    if op == "const":
        return float(expr["value"])
    if op == "input":
        return expr["scale"] * inputs[expr["name"]] + expr["offset"]
    if op == "parameter":
        return expr["scale"] * parameters[expr["index"]] + expr["offset"]
    if op == "add":
        return _eval_expr(expr["left"], inputs, parameters) + _eval_expr(expr["right"], inputs, parameters)
    if op == "sub":
        return _eval_expr(expr["left"], inputs, parameters) - _eval_expr(expr["right"], inputs, parameters)
    if op == "mul":
        return _eval_expr(expr["left"], inputs, parameters) * _eval_expr(expr["right"], inputs, parameters)
    if op == "div":
        denominator = _eval_expr(expr["right"], inputs, parameters)
        if abs(denominator) < 1e-15:
            raise VerificationRejected("expression division by zero")
        return _eval_expr(expr["left"], inputs, parameters) / denominator
    if op == "sin":
        return math.sin(_eval_expr(expr["arg"], inputs, parameters))
    if op == "cos":
        return math.cos(_eval_expr(expr["arg"], inputs, parameters))
    if op == "sqrt":
        value = _eval_expr(expr["arg"], inputs, parameters)
        if value < 0:
            raise VerificationRejected("expression square root of negative value")
        return math.sqrt(value)
    if op == "acos":
        return math.acos(max(-1.0, min(1.0, _eval_expr(expr["arg"], inputs, parameters))))
    return math.atan2(_eval_expr(expr["y"], inputs, parameters), _eval_expr(expr["x"], inputs, parameters))


def eval_expr(expr: dict[str, Any], inputs: dict[str, float], parameters: list[float]) -> float:
    try:
        value = _eval_expr(expr, inputs, parameters)
    except (OverflowError, ValueError, ZeroDivisionError) as exc:
        raise VerificationRejected("proposal expression arithmetic/domain failure") from exc
    if not math.isfinite(value):
        raise VerificationRejected("proposal expression produced a non-finite value")
    return value


def validate_proposal(document: dict[str, Any], challenge: dict[str, Any]) -> dict[str, Any]:
    exact(document, {"schema", "version", "challenge_id", "challenge_sha256", "parameters", "ansatz"}, "proposal")
    if document["schema"] != PROPOSAL_SCHEMA or document["version"] != 1 or document["challenge_id"] != challenge["challenge_id"]:
        raise ArenaError("unsupported proposal identity")
    if document["challenge_sha256"] != sha256(challenge):
        raise ArenaError("proposal challenge_sha256 does not match canonical challenge")
    limits = challenge["limits"]
    parameters = document["parameters"]
    if not isinstance(parameters, list) or len(parameters) > limits["parameters"]:
        raise ArenaError("proposal parameter count exceeds challenge limit")
    parameters = [finite(value, "proposal parameter") for value in parameters]
    ansatz = exact(document["ansatz"], {"qubits", "operations"}, "proposal ansatz")
    if ansatz["qubits"] != limits["qubits"]:
        raise ArenaError("proposal qubit count must equal challenge qubit count")
    operations = ansatz["operations"]
    if not isinstance(operations, list) or not operations or len(operations) > limits["operations"]:
        raise ArenaError("proposal operation count is outside the challenge limit")
    normalized_ops = []
    for operation in operations:
        gate = exact(operation, {"gate", "targets", "angle"} if isinstance(operation, dict) and operation.get("gate") in PARAMETERIZED_GATES else {"gate", "targets"}, "proposal operation")
        if gate["gate"] not in ALLOWED_GATES:
            raise ArenaError(f"unknown gate {gate['gate']!r}")
        targets = gate["targets"]
        expected_targets = 1 if gate["gate"] in SINGLE_GATES else 2
        if not isinstance(targets, list) or len(targets) != expected_targets or any(isinstance(t, bool) or not isinstance(t, int) or not 0 <= t < ansatz["qubits"] for t in targets):
            raise ArenaError("operation targets are invalid")
        if len(set(targets)) != len(targets):
            raise ArenaError("operation targets must be distinct")
        if gate["gate"] in PARAMETERIZED_GATES:
            _validate_expr(gate["angle"], 1, limits)
        normalized_ops.append(gate)
    return {**document, "parameters": parameters, "ansatz": {**ansatz, "operations": normalized_ops}}


def haldane_d(kx: float, ky: float, model: dict[str, float]) -> tuple[float, float, float, float]:
    t1, t2, phi, mass = (model[key] for key in ("t1", "t2", "phi", "m_stagger"))
    c1 = math.cos(kx - ky) + math.cos(kx) + math.cos(ky)
    c2 = math.sin(ky) * (1.0 + 2.0 * math.cos(kx))
    dx = t1 * (math.cos(kx) + math.cos(kx - ky) + math.cos(ky))
    dy = t1 * (math.sin(kx) + math.sin(kx - ky) + math.sin(ky))
    dz = mass - 2.0 * t2 * math.sin(phi) * c2
    identity = 2.0 * t2 * math.cos(phi) * c1
    return dx, dy, dz, identity


def lower_state_from_d(dx: float, dy: float, dz: float, identity: float = 0.0) -> tuple[complex, complex, float]:
    radius = math.sqrt(dx * dx + dy * dy + dz * dz)
    if radius < 1e-12:
        raise VerificationRejected("Haldane grid touches a band crossing")
    # Match qgt.c's source convention: select the larger-norm lower-band
    # formula to avoid its complementary pole singularity.
    a_a, b_a = complex(dx, -dy), complex(-(dz + radius))
    a_b, b_b = complex(dz - radius), complex(dx, dy)
    norm_a = abs(a_a) ** 2 + abs(b_a) ** 2
    norm_b = abs(a_b) ** 2 + abs(b_b) ** 2
    if max(norm_a, norm_b) < 1e-24:
        raise VerificationRejected("Haldane lower-band eigenvector is undefined")
    if norm_a >= norm_b:
        a, b, norm = a_a, b_a, math.sqrt(norm_a)
    else:
        # At the south pole d=(0,0,-r), this branch is |0>, as required.
        a, b, norm = a_b, b_b, math.sqrt(norm_b)
    a, b = a / norm, b / norm
    return a, b, identity - radius


def lower_state(kx: float, ky: float, model: dict[str, float]) -> tuple[complex, complex, float]:
    return lower_state_from_d(*haldane_d(kx, ky, model))


def grid_points(size: int) -> list[tuple[float, float]]:
    # Match qgt_berry_grid: sample cell centers, avoiding high-symmetry seams.
    step = 2.0 * math.pi / size
    offset = 0.5 * step
    return [(ix * step + offset, iy * step + offset) for iy in range(size) for ix in range(size)]


def circuit_depth(operations: list[dict[str, Any]]) -> int:
    last_layer: dict[int, int] = {}
    depth = 0
    for operation in operations:
        layer = 1 + max((last_layer.get(target, 0) for target in operation["targets"]), default=0)
        for target in operation["targets"]:
            last_layer[target] = layer
        depth = max(depth, layer)
    return depth


def canonical_grid_metrics(challenge: dict[str, Any]) -> tuple[float, int]:
    size = challenge["grid"]["size"]
    states = [lower_state(kx, ky, challenge["model"])[:2] for kx, ky in grid_points(size)]
    min_gap = min(2.0 * math.sqrt(sum(value * value for value in haldane_d(kx, ky, challenge["model"])[0:3])) for kx, ky in grid_points(size))
    flux = 0.0
    for iy in range(size):
        for ix in range(size):
            at = iy * size + ix
            right = iy * size + ((ix + 1) % size)
            up = ((iy + 1) % size) * size + ix
            up_right = ((iy + 1) % size) * size + ((ix + 1) % size)
            product = overlap(list(states[at]), list(states[right])) * overlap(list(states[right]), list(states[up_right]))
            product *= overlap(list(states[up]), list(states[up_right])).conjugate() * overlap(list(states[at]), list(states[up])).conjugate()
            flux -= math.atan2(product.imag, product.real)
    return min_gap, int(round(flux / (2.0 * math.pi)))


def apply_gate(state: list[complex], gate: dict[str, Any], angle: float) -> None:
    name, targets = gate["gate"], gate["targets"]
    if name in {"h", "x", "y", "z", "s", "sdg", "rx", "ry", "rz", "phase"}:
        q = targets[0]
        if name == "h":
            matrix = ((1 / math.sqrt(2), 1 / math.sqrt(2)), (1 / math.sqrt(2), -1 / math.sqrt(2)))
        elif name == "x":
            matrix = ((0, 1), (1, 0))
        elif name == "y":
            matrix = ((0, -1j), (1j, 0))
        elif name == "z":
            matrix = ((1, 0), (0, -1))
        elif name == "s":
            matrix = ((1, 0), (0, 1j))
        elif name == "sdg":
            matrix = ((1, 0), (0, -1j))
        elif name == "rx":
            matrix = ((math.cos(angle / 2), -1j * math.sin(angle / 2)), (-1j * math.sin(angle / 2), math.cos(angle / 2)))
        elif name == "ry":
            matrix = ((math.cos(angle / 2), -math.sin(angle / 2)), (math.sin(angle / 2), math.cos(angle / 2)))
        elif name == "rz":
            matrix = ((complex(math.cos(angle / 2), -math.sin(angle / 2)), 0), (0, complex(math.cos(angle / 2), math.sin(angle / 2))))
        else:
            matrix = ((1, 0), (0, complex(math.cos(angle), math.sin(angle))))
        stride = 1 << q
        for base in range(0, len(state), 2 * stride):
            for offset in range(stride):
                i, j = base + offset, base + offset + stride
                x, y = state[i], state[j]
                state[i], state[j] = matrix[0][0] * x + matrix[0][1] * y, matrix[1][0] * x + matrix[1][1] * y
        return
    a, b = targets
    ma, mb = 1 << a, 1 << b
    for i in range(len(state)):
        if name == "cnot" and (i & ma):
            j = i ^ mb
            if i < j:
                state[i], state[j] = state[j], state[i]
        elif name == "cz" and (i & ma) and (i & mb):
            state[i] = -state[i]
        elif name == "swap" and ((i & ma) != 0) != ((i & mb) != 0):
            j = i ^ ma ^ mb
            if i < j:
                state[i], state[j] = state[j], state[i]


def proposal_state(proposal: dict[str, Any], kx: float, ky: float) -> list[complex]:
    state = [complex(1.0), complex(0.0)]
    inputs = {"kx": kx, "ky": ky}
    for operation in proposal["ansatz"]["operations"]:
        angle = eval_expr(operation["angle"], inputs, proposal["parameters"]) if "angle" in operation else 0.0
        if not math.isfinite(angle):
            raise VerificationRejected("proposal expression produced a non-finite angle")
        apply_gate(state, operation, angle)
    return state


def overlap(a: list[complex], b: list[complex]) -> complex:
    return sum(x.conjugate() * y for x, y in zip(a, b))


def verify(challenge: dict[str, Any], proposal: dict[str, Any]) -> dict[str, Any]:
    challenge = validate_challenge(challenge)
    proposal = validate_proposal(proposal, challenge)
    n = challenge["grid"]["size"]
    model = challenge["model"]
    states: list[list[list[complex]]] = []
    residuals: list[float] = []
    fidelities: list[float] = []
    overlaps: list[float] = []
    for iy in range(n):
        row = []
        for ix in range(n):
            step = 2.0 * math.pi / n
            kx, ky = ix * step + 0.5 * step, iy * step + 0.5 * step
            candidate = proposal_state(proposal, kx, ky)
            norm = math.sqrt(sum(abs(value) ** 2 for value in candidate))
            if not math.isfinite(norm) or abs(norm - 1.0) > 1e-8:
                raise VerificationRejected("candidate state is not finite and normalized")
            target_a, target_b, lower_energy = lower_state(kx, ky, model)
            dx, dy, dz, identity = haldane_d(kx, ky, model)
            energy = identity + dz * (abs(candidate[0]) ** 2 - abs(candidate[1]) ** 2) + 2 * (dx * (candidate[0].conjugate() * candidate[1]).real + dy * (candidate[0].conjugate() * candidate[1]).imag)
            fidelity = abs(target_a.conjugate() * candidate[0] + target_b.conjugate() * candidate[1]) ** 2
            residuals.append(abs(energy - lower_energy))
            fidelities.append(float(fidelity))
            row.append(candidate)
        states.append(row)
    for iy in range(n):
        for ix in range(n):
            state = states[iy][ix]
            overlaps.extend([
                abs(overlap(state, states[iy][(ix + 1) % n])),
                abs(overlap(state, states[(iy + 1) % n][ix])),
            ])
    chern_flux = 0.0
    for iy in range(n):
        for ix in range(n):
            u00, u10 = states[iy][ix], states[iy][(ix + 1) % n]
            u01, u11 = states[(iy + 1) % n][ix], states[(iy + 1) % n][(ix + 1) % n]
            product = overlap(u00, u10) * overlap(u10, u11) * overlap(u01, u11).conjugate() * overlap(u00, u01).conjugate()
            if abs(product) < challenge["target"]["overlap_min"]:
                raise VerificationRejected("neighbor overlap is below the challenge floor")
            chern_flux -= math.atan2(product.imag, product.real)
    chern = int(round(chern_flux / (2 * math.pi)))
    measured_depth = circuit_depth(proposal["ansatz"]["operations"])
    target = challenge["target"]
    max_residual, min_fidelity, min_overlap = max(residuals), min(fidelities), min(overlaps)
    if max_residual > target["energy_residual_max"] or min_fidelity < target["fidelity_min"] or min_overlap < target["overlap_min"] or chern != target["chern"]:
        raise VerificationRejected("physics verification target failed")
    operations = len(proposal["ansatz"]["operations"])
    score = (
        challenge["weights"]["energy"] * max_residual / target["energy_residual_max"]
        + challenge["weights"]["fidelity"] * (1 - min_fidelity) / max(1e-15, 1 - target["fidelity_min"])
        + challenge["weights"]["overlap"] * (1 - min_overlap)
        + challenge["weights"]["chern"] * abs(chern - target["chern"])
        + challenge["weights"]["operations"] * operations / challenge["limits"]["operations"]
        + challenge["weights"]["depth"] * measured_depth / challenge["limits"]["operations"]
    )
    return {"schema": "moonlab.arena.verification.v1", "accepted": True, "challenge_sha256": sha256(challenge), "proposal_sha256": sha256(proposal), "metrics": {"max_energy_residual": max_residual, "min_fidelity": min_fidelity, "min_neighbor_overlap": min_overlap, "chern": chern, "measured_gate_count": operations, "measured_depth": measured_depth}, "score": score}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    challenge = sub.add_parser("challenge")
    challenge.add_argument("--output", type=Path, required=True)
    run = sub.add_parser("verify")
    run.add_argument("--challenge", type=Path, required=True)
    run.add_argument("--proposal", type=Path, required=True)
    run.add_argument("--replay", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "challenge":
            args.output.write_bytes(canonical_bytes(default_challenge()))
            print(json.dumps({"challenge_sha256": sha256(default_challenge()), "output": str(args.output)}, sort_keys=True))
            return 0
        challenge_doc, proposal_doc = load_json(args.challenge), load_json(args.proposal)
        result = verify(challenge_doc, proposal_doc)
        if args.replay and result != verify(challenge_doc, proposal_doc):
            raise ArenaError("replay result differs from first verification")
        print(json.dumps(result, sort_keys=True, separators=(",", ":")))
        return 0
    except (ArenaError, OSError) as exc:
        print(f"moonlab-arena: REJECTED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
