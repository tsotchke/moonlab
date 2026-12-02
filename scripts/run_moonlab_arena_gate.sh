#!/usr/bin/env bash
# Fail-closed local ICC evidence producer for the v1.3.0 arena vertical slice.
# This is intentionally a CPU/local gate; it makes no hosted, signing, sandbox,
# leaderboard, or hardware claim.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

TRACE_DIR="$REPO_ROOT/scripts/icc_traces"
TRACE="$TRACE_DIR/moonlab_arena.jsonl"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/moonlab-arena.XXXXXX")"
LANE_COMPLETE=0

cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

identity_json() {
  python3 "$REPO_ROOT/scripts/moonlab_source_identity.py" --repo-root "$REPO_ROOT"
}

read_identity() {
  local payload="$1"
  IFS=$'\t' read -r SOURCE_GIT_HEAD SOURCE_GIT_TREE SOURCE_DIRTY SOURCE_FINGERPRINT \
    < <(python3 - "$payload" <<'PY'
import json
import sys
identity = json.loads(sys.argv[1])
print("\t".join((identity["git_head"], identity["git_tree"],
                  str(identity["dirty"]).lower(), identity["source_fingerprint"])))
PY
  )
}

mkdir -p "$TRACE_DIR"
: > "${TRACE:?TRACE must be set}"
SOURCE_START_JSON="$(identity_json)"
read_identity "$SOURCE_START_JSON"
if [ "$SOURCE_DIRTY" != "false" ]; then
  echo "arena evidence requires a clean worktree; no PASS trace was emitted" >&2
  exit 2
fi

emit() {
  python3 - "$1" "$2" "$3" "$SOURCE_GIT_HEAD" "$SOURCE_GIT_TREE" \
    "$SOURCE_FINGERPRINT" >> "${TRACE:?TRACE must be set}" <<'PY'
import datetime
import json
import sys
name, status, detail, head, tree, fingerprint = sys.argv[1:]
print(json.dumps({
    "kind": "moonlab_arena",
    "name": name,
    "status": status,
    "value": status,
    "detail": detail,
    "git_head": head,
    "git_tree": tree,
    "dirty": False,
    "source_fingerprint": fingerprint,
    "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}, sort_keys=True))
PY
}

on_exit() {
  status=$?
  trap - EXIT
  if [ "$LANE_COMPLETE" -eq 0 ]; then
    emit arena_completion FAIL "arena gate aborted before completion (exit $status)"
  fi
  cleanup
  exit "$status"
}
trap on_exit EXIT

python3 -m unittest discover -s "$REPO_ROOT/tests/release" -p "test_moonlab_arena.py"

CHALLENGE="$TMP_DIR/challenge.json"
PROPOSAL="$TMP_DIR/proposal.json"
python3 "$REPO_ROOT/scripts/moonlab_arena.py" challenge --output "$CHALLENGE" >/dev/null
python3 - "$CHALLENGE" "$PROPOSAL" <<'PY'
import json
import sys
from pathlib import Path

sys.path.insert(0, "tests/release")
from test_moonlab_arena import exact_haldane_proposal  # noqa: E402

challenge_path, proposal_path = map(Path, sys.argv[1:])
challenge = json.loads(challenge_path.read_text(encoding="utf-8"))
proposal_path.write_text(json.dumps(exact_haldane_proposal(challenge), sort_keys=True), encoding="utf-8")
PY

RESULT="$(python3 "$REPO_ROOT/scripts/moonlab_arena.py" verify \
  --challenge "$CHALLENGE" --proposal "$PROPOSAL" --replay)"
python3 - "$RESULT" "$CHALLENGE" <<'PY'
import json
import math
import sys
from pathlib import Path

result = json.loads(sys.argv[1])
challenge = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
metrics = result.get("metrics", {})
if not result.get("accepted") or challenge["grid"]["size"] != 16:
    raise SystemExit("arena CLI did not accept the 16x16 challenge")
required = ("max_energy_residual", "min_fidelity", "min_neighbor_overlap", "chern",
            "measured_gate_count", "measured_depth")
if any(key not in metrics for key in required):
    raise SystemExit("arena verification omitted a required metric")
if any(not math.isfinite(float(metrics[key])) for key in required if key != "chern"):
    raise SystemExit("arena verification produced a nonfinite metric")
if metrics["chern"] != challenge["target"]["chern"] or metrics["measured_gate_count"] <= 0 or metrics["measured_depth"] <= 0:
    raise SystemExit("arena verification metrics failed the contract")
PY

if [ "${MOONLAB_ARENA_INJECT_FAILURE:-0}" = "1" ]; then
  echo "injected arena gate failure for cleanup-path testing" >&2
  exit 97
fi

SOURCE_END_JSON="$(identity_json)"
read_identity "$SOURCE_END_JSON"
if [ "$SOURCE_DIRTY" != "false" ] || [ "$SOURCE_GIT_HEAD" != "$(printf '%s' "$SOURCE_START_JSON" | python3 -c 'import json,sys; print(json.load(sys.stdin)["git_head"])')" ] || [ "$SOURCE_FINGERPRINT" != "$(printf '%s' "$SOURCE_START_JSON" | python3 -c 'import json,sys; print(json.load(sys.stdin)["source_fingerprint"])')" ]; then
  echo "source changed during arena gate" >&2
  exit 2
fi

emit arena_ir_indexed PASS "focused ChallengeSpec and declarative proposal IR tests passed"
emit strict_admission_tests PASS "malformed, duplicate, nonfinite, angle, qubit, and budget cases rejected"
emit cpu_haldane_verifier PASS "deterministic CPU Haldane lower-band verification accepted"
emit grid_16_half_step PASS "default challenge verified on the 16x16 half-step grid"
emit physics_gates PASS "finite normalized states, residual, fidelity, overlap, and FHS Chern gates passed"
emit gate_depth_accounting PASS "verification reported measured gate count and ordered circuit depth"
emit replay_equality PASS "CLI replay produced the same verification result"
emit cli_challenge_verify PASS "challenge generation and verify CLI round-trip passed"
emit malformed_inputs_rejected PASS "negative admission tests rejected malformed, tampered, nonfinite, and over-budget inputs"
emit arena_completion PASS "local v1.3.0 arena vertical slice complete; hosted and hardware claims excluded"
LANE_COMPLETE=1
