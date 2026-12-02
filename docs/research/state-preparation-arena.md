# Moonlab state-preparation arena (introduced in v1.3.0)

The first arena slice (shipped in v1.3.0, retained in current v1.4.0 per
`VERSION.txt`, and implemented in `scripts/moonlab_arena.py`) is local
and verifier-first. It accepts no executable submission code: a proposal
is canonical JSON containing a bounded gate list and a small typed
arithmetic expression tree. Expressions in `scripts/moonlab_arena.py`
may use $k_x$, $k_y$, declared parameters, constants, arithmetic, and
elementary trigonometric functions. Unknown keys, duplicate JSON keys,
non-finite values, unsupported gates, and resource-limit violations are
rejected before scoring.

## Haldane challenge

Generate the default challenge with:

```sh
python3 scripts/moonlab_arena.py challenge --output /tmp/haldane-challenge.json
```

The challenge fixes a gapped Haldane model and a 16×16 Brillouin-zone grid. A
proposal prepares one lower-band state at every grid point. Grid coordinates
use cell centers, `k = (i + 1/2) * 2π/N`, matching Moonlab's
`qgt_berry_grid` convention and avoiding high-symmetry seams. The CPU verifier
checks finite normalization, lower-band energy residual, lower-band fidelity,
gauge-invariant neighbor overlaps, and the FHS Chern target. It also measures
operation count and depth against the declared limits. A failed physics,
replay, or budget gate receives no score.

Verification is deterministic and replayable:

```sh
python3 scripts/moonlab_arena.py verify \
  --challenge /tmp/haldane-challenge.json \
  --proposal proposal.json \
  --replay
```

The report contains canonical challenge/proposal hashes, measured metrics, and
one scalar score using the challenge's explicit weights. The CPU verifier is
authoritative. Hosted leaderboards, signing, sandboxed code execution, and
hardware adapters are intentionally outside this first slice.
