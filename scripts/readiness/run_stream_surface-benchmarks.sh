#!/usr/bin/env bash
# Release stream readiness runner: surface-benchmarks
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 -B "$SCRIPT_DIR/lib/stream_runner.py" --stream surface-benchmarks "$@"
