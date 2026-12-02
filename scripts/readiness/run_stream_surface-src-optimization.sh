#!/usr/bin/env bash
# Release stream readiness runner: surface-src-optimization
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 -B "$SCRIPT_DIR/lib/stream_runner.py" --stream surface-src-optimization "$@"
