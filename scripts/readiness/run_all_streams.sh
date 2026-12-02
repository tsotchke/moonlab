#!/usr/bin/env bash
# Unified readiness runner for all 13 Moonlab ICC release streams.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 -B "$SCRIPT_DIR/lib/stream_runner.py" "$@"
