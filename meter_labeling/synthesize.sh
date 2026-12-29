#!/usr/bin/env bash
set -euo pipefail
METER_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 -B "$METER_DIR/synthesize_pointers.py" "$@"
