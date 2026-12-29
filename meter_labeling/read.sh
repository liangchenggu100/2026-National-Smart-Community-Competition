#!/usr/bin/env bash
set -euo pipefail
meter_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 -B "$meter_dir/read_pointers.py" "$@"
