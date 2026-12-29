#!/usr/bin/env bash
# Open the newest export-verified A-street model; this only uses the camera.
set -eo pipefail
PEOPLE_TRAINING_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PEOPLE_PREVIEW_MODEL="$(python3 -B - "$PEOPLE_TRAINING_DIR/latest_A.json" <<'PY'
import json
import sys
with open(sys.argv[1], encoding='utf8') as stream:
    state = json.load(stream)
if state.get('status') != 'export_verified_training_replay_only':
    raise SystemExit('模型尚未完成导出检查，请先等待训练检查完成。')
print(state['model'])
PY
)"
exec python3 -B "/home/mowen/桌面/newznzc_ws/src/competition/scripts/people_local.py" preview "$PEOPLE_PREVIEW_MODEL" "$@"
