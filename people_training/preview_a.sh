#!/usr/bin/env bash
# Compatibility entry: prefer the verified joint model once one is available.
set -eo pipefail
PEOPLE_TRAINING_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$PEOPLE_TRAINING_DIR/latest_people.json" ]]; then
    exec bash "$PEOPLE_TRAINING_DIR/preview_people.sh" "$@"
fi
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
exec python3 -B "${PEOPLE_TRAINING_DIR}/../src/competition/scripts/people_local.py" preview "$PEOPLE_PREVIEW_MODEL" "$@"
