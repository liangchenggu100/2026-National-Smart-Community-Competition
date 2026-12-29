#!/usr/bin/env bash
# Open the export-verified joint A/B mannequin model. No motion commands.
set -eo pipefail
PEOPLE_TRAINING_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PEOPLE_PREVIEW_INDEX="$PEOPLE_TRAINING_DIR/latest_people.json"
if [[ "${1:-}" == --all-1122b ]]; then
    PEOPLE_PREVIEW_INDEX="$PEOPLE_TRAINING_DIR/candidate_all_1122b.json"
    shift
    echo '11-22 第二轮：全部282张联合续训候选（含65帧现场纠错）。'
elif [[ "${1:-}" == --all-1122 ]]; then
    PEOPLE_PREVIEW_INDEX="$PEOPLE_TRAINING_DIR/candidate_all_1122.json"
    shift
    echo '11-22 全部217张联合续训候选（含真人误框/遮挡纠错）。'
elif [[ "${1:-}" == --a2-occlusion ]]; then
    PEOPLE_PREVIEW_INDEX="$PEOPLE_TRAINING_DIR/candidate_A2_1122.json"
    shift
    echo 'A2 遮挡补强版：请用于 A 街区第 2 部分的遮挡场景。'
fi
PEOPLE_PREVIEW_CONFIG="$(python3 -B - "$PEOPLE_PREVIEW_INDEX" <<'PY'
import json
import sys
with open(sys.argv[1], encoding='utf8') as stream:
    state = json.load(stream)
if state.get('status') != 'export_verified_training_replay_only':
    raise SystemExit('模型尚未完成导出检查，请等待训练检查完成。')
confidence = state.get('recommended_confidence', 0.25)
if not 0 < float(confidence) <= 1:
    raise SystemExit('latest_people.json中的recommended_confidence无效。')
print('%s\t%s' % (state['model'], confidence))
PY
)"
IFS=$'\t' read -r PEOPLE_PREVIEW_MODEL PEOPLE_PREVIEW_CONFIDENCE <<< "$PEOPLE_PREVIEW_CONFIG"
exec python3 -B "${PEOPLE_TRAINING_DIR}/../src/competition/scripts/people_local.py" preview "$PEOPLE_PREVIEW_MODEL" --confidence "$PEOPLE_PREVIEW_CONFIDENCE" "$@"
