#!/usr/bin/env bash
# 人偶预填标注核对。省略组号显示各组进度和可复制的命令。
set -eo pipefail
WS="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
D="$WS/src/competition/datasets/01_人偶数量"
A="$WS/people_training/annotations"
case "${1:-}" in
  1) exec bash "$WS/src/competition/run.sh" people-label "$D/A街区/现场纠错/20261122_121434_live" --district A --part 2 --output "$A/A_live_fix_20261122_121434/annotations.json" ;;
  2) exec bash "$WS/src/competition/run.sh" people-label "$D/B街区/第1部分/20261122_093935_yunc7abq" --district B --part 1 --output "$A/B_part_1_20261122_093935_yunc7abq/annotations.json" ;;
  3) exec bash "$WS/src/competition/run.sh" people-label "$D/B街区/第2部分/20261122_094229_ml4iif_y" --district B --part 2 --output "$A/B_part_2_20261122_094229_ml4iif_y/annotations.json" ;;
  4) exec bash "$WS/src/competition/run.sh" people-label "$D/B街区/第3部分/20261122_094440_07kizc6b" --district B --part 3 --output "$A/B_part_3_20261122_094440_07kizc6b/annotations.json" ;;
  5) exec bash "$WS/src/competition/run.sh" people-label "$D/现场纠错/20261122_132802_live" --district A --part 1 --output "$A/live_fix_20261122_132802/annotations.json" ;;
  *) python3 - "$A" <<'PY'
import json, sys
names = [('1 A街纠错帧', 'A_live_fix_20261122_121434'), ('2 B街第1部分', 'B_part_1_20261122_093935_yunc7abq'),
         ('3 B街第2部分', 'B_part_2_20261122_094229_ml4iif_y'), ('4 B街第3部分', 'B_part_3_20261122_094440_07kizc6b'),
         ('5 新模型现场纠错65帧', 'live_fix_20261122_132802')]
for title, folder in names:
    d = json.load(open('%s/%s/annotations.json' % (sys.argv[1], folder)))
    done = sum(e['reviewed'] for e in d['images'])
    print('%s：已确认 %d/%d 张' % (title, done, len(d['images'])))
PY
     printf '核对第5组：bash %q 5\n' "$WS/people_training/review.sh"
     printf '核对其他组时，把命令末尾的 5 换成对应组号。\n' ;;
esac
