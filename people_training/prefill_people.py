#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""给未标注的人偶场次预填模型框（未确认 reviewed=False），用户在 people-label 窗口逐张核对。

    python3 people_training/prefill_people.py <场次目录> --district A|B --part N --output <标注.json>
              [--drop-above Y]   去掉框底边高于 Y 像素的预测（远处真人，可选）
已存在的标注文件不覆盖。框来自当前默认模型（latest_people.json，置信度0.50、同列去重）。
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/competition/scripts'))
import cv2  # noqa: E402
import people_label  # noqa: E402
import people_local  # noqa: E402
from mission_io import atomic_json  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session')
    parser.add_argument('--district', choices=['A', 'B'], required=True)
    parser.add_argument('--part', type=int, required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--drop-above', type=float, default=None)
    parser.add_argument('--index', default='latest_people.json', help='people_training 下的模型索引')
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise SystemExit('标注已存在，不覆盖：%s' % output)
    data, _ = people_label.prepare(args.session, args.district, args.part, str(output))
    index = json.loads((ROOT / 'people_training' / args.index).read_text(encoding='utf8'))
    model, meta = people_local.load_model(index['model'])
    confidence = float(index.get('recommended_confidence', .5))
    dropped = 0
    for entry in data['images']:
        frame = cv2.imread(entry['image'])
        found, _ = people_local.detections(model, frame, meta['image_size'], confidence, unique_x=True)
        for item in found:
            if args.drop_above is not None and item['bbox'][3] < args.drop_above:
                dropped += 1
                continue
            entry['objects'].append({'label': item['label'],
                                     'bbox': [int(round(v)) for v in item['bbox']]})
        entry['reviewed'] = False
    data['prefill'] = {'model': index['model'], 'confidence': confidence,
                       'deduplication': 'one_detection_per_horizontal_column',
                       'dropped_far_boxes': dropped,
                       'note': '模型预填，未经人工确认；按N确认后才算标全'}
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(str(output), data)
    print('预填 %d 张，%d 框（去掉远处框 %d）：%s' % (
        len(data['images']), sum(len(e['objects']) for e in data['images']), dropped, output))


if __name__ == '__main__':
    main()
