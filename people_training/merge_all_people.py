#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""合并全部已确认的人偶标注（11-22）：原161张联合集 + A2遮挡12张 + 现场纠错帧 + B区新36张。

    python3 people_training/merge_all_people.py [--output 合并标注.json]
任何一份有未按N确认的图片都会拒绝合并；源标注不修改，原图只读。
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'src/competition/scripts'))
from mission_io import atomic_json  # noqa: E402

A = ROOT / 'annotations'
SOURCES = [
    A / 'AB_occlusion_A_20261121/annotations.json',              # 161 张，已含逐图 source_district/part
    A / 'A_part_2_20261122_081405_bxvf18m7/training_annotations.json',
    A / 'A_live_fix_20261122_121434/annotations.json',
    A / 'B_part_1_20261122_093935_yunc7abq/annotations.json',
    A / 'B_part_2_20261122_094229_ml4iif_y/annotations.json',
    A / 'B_part_3_20261122_094440_07kizc6b/annotations.json',
    A / 'live_fix_20261122_132802/annotations.json',              # 新候选现场纠错 65 帧（A/B 混合，分区记 A1 仅作分组）
]
LABELS = ['community', 'non_community', 'back']


def merge(sources):
    images, seen, groups, problems = [], set(), [], []
    for path in sources:
        data = json.loads(path.read_text(encoding='utf8'))
        if data.get('format') != 'people_boxes_v1' or data.get('labels') != LABELS:
            raise ValueError('格式/类别不符：%s' % path)
        pending = sum(1 for e in data['images'] if e.get('reviewed') is not True)
        if pending:
            problems.append('%s：还有 %d/%d 张未按N确认' % (path.parent.name, pending, len(data['images'])))
            continue
        groups.append(data['split_group'])
        for entry in data['images']:
            entry = dict(entry)
            entry.setdefault('source_district', data.get('district'))
            entry.setdefault('source_part', data.get('part'))
            entry.setdefault('source_split_group', data['split_group'])
            if entry['sha256'] in seen:
                continue  # 同一原图已在前面的集合里（如 A2 已并入 161 张时），保留先出现的标注
            seen.add(entry['sha256'])
            images.append(entry)
    if problems:
        raise ValueError('\n'.join(problems))
    parts = {}
    for entry in images:
        parts.setdefault(entry['source_district'], set()).add(entry['source_part'])
    parts = {k: sorted(v) for k, v in sorted(parts.items())}
    return {'format': 'people_boxes_v1', 'session': str(A / 'AB_all_20261122b'), 'district': 'A+B',
            'part': parts, 'parts': parts, 'parts_by_district': parts, 'labels': LABELS,
            'split_group': 'AB_all_20261122b', 'source_split_groups': groups,
            'source_annotations': [str(p) for p in sources],
            'sources': [{'annotations': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                        for p in sources],
            'note': '全部已确认人偶标注合并训练；均为训练数据，不是独立测试集',
            'images': images}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=str(A / 'AB_all_20261122b/annotations.json'))
    args = parser.parse_args()
    try:
        data = merge(SOURCES)
    except ValueError as error:
        print('不能合并：\n' + str(error))
        return 1
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, data)
    counts = Counter(o['label'] for e in data['images'] for o in e['objects'])
    print('合并 %d 张，框 %s，分区 %s：%s' % (len(data['images']), dict(counts), data['parts'], args.output))
    return 0


if __name__ == '__main__':
    sys.exit(main())
