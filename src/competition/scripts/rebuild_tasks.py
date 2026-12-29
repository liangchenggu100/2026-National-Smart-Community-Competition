#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""重教点后生成任务路线：沿用旧任务路线的任务/转向定义，只换坐标。

    run.sh rebuild-tasks <新教的原始点.yaml> <旧任务路线_tasks.yaml> <输出_tasks.yaml>

新原始点必须按逻辑编号 0..N-1 依次记录（第 i 个记录 = logical_id i），点数与旧任务路线一致。
同位置的点（旧路线 review.coordinate_normalizations 里的 point→anchor，如掉头前后）坐标取 anchor 的。
不覆盖已存在的输出文件。
"""
from __future__ import print_function

import copy
import hashlib
import math
import os
import sys

import yaml


def sha256(path):
    with open(path, 'rb') as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def rebuild(raw_points, template):
    """返回 (新任务路线字典, 提示列表)。"""
    tasks = template['points']
    ids = [p.get('logical_id') for p in tasks]
    count = max(ids) + 1
    if len(raw_points) != count:
        raise ValueError('新教点 %d 个，旧任务路线逻辑点 %d 个（0..%d），必须一一对应' %
                         (len(raw_points), count, count - 1))
    anchors = {}
    for item in (template.get('review') or {}).get('coordinate_normalizations', []):
        anchors[int(item['point'])] = int(item['anchor'])
    notes = []
    coords = {}
    for i, raw in enumerate(raw_points):
        coords[i] = (round(float(raw['x']), 4), round(float(raw['y']), 4))
    for point, anchor in sorted(anchors.items()):
        distance = math.hypot(coords[point][0] - coords[anchor][0], coords[point][1] - coords[anchor][1])
        notes.append('点%d 与点%d 同位置（相距 %.1fcm），用点%d 坐标' % (point, anchor, distance * 100, anchor))
        if distance > 0.25:
            notes.append('  ⚠ 点%d 与点%d 相距超过 25cm，检查是否记错顺序' % (point, anchor))
        coords[point] = coords[anchor]
    out = copy.deepcopy(template)
    moved = []
    for point in out['points']:
        lid = point['logical_id']
        old = (point['x'], point['y'])
        point['x'], point['y'] = coords[lid]
        moved.append((lid, math.hypot(old[0] - point['x'], old[1] - point['y'])))
    for lid, distance in moved:
        if distance > 0.30:
            notes.append('  ⚠ 逻辑点%d 比旧路线移动 %.0fcm，确认没有记错顺序' % (lid, distance * 100))
    notes.append('与旧路线相比，坐标平均移动 %.1fcm，最大 %.1fcm（逻辑点%d）' % (
        sum(d for _, d in moved) / len(moved) * 100, max(d for _, d in moved) * 100,
        max(moved, key=lambda m: m[1])[0]))
    return out, notes


def main(argv):
    if len(argv) != 4:
        print(__doc__)
        return 2
    raw_path, template_path, out_path = [os.path.abspath(a) for a in argv[1:]]
    if os.path.exists(out_path):
        print('输出文件已存在，不覆盖：%s' % out_path)
        return 1
    with open(raw_path) as stream:
        raw = yaml.safe_load(stream)
    with open(template_path) as stream:
        template = yaml.safe_load(stream)
    try:
        out, notes = rebuild(raw['points'], template)
    except ValueError as error:
        print(error)
        return 1
    out['name'] = os.path.splitext(os.path.basename(out_path))[0]
    out['raw_samples'] = raw_path
    out['raw_samples_sha256'] = sha256(raw_path)
    out['task_source'] = template_path
    out['task_source_sha256'] = sha256(template_path)
    out.pop('raw_samples_backup', None)
    review = out.setdefault('review', {})
    review['ground_test_status'] = 'pending'
    with open(out_path, 'w') as stream:
        yaml.safe_dump(out, stream, allow_unicode=True, default_flow_style=False)
    for note in notes:
        print(note)
    print('已生成：%s' % out_path)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
