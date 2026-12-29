#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用路线1（11-20 重教、已实车验收）的坐标拼出路线2任务路线。

    python3 scripts/build_route2.py [--output routes/route_2_fused_20261123_tasks.yaml]

依据：线路1和线路2识别点介绍_20261115.txt 第三节。路线2除了 A/B 间道路东段（逻辑14、15）和
中路北行的一个通过点（逻辑10）外，所有位置都是路线1走过的同一地点（反方向经过），
因此直接复用路线1坐标；14/15/10 取 11-19 路线2教点坐标，并减去该次教点相对路线1的平均偏差
（由两条路线共有的其余点算出，约 +9cm y）。11-19 教的 25→26 段坐标错误（2.8m 直线穿墙），
现由路线1末段（东南路口→车位→泊车）替代。
观察方向（task_views）、掉头/拐弯标记沿用路线2原任务路线；共同段0～4完全复制路线1（含观察方向）。
"""
import argparse
import copy
import math
from pathlib import Path

import yaml

ROUTES = Path(__file__).resolve().parent.parent / 'routes'
ROUTE1 = ROUTES / 'route_1_reteach_20261120_tasks.yaml'
ROUTE2 = ROUTES / 'route_2_fused_20261123_tasks.yaml'
ROUTE2_FALLBACK = ROUTES / 'route_2_reteach_full_20261119_tasks.yaml'
OUTPUT = ROUTES / 'route_2_fused_20261123_tasks.yaml'
# 路线2逻辑点 -> 路线1逻辑点（同一地点）
SAME_PLACE = {5: 15, 6: 14, 7: 13, 8: 12, 9: 11, 11: 8, 12: 8, 13: 7, 16: 7, 17: 10, 18: 11, 19: 18,
              20: 19, 21: 20, 22: 21, 23: 22, 24: 23, 25: 24, 26: 25, 27: 26, 28: 27}
# 活动路线2的B2/C共位段在路线1逻辑点8；不能按旧分支模板的独立点坐标覆盖。
# 只用 11-19 教点坐标（减去平均偏差）的点
FROM_BRANCH = (10, 14, 15)
# 计算 11-19 教点平均偏差时用的点（中段，排除末段错点和偏差大的 14）
BIAS_POINTS = (5, 6, 7, 8, 9, 11, 13, 16, 17, 18)


TAIL_FROM_R2 = 19          # 路线2从逻辑点19起直接复制路线1逻辑点18～27（含停车区双观察点）
TAIL_FROM_R1 = 18


def build(route1, route2, output_name=None):
    r1 = {p['logical_id']: p for p in route1['points']}
    r2 = {p['logical_id']: p for p in route2['points'] if p['logical_id'] < TAIL_FROM_R2}
    dx = sum(r2[i]['x'] - r1[SAME_PLACE[i]]['x'] for i in BIAS_POINTS) / len(BIAS_POINTS)
    dy = sum(r2[i]['y'] - r1[SAME_PLACE[i]]['y'] for i in BIAS_POINTS) / len(BIAS_POINTS)
    points, notes = [], []
    for lid in sorted(r2):
        if lid <= 4:
            point = copy.deepcopy(r1[lid])
        else:
            point = copy.deepcopy(r2[lid])
            if lid in SAME_PLACE:
                source = r1[SAME_PLACE[lid]]
                point['x'], point['y'] = source['x'], source['y']
                point['position_source'] = 'route_1_logical_%d' % SAME_PLACE[lid]
            elif lid in FROM_BRANCH:
                point['x'], point['y'] = round(point['x'] - dx, 4), round(point['y'] - dy, 4)
                point['position_source'] = 'route_2_20261119_minus_bias'
            else:
                raise ValueError('路线2逻辑点%d没有坐标来源' % lid)
        points.append(point)
    for lid in sorted(k for k in r1 if k >= TAIL_FROM_R1):
        point = copy.deepcopy(r1[lid])
        point['logical_id'] = TAIL_FROM_R2 + lid - TAIL_FROM_R1
        point['position_source'] = 'route_1_logical_%d' % lid
        points.append(point)
    notes.append('11-19 路线2教点相对路线1平均偏差 dx=%.1fcm dy=%.1fcm，已从点 %s 减去' % (
        dx * 100, dy * 100, ','.join(map(str, FROM_BRANCH))))
    out = {k: v for k, v in route2.items() if k not in ('points', 'review', 'name')}
    out.update(name=output_name or OUTPUT.stem, points=points, built_by='scripts/build_route2.py',
               route_1_source=str(ROUTE1), route_2_template=str(ROUTE2),
               common_points='0-4 与路线1完全相同；巡航在逻辑点4按禁行牌选路',
               review={'ground_test_status': 'pending', 'notes': notes})
    return out, notes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--route1', type=Path, default=ROUTE1)
    args = parser.parse_args()
    route1 = yaml.safe_load(args.route1.read_text(encoding='utf-8'))
    route2_template = ROUTE2 if ROUTE2.exists() else ROUTE2_FALLBACK
    route2 = yaml.safe_load(route2_template.read_text(encoding='utf-8'))
    out, notes = build(route1, route2, args.output.stem)
    out['route_1_source'] = str(args.route1)
    if args.output.exists():
        backup = ROUTES / 'backup' / (args.output.stem + '_before_rebuild.yaml')
        backup.write_bytes(args.output.read_bytes())
        print('旧文件已备份：%s' % backup)
    args.output.write_text(yaml.safe_dump(out, allow_unicode=True, default_flow_style=False, sort_keys=False),
                           encoding='utf-8')
    for note in notes:
        print(note)
    print('已生成：%s（%d 个逻辑点）' % (args.output, len(out['points'])))


if __name__ == '__main__':
    main()
