#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""重新对准观察方向（不动车，只读定位）：用键盘把车开到识别点、原地转到相机对准目标，
在本窗口输入任务名回车，记录"当前朝向 - 到达方向"作为该任务的 offset_deg，写回任务路线。

    bash src/competition/run.sh view-teach [任务路线.yaml]
命令：任务名（如 building_C）= 记录；l = 列出全部任务及当前偏角；q = 保存退出
第一次保存前自动备份到 routes/backup/。
"""
from __future__ import division, print_function

import math
import os
import shutil
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from route_paths import ROUTE_1 as DEFAULT, ROUTE_2  # noqa: E402
NEAR = 0.03
COMMON_LAST = 4    # 逻辑点0～4两条路线共用（禁行牌在4）


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def arrival_headings(points):
    """每个逻辑点的到达方向：上一个不同位置的点 → 本点所在位置（与 cruise_tasks.build_plan 相同的分组）。"""
    groups = []
    for index, point in enumerate(points):
        if groups and math.hypot(point['x'] - groups[-1][0]['x'], point['y'] - groups[-1][0]['y']) < NEAR:
            groups[-1].append(point)
        else:
            groups.append([point])
    headings = {}
    for g, group in enumerate(groups):
        if g == 0:
            nxt = groups[1][0]
            heading = math.atan2(nxt['y'] - group[0]['y'], nxt['x'] - group[0]['x'])
        else:
            prev = groups[g - 1][0]
            heading = math.atan2(group[0]['y'] - prev['y'], group[0]['x'] - prev['x'])
            if group[0].get('reverse'):
                heading = wrap(heading + math.pi)
        for point in group:
            headings[point['logical_id']] = (heading, group[0])
    return headings


def find_task(points, task):
    for point in points:
        for view in point.get('task_views', []):
            if view.get('task') == task:
                return point, view
    return None, None


def apply_offset(points, task, pose_yaw):
    """返回 (旧偏角, 新偏角, 与点的距离m)；找不到任务返回 None。"""
    point, view = find_task(points, task)
    if point is None:
        return None
    heading, anchor = arrival_headings(points)[point['logical_id']]
    names = view.get('reference_points')
    if names:                       # 11-26：按参考路段方向记偏角（与 cruise_tasks 一致）
        ref = {p.get('point_name'): p for p in points}
        a, b = ref[names[0]], ref[names[1]]
        heading = math.atan2(b['y'] - a['y'], b['x'] - a['x'])
    old = float(view['offset_deg'])
    new = round(math.degrees(wrap(pose_yaw - heading)), 1)
    view['offset_deg'] = new
    return old, new, anchor


def save_yaml(path, data):
    temporary = path + '.writing'
    with open(temporary, 'w') as stream:
        yaml.safe_dump(data, stream, allow_unicode=True, default_flow_style=False)
    os.rename(temporary, path)


def main():
    path = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else DEFAULT)
    with open(path) as stream:
        data = yaml.safe_load(stream)
    points = data['points']
    tasks = [v['task'] for p in points for v in p.get('task_views', [])]
    import rospy
    from omni_ros import OmniDriver
    rospy.init_node('view_teach', disable_signals=True)
    driver = OmniDriver(control=False)
    print('路线：%s\n任务：%s' % (path, ' '.join(tasks)))
    while driver.pose() is None and not rospy.is_shutdown():
        time.sleep(0.2)
    backup = None
    reader = raw_input if sys.version_info[0] == 2 else input  # noqa: F821
    while True:
        try:
            line = reader('任务名 / l / q > ').strip()
        except (EOFError, KeyboardInterrupt):
            line = 'q'
        if line == 'q':
            break
        if line == 'l':
            for p in points:
                for v in p.get('task_views', []):
                    print('  点%-2d %-16s 偏角 %6.1f°' % (p['logical_id'], v['task'], float(v['offset_deg'])))
            continue
        if line not in tasks:
            print('  没有这个任务；可用：%s' % ' '.join(tasks))
            continue
        pose = driver.pose()
        result = apply_offset(points, line, pose[2])
        old, new, anchor = result
        distance = math.hypot(pose[0] - anchor['x'], pose[1] - anchor['y'])
        print('  %s：偏角 %.1f° → %.1f°（车离该识别点 %.0fcm%s）' % (
            line, old, new, distance * 100, '，偏远，确认车停在识别点上' if distance > 0.15 else ''))
        if backup is None:
            backup_dir = os.path.join(os.path.dirname(path), 'backup')
            if not os.path.isdir(backup_dir):
                os.makedirs(backup_dir)
            backup = os.path.join(backup_dir, os.path.basename(path)[:-5] + '_before_view_teach_' +
                                  time.strftime('%Y%m%d_%H%M%S') + '.yaml')
            shutil.copy2(path, backup)
            print('  已备份：%s' % backup)
        save_yaml(path, data)
        print('  已保存')
        point, _ = find_task(points, line)
        if point['logical_id'] <= COMMON_LAST and os.path.abspath(path) != os.path.abspath(ROUTE_2) \
                and os.path.exists(ROUTE_2):
            # 共同段：路线2必须同步，否则禁行牌处无法分岔
            with open(ROUTE_2) as stream:
                other = yaml.safe_load(stream)
            target = [v for p in other['points'] if p['logical_id'] == point['logical_id']
                      for v in p.get('task_views', []) if v['task'] == line]
            if target:
                if not getattr(main, 'route2_backup', None):
                    main.route2_backup = os.path.join(os.path.dirname(ROUTE_2), 'backup', os.path.basename(ROUTE_2)[:-5] +
                                                      '_before_view_teach_' + time.strftime('%Y%m%d_%H%M%S') + '.yaml')
                    shutil.copy2(ROUTE_2, main.route2_backup)
                target[0]['offset_deg'] = new
                save_yaml(ROUTE_2, other)
                print('  共同段：路线2的 %s 已同步为 %.1f°' % (line, new))
    print('退出。%s' % ('改动已保存，旧版在 ' + backup if backup else '没有改动'))


if __name__ == '__main__':
    main()
