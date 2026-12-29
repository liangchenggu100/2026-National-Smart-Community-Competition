#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""只重教个别点：用键盘把车开到新位置，停稳后输入英文点名并确认，只更新该点的 x/y。

    bash src/competition/run.sh fix-point --list
    bash src/competition/run.sh fix-point [英文点名]  # 例如 bike 或 bike_2

  - 同名表示同一物理点，跨路线或多次经过时一起更新；确认前显示全部影响范围。
  - 不改任务、朝向字段或点序；会话中每份路线首次写入前先备份到 routes/backup/。
命令：英文短名（如 bike、bike_2）、旧点号（如 12 或 r2 14）、l 列出、q 退出。
"""
from __future__ import division, print_function

import argparse
from collections import OrderedDict
import math
import os
import re
import shutil
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROUTES = os.path.join(HERE, '..', 'routes')
from route_paths import ROUTE_1, ROUTE_2  # noqa: E402
SAME = 0.005      # 核对同名位置及兼容旧路线的共位容差
POINT_NAME = re.compile(r'\A[a-z][a-z0-9_]*\Z')


def load(path):
    with open(path) as stream:
        return yaml.safe_load(stream)


def save(path, data, backed_up):
    if path not in backed_up:
        backup = os.path.join(ROUTES, 'backup', os.path.basename(path)[:-5] + '_before_fix_point_' +
                              time.strftime('%Y%m%d_%H%M%S') + '.yaml')
        shutil.copy2(path, backup)
        backed_up[path] = backup
        print('  已备份：%s' % backup)
    temporary = path + '.writing'
    with open(temporary, 'w') as stream:
        yaml.safe_dump(data, stream, allow_unicode=True, default_flow_style=False)
    os.rename(temporary, path)


def named_points(routes):
    names = OrderedDict()
    for index, route in enumerate(routes):
        for point in route['points']:
            name = point.get('point_name')
            if name is None:
                continue
            if (not isinstance(name, (type(''), type(u''))) or not POINT_NAME.match(name) or name in ('l', 'q')):
                raise ValueError('路线%d 点%d 的 point_name 无效：%r' % (index + 1, point['logical_id'], name))
            members = names.setdefault(name, [])
            if members:
                anchor = members[0][1]
                if math.hypot(point['x'] - anchor['x'], point['y'] - anchor['y']) >= SAME:
                    raise ValueError('点名 %s 对应不同位置，未更新路线' % name)
            members.append((index, point))
    return names


def affected_points(routes, route_index, logical_id):
    target = next((p for p in routes[route_index]['points'] if p['logical_id'] == logical_id), None)
    if target is None:
        raise ValueError('路线%d 没有点%d' % (route_index + 1, logical_id))
    if target.get('point_name'):
        return named_points(routes)[target['point_name']]
    members = []
    for index, route in enumerate(routes):
        for point in route['points']:
            if not point.get('point_name') and math.hypot(point['x'] - target['x'], point['y'] - target['y']) < SAME:
                members.append((index, point))
    return members


def resolve_point(routes, query):
    words = query.lower().split()
    if len(words) == 1 and not words[0].isdigit():
        members = named_points(routes).get(words[0])
        if not members:
            raise ValueError('找不到点名 %s；输入 l 查看点名' % words[0])
        index, point = members[0]
        return index, point['logical_id']
    if len(words) == 1 and words[0].isdigit():
        index, logical_id = 0, int(words[0])
    elif len(words) == 2 and words[0] in ('r1', 'r2') and words[1].isdigit():
        index, logical_id = int(words[0][1]) - 1, int(words[1])
    else:
        raise ValueError('输入英文点名（如 plate2）或旧点号（如 r2 14）')
    affected_points(routes, index, logical_id)
    return index, logical_id


def apply_fix(routes, route_index, logical_id, x, y):
    """只改选中物理点的 x/y，返回 [(路线序号, 点号, 移动距离m)]。"""
    changed = []
    for index, point in affected_points(routes, route_index, logical_id):
        changed.append((index, point['logical_id'], math.hypot(x - point['x'], y - point['y'])))
        point['x'], point['y'] = round(x, 4), round(y, 4)
    return changed


def point_ref(index, point):
    return 'r%d:%d' % (index + 1, point['logical_id'])


def describe(routes):
    print('英文点名         坐标 (x, y)        路线:点号                 任务')
    for name, members in named_points(routes).items():
        anchor = members[0][1]
        refs = ' '.join(point_ref(index, point) for index, point in members)
        tasks = sorted(set(view['task'] for _, point in members for view in point.get('task_views', [])))
        print('  %-14s (%7.4f, %7.4f)  %-25s %s' % (name, anchor['x'], anchor['y'], refs, ', '.join(tasks)))
    for index, route in enumerate(routes):
        for point in route['points']:
            if not point.get('point_name'):
                print('  %-14s (%7.4f, %7.4f)  %s' % ('未命名', point['x'], point['y'], point_ref(index, point)))


def confirm_fix(routes, route_index, logical_id, x, y, reader):
    members = affected_points(routes, route_index, logical_id)
    print('将更新 %s 的坐标为 (%.4f, %.4f)：' % (members[0][1].get('point_name') or '选中点', x, y))
    for index, point in members:
        moved = math.hypot(x - point['x'], y - point['y'])
        print('  %s (%.4f, %.4f)，移动 %.1fcm%s' % (point_ref(index, point), point['x'], point['y'],
              moved * 100, '（超过50cm，请核对点位）' if moved > 0.5 else ''))
    try:
        confirmed = reader('保存上述坐标？[y/N] ').strip().lower() in ('y', 'yes')
    except (EOFError, KeyboardInterrupt):
        confirmed = False
    if not confirmed:
        print('  已取消，坐标未改。')
        return []
    return apply_fix(routes, route_index, logical_id, x, y)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--list', action='store_true', help='只列点名及路线对应关系，不连接 ROS')
    parser.add_argument('point', nargs='*', help='预选英文点名（如 a1），也支持旧点号')
    args = parser.parse_args(argv)
    paths = [ROUTE_1, ROUTE_2]
    routes = [load(path) for path in paths]
    pending = ' '.join(args.point)
    try:
        describe(routes)
        if pending:
            resolve_point(routes, pending)
    except ValueError as error:
        parser.error(str(error))
    if args.list:
        return 0
    import rospy
    from omni_ros import OmniDriver
    from omni_teach import Localizer, average_pose
    rospy.init_node('fix_point', disable_signals=True)
    driver = OmniDriver(control=False)
    driver.relocalize_on_stop = True
    localizer = Localizer()
    while driver.pose() is None and not rospy.is_shutdown():
        time.sleep(0.2)
    print('车开到新位置并停稳，再输入英文点名；确认后才保存。')
    backed_up = {}
    reader = raw_input if sys.version_info[0] == 2 else input  # noqa: F821
    while True:
        try:
            line = pending or reader('英文点名 / l / q > ').strip()
            pending = ''
        except (EOFError, KeyboardInterrupt):
            line = 'q'
        if line.lower() == 'q':
            break
        if line.lower() == 'l':
            describe(routes)
            continue
        try:
            route_index, logical_id = resolve_point(routes, line)
        except ValueError as error:
            print('  ' + str(error))
            continue
        print('  定位重新匹配中 ...')
        driver.reseed()
        cov = localizer.refine()
        if cov is not None and (max(cov[0], cov[1]) > 0.05 or cov[2] > math.radians(5)):
            print('  定位不可信（x±%.1fcm y±%.1fcm），未记录。RViz 里 2D Pose Estimate 对准后再试。' % (
                cov[0] * 100, cov[1] * 100))
            continue
        got = average_pose(driver)
        if got is None or got[1] > 0.01:
            print('  车还在动或没有定位，先在键盘窗口按空格停稳再试')
            continue
        (x, y, _), _ = got
        changed = confirm_fix(routes, route_index, logical_id, x, y, reader)
        if not changed:
            continue
        for index in sorted(set(c[0] for c in changed)):
            save(paths[index], routes[index], backed_up)
        print('  已保存')
    print('退出。%s' % ('改过的路线已备份：' + ', '.join(backed_up.values()) if backed_up else '没有改动'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
