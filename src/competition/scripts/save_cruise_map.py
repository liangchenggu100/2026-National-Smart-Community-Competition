#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""巡航地图分版本保存；旧地图/路线留档，新图不复用旧起点。无运动输出。"""
from __future__ import print_function

import argparse
import datetime
import json
import math
import os
import subprocess
import sys
import tarfile
import tempfile

import yaml

WS = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))


def check_map_source(publishers):
    if set(dict(publishers).get('/map', [])) != set(['/slam_gmapping']):
        raise ValueError('请保留mapping窗口；/map必须仅由/slam_gmapping发布，不能同时运行base/AMCL')


def snapshot_current(ws):
    """只读备份当前地图索引、所指地图/起点及路线；不改原文件。"""
    latest = os.path.join(ws, 'other', 'maps', 'latest.json')
    paths = [latest] if os.path.isfile(latest) else []
    if paths:
        with open(latest) as stream:
            record = json.load(stream)
        paths += [record[key] for key in ('map_yaml', 'map_image', 'start_pose_yaml')
                  if record.get(key)]
        paths.append(os.path.join(os.path.dirname(record['map_yaml']), 'record.json'))
    routes = os.path.join(ws, 'src', 'competition', 'routes')
    if os.path.isdir(routes):
        paths += [os.path.join(routes, name) for name in os.listdir(routes) if name.endswith('.yaml')]
    backups = os.path.join(ws, 'backups')
    if not os.path.isdir(backups):
        os.makedirs(backups)
    fd, path = tempfile.mkstemp(prefix='before_map_switch_', suffix='.tar.gz', dir=backups)
    os.close(fd)
    with tarfile.open(path, 'w:gz') as archive:
        for source in sorted(set(paths)):
            if not os.path.isfile(source):
                continue
            name = os.path.relpath(source, ws)
            if name.startswith('..' + os.sep):
                name = os.path.join('external_active_map', os.path.basename(source))
            archive.add(source, arcname=name)
    return path


def save_map(ws, saver=None):
    """saver供纯离线检查替换map_saver；失败时不切换latest.json。"""
    maps = os.path.join(ws, 'other', 'maps')
    if not os.path.isdir(maps):
        os.makedirs(maps)
    backup = snapshot_current(ws)
    directory = tempfile.mkdtemp(prefix='community_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + '_',
                                 dir=maps)
    prefix = os.path.join(directory, 'map')
    print('旧地图/路线备份：' + backup)
    print('新地图目录：' + directory)
    sys.stdout.flush()
    if saver is None:
        saver = lambda target: subprocess.call(['timeout', '20s', 'rosrun', 'map_server',
                                                'map_saver', '-f', target])
    status = saver(prefix)
    if status != 0:
        raise ValueError('map_saver失败（退出码%s），旧地图仍有效；请保留mapping窗口' % status)
    yaml_path, image_path = prefix + '.yaml', prefix + '.pgm'
    if not all(os.path.isfile(p) and os.path.getsize(p) > 0 for p in (yaml_path, image_path)):
        raise ValueError('地图文件不完整，未切换最新地图')
    with open(yaml_path) as stream:
        config = yaml.safe_load(stream)
    image = os.path.normpath(os.path.join(directory, config['image']))
    resolution = float(config['resolution'])
    if image != image_path or math.isnan(resolution) or math.isinf(resolution) or resolution <= 0:
        raise ValueError('地图图片引用或分辨率异常，未切换最新地图')
    record = dict(map_yaml=yaml_path, map_image=image_path, start_pose_yaml=None,
                  saved_at=datetime.datetime.now().isoformat(), pose_source=None,
                  pose_status='pending_localization', routes_need_revalidation=True,
                  previous_map_backup=backup)
    with open(os.path.join(directory, 'record.json'), 'w') as stream:
        json.dump(record, stream, indent=2, sort_keys=True)
    fd, temporary = tempfile.mkstemp(prefix='.latest_', suffix='.json', dir=maps)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(record, stream, indent=2, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.rename(temporary, os.path.join(maps, 'latest.json'))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print('地图保存完成，latest.json已切换；旧图和原路线仍保留。')
    print('下一步：退出键盘和mapping，再运行base init_start:=false，在RViz重新定位。')
    print('新旧地图坐标可能不同：先核对/重教路线，不要直接沿用旧坐标巡航。')
    return record


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    import rosgraph
    publishers = rosgraph.Master('/competition_map_snapshot').getSystemState()[0]
    check_map_source(publishers)
    save_map(WS)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as exc:
        sys.exit('保存地图失败：%s' % exc)
