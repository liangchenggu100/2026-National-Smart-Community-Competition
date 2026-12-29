#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only camera discovery/owner check; never open or configure video devices."""
import argparse
import os
from pathlib import Path
import stat

THERMAL_USB = ('0bda', '3901')
KNOWN_THERMAL_USB = {THERMAL_USB, ('0bda', '5840')}
RGB_NAMES = ('Orbbec', 'DaBai', 'RGB')


def _read(path):
    try:
        return Path(path).read_text().strip()
    except (OSError, UnicodeError):
        return ''


def video_nodes(sys_root=Path('/sys/class/video4linux'), dev_root=Path('/dev')):
    nodes = []
    for entry in sorted(Path(sys_root).glob('video*')):
        if not entry.name[5:].isdigit():
            continue
        real = entry.resolve()
        usb = ('', '')
        for parent in (real,) + tuple(real.parents):
            vendor, product = _read(parent / 'idVendor'), _read(parent / 'idProduct')
            if vendor and product:
                usb = (vendor.lower(), product.lower())
                break
        nodes.append({'path': str(Path(dev_root) / entry.name), 'name': _read(entry / 'name'),
                      'index': _read(entry / 'index'), 'usb': usb, 'group': str(real.parent)})
    return nodes


def thermal_enabled():
    """config/thermal.yaml 的 check_at_startup（默认 true）：false 时启动检查不检查红外相机。
    （红外识别任务本身由 enabled 控制，和这里无关。）"""
    path = Path(__file__).resolve().parent.parent / 'config' / 'thermal.yaml'
    try:
        for line in path.read_text(encoding='utf-8').splitlines():
            line = line.split('#', 1)[0].strip()
            if line.startswith('check_at_startup:'):
                return line.split(':', 1)[1].strip().lower() not in ('false', 'no', 'off', '0')
    except OSError:
        pass
    return True


def select_cameras(nodes, preferred='/dev/video0'):
    """Follow mission_camera.find_camera's RGB preference; reject thermal as RGB."""
    rgb = [n for n in nodes if n['index'] == '0' and any(key in n['name'] for key in RGB_NAMES)]
    chosen = preferred
    if preferred.startswith('/dev/video') and rgb and preferred not in [n['path'] for n in rgb]:
        chosen = rgb[0]['path']
    actual = os.path.realpath(chosen)
    rgb_node = next((n for n in nodes if os.path.realpath(n['path']) == actual), None)
    thermal = next((n for n in nodes if n['usb'] == THERMAL_USB and n['index'] == '0'), None)
    cameras = [dict(kind='RGB相机', path=chosen, node=rgb_node,
                    wrong_device=bool(rgb_node and rgb_node['usb'] in KNOWN_THERMAL_USB))]
    if thermal_enabled():      # 11-26 config/thermal.yaml check_at_startup:false 时启动不检查红外
        cameras.append(dict(kind='红外相机 Tiny-1B', path=thermal['path'] if thermal else None,
                            node=thermal, wrong_device=False))
    return cameras


def _process_name(directory):
    name = _read(directory / 'comm') or '未知程序'
    try:
        args = (directory / 'cmdline').read_bytes().decode('utf-8', 'replace').split('\0')
    except OSError:
        args = []
    # Report script names, not arbitrary command arguments (which may contain secrets).
    for arg in args[1:]:
        script = os.path.basename(arg)
        if script.endswith(('.py', '.sh')) or script in ('thermal_live', 'thermal_check', 'thermal_node'):
            return '%s %s' % (name, script)
    return name


def device_owners(paths, proc_root=Path('/proc')):
    """Match character device numbers, so /dev/video aliases are also detected."""
    numbers = {}
    for path in paths:
        try:
            info = os.stat(path)
        except OSError:
            continue
        if stat.S_ISCHR(info.st_mode):
            numbers.setdefault(info.st_rdev, []).append(path)
    owners = {path: [] for path in paths}
    if not numbers:
        return owners
    for process in Path(proc_root).iterdir():
        if not process.name.isdigit():
            continue
        try:
            descriptors = list((process / 'fd').iterdir())
        except OSError:
            continue
        found = set()
        for descriptor in descriptors:
            try:
                info = descriptor.stat()
            except OSError:
                continue
            if stat.S_ISCHR(info.st_mode) and info.st_rdev in numbers:
                found.update(numbers[info.st_rdev])
        if found:
            owner = {'pid': int(process.name), 'name': _process_name(process)}
            for path in found:
                owners[path].append(owner)
    for entries in owners.values():
        entries.sort(key=lambda item: item['pid'])
    return owners


def inspect_cameras(preferred='/dev/video0'):
    nodes = video_nodes()
    cameras = select_cameras(nodes, preferred)
    paths = set()
    for camera in cameras:
        node = camera['node']
        camera['interfaces'] = ([n['path'] for n in nodes if n['group'] == node['group']]
                                if node else [camera['path']] if camera['path'] else [])
        paths.update(camera['interfaces'])
    owners = device_owners(sorted(paths))
    for camera in cameras:
        path = camera['path']
        held = {}
        for interface in camera['interfaces']:
            for owner in owners.get(interface, []):
                held.setdefault(owner['pid'], dict(owner, interfaces=[]))['interfaces'].append(interface)
        camera['owners'] = [held[pid] for pid in sorted(held)]
        if camera['wrong_device']:
            camera['status'] = 'wrong_device'
        elif not path or not os.path.exists(path):
            camera['status'] = 'missing'
        elif not stat.S_ISCHR(os.stat(path).st_mode) or (camera['node'] and camera['node']['index'] != '0'):
            camera['status'] = 'not_capture'
        elif not os.access(path, os.R_OK | os.W_OK):
            camera['status'] = 'permission'
        elif camera['owners']:
            camera['status'] = 'busy'
        else:
            camera['status'] = 'available'
    if len(cameras) > 1 and cameras[0]['path'] and cameras[1]['path'] and (
            os.path.realpath(cameras[0]['path']) == os.path.realpath(cameras[1]['path'])):
        cameras[0]['status'] = 'wrong_device'
    return cameras


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', default='/dev/video0', help='RGB候选节点；按巡航规则优先找Orbbec RGB')
    parser.add_argument('--advisory', action='store_true', help='只提示，允许底盘/建图独立启动')
    parser.add_argument('--mission-args', nargs=argparse.REMAINDER,
                        help='检查真实识别巡航；dry-run/show/help保持离线')
    args = parser.parse_args(argv)
    if args.mission_args is not None:
        mission = argparse.ArgumentParser(add_help=False)
        mission.add_argument('--camera', default=args.camera)
        mission.add_argument('--dry-run', action='store_true')
        mission.add_argument('--show', action='store_true')
        mission.add_argument('--help', '-h', action='store_true')
        options, _ = mission.parse_known_args(args.mission_args)
        if options.dry_run or options.show or options.help:
            return 0
        args.camera = options.camera
    print('相机启动检查（只读设备/进程信息，不打开取流）：')
    try:
        cameras = inspect_cameras(args.camera)
    except OSError as error:
        print('相机设备/进程信息读取失败：%s' % error)
        return 0 if args.advisory else 1
    labels = {'available': '节点可用，未发现占用进程', 'busy': '被占用',
              'missing': '设备未找到', 'permission': '没有读写权限',
              'not_capture': '不是视频采集节点',
              'wrong_device': 'RGB节点误指向红外设备，请检查相机选择'}
    for camera in cameras:
        print('  %s：%s；%s' % (camera['kind'], camera['path'] or '无', labels[camera['status']]))
        for owner in camera['owners']:
            print('    PID %d  %s  占用 %s' % (owner['pid'], owner['name'], '、'.join(owner['interfaces'])))
    problems = any(c['status'] != 'available' for c in cameras)
    if problems:
        print('请检查设备连接/权限；占用窗口按 Q 或 Ctrl+C 退出后重试。')
        if args.advisory:
            print('本次仅提示，底盘/建图继续；正式识别巡航会重新检查并拦截异常。')
        else:
            print('相机检查未通过，未启动识别巡航。')
    print('进程检查范围为当前用户可访问的 /proc；本检查不验证图像或温度数据。')
    return 0 if args.advisory or not problems else 1


if __name__ == '__main__':
    raise SystemExit(main())
