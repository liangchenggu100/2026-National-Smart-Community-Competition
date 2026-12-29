#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从车载相机采集未标注原图；Python3 独立运行，支持预览按键/定时保存。"""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time

# 终端可能继承 Melodic 环境，Python3 视觉进程只导入本解释器的库。
sys.path[:] = [p for p in sys.path if 'python2.7' not in p]
import cv2

from mission_camera import LatestCamera
from mission_io import atomic_json

PACKAGE = Path(__file__).resolve().parent.parent

# 01–08 对应播报与输出范例；09 单独归档红绿灯。目录名不是训练标签。
TASK_FOLDERS = {
    'street_A': '01_人偶数量/A街区',
    'street_B': '01_人偶数量/B街区',
    'sign': '02_指示牌',
    'trash': '03_垃圾桶/四桶全景',
    'trash_recyclable': '03_垃圾桶/可回收物',
    'trash_other': '03_垃圾桶/其他垃圾',
    'trash_kitchen': '03_垃圾桶/厨余垃圾',
    'trash_hazardous': '03_垃圾桶/有害垃圾',
    'building_A': '04_楼宇火灾/A楼',
    'building_B': '04_楼宇火灾/B楼',
    'building_C': '04_楼宇火灾/C楼',
    'thermal_rgb': '05_异常温度/D楼可见光',
    'thermal_ir': '05_异常温度/D楼热像',
    'meter': '06_站房仪表/仪表全景',
    'meter_temperature': '06_站房仪表/温度表',
    'meter_humidity': '06_站房仪表/湿度表',
    'meter_electric': '06_站房仪表/电表',
    'plate_1': '07_车辆车牌/1号车位',
    'plate_2': '07_车辆车牌/2号车位',
    'plate_3': '07_车辆车牌/3号车位',
    'bike_A': '08_非机动车/A街区',
    'bike_B': '08_非机动车/B街区',
    'bike_area': '08_非机动车/停车区',
    'traffic_light_1': '09_红绿灯/第1处',
    'traffic_light_2': '09_红绿灯/第2处',
    'route_1_view': '_联调/路线1视角',
}


def task_folder(tag):
    part = re.match(r'^street_([AB])_part_([1-9][0-9]*)$', tag)
    if part:
        district, number = part.groups()
        return '%s/第%s部分' % (TASK_FOLDERS['street_' + district], number)
    if tag in TASK_FOLDERS:
        return TASK_FOLDERS[tag]
    raise ValueError('未知采图任务：%s。用 capture --list-tasks 查看任务名。' % tag)


def task_parent(root, tag):
    return Path(root).resolve() / task_folder(tag)


class CaptureSession:
    def __init__(self, root, tag, camera, scene=''):
        if not re.match(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$', tag):
            raise ValueError('任务名只使用字母、数字、下划线或短横线，例如 plate_1')
        parent = task_parent(root, tag)
        parent.mkdir(parents=True, exist_ok=True)
        prefix = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_')
        self.directory = Path(tempfile.mkdtemp(prefix=prefix, dir=str(parent)))
        (self.directory / 'images').mkdir()
        self.count = 0
        self.info = {'tag': tag, 'task_folder': task_folder(tag), 'camera': str(camera), 'scene': scene,
                     'started_at': time.time(), 'status': 'collecting',
                     'annotation_status': 'unlabeled', 'saved_count': 0}
        atomic_json(str(self.directory / 'session.json'), self.info)

    def save(self, frame, meta):
        ok, encoded = cv2.imencode('.png', frame)
        if not ok:
            raise RuntimeError('图片编码失败')
        number = self.count + 1
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        relative = Path('images') / ('%05d_%s.png' % (number, stamp))
        # 不覆盖同名文件；PNG 原图用于 OCR、框选标注或模型验证。
        with (self.directory / relative).open('xb') as stream:
            stream.write(encoded.tobytes())
        self.count = number
        entry = {'image': str(relative), 'tag': self.info['tag'], 'scene': self.info['scene'],
                 'saved_at': time.time(), 'width': frame.shape[1], 'height': frame.shape[0],
                 'frame': meta}
        with (self.directory / 'captures.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + '\n')
        print('已保存 %d 张：%s' % (self.count, self.directory / relative), flush=True)
        return self.directory / relative

    def finish(self, status, reason=''):
        self.info.update(saved_count=self.count, status=status,
                         ended_at=time.time(), reason=reason)
        atomic_json(str(self.directory / 'session.json'), self.info)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag', nargs='?', help='任务名，如 plate_1、street_A_part_2、building_A、sign、trash')
    parser.add_argument('--list-tasks', action='store_true', help='查看任务名和保存目录，不开启相机')
    parser.add_argument('--camera', default='/dev/video0')
    parser.add_argument('--output', default=str(PACKAGE / 'datasets'))
    parser.add_argument('--scene', default='', help='场景说明，例如 red、倒伏2辆、摆法1')
    parser.add_argument('--interval', type=float, default=0,
                        help='每隔多少秒自动保存；默认 0 为手动，建议 1 秒以上')
    parser.add_argument('--count', type=int, default=0,
                        help='保存指定张数后退出；默认 0 为按 Q 退出')
    parser.add_argument('--headless', action='store_true', help='无预览，必须同时指定 interval 和 count')
    args = parser.parse_args(argv)
    if args.list_tasks:
        for tag, folder in sorted(TASK_FOLDERS.items(), key=lambda row: row[1]):
            print('%-20s %s' % (tag, folder))
        for district in ('A', 'B'):
            print('street_%s_part_N      %s/第N部分（N从1开始）' % (
                district, TASK_FOLDERS['street_' + district]))
        return 0
    if args.tag is None:
        parser.error('请指定任务名，或用 --list-tasks 查看列表。')
    try:
        task_folder(args.tag)
    except ValueError as exc:
        parser.error(str(exc))
    if (not math.isfinite(args.interval) or args.interval < 0 or
            (0 < args.interval < .5) or args.count < 0):
        parser.error('interval 应为 0（手动）或至少 0.5 秒，count 不得为负数')
    if args.headless and (args.interval == 0 or args.count == 0):
        parser.error('--headless 必须同时指定 --interval 和 --count')
    if not args.headless and not os.environ.get('DISPLAY'):
        parser.error('预览需要小车的图形桌面；SSH 无桌面时加 --headless --interval 1 --count 20')
    if not re.match(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$', args.tag):
        parser.error('任务名只使用字母、数字、下划线或短横线')

    camera = session = None
    status, reason = 'completed', ''
    window = 'Capture: ' + args.tag + ' | SPACE/S save | Q quit'
    window_open = False
    try:
        device = int(args.camera) if args.camera.isdigit() else args.camera
        camera = LatestCamera(device)
        frame, meta = camera.after(time.time(), timeout=3)
        session = CaptureSession(args.output, args.tag, args.camera, args.scene)
        print('采集目录：%s' % session.directory, flush=True)
        print('画面 %dx%d；空格/S 保存，Q/Esc 退出。' % (frame.shape[1], frame.shape[0]), flush=True)
        if not args.headless:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            window_open = True
        next_save = time.monotonic()
        waiting_for_frame = False

        def frame_unavailable():
            # 只在采集预览中容忍丢帧，不改变比赛主控的相机超时规则。
            if not waiting_for_frame:
                print('相机暂时无新帧，预览保持打开并继续等待；请恢复画面后再按 S。', flush=True)

        while True:
            key = -1
            if not args.headless:
                preview = frame.copy()  # 提示仅画在预览上，原图不带文字。
                cv2.putText(preview, '%s | saved: %d' % (args.tag, session.count),
                            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 0), 2)
                if waiting_for_frame:
                    cv2.putText(preview, 'Waiting for camera - S needs a fresh frame',
                                (12, preview.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX,
                                .55, (0, 0, 255), 2)
                cv2.imshow(window, preview)
                key = cv2.waitKey(20) & 0xff
                # Qt/GTK 部分后端的 WND_PROP_VISIBLE 返回 -1/0，不能据此退出。
                # 持续预览只由用户按键退出；关闭窗口后 imshow 会在下一轮重建。
                if key in (27, ord('q'), ord('Q')):
                    break
            if key in (ord(' '), ord('s'), ord('S')) or (args.interval and time.monotonic() >= next_save):
                # 点击拍照后再取一张新帧，避免重复保存预览中的旧帧。
                try:
                    frame, meta = camera.after(time.time(), timeout=.3, sequence=meta['sequence'])
                except RuntimeError:
                    if args.headless:
                        raise
                    frame_unavailable()
                    waiting_for_frame = True
                    print('本次未保存：未取得按键后的新帧。', flush=True)
                else:
                    waiting_for_frame = False
                    session.save(frame, meta)
                next_save = time.monotonic() + args.interval
                if args.count and session.count >= args.count:
                    break
            try:
                frame, meta = camera.after(float('-inf'), timeout=.8 if args.headless else .05,
                                           sequence=meta['sequence'])
            except RuntimeError:
                if args.headless:
                    raise
                frame_unavailable()
                waiting_for_frame = True
            else:
                waiting_for_frame = False
    except KeyboardInterrupt:
        status, reason = 'interrupted', '用户中断'
    except Exception as exc:
        status, reason = 'failed', str(exc)
        print('采集失败：%s' % reason, file=sys.stderr)
    finally:
        cleanups = ([camera.close] if camera is not None else [])
        if window_open:
            cleanups.append(cv2.destroyAllWindows)
        for cleanup in cleanups:
            try:
                cleanup()
            except Exception as exc:
                status, reason = 'failed', reason or str(exc)
                print('关闭采集资源失败：%s' % exc, file=sys.stderr)
        if session is not None:
            try:
                session.finish(status, reason)
            except Exception as exc:
                status = 'failed'
                print('写入采集记录失败：%s' % exc, file=sys.stderr)
            print('本次保存 %d 张原图：%s' % (session.count, session.directory), flush=True)
    return 1 if status == 'failed' else 0


if __name__ == '__main__':
    sys.exit(main())
