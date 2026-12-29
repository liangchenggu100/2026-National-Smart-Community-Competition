#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""指示牌桌面测试：一个相机进程、一个结果终端，只显示路线1/未识别。"""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

sys.path[:] = [p for p in sys.path if 'python2.7' not in p]
import cv2
import numpy as np

from mission_camera import LatestCamera
from mission_io import atomic_json
from mission_sign import load_sign_config
from sign_detector import SignDetector, annotate

PACKAGE = Path(__file__).resolve().parent.parent


class LiveDecision:
    def __init__(self, required=3):
        self.required = required
        self.consecutive = 0
        self.sequence = 0

    def update(self, result, sequence, received_at, now=None):
        now = time.time() if now is None else now
        fresh = sequence > self.sequence and 0 <= now - received_at < .8
        self.sequence = max(self.sequence, sequence)
        self.consecutive = self.consecutive + 1 if fresh and result.get('state') == 'present' else 0
        return {'text': '路线1' if self.consecutive >= self.required else '未识别',
                'consecutive_present': self.consecutive, 'fresh': fresh}


def visible_text(status, now=None):
    now = time.time() if now is None else now
    if (status.get('status') == 'running' and status.get('fresh') is True and
            0 <= now - status.get('updated_at', 0) < 1.5 and
            status.get('text') == '路线1'):
        return '路线1'
    return '未识别'


def camera_test(args):
    config = load_sign_config(args.config, require_enabled=False)
    detector = SignDetector(config)
    decision = LiveDecision(config.get('present_frames', 3))
    path = Path(args.state).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    status = {'status': 'starting', 'text': '未识别', 'updated_at': time.time(),
              'fresh': False, 'reason': '等待摄像头'}

    def publish(value):
        status.update(value, updated_at=time.time())
        atomic_json(str(path), status)

    camera, window_open, frame, result, sequence = None, False, None, None, 0
    title = 'Sign camera | ROUTE 1 / NOT DETECTED | S save Q quit'
    print('指示牌测试：连续3张新画面识别到牌→路线1；其余→未识别。', flush=True)
    print('使用昨天的ORB模板，只读相机；S保存证据，Q退出。', flush=True)
    publish({})
    last_label = None
    try:
        camera = LatestCamera(int(args.camera) if args.camera.isdigit() else args.camera)
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
        window_open = True
        while True:
            started = time.monotonic()
            frame_available = False
            try:
                frame, info = camera.after(float('-inf'), timeout=.1, sequence=sequence)
            except RuntimeError as exc:
                value = decision.update({'state': 'unknown'}, sequence, 0)
                publish(dict(value, status='running', detector_state='unknown', reason=str(exc)))
                rendered = np.full((480, 640, 3), 60, np.uint8)
                cv2.putText(rendered, 'Waiting for fresh camera frame - Q quit', (10, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
            else:
                sequence = info['sequence']
                result = detector.classify(frame)
                value = decision.update(result, sequence, info['received_at'])
                frame_available = value['fresh']
                publish(dict(value, status='running', detector_state=result['state'],
                             reason=result.get('reason', ''), sequence=sequence,
                             matches=result.get('matches', 0), inliers=result.get('inliers', 0),
                             bbox=result.get('bbox'), camera_frame=info))
                rendered = annotate(frame, result)
                cv2.putText(rendered, 'ROUTE 1' if value['text'] == '路线1' else 'NOT DETECTED',
                            (10, 54), cv2.FONT_HERSHEY_SIMPLEX, .7,
                            (0, 220, 0) if value['text'] == '路线1' else (0, 180, 255), 2)
            label = visible_text(status)
            if label != last_label:
                print(label, flush=True)
                last_label = label
            cv2.imshow(title, rendered)
            key = cv2.waitKey(20) & 0xff
            if key in (27, ord('q'), ord('Q')):
                break
            if key in (ord('s'), ord('S'), ord(' ')):
                if not frame_available:
                    print('未保存：当前没有有效新画面。', flush=True)
                else:
                    stem = '%08d' % sequence
                    if not cv2.imwrite(str(path.parent / (stem + '_raw.png')), frame):
                        raise IOError('原图保存失败')
                    if not cv2.imwrite(str(path.parent / (stem + '_boxes.png')), rendered):
                        raise IOError('框图保存失败')
                    atomic_json(str(path.parent / (stem + '.json')), dict(status))
                    print('已保存：%s/%s' % (path.parent, stem), flush=True)
            remaining = .1 - (time.monotonic() - started)
            if remaining > 0:
                time.sleep(remaining)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        publish({'status': 'failed', 'text': '未识别', 'fresh': False, 'reason': str(exc)})
        print('未识别；摄像头/识别错误：%s' % exc, file=sys.stderr, flush=True)
        return 1
    finally:
        if camera is not None:
            camera.close()
        if window_open:
            cv2.destroyAllWindows()
        if status.get('status') != 'failed':
            publish({'status': 'stopped', 'text': '未识别', 'fresh': False, 'reason': '测试结束'})
    return 0


def monitor(args):
    path = Path(args.state)
    print('指示牌识别结果：识别到输出“路线1”，否则“未识别”。Ctrl+C关闭。', flush=True)
    previous, last_printed, previous_error = None, 0, None
    try:
        while True:
            try:
                status = json.loads(path.read_text(encoding='utf8'))
            except (OSError, ValueError):
                status = {}
            label = visible_text(status)
            now = time.monotonic()
            if label != previous or now - last_printed >= 1:
                print(label, flush=True)
                previous, last_printed = label, now
            reason = status.get('reason') if status.get('status') in ('failed', 'stopped') else None
            if reason and reason != previous_error:
                print('状态：%s' % reason, flush=True)
                previous_error = reason
            if status.get('status') in ('failed', 'stopped'):
                return 1 if status['status'] == 'failed' else 0
            time.sleep(.1)
    except KeyboardInterrupt:
        return 0


def desktop(args):
    load_sign_config(args.config, require_enabled=False)
    terminal = shutil.which('gnome-terminal')
    if not terminal:
        raise RuntimeError('未找到gnome-terminal，请分别运行camera和monitor模式')
    if not os.environ.get('DISPLAY'):
        raise RuntimeError('请在小车图形桌面终端执行sign-live')
    parent = PACKAGE / 'sign_checks'
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=datetime.datetime.now().strftime('live_%Y%m%d_%H%M%S_'), dir=str(parent)))
    state = directory / 'status.json'
    atomic_json(str(state), {'status': 'starting', 'text': '未识别', 'fresh': False,
                            'updated_at': time.time(), 'reason': '等待摄像头终端启动'})
    script = str(Path(__file__).resolve())
    # 参数作为argv传递，不将路径或相机参数拼入shell代码。退出后留窗口显示错误。
    hold = '"$@"; result=$?; printf "\\n任务结束（退出码 %s），按回车关闭。\\n" "$result"; read -r reply'
    for title, mode in [('指示牌识别结果', 'monitor'), ('指示牌摄像头', 'camera')]:
        command = [terminal, '--window', '--title=' + title, '--', 'bash', '-c', hold, 'sign-test',
                   sys.executable, '-u', '-B', script, mode, '--state', str(state),
                   '--camera', args.camera, '--config', str(Path(args.config).resolve())]
        process = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                 universal_newlines=True, timeout=15)
        if process.returncode:
            message = process.stderr.strip() or process.stdout.strip() or '未知终端错误'
            atomic_json(str(state), {'status': 'failed', 'text': '未识别', 'fresh': False,
                                    'updated_at': time.time(), 'reason': message})
            raise RuntimeError('无法打开桌面终端：' + message)
    print('已请求打开“指示牌摄像头”和“指示牌识别结果”两个终端。', flush=True)
    print('本次状态与证据目录：%s' % directory, flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', nargs='?', default='desktop', choices=['desktop', 'camera', 'monitor'])
    parser.add_argument('--camera', default='/dev/video0')
    parser.add_argument('--config', default=str(PACKAGE / 'config' / 'sign.yaml'))
    parser.add_argument('--state', help='camera/monitor共用的状态JSON路径')
    args = parser.parse_args(argv)
    if args.mode != 'desktop' and not args.state:
        parser.error('camera/monitor模式需要--state')
    cv2.setNumThreads(2)
    try:
        return {'desktop': desktop, 'camera': camera_test, 'monitor': monitor}[args.mode](args)
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print('指示牌测试启动失败：%s' % exc, file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
