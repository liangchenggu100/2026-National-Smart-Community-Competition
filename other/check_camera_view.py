#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Parked camera preview and local evidence capture. No ROS or motion output."""
import argparse
import datetime
import json
import math
import os
import shutil
import subprocess
import sys
import time


def write_json(path, data):
    temporary = path + '.tmp_{}'.format(os.getpid())
    with open(temporary, 'w') as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    os.replace(temporary, path)


def run(args):
    # This utility uses native Python3 OpenCV, not Melodic's Python2 bindings.
    sys.path[:] = [p for p in sys.path if 'python2.7' not in p]
    import cv2

    device = os.path.realpath(args.device)
    if not os.path.exists(device) or not os.access(device, os.R_OK | os.W_OK):
        raise RuntimeError('相机设备不存在或无读写权限：'+args.device)
    if shutil.which('fuser'):
        result = subprocess.run(['fuser', device], stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, timeout=3)
        if result.returncode == 0:
            raise RuntimeError('相机已被其他程序占用；请先退出正在采图的程序，保留导航窗口。')
        if result.returncode != 1:
            raise RuntimeError('无法确认相机是否空闲，请先确认没有其他程序采图。')
    if not args.headless and not os.environ.get('DISPLAY'):
        raise RuntimeError('当前终端没有图形显示；可加 --headless 只保存图像。')

    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'camera_checks')
    directory = os.path.join(root, datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid()))
    os.makedirs(directory)
    record = {'started_at': datetime.datetime.now().isoformat(), 'device': device,
              'directory': directory, 'frames': [], 'result': 'opening',
              'mode': 'continuous_preview' if args.continuous else 'timed_capture',
              'uploads': False, 'motion_sent': False}
    manifest = os.path.join(directory, 'record.json')
    latest = os.path.join(root, 'latest.json')
    camera = cv2.VideoCapture(device, cv2.CAP_V4L2)
    title = 'Camera check - Q/ESC exits, S saves'

    def save_frame(frame, elapsed):
        name = 'frame_{:03d}.jpg'.format(len(record['frames']))
        path = os.path.join(directory, name)
        if not cv2.imwrite(path, frame):
            raise RuntimeError('图片保存失败：'+path)
        record['frames'].append({'path': path, 'elapsed_s': round(elapsed, 3),
                                 'width': int(frame.shape[1]), 'height': int(frame.shape[0])})
        record['result'] = 'capturing'
        write_json(manifest, record)
        write_json(latest, record)

    try:
        if not camera.isOpened():
            raise RuntimeError('相机无法打开，请确认设备型号和占用情况：'+device)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        print('车辆保持灯前停车，保留导航窗口；只预览和保存本地图片。', flush=True)
        if args.continuous:
            print('持续预览，不自动结束；Q/ESC退出，S拍照（首帧自动保存）。', flush=True)
        else:
            print('采集{}秒，每秒保存一帧；Q/ESC退出，S额外拍照。'.format(args.seconds), flush=True)
        print('请确认画面能完整、清楚地看到红绿灯灯面；不要移动车辆。', flush=True)
        print('图像目录：'+directory, flush=True)
        begin = time.monotonic()
        next_capture = begin
        failed_reads = 0
        window_seen_visible = False
        while args.continuous or time.monotonic()-begin < args.seconds:
            ok, frame = camera.read()
            if not ok or frame is None or frame.size == 0:
                failed_reads += 1
                if failed_reads >= 15:
                    raise RuntimeError('相机连续读取失败，请检查相机连接或设备编号。')
                time.sleep(.05)
                continue
            failed_reads = 0
            now = time.monotonic()
            scheduled_capture = (not record['frames'] or
                                 (not args.continuous and now >= next_capture))
            if scheduled_capture:
                # Preserve the first valid image before any GUI exit checks.
                save_frame(frame, now-begin)
                next_capture = now + 1.
            key = -1
            if not args.headless:
                cv2.imshow(title, frame)
                key = cv2.waitKey(1) & 0xff
                if key in (27, ord('q'), ord('Q')):
                    break
                # GTK2 may return -1 (unsupported) or 0 during startup.
                # Only use a confirmed visible -> hidden transition to exit.
                try:
                    visible = cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE)
                except cv2.error:
                    visible = -1
                if visible >= 1:
                    window_seen_visible = True
                elif visible == 0 and window_seen_visible:
                    break
            if key in (ord('s'), ord('S')) and not scheduled_capture:
                save_frame(frame, now-begin)
        if not record['frames']:
            raise RuntimeError('采集期间没有读到可保存的有效图像，请检查相机连接。')
        record['result'] = 'captured'
        print('已保存{}帧：{}'.format(len(record['frames']), manifest), flush=True)
    except KeyboardInterrupt:
        record['result'] = 'interrupted'
    except Exception as exc:
        record['result'] = 'error'
        record['error'] = str(exc)
        raise
    finally:
        camera.release()
        if not args.headless:
            cv2.destroyAllWindows()
        write_json(manifest, record)
        if record['frames']:
            write_json(latest, record)
    return 0


def main():
    parser = argparse.ArgumentParser(description='灯前停车时预览相机；默认采图30秒，可持续预览。')
    parser.add_argument('--device', default='/dev/video0')
    parser.add_argument('--seconds', type=float, default=30.)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--continuous', action='store_true',
                        help='持续预览直到Q/ESC或Ctrl+C；只保存首帧和按S拍摄的图片')
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or not 1. <= args.seconds <= 120.:
        parser.error('--seconds 应为1～120秒')
    if args.continuous and args.headless:
        parser.error('--continuous 需要预览窗口，请勿同时使用 --headless')
    return run(args)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print('相机采集失败：{}'.format(exc), file=sys.stderr)
        sys.exit(1)
