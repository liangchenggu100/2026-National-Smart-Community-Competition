#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""红绿灯 + 禁行指示牌现场实时测试（不动车，不需要 ROS）。

    bash src/competition/run.sh light-sign-test [--light traffic_light_1] [--camera /dev/video0]

窗口左半显示红绿灯判断（用 config/lights.yaml 的标定），右半显示禁行牌判断；
结果变化时终端打印一行。S 保存当前两张结果图到 src/competition/runs/light_sign_test_<时间>/，Q 退出。
"""
from __future__ import division, print_function, unicode_literals

import argparse
import os
import sys
import time

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mission_camera import LatestCamera, find_camera  # noqa: E402
from mission_io import display  # noqa: E402
import mission_lights  # noqa: E402
import sign_check  # noqa: E402

LIGHTS = os.path.join(HERE, '..', 'config', 'lights.yaml')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--light', default='traffic_light_1', choices=('traffic_light_1', 'traffic_light_2'))
    parser.add_argument('--route', type=int, choices=(1, 2), help='用该路线的灯框（两条路线停点不同）')
    parser.add_argument('--camera', default='/dev/video0')
    args = parser.parse_args()
    with open(LIGHTS) as stream:
        light = (yaml.safe_load(stream) or {}).get('lights', {}).get(args.light)
    if light:
        light = mission_lights.light_config(light, args.route)
    if not light:
        display('没有 %s 的标定，只测指示牌。先运行 run.sh light-calib %s' % (args.light, args.light))
    checker = sign_check.SignChecker()
    device = find_camera(args.camera)
    camera = LatestCamera(device)
    display('相机 %s。窗口左：%s；右：禁行指示牌。S 保存，Q 退出。' % (device, args.light))
    out_dir = None
    last_light, last_sign, history = None, None, []
    window = 'Traffic light | No-straight sign  (S save, Q quit)'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1280, 540)
    sequence, started = 0, time.time()
    try:
        while True:
            try:
                frame, meta = camera.after(0, timeout=1.0, sequence=sequence)
            except RuntimeError:
                continue
            sequence = meta['sequence']
            stamp = time.time() - started
            if light:
                light_view, color = mission_lights.annotate_light(frame, light, args.light, '实时 %.1fs' % stamp)
                if color != last_light:
                    display('[%6.1fs] 红绿灯：%s' % (stamp, mission_lights.COLOR_NAMES.get(color, color)))
                    last_light = color
            else:
                light_view = frame.copy()
            result = checker.classify_any(frame)
            history = (history + [result['state'] == 'present'])[-5:]
            found = sum(history) >= 3
            votes = '近5帧%d帧' % sum(history)
            sign_view = sign_check.annotate(frame, result, found, votes)
            if found != last_sign:
                display('[%6.1fs] 禁行指示牌：%s（%s）' % (stamp, sign_check.SENTENCE if found else '未检出', votes))
                last_sign = found
            height = max(light_view.shape[0], sign_view.shape[0])
            pad = lambda image: cv2.copyMakeBorder(image, 0, height - image.shape[0], 0, 0, cv2.BORDER_CONSTANT)
            cv2.imshow(window, np.hstack([pad(light_view), pad(sign_view)]))
            key = cv2.waitKey(1) & 0xff
            if key in (ord('q'), ord('Q'), 27):
                break
            if key in (ord('s'), ord('S')):
                if out_dir is None:
                    out_dir = os.path.join(HERE, '..', 'runs', 'light_sign_test_' + time.strftime('%Y%m%d_%H%M%S'))
                    os.makedirs(out_dir)
                name = time.strftime('%H%M%S')
                cv2.imwrite(os.path.join(out_dir, name + '_raw.jpg'), frame)
                cv2.imwrite(os.path.join(out_dir, name + '_light.jpg'), light_view)
                cv2.imwrite(os.path.join(out_dir, name + '_sign.jpg'), sign_view)
                display('已保存 %s/%s_*.jpg' % (os.path.abspath(out_dir), name))
    finally:
        camera.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
