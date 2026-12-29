#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""识别结果实时查看窗口（另开一个终端运行，不占相机、不影响巡航）。

    bash src/competition/run.sh result-view          # 跟随最新一轮 runs/<时间>/
    bash src/competition/run.sh result-view <轮次目录>

窗口始终显示最新生成的结果图（红绿灯每次变色、禁行牌、后台识别的框图），终端同步打印对应事件。
Q 退出；← → 翻看本轮之前的结果图。

    --popup [秒]：最终结果图显示 N 秒（默认1秒）后关闭。每个红绿灯只在首次判出有效颜色或有效颜色变化时弹窗。
                  同色、未识别和放行/超时图不弹窗，不影响巡航终端输出或图片留档。
"""
import glob
import json
import os
import re
import sys
import time

sys.path[:] = [p for p in sys.path if 'python2.7' not in p]
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get('COMPETITION_RUN_DIR') or os.path.join(HERE, '..', 'runs')
LIGHT_STATE_IMAGE = re.compile(r'(traffic_light_[0-9]+)_[0-9]+_(red|yellow|green)\.jpg')


def latest_run():
    runs = sorted(d for d in glob.glob(os.path.join(RUNS, '*')) if os.path.isdir(d))
    return runs[-1] if runs else None


def describe(event):
    kind = event.get('event')
    if kind == 'light_state':
        return '红绿灯 %s：%s' % (event.get('tag'), {'red': '红灯', 'yellow': '黄灯', 'green': '绿灯'}.get(event.get('color'), '未识别'))
    if kind in ('light_released', 'light_timeout'):
        return '红绿灯 %s：%s（%.1fs）' % (event.get('tag'), '放行' if kind == 'light_released' else '超时放行', event.get('elapsed_s', 0))
    if kind == 'sign_local':
        return '禁行指示牌：%s（%s）' % ('前方是禁止直行指示牌' if event.get('found') else '未检出', event.get('votes'))
    if kind == 'job_queued':
        return '拍照：%s' % event.get('tag')
    if kind == 'job_done':
        return '识别：%s %s' % (event.get('tag', event.get('job_id')), event.get('sentence') or event.get('status', ''))
    if kind == 'task_skipped':
        return '超时跳过：%s' % event.get('tag')
    return None


def popup_images(paths, light_colors):
    """按生成顺序选弹窗图，每处红绿灯只保留上一次有效颜色。"""
    selected = []
    for path in paths:
        name = os.path.basename(path)
        if name.startswith('traffic_light_'):
            state = LIGHT_STATE_IMAGE.fullmatch(name)
            if state is None:
                continue
            tag, color = state.groups()
            if light_colors.get(tag) == color:
                continue
            light_colors[tag] = color
        elif not name.endswith('_result.jpg'):
            continue
        selected.append(path)
    return selected


def popup(run, seconds):
    """显示符合条件的新图；积压时缩短显示时间，图没写完就稍后再读。"""
    pattern = os.path.join(run, 'annotated', '*.jpg')
    seen = set(glob.glob(pattern))
    light_colors = {}

    def by_creation(path):
        return os.path.getmtime(path), path

    popup_images(sorted(seen, key=by_creation), light_colors)
    finished_at = None
    window = 'Result'
    while True:
        new_paths = set(glob.glob(pattern)) - seen
        seen.update(new_paths)
        fresh = popup_images(sorted(new_paths, key=by_creation), light_colors)
        for number, path in enumerate(fresh):
            frame = None
            for _ in range(10):
                frame = cv2.imread(path)
                if frame is not None:
                    break
                time.sleep(0.1)
            if frame is None:
                continue
            backlog = len(fresh) - number - 1
            show = seconds if backlog == 0 else max(0.4, seconds / 2.0)
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window, frame.shape[1], frame.shape[0])
            cv2.moveWindow(window, 40, 40)
            cv2.imshow(window, frame)
            end = time.time() + show
            while time.time() < end:
                cv2.waitKey(30)
            cv2.destroyWindow(window)
            cv2.waitKey(1)
        # 后台识别比巡航慢：看到 summary.txt 才算结束；只有 END 没有 summary 时最多再等 90s
        if os.path.exists(os.path.join(run, 'summary.txt')):
            finished_at = finished_at or time.time()
            if time.time() - finished_at > 3 and not fresh:
                break
        elif os.path.exists(os.path.join(run, 'jobs', 'END')):
            finished_at = finished_at or time.time()
            if time.time() - finished_at > 90:
                break
        time.sleep(0.2)


def main():
    if '--popup' in sys.argv:
        index = sys.argv.index('--popup')
        seconds = 1.0
        if index + 1 < len(sys.argv):
            try:
                seconds = float(sys.argv[index + 1])
                del sys.argv[index + 1]
            except ValueError:
                pass
        del sys.argv[index]
        run = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else latest_run()
        if not run:
            sys.exit('没有轮次目录')
        print('弹窗模式：%s，结果图显示 %.1f 秒，红绿灯仅在有效颜色变化时弹窗' % (run, seconds), flush=True)
        popup(run, seconds)
        return
    run = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else None
    follow = run is None
    window = 'Recognition results - Q quit, <- -> browse'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 800, 680)
    shown, index, events_read, current = None, -1, 0, None
    print('结果查看已启动：%s' % (run or '跟随最新一轮'), flush=True)
    while True:
        if follow:
            newest = latest_run()
            if newest != current:
                current, events_read, index = newest, 0, -1
                if current:
                    print('=== 轮次 %s ===' % current, flush=True)
        else:
            current = run
        images = sorted(glob.glob(os.path.join(current, 'annotated', '*.jpg')), key=os.path.getmtime) if current else []
        log = os.path.join(current, 'events.jsonl') if current else ''
        if log and os.path.exists(log):
            with open(log, encoding='utf-8') as stream:
                lines = stream.readlines()
            for line in lines[events_read:]:
                try:
                    words = describe(json.loads(line))
                except ValueError:
                    break
                if words:
                    print(time.strftime('%H:%M:%S ') + words, flush=True)
            events_read = len(lines)
        if images and (index == -1 or index >= len(images)):
            target = images[-1]
        elif images:
            target = images[index]
        else:
            target = None
        if target != shown:
            frame = cv2.imread(target) if target else None
            if frame is None:
                frame = np.zeros((480, 640, 3), np.uint8)
                cv2.putText(frame, 'Waiting for results ...', (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2)
            cv2.imshow(window, frame)
            shown = target
        key = cv2.waitKeyEx(200)
        if key in (ord('q'), ord('Q'), 27):
            break
        if images and key in (65361, 81):        # ←
            index = (len(images) - 1 if index == -1 else index) - 1
            index = max(0, index)
        elif images and key in (65363, 83):      # →
            index = -1 if index == -1 or index + 1 >= len(images) - 1 else index + 1
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
