#!/usr/bin/env python3
"""站房仪表实时测试（打点时单独开一个终端用；不需要 ROS，不动车，不改巡航任何文件）。

同一画面里同时读：温度表、湿度表（表盘指针）+ 数显电表。结果按巡航的规则合成：
  温度/湿度：最近 5 帧里至少 2 帧读数接近（温度差≤3、湿度差≤6）才算读出；
  电表：最近 5 帧里至少 2 帧读出同一个数才算读出。
画面：红线=温度针，蓝线=湿度针，绿框=表盘位置；电表屏幕框绿色。
顶部黄字=本帧读数；绿字=按巡航规则的结果（就是巡航在这个位置会输出的结果）。

    bash ~/meter_labeling/live_meter.sh [--camera /dev/video0]
按 S 保存当前原图和结果图到 meter_labeling/checks/meter_live_<时间>/，Q 退出。
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS = next((p for p in (HERE.parent / 'newznzc_ws/src/competition/scripts', HERE.parent / 'src/competition/scripts',
                            Path.home() / 'newznzc_ws/src/competition/scripts') if p.is_dir()),
               Path('/home/mowen/newznzc_ws/src/competition/scripts'))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SCRIPTS))

import dial_reader  # noqa: E402
import read_electric_ocr  # noqa: E402
from mission_camera import LatestCamera, find_camera  # noqa: E402
import vision_overlay  # noqa: E402

WINDOW = 5


def agreed_value(values, spread):
    """与巡航 task_worker._dial_value 相同：至少 2 帧相差≤spread，取这些帧的中位数。"""
    values = [v for v in values if v is not None]
    best = []
    for center in values:
        close = [v for v in values if abs(v - center) <= spread]
        if len(close) > len(best):
            best = close
    return int(round(statistics.median(best))) if len(best) >= 2 else None


def agreed_reading(readings):
    """与巡航电表规则相同：至少 2 帧读出同一个数。"""
    valid = [r for r in readings if r]
    if not valid:
        return None
    value = max(set(valid), key=valid.count)
    return value if valid.count(value) >= 2 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--camera', default='/dev/video0')
    args = parser.parse_args()
    dial = dial_reader.DialReader()
    electric = read_electric_ocr.load_reader()
    device = find_camera(args.camera)
    camera = LatestCamera(device)
    print('相机 %s。红线=温度针，蓝线=湿度针。S 保存，Q 退出。' % device, flush=True)
    window = 'Station meters live  (S save, Q quit)'
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    history, sequence, out_dir, last_text = [], 0, None, None
    try:
        while True:
            try:
                frame, meta = camera.after(0, timeout=1.0, sequence=sequence)
            except RuntimeError:
                if (cv2.waitKey(1) & 0xff) in (ord('q'), ord('Q'), 27):
                    break
                continue
            sequence = meta['sequence']
            started = time.time()
            got = dial.read(frame)
            screen = read_electric_ocr.read_frame(frame, electric, .05)
            cost = time.time() - started
            history = (history + [(got.get('temperature'), got.get('humidity'), screen.get('candidate'))])[-WINDOW:]
            temperature = agreed_value([h[0] for h in history], 3)
            humidity = agreed_value([h[1] for h in history], 6)
            reading = agreed_reading([h[2] for h in history])

            view = read_electric_ocr.annotate(frame, screen, screen.get('candidate'))
            view = dial_reader.draw(view, dial_reader.geometry(got, dial))
            def show(value, fmt):
                return '--' if value is None else fmt % value
            line1 = '本帧 温度%s 湿度%s 电表%s %s(%.1fs)' % (
                show(got.get('temperature'), '%.1f'), show(got.get('humidity'), '%.1f'),
                screen.get('candidate') or '--', '' if got.get('H') is not None else '表盘未对上 ', cost)
            parts = []
            parts.append('电表读数为%skWh' % reading if reading else '电表未识别')
            parts.append('温度表读数为%d度' % temperature if temperature is not None else '温度未识别')
            parts.append('湿度表读数为%d%%' % humidity if humidity is not None else '湿度未识别')
            line2 = '巡航结果：' + '，'.join(parts)
            view[0:62] = (view[0:62] * 0.3).astype(view.dtype)
            vision_overlay.text(view, line1, (6, 4), (0, 255, 255), 18)
            vision_overlay.text(view, line2, (6, 32), (0, 255, 0), 18)
            if line2 != last_text:
                print('[%s] %s' % (time.strftime('%H:%M:%S'), line2), flush=True)
                last_text = line2
            cv2.imshow(window, view)
            key = cv2.waitKey(1) & 0xff
            if key in (ord('q'), ord('Q'), 27):
                break
            if key in (ord('s'), ord('S')):
                if out_dir is None:
                    out_dir = HERE / 'checks' / ('meter_live_' + time.strftime('%Y%m%d_%H%M%S'))
                    out_dir.mkdir(parents=True)
                name = time.strftime('%H%M%S')
                cv2.imwrite(str(out_dir / (name + '_raw.png')), frame)
                cv2.imwrite(str(out_dir / (name + '_result.jpg')), view)
                print('已保存 %s/%s_*（%s）' % (out_dir, name, line2), flush=True)
    finally:
        camera.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
