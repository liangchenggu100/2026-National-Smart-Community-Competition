#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""街区非机动车违停汇总：A1/A2/A3/B1/B2/B3 六个点位各识别人偶面前的非机动车，
保留每个点位的原图/框图/JSON，最后按比赛格式在终端输出一句：

    A街区有1辆非机动车违停，B街区无违停，停车区内非机动车正常2辆，倒伏1辆

用法（不需要 ROS、不动车）：
  相机逐点：python3 vision_training/street_vehicles.py --camera /dev/video0 [--parking]
            实时预览中对准当前点位，按回车取5帧表决，S跳过，Q退出。
            --parking 在A/B六点之后再拍停车区（正常/倒伏）。
            --street-model 模型目录 可显式测试街区单类候选，不更改默认索引。
  图片回放：python3 vision_training/street_vehicles.py --images A1=图或目录 A2=... [--parking-image 图]
            目录取其中每张图分别识别后多数表决
结果目录：vision_training/checks/street_vehicles/<时间>/
"""
import argparse
from collections import Counter
import datetime
import json
import os
from pathlib import Path
import select
import sys
import tempfile
import time

# Python3 终端可能继承 ROS Melodic 的 Python2 OpenCV 路径。
sys.path[:] = [path for path in sys.path if 'python2.7' not in path]
import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'src/competition/scripts'))
from mission_camera import LatestCamera  # noqa: E402
import predict as P  # noqa: E402

POINTS = ['A1', 'A2', 'A3', 'B1', 'B2', 'B3']
# 11-22：街区专用 bike_presence 模型在新42张上只有21/42，重训后更差；停车区 bike_state 模型认车很准
# （倒伏/正立都给0.9+），但会把人偶当车。改用 bike_state + 形状规则：只要人偶面前、横向的大框。
# 42张（6点位×0/1辆+A1另一场）41/42；规则参数在这42张上选的，模型本身没见过街区照片。
CONFIDENCE = 0.40
FOREGROUND_BOTTOM = 0.70   # 框底边低于画面 70%：人偶面前；远处背景车不算
MIN_WIDTH = 0.18           # 框宽至少画面 18%
MIN_ASPECT = 1.0           # 宽 ≥ 高：车是横的，人偶是竖的
MAX_PER_POINT = 1          # 用户说明每个点位只会有0或1辆；同一辆车被拆成两框时不重复计


def foreground(result, frame):
    h, w = frame.shape[:2]
    keep = []
    for o in result['detections']:
        x1, y1, x2, y2 = o['bbox']
        if (o['confidence'] >= CONFIDENCE and y2 >= FOREGROUND_BOTTOM * h
                and x2 - x1 >= MIN_WIDTH * w and x2 - x1 >= MIN_ASPECT * (y2 - y1)):
            keep.append(dict(o, label='non_motor_vehicle'))
    keep.sort(key=lambda o: -o['confidence'])
    return keep[:MAX_PER_POINT]


def counted_objects(result, frame):
    if result['task'] == 'bike_presence':
        # A dedicated street head was fitted to the counting region. Do not
        # discard upright/occluded bikes with the old parking shape rule, or
        # hide duplicate detections by forcing the count to at most one.
        return [obj for obj in result['detections'] if obj['label'] == 'non_motor_vehicle']
    return foreground(result, frame)


# 11-28 用户：违停车只会在当前识别点人偶立牌的前面。车框底边须不高于人偶脚底线（中位数），
# 车框中心横向在人偶范围 ±5% 画面宽内；有了位置约束，街区模型置信度门槛 0.25→0.12。
# 11-27 两轮 12 个点（用户真值 000010/100110）：现行 10/12，本规则 12/12（参数在这 12 点上选，非独立验收）。
FRONT_CONFIDENCE = 0.12
FRONT_X_MARGIN = 0.05
FRONT_RULE = True


def front_of_people(result, frame, people_boxes):
    """在 counted_objects 之前用：低门槛候选 + 位置约束。people_boxes 为空时退回原规则。"""
    if not FRONT_RULE or not people_boxes or result.get('task') != 'bike_presence':
        return counted_objects(result, frame)
    h, w = frame.shape[:2]
    feet = sorted(box[3] for box in people_boxes)
    line = feet[len(feet) // 2] if len(feet) % 2 else (feet[len(feet) // 2 - 1] + feet[len(feet) // 2]) / 2.0
    lo, hi = min(box[0] for box in people_boxes), max(box[2] for box in people_boxes)
    keep = []
    for obj in result['detections']:
        x1, y1, x2, y2 = obj['bbox']
        if obj['label'] != 'non_motor_vehicle' or obj['confidence'] < FRONT_CONFIDENCE:
            continue
        if y2 < .75 * h or y2 < line:
            continue
        if not (lo - FRONT_X_MARGIN * w <= (x1 + x2) / 2.0 <= hi + FRONT_X_MARGIN * w):
            continue
        keep.append(obj)
    keep.sort(key=lambda o: -o['confidence'])
    return keep


def vote(counts):
    """多数表决；平票取较小值（宁可少报，避免把无车判成违停）。"""
    tally = Counter(counts)
    best = max(tally.values())
    return min(c for c, n in tally.items() if n == best)


def sentence(street, parking=None):
    parts = []
    for district in 'AB':
        total = sum(street.get(p, 0) for p in POINTS if p[0] == district)
        parts.append('%s街区有%d辆非机动车违停' % (district, total) if total else '%s街区无违停' % district)
    text = '，'.join(parts)
    if parking is not None:
        text += '，停车区内非机动车正常%d辆，倒伏%d辆' % (parking['normal'], parking['fallen'])
    return text


def save_frame(output, name, frame, result, keep):
    view = dict(result, task='bike_presence', detections=keep, vehicle_count=len(keep),
                counts={'non_motor_vehicle': len(keep)})
    cv2.imwrite(str(output / (name + '_raw.png')), frame)
    cv2.imwrite(str(output / (name + '_annotated.png')), P.annotate(frame, view))
    return view


def read_point(model, meta, frames, output, point):
    counts, records = [], []
    for index, frame in enumerate(frames):
        result = P.infer(model, meta, frame)
        keep = counted_objects(result, frame)
        counts.append(len(keep))
        view = save_frame(output, '%s_%02d' % (point, index), frame, result, keep)
        records.append(dict(frame=index, count=len(keep),
                            detections=[dict(confidence=round(o['confidence'], 3),
                                             bbox=[round(v, 1) for v in o['bbox']]) for o in keep],
                            ignored_background=len(result['detections']) - len(keep)))
    final = vote(counts)
    return final, dict(point=point, count=final, frames=records, per_frame_counts=counts)


def read_parking(frames, output):
    model, meta, directory = P.load_model('bike_state')
    votes, record = [], []
    for index, frame in enumerate(frames):
        result = P.infer(model, meta, frame)
        s = result['status_counts']
        votes.append((s['normal'], s['fallen']))
        cv2.imwrite(str(output / ('parking_%02d_raw.png' % index)), frame)
        cv2.imwrite(str(output / ('parking_%02d_annotated.png' % index)), P.annotate(frame, result))
        record.append(dict(frame=index, status_counts=s))
    normal, fallen = Counter(votes).most_common(1)[0][0]
    return dict(normal=normal, fallen=fallen, model=str(directory), frames=record)


def image_frames(path):
    path = Path(path)
    files = [path] if path.is_file() else sorted(p for p in path.iterdir()
                                                  if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
    frames = [cv2.imread(str(p)) for p in files]
    if not frames or any(f is None for f in frames):
        raise ValueError('读不到图片：%s' % path)
    return frames


def open_camera(device):
    if device.isdigit():
        device = '/dev/video' + device
    candidates = [device]
    if device.startswith('/dev/video'):
        for node in sorted(Path('/sys/class/video4linux').glob('video*')):
            try:
                name = (node / 'name').read_text().strip()
                index = (node / 'index').read_text().strip()
            except OSError:
                continue
            candidate = '/dev/' + node.name
            if 'Orbbec' in name and 'RGB' in name and index == '0' and candidate != device:
                candidates.append(candidate)
    failures = []
    for candidate in candidates:
        if candidate.startswith('/dev/') and not Path(candidate).exists():
            failures.append('%s 不存在' % candidate)
            continue
        print('正在打开相机 %s…' % candidate, flush=True)
        camera = None
        ready = False
        try:
            camera = LatestCamera(candidate)
            camera.after(time.time(), timeout=2.5)
            ready = True
        except (RuntimeError, cv2.error) as exc:
            failures.append('%s：%s' % (candidate, exc))
        finally:
            if camera is not None and not ready:
                camera.close()
        if ready:
            print('相机已出图：%s' % candidate, flush=True)
            return camera
    raise RuntimeError('无法读取相机画面（%s）。请检查USB连接，退出占用相机的采图或识别窗口。'
                       % '；'.join(failures))


def camera_frames(camera, sequence, count=5):
    started = time.time()
    frames = []
    for _ in range(count):
        frame, meta = camera.after(started, timeout=0.7, sequence=sequence)
        frames.append(frame)
        sequence = meta['sequence']
    return frames


def preview_frames(camera, window, point):
    print('当前点位 %s。对准后在预览窗口按回车识别，S 跳过，Q 结束。' % point, flush=True)
    label = 'Parking' if point == '停车区' else point
    frame, sequence = None, 0
    while True:
        try:
            frame, meta = camera.after(float('-inf'), timeout=0.12, sequence=sequence)
            sequence = meta['sequence']
            fresh = True
        except RuntimeError:
            fresh = False
        if frame is not None:
            preview = frame.copy()
            cv2.putText(preview, label + ' | Enter capture | S skip | Q quit', (12, 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
            if not fresh:
                cv2.putText(preview, 'Waiting for camera...', (12, 52),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 2)
            cv2.imshow(window, preview)
        key = cv2.waitKey(1) & 0xff
        if key == 255 and sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
            line = sys.stdin.readline()
            if not line:
                return None
            key = {'': 13, 's': ord('s'), 'q': ord('q')}.get(line.strip().lower(), key)
        if key in (27, ord('q'), ord('Q')):
            return None
        if key in (ord('s'), ord('S')):
            return []
        if key in (10, 13):
            try:
                return camera_frames(camera, sequence)
            except RuntimeError:
                print('没有取齐 5 张新帧。画面恢复后再按回车，当前点位未记录。', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--camera', help='在小车桌面打开实时预览，例如 /dev/video0')
    source.add_argument('--images', nargs='+', metavar='点位=路径')
    parser.add_argument('--parking', action='store_true', help='相机模式最后拍停车区')
    parser.add_argument('--parking-image', help='图片模式的停车区图或目录')
    model_source = parser.add_mutually_exclusive_group()
    model_source.add_argument('--model', type=Path, help='旧街区方法的停车区模型目录；默认 latest_bike_state.json')
    model_source.add_argument('--street-model', type=Path, help='显式测试独立街区 bike_presence 候选，不改默认模型')
    args = parser.parse_args()
    if args.camera and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        parser.error('相机预览需要图形桌面，请在小车桌面的终端运行。')
    task = 'bike_presence' if args.street_model else 'bike_state'
    model, meta, directory = P.load_model(task, args.street_model or args.model)
    if task == 'bike_state':
        meta = dict(meta, confidence=CONFIDENCE)
    root = HERE / 'checks' / 'street_vehicles'
    camera = None
    output = None
    window = 'Non-motor vehicles'
    window_open = False
    street, records, parking = {}, [], None
    stopped = False
    try:
        if args.camera:
            camera = open_camera(args.camera)
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            window_open = True
        root.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_'), dir=str(root)))
        if args.images:
            for item in args.images:
                point, _, path = item.partition('=')
                point = point.upper()
                if point not in POINTS or not path:
                    parser.error('写法：A1=路径，点位为 %s' % '/'.join(POINTS))
                street[point], record = read_point(model, meta, image_frames(path), output, point)
                records.append(record)
                print('%s：人偶面前非机动车 %d 辆（逐帧 %s）' % (point, street[point], record['per_frame_counts']), flush=True)
            if args.parking_image:
                parking = read_parking(image_frames(args.parking_image), output)
        else:
            points = POINTS + (['停车区'] if args.parking else [])
            for point in points:
                frames = preview_frames(camera, window, point)
                if frames is None:
                    stopped = True
                    break
                if not frames:
                    continue
                if point == '停车区':
                    parking = read_parking(frames, output)
                    continue
                street[point], record = read_point(model, meta, frames, output, point)
                records.append(record)
                print('  %s：人偶面前非机动车 %d 辆（逐帧 %s）' % (point, street[point], record['per_frame_counts']), flush=True)
    except (RuntimeError, cv2.error) as exc:
        print('非机动车测试失败：%s' % exc, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        if output is None:
            return 130
        stopped = True
    finally:
        if camera is not None:
            camera.close()
        if window_open:
            cv2.destroyAllWindows()
    text = sentence(street, parking)
    summary = dict(sentence=None if stopped else text, street_counts=street, points=records, parking=parking,
                   street_model=str(directory), street_task=task,
                   foreground_rule=(dict(confidence=CONFIDENCE, bottom=FOREGROUND_BOTTOM, min_width=MIN_WIDTH, min_aspect=MIN_ASPECT, max_per_point=MAX_PER_POINT) if task == 'bike_state' else None),
                   missing_points=[p for p in POINTS if p not in street], independent_accuracy_established=False)
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if stopped:
        print('已提前结束，保留已采集的点位。')
    elif summary['missing_points']:
        print('注意：未识别点位 %s，按无车计' % ','.join(summary['missing_points']))
    print('结果目录：%s' % output)
    if not stopped:
        print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
