#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""鼠标标注人偶；原图只读，框和类别独立保存，可继续上次进度。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path[:] = [p for p in sys.path if 'python2.7' not in p]
import cv2
import numpy as np
from mission_io import atomic_json

LABELS = ['community', 'non_community', 'back']
COLORS = [(0, 190, 0), (0, 0, 230), (170, 120, 0)]
PACKAGE = Path(__file__).resolve().parent.parent
HEADER = 68


def prepare(session, district, part, output=None):
    session = Path(session).resolve()
    files = sorted(p for p in (session / 'images').glob('*')
                   if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
    if not files:
        raise ValueError('未找到采集目录下的images图片：%s' % session)
    output = Path(output) if output else PACKAGE / 'datasets' / 'people_labels' / session.name / 'annotations.json'
    entries = []
    for path in files:
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError('无法读取原图：%s' % path)
        entries.append({'image': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                        'width': frame.shape[1], 'height': frame.shape[0],
                        'objects': [], 'reviewed': False})
    if output.exists():
        data = json.loads(output.read_text(encoding='utf8'))
        if (data.get('format') != 'people_boxes_v1' or data.get('labels') != LABELS
                or Path(data.get('session', '')).resolve() != session
                or data.get('district') != district or data.get('part') != part):
            raise ValueError('标注文件与本次场次/街区/部分不一致，请指定独立--output')
        # 兼容归档前的场次路径，同时继续校验每张原图及其顺序。
        saved_images = [(Path(e['image']).resolve(), e['sha256']) for e in data['images']]
        current_images = [(Path(e['image']), e['sha256']) for e in entries]
        if saved_images != current_images:
            raise ValueError('原图清单/内容已变化，停止以保护已有标注')
    else:
        data = {'format': 'people_boxes_v1', 'session': str(session), 'district': district,
                'part': part, 'labels': LABELS, 'split_group': session.name,
                'note': 'back不计入当前部分人数；跨部分正面重复须另行去重；reviewed才表示本图标全',
                'images': entries}
    return data, output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', help='包含images/的采集目录')
    parser.add_argument('--district', choices=['A', 'B'], default='A')
    parser.add_argument('--part', type=int, default=1)
    parser.add_argument('--output', help='独立标注JSON路径；默认datasets/people_labels/<场次>/annotations.json')
    args = parser.parse_args(argv)
    if args.part < 1:
        parser.error('--part必须为正整数')
    if not os.environ.get('DISPLAY'):
        parser.error('请在小车图形桌面终端执行，需要鼠标窗口')
    data, output = prepare(args.session, args.district, args.part, args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    state = {'index': next((i for i, e in enumerate(data['images']) if not e['reviewed']), 0),
             'label': 0, 'start': None, 'end': None}
    window = 'People labels | 1 community  2 non-community  3 back'

    def save():
        atomic_json(str(output), data)

    def mouse(event, x, y, flags, param):
        entry = data['images'][state['index']]
        point = (min(max(x, 0), entry['width']), min(max(y - HEADER, 0), entry['height']))
        if event == cv2.EVENT_RBUTTONDOWN and HEADER <= y < HEADER + entry['height']:
            # 右键：删除鼠标所在的框（重叠时删最小的那个），用于去掉预填的错框
            inside = [(o['bbox'][2] - o['bbox'][0]) * (o['bbox'][3] - o['bbox'][1])
                      for o in entry['objects']]
            hits = [i for i, o in enumerate(entry['objects'])
                    if o['bbox'][0] <= point[0] <= o['bbox'][2] and o['bbox'][1] <= point[1] <= o['bbox'][3]]
            if hits:
                entry['objects'].pop(min(hits, key=lambda i: inside[i]))
                entry['reviewed'] = False
                save()
            return
        if event == cv2.EVENT_LBUTTONDOWN and HEADER <= y < HEADER + entry['height']:
            state['start'] = state['end'] = point
        elif event == cv2.EVENT_MOUSEMOVE and state['start'] is not None:
            state['end'] = point
        elif event == cv2.EVENT_LBUTTONUP and state['start'] is not None:
            a, b = state['start'], point
            box = [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]
            if box[2] - box[0] >= 5 and box[3] - box[1] >= 5:
                entry['objects'].append({'label': LABELS[state['label']], 'bbox': box})
                entry['reviewed'] = False
                save()
            state['start'] = state['end'] = None

    print('1=社区 2=非社区 3=背面；先选类别，再鼠标拖框。每个正面人偶都标。', flush=True)
    print('N/回车=确认本图标全并下一张；P=上一张；U=撤销最后框；右键=删除所点的框；Q/Esc=保存退出。', flush=True)
    print('背面不在当前部分计数；真实工作人员不标。标注：%s' % output, flush=True)
    try:
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(window, mouse)
        save()
        while True:
            entry = data['images'][state['index']]
            frame = cv2.imread(entry['image'])
            if frame is None:
                raise ValueError('原图无法读取：%s' % entry['image'])
            canvas = np.full((frame.shape[0] + HEADER, frame.shape[1], 3), 240, np.uint8)
            canvas[HEADER:] = frame
            title = '%d/%d | class: %s | boxes: %d | reviewed: %s' % (
                state['index'] + 1, len(data['images']), LABELS[state['label']], len(entry['objects']), entry['reviewed'])
            cv2.putText(canvas, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .46, (0, 0, 0), 1)
            cv2.putText(canvas, '1 CM  2 NCM  3 BACK | drag box | R-click delete | N next P prev U undo Q quit',
                        (8, 48), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 1)
            for obj in entry['objects']:
                color = COLORS[LABELS.index(obj['label'])]
                x1, y1, x2, y2 = obj['bbox']
                cv2.rectangle(canvas, (x1, y1 + HEADER), (x2, y2 + HEADER), color, 2)
                cv2.putText(canvas, obj['label'], (x1, max(HEADER + 12, y1 + HEADER - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
            if state['start'] is not None:
                a, b = state['start'], state['end']
                cv2.rectangle(canvas, (a[0], a[1] + HEADER), (b[0], b[1] + HEADER), COLORS[state['label']], 1)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(30) & 0xff
            if key in (27, ord('q'), ord('Q')):
                break
            if key in (ord('1'), ord('2'), ord('3')):
                state['label'] = key - ord('1')
            elif key in (ord('u'), ord('U')) and entry['objects']:
                entry['objects'].pop()
                entry['reviewed'] = False
                save()
            elif key in (ord('n'), ord('N'), 10, 13):
                entry['reviewed'] = True
                save()
                if state['index'] == len(data['images']) - 1:
                    print('已到最后一张；可按P复查，Q退出。', flush=True)
                else:
                    state['index'] += 1
                state['start'] = state['end'] = None
            elif key in (ord('p'), ord('P')):
                state['index'] = max(0, state['index'] - 1)
                state['start'] = state['end'] = None
    except KeyboardInterrupt:
        pass
    finally:
        save()
        cv2.destroyAllWindows()
        print('已保存：%s；已确认完整标注%d/%d张' % (
            output, sum(e['reviewed'] for e in data['images']), len(data['images'])), flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError) as exc:
        print('标注失败：%s' % exc, file=sys.stderr)
        sys.exit(1)
