#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Live automatic plate preview; keeps the camera view responsive during OCR."""
import argparse
import datetime
import json
from pathlib import Path
import sys
import tempfile
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

import plate_candidate as plate_reader
from test_plate import parse_bbox


HERE = Path(__file__).resolve().parent
FONT_PATHS = ('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
              '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')
HEADER = 77


def font():
    for path in FONT_PATHS:
        if Path(path).is_file():
            return ImageFont.truetype(path, 17)
    raise RuntimeError('找不到中文字体，无法显示车牌首字')


def recognize(frame, model, bbox=None):
    """Use the same reader and confidence-independent candidate as mission."""
    source = frame
    offset = (0, 0)
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        source = frame[y1:y2, x1:x2]
        offset = (x1, y1)
    result = plate_reader.analyze(source, model)
    candidate = plate_reader.candidate_reading(result)
    result['output_candidate'] = candidate
    result['confidence_passed'] = bool(result.get('plate'))
    result['status'] = 'recognized' if result.get('plate') else \
        'candidate' if candidate else 'unrecognized'
    result['source'] = 'live_plate_candidate_reader'
    result['truth_used_in_prediction'] = False
    if result.get('bbox'):
        x1, y1, x2, y2 = result['bbox']
        result['bbox'] = [x1 + offset[0], y1 + offset[1],
                          x2 + offset[0], y2 + offset[1]]
    return result


def summarize_readings(recent):
    """Vote over recent (reading, frame, result) rows using mission's exact rule."""
    vote = plate_reader.vote_readings([row[0] for row in recent])
    if vote['reading'] is None:
        return {'vote': vote, 'selected': None}
    matches = [row for row in recent if row[0] == vote['reading']]
    selected = next((row for row in matches if row[2].get('plate') == vote['reading']), matches[0])
    return {'vote': vote, 'selected': selected}


class LatestRecognizer:
    def __init__(self, model):
        self.model = model
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.closed = threading.Event()
        self.pending = None
        self.result = None
        self.thread = threading.Thread(target=self._run, name='plate_ocr')
        self.thread.daemon = True
        self.thread.start()

    def submit(self, frame, generation, capture_sequence, bbox=None):
        with self.lock:
            self.pending = (frame.copy(), generation, capture_sequence, time.time(), bbox)
        self.wake.set()

    def latest(self):
        with self.lock:
            return self.result

    def clear(self):
        with self.lock:
            self.pending = None
            self.result = None

    def _run(self):
        while not self.closed.is_set():
            if not self.wake.wait(.1):
                continue
            self.wake.clear()
            with self.lock:
                job = self.pending
                self.pending = None
            if job is None:
                continue
            frame, generation, capture_sequence, captured_at, bbox = job
            started = time.monotonic()
            try:
                output = recognize(frame, self.model, bbox)
            except Exception as exc:
                output = {'status': 'error', 'plate': None, 'candidate': None,
                          'output_candidate': None, 'bbox': list(bbox) if bbox else None,
                          'error': str(exc)}
            output.update(frame=frame, generation=generation, capture_sequence=capture_sequence,
                          captured_at=captured_at,
                          inference_ms=round((time.monotonic() - started) * 1000))
            with self.lock:
                self.result = output
                if self.pending is not None:
                    self.wake.set()

    def close(self):
        self.closed.set()
        self.wake.set()
        self.thread.join(timeout=3)


def render(frame, result, summary, sample_count, text_font):
    height, width = frame.shape[:2]
    canvas = Image.new('RGB', (width, height + HEADER), (25, 25, 25))
    canvas.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), (0, HEADER))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 4), '自动找牌候选  R 重置  S 保存  Q 退出', font=text_font, fill='white')
    bbox = result.get('bbox') if result else None
    vote = summary['vote']
    current = result.get('output_candidate') if result else None
    if vote['reading']:
        selected_result = summary['selected'][2]
        accepted = bool(selected_result.get('plate') == vote['reading'])
        if vote['complete'] and accepted:
            label, colour = '车牌号：%s（完整读数，%d帧中%d票）' % (
                vote['reading'], sample_count, vote['votes']), (60, 245, 95)
        else:
            kind = '完整号码' if vote['complete'] else '部分读数'
            label, colour = '车牌第一候选：%s（%s，%d帧中%d票）' % (
                vote['reading'], kind, sample_count, vote['votes']), (0, 170, 255)
    else:
        label, colour = (current or (result or {}).get('reason') or
                         (result or {}).get('error') or '等待车牌候选'), (255, 200, 75)
        if current:
            label = '本帧第一候选：' + current
    draw.text((8, 31), label, font=text_font, fill=colour)
    status = '当前帧：%s' % current if current else '当前帧：未读出字符候选'
    if result and result.get('confidence_passed'):
        status += '（置信门槛通过）'
    elif current:
        status += '（低置信候选仍参与投票）'
    draw.text((8, 55), status, font=text_font, fill=(190, 190, 190))
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        draw.rectangle((x1, y1 + HEADER, x2, y2 + HEADER), outline=(255, 215, 50), width=2)
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def save(output, number, result, summary, sample_count, text_font):
    stem = '%04d_%s' % (number, datetime.datetime.now().strftime('%H%M%S_%f'))
    frame = result['frame']
    marked = render(frame, result, summary, sample_count, text_font)
    raw_path = output / (stem + '_raw.png')
    if not cv2.imwrite(str(raw_path), frame):
        raise IOError('保存车牌原图失败')
    if not cv2.imwrite(str(output / (stem + '_marked.png')), marked):
        raise IOError('保存车牌识别框图失败')
    record = {key: value for key, value in result.items() if key != 'frame'}
    record.update(voting=summary['vote'], sample_count=sample_count,
                  note='动态车牌识别；完整候选优先，否则部分候选按频次投票；低置信候选计入。')
    (output / (stem + '.json')).write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    return stem


def run(args):
    if not sys.stdout.isatty():
        print('视频自动找车牌。S保存当前多数候选，R清空记录换牌，Q退出并输出一次。', flush=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    text_font = font()
    model = torch.jit.load(str(plate_reader.MODEL), map_location='cpu').eval()
    # 11-23：改用后台线程持续取最新帧（与人偶预览相同），画面不积压、不卡；编号变了自动找RGB相机
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/competition/scripts'))
    from mission_camera import LatestCamera
    try:
        camera = LatestCamera(int(args.camera) if str(args.camera).isdigit() else args.camera)
    except RuntimeError as error:
        raise RuntimeError('%s；请先退出其他相机窗口' % error)
    sequence = 0
    recognizer = LatestRecognizer(model)
    window = 'Plate live | auto ROI | R reset | S save | Q quit'
    output = None
    generation = 0
    saved = 0
    recent = []
    last_processed = None
    latest_result = None
    try:
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)       # 原尺寸显示，不拉伸（拉伸会模糊）
        while True:
            try:
                frame, meta = camera.after(float('-inf'), timeout=0.2, sequence=sequence)
                sequence = meta['sequence']
            except RuntimeError:
                frame = None
            if frame is None:
                waiting = np.zeros((480 + HEADER, 640, 3), np.uint8)
                cv2.putText(waiting, 'Waiting for fresh camera frame | Q quit',
                            (12, 42), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
                cv2.imshow(window, waiting)
                if cv2.waitKey(30) & 0xff in (ord('q'), ord('Q'), 27):
                    break
                continue
            bbox = (parse_bbox(args.bbox, frame.shape[1], frame.shape[0]) if args.bbox else None)
            recognizer.submit(frame, generation, meta['sequence'], bbox)
            result = recognizer.latest()
            if result and result.get('generation') == generation:
                key = (generation, result.get('capture_sequence'))
                if key != last_processed:
                    latest_result = result
                    recent.append((result.get('output_candidate'), result['frame'].copy(), result))
                    recent = recent[-5:]
                    last_processed = key
            summary = summarize_readings(recent)
            display_frame = latest_result['frame'] if latest_result else frame
            display = render(display_frame, latest_result, summary, len(recent), text_font)
            cv2.imshow(window, display)
            key = cv2.waitKey(20) & 0xff
            if key in (ord('q'), ord('Q'), 27):
                break
            if key in (ord('r'), ord('R')):
                generation += 1
                recognizer.clear()
                recent = []
                latest_result = None
                last_processed = None
                print('已清空最高记录，开始识别新车牌。', flush=True)
            if key in (ord('s'), ord('S')):
                summary = summarize_readings(recent)
                if summary['selected'] is None:
                    print('尚无车牌字符候选，未保存。', flush=True)
                    continue
                if output is None:
                    args.output.mkdir(parents=True, exist_ok=True)
                    output = Path(tempfile.mkdtemp(
                        prefix=datetime.datetime.now().strftime('live_%Y%m%d_%H%M%S_'),
                        dir=str(args.output)))
                saved += 1
                name = save(output, saved, summary['selected'][2], summary, len(recent), text_font)
                print('已保存：%s/%s' % (output, name), flush=True)
    finally:
        camera.close()
        recognizer.close()
        cv2.destroyAllWindows()
    summary = summarize_readings(recent)
    if summary['selected'] is not None:
        vote = summary['vote']
        result = summary['selected'][2]
        label = '识别结果' if vote['complete'] and result.get('plate') == vote['reading'] else '第一候选'
        print('%s：%s（%d帧中%d票）' % (label, vote['reading'], len(recent), vote['votes']), flush=True)
    else:
        print('识别结果：未识别（没有字符候选）', flush=True)
    print('动态识别结束；保存 %d 组。%s' % (saved, ('目录：' + str(output)) if output else ''), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', default='/dev/video0')
    parser.add_argument('--bbox', help='仅诊断用：指定固定整牌框；默认自动找牌')
    parser.add_argument('--output', type=Path, default=HERE / 'checks')
    args = parser.parse_args()
    try:
        return run(args)
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print('动态测试失败：%s' % error, file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
