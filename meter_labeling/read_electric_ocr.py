#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read a digital meter using the screen detector and digit OCR candidates."""
import argparse
from collections import Counter, deque
import datetime
import json
from pathlib import Path
import sys
import uuid

import cv2
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'vision_training'))
import detector as detection
import electric_screen_bright
from train_electric_ocr import create_hog, read_value
sys.path.insert(0, str(ROOT / 'src' / 'competition' / 'scripts'))
from mission_camera import find_camera


def load_reader(screen_directory=None, ocr_directory=None):
    """screen_directory=None：用亮度法找屏幕（11-22起默认，68/68标注图找对）；否则用检测模型。"""
    if screen_directory is not None:
        screen_directory = Path(screen_directory).resolve()
        screen_metadata = json.loads((screen_directory / 'model.json').read_text(encoding='utf-8'))
        if (screen_metadata.get('task') != 'electric_screen' or
                screen_metadata.get('status') != 'complete'):
            raise ValueError('屏幕定位模型未完成或任务不符：' + str(screen_directory))
    if ocr_directory is None:
        index = json.loads((HERE / 'latest_electric_ocr.json').read_text(encoding='utf-8'))
        ocr_directory = Path(index['model'])
    ocr_directory = Path(ocr_directory).resolve()
    ocr_metrics = json.loads((ocr_directory / 'metrics.json').read_text(encoding='utf-8'))
    if ocr_metrics.get('scope') != 'digital_meter_character_ocr_development_only':
        raise ValueError('数字OCR模型目录不符：' + str(ocr_directory))
    svm = cv2.ml.SVM_load(str(ocr_directory / 'digits_svm.xml'))
    if svm is None or not svm.isTrained():
        raise ValueError('无法加载数字OCR模型：' + str(ocr_directory))
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    if screen_directory is None:
        return dict(screen_model=None, screen_metadata=None, screen_directory='brightness',
                    ocr_model=svm, ocr_directory=ocr_directory, hog=create_hog())
    screen_model = torch.jit.load(str(screen_directory / 'model.torchscript.pt'),
                                  map_location='cpu').eval()
    return dict(screen_model=screen_model, screen_metadata=screen_metadata,
                screen_directory=screen_directory, ocr_model=svm,
                ocr_directory=ocr_directory, hog=create_hog())


def read_frame(frame, reader, confidence):
    if reader['screen_model'] is None:
        panel = electric_screen_bright.find_panel(frame)
        if panel is None:
            return dict(detections=[], candidates=[], candidate=None, screen_bbox=None,
                        reason='未找到符合尺寸/比例的亮屏面板')
        panel_bbox, darkness = panel
        x1, y1, x2, y2 = panel_bbox
        bbox = [x1, y1, x2, y1 + int(round(electric_screen_bright.DIGIT_ROW_FRACTION * (y2 - y1)))]
        panel_aspect = (x2 - x1) / float(max(1, y2 - y1))
        evidence = electric_screen_bright.digit_row_evidence(frame, bbox)
        # 11-28：不再因对比度低拒读（比赛中读错与未识别同样不得分）；对比度只留档。
        # 数字行先拉伸对比度再读（过曝/偏暗都适用）。
        enhanced = electric_screen_bright.stretch_digit_row(frame, bbox)
        value = read_value(reader['ocr_model'], reader['hog'], dict(frame=enhanced, bbox=bbox, value=''))
        item = dict(value=value, confidence=1.0, bbox=bbox, digit_evidence=evidence,
                    panel_aspect=round(panel_aspect, 3), panel_below_luma=round(darkness, 2))
        return dict(detections=[], candidates=[item] if value else [], candidate=value,
                    screen_bbox=bbox, digit_evidence=evidence,
                    reason=None if value else '数字分类器未返回合法读数')
    metadata = reader['screen_metadata']
    detections = detection.detect(reader['screen_model'], frame, metadata['labels'],
                                  metadata['image_size'], confidence=confidence)
    candidates = []
    for item in detections:
        bbox = [int(round(value)) for value in item['bbox']]
        evidence = electric_screen_bright.digit_row_evidence(frame, bbox)
        if not evidence['valid']:
            continue
        record = dict(frame=frame, bbox=bbox, value='')
        value = read_value(reader['ocr_model'], reader['hog'], record)
        if value:
            candidates.append(dict(value=value, confidence=float(item['confidence']), bbox=bbox,
                                   digit_evidence=evidence))
    candidates.sort(key=lambda item: item['confidence'], reverse=True)
    return dict(detections=detections, candidates=candidates,
                candidate=candidates[0]['value'] if candidates else None,
                screen_bbox=candidates[0]['bbox'] if candidates else None)


def annotate(frame, result, stable):
    output = frame.copy()
    for index, item in enumerate(result['candidates']):
        x1, y1, x2, y2 = item['bbox']
        color = (0, 220, 0) if index == 0 else (0, 180, 255)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        cv2.putText(output, '%s %.2f' % (item['value'], item['confidence']),
                    (max(0, x1), max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    .55, color, 2, cv2.LINE_AA)
    title = 'stable=%s  candidates=%d' % (stable or 'pending', len(result['candidates']))
    cv2.rectangle(output, (0, 0), (output.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(output, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX,
                .58, (255, 255, 255), 1, cv2.LINE_AA)
    return output


def stable_read(history, min_votes):
    votes = Counter(value for value in history if value)
    if not votes:
        return None
    value, count = votes.most_common(1)[0]
    return value if count >= min_votes else None


def save_result(output_root, frame, annotated_frame, result, stable, reader, confidence):
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    directory = Path(output_root).resolve() / (timestamp + '_' + uuid.uuid4().hex[:8])
    directory.mkdir(parents=True, exist_ok=False)
    raw_path, annotated_path = directory / 'frame.png', directory / 'annotated.png'
    if not cv2.imwrite(str(raw_path), frame) or not cv2.imwrite(str(annotated_path), annotated_frame):
        raise RuntimeError('测试帧保存失败：' + str(directory))
    payload = dict(scope='live_electric_meter_reading_development_test',
                   raw_image=str(raw_path), annotated_image=str(annotated_path),
                   candidate= result['candidate'], stable_reading=stable,
                   detections=result['candidates'], screen_confidence_threshold=confidence,
                   screen_model=str(reader['screen_directory']),
                   ocr_model=str(reader['ocr_directory']),
                   independent_accuracy_established=False)
    (directory / 'result.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return directory


def image_files(path):
    path = Path(path)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise ValueError('图片路径不存在：' + str(path))
    return sorted(item for item in path.iterdir() if item.suffix.lower() in
                  ('.png', '.jpg', '.jpeg', '.bmp'))


def run_images(paths, reader, confidence):
    history = deque(maxlen=5)
    for path in paths:
        frame = cv2.imread(str(path))
        if frame is None:
            print('%s\timage_error' % path)
            continue
        result = read_frame(frame, reader, confidence)
        history.append(result['candidate'])
        stable = stable_read(history, 3)
        print('%s\t%s\tstable=%s\tboxes=%d' % (
            path.name, result['candidate'] or 'not_found', stable or 'pending',
            len(result['candidates'])))


def run_camera(camera, reader, confidence, output_root):
    camera = find_camera(camera)
    device = cv2.VideoCapture(camera)
    if not device.isOpened():
        raise RuntimeError('无法打开相机：' + camera)
    device.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    device.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    history = deque(maxlen=5)
    frame_count = 0
    previous_stable = None
    last_frame = last_result = last_overlay = None
    window = 'Digital meter auto read - S save, Q quit'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    print('已开启自动找屏幕和数字读取；S保存当前帧，Q退出。')
    print('候选模型仅作测试；终端只在5帧中至少3帧一致时输出稳定读数。')
    try:
        while True:
            ok, frame = device.read()
            if not ok or frame is None:
                continue
            frame_count += 1
            result = read_frame(frame, reader, confidence)
            history.append(result['candidate'])
            stable = stable_read(history, 3)
            if stable and stable != previous_stable:
                print('稳定读数：' + stable)
                previous_stable = stable
            overlay = annotate(frame, result, stable)
            cv2.imshow(window, overlay)
            last_frame, last_result, last_overlay = frame.copy(), result, overlay
            key = cv2.waitKey(1) & 0xff
            if key in (ord('q'), ord('Q'), 27):
                break
            if key in (ord('s'), ord('S')) and last_frame is not None:
                directory = save_result(output_root, last_frame, last_overlay,
                                        last_result, stable, reader, confidence)
                print('已保存测试帧：' + str(directory))
    finally:
        device.release()
        cv2.destroyAllWindows()
    print('相机测试结束：共处理%d帧，最终稳定读数：%s' % (
        frame_count, previous_stable or '无'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--camera', help='camera device such as /dev/video0')
    source.add_argument('--image', type=Path)
    source.add_argument('--images', type=Path)
    parser.add_argument('--screen-model', type=Path, default=None,
                        help='屏幕检测模型目录；不写则用亮度法找屏幕（默认）')
    parser.add_argument('--ocr-model', type=Path,
                        help='defaults to meter_labeling/latest_electric_ocr.json')
    parser.add_argument('--screen-confidence', type=float, default=.05)
    parser.add_argument('--output-root', type=Path,
                        default=HERE / 'checks' / 'electric_ocr' / 'live')
    args = parser.parse_args(argv)
    if not 0.001 <= args.screen_confidence <= .99:
        parser.error('--screen-confidence must be in [0.001, 0.99]')
    reader = load_reader(args.screen_model, args.ocr_model)
    if args.camera:
        run_camera(args.camera, reader, args.screen_confidence, args.output_root)
    else:
        paths = image_files(args.image or args.images)
        run_images(paths, reader, args.screen_confidence)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
