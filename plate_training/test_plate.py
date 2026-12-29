#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-frame plate test; defaults to the same candidate reader used by mission.

Legacy OCR and synthetic alphanumeric paths remain available for explicit diagnosis.
No missing characters are filled from a known test number. Truth is only scored.
"""
import argparse
import datetime
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from character_synth import ALNUM, PROVINCES
from plate_detector import detect_plate
from province_plate import first_character_canvas


HERE = Path(__file__).resolve().parent
PROVINCE_MODEL = HERE / 'models/province_plate/20261119_narrow_v3/province.torchscript.pt'
ALNUM_MODEL = HERE / 'models/alnum_synth/20261118_corrected/alnum.torchscript.pt'
LATIN_WHITELIST = ALNUM
LATIN_FIRST_LETTERS = ALNUM[:24]
MIN_PROVINCE_SCORE = .35


def read_image(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('无法读取图片：%s' % path)
    return image


def capture_one(device):
    camera = cv2.VideoCapture(int(device) if str(device).isdigit() else str(device))
    if not camera.isOpened():
        raise RuntimeError('无法打开相机：%s' % device)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    window = 'Plate test | S capture | Q quit'
    try:
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError('相机没有返回新画面')
            cv2.imshow(window, frame)
            key = cv2.waitKey(20) & 0xff
            if key in (ord('s'), ord('S'), ord(' ')):
                return frame.copy()
            if key in (ord('q'), ord('Q'), 27):
                raise KeyboardInterrupt
    finally:
        camera.release()
        cv2.destroyWindow(window)


def parse_bbox(value, width, height):
    try:
        x1, y1, x2, y2 = [int(item.strip()) for item in value.split(',')]
    except (ValueError, TypeError):
        raise ValueError('--bbox 格式应为 x1,y1,x2,y2')
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError('车牌框超出图片范围')
    if x2 - x1 < 35 or y2 - y1 < 14:
        raise ValueError('车牌框太小，请框住完整牌面')
    return x1, y1, x2, y2


def first_character_candidate(plate, model=None):
    canvas = first_character_canvas(plate)
    if canvas is None:
        return []
    if model is None:
        torch.set_num_threads(4)
        model = torch.jit.load(str(PROVINCE_MODEL), map_location='cpu').eval()
    with torch.no_grad():
        probabilities = torch.softmax(model(torch.from_numpy(canvas[None, None])), dim=1)[0]
    values, indices = torch.topk(probabilities, 3)
    return [{'character': PROVINCES[int(index)], 'score': round(float(score), 4)}
            for score, index in zip(values, indices)]


def segmented_alnum_candidate(plate):
    """Show the six synthetic-model letters/digits when projection yields 7 glyphs."""
    height, width = plate.shape[:2]
    top, bottom = int(height * .16), height - int(height * .16)
    if bottom <= top or width < 35:
        return {'segmented_glyphs': 0, 'text': None, 'characters': []}
    gray = cv2.cvtColor(plate[top:bottom, 3:width - 3], cv2.COLOR_BGR2GRAY)
    columns = (gray > 140).sum(axis=0)
    active = columns >= max(3, int(gray.shape[0] * .1))
    runs = []
    start = None
    for column, is_active in enumerate(active):
        if is_active and start is None:
            start = column
        elif not is_active and start is not None:
            runs.append((start, column - 1))
            start = None
    if start is not None:
        runs.append((start, len(active) - 1))
    runs = [(left, right) for left, right in runs if right - left + 1 >= 5]
    if len(runs) != 7:
        return {'segmented_glyphs': len(runs), 'text': None, 'characters': []}
    torch.set_num_threads(4)
    model = torch.jit.load(str(ALNUM_MODEL), map_location='cpu')
    model.eval()
    characters = []
    for left, right in runs[1:]:
        rows, _ = np.where(gray[:, left:right + 1] > 140)
        if len(rows) == 0:
            return {'segmented_glyphs': len(runs), 'text': None, 'characters': []}
        y1 = max(0, int(rows.min()) - 2)
        y2 = min(gray.shape[0], int(rows.max()) + 3)
        x1 = max(0, left - 2)
        x2 = min(gray.shape[1], right + 3)
        glyph = gray[y1:y2, x1:x2]
        low, high = np.percentile(glyph, [5, 98])
        glyph = np.clip((glyph.astype(np.float32) - low) / max(high - low, 1), 0, 1)
        target_height = 34
        target_width = min(44, max(1, int(glyph.shape[1] * target_height / glyph.shape[0])))
        glyph = cv2.resize(glyph, (target_width, target_height),
                           interpolation=cv2.INTER_CUBIC)
        canvas = np.full((48, 48), .12, dtype=np.float32)
        center_x = (48 - target_width) // 2
        center_y = (48 - target_height) // 2
        canvas[center_y:center_y + target_height,
               center_x:center_x + target_width] = glyph
        with torch.no_grad():
            probabilities = torch.softmax(
                model(torch.from_numpy(canvas[None, None])), dim=1)[0]
        values, indices = torch.topk(probabilities, 3)
        characters.append({
            'bbox_xyxy': [3 + x1, top + y1, 3 + x2, top + y2],
            'top3': [{'character': ALNUM[int(index)], 'score': round(float(score), 4)}
                     for score, index in zip(values, indices)],
        })
    return {'segmented_glyphs': 7,
            'text': ''.join(item['top3'][0]['character'] for item in characters),
            'characters': characters}


def normalized(text):
    return re.sub(r'[\s·.・-]', '', text).upper()


def ocr_latin_suffix(plate, timeout=None):
    height, width = plate.shape[:2]
    top = max(0, int(height * .14))
    bottom = min(height, height - int(height * .14))
    left = min(width - 1, int(width * .18))
    right = max(left + 1, width - 4)
    crop = plate[top:bottom, left:right]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    enlarged = cv2.resize(255 - gray, None, fx=4, fy=4,
                          interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(enlarged, 25, 25, 25, 25,
                                cv2.BORDER_CONSTANT, value=255)
    with tempfile.NamedTemporaryFile(suffix='.png') as temporary:
        if not cv2.imwrite(temporary.name, padded):
            raise RuntimeError('无法准备英数字OCR临时图')
        start = time.monotonic()
        try:
            environment = dict(__import__('os').environ)
            environment['OMP_THREAD_LIMIT'] = '1'
            process = subprocess.run(
                ['tesseract', temporary.name, 'stdout', '-l', 'eng', '--psm', '13',
                 '-c', 'tessedit_char_whitelist=' + LATIN_WHITELIST],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                universal_newlines=True, env=environment, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RuntimeError('英数字OCR超时')
        except OSError as error:
            raise RuntimeError('无法运行Tesseract：%s' % error)
        if process.returncode:
            raise RuntimeError('英数字OCR失败：' + process.stderr.strip())
        elapsed_ms = round((time.monotonic() - start) * 1000)
    return process.stdout.strip(), elapsed_ms


def combine_highest_province_with_ocr(province_top3, latin_raw, elapsed_ms):
    latin_text = normalized(latin_raw)
    first = max(province_top3, key=lambda item: item['score']) if province_top3 else None
    suffix = latin_text[-6:] if len(latin_text) >= 6 else None
    valid_suffix = bool(suffix and suffix[0] in LATIN_FIRST_LETTERS and
                        all(ch in LATIN_WHITELIST for ch in suffix))
    valid_province = bool(first and first['score'] >= MIN_PROVINCE_SCORE)
    final_plate = first['character'] + suffix if valid_province and valid_suffix else None
    return final_plate, {
        'latin_ocr_raw': latin_raw,
        'latin_ocr_normalized': latin_text,
        'latin_ocr_last_six': suffix,
        'latin_ocr_ms': elapsed_ms,
        'selected_province': first,
        'minimum_province_score': MIN_PROVINCE_SCORE,
        'province_score_passed': valid_province,
        'selection_rule': 'highest_province_score_plus_ocr_last_six',
        'suffix_valid': valid_suffix,
        'note': 'score仅是省字模型分数，不是整串车牌置信度；低于合成留出集设定的门槛则拒识。省字未有不同真实号码的独立成绩。',
    }


def hybrid_candidate(details):
    """Keep the best partial legacy OCR reading even if its confidence gate failed."""
    province = details.get('selected_province') or {}
    prefix = province.get('character') or ''
    suffix = details.get('latin_ocr_last_six')
    if suffix is None:
        suffix = details.get('latin_ocr_normalized') or ''
    value = (str(prefix) + str(suffix)).strip()
    return value or None


def analyze(image, bbox, source, truth=None, mode='hybrid', detection=None):
    x1, y1, x2, y2 = bbox
    plate = image[y1:y2, x1:x2]
    height, width = plate.shape[:2]
    province_top3 = first_character_candidate(plate)
    alnum_synthetic = (segmented_alnum_candidate(plate) if mode == 'models' else
                       {'segmented_glyphs': None, 'text': None, 'characters': []})
    result = {
        'status': 'automatic_plate_roi' if detection else 'explicit_plate_roi_diagnostic',
        'mode': mode,
        'source': source,
        'source_sha256': None,
        'image_size': [image.shape[1], image.shape[0]],
        'plate_bbox_xyxy': list(bbox),
        'bbox_source': 'automatic' if detection else 'explicit_bbox',
        'plate_detection': detection,
        'plate_width_px': width,
        'province_synthetic_top3': province_top3,
        'alnum_synthetic_candidate': alnum_synthetic,
        'final_plate': None,
        'automatic_plate_detection_tested': bool(detection),
        'province_model': str(PROVINCE_MODEL),
        'note': '首字为合成模型候选；真实号码只用于结果核对，不参与识别或回填。',
    }
    if mode == 'hybrid':
        latin_raw, elapsed_ms = ocr_latin_suffix(plate)
        result['final_plate'], result['hybrid'] = combine_highest_province_with_ocr(
            province_top3, latin_raw, elapsed_ms)
        result['output_candidate'] = result['final_plate'] or hybrid_candidate(result['hybrid'])
        result['candidate_exact'] = (result['output_candidate'] == normalized(truth)
                                     if truth else None)
    result['plate_confirmed_by_full_read'] = bool(result['final_plate'])
    if detection and mode == 'hybrid' and result['final_plate'] is None:
        result['status'] = 'automatic_candidate_unrecognized'
    if truth:
        truth_value = normalized(truth)
        result['truth_for_scoring_only'] = truth_value
        result['first_character_in_training_charset'] = truth_value[:1] in PROVINCES
        result['province_synthetic_exact'] = (
            province_top3[0]['character'] == truth_value[:1]
            if truth_value[:1] in PROVINCES and province_top3 else None)
        result['alnum_synthetic_exact'] = alnum_synthetic['text'] == truth_value[1:]
        if mode == 'hybrid':
            result['hybrid']['latin_ocr_last_six_exact'] = result['hybrid']['latin_ocr_last_six'] == truth_value[1:]
            result['final_plate_exact'] = result['final_plate'] == truth_value
    return result, plate


def save_result(image, plate, bbox, result, output_root):
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_')
    directory = Path(tempfile.mkdtemp(prefix=stamp, dir=str(output_root)))
    annotated = image.copy()
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        colour = (0, 0, 255) if result.get('final_plate') else (0, 200, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), colour, 2)
        if not cv2.imwrite(str(directory / 'plate_crop.png'), plate):
            raise RuntimeError('无法保存车牌裁图')
    if not cv2.imwrite(str(directory / 'marked.png'), annotated):
        raise RuntimeError('无法保存框图')
    if result['source'] == 'camera':
        if not cv2.imwrite(str(directory / 'camera_original.png'), image):
            raise RuntimeError('无法保存相机原图')
    (directory / 'result.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return directory


def analyze_candidate_frame(image, source, truth=None, bbox=None):
    """Run the same automatic reader as mission and preserve low-confidence text."""
    import plate_candidate

    model = torch.jit.load(str(plate_candidate.MODEL), map_location='cpu').eval()
    crop = image
    offset = (0, 0)
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        crop = image[y1:y2, x1:x2]
        offset = (x1, y1)
    reading = plate_candidate.analyze(crop, model)
    candidate = plate_candidate.candidate_reading(reading)
    result_bbox = reading.get('bbox')
    if result_bbox:
        x1, y1, x2, y2 = result_bbox
        result_bbox = [x1 + offset[0], y1 + offset[1],
                       x2 + offset[0], y2 + offset[1]]
    result = dict(reading)
    result.update(status=('recognized' if reading.get('plate') else
                          'candidate' if candidate else 'unrecognized'),
                  mode='candidate', source=source, source_sha256=None,
                  image_size=[image.shape[1], image.shape[0]],
                  plate_bbox_xyxy=result_bbox,
                  bbox_source='explicit_bbox' if bbox is not None else 'automatic_candidate_reader',
                  final_plate=reading.get('plate'), output_candidate=candidate,
                  confidence_passed=bool(reading.get('plate')),
                  automatic_plate_detection_tested=bbox is None,
                  truth_used_in_prediction=False,
                  note='使用与mission相同的plate_candidate读牌器；候选与真值只在读取后核对。')
    if result_bbox:
        result['bbox'] = result_bbox
        x1, y1, x2, y2 = result_bbox
        plate = image[y1:y2, x1:x2]
    else:
        plate = None
    if truth:
        truth_value = normalized(truth)
        result['truth_for_scoring_only'] = truth_value
        result['candidate_exact'] = candidate == truth_value
        result['final_plate_exact'] = reading.get('plate') == truth_value
    return result, plate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--image', type=Path, help='已有照片路径')
    source.add_argument('--camera', help='相机设备，如 /dev/video0')
    parser.add_argument('--bbox', help='仅诊断用：指定整牌框 x1,y1,x2,y2；默认自动找牌')
    parser.add_argument('--truth', help='测试牌真实号码，仅在识别完成后核对')
    parser.add_argument('--mode', choices=('candidate', 'models', 'hybrid'), default='candidate',
                        help='默认使用正式plate_candidate并输出第一候选；hybrid/models仅作旧链路诊断')
    parser.add_argument('--output', type=Path, default=HERE / 'checks')
    args = parser.parse_args()
    if args.image:
        image = read_image(args.image)
        source_name = str(args.image.resolve())
    else:
        image = capture_one(args.camera)
        source_name = 'camera'
    explicit_bbox = (parse_bbox(args.bbox, image.shape[1], image.shape[0])
                     if args.bbox else None)
    if args.mode == 'candidate':
        result, plate = analyze_candidate_frame(image, source_name, args.truth, explicit_bbox)
        bbox = result.get('plate_bbox_xyxy')
    else:
        detection = None if explicit_bbox else detect_plate(image)
        bbox = explicit_bbox if explicit_bbox else (detection['bbox_xyxy'] if detection else None)
        if bbox is None:
            result, plate = ({'status': 'plate_not_found', 'mode': args.mode,
                              'source': source_name, 'source_sha256': None,
                              'image_size': [image.shape[1], image.shape[0]],
                              'plate_bbox_xyxy': None, 'bbox_source': 'automatic',
                              'plate_detection': None, 'final_plate': None,
                              'automatic_plate_detection_tested': True}, None)
        else:
            result, plate = analyze(image, bbox, source_name, args.truth,
                                    args.mode, detection)
    if args.image:
        result['source_sha256'] = hashlib.sha256(args.image.read_bytes()).hexdigest()
    directory = save_result(image, plate, bbox, result, args.output)
    if bbox is None and args.mode != 'candidate':
        print('识别结果：未识别（未自动找到车牌框）')
    elif args.mode == 'candidate':
        candidate = result.get('output_candidate')
        if result.get('confidence_passed'):
            print('识别结果：%s' % candidate)
        elif candidate:
            print('车牌第一候选：%s' % candidate)
        else:
            print('识别结果：未识别（%s）' % result.get('reason', '未找到可读候选'))
    elif args.mode == 'hybrid':
        hybrid = result['hybrid']
        selected = hybrid['selected_province']
        if result['final_plate']:
            print('识别结果：%s（省字score %.4f）' % (result['final_plate'], selected['score']))
        elif result.get('output_candidate'):
            print('车牌第一候选：%s（省字score %.4f）' % (
                result['output_candidate'], selected['score']))
        else:
            print('识别结果：未识别（没有读出字符候选）')
    else:
        print('合成省字模型候选（仅参考）：%s' % result['province_synthetic_top3'])
        print('合成英数字模型候选（仅参考）：%s' %
              (result['alnum_synthetic_candidate']['text'] or '分字失败'))
    if args.truth and bbox is not None:
        matched = (result.get('candidate_exact') if args.mode in ('candidate', 'hybrid') else
                   result.get('final_plate_exact'))
        print('真值核对：%s' % ('正确' if matched else '错误'))
    print('结果目录：%s' % directory)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('已取消测试')
        sys.exit(130)
    except Exception as error:
        print('测试失败：%s' % error, file=sys.stderr)
        sys.exit(1)
