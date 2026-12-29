#!/usr/bin/env python3
"""Local reader for seven-character competition plates."""
import argparse
import json
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from character_synth import ALNUM, PROVINCES
from plate_geometry import locate_plate_by_glyphs
from test_plate import (PROVINCE_MODEL, combine_highest_province_with_ocr,
                        first_character_candidate, ocr_latin_suffix, read_image)

HERE = Path(__file__).resolve().parent
# 11-25：黑底牌面用原黑底模型（实测稳定）；蓝底牌面用加入蓝底实拍训练的模型（重训黑底会多出错号，所以分开）
MODEL = HERE / 'models/plate_reader/20261124_seven_glyphs/model.torchscript.pt'
BLUE_MODEL = HERE / 'models/plate_reader/20261125_blue_white_v2/model.torchscript.pt'
_blue_model = []
CHARACTERS = PROVINCES + ALNUM
CENTERS = (.126, .268, .456, .569, .684, .798, .912)
PANEL_SIZE = (240, 88)
MIN_GLYPH_SCORE = .58
CROP_OCR_TIMEOUT_S = 1.5
INCLUDE_BLUE = True
# 模型目录里有 glyph_norm.json（{"narrow": true}）才对细长字保持宽度；旧模型按原方式拉满
NARROW_GLYPHS = bool(json.loads((MODEL.parent / 'glyph_norm.json').read_text()).get('narrow')) \
    if (MODEL.parent / 'glyph_norm.json').exists() else False
BLUE_TAG = 1000          # 蓝底候选（白边框外轮廓）的标记（不参与黑底亮度阈值判断）
BLUE_BLOCK_TAG = 1001    # 蓝底候选（直接找蓝色块，牌印在白纸上时用）


def normalize_glyph(mask):
    rows, cols = np.where(mask)
    if not len(rows):
        return None
    left, right = cols.min(), cols.max() + 1
    top, bottom = rows.min(), rows.max() + 1
    glyph = cv2.copyMakeBorder(mask[top:bottom, left:right], 2, 2, 2, 2,
                              cv2.BORDER_CONSTANT, value=0)
    canvas = np.full((48, 48), .12, np.float32)
    height, width = glyph.shape
    if NARROW_GLYPHS and width < .4 * height:
        # 11-25：细长字（蓝牌的"1"等）不横向拉满，否则成了一整块白，模型当成拒识
        span = int(np.clip(round(34 * width / float(height) * 1.6), 6, 34))
        left = 7 + (34 - span) // 2
        canvas[7:41, left:left + span] = cv2.resize(glyph, (span, 34), interpolation=cv2.INTER_CUBIC) / 255.0
    else:
        canvas[7:41, 7:41] = cv2.resize(glyph, (34, 34), interpolation=cv2.INTER_CUBIC) / 255.0
    return canvas[None]


def extract_glyphs(panel):
    width, height = PANEL_SIZE
    gray = cv2.cvtColor(panel, cv2.COLOR_BGR2GRAY)
    interior = gray[round(height * .09):round(height * .88)]
    threshold = max(75, cv2.threshold(interior[:, 8:-8], 0, 255,
                                     cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
    mask = (interior > threshold).astype(np.uint8)
    mask[:, :6] = mask[:, -5:] = 0
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    glyphs, sizes = [], []
    used = set()
    for index, expected in enumerate(CENTERS):
        keep = []
        for label, (left, top, span, tall, area) in enumerate(stats[1:], 1):
            center = (left + span / 2) / width
            if label in used or abs(center - expected) > (.080 if index == 0 else .074):
                continue
            if (area >= 14 and tall >= (5 if index == 0 else 20) and span >= 2
                    and span <= width * (.177 if index == 0 else .123)
                    and (index == 0 or span / tall > .12)
                    and 9 < centers[label][1] < mask.shape[0] - 10):
                keep.append((float(area) / (1 + abs(center - expected) * 24), label))
        if not keep:
            return None
        if index != 0:
            keep = [max(keep)]
        selected = [label for _, label in keep]
        used.update(selected)
        glyph_mask = np.isin(labels, selected).astype(np.uint8) * 255
        rows = np.where(glyph_mask)[0]
        size = int(rows.max() - rows.min() + 1)
        if size < 22:
            return None
        sizes.append(size)
        glyphs.append(normalize_glyph(glyph_mask))
    return np.stack(glyphs), sizes


def panel_candidates(image, include_dark=True):
    limit = image.max(axis=2)
    span = limit - image.min(axis=2)
    width, height = PANEL_SIZE
    destination = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32)
    thresholds = [(95, 28, (7, 5)), (65, 44, (7, 5)), (125, 35, (7, 5)), (145, 45, (7, 5))]
    if include_dark:
        thresholds.extend([(24, 20, (7, 5)), (12, 12, (7, 5)), (35, 25, (3, 3))])
    masks = []
    for lightness, chroma, kernel_size in thresholds:
        binary = ((limit < lightness) & (span < chroma)).astype(np.uint8)
        masks.append((lightness, binary, kernel_size))
    if INCLUDE_BLUE:
        # 11-25：比赛牌底色可能偏蓝；白字。蓝底面板 = 蓝色明显高于红色、且不是白色的区域
        # 蓝牌一般带白色细边框：取白色区域外轮廓（边框围成的矩形）作为牌面；面板内部须偏蓝或偏黑（见下）
        for low, chroma in ((150, 60), (125, 70), (175, 50)):
            masks.append((BLUE_TAG, ((image.min(axis=2) > low) & (span < chroma)).astype(np.uint8), (3, 3)))
        # 蓝牌印在白纸上（白边框和白纸连成一片）：直接找被非蓝色包围的蓝色块
        blue_minus_red = image[:, :, 0].astype(np.int16) - image[:, :, 2].astype(np.int16)
        blue_block = (blue_minus_red > 40).astype(np.uint8)
        # 先闭运算把白字填回牌面，再开运算断开牌面和车身蓝色之间的细连接
        blue_block = cv2.morphologyEx(blue_block, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
        for size in (7, 11):
            masks.append((BLUE_BLOCK_TAG, cv2.morphologyEx(blue_block, cv2.MORPH_OPEN,
                                                     cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))), (3, 3)))
    for lightness, binary, kernel_size in masks:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        mode = cv2.RETR_EXTERNAL if lightness == BLUE_TAG else cv2.RETR_LIST
        contours = cv2.findContours(binary, mode, cv2.CHAIN_APPROX_SIMPLE)[0]
        for contour in contours:
            rectangle = cv2.minAreaRect(contour)
            short, long = sorted(rectangle[1])
            if not (17 <= short <= 130 and 54 <= long <= 580 and 2.0 <= long / short <= 5.4):
                continue
            fill = cv2.contourArea(contour) / (short * long)
            if fill < (.44 if lightness < 40 else .46):
                continue
            points = sorted(cv2.boxPoints(rectangle), key=lambda point: point[0])
            left_top, left_bottom = sorted(points[:2], key=lambda point: point[1])
            right_top, right_bottom = sorted(points[2:], key=lambda point: point[1])
            if abs(right_top[1] - left_top[1]) > .32 * long:
                continue
            quad = np.array([left_top, right_top, right_bottom, left_bottom], np.float32)
            x, y, box_width, box_height = cv2.boundingRect(quad)
            if x < 0 or y < 0 or x + box_width > image.shape[1] or y + box_height > image.shape[0]:
                continue
            matrix = cv2.getPerspectiveTransform(quad, destination)
            panel = cv2.warpPerspective(image, matrix, PANEL_SIZE)
            if lightness in (BLUE_TAG, BLUE_BLOCK_TAG):
                if dark_or_blue_panel(panel) != 'blue':       # 黑底牌由上面的暗色阈值负责
                    continue
                panel = inner_panel(panel)
                if panel is None:
                    continue
            segmented = extract_glyphs(panel)
            if segmented is None:
                continue
            glyphs, sizes = segmented
            score = fill + .7 * (lightness == 95) - np.std(sizes) / PANEL_SIZE[1]
            yield {'box': [x, y, x + box_width, y + box_height], 'quad': quad,
                   'blue': lightness in (BLUE_TAG, BLUE_BLOCK_TAG),
                   'panel': panel, 'glyphs': glyphs, 'geometry_score': float(score)}


def dark_or_blue_panel(panel):
    """白边框围成的牌面：内部底色要么偏蓝（B 明显高于 R）、要么偏黑；白纸、白墙等排除。"""
    height = panel.shape[0]
    inner = panel[round(height * .15):round(height * .85), 12:-12].reshape(-1, 3).astype(np.int16)
    gray = inner.mean(axis=1)
    background = inner[gray < np.percentile(gray, 60)]        # 去掉白字，只看底色
    b, g, r = background.mean(axis=0)
    if b - r > 30 and b > 60:
        return 'blue'
    return 'dark' if background.max(axis=1).mean() < 90 else None


def reader_color(panel):
    inner = panel[13:-13, 12:-12].reshape(-1, 3)
    lightness = inner.mean(axis=1)
    background = inner[lightness <= np.percentile(lightness, 60)].mean(axis=0)
    blue, _, red = background
    if blue > 60 and blue - red > 40:
        return 'blue'
    if background.max() < 90 and np.ptp(background) <= 12:
        return 'black'
    return 'ambiguous'


def inner_panel(panel):
    """白边框牌面：裁到边框内的底色区域（去掉白边框、旁边贴的白纸），再拉回标准尺寸。"""
    height, width = panel.shape[:2]
    pixels = panel.astype(np.int16)
    blue = pixels[:, :, 0] - pixels[:, :, 2] > 30
    dark = pixels.max(axis=2) < 90
    # 底色只取占多数的那一种（蓝牌只认蓝色，旁边的黑胶带、阴影不算牌面）
    background = blue if blue.mean() >= dark.mean() else dark
    def span(profile, minimum):
        # 最长的一段连续"多数为底色"的行/列（白字会让个别行列底色变少，允许短暂低于阈值）
        good = np.convolve(profile > .3, np.ones(5) / 5, 'same') > .5
        best, start = (0, 0), None
        for index, flag in enumerate(list(good) + [False]):
            if flag and start is None:
                start = index
            elif not flag and start is not None:
                if index - start > best[1] - best[0]:
                    best = (start, index)
                start = None
        return best if best[1] - best[0] >= minimum else None
    cols = span(background.mean(axis=0), width * .5)
    rows = span(background.mean(axis=1), height * .5)
    if cols is None or rows is None:
        return None
    (left, right), (top, bottom) = cols, rows
    # 首字（如"川"）第一笔常贴着牌面左缘：左右各留一点边，避免被裁掉或被分割时的边缘清零吃掉
    pad = int(round((right - left) * .035))
    left, right = max(0, left - pad), min(width, right + pad)
    if (right - left) / float(bottom - top) < 2.0:
        return None
    return cv2.resize(panel[top:bottom, left:right], PANEL_SIZE, interpolation=cv2.INTER_LINEAR)


def blue_model():
    if not _blue_model:
        _blue_model.append(torch.jit.load(str(BLUE_MODEL), map_location='cpu').eval()
                           if BLUE_MODEL.exists() else None)
    return _blue_model[0]


@lru_cache(maxsize=1)
def province_model():
    return torch.jit.load(str(PROVINCE_MODEL), map_location='cpu').eval()


def read_located_plate(image, box):
    left, top, right, bottom = box
    crop = image[top:bottom, left:right]
    result = {'plate': None, 'bbox': box, 'method': 'province_tesseract'}
    try:
        provinces = first_character_candidate(crop, model=province_model())
    except (RuntimeError, ValueError, OSError, cv2.error) as error:
        result.update(candidate=None, reason='已定位牌面，省字候选失败：%s' % error)
        return result
    ocr_error = None
    try:
        latin_raw, elapsed_ms = ocr_latin_suffix(crop, timeout=CROP_OCR_TIMEOUT_S)
    except (RuntimeError, ValueError, OSError, cv2.error) as error:
        latin_raw, elapsed_ms = '', None
        ocr_error = str(error)
    plate, details = combine_highest_province_with_ocr(provinces, latin_raw, elapsed_ms)
    if len(details['latin_ocr_normalized']) != 6:
        plate = None
    if ocr_error:
        plate = None
    ocr = {key: details[key] for key in
           ('selected_province', 'latin_ocr_normalized', 'latin_ocr_last_six', 'latin_ocr_ms')}
    if ocr_error:
        ocr['error'] = ocr_error
    if plate:
        reason = None
    elif ocr_error:
        reason = '已定位牌面，本地OCR失败：%s' % ocr_error
    else:
        reason = '已定位牌面，本地OCR未读出有效的完整号码'
    result.update(plate=plate, candidate=candidate_reading({'ocr': ocr}), ocr=ocr, reason=reason)
    return result


def glyph_text(indices):
    return ''.join(CHARACTERS[value] if value < len(CHARACTERS) else '?' for value in indices)


def valid_glyph_plate(text):
    return (text[0] in PROVINCES and text[1] in ALNUM[:24]
            and all(char in ALNUM for char in text[2:]))


def glyph_read(scores):
    text = glyph_text(scores.argmax(axis=1))
    confidence = scores.max(axis=1)
    return {'candidate': text, 'accepted': bool(valid_glyph_plate(text) and confidence.min() >= MIN_GLYPH_SCORE),
            'scores': [round(float(value), 4) for value in confidence]}


def candidate_reading(result):
    """Return the best available text even when the reader rejected its confidence."""
    if not isinstance(result, dict):
        return None
    value = result.get('plate') or result.get('candidate')
    if value:
        value = str(value).strip()
        return value or None
    ocr = result.get('ocr') or {}
    province = ocr.get('selected_province') or {}
    prefix = province.get('character') or ''
    suffix = ocr.get('latin_ocr_last_six')
    if suffix is None:
        suffix = ocr.get('latin_ocr_normalized') or ''
    value = (str(prefix) + str(suffix)).strip()
    return value or None


def vote_readings(readings):
    """Prefer the most frequent complete read; otherwise vote on partial reads.

    Confidence rejection does not remove a candidate. Ties keep the first seen
    reading, matching the live frame order and avoiding alphabetical guessing.
    """
    values = [str(value).strip() for value in readings if value is not None and str(value).strip()]
    complete = [value for value in values if len(value) == 7 and '?' not in value]
    pool = complete or values
    if not pool:
        return {'reading': None, 'votes': 0, 'complete': False, 'rule': 'no_candidate'}
    counts = {}
    for value in pool:
        counts[value] = counts.get(value, 0) + 1
    highest = max(counts.values())
    winner = next(value for value in pool if counts[value] == highest)
    return {'reading': winner, 'votes': highest, 'complete': bool(complete),
            'rule': 'most_frequent_complete' if complete else 'most_frequent_partial'}


def analyze(image, model, include_dark=True):
    options = sorted(panel_candidates(image, include_dark=include_dark),
                     key=lambda item: item['geometry_score'], reverse=True)[:12]
    if not options:
        box = locate_plate_by_glyphs(image)
        if box is not None:
            return read_located_plate(image, box)
        return {'plate': None, 'bbox': None, 'reason': '未找到完整的七字符牌面'}
    colors = [reader_color(item['panel']) for item in options]
    blue_reader = blue_model() if any(color != 'black' for color in colors) else None
    names = ['blue' if color == 'blue' and blue_reader is not None else 'black' for color in colors]
    predictions = [None] * len(options)
    with torch.no_grad():
        for name, reader in (('black', model), ('blue', blue_reader)):
            picked = [index for index, preferred in enumerate(names) if preferred == name]
            if not picked:
                continue
            glyphs = np.concatenate([options[index]['glyphs'] for index in picked])
            scores = torch.softmax(reader(torch.from_numpy(glyphs)), dim=1).numpy()
            for offset, index in enumerate(picked):
                predictions[index] = scores[7 * offset:7 * (offset + 1)]
    ranked = []
    for index, (item, scores) in enumerate(zip(options, predictions)):
        read = glyph_read(scores)
        ranked.append((read['accepted'], item['geometry_score'] + float(scores.max(axis=1).mean()), index, read))
    _, _, index, read = max(ranked, key=lambda row: row[:2])
    item, color = options[index], colors[index]
    reads = {names[index]: read}
    if color != 'black':
        if blue_reader is None:
            return {'plate': None, 'bbox': item['box'], 'panel_color': color, 'method': 'blue_priority',
                    'reason': '蓝底模型不可用'}
        if 'blue' not in reads:
            with torch.no_grad():
                scores = torch.softmax(blue_reader(torch.from_numpy(item['glyphs'])), dim=1).numpy()
            reads['blue'] = glyph_read(scores)
        read = reads['blue']
    return {'plate': read['candidate'] if read['accepted'] else None, 'candidate': read['candidate'],
            'bbox': item['box'], 'method': 'blue_priority' if color != 'black' else 'seven_glyphs',
            'scores': read['scores'], 'panel_color': color, 'model_candidates': reads,
            'reason': None if read['accepted'] else '字符位置或置信度未通过'}


def recognize(frame, model, truth):
    started = time.monotonic()
    result = analyze(frame, model)
    result['elapsed_s'] = round(time.monotonic() - started, 3)
    result['output_candidate'] = candidate_reading(result)
    if truth is not None:
        result['truth_match'] = result['output_candidate'] == truth.replace('·', '').strip().upper()
    return result


def mark_frame(frame, result):
    marked = frame.copy()
    if result['bbox']:
        left, top, right, bottom = result['bbox']
        color = (0, 220, 0) if result['plate'] else (0, 170, 255)
        cv2.rectangle(marked, (left, top), (right - 1, bottom - 1), color, 2)
    return marked


def save_result(frame, result):
    root = HERE / 'checks'
    root.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix='seven_glyphs_', dir=str(root)))
    cv2.imwrite(str(output / 'source.png'), frame)
    if result['bbox']:
        left, top, right, bottom = result['bbox']
        cv2.imwrite(str(output / 'plate.png'), frame[top:bottom, left:right])
    cv2.imwrite(str(output / 'marked.png'), mark_frame(frame, result))
    (output / 'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
    reading = result.get('output_candidate') or candidate_reading(result)
    label = '车牌：%s' % reading if result.get('plate') else \
        '车牌第一候选：%s' % reading if reading else '车牌：%s' % result.get('reason', '未识别')
    print(label, flush=True)
    print('测试结果目录：%s' % output, flush=True)


def preview_image(frame, title, hint, color=(255, 255, 255)):
    from vision_overlay import text

    header = np.full((64, frame.shape[1], 3), 25, np.uint8)
    text(header, title, (8, 5), color, 24)
    text(header, hint, (8, 34), (200, 200, 200), 17)
    return np.vstack((header, frame))


def preview(device, model, truth):
    from mission_camera import LatestCamera

    window = 'Plate preview | S save | R resume | Q quit'
    hint = '自动框牌 | S 保存并定格  R 继续预览  Q 退出'
    waiting = preview_image(np.zeros((480, 640, 3), np.uint8), '等待相机新画面', hint)
    camera = LatestCamera(int(device) if device.isdigit() else device)
    sequence = 0
    frozen = False
    window_open = False
    recent = []            # 最近5帧的候选读数（低置信度也计入）
    stable = None          # (号码, 代表帧原图, 结果, 投票信息)
    try:
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        window_open = True
        while True:
            if not frozen:
                try:
                    frame, meta = camera.after(float('-inf'), timeout=.1, sequence=sequence)
                except RuntimeError:
                    frame = None
                    display = waiting
                else:
                    sequence = meta['sequence']
                    result = recognize(frame, model, truth)
                    reading = result.get('output_candidate')
                    recent = (recent + [(reading, frame.copy(), result)])[-5:]
                    vote = vote_readings([item[0] for item in recent])
                    if vote['reading']:
                        selected = next((item for item in recent
                                         if item[0] == vote['reading'] and
                                         item[2].get('plate') == vote['reading']),
                                        next(item for item in recent if item[0] == vote['reading']))
                        stable = (vote['reading'], selected[1], selected[2], vote)
                    if stable and not any(item[0] == stable[0] for item in recent):
                        stable = None          # 换牌后旧号码已不在最近5帧里
                    marked = mark_frame(frame, result)
                    if stable:
                        count = sum(item[0] == stable[0] for item in recent)
                        accepted = any(item[0] == stable[0] and item[2].get('plate') == stable[0]
                                       for item in recent)
                        if stable[3]['complete']:
                            title, color = '车牌：%s（完整读数，%d帧）' % (stable[0], count), \
                                ((0, 220, 0) if accepted else (0, 200, 200))
                        else:
                            title, color = '车牌候选：%s（%d帧中最多）' % (stable[0], count), (0, 170, 255)
                    elif reading:
                        title, color = '车牌第一候选：' + reading, (0, 170, 255)
                    else:
                        title, color = result['reason'], (0, 170, 255)
                    display = preview_image(marked, title, hint, color)
            cv2.imshow(window, display)
            key = cv2.waitKey(20) & 0xff
            if key in (ord('q'), ord('Q'), 27):
                break
            if key in (ord('r'), ord('R')):
                frozen = False
            if key in (ord('s'), ord('S'), ord(' ')) and not frozen and frame is not None:
                if stable:                     # 保存最近一次稳定读出号码的那一帧
                    saved_frame, saved_result = stable[1], stable[2]
                    marked = mark_frame(saved_frame, saved_result)
                else:
                    saved_frame, saved_result = frame, result
                save_result(saved_frame, saved_result)
                frozen = True
                display = preview_image(marked, title, '已保存 | R 继续预览  Q 退出', color)
    finally:
        camera.close()
        if window_open:
            cv2.destroyWindow(window)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--image', type=Path, help='离线图片')
    source.add_argument('--camera', help='RGB相机设备，例如 /dev/video1；S保存定格，R继续，Q退出')
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--truth', help='真实号码，只用于识别结束后的比对')
    args = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    model = torch.jit.load(str(args.model), map_location='cpu').eval()
    if args.camera:
        sys.path.insert(0, str(HERE.parent / 'src/competition/scripts'))
        try:
            preview(args.camera, model, args.truth)
        except KeyboardInterrupt:
            return
    else:
        frame = read_image(args.image)
        save_result(frame, recognize(frame, model, args.truth))


if __name__ == '__main__':
    main()
