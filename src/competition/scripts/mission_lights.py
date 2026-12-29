# -*- coding: utf-8 -*-
"""固定灯箱 ROI 的本地 HSV 判断。无有效标定时拒绝启动，不猜灯箱位置。"""
from __future__ import division, print_function, unicode_literals

import os
import time

import cv2
import numpy as np
import yaml


def load_lights(path, tags):
    if not tags:
        return {}
    if not os.path.isfile(path):
        raise ValueError('缺少灯光标定 %s；先运行 run.sh light-calib <灯名>' % path)
    with open(path) as stream:
        config = yaml.safe_load(stream) or {}
    lights = config.get('lights', {})
    checks = []
    for tag in tags:
        item = lights.get(tag, {})
        checks.append((tag, item))
        for route, sub in sorted((item.get('routes') or {}).items()):
            checks.append(('%s（路线%s）' % (tag, route), sub))
    for tag, item in checks:
        roi = item.get('roi', [])
        if (len(roi) != 4 or any(type(v) is not int for v in roi) or
                min(roi[:2]) < 0 or min(roi[2:]) <= 0 or
                item.get('axis') not in ('vertical', 'horizontal') or
                item.get('order') not in (['red', 'yellow', 'green'], ['green', 'yellow', 'red']) or
                item.get('frame_size') != [640, 480]):
            raise ValueError('%s 的 ROI/方向/灯序/画面尺寸未标定' % tag)
        if roi[0] + roi[2] > 640 or roi[1] + roi[3] > 480:
            raise ValueError('%s 的 ROI 超出画面' % tag)
    return lights


def light_config(item, route=None):
    """同一盏灯在不同路线上停车点不同（11-27：路线1/2的2号灯停点相距72cm），
    lights.yaml 里可按路线另存 routes: {"1": {...}, "2": {...}}；没有该路线就用顶层标定。"""
    sub = (item.get('routes') or {}).get(str(route)) if route is not None else None
    return sub or item


TEMPLATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config', 'light_templates')
_templates = {}


def _dark(frame):
    return (cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 2] < 70).astype(np.float32)


def _template(config):
    """标定时保存的整帧原图 + 手框灯箱 → 半分辨率的"黑色灯箱形状"样板。
    灯箱内部不黑的地方（灯珠，亮/灭随灯色变）不参与比较，所以红/黄/绿哪盏亮都能对上。"""
    name = config.get('template')
    if not name:
        return None
    path = os.path.join(TEMPLATE_DIR, name)
    key = (path, tuple(config['roi']))
    if key not in _templates:
        frame = cv2.imread(path)
        if frame is None:
            _templates[key] = None
            return None
        x, y, w, h = config['roi']
        H, W = frame.shape[:2]
        m = max(4, h // 4)   # 带一圈灯箱外的亮背景，靠边缘定位
        X1, Y1, X2, Y2 = max(0, x - m), max(0, y - m), min(W, x + w + m), min(H, y + h + m)
        dark = _dark(frame)[Y1:Y2, X1:X2]
        inner = np.zeros(dark.shape, np.uint8)
        inner[y - Y1:y - Y1 + h, x - X1:x - X1 + w] = 1
        holes = cv2.dilate(((inner > 0) & (dark < 0.5)).astype(np.uint8), np.ones((5, 5), np.uint8))
        care = np.where((holes > 0) & (inner > 0), 0, 1).astype(np.float32)
        half = lambda a: cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_NEAREST)
        _templates[key] = (half(dark), half(care), (x - X1, y - Y1, w, h))
    return _templates[key]


def match_housing(frame, config, min_score=0.75):
    """11-27：按用户手框的灯箱样板，在标定框附近按 0.75～1.3 倍缩放找灯箱。
    停车位置差几厘米灯箱就会在画面里移位/变大小，固定框会偏；对得上(≥min_score)就用找到的框。"""
    template = _template(config)
    if template is None:
        return None
    dark0, care0, (ox, oy, w, h) = template
    x, y, rw, rh = config['roi']
    H, W = frame.shape[:2]
    x1, y1 = max(0, x - rw // 2), max(0, y - rh)
    x2, y2 = min(W, x + rw + rw // 2), min(H, y + 2 * rh)
    region = _dark(frame)[y1:y2, x1:x2]
    region = cv2.resize(region, (region.shape[1] // 2, region.shape[0] // 2), interpolation=cv2.INTER_NEAREST)
    best = None
    for scale in (0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3):
        tw, th = int(round(dark0.shape[1] * scale)), int(round(dark0.shape[0] * scale))
        if tw < 10 or th < 5 or tw > region.shape[1] or th > region.shape[0]:
            continue
        t = cv2.resize(dark0, (tw, th), interpolation=cv2.INTER_NEAREST)
        c = cv2.resize(care0, (tw, th), interpolation=cv2.INTER_NEAREST)
        result = cv2.matchTemplate(region, t, cv2.TM_SQDIFF, mask=c) / max(1.0, float(c.sum()))
        low, _, (mx, my), _ = cv2.minMaxLoc(result)
        if best is None or 1 - low > best[0]:
            best = (1 - low, x1 + 2 * mx + int(ox * scale), y1 + 2 * my + int(oy * scale),
                    int(w * scale), int(h * scale))
    if best is None or best[0] < min_score:
        return None
    _, bx, by, bw, bh = best
    bx, by = max(0, bx), max(0, by)
    return (bx, by, min(bw, W - bx), min(bh, H - by), config['axis'])


def find_housing(frame, config):
    """在标定框附近（左右上下各外扩一倍）找黑色灯箱；找到返回 (x, y, w, h, axis)，否则 None。
    11-23 实车：停车位姿的小误差会让固定框偏出灯箱；灯箱实际是横排；亮着的灯会把灯箱
    "切掉"一格（只剩约2格长的黑块），此时向更亮的一端补齐到 3 格。"""
    x, y, width, height = config['roi']
    H, W = frame.shape[:2]
    x1, y1 = max(0, x - width), max(0, y - height)
    x2, y2 = min(W, x + 2 * width), min(H, y + 2 * height)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    value = hsv[:, :, 2]
    # 亮灯的光晕又亮又饱和；白墙亮但不饱和。用它决定往哪一端补格。
    glow = (hsv[:, :, 1].astype(np.float32) / 255.0) * value.astype(np.float32)
    dark = (value[y1:y2, x1:x2] < 70).astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))   # 去掉细电线
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    best = None
    for index in range(1, count):
        bx, by, bw, bh, area = [int(v) for v in stats[index]]
        long_side, short_side = max(bw, bh), max(1, min(bw, bh))
        if not (1.3 <= long_side / float(short_side) <= 4.5 and area >= 0.6 * bw * bh
                and bw * bh >= 0.08 * width * height):
            continue
        cx, cy = bx + x1 + bw / 2.0, by + y1 + bh / 2.0
        if not (x - 0.5 * width <= cx <= x + 1.5 * width and y - 0.5 * height <= cy <= y + 1.5 * height):
            continue   # 离标定框太远，不是这盏灯
        if best is None or area > best[4]:
            best = (bx + x1, by + y1, bw, bh, area)
    if best is None:
        return None
    bx, by, bw, bh, _ = best
    axis = 'horizontal' if bw >= bh else 'vertical'
    short = min(bw, bh)
    missing = 3 * short - max(bw, bh)
    if missing > 0.4 * short:   # 少了一格：亮灯那一格不是黑色
        if axis == 'horizontal':
            before = glow[by:by + bh, max(0, bx - missing):bx]
            after = glow[by:by + bh, bx + bw:min(W, bx + bw + missing)]
            if before.size and (not after.size or before.mean() > after.mean()):
                bx = max(0, bx - missing)
            bw = min(W - bx, bw + missing)
        else:
            before = glow[max(0, by - missing):by, bx:bx + bw]
            after = glow[by + bh:min(H, by + bh + missing), bx:bx + bw]
            if before.size and (not after.size or before.mean() > after.mean()):
                by = max(0, by - missing)
            bh = min(H - by, bh + missing)
    return (bx, by, bw, bh, axis)


def classify_slots(frame, config):
    """灯箱三等分，最亮的一格就是亮着的灯（亮灯中心常过曝成白色，不能只看颜色）。"""
    housing = match_housing(frame, config) or find_housing(frame, config)
    if housing is None:
        # 11-27：灯箱挨着显示器/黑色地面时自动找不到。标定框本身框住整个灯箱（长宽比≥2）就直接用它三等分
        x, y, width, height = config['roi']
        if max(width, height) >= 2 * min(width, height):
            housing = (x, y, width, height, 'horizontal' if width >= height else 'vertical')
        else:
            return 'unknown', None
    x, y, width, height, axis = housing
    value = cv2.cvtColor(frame[y:y + height, x:x + width], cv2.COLOR_BGR2HSV)[:, :, 2]
    levels = []
    for slot in range(3):
        if axis == 'horizontal':
            cell = value[:, slot * width // 3:(slot + 1) * width // 3]
        else:
            cell = value[slot * height // 3:(slot + 1) * height // 3, :]
        # 只量灯珠所在的内部区域；边缘的白色背景、灯箱边框或反光不参与亮度比较。
        # 灯珠过曝成白色仍保留，不能只依赖饱和颜色来判断。
        cell_height, cell_width = cell.shape
        margin_y, margin_x = cell_height // 10, cell_width // 10
        cell = cell[margin_y:cell_height - margin_y, margin_x:cell_width - margin_x]
        if not cell.size:
            return 'unknown', None
        levels.append(float(np.percentile(cell, 95)))
    ranked = sorted(range(3), key=lambda i: -levels[i])
    top, second = levels[ranked[0]], levels[ranked[1]]
    if top < 170 or top - second < 50:
        return 'unknown', (x, y, width, height, axis, levels)
    return config['order'][ranked[0]], (x, y, width, height, axis, levels)


def classify(frame, config):
    """先按灯箱亮格判断；找不到灯箱时退回原来的固定框颜色判断。"""
    if [frame.shape[1], frame.shape[0]] == config['frame_size']:
        color, _ = classify_slots(frame, config)
        if color != 'unknown':
            return color
    return classify_roi(frame, config)


def classify_roi(frame, config):
    x, y, width, height = config['roi']
    if [frame.shape[1], frame.shape[0]] != config['frame_size']:
        return 'unknown'
    crop = frame[y:y + height, x:x + width]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # 高亮 + 高饱和；白色反光不算灯。多个颜色同时满足时保守等待。
    hue, sat, val = cv2.split(hsv)
    bright = (sat >= 100) & (val >= 160)
    masks = {'red': bright & ((hue <= 10) | (hue >= 170)),
             'yellow': bright & (hue >= 18) & (hue <= 38),
             'green': bright & (hue >= 40) & (hue <= 90)}
    candidates = []
    min_area = max(5, int(width * height * 0.003))
    for color, mask in masks.items():
        count, labels, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        for index in range(1, count):
            if stats[index, cv2.CC_STAT_AREA] < min_area:
                continue
            cx, cy = centers[index]
            position = cy / height if config['axis'] == 'vertical' else cx / width
            slot = config['order'].index(color)
            if abs(position - (slot + 0.5) / 3.0) <= 0.20:
                candidates.append(color)
    colors = set(candidates)
    return next(iter(colors)) if len(colors) == 1 else 'unknown'


COLOR_NAMES = {'red': '红灯', 'yellow': '黄灯', 'green': '绿灯', 'unknown': '未识别'}


def annotate_light(frame, config, tag='', status=''):
    """结果图：灯箱框、三格分界、每格亮度，顶部中文结论。返回 (图, 颜色)。"""
    import vision_overlay as vo
    color, detail = classify_slots(frame, config)
    method = '灯箱亮格'
    if color == 'unknown':
        color = classify_roi(frame, config)
        method = '固定框颜色'
    name = {'traffic_light_1': '红绿灯1', 'traffic_light_2': '红绿灯2'}.get(tag, tag)
    subtitle = '%s；%s' % (method, status) if status else method
    if detail is not None:
        x, y, w, h, axis, levels = detail
        subtitle += '；三格亮度 %s' % '/'.join('%d' % v for v in levels)
    out, offset = vo.banner(frame, '%s：%s' % (name, COLOR_NAMES.get(color, color)),
                            vo.COLORS.get(color, (255, 255, 255)), subtitle)
    if detail is not None:
        x, y, w, h, axis, levels = detail
        vo.box(out, (x, y, x + w, y + h), vo.COLORS.get(color, (200, 200, 200)), None, offset)
        for slot in (1, 2):
            if axis == 'horizontal':
                cx = x + slot * w // 3
                cv2.line(out, (cx, y + offset), (cx, y + h + offset), (200, 200, 200), 1)
            else:
                cy = y + slot * h // 3
                cv2.line(out, (x, cy + offset), (x + w, cy + offset), (200, 200, 200), 1)
    else:
        rx, ry, rw, rh = config['roi']
        vo.box(out, (rx, ry, rx + rw, ry + rh), (0, 255, 255), '标定框（未找到灯箱）', offset)
    return out, color


def wait_green(tag, config, camera, store, speech, check, timeout=13.0, say=None):
    """收到一帧新鲜绿灯结果即放行。每次颜色变化在终端打印一行并保存一张结果图（annotated/），
    say(text) 用于终端输出（默认 print）。"""
    if say is None:
        def say(words):
            print(words)
    name = {'traffic_light_1': '红绿灯1', 'traffic_light_2': '红绿灯2'}.get(tag, tag)
    changes = 0
    last_print = 0.0
    started = time.time()
    sequence, last = 0, None
    released = False
    last_frame, last_meta = None, None
    while time.time() - started < timeout:
        check()
        try:
            frame, meta = camera.after(started, timeout=min(0.3, max(0.001, timeout - (time.time() - started))),
                                       sequence=sequence)
        except RuntimeError:
            continue
        last_frame, last_meta = frame, meta
        sequence = meta['sequence']
        color = classify(frame, config)
        now = time.time() - started
        if color != last:
            changes += 1
            say('    [%5.1fs] %s：%s' % (now, name, COLOR_NAMES.get(color, color)))
            marked, _ = annotate_light(frame, config, tag, '第%.1f秒' % now)
            image = store.save_frame('%s_%02d_%s' % (tag, changes, color), marked, annotated=True)
            store.event('light_state', tag=tag, color=color, sequence=sequence, image=image)
            last_print = now
        elif now - last_print >= 5.0:
            say('    [%5.1fs] %s：仍是%s' % (now, name, COLOR_NAMES.get(color, color)))
            last_print = now
        if color != last:
            if color == 'red':
                speech.say('红灯，等待', urgent=True)
            last = color
        if color == 'green':
            speech.say('绿灯，通行', urgent=True)
            released = True
            break
        time.sleep(0.02)
    evidence = None
    if last_frame is not None:
        evidence = store.save_frame(tag + '_decision', last_frame)
        status = '单帧识别绿灯，立即放行（等待%.1f秒）' % (time.time() - started) if released else \
            '%.0f秒内未判到绿灯，超时放行' % timeout
        marked, _ = annotate_light(last_frame, config, tag, status)
        store.save_frame(tag + '_decision', marked, annotated=True)
    store.event('light_released' if released else 'light_timeout', tag=tag,
                elapsed_s=round(time.time() - started, 3), color=last or 'unknown',
                consecutive_green=1 if released else 0, image=evidence, frame=last_meta)
    return released


def calibrate(args):
    from mission_camera import LatestCamera
    from mission_io import atomic_json
    # JSON 是 YAML 的子集，原子保存，保留已经标定的其他灯。
    image = getattr(args, 'image', None)
    camera = None if image else LatestCamera(args.camera)
    try:
        if image:
            frame = cv2.imread(image)
            if frame is None:
                raise RuntimeError('无法读取图片：%s' % image)
            # 结果图(annotated)顶部有58像素标题栏，裁掉后才是原始640×480画面。
            if frame.shape[:2] == (538, 640):
                frame = frame[58:]
        else:
            frame, _ = camera.after(time.time(), timeout=3.0)
        if frame.shape[:2] != (480, 640):
            raise RuntimeError('标定要求 640×480 画面，请先核对相机分辨率')
        roi = cv2.selectROI('light ROI (Enter=save, Esc=cancel)', frame, False, False)
        if roi[2] <= 0 or roi[3] <= 0:
            return False
        x, y, width, height = [int(v) for v in roi]
        # 11-27 起按用户手框原样保存（框的就是灯箱本体，三等分即三盏灯），不再外扩；
        # 同时截灰度样图，运行时在附近找灯箱，跟住停车位置的小偏差。
        left, top, right, bottom = x, y, x + width, y + height
        if not os.path.isdir(TEMPLATE_DIR):
            os.makedirs(TEMPLATE_DIR)
        route = getattr(args, 'route', None)
        template = '%s%s.png' % (args.tag, '_route%s' % route if route else '')
        cv2.imwrite(os.path.join(TEMPLATE_DIR, template), frame)   # 整帧原图，配合 roi 生成样板
        _templates.clear()
        directory = os.path.dirname(os.path.abspath(args.config))
        if not os.path.isdir(directory):
            os.makedirs(directory)
        data = {}
        if os.path.exists(args.config):
            with open(args.config) as stream:
                data = yaml.safe_load(stream) or {}
            # 标定覆盖前留一份原配置，避免误框后无法恢复。
            import shutil
            backup = args.config + '.bak_' + str(int(time.time() * 1000000))
            shutil.copy2(args.config, backup)
        entry = {
            'roi': [left, top, right - left, bottom - top],
            'frame_size': [640, 480], 'axis': args.axis, 'order': args.order.split(','),
            'template': template,
        }
        light = data.setdefault('lights', {})
        route = getattr(args, 'route', None)
        if route:
            # 只写该路线的框；顶层没有标定时顺便作为默认
            item = light.setdefault(args.tag, dict(entry))
            item.setdefault('routes', {})[str(route)] = entry
        else:
            routes = (light.get(args.tag) or {}).get('routes')
            light[args.tag] = dict(entry, routes=routes) if routes else entry
        atomic_json(os.path.abspath(args.config), data)
        return True
    finally:
        if camera is not None:
            camera.close()
        cv2.destroyAllWindows()
