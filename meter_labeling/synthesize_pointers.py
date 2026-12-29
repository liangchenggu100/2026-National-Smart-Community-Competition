#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在已有表盘副本上补画指针；不训练、不访问相机或ROS，原图和真实标注只读。"""
import argparse
import datetime
import itertools
import json
import math
import os
from pathlib import Path
import sys
import tempfile

from label_pointers import (GAUGES, atomic_json, digest, original_point,
                            screen_dimensions, text_font, view_layout)
import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / 'pointer_reference.json'
WORKING = HERE / 'calibration' / 'pointer_ticks.json'
OUTPUT = HERE / 'synthetic'
KEYS = ('temperature', 'humidity')


def load_reference(path):
    data = json.loads(Path(path).read_text())
    source = Path(data['source_image']).resolve()
    if digest(source) != data['source_sha256']:
        raise ValueError('参考原图哈希已变化，停止生成')
    frame = cv2.imread(str(source))
    if frame is None:
        raise ValueError('参考原图无法解码')
    h, w = frame.shape[:2]
    for key in KEYS:
        g = data['gauges'][key]
        for point in [g['center_px'], g['old_tip_px'], g['old_tail_px']] + [t['point_px'] for t in g['ticks']]:
            if len(point) != 2 or not all(math.isfinite(float(v)) for v in point) or not (0 <= point[0] < w and 0 <= point[1] < h):
                raise ValueError('圆心、针尖或刻度不在原图内')
        values = [float(t['value']) for t in g['ticks']]
        if values != sorted(set(values)) or len(values) < 2:
            raise ValueError('刻度必须按数值递增且不能重复')
        if values[0] != GAUGES[key][1] or values[-1] != GAUGES[key][2]:
            raise ValueError('刻度未覆盖该表量程端点')
        angles = []
        for t in g['ticks']:
            delta = np.asarray(t['point_px'], float) - np.asarray(g['center_px'], float)
            if np.linalg.norm(delta) < 12:
                raise ValueError('刻度离圆心太近')
            angle = math.atan2(delta[1], delta[0])
            angles.append(angle)
        angles = np.unwrap(angles)
        if not np.all(np.diff(angles) > 0) or angles[-1] - angles[0] >= 2 * math.pi:
            raise ValueError('刻度方向不连续或发生折返，请复核点击顺序')
        for field in ('erase_width_px', 'body_width_px', 'tail_length_px'):
            if not math.isfinite(float(g[field])) or not 0 < g[field] < 50:
                raise ValueError('针线尺寸无效')
    return data, frame


def tapered(mask, start, end, width_start, width_end):
    start, end = np.asarray(start, float), np.asarray(end, float)
    vector = end - start
    length = np.linalg.norm(vector)
    if length < 1:
        raise ValueError('针尖离圆心太近')
    normal = np.array([-vector[1], vector[0]]) / length
    poly = np.rint([start + normal * width_start / 2, end + normal * width_end / 2,
                    end - normal * width_end / 2, start - normal * width_start / 2]).astype(np.int32)
    cv2.fillConvexPoly(mask, poly, 255)


def repair_background(frame, reference):
    """从同一原图的邻近完整小块修补旧针，保留掩膜外的所有像素。"""
    mask = np.zeros(frame.shape[:2], np.uint8)
    for key in KEYS:
        g = reference['gauges'][key]
        center = tuple(np.rint(g['center_px']).astype(int))
        tapered(mask, center, g['old_tip_px'], g['erase_width_px'], 10)
        cv2.line(mask, center, tuple(np.rint(g['old_tail_px']).astype(int)), 255, 20)
        cv2.circle(mask, center, 15, 255, -1)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    unknown = mask > 0
    radius, size = 5, 11
    invalid_source = cv2.boxFilter(unknown.astype(float), -1, (size, size),
                                  normalize=False, borderType=cv2.BORDER_CONSTANT) > 0
    clean = frame.copy()
    for iteration in range(2000):
        if not np.any(unknown):
            return clean, mask
        boundary = unknown & (cv2.erode(unknown.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
        confidence = cv2.boxFilter((~unknown).astype(float), -1, (size, size), normalize=False)
        confidence[~boundary] = -1
        confidence[:radius] = confidence[-radius:] = -1
        confidence[:, :radius] = confidence[:, -radius:] = -1
        y, x = np.unravel_index(np.argmax(confidence), confidence.shape)
        if confidence[y, x] < 0:
            raise ValueError('擦针区域过于靠近图边，请使用指针完整入镜的参考图')
        template = clean[y-radius:y+radius+1, x-radius:x+radius+1]
        known = (~unknown[y-radius:y+radius+1, x-radius:x+radius+1]).astype(np.uint8)
        x0, x1 = max(radius, x-70), min(frame.shape[1]-radius, x+71)
        y0, y1 = max(radius, y-70), min(frame.shape[0]-radius, y+71)
        search = frame[y0-radius:y1+radius, x0-radius:x1+radius]
        scores = cv2.matchTemplate(search, template, cv2.TM_SQDIFF, mask=known)
        gy, gx = np.mgrid[y0:y1, x0:x1]
        scores = scores / int(known.sum()) / 3 + (np.hypot(gx-x, gy-y)*.05)**2
        scores[invalid_source[y0:y1, x0:x1]] = np.inf
        if not np.isfinite(scores).any():
            raise ValueError('找不到完整邻域修补旧针，请更换参考图')
        sy, sx = np.unravel_index(np.argmin(scores), scores.shape)
        sy, sx = sy+y0, sx+x0
        take = known == 0
        target = clean[y-radius:y+radius+1, x-radius:x+radius+1]
        patch = frame[sy-radius:sy+radius+1, sx-radius:sx+radius+1]
        target[take] = patch[take]
        unknown[y-radius:y+radius+1, x-radius:x+radius+1][take] = False
    raise RuntimeError('旧针修补未收敛，未输出合成样本')


def draw_sample(clean, original, reference, chosen_ticks):
    output = clean.copy()
    instances = np.zeros(clean.shape[:2], np.uint8)
    gauges = {}
    for class_id, key in enumerate(KEYS, 1):
        g, tick = reference['gauges'][key], chosen_ticks[key]
        center = np.asarray(g['center_px'], float)
        point = np.asarray(tick['point_px'], float)
        vector = point - center
        direction = vector / np.linalg.norm(vector)
        tip = point - direction * 3
        tail = center - direction * g['tail_length_px']
        mask = np.zeros(output.shape[:2], np.uint8)
        tapered(mask, center, tip, g['body_width_px'], 1)
        tapered(mask, center, tail, g['body_width_px'] + 1, g['body_width_px'] + 1)
        cv2.circle(mask, tuple(np.rint(center).astype(int)), 5, 255, -1)
        alpha = cv2.GaussianBlur(mask, (3, 3), .45).astype(float) / 255
        output = np.rint(output * (1 - alpha[:, :, None]) + np.array([23, 24, 24]) * alpha[:, :, None]).astype(np.uint8)
        # 只恢复轴心小圆，原针的长端和配重端不贴回。
        hub = np.zeros(mask.shape, np.uint8)
        cv2.circle(hub, tuple(np.rint(center).astype(int)), 3, 255, -1)
        output[hub > 0] = original[hub > 0]
        instances[mask > 0] = class_id
        yy, xx = np.where(mask > 0)
        gauges[key] = dict(value=tick['value'], unit=GAUGES[key][3], center_px=center.tolist(),
                           tip_px=tip.tolist(), tail_px=tail.tolist(), scale_point_px=point.tolist(),
                           angle_deg_image_clockwise=math.degrees(math.atan2(direction[1], direction[0])) % 360,
                           tick_reviewed=bool(tick.get('reviewed')), bbox_xyxy=[int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1])
    return output, instances, gauges


def write_png(path, frame):
    ok, encoded = cv2.imencode('.png', frame)
    if not ok:
        raise RuntimeError('PNG编码失败')
    with Path(path).open('xb') as stream:
        stream.write(encoded.tobytes())


def calibration_preview(frame, reference):
    shown = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(shown)
    for key in KEYS:
        g = reference['gauges'][key]
        color = GAUGES[key][4]
        cx, cy = g['center_px']
        draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), outline=color, width=2)
        for t in g['ticks']:
            x, y = t['point_px']
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
            draw.text((x - 10, y - 18), '%g' % t['value'], font=text_font(13), fill=color)
    return cv2.cvtColor(np.asarray(shown), cv2.COLOR_RGB2BGR)


def generate(reference_path, output_root=OUTPUT):
    reference, original = load_reference(reference_path)
    root = Path(output_root).resolve()
    source_dir = Path(reference['source_image']).resolve().parent
    labels_dir = (HERE / 'labels').resolve()
    if root == source_dir or source_dir in root.parents or root == labels_dir or labels_dir in root.parents:
        raise ValueError('合成输出不能写进原图或真实标注目录')
    clean, erase_mask = repair_background(original, reference)
    root.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_'), dir=str(root)))
    (batch / 'images').mkdir()
    (batch / 'pointer_masks').mkdir()
    write_png(batch / 'reference.png', original)
    write_png(batch / 'template_clean.png', clean)
    write_png(batch / 'erase_mask.png', erase_mask)
    write_png(batch / 'calibration_preview.png', calibration_preview(original, reference))
    atomic_json(batch / 'reference_ticks.json', reference)
    group = 'source_sha256:' + reference['source_sha256']
    data = dict(schema_version=1, synthetic=True, status='supplemental_synthetic',
                ready_for_training=False, independent_evaluation=False,
                limitations=['Repaired dial texture is synthetic and may show seams.',
                             'Numeric labels are target printed ticks; real reading accuracy is not established.',
                             'All derivatives and the source must remain in one split group.'],
                source_image=reference['source_image'], source_sha256=reference['source_sha256'],
                source_group=group, scale_method=reference['scale_method'],
                repair_method='local_exemplar_patch_11px_original_only',
                all_ticks_reviewed=all(t.get('reviewed', False) for key in KEYS for t in reference['gauges'][key]['ticks']),
                pointer_mask_classes={'1': 'temperature', '2': 'humidity'}, images=[])
    thumbs = []
    combinations = itertools.product(*(reference['gauges'][key]['ticks'] for key in KEYS))
    for number, ticks in enumerate(combinations, 1):
        chosen = dict(zip(KEYS, ticks))
        frame, masks, gauges = draw_sample(clean, original, reference, chosen)
        relative = 'images/%05d.png' % number
        mask_path = 'pointer_masks/%05d.png' % number
        write_png(batch / relative, frame)
        write_png(batch / mask_path, masks)
        data['images'].append(dict(image=relative, pointer_mask=mask_path, sha256=digest(batch / relative),
                                   synthetic=True, source_group=group, gauges=gauges))
        tile = Image.new('RGB', (320, 266), (24, 24, 24))
        tile.paste(Image.fromarray(cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2RGB)), (0, 26))
        ImageDraw.Draw(tile).text((6, 2), '%02d  温%g℃  湿%g%%  合成' %
                                 (number, ticks[0]['value'], ticks[1]['value']), font=text_font(16), fill='white')
        thumbs.append(np.asarray(tile))
    data['count'] = len(data['images'])
    atomic_json(batch / 'labels.json', data)
    rows = [np.hstack(thumbs[i:i + 6]) for i in range(0, len(thumbs), 6)]
    preview = np.vstack(rows)
    write_png(batch / 'preview.png', cv2.cvtColor(preview, cv2.COLOR_RGB2BGR))
    atomic_json(root / 'latest.json', dict(batch=str(batch), count=data['count'], synthetic=True))
    print('新增%d张合成图（两表共%d条指针标签）；刻度人工复核：%s。' %
          (data['count'], data['count'] * 2, '完成' if data['all_ticks_reviewed'] else '待完成'))
    print('目录：' + str(batch))
    print('预览：' + str(batch / 'preview.png'))
    print('只用于补充调试，未训练；未计算真实识别准确率。')
    return batch


def calibrate(output_root):
    path = WORKING if WORKING.exists() else REFERENCE
    reference, frame = load_reference(path)
    if not os.environ.get('DISPLAY'):
        raise ValueError('请在小车图形桌面的终端运行刻度复核')
    state = dict(active='temperature', index=0, center_mode=False, message='点击当前数值对应的刻度线端点，回车确认。')
    screen = screen_dimensions()
    layout = view_layout(frame.shape[1], frame.shape[0], 1.4, screen)
    window = 'Synthetic meter ticks - T/H select, ENTER next, S generate, Q save'

    def save():
        WORKING.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(WORKING, reference)

    def click(event, x, y, flags, user):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        point = original_point(layout, x, y)
        if point is None:
            return
        g = reference['gauges'][state['active']]
        if state['center_mode']:
            g['center_px'] = list(point)
            for tick in g['ticks']:
                tick['reviewed'] = False
            state['center_mode'] = False
            state['message'] = '圆心已更新，请重新确认此表刻度。'
        else:
            g['ticks'][state['index']].update(point_px=list(point), reviewed=False)
            state['message'] = '落点已更新；回车确认并进入下一刻度。'
        save()

    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window, *layout['canvas_size'])
    cv2.moveWindow(window, 10, 10)
    cv2.setMouseCallback(window, click)
    print('在原图复核刻度：T温度、H湿度；点击当前数值对应刻度，回车确认下一项。')
    print('N/P切换，C后点击圆心；15个刻度均确认后S生成新一批，Q保存退出。')
    try:
        while True:
            key_name = state['active']
            g = reference['gauges'][key_name]
            tick = g['ticks'][state['index']]
            display = calibration_preview(frame, reference)
            cv2.line(display, tuple(np.rint(g['center_px']).astype(int)), tuple(np.rint(tick['point_px']).astype(int)), (0, 255, 255), 1)
            cv2.circle(display, tuple(np.rint(tick['point_px']).astype(int)), 5, (0, 255, 255), 1)
            left, top, width, height = layout['image_rect']
            canvas = Image.new('RGB', layout['canvas_size'], (24, 24, 24))
            canvas.paste(Image.fromarray(cv2.cvtColor(cv2.resize(display, (width, height)), cv2.COLOR_BGR2RGB)), (left, top))
            lines = ['当前%s刻度：%g%s  %s' % (GAUGES[key_name][0], tick['value'], GAUGES[key_name][3], '已确认' if tick.get('reviewed') else '待确认'),
                     state['message'], 'T温度 H湿度；点击刻度后回车确认下一项',
                     'N/P切刻度 C改圆心 S生成54张 Q保存退出']
            draw = ImageDraw.Draw(canvas)
            for i, line in enumerate(lines):
                size = 21 if i == 0 else 17
                while size > 10 and text_font(size).getsize(line)[0] > canvas.width - 16:
                    size -= 1
                draw.text((8, 6 + i * 34), line, font=text_font(size), fill=(255, 235, 120) if i == 0 else 'white')
            cv2.imshow(window, cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
            key = cv2.waitKey(30) & 0xff
            try:
                if key in (ord('q'), ord('Q'), 27):
                    break
                if key in (ord('t'), ord('T'), ord('h'), ord('H')):
                    state.update(active='temperature' if chr(key).lower() == 't' else 'humidity', index=0, center_mode=False)
                elif key in (ord('c'), ord('C')):
                    state.update(center_mode=True, message='现在点击此表的指针轴心。')
                elif key in (10, 13, ord('n'), ord('N'), ord('p'), ord('P')):
                    if key in (10, 13):
                        tick['reviewed'] = True
                    step = -1 if key in (ord('p'), ord('P')) else 1
                    target = state['index'] + step
                    if target == len(g['ticks']) and key_name == 'temperature':
                        state.update(active='humidity', index=0, center_mode=False)
                    else:
                        state['index'] = max(0, min(len(g['ticks']) - 1, target))
                    state['message'] = '点击当前刻度端点；已有落点正确可直接回车。'
                    save()
                elif key in (ord('s'), ord('S')):
                    if not all(t.get('reviewed') for name in KEYS for t in reference['gauges'][name]['ticks']):
                        raise ValueError('请先回车确认温度9个、湿度6个刻度')
                    save()
                    batch = generate(WORKING, output_root)
                    state['message'] = '已生成54张；Q退出后终端可查看保存路径。'
            except (ValueError, RuntimeError) as error:
                state['message'] = str(error)
    finally:
        save()
        cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', choices=('generate', 'calibrate'), default='generate')
    parser.add_argument('--reference', type=Path, help='已知刻度及原图哈希JSON；默认优先续用人工复核文件')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    if args.action == 'calibrate':
        if args.reference:
            parser.error('calibrate自动续用固定复核文件，不接受--reference')
        calibrate(args.output)
    else:
        generate(args.reference or (WORKING if WORKING.exists() else REFERENCE), args.output)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        sys.exit('补样未完成：' + str(error))
