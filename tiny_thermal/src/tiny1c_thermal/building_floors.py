"""D楼楼层识别（11-25）：找大厦顶边和中心轴上的发热点，用发热点相对大厦顶边的位置换算楼层。

几何：相机高度固定、大厦高度固定，大厦离得越远，顶边在画面里越靠下、楼层间距越小，
楼层间距 d = k * (horizon - top)。从顶层往下数第 n 个（0起）发热点所在行 y = top + (n + c) * d，
楼层号 = floors - n（一楼在最下面）。
k、horizon、c 用"四层都发热"的实拍图拟合（fit_floors），不需要手工点楼层。
"""
import json

import cv2
import numpy as np


def smooth(values):
    return cv2.GaussianBlur(np.asarray(values, np.float32), (3, 3), 0)


def find_hotspots(s, min_rise=8.0, share=0.4, min_pixels=3):
    background = float(np.percentile(s, 20))
    peak = float(s.max())
    threshold = background + max(min_rise, share * (peak - background))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(s >= threshold), connectivity=8)
    spots = []
    for k in range(1, count):
        if stats[k, cv2.CC_STAT_AREA] < min_pixels:
            continue
        yy, xx = np.nonzero(labels == k)
        weight = s[yy, xx] - threshold + 0.1
        x0, y0, w, h = [int(v) for v in stats[k, :4]]
        spots.append({'x': float(np.average(xx, weights=weight)), 'y': float(np.average(yy, weights=weight)),
                      'peak': round(float(s[yy, xx].max()), 2), 'box': [x0, y0, x0 + w, y0 + h]})
    return spots, background


def building_top(s, axis_x, background):
    """大厦顶边：中心轴两侧（避开发热点光晕）竖直剖面里第一处升到楼体温度一半的行。"""
    height, width = s.shape
    columns = [int(axis_x + d) for d in list(range(-22, -9)) + list(range(10, 23)) if 0 <= axis_x + d < width]
    if not columns:
        return None
    profile = s[:, columns].mean(axis=1)
    level = float(np.median(profile[height // 3:]))
    if level - background < 0.6:
        return None
    threshold = background + 0.5 * (level - background)
    above = np.nonzero(profile > threshold)[0]
    if not len(above):
        return None
    top = int(above[0])
    # 亚像素：在 top-1、top 之间线性插值
    if top > 0 and profile[top] != profile[top - 1]:
        return top - 1 + float((threshold - profile[top - 1]) / (profile[top] - profile[top - 1]))
    return float(top)


def measure(values):
    """返回 (发热点列表, 大厦顶边, 中心轴x)。没有发热点时顶边为 None。"""
    s = smooth(values)
    spots, background = find_hotspots(s)
    if not spots:
        return [], None, None, background
    axis_x = float(np.median([spot['x'] for spot in spots]))
    # 只保留在中心轴附近的发热点（离轴超过 25px 的不是楼内热源，比如手）
    spots = [spot for spot in spots if abs(spot['x'] - axis_x) <= 25]
    if not spots:
        return [], None, None, background
    # 11-25 实测：刚关掉的热源还有余温（升温只有最热点的 0.47～0.54），真在发热的层都在 0.72 以上；
    # 升温不到最热点 RELATIVE_MIN 的不算发热
    hottest = max(spot['peak'] for spot in spots) - background
    spots = [spot for spot in spots if spot['peak'] - background >= RELATIVE_MIN * hottest]
    return spots, building_top(s, axis_x, background), axis_x, background


RELATIVE_MIN = 0.65
OUTLINE_MIN_HEIGHT = 60          # 轮廓高度太小（没框全）时不用轮廓法
FLOOR_LINES = 4


def building_outline(values, spots):
    """11-26 框出大厦轮廓：把发热点挖掉补平后，取和轴线处楼面温度接近的连通区域；
    左右边按每行取中位，上边、下边取轴线所在列的连续范围。返回 dict 或 None。"""
    s = smooth(values)
    height, width = s.shape
    hole = np.zeros((height, width), np.uint8)
    for spot in spots:
        x0, y0, x1, y1 = spot['box']
        cv2.rectangle(hole, (x0 - 8, y0 - 10), (x1 + 8, y1 + 10), 255, -1)
    low, span = float(s.min()), float(np.ptp(s)) + 1e-6
    scaled = np.uint8(np.clip((s - low) / span * 255, 0, 255))
    filled = cv2.inpaint(scaled, hole, 5, cv2.INPAINT_TELEA).astype(np.float32) / 255 * span + low
    axis = int(round(np.median([spot['x'] for spot in spots])))
    ys = [spot['y'] for spot in spots]
    inside = float(np.median(filled[max(0, int(min(ys)) - 10):int(max(ys)) + 11, max(0, axis - 20):axis + 20]))
    background = float(np.percentile(filled, 15))
    if abs(inside - background) < 0.6:
        return None
    threshold = background + 0.5 * (inside - background)
    mask = np.uint8(filled > threshold) if inside > background else np.uint8(filled < threshold)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    _, labels, _, _ = cv2.connectedComponentsWithStats(mask)
    label = labels[int(np.median(ys)), axis]
    if label == 0:
        return None
    column = np.nonzero(labels[:, axis] == label)[0]
    top, bottom = int(column.min()), int(column.max()) + 1
    lefts, rights = [], []
    for row in range(top, bottom):
        line = labels[row] == label
        if not line[axis]:
            continue
        left = axis
        while left > 0 and line[left - 1]:
            left -= 1
        right = axis
        while right < width - 1 and line[right + 1]:
            right += 1
        lefts.append(left)
        rights.append(right + 1)
    return {'left': float(np.median(lefts)), 'right': float(np.median(rights)), 'top': top, 'bottom': bottom,
            'bottom_visible': bottom < height - 3, 'contrast': round(inside - background, 2)}


def outline_fraction(y, outline):
    return (y - outline['top']) / float(outline['bottom'] - outline['top'])


def floor_in_outline(y, outline, floors, centers=None):
    """大厦整栋都在画面里：发热点在轮廓里的相对高度 → 楼层位置（0=顶层 … floors-1=一楼）。
    centers：fit_floors 从标注样本学到的各层中心相对高度（顶层→一楼）；没有时按楼高均分。"""
    fraction = outline_fraction(y, outline)
    if not centers:
        return fraction * floors - 0.5
    centers = list(centers)
    if fraction <= centers[0]:
        return (fraction - centers[0]) / (centers[1] - centers[0])
    for n in range(len(centers) - 1):
        if fraction <= centers[n + 1]:
            return n + (fraction - centers[n]) / (centers[n + 1] - centers[n])
    return len(centers) - 1 + (fraction - centers[-1]) / (centers[-1] - centers[-2])


def resolve_top(top, outline, spots):
    """11-26：楼顶必须在最高的发热点之上。原顶边法在楼体和背景温差小时会找错（报0，或报到楼中间69行），
    这时用轮廓上边（两者正常时相差≤1.2像素）。返回 (楼顶行或None, 来源)。"""
    highest = min(spot['y'] for spot in spots)
    if top is not None and 3 <= top < highest - 5:
        return top, None
    if outline and 3 <= outline['top'] < highest - 5:
        return float(outline['top']), 'outline'
    return None, None


def floor_of(y, top, model):
    spacing = model['k'] * (model['horizon'] - top)
    if spacing <= 1:
        return None, None
    index = (y - top) / spacing - model['c']
    return index, spacing


def classify(values, model, unit='C'):
    spots, top, axis_x, background = measure(values)
    result = {'status': 'ok', 'unit': unit, 'floor': 0, 'floors': [], 'hotspots': [], 'peak': None,
              'background': round(background, 2), 'building_top': None, 'axis_x': axis_x,
              'method': 'building_relative'}
    if not spots:
        return result
    outline = building_outline(values, spots)
    top, source = resolve_top(top, outline, spots)
    if source:
        result['top_source'] = source
    if top is None or top < 3:
        result.update(status='building_not_found', detail='有发热点但没找到大厦顶边')
        return result
    result['outline'] = outline
    use_outline = bool(outline and outline['bottom_visible']
                       and outline['bottom'] - outline['top'] >= OUTLINE_MIN_HEIGHT)
    if use_outline:
        top = outline['top']
    result['building_top'] = round(top, 1)
    result['method'] = 'building_outline' if use_outline else 'building_top_model'
    tolerance = model.get('tolerance', 0.35)
    for spot in spots:
        if use_outline:
            index = floor_in_outline(spot['y'], outline, model['floors'], model.get('outline_centers'))
        else:
            index, spacing = floor_of(spot['y'], top, model)
        if index is None:
            continue
        floor = model['floors'] - int(round(index))          # index 从顶层往下数
        if abs(index - round(index)) > tolerance or not 1 <= floor <= model['floors']:
            continue
        result['hotspots'].append(dict(spot, floor=floor, index=round(index, 3), row=round(spot['y'], 1)))
    by_floor = {}
    for spot in result['hotspots']:
        if spot['floor'] not in by_floor or spot['peak'] > by_floor[spot['floor']]['peak']:
            by_floor[spot['floor']] = spot
    result['hotspots'] = [by_floor[f] for f in sorted(by_floor)]
    result['floors'] = sorted(by_floor)
    if by_floor:
        hottest = max(by_floor.values(), key=lambda spot: spot['peak'])
        result.update(floor=hottest['floor'], peak=hottest['peak'])
    return result


def fit(samples, floors=4):
    """samples: [(top, [(y, 楼层号 1=一楼), ...]), ...]。网格搜 horizon，线性回归 k、c。"""
    best = None
    tops = [top for top, _ in samples]
    for horizon in np.arange(max(tops) + 5, 400, 0.5):
        r, n = [], []
        for top, spots in samples:
            for y, floor in spots:
                r.append((y - top) / (horizon - top))
                n.append(floors - floor)
        r, n = np.array(r), np.array(n, float)
        k, kc = np.polyfit(n, r, 1)
        if k <= 0:
            continue
        error = np.abs((r - kc) / k - n)
        score = float(np.sqrt(np.mean(error ** 2)))
        if best is None or score < best[0]:
            best = (score, float(horizon), float(k), float(kc / k), float(error.max()))
    rms, horizon, k, c, worst = best
    return {'horizon': horizon, 'k': k, 'c': c, 'floors': floors, 'tolerance': 0.35,
            'fit_rms_floor': round(rms, 4), 'fit_max_floor': round(worst, 4)}


def preview(values, result):
    low, high = float(values.min()), float(values.max())
    image = cv2.applyColorMap(np.uint8((values - low) / max(high - low, .001) * 255), cv2.COLORMAP_JET)
    outline = result.get('outline')
    if outline:
        cv2.rectangle(image, (int(outline['left']), int(outline['top'])),
                      (int(outline['right']) - 1, int(outline['bottom']) - 1),
                      (0, 255, 0) if outline.get('bottom_visible') else (0, 200, 255), 1)
        if outline.get('bottom_visible'):
            for n in range(1, FLOOR_LINES):
                y = int(outline['top'] + (outline['bottom'] - outline['top']) * n / float(FLOOR_LINES))
                cv2.line(image, (int(outline['left']), y), (int(outline['right']) - 1, y), (0, 255, 0), 1)
    elif result.get('building_top') is not None and result.get('axis_x') is not None:
        top, x = result['building_top'], int(result['axis_x'])
        cv2.line(image, (max(0, x - 40), int(top)), (min(image.shape[1] - 1, x + 40), int(top)), (255, 255, 255), 1)
    for spot in result.get('hotspots', []):
        x0, y0, x1, y1 = spot['box']
        cv2.rectangle(image, (x0 - 2, y0 - 2), (x1 + 1, y1 + 1), (255, 255, 255), 1)
        cv2.putText(image, '%dF' % spot['floor'], (x1 + 3, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    return image


# ---------------------------------------------------------------- 11-26 固定楼层行号法
# 参考"实例完赛代码"ir_floor_scan.py 的楼层带做法：相机高度不变时，各层发热点在画面里的行号基本固定，
# 车停得远近差几厘米也只移动几个像素。按标定的各层中心行把画面切成上下相接的楼层带，
# 每带最热处超过门槛、且热区中心落回本带才算这层发热。行号由 fit_rows 从标注热像取中位数。
def classify_rows(values, rows_model, unit='C'):
    values = np.asarray(values, np.float32)
    calm = cv2.medianBlur(np.ascontiguousarray(values), 3)
    q1, q3 = np.percentile(values, (25, 75))
    middle = values[(values >= q1) & (values <= q3)]
    background = float(middle.mean()) if middle.size else float(np.median(values))
    noise = float(q3 - q1) / 1.349
    peak = float(calm.max())
    gate = max(background + rows_model.get('rise_c', 4.0), background + 6.0 * noise,
               background + rows_model.get('peak_share', 0.65) * (peak - background))
    result = {'status': 'ok', 'unit': unit, 'floor': 0, 'floors': [], 'hotspots': [], 'peak': None,
              'background': round(background, 2), 'method': 'fixed_rows', 'rows': rows_model['rows']}
    if peak < gate:
        return result
    centers = np.asarray(rows_model['rows'], float)            # 1楼→顶楼，行号从大到小
    order = np.argsort(centers)
    cuts = np.concatenate([[0], (centers[order][:-1] + centers[order][1:]) / 2.0, [values.shape[0]]])
    _, labels = cv2.connectedComponents(np.uint8(calm >= gate), connectivity=8)
    found = {}
    for rank, index in enumerate(order):
        floor = int(index) + 1
        row0, row1 = int(np.floor(cuts[rank])), int(np.ceil(cuts[rank + 1]))
        strip = calm[row0:row1]
        if strip.size == 0 or float(strip.max()) < gate:
            continue
        y, x = np.unravel_index(int(np.argmax(strip)), strip.shape)
        label = labels[y + row0, x]
        yy, xx = np.nonzero(labels == label)
        if label == 0 or yy.size < rows_model.get('min_pixels', 3):
            continue
        heat = calm[yy, xx] - background
        row = float(np.average(yy, weights=heat))
        if int(np.argmin(np.abs(centers - row))) + 1 != floor:
            continue
        found[floor] = {'floor': floor, 'row': round(row, 1), 'x': float(np.average(xx, weights=heat)), 'y': row,
                        'peak': round(float(values[yy, xx].max()), 2),
                        'box': [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]}
    result['hotspots'] = [found[f] for f in sorted(found)]
    result['floors'] = sorted(found)
    if found:
        hottest = max(found.values(), key=lambda spot: spot['peak'])
        result.update(floor=hottest['floor'], peak=hottest['peak'])
    return result


def preview_rows(values, result):
    image = preview(values, result)
    for floor, row in enumerate(result.get('rows', []), 1):
        cv2.putText(image, '%dF' % floor, (2, int(row) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        cv2.line(image, (0, int(row)), (6, int(row)), (255, 255, 255), 1)
    return image
