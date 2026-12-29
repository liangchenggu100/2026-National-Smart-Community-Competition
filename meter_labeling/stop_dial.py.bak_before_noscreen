#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""巡航停车点视角的温湿度表读数（11-28）。

近景 SIFT 配准（dial_reader.DialReader）在巡航停车点失效：表盘只有约 90px，内点不足或单应错误。
本方法不依赖近景参考图：
  1. 找表盘外框椭圆（数显屏正上方的黑色外框，只用上半段拟合，避开相连的黑色表座）；
     找不到用彩色刻度弧（蓝/绿/红）放大 1.482 倍；仍找不到按数显屏位置推算；
  2. 椭圆仿射成标准正圆图（半径100px）；
  3. 标准图里：温度轴心固定；湿度轴心 = 小表盘色环圆心 + 固定偏移；沿射线找最暗方向（黑针）；
  4. 角度查分段对照表。对照表来自用户在 runs/20261127_131331/raw/006_meter_3.jpg 上逐档改针的
     样本（温度24档、湿度25档，真值在文件名；湿度刻度不均匀，按样本逐档插值）。
两针轴心由用户在该帧确认：温度 (274.2,139.2)、湿度 (275.2,155.0)，真值 31℃/30%RH。

用法：python3 -B stop_dial.py build        # 由 stop_dial_samples/ 生成 stop_dial_model.json
      python3 -B stop_dial.py read 图片...
"""
import glob
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import electric_screen_bright as E

SAMPLES = HERE / 'stop_dial_samples'
MODEL = HERE / 'stop_dial_model.json'
REF_IMAGE = SAMPLES / 'reference_006_meter_3.jpg'
REF_T_HUB = (274.2, 139.2)
REF_H_HUB = (275.2, 155.0)
R, SIZE = 100.0, 260
C = SIZE / 2.0
T_BAND, H_BAND = (20.0, 62.0), (8.0, 25.0)
T_EXCLUDE = [(-125, -55)]          # 温度长针不会指向正下方（湿度小表盘所在）
ARC_TO_RIM = 1.482                 # 外框长轴 / 彩色刻度弧长轴（5帧实测 1.481～1.483）


# ---------- 1. 找表盘 ----------
def _search_box(frame):
    panel = E.find_panel(frame)
    if panel is None:
        return None
    x1, y1, x2, y2 = panel[0]
    w = x2 - x1
    a, b = int(max(0, x1 - 1.2 * w)), int(max(0, y1 - 2.6 * w))
    c, d = int(min(frame.shape[1], x2 + 1.2 * w)), int(y1)
    return panel[0], w, (a, b, c, d)


def find_rim(frame):
    found = _search_box(frame)
    if found is None:
        return None
    (x1, y1, x2, y2), w, (a, b, c, d) = found
    gray = cv2.cvtColor(frame[b:d, a:c], cv2.COLOR_BGR2GRAY)
    dark = (gray < 90).astype(np.uint8)
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best = None
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if not (1.0 * w < bw < 2.6 * w) or len(cnt) < 40:
            continue
        pts = cnt[:, 0, :]
        upper = pts[pts[:, 1] < by + .45 * bw]
        if len(upper) < 20:
            continue
        (cx, cy), (ma, mi), ang = cv2.fitEllipse(upper.reshape(-1, 1, 2))
        big, small = max(ma, mi), min(ma, mi)
        if not (.8 * bw < big < 1.25 * bw and small > .6 * big):
            continue
        if not (x1 - .6 * w < cx + a < x2 + .6 * w):
            continue
        poly = cv2.ellipse2Poly((int(cx), int(cy)), (int(ma / 2), int(mi / 2)), int(ang), 0, 360, 5).reshape(-1, 1, 2)
        err = float(np.mean([abs(cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), True)) for p in upper[::3]]))
        if best is None or err < best[0]:
            best = (err, ((cx + a, cy + b), (ma, mi), ang))
    return None if best is None or best[0] > 3.0 else best[1]


def find_arc(frame, sat_min=90):
    found = _search_box(frame)
    if found is None:
        return None
    (x1, y1, x2, y2), w, (a, b, c, d) = found
    hsv = cv2.cvtColor(frame[b:d, a:c], cv2.COLOR_BGR2HSV)
    sat = ((hsv[:, :, 1] > sat_min) & (hsv[:, :, 2] > 50)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(sat, 8)
    keep = np.zeros_like(sat)
    for k in range(1, n):
        bw, bh, area = st[k, 2], st[k, 3], st[k, 4]
        if area >= 15 and bw < 2.2 * w and bh < 1.8 * w and area < .45 * bw * bh:   # 细弧，不要实心色块
            keep[lab == k] = 1
    ys, xs = np.nonzero(keep)
    sel = np.abs(xs - ((x1 + x2) / 2.0 - a)) < 1.3 * w
    xs, ys = xs[sel], ys[sel]
    if len(xs) < 40:
        return None
    up = ys < np.median(ys)
    pts = np.c_[xs[up], ys[up]].astype(np.float32)
    if len(pts) < 20:
        return None
    ell = cv2.fitEllipse(pts.reshape(-1, 1, 2))
    allp = np.c_[xs, ys].astype(np.float32)
    for _ in range(4):
        (cx, cy), (ma, mi), th = ell
        t = np.radians(th)
        dx, dy = allp[:, 0] - cx, allp[:, 1] - cy
        u = (dx * np.cos(t) + dy * np.sin(t)) / (ma / 2.0)
        v = (-dx * np.sin(t) + dy * np.cos(t)) / (mi / 2.0)
        inl = np.abs(np.hypot(u, v) - 1) < .12
        if inl.sum() < 25:
            return None
        ell = cv2.fitEllipse(allp[inl].reshape(-1, 1, 2))
    (cx, cy), (ma, mi), th = ell
    if not (.7 * w < max(ma, mi) < 2.4 * w) or min(ma, mi) < .55 * max(ma, mi):
        return None
    return ((cx + a, cy + b), (ma, mi), th)


def refine_ellipse(frame, ell, iterations=4):
    """11-28：彩弧放大/屏幕推算得到的椭圆有几像素偏差（18:25 外框上沿发白、找不到黑外框）。
    用推算椭圆附近（归一化半径 0.88～1.12、避开下方表座）的 Canny 边缘点重拟合外框。"""
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    edges = cv2.Canny(gray, 40, 100)
    ys, xs = np.nonzero(edges)
    start = ell
    for _ in range(iterations):
        (cx, cy), (ma, mi), th = ell
        t = np.radians(th)
        dx, dy = xs - cx, ys - cy
        u = (dx * np.cos(t) + dy * np.sin(t)) / (ma / 2.0)
        v = (-dx * np.sin(t) + dy * np.cos(t)) / (mi / 2.0)
        keep = (np.abs(np.hypot(u, v) - 1) < .12) & (dy < .35 * max(ma, mi) / 2)
        if keep.sum() < 60:
            return start
        ell = cv2.fitEllipse(np.c_[xs[keep], ys[keep]].astype(np.float32).reshape(-1, 1, 2))
    (cx, cy), (ma, mi), th = ell
    (sx, sy), (sa, sb), _ = start
    if math.hypot(cx - sx, cy - sy) > .15 * max(sa, sb) or not (.85 < max(ma, mi) / max(sa, sb) < 1.15):
        return start                                     # 精修跑偏就用原椭圆
    return ell


def find_dial(frame, model):
    ell, how = _find_dial(frame, model)
    if ell is not None and how != 'rim':
        ell = refine_ellipse(frame, ell)
        how += '+edge'
    return ell, how


def _find_dial(frame, model):
    rim = find_rim(frame)
    if rim is not None:
        return rim, 'rim'
    for s in (90, 60, 45):
        arc = find_arc(frame, s)
        if arc is not None:
            (c, (ma, mi), th) = arc
            return (c, (ma * ARC_TO_RIM, mi * ARC_TO_RIM), th), 'arc%d' % s
    panel = E.find_panel(frame)
    if panel is None:
        return None, None
    ref_panel, ref_rim = model['reference_panel'], model['reference_ellipse']
    x1, y1, x2, y2 = panel[0]
    k = (x2 - x1) / float(ref_panel[2] - ref_panel[0])
    cx = (x1 + x2) / 2.0 + (ref_rim[0][0] - (ref_panel[0] + ref_panel[2]) / 2.0) * k
    cy = y1 + (ref_rim[0][1] - ref_panel[1]) * k
    return ((cx, cy), (ref_rim[1][0] * k, ref_rim[1][1] * k), ref_rim[2]), 'panel'


# ---------- 2. 标准图 ----------
def affine(ell):
    (cx, cy), (w, h), th = ell
    t = th % 180
    if abs(t - 90) < 45:
        rh, rv, phi = h / 2.0, w / 2.0, math.radians(t - 90)
    else:
        rh, rv, phi = w / 2.0, h / 2.0, math.radians(t if t < 90 else t - 180)
    c, s = math.cos(phi), math.sin(phi)
    rot = np.array([[c, -s], [s, c]])
    # 11-28：只沿椭圆两轴拉伸，不整体旋转（R·S·R⁻¹）。原来是 S·R⁻¹，椭圆拟合的倾角误差（18:25 帧拟出
    # 80.4°，参考帧 90.2°）会把整张标准图转 11.9°，湿度针在画面里偏右下却读成 43%（应 <40%）。
    # 相机固定在车上不会滚转，表盘"竖直轴"应保持竖直。
    A = rot @ np.diag([R / rh, R / rv]) @ rot.T
    return np.c_[A, np.array([C, C]) - A @ np.array([cx, cy])]


def canon(frame, ell):
    M = affine(ell)
    return cv2.warpAffine(frame, M, (SIZE, SIZE), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), M


def _apply(M, p):
    return [float(v) for v in (M[:, :2] @ np.array(p) + M[:, 2])]


# ---------- 3. 量针 ----------
def angle(img, hub, band, exclude=None, step=.5):
    """最暗射线方向（度；右0°、上90°）。"""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    angs = np.arange(-180., 180., step)
    radii = np.arange(band[0], band[1], .5)
    rad = np.radians(angs)[:, None]
    xs = hub[0] + radii[None] * np.cos(rad)
    ys = hub[1] - radii[None] * np.sin(rad)
    dark = 255. - cv2.remap(gray, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
    prof = np.sort(dark, 1)[:, -int(len(radii) * .7):].mean(1)
    k = max(1, int(3 / step))
    prof = np.convolve(np.r_[prof[-k:], prof, prof[:k]], np.ones(2 * k + 1) / (2 * k + 1), 'valid')
    for lo, hi in (exclude or []):
        prof[(angs >= lo) & (angs <= hi)] = -1
    i = int(np.argmax(prof))
    return float(angs[i]), float(prof[i] - np.median(prof[prof >= 0]))


def small_ring(img, guess):
    """小表盘彩色色环拟合圆心与半径；失败返回 None。"""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    ys, xs = np.nonzero((hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 60))
    d = np.hypot(xs - guess[0], ys - guess[1])
    keep = (d > 15) & (d < 45) & (ys > guess[1] - 35)
    xs, ys = xs[keep].astype(float), ys[keep].astype(float)
    if len(xs) < 40:
        return None
    for _ in range(3):
        A = np.c_[2 * xs, 2 * ys, np.ones(len(xs))]
        cx, cy, c = np.linalg.lstsq(A, xs ** 2 + ys ** 2, rcond=None)[0]
        r = math.sqrt(max(1e-6, c + cx ** 2 + cy ** 2))
        res = np.abs(np.hypot(xs - cx, ys - cy) - r)
        k = res < max(2.0, 2.5 * np.median(res))
        xs, ys = xs[k], ys[k]
    if not (18 < r < 40) or math.hypot(cx - guess[0], cy - guess[1]) > 15:
        return None
    return (float(cx), float(cy)), float(r)


def hub_blob(img, guess, radius=14):
    """轴心深色块（针尾+轴帽）中心：guess 附近最暗连通块的质心。用户11-28：轴心是深色区域中心的浅色点。"""
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    x, y = int(round(guess[0])), int(round(guess[1]))
    a, b = max(0, x - radius), max(0, y - radius)
    roi = gray[b:y + radius + 1, a:x + radius + 1]
    if roi.size == 0:
        return None
    mask = (roi < min(80, np.percentile(roi, 12))).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for k in range(1, n):
        if st[k, 4] < 12:
            continue
        d = math.hypot(cen[k][0] + a - guess[0], cen[k][1] + b - guess[1])
        score = st[k, 4] / (1.0 + d)
        if best is None or score > best[0]:
            best = (score, [float(cen[k][0] + a), float(cen[k][1] + b)])
    return None if best is None else best[1]


def humidity_hub(img, model):
    """湿度轴心：优先用色环圆心+偏移；色环发白找不到、或与轴心深色块相差大时，改用深色块中心+偏移。"""
    guess = model['h_hub']
    ring = small_ring(img, guess)
    from_ring = None
    if ring is not None:
        dx, dy, r0 = model['h_hub_offset']
        k = ring[1] / r0
        from_ring = [ring[0][0] + dx * k, ring[0][1] + dy * k]
    blob = hub_blob(img, from_ring or guess)
    from_blob = None if blob is None else [blob[0] + model['h_blob_offset'][0], blob[1] + model['h_blob_offset'][1]]
    if from_ring is None:
        return from_blob or guess
    if from_blob is not None and math.hypot(from_ring[0] - from_blob[0], from_ring[1] - from_blob[1]) > 4:
        return from_blob
    return from_ring


def needles(img, model):
    t_hub = model['t_hub']
    ta, tc = angle(img, t_hub, T_BAND, T_EXCLUDE)
    clean = img.copy()       # 温度长针及尾巴会穿过湿度小表盘：先涂成表盘底色
    q, far = math.radians(ta), 300
    p1 = (int(t_hub[0] - far * math.cos(q)), int(t_hub[1] + far * math.sin(q)))
    p2 = (int(t_hub[0] + far * math.cos(q)), int(t_hub[1] - far * math.sin(q)))
    cv2.line(clean, p1, p2, tuple(int(v) for v in np.median(img.reshape(-1, 3), 0)), 5)
    h_hub = humidity_hub(img, model)
    ha, hc = angle(clean, h_hub, H_BAND)
    return ta, ha, h_hub


# ---------- 4. 查表 ----------
def lookup(table, a):
    """角度→读数；超出量程取最近一端（比赛中读错与未识别同样不得分）。"""
    xs = np.array([x for _, x in table])
    ys = np.array([v for v, _ in table])
    o = np.argsort(xs)
    xs, ys = xs[o], ys[o]
    gap = lambda x: max(0.0, xs[0] - x, x - xs[-1])
    return float(np.interp(min((a + 360 * k for k in (-2, -1, 0, 1, 2)), key=gap), xs, ys))


def _unwrap(rows):
    out, prev = [], None
    for v, a in sorted(rows):
        if prev is not None:
            while a > prev + 180:
                a -= 360
            while a < prev - 180:
                a += 360
        out.append([v, a])
        prev = a
    return out


def build():
    ref = cv2.imread(str(REF_IMAGE))
    rim = find_rim(ref)
    if rim is None:
        raise ValueError('参考帧找不到表盘外框')
    img, M = canon(ref, rim)
    model = dict(t_hub=_apply(M, REF_T_HUB), h_hub=_apply(M, REF_H_HUB),
                 reference_panel=list(E.find_panel(ref)[0]),
                 reference_ellipse=[list(rim[0]), list(rim[1]), rim[2]])
    ring = small_ring(img, model['h_hub'])
    model['h_hub_offset'] = [model['h_hub'][0] - ring[0][0], model['h_hub'][1] - ring[0][1], ring[1]]
    blob = hub_blob(img, model['h_hub'])
    model['h_blob_offset'] = [model['h_hub'][0] - blob[0], model['h_hub'][1] - blob[1]]
    temperature, humidity = [], []
    for path in sorted(glob.glob(str(SAMPLES / 'large' / '*.png'))):
        sample, _ = canon(cv2.imread(path), rim)
        temperature.append((float(re.findall(r'温度(-?\d+(?:\.\d+)?)', path)[0]),
                            angle(sample, model['t_hub'], T_BAND, T_EXCLUDE)[0]))
    for path in sorted(glob.glob(str(SAMPLES / 'small' / '*.png'))):
        sample, _ = canon(cv2.imread(path), rim)
        humidity.append((float(re.findall(r'湿度(\d+(?:\.\d+)?)', path)[0]),
                         angle(sample, model['h_hub'], H_BAND)[0]))
    model.update(temperature_table=_unwrap(temperature), humidity_table=_unwrap(humidity),
                 source='用户11-28在 runs/20261127_131331/raw/006_meter_3.jpg 上逐档改针（温度24档、湿度25档）')
    MODEL.write_text(json.dumps(model, ensure_ascii=False, indent=1), encoding='utf-8')
    return model


class StopDialReader(object):
    def __init__(self, path=MODEL):
        self.model = json.loads(Path(path).read_text(encoding='utf-8'))

    def read(self, frame):
        ell, how = find_dial(frame, self.model)
        if ell is None:
            return dict(ok=False, reason='未找到数显屏/表盘，无法定位温湿度表')
        img, M = canon(frame, ell)
        ta, ha, h_hub = needles(img, self.model)
        Minv = cv2.invertAffineTransform(M)
        def to_frame(hub, a, length):
            tip = (hub[0] + length * math.cos(math.radians(a)), hub[1] - length * math.sin(math.radians(a)))
            return [int(round(v)) for v in _apply(Minv, hub) + _apply(Minv, tip)]
        box = cv2.ellipse2Poly((int(ell[0][0]), int(ell[0][1])), (int(ell[1][0] / 2), int(ell[1][1] / 2)),
                               int(ell[2]), 0, 360, 30)
        geometry = dict(temperature_needle=to_frame(self.model['t_hub'], ta, T_BAND[1]),
                        humidity_needle=to_frame(h_hub, ha, H_BAND[1]),
                        dial_box=[[int(x), int(y)] for x, y in box])
        return dict(ok=True, temperature=lookup(self.model['temperature_table'], ta),
                    humidity=lookup(self.model['humidity_table'], ha), angles=(ta, ha),
                    method='stop_view_' + how, geometry=geometry, inliers=None, reason=None)


if __name__ == '__main__':
    if sys.argv[1:2] == ['build']:
        m = build()
        print('温度表', len(m['temperature_table']), '档；湿度表', len(m['humidity_table']), '档 →', MODEL)
    elif sys.argv[1:2] == ['read']:
        reader = StopDialReader()
        for p in sys.argv[2:]:
            r = reader.read(cv2.imread(p))
            print(p, r.get('reason') or '温度 %.1f℃ 湿度 %.1f%%RH（%s）' % (r['temperature'], r['humidity'], r['method']))
    else:
        print(__doc__)
