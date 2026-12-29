# -*- coding: utf-8 -*-
"""找温湿度表黑色外框椭圆（数显屏正上方）。外框下沿与黑色表座相连，只用外框上半段拟合。
返回 ((cx,cy),(轴1,轴2),角度)，与 cv2.fitEllipse 同格式。"""
import sys, cv2, numpy as np
sys.path.insert(0, '/home/mowen/newznzc_ws/meter_labeling')
import electric_screen_bright as E
def find_dial(frame, debug=False):
    panel = E.find_panel(frame)
    if panel is None: return None
    x1, y1, x2, y2 = panel[0]; w = x2 - x1
    a, b = int(max(0, x1 - 1.2 * w)), int(max(0, y1 - 2.6 * w))
    c, d = int(min(frame.shape[1], x2 + 1.2 * w)), int(y1)
    gray = cv2.cvtColor(frame[b:d, a:c], cv2.COLOR_BGR2GRAY)
    dark = (gray < 90).astype(np.uint8)
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    best = None
    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if not (1.0 * w < bw < 2.6 * w) or len(cnt) < 40: continue
        pts = cnt[:, 0, :]
        upper = pts[pts[:, 1] < by + .45 * bw]                    # 外框上半段（宽度作尺度，避开下方表座）
        if len(upper) < 20: continue
        (cx, cy), (ma, mi), ang = cv2.fitEllipse(upper.reshape(-1, 1, 2))
        big, small = max(ma, mi), min(ma, mi)
        if not (.8 * bw < big < 1.25 * bw and small > .6 * big): continue
        if not (x1 - .6 * w < cx + a < x2 + .6 * w): continue
        poly = cv2.ellipse2Poly((int(cx), int(cy)), (int(ma / 2), int(mi / 2)), int(ang), 0, 360, 5).reshape(-1, 1, 2)
        err = float(np.mean([abs(cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), True)) for p in upper[::3]]))
        if best is None or err < best[0]: best = (err, ((cx + a, cy + b), (ma, mi), ang))
    if debug: print('拟合误差', best and round(best[0], 2))
    return None if best is None or best[0] > 3.0 else best[1]


def find_arc(frame, debug=False, sat_min=90):
    """备用：表盘彩色刻度弧（蓝/绿/红，约270°）拟合椭圆。外框不黑（白墙前）或被电线连上时用。
    只取上半部分的高饱和像素起步（湿度小表盘色环在下半部），再按到椭圆的径向距离迭代筛点。"""
    panel = E.find_panel(frame)
    if panel is None: return None
    x1, y1, x2, y2 = panel[0]; w = x2 - x1
    a, b = int(max(0, x1 - 1.2 * w)), int(max(0, y1 - 2.6 * w))
    c, d = int(min(frame.shape[1], x2 + 1.2 * w)), int(y1)
    hsv = cv2.cvtColor(frame[b:d, a:c], cv2.COLOR_BGR2HSV)
    sat = ((hsv[:, :, 1] > sat_min) & (hsv[:, :, 2] > 50)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(sat, 8)
    keep = np.zeros_like(sat)
    for k in range(1, n):
        bw, bh, area = st[k, 2], st[k, 3], st[k, 4]
        # 刻度弧是细弧：面积远小于外接框；背后的蓝色横幅/大色块是实心的，排除
        if area >= 15 and bw < 2.2 * w and bh < 1.8 * w and area < .45 * bw * bh: keep[lab == k] = 1
    ys, xs = np.nonzero(keep)
    if len(xs) < 40: return None
    cxs = (x1 + x2) / 2.0 - a
    sel = (np.abs(xs - cxs) < 1.3 * w)
    xs, ys = xs[sel], ys[sel]
    if len(xs) < 40: return None
    mid = np.median(ys); up = ys < mid
    pts = np.c_[xs[up], ys[up]].astype(np.float32)
    if len(pts) < 20: return None
    ell = cv2.fitEllipse(pts.reshape(-1, 1, 2))
    allp = np.c_[xs, ys].astype(np.float32)
    for _ in range(4):
        (cx, cy), (ma, mi), th = ell; t = np.radians(th)
        dx, dy = allp[:, 0] - cx, allp[:, 1] - cy
        u = (dx * np.cos(t) + dy * np.sin(t)) / (ma / 2.0); v = (-dx * np.sin(t) + dy * np.cos(t)) / (mi / 2.0)
        r = np.hypot(u, v); inl = np.abs(r - 1) < .12
        if inl.sum() < 25: return None
        ell = cv2.fitEllipse(allp[inl].reshape(-1, 1, 2))
    (cx, cy), (ma, mi), th = ell
    if debug: print('彩弧点', int(inl.sum()), '轴', round(ma, 1), round(mi, 1))
    if not (.7 * w < max(ma, mi) < 2.4 * w) or min(ma, mi) < .55 * max(ma, mi): return None
    return ((cx + a, cy + b), (ma, mi), th)


def find_any(frame):
    """先外框；找不到用彩弧（饱和度门槛 90→60→45，按外框/彩弧=1.48 放大成外框尺寸）。"""
    rim = find_dial(frame)
    if rim is not None: return rim, 'rim'
    for s in (90, 60, 45):
        arc = find_arc(frame, sat_min=s)
        if arc is not None:
            (c, (ma, mi), th) = arc
            return (c, (ma * ARC_TO_RIM, mi * ARC_TO_RIM), th), 'arc%d' % s
    # 兜底：按数显屏推算（巡航停车点视角下表盘与屏幕的相对位置基本固定）
    panel = E.find_panel(frame)
    if panel is None: return None, None
    x1, y1, x2, y2 = panel[0]; k = (x2 - x1) / float(REF_PANEL[2] - REF_PANEL[0])
    cx = (x1 + x2) / 2.0 + (REF_RIM[0][0] - (REF_PANEL[0] + REF_PANEL[2]) / 2.0) * k
    cy = y1 + (REF_RIM[0][1] - REF_PANEL[1]) * k
    return ((cx, cy), (REF_RIM[1][0] * k, REF_RIM[1][1] * k), REF_RIM[2]), 'panel'
ARC_TO_RIM = 1.482
# 用户改针样本那一帧（runs/20261127_131331/raw/006_meter_3.jpg）的屏幕框与外框椭圆
REF_PANEL = (250, 200, 309, 245)
REF_RIM = ((276.2, 139.9), (74.3, 88.7), 90.2)
