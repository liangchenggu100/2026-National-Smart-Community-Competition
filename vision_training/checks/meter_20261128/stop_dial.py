# -*- coding: utf-8 -*-
"""停车点视角温湿度表读数（11-28）：数显屏定位 → 按屏宽比例推算两轴心 → 局部精调轴心 → 射线找黑针 → 分段对照表。
对照表来自用户在 runs/20261127_131331/raw/006_meter_3.jpg 上逐档改针的样本（温度24档、湿度25档，真值在文件名）。"""
import sys, json, glob, re, math, cv2, numpy as np
sys.path.insert(0, '/home/mowen/newznzc_ws/meter_labeling')
import electric_screen_bright as E
from needle_angle import needle_angle, T_HUB, H_HUB, T_BAND, H_BAND
HERE = '/home/mowen/newznzc_ws/vision_training/checks/meter_20261128'
REF_PANEL = (250, 200, 309, 245)
T_EXCLUDE = [(-125, -55)]                 # 温度量程空缺在正下方（湿度小表盘所在）
def build_tables():
    tables = {}
    for sub, hub, band, key, ex in (('large', T_HUB, T_BAND, '温度', T_EXCLUDE), ('small', H_HUB, H_BAND, '湿度', None)):
        rows = []
        for p in glob.glob(HERE + '/dial_synth_20261128/%s/*.png' % sub):
            v = float(re.findall(key + r'(-?\d+)', p)[0]); a, _ = needle_angle(cv2.imread(p), hub, band, exclude=ex)
            rows.append((v, a))
        rows.sort()
        # 展开角度使其随读数单调（两针都顺时针：角度递减）
        out, prev = [], None
        for v, a in rows:
            if prev is not None:
                while a > prev + 180: a -= 360
                while a < prev - 180: a += 360
            out.append((v, a)); prev = a
        tables[sub] = out
    return tables
def lookup(table, angle):
    vs = [v for v, _ in table]; ang = [a for _, a in table]
    best = None
    for k in (-1, 0, 1):
        x = angle + 360 * k
        if min(ang) - 15 <= x <= max(ang) + 15: best = x
    if best is None: return None
    order = np.argsort(ang); xs = np.array(ang)[order]; ys = np.array(vs)[order]
    return float(np.interp(best, xs, ys))
def hubs_from_panel(panel):
    x1, y1, x2, y2 = panel; s = (x2 - x1) / float(REF_PANEL[2] - REF_PANEL[0])
    cx = (x1 + x2) / 2.0; rcx = (REF_PANEL[0] + REF_PANEL[2]) / 2.0
    f = lambda h: (cx + (h[0] - rcx) * s, y1 + (h[1] - REF_PANEL[1]) * s)
    return f(T_HUB), f(H_HUB), s
def refine(frame, hub, band, ex, scale, radius=3):
    best = None
    for dx in np.arange(-radius, radius + .1, 1.0):
        for dy in np.arange(-radius, radius + .1, 1.0):
            h = (hub[0] + dx * scale, hub[1] + dy * scale)
            a, c = needle_angle(frame, h, (band[0] * scale, band[1] * scale), step=1.0, exclude=ex)
            if best is None or c > best[0]: best = (c, h)
    a, c = needle_angle(frame, best[1], (band[0] * scale, band[1] * scale), exclude=ex)
    return best[1], a, c
TABLES = build_tables()
def read(frame, do_refine=True):
    panel = E.find_panel(frame)
    if panel is None: return dict(reason='未找到数显屏，无法定位表盘')
    th, hh, s = hubs_from_panel(panel[0])
    if do_refine:
        th, ta, tc = refine(frame, th, T_BAND, T_EXCLUDE, s); hh, ha, hc = refine(frame, hh, H_BAND, None, s)
    else:
        ta, tc = needle_angle(frame, th, (T_BAND[0] * s, T_BAND[1] * s), exclude=T_EXCLUDE)
        ha, hc = needle_angle(frame, hh, (H_BAND[0] * s, H_BAND[1] * s))
    return dict(temperature=lookup(TABLES['large'], ta), humidity=lookup(TABLES['small'], ha),
                t_angle=ta, h_angle=ha, t_hub=th, h_hub=hh, scale=s, t_contrast=tc, h_contrast=hc)
if __name__ == '__main__':
    for p in sys.argv[1:]:
        r = read(cv2.imread(p)); print(p, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items() if k in ('temperature', 'humidity', 'scale', 'reason')})
