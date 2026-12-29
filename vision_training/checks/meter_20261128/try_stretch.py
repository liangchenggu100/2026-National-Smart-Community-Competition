# -*- coding: utf-8 -*-
"""数显屏：放宽最小宽度 + 数字区对比度拉伸后再读；在已看图确认显示123.4的6轮上比较。"""
import sys, glob, cv2, numpy as np
sys.path.insert(0, '/home/mowen/newznzc_ws/meter_labeling')
import electric_screen_bright as E, read_electric_ocr as R
from train_electric_ocr import read_value
RUNS = ['20261126_013024', '20261126_020958', '20261126_021558', '20261126_044015', '20261127_131331', '20261127_182500']
reader = R.load_reader()
def stretch(frame, bbox):
    x1, y1, x2, y2 = bbox; h = y2 - y1
    a, b = max(0, y1 - h // 4), min(frame.shape[0], y2 + h // 4)
    out = frame.copy(); roi = cv2.cvtColor(frame[a:b, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
    lo, hi = np.percentile(roi, 2), np.percentile(roi, 60)       # 屏幕大部分是白底：60%分位当白
    roi = np.clip((roi - lo) / max(1.0, hi - lo), 0, 1) * 255
    out[a:b, x1:x2] = cv2.cvtColor(roi.astype(np.uint8), cv2.COLOR_GRAY2BGR); return out
E.MIN_PANEL_WIDTH = int(sys.argv[1]) if len(sys.argv) > 1 else 45
mode = sys.argv[2] if len(sys.argv) > 2 else 'fallback'
for r in RUNS:
    vals = []
    for p in sorted(glob.glob('/home/mowen/newznzc_ws/src/competition/runs/%s/raw/*_meter_[0-9].jpg' % r)):
        f = cv2.imread(p); panel = E.find_panel(f)
        if panel is None: vals.append('无屏'); continue
        x1, y1, x2, y2 = panel[0]; bbox = [x1, y1, x2, y1 + int(round(E.DIGIT_ROW_FRACTION * (y2 - y1)))]
        ok = E.digit_row_evidence(f, bbox)['valid']
        if mode == 'always' or not ok:
            v = read_value(reader['ocr_model'], reader['hog'], dict(frame=stretch(f, bbox), bbox=bbox, value=''))
        else:
            v = read_value(reader['ocr_model'], reader['hog'], dict(frame=f, bbox=bbox, value=''))
        vals.append(v)
    from collections import Counter
    c = Counter(v for v in vals if v and v != '无屏'); best = c.most_common(1)
    print(r, vals, '→', best[0][0] if best and best[0][1] >= 2 else None)
