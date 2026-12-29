# -*- coding: utf-8 -*-
"""数显屏回归：11-24 16组真值（各3张）+ 6轮巡航（看图确认123.4）。按 worker 规则（≥2帧同值）出整组结果。"""
import sys, glob, json, cv2, numpy as np
from collections import Counter
sys.path.insert(0, '/home/mowen/newznzc_ws/meter_labeling')
import electric_screen_bright as E, read_electric_ocr as R
from train_electric_ocr import read_value
reader = R.load_reader()
D = '/home/mowen/newznzc_ws/src/competition/datasets/06_站房仪表/仪表全景/'
groups = []
for d in sorted(glob.glob(D + '20261124_09*')):
    try: t = json.load(open(d + '/readings.json'))['electric']
    except IOError: continue
    groups.append(('1124组%s' % d[-8:], t, sorted(glob.glob(d + '/images/*'))))
for r in ['20261126_013024', '20261126_020958', '20261126_021558', '20261126_044015', '20261127_131331', '20261127_182500']:
    groups.append((r, '123.4', sorted(glob.glob('/home/mowen/newznzc_ws/src/competition/runs/%s/raw/*_meter_[0-9].jpg' % r))))
def stretch(frame, bbox):
    x1, y1, x2, y2 = bbox; h = y2 - y1
    a, b = max(0, y1 - h // 4), min(frame.shape[0], y2 + h // 4)
    out = frame.copy(); roi = cv2.cvtColor(frame[a:b, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
    lo, hi = np.percentile(roi, 2), np.percentile(roi, 60)
    roi = np.clip((roi - lo) / max(1.0, hi - lo), 0, 1) * 255
    out[a:b, x1:x2] = cv2.cvtColor(roi.astype(np.uint8), cv2.COLOR_GRAY2BGR); return out
def read(f, width, mode):
    E.MIN_PANEL_WIDTH = width
    panel = E.find_panel(f)
    if panel is None: return None
    x1, y1, x2, y2 = panel[0]; bbox = [x1, y1, x2, y1 + int(round(E.DIGIT_ROW_FRACTION * (y2 - y1)))]
    ok = E.digit_row_evidence(f, bbox)['valid']
    if mode == 'base' and not ok: return None
    g = stretch(f, bbox) if (mode == 'always' or (mode == 'fallback' and not ok)) else f
    return read_value(reader['ocr_model'], reader['hog'], dict(frame=g, bbox=bbox, value=''))
for width, mode in ((65, 'base'), (45, 'fallback'), (45, 'always')):
    good = 0; lines = []
    for name, truth, files in groups:
        vals = [read(cv2.imread(p), width, mode) for p in files if cv2.imread(p) is not None]
        c = Counter(v for v in vals if v); best = c.most_common(1)
        out = best[0][0] if best and best[0][1] >= 2 else None
        good += out == truth
        if out != truth: lines.append('   %s 真值%s → %s %s' % (name, truth, out, vals))
    print('### 最小宽%d %s：%d/%d' % (width, mode, good, len(groups))); print('\n'.join(lines))
