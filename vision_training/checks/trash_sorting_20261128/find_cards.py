# -*- coding: utf-8 -*-
"""合成图：找每个桶下部的白色贴纸卡片（检测器常漏框）。输出 640×480 坐标。"""
import sys, glob, json, cv2, numpy as np
sys.path.insert(0, '/home/mowen/newznzc_ws/vision_training')
import predict
def cards(f, bins):
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    white = ((hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 95)).astype(np.uint8)
    out = []
    for b in bins:
        x1, y1, x2, y2 = [int(v) for v in b['bbox']]; h = y2 - y1
        top = y1 + int(h * .55)
        sub = white[top:y2, x1:x2]
        sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(sub, 8)
        best = None
        for k in range(1, n):
            bx, by, bw, bh, a = st[k]
            if bw < 20 or bh < 20 or a < .5 * bw * bh or not (.6 < bw / float(bh) < 1.6): continue
            if best is None or a > best[4]: best = (bx + x1, by + top, bw, bh, a)
        out.append((b['bin_type'], None if best is None else [int(best[0]), int(best[1]), int(best[0] + best[2]), int(best[1] + best[3])]))
    return out
if __name__ == '__main__':
    model, metadata, _ = predict.load_model('trash_sorting')
    rows = []
    for i, p in enumerate(sorted(glob.glob(sys.argv[1] + '/*/*.png')), 1):
        f = cv2.resize(cv2.imread(p), (640, 480), interpolation=cv2.INTER_AREA)
        bins = sorted(predict.infer(model, metadata, f).get('bins', []), key=lambda b: b['bbox'][0])
        res = cards(f, bins)
        rows.append({'index': i, 'source': p, 'bins': [dict(bin_type=t, bin_box=[int(v) for v in b['bbox']], card=c) for (t, c), b in zip(res, bins)]})
        print(i, [(t[:-4], c) for t, c in res])
    json.dump(rows, open(sys.argv[2], 'w'), ensure_ascii=False, indent=1)
