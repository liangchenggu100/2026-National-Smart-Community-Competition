# -*- coding: utf-8 -*-
"""合成图里的每张贴纸，找最像的来源贴纸（现场留出 / 采集日），判断是否会污染测试。"""
import sys, json, glob, cv2, numpy as np
Z = sys.argv[1]
sys.path.insert(0, '/home/mowen/newznzc_ws/vision_training'); sys.path.insert(0, '/home/mowen/newznzc_ws/vision_training/checks/trash_sorting_20261128')
import predict, eval_crops as E
model, metadata, _ = predict.load_model('trash_sorting')
def norm(c):
    g = cv2.cvtColor(cv2.resize(c, (32, 32), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()
    g -= g.mean(); return g / max(1e-6, np.linalg.norm(g))
def crop(f, b):
    x1, y1, x2, y2 = [int(round(v)) for v in b]; w, h = x2 - x1, y2 - y1
    return f[y1 + h // 8:y2 - h // 8, x1 + w // 8:x2 - w // 8]
refs = []
for (run, name), items in E.cases().items():
    for p, b in items[:2]: refs.append(('现场' + run[4:], name, norm(crop(cv2.imread(p), b))))
d = json.load(open('/home/mowen/newznzc_ws/vision_training/annotations/trash_sorting_20261121/annotations_field_20261128_both_lidonly.json'))
for im in d['images']:
    if '/runs/' in im['image']: continue
    f = None
    for o in im['objects']:
        if 'waste_name' in o:
            f = cv2.imread(im['image']) if f is None else f; refs.append(('采集日', o['waste_name'], norm(crop(f, o['bbox']))))
for i, p in enumerate(sorted(glob.glob(Z + '/*/*.png')), 1):
    f = cv2.resize(cv2.imread(p), (640, 480), interpolation=cv2.INTER_AREA)
    for b in sorted(predict.infer(model, metadata, f).get('bins', []), key=lambda b: b['bbox'][0]):
        if len(b['patterns']) != 1: print(i, b['bin_type'], '贴纸框数', len(b['patterns'])); continue
        v = norm(crop(f, b['patterns'][0]['bbox']))
        best = sorted(((float(v @ r[2]), r[0], r[1]) for r in refs), reverse=True)[:2]
        print(i, '%-11s' % b['bin_type'][:-4], '最像: %s %s %.2f | %s %s %.2f' % (best[0][1], best[0][2], best[0][0], best[1][1], best[1][2], best[1][0]))
