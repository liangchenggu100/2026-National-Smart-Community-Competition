# -*- coding: utf-8 -*-
"""完整流程回放垃圾桶（同 task_worker._trash：每桶≥2帧、开盖多数、贴纸多帧合判）。用法: eval_full.py [--reader 目录] [场次...]"""
import sys, argparse
from collections import Counter
from pathlib import Path
import cv2
sys.path.insert(0, '/home/mowen/newznzc_ws/vision_training')
import predict, trash_sorting
RUNS = Path('/home/mowen/newznzc_ws/src/competition/runs')
TRUTH = {
 '20261127_131331': {'other_bin': ('closed', '用过的一次性筷子'), 'kitchen_bin': ('open', '面包'),
                     'recyclable_bin': ('open', '果核'), 'hazardous_bin': ('open', '用过纸巾')},
 '20261127_182500': {'kitchen_bin': ('open', '用过纸巾'), 'hazardous_bin': ('open', '鱼骨'),
                     'other_bin': ('closed', '旧衣物'), 'recyclable_bin': ('open', '废弃眼镜')},
}
ap = argparse.ArgumentParser(); ap.add_argument('--reader'); ap.add_argument('runs', nargs='*'); a = ap.parse_args()
model, metadata, _ = predict.load_model('trash_sorting')
if a.reader: metadata['sorting_reader'] = trash_sorting.load_reader(Path(a.reader))
reader = metadata['sorting_reader']; tot = Counter()
for r in a.runs or sorted(TRUTH):
    per = []
    for p in sorted((RUNS/r/'raw').glob('*_trash_[0-9].jpg')):
        f = cv2.imread(str(p))
        if f is not None: per.append((f, predict.infer(model, metadata, f).get('bins', [])))
    seen = Counter(b['bin_type'] for _, bs in per for b in bs); truth = TRUTH.get(r, {}); print('==', r)
    for t in sorted(seen):
        if seen[t] < 2: continue
        mem = [(f, b) for f, bs in per for b in bs if b['bin_type'] == t]
        lid = Counter(b.get('lid_state') for _, b in mem).most_common(1)[0][0]
        name, score, d = trash_sorting.pooled_reading(reader, [(f, b['patterns'][0]['bbox']) for f, b in mem if len(b['patterns']) == 1])
        tl, tn = truth.get(t, (None, None))
        lo = '对' if lid == tl else ('错' if tl else '?'); no = '未读' if name is None else ('对' if name == tn else ('错' if tn else '?'))
        tot['lid_' + lo] += 1; tot['name_' + no] += 1
        print('  %-15s 盖%-6s(%s) 贴纸 %-8s(%s 真值%s) %.3f' % (t, lid, lo, name, no, tn, score or 0))
print('合计', dict(tot))
