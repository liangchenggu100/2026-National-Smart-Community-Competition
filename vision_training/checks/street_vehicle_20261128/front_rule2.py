# -*- coding: utf-8 -*-
import sys, glob, json, cv2, numpy as np
sys.path.insert(0, '/home/mowen/newznzc_ws/vision_training'); import predict
R = '/home/mowen/newznzc_ws/src/competition/runs/'
TRUTH = {'20261127_131331': dict(A_1=0, A_2=0, A_3=0, B_1=0, B_2=1, B_3=0),
         '20261127_182500': dict(A_1=1, A_2=0, A_3=0, B_1=1, B_2=1, B_3=0)}
model, meta, _ = predict.load_model('bike_presence')
cache = {}
def dets(p):
    if p not in cache:
        f = cv2.imread(p); cache[p] = (f.shape, predict.infer(model, dict(meta, confidence=.05), f)['detections'])
    return cache[p]
def run(conf, xmargin, verbose=False):
    ok = 0
    for run_id, truth in TRUTH.items():
        res = json.load(open(R + run_id + '/results.json'))['jobs']
        for k, v in sorted(res.items()):
            if 'street' not in k: continue
            people = [d['bbox'] for fr in v['data'].get('frames', []) for d in fr.get('detections', [])]
            line = np.median([b[3] for b in people]) if people else None
            lo = min(b[0] for b in people) if people else None; hi = max(b[2] for b in people) if people else None
            counts = []; info = []
            for p in sorted(glob.glob(R + run_id + '/raw/%s_[0-9].jpg' % k)):
                (H, W, _), ds = dets(p); keep = []
                for o in ds:
                    x1, y1, x2, y2 = o['bbox']; cx = (x1 + x2) / 2
                    if o['confidence'] < conf or y2 < .75 * H: continue
                    if line is not None and y2 < line: continue
                    if xmargin is not None and lo is not None and not (lo - xmargin * W <= cx <= hi + xmargin * W): continue
                    keep.append(o)
                counts.append(min(1, len(keep))); info.append([(round(o['confidence'], 2), [int(c) for c in o['bbox']]) for o in keep][:1])
            got = int(sum(counts) * 2 > len(counts)); want = truth[k.split('street_')[1]]; ok += got == want
            if verbose or got != want: print('   %s %s 真值%d 输出%d %s 人偶x[%s,%s] 脚线%s %s' % (run_id[9:], k.split('street_')[1], want, got, counts, lo and int(lo), hi and int(hi), line and int(line), info[0]))
    return ok
for conf, xm in ((.25, None), (.12, None), (.12, 0.0), (.12, .05), (.10, .05), (.15, .05)):
    print('== 门槛%.2f 横向%s：%d/12' % (conf, '不限' if xm is None else '人偶范围±%.2fW' % xm, run(conf, xm)))
