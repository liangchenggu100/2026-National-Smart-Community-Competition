# -*- coding: utf-8 -*-
"""试验：违停车只在当前点人偶立牌前面 → 车框底边须低于（更靠近相机）人偶脚底线，再放低置信度门槛。"""
import sys, glob, json, cv2, numpy as np
sys.path.insert(0, '/home/mowen/newznzc_ws/vision_training'); import predict
R = '/home/mowen/newznzc_ws/src/competition/runs/'
model, meta, _ = predict.load_model('bike_presence')
def points():
    for run in ('20261127_131331', '20261127_182500'):
        res = json.load(open(R + run + '/results.json'))['jobs']
        for k, v in sorted(res.items()):
            if 'street' in k: yield run, k, v
def analyse(conf, margin):
    out = {}
    for run, k, v in points():
        feet = [d['bbox'][3] for fr in v['data'].get('frames', []) for d in fr.get('detections', [])]
        line = np.median(feet) if feet else None
        counts = []
        for p in sorted(glob.glob(R + run + '/raw/%s_[0-9].jpg' % k)):
            f = cv2.imread(p); H = f.shape[0]
            r = predict.infer(model, dict(meta, confidence=.05), f)
            ok = [o for o in r['detections'] if o['confidence'] >= conf and o['bbox'][3] >= .75 * H
                  and (line is None or o['bbox'][3] >= line + margin * H)]
            counts.append(min(1, len(ok)))
        out[(run, k)] = (int(sum(counts) * 2 > len(counts)), counts, None if line is None else int(line))
    return out
if __name__ == '__main__':
    for conf, margin in ((.25, -1), (.12, 0.0), (.12, .02), (.10, .02)):
        res = analyse(conf, margin)
        print('== 门槛%.2f 人偶脚线+%.2fH' % (conf, margin) if margin >= 0 else '== 现行（0.25，不看人偶）')
        print('   ' + '  '.join('%s%s:%d' % (r[9:13], k.split('street_')[1], v[0]) for (r, k), v in sorted(res.items())))
