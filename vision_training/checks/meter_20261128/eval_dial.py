import sys, glob, json, cv2, numpy as np
sys.path.insert(0, '.'); import canon_dial as K
print('参考小表盘', K.small_center(K.canon(K.REF, K.REF_ELL)[0]), 'CH', K.CH)
for p in sorted(glob.glob('/home/mowen/newznzc_ws/src/competition/runs/20261127_131331/raw/006_meter_[0-9].jpg')):
    r = K.read(cv2.imread(p)); print('13:13', p[-6:-4], r.get('reason') or '温 %.1f 湿 %.1f' % (r['temperature'] or -99, r['humidity'] or -99))
D = '/home/mowen/newznzc_ws/src/competition/datasets/06_站房仪表/仪表全景/'
te, he, n = [], [], 0
for d in sorted(glob.glob(D + '20261124_09*')):
    try: t = json.load(open(d + '/readings.json'))
    except IOError: continue
    T, H = float(t['temperature_c']), float(t['humidity_rh']); vals = [K.read(cv2.imread(p)) for p in sorted(glob.glob(d + '/images/*'))[:3]]
    tv = [v['temperature'] for v in vals if v.get('temperature') is not None]; hv = [v['humidity'] for v in vals if v.get('humidity') is not None]
    tm = np.median(tv) if tv else None; hm = np.median(hv) if hv else None; n += 1
    te.append(abs(tm - T) if tm is not None else 99); he.append(abs(hm - H) if hm is not None else 99)
    print('%s 真值 %5.1f/%3.0f → %s/%s  单帧湿度%s' % (t['phase'], T, H, None if tm is None else round(tm, 1), None if hm is None else round(hm, 1), [round(x) for x in hv]))
print('温度 ±3℃ %d/%d  ±5℃ %d  湿度 ±6%% %d/%d  ±10%% %d' % (sum(e <= 3 for e in te), n, sum(e <= 5 for e in te), sum(e <= 6 for e in he), n, sum(e <= 10 for e in he)))
