import sys, glob, json, cv2, statistics
sys.path.insert(0, '/home/mowen/newznzc_ws/meter_labeling'); import dial_reader as D, stop_dial as S
rd = D.DialReader(); st = S.StopDialReader()
def dv(values, spread):
    values = [v for v in values if v is not None]; best = []
    for c in values:
        close = [v for v in values if abs(v - c) <= spread]
        if len(close) > len(best): best = close
    return None if len(best) < 2 else int(round(statistics.median(best)))
R = '/home/mowen/newznzc_ws/src/competition/runs/'
for run in ['20261127_131331', '20261127_182500', '20261126_013024', '20261126_020958', '20261126_021558', '20261126_044015', '20261125_232530', '20261125_235704', '20261124_104711']:
    rs = [rd.read(cv2.imread(p)) for p in sorted(glob.glob(R + run + '/raw/*_meter_[0-9].jpg')) if cv2.imread(p) is not None]
    print('%s 温%s 湿%s  单帧湿%s' % (run, dv([r.get('temperature') for r in rs], 3), dv([r.get('humidity') for r in rs], 6), [None if r.get('humidity') is None else round(r['humidity']) for r in rs]))
Dd = '/home/mowen/newznzc_ws/src/competition/datasets/06_站房仪表/仪表全景/'
for name, reader in (('worker组合', rd), ('仅停车点读法', st)):
    te = he = n = 0
    for d in sorted(glob.glob(Dd + '20261124_09*')):
        try: tr = json.load(open(d + '/readings.json'))
        except IOError: continue
        rs = [reader.read(cv2.imread(p)) for p in sorted(glob.glob(d + '/images/*'))[:3]]
        t = dv([r.get('temperature') for r in rs], 3); h = dv([r.get('humidity') for r in rs], 6); n += 1
        te += t is not None and abs(t - float(tr['temperature_c'])) <= 3; he += h is not None and abs(h - float(tr['humidity_rh'])) <= 6
    print('11-24 16组 %s：温度±3℃ %d/%d 湿度±6%% %d/%d' % (name, te, n, he, n))
