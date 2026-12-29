import sys, glob, cv2, numpy as np
sys.path.insert(0, '.'); import dial_ellipse as DE
D = '/home/mowen/newznzc_ws/src/competition/datasets/06_站房仪表/仪表全景/'
R = '/home/mowen/newznzc_ws/src/competition/runs/'
items = [R + '20261127_131331/raw/006_meter_3.jpg', R + '20261127_182500/raw/009_meter_0.jpg', R + '20261126_044015/raw/006_meter_0.jpg'] + \
        [sorted(glob.glob(D + d + '/images/*'))[0] for d in ['20261124_093718_pudmjyw5', '20261124_094139_rl4zct2b', '20261124_095126_zcxgos85', '20261124_095307_vai4z437']]
tiles = []
for p in items:
    f = cv2.imread(p); e = DE.find_dial(f, True)
    print(p.split('/')[-3][-8:], e and ([round(v, 1) for v in e[0]], [round(v, 1) for v in e[1]], round(e[2], 1)))
    o = f.copy()
    if e:
        cv2.ellipse(o, e, (0, 0, 255), 1); cx, cy = map(int, e[0]); r = int(max(e[1]) * .75)
    else:
        cx, cy, r = 320, 150, 80
    tiles.append(cv2.resize(o[max(0, cy - r):cy + r, max(0, cx - r):cx + r], (200, 200)))
cv2.imwrite('ellipses.jpg', np.hstack(tiles))
