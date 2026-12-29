#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""温湿度表盘读数（11-24，比赛 meter 观察点、数显电表正上方的圆表）。

  1. SIFT 把参考表盘（清晰正面一张）配准到当前画面 → 单应性把画面反投到参考坐标（去掉距离/偏角影响）
  2. 参考坐标里两个指针轴心固定：大表盘（温度）、下方小表盘（湿度）；沿每个角度的射线累计"暗"程度，最暗方向即指针
  3. 角度→读数：用标定组（读数已知）拟合线性映射（标定写在 dial_model.json）

    python3 meter_labeling/dial_reader.py fit           用 datasets 里 11-24 标定组拟合，留测组验收
    python3 meter_labeling/dial_reader.py read 图片...   读数并输出框图到 /tmp/dial_read/
    python3 meter_labeling/dial_reader.py live [--camera /dev/video0]   实时相机：画针+读数，S保存，Q退出
"""
import glob
import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'src/competition/datasets/06_站房仪表/仪表全景'
MODEL = HERE / 'dial_model.json'
REF_SOURCE = DATA / '20261124_094542__hkw3i1i/images/00001_20261124_094614_859939.png'
REF_BOX = (185, 78, 345, 185)          # 参考图里表盘区域 x1,y1,x2,y2（原图像素）
SCALE = 3                              # 参考裁图放大倍数
BIG_HUB = (240.0, 171.5)               # 参考坐标（放大后）
SMALL_HUB = (234.0, 217.5)
BIG_BAND = (40, 104)                   # 温度长针射线取样半径
SMALL_BAND = (14, 40)                  # 湿度针射线取样半径
BIG_MASK = (-125, -55)                 # 温度针不会指向正下方（湿度小表盘所在），屏蔽该角度段


class DialReader:
    def __init__(self, model=None):
        ref = cv2.imread(str(REF_SOURCE))
        x1, y1, x2, y2 = REF_BOX
        self.ref = cv2.resize(ref[y1:y2, x1:x2], None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
        self.ref_gray = cv2.cvtColor(self.ref, cv2.COLOR_BGR2GRAY)
        self.sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.02)
        mask = np.full(self.ref_gray.shape, 255, np.uint8)
        for hub, radius in ((BIG_HUB, BIG_BAND[1] + 6), (SMALL_HUB, SMALL_BAND[1] + 4)):
            cv2.circle(mask, (int(hub[0]), int(hub[1])), int(radius), 0, -1)   # 指针会动的区域不取特征
        self.ref_kp, self.ref_des = self.sift.detectAndCompute(self.ref_gray, mask)
        self.matcher = cv2.BFMatcher(cv2.NORM_L2)
        self.model = model

    def register(self, frame):
        """返回 参考→画面 的单应性 H（参考坐标点乘 H 得画面坐标）与内点数；失败返回 (None, 0)。"""
        big = cv2.resize(frame, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        kp, des = self.sift.detectAndCompute(cv2.cvtColor(big, cv2.COLOR_BGR2GRAY), None)
        if des is None or len(kp) < 10:
            return None, 0
        pairs = self.matcher.knnMatch(self.ref_des, des, k=2)
        good = [a for a, b in (p for p in pairs if len(p) == 2) if a.distance < 0.8 * b.distance]
        if len(good) < 10:
            return None, len(good)
        src = np.float32([self.ref_kp[m.queryIdx].pt for m in good])
        dst = np.float32([kp[m.trainIdx].pt for m in good]) / 3.0
        H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        count = int(inliers.sum()) if inliers is not None else 0
        if H is None or count < 10:
            return None, count
        return H, count

    @staticmethod
    def needle_angle(gray, hub, band, mask=None):
        """沿射线取样的暗度剖面，返回最暗方向（度，数学方向：右0°、上90°）与对比度。"""
        angles = np.arange(-180.0, 180.0, 1.0)
        radii = np.arange(band[0], band[1], 1.0)
        rad = np.radians(angles)[:, None]
        xs = hub[0] + radii[None, :] * np.cos(rad)
        ys = hub[1] - radii[None, :] * np.sin(rad)
        samples = cv2.remap(gray, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)
        darkness = 255.0 - samples.astype(np.float32)
        profile = np.sort(darkness, axis=1)[:, -int(len(radii) * 0.6):].mean(axis=1)   # 针的主体段
        profile = np.convolve(np.r_[profile[-2:], profile, profile[:2]], np.ones(5) / 5, 'valid')
        if mask is not None:
            profile[(angles >= mask[0]) & (angles <= mask[1])] = -1
        best = int(np.argmax(profile))
        contrast = float(profile[best] - np.median(profile[profile >= 0]))
        return float(angles[best]), contrast

    def angles(self, frame):
        H, inliers = self.register(frame)
        if H is None:
            return None
        warped = cv2.warpPerspective(frame, np.linalg.inv(H), (self.ref.shape[1], self.ref.shape[0]))
        gray = cv2.GaussianBlur(cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), (3, 3), 0)
        big, big_c = self.needle_angle(gray, BIG_HUB, BIG_BAND, BIG_MASK)
        # 温度长针及其尾巴会穿过湿度小表盘：先把长针所在直线涂成表盘底色再找湿度针
        cleaned = gray.copy()
        far = 400
        direction = (math.cos(math.radians(big)), -math.sin(math.radians(big)))
        p1 = (int(BIG_HUB[0] - far * direction[0]), int(BIG_HUB[1] - far * direction[1]))
        p2 = (int(BIG_HUB[0] + far * direction[0]), int(BIG_HUB[1] + far * direction[1]))
        cv2.line(cleaned, p1, p2, int(np.median(gray)), 9)
        small, small_c = self.needle_angle(cleaned, SMALL_HUB, SMALL_BAND)
        return dict(H=H, inliers=inliers, warped=warped, temperature_angle=big, humidity_angle=small,
                    temperature_contrast=big_c, humidity_contrast=small_c)

    def read(self, frame):
        got = self.angles(frame)
        if got is None or got['inliers'] < MIN_INLIERS:
            # 11-28：巡航停车点表盘太小，近景 SIFT 配准失败 → 改用停车点视角读法（stop_dial.py）
            return self.read_stop_view(frame)
        result = self.read_registered(frame, got)
        if result.get('temperature') is None or result.get('humidity') is None:
            # 11-28：近景配准成功但某根针对比度不够/超量程 → 缺的那项用停车点读法补，三项都要输出
            stop = self.read_stop_view(frame)
            for key in ('temperature', 'humidity'):
                if result.get(key) is None and stop.get(key) is not None:
                    result[key] = stop[key]
                    result.setdefault('filled_by_stop_view', []).append(key)
            result['ok'] = result.get('temperature') is not None or result.get('humidity') is not None
        return result

    def read_stop_view(self, frame):
        if getattr(self, '_stop', None) is None:
            import stop_dial
            self._stop = stop_dial.StopDialReader()
        got = self._stop.read(frame)
        if not got.get('ok'):
            return dict(ok=False, reason='表盘配准失败（特征点不足）；停车点读法：%s' % got.get('reason'))
        return dict(ok=True, temperature=round(got['temperature'], 1), humidity=round(got['humidity'], 1),
                    inliers=None, angles=got['angles'], method=got['method'], stop_geometry=got['geometry'])

    def read_registered(self, frame, got):
        model = self.model or json.loads(MODEL.read_text())
        values = {}
        for key, angle_key, contrast_key in (('temperature', 'temperature_angle', 'temperature_contrast'),
                                             ('humidity', 'humidity_angle', 'humidity_contrast')):
            m = model[key]
            value = table_value(m, got[angle_key])
            ok = got[contrast_key] >= m.get('min_contrast', 15) and m['lo'] - 3 <= value <= m['hi'] + 3
            values[key] = round(min(max(value, m['lo']), m['hi']), 1) if ok else None
        return dict(ok=values['temperature'] is not None or values['humidity'] is not None,
                    temperature=values['temperature'], humidity=values['humidity'],
                    inliers=got['inliers'], angles=(got['temperature_angle'], got['humidity_angle']),
                    contrasts=(round(got['temperature_contrast'], 1), round(got['humidity_contrast'], 1)),
                    H=got['H'])


def unwrap(angle, cut):
    """把角度展开到 (cut-360, cut] 区间，使量程内角度单调连续。"""
    while angle > cut:
        angle -= 360
    while angle <= cut - 360:
        angle += 360
    return angle


def fit_linear(points, lo, hi):
    """points: [(角度, 读数)]；在不同展开切点下做线性拟合，取残差最小的。"""
    best = None
    for cut in range(-180, 180, 5):
        xs = np.array([unwrap(a, cut) for a, _ in points])
        ys = np.array([v for _, v in points])
        b, a = np.polyfit(xs, ys, 1)
        resid = np.abs(a + b * xs - ys)
        robust = np.median(resid)
        if best is None or robust < best[0]:
            best = (robust, cut, a, b, resid)
    robust, cut, a, b, resid = best
    keep = resid <= max(3 * robust, 3.0)
    xs = np.array([unwrap(p[0], cut) for p, k in zip(points, keep) if k])
    ys = np.array([p[1] for p, k in zip(points, keep) if k])
    b, a = np.polyfit(xs, ys, 1)
    return dict(a=float(a), b=float(b), cut=cut, lo=lo, hi=hi, outliers=int((~keep).sum()))


def fit_table(points, lo, hi):
    """分段线性标定：每个标定读数取各张角度中位数，按角度插值。points: [(角度, 读数)]"""
    linear = fit_linear(points, lo, hi)
    cut = linear['cut']
    groups = {}
    for angle, value in points:
        groups.setdefault(value, []).append(unwrap(angle, cut))
    table = sorted((float(np.median(v)), float(k)) for k, v in groups.items())
    # 角度必须随读数单调（同向）；去掉与线性趋势矛盾的组
    clean = []
    for angle, value in sorted(table, key=lambda t: t[1]):
        if clean and (angle - clean[-1][0]) / max(1e-6, value - clean[-1][1]) * linear['b'] <= 0:
            continue
        clean.append((angle, value))
    return dict(linear, table=clean)


def table_value(model, angle):
    angle = unwrap(angle, model['cut'])
    table = sorted(model.get('table') or [], key=lambda t: t[0])
    if len(table) < 2:
        return model['a'] + model['b'] * angle
    xs = [t[0] for t in table]
    ys = [t[1] for t in table]
    if angle <= xs[0] or angle >= xs[-1]:          # 量程外按端点两组外推
        i = 0 if angle <= xs[0] else len(xs) - 2
        return ys[i] + (ys[i + 1] - ys[i]) * (angle - xs[i]) / (xs[i + 1] - xs[i])
    return float(np.interp(angle, xs, ys))


MIN_INLIERS = 15


def sessions():
    out = []
    for reading in sorted(DATA.glob('20261124_*/readings.json')):
        info = json.loads(reading.read_text())
        for image in sorted(reading.parent.glob('images/*')):
            out.append(dict(image=str(image), phase=info['phase'], group=info['group'],
                            temperature=float(info['temperature_c']), humidity=float(info['humidity_rh']),
                            electric=info['electric']))
    return out


def fit():
    reader = DialReader(model={})
    items = sessions()
    measured = []
    for item in items:
        got = reader.angles(cv2.imread(item['image']))
        if got is None:
            print('配准失败', item['image'])
            continue
        measured.append(dict(item, t_angle=got['temperature_angle'], h_angle=got['humidity_angle'],
                             t_contrast=got['temperature_contrast'], h_contrast=got['humidity_contrast'],
                             inliers=got['inliers']))
    # 只用12组标定组；4组留测不参与（11-24 试过16组全用，标定组误差反而变大，未采用）
    train = [m for m in measured if m['phase'] == '标定']
    train = [m for m in train if m['inliers'] >= MIN_INLIERS]
    model = dict(temperature=fit_table([(m['t_angle'], m['temperature']) for m in train], -30, 50),
                 humidity=fit_table([(m['h_angle'], m['humidity']) for m in train], 0, 100))
    reader.model = model
    report = []
    for m in measured:
        if m['inliers'] < MIN_INLIERS:
            continue
        t = table_value(model['temperature'], m['t_angle'])
        h = table_value(model['humidity'], m['h_angle'])
        report.append(dict(group=m['group'], phase=m['phase'], image=Path(m['image']).name,
                           temperature=m['temperature'], temperature_read=round(t, 1),
                           humidity=m['humidity'], humidity_read=round(h, 1),
                           t_angle=m['t_angle'], h_angle=m['h_angle'], inliers=m['inliers']))
    model['reference'] = dict(source=str(REF_SOURCE), box=REF_BOX, scale=SCALE)
    model['fit_report'] = report
    MODEL.write_text(json.dumps(model, ensure_ascii=False, indent=2))
    for phase in ('标定', '留测'):
        rows = [r for r in report if r['phase'] == phase]
        te = [abs(r['temperature_read'] - r['temperature']) for r in rows]
        he = [abs(r['humidity_read'] - r['humidity']) for r in rows]
        print('%s %d 张：温度误差 平均%.1f℃ 最大%.1f℃（≤2℃ %d张）；湿度误差 平均%.1f%% 最大%.1f%%（≤5%% %d张）' % (
            phase, len(rows), np.mean(te), max(te), sum(e <= 2 for e in te), np.mean(he), max(he),
            sum(e <= 5 for e in he)))
    for r in report:
        flag = '' if abs(r['temperature_read'] - r['temperature']) <= 2 and abs(r['humidity_read'] - r['humidity']) <= 5 else '  ←'
        print('  %s组%-2d %-34s 温 %6.1f→%6.1f  湿 %5.1f→%5.1f  角 %6.1f %6.1f  内点%d%s' % (
            r['phase'], r['group'], r['image'], r['temperature'], r['temperature_read'], r['humidity'],
            r['humidity_read'], r['t_angle'], r['h_angle'], r['inliers'], flag))
    print('模型：%s' % MODEL)


def geometry(result, reader):
    """画面坐标下的两根针（轴心→针尖）和表盘四边形；配准失败返回 None。只返回可 JSON 化的列表。"""
    if result.get('stop_geometry') is not None:          # 11-28 停车点读法已给出画面坐标
        return result['stop_geometry']
    if result.get('H') is None:
        return None
    H = result['H']
    needles = []
    for hub, angle, length in ((BIG_HUB, result['angles'][0], BIG_BAND[1]),
                               (SMALL_HUB, result['angles'][1], SMALL_BAND[1])):
        tip = (hub[0] + length * math.cos(math.radians(angle)), hub[1] - length * math.sin(math.radians(angle)))
        pts = cv2.perspectiveTransform(np.float32([[hub, tip]]), H)[0]
        needles.append([int(round(v)) for v in pts.reshape(-1)])
    h, w = reader.ref.shape[:2]
    box = cv2.perspectiveTransform(np.float32([[[0, 0], [w, 0], [w, h], [0, h]]]), H)[0]
    return dict(temperature_needle=needles[0], humidity_needle=needles[1],
                dial_box=[[int(round(x)), int(round(y))] for x, y in box])


def draw(out, geo):
    """温度针红、湿度针蓝、表盘绿框。"""
    if not geo:
        return out
    for key, color in (('temperature_needle', (0, 0, 255)), ('humidity_needle', (255, 0, 0))):
        x1, y1, x2, y2 = geo[key]
        cv2.line(out, (x1, y1), (x2, y2), color, 2)
        cv2.circle(out, (x1, y1), 3, color, -1)
    cv2.polylines(out, [np.int32(geo['dial_box'])], True, (0, 200, 0), 1)
    return out


def annotate(frame, result, reader):
    return draw(frame.copy(), geometry(result, reader))


def live(device):
    """相机实时测两个指针：红线温度针、蓝线湿度针，显示单帧读数与近3帧中位数（mission 也是3帧取中位数）。"""
    import time
    scripts = HERE.parent / 'newznzc_ws/src/competition/scripts'
    if not scripts.is_dir():
        scripts = Path('/home/mowen/newznzc_ws/src/competition/scripts')
    sys.path.insert(0, str(scripts))
    from mission_camera import LatestCamera, find_camera
    import vision_overlay
    reader = DialReader()
    device = find_camera(device)
    camera = LatestCamera(device)
    print('相机 %s。红线=温度针，蓝线=湿度针，绿框=表盘配准位置。S 保存，Q 退出。' % device, flush=True)
    window = 'Dial reader  (S save, Q quit)'
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    history, sequence, out_dir, last_text = [], 0, None, None
    try:
        while True:
            try:
                frame, meta = camera.after(0, timeout=1.0, sequence=sequence)
            except RuntimeError:
                continue
            sequence = meta['sequence']
            started = time.time()
            result = reader.read(frame)
            cost = time.time() - started
            history = (history + [(result.get('temperature'), result.get('humidity'))])[-3:]

            def median(values):
                values = [v for v in values if v is not None]
                return int(round(float(np.median(values)))) if values else None
            t3, h3 = median([h[0] for h in history]), median([h[1] for h in history])
            view = annotate(frame, result, reader)
            if result.get('H') is None:
                line1 = '表盘未配准（%s）' % result.get('reason', '')
            else:
                line1 = '本帧 温度 %s℃  湿度 %s%%RH  特征点%d' % (
                    '--' if result['temperature'] is None else '%.1f' % result['temperature'],
                    '--' if result['humidity'] is None else '%.1f' % result['humidity'], result['inliers'])
            line2 = '近3帧 温度表读数为%s℃ 湿度表读数为%s%%RH  (%.1fs/帧)' % (
                '--' if t3 is None else t3, '--' if h3 is None else h3, cost)
            vision_overlay.text(view, line1, (8, 6), (0, 255, 255), 20)
            vision_overlay.text(view, line2, (8, 32), (0, 255, 0), 20)
            text = '温度表读数为%s℃，湿度表读数为%s%%RH' % ('未识别' if t3 is None else t3, '未识别' if h3 is None else h3)
            if text != last_text:
                print('[%s] %s' % (time.strftime('%H:%M:%S'), text), flush=True)
                last_text = text
            cv2.imshow(window, view)
            key = cv2.waitKey(1) & 0xff
            if key in (ord('q'), ord('Q'), 27):
                break
            if key in (ord('s'), ord('S')):
                if out_dir is None:
                    out_dir = HERE / 'checks' / ('dial_live_' + time.strftime('%Y%m%d_%H%M%S'))
                    out_dir.mkdir(parents=True)
                name = time.strftime('%H%M%S')
                cv2.imwrite(str(out_dir / (name + '_raw.png')), frame)
                cv2.imwrite(str(out_dir / (name + '_dial.jpg')), view)
                print('已保存 %s/%s_*（%s）' % (out_dir, name, text), flush=True)
    finally:
        camera.close()
        cv2.destroyAllWindows()


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == 'live':
        device = sys.argv[sys.argv.index('--camera') + 1] if '--camera' in sys.argv else '/dev/video0'
        live(device)
        return 0
    if len(sys.argv) >= 2 and sys.argv[1] == 'fit':
        fit()
        return 0
    if len(sys.argv) >= 3 and sys.argv[1] == 'read':
        reader = DialReader()
        os.makedirs('/tmp/dial_read', exist_ok=True)
        for path in sys.argv[2:]:
            frame = cv2.imread(path)
            result = reader.read(frame)
            print(path, '温度', result.get('temperature'), '湿度', result.get('humidity'), result.get('reason', ''))
            cv2.imwrite('/tmp/dial_read/' + Path(path).stem + '.jpg', annotate(frame, result, reader))
        return 0
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main())
