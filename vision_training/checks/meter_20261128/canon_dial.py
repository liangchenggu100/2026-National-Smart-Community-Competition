# -*- coding: utf-8 -*-
"""表盘外框椭圆 → 标准正圆图（半径100px），在标准图里定轴心、量针角度、查对照表。
对照表与轴心都在用户改针样本（同一张 006_meter_3.jpg 视角）的标准图里求得。"""
import sys, glob, re, math, cv2, numpy as np
sys.path.insert(0, '.')
import dial_ellipse as DE
from needle_angle import T_HUB, H_HUB
HERE = '/home/mowen/newznzc_ws/vision_training/checks/meter_20261128'
R = 100.0; SIZE = 260; C = SIZE / 2.0
def affine(ell):
    """图像点 → 标准图点。去掉椭圆倾斜，水平/竖直半轴各缩到 R。"""
    (cx, cy), (w, h), th = ell
    t = th % 180
    if abs(t - 90) < 45: rh, rv, phi = h / 2.0, w / 2.0, math.radians(t - 90)
    else: rh, rv, phi = w / 2.0, h / 2.0, math.radians(t if t < 90 else t - 180)
    c, s = math.cos(-phi), math.sin(-phi)
    Rm = np.array([[c, -s], [s, c]]); S = np.diag([R / rh, R / rv])
    A = S @ Rm; b = np.array([C, C]) - A @ np.array([cx, cy])
    return np.c_[A, b]
def canon(frame, ell):
    M = affine(ell)
    return cv2.warpAffine(frame, M, (SIZE, SIZE), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE), M
def apply(M, p): return tuple(M[:, :2] @ np.array(p) + M[:, 2])
REF = cv2.imread('/home/mowen/newznzc_ws/src/competition/runs/20261127_131331/raw/006_meter_3.jpg')
REF_ELL = DE.find_dial(REF); _, REF_M = canon(REF, REF_ELL)
CT, CH = apply(REF_M, T_HUB), apply(REF_M, H_HUB)       # 标准图里两轴心
T_BAND = (20.0, 62.0); H_BAND = (8.0, 25.0); T_EX = [(-125, -55)]
def angle(img, hub, band, ex=None, step=.5):
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    angs = np.arange(-180., 180., step); radii = np.arange(band[0], band[1], .5); rad = np.radians(angs)[:, None]
    xs = hub[0] + radii[None] * np.cos(rad); ys = hub[1] - radii[None] * np.sin(rad)
    d = 255. - cv2.remap(gray, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    prof = np.sort(d, 1)[:, -int(len(radii) * .7):].mean(1)
    k = max(1, int(3 / step)); prof = np.convolve(np.r_[prof[-k:], prof, prof[:k]], np.ones(2 * k + 1) / (2 * k + 1), 'valid')
    for lo, hi in (ex or []): prof[(angs >= lo) & (angs <= hi)] = -1
    i = int(np.argmax(prof)); return float(angs[i]), float(prof[i] - np.median(prof[prof >= 0]))
def unwrap_table(rows):
    out, prev = [], None
    for v, a in sorted(rows):
        if prev is not None:
            while a > prev + 180: a -= 360
            while a < prev - 180: a += 360
        out.append((v, a)); prev = a
    return out
def tables():
    T, H = [], []
    for p in glob.glob(HERE + '/dial_synth_20261128/large/*.png'):
        img, _ = canon(cv2.imread(p), REF_ELL); T.append((float(re.findall(r'温度(-?\d+)', p)[0]), angle(img, CT, T_BAND, T_EX)[0]))
    for p in glob.glob(HERE + '/dial_synth_20261128/small/*.png'):
        img, _ = canon(cv2.imread(p), REF_ELL); H.append((float(re.findall(r'湿度(\d+)', p)[0]), angle(img, CH, H_BAND)[0]))
    return unwrap_table(T), unwrap_table(H)
TT, HT = tables()
def lookup(table, a):
    """角度→读数；超出量程时取最近一端（比赛中读错与未识别同样不得分，不输出未识别）。"""
    xs = np.array([x for _, x in table]); ys = np.array([v for v, _ in table]); o = np.argsort(xs); xs, ys = xs[o], ys[o]
    cands = [a + 360 * k for k in (-2, -1, 0, 1, 2)]
    gap = lambda x: max(0.0, xs[0] - x, x - xs[-1])
    best = min(cands, key=gap)
    return float(np.interp(best, xs, ys))
def small_center(img, guess=None):
    """小表盘彩色刻度环（蓝/绿/红）拟合圆心；只取 guess 附近 15～45px 的高饱和像素。失败返回 None。"""
    guess = guess or CH
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    ys, xs = np.nonzero((hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 60))
    d = np.hypot(xs - guess[0], ys - guess[1]); keep = (d > 15) & (d < 45) & (ys > guess[1] - 35)
    xs, ys = xs[keep].astype(float), ys[keep].astype(float)
    if len(xs) < 40: return None
    for _ in range(3):
        A = np.c_[2 * xs, 2 * ys, np.ones(len(xs))]; cx, cy, c = np.linalg.lstsq(A, xs ** 2 + ys ** 2, rcond=None)[0]
        r = math.sqrt(max(1e-6, c + cx ** 2 + cy ** 2)); res = np.abs(np.hypot(xs - cx, ys - cy) - r)
        k = res < max(2.0, 2.5 * np.median(res)); xs, ys = xs[k], ys[k]
    if not (18 < r < 40) or math.hypot(cx - guess[0], cy - guess[1]) > 15: return None
    return (float(cx), float(cy)), float(r)
SMALL_REF = None
def hum_hub(img):
    """小表盘轴心：本图色环圆心 + 参考图里"轴心相对色环圆心"的偏移（轴心不一定正好在色环圆心）。"""
    global SMALL_REF
    if SMALL_REF is None:
        img0, _ = canon(REF, REF_ELL); got = small_center(img0)
        SMALL_REF = (CH[0] - got[0][0], CH[1] - got[0][1], got[1]) if got else (0.0, 0.0, 30.0)
    got = small_center(img)
    if got is None: return CH
    k = got[1] / SMALL_REF[2]
    return (got[0][0] + SMALL_REF[0] * k, got[0][1] + SMALL_REF[1] * k)
def read(frame):
    ell, how = DE.find_any(frame)
    if ell is None: return dict(reason='未找到表盘')
    img, M = canon(frame, ell)
    ta, tc = angle(img, CT, T_BAND, T_EX)
    # 温度长针及尾巴会穿过湿度小表盘：先把它所在直线涂成表盘底色
    clean = img.copy(); q = math.radians(ta); far = 300
    p1 = (int(CT[0] - far * math.cos(q)), int(CT[1] + far * math.sin(q))); p2 = (int(CT[0] + far * math.cos(q)), int(CT[1] - far * math.sin(q)))
    cv2.line(clean, p1, p2, tuple(int(v) for v in np.median(img.reshape(-1, 3), 0)), 5)
    hh = hum_hub(img); ha, hc = angle(clean, hh, H_BAND)
    return dict(temperature=lookup(TT, ta), humidity=lookup(HT, ha), t_angle=ta, h_angle=ha, h_hub=hh, canon=img, ellipse=ell, method=how)
