# -*- coding: utf-8 -*-
"""停车点视角表盘：已知轴心，沿射线找最暗（黑针）方向。角度：数学方向，右0°、上90°（图像y向下取反）。"""
import math, cv2, numpy as np
T_HUB = (274.2, 139.2)     # 11-28 用户确认（runs/20261127_131331/raw/006_meter_3.jpg）
H_HUB = (275.2, 155.0)
T_BAND = (8.0, 26.0)       # 温度长针取样半径（原图像素）
H_BAND = (3.5, 10.5)       # 湿度短针
def needle_angle(frame, hub, band, step=0.5, exclude=None):
    gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    big = cv2.resize(gray, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    angles = np.arange(-180.0, 180.0, step)
    radii = np.arange(band[0], band[1], 0.25)
    rad = np.radians(angles)[:, None]
    xs = (hub[0] + radii[None, :] * np.cos(rad)) * 4
    ys = (hub[1] - radii[None, :] * np.sin(rad)) * 4
    s = cv2.remap(big, xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    dark = 255.0 - s
    profile = np.sort(dark, axis=1)[:, -int(len(radii) * .7):].mean(1)
    k = max(1, int(3 / step)); profile = np.convolve(np.r_[profile[-k:], profile, profile[:k]], np.ones(2 * k + 1) / (2 * k + 1), 'valid')
    if exclude is not None:
        for lo, hi in exclude: profile[(angles >= lo) & (angles <= hi)] = -1
    i = int(np.argmax(profile))
    return float(angles[i]), float(profile[i] - np.median(profile[profile >= 0]))
