# -*- coding: utf-8 -*-
"""试验：先按数显屏位置裁出上方表盘、放大到参考尺寸再 SIFT 配准（不改 dial_reader.py）。"""
import sys, cv2, numpy as np
sys.path.insert(0, '/home/mowen/newznzc_ws/meter_labeling')
import dial_reader as D, electric_screen_bright as E
REF_SCREEN = 88.0                               # 参考图里数显屏宽（原图像素）
class CropDial(D.DialReader):
    def register(self, frame):
        panel = E.find_panel(frame)
        if panel is None:
            return super(CropDial, self).register(frame)
        x1, y1, x2, y2 = panel[0]; pw = float(x2 - x1)
        # 参考图：屏宽88px，表盘区 = 屏中心-88～+72、屏顶-136～-29。按屏宽同比例裁（四周多留25%）
        k = REF_SCREEN / pw; cx = (x1 + x2) / 2.0
        a, c = int(max(0, cx - 110 / k)), int(min(frame.shape[1], cx + 95 / k))
        b, d = int(max(0, y1 - 165 / k)), int(max(1, y1 - 10 / k))
        crop = frame[b:d, a:c]; k *= D.SCALE
        big = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        kp, des = self.sift.detectAndCompute(cv2.cvtColor(big, cv2.COLOR_BGR2GRAY), None)
        if des is None or len(kp) < 10: return None, 0
        pairs = self.matcher.knnMatch(self.ref_des, des, k=2)
        good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.8 * n.distance]
        if len(good) < 10: return None, len(good)
        src = np.float32([self.ref_kp[m.queryIdx].pt for m in good])
        dst = np.float32([kp[m.trainIdx].pt for m in good]) / k + np.float32([a, b])
        H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
        n = int(inl.sum()) if inl is not None else 0
        return (H, n) if H is not None and n >= 10 else (None, n)
