#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按亮度找数显电表屏幕：白色背光面板 + 下方黑色表座，返回数字行框（面板上 74%）。

11-22 新采30张中旧屏幕检测器13张找不到屏幕；该面板在画面里是最亮的近矩形块，下方是黑色表座，
按这两点找比检测器稳定。返回框与人工标注一致：只含数字行，不含下面的 kWh。
"""
import cv2
import numpy as np

DIGIT_ROW_FRACTION = 0.74
MIN_PANEL_WIDTH = 45   # 11-28：11-27两轮巡航停点更远，屏幕只有57～60px宽（原65把它排除）
MIN_DIGIT_CELL_CONTRAST = 30.0
MIN_VALID_DIGIT_CELLS = 3


def find_panel(frame):
    """返回 (面板框 [x1,y1,x2,y2], 下方平均灰度)；找不到返回 None。"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    scale = (height * width) / float(640 * 480)
    kernel = np.ones((5, 5), np.uint8)
    for threshold in (200, 180, 160, 220):
        mask = cv2.morphologyEx((gray > threshold).astype(np.uint8) * 255, cv2.MORPH_CLOSE, kernel)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        best = None
        for index in range(1, count):
            x, y, w, h, area = [int(v) for v in stats[index]]
            if not (800 * scale < area < 30000 * scale
                    and w >= MIN_PANEL_WIDTH * np.sqrt(scale)
                    and 1.0 < w / float(h) < 1.8
                    and area > 0.7 * w * h and y > height * 0.15):
                continue
            below = gray[min(height - 1, y + h + 2):min(height, y + 2 * h + 2), x:x + w]
            darkness = float(below.mean()) if below.size else 255.0
            if darkness < 90 and (best is None or darkness < best[1]):
                best = ([x, y, x + w, y + h], darkness)
        if best:
            return best
    return None


def find_digit_row(frame):
    found = find_panel(frame)
    if found is None:
        return None
    x1, y1, x2, y2 = found[0]
    return [x1, y1, x2, y1 + int(round(DIGIT_ROW_FRACTION * (y2 - y1)))]


def digit_row_evidence(frame, bbox):
    """Reject bright rectangles without four visible, high-contrast digit cells."""
    x1, y1, x2, y2 = [int(value) for value in bbox]
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0 or roi.shape[1] < 4 or roi.shape[0] < 8:
        return {'valid': False, 'cell_contrast': [], 'valid_cells': 0}
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    contrast = []
    for index in range(4):
        left = int(round(index * gray.shape[1] / 4.0))
        right = int(round((index + 1) * gray.shape[1] / 4.0))
        cell = gray[:, left:right]
        contrast.append(round(float(cell.std()), 2))
    valid_cells = sum(value >= MIN_DIGIT_CELL_CONTRAST for value in contrast)
    return {'valid': valid_cells >= MIN_VALID_DIGIT_CELLS,
            'cell_contrast': contrast, 'valid_cells': valid_cells,
            'minimum_cell_contrast': MIN_DIGIT_CELL_CONTRAST,
            'minimum_valid_cells': MIN_VALID_DIGIT_CELLS}


def stretch_digit_row(frame, bbox):
    """11-28：屏幕背光过曝时数字很淡（11-26 三轮四格对比度9～32被拒）。把数字行（上下各多1/4）
    按 2% 分位→黑、60% 分位（白底）→白 拉伸后再读。22组真值回放：拉伸后 21/22（另1组真值为录入笔误），
    不拉伸 15/22。返回新图，不改原图。"""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h = y2 - y1
    a, b = max(0, y1 - h // 4), min(frame.shape[0], y2 + h // 4)
    out = frame.copy()
    roi = cv2.cvtColor(frame[a:b, x1:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
    if roi.size == 0:
        return out
    low, high = np.percentile(roi, 2), np.percentile(roi, 60)
    roi = np.clip((roi - low) / max(1.0, high - low), 0, 1) * 255
    out[a:b, x1:x2] = cv2.cvtColor(roi.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    return out
