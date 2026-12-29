# -*- coding: utf-8 -*-
"""识别结果图：顶部中文标题栏 + 框。Python 2/3 共用（巡航进程和桌面预览都用）。"""
from __future__ import division, unicode_literals

import os

import cv2
import numpy as np

FONTS = ['/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
         '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
         '/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc',
         '/usr/share/fonts/truetype/arphic/uming.ttc']
_FONT = {}
COLORS = {'red': (0, 0, 255), 'yellow': (0, 220, 255), 'green': (0, 200, 0),
          'unknown': (160, 160, 160), 'present': (0, 200, 0), 'absent': (0, 140, 255)}


def _font(size):
    if size not in _FONT:
        _FONT[size] = None
        try:
            from PIL import ImageFont
            for path in FONTS:
                if os.path.exists(path):
                    _FONT[size] = ImageFont.truetype(path, size)
                    break
        except Exception:
            pass
    return _FONT[size]


def text(image, words, origin, color=(255, 255, 255), size=20):
    """在 BGR 图上写中文；没有 PIL/字体时退回 OpenCV（中文显示为问号）。"""
    font = _font(size)
    if font is None:
        cv2.putText(image, words.encode('ascii', 'replace').decode('ascii'), (origin[0], origin[1] + size),
                    cv2.FONT_HERSHEY_SIMPLEX, size / 30.0, color, 2)
        return image
    from PIL import Image, ImageDraw
    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(canvas).text(origin, words, font=font, fill=(color[2], color[1], color[0]))
    image[:] = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
    return image


def banner(frame, title, color=(255, 255, 255), subtitle=None):
    """在画面上方加一条黑底标题栏（不遮挡原画面），返回新图。"""
    height = 58 if subtitle else 36
    out = cv2.copyMakeBorder(frame, height, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
    text(out, title, (8, 5), color, 24)
    if subtitle:
        text(out, subtitle, (8, 34), (200, 200, 200), 17)
    return out, height


def box(image, rect, color, label=None, offset=0):
    x1, y1, x2, y2 = [int(v) for v in rect]
    cv2.rectangle(image, (x1, y1 + offset), (x2, y2 + offset), color, 2)
    if label:
        text(image, label, (x1, max(offset, y1 + offset - 24)), color, 18)
