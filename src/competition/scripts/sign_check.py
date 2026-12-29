# -*- coding: utf-8 -*-
"""禁止直行指示牌识别（Python 2/3 通用，巡航进程内直接调用）。
两种方法任一通过即"有牌"，多帧多数表决：
  1. 颜色形状：红色圆环（带斜杠）+ 圈内白底 + 黑色箭头。11-23 加入：比赛观察距离下牌只有约 100px，
     ORB 模板找不到特征（实车3帧全判 absent）；颜色形状法在 23 张有牌图 23/23，320 张其他照片
     （火苗贴纸、红灯、红桶、车尾灯）0 误报。
  2. ORB 模板 + 单应性几何校验（与 sign_detector.py 相同），近距离时更准。
sign_detector.py 只能在 python3 下运行（启动时会剔除 python2.7 路径），所以这里另写一份同样逻辑供巡航用。"""
from __future__ import division, unicode_literals

import hashlib
import os

import cv2
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, '..', 'config', 'sign.yaml')
SENTENCE = '前方是禁止直行指示牌'


class SignChecker(object):
    def __init__(self, config_path=CONFIG):
        with open(config_path) as stream:
            config = yaml.safe_load(stream) or {}
        template = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(config_path)), config['template']))
        with open(template, 'rb') as stream:
            if hashlib.sha256(stream.read()).hexdigest() != config.get('template_sha256'):
                raise ValueError('指示牌模板内容与配置校验不一致')
        self.frame_size = config.get('frame_size', [640, 480])
        self.reference = cv2.imread(template, cv2.IMREAD_GRAYSCALE)
        self.orb = cv2.ORB_create(nfeatures=1200, edgeThreshold=9, fastThreshold=10)
        self.keys, self.description = self.orb.detectAndCompute(self.reference, None)
        if self.description is None or len(self.keys) < 20:
            raise ValueError('模板特征不足')
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def classify(self, frame):
        result = {'state': 'unknown', 'matches': 0, 'inliers': 0, 'bbox': None}
        if frame is None or frame.ndim != 3 or [frame.shape[1], frame.shape[0]] != list(self.frame_size):
            result['reason'] = '图像为空或尺寸不符'
            return result
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.std() < 12 or gray.mean() < 12 or gray.mean() > 245:
            result['reason'] = '画面曝光/纹理不足'
            return result
        keys, description = self.orb.detectAndCompute(gray, None)
        if description is None or len(keys) < 40:
            result['reason'] = '有效画面特征不足'
            return result
        pairs = self.matcher.knnMatch(self.description, description, k=2)
        unique = {}
        for pair in pairs:
            if len(pair) == 2 and pair[0].distance < .72 * pair[1].distance:
                match = pair[0]
                if match.trainIdx not in unique or match.distance < unique[match.trainIdx].distance:
                    unique[match.trainIdx] = match
        matches = list(unique.values())
        result['matches'] = len(matches)
        if len(matches) < 8:
            result.update(state='absent', reason='未找到牌面匹配')
            return result
        source = np.float32([self.keys[m.queryIdx].pt for m in matches])
        target = np.float32([keys[m.trainIdx].pt for m in matches])
        matrix, inliers = cv2.findHomography(source, target, cv2.RANSAC, 4.0)
        count = int(inliers.sum()) if inliers is not None else 0
        result['inliers'] = count
        if matrix is not None and np.isfinite(matrix).all() and count >= 12 and count / float(len(matches)) >= .5:
            height, width = self.reference.shape
            corners = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
            polygon = cv2.perspectiveTransform(corners.reshape(1, 4, 2), matrix)[0]
            area = abs(cv2.contourArea(polygon)) if np.isfinite(polygon).all() else 0
            span = np.ptp(polygon, axis=0)
            if (1500 <= area <= frame.shape[0] * frame.shape[1] * .6 and min(span) > 25 and
                    .5 <= span[0] / span[1] <= 1.8 and cv2.isContourConvex(polygon)):
                left, top = np.maximum(polygon.min(axis=0), [0, 0]).astype(int)
                right, bottom = np.minimum(polygon.max(axis=0), [frame.shape[1], frame.shape[0]]).astype(int)
                if right > left and bottom > top:
                    result.update(state='present', bbox=[int(left), int(top), int(right), int(bottom)],
                                  reason='模板与几何匹配通过')
                    return result
        result['reason'] = '牌面匹配不确定'
        return result

    @staticmethod
    def shape_detect(frame):
        """红圈+白底+黑箭头。返回 (bbox, 特征) 或 None。"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hue, sat, val = cv2.split(hsv)
        red = (((hue <= 10) | (hue >= 165)) & (sat >= 90) & (val >= 60)).astype(np.uint8)
        red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(red, 8)
        best = None
        angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        for index in range(1, count):
            x, y, w, h, area = [int(v) for v in stats[index]]
            if area < 120 or w < 30 or h < 18 or not 0.45 <= w / float(h) <= 1.6:
                continue
            fill = area / float(w * h)
            if not 0.2 <= fill <= 0.45:          # 圆环+斜杠；实心红灯/火苗贴纸更满
                continue
            component = labels[y:y + h, x:x + w] == index
            cx, cy, rx, ry = w / 2.0, h / 2.0, w / 2.0, h / 2.0
            ring = 0.0
            for radius in (0.82, 0.9):
                px = np.clip((cx + radius * rx * np.cos(angles)).astype(int), 0, w - 1)
                py = np.clip((cy + radius * ry * np.sin(angles)).astype(int), 0, h - 1)
                ring = max(ring, float(component[py, px].mean()))
            if ring < 0.5:
                continue
            inner = np.zeros((h, w), np.uint8)
            cv2.ellipse(inner, (int(cx), int(cy)), (max(1, int(rx * .7)), max(1, int(ry * .7))), 0, 0, 360, 1, -1)
            mask = inner.astype(bool) & ~component
            if mask.sum() < 30:
                continue
            roi = hsv[y:y + h, x:x + w]
            white = float(((roi[:, :, 1] < 70) & (roi[:, :, 2] > 110))[mask].mean())
            dark = float((roi[:, :, 2] < 90)[mask].mean())
            if white >= 0.5 and 0.15 <= dark <= 0.4:
                score = area * white
                if best is None or score > best[0]:
                    best = (score, [x, y, x + w, y + h], dict(ring=round(ring, 2), white=round(white, 2),
                                                              dark=round(dark, 2), fill=round(fill, 2)))
        return None if best is None else (best[1], best[2])

    def classify_any(self, frame):
        result = self.classify(frame)
        if result['state'] == 'present':
            result['method'] = 'orb'
            return result
        if frame is not None and frame.ndim == 3:
            shape = self.shape_detect(frame)
            if shape is not None:
                result.update(state='present', bbox=shape[0], method='shape', shape=shape[1],
                              reason='红圈白底黑箭头形状通过')
        return result

    def decide(self, frames):
        """多帧多数表决：超过一半检出即"有牌"。返回 (是否有牌, 每帧结果, 最佳帧序号)。"""
        results = [self.classify_any(frame) for frame in frames]
        present = [i for i, r in enumerate(results) if r['state'] == 'present']
        best = max(present, key=lambda i: results[i]['inliers']) if present else \
            max(range(len(results)), key=lambda i: results[i]['matches'])
        return len(present) * 2 > len(results), results, best


def annotate(frame, result, found, votes):
    import vision_overlay as vo
    title = ('禁行指示牌：%s（%s）' % (SENTENCE, votes)) if found else ('禁行指示牌：未检出（%s）' % votes)
    detail = result.get('reason', '')
    if result.get('method') == 'shape':
        detail = '颜色形状法：圆环%.2f 白底%.2f 黑箭头%.2f' % (result['shape']['ring'], result['shape']['white'], result['shape']['dark'])
    elif result.get('method') == 'orb':
        detail = 'ORB 模板：匹配点 %d，几何内点 %d' % (result['matches'], result['inliers'])
    out, offset = vo.banner(frame, title, vo.COLORS['present' if found else 'absent'], detail)
    if result.get('bbox'):
        vo.box(out, result['bbox'], vo.COLORS['present'], '禁止直行', offset)
    return out
