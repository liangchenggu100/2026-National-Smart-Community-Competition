# -*- coding: utf-8 -*-
"""车上 ORB 检测核心；移除任务系统导入，仅用内存解码兼容中文模板路径。"""
import hashlib
from pathlib import Path
import time
import cv2
import numpy as np


class SignDetector:
    def __init__(self, config):
        self.config = config
        template = Path(config['template'])
        if hashlib.sha256(template.read_bytes()).hexdigest() != config.get('template_sha256'):
            raise ValueError('指示牌模板内容与配置校验不一致')
        self.reference = cv2.imdecode(np.frombuffer(template.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
        self.orb = cv2.ORB_create(nfeatures=1200, edgeThreshold=9, fastThreshold=10)
        self.keys, self.description = self.orb.detectAndCompute(self.reference, None)
        if self.description is None or len(self.keys) < 20:
            raise ValueError('模板特征不足')
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def classify(self, frame):
        started = time.perf_counter()
        result = {'state': 'unknown', 'matches': 0, 'inliers': 0, 'bbox': None}
        if (frame is None or frame.ndim != 3 or frame.shape[2] != 3 or
                [frame.shape[1], frame.shape[0]] != self.config['frame_size']):
            return dict(result, reason='图像为空或尺寸不符')
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.std() < 12 or gray.mean() < 12 or gray.mean() > 245:
            return dict(result, reason='画面曝光/纹理不足')
        keys, description = self.orb.detectAndCompute(gray, None)
        if description is None or len(keys) < 40:
            return dict(result, reason='有效画面特征不足')
        pairs = self.matcher.knnMatch(self.description, description, k=2)
        matches = [a for pair in pairs if len(pair) == 2 for a, b in [pair] if a.distance < .72 * b.distance]
        # 同一个当前帧特征不可被重复计为多个独立匹配。
        unique = {}
        for match in matches:
            if match.trainIdx not in unique or match.distance < unique[match.trainIdx].distance:
                unique[match.trainIdx] = match
        matches = list(unique.values())
        result['matches'] = len(matches)
        if len(matches) < 8:
            result.update(state='absent', reason='有效画面中未找到牌面匹配')
        else:
            source = np.float32([self.keys[m.queryIdx].pt for m in matches])
            target = np.float32([keys[m.trainIdx].pt for m in matches])
            matrix, inliers = cv2.findHomography(source, target, cv2.RANSAC, 4.0)
            count = int(inliers.sum()) if inliers is not None else 0
            result['inliers'] = count
            if (matrix is not None and np.isfinite(matrix).all() and count >= 12 and
                    count / float(len(matches)) >= .5):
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
                                      reason='禁止直行牌模板与几何匹配通过')
            if result['state'] != 'present':
                # 少量相似特征/退化单应性不冒充“确认无牌”。
                result['reason'] = '牌面匹配不确定'
        result['elapsed_ms'] = (time.perf_counter() - started) * 1000
        return result


def annotate(frame, result):
    marked = frame.copy()
    if result.get('bbox'):
        x1, y1, x2, y2 = result['bbox']
        cv2.rectangle(marked, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(marked, result['state'], (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .7,
                (0, 220, 0) if result['state'] == 'present' else (0, 180, 255), 2)
    return marked

