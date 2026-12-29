#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""禁止直行牌本地 ORB 模板识别；独立 Python3，只读图片、不控制车辆。"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

sys.path[:] = [p for p in sys.path if 'python2.7' not in p]
import cv2
import numpy as np

from mission_io import atomic_json
from mission_sign import load_sign_config

PACKAGE = Path(__file__).resolve().parent.parent


class SignDetector:
    def __init__(self, config):
        self.config = config
        template = Path(config['template'])
        if hashlib.sha256(template.read_bytes()).hexdigest() != config.get('template_sha256'):
            raise ValueError('指示牌模板内容与配置校验不一致')
        self.reference = cv2.imread(str(template), cv2.IMREAD_GRAYSCALE)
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


def main(argv=None):
    cv2.setNumThreads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', nargs='?', help='离线图片文件或目录（允许用未启用的草稿配置测试）')
    parser.add_argument('--config', default=str(PACKAGE / 'config' / 'sign.yaml'))
    parser.add_argument('--batch', help='主控传入的批次JSON，必须是已启用配置')
    parser.add_argument('--output', help='批次结果文件；离线模式为新建结果目录的父目录')
    args = parser.parse_args(argv)
    try:
        if args.batch:
            request = json.loads(Path(args.batch).read_text(encoding='utf-8'))
            config = load_sign_config(request['config'])
            detector = SignDetector(config)
            results = []
            for item in request['images']:
                frame = cv2.imread(item['image'])
                result = dict(detector.classify(frame), image=item['image'])
                results.append(result)
                if frame is not None:
                    if not cv2.imwrite(str(Path(request['annotation_dir']) / Path(item['image']).name), annotate(frame, result)):
                        raise IOError('指示牌标注图保存失败')
            atomic_json(args.output, {'status': 'ok', 'frames': results})
        else:
            if not args.images:
                parser.error('指定离线图片/目录，或 --batch')
            config = load_sign_config(args.config, require_enabled=False)
            detector = SignDetector(config)
            source = Path(args.images)
            paths = sorted(p for p in source.iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg')) if source.is_dir() else [source]
            if not paths:
                raise ValueError('没有图片')
            parent = Path(args.output or str(PACKAGE / 'sign_checks')).resolve()
            parent.mkdir(parents=True, exist_ok=True)
            directory = Path(tempfile.mkdtemp(prefix=time.strftime('%Y%m%d_%H%M%S_'), dir=str(parent)))
            results = []
            for path in paths:
                frame = cv2.imread(str(path))
                result = dict(detector.classify(frame), image=str(path.resolve()))
                results.append(result)
                if frame is not None:
                    if not cv2.imwrite(str(directory / path.name), annotate(frame, result)):
                        raise IOError('指示牌标注图保存失败')
            summary = {'config_enabled': config.get('enabled', False), 'results': results,
                       'counts': {state: sum(r['state'] == state for r in results) for state in ('present', 'absent', 'unknown')}}
            atomic_json(str(directory / 'results.json'), summary)
            print(json.dumps(summary['counts'], ensure_ascii=False))
            print('结果目录：%s；草稿检测结果不代表现场两种摆法验收。' % directory)
    except Exception as exc:
        print('指示牌识别失败：%s' % exc, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
