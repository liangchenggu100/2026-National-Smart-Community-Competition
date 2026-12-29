#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""读取已拟合指针参数，独立处理新照片；刻度未复核时仅输出候选/临时估计。"""
import argparse
import datetime
import json
import math
from pathlib import Path
import tempfile

from fit_reader import scan, valid_registration
from synthesize_pointers import HERE, KEYS, load_reference
from label_pointers import GAUGES, atomic_json, digest, text_font
import cv2
import numpy as np
from PIL import Image, ImageDraw


class Reader:
    def __init__(self, directory=None):
        cv2.setNumThreads(2)
        self.directory = Path(directory) if directory else Path(json.loads((HERE/'latest_reader.json').read_text())['model'])
        self.model = json.loads((self.directory/'model.json').read_text())
        self.reference, self.image = load_reference(self.directory/'reference_ticks.json')
        mask = np.zeros(self.image.shape[:2], np.uint8)
        cv2.ellipse(mask, (357, 263), (193, 198), 0, 0, 360, 255, -1)
        for key in KEYS:
            radius = 115 if key == 'temperature' else 51
            cv2.circle(mask, tuple(np.rint(self.reference['gauges'][key]['center_px']).astype(int)), radius, 0, -1)
        self.sift = cv2.SIFT_create(nfeatures=2000, contrastThreshold=.012)
        self.keypoints, self.descriptors = self.sift.detectAndCompute(cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY), mask)

    def read(self, image):
        keypoints, descriptors = self.sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
        pairs = [] if descriptors is None else cv2.BFMatcher().knnMatch(self.descriptors, descriptors, k=2)
        matches = [p[0] for p in pairs if len(p) == 2 and p[0].distance < .7*p[1].distance]
        H, inside = cv2.findHomography(np.float32([self.keypoints[m.queryIdx].pt for m in matches]),
                                      np.float32([keypoints[m.trainIdx].pt for m in matches]), cv2.RANSAC, 2.5) if len(matches) >= 12 else (None, None)
        count = 0 if inside is None else int(inside.sum())
        result = dict(model=str(self.directory), numeric_scale_reviewed=self.model['numeric_scale_reviewed'],
                      registration_inliers=count, both_needles_detected=False, gauges={}, status='unrecognized')
        if count < 12 or count/len(matches) < .35 or not valid_registration(H, image.shape):
            result['reason'] = 'insufficient_or_invalid_registration'
            return result
        try:
            inverse = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            result['reason'] = 'singular_homography'
            return result
        warped = cv2.warpPerspective(image, inverse, (self.image.shape[1], self.image.shape[0]))
        for key in KEYS:
            gauge = self.reference['gauges'][key]
            rules = self.model['settings'][key]
            detected = scan(warped, gauge, rules['side_degrees'])
            accepted = bool(detected['score'] >= rules['min_score'] and detected['support'] >= rules['min_support'] and
                            detected['separated_peak_ratio'] >= rules['min_peak_ratio'])
            line = cv2.perspectiveTransform(np.float32([[gauge['center_px'], detected['tip_px']]]), H)[0]
            if not np.isfinite(line).all() or np.any(line < 0) or np.any(line[:, 0] >= image.shape[1]) or np.any(line[:, 1] >= image.shape[0]):
                accepted = False
            detected.update(needle_detected=accepted, unit=GAUGES[key][3],
                            approximate_value=detected.pop('value') if accepted else None,
                            center_px=line[0].tolist() if accepted else None,
                            tip_px=line[1].tolist() if accepted else None)
            detected['value'] = detected['approximate_value'] if self.model['numeric_scale_reviewed'] else None
            result['gauges'][key] = detected
        result['both_needles_detected'] = all(g['needle_detected'] for g in result['gauges'].values())
        result['status'] = ('numeric_scale_review_pending' if not self.model['numeric_scale_reviewed'] else 'candidate') if result['both_needles_detected'] else 'partial_or_unrecognized'
        return result


def draw_result(image, result):
    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, image.shape[1], 58), fill=(20, 20, 20))
    heading = '自动指针候选 / '+('刻度已复核' if result['numeric_scale_reviewed'] else '刻度待复核')+' / SIFT几何读表'
    draw.text((5, 2), heading, font=text_font(17), fill='white')
    caption = []
    for key in KEYS:
        g = result['gauges'].get(key, {})
        if g.get('needle_detected'):
            draw.line((tuple(g['center_px']), tuple(g['tip_px'])), fill=GAUGES[key][4], width=2)
            caption.append(('温度' if key == 'temperature' else '湿度')+'约%.1f%s'%(g['approximate_value'], g['unit']))
        else:
            caption.append(('温度' if key == 'temperature' else '湿度')+'未识别')
    draw.text((5, 29), '；'.join(caption), font=text_font(17), fill='white')
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path, help='新照片或照片目录，原图只读')
    parser.add_argument('--model', type=Path)
    args = parser.parse_args()
    reader = Reader(args.model)
    paths = sorted(p for p in args.image.iterdir() if p.suffix.lower() in ('.png', '.jpg', '.jpeg')) if args.image.is_dir() else [args.image]
    if not paths:
        parser.error('没有照片')
    root = HERE/'checks'
    root.mkdir(exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_'), dir=str(root)))
    for index, path in enumerate(paths, 1):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError('无法读取照片：'+str(path))
        result = reader.read(image)
        result.update(image=str(path.resolve()), sha256=digest(path))
        atomic_json(output/('%03d.json'%index), result)
        cv2.imwrite(str(output/('%03d.png'%index)), draw_result(image, result))
        print(path.name+'：'+result['status'], flush=True)
    print('结果：'+str(output)+'；临时数值不代表已验收读数。', flush=True)


if __name__ == '__main__':
    main()
