#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local plate rectangles from repeated high contrast strokes and plate edges.

The detector does not know a plate number or use a fixed image location.  It
returns no box when the best geometry/contrast candidate is too weak.
"""
import cv2
import numpy as np


MIN_SCORE = 3.65


def box_iou(first, second):
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    overlap = max(0, right - left) * max(0, bottom - top)
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return overlap / float(max(1, first_area + second_area - overlap))


def candidates(image):
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('车牌定位需要BGR原图')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    found = []
    for lower, upper in ((50, 150), (75, 180)):
        edges = cv2.Canny(gray, lower, upper)
        for kernel_width, kernel_height in ((3, 3), (7, 3), (13, 3), (21, 5)):
            joined = cv2.morphologyEx(
                edges, cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_RECT,
                                          (kernel_width, kernel_height)))
            contours, _ = cv2.findContours(joined, cv2.RETR_LIST,
                                           cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x, y, width, height = cv2.boundingRect(contour)
                aspect = width / float(max(1, height))
                if not (55 <= width <= 440 and 18 <= height <= 130 and
                        2.1 <= aspect <= 6.0):
                    continue
                box = [x, y, x + width, y + height]
                if any(box_iou(box, item['bbox_xyxy']) > .85 for item in found):
                    continue
                content = gray[y + int(height * .14):y + int(height * .86),
                               x + int(width * .04):x + int(width * .96)]
                if not content.size:
                    continue
                contrast = float(np.percentile(content, 90) -
                                 np.percentile(content, 10))
                vertical = cv2.Sobel(content, cv2.CV_32F, 1, 0, ksize=3)
                stroke_density = float((np.abs(vertical) > 50).mean())
                border_density = float(edges[y:y + height, x:x + width].mean() / 255)
                score = (min(contrast, 150) / 150 * 2 +
                         min(stroke_density, .3) * 6 + border_density +
                         min(width, 150) / 150 * .4)
                found.append({'bbox_xyxy': box, 'score': round(score, 4),
                              'contrast': round(contrast, 2),
                              'stroke_density': round(stroke_density, 4)})
    return sorted(found, key=lambda item: item['score'], reverse=True)


def detect_plate(image, min_score=MIN_SCORE):
    ranked = candidates(image)
    if not ranked or ranked[0]['score'] < min_score:
        return None
    selected = dict(ranked[0])
    x1, y1, x2, y2 = selected['bbox_xyxy']
    selected['raw_bbox_xyxy'] = [x1, y1, x2, y2]
    raw_width, raw_height = x2 - x1, y2 - y1
    # A joined text contour can stop before the last character.  A standard
    # seven-character plate has a wider core than this short contour.
    if raw_width / float(raw_height) < 2.35:
        x2 = min(image.shape[1], x1 + int(raw_height * 2.8))
        selected['short_contour_extended'] = True
    else:
        selected['short_contour_extended'] = False
    sample = image[y1 + int(raw_height * .15):y1 + int(raw_height * .3),
                   x1 + int(raw_width * .25):x1 + int(raw_width * .75)]
    brightness = float(np.median(sample.max(axis=2))) if sample.size else 255.0
    dark_plate = brightness < 70
    margin_x = max(2, int((x2 - x1) * (.04 if dark_plate else .02)))
    margin_y = max(2, int((y2 - y1) * (.13 if dark_plate else .07)))
    height, width = image.shape[:2]
    selected['bbox_xyxy'] = [max(0, x1 - margin_x), max(0, y1 - margin_y),
                             min(width, x2 + margin_x), min(height, y2 + margin_y)]
    selected['method'] = 'stroke_edge_geometry_v1'
    selected['plate_brightness'] = round(brightness, 2)
    return selected
