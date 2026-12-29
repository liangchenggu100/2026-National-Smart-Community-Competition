#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""用合成针线拟合径向检测参数，另回放真实人工标注；数值刻度仍需复核。"""
import datetime
import json
import math
from pathlib import Path
import sys
import tempfile

from synthesize_pointers import HERE, KEYS, load_reference
from label_pointers import GAUGES, atomic_json, digest, text_font
import cv2
import numpy as np
from PIL import Image, ImageDraw


def valid_registration(matrix, shape):
    if matrix is None or not np.isfinite(matrix).all():
        return False
    corners = np.float32([[[164, 60], [554, 60], [554, 462], [164, 462]]])
    projected = cv2.perspectiveTransform(corners, matrix)[0]
    if not np.isfinite(projected).all() or not cv2.isContourConvex(projected):
        return False
    # 参考四角按顺时针排列；拒绝镜像/翻折匹配。
    area = cv2.contourArea(projected, oriented=True)
    return bool(2000 <= area <= shape[0]*shape[1]*1.5 and
                np.all(projected[:, 0] > -shape[1]*.5) and
                np.all(projected[:, 0] < shape[1]*1.5) and
                np.all(projected[:, 1] > -shape[0]*.5) and
                np.all(projected[:, 1] < shape[0]*1.5))


def angular_error(a, b):
    return abs((a-b+180) % 360-180)


def scan(frame, gauge, side_degrees):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    center = np.asarray(gauge['center_px'], float)
    points = np.asarray([t['point_px'] for t in gauge['ticks']], float)
    unwrapped = np.unwrap(np.arctan2(points[:, 1]-center[1], points[:, 0]-center[0]))
    angles = np.arange(math.degrees(unwrapped[0]), math.degrees(unwrapped[-1])+.25, .5)
    theta = np.deg2rad(angles)[:, None]
    radius = np.median(np.linalg.norm(points-center, axis=1))
    radii = np.linspace(max(12, radius*.19), radius*.9, 90)[None, :]
    def pixels(t):
        x = (center[0]+np.cos(t)*radii).astype(np.float32)
        y = (center[1]+np.sin(t)*radii).astype(np.float32)
        return cv2.remap(gray, x, y, cv2.INTER_LINEAR).astype(float)
    contrast = (pixels(theta+math.radians(side_degrees))+pixels(theta-math.radians(side_degrees)))/2-pixels(theta)
    support = np.mean(contrast > 12, axis=1)
    scores = np.mean(np.clip(contrast, -30, 100), axis=1)*np.clip(support/.55, 0, 1)
    index = int(np.argmax(scores))
    angle = float(angles[index])
    value = float(np.interp(math.radians(angle), unwrapped, [t['value'] for t in gauge['ticks']]))
    separated = np.abs((angles-angle+180) % 360-180) > 18
    second = max(float(np.max(scores[separated])) if separated.any() else 1, 1)
    return dict(angle_deg=angle % 360, score=float(scores[index]), support=float(support[index]),
                separated_peak_ratio=float(scores[index])/second, value=value,
                tip_px=(center+radius*.9*np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])).tolist())


def fit():
    cv2.setNumThreads(2)
    latest = json.loads((HERE/'synthetic/latest.json').read_text())
    batch = Path(latest['batch'])
    reference, reference_image = load_reference(batch/'reference_ticks.json')
    labels = json.loads((batch/'labels.json').read_text())
    directory = HERE/'models'
    directory.mkdir(exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_'), dir=str(directory)))
    candidates, settings = {}, {}
    for key in KEYS:
        trials = []
        for side in (4, 6, 8, 10):
            records = []
            for item in labels['images']:
                p = batch/item['image']
                if digest(p) != item['sha256']:
                    raise ValueError('合成图片已变动')
                result = scan(cv2.imread(str(p)), reference['gauges'][key], side)
                result['angle_error_deg'] = angular_error(result['angle_deg'], item['gauges'][key]['angle_deg_image_clockwise'])
                records.append(result)
            trials.append(dict(side_degrees=side, within_3deg=sum(r['angle_error_deg'] <= 3 for r in records),
                               median_error_deg=float(np.median([r['angle_error_deg'] for r in records])), results=records))
        chosen = max(trials, key=lambda r:(r['within_3deg'], -r['median_error_deg']))
        candidates[key] = trials
        settings[key] = dict(side_degrees=chosen['side_degrees'], min_score=7., min_support=.35, min_peak_ratio=1.1,
                             synthetic_angle_replay_within_3deg=chosen['within_3deg'], total=len(labels['images']))
        print(key, settings[key], flush=True)
    atomic_json(directory/'synthetic_parameter_fit.json', dict(scope='fit_and_replay_same_synthetic_images', candidates=candidates))
    atomic_json(directory/'reference_ticks.json', reference)
    model = dict(format='sift_radial_pointer_reader_v1',
                 status='numeric_scale_calibrated_real_validation_pending' if labels['all_ticks_reviewed'] else 'draft_numeric_scale_review_pending',
                 numeric_scale_reviewed=bool(labels['all_ticks_reviewed']), independent_evaluation=False,
                 source_image=reference['source_image'], source_sha256=reference['source_sha256'],
                 synthetic_batch=str(batch), fitted_target='pointer_geometry_only', settings=settings,
                 numeric_mapping='per-reference manually located tick angles; approximate until reviewed',
                 limitations=['same source group; no independent real test', 'current real labels cover a narrow range',
                              'low-confidence registration or needle detection returns unknown'])
    atomic_json(directory/'model.json', model)
    # 使用不随针转动的盘面/边缘特征配准，数值标签不参与匹配和检测。
    mask = np.zeros(reference_image.shape[:2], np.uint8)
    cv2.ellipse(mask, (357, 263), (193, 198), 0, 0, 360, 255, -1)
    for key in KEYS:
        g = reference['gauges'][key]
        radius = 115 if key == 'temperature' else 51
        cv2.circle(mask, tuple(np.rint(g['center_px']).astype(int)), radius, 0, -1)
    sift = cv2.SIFT_create(nfeatures=2000, contrastThreshold=.012)
    kr, dr = sift.detectAndCompute(cv2.cvtColor(reference_image, cv2.COLOR_BGR2GRAY), mask)
    real_path = next((HERE/'labels').glob('20261116_131312_nr1r23xe_*/annotations.json'))
    real = json.loads(real_path.read_text())
    (directory/'real_replay').mkdir()
    rows = []
    for index, item in enumerate(real['manifest']):
        path = Path(real['source'])/item['file']
        if digest(path) != item['sha256']:
            raise ValueError('真实原图已变化')
        image = cv2.imread(str(path))
        kp, des = sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
        pairs = [] if des is None else cv2.BFMatcher().knnMatch(dr, des, k=2)
        good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .7*pair[1].distance]
        H, inside = cv2.findHomography(np.float32([kr[m.queryIdx].pt for m in good]),
                                      np.float32([kp[m.trainIdx].pt for m in good]), cv2.RANSAC, 2.5) if len(good) >= 12 else (None, None)
        count = 0 if inside is None else int(inside.sum())
        row = dict(image=str(path), registration_inliers=count, accepted=False, gauges={})
        drawn = dict(gauges={k:dict(center_px=None, tip_px=None, value=None) for k in KEYS})
        if valid_registration(H, image.shape) and count >= 12 and count/len(good) >= .35:
            try:
                inverse = np.linalg.inv(H)
                warped = cv2.warpPerspective(image, inverse, (reference_image.shape[1], reference_image.shape[0]))
                for key in KEYS:
                    result = scan(warped, reference['gauges'][key], settings[key]['side_degrees'])
                    rule = settings[key]
                    result['accepted'] = bool(result['score'] >= rule['min_score'] and result['support'] >= rule['min_support'] and result['separated_peak_ratio'] >= rule['min_peak_ratio'])
                    target = real['images'][item['file']]['gauges'][key]
                    result['human_value'] = target['value']
                    result['numeric_error'] = result['value']-target['value'] if result['accepted'] and target['value'] is not None else None
                    if result['accepted']:
                        segment = cv2.perspectiveTransform(np.float32([[reference['gauges'][key]['center_px'], result['tip_px']]]), H)[0]
                        human_line = np.asarray(target['tip_px'])-np.asarray(target['center_px'])
                        automatic_line = segment[1]-segment[0]
                        result['human_angle_error_deg'] = angular_error(
                            math.degrees(math.atan2(human_line[1], human_line[0])),
                            math.degrees(math.atan2(automatic_line[1], automatic_line[0])))
                        drawn['gauges'][key] = dict(center_px=segment[0].tolist(), tip_px=segment[1].tolist(), value=round(result['value'], 1))
                    else:
                        result['value'] = None
                    row['gauges'][key] = result
                row['accepted'] = all(r['accepted'] for r in row['gauges'].values())
            except np.linalg.LinAlgError:
                row['reason'] = 'singular homography'
        else:
            row['reason'] = 'insufficient registration'
        canvas=Image.fromarray(cv2.cvtColor(image,cv2.COLOR_BGR2RGB));draw=ImageDraw.Draw(canvas)
        draw.rectangle((0,0,640,30),fill=(20,20,20));draw.text((6,2),'自动指针候选 / 开发回放 / 数值未验收',font=text_font(17),fill='white')
        for key in KEYS:
            g=drawn['gauges'][key]
            if g['tip_px'] is not None:
                draw.line([tuple(g['center_px']),tuple(g['tip_px'])],fill=GAUGES[key][4],width=2)
        cv2.imwrite(str(directory/'real_replay'/('%02d.png'%(index+1))),cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR))
        rows.append(row)
    report = dict(scope='development_replay_existing_15_manual_images_not_independent_test', total=len(rows),
                  both_accepted=sum(r['accepted'] for r in rows), results=rows)
    report['numeric_scale_reviewed'] = model['numeric_scale_reviewed']
    report['by_gauge'] = {}
    for key in KEYS:
        accepted = [row['gauges'][key] for row in rows if row['gauges'].get(key, {}).get('accepted')]
        numeric = [abs(r['numeric_error']) for r in accepted if r['numeric_error'] is not None]
        angular = [r['human_angle_error_deg'] for r in accepted]
        report['by_gauge'][key] = dict(accepted=len(accepted), rejected=len(rows)-len(accepted),
            approximate_numeric_mae=float(np.mean(numeric)) if numeric else None,
            approximate_numeric_max_error=max(numeric) if numeric else None,
            needle_angle_mae_deg=float(np.mean(angular)) if angular else None,
            needle_angle_max_error_deg=max(angular) if angular else None)
    atomic_json(directory/'real_replay/results.json', report)
    atomic_json(HERE/'latest_reader.json', dict(model=str(directory), status=model['status'], independent_evaluation=False))
    print('真实开发图两表均得到候选：%d/%d；不是独立正确率。'%(report['both_accepted'], len(rows)), flush=True)
    print('模型：'+str(directory), flush=True)


if __name__ == '__main__':
    fit()
