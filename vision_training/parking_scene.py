#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fuse two saved parking views; never infer identity from vehicle class alone.

Detections stay in their original images, where the state model was trained.
Scene registration supplies a common image plane for one-to-one identity checks
and a review image. This is image registration, not a metric 3-D reconstruction.
"""
from collections import Counter

import cv2
import numpy as np

STATES = ('normal', 'fallen', 'uncertain')


def _project(points, matrix):
    points = np.asarray(points, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, np.asarray(matrix, np.float64)).reshape(-1, 2)


def _corners(box):
    x1, y1, x2, y2 = box
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def _box(points):
    points = np.asarray(points)
    return [float(points[:, 0].min()), float(points[:, 1].min()),
            float(points[:, 0].max()), float(points[:, 1].max())]


def _iou(a, b):
    intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(
        0., min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda v: max(0., v[2] - v[0]) * max(0., v[3] - v[1])
    union = area(a) + area(b) - intersection
    return intersection / union if union > 0 else 0.


def _inside(point, box):
    return box[0] <= point[0] <= box[2] and box[1] <= point[1] <= box[3]


def register(first, second):
    """Map second to first with reciprocal SIFT matches and verified RANSAC."""
    if first.shape == second.shape and np.array_equal(first, second):
        return {'status': 'confirmed', 'method': 'identical_pixels',
                'matrix': np.eye(3).tolist(), 'inliers': 0, 'matches': 0}, []
    sift = cv2.SIFT_create(nfeatures=2200)
    k1, d1 = sift.detectAndCompute(cv2.cvtColor(first, cv2.COLOR_BGR2GRAY), None)
    k2, d2 = sift.detectAndCompute(cv2.cvtColor(second, cv2.COLOR_BGR2GRAY), None)
    if d1 is None or d2 is None or len(d1) < 2 or len(d2) < 2:
        return {'status': 'unresolved', 'reason': '缺少共同场景特征'}, []
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def ratio(a, b):
        return {m.queryIdx: m.trainIdx for pair in matcher.knnMatch(a, b, k=2)
                if len(pair) == 2 for m, n in [pair] if m.distance < .72 * n.distance}

    forward, backward = ratio(d2, d1), ratio(d1, d2)
    indices = [(i, j) for i, j in forward.items() if backward.get(j) == i]
    links = [(k1[j].pt, k2[i].pt) for i, j in indices]
    audit = {'status': 'unresolved', 'method': 'reciprocal_sift_ransac', 'matches': len(links)}
    if len(links) < 12:
        return dict(audit, reason='两视角共同特征不足，不能确认重叠关系'), links
    p1 = np.float32([a for a, b in links])
    p2 = np.float32([b for a, b in links])
    matrix, mask = cv2.findHomography(p2, p1, cv2.RANSAC, 3.)
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        return dict(audit, reason='共同场景配准失败'), links
    inlier = mask.ravel().astype(bool)
    audit.update(inliers=int(inlier.sum()), inlier_ratio=round(float(inlier.mean()), 3))
    if inlier.sum() < 12 or inlier.mean() < .50:
        return dict(audit, reason='共同场景配准证据不足'), links
    for points, image in ((p1[inlier], first), (p2[inlier], second)):
        height, width = image.shape[:2]
        spread = np.ptp(points, axis=0)
        area = cv2.contourArea(cv2.convexHull(points)) / (width * height)
        if spread[0] < .20 * width or spread[1] < .12 * height or area < .025:
            return dict(audit, reason='配准特征集中在局部，不能代表停车区'), links
    height, width = second.shape[:2]
    corners = np.float32(_corners([0, 0, width, height]))
    denominators = np.c_[corners, np.ones(4)].dot(matrix[2])
    if not (np.all(denominators > 1e-4) or np.all(denominators < -1e-4)):
        return dict(audit, reason='场景投影越过无穷远'), links
    projected = _project(corners, matrix)
    area_ratio = cv2.contourArea(projected.astype(np.float32), oriented=True) / (width * height)
    bounds = _box(projected)
    if (not np.isfinite(projected).all() or not .20 <= area_ratio <= 5. or
            bounds[2] - bounds[0] > 3 * width or bounds[3] - bounds[1] > 3 * height or
            max(abs(v) for v in bounds) > 4 * max(first.shape[:2] + second.shape[:2])):
        return dict(audit, reason='场景投影形变过大'), links
    errors = np.linalg.norm(_project(p2[inlier], matrix) - p1[inlier], axis=1)
    audit.update(status='confirmed', matrix=matrix.tolist(),
                 median_error_px=round(float(np.median(errors)), 3))
    return audit, links


def _observation(view, index, detection):
    return dict(view=view, detection=index, bbox=list(detection['bbox']),
                label=detection['label'], confidence=float(detection.get('confidence', 0.)))


def _vehicle(observations):
    labels = {item['label'] for item in observations}
    # Two views disagreeing about state still describe one vehicle.
    label = next(iter(labels)) if len(labels) == 1 else 'uncertain'
    return {'label': label, 'confidence': max(v['confidence'] for v in observations),
            'observations': observations}


def fuse(first, objects_first, second, objects_second):
    """Return unique vehicles, identity evidence, and totals (None if unresolved)."""
    for objects in (objects_first, objects_second):
        if any(o.get('label') not in STATES for o in objects):
            raise ValueError('停车区只能合并normal/fallen/uncertain车辆')
    registration, links = register(first, second)
    result = {'status': 'unresolved', 'normal': None, 'fallen': None, 'uncertain': None,
              'registration': registration, 'pairs': [], 'vehicles': [],
              'observations': [_observation(view, i, obj)
                               for view, objects in enumerate((objects_first, objects_second))
                               for i, obj in enumerate(objects)],
              'input_counts': [len(objects_first), len(objects_second)],
              'method': 'two_view_registration_and_one_to_one_vehicle_identity'}
    if objects_first and objects_second and registration['status'] != 'confirmed':
        result['reason'] = registration['reason']
        return result
    matrix = np.asarray(registration.get('matrix', np.eye(3)), np.float64)
    candidates, doubtful = [], []
    for i, a in enumerate(objects_first):
        for j, b in enumerate(objects_second):
            warped = _box(_project(_corners(b['bbox']), matrix))
            overlap = _iou(a['bbox'], warped)
            local = [(p, q) for p, q in links if _inside(p, a['bbox']) and _inside(q, b['bbox'])]
            if overlap < .20:
                if len(local) >= 4:
                    doubtful.append({'first': i, 'second': j, 'projected_iou': round(overlap, 3),
                                     'shared_vehicle_features': len(local),
                                     'reason': 'vehicle_features_conflict_with_scene_projection'})
                continue
            tolerance = max(5., .12 * np.hypot(a['bbox'][2] - a['bbox'][0],
                                               a['bbox'][3] - a['bbox'][1]))
            support = [(p, q) for p, q in local if
                       np.linalg.norm(_project([q], matrix)[0] - p) <= tolerance]
            identity_pixels = registration.get('method') == 'identical_pixels' and overlap >= .70
            spread_ok = False
            if len(support) >= 4:
                spread_ok = all(np.ptp(np.float32([pair[v] for pair in support]), axis=0)[0] >=
                                .10 * (obj['bbox'][2] - obj['bbox'][0]) and
                                np.ptp(np.float32([pair[v] for pair in support]), axis=0)[1] >=
                                .10 * (obj['bbox'][3] - obj['bbox'][1])
                                for v, obj in ((0, a), (1, b)))
            evidence = {'first': i, 'second': j, 'projected_iou': round(overlap, 3),
                        'shared_vehicle_features': len(support)}
            if overlap >= .35 and (identity_pixels or spread_ok):
                candidates.append(evidence)
            else:
                doubtful.append(evidence)
    # Do not greedily merge lookalike neighbours or treat a doubtful match as two.
    first_degree = Counter(p['first'] for p in candidates)
    second_degree = Counter(p['second'] for p in candidates)
    ambiguous = [p for p in candidates if first_degree[p['first']] != 1 or second_degree[p['second']] != 1]
    if ambiguous:
        result.update(reason='相邻车辆对应关系不唯一', ambiguous_pairs=ambiguous)
        return result
    paired_first = {p['first'] for p in candidates}
    paired_second = {p['second'] for p in candidates}
    unresolved = [p for p in doubtful if p['first'] not in paired_first or p['second'] not in paired_second]
    if unresolved:
        result.update(reason='重叠区域车辆缺少可靠的同车证据', ambiguous_pairs=unresolved)
        return result
    vehicles = [_vehicle([_observation(0, p['first'], objects_first[p['first']]),
                          _observation(1, p['second'], objects_second[p['second']])])
                for p in candidates]
    for view, objects, matched in ((0, objects_first, paired_first), (1, objects_second, paired_second)):
        vehicles.extend(_vehicle([_observation(view, i, obj)]) for i, obj in enumerate(objects) if i not in matched)
    for index, vehicle in enumerate(vehicles, 1):
        vehicle['id'] = 'V%d' % index
    counts = Counter(v['label'] for v in vehicles)
    result.update(status='confirmed', normal=counts['normal'], fallen=counts['fallen'],
                  uncertain=counts['uncertain'], vehicles=vehicles, pairs=candidates,
                  duplicates_removed=len(candidates),
                  identity_basis='one_empty_view' if not objects_first or not objects_second else 'geometry_and_vehicle_features')
    return result


def draw_scene(first, second, result):
    """One review canvas: registered scene when valid, plus both original views."""
    import sys
    from pathlib import Path
    scripts = str(Path(__file__).resolve().parents[1] / 'src/competition/scripts')
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    import vision_overlay
    labels = {'normal': '正常', 'fallen': '倒伏', 'uncertain': '状态待确认'}
    colors = {'normal': (0, 200, 0), 'fallen': (0, 80, 255), 'uncertain': (0, 190, 255)}
    views = [first.copy(), second.copy()]
    for vehicle in result['vehicles']:
        for obs in vehicle['observations']:
            vision_overlay.box(views[obs['view']], obs['bbox'], colors[vehicle['label']],
                               '%s %s' % (vehicle['id'], labels[vehicle['label']]))
    if result['status'] != 'confirmed':
        for obs in result['observations']:
            vision_overlay.box(views[obs['view']], obs['bbox'], colors[obs['label']],
                               '候选%d %s' % (obs['detection'] + 1, labels[obs['label']]))
    width = 960
    thumbnails = [cv2.resize(v, (width // 2, int(v.shape[0] * width / 2 / v.shape[1]))) for v in views]
    height = max(v.shape[0] for v in thumbnails)
    evidence = np.zeros((height, width, 3), np.uint8)
    for index, thumb in enumerate(thumbnails):
        evidence[:thumb.shape[0], index * width // 2:(index + 1) * width // 2] = thumb
    vision_overlay.text(evidence, '观察点1', (8, 6), (0, 255, 255), 22)
    vision_overlay.text(evidence, '观察点2', (width // 2 + 8, 6), (0, 255, 255), 22)
    registration = result['registration']
    if registration['status'] != 'confirmed':
        return evidence
    matrix = np.asarray(registration['matrix'], np.float64)
    bounds = np.vstack([np.float32(_corners([0, 0, first.shape[1], first.shape[0]])),
                        _project(_corners([0, 0, second.shape[1], second.shape[0]]), matrix)])
    lo = np.floor(bounds.min(axis=0)); hi = np.ceil(bounds.max(axis=0))
    scale = min(1., width / (hi[0] - lo[0]), 600. / (hi[1] - lo[1]))
    translation = np.array([[scale, 0, -lo[0] * scale], [0, scale, -lo[1] * scale], [0, 0, 1.]])
    size = (max(1, int(np.ceil((hi[0] - lo[0]) * scale))),
            max(1, int(np.ceil((hi[1] - lo[1]) * scale))))
    scene = cv2.warpPerspective(second, translation.dot(matrix), size)
    front = cv2.warpPerspective(first, translation, size)
    mask = cv2.warpPerspective(np.ones(first.shape[:2], np.uint8), translation, size) > 0
    scene[mask] = front[mask]
    scene_boxes = []
    for vehicle in result['vehicles']:
        obs = max(vehicle['observations'], key=lambda item: item['confidence'])
        transform = translation if obs['view'] == 0 else translation.dot(matrix)
        # Preserve the selected observation in the composite, including a car
        # visible in only the second view within the overlap region.
        source = first if obs['view'] == 0 else second
        patch_mask = np.zeros(source.shape[:2], np.uint8)
        x1, y1, x2, y2 = [int(round(v)) for v in obs['bbox']]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(source.shape[1], x2), min(source.shape[0], y2)
        patch_mask[y1:y2, x1:x2] = 1
        selected = cv2.warpPerspective(source, transform, size)
        visible = cv2.warpPerspective(patch_mask, transform, size) > 0
        scene[visible] = selected[visible]
        box = _box(_project(_corners(obs['bbox']), transform))
        scene_boxes.append((vehicle, box))
    for vehicle, box in scene_boxes:
        vision_overlay.box(scene, box, colors[vehicle['label']],
                           '%s %s' % (vehicle['id'], labels[vehicle['label']]))
    heading = np.zeros((scene.shape[0], width, 3), np.uint8)
    heading[:, :scene.shape[1]] = scene
    vision_overlay.text(heading, '停车区共同场景（同车同编号）', (8, 6), (0, 255, 255), 22)
    return np.vstack([heading, evidence])
