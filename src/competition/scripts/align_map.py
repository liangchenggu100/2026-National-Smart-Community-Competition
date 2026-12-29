#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""新建的地图对齐到旧地图坐标系，让旧路线点（route_1 / route_2）直接沿用，不用重新打点。

    bash src/competition/run.sh align-map [新地图map.yaml] [--reference 旧地图map.yaml] [--apply]

默认：新地图 = latest.json 当前指向的（刚 save-map 保存的那张），旧地图 = 保存前 latest 指向的那张
（从 save-map 备份记录里读）。不加 --apply 只出报告和对比图，不改任何东西；加 --apply 才写出对齐后的
新地图目录并把 latest.json 指过去（先备份旧 latest.json）。

原理：两张图的墙（占用格）点云做多起点 ICP，求新图→旧图的刚体变换；把新图重采样到旧图坐标系。
报告：对齐前后墙对墙距离、路线点/路线段在新图上离墙最近距离、被物料挡住的路线点。
"""
import argparse
import datetime
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial import cKDTree

WS = Path(__file__).resolve().parents[3]
MAPS = WS / 'other' / 'maps'
ROUTES = WS / 'src' / 'competition' / 'routes'
sys.path.insert(0, str(Path(__file__).resolve().parent))
from route_paths import ROUTE_1, ROUTE_2  # noqa: E402
DEFAULT_ROUTES = [os.path.basename(ROUTE_1), os.path.basename(ROUTE_2)]
CAR_HALF_WIDTH = 0.16     # 车身半宽 m（y∈[-0.16,0.14]）


def load_map(path):
    path = Path(path)
    meta = yaml.safe_load(path.read_text())
    image_path = Path(meta['image'])
    if not image_path.is_absolute():
        image_path = path.parent / image_path
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError('读不到地图图片 %s' % image_path)
    return meta, image


def occupied_points(meta, image):
    """占用格中心的世界坐标（地图图片第0行是最大y）。"""
    rows, cols = np.nonzero(image < 50)
    res = float(meta['resolution'])
    ox, oy = meta['origin'][:2]
    xs = ox + (cols + 0.5) * res
    ys = oy + (image.shape[0] - rows - 0.5) * res
    return np.c_[xs, ys]


def transform(points, theta, tx, ty):
    c, s = math.cos(theta), math.sin(theta)
    return points.dot(np.array([[c, s], [-s, c]])) + [tx, ty]


def icp(source, tree, target, theta, tx, ty, iterations=60, gate=0.30):
    for _ in range(iterations):
        moved = transform(source, theta, tx, ty)
        dist, index = tree.query(moved)
        keep = dist < gate
        if keep.sum() < 50:
            return None
        p, q = moved[keep], target[index[keep]]
        pm, qm = p.mean(0), q.mean(0)
        h = (p - pm).T.dot(q - qm)
        dtheta = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
        c, s = math.cos(dtheta), math.sin(dtheta)
        rot = np.array([[c, s], [-s, c]])
        shift = qm - pm.dot(rot)
        theta += dtheta
        # 组合：new = R(d)·(R(θ)p + t) + shift
        tx, ty = (np.array([tx, ty]).dot(rot) + shift).tolist()
        gate = max(0.06, gate * 0.9)
        if abs(dtheta) < 1e-6 and np.hypot(*shift) < 1e-5:
            break
    dist, _ = tree.query(transform(source, theta, tx, ty))
    return theta, tx, ty, float(np.median(dist)), float(np.mean(dist < 0.04))


def align(new_pts, ref_pts):
    tree = cKDTree(ref_pts)
    best = None
    sample = new_pts[np.random.RandomState(0).permutation(len(new_pts))[:3000]]
    for deg in range(-180, 180, 15):
        for dx in (-0.6, -0.3, 0.0, 0.3, 0.6):
            for dy in (-0.6, -0.3, 0.0, 0.3, 0.6):
                r = icp(sample, tree, ref_pts, math.radians(deg), dx, dy, iterations=25)
                if r and (best is None or r[4] > best[4] or (r[4] == best[4] and r[3] < best[3])):
                    best = r
    if best is None:
        raise ValueError('两张图墙体对不上，确认是同一个场地')
    return icp(new_pts, tree, ref_pts, best[0], best[1], best[2], iterations=80, gate=0.10)


def resample(new_meta, new_image, ref_meta, ref_image, theta, tx, ty):
    """把新图按变换画到旧图同分辨率、同原点的网格上（尺寸取能装下两张图的范围）。"""
    res = float(ref_meta['resolution'])
    ox, oy = ref_meta['origin'][:2]
    h, w = ref_image.shape
    # 输出网格像素 (u,v) -> 世界(旧) -> 世界(新) -> 新图像素
    c, s = math.cos(theta), math.sin(theta)
    nres = float(new_meta['resolution'])
    nox, noy = new_meta['origin'][:2]
    nh = new_image.shape[0]
    vs, us = np.mgrid[0:h, 0:w].astype(np.float32)
    wx = ox + (us + 0.5) * res
    wy = oy + (h - vs - 0.5) * res
    px, py = wx - tx, wy - ty                         # 逆变换：p_new = R(-θ)(p_old - t)
    nx = c * px + s * py
    ny = -s * px + c * py
    mapx = ((nx - nox) / nres - 0.5).astype(np.float32)
    mapy = (nh - (ny - noy) / nres - 0.5).astype(np.float32)
    out = cv2.remap(new_image, mapx, mapy, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=205)
    lost = int((new_image < 50).sum()) - int((out < 50).sum())
    return out, lost


def route_check(image, meta, route_path):
    """路线点和路线段在新图上的离墙距离。"""
    res = float(meta['resolution'])
    ox, oy = meta['origin'][:2]
    h = image.shape[0]
    free = (image > 250).astype(np.uint8)
    dist = cv2.distanceTransform((image >= 50).astype(np.uint8), cv2.DIST_L2, 5) * res
    data = yaml.safe_load(Path(route_path).read_text())
    points = data['points']

    def clearance(x, y):
        col = int((x - ox) / res)
        row = int(h - (y - oy) / res)
        if not (0 <= row < h and 0 <= col < image.shape[1]):
            return -1.0
        return float(dist[row, col])

    report, segments = [], []
    for p in points:
        report.append((p['logical_id'], p.get('tag') or '', round(clearance(p['x'], p['y']), 3)))
    for a, b in zip(points, points[1:]):
        length = math.hypot(b['x'] - a['x'], b['y'] - a['y'])
        steps = max(2, int(length / 0.02))
        worst = min(clearance(a['x'] + (b['x'] - a['x']) * t / steps, a['y'] + (b['y'] - a['y']) * t / steps)
                    for t in range(steps + 1))
        segments.append((a['logical_id'], b['logical_id'], round(worst, 3)))
    return report, segments


def overlay(ref_image, aligned, path):
    view = np.full(ref_image.shape + (3,), 255, np.uint8)
    view[ref_image < 50] = (255, 120, 0)      # 旧图墙：蓝
    view[aligned < 50] = (0, 0, 230)          # 新图墙：红
    view[(ref_image < 50) & (aligned < 50)] = (0, 0, 0)   # 重合：黑
    cv2.imwrite(str(path), view)


def previous_reference():
    """save-map 时备份的旧 latest.json 里记录的地图。"""
    latest = json.loads((MAPS / 'latest.json').read_text())
    backup = latest.get('previous_map_backup')
    if backup and os.path.exists(backup):
        import tarfile
        with tarfile.open(backup) as tar:
            for member in tar.getmembers():
                if member.name.endswith('latest.json'):
                    old = json.loads(tar.extractfile(member).read().decode('utf-8'))
                    return old.get('map_yaml')
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('new_map', nargs='?', help='新地图 map.yaml（默认 latest.json 当前地图）')
    parser.add_argument('--reference', help='旧地图 map.yaml（默认 save-map 之前的地图）')
    parser.add_argument('--routes', nargs='*', default=DEFAULT_ROUTES)
    parser.add_argument('--apply', action='store_true', help='写出对齐地图并切换 latest.json')
    parser.add_argument('--restore-reference', action='store_true',
                        help='放弃新图：latest.json 切回旧地图（--reference，默认11-15旧图）')
    args = parser.parse_args()
    latest = json.loads((MAPS / 'latest.json').read_text())
    if args.restore_reference:
        ref = Path(args.reference or latest.get('aligned_to') or previous_reference() or
                   MAPS / 'community_20261115_203958_JLBT9h' / 'map.yaml')
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        shutil.copy(str(MAPS / 'latest.json'), str(MAPS / ('latest_before_restore_%s.json' % stamp)))
        meta = yaml.safe_load(ref.read_text())
        latest.update(map_yaml=str(ref), map_image=meta['image'], start_pose_yaml=None,
                      pose_status='pending_localization')
        for key in ('aligned_from', 'aligned_to'):
            latest.pop(key, None)
        (MAPS / 'latest.json').write_text(json.dumps(latest, ensure_ascii=False, indent=2))
        print('已切回旧地图：%s（重启 base 生效）' % ref)
        return 0
    new_path = Path(args.new_map or latest['map_yaml'])
    ref_path = Path(args.reference or previous_reference() or '')
    if not ref_path.is_file():
        sys.exit('找不到旧地图，用 --reference 指定，例如 other/maps/community_20261115_203958_JLBT9h/map.yaml')
    if new_path.resolve() == ref_path.resolve():
        sys.exit('新旧地图是同一张：先 run.sh mapping 建新图并 save-map，或用参数指定新地图')
    print('新地图：%s\n旧地图：%s' % (new_path, ref_path))
    new_meta, new_image = load_map(new_path)
    ref_meta, ref_image = load_map(ref_path)
    new_pts, ref_pts = occupied_points(new_meta, new_image), occupied_points(ref_meta, ref_image)
    before = cKDTree(ref_pts).query(new_pts)[0]
    theta, tx, ty, median, within = align(new_pts, ref_pts)
    aligned, lost = resample(new_meta, new_image, ref_meta, ref_image, theta, tx, ty)
    print('对齐变换：旋转 %.2f°，平移 (%.3f, %.3f) m' % (math.degrees(theta), tx, ty))
    print('墙对墙距离中位数：对齐前 %.1fcm → 对齐后 %.1fcm；4cm内的墙占 %.0f%%（≥85%%才算对上）' % (
        np.median(before) * 100, median * 100, within * 100))
    if lost:
        print('注意：新图有 %d 个墙格落在旧图范围外（被裁掉）' % lost)
    report_dir = Path(tempfile.mkdtemp(prefix='align_', dir='/tmp'))
    overlay(ref_image, aligned, report_dir / 'overlay.png')
    print('对比图（蓝=旧墙、红=新墙、黑=重合）：%s' % (report_dir / 'overlay.png'))
    worst_all = []
    for name in args.routes:
        route = ROUTES / name
        if not route.is_file():
            continue
        points, segments = route_check(aligned, ref_meta, route)
        # 起点/泊车点本来就贴墙（倒车入位），不报
        bad_points = [p for p in points[1:-1] if p[2] < CAR_HALF_WIDTH]
        bad_segments = [s for s in segments if s[2] < CAR_HALF_WIDTH * 0.6]
        print('\n路线 %s：%d 个点，离墙最近 %.0fcm' % (name, len(points), min(p[2] for p in points) * 100))
        for p in bad_points:
            print('   ⚠ 点%d %s 离墙/物料只有 %.0fcm（车半宽16cm），现场看一下是否要补教这个点' % (p[0], p[1], p[2] * 100))
        for s in bad_segments:
            print('   ⚠ 段 %d→%d 中途离障碍只有 %.0fcm，可能被新摆放的物料挡住' % s)
        worst_all += bad_points + bad_segments
    ok = within >= 0.85
    print('\n结论：%s' % ('墙体对齐良好，旧路线点可以沿用' if ok and not worst_all else
                          ('墙体对齐良好；上面 ⚠ 的点/段请现场确认' if ok else '墙体没对上，不建议沿用旧点，检查是否同一场地或重建图')))
    if not args.apply:
        print('（只检查未改动。确认后加 --apply 切换到对齐后的新图）')
        return 0
    if not ok:
        sys.exit('墙体对齐不足 85%，不切换。')
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = MAPS / ('%s_aligned' % new_path.parent.name)
    out_dir.mkdir(exist_ok=True)
    cv2.imwrite(str(out_dir / 'map.pgm'), aligned)
    out_meta = dict(ref_meta, image=str(out_dir / 'map.pgm'))
    (out_dir / 'map.yaml').write_text(yaml.safe_dump(out_meta, default_flow_style=None))
    shutil.copy(str(report_dir / 'overlay.png'), str(out_dir / 'alignment_overlay.png'))
    (out_dir / 'alignment.json').write_text(json.dumps({
        'raw_map_yaml': str(new_path), 'reference_map_yaml': str(ref_path), 'theta_deg': math.degrees(theta),
        'translation_m': [tx, ty], 'median_wall_distance_m': median, 'fraction_within_4cm': within,
        'aligned_at': stamp}, ensure_ascii=False, indent=2))
    shutil.copy(str(MAPS / 'latest.json'), str(MAPS / ('latest_before_align_%s.json' % stamp)))
    latest.update(map_yaml=str(out_dir / 'map.yaml'), map_image=str(out_dir / 'map.pgm'),
                  aligned_from=str(new_path), aligned_to=str(ref_path), start_pose_yaml=None,
                  pose_status='pending_localization')
    (MAPS / 'latest.json').write_text(json.dumps(latest, ensure_ascii=False, indent=2))
    print('已切换：latest.json → %s（旧 latest 备份 latest_before_align_%s.json）。重启 base 生效。' % (out_dir / 'map.yaml', stamp))
    return 0


if __name__ == '__main__':
    sys.exit(main())
