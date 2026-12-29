#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""原地转录包分析（离线，不连车）：run.sh rot-check <包.bag>

录包：静止5秒 → 只按a或d原地转约5圈 → 静止5秒。
用转前/转后静止时的两帧雷达互相匹配得到真实转角（不靠手动对齐），对比：
  里程计转角（陀螺仪比例误差）、AMCL 修正（停车后剩余定位误差）、转动时雷达与里程计的时间差。
"""
from __future__ import division, print_function

import math
import sys

import numpy as np


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def scan_points(msg, max_range=8.0):
    r = np.array(msg.ranges)
    a = msg.angle_min + np.arange(len(r)) * msg.angle_increment
    ok = np.isfinite(r) & (r > 0.15) & (r < max_range)
    return np.c_[r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])]


def normals(ref, k=6):
    """每个参考点用最近 k 个点拟合直线，得到法向（点到线 ICP 用）。"""
    dist2 = ((ref[:, None, :] - ref[None, :, :]) ** 2).sum(2)
    nearest = np.argsort(dist2, 1)[:, :k]
    out = np.zeros_like(ref)
    for i, idx in enumerate(nearest):
        q = ref[idx] - ref[idx].mean(0)
        w, v = np.linalg.eigh(q.T.dot(q))
        out[i] = v[:, 0]
    return out


def icp(ref, cur, theta, iterations=40, gate=0.12, ref_normals=None):
    """点到线 ICP。返回 (转角, tx, ty, 中位残差, 内点比例)：cur 逆时针转 theta 再平移后与 ref 对齐。"""
    if ref_normals is None:
        ref_normals = normals(ref)
    tx = ty = 0.0
    d = ok = None
    for _ in range(iterations):
        c, s = math.cos(theta), math.sin(theta)
        p = cur.dot(np.array([[c, s], [-s, c]])) + [tx, ty]
        dist2 = ((p[:, None, :] - ref[None, :, :]) ** 2).sum(2)
        idx = dist2.argmin(1)
        d = np.sqrt(dist2[np.arange(len(p)), idx])
        ok = d < gate
        if ok.sum() < 30:
            return None
        pp, qq, nn = p[ok], ref[idx[ok]], ref_normals[idx[ok]]
        # n·(p + dθ·(-py, px) + dt - q) = 0 线性最小二乘
        a = np.c_[nn[:, 0] * -pp[:, 1] + nn[:, 1] * pp[:, 0], nn[:, 0], nn[:, 1]]
        b = -((pp - qq) * nn).sum(1)
        step = np.linalg.lstsq(a, b, rcond=None)[0]
        theta += step[0]
        # 平移随转角增量一起更新：p' = R(dθ)(p) + dt，近似保持当前平移再加 dt
        c, s = math.cos(step[0]), math.sin(step[0])
        tx, ty = c * tx - s * ty + step[1], s * tx + c * ty + step[2]
        if abs(step[0]) < 1e-6 and abs(step[1]) + abs(step[2]) < 1e-6:
            break
    dist_line = abs(((p - ref[idx]) * ref_normals[idx]).sum(1))
    return theta, tx, ty, float(np.median(dist_line[ok])), float(ok.mean())


def match(ref, cur, guess=None):
    guesses = [guess] if guess is not None else list(np.radians(np.arange(-40, 41, 4)))
    best = None
    ref_normals = normals(ref)
    for g in guesses:
        r = icp(ref, cur, g, ref_normals=ref_normals)
        if r and (best is None or r[3] - 0.05 * r[4] < best[3] - 0.05 * best[4]):
            best = r
    return best


def analyze(path):
    import rosbag
    scans, imu, odom, map_odom = [], [], [], []
    for topic, msg, _ in rosbag.Bag(path).read_messages():
        if topic == '/scan':
            scans.append((msg.header.stamp.to_sec(), msg))
        elif topic == '/wit/imu':
            imu.append((msg.header.stamp.to_sec(), msg.angular_velocity.z))
        elif topic == '/tf':
            for tr in msg.transforms:
                if tr.child_frame_id.lstrip('/') == 'base_footprint':
                    odom.append((tr.header.stamp.to_sec(), yaw_of(tr.transform.rotation)))
                elif tr.child_frame_id.lstrip('/') == 'odom':
                    map_odom.append((tr.header.stamp.to_sec(), yaw_of(tr.transform.rotation)))
    if not (scans and imu and odom):
        print('包里缺 /scan、/wit/imu 或 /tf。')
        return 1
    imu = np.array(imu)
    moving = np.where(abs(imu[:, 1]) > 0.05)[0]
    t0, t1 = imu[moving[0], 0], imu[moving[-1], 0]
    before = [s for s in scans if s[0] < t0 - 0.5]
    after = [s for s in scans if s[0] > t1 + 0.5]
    if len(before) < 5 or len(after) < 5:
        print('转动前后静止时间不够（各需约 2 秒以上）。')
        return 1
    odom = np.array(odom)
    unwrapped = np.unwrap(odom[:, 1])

    def odom_at(t):
        return unwrapped[np.argmin(abs(odom[:, 0] - t))]

    ta, tb = before[-1][0], after[-1][0]
    odom_rotation = odom_at(tb) - odom_at(ta)
    ref = scan_points(before[-1][1])
    end = match(ref, scan_points(after[-1][1]))
    if end is None or end[3] > 0.03:
        print('转后雷达与转前对不上（残差过大），换个四周有固定墙的位置重测。')
        return 1
    turns = round((odom_rotation - end[0]) / (2 * math.pi))
    true_rotation = turns * 2 * math.pi + end[0]
    factor = true_rotation / odom_rotation
    key = '逆时针(a) ccw' if true_rotation > 0 else '顺时针(d) cw'
    print('方向 %s；真实转角 %.1f°（雷达首尾匹配，残差 %.1fmm）；里程计 %.1f°；差 %.1f°' % (
        key, math.degrees(true_rotation), end[3] * 1000, math.degrees(odom_rotation),
        math.degrees(true_rotation - odom_rotation)))
    print('  → 在当前系数基础上再乘 %.4f（|差|<2° 不必改）' % factor)
    if map_odom:
        mo = np.array(map_odom)

        def mo_at(t):
            return mo[np.argmin(abs(mo[:, 0] - t)), 1]
        amcl_rotation = odom_rotation + wrap(mo_at(tb) - mo_at(ta))
        print('  停车后定位（AMCL）剩余误差 %.1f°（目标 <2°）' % math.degrees(amcl_rotation - true_rotation))
    # 转动中：雷达位姿 - 里程计位姿 ≈ 比例误差×累计转角 + 时间差×角速度
    rows = []
    ref_normals = normals(ref)
    y_ref = odom_at(ta)
    for stamp, msg in scans[::3]:
        if not t0 + 2 < stamp < t1 - 2:
            continue
        j = np.argmin(abs(odom[:, 0] - stamp))
        lo, hi = max(j - 2, 0), min(j + 2, len(odom) - 1)
        wz = (unwrapped[hi] - unwrapped[lo]) / max(odom[hi, 0] - odom[lo, 0], 1e-3)
        yo = unwrapped[j] - y_ref
        r = icp(ref, scan_points(msg), wrap(yo), ref_normals=ref_normals)
        if r and r[3] < 0.02 and r[4] > 0.8:
            rows.append((yo, wz, wrap(r[0] - yo)))
    if len(rows) > 10:
        rows = np.array(rows)
        x = np.c_[rows[:, 0], rows[:, 1]]
        (scale_err, lag), _, _, _ = np.linalg.lstsq(x, rows[:, 2], rcond=None)
        print('  原始/scan 比里程计超前 %.3fs（%.2frad/s 时约 %.1f°；已修正时与 scan_delay.yaml 的值接近即正常）；'
              '转动中拟合比例误差 %.2f%%' % (lag, np.median(abs(rows[:, 1])),
                                     math.degrees(lag * np.median(abs(rows[:, 1]))), scale_err * 100))
    return 0


if __name__ == '__main__':
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(analyze(sys.argv[1]))
