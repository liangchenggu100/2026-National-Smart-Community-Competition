# -*- coding: utf-8 -*-
"""离线仿真：模拟全向底盘（指令延迟 + 一阶响应 + 定位噪声）跑路线。

运行：python3 src/competition/test/test_omni_core.py [路线文件 ...]
"""
from __future__ import division, print_function

import math
import os
import random
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
import omni_core as core  # noqa: E402

WS = os.path.abspath(os.path.join(HERE, '..', '..', '..'))


class SimRobot(object):
    """按 2026-11-11 实车记录拟合的底盘模型：
    - 行驶中指令约 0.40s 生效、响应时间常数 0.08s
    - 从静止起步要"攒劲"：指令越小等得越久（像底盘内部 PID 积分）。
      满速指令（0.25m/s / 0.8rad/s）约多等 0.8s，0.47rad/s 约多等 1.4s；起步期间的指令丢失
    - 死区：平移指令 <0.07m/s、原地转 <0.35rad/s 时不动
    - 直行时的车头修正：约 1.0s 后才生效（steer_delay），生效约 57%（steer_efficiency）
      （11-11 18:08 实车 3.2m 直线上测得；原地转不受影响）
    - 起步瞬间车头随机偏转（轮子起步不同步），约 ±5°"""

    def __init__(self, x, y, yaw, delay=0.40, tau=0.08, start_delay=0.80, noise=0.0015, seed=1,
                 dead_linear=0.07, dead_angular=0.35, steer_efficiency=0.57, start_kick_deg=5.0,
                 steer_delay=1.0):
        self.x, self.y, self.yaw = x, y, yaw
        self.v = [0.0, 0.0, 0.0]
        self.queue = []
        self.delay_steps = int(round(delay / 0.05))
        self.tau, self.noise, self.start_delay = tau, noise, start_delay
        self.dead_linear, self.dead_angular = dead_linear, dead_angular
        self.steer_efficiency, self.start_kick = steer_efficiency, math.radians(start_kick_deg)
        self.steer_queue = [0.0] * max(0, int(round((steer_delay - delay) / 0.05)))
        self.waiting, self.kick, self.kick_time = 0.0, 0.0, 0.0
        self.rng = random.Random(seed)

    def pose(self):
        n = self.noise
        return (self.x + self.rng.gauss(0, n), self.y + self.rng.gauss(0, n),
                self.yaw + self.rng.gauss(0, n))

    def step(self, command, dt):
        self.queue.append(command)
        vx, vy, wz = self.queue.pop(0) if len(self.queue) > self.delay_steps else (0.0, 0.0, 0.0)
        linear = math.hypot(vx, vy)
        if linear >= self.dead_linear:
            self.steer_queue.append(wz * self.steer_efficiency)   # 行驶中转向：额外滞后 + 打折
            wz = self.steer_queue.pop(0) if self.steer_queue else wz * self.steer_efficiency
        elif abs(wz) >= self.dead_angular:
            vx = vy = 0.0                         # 原地转
        else:
            vx = vy = wz = 0.0                    # 死区：整车不动
        still = max(abs(v) for v in self.v) < 0.005
        if still and (vx or vy or wz):
            effort = max(linear / 0.25, abs(wz) / (0.8 * (self.steer_efficiency if linear else 1.0)))
            self.waiting += dt * effort
            if self.waiting < self.start_delay:
                vx = vy = wz = 0.0
            elif linear >= self.dead_linear:      # 起步瞬间车头随机偏
                self.kick = self.rng.uniform(-1, 1) * self.start_kick / 0.4
                self.kick_time = 0.4
        elif not still or not (vx or vy or wz):
            self.waiting = max(0.0, self.waiting - dt) if still else 0.0
        if self.kick_time > 0:
            wz += self.kick
            self.kick_time -= dt
        a = dt / (self.tau + dt)
        self.v = [v + a * (c - v) for v, c in zip(self.v, (vx, vy, wz))]
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.x += (c * self.v[0] - s * self.v[1]) * dt
        self.y += (s * self.v[0] + c * self.v[1]) * dt
        self.yaw = core.wrap(self.yaw + self.v[2] * dt)


def segment_distance(px, py, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    length2 = dx * dx + dy * dy
    t = 0.0 if length2 == 0 else core.clamp(((px - ax) * dx + (py - ay) * dy) / length2, 0, 1)
    return math.hypot(px - ax - t * dx, py - ay - t * dy)


def run_route(points, params, seed=1, start_offset=(0.02, -0.015, 0.03), **model):
    robot = SimRobot(points[0].x + start_offset[0], points[0].y + start_offset[1],
                     (points[0].yaw or 0.0) + start_offset[2], seed=seed, **model)
    polyline = [(p.x, p.y) for p in points]
    total_time, max_cross, max_cmd, max_vy = 0.0, 0.0, 0.0, 0.0
    finals = []
    for leg in core.split_legs(points):
        pose = robot.pose()
        tracker = core.RouteTracker(pose[:2], leg[1:], params, start_yaw=pose[2])
        t = 0.0
        while True:
            vx, vy, wz, done = tracker.step(robot.pose(), 0.05)
            max_vy = max(max_vy, abs(vy))
            max_cmd = max(max_cmd, math.hypot(vx, vy))
            if done:
                break
            robot.step((vx, vy, wz), 0.05)
            t += 0.05
            cross = min(segment_distance(robot.x, robot.y, polyline[i], polyline[i + 1])
                        for i in range(len(polyline) - 1))
            max_cross = max(max_cross, cross)
            assert t < 120, '段超时，没有到达：%r' % leg[-1]
        total_time += t
        end = leg[-1]
        yaw_error = 0.0 if tracker.final_yaw is None else core.wrap(tracker.final_yaw - robot.yaw)
        finals.append((math.hypot(end.x - robot.x, end.y - robot.y), abs(math.degrees(yaw_error))))
    length = sum(math.hypot(points[i + 1].x - points[i].x, points[i + 1].y - points[i].y)
                 for i in range(len(points) - 1))
    return {'time': total_time, 'length': length, 'max_cross': max_cross,
            'max_cmd': max_cmd, 'finals': finals, 'max_vy': max_vy}


def square_route():
    """1.5m 方形 + 中途停车点，车头始终朝前（不转身）。"""
    W = core.Waypoint
    return [W(0, 0, 0.0), W(1.5, 0, None), W(1.5, 1.5, None, True, 'stop_a'),
            W(0, 1.5, None), W(0, 0.3, math.radians(90), True, 'end')]


def check(name, result, max_cross=0.06, final_xy=0.055, final_yaw=6.5):
    print('%-28s 长度 %.2fm  用时 %5.1fs  偏离线段 %.1fcm  最大横移指令 %.3f' % (
        name, result['length'], result['time'], result['max_cross'] * 100, result['max_vy']))
    for i, (xy, yaw) in enumerate(result['finals']):
        print('    停车点 %d：位置误差 %.1fcm，朝向误差 %.1f°' % (i + 1, xy * 100, yaw))
        assert xy < final_xy, '停车位置误差过大'
        assert yaw < final_yaw, '停车朝向误差过大'
    assert result['max_cross'] < max_cross, '偏离线段过大'
    assert result['max_vy'] == 0.0, 'A 方案不应发横移指令'


def test_save_load_roundtrip():
    points = square_route()
    path = os.path.join(tempfile.mkdtemp(), 'r.yaml')
    core.save_route(path, points, 'test')
    loaded = core.load_route(path)
    assert len(loaded) == len(points)
    for a, b in zip(points, loaded):
        assert abs(a.x - b.x) < 1e-3 and abs(a.y - b.y) < 1e-3 and a.stop == b.stop and a.tag == b.tag
        assert (a.yaw is None) == (b.yaw is None)
    print('YAML 保存/读取一致')


def test_long_route_segment_guard():
    """发现缺折点长跨段；精确坐标的实地复核可放行，改点后复核自动失效。"""
    import yaml
    bad_path = os.path.join(WS, 'src', 'competition', 'routes',
                            'route_2_reteach_full_20261119_tasks.yaml')
    bad = core.inspect_long_route_segments(bad_path)
    old_hop = [item for item in bad if item['from_id'] == 25 and item['to_id'] == 26]
    assert len(old_hop) == 1 and not old_hop[0]['reviewed']
    assert abs(old_hop[0]['distance_m'] - 2.843) < 0.002

    route = {'points': [
        {'logical_id': 25, 'x': 0.4637, 'y': 1.2136},
        {'logical_id': 26, 'x': 3.1779, 'y': 0.3668}],
        'reviewed_long_segments': [{
            'from_id': 25, 'to_id': 26,
            'from_xy': [0.4637, 1.2136], 'to_xy': [3.1779, 0.3668],
            'evidence': '人工核对的固定长直通道'}]}
    path = os.path.join(tempfile.mkdtemp(prefix='route_geometry_guard_'), 'route.yaml')
    with open(path, 'w') as stream:
        yaml.safe_dump(route, stream, allow_unicode=True)
    reviewed = core.inspect_long_route_segments(path)
    assert len(reviewed) == 1 and reviewed[0]['reviewed']

    route['points'][1]['x'] += 0.02
    with open(path, 'w') as stream:
        yaml.safe_dump(route, stream, allow_unicode=True)
    stale = core.inspect_long_route_segments(path)
    assert len(stale) == 1 and not stale[0]['reviewed'], '改过坐标后必须重新核验长段'

    active = os.path.join(WS, 'src', 'competition', 'routes',
                          'route_1_reteach_20261120_tasks.yaml')
    assert not [item for item in core.inspect_long_route_segments(active) if not item['reviewed']]
    print('路线长跨段保护通过：旧2.843m缺折点被拦，当前已实测长直道按端点证据放行')


def reverse_route():
    """直行 1.2m → 左转 → 1m → 掉头倒车 0.6m 停车，车头朝 +x（模拟车尾靠墙泊车）。"""
    W = core.Waypoint
    return [W(0, 0, 0.0), W(1.2, 0, None), W(1.2, 1.0, None),
            W(0.6, 1.0, math.radians(0), True, 'park', reverse=True)]


def test_blocking():
    fp = core.FOOTPRINT
    assert core.blocking_point([(0.30, 0.0)], 0.25, 0.0) is not None      # 正前方 8cm
    assert core.blocking_point([(0.30, 0.0)], -0.25, 0.0) is None         # 倒车不管前方
    assert core.blocking_point([(0.0, 0.17)], 0.25, 0.0) is None          # 左侧贴边 3cm 不挡直行
    assert core.blocking_point([(0.0, 0.20)], 0.0, 0.2) is not None       # 向左横移会碰
    assert core.blocking_point([(0.10, 0.0)], 0.25, 0.0) is None          # 车身内部点忽略
    assert core.blocking_point([(-0.22, 0.0)], -0.15, 0.0) is not None    # 倒车：车尾后 9cm 会挡
    assert core.blocking_point([(-0.36, 0.0)], -0.12, 0.0) is None        # 倒车：车尾后 23cm 不挡
    # 11-11 实车：车前沿离墙 19cm、到拐点还剩 9cm 时被拦死。限定检查距离后不应再挡
    assert core.blocking_point([(0.41, 0.0)], 0.25, 0.0) is not None
    assert core.blocking_point([(0.41, 0.0)], 0.25, 0.0, limit=0.09 + 0.03) is None
    assert core.blocking_point([(0.30, 0.0)], 0.25, 0.0, limit=0.12) is not None   # 真挡在停点前面的仍要拦
    assert core.blocking_point([(0.60, 0.0)], 0.25, 0.0) is None          # 远处不挡
    print('障碍扫掠检查通过（轮廓 %r）' % (fp,))


def test_drive_restart_and_low_speed_steer():
    """17:32实车：转向后moving仍为True，可使前进指令掉到0.015m/s。"""
    p = core.DriveParams(max_speed=0.42, rotate_speed=1.25, slow_speed=0.35,
                         drive_wz_per_v=0.17 / 0.35, drive_wz_offset=0.0, steer_predict_motion=True)
    tracker = core.RouteTracker((0, 0), [core.Waypoint(2, 0, stop=True)], p)
    tracker.phase = 'drive'
    tracker.moving = True             # 转弯漂移/观测窗口残留，不代表已正常前进
    vx, vy, wz, done = tracker._drive((0, 0.05, 0.1), 0.05)
    assert abs(vx - p.approach_speed) < 1e-9, '转完后的前进指令不应进入起步死区'
    assert abs(wz) <= p.drive_wz_per_v * abs(vx) + 1e-9
    assert vy == 0 and not done

    tracker.v = p.max_speed
    vx, _, wz, _ = tracker._drive((0, 0.06, 0), 0.05)
    assert abs(vx - 0.35) < 1e-9, '偏行时使用地面测得的候选工作速度'
    assert abs(wz) <= 0.17 + 1e-9

    # 停点前照常减速；旧的较大wz即使受变化率限制，也不能越过当前速度的上限。
    tracker.v, tracker.wz = 0.42, 0.25
    vx, vy, wz, _ = tracker._drive((1.999, 0.03, 0.3), 0.01)
    assert p.approach_speed <= vx < 0.14, '提高偏行速度不能取消停车前减速'
    assert abs(wz) <= p.drive_wz_per_v * vx + 1e-9, '降速后不能残留较大的纠偏角速度'
    assert vy == 0

    tracker.steer_history.append((0.05, 0.2))
    tracker.history.append((0.05, 0, 0, 1.25))
    tracker.after_rotate = 'drive'
    tracker._finish_rotation()
    assert not tracker.steer_history and not tracker.history, '新线段不能继承上一段待生效的纠偏'
    assert tracker.phase == 'drive'
    print('转弯后起步、低速转向限幅和停车减速检查通过')


def test_earlier_cross_limit_slows_only_above_threshold():
    for threshold, offset, speed in ((0.02, 0.019, 0.42), (0.02, 0.02, 0.42),
                                     (0.02, 0.03, 0.35), (0.04, 0.03, 0.42)):
        params = core.DriveParams(max_speed=0.42, slow_speed=0.35, slow_cross=threshold,
                                  drive_wz_per_v=0.17 / 0.35, drive_wz_offset=0, steer_predict_motion=True)
        tracker = core.RouteTracker((0, 0), [core.Waypoint(3, 0, stop=True)], params)
        tracker.phase, tracker.moving, tracker.v = 'drive', True, 0.42
        vx, vy, wz, done = tracker._drive((0.5, offset, 0), 0.05)
        assert abs(vx - speed) < 1e-9
        assert vy == 0 and not done and -params.drive_wz_per_v * vx - 1e-9 <= wz < 0


def test_low_speed_steer_recovers_injected_offset():
    """先走直，再模拟向左右各偏6cm，必须回线；不能靠固定U/O平均值假装纠偏。"""
    for side in (-1, 1):
        p = core.DriveParams(max_speed=0.42, rotate_speed=1.25, slow_speed=0.35,
                             drive_wz_per_v=0.17 / 0.35, drive_wz_offset=0.0, steer_predict_motion=True)
        robot = SimRobot(0, 0, 0, noise=0, start_kick_deg=0)
        tracker = core.RouteTracker((0, 0), [core.Waypoint(4, 0, stop=True)], p, start_yaw=0)
        injected, first_correction = False, None
        for tick in range(1200):
            if not injected and robot.x >= 1.0:
                robot.y += side * 0.06
                injected = True
            vx, vy, wz, done = tracker.step(robot.pose(), 0.05)
            assert vy == 0
            if tracker.phase == 'drive' and abs(vx) > 0:
                assert abs(vx) >= p.approach_speed - 1e-9
                assert abs(wz) <= p.drive_wz_per_v * abs(vx) + 1e-9
            if not injected:
                assert wz == 0, '无偏差时不应主动左右轮换'
            elif first_correction is None and abs(wz) > 1e-4:
                first_correction = wz
            if done:
                break
            robot.step((vx, vy, wz), 0.05)
        else:
            raise AssertionError('注入偏差后没有完成路线')
        assert injected and first_correction is not None and first_correction * side < 0
        assert abs(robot.y) < 0.02, '必须实际回到中线附近'
        assert math.hypot(robot.x - 4, robot.y) < 0.055
    print('左右各6cm偏差恢复通过；无偏差时不发左右交替指令')


def main():
    test_save_load_roundtrip()
    test_long_route_segment_guard()
    test_blocking()
    test_drive_restart_and_low_speed_steer()
    test_earlier_cross_limit_slows_only_above_threshold()
    test_low_speed_steer_recovers_injected_offset()
    check('方形路线 v=0.25', run_route(square_route(), core.DriveParams()))
    for seed in (1, 2):
        check('倒车入位 #%d' % seed, run_route(reverse_route(), core.DriveParams(), seed))
    files = sys.argv[1:] or [os.path.join(WS, 'other', 'routes', 'full_route.csv')]
    for path in files:
        points = core.load_route(path)
        for seed in (1, 2, 3, 4):
            check('%s 实测拟合 #%d' % (os.path.basename(path), seed),
                  run_route(points, core.DriveParams(), seed))
    # 固定11-12已验证的5点前段；用户重教实车路线不能改变算法回归输入。
    # 新教路线的性能与角度验证另行评估，不能把这里的通过当成新路线实车验收。
    route_1 = os.path.join(HERE, 'fixtures', 'cruise_five_points.yaml')
    if os.path.exists(route_1):
        for seed in (1, 2):
            check('route_1 实测拟合 #%d' % seed, run_route(core.load_route(route_1), core.DriveParams(), seed))
        for seed in (1, 2, 3, 4):
            params = core.DriveParams(max_speed=0.42, rotate_speed=1.25, slow_speed=0.35,
                                      drive_wz_per_v=0.17 / 0.35, drive_wz_offset=0.0,
                                      steer_predict_motion=True, settle_turns=True)
            check('route_1 低速纠偏试跑 #%d' % seed,
                  run_route(core.load_route(route_1), params, seed))
    for path in files:
        points = core.load_route(path)
        # 底盘特性与实测不同时：允许更大误差，但必须跑完、不压线（车道单侧余量 15cm）
        for name, model in (('滞后0.25', dict(delay=0.25)), ('滞后0.6', dict(delay=0.6)),
                            # 11-11 18:08 实测直行转向生效约 57%、滞后约 1.0s；按实测值上下各留余量
                            ('起步更难/转向30%/滞后1.3', dict(start_delay=1.2, dead_linear=0.09, dead_angular=0.45,
                                                          steer_efficiency=0.30, steer_delay=1.3)),
                            ('更灵/转向80%/滞后0.7', dict(start_delay=0.3, dead_linear=0.04, dead_angular=0.2,
                                                      steer_efficiency=0.8, steer_delay=0.7))):
            for seed in (1, 2):
                check('%s %s #%d' % (os.path.basename(path), name, seed),
                      run_route(points, core.DriveParams(), seed, **model), max_cross=0.07, final_yaw=9.0)
    print('全部通过')


if __name__ == '__main__':
    main()
