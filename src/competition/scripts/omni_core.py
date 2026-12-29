# -*- coding: utf-8 -*-
"""路线跟踪（A 方案）：纯计算部分，不依赖 ROS，Python 2/3 均可运行。

坐标约定：世界坐标 = map；车体坐标 = base_footprint（x 前、y 左）。
走法（2026-11-11 实车后定）：
  - 直线只用前进，偏离路线靠微调车头纠正，不使用横移（横移只有三个轮子出力，小速度不动）。
  - 拐角 >=20°：预测到点就切零 → 立刻原地转到下一段方向 → 预测转到位就立刻前进（不等停稳）。
    拐角不修正位置；朝向偏差 <8° 直接开走，由直行的车头修正消掉。<20° 不停车。
    独立cruise的settle_turns试跑覆盖转向结束动作：接近目标降转速、切零、停稳复核再前进。
  - 停车点（拍照/红绿灯/终点）：停稳；沿线差 >5cm 前后修正一次；转到该点朝向，差 >5° 补转一次。
  - 底盘起步要"攒劲"（指令越小等得越久），动起来后已发指令照常执行完：
    速度/转速始终用满，按"已发出未执行"的指令预测停点提前切零；预测误差每次停车后自动校准。
  - 车还没真正动起来时不发车头修正。
  - 倒车段（路点 reverse: true）：车头朝该段反方向，vx 为负，防撞检查自动看车尾方向。
"""
from __future__ import division, print_function

import collections
import csv
import math


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value, low, high):
    return max(low, min(high, value))


class AlignmentError(RuntimeError):
    """转后复核未通过：必须保持停车，由调用方保存失败原因。"""


class Waypoint(object):
    """路点。yaw=None 表示保持上一段的车头朝向。stop=True 表示在此停稳。"""

    def __init__(self, x, y, yaw=None, stop=False, tag='', info=None, reverse=None):
        self.x, self.y, self.yaw = float(x), float(y), yaw
        self.stop, self.tag = bool(stop), tag or ''
        self.info = dict(info or {})
        # reverse=True：倒车开到这个点（车头朝这一段的反方向）
        self.reverse = bool(self.info.get('reverse', False) if reverse is None else reverse)

    def to_dict(self):
        data = dict(self.info)
        data.update({'x': round(self.x, 4), 'y': round(self.y, 4),
                     'action': data.get('action', 'stop' if self.stop else 'pass')})
        if self.yaw is not None:
            data['yaw_deg'] = round(math.degrees(self.yaw), 2)
        if self.tag:
            data['tag'] = self.tag
        if self.reverse:
            data['reverse'] = True
        else:
            data.pop('reverse', None)
        return data

    def __repr__(self):
        yaw = 'keep' if self.yaw is None else '%.1f' % math.degrees(self.yaw)
        return 'Waypoint(%.3f, %.3f, yaw=%s, %s%s%s)' % (
            self.x, self.y, yaw, 'stop' if self.stop else 'pass',
            ', 倒车' if self.reverse else '', ', ' + self.tag if self.tag else '')


def _yaw_from_quaternion(z, w):
    return 2.0 * math.atan2(z, w)


def load_route(path, force_last_stop=True, min_points=2):
    """读取路线：本包的 YAML，或 RViz 路点编辑器保存的 CSV。

    YAML 格式：
        points:
          - {x: 0.08, y: -0.04, yaw_deg: 0}
          - {x: 1.04, y: -0.03, yaw_deg: 0, action: stop, tag: traffic_light_1}
    action 默认 pass（连续通过）；stop（或任何非 pass 的动作）会停稳。
    最后一个点总是停稳。
    """
    points = []
    if path.endswith('.csv'):
        with open(path) as stream:
            for row in csv.DictReader(stream):
                yaw = _yaw_from_quaternion(float(row['rot_z']), float(row['rot_w']))
                tag = (row.get('command') or '').strip()
                points.append(Waypoint(row['pose_x'], row['pose_y'], yaw, bool(tag), tag,
                                       {'action': 'stop' if tag else 'pass'}))
    else:
        import yaml
        with open(path) as stream:
            data = yaml.safe_load(stream) or {}
        for item in data.get('points', data if isinstance(data, list) else []):
            yaw = None
            if item.get('yaw_deg') is not None:
                yaw = math.radians(float(item['yaw_deg']))
            elif item.get('yaw') is not None:
                yaw = float(item['yaw'])
            action = item.get('action', 'pass')
            points.append(Waypoint(item['x'], item['y'], yaw, action != 'pass',
                                   item.get('tag', ''), item, bool(item.get('reverse', False))))
    if len(points) < min_points:
        raise ValueError('路线至少需要 %d 个点：%s' % (min_points, path))
    if force_last_stop and points:
        points[-1].stop = True
    return points


ROUTE_LONG_HOP_REVIEW_THRESHOLD_M = 1.8


def inspect_long_route_segments(path, threshold=ROUTE_LONG_HOP_REVIEW_THRESHOLD_M):
    """List unusually long waypoint hops unless that exact edge was field-reviewed.

    The cruise tracker follows straight segments between waypoints; it does not
    calculate a path around omitted corners. A reviewed edge is tied to both
    logical ids and endpoint coordinates so later reteaching/fix-point edits
    invalidate stale approval.
    """
    if threshold <= 0:
        raise ValueError('长段审核阈值必须为正数')
    reviews = []
    if path.endswith('.csv'):
        with open(path) as stream:
            items = list(csv.DictReader(stream))
    else:
        import yaml
        with open(path) as stream:
            data = yaml.safe_load(stream) or {}
        if isinstance(data, dict):
            items = data.get('points', [])
            reviews = data.get('reviewed_long_segments', []) or []
        else:
            items = data if isinstance(data, list) else []

    def same_id(a, b):
        try:
            return int(a) == int(b)
        except (TypeError, ValueError, OverflowError):
            return a == b

    def has_review(left, right, left_id, right_id):
        for item in reviews:
            if not isinstance(item, dict):
                continue
            if (not same_id(item.get('from_id'), left_id)
                    or not same_id(item.get('to_id'), right_id)
                    or not item.get('evidence')):
                continue
            try:
                from_xy, to_xy = item['from_xy'], item['to_xy']
                if len(from_xy) != 2 or len(to_xy) != 2:
                    continue
                if (math.hypot(float(left['x']) - float(from_xy[0]),
                               float(left['y']) - float(from_xy[1])) <= 0.001
                        and math.hypot(float(right['x']) - float(to_xy[0]),
                                       float(right['y']) - float(to_xy[1])) <= 0.001):
                    return True
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
        return False

    found = []
    for index, (left, right) in enumerate(zip(items, items[1:])):
        try:
            distance = math.hypot(float(right['x']) - float(left['x']),
                                  float(right['y']) - float(left['y']))
        except (KeyError, TypeError, ValueError, OverflowError):
            raise ValueError('路线第%d→%d点坐标无效' % (index, index + 1))
        if distance <= threshold:
            continue
        left_id = left.get('logical_id', index)
        right_id = right.get('logical_id', index + 1)
        found.append({'from_id': left_id, 'to_id': right_id,
                      'from_index': index, 'to_index': index + 1,
                      'from_tag': left.get('tag', ''), 'to_tag': right.get('tag', ''),
                      'from_xy': [float(left['x']), float(left['y'])],
                      'to_xy': [float(right['x']), float(right['y'])],
                      'distance_m': distance,
                      'reviewed': has_review(left, right, left_id, right_id)})
    return found


def save_route(path, points, name=''):
    import yaml
    data = {'name': name, 'points': [p.to_dict() for p in points]}
    lines = ['name: %s' % (name or 'route'), 'points:' if points else 'points: []']
    for point in points:
        items = ', '.join('%s: %s' % (k, yaml.safe_dump(v, default_flow_style=True,
                                                         allow_unicode=True).strip().rstrip('.').strip()
                                       if not isinstance(v, (int, float)) else repr(v))
                          for k, v in sorted(point.to_dict().items(), key=_key_order))
        lines.append('  - {%s}' % items)
    with open(path, 'w') as stream:
        stream.write('\n'.join(lines) + '\n')


def _key_order(item):
    order = ['x', 'y', 'yaw_deg', 'action', 'reverse', 'tag']
    return (order.index(item[0]) if item[0] in order else len(order), item[0])


def split_legs(points):
    """按停车点切成若干段，每段从上一个停车点（含）到下一个停车点（含）。"""
    legs, current = [], [points[0]]
    for point in points[1:]:
        current.append(point)
        if point.stop:
            legs.append(current)
            current = [point]
    return legs


class DriveParams(object):
    """A 方案参数：直线只用前进 + 微调车头，拐角原地转。数值依据 2026-11-11 实车记录。

    底盘特点（实车记录）：行驶中指令约 0.4s 后执行；从静止起步要"攒劲"，指令越小等得越久
    （0.8rad/s 约 1.2s、0.47rad/s 约 2s、0.06m/s 一直不动）；一旦动起来，已发出的指令会照常执行完。
    所以：速度/转速始终用满（不往死区里降），按"已发出未执行"的指令预测停点并提前切零，尽量一次到位。
    """

    def __init__(self, **kwargs):
        # 直线
        self.max_speed = 0.25          # m/s
        self.accel = 0.30              # m/s^2
        self.decel = 0.40              # m/s^2 规划减速（降到 approach_speed 为止）
        self.approach_speed = 0.12     # m/s 到点前的速度（实车死区约 0.07）
        self.pass_turn_deg = 20.0      # 小于这个角度的拐点不停车
        self.pass_speed = 0.15         # m/s 不停车拐点的过点速度
        # 直行时的车头修正（11-11 18:08 实车 3.2m 直线测得：修正指令约 1.0s 后才生效、生效约 57%。
        # 按旧参数（以为 0.4s / 20%）修得太晚太猛，车头摆动从 4° 长到 32°，周期约 7s）
        self.steer_delay = 1.0         # s 直行时车头修正的生效滞后（用于预测车头）
        self.steer_efficiency = 0.57   # 直行时车头修正的生效比例
        self.steer_predict_motion = False  # 试跑：同时预测转向生效前的行进，避免提速后只预测朝向
        self.heading_gain = 0.8        # rad/s 每 rad 车头误差
        self.cross_gain = 3.0          # 偏离线段 1m 对应的车头修正 atan(3·偏离)
        self.max_cross_angle = math.radians(10)
        self.heading_deadband = math.radians(1.0)
        self.max_drive_wz = 0.25       # rad/s
        self.drive_wz_per_v = 1.0      # |wz| <= 1.0·v + 0.03
        self.drive_wz_offset = 0.03    # rad/s；低速纠偏试跑设0，让角速度与线速度同比缩小
        self.slow_cross = 0.04         # m 横向偏离超过这个才降速（11-11 实车：按车头偏差降速会一直触发）
        self.slow_speed = 0.14         # m/s
        # 停车点（拍照、红绿灯、终点）
        self.stop_tolerance = 0.05     # m 沿线方向，超过才前后修正一次
        self.adjust_speed = 0.14       # m/s 修正速度上限；实际按 距离/latency 取，下限 0.08
        self.stop_yaw_tolerance = math.radians(6)     # 小于这个角度不转；转完超过才补转一次
        # 拐角：不修正位置；朝向偏差 <8° 直接开走，由直行的车头修正消掉
        self.corner_yaw_tolerance = math.radians(8)
        self.align_threshold = math.radians(8)
        # 11-14实车：普通拐角预测切零后仍差约15度就前进。试跑时停稳复核。
        self.settle_turns = False
        self.turn_yaw_tolerance = math.radians(3)
        self.turn_correction_limit = 2
        # 11-29 用户：补转2次后仍偏 3.0～3.7° 就停车（实车日志4次）丢掉整轮，影响太大。
        # 补转用完后只要残差 ≤8° 就接受并继续（下一段直行的车头控制会继续修正）；>8° 仍停车。
        self.turn_continue_tolerance = math.radians(8)
        # 原地转
        self.rotate_speed = 0.80       # rad/s 最高转速（实车实际转速与指令一致，约 46°/s）
        self.rotate_min = 0.40         # rad/s 最低转速（实车死区约 0.35）
        # 小角度用低转速：车一动就会把 latency 秒的已发指令执行完，
        # 所以转速 ≈ 角度 / latency，让这一口气转出来的角度约等于要转的角度
        self.wz_accel = 4.0            # rad/s^2
        # 预测：已发出未执行的指令（latency 秒内）+ 切零后的额外滑行（extra × 当时速度）
        self.latency = 0.40            # s
        self.extra_linear = 0.05       # s，每次停车后自动校准
        self.extra_rotate = 0.05       # s，每次转向后自动校准
        self.settle_time = 0.20        # s 判定停稳的静止时间
        self.give_up_time = 6.0        # s 修正动作这么久还没完成就放弃，按当前位置继续
        for key, value in kwargs.items():
            if not hasattr(self, key):
                raise KeyError('未知参数 ' + key)
            setattr(self, key, value)


class RouteTracker(object):
    """从当前位置出发依次经过 targets，最后一点停稳并转到该点朝向。

    阶段：drive（前进+修车头）→ [停车点: settle → adjust 前后修正最多一次]
          → rotate（原地转到下一段方向/终点朝向）→ [停车点: settle → 补转最多一次] → drive … → done
    拐角处：预测到点就切零、马上发转向；settle_turns模式转后停稳复核，否则沿用预测后前进。
    step(pose, dt) 返回车体速度 (vx, vy, wz, done)；vy 恒为 0。
    """

    def __init__(self, start_xy, targets, params=None, start_yaw=None, turn_fallback_tolerance=None,
                 departure_yaw_tolerance=None):
        if not targets:
            raise ValueError('targets 为空')
        self.p = params or DriveParams()
        nodes, kept = [(float(start_xy[0]), float(start_xy[1]))], []
        for i, t in enumerate(targets):
            if i < len(targets) - 1 and math.hypot(t.x - nodes[-1][0], t.y - nodes[-1][1]) < 0.03:
                continue
            nodes.append((t.x, t.y))
            kept.append(t)
        self.nodes, self.targets = nodes, kept
        last = self.targets[-1]
        self.final_yaw = last.yaw if last.yaw is not None else None
        self.seg = 0
        self.v = 0.0
        self.wz = 0.0
        self.history = collections.deque()
        self.poses = collections.deque()
        self.clock = 0.0
        self.speed = self.rate = 0.0
        self.moving = self.turning = False
        self.timer = 0.0
        self.adjusted = self.corrected = False
        self.turn_corrections = 0
        self.turn_verify_elapsed = 0.0
        self.turn_fallback_tolerance = turn_fallback_tolerance
        self.departure_yaw_tolerance = departure_yaw_tolerance
        self.accepted_turn_error = None
        self.rotate_target = None
        self.rotate_error = None
        self.pending = None            # 切零时的预测，停下后用来校准 extra_*
        self.steer_history = collections.deque()   # 直行时发出的车头修正 (dt, wz)
        self.phase = 'start'
        self._plan_stops()

    # ---------- 路线几何 ----------
    def _segment(self, i):
        (ax, ay), (bx, by) = self.nodes[i], self.nodes[i + 1]
        length = math.hypot(bx - ax, by - ay)
        if length < 1e-6:
            return (ax, ay), (1.0, 0.0), 0.0
        return (ax, ay), ((bx - ax) / length, (by - ay) / length), length

    def _direction(self, i):
        u = self._segment(i)[1]
        return math.atan2(u[1], u[0])

    def _heading(self, i):
        """走第 i 段时的车头方向：正常 = 段方向；倒车段 = 段方向 + 180°。"""
        return wrap(self._direction(i) + (math.pi if self.targets[i].reverse else 0.0))

    def _plan_stops(self):
        n = len(self.targets)
        self.stop_at, self.is_task = [True] * n, [True] * n
        allow = [0.0] * n
        for k in range(n - 1):
            turn = abs(math.degrees(wrap(self._heading(k + 1) - self._heading(k))))
            self.is_task[k] = self.targets[k].stop
            self.stop_at[k] = self.targets[k].stop or turn >= self.p.pass_turn_deg
            allow[k] = 0.0 if self.stop_at[k] else self.p.pass_speed
        for k in range(n - 2, -1, -1):
            allow[k] = min(allow[k], math.sqrt(allow[k + 1] ** 2 + 2 * self.p.decel * self._segment(k + 1)[2]))
        self.allow = allow

    @property
    def target(self):
        return self.targets[self.seg]

    def _task_here(self):
        return self.is_task[self.seg] or self.seg == len(self.targets) - 1

    def _along_error(self, x, y):
        (ax, ay), u, length = self._segment(self.seg)
        return length - ((x - ax) * u[0] + (y - ay) * u[1])

    # ---------- 预测 ----------
    def _pipeline(self):
        """已发出、底盘还没执行完的指令累计位移（世界坐标）和转角。"""
        dx = dy = dyaw = 0.0
        for step_dt, vx, vy, wz in self.history:
            dx, dy, dyaw = dx + vx * step_dt, dy + vy * step_dt, dyaw + wz * step_dt
        return dx, dy, dyaw

    def _stop_pose(self, pose):
        """如果现在切零，车最终停在哪（车还没动起来时，已发指令视为不会执行）。"""
        dx, dy, dyaw = self._pipeline()
        c, s = math.cos(pose[2]), math.sin(pose[2])
        x = pose[0] + (dx + c * self.speed * self.p.extra_linear if self.moving else 0.0)
        y = pose[1] + (dy + s * self.speed * self.p.extra_linear if self.moving else 0.0)
        yaw = pose[2] + (dyaw + self.rate * self.p.extra_rotate if self.turning else 0.0)
        return x, y, yaw

    def _steer_pose(self, pose, vx):
        """沿过去steer_delay秒尚待生效的纠偏指令，预测新纠偏开始生效时的位置/朝向。

        停车仍用_stop_pose；此预测只给直行纠偏使用。缺少历史的部分按零转向前进，
        再按时间顺序积分已经发出的转向，不能把1秒延迟期间的前进距离漏掉。
        """
        x, y, yaw = pose
        missing = max(0.0, self.p.steer_delay - sum(h[0] for h in self.steer_history))
        x += vx * missing * math.cos(yaw)
        y += vx * missing * math.sin(yaw)
        for step_dt, wz in self.steer_history:
            angle = step_dt * wz * self.p.steer_efficiency
            x += vx * step_dt * math.cos(yaw + angle * 0.5)
            y += vx * step_dt * math.sin(yaw + angle * 0.5)
            yaw += angle
        return x, y, yaw

    def _calibrate(self, pose):
        """车停下后比较实际停点和切零时的预测，修正 extra_*（结果写回参数，整条路线沿用）。"""
        k = self.pending
        if not k or self.moving or self.turning:
            return
        p = self.p
        if k['kind'] == 'linear' and k['speed'] > 0.03:
            miss = (pose[0] - k['pred'][0]) * k['u'][0] + (pose[1] - k['pred'][1]) * k['u'][1]
            p.extra_linear = clamp(p.extra_linear + 0.5 * miss / k['speed'], -0.2, 0.4)
        elif k['kind'] == 'rotate' and abs(k['rate']) > 0.2:
            miss = wrap(pose[2] - k['pred']) * math.copysign(1.0, k['rate'])
            p.extra_rotate = clamp(p.extra_rotate + 0.5 * miss / abs(k['rate']), -0.2, 0.4)
        self.pending = None

    # ---------- 主循环 ----------
    def step(self, pose, dt):
        dt = clamp(dt, 1e-3, 0.2)
        self._observe(pose, dt)
        self._calibrate(pose)
        if self.phase == 'done':
            out = (0.0, 0.0, 0.0, True)
        else:
            out = getattr(self, '_' + self.phase)(pose, dt)
        self._remember(out, pose, dt)
        return out

    def _enter(self, phase):
        self.phase, self.timer = phase, 0.0

    def _start(self, pose, dt):
        direction = self._heading(self.seg)
        tolerance = self.p.align_threshold
        if self.departure_yaw_tolerance is not None and not self.target.reverse:
            tolerance = max(tolerance, self.departure_yaw_tolerance)
        if abs(wrap(direction - pose[2])) > tolerance + 1e-12:
            self._begin_rotate(direction, 'drive', pose)
            if self.phase == 'rotate':
                return self._rotate(pose, dt)
        self._enter('drive')
        return self._drive(pose, dt)

    def _drive(self, pose, dt):
        p = self.p
        # 行驶中的预测位姿（用于纠偏和过点判断）
        sx, sy, syaw = self._stop_pose(pose)
        while not self.stop_at[self.seg]:
            if self._along_error(sx, sy) > 0.03:
                break
            self.seg += 1
        (ax, ay), u, length = self._segment(self.seg)
        cross = -(sx - ax) * u[1] + (sy - ay) * u[0]
        remaining = self._along_error(sx, sy)
        if self.stop_at[self.seg] and self.moving and remaining <= 0.0:
            return self._cut_linear(pose, (sx, sy), u)
        v_end = p.approach_speed if self.stop_at[self.seg] else self.allow[self.seg]
        v_target = min(p.max_speed, math.sqrt(v_end ** 2 + 2 * p.decel * max(remaining, 0.0)))
        v_target = max(v_target, p.approach_speed)
        if self.moving and abs(cross) > p.slow_cross:
            v_target = min(v_target, p.slow_speed)
        self.v = v_target if v_target < self.v else min(v_target, self.v + p.accel * dt)
        # 转向结束时短时位移会让moving仍为True；此前可因此发出0.015m/s。
        # 将实际发出的起步下限同步到内部速度，避免在已知低速区叠加转向。
        self.v = max(self.v, p.approach_speed)
        sign = -1.0 if self.target.reverse else 1.0        # 倒车段：vx 取负，车头 = 行进方向 + 180°
        if not self.moving:
            # 还没真正动起来：只发前进/后退，不发车头修正（否则起步瞬间被甩）；用起步速度攒劲
            self.wz = 0.0
            self.steer_history.clear()
            return sign * self.v, 0.0, 0.0, False
        # 提速试跑时，偏线与车头必须预测到同一时刻：1秒后新纠偏才开始生效。
        if p.steer_predict_motion:
            steer_x, steer_y, predicted_yaw = self._steer_pose(pose, sign * self.v)
            steer_cross = -(steer_x - ax) * u[1] + (steer_y - ay) * u[0]
        else:
            steer_cross = cross
            pending = sum(h_dt * h_wz for h_dt, h_wz in self.steer_history) * p.steer_efficiency
            predicted_yaw = pose[2] + pending
        desired = math.atan2(u[1], u[0]) - clamp(math.atan(p.cross_gain * steer_cross),
                                                  -p.max_cross_angle, p.max_cross_angle)
        if sign < 0:
            desired += math.pi
        error = wrap(desired - predicted_yaw)
        if abs(error) < p.heading_deadband:
            error = 0.0
        limit = min(p.max_drive_wz, p.drive_wz_per_v * self.v + p.drive_wz_offset)
        wz_target = clamp(p.heading_gain * error / max(p.steer_efficiency, 0.1), -limit, limit)
        self.wz += clamp(wz_target - self.wz, -p.wz_accel * dt, p.wz_accel * dt)
        # 线速度下降时立即服从新的转向上限，不能沿用较高速度下的纠偏量。
        self.wz = clamp(self.wz, -limit, limit)
        self.steer_history.append((dt, self.wz))
        total = sum(h[0] for h in self.steer_history)
        while self.steer_history and total - self.steer_history[0][0] >= p.steer_delay:
            total -= self.steer_history.popleft()[0]
        return sign * self.v, 0.0, self.wz, False

    def _cut_linear(self, pose, predicted_xy, u):
        self.pending = {'kind': 'linear', 'pred': predicted_xy, 'u': u, 'speed': abs(self.speed)}
        self.v = self.wz = 0.0
        if self._task_here():
            self._enter('settle')
        else:
            self._next_rotation(self._stop_pose(pose))   # 按预计停下时的朝向算要转多少
        return 0.0, 0.0, 0.0, False

    def _settle(self, pose, dt):
        """停车点：等停稳，位置差太多就前后修正一次。"""
        self.timer = self.timer + dt if not (self.moving or self.turning) else 0.0
        if self.timer < self.p.settle_time:
            return 0.0, 0.0, 0.0, False
        if abs(self._along_error(pose[0], pose[1])) > self.p.stop_tolerance and not self.adjusted:
            self.adjusted = True
            self._enter('adjust')
            return 0.0, 0.0, 0.0, False
        self.adjusted = False
        return self._next_rotation(pose)

    def _adjust(self, pose, dt):
        sx, sy, _ = self._stop_pose(pose)
        error = self._along_error(sx, sy)
        u = self._segment(self.seg)[1]
        self.timer += dt
        if (self.moving and abs(error) < 0.01) or (self.moving and error * self._last_adjust < 0) \
                or self.timer > self.p.give_up_time:
            self.pending = {'kind': 'linear', 'pred': (sx, sy),
                            'u': tuple(c * math.copysign(1, self._last_adjust) for c in u),
                            'speed': abs(self.speed)}
            self._enter('settle')
            return 0.0, 0.0, 0.0, False
        if not self.moving:
            self._last_adjust = error
            self._adjust_v = clamp(abs(error) / self.p.latency * 0.9, 0.08, self.p.adjust_speed)
        facing = math.cos(wrap(math.atan2(u[1], u[0]) - pose[2]))
        return math.copysign(self._adjust_v, self._last_adjust * facing), 0.0, 0.0, False

    _last_adjust = 0.0
    _adjust_v = 0.08
    rotate_cmd = 0.8

    def _next_rotation(self, pose):
        if self.seg < len(self.targets) - 1:
            self._begin_rotate(self._heading(self.seg + 1), 'next', pose)
        elif self.final_yaw is not None:
            self._begin_rotate(self.final_yaw, 'done', pose)
        else:
            self._enter('done')
        return 0.0, 0.0, 0.0, self.phase == 'done'


    def _begin_rotate(self, target, after, pose=None, correction=False, turn_direction=None):
        self.rotate_target, self.after_rotate = target, after
        self.rotate_error = None
        self.corrected = correction
        if not correction:
            self.turn_corrections = 0
            self.accepted_turn_error = None
        self.wz = 0.0
        if pose is not None:
            error = wrap(target - pose[2])
            needed = abs(error)
            task = after == 'done' or (after == 'next' and self._task_here())
            tolerance = (self.p.turn_yaw_tolerance if self.p.settle_turns else
                         self.p.stop_yaw_tolerance if task else self.p.corner_yaw_tolerance)
            if needed < tolerance:
                if self.p.settle_turns:
                    self._rotation_cut(pose)
                    return
                self._finish_rotation()          # 角度很小：不转（小转动必然过冲）
                return
            if turn_direction is not None:
                if error * turn_direction < 0:
                    error += math.copysign(2 * math.pi, turn_direction)
                if abs(error) > math.radians(225):
                    raise AlignmentError('连续半转起始朝向偏差过大，保持停车')
                self.rotate_error = error
                needed = abs(error)
            self.rotate_cmd = clamp(needed / self.p.latency * 0.9, self.p.rotate_min, self.p.rotate_speed)
        else:
            self.rotate_cmd = self.p.rotate_speed
        self._enter('rotate')

    def _rotate(self, pose, dt):
        p = self.p
        _, _, syaw = self._stop_pose(pose)
        error = wrap(self.rotate_target - syaw)
        if self.rotate_error is not None:
            error = self.rotate_error + wrap(error - self.rotate_error)
            self.rotate_error = error
        self.timer += dt
        if self.turning and (abs(error) < math.radians(1.0) or error * self.wz < 0):
            # 预测停下时已到（或会转过）目标：切零
            self.pending = {'kind': 'rotate', 'pred': syaw, 'rate': self.rate}
            self.wz = 0.0
            return self._rotation_cut(pose)
        if not self.turning and abs(wrap(self.rotate_target - pose[2])) < math.radians(1.0):
            self.wz = 0.0
            return self._rotation_cut(pose)
        if self.timer > p.give_up_time and not self.turning:
            self.wz = 0.0
            return self._rotation_cut(pose)
        command = self.rotate_cmd
        if p.settle_turns:
            # 大转角先快转，接近预测目标时降至仍能转动的速度，减小最后一批指令的转角。
            command = min(command, max(p.rotate_min, abs(error) / p.latency * 0.9))
        target = math.copysign(command, error)
        if self.wz * target < 0:
            self.wz = 0.0
        self.wz = target                 # 直接给目标转速：慢慢加只会让起步更慢
        return 0.0, 0.0, self.wz, False

    def _rotation_cut(self, pose):
        if self.p.settle_turns:
            self.turn_verify_elapsed = 0.0
            self._enter('turn_verify')
            return 0.0, 0.0, 0.0, False
        if self._task_here() and self.after_rotate in ('done', 'next') or self.after_rotate == 'done':
            self._enter('rotate_settle')
            return 0.0, 0.0, 0.0, False
        return self._finish_rotation()

    def _turn_verify(self, pose, dt):
        """转向切零后等实际停稳再量角度；仅显式允许的动作可接受小残差。"""
        self.turn_verify_elapsed += dt
        self.timer = 0.0 if self.moving or self.turning else self.timer + dt
        if self.turn_verify_elapsed > self.p.give_up_time:
            raise AlignmentError('转后复核超时：车辆未稳定停下，保持停车')
        if self.timer < self.p.settle_time:
            return 0.0, 0.0, 0.0, False
        error = wrap(self.rotate_target - pose[2])
        if abs(error) <= self.p.turn_yaw_tolerance:
            return self._finish_rotation()
        if self.turn_corrections >= self.p.turn_correction_limit:
            limit = max(self.turn_fallback_tolerance or 0.0, getattr(self.p, 'turn_continue_tolerance', 0.0))
            if limit is not None and abs(error) <= limit + 1e-12:
                self.accepted_turn_error = error
                return self._finish_rotation()
            raise AlignmentError('转后补转%d次仍偏%.2f°（继续上限%.1f°），保持停车' % (
                self.turn_corrections, math.degrees(error), math.degrees(limit or self.p.turn_yaw_tolerance)))
        self.turn_corrections += 1
        self._begin_rotate(self.rotate_target, self.after_rotate, pose, correction=True)
        return 0.0, 0.0, 0.0, False

    def _finish_rotation(self):
        if self.after_rotate == 'done':
            self._enter('done')
            return 0.0, 0.0, 0.0, True
        if self.after_rotate == 'next':
            self.seg += 1
        self.v = 0.0
        self.history.clear()           # 转向指令不能带进直行的预测
        self.steer_history.clear()     # 上一段直行纠偏也不能带进转弯后的新线段
        self._enter('drive')
        return 0.0, 0.0, 0.0, False

    def _rotate_settle(self, pose, dt):
        """停车点：转完等停稳，偏差 >5° 补转一次（补转会有起步攒劲后的过冲，只做一次）。"""
        self.timer = self.timer + dt if not self.turning else 0.0
        if self.timer < self.p.settle_time:
            return 0.0, 0.0, 0.0, False
        if abs(wrap(self.rotate_target - pose[2])) > self.p.stop_yaw_tolerance and not self.corrected:
            self._begin_rotate(self.rotate_target, self.after_rotate, pose, correction=True)
            return 0.0, 0.0, 0.0, self.phase == 'done'
        return self._finish_rotation()

    # ---------- 观测 ----------
    def _observe(self, pose, dt):
        self.clock += dt
        self.poses.append((self.clock, pose[0], pose[1], pose[2]))
        while self.poses and self.clock - self.poses[0][0] > 0.3:
            self.poses.popleft()
        t0, x0, y0, yaw0 = self.poses[0]
        span = self.clock - t0
        if span > 0.15:
            dx, dy = pose[0] - x0, pose[1] - y0
            c, s = math.cos(pose[2]), math.sin(pose[2])
            self.speed = (c * dx + s * dy) / span
            self.rate = wrap(pose[2] - yaw0) / span
            self.moving = math.hypot(dx, dy) / span > 0.015
            self.turning = abs(self.rate) > 0.04
        else:
            self.speed = self.rate = 0.0
            self.moving = self.turning = False

    def _remember(self, out, pose, dt):
        vx, vy, wz = out[0], out[1], out[2]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        self.history.append((dt, c * vx - s * vy, s * vx + c * vy, wz))
        total = sum(h[0] for h in self.history)
        while self.history and total - self.history[0][0] >= self.p.latency:
            total -= self.history.popleft()[0]

    def reset_motion(self):
        """外部强制停车（被挡、传感器超时）后调用。"""
        self.v, self.wz = 0.0, 0.0
        self.history.clear()
        self.steer_history.clear()
        self.pending = None
        self.timer = 0.0

    def shift_lateral(self, offset, limit=0.08):
        """把当前路段（含其终点，即下一个拐点/停车点）沿路段法向平移 offset 米（正=向左）。
        11-24 实车：车贴着地图外的木板走、侧面差1cm被防撞逼停；退一点再整体让开几厘米继续走。
        同一节点累计平移不超过 limit；返回实际平移量。"""
        if not hasattr(self, 'node_shift'):
            self.node_shift = [0.0] * len(self.nodes)
        (ax, ay), (bx, by) = self.nodes[self.seg], self.nodes[self.seg + 1]
        length = math.hypot(bx - ax, by - ay)
        if length < 1e-6:
            return 0.0
        room = limit - max(abs(self.node_shift[self.seg]), abs(self.node_shift[self.seg + 1]))
        offset = max(-room, min(room, offset)) if room > 0 else 0.0
        if not offset:
            return 0.0
        nx, ny = -(by - ay) / length, (bx - ax) / length
        for k in (self.seg, self.seg + 1):
            x, y = self.nodes[k]
            self.nodes[k] = (x + offset * nx, y + offset * ny)
            self.node_shift[k] += offset
        return offset

    def distance_to_stop(self, pose):
        """直行时：沿路线到下一个必停点（拐角或停车点）还剩多远（m）；其他阶段返回 None。"""
        if self.phase != 'drive':
            return None
        total = max(0.0, self._along_error(pose[0], pose[1]))
        k = self.seg
        while not self.stop_at[k] and k < len(self.targets) - 1:
            k += 1
            total += self._segment(k)[2]
        return total

    def errors(self, pose):
        """到当前段终点的位置误差(m)与朝向误差(rad，相对终点朝向；无终点朝向则为 0)。"""
        bx, by = self.nodes[self.seg + 1]
        last = self.seg == len(self.targets) - 1
        yaw_error = wrap(self.final_yaw - pose[2]) if (last and self.final_yaw is not None) else 0.0
        return math.hypot(bx - pose[0], by - pose[1]), yaw_error


# 车体轮廓（base_footprint，来自 other/navigation_geometry.yaml 实测）
FOOTPRINT = (-0.13, 0.22, -0.16, 0.14)   # xmin, xmax, ymin, ymax


def inside(point, box, margin=0.0):
    return (box[0] - margin <= point[0] <= box[1] + margin and
            box[2] - margin <= point[1] <= box[3] + margin)


def blocking_point(points, vx, vy, footprint=FOOTPRINT, margin=0.015,
                   base_distance=0.06, time_horizon=0.5, max_distance=0.25, limit=None):
    """沿当前平移方向扫掠车身，返回第一个会碰到的雷达点（车体坐标），没有则 None。

    车身内部的点视为本车遮挡（线缆、支架）忽略。只检查平移，不检查原地旋转。
    limit：最多检查到前方多远（米）。车按路线本来就要停在某处时，传入"到停车点还剩多远"，
    这样停车点前方的墙不会被当成障碍（11-11 实车：拐点离墙 21cm，车在拐点前 9cm 被拦死）。
    """
    speed = math.hypot(vx, vy)
    if speed < 0.01:
        return None
    ux, uy = vx / speed, vy / speed
    distance = min(max_distance, base_distance + speed * time_horizon)
    if limit is not None:
        distance = min(distance, max(0.0, limit))
    reach = max(abs(footprint[0]), footprint[1], abs(footprint[2]), footprint[3]) + distance + margin
    steps = int(distance / 0.02) + 1
    # 安全余量只加在运动前进的那一面（11-24 实车第11段：车贴木板平行直行，木板离右侧1cm落进侧面余量、
    # 车尾后1cm的点也落进车尾余量，结果直行被判"前方障碍"逼停8s）。平行的两侧和车尾只留 SIDE_MARGIN。
    side = SIDE_MARGIN
    # 11-29 用户：实车 14 次"前方障碍 8s 未清除"多数挡点在车身侧前方 (0.35～0.43, ±0.16)，即刚好擦着
    # 车身侧边（车身 y -0.16～0.14）。前进/后退时（横向分量小）两侧边各向内收 SIDE_INSET 再检查，
    # 只擦边的点不再逼停；正前方的障碍照旧拦。横移朝哪一侧，哪一侧仍按原余量。
    lateral = -SIDE_INSET if abs(uy) < 0.3 else side
    box = (footprint[0] - (margin if ux < -0.3 else side), footprint[1] + (margin if ux > 0.3 else side),
           footprint[2] - (margin if uy < -0.3 else lateral), footprint[3] + (margin if uy > 0.3 else lateral))
    for point in points:
        if abs(point[0]) > reach or abs(point[1]) > reach or inside(point, footprint, 0.005):
            continue
        for k in range(steps + 1):
            d = distance * k / steps
            if inside((point[0] - d * ux, point[1] - d * uy), box):
                return point
    return None


SIDE_MARGIN = 0.005   # 与运动方向平行的侧面/车尾留的余量（雷达噪声约5mm）
SIDE_INSET = 0.02     # 11-29：直行/倒车时障碍检查的两侧边向内收 2cm（降低擦边误停）
