# -*- coding: utf-8 -*-
"""路线跟踪（A 方案：直线前进、拐角停稳原地转）的 ROS 封装（Python 2，Melodic 的 tf 只支持 python2）。

用法（主控程序里）：
    driver = OmniDriver()
    driver.wait_ready()
    result = driver.drive(leg_points[1:])     # 从当前位置出发，最后一点停稳
直接发布 /cmd_vel。启动时检查没有别的节点（键盘、move_base 保护节点）也在发 /cmd_vel。
底盘驱动 newt.py 0.6 秒收不到指令会自动停车，是第二层保护。
"""
from __future__ import division, print_function

import math
import threading
import time

import rospy
import tf
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

import omni_core as core


class RouteView(object):
    """只负责在 RViz 显示路线，不发布 /cmd_vel。"""

    def __init__(self):
        self.path_pub = rospy.Publisher('/omni/path', Path, queue_size=1, latch=True)
        self.marker_pub = rospy.Publisher('/omni/markers', MarkerArray, queue_size=1, latch=True)

    def show_route(self, points, current=None):
        _publish_route(self.path_pub, self.marker_pub, points, current)


# 被侧前方障碍逼停时的自救（11-24）：停够 RECOVER_AFTER 秒仍挡着，后退 RECOVER_BACK 米，
# 路线向远离障碍一侧平移 RECOVER_SHIFT 米再走；每段最多 RECOVER_LIMIT 次，正前方的障碍不处理（照旧等 8s）。
RECOVER_AFTER = 1.0
RECOVER_BACK = 0.08
RECOVER_SHIFT = 0.05
RECOVER_LIMIT = 2
SIDE_HIT_Y = 0.10       # 障碍点横向离车中心 ≥10cm 才算"侧前方"（车半宽 14～16cm）


class OmniDriver(object):
    SCAN_MAX_AGE = 0.5
    ODOM_MAX_AGE = 0.3
    TF_MAX_AGE = 0.5

    def __init__(self, params=None, rate=20.0, control=True):
        """control=False：只读定位/雷达（教点用），不注册 /cmd_vel，不会和键盘遥控冲突。"""
        self.params = params or core.DriveParams()
        self.rate = rate
        self.lock = threading.Lock()
        self.listener = tf.TransformListener()
        self.cmd_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1) if control else None
        self.path_pub = rospy.Publisher('/omni/path', Path, queue_size=1, latch=True)
        self.marker_pub = rospy.Publisher('/omni/markers', MarkerArray, queue_size=1, latch=True)
        self.state_pub = rospy.Publisher('/omni/state', String, queue_size=1, latch=True)
        self.scan_points, self.scan_time, self.odom_time = [], -1e9, -1e9
        self.laser_tf = None
        # 停稳时请 AMCL 用当前雷达原地重新匹配（11-20 原地转录包：转动中 AMCL 会被带偏约 2°，停车后不再自动更新）
        self.relocalize_on_stop = control
        self.relocalize_calls = 0
        self._relocalize_service = None
        rospy.Subscriber('/scan', LaserScan, self._on_scan, queue_size=1)
        rospy.Subscriber('/odom', Odometry, self._on_odom, queue_size=1)
        if control:
            rospy.on_shutdown(lambda: self.stop(3))

    # ---------- 传感器 ----------
    def _on_odom(self, msg):
        self.odom_time = time.time()

    def _laser_matrix(self, frame):
        if self.laser_tf is None:
            self.listener.waitForTransform('base_footprint', frame, rospy.Time(0), rospy.Duration(1.0))
            trans, rot = self.listener.lookupTransform('base_footprint', frame, rospy.Time(0))
            m = tf.transformations.quaternion_matrix(rot)
            self.laser_tf = (trans, m)
        return self.laser_tf

    def _on_scan(self, msg):
        try:
            trans, m = self._laser_matrix(msg.header.frame_id)
        except Exception:
            return
        points = []
        angle = msg.angle_min
        for r in msg.ranges:
            if msg.range_min <= r <= min(msg.range_max, 0.7) and not math.isnan(r):
                lx, ly = r * math.cos(angle), r * math.sin(angle)
                points.append((trans[0] + m[0][0] * lx + m[0][1] * ly,
                               trans[1] + m[1][0] * lx + m[1][1] * ly))
            angle += msg.angle_increment
        with self.lock:
            self.scan_points, self.scan_time = points, time.time()

    def pose(self):
        """map 中的 (x, y, yaw)，失败返回 None。"""
        try:
            stamp = self.listener.getLatestCommonTime('map', 'base_footprint')
            trans, rot = self.listener.lookupTransform('map', 'base_footprint', rospy.Time(0))
        except Exception:
            return None
        if (rospy.Time.now() - stamp).to_sec() > self.TF_MAX_AGE:
            return None
        yaw = tf.transformations.euler_from_quaternion(rot)[2]
        return trans[0], trans[1], yaw

    def health(self):
        now = time.time()
        if now - self.scan_time > self.SCAN_MAX_AGE:
            return '雷达数据超时'
        if now - self.odom_time > self.ODOM_MAX_AGE:
            return '/odom 超时'
        if self.pose() is None:
            return 'map->base_footprint 定位超时'
        return None

    def wait_ready(self, timeout=10.0):
        end = time.time() + timeout
        while time.time() < end and not rospy.is_shutdown():
            if self.health() is None:
                return True
            time.sleep(0.1)
        raise RuntimeError('传感器/定位未就绪：%s' % self.health())

    def check_exclusive(self):
        import rosgraph
        state = rosgraph.Master(rospy.get_name()).getSystemState()
        others = [n for topic, nodes in state[0] if topic == '/cmd_vel'
                  for n in nodes if n != rospy.get_name()]
        if others:
            raise RuntimeError('还有其他节点在发 /cmd_vel：%s。先关掉键盘遥控/旧导航。' % ', '.join(others))

    # ---------- 输出 ----------
    def publish(self, vx, vy, wz):
        if self.cmd_pub is None:
            raise RuntimeError('只读模式（control=False）不能发速度')
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.angular.z = vx, vy, wz
        self.cmd_pub.publish(msg)

    def stop(self, repeat=5):
        for _ in range(repeat):
            self.publish(0.0, 0.0, 0.0)
            time.sleep(0.03)

    def show_route(self, points, current=None):
        _publish_route(self.path_pub, self.marker_pub, points, current)

    def relocalize(self):
        """请求 AMCL 下一帧雷达在不动的情况下重新匹配；服务不存在或失败时静默跳过，不影响行驶。"""
        if not getattr(self, 'relocalize_on_stop', False) or getattr(self, '_relocalize_service', False) is False:
            return False
        try:
            if self._relocalize_service is None:
                from std_srvs.srv import Empty
                rospy.wait_for_service('/request_nomotion_update', 1.0)
                self._relocalize_service = rospy.ServiceProxy('/request_nomotion_update', Empty)
            self._relocalize_service()
            self.relocalize_calls += 1
            return True
        except Exception as exc:  # noqa
            if self._relocalize_service is None:
                rospy.logwarn('没有 AMCL 的 /request_nomotion_update，停车点不重新匹配：%s', exc)
                self._relocalize_service = False
            return False

    RESEED_XY = 0.04                # 重新撒粒子的位置标准差 m
    RESEED_YAW = math.radians(4.0)  # 重新撒粒子的朝向标准差

    def reseed(self):
        """停稳时在当前定位附近重新撒粒子（/initialpose），之后几次 relocalize() 让 AMCL 按雷达重新收敛。
        11-20 实测：粒子已收敛时只调 nomotion_update，朝向只变 0.01–0.03°，拉不回原地转留下的 2–5° 偏差。"""
        if not getattr(self, 'relocalize_on_stop', False):
            return None
        pose = self.pose()
        if pose is None:
            return None
        if getattr(self, '_initialpose_pub', None) is None:
            self._initialpose_pub = rospy.Publisher('/initialpose', PoseWithCovarianceStamped,
                                                    queue_size=1)
            time.sleep(0.3)  # 等 AMCL 连上
        msg = PoseWithCovarianceStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = rospy.Time.now()
        msg.pose.pose.position.x, msg.pose.pose.position.y = pose[0], pose[1]
        msg.pose.pose.orientation.z = math.sin(pose[2] / 2)
        msg.pose.pose.orientation.w = math.cos(pose[2] / 2)
        msg.pose.covariance[0] = msg.pose.covariance[7] = self.RESEED_XY ** 2
        msg.pose.covariance[35] = self.RESEED_YAW ** 2
        self._initialpose_pub.publish(msg)
        self.reseed_count = getattr(self, 'reseed_count', 0) + 1
        return pose

    # ---------- 行驶 ----------
    def turn_to(self, yaw, record=None, turn_direction=None, turn_fallback_tolerance=None):
        """只原地转向，复用现有转后复核/健康检查；不为同位置目标发前进指令。"""
        start = self.pose()
        if start is None:
            self.stop()
            return {'ok': False, 'reason': '没有定位'}
        point = core.Waypoint(start[0], start[1], core.wrap(yaw), True)
        return self.drive([point], record=record, rotation_only=True, turn_direction=turn_direction,
                          turn_fallback_tolerance=turn_fallback_tolerance)

    def hold(self, seconds, record=None):
        """停稳之后的任务占位，整个等待持续发送零速；健康异常立即退出。"""
        start = time.time()
        result = {'ok': False, 'reason': ''}
        # 等待≥0.8s 时先重新撒粒子，再每 0.12s 请求一次原地匹配（雷达 10Hz），让定位在这段时间内收敛
        seeded = self.reseed() if seconds >= 0.8 else None
        next_relocalize = start + 0.15
        try:
            while not rospy.is_shutdown():
                now = time.time()
                self.publish(0.0, 0.0, 0.0)
                if now >= next_relocalize:
                    self.relocalize()
                    next_relocalize = now + 0.12
                problem = self.health()
                if problem:
                    result['reason'] = problem
                    break
                pose = self.pose()
                if pose is None:
                    result['reason'] = 'map->base_footprint 定位超时'
                    break
                if record is not None:
                    record.append([round(now - start, 3), list(pose),
                                   [0.0, 0.0, 0.0], 'task_wait', False])
                if now - start >= seconds:
                    result['ok'] = True
                    break
                time.sleep(min(1.0 / self.rate, seconds - (now - start)))
            else:
                result['reason'] = 'ROS 关闭'
        finally:
            self.stop()
        after = self.pose() if seeded else None
        if seeded and after:
            result['reseed_shift'] = [round(math.hypot(after[0] - seeded[0], after[1] - seeded[1]) * 100, 1),
                                      round(math.degrees(core.wrap(after[2] - seeded[2])), 2)]
        result['elapsed'] = round(time.time() - start, 2)
        return result

    def _back_off(self, record, t0, distance=RECOVER_BACK, speed=0.12):
        """直线后退 distance 米；车后方有东西或超时就停。返回实际后退距离。"""
        start = self.pose()
        if start is None:
            return 0.0
        deadline = time.time() + 2.5
        moved = 0.0
        while not rospy.is_shutdown() and time.time() < deadline and moved < distance:
            with self.lock:
                points = self.scan_points
            if core.blocking_point(points, -speed, 0.0, limit=distance - moved + 0.03) is not None:
                break
            self.publish(-speed, 0.0, 0.0)
            pose = self.pose()
            if pose is not None:
                moved = math.hypot(pose[0] - start[0], pose[1] - start[1])
                if record is not None:
                    record.append([round(time.time() - t0, 3), [round(v, 4) for v in pose],
                                   [-speed, 0.0, 0.0], 'recover', False])
            time.sleep(1.0 / self.rate)
        self.publish(0.0, 0.0, 0.0)
        time.sleep(0.4)          # 等车停稳再继续
        return moved

    def drive(self, targets, timeout=None, params=None, block_timeout=8.0, record=None,
              rotation_only=False, turn_direction=None, turn_fallback_tolerance=None, departure_yaw_tolerance=None):
        """从当前位置出发依次经过 targets，在最后一点停稳。返回结果字典。
        timeout 默认按路程算：20s + 每米 8s + 每个停车/拐角 6s（不含被挡等待时间）。"""
        p = params or self.params
        start = self.pose()
        if start is None:
            return {'ok': False, 'reason': '没有定位'}
        tracker = core.RouteTracker(start[:2], targets, p, start_yaw=start[2],
                                    turn_fallback_tolerance=turn_fallback_tolerance if rotation_only else None,
                                    departure_yaw_tolerance=departure_yaw_tolerance)
        if rotation_only and (len(targets) != 1 or targets[0].yaw is None):
            raise ValueError('原地转向需要一个明确朝向')
        if timeout is None:
            length = sum(tracker._segment(i)[2] for i in range(len(tracker.targets)))
            timeout = 20.0 + 8.0 * length + 6.0 * sum(tracker.stop_at)
        period = 1.0 / self.rate
        t0 = last = time.time()
        blocked_since, blocked_total, unhealthy_since = None, 0.0, None
        last_block = None
        recoveries = 0
        result = {'ok': False, 'reason': ''}
        try:
            if rotation_only:
                tracker._begin_rotate(targets[0].yaw, 'done', start, turn_direction=turn_direction)
            while not rospy.is_shutdown():
                now = time.time()
                dt, last = now - last, now
                blocked_now = blocked_total + (now - blocked_since if blocked_since else 0.0)
                if now - t0 - blocked_now > timeout:
                    result['reason'] = '超时 %.0fs（不含被挡时间）' % timeout
                    break
                problem = self.health()
                if problem:
                    self.publish(0.0, 0.0, 0.0)
                    tracker.reset_motion()
                    unhealthy_since = unhealthy_since or now
                    self.state_pub.publish(String('PAUSED: ' + problem))
                    if now - unhealthy_since > 3.0:
                        result['reason'] = problem
                        break
                    time.sleep(period)
                    continue
                unhealthy_since = None
                pose = self.pose()
                vx, vy, wz, done = tracker.step(pose, dt)
                if done:
                    result['ok'] = True
                    break
                with self.lock:
                    points = self.scan_points
                check_v = (vx, vy)
                speed = math.hypot(vx, vy)
                if last_block is not None and now - last_block < 0.5 and speed > 1e-3:
                    # 滞回：刚被挡过，按 0.15m/s 的检测距离判断，避免一点点往障碍上蹭
                    check_v = (vx / speed * max(speed, 0.15), vy / speed * max(speed, 0.15))
                # 只检查到"本来就要停的位置"再往前 3cm：路线终点/拐点前方的墙不算障碍
                remain = tracker.distance_to_stop(pose)
                hit = core.blocking_point(points, check_v[0], check_v[1],
                                          limit=None if remain is None else remain + 0.03)
                if hit is not None:
                    last_block = now
                    self.publish(0.0, 0.0, 0.0)
                    tracker.reset_motion()
                    blocked_since = blocked_since or now
                    if (tracker.phase == 'drive' and now - blocked_since > RECOVER_AFTER and
                            recoveries < RECOVER_LIMIT and abs(hit[1]) >= SIDE_HIT_Y):
                        # 障碍在车身侧前方（贴边的墙/木板）：退一点，路线整体向另一侧让开几厘米再走
                        recoveries += 1
                        backed = self._back_off(record, t0)
                        shifted = tracker.shift_lateral(RECOVER_SHIFT if hit[1] < 0 else -RECOVER_SHIFT)
                        rospy.logwarn('侧前方障碍(%.2f,%.2f)：%s，路线向%s让开%.0fcm，第%d次',
                                      hit[0], hit[1],
                                      '后退%.0fcm' % (backed * 100) if backed > 0.01 else '车后也有障碍，未后退',
                                      '左' if hit[1] < 0 else '右', abs(shifted) * 100, recoveries)
                        result.setdefault('recoveries', []).append(
                            dict(hit=[round(hit[0], 3), round(hit[1], 3)], backed_m=round(backed, 3),
                                 shifted_m=round(shifted, 3)))
                        blocked_total += time.time() - blocked_since
                        blocked_since, last_block = None, None
                        tracker.reset_motion()
                        last = time.time()
                        continue
                    self.state_pub.publish(String('BLOCKED: 障碍 (%.2f, %.2f)' % hit))
                    if now - blocked_since > block_timeout:
                        result['reason'] = '前方障碍 %.0fs 未清除，车体坐标 (%.2f, %.2f)' % (
                            block_timeout, hit[0], hit[1])
                        break
                else:
                    # 连续 1s 不挡才算障碍清除（之前一放行就清零，8s 报错永远不触发）
                    if blocked_since is not None and now - last_block > 1.0:
                        blocked_total += last_block - blocked_since
                        blocked_since = None
                    self.publish(vx, vy, wz)
                    self.state_pub.publish(String('%s seg=%d' % (tracker.phase.upper(), tracker.seg)))
                if record is not None:
                    record.append([round(now - t0, 3), [round(v, 4) for v in pose],
                                   [round(vx, 3), round(vy, 3), round(wz, 3)],
                                   tracker.phase, hit is not None])
                spare = period - (time.time() - now)
                if spare > 0:
                    time.sleep(spare)
            else:
                result['reason'] = 'ROS 关闭'
        except core.AlignmentError as exc:
            result['reason'] = str(exc)
        finally:
            self.stop()
        if result['ok']:
            self.relocalize()
        if blocked_since is not None:
            blocked_total += time.time() - blocked_since
        pose = self.pose() or start
        xy, yaw = tracker.errors(pose)
        heading = (tracker.rotate_target if (rotation_only or tracker.phase in ('rotate', 'turn_verify', 'rotate_settle'))
                   and tracker.rotate_target is not None else tracker._heading(tracker.seg))
        result.update(elapsed=round(time.time() - t0, 2), xy_error_cm=round(xy * 100, 1),
                      yaw_error_deg=round(math.degrees(yaw), 1), blocked_s=round(blocked_total, 1),
                      heading_error_deg=round(math.degrees(core.wrap(heading - pose[2])), 1),
                      phase=tracker.phase, turn_corrections=tracker.turn_corrections,
                      end_pose=[round(v, 4) for v in pose])
        if result['ok'] and rotation_only and turn_fallback_tolerance is not None:
            if tracker.accepted_turn_error is not None:
                result['accepted_turn_error_deg'] = math.degrees(tracker.accepted_turn_error)
        self.state_pub.publish(String('DONE' if result['ok'] else 'FAILED: ' + result['reason']))
        return result


def _publish_route(path_pub, marker_pub, points, current=None):
    path = Path()
    path.header.frame_id = 'map'
    path.header.stamp = rospy.Time.now()
    markers = MarkerArray()
    clear = Marker()
    clear.action = 3  # DELETEALL
    clear.header.frame_id = 'map'
    clear.ns = 'omni'
    markers.markers.append(clear)
    for i, p in enumerate(points):
        pose = PoseStamped()
        pose.header = path.header
        pose.pose.position.x, pose.pose.position.y = p.x, p.y
        yaw = p.yaw or 0.0
        pose.pose.orientation.z, pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        path.poses.append(pose)
        for kind in ('arrow', 'text'):
            m = Marker()
            m.header = path.header
            m.ns, m.id = 'omni', i * 2 + (kind == 'text')
            m.pose = pose.pose
            if kind == 'arrow':
                m.type, m.scale.x, m.scale.y, m.scale.z = Marker.ARROW, 0.15, 0.03, 0.03
                if p.yaw is None:
                    m.type, m.scale.x, m.scale.y = Marker.SPHERE, 0.05, 0.05
                stop = p.stop
                m.color.r, m.color.g, m.color.b = (1.0, 0.3, 0.2) if stop else (0.2, 0.8, 1.0)
                if current is not None and i == current:
                    m.color.r, m.color.g, m.color.b = 1.0, 1.0, 0.0
            else:
                m.type, m.scale.z = Marker.TEXT_VIEW_FACING, 0.07
                m.pose.position.z = 0.12
                m.text = '%d %s' % (i, p.tag) if p.tag else str(i)
                m.color.r = m.color.g = m.color.b = 1.0
            m.color.a = 1.0
            markers.markers.append(m)
    path_pub.publish(path)
    marker_pub.publish(markers)
