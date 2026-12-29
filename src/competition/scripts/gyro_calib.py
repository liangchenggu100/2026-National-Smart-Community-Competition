#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""陀螺仪比例校准（地面原地转，不抬车，本程序不发运动指令）。

流程：激光贴合地图 → 回车 → 键盘 a 或 d 原地转约 5 圈、停稳 → 回车
     → RViz 2D Pose Estimate 把激光重新对齐地图 → 回车 → 算出系数，确认后写 config/imu_scale.yaml。
真实转角 = 对齐后与开始时的地图朝向差（补整圈）；里程计转角 = EKF 输出 /odom 的朝向累计（定位实际用的就是它）。
新系数 = 当前系数 × 真实 / 里程计。11-20 首版用 Python 积分原始 /wit/imu，比 EKF 少算 7–12°，算出的系数补过头，已弃用；
原始 IMU 积分只作对照记录。
"""
from __future__ import division, print_function

import datetime
import json
import math
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, '..', 'config', 'imu_scale.yaml')


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def true_rotation(yaw_start, yaw_end, imu_rotation):
    """地图朝向只知道除以整圈的余数，取与 IMU 积分最接近的整圈数。"""
    return imu_rotation + wrap(yaw_end - yaw_start - imu_rotation)


def scale_factor(yaw_start, yaw_end, imu_rotation):
    if abs(imu_rotation) < math.radians(300):
        raise ValueError('转角不到一圈（IMU %.0f°），至少转 3 圈再测' % math.degrees(imu_rotation))
    return true_rotation(yaw_start, yaw_end, imu_rotation) / imu_rotation


def update_config(text, key, value):
    """只替换 ccw/cw 中的一行，保留注释和另一个方向。"""
    lines, done = [], False
    for line in text.splitlines():
        if line.split(':')[0].strip() == key:
            line, done = '%s: %.4f' % (key, value), True
        lines.append(line)
    if not done:
        lines.append('%s: %.4f' % (key, value))
    return '\n'.join(lines) + '\n'


class YawTracker(object):
    """累计 /odom 朝向（解开 ±180° 跳变）。"""
    def __init__(self):
        self.lock = threading.Lock()
        self.active, self.total, self.last, self.count = False, 0.0, None, 0

    def add(self, yaw):
        with self.lock:
            if self.active and self.last is not None:
                self.total += wrap(yaw - self.last)
            self.last, self.count = yaw, self.count + 1

    def start(self):
        with self.lock:
            self.active, self.total = True, 0.0

    def stop(self):
        with self.lock:
            self.active = False
            return self.total


def current_scale(key, path=CONFIG):
    import imu_scale
    ccw, cw = imu_scale.load_scale(path)
    return ccw if key == 'ccw' else cw


class Integrator(object):
    def __init__(self):
        self.lock = threading.Lock()
        self.active, self.total, self.last, self.wz, self.count = False, 0.0, None, 0.0, 0

    def add(self, stamp, wz):
        with self.lock:
            self.wz = wz
            if self.active and self.last is not None:
                dt = stamp - self.last
                if 0 < dt < 0.5:
                    self.total += wz * dt
            self.last, self.count = stamp, self.count + 1

    def start(self):
        with self.lock:
            self.active, self.total = True, 0.0

    def stop(self):
        with self.lock:
            self.active = False
            return self.total


def main():
    import rospy
    import tf
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Imu
    from std_srvs.srv import Empty

    rospy.init_node('gyro_calib', disable_signals=True)
    integ = Integrator()
    rospy.Subscriber('/wit/imu', Imu, lambda m: integ.add(m.header.stamp.to_sec() or time.time(),
                                                          m.angular_velocity.z), queue_size=50)
    odom = YawTracker()

    def on_odom(msg):
        q = msg.pose.pose.orientation
        odom.add(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
    rospy.Subscriber('/odom', Odometry, on_odom, queue_size=50)
    listener = tf.TransformListener()

    def yaw():
        listener.waitForTransform('map', 'base_footprint', rospy.Time(0), rospy.Duration(3.0))
        _, q = listener.lookupTransform('map', 'base_footprint', rospy.Time(0))
        return tf.transformations.euler_from_quaternion(q)[2]

    def relocalize(times):
        try:
            rospy.wait_for_service('/request_nomotion_update', 2.0)
            call = rospy.ServiceProxy('/request_nomotion_update', Empty)
            for _ in range(times):
                call()
                time.sleep(0.3)
        except Exception as error:  # noqa
            print('  （AMCL 原地重新匹配失败：%s，只用当前定位）' % error)
        time.sleep(0.8)

    def wait_still():
        still = time.time()
        while time.time() - still < 1.0:
            if abs(integ.wz) > 0.02:
                still = time.time()
            time.sleep(0.05)

    time.sleep(1.0)
    if integ.count == 0 or odom.count == 0:
        print('没有收到 /wit/imu 或 /odom，先启动 run.sh base。')
        return 1
    raw_input('1) 车停在空旷处，RViz 里激光已贴合地图（不贴合先 2D Pose Estimate）。回车开始 > ')
    relocalize(3)
    wait_still()
    yaw0 = yaw()
    integ.start()
    odom.start()
    raw_input('2) 用键盘按 a 或 d 原地连续转约 5 圈（只按一个方向），停稳后回车 > ')
    wait_still()
    imu_rotation = integ.stop()
    odom_rotation = odom.stop()
    yaw_before = yaw()
    print('   里程计 %.1f°（原始IMU积分 %.1f°，仅对照）' %
          (math.degrees(odom_rotation), math.degrees(imu_rotation)))
    raw_input('3) RViz 用 2D Pose Estimate 把激光重新对齐地图（墙对墙），对齐后回车 > ')
    relocalize(5)
    yaw1 = yaw()
    rotation = true_rotation(yaw0, yaw1, odom_rotation)
    amcl_rotation = true_rotation(yaw0, yaw_before, odom_rotation)
    key = 'ccw' if odom_rotation > 0 else 'cw'
    try:
        old = current_scale(key)
        factor = old * scale_factor(yaw0, yaw1, odom_rotation)
    except ValueError as error:
        print(error)
        return 1
    print('\n方向：%s；真实转角 %.1f°，里程计 %.1f°，差 %.1f°；转完未对齐时定位误差 %.1f°' % (
        '逆时针(a)' if key == 'ccw' else '顺时针(d)', math.degrees(rotation), math.degrees(odom_rotation),
        math.degrees(rotation - odom_rotation), math.degrees(amcl_rotation - rotation)))
    print('当前系数 %.4f → 建议 %.4f（差 <2° 时不必写入）' % (old, factor))
    log_dir = os.environ.get('COMPETITION_LOG_DIR') or os.path.join(HERE, '..', 'logs')
    name = datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + '_gyro_%s.json' % key
    with open(os.path.join(log_dir, name), 'w') as stream:
        json.dump({'direction': key, 'yaw_start': yaw0, 'yaw_after_turn': yaw_before, 'yaw_realigned': yaw1,
                   'odom_rotation': odom_rotation, 'raw_imu_rotation': imu_rotation, 'true_rotation': rotation,
                   'scale_before': old, 'factor': factor}, stream, indent=1)
    print('记录：logs/%s' % name)
    if not 0.9 < factor < 1.1:
        print('系数超出 0.9–1.1，多半是对齐错了一整格或转动中打滑，不写入，重测。')
        return 1
    if raw_input('写入 config/imu_scale.yaml 的 %s？(y/n) > ' % key).strip().lower() == 'y':
        with open(CONFIG) as stream:
            text = stream.read()
        with open(CONFIG, 'w') as stream:
            stream.write(update_config(text, key, factor))
        print('已写入。两个方向都测完后重启 run.sh base 生效。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
