#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""把 /wit/imu 的绕竖直轴角速度按校准系数缩放后发布到 /wit/imu_scaled，给 EKF 用。
系数来自 config/imu_scale.yaml（gyro-calib 测量）；为 1.0 时原样转发。"""
from __future__ import print_function

import os

import rospy
import yaml
from sensor_msgs.msg import Imu

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config', 'imu_scale.yaml')


def load_scale(path=CONFIG):
    try:
        with open(path) as stream:
            data = yaml.safe_load(stream) or {}
    except (IOError, OSError):
        data = {}
    ccw, cw = float(data.get('ccw', 1.0)), float(data.get('cw', 1.0))
    for value in (ccw, cw):
        if not 0.9 < value < 1.1:
            raise ValueError('imu_scale.yaml 系数 %.4f 超出 0.9–1.1，检查测量' % value)
    return ccw, cw


def scaled_wz(wz, ccw, cw):
    return wz * (ccw if wz >= 0 else cw)


def main():
    rospy.init_node('imu_scale')
    ccw, cw = load_scale(rospy.get_param('~config', CONFIG))
    pub = rospy.Publisher('/wit/imu_scaled', Imu, queue_size=20)

    def callback(msg):
        msg.angular_velocity.z = scaled_wz(msg.angular_velocity.z, ccw, cw)
        pub.publish(msg)

    rospy.Subscriber('/wit/imu', Imu, callback, queue_size=20, tcp_nodelay=True)
    rospy.loginfo('陀螺仪校准系数：逆时针 %.4f，顺时针 %.4f', ccw, cw)
    rospy.spin()


if __name__ == '__main__':
    main()
