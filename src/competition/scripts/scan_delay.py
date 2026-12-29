#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""把 /scan 的时间戳加上 config/scan_delay.yaml 的 delay 后转发到 /scan_amcl，只给 AMCL 用。
雷达驱动用整圈开始时刻作时间戳，比实际测量早；原地转时 AMCL 会被带偏、停车后偏差留下。
/scan 本身不改（防撞、RViz 照常用）。"""
from __future__ import print_function

import os

import rospy
import yaml
from sensor_msgs.msg import LaserScan

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config', 'scan_delay.yaml')


def load_delay(path=CONFIG):
    try:
        with open(path) as stream:
            data = yaml.safe_load(stream) or {}
    except (IOError, OSError):
        data = {}
    delay = float(data.get('delay', 0.0))
    if not -0.05 <= delay <= 0.3:
        raise ValueError('scan_delay.yaml delay %.3f 超出 -0.05–0.3s' % delay)
    return delay


def main():
    rospy.init_node('scan_delay')
    delay = rospy.Duration.from_sec(load_delay(rospy.get_param('~config', CONFIG)))
    pub = rospy.Publisher('/scan_amcl', LaserScan, queue_size=5)

    def callback(msg):
        msg.header.stamp += delay
        pub.publish(msg)

    rospy.Subscriber('/scan', LaserScan, callback, queue_size=5, tcp_nodelay=True)
    rospy.loginfo('AMCL 雷达时间修正 %.3fs（/scan → /scan_amcl）', delay.to_sec())
    rospy.spin()


if __name__ == '__main__':
    main()
