#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""启动时把 AMCL 初始位姿设为已保存的比赛起点（other/maps/latest.json 指向的 start_pose.yaml）。
车不在起点时（中途调试），在 RViz 用 2D Pose Estimate 重新设置即可。"""
from __future__ import print_function

import json
import math
import time

import rospy
import yaml
from geometry_msgs.msg import PoseWithCovarianceStamped


def main():
    rospy.init_node('set_start_pose')
    index = rospy.get_param('~latest_json')
    with open(index) as stream:
        record = json.load(stream)
    with open(record['start_pose_yaml']) as stream:
        start = yaml.safe_load(stream)
    pub = rospy.Publisher('/initialpose', PoseWithCovarianceStamped, queue_size=1, latch=True)
    end = time.time() + 30
    while pub.get_num_connections() == 0 and time.time() < end and not rospy.is_shutdown():
        time.sleep(0.2)
    time.sleep(1.0)
    msg = PoseWithCovarianceStamped()
    msg.header.frame_id = 'map'
    msg.header.stamp = rospy.Time.now()
    msg.pose.pose.position.x = start['position']['x']
    msg.pose.pose.position.y = start['position']['y']
    yaw = start['yaw']
    msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    msg.pose.covariance[0] = msg.pose.covariance[7] = 0.02 ** 2 * 4
    msg.pose.covariance[35] = math.radians(3) ** 2
    pub.publish(msg)
    rospy.loginfo('AMCL 初始位姿设为比赛起点 (%.3f, %.3f, %.1f°)', start['position']['x'],
                  start['position']['y'], math.degrees(yaw))
    time.sleep(2.0)


if __name__ == '__main__':
    main()
