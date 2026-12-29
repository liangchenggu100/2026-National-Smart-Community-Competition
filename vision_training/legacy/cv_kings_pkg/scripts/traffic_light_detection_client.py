#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import time
import re
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from yolo_ws.srv import VisionDetection, VisionDetectionRequest


class TrafficLightDetectionClient:
    def __init__(self):
        rospy.init_node("traffic_light_detection_client", anonymous=True)

        # 等待服务端启动
        rospy.loginfo("🚦 等待红绿灯检测服务 /traffic_light/detect 启动中...")
        rospy.wait_for_service("/traffic_light/detect")

        # 建立服务代理
        self.detect_service = rospy.ServiceProxy("/traffic_light/detect", VisionDetection)
        self.bridge = CvBridge()

        # 订阅摄像头话题
        rospy.Subscriber("/usb_cam/image_raw", Image, self.image_callback)

        self.latest_image = None
        self.last_capture_time = 0.0

        rospy.loginfo("✅ YOLO 红绿灯识别客户端启动成功，稳定采集 + 每 5 秒检测一次")

        # 启动主循环
        self.run_detection_loop()

    def image_callback(self, msg):
        """定期接收摄像头图像"""
        now = time.time()
        if now - self.last_capture_time < 1.0:
            return  # 每秒采集一帧即可
        self.latest_image = msg
        self.last_capture_time = now
        rospy.loginfo("📷 已采集到摄像头图像。")

    def run_detection_loop(self):
        rate = rospy.Rate(2)  # 每 5 秒检测一次

        while not rospy.is_shutdown():
            if self.latest_image is None:
                rospy.logwarn("等待摄像头图像中…")
                rate.sleep()
                continue

            try:
                req = VisionDetectionRequest()
                req.image = self.latest_image

                rospy.loginfo("🚀 正在调用服务识别红绿灯状态...")
                res = self.detect_service(req)

                if res.success:
                    text = res.result_info
                    light_counts = {"red": 0, "green": 0, "yellow": 0}

                    # 🔍 匹配中文结果，如 "当前检测: 红灯1处 | 绿灯0处 | 黄灯0处"
                    matches = re.findall(r"(\d+)\s*处\s*(红|绿|黄)灯", text)
                    for num, color in matches:
                        if color == "红":
                            light_counts["red"] = int(num)
                        elif color == "绿":
                            light_counts["green"] = int(num)
                        elif color == "黄":
                            light_counts["yellow"] = int(num)

                    rospy.loginfo("✅ 检测结果：红灯 %d | 绿灯 %d | 黄灯 %d",
                                  light_counts["red"], light_counts["green"], light_counts["yellow"])
                    rospy.loginfo("📄 服务端返回信息：%s", text)
                else:
                    rospy.logwarn("❌ 识别失败：%s", res.result_info)

            except Exception as e:
                rospy.logerr("调用红绿灯识别服务失败: %s", e)

            rate.sleep()


if __name__ == "__main__":
    try:
        TrafficLightDetectionClient()
    except rospy.ROSInterruptException:
        pass
