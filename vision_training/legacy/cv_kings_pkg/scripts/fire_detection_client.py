#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import time
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from yolo_ws.srv import VisionDetection, VisionDetectionRequest

class FireDetectionClient:
    def __init__(self):
        rospy.init_node("fire_detection_client", anonymous=True)

        # 等待服务端
        rospy.loginfo("等待火灾检测服务 /fire/detect 启动中...")
        rospy.wait_for_service("/fire/detect")

        self.detect_service = rospy.ServiceProxy("/fire/detect", VisionDetection)
        self.bridge = CvBridge()

        # 订阅摄像头话题
        rospy.Subscriber("/usb_cam/image_raw", Image, self.image_callback)

        self.latest_image = None
        self.last_capture_time = 0.0
        rospy.loginfo("🔥 YOLO 客户端启动成功，稳定采集 + 每 5 秒检测一次 🔥")

        # 主循环
        self.run_detection_loop()

    def image_callback(self, msg):
        """每秒只采集一帧稳定图像"""
        now = time.time()
        if now - self.last_capture_time < 1.0:
            return

        self.latest_image = msg
        self.last_capture_time = now
        rospy.loginfo("📷 已采集一张稳定图像。")

    def run_detection_loop(self):
        rate = rospy.Rate(0.2)  # 每 5 秒检测一次

        while not rospy.is_shutdown():
            if self.latest_image is None:
                rospy.logwarn("等待摄像头图像中…")
                rate.sleep()
                continue

            try:
                # 构造请求
                req = VisionDetectionRequest()
                req.image = self.latest_image

                rospy.loginfo("🚀 正在识别火灾...")
                res = self.detect_service(req)

                if res.success:
                    # 🔥 输出检测到几处火灾
                    fire_count = 0
                    text = res.result_info

                    # 简单解析返回信息（支持中文返回）
                    for word in ["火", "Fire", "fire", "Flame", "flame"]:
                        if word in text:
                            fire_count += 1

                    if "处" in text:
                        # 如果返回中有“1处火灾”、“2处火灾”这类字样，则提取数字
                        import re
                        num = re.findall(r"(\d+)处", text)
                        if num:
                            fire_count = int(num[-1])

                    rospy.loginfo("🔥 识别成功：检测到 %d 处火灾区域", fire_count)
                    rospy.loginfo("📄 服务返回信息：%s", text)
                else:
                    rospy.logwarn("❌ 识别失败：%s", res.result_info)

            except Exception as e:
                rospy.logerr("调用火灾识别服务失败: %s", e)

            rate.sleep()

if __name__ == "__main__":
    try:
        FireDetectionClient()
    except rospy.ROSInterruptException:
        pass