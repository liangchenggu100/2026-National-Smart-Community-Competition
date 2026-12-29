#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import time
import re
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from yolo_ws.srv import VisionDetection, VisionDetectionRequest

class PaddleOCRClient:
    def __init__(self):
        rospy.init_node("paddleocr_client", anonymous=True)

        # 等待服务启动
        rospy.loginfo("等待 PaddleOCR 服务 /paddleocr/detect 启动...")
        try:
            rospy.wait_for_service("/paddleocr/detect", timeout=10.0)
        except rospy.ROSException:
            rospy.logerr("等待服务超时：/paddleocr/detect 未在 10 秒内启动")
            raise

        self.detect_srv = rospy.ServiceProxy("/paddleocr/detect", VisionDetection)
        self.bridge = CvBridge()

        # 摄像头话题（如需修改请改这里）
        self.camera_topic = rospy.get_param("~camera_topic", "/usb_cam/image_raw")
        rospy.Subscriber(self.camera_topic, Image, self.image_callback)

        self.latest_image = None
        self.last_capture_time = 0.0
        self.last_plate = None  # 存储最新识别出的车牌号（字符串或 None）

        rospy.loginfo("PaddleOCR 客户端已启动，准备发送图像进行识别（默认每 3 秒）")
        self.run_loop()

    def image_callback(self, msg):
        """缓存最新一帧图像（限频：1 FPS）"""
        now = time.time()
        if now - self.last_capture_time < 1.0:
            return
        self.latest_image = msg
        self.last_capture_time = now
        rospy.logdebug("已采集一帧图像（缓存）")

    def parse_result_info(self, result_info):
        """
        解析服务端返回的 result_info，例如：
          "ABC123(0.912) | 测试车牌(0.823)"
        返回列表 ['ABC123', '测试车牌']
        """
        if not result_info:
            return []

        # 如果服务端返回 "未检测到文字" 或 错误提示
        if "未检测到" in result_info or "错误" in result_info or "未初始化" in result_info:
            return []

        # 先按 '|' 分割每一项
        parts = [p.strip() for p in result_info.split("|") if p.strip()]
        plates = []
        for p in parts:
            # 常见格式： TEXT(conf) 或 TEXT (conf)
            m = re.match(r"^(.*?)(?:\s*\(|$)", p)
            if m:
                text = m.group(1).strip()
                if text:
                    plates.append(text)
            else:
                # 万一没有括号，直接当整项处理
                plates.append(p)
        return plates

    def run_loop(self):
        rate = rospy.Rate(1.0 / 3.0)  # 每 3 秒一次（可根据需要修改）
        while not rospy.is_shutdown():
            if self.latest_image is None:
                rospy.logwarn_throttle(5.0, "等待摄像头图像（%s）..." % self.camera_topic)
                rate.sleep()
                continue

            try:
                req = VisionDetectionRequest()
                req.image = self.latest_image

                rospy.loginfo("发送图像到 /paddleocr/detect 进行识别...")
                res = self.detect_srv(req)

                if not res.success:
                    rospy.logwarn("PaddleOCR 服务返回失败：%s", res.result_info)
                    rate.sleep()
                    continue

                result_info = res.result_info or ""
                plates = self.parse_result_info(result_info)

                if plates:
                    # 这里只取第一条作为主要车牌，也可以返回全部 plates
                    main_plate = plates[0]
                    self.last_plate = main_plate
                    rospy.loginfo("✅ 识别到文字：%s", ", ".join(plates))
                    rospy.loginfo("📄 服务端原始返回：%s", result_info)
                    rospy.loginfo("🔖 最新车牌号（first）: %s", main_plate)
                else:
                    rospy.loginfo("未识别到车牌或文字。服务端返回：%s", result_info)
                    self.last_plate = None

            except Exception as e:
                rospy.logerr("调用 /paddleocr/detect 服务异常: %s", e)

            rate.sleep()


if __name__ == "__main__":
    try:
        PaddleOCRClient()
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        rospy.logerr("客户端启动失败: %s", e)
