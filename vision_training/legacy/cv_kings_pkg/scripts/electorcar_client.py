#!/usr/bin/env python3
import rospy
import time
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from yolo_ws.srv import VisionDetection, VisionDetectionRequest
import re

class ElectorcarClientNode:
    def __init__(self):
        rospy.init_node("electorcar_client_node")

        rospy.loginfo("等待 /electorcar/detect 服务启动中...")
        rospy.wait_for_service("/electorcar/detect")
        self.detect_service = rospy.ServiceProxy("/electorcar/detect", VisionDetection)

        self.bridge = CvBridge()
        self.latest_image = None
        self.last_capture_time = 0

        rospy.Subscriber("/usb_cam/image_raw", Image, self.image_callback)
        rospy.loginfo("🟢 停车区电动车检测客户端已启动（每 5 秒检测一次）")

        self.run_detection_loop()

    def image_callback(self, msg):
        now = time.time()
        if now - self.last_capture_time < 1.0:
            return
        self.latest_image = msg
        self.last_capture_time = now
        rospy.loginfo("📷 已采集一帧图像")

    def run_detection_loop(self):
        rate = rospy.Rate(0.2)  # 每 5 秒检测一次
        while not rospy.is_shutdown():
            if self.latest_image is None:
                rospy.logwarn("等待摄像头图像中…")
                rate.sleep()
                continue

            try:
                req = VisionDetectionRequest()
                req.image = self.latest_image

                rospy.loginfo("🔍 正在识别停车区电动车状态...")
                response = self.detect_service(req)

                if response.success:
                    # ✅ 从 result_info 中提取“当前检测”数量（非累计）
                    match = re.search(r"正常=(\d+), 倒伏=(\d+)", response.result_info)
                    if match:
                        normal = int(match.group(1))
                        fallen = int(match.group(2))
                    else:
                        normal = fallen = 0

                    print("\n----------------------------------------")
                    print(f"🚗 当前画面电动车：正常 {normal} 辆，倒伏 {fallen} 辆")
                    print("----------------------------------------\n")

                else:
                    rospy.logwarn("❌ 检测失败：%s", response.result_info)

            except Exception as e:
                rospy.logerr("调用 /electorcar/detect 服务失败: %s", e)

            rate.sleep()


if __name__ == "__main__":
    ElectorcarClientNode()
