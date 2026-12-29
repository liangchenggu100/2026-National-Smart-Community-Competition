#!/usr/bin/env python3
import rospy
import time
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from cv_kings_pkg.srv import VisionDetection, VisionDetectionRequest

class YOLOClientNode:
    def __init__(self):
        rospy.init_node("yolo_client_node")

        rospy.wait_for_service("/vision/detect")
        self.detect_service = rospy.ServiceProxy("/vision/detect", VisionDetection)

        self.bridge = CvBridge()
        self.latest_image = None
        self.last_capture_time = 0   # 上一次采图时间

        rospy.Subscriber("/usb_cam/image_raw", Image, self.image_callback)

        rospy.loginfo("YOLO 客户端启动：稳定采集 + 每 5 秒识别一次")

        self.run_detection_loop()

    def image_callback(self, msg):
        """稳定采集图像：每秒最多采集 1 张"""
        now = time.time()
        if now - self.last_capture_time < 1.0:
            return  # 1 秒内不要采集更多图像

        self.latest_image = msg
        self.last_capture_time = now
        rospy.loginfo("已采集一张稳定图像。")

    def run_detection_loop(self):
        rate = rospy.Rate(0.2)  # 0.2Hz = 每 5 秒检测一次

        while not rospy.is_shutdown():
            if self.latest_image is None:
                rospy.logwarn("等待稳定图像中…")
                rate.sleep()
                continue

            try:
                req = VisionDetectionRequest()
                req.image = self.latest_image

                rospy.loginfo("正在识别…")
                response = self.detect_service(req)

                if response.success:
                    rospy.loginfo("识别结果：%s", response.result_info)
                else:
                    rospy.logwarn("识别失败：%s", response.result_info)

            except Exception as e:
                rospy.logerr("调用 YOLO 服务失败: %s", e)

            rate.sleep()

if __name__ == "__main__":
    YOLOClientNode()