#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
from yolo_ws.srv import VisionDetection, VisionDetectionResponse
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import numpy as np
import os


class PaddleOCRService:
    def __init__(self):
        rospy.init_node('paddleocr_service')
        self.bridge = CvBridge()

        self.ocr = self.initialize_paddleocr()
        self.service = rospy.Service('/paddleocr/detect', VisionDetection, self.handle_detection)

        # ✅ 发布识别结果图像（在 RViz 中显示）
        self.pub_image = rospy.Publisher('/paddleocr/detect/image', Image, queue_size=1)

        if self.ocr is not None:
            rospy.loginfo("🚗 PaddleOCR 车牌识别服务启动成功 ✅")
        else:
            rospy.logwarn("⚠️ PaddleOCR 服务启动，但 OCR 功能不可用")

    def initialize_paddleocr(self):
        """初始化 PaddleOCR"""
        try:
            from paddleocr import PaddleOCR

            rospy.loginfo("初始化 PaddleOCR 模型中...")

            ocr = PaddleOCR(
                use_angle_cls=False,
                lang='ch',
                use_gpu=False,
                show_log=False
            )

            rospy.loginfo("✅ PaddleOCR 初始化成功")
            return ocr

        except ImportError as e:
            rospy.logerr("❌ 无法导入 PaddleOCR: %s", e)
            return None
        except Exception as e:
            rospy.logerr("❌ PaddleOCR 初始化失败: %s", e)
            return None

    def process_ocr_result(self, result):
        """解析 OCR 结果"""
        boxes, texts, confidences = [], [], []
        try:
            if result and len(result) > 0:
                for line in result[0]:
                    if line and len(line) >= 2:
                        box = np.array(line[0]).astype(int)  # 4个点坐标
                        text_info = line[1]
                        if isinstance(text_info, (list, tuple)) and len(text_info) >= 2:
                            text = str(text_info[0]).strip()
                            confidence = float(text_info[1])
                            if text and confidence > 0.3:
                                boxes.append(box)
                                texts.append(text)
                                confidences.append(confidence)
        except Exception as e:
            rospy.logerr("解析 OCR 结果出错: %s", e)

        return boxes, texts, confidences

    def draw_ocr_boxes(self, image, boxes, texts, confidences):
        """在图像上绘制红框和文字"""
        annotated = image.copy()
        for box, text, conf in zip(boxes, texts, confidences):
            # 绘制红色四边形框
            pts = box.reshape((-1, 1, 2))
            cv2.polylines(annotated, [pts], isClosed=True, color=(0, 0, 255), thickness=2)

            # 绘制文字（车牌或文字内容）
            label = f"{text} ({conf:.2f})"
            x_min, y_min = np.min(box[:, 0]), np.min(box[:, 1])
            cv2.putText(annotated, label, (x_min, y_min - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        return annotated

    def handle_detection(self, req):
        """处理 OCR 识别请求"""
        response = VisionDetectionResponse()

        if self.ocr is None:
            response.success = False
            response.result_info = "PaddleOCR 未初始化"
            return response

        try:
            # ROS 图像 → OpenCV
            cv_image = self.bridge.imgmsg_to_cv2(req.image, "bgr8")

            # 执行 OCR
            result = self.ocr.ocr(cv_image, cls=False)

            # 解析结果
            boxes, texts, confidences = self.process_ocr_result(result)

            if texts:
                response.success = True
                response.num_detections = len(texts)
                result_pairs = [f"{t}({c:.3f})" for t, c in zip(texts, confidences)]
                response.result_info = " | ".join(result_pairs)
                rospy.loginfo("🚘 识别成功: %s", response.result_info)
            else:
                response.success = True
                response.num_detections = 0
                response.result_info = "未检测到文字"
                rospy.loginfo("未检测到文字")

            # ✅ 绘制识别框并发布到 RViz
            annotated = self.draw_ocr_boxes(cv_image, boxes, texts, confidences)
            ros_img = self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8")
            self.pub_image.publish(ros_img)

        except Exception as e:
            rospy.logerr("OCR 处理异常: %s", e)
            response.success = False
            response.result_info = "处理错误: %s" % str(e)

        return response


if __name__ == "__main__":
    service = PaddleOCRService()
    rospy.loginfo("🚗 PaddleOCR 车牌识别服务运行中，图像发布到 /paddleocr/detect/image")
    rospy.spin()
