#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import cv2
import torch
from yolo_ws.srv import VisionDetection, VisionDetectionResponse
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import os
import datetime
import numpy as np

# 设置环境变量（必须在 torch 导入前）
os.environ['YOLO_VERBOSE'] = 'False'
os.environ['ULTRALYTICS_AUTOINSTALL'] = 'False'
os.environ['GIT_PYTHON_REFRESH'] = 'quiet'
os.environ['YOLO_AUTOINSTALL'] = 'False'


class FireDetectionServiceServer:
    def __init__(self):
        self.model = None
        self.conf_threshold = 0.5
        self.bridge = CvBridge()
        self.class_names = ["fire"]
        self.cumulative_fire = 0

        # 保存检测结果图片
        self.save_images = True
        self.save_dir = os.path.expanduser('~/fire_detection_images')

        # ✅ 发布检测后图像到 RViz
        self.pub_image = rospy.Publisher("/fire/detect/image", Image, queue_size=1)

        # 初始化ROS服务
        self.service = rospy.Service('/fire/detect', VisionDetection, self.handle_detection_request)
        self.load_model()

        rospy.loginfo("🔥 YOLOv5 火灾识别服务已启动")

    def load_model(self):
        """加载YOLOv5模型"""
        try:
            model_path = os.path.expanduser('~/catkin_ws/src/yolo_ws/fire.pt')
            if not os.path.exists(model_path):
                rospy.logerr("🔥 模型文件不存在: %s", model_path)
                return False

            self.model = torch.hub.load(
                os.path.expanduser('~/catkin_ws/src/yolo_ws/yolov5'),
                'custom',
                path=model_path,
                source='local'
            )
            self.model.conf = self.conf_threshold
            self.class_names = self.model.names
            rospy.loginfo("🔥 YOLOv5 火灾模型加载成功")
            return True

        except Exception as e:
            rospy.logerr("🔥 模型加载失败: %s", e)
            return False

    def handle_detection_request(self, req):
        """处理火灾检测请求"""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(req.image, "bgr8")
            detections, image_with_boxes = self.detect(cv_image)

            response = VisionDetectionResponse()
            response.success = True
            response.num_detections = len(detections)
            response.result_info = self.generate_result_info(detections)

            # ✅ 发布到 RViz
            self.publish_image(image_with_boxes)

            rospy.loginfo("🔥 检测完成: %s", response.result_info)
            return response

        except Exception as e:
            rospy.logerr("🔥 检测失败: %s", e)
            response = VisionDetectionResponse()
            response.success = False
            response.result_info = "检测失败: %s" % str(e)
            return response

    def detect(self, image):
        """执行YOLOv5推理（含面积+颜色过滤）"""
        if self.model is None:
            rospy.logerr("🔥 模型未加载")
            return [], image

        try:
            results = self.model(image)
            detections = []

            min_area = 2000  # 🚫 忽略太小的检测框（像素面积）
            for *xyxy, conf, cls in results.xyxy[0]:
                confidence = float(conf)
                if confidence < self.conf_threshold:
                    continue

                x1, y1, x2, y2 = map(int, xyxy)
                class_id = int(cls)
                class_name = self.class_names[class_id]

                # ✅ 仅保留 fire 类别
                if class_name.lower() != "fire":
                    continue

                # ✅ 面积过滤（去除车灯、火星、小反光）
                area = (x2 - x1) * (y2 - y1)
                if area < min_area:
                    continue

                # ✅ 颜色过滤（火焰区域应偏红/橙，蓝车牌或白光会被排除）
                roi = image[y1:y2, x1:x2]
                if roi.size == 0:
                    continue
                avg_color = roi.mean(axis=(0, 1))  # BGR 平均值
                b, g, r = avg_color
                # 红色为主 + 红色亮度较高 + 整体亮度不太低
                if not (r > 100 and r > g * 1.3 and r > b * 1.3):
                    continue

                w, h = x2 - x1, y2 - y1
                detections.append({
                    'class_id': class_id,
                    'class_name': class_name,
                    'confidence': confidence,
                    'bbox': (x1, y1, w, h),
                })

            # ✅ 去重
            detections = self.remove_duplicates(detections)

            # ✅ 更新累计统计
            current_fire = len(detections)
            self.cumulative_fire += current_fire

            # ✅ 绘制检测框
            image_with_boxes = self.draw_detections(image.copy(), detections)

            # ✅ 可选保存检测图
            if self.save_images and len(detections) > 0:
                self.save_detection_image(image_with_boxes, detections)

            return detections, image_with_boxes

        except Exception as e:
            rospy.logerr("🔥 检测过程出错: %s", e)
            return [], image


    def remove_duplicates(self, detections, iou_threshold=0.5):
        """简单 IoU 去重"""
        def iou(box1, box2):
            x1 = max(box1[0], box2[0])
            y1 = max(box1[1], box2[1])
            x2 = min(box1[0] + box1[2], box2[0] + box2[2])
            y2 = min(box1[1] + box1[3], box2[1] + box2[3])
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            union = box1[2] * box1[3] + box2[2] * box2[3] - inter
            return inter / union if union > 0 else 0

        filtered = []
        detections = sorted(detections, key=lambda d: d['confidence'], reverse=True)
        for det in detections:
            keep = True
            for f in filtered:
                if iou(det['bbox'], f['bbox']) > iou_threshold:
                    keep = False
                    break
            if keep:
                filtered.append(det)
        return filtered

    def draw_detections(self, image, detections):
        """绘制检测框"""
        for i, det in enumerate(detections):
            x, y, w, h = det['bbox']
            conf = det['confidence']
            color = (0, 0, 255)
            cv2.rectangle(image, (x, y), (x + w, y + h), color, 3)
            label = f"Fire:{conf:.1%}"
            cv2.putText(image, label, (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return image

    def save_detection_image(self, image, detections):
        """保存检测结果图片"""
        try:
            os.makedirs(self.save_dir, exist_ok=True)
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            count = len(detections)
            filename = f"fire_{timestamp}_{count}.jpg"
            filepath = os.path.join(self.save_dir, filename)
            cv2.imwrite(filepath, image)
            rospy.loginfo(f"🔥 检测图像已保存: {filepath}")
        except Exception as e:
            rospy.logwarn(f"🔥 保存检测图像失败: {e}")

    def publish_image(self, image):
        """发布图像到 RViz"""
        try:
            msg = self.bridge.cv2_to_imgmsg(image, encoding="bgr8")
            self.pub_image.publish(msg)
        except Exception as e:
            rospy.logwarn(f"🔥 发布图像失败: {e}")

    def generate_result_info(self, detections):
        """生成检测结果说明"""
        count = len(detections)
        if count == 0:
            return "未检测到火灾"
        result = f"当前检测: 火灾区域 {count} 处 | 累计: {self.cumulative_fire} 处"
        return result


def main():
    rospy.init_node('fire_detection_service_server')
    server = FireDetectionServiceServer()
    rospy.loginfo("🔥 火灾识别服务等待请求中...")
    rospy.spin()


if __name__ == '__main__':
    main()
