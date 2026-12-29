#!/usr/bin/env python3
import rospy
import cv2
import json
from yolo_ws.srv import VisionDetection, VisionDetectionResponse
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import os
from ultralytics import YOLO

class YOLOv5ServiceServer:
    def __init__(self):
        self.model = None
        self.conf_threshold = 0.5
        self.iou_threshold = 0.6

        # 新标签（你的数据集）
        self.class_names = ["CM", "NCM"]

        self.bridge = CvBridge()
        self.cumulative_CM = 0
        self.cumulative_NCM = 0

        # 创建图像发布器（发布带框的图像）
        self.pub_image = rospy.Publisher('/vision/detection_image', Image, queue_size=1)

        self.service = rospy.Service('/vision/detect', VisionDetection, self.handle_detection_request)
        self.load_model()

        rospy.loginfo("YOLOv8视觉服务启动完成（CM / NCM 标签）")

    def load_model(self):
        """加载YOLO模型"""
        try:
            home_dir = os.path.expanduser('~')
            model_path = os.path.join(home_dir, 'catkin_ws/src/yolo_ws/best.pt')

            if not os.path.exists(model_path):
                rospy.logerr("模型文件不存在: %s", model_path)
                return False

            self.model = YOLO(model_path)

            # 从模型读取标签
            if hasattr(self.model, 'names') and self.model.names:
                self.class_names = list(self.model.names.values())
                rospy.loginfo("模型标签加载成功: %s", self.class_names)

            rospy.loginfo("YOLO模型加载成功")
            return True

        except Exception as e:
            rospy.logerr("模型加载失败: %s", e)
            return False

    def handle_detection_request(self, req):
        """处理检测服务请求"""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(req.image, "bgr8")
            detections = self.detect(cv_image)

            response = VisionDetectionResponse()
            response.success = True
            response.num_detections = len(detections)
            response.result_info = self.generate_result_info(detections)
            response.statistics_json = json.dumps(self.get_statistics(), ensure_ascii=False)

            rospy.loginfo("检测完成: %s", response.result_info)
            return response

        except Exception as e:
            rospy.logerr("检测服务处理失败: %s", e)
            response = VisionDetectionResponse()
            response.success = False
            response.result_info = "检测失败: %s" % str(e)
            return response

    def detect(self, image):
        """执行检测"""
        if self.model is None:
            return []

        try:
            results = self.model(image, conf=self.conf_threshold, iou=self.iou_threshold, verbose=False)
            detections = []

            for result in results:
                if result.boxes is None or len(result.boxes) == 0:
                    continue

                for box in result.boxes:
                    class_id = int(box.cls[0])
                    confidence = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    w, h = x2 - x1, y2 - y1
                    area = w * h

                    if area < 50:
                        continue

                    # 自动根据新标签设置
                    class_name = self.class_names[class_id]

                    detections.append({
                        'class_id': class_id,
                        'class_name': class_name,
                        'confidence': confidence,
                        'bbox': (x1, y1, w, h),
                        'area': area
                    })

            self.update_cumulative_statistics(detections)
            self.draw_detections(image, detections)

            # 发布带框图像到 RViz
            self.publish_image(image)

            return detections

        except Exception as e:
            rospy.logerr("检测失败: %s", e)
            return []

    def update_cumulative_statistics(self, detections):
        """更新累计统计"""
        current_CM = sum(1 for d in detections if d['class_name'] == "CM")
        current_NCM = sum(1 for d in detections if d['class_name'] == "NCM")

        self.cumulative_CM += current_CM
        self.cumulative_NCM += current_NCM

    def draw_detections(self, image, detections):
        """在图像上绘制检测结果"""
        for i, detection in enumerate(detections):
            x, y, w, h = detection['bbox']
            class_name = detection['class_name']
            confidence = detection['confidence']

            # CM = 红色, NCM = 绿色
            color = (0, 0, 255) if class_name == "CM" else (0, 255, 0)

            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)

            label = f"{class_name}:{confidence:.1%}"
            cv2.putText(image, label, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    def publish_image(self, image):
        """发布带框的图像"""
        try:
            img_msg = self.bridge.cv2_to_imgmsg(image, encoding="bgr8")
            self.pub_image.publish(img_msg)
        except Exception as e:
            rospy.logerr("发布图像失败: %s", e)

    def generate_result_info(self, detections):
        """生成结果信息"""
        if not detections:
            return "未检测到目标"

        current_CM = sum(1 for d in detections if d['class_name'] == "CM")
        current_NCM = sum(1 for d in detections if d['class_name'] == "NCM")

        total = self.cumulative_CM + self.cumulative_NCM

        return (
            f"当前检测: CM={current_CM}, NCM={current_NCM} "
            f"| 累计: CM={self.cumulative_CM}, NCM={self.cumulative_NCM}, 总计={total}"
        )

    def get_statistics(self):
        """获取统计信息"""
        total = self.cumulative_CM + self.cumulative_NCM
        return {
            'total': total,
            'CM': self.cumulative_CM,
            'NCM': self.cumulative_NCM
        }

def main():
    rospy.init_node('yolov8_service_server')
    YOLOv5ServiceServer()
    rospy.loginfo("YOLOv8视觉服务等待请求...")
    rospy.spin()

if __name__ == '__main__':
    main()
