#!/usr/bin/env python3
import rospy
import cv2
import json
import os
import torch
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from cv_kings_pkg.srv import VisionDetection, VisionDetectionResponse

# 在导入任何包之前设置环境变量
os.environ['YOLO_VERBOSE'] = 'False'
os.environ['ULTRALYTICS_AUTOINSTALL'] = 'False'
os.environ['GIT_PYTHON_REFRESH'] = 'quiet'
os.environ['YOLO_AUTOINSTALL'] = 'False'  # 如果你使用的是YOLOv5，添加这个


class YOLOv5ServiceServer:
    def __init__(self):
        self.bridge = CvBridge()
        self.model = None

        self.class_names = ["CM", "NCM"]  # 新数据集标签
        self.conf_threshold = 0.5

        self.cumulative_CM = 0
        self.cumulative_NCM = 0

        # 发布带框图像到 rviz
        self.pub_image = rospy.Publisher("/vision/detect/image", Image, queue_size=1)

        # 服务接口
        self.service = rospy.Service('/vision/detect', VisionDetection, self.handle_request)

        # 加载模型
        self.load_model()
        rospy.loginfo("YOLOv5 视觉服务已启动")

    def load_model(self):
        """加载 YOLOv5 Model"""
        try:
            home = os.path.expanduser("~")
            model_path = os.path.join(home, "newznzc_ws/src/cv_kings_pkg/best5.pt")

            if not os.path.exists(model_path):
                rospy.logerr("模型文件不存在: %s", model_path)
                return False

            self.model = torch.hub.load(
                os.path.join(home, "newznzc_ws/src/cv_kings_pkg/yolov5"),
                'custom',
                path=model_path,
                source='local'
            )

            rospy.loginfo("YOLOv5 模型加载成功: %s", model_path)
            return True
        except Exception as e:
            rospy.logerr("模型加载失败: %s", e)
            return False

    def handle_request(self, req):
        """处理检测服务请求"""
        try:
            cv_image = self.bridge.imgmsg_to_cv2(req.image, "bgr8")
            detections, image_with_boxes = self.detect(cv_image)

            # 发布到 RViz
            self.publish_image(image_with_boxes)

            response = VisionDetectionResponse()
            response.success = True
            response.num_detections = len(detections)
            response.result_info = self.format_result(detections)
            response.statistics_json = json.dumps(self.get_statistics(), ensure_ascii=False)

            return response

        except Exception as e:
            rospy.logerr("检测失败: %s", e)
            response = VisionDetectionResponse()
            response.success = False
            response.result_info = "检测失败: " + str(e)
            return response

    def remove_duplicates(self, detections, iou_threshold=0.5):
        """去除同一区域的重复检测"""
        def iou(box1, box2):
            x1 = max(box1[0], box2[0])
            y1 = max(box1[1], box2[1])
            x2 = min(box1[0] + box1[2], box2[0] + box2[2])
            y2 = min(box1[1] + box1[3], box2[1] + box2[3])
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            union = box1[2]*box1[3] + box2[2]*box2[3] - inter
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

    def detect(self, image):
        """YOLOv5 推理"""
        results = self.model(image, size=640)

        detections = []
        for *xyxy, conf, cls in results.xyxy[0]:
            confidence = float(conf)
            if confidence < self.conf_threshold:
                continue

            x1, y1, x2, y2 = map(int, xyxy)
            w, h = x2 - x1, y2 - y1
            cls_id = int(cls)
            label = self.class_names[cls_id]
            detections.append({
                'class_id': cls_id,
                'class_name': label,
                'confidence': confidence,
                'bbox': (x1, y1, w, h)
            })

        # ✅ 二次去重（按 IoU 合并重复框）
        detections = self.remove_duplicates(detections, iou_threshold=0.5)

        # 更新统计
        self.cumulative_CM += sum(1 for d in detections if d['class_name'] == "CM")
        self.cumulative_NCM += sum(1 for d in detections if d['class_name'] == "NCM")

        # 输出检测日志
        for det in detections:
            rospy.loginfo(f"检测到 {det['class_name']} | 置信度={det['confidence']:.2f}")

        # 绘制框
        image = self.draw_boxes(image, detections)

        return detections, image

    def draw_boxes(self, image, detections):
        """绘制检测框"""
        for det in detections:
            x, y, w, h = det['bbox']
            label = det['class_name']
            conf = det['confidence']

            color = (0, 255, 0) if label == "CM" else (0, 0, 255)

            cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
            text = f"{label}:{conf:.2f}"
            cv2.putText(image, text, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        return image

    def publish_image(self, image):
        """发布图像到 RViz"""
        msg = self.bridge.cv2_to_imgmsg(image, encoding="bgr8")
        self.pub_image.publish(msg)

    def format_result(self, detections):
        """生成描述文字"""
        cm = sum(1 for d in detections if d['class_name'] == "CM")
        ncm = sum(1 for d in detections if d['class_name'] == "NCM")
        return f"当前检测: CM={cm}, NCM={ncm}"

    def get_statistics(self):
        """累计统计"""
        total = self.cumulative_CM + self.cumulative_NCM
        return {
            "total": total,
            "CM": self.cumulative_CM,
            "NCM": self.cumulative_NCM
        }


def main():
    rospy.init_node("yolov5_service_server")
    server = YOLOv5ServiceServer()
    rospy.spin()


if __name__ == "__main__":
    main()
