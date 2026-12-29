#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import cv2
import sys
import json

# ========= 固定路径（根据你自己的路径改）=========
INPUT_IMAGE_PATH = "/home/mowen/newznzc_ws/src/cv_kings_pkg/scripts/debug_frame.jpg"
OUTPUT_IMAGE_PATH = "/home/mowen/newznzc_ws/src/cv_kings_pkg/scripts/output_marked.jpg"


def mark_image(num_boxes, boxes):
    """
    在固定的输入图片上画框，并保存到固定的输出路径。

    参数：
        num_boxes (int): 框的数量
        boxes (list[tuple]): 每个元素为 (x1, y1, x2, y2)，像素坐标

    返回：
        bool: True 表示成功，False 表示失败
    """

    # 简单检查
    if not isinstance(num_boxes, int) or num_boxes <= 0:
        print("错误：num_boxes 必须是正整数")
        return False

    if not isinstance(boxes, (list, tuple)) or len(boxes) < num_boxes:
        print("错误：boxes 列表长度必须 >= num_boxes，当前 len(boxes) =", len(boxes))
        return False

    # ========= 读取图片 =========
    input_image_path = INPUT_IMAGE_PATH
    output_image_path = OUTPUT_IMAGE_PATH

    if not os.path.isfile(input_image_path):
        print(f"错误：找不到输入图片：{input_image_path}")
        return False

    image = cv2.imread(input_image_path, cv2.IMREAD_COLOR)
    if image is None:
        print(f"错误：无法读取图片：{input_image_path}")
        return False

    h, w = image.shape[:2]

    # ========= 画框 =========
    color = (0, 0, 255)  # 红色 (BGR)
    thickness = 2

    for i in range(num_boxes):
        try:
            x1, y1, x2, y2 = boxes[i]
        except Exception as e:
            print(f"错误：第 {i+1} 个框数据异常：{boxes[i]}，{e}")
            continue

        # 边界检查
        x1 = max(0, min(int(x1), w - 1))
        x2 = max(0, min(int(x2), w - 1))
        y1 = max(0, min(int(y1), h - 1))
        y2 = max(0, min(int(y2), h - 1))

        if x2 <= x1 or y2 <= y1:
            print(f"警告：第 {i+1} 个框无效，跳过：({x1}, {y1}, {x2}, {y2})")
            continue

        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

    # ========= 创建输出目录 =========
    out_dir = os.path.dirname(output_image_path)
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir, exist_ok=True)

    # ========= 保存 =========
    ok = cv2.imwrite(output_image_path, image)
    if not ok:
        print(f"错误：无法保存输出图片：{output_image_path}")
        return False

    print(f"✅ 已保存标注后的图片：{output_image_path}")
    return True


# 方便单独运行测试
def main():
    # 示例：1 个框
    num_boxes = 1
    boxes = [
        (242, 80, 438, 520),
    ]
    mark_image(num_boxes, boxes)


# ============ 新增命令行调用支持 ============
if __name__ == "__main__":
    """
    支持两种调用方式：
    1️⃣ 手动测试：直接 python3 draw.py
    2️⃣ 外部脚本调用（AI自动）：python3 draw.py 2 '[[297,351,498,1080],[1098,416,1223,1080]]'
    """
    if len(sys.argv) == 3:
        try:
            num_boxes = int(sys.argv[1])
            boxes = json.loads(sys.argv[2])
            mark_image(num_boxes, boxes)
        except Exception as e:
            print(f"命令行参数解析失败：{e}")
            print("用法：python3 draw.py <num_boxes> '<json_box_list>'")
    else:
        main()
