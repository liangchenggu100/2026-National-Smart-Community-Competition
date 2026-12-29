#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import os
import time
import numpy as np # 需要引入 numpy 处理中文路径

# ================= 配置 =================
CAMERA_INDEX = 0
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_DIR = os.path.join(CURRENT_DIR, "temp_data")
SAVE_NAME = "previous_view.jpg"
# =======================================

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

# 【新增】支持中文路径的图片保存函数
def save_image_safe(path, image):
    try:
        # 使用 imencode + tofile 代替 imwrite
        is_success, im_buf = cv2.imencode(".jpg", image)
        if is_success:
            im_buf.tofile(path)
            return True
        else:
            return False
    except Exception as e:
        print(f"保存异常: {e}")
        return False

def main():
    ensure_dir(SAVE_DIR)
    file_path = os.path.join(SAVE_DIR, SAVE_NAME)

    print(f"正在打开摄像头 {CAMERA_INDEX} ...")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    
    if not cap.isOpened():
        print(f"❌ 无法打开摄像头 {CAMERA_INDEX}")
        return

    # 预热摄像头
    for _ in range(10):
        cap.read()
    
    ret, frame = cap.read()
    cap.release()

    if ret:
        # 使用安全保存函数
        if save_image_safe(file_path, frame):
            print(f"✅ [步骤1完成] 第一张照片已保存: {file_path}")
            print("请移动机器人到下一个位置，然后运行第二个脚本。")
        else:
            print(f"❌ [保存失败] 可能是路径权限或编码问题: {file_path}")
    else:
        print("❌ [错误] 摄像头拍摄失败")

if __name__ == "__main__":
    main()