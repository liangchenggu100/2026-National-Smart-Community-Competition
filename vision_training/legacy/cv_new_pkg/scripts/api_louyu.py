#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import base64
import json
import requests
import time
import os
import numpy as np
import re

# ================= 1. 引入 TTS 模块 =================
# 必须确保 tts_api.py 在同一目录下
try:
    from tts_api import speak
except ImportError:
    print("❌ 未找到 tts_api.py，将无法进行语音播报！")
    # 定义一个空函数防止报错
    def speak(text):
        print(f"[语音缺失]: {text}")
# ===================================================

# ================= 配置区域 =================
API_KEY = "REPLACE_WITH_YOUR_API_KEY"
API_URL = "https://api.siliconflow.cn/v1/chat/completions"
# 推荐使用 72B 模型，同时具备OCR和物体检测能力
MODEL_NAME = "Qwen/Qwen2.5-VL-72B-Instruct" 
CAMERA_INDEX = 0

# 获取当前脚本所在的文件夹路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# 结果保存路径
SAVE_DIR = os.path.join(CURRENT_DIR, "results_fire")
# ========================================================

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

# 支持中文路径的保存函数
def save_image_safe(path, image):
    try:
        is_success, im_buf = cv2.imencode(".jpg", image)
        if is_success:
            im_buf.tofile(path)
            return True
    except Exception as e:
        print(f"保存失败: {e}")
    return False

def compress_image(image, max_size=1280):
    h, w = image.shape[:2]
    if h > max_size or w > max_size:
        scale = max_size / max(h, w)
        img_resized = cv2.resize(image, (int(w * scale), int(h * scale)))
        return img_resized
    return image

def call_silicon_cloud(image):
    print(f"\n[AI] 正在请求模型: {MODEL_NAME} ...")

    try:
        img_processed = compress_image(image)
        retval, buffer = cv2.imencode('.jpg', img_processed)
        b64_str = base64.b64encode(buffer).decode('utf-8')

        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }

        # ================= 核心 Prompt：楼宇与火灾识别 =================
        prompt_text = (
            "请分析这张图片，完成以下两个任务：\n"
            "1. **读取文字**：识别楼宇/建筑物上的文字名称（例如：科技大厦、A栋宿舍等）。\n"
            "2. **统计火焰**：数一数画面中有几个**火焰图标/火灾贴纸**。\n\n"
            "**输出要求**：\n"
            "1. 请严格按照此模板输出一句话：\n"
            "   “**(楼宇名称)发现火灾隐患(数字)个**”\n"
            "2. 示例：\n"
            "   - 如果楼名叫'实验楼'，有3个火苗，输出：“实验楼发现火灾隐患3个”\n"
            "   - 如果没看到名字，称呼为'当前楼宇'。\n"
            "   - 如果没看到火苗，输出：“(楼宇名称)未发现火灾隐患”。\n"
            "3. 不要输出任何Markdown标记、背景描述或额外废话。"
        )
        # ==========================================================

        payload = {
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_str}"}}
                    ]
                }
            ],
            "max_tokens": 100,
            "temperature": 0.1
        }

        response = requests.post(API_URL, headers=headers, data=json.dumps(payload), timeout=15)

        if response.status_code == 200:
            res_json = response.json()
            if "choices" in res_json and len(res_json["choices"]) > 0:
                content = res_json["choices"][0]["message"]["content"]

                print("\n===== AI 识别结果 =====")
                print(content)
                print("=======================\n")

                # 1. 文本清洗：去除括号、Markdown加粗、多余标点
                content_pure = re.sub(r"[()（）\[\]【】`*]", "", content).strip()

                # 2. 调用 TTS 播报
                speak(content_pure)

            else:
                print(f"[错误] API返回异常: {res_json}")
        else:
            print(f"[失败] 状态码: {response.status_code}")
            print(response.text)

    except Exception as e:
        print(f"[异常] {e}")

def main():
    ensure_dir(SAVE_DIR)

    print("正在启动摄像头…")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[错误] 无法打开摄像头 {CAMERA_INDEX}")
        return

    # 预热摄像头
    print(">>> 摄像头预热中...")
    for _ in range(15): 
        cap.read()
        time.sleep(0.05)

    print("\n>>> 3秒后拍照，请对准楼宇和火焰贴纸！")
    time.sleep(1)
    print(">>> 2...")
    time.sleep(1)
    print(">>> 1... 📸")

    ret, frame = cap.read()
    if not ret:
        print("[错误] 摄像头无法读取画面")
        return

    timestamp = time.strftime("%H%M%S")

    # 保存抓拍图
    save_path = os.path.join(SAVE_DIR, f"fire_scan_{timestamp}.jpg")
    if save_image_safe(save_path, frame):
        print(f">>> 图片已保存至: {save_path}")

    print(">>> 正在上传识别…")
    call_silicon_cloud(frame)

    cap.release()
    print("程序结束。")

if __name__ == "__main__":
    main()