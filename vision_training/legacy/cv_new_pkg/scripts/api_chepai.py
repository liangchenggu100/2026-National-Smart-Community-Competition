#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import base64
import json
import requests
import re
import sys

# 尝试导入 TTS
try:
    from tts_api import speak
except ImportError:
    print("❌ 缺少 tts_api.py")
    sys.exit(1)

# ================= 配置 =================
API_KEY = "REPLACE_WITH_YOUR_API_KEY"
API_URL = "https://api.siliconflow.cn/v1/chat/completions"
MODEL_NAME = "Qwen/Qwen2.5-VL-72B-Instruct"

def get_plate_number(image):
    # 1. 压缩图片 (加快上传速度)
    h, w = image.shape[:2]
    if h > 1080: # 限制最大边长
        scale = 1080 / max(h, w)
        image = cv2.resize(image, (int(w * scale), int(h * scale)))

    # 2. 转 Base64
    retval, buffer = cv2.imencode('.jpg', image)
    b64_str = base64.b64encode(buffer).decode('utf-8')

    # 3. 构造请求
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    
    # 核心 Prompt：强制模型只吐出车牌号
    prompt = "识别图中的车牌号（含汉字字母数字）。要求：只输出车牌号码，不要标点，不要废话。"

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_str}"}}
                ]
            }
        ],
        "max_tokens": 50, # 限制返回长度，极大提高速度
        "temperature": 0.01 # 降低随机性，越准越好
    }

    print(">>> 正在识别...")
    try:
        resp = requests.post(API_URL, headers=headers, data=json.dumps(payload), timeout=15)
        if resp.status_code == 200:
            content = resp.json().get("choices", [{}])[0].get("message", {}).get("content", "")
            # 清洗一下，防止有空格或特殊符号
            return re.sub(r"[^\w\u4e00-\u9fa5]", "", content) 
    except Exception as e:
        print(f"API请求失败: {e}")
    return None

def main():
    # 1. 打开摄像头
    cap = cv2.VideoCapture(0) # 0 是默认摄像头
    if not cap.isOpened():
        print("❌ 无法打开摄像头")
        return

    # 简单预热，防止黑屏
    for _ in range(5): cap.read()

    print(">>> 📸 咔嚓！")
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print("❌ 拍照失败")
        return

    # 2. 调用 AI 识别
    plate_num = get_plate_number(frame)

    # 3. 语音播报
    if plate_num:
        # 格式化文本
        text = f"车牌号为{plate_num}，播报完毕"
        print(f"✅ 结果: {text}")
        speak(text)
    else:
        print("⚠️ 未识别到内容")
        speak("未检测到车牌信息")

if __name__ == "__main__":
    main()