#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from tts_api import speak
import cv2
import base64
import json
import requests
import time
import sys

# ================= 配置区域 =================

API_KEY = "REPLACE_WITH_YOUR_API_KEY"
API_URL = "https://api.siliconflow.cn/v1/chat/completions"
MODEL_NAME = "Qwen/Qwen2.5-VL-72B-Instruct"
CAMERA_INDEX = 0

# ========================================================

def compress_image(image):
    h, w = image.shape[:2]
    if h > 768 or w > 768:
        scale = 768 / max(h, w)
        img_resized = cv2.resize(image, (int(w * scale), int(h * scale)))
        return img_resized
    return image

def parse_json_response(response_text):
    """尝试从响应文本中提取JSON"""
    try:
        # 尝试直接解析整个响应
        return json.loads(response_text.strip())
    except json.JSONDecodeError:
        # 如果失败，尝试从文本中提取JSON部分
        import re
        # 寻找花括号包裹的JSON对象
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
        return None

def call_silicon_cloud(image):
    print(f"\n[AI] 正在请求模型: {MODEL_NAME} ...")
    start_time = time.time()

    try:
        img_processed = compress_image(image)
        retval, buffer = cv2.imencode('.jpg', img_processed)
        b64_str = base64.b64encode(buffer).decode('utf-8')

        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }

        prompt_text = (
            "请识别画面中的楼宇名称（如：星河大厦、雅颂大厦、极光大厦等），"
            "同时判断楼宇上是否有火灾隐患贴纸，并计数火灾隐患的数量。\n"
            "请以JSON格式返回结果，格式如下：\n"
            "{\n"
            '    "building_name": "识别到的楼宇名称",\n'
            '    "fire_hazard_count": 火灾隐患的数量（整数）\n'
            "}\n"
            "注意：\n"
            "1. 如果没有识别到楼宇，building_name设为null\n"
            "2. 如果没有火灾隐患，fire_hazard_count设为0\n"
            "3. 请直接返回JSON，不要有其他解释文字"
        )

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
            "max_tokens": 200,
            "temperature": 0.1
        }

        response = requests.post(API_URL, headers=headers, data=json.dumps(payload), timeout=10)

        if response.status_code == 200:
            res_json = response.json()
            content = res_json["choices"][0]["message"]["content"]
            print("\n===== AI 原始响应 =====")
            print(content)
            print("=======================\n")
            
            # 解析JSON响应
            result = parse_json_response(content)
            
            if result:
                # 提取信息
                building_name = result.get("building_name", "未知楼宇")
                fire_hazard_count = result.get("fire_hazard_count", 0)
                
                # 生成语音输出
                if building_name and building_name.lower() != "null":
                    speech_text = f"{building_name}发现火灾隐患 {fire_hazard_count}个"
                else:
                    speech_text = f"发现火灾隐患 {fire_hazard_count}个"
                
                print(f"解析结果: 楼宇={building_name}, 隐患数量={fire_hazard_count}")
                print(f"语音输出: {speech_text}")
                speak(speech_text)
            else:
                print("[警告] 未能解析JSON响应，使用原始文本")
                speak(content)
                
        else:
            print(f"[失败] 状态码: {response.status_code}")
            print(response.text)

    except Exception as e:
        print(f"[异常] {e}")

def main():
    print("正在启动摄像头…")
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print(f"[错误] 无法打开摄像头 {CAMERA_INDEX}")
        return

    time.sleep(0.5)  # 给摄像头缓冲时间

    ret, frame = cap.read()
    if not ret:
        print("[错误] 摄像头无法读取画面")
        return

    print(">>> 自动拍照完成！正在上传识别…")
    call_silicon_cloud(frame)

    cap.release()
    print("程序结束。")

if __name__ == "__main__":
    main()