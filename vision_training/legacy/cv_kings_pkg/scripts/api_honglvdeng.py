#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# from tts_local import speak
import cv2
import base64
import json
import requests
import time
import sys
import os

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


def call_silicon_cloud(image):
    """调用硅基流动模型识别红绿灯状态，并返回解析后的 JSON 结果"""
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
            "请识别画面中的红绿灯状态，包括红灯、黄灯、绿灯的亮起情况。"
            "请根据亮灯情况判断是否可以继续前行。"
            "输出格式为JSON，仅包含以下字段："
            "{"
            "  'red_light': true/false, "
            "  'yellow_light': true/false, "
            "  'green_light': true/false, "
            "  'can_proceed': true/false"
            "}"
            "请直接输出JSON结果，不要解释过程。"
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
            print("\n===== AI 识别结果 =====")
            print(content)
            print("=======================\n")
            # speak(content)

            # 尝试解析 JSON
            try:
                data = json.loads(content.replace("'", '"'))
                return data
            except Exception as e:
                print(f"[解析异常] {e}")
                return None
        else:
            print(f"[失败] 状态码: {response.status_code}")
            print(response.text)
            return None

    except Exception as e:
        print(f"[异常] {e}")
        return None


def main():
    print("正在启动摄像头…")
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print(f"[错误] 无法打开摄像头 {CAMERA_INDEX}")
        return

    time.sleep(0.5)  # 给摄像头缓冲时间

    # ===== 循环识别直到允许通行 =====
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[错误] 摄像头无法读取画面")
            break

        print(">>> 自动拍照完成！正在上传识别…")
        result = call_silicon_cloud(frame)

        if result is None:
            print("[警告] 识别结果无效，3 秒后重试。")
            time.sleep(3)
            continue

        can_proceed = result.get("can_proceed", False)
        if can_proceed:
            print("✅ 检测结果：可以通行，继续下一个导航点。")
            # speak("可以通行，继续前进。")
            break
        else:
            print("检测结果：红灯亮起，不可通行，3 秒后重试识别。")
            # speak("红灯亮起，请等待。")
            time.sleep(2)

    cap.release()
    print("程序结束。")


if __name__ == "__main__":
    main()

