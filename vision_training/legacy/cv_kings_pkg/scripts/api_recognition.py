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
#MODEL_NAME = "Qwen/Qwen2.5-VL-72B-Instruct"
MODEL_NAME = "Qwen/Qwen3-VL-32B-Thinking"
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
	    "请分析画面中的垃圾桶：\n"
	    "1. 判断垃圾桶的类型（可回收 / 厨余 / 有害 / 其他）。\n"
	    "2. 判断垃圾桶盖子是打开还是关闭。\n"
	    "3. 判断贴在垃圾桶上的图片或文字表示的垃圾是什么（例如：饼干、医用棉签、废电脑、过期化妆品等）。\n"
	    "4. 根据垃圾内容与垃圾桶类型，判断投放是否正确。\n\n"
	    "请严格按照以下格式输出，不要多余解释：\n"
	    "“(可回收/厨余/有害/其他)垃圾桶状态为(打开/关闭)，垃圾桶里的垃圾为XX，投放(正确/错误)”"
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

