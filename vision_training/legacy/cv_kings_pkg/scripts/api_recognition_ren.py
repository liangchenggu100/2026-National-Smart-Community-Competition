#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import cv2
import base64
import json
import requests
import time
import sys
from tts_api import speak

# ================= 配置区域 =================

API_KEY = "REPLACE_WITH_YOUR_API_KEY"
API_URL = "https://api.siliconflow.cn/v1/chat/completions"
MODEL_NAME = "Qwen/Qwen2.5-VL-72B-Instruct"
CAMERA_INDEX = 0

# 当前脚本所在目录（绝对路径）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 非社区人员基准图片的绝对路径（确保 non_community.jpg 放在这个脚本同一目录下）
NON_COMMUNITY_IMG = os.path.join(BASE_DIR, "non_community.jpg")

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
        # 先确认基准图存在
        if not os.path.exists(NON_COMMUNITY_IMG):
            print(f"[错误] 未找到非社区基准图片：{NON_COMMUNITY_IMG}")
            print("请确认 non_community.jpg 放在该脚本同一目录下。")
            return

        # 压缩并编码当前画面
        img_processed = compress_image(image)
        retval, buffer = cv2.imencode('.jpg', img_processed)
        if not retval:
            print("[错误] 当前画面编码失败")
            return

        b64_str = base64.b64encode(buffer).decode('utf-8')

        # ====== 读取非社区人员基准图 ======
        with open(NON_COMMUNITY_IMG, "rb") as f:
            base64_ref = base64.b64encode(f.read()).decode("utf-8")

        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }

        # 提示词
        prompt_text = (
            "你将获得两张图片：\n"
            "第一张是‘非社区人员基准图’，其中的四个人都是非社区人员；\n"
            "第二张是当前监控画面。\n\n"
            "请完成以下分析：\n"
            "1. 判断当前画面中共有多少人。\n"
            "2. 判断其中有多少人与基准图中的非社区人员相同（即为非社区人员）。\n"
            "3. 判断画面中是否有电动车，如果有，请统计电动车数量，并视为‘违停电动车’。\n\n"
            "输出规则：\n"
            "- 若画面同时有人与电动车，输出：“人数 X人，发现 Y 名非社区人员，违停电动车 Z 辆”；\n"
            "- 若只有人，无电动车，输出：“人数 X人，发现 Y 名非社区人员”；\n"
            "- 若只有电动车，无人，输出：“违停电动车 Z 辆”；\n"
            "- 若无人也无电动车，输出：“未发现人员或电动车”。\n\n"
            "请只输出结果句，不要解释。"
        )

        payload = {
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{base64_ref}"}
                        },  # 基准图
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64_str}"}
                        },  # 当前画面
                    ]
                }
            ],
            "max_tokens": 200,
            "temperature": 0.1
        }

        response = requests.post(API_URL, headers=headers,
                                 data=json.dumps(payload), timeout=15)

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
        print("[错误] 无法从摄像头读取画面")
        cap.release()
        return

    # 如需调试，可把当前帧保存下来看看
    cv2.imwrite(os.path.join(BASE_DIR, "debug_frame.jpg"), frame)

    call_silicon_cloud(frame)

    cap.release()
    print("已关闭摄像头。")

if __name__ == "__main__":
    main()
