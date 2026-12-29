#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import base64
import json
import requests
import os
import numpy as np
import time
import re

# 尝试导入 TTS
try:
    from tts_api import speak
except ImportError:
    def speak(text):
        print(f"[语音播报]: {text}")

# ================= 配置区域 =================
API_KEY = "REPLACE_WITH_YOUR_API_KEY"
API_URL = "https://api.siliconflow.cn/v1/chat/completions"

# 【模型 1】视觉大模型：负责看图数数 (VL)
VISION_MODEL = "Qwen/Qwen3-VL-32B-Instruct" 

# 【模型 2】文本小模型：负责总结日志和组织语言 (纯文本，速度极快)
# 也可以换成 deepseek-ai/DeepSeek-V3 或 Qwen/Qwen2.5-7B-Instruct (免费且快)
TEXT_MODEL = "Qwen/Qwen2.5-7B-Instruct" 

CAMERA_INDEX = 0
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
TEMP_DIR = os.path.join(CURRENT_DIR, "temp_data")
PREV_IMG_PATH = os.path.join(TEMP_DIR, "previous_view.jpg")
RESULT_DIR = os.path.join(CURRENT_DIR, "results_bikes")
LOG_FILE_PATH = os.path.join(CURRENT_DIR, "results", "patrol_history.txt")
# ===========================================

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

def read_image_safe(path):
    if not os.path.exists(path): return None
    try:
        return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except: return None

def read_history_log():
    if not os.path.exists(LOG_FILE_PATH): return "无历史记录"
    try:
        with open(LOG_FILE_PATH, "r", encoding="utf-8") as f:
            content = f.read().strip()
            return content if content else "历史记录为空"
    except: return "读取失败"

def compress_image(image, max_size=1280):
    h, w = image.shape[:2]
    if h > max_size or w > max_size:
        scale = max_size / max(h, w)
        return cv2.resize(image, (int(w * scale), int(h * scale)))
    return image

def combine_images_horizontal(img_left, img_right):
    if img_left is None or img_right is None: return None
    h1, w1 = img_left.shape[:2]
    h2, w2 = img_right.shape[:2]
    if h1 != h2:
        img_right = cv2.resize(img_right, (int(w2 * h1 / h2), h1))
    separator = np.full((h1, 10, 3), 128, dtype=np.uint8)
    return cv2.hconcat([img_left, separator, img_right])

# ================= 第一阶段：视觉识别 (只输出数据) =================
def stage1_vision_analysis(image):
    print(f"\n[AI-Step1] 正在进行视觉识别 ({VISION_MODEL})...")
    
    img_processed = compress_image(image)
    retval, buffer = cv2.imencode('.jpg', img_processed)
    b64_str = base64.b64encode(buffer).decode('utf-8')

    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

    # Prompt 极其精简，减少生成token，加快速度
    prompt_text = (
        "这两张图是水平拼接的全景图（中间有重叠）。请作为视觉计数器：\n"
        "1. 计算去重后的**电动车总数**。\n"
        "2. 计算**倒伏（倒地）**的车辆数量。\n"
        "**请只输出JSON格式结果，不要任何废话**。格式：\n"
        "{\"total\": 数字, \"fallen\": 数字}"
    )

    payload = {
        "model": VISION_MODEL,
        "messages": [
            {
                "role": "user", 
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_str}"}}
                ]
            }
        ],
        "max_tokens": 50, # 限制输出长度，防止废话，极大提高速度
        "temperature": 0.1
    }

    try:
        response = requests.post(API_URL, headers=headers, data=json.dumps(payload), timeout=60)
        if response.status_code == 200:
            content = response.json()["choices"][0]["message"]["content"]
            # 清洗一下，防止模型加了 ```json ... ```
            clean_content = re.sub(r"```json|```", "", content).strip()
            print(f"✅ 视觉数据: {clean_content}")
            return clean_content
        else:
            print(f"[视觉API错误] {response.text}")
            return "{\"total\": 0, \"fallen\": 0}" # 兜底
    except Exception as e:
        print(f"[视觉异常] {e}")
        return "{\"total\": 0, \"fallen\": 0}"

# ================= 第二阶段：文本总结 (生成汇报词) =================
def stage2_text_summary(vision_data, history_logs):
    print(f"\n[AI-Step2] 正在生成汇报词 ({TEXT_MODEL})...")

    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

    prompt_text = (
        "你是指挥中心的语音播报员。请根据以下两份数据，生成一段简练流畅的汇报词。\n\n"
        f"【数据1：历史巡逻日志】\n{history_logs}\n\n"
        f"【数据2：当前视觉传感器数据】\n{vision_data}\n\n"
        "**任务要求**：\n"
        "1. 先总结历史日志中 A街区 和 B街区 的违停情况。\n"
        "2. 再汇报当前电动车停放区的车辆总数和倒伏数量。\n"
        "3. 直接输出一句话，口语化，不要Markdown，不要分段。\n"
        "**格式参考**：\n"
        "“回顾记录，A街区发现违停N处，B街区正常。当前扫描区域共有电动车X辆，其中Y辆倒伏，请及时处理。”"
    )

    payload = {
        "model": TEXT_MODEL,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": 200,
        "temperature": 0.3
    }

    try:
        # 文本模型响应极快，通常 < 2秒
        response = requests.post(API_URL, headers=headers, data=json.dumps(payload), timeout=15)
        if response.status_code == 200:
            content = response.json()["choices"][0]["message"]["content"]
            print(f"\n🗣️ 最终汇报: {content}\n")
            return content
        else:
            print(f"[文本API错误] {response.text}")
            return "系统错误，无法生成汇报。"
    except Exception as e:
        print(f"[文本异常] {e}")
        return "网络异常。"

def main():
    ensure_dir(RESULT_DIR)
    
    print(">>> [Step 2] 流程开始")
    # 1. 读图
    img_prev = read_image_safe(PREV_IMG_PATH)
    if img_prev is None:
        print(f"❌ 找不到上一张图，请先运行 Step 1！路径: {PREV_IMG_PATH}")
        return

    # 2. 拍摄
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("❌ 摄像头打开失败")
        return
    for _ in range(5): cap.read()
    ret, img_curr = cap.read()
    cap.release()
    if not ret: return

    # 3. 拼接
    combined_img = combine_images_horizontal(img_prev, img_curr)
    
    # 保存拼接图
    ts = time.strftime("%H%M%S")
    cv2.imencode(".jpg", combined_img)[1].tofile(os.path.join(RESULT_DIR, f"scan_{ts}.jpg"))

    # ==========================
    # 🚀 并行流水线处理
    # ==========================
    
    # 1. 视觉识别 (耗时较长，但只输出数字)
    vision_json_str = stage1_vision_analysis(combined_img)
    
    # 2. 读取文本 (瞬间完成)
    history_str = read_history_log()
    
    # 3. 文本生成 (耗时极短，合成最终话术)
    final_report = stage2_text_summary(vision_json_str, history_str)
    
    # 4. 播报
    speak(final_report)

if __name__ == "__main__":
    main()