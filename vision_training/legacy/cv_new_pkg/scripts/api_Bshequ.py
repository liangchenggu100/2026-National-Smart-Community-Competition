#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import base64
import json
import requests
import os
import numpy as np
import time

# ================= 配置区域 =================
API_KEY = "REPLACE_WITH_YOUR_API_KEY"
API_URL = "https://api.siliconflow.cn/v1/chat/completions"
MODEL_NAME = "Qwen/Qwen3-VL-32B-Instruct"

# 摄像头索引 (保持和 A 街区一致，因为是同一个机器人移动到了B区)
CAMERA_INDEX = 0

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# 参考图路径 (通常是要找同一个嫌疑人，所以路径不变)
REFERENCE_IMAGE_PATH = os.path.join(CURRENT_DIR, "zhunbei1", "stranger_ref.jpg")

# 结果保存路径
SAVE_DIR = os.path.join(CURRENT_DIR, "results")
# 【关键】保持和A街区一样的路径，这样内容会写进同一个文件里
LOG_FILE_PATH = os.path.join(CURRENT_DIR, "results", "patrol_history.txt")
# ========================================================

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

def save_to_log(content):
    ensure_dir(SAVE_DIR)
    time_str = time.strftime("%Y-%m-%d %H:%M:%S")
    log_entry = f"[{time_str}] {content}"
    
    # 使用 'a' 模式追加，这样 A街区 和 B街区 的记录都会在里面
    with open(LOG_FILE_PATH, "a", encoding="utf-8") as f:
        f.write(log_entry + "\n")
    
    print(f"✅ [日志] 已追加保存至: {LOG_FILE_PATH}")

def read_image_safe(path):
    print(f"正在读取参考图: {path}")
    if not os.path.exists(path):
        return None
    try:
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        return None

def combine_images_vertical(img_top, img_bottom):
    if img_top is None or img_bottom is None: return None
    h_top, w_top = img_top.shape[:2]
    h_bot, w_bot = img_bottom.shape[:2]
    scale = w_top / w_bot
    new_h_bot = int(h_bot * scale)
    img_bottom_resized = cv2.resize(img_bottom, (w_top, new_h_bot))
    separator = np.full((20, w_top, 3), 128, dtype=np.uint8)
    return cv2.vconcat([img_top, separator, img_bottom_resized])

def call_silicon_cloud(image):
    print(f"\n[AI] 正在请求模型: {MODEL_NAME} ...")
    
    h, w = image.shape[:2]
    MAX_SIZE = 1280
    if h > MAX_SIZE or w > MAX_SIZE:
        scale = MAX_SIZE / max(h, w)
        image = cv2.resize(image, (int(w * scale), int(h * scale)))

    try:
        retval, buffer = cv2.imencode('.jpg', image)
        b64_str = base64.b64encode(buffer).decode('utf-8')

        headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

        # =================【关键修改点：针对 B 街区的 Prompt】=================
        prompt_text = (
            "这张图片由上下两部分拼接而成：\n"
            "1. 【上半部分】是**B街区**的实时监控画面，画面中可能包含若干个**人形立牌**（代表行人）和车辆。\n"
            "2. 【下半部分】是一张**非社区人员（需排查的目标）的目标参考照片**。\n\n"
            "请扮演智能安保机器人，严格执行以下分析步骤：\n"
            "步骤一：数一数【上半部分】一共有多少个完整的人形立牌。\n"
            "步骤二：寻找与【下半部分】参考照片长相或着装高度相似的人，统计数量。\n"
            "步骤三：检查是否有电动车/自行车违停。\n\n"
            "【输出格式要求】\n"
            "请直接输出一句话用于语音播报，格式严格如下：\n"
            "“B街区发现(X)个行人，其中(Y)名为非社区人员。(有/无)违停电动车。”"
        )
        # =====================================================================

        payload = {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": [{"type": "text", "text": prompt_text}, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_str}"}}]}],
            "max_tokens": 256,
            "temperature": 0.1
        }

        response = requests.post(API_URL, headers=headers, data=json.dumps(payload), timeout=15)

        if response.status_code == 200:
            res_json = response.json()
            if "choices" in res_json and len(res_json["choices"]) > 0:
                content = res_json["choices"][0]["message"]["content"]
                print("\n===== 巡逻机器人报告 (B街区) =====")
                print(content)
                print("==================================\n")
                
                # 保存到同一个日志文件
                save_to_log(content)

            else:
                print(f"[错误] API返回异常: {res_json}")
        else:
            print(f"[失败] 状态码: {response.status_code}")

    except Exception as e:
        print(f"[异常] {e}")

def capture_from_camera():
    print(f"正在打开摄像头 {CAMERA_INDEX} ...")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    
    if not cap.isOpened():
        print(f"❌ 无法打开摄像头 {CAMERA_INDEX}")
        return None

    # 预热一下
    for _ in range(10): cap.read()
    
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print("❌ 摄像头画面获取失败")
        return None
    
    print("✅ 实时画面采集成功")
    return frame

def main():
    ensure_dir(SAVE_DIR)
    
    # 1. 获取实时画面
    img_scene = capture_from_camera()
    
    # 2. 获取参考图
    img_ref = read_image_safe(REFERENCE_IMAGE_PATH)
    
    if img_scene is None or img_ref is None: 
        print("❌ 缺少必要图片，程序结束")
        return

    # 3. 拼接
    final_image = combine_images_vertical(img_scene, img_ref)
    
    # 4. 调用API
    call_silicon_cloud(final_image)

if __name__ == "__main__":
    main()