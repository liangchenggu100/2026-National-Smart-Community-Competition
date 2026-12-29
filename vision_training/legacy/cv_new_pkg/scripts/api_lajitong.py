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
MODEL_NAME = "Qwen/Qwen3-VL-32B-Instruct" 
CAMERA_INDEX = 0

# 获取当前脚本所在的文件夹路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# 图片路径
REFERENCE_IMAGE_PATH = os.path.join(CURRENT_DIR, "zhunbeitupian", "205452.png")

# 结果保存路径
SAVE_DIR = os.path.join(CURRENT_DIR, "test_captures")
# ========================================================

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

def compress_image(image, max_size=1280):
    h, w = image.shape[:2]
    if h > max_size or w > max_size:
        scale = max_size / max(h, w)
        img_resized = cv2.resize(image, (int(w * scale), int(h * scale)))
        return img_resized
    return image

def combine_with_reference_vertical(current_frame, ref_path):
    print(f"正在读取参考图: {ref_path}")
    
    if not os.path.exists(ref_path):
        print(f"[警告] 参考图文件未找到！请检查文件名是否完全一致。")
        return current_frame, False

    try:
        # 使用 imdecode 读取中文路径
        ref_img = cv2.imdecode(np.fromfile(ref_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"[错误] 读取参考图异常: {e}")
        ref_img = None

    if ref_img is None:
        print("[警告] 无法解码参考图，将仅使用摄像头画面。")
        return current_frame, False

    h_curr, w_curr = current_frame.shape[:2]
    h_ref, w_ref = ref_img.shape[:2]

    # 调整宽度一致
    scale = w_curr / w_ref
    new_h = int(h_ref * scale)
    ref_resized = cv2.resize(ref_img, (w_curr, new_h))

    # 分隔线
    separator = np.full((15, w_curr, 3), 128, dtype=np.uint8)

    # 垂直拼接
    try:
        combined_img = cv2.vconcat([current_frame, separator, ref_resized])
        return combined_img, True
    except Exception as e:
        print(f"[拼接失败] 格式不匹配: {e}")
        return current_frame, False

def call_silicon_cloud(image, is_combined=False):
    print(f"\n[AI] 正在请求模型: {MODEL_NAME} ...")
    
    try:
        img_processed = compress_image(image)
        retval, buffer = cv2.imencode('.jpg', img_processed)
        b64_str = base64.b64encode(buffer).decode('utf-8')

        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }

        # 整理了 Prompt 格式，防止缩进错误
        if is_combined:
            prompt_text = (
                "这张图片由上下两部分拼接而成：\n"
            "1. 【上半部分】是现场拍摄画面，**并排摆放着4个分类垃圾桶**。\n"
            "2. 【下半部分】是标准的垃圾分类参考图例（包含垃圾图片和名称）。\n\n"
            "请严格按照**从左到右**的顺序，依次分析画面中的这4个垃圾桶，并执行以下步骤：\n"
            "1. **识别类型**：根据颜色和标志判断垃圾桶类型（可回收/厨余/有害/其他）。\n"
            "2. **识别状态**：判断黑色盖子是打开还是关闭。默认为打开。\n"
            "   请直接判断：**彩色桶身的上方，是否覆盖着一个黑色的盖子？**\n"
            "   - **【关闭】**：**是**。能明显看到一块黑色的盖子平铺在桶口上，挡住了下面。\n"
            "   - **【打开】**：**否**。桶身上方**没有**平铺的黑色盖子（盖子可能竖立、可能翻到背后看不见），导致桶口暴露在外。\n"
            "3. **识别垃圾**：仔细看该垃圾桶上是否贴有垃圾图片。如果有，请在【下半部分参考图】中找到完全一样的图片，并读取其名称；如果没有贴图片，则记为“无”。\n"
            "4. **判断对错**：如果贴了垃圾图片，判断该垃圾是否属于该垃圾桶的类型。\n\n"
            "【输出要求】：\n"
            "请输出**四行**文字，分别对应从左到右的四个垃圾桶，严格遵守以下格式，不要包含Markdown标记或多余解释：\n"
            "“(类型)垃圾桶状态为(打开/关闭)，垃圾桶里的垃圾为(垃圾名称/无)，投放(正确/错误/无)”\n"
            "“(类型)垃圾桶状态为(打开/关闭)，垃圾桶里的垃圾为(垃圾名称/无)，投放(正确/错误/无)”\n"
            "“(类型)垃圾桶状态为(打开/关闭)，垃圾桶里的垃圾为(垃圾名称/无)，投放(正确/错误/无)”\n"
            "“(类型)垃圾桶状态为(打开/关闭)，垃圾桶里的垃圾为(垃圾名称/无)，投放(正确/错误/无)”"
            )
        else:
            # 如果没拼图，用备用 Prompt
            prompt_text = "请描述画面中的垃圾桶状态。"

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
            "max_tokens": 256,
            "temperature": 0.1
        }

        response = requests.post(API_URL, headers=headers, data=json.dumps(payload), timeout=60)

        if response.status_code == 200:
            res_json = response.json()
            if "choices" in res_json and len(res_json["choices"]) > 0:
                content = res_json["choices"][0]["message"]["content"]
                
                print("\n===== AI 识别结果 =====")
                print(content)
                print("=======================\n")
                content_pure = re.sub(r"[()（）\[\]【】]", "", content)
                
                # 播报清洗后的文本
                speak(content_pure)
                
                
                # ===================================================
                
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
    for _ in range(10): cap.read()
    
    time.sleep(1.0)
    ret, frame = cap.read()
    if not ret:
        print("[错误] 摄像头无法读取画面")
        return
    
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    
    # 合成图片
    print(">>> 准备处理图片...")
    final_image, is_combined = combine_with_reference_vertical(frame, REFERENCE_IMAGE_PATH)

    # 保存合成图
    save_path = os.path.join(SAVE_DIR, f"scan_{timestamp}.jpg")
    is_success, im_buf = cv2.imencode(".jpg", final_image)
    if is_success:
        im_buf.tofile(save_path)
        print(f">>> 图片已保存至: {save_path}")
    else:
        print("图片编码保存失败")

    print(">>> 正在上传识别…")
    call_silicon_cloud(final_image, is_combined)

    cap.release()
    print("程序结束。")

if __name__ == "__main__":
    main()
