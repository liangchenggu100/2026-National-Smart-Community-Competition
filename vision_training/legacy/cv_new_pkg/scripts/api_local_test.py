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
# MODEL_NAME = "Qwen/Qwen3-VL-32B-Thinking"
# MODEL_NAME = "Qwen/Qwen2.5-VL-72B-Instruct"
MODEL_NAME = "Qwen/Qwen3-VL-32B-Instruct"


# 获取当前脚本 (api_local_test.py) 所在的文件夹路径
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. 设置【模拟抓拍图】的路径 (根据你的截图)
# 对应文件夹: paishetupian
FAKE_CAMERA_IMAGE_PATH = os.path.join(CURRENT_DIR, "paishetupian", "214430.png")

# 2. 设置【参考图例】的路径 (根据你的截图)
# 对应文件夹: zhunbeitupian
REFERENCE_IMAGE_PATH = os.path.join(CURRENT_DIR, "zhunbeitupian", "205452.png")

# 结果保存路径 (方便你看拼图效果)
SAVE_DIR = os.path.join(CURRENT_DIR, "results")
# ========================================================

def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

def read_image_safe(path):
    """
    安全读取图片函数
    1. 支持中文路径 (你的参考图有中文)
    2. 强制转为3通道彩色 (解决PNG透明通道导致的拼接报错)
    """
    print(f"正在读取: {path}")
    if not os.path.exists(path):
        print(f"[错误] 文件不存在，请检查路径: {path}")
        return None
    try:
        # cv2.IMREAD_COLOR (数字1) 强制读为RGB三通道
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        print(f"[异常] 读取失败: {e}")
        return None

def combine_images_vertical(img_top, img_bottom):
    """垂直拼接：上图(拍摄现场) + 下图(参考图例)"""
    if img_top is None or img_bottom is None:
        return None

    h_top, w_top = img_top.shape[:2]
    h_bot, w_bot = img_bottom.shape[:2]

    # 以“拍摄图”的宽度为基准，缩放“参考图”
    # 这样能保证上面的垃圾桶图片大小不变，下面图例适应它
    scale = w_top / w_bot
    new_h_bot = int(h_bot * scale)
    img_bottom_resized = cv2.resize(img_bottom, (w_top, new_h_bot))

    # 加一条灰色分隔线
    separator = np.full((20, w_top, 3), 128, dtype=np.uint8)

    # 拼接
    combined = cv2.vconcat([img_top, separator, img_bottom_resized])
    return combined

def call_silicon_cloud(image):
    print(f"\n[AI] 正在请求模型: {MODEL_NAME} ...")
    print(f"[AI] 正在上传图片 (尺寸: {image.shape[1]}x{image.shape[0]})...")
    
    try:
        # 压缩一下防止太慢
        h, w = image.shape[:2]
        if h > 1500 or w > 1500:
            scale = 1500 / max(h, w)
            image = cv2.resize(image, (int(w * scale), int(h * scale)))
        
        retval, buffer = cv2.imencode('.jpg', image)
        b64_str = base64.b64encode(buffer).decode('utf-8')

        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }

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
            "max_tokens": 512,
            "temperature": 0.1
        }

        # 设置 90秒 超时
        response = requests.post(API_URL, headers=headers, data=json.dumps(payload), timeout=90)

        if response.status_code == 200:
            res_json = response.json()
            if "choices" in res_json and len(res_json["choices"]) > 0:
                content = res_json["choices"][0]["message"]["content"]
                print("\n===== AI 识别结果 =====")
                print(content)
                print("=======================\n")
            else:
                print(f"[错误] API返回异常: {res_json}")
        else:
            print(f"[失败] 状态码: {response.status_code}")
            print(response.text)

    except Exception as e:
        print(f"[异常] {e}")

def main():
    ensure_dir(SAVE_DIR)

    print(">>> 步骤1: 读取本地图片...")
    img_scene = read_image_safe(FAKE_CAMERA_IMAGE_PATH)
    img_ref = read_image_safe(REFERENCE_IMAGE_PATH)

    if img_scene is None:
        print(f"❌ 未找到拍摄测试图: {FAKE_CAMERA_IMAGE_PATH}")
        return
    if img_ref is None:
        print(f"❌ 未找到参考图例: {REFERENCE_IMAGE_PATH}")
        return

    print(">>> 步骤2: 正在拼合图片...")
    final_image = combine_images_vertical(img_scene, img_ref)
    
    # 保存拼合图以便检查
    timestamp = time.strftime("%H%M%S")
    save_path = os.path.join(SAVE_DIR, f"test_combined_{timestamp}.jpg")
    cv2.imencode('.jpg', final_image)[1].tofile(save_path)
    print(f"✅ 拼合图片已保存至: {save_path}")
    print("   (如果不放心，你可以去这个文件夹打开图片看看拼得对不对)")

    print(">>> 步骤3: 发送 API 请求...")
    call_silicon_cloud(final_image)
    
    print("测试结束。")

if __name__ == "__main__":
    main()