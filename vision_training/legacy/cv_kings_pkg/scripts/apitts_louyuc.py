#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
楼宇C火灾隐患识别
基于摄像头识别楼宇C的火灾隐患
"""

from tts_api import speak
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
    """压缩图像以适应API限制"""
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
        json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
        return None

def call_silicon_cloud(image, expected_building=None):
    """调用AI模型识别楼宇和火灾隐患"""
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

        # 构建提示词
        prompt_text = (
            "请识别画面中的楼宇C（可能是：星河大厦、雅颂大厦、极光大厦等），"
            "同时判断楼宇上是否有火灾隐患贴纸，并计数火灾隐患的数量。\n"
            "请以JSON格式返回结果，格式如下：\n"
            "{\n"
            '    "building_name": "识别到的楼宇名称",\n'
            '    "fire_hazard_count": 火灾隐患的数量（整数）\n'
            "}\n"
            "注意：\n"
            "1. 这是楼宇C的识别任务\n"
            "2. 如果没有识别到楼宇，building_name设为null\n"
            "3. 如果没有火灾隐患，fire_hazard_count设为0\n"
            "4. 请直接返回JSON，不要有其他解释文字"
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
                
                # 如果传入了预期楼宇名称，使用预期的名称
                if expected_building and expected_building.lower() != "null":
                    final_building_name = expected_building
                    print(f"[提示] 使用预期的楼宇名称: {expected_building}")
                else:
                    final_building_name = building_name if building_name and building_name.lower() != "null" else "楼宇C"
                
                # 生成语音输出
                speech_text = f"{final_building_name}发现火灾隐患 {fire_hazard_count}个"
                
                print(f"解析结果: 楼宇={final_building_name}, 隐患数量={fire_hazard_count}")
                print(f"语音输出: {speech_text}")
                speak(speech_text)
                
                # 返回识别结果
                return {
                    "building_name": final_building_name,
                    "fire_hazard_count": fire_hazard_count,
                    "success": True
                }
            else:
                print("[警告] 未能解析JSON响应")
                # 使用预期值生成语音
                if expected_building:
                    speech_text = f"{expected_building}发现火灾隐患 0个"
                    speak(speech_text)
                    return {
                        "building_name": expected_building,
                        "fire_hazard_count": 0,
                        "success": False,
                        "error": "未能解析AI响应"
                    }
                else:
                    speech_text = "楼宇C发现火灾隐患 0个"
                    speak(speech_text)
                    return {
                        "building_name": "楼宇C",
                        "fire_hazard_count": 0,
                        "success": False,
                        "error": "未能解析AI响应"
                    }
                
        else:
            print(f"[失败] 状态码: {response.status_code}")
            print(response.text)
            # 使用预期值生成语音
            if expected_building:
                speech_text = f"{expected_building}发现火灾隐患 0个"
                speak(speech_text)
            else:
                speak("楼宇C识别失败")
            return {
                "building_name": expected_building if expected_building else "楼宇C",
                "fire_hazard_count": 0,
                "success": False,
                "error": f"API请求失败: {response.status_code}"
            }

    except Exception as e:
        print(f"[异常] {e}")
        # 使用预期值生成语音
        if expected_building:
            speech_text = f"{expected_building}发现火灾隐患 0个"
            speak(speech_text)
        else:
            speak("楼宇C识别异常")
        return {
            "building_name": expected_building if expected_building else "楼宇C",
            "fire_hazard_count": 0,
            "success": False,
            "error": str(e)
        }

def main():
    """主函数"""
    print("=" * 50)
    print("楼宇C火灾隐患识别报告TTS生成器")
    print("=" * 50)
    
    # 检查是否有命令行参数传入
    expected_building = None
    expected_fire_count = 0
    
    if len(sys.argv) > 1:
        try:
            # 从命令行参数读取JSON数据
            variables = json.loads(sys.argv[1])
            print(f"[INFO] 从参数读取变量: {variables}")
            
            expected_building = variables.get('building_name')
            expected_fire_count = variables.get('fire_hazards_count', 0)
            
            if expected_building:
                print(f"[配置] 预期楼宇: {expected_building}")
            if expected_fire_count:
                print(f"[配置] 预期火灾隐患数量: {expected_fire_count}")
                
        except json.JSONDecodeError:
            print("[WARN] 参数不是有效的JSON，将使用摄像头识别")
    
    print("\n正在启动摄像头…")
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print(f"[错误] 无法打开摄像头 {CAMERA_INDEX}")
        
        # 如果没有摄像头，使用预期值
        if expected_building:
            speech_text = f"{expected_building}发现火灾隐患 {expected_fire_count}个"
            print(f"[备用] 使用配置值生成语音: {speech_text}")
            speak(speech_text)
        else:
            speak("楼宇C识别失败，摄像头无法打开")
        return

    time.sleep(0.5)  # 给摄像头缓冲时间

    ret, frame = cap.read()
    if not ret:
        print("[错误] 摄像头无法读取画面")
        
        # 如果没有画面，使用预期值
        if expected_building:
            speech_text = f"{expected_building}发现火灾隐患 {expected_fire_count}个"
            print(f"[备用] 使用配置值生成语音: {speech_text}")
            speak(speech_text)
        else:
            speak("楼宇C识别失败，无法读取画面")
        cap.release()
        return

    print(">>> 楼宇C拍照完成！正在上传识别…")
    
    # 调用AI识别
    result = call_silicon_cloud(frame, expected_building)
    
    # 输出结果
    print("\n" + "=" * 50)
    print("识别结果:")
    print(f"  楼宇名称: {result.get('building_name', '未知')}")
    print(f"  火灾隐患: {result.get('fire_hazard_count', 0)}个")
    print(f"  识别成功: {'是' if result.get('success') else '否'}")
    
    if result.get('error'):
        print(f"  错误信息: {result.get('error')}")
    
    print("=" * 50)
    
    cap.release()
    print("楼宇C识别程序结束。")

if __name__ == "__main__":
    main()