#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
改进版 TTS 播报模块
- 保持原接口不变：speak(text)
- 自动重试机制
- 输出详细日志
- 检测语音文件是否为空
- 防止静音
"""

import requests
import json
import os
import time

# ================= 配置区域 =================
API_KEY = "REPLACE_WITH_YOUR_API_KEY" 
API_URL = "https://api.siliconflow.cn/v1/audio/speech"

MODEL_NAME = "fnlp/MOSS-TTSD-v0.5"
VOICE_ID = "fnlp/MOSS-TTSD-v0.5:anna" 
# ===========================================


def speak(text):
    """将文本转换为语音并播放"""
    if not text or len(text.strip()) == 0:
        print("[TTS] ⚠️ 空文本，跳过播报")
        return

    text = text.strip()
    if not text.endswith(("。", "！", "？", ".", "!", "?", "”", '"')):
        text += "。"

    formatted_text = text

    print(f"[TTS] 正在合成语音: {formatted_text[:20]}...")
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL_NAME,
        "input": formatted_text,
        "voice": VOICE_ID,
        "response_format": "mp3",
        "sample_rate": 32000,
        "stream": False,
        "speed": 1.0,
        "gain": 0.0,
        "temperature":0.1
    }

    audio_file = "/tmp/ros_speech_moss.mp3"

    # ========== 自动重试机制 ==========
    for attempt in range(2):
        try:
            response = requests.post(API_URL, headers=headers, json=payload, timeout=20)
            if response.status_code == 200:
                with open(audio_file, "wb") as f:
                    f.write(response.content)

                # 检查文件是否非空
                if os.path.getsize(audio_file) < 2000:
                    print("[TTS] ⚠️ 音频文件过短，可能生成失败")
                    continue

                print("[TTS] 播放中...")
                ret = os.system(f"mpg123 -q {audio_file}")
                if ret != 0:
                    print("[TTS] ⚠️ 播放失败，请确认已安装 mpg123")
                else:
                    print("[TTS] 播放结束 ✓")
                return  # 成功后退出
            else:
                print(f"[TTS 错误] 状态码 {response.status_code}: {response.text}")
        except Exception as e:
            print(f"[TTS 异常] 第 {attempt + 1} 次尝试失败: {e}")
            time.sleep(1.5)

    print("[TTS] ❌ 所有尝试均失败，播报未完成。")


if __name__ == "__main__":
    speak("你好，这是一条改进版语音合成测试。")
