#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import os

# ================= 1. 引入 TTS 模块 =================
# 必须确保 tts_api.py 在同一目录下
try:
    from tts_api import speak
except ImportError:
    print("❌ 未找到 tts_api.py，无法使用语音功能！")
    # 定义一个兜底函数，防止报错
    def speak(text):
        print(f"[模拟播报]: {text}")
# ===================================================

def run_sign_alert():
    """
    功能：模拟识别到交通标志后的语音播报
    """
    # 这里是你指定的内容
    alert_text = "前方是禁止直行指示牌，播报完毕。"

    print("-" * 30)
    print(f"🤖 触发指令：交通标志提醒")
    print(f"🔊 正在播报：{alert_text}")
    print("-" * 30)

    # 直接调用 TTS 接口
    speak(alert_text)

    # 稍微停顿一下，防止连续调用太快
    time.sleep(1)

if __name__ == "__main__":
    run_sign_alert()