#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os

# ================= 配置区域 =================
# 语速 (建议 150-180)
SPEED = 170
# 语言 ('zh' 为中文, 'en' 为英文)
LANG = 'zh'
# ===========================================

def speak(text):
    """
    终极方案：直接调用系统命令 espeak
    优点：只要终端能响，这个就能响，不依赖 pyttsx3 库
    """
    if not text or len(text.strip()) == 0:
        return

    print(f"[本地TTS] 播报: {text}")

    # 清洗文本：去除可能破坏命令行的特殊字符
    safe_text = text.replace('"', '').replace("'", "").replace("\n", " ")

    # 组装命令
    # -v: 语言
    # -s: 语速
    # stdout > /dev/null: 屏蔽多余的终端输出
    cmd = f'espeak -v {LANG} -s {SPEED} "{safe_text}" --stdout | aplay -q'

    # 尝试执行
    # 方法 A: 使用 aplay 播放 (延迟更低)
    ret = os.system(cmd)

    # 如果方法 A 没声音，尝试方法 B (直接由 espeak 播放)
    if ret != 0:
        cmd_fallback = f'espeak -v {LANG} -s {SPEED} "{safe_text}"'
        os.system(cmd_fallback)

if __name__ == "__main__":
    speak("你好，这是直接调用系统指令的语音测试，应该可以听到声音了。")