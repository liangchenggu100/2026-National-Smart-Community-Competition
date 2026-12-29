#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
本地语音合成模块 - 基于 espeak-ng
可以独立运行测试，也可以被其他脚本 import 使用。
"""

import subprocess

def speak(text: str, lang: str = "zh+f2", speed: int = 150, save: bool = False, filename: str = "tts_output.wav"):
    """
    使用 espeak-ng 合成语音
    :param text: 要朗读的文本
    :param lang: 语音语言（如 zh+f2 中文女声，en 英语）
    :param speed: 语速 (默认150)
    :param save: 是否保存为音频文件（True 则输出 .wav）
    :param filename: 输出音频文件名
    """
    if not text or not isinstance(text, str):
        print("[TTS] 无有效文本输入")
        return

    print(f"[TTS] 朗读内容: {text}")

    try:
        # 构建命令
        if save:
            cmd = ["espeak-ng", "-v", lang, "-s", str(speed), "-w", filename, text]
        else:
            cmd = ["espeak-ng", "-v", lang, "-s", str(speed), text]

        subprocess.run(cmd, check=True)

        if save:
            print(f"[TTS] 已保存音频文件: {filename}")

    except FileNotFoundError:
        print("[错误] 未安装 espeak-ng，请运行: sudo apt install espeak-ng")
    except subprocess.CalledProcessError as e:
        print(f"[TTS 错误] {e}")
    except Exception as e:
        print(f"[TTS 异常] {e}")


if __name__ == "__main__":
    # 单独测试模式
    print("正在测试本地 TTS...")
    speak("你好，这是本地语音合成测试。", lang="zh+f2", save=False)
