#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
车牌识别TTS生成器 - 1号停车位
"""

import sys
import json
import os
import requests
import subprocess
import time

# 配置文件路径
CONFIG_FILE = "tts_tasks_config.json"

def load_config():
    """加载总配置文件"""
    try:
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            config = json.load(f)
        return config
    except FileNotFoundError:
        print(f"✗ 配置文件 {CONFIG_FILE} 不存在")
        return None
    except json.JSONDecodeError:
        print(f"✗ 配置文件 {CONFIG_FILE} 格式错误")
        return None

def speak_tts(text, config):
    """调用TTS API进行语音合成"""
    if not text or len(text.strip()) == 0:
        return False
    
    # 文本处理
    text = text.strip()
    
    # 如果结尾没有标点，加上句号
    if not text.endswith(("。", "！", "？", ".", "!", "?")):
        text += "。"
    
    # 添加[S1]标签
    text = f"[S1]{text}"
    
    print(f"[TTS] 播报文本: {text}")
    
    # 获取TTS配置
    tts_config = config.get('tts_config', {})
    
    if not tts_config.get('api_key'):
        print("[TTS 错误] 缺少API密钥配置")
        return False
    
    headers = {
        "Authorization": f"Bearer {tts_config.get('api_key', '')}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": tts_config.get('model_name', 'fnlp/MOSS-TTSD-v0.5'),
        "input": text,
        "voice": tts_config.get('voice_id', 'fnlp/MOSS-TTSD-v0.5:anna'),
        "response_format": "mp3",
        "sample_rate": 32000,
        "stream": False,
        "speed": 1.0,
        "gain": 0.0
    }
    
    try:
        response = requests.post(
            tts_config.get('api_url', 'https://api.siliconflow.cn/v1/audio/speech'),
            headers=headers,
            json=payload,
            timeout=15
        )
        
        if response.status_code == 200:
            audio_file = tts_config.get('audio_file', '/tmp/ros_speech_moss.mp3')
            with open(audio_file, "wb") as f:
                f.write(response.content)
            
            print("[TTS] 播放中...")
            
            # 尝试不同的播放方式
            try:
                # 方法1: 使用mpg123并等待完成
                cmd = ["mpg123", "-q", audio_file]
                result = subprocess.run(cmd, capture_output=True, text=True)
                if result.returncode != 0:
                    print(f"[TTS 播放警告] mpg123返回码: {result.returncode}")
                
                # 估计音频播放时间（按平均语速）
                audio_length = len(text) / 5 + 2  # 简单估算：每5个字符1秒 + 2秒缓冲
                time.sleep(min(audio_length, 10))  # 最多等待10秒
                
            except FileNotFoundError:
                # 方法2: 如果mpg123不存在，尝试其他播放器
                print("[TTS 警告] mpg123未找到，尝试其他播放方式")
                os.system(f"aplay {audio_file} 2>/dev/null || cat {audio_file} >/dev/null")
                time.sleep(5)
            
            print("[TTS] 播放结束")
            return True
        else:
            print(f"[TTS 错误] {response.status_code}: {response.text}")
            return False
            
    except Exception as e:
        print(f"[TTS 异常] {e}")
        return False

def main():
    """主函数"""
    print("=" * 50)
    print("车牌识别TTS生成器 - 1号停车位")
    print("=" * 50)
    
    print("[START] 脚本开始执行")
    
    # 加载配置
    config = load_config()
    
    # 检查命令行参数
    if len(sys.argv) > 1:
        try:
            variables = json.loads(sys.argv[1])
            print(f"[INFO] 从参数读取变量: {variables}")
            
            parking_spot = variables.get('parking_spot', 1)
            plate_number = variables.get('plate_number', '未知车牌')
            
        except json.JSONDecodeError:
            print("[WARN] 参数不是有效的JSON，使用默认值")
            parking_spot = 1
            plate_number = "苏Q I07V9"
    else:
        # 如果没有参数，使用默认值
        parking_spot = 1
        plate_number = "苏Q I07V9"
    
    # 生成播报文本
    text = f"第{parking_spot}号停车位的车牌是{plate_number}"
    print(f"[车牌识别] 报告: {text}")
    
    # 如果没有配置文件，使用简单播报
    if not config:
        print("[WARN] 无配置文件，使用简单播报")
        # 这里可以添加简单的TTS替代方案
        print(f"[模拟TTS] {text}")
        time.sleep(3)  # 模拟播放时间
        success = True
    else:
        # 播报
        print("\n正在播报...")
        success = speak_tts(text, config)
    
    if success:
        print("✓ 车牌识别播报成功")
        
        # 额外等待，确保音频完全播放
        print("[等待] 确保音频完全结束...")
        time.sleep(2)
        
        # 返回结果
        result = {
            "success": True,
            "task": "chepai",
            "parking_spot": parking_spot,
            "plate_number": plate_number,
            "text": text
        }
        
        print("\n执行结果:")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        
        print("[END] 脚本执行完成")
        return result
    else:
        print("✗ 车牌识别播报失败")
        
        result = {
            "success": False,
            "task": "chepai",
            "error": "TTS播报失败"
        }
        
        print("[END] 脚本执行完成（失败）")
        return result

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 程序被用户中断")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ 程序异常: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)