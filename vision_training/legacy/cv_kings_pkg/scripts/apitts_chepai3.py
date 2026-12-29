#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys
import json
import os
import requests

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

def get_task_config(config, task_name):
    """获取指定任务的配置"""
    if not config or 'tasks' not in config:
        return None
    
    task_config = config['tasks'].get(task_name)
    if not task_config:
        print(f"✗ 在配置文件中找不到任务: {task_name}")
    return task_config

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
            os.system(f"mpg123 -q {audio_file}")
            print("[TTS] 播放结束")
            return True
        else:
            print(f"[TTS 错误] {response.status_code}: {response.text}")
            return False
            
    except Exception as e:
        print(f"[TTS 异常] {e}")
        return False

def generate_license_report(task_config, variables=None):
    """生成车牌识别报告"""
    if variables is None:
        variables = {}
    
    # 从配置获取默认值
    parameters = task_config.get('parameters', {})
    
    # 合并变量
    final_vars = {}
    
    # 停车场编号
    parking_param = parameters.get('parking_lot_number', {})
    final_vars['parking_lot_number'] = variables.get('parking_lot_number', 
        parking_param.get('default', "3"))
    
    # 车牌号
    license_param = parameters.get('license_plate', {})
    final_vars['license_plate'] = variables.get('license_plate', 
        license_param.get('default', "XXXXX"))
    
    # 生成文本
    template = task_config.get('template', '{parking_lot_number}号停车场车牌号为{license_plate}')
    text = template.format(**final_vars)
    
    print(f"[车牌识别] 报告: {text}")
    return text, final_vars

def main():
    """主函数"""
    print("=" * 50)
    print("车辆车牌识别报告TTS生成器")
    print("=" * 50)
    
    # 加载配置
    config = load_config()
    if not config:
        print("✗ 无法加载配置文件，使用默认值")
        # 使用硬编码默认值
        variables = {
            "parking_lot_number": "1",
            "license_plate": "XXXXX"
        }
        text = f"{variables['parking_lot_number']}号停车场车牌号为{variables['license_plate']}"
        
        # 简单TTS（不依赖配置文件）
        from tts_simple import speak
        speak(text)
        return
    
    # 获取车牌识别任务配置
    task_config = get_task_config(config, 'chepai')
    if not task_config:
        print("✗ 无法获取车牌识别任务配置，使用默认值")
        return
    
    # 检查是否有命令行参数传入
    if len(sys.argv) > 1:
        try:
            # 从命令行参数读取JSON数据
            variables = json.loads(sys.argv[1])
            print(f"[INFO] 从参数读取变量: {variables}")
        except json.JSONDecodeError:
            print("[WARN] 参数不是有效的JSON，使用默认值")
            variables = {}
    else:
        # 如果没有参数，直接使用默认值
        variables = {}
    
    # 生成报告
    text, report_vars = generate_license_report(task_config, variables)
    
    # 播报
    print("\n正在播报...")
    success = speak_tts(text, config)
    
    if success:
        print("✓ 车牌识别播报成功")
        
        # 返回结果
        result = {
            "success": True,
            "task": "chepai",
            "text": text,
            "variables": report_vars
        }
        
        # 输出JSON格式的结果
        print("\n执行结果:")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        
        return result
    else:
        print("✗ 车牌识别播报失败")
        
        result = {
            "success": False,
            "task": "chepai",
            "text": text,
            "variables": report_vars,
            "error": "TTS播报失败"
        }
        
        return result

if __name__ == "__main__":
    main()