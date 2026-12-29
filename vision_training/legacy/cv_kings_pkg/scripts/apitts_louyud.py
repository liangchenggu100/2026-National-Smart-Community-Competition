#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
楼宇D火灾隐患识别
楼宇D专用的火灾隐患识别脚本
"""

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
    
    # 优先查找楼宇D的配置
    task_config = config['tasks'].get('louyu_D')
    if not task_config:
        # 如果没有楼宇D配置，使用楼宇配置作为备用
        task_config = config['tasks'].get('louyu')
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

def generate_louyu_report(task_config, variables=None):
    """生成楼宇识别报告"""
    if variables is None:
        variables = {}
    
    # 从配置获取默认值
    parameters = task_config.get('parameters', {})
    
    # 合并变量
    final_vars = {}
    
    # 楼宇名称 - 优先使用传入的名称，否则使用默认
    building_param = parameters.get('building_name', {})
    if 'building_name' in variables:
        final_vars['building_name'] = variables['building_name']
    else:
        # 如果没有传入名称，使用楼宇D的默认名称
        final_vars['building_name'] = building_param.get('default', '楼宇D')
    
    # 火灾隐患数量
    fire_param = parameters.get('fire_hazards_count', {})
    fire_count = variables.get('fire_hazards_count', 
        fire_param.get('default', 5))
    
    # 确保是整数
    try:
        final_vars['fire_hazards_count'] = int(fire_count)
    except:
        final_vars['fire_hazards_count'] = fire_param.get('default', 5)
    
    # 生成文本 - 特别为楼宇D标注
    template = task_config.get('template', '{building_name}发现火灾隐患{fire_hazards_count}个')
    text = template.format(**final_vars)
    
    print(f"[楼宇D识别] 报告: {text}")
    return text, final_vars

def get_user_input(prompt, default_value=""):
    """获取用户输入"""
    if default_value:
        full_prompt = f"{prompt} (默认: {default_value}): "
    else:
        full_prompt = f"{prompt}: "
    
    user_input = input(full_prompt).strip()
    return user_input if user_input else default_value

def main():
    """主函数"""
    print("=" * 50)
    print("楼宇D火灾隐患识别报告TTS生成器")
    print("=" * 50)
    
    # 加载配置
    config = load_config()
    if not config:
        print("✗ 无法加载配置文件，使用默认值")
        # 使用硬编码默认值
        variables = {
            "building_name": "楼宇D",
            "fire_hazards_count": 5
        }
        text = f"{variables['building_name']}发现火灾隐患{variables['fire_hazards_count']}个"
        
        # 直接调用TTS
        print(f"[楼宇D识别] 报告: {text}")
        print("\n正在播报...")
        
        # 简单TTS调用
        from tts_simple import speak
        speak(text)
        return
    
    # 获取楼宇任务配置
    task_config = get_task_config(config, 'louyu_D')
    if not task_config:
        print("✗ 无法获取楼宇D任务配置，使用默认值")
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
        # 如果没有参数，使用交互式输入
        variables = {}
        
        # 从配置获取参数定义
        parameters = task_config.get('parameters', {})
        
        print("请输入以下数据（直接回车使用默认值）:\n")
        
        # 楼宇名称
        building_param = parameters.get('building_name', {})
        building_input = get_user_input(
            building_param.get('description', '楼宇名称'),
            building_param.get('default', '楼宇D')
        )
        if building_input:
            variables['building_name'] = building_input
        
        # 火灾隐患数量
        fire_param = parameters.get('fire_hazards_count', {})
        fire_input = get_user_input(
            fire_param.get('description', '火灾隐患数量'),
            str(fire_param.get('default', 5))
        )
        if fire_input:
            try:
                variables['fire_hazards_count'] = int(fire_input)
            except:
                variables['fire_hazards_count'] = fire_param.get('default', 5)
    
    # 生成报告
    text, report_vars = generate_louyu_report(task_config, variables)
    
    # 播报
    print("\n正在播报...")
    success = speak_tts(text, config)
    
    if success:
        print("✓ 楼宇D识别播报成功")
        
        # 返回结果（可用于其他程序调用）
        result = {
            "success": True,
            "task": "louyu_D",
            "text": text,
            "variables": report_vars,
            "timestamp": json.dumps({}, default=str)
        }
        
        # 输出JSON格式的结果（便于其他程序解析）
        print("\n执行结果:")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        
        return result
    else:
        print("✗ 楼宇D识别播报失败")
        
        result = {
            "success": False,
            "task": "louyu_D",
            "text": text,
            "variables": report_vars,
            "error": "TTS播报失败"
        }
        
        return result

if __name__ == "__main__":
    main()