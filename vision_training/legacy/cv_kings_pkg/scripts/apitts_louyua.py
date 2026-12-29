#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
楼宇火灾隐患识别
基于摄像头识别 + TTS播报（修改为第一个代码的风格）
"""
from tts_api import speak  # 改为和第一个代码一样的tts_api调用
import sys
import json
import os
import cv2
import time

# ================= 配置区域（和第一个代码对齐） =================
CAMERA_INDEX = 0
# ================================================================

# 配置文件路径（保留原有配置逻辑）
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

def get_user_input(prompt, default_value=""):
    """获取用户输入（调整到main函数之前）"""
    if default_value:
        full_prompt = f"{prompt} (默认: {default_value}): "
    else:
        full_prompt = f"{prompt}: "
    
    user_input = input(full_prompt).strip()
    return user_input if user_input else default_value

def generate_louyu_report(task_config, variables=None):
    """生成楼宇识别报告（保留原有逻辑）"""
    if variables is None:
        variables = {}
    
    # 从配置获取默认值
    parameters = task_config.get('parameters', {})
    
    # 合并变量
    final_vars = {}
    
    # 楼宇名称
    building_param = parameters.get('building_name', {})
    final_vars['building_name'] = variables.get('building_name', 
        building_param.get('default', '艺术大厦'))
    
    # 火灾隐患数量
    fire_param = parameters.get('fire_hazards_count', {})
    fire_count = variables.get('fire_hazards_count', 
        fire_param.get('default', 5))
    
    # 确保是整数
    try:
        final_vars['fire_hazards_count'] = int(fire_count)
    except:
        final_vars['fire_hazards_count'] = 5
    
    # 生成文本
    template = task_config.get('template', '{building_name}发现火灾隐患{fire_hazards_count}个')
    text = template.format(**final_vars)
    
    print(f"[楼宇识别] 报告: {text}")
    return text, final_vars

def main():
    """主函数（改为第一个代码的摄像头识别风格）"""
    print("=" * 50)
    print("楼宇火灾隐患识别报告TTS生成器 - 摄像头版")
    print("=" * 50)
    
    # 加载配置（保留原有配置逻辑）
    config = load_config()
    if not config:
        print("✗ 无法加载配置文件，使用默认播报文本")
        default_text = "艺术大厦发现火灾隐患5个"
        speak(default_text)
        return
    
    # 获取楼宇任务配置
    task_config = get_task_config(config, 'louyu')
    if not task_config:
        print("✗ 无法获取楼宇任务配置，使用默认播报文本")
        default_text = "艺术大厦发现火灾隐患5个"
        speak(default_text)
        return
    
    # ========== 新增：和第一个代码一致的摄像头逻辑 ==========
    print("\n正在启动摄像头…")
    cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        print(f"[错误] 无法打开摄像头 {CAMERA_INDEX}")
        # 使用默认配置播报
        text, _ = generate_louyu_report(task_config)
        print(f"[备用] 使用默认配置播报: {text}")
        speak(text)
        return

    time.sleep(0.5)  # 给摄像头缓冲时间

    ret, frame = cap.read()
    if not ret:
        print("[错误] 摄像头无法读取画面")
        # 使用默认配置播报
        text, _ = generate_louyu_report(task_config)
        print(f"[备用] 使用默认配置播报: {text}")
        speak(text)
        cap.release()
        return

    print(">>> 楼宇拍照完成！")
    cap.release()  # 拍照后释放摄像头（不需要上传AI，保留原参数逻辑）
    # ==========================================================

    # 检查是否有命令行参数传入（保留原有逻辑）
    variables = {}
    if len(sys.argv) > 1:
        try:
            variables = json.loads(sys.argv[1])
            print(f"[INFO] 从参数读取变量: {variables}")
        except json.JSONDecodeError:
            print("[WARN] 参数不是有效的JSON，使用交互式输入")
    
    # 交互式输入（保留原有逻辑）
    if not variables:
        print("请输入以下数据（直接回车使用默认值）:\n")
        parameters = task_config.get('parameters', {})
        
        # 楼宇名称
        building_param = parameters.get('building_name', {})
        building_input = get_user_input(
            building_param.get('description', '楼宇名称'),
            building_param.get('default', '艺术大厦')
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
    
    # ========== 核心修改：改为和第一个代码一样的speak调用 ==========
    print("\n正在播报...")
    speak(text)
    print("✓ 楼宇识别播报成功")
    # ==========================================================
        
    # 输出结果（保留原有逻辑）
    result = {
        "success": True,
        "task": "louyu",
        "text": text,
        "variables": report_vars,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    }
    
    print("\n执行结果:")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("=" * 50)
    print("楼宇识别程序结束。")

if __name__ == "__main__":
    main()