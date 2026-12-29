#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
人员识别报告TTS生成器
修复版：支持A区和B区分别输入非社区人员数量
"""

import sys
import json
import os
import requests

# 配置文件路径
CONFIG_FILE = "tts_tasks_config.json"

# 使用统一的TTS函数
from tts_api import speak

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

def generate_person_report(task_config, variables=None):
    """生成人物识别报告"""
    if variables is None:
        variables = {}
    
    # 从配置获取默认值
    parameters = task_config.get('parameters', {})
    
    # 合并变量
    final_vars = {}
    
    # 总人数
    total_param = parameters.get('total_people', {})
    final_vars['total_people'] = variables.get('total_people', 
        total_param.get('default', 16))
    
    # A街人数
    a_param = parameters.get('street_a_count', {})
    final_vars['street_a_count'] = variables.get('street_a_count', 
        a_param.get('default', 8))
    
    # B街人数
    b_param = parameters.get('street_b_count', {})
    final_vars['street_b_count'] = variables.get('street_b_count', 
        b_param.get('default', 8))
    
    # A街区非社区人员数量 - 新增
    a_outsiders_count = variables.get('a_outsiders_count', 
        variables.get('outsiders_count', 2))  # 兼容旧参数
    
    # B街区非社区人员数量 - 新增
    b_outsiders_count = variables.get('b_outsiders_count', 
        variables.get('outsiders_count', 2))  # 兼容旧参数
    
    # 外来人员所在街道 - 保持兼容
    street_param = parameters.get('outsider_street', {})
    outsider_street = variables.get('outsider_street', 
        street_param.get('default', "A街"))
    
    # 图片保存状态
    image_param = parameters.get('image_saved', {})
    final_vars['image_saved'] = variables.get('image_saved', 
        image_param.get('default', "图片已保存"))
    
    # 生成文本 - 根据新要求格式
    text = f"社区内共有{final_vars['total_people']}人，其中A街区{final_vars['street_a_count']}人，B街区{final_vars['street_b_count']}人，发现{a_outsiders_count}名非社区人员在A区，{b_outsiders_count}名非社区人员在B区，{final_vars['image_saved']}"
    
    print(f"[人物识别] 报告: {text}")
    
    # 更新最终变量
    final_vars.update({
        'a_outsiders_count': a_outsiders_count,
        'b_outsiders_count': b_outsiders_count,
        'outsider_street': outsider_street
    })
    
    return text, final_vars

def main():
    """主函数"""
    print("=" * 50)
    print("人员数量识别报告TTS生成器")
    print("=" * 50)
    
    # 添加开始标记
    print("[START] 人员识别脚本开始执行")
    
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
    
    # 加载配置
    config = load_config()
    if not config:
        print("✗ 无法加载配置文件，使用硬编码值")
        # 使用硬编码默认值
        variables.update({
            "total_people": variables.get('total_people', 16),
            "street_a_count": variables.get('street_a_count', 8),
            "street_b_count": variables.get('street_b_count', 8),
            "a_outsiders_count": variables.get('a_outsiders_count', 2),
            "b_outsiders_count": variables.get('b_outsiders_count', 2),
            "image_saved": variables.get('image_saved', "图片已保存")
        })
        
        # 生成文本
        text = f"社区内共有{variables['total_people']}人，其中A街区{variables['street_a_count']}人，B街区{variables['street_b_count']}人，发现{variables['a_outsiders_count']}名非社区人员在A区，{variables['b_outsiders_count']}名非社区人员在B区，{variables['image_saved']}"
        
        print(f"[人物识别] 报告: {text}")
        
        try:
            # 播报
            print("\n正在播报...")
            speak(text)
            print("✓ 人物识别播报成功")
            
            # 等待音频播放
            import time
            time.sleep(2)
            
            # 返回结果
            result = {
                "success": True,
                "task": "ren",
                "text": text,
                "variables": variables
            }
            
            # 输出JSON格式的结果
            print("\n执行结果:")
            print(json.dumps(result, ensure_ascii=False, indent=2))
            
            print("[END] 脚本执行完成")
            return result
        except Exception as e:
            print(f"✗ 人物识别播报失败: {e}")
            
            result = {
                "success": False,
                "task": "ren",
                "text": text,
                "variables": variables,
                "error": str(e)
            }
            
            print("[END] 脚本执行完成（失败）")
            return result
    
    # 获取人物识别任务配置
    task_config = get_task_config(config, 'ren')
    if not task_config:
        print("✗ 无法获取人物识别任务配置，使用默认值")
        task_config = {
            "parameters": {
                "total_people": {"default": 16},
                "street_a_count": {"default": 8},
                "street_b_count": {"default": 8},
                "image_saved": {"default": "图片已保存"}
            }
        }
    
    # 生成报告
    text, report_vars = generate_person_report(task_config, variables)
    
    # 播报 - 使用统一的tts_api.speak函数
    print("\n正在播报...")
    try:
        speak(text)
        print("✓ 人物识别播报成功")
        
        # 额外等待，确保音频完全播放
        print("[等待] 确保音频完全结束...")
        import time
        time.sleep(2)
        
        # 返回结果
        result = {
            "success": True,
            "task": "ren",
            "text": text,
            "variables": report_vars
        }
        
        # 输出JSON格式的结果
        print("\n执行结果:")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        
        print("[END] 脚本执行完成")
        return result
    except Exception as e:
        print(f"✗ 人物识别播报失败: {e}")
        
        result = {
            "success": False,
            "task": "ren",
            "text": text,
            "variables": report_vars,
            "error": str(e)
        }
        
        print("[END] 脚本执行完成（失败）")
        return result

if __name__ == "__main__":
    main()