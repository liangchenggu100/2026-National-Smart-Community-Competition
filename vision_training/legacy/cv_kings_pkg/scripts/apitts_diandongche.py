#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
电动车状态识别报告TTS生成器
修复版：使用tts_api.speak进行播报
"""

import sys
import json
import os

# ================= 修复：使用相同的TTS函数 =================
from tts_api import speak

def generate_ebike_report(variables=None):
    """生成电动车识别报告"""
    if variables is None:
        variables = {}
    
    # 获取参数
    a_illegal_count = variables.get('a_illegal_count', 2)
    b_illegal_count = variables.get('b_illegal_count', 0)
    b_description = variables.get('b_description', '')
    normal_count = variables.get('normal_count', 6)
    fallen_count = variables.get('fallen_count', 2)
    
    # 处理B街区的描述
    if not b_description:
        if b_illegal_count == 0:
            b_description = "无"
        else:
            b_description = f"有{b_illegal_count}辆电动车违停"
    
    # 生成文本 - 根据您要求的格式
    text = f"A街区有{a_illegal_count}辆电动车违停，B街区{b_description}，停车区内电动车正常{normal_count}辆，倒伏{fallen_count}辆"
    
    print(f"[电动车识别] 报告: {text}")
    
    # 生成返回变量
    final_vars = {
        "a_illegal_count": a_illegal_count,
        "b_illegal_count": b_illegal_count,
        "b_description": b_description,
        "normal_count": normal_count,
        "fallen_count": fallen_count
    }
    
    return text, final_vars

def main():
    """主函数"""
    print("=" * 50)
    print("电动车状态识别报告TTS生成器")
    print("=" * 50)
    
    # 添加开始标记
    print("[START] 电动车识别脚本开始执行")
    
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
    text, report_vars = generate_ebike_report(variables)
    
    # 播报 - 使用tts_api.speak
    print("\n正在播报...")
    try:
        speak(text)
        print("✓ 电动车识别播报成功")
        
        # 额外等待，确保音频完全播放
        print("[等待] 确保音频完全结束...")
        import time
        time.sleep(2)
        
        # 返回结果
        result = {
            "success": True,
            "task": "diandongche",
            "text": text,
            "variables": report_vars
        }
        
        # 输出JSON格式的结果
        print("\n执行结果:")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        
        print("[END] 脚本执行完成")
        return result
    except Exception as e:
        print(f"✗ 电动车识别播报失败: {e}")
        
        result = {
            "success": False,
            "task": "diandongche",
            "text": text,
            "variables": report_vars,
            "error": str(e)
        }
        
        print("[END] 脚本执行完成（失败）")
        return result

if __name__ == "__main__":
    main()