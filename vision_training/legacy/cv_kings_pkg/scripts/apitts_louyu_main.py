#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TTS楼宇识别专用系统
处理4个楼宇的识别
修复版：为每个楼宇播报添加间隔
"""

import json
import subprocess
import os
import sys
import time

def run_subprocess(cmd, timeout=30):
    """运行子进程"""
    try:
        if sys.version_info >= (3, 7):
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        else:
            result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, 
                                   universal_newlines=True, timeout=timeout)
        return result
    except Exception as e:
        raise Exception(f"执行命令失败: {e}")

def input_louyu_parameters():
    """输入4个楼宇参数"""
    print("\n" + "=" * 60)
    print("楼宇火灾隐患识别 (输入4个楼宇)")
    print("=" * 60)
    
    # 楼宇选项
    building_options = {
        "1": "极光大厦",
        "2": "星河大厦", 
        "3": "雅颂大厦",
        "4": "极光大厦"  # 添加楼宇D，名字为极光大厦
    }
    
    louyu_results = []
    
    for i in range(4):
        print(f"\n📝 输入第 {i+1} 个楼宇:")
        print("-" * 40)
        
        # 选择楼宇
        print("请选择楼宇名称:")
        for key, name in building_options.items():
            print(f"  {key}. {name}")
        
        while True:
            choice = input("请选择楼宇编号 (1-4): ").strip()
            if choice in building_options:
                building_name = building_options[choice]
                break
            else:
                print("❌ 无效选择，请重新输入")
        
        # 输入火灾隐患数量
        while True:
            fire_input = input(f"请输入 {building_name} 的火灾隐患数量: ").strip()
            if fire_input.isdigit():
                fire_hazards_count = int(fire_input)
                if fire_hazards_count >= 0:
                    break
                else:
                    print("❌ 数量不能为负数")
            else:
                print("❌ 请输入有效的数字")
        
        louyu_result = {
            "building_name": building_name,
            "fire_hazards_count": fire_hazards_count,
            "index": i
        }
        louyu_results.append(louyu_result)
        
        print(f"✅ 已记录: {building_name} - 火灾隐患 {fire_hazards_count}个")
    
    return louyu_results

def wait_for_tts_completion(seconds=3):
    """等待TTS播报完成"""
    print(f"等待{seconds}秒，确保TTS播报完成...")
    time.sleep(seconds)
    print("继续下一个任务...\n")

def main():
    """主函数"""
    print("=" * 60)
    print("TTS楼宇识别系统")
    print("=" * 60)
    
    # 获取楼宇输入
    louyu_results = input_louyu_parameters()
    
    # 楼宇脚本映射 - 增加到4个
    building_files = {
        0: "apitts_louyua.py",  # A
        1: "apitts_louyub.py",  # B  
        2: "apitts_louyuc.py",  # C
        3: "apitts_louyud.py"   # D (新增)
    }
    
    # 显示摘要
    print("\n" + "=" * 50)
    print("楼宇配置摘要:")
    for i, result in enumerate(louyu_results):
        letter = chr(65 + i)  # A, B, C, D
        print(f"  楼宇{letter}: {result['building_name']} - 火灾隐患 {result['fire_hazards_count']}个")
    
    print("\n" + "=" * 50)
    confirm = input("是否开始识别？(y/N): ").strip().lower()
    
    if confirm != 'y':
        print("❌ 取消执行")
        return
    
    print("\n开始执行楼宇识别...")
    
    # 执行楼宇识别
    for i, result in enumerate(louyu_results):
        idx = result["index"]
        script_name = building_files[idx]
        letter = chr(65 + idx)
        
        params = {
            "building_name": result["building_name"],
            "fire_hazards_count": result["fire_hazards_count"]
        }
        
        print(f"\n▶️ 执行: 楼宇{letter}识别")
        print(f"   参数: {params}")
        
        script_path = os.path.join(os.path.dirname(__file__), script_name)
        
        if os.path.exists(script_path):
            print(f"   找到脚本: {script_name}")
            
            cmd = ["python3", script_path, json.dumps(params, ensure_ascii=False)]
            try:
                print(f"   启动楼宇{letter}识别...")
                result = run_subprocess(cmd, timeout=40)
                
                if result.returncode == 0:
                    print(f"✅ 楼宇{letter}识别成功")
                    
                    # 显示部分输出
                    if result.stdout and result.stdout.strip():
                        output_lines = result.stdout.strip().split('\n')
                        # 显示关键信息
                        for line in output_lines:
                            if any(keyword in line for keyword in ["报告:", "语音输出:", "播报文本:", "发现火灾隐患"]):
                                print(f"   {line}")
                    
                    # 等待TTS播报完成
                    if letter in ['A', 'D']:  # A和D楼宇多等一会儿
                        print(f"   🕒 等待楼宇{letter}播报完成...")
                        wait_for_tts_completion(5)
                    else:
                        wait_for_tts_completion(3)  # B和C楼宇等3秒
                        
                else:
                    print(f"❌ 楼宇{letter}识别失败")
                    if result.stderr and result.stderr.strip():
                        error_lines = result.stderr.strip().split('\n')
                        # 只显示前几行错误
                        for line in error_lines[:5]:
                            if line.strip():
                                print(f"   错误: {line}")
                    
                    # 即使失败也等待一下
                    wait_for_tts_completion(2)
                        
            except subprocess.TimeoutExpired:
                print(f"⏰ 楼宇{letter}识别超时")
                # 超时也等待一下
                wait_for_tts_completion(2)
            except Exception as e:
                print(f"❌ 楼宇{letter}识别异常: {e}")
                wait_for_tts_completion(2)
        else:
            print(f"⚠️  脚本不存在: {script_name}")
            print(f"   路径: {script_path}")
            wait_for_tts_completion(1)
    
    print("\n" + "=" * 50)
    print("✅ 所有楼宇识别完成！")
    print("=" * 50)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n👋 程序被用户中断")
    except Exception as e:
        print(f"\n❌ 程序异常: {e}")