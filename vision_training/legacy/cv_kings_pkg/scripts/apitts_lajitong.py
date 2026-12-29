#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
垃圾桶识别脚本
接收主控脚本传入的参数，播报垃圾桶识别结果
"""

import sys
import json
import time

def main():
    """主函数"""
    print("=" * 60)
    print("垃圾桶识别播报脚本")
    print("=" * 60)
    
    print("[START] 脚本开始执行")
    
    # 检查是否有命令行参数传入
    if len(sys.argv) > 1:
        try:
            # 从命令行参数读取JSON数据
            lajitong_results = json.loads(sys.argv[1])
            print(f"[INFO] 接收到 {len(lajitong_results)} 个垃圾桶数据")
            
            # 导入TTS函数
            try:
                from tts_api import speak
                print("[INFO] 成功导入TTS函数")
            except ImportError as e:
                print(f"[ERROR] 无法导入TTS函数: {e}")
                print("[INFO] 创建临时TTS函数")
                
                # 创建临时的speak函数
                def speak(text):
                    print(f"[TTS模拟] 播报文本: {text}")
                    # 模拟播报时间
                    time.sleep(len(text) * 0.1)
                    return True
            
            # 逐个播报每个垃圾桶的结果
            for i, result in enumerate(lajitong_results):
                text = result.get("speech_text", "")
                if text:
                    print(f"\n[垃圾桶{i+1}识别] 报告: {text}")
                    
                    # 进行TTS播报
                    print(f"正在播报垃圾桶{i+1}...")
                    try:
                        speak(text)
                        print(f"✅ 垃圾桶{i+1}播报成功")
                        
                        # 等待播报完成
                        time.sleep(2)  # 等待2秒确保音频播放完成
                        
                    except Exception as e:
                        print(f"❌ 垃圾桶{i+1}播报失败: {e}")
                else:
                    print(f"⚠️  垃圾桶{i+1}没有播报文本")
            
            # 汇总播报（可选）
            print("\n" + "=" * 40)
            print("垃圾桶识别汇总:")
            summary_text = ""
            for i, result in enumerate(lajitong_results):
                if i > 0:
                    summary_text += " "
                summary_text += result.get("speech_text", "")
            
            if summary_text:
                print(f"[汇总报告] {summary_text}")
                print("正在播报汇总报告...")
                try:
                    speak(summary_text)
                    print("✅ 汇总播报成功")
                    time.sleep(3)  # 等待汇总播报完成
                except Exception as e:
                    print(f"❌ 汇总播报失败: {e}")
            
            # 返回成功结果
            final_result = {
                "success": True,
                "task": "lajitong",
                "count": len(lajitong_results),
                "details": lajitong_results
            }
            
            print("\n" + "=" * 40)
            print("执行结果:")
            print(json.dumps(final_result, ensure_ascii=False, indent=2))
            print("[END] 脚本执行完成")
            
            return final_result
            
        except json.JSONDecodeError as e:
            print(f"[ERROR] JSON解析失败: {e}")
            result = {
                "success": False,
                "task": "lajitong",
                "error": f"JSON解析失败: {e}"
            }
            print(json.dumps(result, ensure_ascii=False))
            return result
        
        except Exception as e:
            print(f"[ERROR] 处理失败: {e}")
            result = {
                "success": False,
                "task": "lajitong",
                "error": f"处理失败: {e}"
            }
            print(json.dumps(result, ensure_ascii=False))
            return result
    else:
        print("[ERROR] 没有提供参数")
        result = {
            "success": False,
            "task": "lajitong",
            "error": "没有提供垃圾桶识别参数"
        }
        print(json.dumps(result, ensure_ascii=False))
        return result

if __name__ == "__main__":
    # 设置超时保护
    try:
        # 设置脚本最大执行时间
        import signal
        
        def timeout_handler(signum, frame):
            print("[TIMEOUT] 脚本执行超时")
            sys.exit(1)
        
        # 设置30秒超时
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(30)  # 30秒超时
        
        main()
        
        # 取消超时
        signal.alarm(0)
        
    except SystemExit:
        print("[EXIT] 脚本被终止")
    except Exception as e:
        print(f"[FATAL] 脚本异常: {e}")