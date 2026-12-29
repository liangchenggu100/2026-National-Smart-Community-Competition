#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
交通指示牌识别
播报内容：前方是禁止直行指示牌
"""

import sys
import json
import time

# 使用统一的TTS函数
from tts_api import speak

def main():
    """主函数"""
    print("=" * 50)
    print("交通指示牌识别报告TTS生成器")
    print("=" * 50)
    
    print("[START] 交通指示牌识别脚本开始执行")
    
    # 固定播报内容
    text = "前方是禁止直行指示牌"
    
    print(f"[交通指示牌识别] 报告: {text}")
    
    # 进行TTS播报
    print("正在播报...")
    try:
        speak(text)
        print("✓ 交通指示牌识别播报成功")
        
        # 等待播报完成
        time.sleep(2)
        
        # 返回成功结果
        result = {
            "success": True,
            "task": "traffic",
            "text": text
        }
        
        print("\n执行结果:")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        print("[END] 脚本执行完成")
        
        return result
        
    except Exception as e:
        print(f"✗ 交通指示牌识别播报失败: {e}")
        
        result = {
            "success": False,
            "task": "traffic",
            "error": str(e)
        }
        
        print("[END] 脚本执行完成（失败）")
        return result

if __name__ == "__main__":
    main()