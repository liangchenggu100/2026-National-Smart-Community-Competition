#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import sys
import os

# ---------------------------------------------------------
# 关键步骤：将当前脚本所在的目录添加到系统路径
# 这样 Python 才能找到同级目录下的 tts_api.py
# ---------------------------------------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)

# 导入你的模块
from tts_api import speak

def main():
    # 1. 初始化 ROS 节点
    rospy.init_node("tts_test_node", anonymous=True)
    rospy.logwarn("=== TTS 测试节点已启动 ===")

    # 2. 模拟一段业务逻辑
    rospy.sleep(1) # 等待一秒
    
    test_text = "你好，ROS节点调用语音合成测试成功。请检查声音。"
    
    rospy.logwarn(f"准备调用 speak 函数，内容: {test_text}")
    
    # 3. 调用 speak 函数
    try:
        speak(test_text)
        rospy.logwarn("speak 函数执行完毕")
    except Exception as e:
        rospy.logerr(f"调用 speak 失败: {e}")

    rospy.logwarn("=== 测试结束 ===")

if __name__ == "__main__":
    try:
        main()
    except rospy.ROSInterruptException:
        pass