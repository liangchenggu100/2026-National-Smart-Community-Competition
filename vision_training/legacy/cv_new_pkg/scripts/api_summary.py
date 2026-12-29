#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import requests
import json
import os
from tts_api import speak
import re
# ================= 配置 =================
API_KEY = "REPLACE_WITH_YOUR_API_KEY"
API_URL = "https://api.siliconflow.cn/v1/chat/completions"
MODEL_NAME = "Qwen/Qwen2.5-VL-72B-Instruct"  # 纯文本汇总，用72B更准，或者用 DeepSeek-V3 也可以

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE_PATH = os.path.join(CURRENT_DIR, "results", "patrol_history.txt")
# ========================================

def call_summary_ai(logs_content):
    print(f"\n[AI] 正在汇总情报: {MODEL_NAME} ...")
    
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    # 专门用于汇总的 Prompt
    prompt_text = (
        "你是指挥中心的汇总AI。以下是巡逻机器人分5次拍摄上传的街区巡逻日志：\n\n"
        f"【日志内容开始】\n{logs_content}\n【日志内容结束】\n\n"
        "请根据上述日志进行数学统计和汇总，输出一份最终报告。\n"
        "任务要求：\n"
        "1. 计算**总行人数量**（将每次报告中的行人数相加）。\n"
        "2. 计算**总非社区人员数量**（将每次报告中的非社区人员数相加）。有A,B两个社区。\n"
        "3. 统计**有违停电动车**的次数。\n\n"
        "请严格按照以下格式输出一句话，不要有多余解释：\n"
        "“本次巡逻A街区累计发现行人X人次，其中非社区人员Y人次；共发现违停电动车Z处。B街区累计发现行人X人次，其中非社区人员Y人次；共发现违停电动车Z处。播报完毕。”"
    )

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": prompt_text  # 纯文本请求，不需要传图片
            }
        ],
        "max_tokens": 512,
        "temperature": 0.
    }

    try:
        response = requests.post(API_URL, headers=headers, data=json.dumps(payload), timeout=30)
        if response.status_code == 200:
            res_json = response.json()
            content = res_json["choices"][0]["message"]["content"]
            print("\n===== 指挥中心汇总报告 =====")
            print(content)
            print("============================\n")

            # ... 前面的代码不变 ...
            print("============================\n")

            # 1. 先把原始内容赋值给 tts_text
            tts_text = content 

            # 2. 开始清洗 (注意变量名始终要是 tts_text)
            tts_text = re.sub(r"[()（）\[\]【】]", "", tts_text) # 去括号
            tts_text = tts_text.replace("**", "")              # 去Markdown加粗
            tts_text = tts_text.replace("/", "，")             # 斜杠变逗号

            # 3. 【关键】播报清洗后的变量 tts_text，而不是原始的 content
            speak(tts_text)
            # 汇总完后，你可以选择清空日志，方便下一轮巡逻
            # open(LOG_FILE_PATH, 'w').close() 
            # print("日志已重置。")
            
        else:
            print(f"请求失败: {response.text}")
    except Exception as e:
        print(f"异常: {e}")

def main():
    if not os.path.exists(LOG_FILE_PATH):
        print("未找到日志文件，请先运行巡逻程序生成日志。")
        return

    # 读取 txt 文件内容
    with open(LOG_FILE_PATH, "r", encoding="utf-8") as f:
        logs = f.read()

    if not logs.strip():
        print("日志文件为空。")
        return

    print(">>> 读取到的历史日志：")
    print(logs)
    
    # 发送给 AI 汇总
    call_summary_ai(logs)

if __name__ == "__main__":
    main()