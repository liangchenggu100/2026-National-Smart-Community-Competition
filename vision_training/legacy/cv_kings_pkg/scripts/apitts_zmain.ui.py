#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TTS综合识别系统主控脚本 - 极简输入版
支持：电动车识别、人员识别、交通指示牌识别、垃圾桶识别
极简：启动脚本时仅输入一次数字串（空格分隔），自动根据数字数量判断任务
数字数量对应任务：
- 0个数字 → 交通指示牌识别
- 4个数字 → 电动车识别
- 5个数字 → 人员识别
- 16个数字 → 垃圾桶识别
- 25个数字 → 全部执行（交通→人员→垃圾桶→电动车）【核心：强制顺序】
"""

import json
import subprocess
import os
import sys
import time
import re
import argparse  # 新增：用于解析命令行参数

def convert_tts_numbers(text):
    """
    将TTS播报文本中的数字转换为汉字读音
    示例："第2个垃圾桶" -> "第二个垃圾桶"
    """
    if not text or not isinstance(text, str):
        return text
    
    # 数字到汉字的映射
    digit_map = {
        '0': '零', '1': '一', '2': '二', '3': '三', '4': '四',
        '5': '五', '6': '六', '7': '七', '8': '八', '9': '九',
        '10': '十', '11': '十一', '12': '十二', '13': '十三',
        '14': '十四', '15': '十五', '16': '十六', '17': '十七',
        '18': '十八', '19': '十九', '20': '二十'
    }
    
    def replace_number(match):
        """替换匹配到的数字"""
        num_str = match.group(0)
        
        # 检查数字前后的字符
        start_idx = match.start()
        end_idx = match.end()
        
        # 1. 处理"第X个"的情况
        if start_idx > 0 and text[start_idx-1] == '第' and end_idx < len(text) and text[end_idx:end_idx+1] == '个':
            return digit_map.get(num_str, num_str)
        
        # 2. 处理"X个"的情况（单独的数字+量词"个"）
        if end_idx < len(text) and text[end_idx:end_idx+1] == '个':
            return digit_map.get(num_str, num_str)
        
        # 3. 处理"X辆"的情况（电动车）
        if end_idx < len(text) and text[end_idx:end_idx+1] == '辆':
            return digit_map.get(num_str, num_str)
        
        # 4. 处理"X名"的情况（人员）
        if end_idx < len(text) and text[end_idx:end_idx+1] == '名':
            return digit_map.get(num_str, num_str)
        
        # 5. 处理"X人"的情况
        if end_idx < len(text) and text[end_idx:end_idx+1] == '人':
            return digit_map.get(num_str, num_str)
        
        # 6. 处理"X栋"的情况（楼宇）
        if end_idx < len(text) and text[end_idx:end_idx+1] == '栋':
            return digit_map.get(num_str, num_str)
        
        # 7. 处理小数字（0-20）直接转换
        if num_str in digit_map:
            # 避免转换电话号码、编号等
            # 检查是否在更大的数字中
            if start_idx > 0 and text[start_idx-1].isdigit():
                return num_str  # 在多位数中，保持原样
            if end_idx < len(text) and text[end_idx].isdigit():
                return num_str  # 在多位数中，保持原样
            return digit_map.get(num_str, num_str)
        
        return num_str
    
    # 匹配数字的模式：1-2位数字
    pattern = r'\b\d{1,2}\b'
    result = re.sub(pattern, replace_number, text)
    
    return result

def speak_with_chinese_numbers(text, add_complete=True):
    """
    播报时转换数字为汉字，并添加"播报完成"
    如果tts_api不存在，则直接打印
    """
    # 转换数字为汉字读音
    converted_text = convert_tts_numbers(text)
    
    # 添加"播报完成"
    if add_complete and converted_text and not converted_text.endswith("播报完成"):
        if not converted_text.endswith("。"):
            converted_text += "，"
        else:
            converted_text = converted_text.rstrip("。") + "，"
        converted_text += "播报完成。"
    
    try:
        # ====================== 用户需修改项1 ======================
        # 若你的tts_api模块路径不在Python环境中，需在此添加路径
        # 示例：sys.path.append("/home/xxx/catkin_ws/src/tts_pkg/scripts")
        # ==========================================================
        from tts_api import speak
        print(f"[TTS播报] 转换前: {text}")
        print(f"[TTS播报] 转换后: {converted_text}")
        speak(converted_text)
    except ImportError:
        print(f"[模拟TTS播报] {converted_text}")
    except Exception as e:
        print(f"[TTS播报错误] {e}")
        print(f"[播报内容] {converted_text}")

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

def wait_for_tts_completion(seconds=3):
    """等待TTS播报完成"""
    time.sleep(seconds)

def main():
    """主函数：根据传入的任务类型，执行单个任务播报"""
    # 新增：解析命令行参数
    parser = argparse.ArgumentParser(description='TTS综合识别系统')
    parser.add_argument('numbers', nargs='+', help='数字参数（25个）')
    parser.add_argument('--task', type=str, choices=['traffic', 'person', 'lajitong', 'diandongche'], 
                        help='播报任务类型：traffic/person/lajitong/diandongche')
    args = parser.parse_args()

    # 从解析的参数中获取数字
    num_params = args.numbers
    param_count = len(num_params)

    # 检查数字数量是否为25（强制要求）
    if param_count != 25:
        raise Exception("必须传入25个数字参数")

    # 手动构造config（根据任务类型仅启用对应任务）
    config = {
        "execute_diandongche": False,
        "execute_person": False,
        "execute_traffic": False,
        "execute_lajitong": False,
        "results": {}
    }

    # 根据任务类型，解析对应参数并启用任务
    task_type = args.task
    param_idx = 0

    if task_type == "traffic":
        config["execute_traffic"] = True
    elif task_type == "person":
        config["execute_person"] = True
        # 解析前5个数字（人员参数）
        total = int(num_params[param_idx])
        a_count = int(num_params[param_idx+1])
        b_count = int(num_params[param_idx+2])
        a_out = int(num_params[param_idx+3])
        b_out = int(num_params[param_idx+4])
        param_idx += 5
        config["results"]["person"] = {
            "total_people": total,
            "street_a_count": a_count,
            "street_b_count": b_count,
            "a_outsiders_count": a_out,
            "b_outsiders_count": b_out,
            "image_saved": "图片已保存"
        }
    elif task_type == "lajitong":
        config["execute_lajitong"] = True
        # 解析中间16个数字（垃圾桶参数，跳过前5个）
        param_idx = 5
        BIN_TYPES = {"1": "可回收垃圾桶", "2": "其他垃圾桶", "3": "有害垃圾桶", "4": "厨余垃圾桶"}
        BIN_STATUS = {"1": "打开", "2": "关闭"}
        CORRECTNESS = {"1": "投放正确", "2": "投放错误"}
        GARBAGE_ITEMS = {
            "11": "旧夹子", "12": "废电脑", "13": "坏垃圾桶", "14": "玻璃瓶",
            "15": "易拉罐", "16": "塑料瓶", "17": "勺子",
            "21": "胶水", "22": "塑料袋", "23": "渣土", "24": "牙膏皮",
            "25": "毛巾", "26": "牙刷", "27": "扫把", "28": "旧镜子",
            "29": "木质梳子", "210": "脏污衣服",
            "31": "过期指甲油", "32": "农药瓶", "33": "漆桶", "34": "废旧电池",
            "35": "创可贴", "36": "注射器", "37": "医用棉签", "38": "医用手套",
            "41": "番茄酱", "42": "橙皮", "43": "废弃茶叶", "44": "甘蔗",
            "45": "饼干", "46": "蘑菇", "47": "大蒜", "48": "面包",
            "49": "骨头", "410": "香蕉皮", "411": "西红柿"
        }
        lajitong_results = []
        for i in range(4):
            bin_idx = i + 1
            base = param_idx + i * 4
            bin_type = num_params[base]
            status = num_params[base + 1]
            garbage_code = num_params[base + 2]
            correctness = num_params[base + 3]
            # 核心修复：添加参数合法性校验
            if bin_type not in BIN_TYPES:
                print(f"警告：第{bin_idx}个垃圾桶类型{bin_type}非法，默认设为1（可回收）")
                bin_type = "1"
            if status not in BIN_STATUS:
                print(f"警告：第{bin_idx}个垃圾桶状态{status}非法，默认设为2（关闭）")
                status = "2"
            if correctness not in CORRECTNESS:
                print(f"警告：第{bin_idx}个垃圾桶正确性{correctness}非法，默认设为1（投放正确）")
                correctness = "1"
            bin_name = BIN_TYPES[bin_type]
            status_name = BIN_STATUS[status]
            item_name = GARBAGE_ITEMS.get(garbage_code, "未知物品") if garbage_code != "0" else "未知物品"
            correctness_name = CORRECTNESS[correctness]
            text = f"第{bin_idx}个{bin_name}{status_name}，其中有{item_name}，{correctness_name}。"
            tts_text = convert_tts_numbers(text)
            lajitong_results.append({
                "bin_index": bin_idx,
                "bin_name": bin_name,
                "status_name": status_name,
                "item_name": item_name,
                "correctness_name": correctness_name,
                "speech_text": text,
                "tts_text": tts_text
            })
        config["results"]["lajitong"] = lajitong_results
    elif task_type == "diandongche":
        config["execute_diandongche"] = True
        # 解析最后4个数字（电动车参数，跳过前21个：5+16）
        param_idx = 21
        a_illegal = int(num_params[param_idx])
        b_illegal = int(num_params[param_idx+1])
        normal = int(num_params[param_idx+2])
        fallen = int(num_params[param_idx+3])
        b_description = "无" if b_illegal == 0 else f"有{b_illegal}辆电动车违停"
        config["results"]["diandongche"] = {
            "a_illegal_count": a_illegal,
            "b_illegal_count": b_illegal,
            "b_description": b_description,
            "normal_count": normal,
            "fallen_count": fallen
        }

    # 1. 执行交通指示牌识别（最先播报，固定文本）
    if config["execute_traffic"]:
        try:
            text = "前方是禁止直行指示牌"
            speak_with_chinese_numbers(text, add_complete=True)
            wait_for_tts_completion(5)
        except Exception as e:
            print(f"❌ 交通指示牌识别异常: {e}")
            wait_for_tts_completion(2)
    
    # 2. 执行人员识别（交通之后）
    if config["execute_person"] and "person" in config["results"]:
        try:
            p = config["results"]["person"]
            text = f"社区内共有{p['total_people']}人，诶街{p['street_a_count']}人，B街{p['street_b_count']}人，诶街发现{p['a_outsiders_count']}名非社区人员，B街发现{p['b_outsiders_count']}名非社区人员，{p['image_saved']}"
            speak_with_chinese_numbers(text, add_complete=True)
            wait_for_tts_completion(5)
        except Exception as e:
            print(f"❌ 人员识别异常: {e}")
            wait_for_tts_completion(2)
    
    # 3. 执行垃圾桶识别（人员之后）
    if config["execute_lajitong"] and "lajitong" in config["results"]:
        try:
            tts_summary_text = ""
            for i, result in enumerate(config["results"]["lajitong"]):
                tts_text = result.get("tts_text", "")
                if tts_text:
                    tts_summary_text += (" " if i > 0 else "") + tts_text
            
            if tts_summary_text:
                speak_with_chinese_numbers(tts_summary_text, add_complete=True)
                wait_for_tts_completion(8)
        except Exception as e:
            print(f"❌ 垃圾桶识别异常: {e}")
            wait_for_tts_completion(2)
    
    # 4. 执行电动车识别（最后播报）
    if config["execute_diandongche"] and "diandongche" in config["results"]:
        # ====================== 用户需修改项3 ======================
        # 若你的电动车子脚本路径不同，需在此修改文件名
        diandongche_script = "apitts_diandongche.py"
        # ==========================================================
        script_path = os.path.join(os.path.dirname(__file__), diandongche_script)
        
        if not os.path.exists(script_path):
            try:
                d = config["results"]["diandongche"]
                text = f"A街区有{d['a_illegal_count']}辆电动车违停，B街区{d['b_description']}，停车区正常停放{d['normal_count']}辆电动车，倒伏{d['fallen_count']}辆。"
                speak_with_chinese_numbers(text, add_complete=True)
                wait_for_tts_completion(5)
            except Exception as e:
                print(f"❌ 电动车识别异常: {e}")
                wait_for_tts_completion(2)
        else:
            params = config["results"]["diandongche"]
            cmd = ["python3", script_path, json.dumps(params, ensure_ascii=False)]
            
            try:
                result = run_subprocess(cmd, timeout=40)
                if result.returncode == 0 and result.stdout:
                    for line in result.stdout.strip().split('\n'):
                        if any(keyword in line.lower() for keyword in ["报告:", "语音输出:", "播报文本:", "违停", "正常", "倒伏"]):
                            print(f"   {line}")
                wait_for_tts_completion(5)
            except Exception as e:
                print(f"❌ 电动车识别异常: {e}")
                wait_for_tts_completion(2)
    
    print(f"\n🎉 TTS任务 {task_type} 执行完成！")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n👋 程序被用户中断")
    except Exception as e:
        print(f"\n❌ 程序异常: {e}")
