#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立 Python3 识别进程。只处理磁盘任务，不导入 ROS、不控制车辆。"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import glob
import json
import math
import os
import time

import cv2
import requests
import yaml

from mission_io import RunStore, atomic_json, read_json

DEFAULT_MODEL = 'Qwen/Qwen2.5-VL-72B-Instruct'
DEFAULT_URL = 'https://api.siliconflow.cn/v1/chat/completions'


def task_config(tag, tasks):
    if tag in tasks:
        return tasks[tag]
    family = tag.rsplit('_', 1)[0]
    return tasks.get(family)


def parse_answer(content, width, height, config):
    content = content.strip()
    if content.startswith('```') and content.endswith('```'):
        content = content.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    answer = json.loads(content)
    if not isinstance(answer, dict) or type(answer.get('recognized')) is not bool:
        raise ValueError('缺少 recognized 布尔值')
    if not answer['recognized']:
        return None
    data, boxes = answer.get('data'), answer.get('boxes')
    if not isinstance(data, dict) or not isinstance(boxes, list):
        raise ValueError('data/boxes 格式错误')
    if any(key not in data or data[key] is None for key in config.get('required_fields', [])):
        raise ValueError('缺少任务必填字段')
    if config.get('require_boxes', True) and not boxes:
        raise ValueError('未提供框选位置')
    for box in boxes:
        if not isinstance(box, dict) or not isinstance(box.get('label'), str):
            raise ValueError('框选类别格式错误')
        coords = box.get('bbox_2d')
        if (not isinstance(coords, list) or len(coords) != 4 or
                any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                    for v in coords)):
            raise ValueError('bbox_2d 必须为原图像素坐标')
        x1, y1, x2, y2 = coords
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError('bbox_2d 超出原图')
    # 拒绝 NaN/Infinity 等无法可靠汇总的数据。
    json.dumps(data, allow_nan=False)
    return {'data': data, 'boxes': boxes}


def request_answer(image, prompt, config, key):
    height, width = image.shape[:2]
    ok, encoded = cv2.imencode('.jpg', image)
    if not ok:
        raise ValueError('原图编码失败')
    contract = (
        '\n只返回 JSON：{"recognized":true,"data":{任务字段},'
        '"boxes":[{"label":"类别","bbox_2d":[x1,y1,x2,y2]}]}。'
        '不确定时返回 {"recognized":false}，不要编造。'
        'bbox_2d 用原图像素坐标，原图宽%d高%d，禁止归一化坐标。' % (width, height))
    payload = {
        'model': config.get('model', DEFAULT_MODEL), 'temperature': 0.0, 'max_tokens': 1800,
        'messages': [{'role': 'user', 'content': [
            {'type': 'text', 'text': prompt + contract},
            {'type': 'image_url', 'image_url': {
                'url': 'data:image/jpeg;base64,' + base64.b64encode(encoded).decode('ascii')}}]}],
    }
    with requests.post(config.get('api_url', DEFAULT_URL),
                       headers={'Authorization': 'Bearer ' + key}, json=payload,
                       timeout=20) as response:
        response.raise_for_status()
        return response.json()['choices'][0]['message']['content']


def recognize(job, store, config, request=request_answer):
    started = time.time()
    result = dict(job, status='failed', speech=job['tag'] + '未识别')
    task = task_config(job['tag'], config.get('tasks', {}))
    if not task:
        return dict(result, reason='任务提示词未配置（按方案 6.4 用现场照片验证后启用）', attempts=0)
    key = os.environ.get('SILICONFLOW_API_KEY', '')
    if not key:
        return dict(result, reason='未设置 SILICONFLOW_API_KEY', attempts=0)
    image = cv2.imread(store.path(job['image']))
    if image is None:
        return dict(result, reason='原图读取失败', attempts=0)
    height, width = image.shape[:2]
    for attempt in range(2):
        result['attempts'] = attempt + 1
        try:
            answer = parse_answer(request(image, task['prompt'], config, key), width, height, task)
            if answer is None:
                raise ValueError('模型返回未识别')
            values = dict(answer['data'], tag=job['tag'])
            speech = task['speech'].format(**values)
            marked = image.copy()
            for index, box in enumerate(answer['boxes']):
                x1, y1, x2, y2 = [int(round(v)) for v in box['bbox_2d']]
                cv2.rectangle(marked, (x1, y1), (x2, y2), (0, 255, 0), 2)
                # 框编号对应 results.json 的 boxes；OpenCV 内置字体不支持汉字。
                cv2.putText(marked, str(index + 1), (x1, max(18, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            result.update(answer, status='ok', speech=speech,
                          annotated=store.save_frame(job['id'], marked, annotated=True))
            break
        except Exception as exc:
            result['reason'] = str(exc)
    if result['status'] == 'ok':
        result.pop('reason', None)
    result['elapsed_s'] = round(time.time() - started, 3)
    return result


def process_job(path, store, config):
    job = read_json(path)
    try:
        result = recognize(job, store, config)
    except Exception as exc:
        result = dict(job, status='failed', reason=str(exc), speech=job['tag'] + '未识别')
    atomic_json(store.path('jobs', job['id'] + '.result.json'), result)
    store.job_result(job['id'], result)
    store.event('recognition_finished', job_id=job['id'], tag=job['tag'],
                status=result['status'], reason=result.get('reason'),
                elapsed_s=result.get('elapsed_s', 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--concurrency', type=int, choices=(2, 3), default=2)
    args = parser.parse_args()
    with open(args.config) as stream:
        config = yaml.safe_load(stream) or {}
    store = RunStore(args.run_dir)
    import fcntl
    with open(store.path('.worker.lock'), 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            running = {}
            while True:
                for path, future in list(running.items()):
                    if future.done():
                        future.result()
                        del running[path]
                pending = [p for p in sorted(glob.glob(store.path('jobs', '*.json')))
                           if not p.endswith('.result.json') and p not in running and
                           not os.path.exists(p[:-5] + '.result.json')]
                for path in pending[:max(0, args.concurrency - len(running))]:
                    running[path] = executor.submit(process_job, path, store, config)
                if os.path.exists(store.path('.navigation_done')) and not running and not pending:
                    break
                time.sleep(0.05)


if __name__ == '__main__':
    main()
