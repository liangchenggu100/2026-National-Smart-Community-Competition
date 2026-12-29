# -*- coding: utf-8 -*-
"""停车点视觉选路的磁盘接口；Python2/3，不在 ROS 进程加载视觉模型。"""
from __future__ import division, unicode_literals

import hashlib
import os
import subprocess
import time

import yaml

from mission_io import atomic_json, read_json

HERE = os.path.dirname(os.path.abspath(__file__))


def common_sign_index(first, second):
    indices = []
    for route in (first, second):
        found = [i for i, point in enumerate(route) if point.tag == 'sign']
        if len(found) != 1 or found[0] == 0 or found[0] == len(route) - 1:
            raise ValueError('两条路线必须各有且只有一个中途 sign 停车点')
        if not route[found[0]].stop or route[found[0]].yaw is None:
            raise ValueError('sign 必须停车并记录观察方向 yaw_deg（教点输入 s sign）')
        indices.append(found[0])
    if indices[0] != indices[1]:
        raise ValueError('两条路线到 sign 的点数不一致；共同前段必须直接复制')
    for i in range(indices[0] + 1):
        a, b = first[i], second[i]
        if (a.x, a.y, a.yaw, a.stop, a.reverse, a.tag) != (b.x, b.y, b.yaw, b.stop, b.reverse, b.tag):
            raise ValueError('两条路线在第%d点不同；起点到 sign 的坐标/朝向/动作必须完全一致' % i)
    return indices[0]


def load_sign_config(path, require_enabled=True):
    with open(path) as stream:
        config = yaml.safe_load(stream) or {}
    if not isinstance(config, dict):
        raise ValueError('sign.yaml 必须为配置映射')
    if require_enabled and config.get('enabled') is not True:
        raise ValueError('指示牌视觉选路未启用：先验证同观察点有牌/无牌照片，按方案6.3配置 sign.yaml')
    if config.get('method') != 'orb_reference' or config.get('frame_size') != [640, 480]:
        raise ValueError('sign.yaml 需要 orb_reference 模板与 640×480 画面配置')
    template = config.get('template', '')
    if not template:
        raise ValueError('缺少指示牌模板')
    template = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(path)), template))
    if not os.path.isfile(template):
        raise ValueError('找不到指示牌模板：' + template)
    with open(template, 'rb') as stream:
        digest = hashlib.sha256(stream.read()).hexdigest()
    if config.get('template_sha256') != digest:
        raise ValueError('指示牌模板内容与配置校验不一致')
    config['template'] = template
    if config.get('present_frames', 3) != 3 or config.get('absent_frames', 5) != 5:
        raise ValueError('选路需要连续3帧有牌或连续5帧无牌')
    return config


def decision_from_frames(frames):
    present = absent = 0
    for item in frames:
        state = item.get('state')
        present = present + 1 if state == 'present' else 0
        absent = absent + 1 if state == 'absent' else 0
        if present >= 3:
            return True
        if absent >= 5:
            return False
    raise RuntimeError('指示牌判断不稳定/画面无效，停车；不把相机故障当作无牌')


class SignSelector(object):
    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.config = load_sign_config(self.path)

    def __call__(self, camera, store, stopped_at, check):
        sequence, images = 0, []
        for index in range(5):
            check()
            frame, meta = camera.after(stopped_at, timeout=.8, sequence=sequence)
            if meta['sequence'] <= sequence or meta['read_started'] <= stopped_at:
                raise RuntimeError('指示牌图像不是停车后的独立新帧')
            sequence = meta['sequence']
            image = store.save_frame('sign_%02d' % (index + 1), frame)
            images.append({'image': store.path(image), 'frame': meta})
            store.event('sign_frame', image=image, stopped_at=stopped_at, frame=meta)
        request, response = store.path('sign_request.json'), store.path('sign_result.json')
        atomic_json(request, {'config': self.path, 'images': images,
                              'annotation_dir': store.path('annotated')})
        env = dict(os.environ)
        env['PYTHONPATH'] = os.pathsep.join(
            p for p in env.get('PYTHONPATH', '').split(os.pathsep) if p and 'python2.7' not in p)
        deadline = time.time() + 8.0
        with open(store.path('sign_worker.log'), 'ab') as output:
            process = subprocess.Popen(['python3', '-B', os.path.join(HERE, 'sign_detector.py'),
                                        '--batch', request, '--output', response],
                                       stdout=output, stderr=subprocess.STDOUT, env=env)
            try:
                while process.poll() is None:
                    check()
                    if time.time() >= deadline:
                        raise RuntimeError('本地指示牌判断超时，停车')
                    time.sleep(.05)
                if process.returncode != 0 or not os.path.isfile(response):
                    raise RuntimeError('指示牌视觉进程失败；查看本轮 sign_worker.log')
                result = read_json(response)
                if result.get('status') != 'ok' or len(result.get('frames', [])) != len(images):
                    raise RuntimeError('指示牌结果不完整，停车')
                for original, detected in zip(images, result['frames']):
                    if detected.get('image') != original['image']:
                        raise RuntimeError('指示牌结果与当前帧不匹配')
                return decision_from_frames(result['frames'])
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait()
