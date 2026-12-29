#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Background Python 3 recognizer for mission_io.RunStore jobs."""
import argparse
from collections import Counter
import glob
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
import queue
import traceback

os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import mission_io
import numpy as np
import vision_overlay

ROUTE_TAGS = (
    'traffic_light_1', 'street_A_1', 'sign', 'street_A_2', 'street_A_3',
    'street_B_1', 'building_A', 'street_B_2', 'building_C', 'traffic_light_2',
    'meter', 'building_D', 'street_B_3', 'plate_1', 'plate_2', 'trash',
    'plate_3', 'building_B', 'bike_area_1', 'bike_area_2',
)
TRAFFIC_TAGS = frozenset(('traffic_light_1', 'traffic_light_2'))
STREET_TAG = re.compile(r'^street_([AB])_([123])$')
PLATE_TAG = re.compile(r'^plate_([123])$')
# 停车区两个识别点：共同场景配准后合并同车，再汇总状态；旧单点 bike_area 仍兼容。
BIKE_TAG = re.compile(r'^bike_area(_[12])?$')
THERMAL_CHILD = '--thermal-capture-child'
STREET_RESULT_TAGS = frozenset('street_%s_%d' % (s, n) for s in 'AB' for n in (1, 2, 3))
MAX_VEHICLES_PER_POINT = 1          # 比赛规则：每个街区识别点最多一辆非机动车违停
# 11-25 人偶：被车/人挡住一半的人偶分数常在0.40～0.50（A2 被电动车挡住的社区人员）。0.40～0.50 的框只在
# 离画面左右边缘≥15px 时才算；贴边的半个人偶多是相邻点位的，仍要≥0.50（B3 左缘半身人偶）。
PEOPLE_LOW_CONFIDENCE = .40
PEOPLE_CONFIDENCE = .50
PEOPLE_EDGE_MARGIN = 15
# 低分非社区框须在完整框上与高分车辆重合才排除；单纯下半身被车挡住仍保留。
PEOPLE_VEHICLE_MAX_PERSON_CONFIDENCE = .60
PEOPLE_VEHICLE_MIN_CONFIDENCE = .85


def _atomic_text(path, value):
    path = str(path)
    fd, temporary = tempfile.mkstemp(prefix='.writing_', dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class Speaker:
    def __init__(self, mute=False):
        self.mute = mute
        self.items = queue.Queue()
        self.thread = None
        if not mute:
            self.thread = threading.Thread(target=self._run, name='task_worker_speech')
            self.thread.daemon = True
            self.thread.start()

    def say(self, sentence):
        if not sentence or self.mute:
            return
        self.items.put(sentence)

    def _run(self):
        while True:
            sentence = self.items.get()
            try:
                if sentence is None:
                    return
                try:
                    process = subprocess.Popen(
                        ['espeak', '-v', 'zh', sentence], stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL)
                    process.wait()
                except OSError:
                    pass
            finally:
                self.items.task_done()

    def wait(self):
        if not self.mute:
            self.items.join()

    def close(self):
        if self.thread is not None:
            self.wait()
            self.items.put(None)
            self.thread.join()


class TaskWorker:
    def __init__(self, run_dir, mute=False):
        self.run_dir = Path(run_dir).resolve()
        self.store = mission_io.RunStore(str(self.run_dir))
        self.speaker = Speaker(mute)
        self.models = {}
        self.model_errors = {}
        self.completed = {}
        self.staged_images = {}
        self.started_at = time.time()
        self._configure_threads()
        import referee_client                      # 11-27 裁判系统上报（config/referee.yaml 没填就只打印）
        self.referee = referee_client.Referee(log_path=self.run_dir / 'referee_log.jsonl',
                                              printer=lambda text: print(text, flush=True))

    @staticmethod
    def _configure_threads():
        try:
            import torch
            torch.set_num_threads(2)
        except ImportError:
            pass
        try:
            import cv2
            cv2.setNumThreads(2)
        except ImportError:
            pass

    def _load(self, name, loader):
        try:
            self.models[name] = loader()
        except Exception as exc:
            self.model_errors[name] = '%s: %s' % (type(exc).__name__, exc)

    def load_models(self):
        """Attempt every task model before publishing worker_ready."""
        sys.path.insert(0, str(ROOT / 'vision_training'))
        sys.path.insert(0, str(ROOT / 'people_training'))
        sys.path.insert(0, str(ROOT / 'meter_labeling'))
        sys.path.insert(0, str(ROOT / 'plate_training'))
        sys.path.insert(0, str(ROOT / 'tiny_thermal' / 'src'))

        def people():
            import people_local
            index = json.loads((ROOT / 'people_training/latest_people.json').read_text(encoding='utf-8'))
            return people_local.load_model(index['model'])

        def vision(task):
            import predict
            return predict.load_model(task)

        def sign():
            from sign_detector import SignDetector
            from mission_sign import load_sign_config
            config = load_sign_config(str(ROOT / 'src/competition/config/sign.yaml'), require_enabled=False)
            return SignDetector(config)

        def meter():
            import read_electric_ocr
            return read_electric_ocr.load_reader()

        def dial():
            # 11-24 温湿度指针表（数显电表正上方，同一观察点同一画面）
            import dial_reader
            return dial_reader.DialReader()

        def plate():
            # 11-25：七字形候选（plate_training/plate_candidate.py，黑底+蓝底白字牌面自动定位、逐字识别）
            import torch
            import plate_candidate
            if plate_candidate.blue_model() is None:       # 蓝底模型启动时就加载，不拖到第一个车位
                raise RuntimeError('蓝底车牌模型缺失：%s' % plate_candidate.BLUE_MODEL)
            return {
                'module': plate_candidate,
                'model': torch.jit.load(str(plate_candidate.MODEL), map_location='cpu').eval(),
            }

        self._load('people', people)
        self._load('building_fire', lambda: vision('building_fire'))
        self._load('trash_sorting', lambda: vision('trash_sorting'))
        self._load('bike_state', lambda: vision('bike_state'))
        # 11-23 街区违停改用街区专用新车型模型（latest_bike_presence.json），停车区仍用 bike_state
        self._load('bike_presence', lambda: vision('bike_presence'))
        self._load('sign', sign)
        self._load('meter', meter)
        self._load('dial', dial)
        self._load('plate', plate)
        self._load('street_vehicles', lambda: __import__('street_vehicles'))
        self._warm_torch_models()
        self._warm_models_with_frame()
        for name, error in sorted(self.model_errors.items()):
            print('模型不可用 %s：%s' % (name, error), flush=True)
        ready = self.run_dir / 'worker_ready'
        fd = os.open(str(ready), os.O_CREAT | os.O_WRONLY, 0o644)
        os.close(fd)

    def _warm_torch_models(self):
        import torch
        with torch.no_grad():
            for name in ('people', 'building_fire', 'trash_sorting', 'bike_state', 'bike_presence'):
                if name not in self.models:
                    continue
                try:
                    model, metadata = self.models[name][:2]
                    size = int(metadata['image_size'])
                    model(torch.zeros((1, 3, size, size), dtype=torch.float32))
                except Exception as exc:
                    self.model_errors[name] = '%s warm-up: %s' % (type(exc).__name__, exc)
            if 'plate' in self.models:
                try:
                    model = self.models['plate']['model']
                    model(torch.zeros((1, 1, 48, 48), dtype=torch.float32))
                except Exception as exc:
                    self.model_errors['plate'] = '%s warm-up: %s' % (type(exc).__name__, exc)

    def _image_paths(self, job):
        images = job.get('images')
        if not isinstance(images, list) or not images:
            raise ValueError('任务 images 必须是非空列表')
        paths = []
        for relative in images:
            if not isinstance(relative, str):
                raise ValueError('图片路径必须是相对路径')
            path = (self.run_dir / relative).resolve()
            if self.run_dir not in path.parents:
                raise ValueError('图片路径越出 run_dir')
            if not path.is_file():
                raise ValueError('图片不存在：%s' % relative)
            paths.append((relative, path))
        return paths

    @staticmethod
    def _read_frames(paths):
        import cv2
        frames = []
        for relative, path in paths:
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError('无法读取图片：%s' % relative)
            frames.append((relative, frame))
        return frames

    def _save_annotated(self, job_id, index, frame):
        name = '%s_%02d.jpg' % (mission_io.file_tag(job_id), index)
        relative = str(Path('annotated_frames') / name)
        self.staged_images[relative] = frame.copy()
        return relative

    def _warm_models_with_frame(self):
        import numpy as np
        import torch
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        with torch.no_grad():
            for name in ('building_fire', 'trash_sorting', 'bike_state', 'bike_presence'):
                if name not in self.models:
                    continue
                try:
                    import predict
                    model, metadata = self.models[name][:2]
                    # TorchScript's second detector invocation can compile the
                    # profiled graph. Finish it before worker_ready, not at A楼.
                    for _ in range(2 if name == 'building_fire' else 1):
                        predict.infer(model, metadata, frame)
                except Exception as exc:
                    self.model_errors[name] = '%s warm-up: %s' % (type(exc).__name__, exc)
            if 'people' in self.models:
                try:
                    import people_local
                    model, metadata = self.models['people']
                    people_local.detections(model, frame, metadata['image_size'],
                                            confidence=.50, unique_x=True)
                except Exception as exc:
                    self.model_errors['people'] = '%s warm-up: %s' % (type(exc).__name__, exc)
            if 'sign' in self.models:
                try:
                    self.models['sign'].classify(frame)
                except Exception as exc:
                    self.model_errors['sign'] = '%s warm-up: %s' % (type(exc).__name__, exc)
            if 'meter' in self.models:
                try:
                    import read_electric_ocr
                    read_electric_ocr.read_frame(frame, self.models['meter'], .05)
                except Exception as exc:
                    self.model_errors['meter'] = '%s warm-up: %s' % (type(exc).__name__, exc)
            if 'plate' in self.models:
                try:
                    self.models['plate']['module'].analyze(frame, self.models['plate']['model'])
                except Exception as exc:
                    self.model_errors['plate'] = '%s warm-up: %s' % (type(exc).__name__, exc)

    @staticmethod
    def _display_name(tag):
        if STREET_TAG.match(tag or ''):
            street = STREET_TAG.match(tag).group(1)
            return '%s街区人偶与非机动车' % street
        if tag in TRAFFIC_TAGS:
            return '红绿灯%s' % tag.rsplit('_', 1)[1]
        return {
            'sign': '指示牌', 'building_A': '楼宇火灾A楼',
            'building_B': '楼宇火灾B楼', 'building_C': '楼宇火灾C楼',
            'building_D': 'D楼热像', 'meter': '站房仪表', 'trash': '垃圾桶',
            'bike_area': '停车区非机动车', 'bike_area_1': '停车区非机动车第1部分',
            'bike_area_2': '停车区非机动车第2部分',
        }.get(tag, '车牌' if PLATE_TAG.match(tag or '') else tag or '识别任务')

    @staticmethod
    def _box_label(item):
        label = item.get('label') or item.get('bin_type') or ''
        names = {'community': '社区人员', 'non_community': '非社区人员',
                 'back': '背面人偶（不计数）',
                 'normal': '正常', 'fallen': '倒伏', 'uncertain': '状态待确认',
                 'fire_icon': '火苗', 'nameplate': '楼名牌',
                 'non_motor_vehicle': '非机动车', 'waste_sticker': '垃圾贴纸',
                 'recyclable_bin': '可回收物桶', 'hazardous_bin': '有害垃圾桶',
                 'kitchen_bin': '厨余垃圾桶', 'other_bin': '其他垃圾桶'}
        text = names.get(label, label)
        if item.get('lid_state'):
            text += '打开' if item['lid_state'] == 'open' else '关闭'
        return text or None

    @staticmethod
    def _append_box(boxes, rect, label, color):
        if isinstance(rect, (list, tuple)) and len(rect) == 4:
            boxes.append((rect, label, color))

    def _result_boxes(self, tag, data, index):
        boxes = []

        def add_objects(objects):
            colors = {'community': (0, 190, 0),
                      'non_community': (0, 0, 230),
                      'back': (200, 140, 0),
                      'fallen': (0, 80, 255),
                      'fire_icon': (0, 80, 255)}
            for item in objects or []:
                rect = item.get('bbox') or item.get('bbox_xyxy')
                color = colors.get(item.get('label'), (0, 210, 0))
                self._append_box(boxes, rect, self._box_label(item), color)

        if STREET_TAG.match(tag or ''):
            people_frames = data.get('frames', [])
            if index < len(people_frames):
                add_objects(people_frames[index].get('detections'))
            vehicle_frames = data.get('street_vehicle', {}).get('frames', [])
            if index < len(vehicle_frames):
                add_objects(vehicle_frames[index].get('detections'))
            return boxes
        if tag in ('building_A', 'building_B', 'building_C'):
            rows = data.get('frame_results', [])
            if index < len(rows):
                add_objects(rows[index].get('detections'))
        elif tag == 'sign':
            rows = data.get('frames', [])
            if index < len(rows):
                self._append_box(boxes, rows[index].get('bbox'), '禁止直行指示牌', (0, 220, 0))
        elif tag == 'meter':
            rows = data.get('frames', [])
            if index < len(rows):
                row = rows[index]
                candidates = row.get('candidates') or []
                rect = candidates[0].get('bbox') if candidates else row.get('screen_bbox')
                self._append_box(boxes, rect, row.get('candidate') or '电表数字区', (0, 220, 0))
        elif PLATE_TAG.match(tag or ''):
            rows = data.get('frames', [])
            if index < len(rows):
                row = rows[index]
                detection = row.get('plate_detection') or {}
                rect = detection.get('bbox_xyxy')
                color = (0, 220, 0) if row.get('accepted_plate') else (0, 170, 255)
                self._append_box(boxes, rect, row.get('final_plate') or '车牌候选', color)
        elif tag == 'trash':
            rows = data.get('frame_results', [])
            if index < len(rows):
                add_objects(rows[index].get('detections'))
        elif BIKE_TAG.match(tag or ''):
            rows = data.get('frames', [])
            if index < len(rows):
                add_objects(rows[index].get('detections'))
        return boxes

    def _result_title(self, tag, payload):
        name = self._display_name(tag)
        if payload['status'] == 'failed':
            reason = payload.get('error', '识别失败')
            reason = re.sub(r'^[A-Za-z]+(?:Error|Exception):\s*', '', reason)
            return '%s：未识别（%s）' % (name, reason)
        data = payload.get('data', {})
        if tag == 'bike_area_2' and data.get('parking_scene'):
            return '停车区整体：%s' % (payload.get('sentence') or '未识别')
        if tag == 'sign' and data.get('state') == 'absent':
            return '指示牌：未发现禁止直行指示牌'
        if STREET_TAG.match(tag or ''):
            street = STREET_TAG.match(tag).group(1)
            person = ('社区%d人，非社区%d人' % (data.get('community_count', 0),
                                                data.get('non_community_count', 0))
                      if data.get('people_recognized') else '人数未识别（未检测到正面人偶）')
            vehicle = data.get('street_vehicle', {}).get('vehicle_count')
            vehicle_text = ('%s街区无违停' % street if vehicle == 0 else
                            '%s街区有%d辆非机动车违停' % (street, vehicle) if vehicle is not None else '违停未识别')
            point = STREET_TAG.match(tag).group(2)
            return '%s街区第%s点：%s；%s' % (street, point, person, vehicle_text)
        sentence = payload.get('sentence')
        if not sentence or sentence == '未识别':
            reasons = {
                'building_A': '楼名未通过多帧确认',
                'building_B': '楼名未通过多帧确认',
                'building_C': '楼名未通过多帧确认',
                'meter': '表盘未配准且未获得一致的电表读数',
                'trash': '未获得两帧一致的垃圾桶结果',
                'bike_area': '车辆数量与状态未通过多帧确认',
            }
            reason = ('没有可输出的车牌候选' if PLATE_TAG.match(tag or '') else
                      reasons.get('bike_area' if BIKE_TAG.match(tag or '') else tag, '未获得有效结果'))
            if tag == 'trash' and not any(row.get('bins') for row in data.get('frame_results', [])):
                reason = '未检测到垃圾桶'
            return '%s：未识别（%s）' % (name, reason)
        return '%s：%s' % (name, sentence or '未识别')

    @staticmethod
    def _wrap_result_text(words, width, size):
        """Wrap Chinese text by its rendered width, preserving every character."""
        font = vision_overlay._font(size)
        lines, line = [], ''
        for character in words:
            if character == '\n':
                lines.append(line)
                line = ''
                continue
            trial = line + character
            pixels = font.getsize(trial)[0] if font is not None else len(trial) * size
            if line and pixels > width:
                lines.append(line)
                line = character
            else:
                line = trial
        if line or not lines:
            lines.append(line)
        return lines

    def _result_banner(self, frame, title, subtitle):
        import cv2
        width = frame.shape[1] - 16
        titles = self._wrap_result_text(title, width, 24)
        subtitles = self._wrap_result_text(subtitle, width, 17)
        output, height = vision_overlay.banner(frame, titles[0], subtitle=subtitles[0])
        extra = 29 * (len(titles) - 1) + 21 * (len(subtitles) - 1)
        if extra:
            output = cv2.copyMakeBorder(output, extra, 0, 0, 0, cv2.BORDER_CONSTANT,
                                       value=(25, 25, 25))
            height += extra
            output[:height] = (25, 25, 25)
            for index, line in enumerate(titles):
                vision_overlay.text(output, line, (8, 5 + 29 * index), size=24)
            for index, line in enumerate(subtitles):
                vision_overlay.text(output, line,
                                    (8, 34 + 29 * (len(titles) - 1) + 21 * index),
                                    (200, 200, 200), 17)
        return output, height

    @staticmethod
    def _result_subtitle(tag):
        if STREET_TAG.match(tag or ''):
            return '依据：人偶模型（同列去重）与街区非机动车检测'
        if tag in ('building_A', 'building_B', 'building_C'):
            return '依据：楼名牌与火苗检测，多帧确认'
        if tag == 'sign':
            return '依据：指示牌图像检测'
        if tag == 'meter':
            return '依据：表盘配准与指针角度标定（红/蓝线为识别指针）、数显屏定位与读数复核'
        if PLATE_TAG.match(tag or ''):
            return '依据：牌面定位与逐字/OCR候选；完整读数优先，否则按候选频次选择'
        if tag == 'trash':
            return '依据：垃圾桶、桶盖与投放图案识别'
        if tag == 'bike_area_2':
            return '依据：双视角场景配准、同车同编号去重与状态检测'
        if BIKE_TAG.match(tag or ''):
            return '依据：非机动车状态检测，多帧确认'
        if tag == 'building_D':
            return '依据：热像仪与四点位置标定，局部对比和多帧确认'
        return '依据：任务图像识别'

    def _publish_result_image(self, job_id, tag, payload, source_frames):
        import cv2
        self._publish_debug_frames()
        if tag == 'sign':
            existing = self._existing_sign_image(job_id)
            if existing:
                payload['annotated'] = existing
                return existing[0]
            if payload.get('data', {}).get('source') == 'cruise_local_decision':
                return None          # 巡航判为无牌：按用户要求不出结果图、不弹窗
        annotated = payload.get('annotated') or []
        relative = annotated[0] if annotated else None
        frame_index = payload.get('data', {}).get('representative_frame', 0)
        if relative:
            match = re.search(r'_(\d+)\.jpg$', relative)
            if match and 'representative_frame' not in payload.get('data', {}):
                frame_index = max(0, int(match.group(1)) - 1)
            frame = None
        else:
            frame = None
        scene_preview = payload.get('data', {}).get('parking_scene_preview') if tag == 'bike_area_2' else None
        if scene_preview:
            frame = self.staged_images.get(scene_preview)
            if frame is None:
                frame = cv2.imread(str(self.run_dir / scene_preview))
        if frame is None and source_frames and tag != 'building_D':
            frame_index = min(frame_index, len(source_frames) - 1)
            frame = source_frames[frame_index][1].copy()
        if frame is None and relative:
            frame = self.staged_images.get(relative)
            if frame is None:
                frame = cv2.imread(str(self.run_dir / relative))
        if frame is None:
            frame = cv2.imread(str(self.run_dir / annotated[0])) if annotated else None
        if frame is None:
            frame = cv2.imread(str(self.run_dir / 'annotated' / (mission_io.file_tag(job_id) + '_thermal.png')))
        if frame is None:
            frame = cv2.imread(str(self.run_dir / 'annotated' / (mission_io.file_tag(job_id) + '_thermal.jpg')))
        if frame is None:
            frame = __import__('numpy').zeros((480, 640, 3), dtype='uint8')

        import vision_overlay
        if tag == 'meter':
            rows = payload.get('data', {}).get('dial_frames') or []
            if frame_index < len(rows) and rows[frame_index].get('geometry'):
                import dial_reader
                dial_reader.draw(frame, rows[frame_index]['geometry'])
        result_boxes = [] if scene_preview else self._result_boxes(tag, payload.get('data', {}), frame_index)
        for rect, label, color in result_boxes:
            try:
                vision_overlay.box(frame, rect, color, label)
            except (TypeError, ValueError, OverflowError):
                continue
        subtitle = self._result_subtitle(tag)
        if tag in ('building_A', 'building_B', 'building_C') and payload.get('data', {}).get('output_first_name_candidate'):
            subtitle = '依据：楼名逐字识别与火苗检测，多帧择优'
        if tag == 'bike_area_2':
            scene = payload.get('data', {}).get('parking_scene') or {}
            if scene.get('registration', {}).get('status') != 'confirmed':
                subtitle = ('依据：两点多帧检测；一侧无检出车辆，无重复候选' if
                            scene.get('status') == 'confirmed' else
                            '依据：两点原图复核；共同场景或同车关系尚未确认')
        output, _ = self._result_banner(frame, self._result_title(tag, payload), subtitle)
        directory = self.run_dir / 'annotated'
        directory.mkdir(parents=True, exist_ok=True)
        target = directory / (mission_io.file_tag(job_id) + '_result.jpg')
        temporary = directory / (mission_io.file_tag(job_id) + '_result.tmp.jpg')
        try:
            if not cv2.imwrite(str(temporary), output):
                raise IOError('结果图JPEG写入失败：%s' % target)
            with temporary.open('rb') as stream:
                os.fsync(stream.fileno())
            os.replace(str(temporary), str(target))
        finally:
            if temporary.exists():
                temporary.unlink()
        payload['annotated'] = [str(target.relative_to(self.run_dir))]
        return payload['annotated'][0]

    def _existing_sign_image(self, job_id):
        prefix = mission_io.file_tag(job_id)
        candidates = sorted((self.run_dir / 'annotated').glob(prefix + '_result.jpg'))
        return [str(path.relative_to(self.run_dir)) for path in candidates[:1]
                if path.is_file()]

    def _publish_debug_frames(self):
        import cv2
        directory = self.run_dir / 'annotated_frames'
        directory.mkdir(parents=True, exist_ok=True)
        for relative, frame in self.staged_images.items():
            target = self.run_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.stem + '.tmp' + target.suffix)
            if not cv2.imwrite(str(temporary), frame):
                raise IOError('不能写调试结果图：' + str(target))
            os.replace(str(temporary), str(target))

    def _move_legacy_debug_frames(self, job_id):
        source = self.run_dir / 'annotated'
        destination = self.run_dir / 'annotated_frames'
        if not source.is_dir():
            return
        destination.mkdir(parents=True, exist_ok=True)
        prefix = mission_io.file_tag(job_id) + '_'
        for path in source.glob(prefix + '*.jpg'):
            if path.name.endswith('_result.jpg'):
                continue
            target = destination / path.name
            if not target.exists():
                os.replace(str(path), str(target))

    @staticmethod
    def _mode(values):
        counts = Counter(values)
        if not counts:
            return None
        best = max(counts.values())
        winners = [value for value, count in counts.items() if count == best]
        return sorted(winners, key=lambda value: str(value))[0]

    @staticmethod
    def _representative(annotated, index):
        if not annotated:
            return annotated
        index = max(0, min(int(index), len(annotated) - 1))
        return [annotated[index]] + annotated[:index] + annotated[index + 1:]

    @staticmethod
    def _two_equal(values):
        return len(values) >= 2 and values[0] == values[1]

    def _people(self, tag, frames, job_id):
        import people_local
        model, metadata = self.models['people']
        street = STREET_TAG.match(tag).group(1)
        per_frame, annotated = [], []
        for index, (relative, frame) in enumerate(frames, 1):
            detections, elapsed_ms = people_local.detections(
                model, frame, metadata['image_size'], confidence=PEOPLE_LOW_CONFIDENCE, unique_x=True)
            detections = self._people_filter(detections, frame.shape[1])
            detections, vehicle_check = self._people_vehicle_check(detections, frame)
            counts = Counter(item['label'] for item in detections)
            per_frame.append({'community': counts['community'],
                              'non_community': counts['non_community'],
                              'detections': [dict(label=item['label'], bbox=item['bbox'],
                                                  confidence=item.get('confidence'))
                                             for item in detections],
                              'elapsed_ms': round(elapsed_ms, 2),
                              'vehicle_check': vehicle_check})
            annotated.append(self._save_annotated(job_id, index, people_local.draw(frame, detections)))
            if len(per_frame) == 2 and (per_frame[0]['community'], per_frame[0]['non_community']) == (
                    per_frame[1]['community'], per_frame[1]['non_community']):
                break
        chosen = self._mode([(row['community'], row['non_community']) for row in per_frame])
        if chosen is None:
            raise RuntimeError('三帧都没有有效人偶结果')
        community, non_community = chosen
        representative_index = next(index for index, row in enumerate(per_frame)
                                    if (row['community'], row['non_community']) == chosen)
        recognized = any(row['community'] + row['non_community'] > 0 for row in per_frame)
        sentence = None if recognized else '未识别'
        return {'status': 'ok', 'sentence': sentence,
                'annotated': self._representative(annotated, representative_index),
                'data': {'street': street, 'people_recognized': recognized,
                         'community_count': community,
                         'non_community_count': non_community, 'frames': per_frame,
                         'representative_frame': representative_index,
                         'confidence_threshold': .50, 'deduplication': 'same horizontal column per frame',
                         'vehicle_confusion_filter': 'low-score non-community box must almost fully match a high-score vehicle; partial occlusion retained',
                         'cross_view_deduplication': 'not performed; point counts are summed'} }

    @staticmethod
    def _people_filter(detections, width):
        kept = []
        for item in detections:
            x1, _, x2, _ = item['bbox']
            if item.get('confidence', 1.0) >= PEOPLE_CONFIDENCE or (
                    x1 >= PEOPLE_EDGE_MARGIN and x2 <= width - PEOPLE_EDGE_MARGIN):
                kept.append(item)
        return kept

    @staticmethod
    def _person_matches_vehicle(person, vehicle):
        """Require a full-object match, preserving people whose legs are occluded."""
        if (person.get('label') != 'non_community' or
                person.get('confidence', 1.) >= PEOPLE_VEHICLE_MAX_PERSON_CONFIDENCE or
                vehicle.get('label') not in ('normal', 'fallen', 'uncertain') or
                vehicle.get('confidence', 0.) < PEOPLE_VEHICLE_MIN_CONFIDENCE):
            return False
        x1, y1, x2, y2 = person['bbox']
        a, b, c, d = vehicle['bbox']
        person_area = max(0., x2 - x1) * max(0., y2 - y1)
        vehicle_area = max(0., c - a) * max(0., d - b)
        intersection = max(0., min(x2, c) - max(x1, a)) * max(0., min(y2, d) - max(y1, b))
        union = person_area + vehicle_area - intersection
        return (person_area > 0 and union > 0 and
                intersection / person_area >= .85 and intersection / union >= .65 and
                y1 >= b - .15 * (d - b))

    def _people_vehicle_check(self, detections, frame):
        """Use a second detector only for ambiguous non-community candidates.

        Vehicle evidence covers the full image: an adjacent point's vehicle is
        excluded from this point's vehicle count but must not become a person.
        Neither the vehicle counting region nor either model is changed here.
        """
        audit = {'status': 'not_needed', 'excluded': []}
        if not any(item['label'] == 'non_community' and
                   item.get('confidence', 1.) < PEOPLE_VEHICLE_MAX_PERSON_CONFIDENCE
                   for item in detections):
            return detections, audit
        if 'bike_state' not in self.models:
            audit['status'] = 'vehicle_model_unavailable'
            return detections, audit
        import predict
        model, metadata, directory = self.models['bike_state']
        started = time.monotonic()
        try:
            result = predict.infer(model, dict(metadata, confidence=max(
                PEOPLE_VEHICLE_MIN_CONFIDENCE, metadata.get('confidence', 0.))), frame)
        except Exception as exc:
            audit.update(status='vehicle_check_failed', error='%s: %s' % (type(exc).__name__, exc))
            return detections, audit
        vehicles = result['detections']
        kept = []
        for person in detections:
            matched = next((v for v in vehicles if self._person_matches_vehicle(person, v)), None)
            if matched is None:
                kept.append(person)
            else:
                audit['excluded'].append({'person': person, 'vehicle': matched})
        audit.update(status='checked', model=str(directory),
                     elapsed_ms=round((time.monotonic() - started) * 1000, 2))
        return kept, audit

    def _street_vehicle(self, tag, frames, job_id, people_boxes=None):
        import predict
        helper = self.models['street_vehicles']
        if 'bike_presence' in self.models:
            model, metadata, directory = self.models['bike_presence']
            count_objects = helper.counted_objects           # 街区模型：底边≥75%画面高 + NMS0.25，不截断
            if people_boxes and hasattr(helper, 'front_of_people'):
                # 11-28：人偶前面 + 低门槛（模型先按 FRONT_CONFIDENCE 出候选）
                metadata = dict(metadata, confidence=min(metadata.get('confidence', .25), helper.FRONT_CONFIDENCE))
                count_objects = lambda result, frame: helper.front_of_people(result, frame, people_boxes)
        else:
            model, metadata, directory = self.models['bike_state']
            metadata = dict(metadata, confidence=helper.CONFIDENCE)
            count_objects = helper.foreground
        point = STREET_TAG.match(tag).group(2)
        street = STREET_TAG.match(tag).group(1)
        counts, records, annotated = [], [], []
        for index, (relative, frame) in enumerate(frames, 1):
            result = predict.infer(model, metadata, frame)
            found = count_objects(result, frame)
            # 11-25 规则：每个街区识别点最多1辆非机动车违停 → 只保留置信度最高的一辆，输出 0 或 1
            if len(found) > MAX_VEHICLES_PER_POINT:
                found = sorted(found, key=lambda item: item.get('confidence', 0.0), reverse=True)[:MAX_VEHICLES_PER_POINT]
            counts.append(len(found))
            view = dict(result, task='bike_presence', detections=found,
                        vehicle_count=len(found), counts={'non_motor_vehicle': len(found)})
            annotated.append(self._save_annotated(job_id + '_vehicle', index,
                                                  predict.annotate(frame, view)))
            records.append({'count': len(found), 'detections': found,
                            'ignored_background': len(result['detections']) - len(found)})
        # 全部帧多数表决、平票取小（11-23 现场B3低置信车逐帧0/1跳变，前2帧一致就停会判错）
        count = helper.vote(counts)
        representative_index = next(index for index, value in enumerate(counts) if value == count)
        sentence = '%s街区有%d辆非机动车违停' % (street, count) if count else '%s街区无违停' % street
        return {'status': 'ok', 'sentence': sentence,
                'annotated': self._representative(annotated, representative_index),
                'data': {'street': street, 'point': int(point), 'vehicle_count': count,
                         'frame_counts': counts, 'frames': records,
                         'representative_frame': representative_index,
                         'counting_rule': metadata.get('street_counting') or {'confidence': helper.CONFIDENCE,
                                             'bottom': helper.FOREGROUND_BOTTOM,
                                             'min_width': helper.MIN_WIDTH,
                                             'min_aspect': helper.MIN_ASPECT,
                                             'max_per_point': helper.MAX_PER_POINT},
                         'model': str(directory)}}

    def _sign(self, frames, job_id):
        detector = self.models['sign']
        import sign_detector
        outputs, annotated = [], []
        for index, (relative, frame) in enumerate(frames, 1):
            result = detector.classify(frame)
            outputs.append(result)
            annotated.append(self._save_annotated(job_id, index, sign_detector.annotate(frame, result)))
            if len(outputs) == 2 and outputs[0]['state'] == outputs[1]['state']:
                break
        state = self._mode([item['state'] for item in outputs])
        if state == 'present':
            sentence = '前方是禁止直行指示牌'
        elif state == 'absent':
            sentence = None
        else:
            sentence = '未识别'
        representative_index = next(index for index, item in enumerate(outputs)
                                    if item['state'] == state)
        return {'status': 'ok', 'sentence': sentence,
                'annotated': self._representative(annotated, representative_index),
                'data': {'state': state, 'frames': outputs,
                         'representative_frame': representative_index}}

    def _building(self, tag, frames, job_id):
        import predict
        model, metadata, directory = self.models['building_fire']
        output_first = metadata.get('output_first_name_candidate', False)
        results, annotated, votes = [], [], []
        for index, (relative, frame) in enumerate(frames, 1):
            result = predict.infer(model, metadata, frame)
            results.append(result)
            annotated.append(self._save_annotated(job_id, index, predict.annotate(frame, result)))
            reading = result.get('name_reading') or {}
            # 11-23 接入诊断：只采用识别器自己接受的楼名。原先单个裁剪分数≥0.62 就投票，
            # 现场B楼"嘉禾"三帧都被识别器拒识（读成金辉/金茂），融合后却输出"金茂大厦"。
            crop_checks = reading.get('crop_checks') or []
            crop_best = max(crop_checks, key=lambda item: item.get('score', 0.0), default=None)
            if reading.get('name') and crop_best and crop_best.get('candidate') == reading['name']:
                vote = dict(candidate=reading['name'], score=max(reading.get('score', 0.0), crop_best['score']),
                            source='crop_consensus')
            elif reading.get('name'):
                vote = dict(candidate=reading['name'], score=reading.get('score', 0.0),
                            source='full_frame')
            elif output_first and reading.get('candidate'):
                vote = dict(candidate=reading['candidate'], score=reading.get('score', 0.0),
                            source='first_candidate')
            else:
                vote = dict(candidate=None, score=0.0, source='rejected')
            result['worker_name_vote'] = vote
            votes.append(vote)
            if (len(votes) == 2 and votes[0]['candidate'] is not None and
                    votes[0]['candidate'] == votes[1]['candidate'] and
                    results[0].get('fire_count') == results[1].get('fire_count')):
                break
        name = self._mode([vote['candidate'] for vote in votes if vote['candidate']])
        supporter_indices = [index for index, vote in enumerate(votes)
                             if name and vote['candidate'] == name]
        supporters = [results[index] for index in supporter_indices]
        mean_score = (sum(votes[index]['score'] for index in supporter_indices) / len(supporter_indices)
                      if supporters else 0.0)
        recognized = len(supporters) >= 2 and mean_score >= .60
        vote_rule = 'strict'
        # 11-28: random two-character names, user requests top candidate even
        # without sufficient confidence/consensus. Do not resurrect the old
        # finite-name classifier or synthesize a name when no reading exists.
        if not recognized and output_first:
            available = [vote for vote in votes if vote['candidate']]
            if available:
                counts = Counter(vote['candidate'] for vote in available)
                name = max(counts, key=lambda candidate: (
                    counts[candidate],
                    sum(vote['score'] for vote in available if vote['candidate'] == candidate) / counts[candidate]))
                supporter_indices = [i for i, vote in enumerate(votes) if vote['candidate'] == name]
                supporters = [results[i] for i in supporter_indices]
                mean_score = sum(votes[i]['score'] for i in supporter_indices) / len(supporter_indices)
                recognized, vote_rule = True, 'first_candidate'
        if not recognized:
            pooled = self._pooled_name_vote(results)
            if pooled:
                name, supporter_indices, mean_score = pooled
                supporters = [results[index] for index in supporter_indices]
                recognized, vote_rule = True, 'pooled_crops'
        representative_index = supporter_indices[0] if supporter_indices else 0
        if not recognized:
            sentence = '未识别'
            fire_count = None
        else:
            fire_count = self._mode([result.get('fire_count', 0) for result in supporters])
            sentence = '%s发现火灾隐患%d个' % (name, fire_count)
        return {'status': 'ok', 'sentence': sentence,
                'annotated': self._representative(annotated, representative_index),
                'data': {'building_name': name if recognized else None,
                         'name_votes': len(supporters), 'name_mean_score': round(mean_score, 4),
                         'name_vote_scores': [round(votes[index]['score'], 4)
                                              for index in supporter_indices],
                         'crop_support_frames': sum(vote['source'] == 'crop_consensus'
                                                    and vote['candidate'] == name for vote in votes),
                         'fire_count': fire_count,
                         'frame_results': results, 'representative_frame': representative_index,
                         'model': str(directory),
                         'name_model': metadata.get('name_model_directory'),
                         'output_first_name_candidate': bool(output_first),
                         'vote_rule': vote_rule,
                         'consensus': ('prefer multi-frame majority; without enough confidence or votes, output first candidate'
                                       if output_first else
                                       'same name from highest crop check or accepted full-frame read in at least 2 frames; mean vote score >= .60; '
                                       'fallback: pooled crop reads >=75% one name, majority in >=2 frames, mean score >= .70')}}

    @staticmethod
    def _pooled_name_vote(results):
        """11-25：每帧单独都没通过（整帧与两个小裁剪不完全一致）时，把各帧的整帧+裁剪读数合在一起投票。
        现场A楼华鑫三帧分别被一个裁剪读成华庭而全部拒识，合起来9次读数里华鑫7次。
        要求：至少2帧检出名牌；同一楼名占全部读数≥75%、在≥2帧里是多数、平均分≥0.70。"""
        from collections import Counter
        reads, frame_majority = [], {}
        for index, result in enumerate(results):
            reading = result.get('name_reading') or {}
            if not reading.get('candidate'):
                continue
            items = [(reading['candidate'], reading.get('score', 0.0))]
            items += [(check.get('candidate'), check.get('score', 0.0)) for check in reading.get('crop_checks') or []]
            reads.extend(items)
            top, count = Counter(name for name, _ in items).most_common(1)[0]
            if count * 2 > len(items):
                frame_majority[index] = top
        if len(frame_majority) < 2 or not reads:
            return None
        name, count = Counter(n for n, _ in reads).most_common(1)[0]
        frames = [index for index, top in sorted(frame_majority.items()) if top == name]
        scores = [score for n, score in reads if n == name]
        mean = sum(scores) / len(scores)
        if count >= .75 * len(reads) and len(frames) >= 2 and mean >= .70:
            return name, frames, mean
        return None

    @staticmethod
    def _dial_value(values, spread):
        """指针表多帧：至少2帧读数相差不超过 spread 才输出（取这些帧的中位数）；否则未识别，不报单帧猜测。
        11-24 实车 mission 停车点比采样远，表盘配准失败或读数不稳，宁可未识别也不报错数。"""
        import statistics
        values = [v for v in values if v is not None]
        best = []
        for center in values:
            close = [v for v in values if abs(v - center) <= spread]
            if len(close) > len(best):
                best = close
        if not values:
            return None
        if len(best) < 2:
            # 11-28 用户：比赛中读错与未识别同样不得分，读数不一致也输出第一候选（全部帧中位数）
            return int(round(statistics.median(values)))
        return int(round(statistics.median(best)))

    def _meter(self, frames, job_id):
        import read_electric_ocr
        reader = self.models['meter']
        dial = self.models.get('dial')
        rows, annotated, dial_rows = [], [], []
        for index, (relative, frame) in enumerate(frames, 1):
            result = read_electric_ocr.read_frame(frame, reader, .05)
            rows.append(result)
            image = read_electric_ocr.annotate(frame, result, result.get('candidate'))
            dial_row = {'temperature': None, 'humidity': None}
            if dial is not None:
                try:
                    import dial_reader
                    got = dial.read(frame)
                    image = dial_reader.annotate(image, got, dial)
                    dial_row = {key: got.get(key) for key in ('temperature', 'humidity', 'inliers', 'reason')}
                    dial_row['angles'] = list(got.get('angles') or [])
                    dial_row['geometry'] = dial_reader.geometry(got, dial)
                except Exception as exc:
                    dial_row['error'] = '%s: %s' % (type(exc).__name__, exc)
            dial_rows.append(dial_row)
            annotated.append(self._save_annotated(job_id, index, image))
        readings = [row.get('candidate') for row in rows]
        # 电表：取各帧最多的读数（11-24 新样本16组：3帧中2帧一致 15/16）。11-28 用户：三项都要输出，
        # 没有两帧一致时也输出第一候选（出现最多、并列取先出现的帧），不再报未识别。
        valid = [reading for reading in readings if reading]
        counts = Counter(valid)
        value = max(valid, key=lambda reading: (counts[reading], -valid.index(reading))) if valid else None
        temperature = self._dial_value([r.get('temperature') for r in dial_rows], 3)
        humidity = self._dial_value([r.get('humidity') for r in dial_rows], 6)
        parts = []
        # 手册句式"XX表读数为XXXXX"；湿度按相对湿度单位%RH输出。
        if value:
            parts.append('电表读数为%skWh' % value)
        if temperature is not None:
            parts.append('温度表读数为%d度' % temperature)
        if humidity is not None:
            parts.append('湿度表读数为%d%%RH' % humidity)
        sentence = '，'.join(parts) if parts else '未识别'
        representative_index = next((index for index, reading in enumerate(readings)
                                     if value and reading == value),
                                    next((index for index, row in enumerate(dial_rows) if row.get('geometry')), 0))
        return {'status': 'ok', 'sentence': sentence,
                'annotated': self._representative(annotated, representative_index),
                'data': {'reading': value, 'temperature': temperature, 'humidity': humidity,
                         'dial_frames': dial_rows, 'frames': rows,
                         'representative_frame': representative_index,
                         'consensus': 'electric: >=2 frames with the same reading; dial: median of registered frames',
                         'screen_localization': 'brightness-based', 'screen_confidence': .05}}

    def _plate(self, tag, frames, job_id):
        import cv2
        module = self.models['plate']['module']
        model = self.models['plate']['model']
        candidates, records, annotated = [], [], []
        for index, (relative, frame) in enumerate(frames, 1):
            result = module.analyze(frame, model)
            value = module.candidate_reading(result)
            candidates.append(value)
            marked = frame.copy()
            if result.get('bbox'):
                x1, y1, x2, y2 = result['bbox']
                cv2.rectangle(marked, (x1, y1), (x2, y2),
                               (0, 200, 0) if result.get('plate') else (0, 180, 255), 2)
            annotated.append(self._save_annotated(job_id, index, marked))
            records.append({'plate_detection': {'bbox_xyxy': result.get('bbox')} if result.get('bbox') else None,
                            'final_plate': value, 'candidate': value,
                            'accepted_plate': result.get('plate'),
                            'confidence_passed': bool(result.get('plate')),
                            'scores': result.get('scores'), 'reason': result.get('reason'), 'image': relative,
                            'method': result.get('method'), 'ocr': result.get('ocr')})
        vote = module.vote_readings(candidates)
        value = vote['reading']
        accepted = any(item.get('accepted_plate') == value for item in records) if value else False
        if value:
            number = PLATE_TAG.match(tag).group(1)
            sentence = self._plate_sentence(number, value, accepted)
        else:
            sentence = '未识别'
        representative_index = next((index for index, item in enumerate(records)
                                     if value and item.get('accepted_plate') == value),
                                    next((index for index, item in enumerate(records)
                                          if value and item.get('final_plate') == value),
                                    next((index for index, item in enumerate(records)
                                          if item.get('plate_detection')), 0)))
        return {'status': 'ok', 'sentence': sentence,
                'annotated': self._representative(annotated, representative_index),
                'data': {'plate_number': value, 'frames': records,
                         'representative_frame': representative_index,
                         'read_status': ('complete' if vote['complete'] else 'partial') if value else 'none',
                         'confidence_passed': accepted, 'vote_count': vote['votes'],
                         'consensus': vote['rule'] + '; low-confidence candidates included; ties use first frame',
                         'recognition': 'plate_candidate blue priority, black for clear dark panels, local OCR fallback',
                         'model': str(module.MODEL)}}

    @staticmethod
    def _plate_sentence(number, value, confidence_passed):
        if confidence_passed:
            return '%s号停车场车牌号为%s' % (number, value)
        return '%s号停车场车牌候选为%s' % (number, value)

    @staticmethod
    def _trash_sentence(bucket):
        # 手册句式：XX垃圾桶状态为（打开/关闭），垃圾桶里的垃圾为XX，投放（正确/错误）；没识别出的部分不念
        names = {'recyclable_bin': '可回收垃圾桶', 'hazardous_bin': '有害垃圾桶',
                 'kitchen_bin': '厨余垃圾桶', 'other_bin': '其他垃圾桶'}
        states = {'open': '打开', 'closed': '关闭'}
        correctness = {'correct': '正确', 'incorrect': '错误'}
        text = '%s状态为%s' % (names.get(bucket.get('bin_type'), '垃圾桶'),
                               states.get(bucket.get('lid_state'), '未识别'))
        if bucket.get('waste_name'):
            text += '，垃圾桶里的垃圾为%s' % bucket['waste_name']
            if bucket.get('disposal_correctness') in correctness:
                text += '，投放%s' % correctness[bucket['disposal_correctness']]
        return text

    def _trash(self, frames, job_id):
        """11-26：按桶分别表决。原来要求四个桶的完整结果在两帧里一模一样，任何一个桶的贴纸某帧没读出，
        整项就"未识别"（11-25 01:12、11-26 02:09 两轮）。现在：每个桶类型单独看——
        出现在≥2帧才算有这个桶；桶盖开/关取多数；贴纸把各帧裁图合在一起判（trash_sorting.pooled_reading）。"""
        import predict
        from collections import Counter
        import trash_sorting
        model, metadata, directory = self.models['trash_sorting']
        reader = metadata['sorting_reader']
        rows, annotated, per_frame = [], [], []
        for index, (relative, frame) in enumerate(frames, 1):
            result = predict.infer(model, metadata, frame)
            rows.append(result)
            annotated.append(self._save_annotated(job_id, index, predict.annotate(frame, result)))
            per_frame.append((frame, result.get('bins', [])))
        seen = Counter(bucket['bin_type'] for _, bins in per_frame for bucket in bins)
        bins, details = [], {}
        for bin_type in sorted(seen, key=lambda name: np.median([b['bbox'][0] for _, bs in per_frame for b in bs
                                                                  if b['bin_type'] == name])):
            if seen[bin_type] < 2:
                continue
            members = [(frame, bucket) for frame, bs in per_frame for bucket in bs if bucket['bin_type'] == bin_type]
            lid = Counter(bucket.get('lid_state') for _, bucket in members).most_common(1)[0][0]
            crops = [(frame, bucket['patterns'][0]['bbox']) for frame, bucket in members if len(bucket['patterns']) == 1]
            name, score, detail = trash_sorting.pooled_reading(reader, crops)
            details[bin_type] = dict(detail, lid_votes=dict(Counter(b.get('lid_state') for _, b in members)))
            entry = dict(bin_type=bin_type, lid_state=lid, waste_name=name, disposal_correctness=None,
                         bbox=[float(np.median([b['bbox'][k] for _, b in members])) for k in range(4)])
            if name:
                category = reader[1]['waste_categories'][name]
                entry.update(waste_category=category,
                             disposal_correctness='correct' if category == bin_type else 'incorrect')
            bins.append(entry)
        sentence = '；'.join(self._trash_sentence(item) for item in bins) if bins else '未识别'
        representative_index = max(range(len(rows)), key=lambda i: len(rows[i].get('bins', []))) if rows else 0
        return {'status': 'ok', 'sentence': sentence,
                'annotated': self._representative(annotated, representative_index),
                'data': {'bins': bins, 'frame_results': rows, 'bin_details': details,
                         'representative_frame': representative_index, 'model': str(directory),
                         'consensus': 'per bin: present in >=2 frames, lid by majority, sticker pooled over frames'}}

    def _parking(self, frames, job_id):
        import predict
        model, metadata, directory = self.models['bike_state']
        rows, annotated, pairs = [], [], []
        for index, (relative, frame) in enumerate(frames, 1):
            result = predict.infer(model, metadata, frame)
            counts = result['status_counts']
            pair = (counts['normal'], counts['fallen'], counts.get('uncertain', 0))
            pairs.append(pair)
            rows.append(dict(counts, detections=result.get('detections', [])))
            annotated.append(self._save_annotated(job_id, index, predict.annotate(frame, result)))
            if len(pairs) == 2 and pairs[0] == pairs[1]:
                break
        chosen = self._mode(pairs)
        if chosen is not None and pairs.count(chosen) < 2:
            chosen = None
        if chosen is None:
            representative_index = max(range(len(pairs)), key=lambda index: sum(pairs[index]))
            return {'status': 'ok', 'sentence': '未识别',
                    'annotated': self._representative(annotated, representative_index),
                    'data': {'normal': None, 'fallen': None, 'uncertain': None,
                             'frames': rows, 'representative_frame': representative_index,
                             'source_images': [relative for relative, _ in frames],
                             'consensus': 'no state count reached 2 of 3 frames',
                             'model': str(directory)}}
        normal, fallen, uncertain = chosen
        representative_index = pairs.index(chosen)
        sentence = '停车区内非机动车正常%d辆，倒伏%d辆' % (normal, fallen)
        if uncertain:
            sentence += '，另有%d辆状态待确认' % uncertain
        return {'status': 'ok', 'sentence': sentence,
                'annotated': self._representative(annotated, representative_index),
                'data': {'normal': normal, 'fallen': fallen, 'uncertain': uncertain,
                         'frames': rows, 'representative_frame': representative_index,
                         'source_images': [relative for relative, _ in frames],
                         'model': str(directory)}}

    def _parking_parts(self, by_tag=None):
        if by_tag is None:
            by_tag = {}
            for key in sorted(self.completed):
                result = self.completed[key]
                by_tag.setdefault(result.get('tag'), result)
        tags = ['bike_area_1', 'bike_area_2'] if any(t in by_tag for t in ('bike_area_1', 'bike_area_2')) else ['bike_area']
        return [(tag, by_tag.get(tag)) for tag in tags]

    def _parking_scene(self, parts):
        """Register representative raw images and fuse object identities once."""
        import parking_scene
        inputs, frames = [], []
        for tag, result in parts:
            data = result['data']
            index = data.get('representative_frame', 0)
            paths = data.get('source_images')
            if not paths and result.get('id') and hasattr(self, 'run_dir'):
                job_path = self.run_dir / 'jobs' / (mission_io.file_tag(result['id']) + '.json')
                if job_path.is_file():
                    paths = mission_io.read_json(str(job_path)).get('images')
            rows = data.get('frames', [])
            if (not paths or not 0 <= index < min(len(paths), len(rows)) or
                    'detections' not in rows[index]):
                return {'status': 'unresolved', 'reason': '缺少两点原图或车辆框，无法去重'}
            objects = rows[index]['detections']
            if len(objects) != sum(data.get(key) or 0 for key in ('normal', 'fallen', 'uncertain')):
                return {'status': 'unresolved', 'reason': '代表帧车辆框与该点计数不一致'}
            inputs.append({'image': paths[index], 'detections': objects})
        cached = parts[-1][1]['data'].get('parking_scene')
        if cached and cached.get('inputs') == inputs:
            return cached
        import cv2
        for item in inputs:
            path = (self.run_dir / item['image']).resolve()
            path.relative_to(self.run_dir.resolve())
            frame = cv2.imread(str(path))
            if frame is None:
                return {'status': 'unresolved', 'reason': '停车区原图读取失败'}
            frames.append(frame)
        result = parking_scene.fuse(frames[0], inputs[0]['detections'], frames[1], inputs[1]['detections'])
        result['inputs'] = inputs
        parts[-1][1]['data']['parking_scene'] = result
        return result

    def _parking_total(self, by_tag=None):
        """Both views are required; their union counts each physical vehicle once."""
        parts = self._parking_parts(by_tag)
        missing = [tag for tag, result in parts if not result or result.get('status') != 'ok' or
                   any(result.get('data', {}).get(key) is None for key in ('normal', 'fallen'))]
        if missing:
            if len(parts) > 1 and len(missing) < len(parts):
                return '停车区内非机动车：未识别（%s未识别）' % '、'.join(self._display_name(t) for t in missing)
            return '停车区内非机动车：未识别'
        if len(parts) == 1:
            counts = parts[0][1]['data']
        else:
            try:
                counts = self._parking_scene(parts)
            except Exception as exc:
                counts = {'status': 'unresolved', 'reason': '场景去重失败：%s' % exc}
            parts[-1][1]['data']['parking_scene'] = counts
            if counts['status'] != 'confirmed':
                return '停车区内非机动车：未识别（双视角去重待确认：%s）' % counts['reason']
        normal, fallen = counts['normal'], counts['fallen']
        uncertain = counts.get('uncertain') or 0
        text = '停车区内非机动车正常%d辆，倒伏%d辆' % (normal, fallen)
        if uncertain:
            text += '，另有%d辆状态待确认' % uncertain
        return text

    def _parking_total_sentence(self, result, job_id=None):
        """第2个停车区点始终按两点总数表达，缺少任一部分时拒绝给出局部数。"""
        by_tag = {}
        for key in sorted(self.completed):
            item = self.completed[key]
            by_tag.setdefault(item.get('tag'), item)
        by_tag['bike_area_2'] = dict(result, tag='bike_area_2')
        data = result.get('data')
        if not isinstance(data, dict):
            data = {}
            result['data'] = data
        data['part_sentence'] = result.get('sentence')
        result['sentence'] = self._parking_total(by_tag)
        scene = data.get('parking_scene')
        if job_id and scene and scene.get('inputs'):
            import cv2
            import parking_scene
            originals = [cv2.imread(str(self.run_dir / item['image'])) for item in scene['inputs']]
            preview = 'annotated_frames/' + mission_io.file_tag(job_id) + '_parking_scene.jpg'
            self.staged_images[preview] = parking_scene.draw_scene(originals[0], originals[1], scene)
            data['parking_scene_preview'] = preview

    def _thermal(self, frames, job_id):
        del frames
        config_path = self._thermal_config()
        if config_path is None:
            raise RuntimeError('D楼热像未启用或未就绪（config/thermal.yaml enabled:false，或 tiny_thermal 未探测/标定）')
        output = self.run_dir / 'annotated' / (mission_io.file_tag(job_id) + '_thermal')
        output.parent.mkdir(parents=True, exist_ok=True)
        result_path = str(output) + '.json'
        command = [sys.executable, '-B', str(Path(__file__).resolve()), THERMAL_CHILD,
                   str(config_path), result_path]
        started = time.monotonic()
        try:
            completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       timeout=9.5, universal_newlines=True)
        except subprocess.TimeoutExpired:
            raise RuntimeError('热像读取超过 9.5 秒')
        if completed.returncode:
            message = (completed.stderr or completed.stdout or '热像子进程失败').strip()
            raise RuntimeError(message[-1200:])
        payload = json.loads(Path(result_path).read_text(encoding='utf-8'))
        if payload.get('source') == 'tiny1b_four_points':
            if not self._relative_thermal_valid(payload):
                raise RuntimeError('Tiny1-B四点没有获得完整稳定结果：%s' % payload.get('status'))
            floors = payload['floors']
            sentence = ('D座大厦在%s楼处发现高温情况' % '、'.join(map(str, floors))
                        if floors else 'D座大厦未发现发热点')
            image_path = output.with_suffix('.png')
            return {'status': 'ok', 'sentence': sentence,
                    'annotated': [str(image_path.relative_to(self.run_dir))] if image_path.is_file() else [],
                    'data': dict(payload, elapsed_s=round(time.monotonic() - started, 3),
                                 calibration=str(config_path))}
        if payload.get('status') != 'ok' or payload.get('unit') != 'C' or not payload.get('floor'):
            raise RuntimeError('热像没有有效楼层/温度：%s' % {k: payload.get(k) for k in ('status', 'detail', 'floors', 'unit')})
        image_path = output.with_suffix('.png')
        floors = payload.get('floors') or [payload['floor']]
        return {'status': 'ok', 'sentence': 'D座大厦在%s楼处发现高温情况' % '、'.join(map(str, floors)),
                'annotated': [str(image_path.relative_to(self.run_dir))] if image_path.is_file() else [],
                'data': dict(payload, elapsed_s=round(time.monotonic() - started, 3),
                             calibration=str(config_path))}

    @staticmethod
    def _relative_thermal_valid(data):
        """A valid all-cold scan differs from missing data; every point needs votes."""
        if (data.get('source') != 'tiny1b_four_points' or data.get('status') != 'ok'
                or data.get('unit') != 'relative' or data.get('absolute_temperature_available') is not False):
            return False
        try:
            frames, required = int(data['frame_count']), int(data['required_votes'])
            if not frames >= required > frames / 2.0 or required < 3:
                return False
            points = data['points']
            if len(points) != 4 or sorted(p['point'] for p in points) != [1, 2, 3, 4]:
                return False
            for point in points:
                hot = point['hot_votes']
                if (not isinstance(point['active'], bool) or point['total_frames'] != frames
                        or not 0 <= hot <= frames
                        or (hot if point['active'] else frames - hot) < required):
                    return False
            return data.get('floors') == sorted(p['point'] for p in points if p['active'])
        except (KeyError, TypeError, ValueError, OverflowError):
            return False

    @staticmethod
    def _thermal_config():
        """11-25 新 Tiny-1B（tiny_thermal，只读 V4L2）：相机格式已探测且楼层已标定才返回标定文件。"""
        import yaml
        try:
            switch = yaml.safe_load((HERE.parent / 'config' / 'thermal.yaml').read_text(encoding='utf-8')) or {}
            if switch.get('enabled') is False:          # 11-26 用户：红外暂不接入，不开设备
                return None
        except OSError:
            pass
        base = ROOT / 'tiny_thermal' / 'config'
        try:
            camera = yaml.safe_load((base / 'camera.yaml').read_text(encoding='utf-8')) or {}
            floors = yaml.safe_load((base / 'building_d.yaml').read_text(encoding='utf-8')) or {}
        except Exception:
            return None
        if camera.get('probed') is not True:
            return None
        if (base / 'floor_rows.json').is_file():         # 11-26 固定楼层行号法（fit_rows 标定，用户选定）
            return base / 'floor_rows.json'
        if (base / 'floor_model.json').is_file():        # 11-25 发热点相对大厦顶边模型（fit_floors 拟合）
            return base / 'floor_model.json'
        if floors.get('calibrated') is True:
            return base / 'building_d.yaml'
        return None

    def _recognize(self, job, frames):
        tag = job.get('tag')
        if tag in TRAFFIC_TAGS:
            raise ValueError('交通灯由巡航端 mission_lights.wait_green 判断；worker 不判灯')
        if tag in ('street_A_1', 'street_A_2', 'street_A_3',
                   'street_B_1', 'street_B_2', 'street_B_3'):
            people = self._people(tag, frames, job['id'])
            # 11-28：违停车只在本点人偶立牌前面 → 把人偶框交给车辆计数做位置约束
            people_boxes = [d['bbox'] for row in people.get('data', {}).get('frames', [])
                            for d in row.get('detections', []) if d.get('bbox')]
            vehicles = self._street_vehicle(tag, frames, job['id'], people_boxes)
            people['data']['street_vehicle'] = vehicles['data']
            street, point = STREET_TAG.match(tag).groups()
            data = people['data']
            if data.get('people_recognized'):
                people['sentence'] = '%s街区第%s点社区%d人，非社区%d人' % (
                    street, point, data['community_count'], data['non_community_count'])
            else:
                people['sentence'] = '%s街区第%s点人数：未识别' % (street, point)
            people['data']['people_sentence'] = people['sentence']
            people['data']['vehicle_sentence'] = vehicles['sentence']
            people['sentence'] += '；' + vehicles['sentence']
            # Choose one real frame supporting both final counts.  Independent
            # people/vehicle voting can otherwise select a frame without a car.
            people_frames = data.get('frames', [])
            vehicle_frames = vehicles['data'].get('frames', [])
            available = range(min(len(people_frames), len(vehicle_frames)))
            if available:
                def representative_score(index):
                    person = people_frames[index]
                    person_matches = (person['community'], person['non_community']) == (
                        data['community_count'], data['non_community_count'])
                    vehicle_matches = vehicle_frames[index]['count'] == vehicles['data']['vehicle_count']
                    return person_matches + vehicle_matches, vehicle_matches, person_matches
                data['representative_frame'] = max(available, key=representative_score)
            people['data']['cross_view_deduplication'] = 'not performed; A/B point counts are summed'
            return people
        if tag == 'sign':
            decision = job.get('local_decision')
            if decision is not None:
                # 巡航已当场判定（ORB+红圈形状法，用于选路）并播报；后台直接采用，不再用只有ORB的旧检测器重判
                state = 'present' if decision.get('found') else 'absent'
                return {'status': 'ok', 'sentence': decision.get('sentence') if decision.get('found') else None,
                        'annotated': [], 'data': {'state': state, 'source': 'cruise_local_decision',
                                                  'votes': decision.get('votes')}}
            return self._sign(frames, job['id'])
        if tag in ('building_A', 'building_B', 'building_C'):
            return self._building(tag, frames, job['id'])
        if tag == 'building_D':
            return self._thermal(frames, job['id'])
        if tag == 'meter':
            return self._meter(frames, job['id'])
        if PLATE_TAG.match(tag or ''):
            return self._plate(tag, frames, job['id'])
        if tag == 'trash':
            return self._trash(frames, job['id'])
        if BIKE_TAG.match(tag or ''):
            result = self._parking(frames, job['id'])
            if tag == 'bike_area_1' and result.get('sentence', '').startswith('停车区内'):
                result['sentence'] = result['sentence'].replace('停车区内', '停车区第1部分', 1)
            if tag == 'bike_area_2':
                self._parking_total_sentence(result, job['id'])
            return result
        raise ValueError('未知识别任务 tag：%r' % tag)

    def _load_error_for(self, tag):
        if tag in TRAFFIC_TAGS:
            return None
        if STREET_TAG.match(tag or ''):
            names = ('people', 'bike_presence', 'street_vehicles')
        elif tag == 'sign':
            names = ('sign',)
        elif tag in ('building_A', 'building_B', 'building_C'):
            names = ('building_fire',)
        elif tag == 'meter':
            names = ('meter',)
        elif PLATE_TAG.match(tag or ''):
            names = ('plate',)
        elif tag == 'trash':
            names = ('trash_sorting',)
        elif BIKE_TAG.match(tag or ''):
            names = ('bike_state',)
        elif tag == 'building_D':
            return None
        else:
            return None
        failures = ['%s: %s' % (name, self.model_errors[name])
                    for name in names if name in self.model_errors]
        return '; '.join(failures) if failures else None

    def _process(self, job, job_path):
        job_id = job.get('id') or Path(job_path).stem
        started = time.monotonic()
        annotated = []
        frames = []
        self.staged_images = {}
        try:
            if not isinstance(job_id, str) or not job_id:
                raise ValueError('任务 id 缺失')
            if Path(job_path).stem != job_id:
                raise ValueError('任务文件名与 id 不一致')
            self._move_legacy_debug_frames(job_id)
            paths = self._image_paths(job)
            frames = self._read_frames(paths)
            if job.get('tag') == 'building_D' and self._thermal_config() is None:
                raise RuntimeError('D楼热像楼层未标定；立即失败，不等待热像采集')
            load_error = self._load_error_for(job.get('tag'))
            if load_error:
                raise RuntimeError('模型加载失败：' + load_error)
            result = self._recognize(job, frames)
            annotated = result.pop('annotated', [])
            status = result.pop('status', 'ok')
            sentence = result.pop('sentence', None)
            payload = {'id': job_id, 'tag': job.get('tag'), 'status': status,
                       'sentence': sentence, 'data': result.get('data', {}),
                       'annotated': annotated, 'elapsed_s': round(time.monotonic() - started, 3)}
            if status == 'failed':
                payload['error'] = result.get('error', '识别任务失败')
        except Exception as exc:
            payload = {'id': job_id, 'tag': job.get('tag'), 'status': 'failed',
                       'sentence': None, 'data': {}, 'annotated': annotated,
                       'elapsed_s': round(time.monotonic() - started, 3),
                       'error': '%s: %s' % (type(exc).__name__, exc)}
            print('任务失败 %s：%s' % (job_id, payload['error']), flush=True)
        try:
            self._publish_result_image(job_id, job.get('tag'), payload, frames)
        except Exception as image_error:
            message = '结果图生成失败：%s: %s' % (type(image_error).__name__, image_error)
            payload.setdefault('data', {})['result_image_error'] = message
            if payload['status'] == 'ok':
                payload['status'] = 'failed'
                payload['error'] = message
                payload['sentence'] = None
            print('任务结果图失败 %s：%s' % (job_id, message), flush=True)
        payload['elapsed_s'] = round(time.monotonic() - started, 3)
        self.completed[job_id] = payload
        payload['broadcast'] = self._broadcast_lines(job.get('tag') or '', payload)
        self.store.job_result(job_id, payload)
        self.store.event('job_done', job_id=job_id, tag=job.get('tag'), status=payload['status'],
                         elapsed_s=payload['elapsed_s'], error=payload.get('error'))
        print('识别耗时 [%s] %.3f 秒' % (job.get('tag') or job_id, payload['elapsed_s']), flush=True)
        if payload['sentence']:
            print('%s：%s' % (job_id, payload['sentence']), flush=True)
        for line in payload['broadcast']:
            print('播报：%s' % line, flush=True)
            if job.get('tag') != 'sign':           # 禁行牌由巡航当场播报
                self.speaker.say(line)
        for task, result, sub_id, images in self._referee_items(job.get('tag') or '', payload):
            self.referee.report(task, result, images=images, sub_id=sub_id)

    def _result_images(self, tags):
        paths = []
        for key in sorted(self.completed):
            item = self.completed[key]
            if item.get('tag') in tags:
                for relative in item.get('annotated') or []:
                    path = self.run_dir / relative
                    if path.is_file() and path not in paths:
                        paths.append(path)
        return paths

    def _referee_items(self, tag, payload):
        """11-27 本识别点结束时要上报裁判的条目 [(task, result, sub_id, 图片)]，和播报同时机、同句式。
        街区：该街区三个点都完成时报违停（ebike，sub_id=A街区/B街区）；两街区都完成时报人数（crowd）。
        停车区：第2部分完成时报合计（ebike，sub_id=停车区）。红绿灯、泊车入位不上报。"""
        lines = payload.get('broadcast') or []
        if not lines:
            return []
        match = STREET_TAG.match(tag)
        if match:
            street = match.group(1)
            items = []
            for line in lines:
                if line.startswith('社区内共有'):
                    items.append(('crowd', line, '', self._result_images(STREET_RESULT_TAGS)))
                elif '违停' in line:
                    items.append(('ebike', line, '街区', self._result_images(STREET_RESULT_TAGS)))
            return items
        if BIKE_TAG.match(tag):
            return [('ebike', '；'.join(lines), '停车区', self._result_images({'bike_area_1', 'bike_area_2', 'bike_area'}))]
        plate = PLATE_TAG.match(tag)
        task, sub_id = {'sign': ('sign', ''), 'trash': ('trash', ''), 'meter': ('meter', ''),
                        'building_D': ('temperature', ''), 'building_A': ('fire', 'A楼'),
                        'building_B': ('fire', 'B楼'), 'building_C': ('fire', 'C楼')}.get(
                            tag, ('plate', '%s号停车位' % plate.group(1)) if plate else (None, ''))
        if not task:
            return []
        return [(task, '；'.join(lines), sub_id, self._result_images({tag}))]

    def _broadcast_lines(self, tag, payload):
        """11-26 本识别点结束时要播报的句子（按国赛"播报与输出范例"句式）。
        街区：同一街区三个点（A1～A3 或 B1～B3）都识别完才播报该街区，与路线无关
        （路线1 A街在A3点完成、B街在B3点完成；路线2 A3/B3 都在东段同一点完成，B2 先于它）；
        两个街区都完成时再播报一次全社区人数。停车区两个点：第2部分完成时播报合计。"""
        if tag in TRAFFIC_TAGS:
            return []
        match = STREET_TAG.match(tag)
        if match:
            street = match.group(1)
            announced = getattr(self, '_districts_announced', set())
            self._districts_announced = announced
            done_tags = {item.get('tag') for item in self.completed.values()}
            if street in announced or not all('street_%s_%d' % (street, n) in done_tags for n in (1, 2, 3)):
                return []
            announced.add(street)
            by_tag = {}
            for key in sorted(self.completed):
                by_tag.setdefault(self.completed[key].get('tag'), self.completed[key])
            district = self._street_summary(by_tag)
            # 11-27 用户：人数和街区违停都等 A、B 两个街区都完成后，各一次播完整句（手册句式）
            if not announced >= {'A', 'B'}:
                return []
            lines = []
            if district['crowd_sentence']:
                lines.append(district['crowd_sentence'])
            if district['vehicle_sentence']:
                lines.append(district['vehicle_sentence'])
            return lines
        if tag == 'bike_area_1':
            return []                                  # 第2部分完成时播报两部分合计
        sentence = payload.get('sentence')
        if payload.get('status') != 'ok' or not sentence or sentence == '未识别':
            return []
        # 11-27 核对手册句式：带"未识别"的提示句（如"停车区内非机动车：未识别（双视角去重待确认…）"）不播报、不上报
        return [part for part in sentence.split('；') if part and '未识别' not in part]
    def _street_summary(self, by_tag):
        people = {'A': {'community': 0, 'non_community': 0, 'points': 0},
                  'B': {'community': 0, 'non_community': 0, 'points': 0}}
        vehicles = {'A': 0, 'B': 0}
        vehicle_points = {'A': 0, 'B': 0}
        missing_people = {street: [] for street in 'AB'}
        missing_vehicles = {street: [] for street in 'AB'}
        for street in 'AB':
            for index in range(1, 4):
                tag = 'street_%s_%d' % (street, index)
                result = by_tag.get(tag)
                data = result.get('data', {}) if result and result.get('status') == 'ok' else {}
                if data.get('people_recognized'):
                    people[street]['community'] += int(data.get('community_count', 0))
                    people[street]['non_community'] += int(data.get('non_community_count', 0))
                    people[street]['points'] += 1
                else:
                    missing_people[street].append(index)
                vehicle_count = data.get('street_vehicle', {}).get('vehicle_count')
                if vehicle_count is not None:
                    vehicles[street] += int(vehicle_count)
                    vehicle_points[street] += 1
                else:
                    missing_vehicles[street].append(index)

        any_people = sum(item['points'] for item in people.values()) > 0
        sentences, partial = [], []
        if any_people:
            total = people['A']['community'] + people['B']['community']
            text = '社区内共有%d人，其中A街人数%d人，B街人数%d人' % (
                total, people['A']['community'], people['B']['community'])
            observed = [(street, people[street]['non_community']) for street in 'AB'
                        if people[street]['non_community']]
            if observed:
                text += '，' + '，'.join('发现%d名非社区人员在%s街' % (count, street)
                                          for street, count in observed)
            crowd_sentence = text        # 手册句式：没有非社区人员时不加后半句
            missing = ['%s街区%s点位' % (street, '/'.join(map(str, points)))
                       for street, points in missing_people.items() if points]
            if missing:
                partial.append('人数未识别%s，为已识别点位小计' % '、'.join(missing))
                text += '（未识别%s，人数为已识别点位小计）' % '、'.join(missing)
        else:
            text = '人偶：未识别'
            crowd_sentence = None
        sentences.append(text)

        any_vehicles = sum(vehicle_points.values()) > 0
        if any_vehicles:
            text = 'A街区%s，B街区%s' % (
                '有%d辆非机动车违停' % vehicles['A'] if vehicles['A'] else '无违停',
                '有%d辆非机动车违停' % vehicles['B'] if vehicles['B'] else '无违停')
            vehicle_sentence = text
            missing = ['%s街区%s点位' % (street, '/'.join(map(str, points)))
                       for street, points in missing_vehicles.items() if points]
            if missing:
                partial.append('违停未识别%s' % '、'.join(missing))
                text += '（未识别%s）' % '、'.join(missing)
        else:
            text = '街区非机动车：未识别'
            vehicle_sentence = None
        sentences.append(text)
        return {'sentence': '。'.join(sentences), 'sentences': sentences,
                'crowd_sentence': crowd_sentence, 'vehicle_sentence': vehicle_sentence,
                'partial_note': '；'.join(partial) or None,
                'people': people, 'street_vehicle_counts': vehicles,
                'street_vehicle_points': vehicle_points,
                'missing_people_points': missing_people,
                'missing_vehicle_points': missing_vehicles,
                'cross_view_deduplication': 'not performed; the three point counts in each district are simply summed'}

    @staticmethod
    def _task_recognized(tag, result):
        if not result or result.get('status') != 'ok':
            return False
        data = result.get('data', {})
        if STREET_TAG.match(tag or ''):
            return bool(data.get('people_recognized') and
                        data.get('street_vehicle', {}).get('vehicle_count') is not None)
        if tag == 'sign':
            return data.get('state') in ('present', 'absent')
        if tag in ('building_A', 'building_B', 'building_C'):
            return data.get('building_name') is not None and data.get('fire_count') is not None
        if tag == 'building_D':
            if data.get('source') == 'tiny1b_four_points':
                return TaskWorker._relative_thermal_valid(data)
            return bool(data.get('floor'))
        if tag == 'meter':
            return any(data.get(key) is not None for key in ('reading', 'temperature', 'humidity'))
        if PLATE_TAG.match(tag or ''):
            return data.get('plate_number') is not None
        if tag == 'trash':
            return bool(data.get('bins'))
        if BIKE_TAG.match(tag or ''):
            scene = data.get('parking_scene')
            if tag == 'bike_area_2' and scene is not None and scene.get('status') != 'confirmed':
                return False
            return data.get('normal') is not None and data.get('fallen') is not None
        return False

    def _write_summary(self, skipped=None):
        ordered = [self.completed[key] for key in sorted(self.completed)]
        by_tag = {}
        for result in ordered:
            tag = result.get('tag')
            if tag and tag not in TRAFFIC_TAGS:
                by_tag.setdefault(tag, result)
        district = self._street_summary(by_tag)
        # 11-25 按比赛手册"播报与输出范例"：只输出/播报规定句式，顺序同手册
        # （人偶→指示牌→垃圾桶→楼宇火灾→异常温度→站房仪表→车牌→非机动车）；未识别项另列一行，不播报
        lines, missing = [], []
        if district['crowd_sentence']:
            lines.append(district['crowd_sentence'])
        else:
            missing.append('人偶数量')

        # 用户11-23：识别到禁行牌才输出；未识别到不输出。
        # 11-28：路线2有两次禁行牌识别（4号点朝前、原5号点左转90°复查），任一次识别到就输出。
        signs = [item for item in ordered if item.get('tag') == 'sign']
        result = next((item for item in signs if self._task_recognized('sign', item)
                       and item['data']['state'] == 'present'), by_tag.get('sign'))
        if self._task_recognized('sign', result) and result['data']['state'] == 'present':
            lines.append('前方是禁止直行指示牌')

        result = by_tag.get('trash')
        bins = result.get('data', {}).get('bins', []) if result else []
        if bins:
            lines.extend(self._trash_sentence(bucket) for bucket in bins)
        else:
            missing.append('垃圾桶')

        for tag in ('building_A', 'building_B', 'building_C'):
            result = by_tag.get(tag)
            if self._task_recognized(tag, result):
                lines.append('%s发现火灾隐患%d个' % (
                    result['data']['building_name'], result['data']['fire_count']))
            else:
                missing.append('%s楼火灾' % tag[-1])

        result = by_tag.get('building_D')
        if self._task_recognized('building_D', result):
            lines.append(result.get('sentence'))
        else:
            missing.append('D座异常温度')

        result = by_tag.get('meter')
        data = (result or {}).get('data') or {}
        for key, text, label in (('reading', '电表读数为%skWh', '电表'), ('temperature', '温度表读数为%d度', '温度表'),
                                 ('humidity', '湿度表读数为%d%%RH', '湿度表')):
            if data.get(key) is not None:
                lines.append(text % data[key])
            else:
                missing.append(label)

        for number in range(1, 4):
            tag = 'plate_%d' % number
            result = by_tag.get(tag)
            if self._task_recognized(tag, result):
                lines.append(self._plate_sentence(
                    number, result['data']['plate_number'],
                    result['data'].get('confidence_passed', False)))
            else:
                missing.append('%d号车位车牌' % number)

        parking = self._parking_total(by_tag)
        parking_ok = not parking.startswith('停车区内非机动车：未识别')
        ebike = [district['vehicle_sentence']] if district['vehicle_sentence'] else []
        if parking_ok:
            ebike.append(parking)
        if ebike:
            lines.append('，'.join(ebike))
        if not district['vehicle_sentence']:
            missing.append('街区违停')
        if not parking_ok:
            missing.append('停车区非机动车')
        partial = district.get('partial_note')
        report_lines = list(dict.fromkeys(lines))

        expected = [tag for tag in ROUTE_TAGS if tag not in TRAFFIC_TAGS]
        failed_items = [tag for tag in expected
                        if not self._task_recognized(tag, by_tag.get(tag))]
        notes = []
        if missing:
            notes.append('（未识别：%s）' % '、'.join(missing))
        if partial:
            notes.append('（%s）' % partial)
        notes.append('用时：识别 %d 项，失败 %d 项' % (len(expected), len(failed_items)))
        unique_lines = report_lines + notes
        job_payloads = {result['id']: result for result in ordered}
        data = {'status': 'complete', 'started_at': self.started_at,
                'finished_at': time.time(), 'elapsed_s': round(time.time() - self.started_at, 3),
                'expected_route_tags': list(ROUTE_TAGS), 'processed_jobs': len(ordered),
                'ok_jobs': sum(result['status'] == 'ok' for result in ordered),
                'failed_jobs': sum(result['status'] == 'failed' for result in ordered),
                'recognition_failed_items': failed_items,
                'district_summary': district,
                'parking_scene': by_tag.get('bike_area_2', {}).get('data', {}).get('parking_scene'),
                'sentences': unique_lines, 'jobs': job_payloads,
                'skipped': skipped or []}
        mission_io.atomic_json(str(self.run_dir / 'summary.json'), data)
        _atomic_text(self.run_dir / 'summary.txt', '\n'.join(unique_lines) + '\n')
        print('======== 比赛结果（按手册句式）========', flush=True)
        for line in report_lines:
            print(line, flush=True)
            self.speaker.say(line)
        for line in notes:
            print(line, flush=True)
        self.referee.wait_all()
        self.speaker.close()

    def run(self, poll_seconds=.10):
        threading.Thread(target=self.referee.hello, daemon=True).start()   # 赛前自检，不计时
        self.load_models()
        jobs_dir = self.run_dir / 'jobs'
        while True:
            pending = []
            for path in jobs_dir.glob('*.json'):
                if path.name == 'END' or path.stem in self.completed:
                    continue
                pending.append(path)
            for path in sorted(pending, key=lambda item: item.stem):
                try:
                    job = mission_io.read_json(str(path))
                except Exception as exc:
                    job = {'id': path.stem, 'tag': None, '_read_error': str(exc)}
                if '_read_error' in job:
                    payload = {'id': path.stem, 'tag': job.get('tag'), 'status': 'failed',
                               'sentence': None, 'data': {}, 'annotated': [], 'elapsed_s': 0.0,
                               'error': '任务文件读取失败：' + job['_read_error']}
                    self.store.job_result(path.stem, payload)
                    self.store.event('job_done', job_id=path.stem, tag=None, status='failed',
                                     elapsed_s=0.0, error=payload['error'])
                    self.completed[path.stem] = payload
                    continue
                self._process(job, path)
            end_path = jobs_dir / 'END'
            if end_path.exists():
                # Re-scan after END so an atomic job published immediately before it is included.
                remaining = [path for path in jobs_dir.glob('*.json')
                             if path.name != 'END' and path.stem not in self.completed]
                if not remaining:
                    try:
                        marker = mission_io.read_json(str(end_path))
                    except Exception:
                        marker = {}
                    self._write_summary(marker.get('skipped', []))
                    return 0
            time.sleep(poll_seconds)


def _thermal_capture_child(config_path, output_path):
    """11-25 Tiny-1B：只按普通摄像头（V4L2）读温度矩阵；不调用厂商 SDK、不发厂商命令、不写相机。"""
    sys.path.insert(0, str(ROOT / 'tiny_thermal' / 'src'))
    import cv2
    from tiny1c_thermal.camera import V4L2Camera
    from tiny1c_thermal.detector import inspect, preview, read_config, rotate
    from tiny1c_thermal import device as thermal_device
    settings = thermal_device.camera_settings()
    path = thermal_device.find_device()
    if settings is None or path is None:
        raise RuntimeError('没找到 Tiny-1B（USB 0bda:3901）或相机格式未探测')
    camera = V4L2Camera(path, settings['format'], settings['width'], settings['height'],
                        settings['counts_per_kelvin'])
    values, unit = camera.capture_median(frame_count=3, warmup_seconds=0.0, collect_seconds=6.8)   # 实测开流约5.6s才出有效温度帧（之前是同值启动帧，camera.py 跳过）
    if str(config_path).endswith('floor_rows.json'):
        from tiny1c_thermal import building_floors
        rows_model = json.loads(Path(config_path).read_text(encoding='utf-8'))
        result = building_floors.classify_rows(values, rows_model, unit)
        image = building_floors.preview_rows(values, result)
    elif str(config_path).endswith('floor_model.json'):
        from tiny1c_thermal import building_floors
        model = json.loads(Path(config_path).read_text(encoding='utf-8'))
        result = building_floors.classify(values, model, unit)
        image = building_floors.preview(values, result)
    else:
        config = read_config(str(config_path))
        values = rotate(values, config['rotation'])
        result = inspect(values, unit, config)
        image = preview(values, result.get('hotspots', []))
    result['device'] = path
    import numpy as np
    np.save(str(Path(output_path).with_suffix('.npy')), values)       # 11-26 存原始温度矩阵，便于复核/补训练
    png_path = str(Path(output_path).with_suffix('.png'))
    view = cv2.resize(image, (640, 480), interpolation=cv2.INTER_NEAREST)     # 和RGB结果图同尺寸（256x192 放大2.5倍）
    if not cv2.imwrite(png_path, view):
        raise IOError('不能保存热像框图：' + png_path)
    mission_io.atomic_json(output_path, result)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == THERMAL_CHILD:
        if len(argv) != 3:
            return 2
        try:
            _thermal_capture_child(argv[1], argv[2])
            return 0
        except Exception as exc:
            print('%s: %s' % (type(exc).__name__, exc), file=sys.stderr)
            return 1
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--mute', action='store_true', help='不使用 espeak 播报')
    args = parser.parse_args(argv)
    if not args.run_dir.is_dir() or not (args.run_dir / 'jobs').is_dir():
        parser.error('run_dir 必须由 mission_io.RunStore.create 创建')
    try:
        return TaskWorker(args.run_dir, mute=args.mute).run()
    except KeyboardInterrupt:
        return 130


if __name__ == '__main__':
    sys.exit(main())
