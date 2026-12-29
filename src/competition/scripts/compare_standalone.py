#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""接入诊断：对一轮 mission 的每个任务，逐帧用"原来的独立识别工具"重新识别，和后台 task_worker 的结论并排对比。
用来分清：是识别模型本身错了，还是接入/多帧融合把对的结果合错了。

    bash src/competition/run.sh compare-standalone [轮次目录]   （默认最新一轮）

输出：终端逐项表格 + <轮次>/standalone_compare.json + <轮次>/standalone_compare/<任务>_<帧>.jpg（独立工具的框图）
"""
import glob
import json
import os
import sys
from pathlib import Path

sys.path[:] = [p for p in sys.path if 'python2.7' not in p]
import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for sub in ('vision_training', 'people_training', 'meter_labeling', 'plate_training'):
    sys.path.insert(0, str(ROOT / sub))
sys.path.insert(0, str(HERE))


class Tools:
    """原来各项独立测试入口所用的同一套模型与默认参数。"""

    def __init__(self):
        import predict
        self.predict = predict
        self.cache = {}

    def vision(self, task):
        if task not in self.cache:
            self.cache[task] = self.predict.load_model(task)
        return self.cache[task]

    def people(self, frame):
        import people_local
        if 'people' not in self.cache:
            index = json.loads((ROOT / 'people_training/latest_people.json').read_text(encoding='utf-8'))
            model, meta = people_local.load_model(index['model'])
            self.cache['people'] = (model, meta, float(index.get('recommended_confidence', .5)))
        model, meta, conf = self.cache['people']
        found, _ = people_local.detections(model, frame, meta['image_size'], conf, unique_x=True)
        community = sum(o['label'] == 'community' for o in found)
        non = sum(o['label'] == 'non_community' for o in found)
        return '社区%d 非社区%d' % (community, non), people_local.draw(frame, found)

    def street_vehicle(self, frame):
        import street_vehicles
        model, meta, _ = self.vision('bike_presence')
        result = self.predict.infer(model, meta, frame)
        found = street_vehicles.counted_objects(result, frame)
        view = dict(result, detections=found, vehicle_count=len(found), counts={'non_motor_vehicle': len(found)})
        return '违停%d' % len(found), self.predict.annotate(frame, view)

    def building(self, frame):
        model, meta, _ = self.vision('building_fire')
        r = self.predict.infer(model, meta, frame)
        reading = r.get('name_reading') or {}
        text = '%s 火苗%d' % (r.get('building_name') or ('拒识(%s)' % (reading.get('candidate') or '无名牌')), r.get('fire_count', 0))
        return text, self.predict.annotate(frame, r)

    def trash(self, frame):
        model, meta, _ = self.vision('trash_sorting')
        r = self.predict.infer(model, meta, frame)
        return self.predict.summary(r), self.predict.annotate(frame, r)

    def parking(self, frame):
        model, meta, _ = self.vision('bike_state')
        r = self.predict.infer(model, meta, frame)
        s = r['status_counts']
        return '正常%d 倒伏%d' % (s['normal'], s['fallen']), self.predict.annotate(frame, r)

    def meter(self, frame):
        import read_electric_ocr
        if 'meter' not in self.cache:
            self.cache['meter'] = read_electric_ocr.load_reader()
        r = read_electric_ocr.read_frame(frame, self.cache['meter'], .05)
        return '读数%s' % (r['candidate'] or '无'), read_electric_ocr.annotate(frame, r, None)

    def plate(self, frame):
        import test_plate
        from plate_detector import detect_plate
        detection = detect_plate(frame)
        if detection is None:
            return '未找到车牌', frame.copy()
        result, _ = test_plate.analyze(frame, detection['bbox_xyxy'], 'compare', None, 'hybrid', detection)
        marked = frame.copy()
        x1, y1, x2, y2 = [int(v) for v in detection['bbox_xyxy']]
        cv2.rectangle(marked, (x1, y1), (x2, y2), (0, 220, 255), 2)
        return '车牌%s' % (result.get('final_plate') or '拒识'), marked

    def sign(self, frame):
        import sign_check
        if 'sign' not in self.cache:
            self.cache['sign'] = sign_check.SignChecker()
        r = self.cache['sign'].classify_any(frame)
        return '有牌' if r['state'] == 'present' else '无牌', sign_check.annotate(frame, r, r['state'] == 'present', '1帧')


def runner_for(tools, tag):
    if tag.startswith('street_'):
        def both(frame):
            a, image = tools.people(frame)
            b, _ = tools.street_vehicle(frame)
            return a + ' ' + b, image
        return both
    if tag in ('building_A', 'building_B', 'building_C'):
        return tools.building
    if tag.startswith('plate_'):
        return tools.plate
    if tag.startswith('bike_area'):
        return tools.parking
    return {'trash': tools.trash, 'meter': tools.meter,
            'sign': tools.sign}.get(tag)


def main():
    runs = sorted(d for d in glob.glob(str(HERE.parent / 'runs' / '2026*')) if os.path.isdir(d))
    run = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(runs[-1])
    results = json.loads((run / 'results.json').read_text(encoding='utf-8'))['jobs']
    tools = Tools()
    out_dir = run / 'standalone_compare'
    out_dir.mkdir(exist_ok=True)
    report = []
    print('轮次：%s\n' % run)
    for job_id in sorted(results):
        job = results[job_id]
        tag = job.get('tag')
        runner = runner_for(tools, tag)
        images = job.get('images') or []
        if not images and (run / 'jobs' / (job_id + '.json')).exists():
            images = json.loads((run / 'jobs' / (job_id + '.json')).read_text(encoding='utf-8')).get('images') or []
        if runner is None or not images:
            continue
        per_frame = []
        for index, rel in enumerate(images):
            frame = cv2.imread(str(run / rel))
            if frame is None:
                per_frame.append('读图失败')
                continue
            try:
                text, marked = runner(frame)
            except Exception as error:   # 单项失败不影响其他项
                text, marked = '出错:%s' % error, frame
            per_frame.append(text)
            cv2.imwrite(str(out_dir / ('%s_%d.jpg' % (job_id, index))), marked)
        worker = job.get('sentence') or job.get('error') or job.get('status')
        report.append({'job': job_id, 'tag': tag, 'standalone_per_frame': per_frame, 'worker': worker})
        print('%-16s 独立工具逐帧：%s' % (job_id, ' | '.join(per_frame)))
        print('%-16s 后台融合结论：%s\n' % ('', worker))
    (run / 'standalone_compare.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('框图：%s' % out_dir)


if __name__ == '__main__':
    main()
