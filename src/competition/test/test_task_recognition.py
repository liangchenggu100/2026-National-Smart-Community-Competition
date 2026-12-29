# -*- coding: utf-8 -*-
"""巡航端识别接口：拍3帧、写任务、阻塞任务等结果、红绿灯未标定占位、END/汇总、超时跳过；假相机+假worker，不启动ROS。"""
from __future__ import division, print_function

import io
import json
import os
import shutil
import sys
import tempfile
import textwrap
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
RUN_ROOT = tempfile.mkdtemp(prefix='recog_test_')
os.environ['COMPETITION_RUN_DIR'] = RUN_ROOT
import numpy as np  # noqa: E402
import task_recognition as tr  # noqa: E402
import cruise_tasks  # noqa: E402

FAKE_WORKER = textwrap.dedent(u'''
    import json, os, sys, time
    sys.path.insert(0, %r)
    import mission_io
    run = sys.argv[1]; store = mission_io.RunStore(run)
    open(os.path.join(run, 'worker_ready'), 'w').close()
    done = set()
    while True:
        names = sorted(n for n in os.listdir(os.path.join(run, 'jobs')) if n.endswith('.json'))
        for name in names:
            if name in done: continue
            job = json.load(open(os.path.join(run, 'jobs', name)))
            assert len(job['images']) >= 3 and all(os.path.exists(os.path.join(run, p)) for p in job['images'])
            store.job_result(job['id'], dict(job, status='ok', sentence='%%s 已识别' %% job['tag']))
            done.add(name)
        if os.path.exists(os.path.join(run, 'jobs', 'END')) and len(done) == len(names):
            open(os.path.join(run, 'summary.txt'), 'w').write('汇总：%%d 项' %% len(done)); break
        time.sleep(0.05)
''') % os.path.join(HERE, '..', 'scripts')


class Camera(object):
    def __init__(self, device):
        self.sequence = 0
        self.closed = False

    def after(self, timestamp, timeout=0.8, sequence=0):
        self.sequence = max(self.sequence, sequence) + 1
        return np.zeros((480, 640, 3), np.uint8), {'sequence': self.sequence, 'read_started': time.time()}

    def close(self):
        self.closed = True


class Driver(object):
    def __init__(self):
        self.holds = []

    def pose(self):
        return (1.0, 2.0, 0.5)

    def hold(self, seconds, record=None):
        self.holds.append(seconds)
        time.sleep(min(seconds, 0.05))
        return {'ok': True, 'elapsed': seconds}

    def turn_to(self, yaw, record=None):
        return {'ok': True}

    def stop(self):
        pass

    def health(self):
        return None


class RecognitionTests(unittest.TestCase):
    def make(self, worker=True):
        path = None
        if worker:
            path = os.path.join(RUN_ROOT, 'fake_worker.py')
            with io.open(path, 'w', encoding='utf-8') as stream:
                stream.write(FAKE_WORKER)
        tr.LIGHTS = os.path.join(RUN_ROOT, 'no_lights.yaml')
        tr.POPUP_SECONDS = 0          # 测试时不弹结果窗口
        return tr.Recognizer('route.yaml', camera_factory=Camera, worker=path, mute=True)

    def test_street_point_counts_are_deferred_to_final_summary(self):
        rec = self.make(worker=False)
        rec.worker = object()  # report_new only needs a non-None worker marker
        for tag in sorted(tr.STREET_RESULT_TAGS):
            rec.store.job_result(tag, {'tag': tag, 'status': 'ok',
                                       'sentence': tag + ' people and vehicle counts'})
        rec.store.job_result('meter', {'tag': 'meter', 'status': 'ok', 'sentence': u'电表读数为123kWh'})
        output = []
        original_display = tr.display
        tr.display = output.append
        try:
            rec.report_new()
        finally:
            tr.display = original_display
            rec.camera.close()
        self.assertEqual(output, [u'    >>> 播报 电表读数为123kWh'])
        self.assertEqual(len(rec._reported), 7)

    def test_broadcast_lines_are_shown_when_district_completes(self):
        rec = self.make(worker=False)
        rec.worker = object()
        rec.store.job_result('003_street_A_3', {'tag': 'street_A_3', 'status': 'ok', 'sentence': 'x',
                                                'broadcast': [u'A街人数5人', u'A街区无违停']})
        rec.store.job_result('004_building_C', {'tag': 'building_C', 'status': 'ok', 'sentence': u'未识别',
                                                'broadcast': []})
        output = []
        original_display = tr.display
        tr.display = output.append
        try:
            rec.report_new()
        finally:
            tr.display = original_display
            rec.camera.close()
        self.assertEqual(output, [u'    >>> 播报 A街人数5人', u'    >>> 播报 A街区无违停', u'    （building_C：未识别）'])

    def test_full_protocol(self):
        rec = self.make()
        self.assertTrue(rec.wait_ready(10))
        driver = Driver()
        light = rec.act(driver, 'traffic_light_1', [])
        self.assertTrue(light['ok'])
        self.assertEqual(driver.holds, [1.0])          # 未标定：只停1秒
        plate = rec.act(driver, 'plate_1', [])
        self.assertEqual(len(plate["images"]), tr.FRAMES_FOR_PLATE)
        self.assertEqual(plate['job_id'], '001_plate_1')
        tr.BLOCKING_TAGS['building_D'] = 3.0
        hot = rec.act(driver, 'building_D', [])
        self.assertTrue(hot['ok'])
        results = json.load(open(rec.store.results_path))['jobs']
        self.assertEqual(results['002_building_D']['status'], 'ok')   # 阻塞任务等到了结果
        rec.finish()
        with io.open(rec.store.path('summary.txt'), encoding='utf-8') as stream:
            self.assertEqual(stream.read(), u'汇总：2 项')
        self.assertTrue(rec.camera.closed)

    def test_capture_only_without_worker_and_skip_after_280s(self):
        rec = self.make(worker=False)
        self.assertTrue(rec.wait_ready())
        driver = Driver()
        rec.started_at = time.time() - 290
        stop = {'actions': [{'kind': 'turn', 'yaw_deg': 90, 'arrival_relative': True, 'point_id': 3, 'purpose': 'x'},
                            {'kind': 'wait', 'task': 'trash', 'point_id': 3, 'seconds': 1.0}],
                'arrival_yaw_deg': 0}
        self.assertTrue(cruise_tasks.execute_stop(driver, stop, [], announce=lambda *a: None, recognizer=rec))
        self.assertEqual(rec.skipped, ['trash'])
        self.assertEqual(driver.holds, [])
        rec.finish()

    def test_execute_stop_uses_recognizer(self):
        rec = self.make(worker=False)
        driver = Driver()
        stop = {'actions': [{'kind': 'wait', 'task': 'meter', 'point_id': 1, 'seconds': 1.0}], 'arrival_yaw_deg': 0}
        records = []
        self.assertTrue(cruise_tasks.execute_stop(driver, stop, records, announce=lambda *a: None, recognizer=rec))
        self.assertEqual(records[0]['job_id'], '001_meter')
        rec.finish()


if __name__ == '__main__':
    try:
        unittest.main()
    finally:
        shutil.rmtree(RUN_ROOT, ignore_errors=True)
