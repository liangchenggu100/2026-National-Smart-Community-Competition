# -*- coding: utf-8 -*-
"""Thermal results must distinguish four confirmed cold points from no data."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src/competition/scripts'))
sys.path.insert(0, str(ROOT / 'tiny1c_thermal/src'))
from task_worker import TaskWorker, _thermal_capture_child
import mission_io
from tiny1c_thermal import four_points as four


def confirmed(floors):
    return dict(status='ok', source='tiny1b_four_points', unit='relative',
                absolute_temperature_available=False, frame_count=7, required_votes=5,
                floor=floors[0] if floors else 0, floors=floors,
                points=[dict(point=p, active=p in floors, total_frames=7,
                             hot_votes=6 if p in floors else 1) for p in range(1, 5)])


class ThermalWorkerTest(unittest.TestCase):
    def test_complete_cold_and_multi_hot_are_both_valid_results(self):
        for floors in ([], [2], [1, 3], [1, 2, 3, 4]):
            data = confirmed(floors)
            self.assertTrue(TaskWorker._task_recognized('building_D', dict(status='ok', data=data)))
            if floors:
                self.assertIn('、'.join(map(str, floors)) + '楼', four.sentence(data))
            else:
                self.assertEqual(four.sentence(data), 'D座大厦未发现发热点')

    def test_missing_votes_bad_frame_or_missing_point_is_not_valid(self):
        for change in ({'status': 'camera_error'}, {'floors': None}, {'frame_count': 2},
                       {'floors': [4]}, {'absolute_temperature_available': True}):
            data = confirmed([2])
            data.update(change)
            self.assertFalse(TaskWorker._relative_thermal_valid(data))
        data = confirmed([])
        data['points'][2]['hot_votes'] = 3
        self.assertFalse(TaskWorker._relative_thermal_valid(data))

    def test_unmarked_tiny1b_does_not_select_legacy_sdk_config(self):
        with tempfile.TemporaryDirectory(prefix='tiny1b_config_') as directory:
            root = Path(directory)
            path = root / 'tiny1c_thermal/config'
            path.mkdir(parents=True)
            (path / 'tiny1b_points.yaml').write_text('schema: tiny1b_four_points_v1\ncalibrated: false\n')
            (path / 'building_d.yaml').write_text('calibrated: true\n')
            with mock.patch('task_worker.ROOT', root):
                self.assertIsNone(TaskWorker._thermal_config())

    def test_child_uses_tiny1b_capture_and_keeps_all_floors(self):
        config_path = ROOT / 'tiny1c_thermal/config/tiny1b_points.yaml'
        settings = four.read_config(config_path)
        settings.update(calibrated=True, column_x=.5, floor_rows=[.875, .625, .375, .125])
        values = np.arange(192 * 256, dtype=np.uint8).reshape(192, 256)
        result = confirmed([1, 4])
        result['hotspots'] = []
        for index, point in enumerate(result['points']):
            row = int(settings['floor_rows'][index] * 192)
            point['box'] = [123, row - 5, 134, row + 6]
        with tempfile.TemporaryDirectory(prefix='tiny1b_child_') as directory:
            import yaml
            config = Path(directory) / 'config.yaml'
            config.write_text(yaml.safe_dump(settings))
            target = Path(directory) / 'thermal.json'
            with mock.patch.object(four, 'capture', return_value=(values, result, [values] * 7)):
                _thermal_capture_child(str(config), str(target))
            payload = json.loads(target.read_text())
            self.assertEqual(payload['floors'], [1, 4])
            self.assertTrue(target.with_suffix('.png').is_file())

    def test_worker_parses_relative_all_cold_result(self):
        with tempfile.TemporaryDirectory(prefix='tiny1b_worker_') as directory:
            store = mission_io.RunStore.create(directory, 'thermal-test')
            worker = TaskWorker(store.directory, mute=True)
            self.addCleanup(worker.speaker.close)
            def complete(command, **kwargs):
                target = Path(command[-1])
                target.write_text(json.dumps(confirmed([])))
                cv2.imwrite(str(target.with_suffix('.png')), np.zeros((192, 256, 3), np.uint8))
                return mock.Mock(returncode=0, stdout='', stderr='')
            with mock.patch.object(worker, '_thermal_config', return_value=Path('/unused/config.yaml')), \
                    mock.patch('task_worker.subprocess.run', side_effect=complete):
                result = worker._thermal([], '001_building_D')
            self.assertEqual(result['sentence'], 'D座大厦未发现发热点')
            self.assertTrue(TaskWorker._task_recognized('building_D', result))
            self.assertEqual(result['data']['floor'], 0)


if __name__ == '__main__':
    unittest.main()
