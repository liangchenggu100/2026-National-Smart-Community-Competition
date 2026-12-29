# -*- coding: utf-8 -*-
"""街区播报时机（11-26）：同一街区三个点都识别完才播报该街区；路线1/路线2 顺序不同都适用。"""
import os, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
from task_worker import TaskWorker


def street(tag, community, non_community, vehicles):
    return {'tag': tag, 'status': 'ok', 'sentence': 'x',
            'data': {'people_recognized': True, 'community_count': community,
                     'non_community_count': non_community, 'street_vehicle': {'vehicle_count': vehicles}}}


class DistrictBroadcastTests(unittest.TestCase):
    def run_order(self, order):
        worker = TaskWorker(Path(tempfile.mkdtemp()), mute=True)
        values = {'street_A_1': (2, 0, 1), 'street_A_2': (3, 1, 0), 'street_A_3': (1, 0, 0),
                  'street_B_1': (2, 0, 0), 'street_B_2': (1, 1, 1), 'street_B_3': (2, 0, 0)}
        said = {}
        for index, tag in enumerate(order, 1):
            payload = street(tag, *values[tag])
            job_id = '%03d_%s' % (index, tag)
            worker.completed[job_id] = payload
            said[tag] = worker._broadcast_lines(tag, payload)
        return said

    def test_route_1_order(self):
        said = self.run_order(['street_A_1', 'street_A_2', 'street_A_3', 'street_B_1', 'street_B_2', 'street_B_3'])
        self.assertEqual(said['street_A_3'], [])
        self.assertEqual(said['street_B_2'], [])
        self.assertEqual(said['street_B_3'],
                         ['社区内共有11人，其中A街人数6人，B街人数5人，发现1名非社区人员在A街，发现1名非社区人员在B街',
                          'A街区有1辆非机动车违停，B街区有1辆非机动车违停'])

    def test_route_2_order(self):
        # 路线2：A1、A2 → B1 → B2 → A3/B3 同一点
        said = self.run_order(['street_A_1', 'street_A_2', 'street_B_1', 'street_B_2', 'street_A_3', 'street_B_3'])
        self.assertEqual(said['street_A_3'], [])
        self.assertEqual(len(said['street_B_3']), 2)
        self.assertTrue(said['street_B_3'][0].startswith('社区内共有11人'))

    def test_not_recognized_hint_is_not_broadcast(self):
        worker = TaskWorker(Path(tempfile.mkdtemp()), mute=True)
        payload = {'tag': 'bike_area_2', 'status': 'ok', 'data': {},
                   'sentence': '停车区内非机动车：未识别（双视角去重待确认：缺少两点原图或车辆框，无法去重）'}
        self.assertEqual(worker._broadcast_lines('bike_area_2', payload), [])


if __name__ == '__main__':
    unittest.main()
