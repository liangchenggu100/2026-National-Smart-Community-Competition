# -*- coding: utf-8 -*-
"""裁判系统上报（11-27）：本机起一个模拟裁判机（127.0.0.1 随机端口），不向外发任何数据。"""
import cgi
import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
import referee_client  # noqa: E402
from task_worker import TaskWorker  # noqa: E402

RECEIVED = []


class FakeReferee(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get('Content-Length', 0))
        if self.path == '/api/hello':
            body = json.loads(self.rfile.read(length).decode('utf-8'))
            RECEIVED.append(('hello', body))
            status = 200 if body.get('team') == '测试队' else 403
        else:
            form = cgi.FieldStorage(fp=self.rfile, headers=self.headers,
                                    environ={'REQUEST_METHOD': 'POST', 'CONTENT_TYPE': self.headers['Content-Type']})
            images = form['images'] if 'images' in form else []
            images = images if isinstance(images, list) else [images]
            fields = {key: form.getvalue(key) for key in ('team', 'task', 'result', 'sub_id', 'extra')}
            RECEIVED.append(('report', dict(fields, images=len(images))))
            status = 403 if fields['team'] != '测试队' else (400 if fields['task'] not in referee_client.TASKS else 200)
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(b'{"ok": true}')


class RefereeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(('127.0.0.1', 0), FakeReferee)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.host = '127.0.0.1:%d' % cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def setUp(self):
        del RECEIVED[:]

    def test_hello_and_report_with_image(self):
        image = Path(tempfile.mkdtemp()) / 'a.jpg'
        image.write_bytes(b'\xff\xd8fake')
        referee = referee_client.Referee(self.host, '测试队', printer=lambda text: None)
        self.assertTrue(referee.hello())
        referee.report('plate', '1号停车场车牌号为苏A12345', images=[image], sub_id='1号停车位')
        self.assertTrue(referee.wait_all(5))
        self.assertEqual(RECEIVED[0], ('hello', {'team': '测试队'}))
        self.assertEqual(RECEIVED[1][1]['task'], 'plate')
        self.assertEqual(RECEIVED[1][1]['result'], '1号停车场车牌号为苏A12345')
        self.assertEqual(RECEIVED[1][1]['images'], 1)

    def test_wrong_team_is_reported_not_raised(self):
        lines = []
        referee = referee_client.Referee(self.host, '别的队', printer=lines.append)
        self.assertFalse(referee.hello())
        self.assertIn('403', lines[0])

    def test_unconfigured_does_not_send(self):
        referee = referee_client.Referee('', '', printer=lambda text: None)
        self.assertIsNone(referee.report('plate', 'x'))
        self.assertEqual(RECEIVED, [])

    def test_host_normalization(self):
        self.assertEqual(referee_client.normalize_host('192.168.1.100'), 'http://192.168.1.100:8080')
        self.assertEqual(referee_client.normalize_host('http://10.0.0.2:9000/'), 'http://10.0.0.2:9000')

    def test_worker_uploads_with_broadcast_timing(self):
        worker = TaskWorker(Path(tempfile.mkdtemp()), mute=True)
        self.addCleanup(worker.speaker.close)
        worker.referee = referee_client.Referee(self.host, '测试队', printer=lambda text: None)
        values = {'street_A_1': (2, 0, 1), 'street_A_2': (3, 1, 0), 'street_A_3': (1, 0, 0),
                  'street_B_1': (2, 0, 0), 'street_B_2': (1, 1, 1), 'street_B_3': (2, 0, 0)}
        sent = {}
        for index, tag in enumerate(sorted(values), 1):
            community, non_community, vehicles = values[tag]
            payload = {'tag': tag, 'status': 'ok', 'sentence': 'x', 'annotated': [],
                       'data': {'people_recognized': True, 'community_count': community,
                                'non_community_count': non_community,
                                'street_vehicle': {'vehicle_count': vehicles}}}
            worker.completed['%03d_%s' % (index, tag)] = payload
            payload['broadcast'] = worker._broadcast_lines(tag, payload)
            sent[tag] = worker._referee_items(tag, payload)
        self.assertEqual(sent['street_A_1'], [])
        self.assertEqual(sent['street_A_3'], [])
        self.assertEqual([(t, r, s) for t, r, s, _ in sent['street_B_3']][1],
                         ('ebike', 'A街区有1辆非机动车违停，B街区有1辆非机动车违停', '街区'))
        tasks = [t for t, _, _, _ in sent['street_B_3']]
        self.assertEqual(tasks, ['crowd', 'ebike'])
        plate = {'tag': 'plate_2', 'status': 'ok', 'sentence': '2号停车场车牌号为黑AP7593', 'annotated': []}
        plate['broadcast'] = worker._broadcast_lines('plate_2', plate)
        self.assertEqual([(t, s) for t, _, s, _ in worker._referee_items('plate_2', plate)], [('plate', '2号停车位')])
        missing = {'tag': 'building_C', 'status': 'ok', 'sentence': '未识别', 'annotated': []}
        missing['broadcast'] = worker._broadcast_lines('building_C', missing)
        self.assertEqual(worker._referee_items('building_C', missing), [])


if __name__ == '__main__':
    unittest.main()
