# -*- coding: utf-8 -*-
"""主控和 python3 worker 共用的磁盘协议；兼容 Python 2/3，不依赖 ROS。"""
from __future__ import division, print_function

import contextlib
import fcntl
import json
import os
import re
import sys
import tempfile
import time


def error_text(value):
    if sys.version_info[0] == 2:
        try:
            return unicode(value)  # noqa: F821
        except UnicodeError:
            return str(value).decode('utf-8', 'replace')
    return str(value)


def display(value, stream=None):
    stream = stream or sys.stdout
    value = error_text(value)
    stream.write(value.encode('utf-8') + b'\n' if sys.version_info[0] == 2 else value + '\n')
    stream.flush()


def atomic_json(path, data):
    fd, temporary = tempfile.mkstemp(prefix='.writing_', dir=os.path.dirname(path))
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(json.dumps(data, ensure_ascii=False, allow_nan=False).encode('utf-8'))
            stream.flush()
            os.fsync(stream.fileno())
        os.rename(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_json(path):
    with open(path, 'rb') as stream:
        return json.loads(stream.read().decode('utf-8'))


def file_tag(tag):
    return re.sub(r'[^A-Za-z0-9_-]', '_', tag)[:80] or 'capture'


class RunStore(object):
    def __init__(self, directory):
        self.directory = os.path.abspath(directory)
        self.results_path = self.path('results.json')

    @classmethod
    def create(cls, root, route, started_at=None):
        if not os.path.isdir(root):
            os.makedirs(root)
        started_at = time.time() if started_at is None else started_at
        name = time.strftime('%Y%m%d_%H%M%S', time.localtime(started_at))
        counter = 0
        while True:
            directory = os.path.join(root, name + ('_%02d' % counter if counter else ''))
            try:
                os.mkdir(directory)
                break
            except OSError:
                if not os.path.isdir(directory):
                    raise
                counter += 1
        store = cls(directory)
        for child in ('raw', 'annotated', 'jobs'):
            os.mkdir(store.path(child))
        atomic_json(store.results_path, {
            'route': os.path.abspath(route), 'started_at': started_at,
            'status': 'running', 'ok': False, 'legs': [], 'jobs': {},
        })
        return store

    def path(self, *parts):
        return os.path.join(self.directory, *parts)

    @contextlib.contextmanager
    def locked(self, name):
        with open(self.path(name), 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def update(self, **fields):
        with self.locked('.results.lock'):
            state = read_json(self.results_path)
            state.update(fields)
            atomic_json(self.results_path, state)

    def job_result(self, job_id, result):
        with self.locked('.results.lock'):
            state = read_json(self.results_path)
            state['jobs'][job_id] = result
            atomic_json(self.results_path, state)

    def event(self, event, **fields):
        entry = dict(fields, event=event, timestamp=time.time())
        line = json.dumps(entry, ensure_ascii=False, allow_nan=False).encode('utf-8') + b'\n'
        with self.locked('.events.lock'):
            with open(self.path('events.jsonl'), 'ab') as stream:
                stream.write(line)
                stream.flush()

    def save_frame(self, name, frame, annotated=False):
        import cv2
        relative = os.path.join('annotated' if annotated else 'raw', file_tag(name) + '.jpg')
        ok, encoded = cv2.imencode('.jpg', frame)
        if not ok:
            raise RuntimeError('照片编码失败')
        encoded.tofile(self.path(relative))
        return relative

    def submit(self, job_id, tag, image, captured_at, pose=None):
        job = {'id': job_id, 'tag': tag, 'image': image,
               'captured_at': captured_at, 'pose': pose}
        # 先写 pending，再发布不可变的任务文件；worker 只能看到完整任务。
        self.job_result(job_id, dict(job, status='pending'))
        atomic_json(self.path('jobs', job_id + '.json'), job)
        self.event('job_queued', job_id=job_id, tag=tag, image=image)


def people_summary(jobs):
    """只有 A/B 各一份有效结果才合计，重复拍摄不重复计数。"""
    counts = {}
    for result in jobs.values():
        tag = result.get('tag')
        if tag not in ('street_A', 'street_B') or result.get('status') != 'ok':
            continue
        value = result.get('data', {}).get('people')
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            continue
        if tag in counts:
            return None
        counts[tag] = value
    if set(counts) == set(('street_A', 'street_B')):
        return dict(counts, total=counts['street_A'] + counts['street_B'])
    return None
