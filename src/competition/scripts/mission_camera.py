# -*- coding: utf-8 -*-
"""持续排空相机缓冲，只保存最新帧；拍照必须晚于停车时刻。Python 2/3。"""
from __future__ import division, unicode_literals

import threading
import time


def _video_nodes():
    import glob
    import os
    nodes = []
    for sys_dir in sorted(glob.glob('/sys/class/video4linux/video*')):
        try:
            with open(os.path.join(sys_dir, 'name')) as stream:
                name = stream.read().strip()
            with open(os.path.join(sys_dir, 'index')) as stream:
                index = stream.read().strip()
        except (IOError, OSError):
            continue
        nodes.append(('/dev/' + os.path.basename(sys_dir), name, index))
    return nodes


def find_camera(preferred='/dev/video0'):
    """返回奥比中光 RGB 相机的采集节点。USB 重连或插上热像仪后编号会变
    （11-22 实测 video0→video1；热像仪 Tiny1-C 也是 /dev/videoN、名字为 "USB Camera"）。
    只要系统里有名字含 Orbbec/DaBai/RGB 的采集节点（index 0）就用它，避免误开热像仪；
    找不到时才用指定节点。"""
    if not hasattr(preferred, 'startswith') or not preferred.startswith('/dev/video'):
        return preferred
    rgb = [path for path, name, index in _video_nodes()
           if index == '0' and any(key in name for key in ('Orbbec', 'DaBai', 'RGB'))]
    if preferred in rgb or not rgb:
        return preferred
    return rgb[0]


class LatestCamera(object):
    def __init__(self, device='/dev/video0'):
        import cv2
        actual = find_camera(device)
        if actual != device:
            print('相机 %s 不存在，改用 %s' % (device, actual))
        self.cap = cv2.VideoCapture(actual)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError('打不开相机：%s（ls /dev/video* 查看实际编号）' % actual)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.condition = threading.Condition()
        self.closed = threading.Event()
        self.latest = None
        self.sequence = 0
        self.thread = threading.Thread(target=self._read, name='latest_camera')
        self.thread.daemon = True
        self.thread.start()

    def _read(self):
        warmup = 5
        try:
            while not self.closed.is_set():
                read_started = time.time()
                ok, frame = self.cap.read()
                if not ok:
                    self.closed.wait(0.03)
                    continue
                if warmup:
                    warmup -= 1
                    continue
                with self.condition:
                    self.sequence += 1
                    self.latest = (frame, {'sequence': self.sequence,
                                          'read_started': read_started,
                                          'received_at': time.time()})
                    self.condition.notify_all()
        finally:
            self.cap.release()

    def after(self, timestamp, timeout=0.8, sequence=0):
        deadline = time.time() + timeout
        with self.condition:
            while not self.closed.is_set():
                if self.latest is not None:
                    frame, meta = self.latest
                    if (meta['read_started'] > timestamp and meta['sequence'] > sequence and
                            time.time() - meta['received_at'] < 0.5):
                        return frame.copy(), dict(meta)
                remaining = deadline - time.time()
                if remaining <= 0:
                    break
                self.condition.wait(min(remaining, 0.1))
        raise RuntimeError('相机未提供停车后的新帧')

    def close(self):
        self.closed.set()
        with self.condition:
            self.condition.notify_all()
        self.thread.join(1.0)
