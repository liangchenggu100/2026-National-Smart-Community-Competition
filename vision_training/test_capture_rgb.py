#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""慢曝光与断流回归；仅模拟取帧，不打开真实相机。"""
import threading
import time
import unittest

import capture_rgb
import numpy as np


class CaptureCameraChecks(unittest.TestCase):
    def camera(self):
        camera = object.__new__(capture_rgb.CaptureCamera)
        camera.condition = threading.Condition()
        camera.closed = threading.Event()
        camera.latest = None
        return camera

    def publish(self, camera, timestamp, sequence):
        with camera.condition:
            camera.latest = (np.full((3, 4, 3), sequence, np.uint8),
                             dict(read_started=timestamp, received_at=time.time(), sequence=sequence))
            camera.condition.notify_all()

    def test_slow_preview_is_not_reported_as_missing_after_fifty_ms(self):
        camera = self.camera()
        producer = threading.Timer(.15, self.publish, args=(camera, time.time(), 2))
        producer.start()
        try:
            frame, meta = camera.after(float('-inf'), timeout=.05, sequence=1)
        finally:
            producer.join()
        self.assertEqual(meta['sequence'], 2)
        self.assertEqual(int(frame[0, 0, 0]), 2)

    def test_snapshot_waits_for_post_key_read_and_never_saves_inflight_old_frame(self):
        camera = self.camera()
        pressed_at = time.time()
        self.publish(camera, pressed_at-1, 1)
        stale = threading.Timer(.1, self.publish, args=(camera, pressed_at-.01, 2))
        fresh = threading.Timer(.45, self.publish, args=(camera, pressed_at+.2, 3))
        stale.start()
        fresh.start()
        try:
            frame, meta = camera.after(pressed_at, timeout=.3, sequence=1)
        finally:
            stale.join()
            fresh.join()
        self.assertEqual(meta['sequence'], 3)
        self.assertGreater(meta['read_started'], pressed_at)
        self.assertEqual(int(frame[0, 0, 0]), 3)

    def test_disconnected_camera_raises_instead_of_returning_old_frame(self):
        camera = self.camera()
        self.publish(camera, time.time()-1, 1)
        with self.assertRaises(RuntimeError):
            camera.after(float('-inf'), timeout=.05, sequence=1)


if __name__ == '__main__':
    unittest.main()
