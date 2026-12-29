#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立视觉采图：容忍自动曝光造成的低帧率，仍只保存按键后的新帧。"""
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parent.parent / 'src/competition/scripts'
sys.path.insert(0, str(SCRIPTS))
import capture_dataset as capture
from mission_camera import LatestCamera


class CaptureCamera(LatestCamera):
    def after(self, timestamp, timeout=.8, sequence=0):
        # A key press can occur during an exposure. Wait for that exposure to
        # finish AND for the next read to start; keep the shared freshness test.
        if timestamp == float('-inf'):
            timeout = max(timeout, .35)
        else:
            timeout = max(timeout, 1.5)
        return super().after(timestamp, timeout=timeout, sequence=sequence)


def main(argv=None):
    previous = capture.LatestCamera
    capture.LatestCamera = CaptureCamera
    try:
        return capture.main(argv)
    finally:
        capture.LatestCamera = previous


if __name__ == '__main__':
    sys.exit(main())
