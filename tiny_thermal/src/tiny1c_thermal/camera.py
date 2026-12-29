"""Decode raw Tiny1-C frames and capture a batch through Linux V4L2."""

import os
import re
import time

import cv2
import numpy as np


FORMATS = {"split": ("YUYV", 2), "y16": ("Y16 ", 1), "luma": ("YUYV", 1)}
elapsed_time = getattr(time, "monotonic", time.time)


class CameraError(RuntimeError):
    pass


class StartupFrame(CameraError):
    """A split frame contains the Tiny1-C startup placeholder instead of measurements."""


def decode_frame(buffer, mode, width, height, counts_per_kelvin):
    """Return a float32 matrix and its unit from an unconverted capture buffer."""
    _, height_multiplier = FORMATS[mode]
    pixels = width * height * height_multiplier
    raw = np.asarray(buffer)
    if mode == "y16" and raw.dtype.kind == "u" and raw.dtype.itemsize == 2 and raw.size == pixels:
        counts = raw.reshape(height, width)
    elif raw.dtype == np.uint8 and raw.size == pixels * 2:
        pairs = raw.reshape(height * height_multiplier, width, 2)
        if mode == "luma":
            return pairs[:, :, 0].astype(np.float32), "relative"
        data = pairs[-height:].astype(np.uint16)
        counts = data[:, :, 0] | (data[:, :, 1] << 8)
        if mode == "split" and np.all(counts == 0x8000) and not np.any(pairs[:height, :, 0]):
            raise StartupFrame("Tiny1-C returned a blank startup frame (0x8000 temperature counts)")
        if mode == "split" and counts.min() == counts.max():
            # 11-25 实测 Tiny-1B：开流后约3秒温度区全是同一个数（4049），不是测量值
            raise StartupFrame("Tiny-1B returned a flat startup frame (all counts %d)" % counts.min())
    else:
        raise CameraError("Unexpected raw frame shape %s and dtype %s for %s" % (raw.shape, raw.dtype, mode))
    return counts.astype(np.float32) / counts_per_kelvin - 273.15, "C"


class V4L2Camera(object):
    def __init__(self, device, mode="split", width=256, height=192, counts_per_kelvin=64):
        if mode not in FORMATS or width <= 0 or height <= 0 or counts_per_kelvin not in (16, 64):
            raise ValueError("Invalid camera format, dimensions or temperature scale")
        self.device = device
        self.mode = mode
        self.width = width
        self.height = height
        self.counts_per_kelvin = counts_per_kelvin

    def capture_median(self, frame_count=8, warmup_seconds=2.0, collect_seconds=8.0):
        """Open the configured device, collect a fresh batch and always close it."""
        if frame_count < 1 or warmup_seconds < 0 or collect_seconds <= 0:
            raise ValueError("Invalid frame count or collection timing")
        fourcc, height_multiplier = FORMATS[self.mode]
        expected = (self.width, self.height * height_multiplier, cv2.VideoWriter_fourcc(*fourcc))
        properties = (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FOURCC)
        device = os.path.realpath(self.device)
        video = re.match(r"^/dev/video([0-9]+)$", device)
        if not video:
            raise CameraError("Expected a /dev/videoN device or symlink, got %s" % self.device)
        capture = cv2.VideoCapture()
        try:
            # The backend-offset form also works with OpenCV 3.2 on ROS Melodic.
            if not capture.open(cv2.CAP_V4L2 + int(video.group(1))):
                raise CameraError("Cannot open %s through V4L2" % self.device)
            capture.set(cv2.CAP_PROP_FOURCC, expected[2])
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, expected[0])
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, expected[1])
            capture.set(cv2.CAP_PROP_CONVERT_RGB, 0)

            settle_until = elapsed_time() + warmup_seconds
            deadline = settle_until + collect_seconds
            frames = []
            format_checked = False
            skipped = 0
            # 11-26 实测 Tiny-1B：开流时会先重放上一次的旧画面（与 00:56 存的帧逐像素相同，连续三轮巡航都拿到它）。
            # 真实传感器相邻两帧不可能完全相同；只有连续两次"和上一帧不同"之后的帧才采用。
            previous = None
            changes = 0
            stale = 0
            while elapsed_time() < deadline:
                ok, raw = capture.read()
                now = elapsed_time()
                if not ok or raw is None:
                    time.sleep(0.02)
                    continue
                if now < settle_until:
                    continue
                if not format_checked:
                    actual = tuple(int(capture.get(prop)) for prop in properties)
                    if actual != expected:
                        raise CameraError("Requested %s %dx%d, negotiated %dx%d (FourCC 0x%08x)" %
                                          (fourcc, expected[0], expected[1], actual[0], actual[1], actual[2]))
                    format_checked = True
                current = np.asarray(raw).tobytes()
                changed = previous is not None and current != previous
                previous = current
                changes = changes + 1 if changed else 0
                try:
                    values, unit = decode_frame(raw, self.mode, self.width, self.height, self.counts_per_kelvin)
                except StartupFrame:
                    skipped += 1
                    changes = 0
                    continue
                if changes < 2:
                    stale += 1
                    continue
                frames.append(values)
                if len(frames) == frame_count:
                    return np.median(np.stack(frames), axis=0).astype(np.float32), unit
            raise CameraError("Collected %d of %d frames from %s (ignored %d startup placeholder frames, %d stale/repeated)" %
                              (len(frames), frame_count, self.device, skipped, stale))
        except cv2.error as error:
            raise CameraError("OpenCV capture failed: %s" % error)
        finally:
            capture.release()
