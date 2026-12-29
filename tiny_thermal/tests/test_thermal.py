import unittest
from itertools import cycle
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from tiny1c_thermal.camera import StartupFrame, CameraError, V4L2Camera, decode_frame
from tiny1c_thermal.detector import inspect, read_config, rotate, validate_config


CONFIG = read_config(str(Path(__file__).resolve().parents[1] / "config" / "building_d.yaml"))


class RawFrameTests(unittest.TestCase):
    def test_split_uses_lower_half_and_little_endian(self):
        raw = np.zeros((6, 4, 2), np.uint8)
        count = round((26 + 273.15) * 64)
        raw[3:, :, 0], raw[3:, :, 1] = count & 255, count >> 8
        hot = count + 64                         # 真实画面不会每个像素完全相同（同值帧是启动帧）
        raw[5, 3, 0], raw[5, 3, 1] = hot & 255, hot >> 8
        values, unit = decode_frame(raw.reshape(6, 8), "split", 4, 3, 64)
        self.assertEqual(unit, "C")
        expected = np.full((3, 4), 26.0); expected[2, 3] += 1
        np.testing.assert_allclose(values, expected, atol=0.02)

    def test_flat_split_frame_is_startup(self):
        raw = np.zeros((6, 4, 2), np.uint8)
        raw[3:, :, 0], raw[3:, :, 1] = 4049 & 255, 4049 >> 8      # 11-25 实测 Tiny-1B 启动帧
        with self.assertRaises(StartupFrame):
            decode_frame(raw.reshape(6, 8), "split", 4, 3, 16)

    def test_y16_and_luma_keep_distinct_units(self):
        y16 = np.full((3, 4), round((31 + 273.15) * 16), dtype="<u2")
        for buffer in (y16, y16.view(np.uint8)):
            values, unit = decode_frame(buffer, "y16", 4, 3, 16)
            self.assertEqual(unit, "C")
            np.testing.assert_allclose(values, 31, atol=0.05)
        pairs = np.zeros((3, 4, 2), np.uint8)
        pairs[:, :, 0] = 72
        values, unit = decode_frame(pairs, "luma", 4, 3, 64)
        self.assertEqual(unit, "relative")
        np.testing.assert_array_equal(values, np.full((3, 4), 72))

    def test_converted_rgb_is_rejected(self):
        with self.assertRaises(CameraError):
            decode_frame(np.zeros((6, 4, 3), np.uint8), "split", 4, 3, 64)

    @patch("tiny1c_thermal.camera.os.path.realpath", return_value="/dev/video2")
    @patch("tiny1c_thermal.camera.cv2.VideoCapture")
    def test_v4l2_batch_applies_median_and_releases_capture(self, factory, _realpath):
        capture = factory.return_value
        capture.open.return_value = True
        capture.get.side_effect = (4, 3, cv2.VideoWriter_fourcc(*"Y16 "))
        # 前两帧只用来确认画面在变（不计入），之后三帧取中位数
        capture.read.side_effect = [(True, np.full((3, 4), round((t + 273.15) * 64), np.uint16))
                                    for t in (20.0, 21.0, 25.0, 90.0, 26.0)]
        camera = V4L2Camera("/dev/v4l/by-id/example", "y16", 4, 3)
        values, unit = camera.capture_median(frame_count=3, warmup_seconds=0)
        np.testing.assert_allclose(values, 26, atol=0.02)
        self.assertEqual(unit, "C")
        capture.open.assert_called_once_with(cv2.CAP_V4L2 + 2)
        capture.release.assert_called_once()

    @patch("tiny1c_thermal.camera.os.path.realpath", return_value="/dev/video2")
    @patch("tiny1c_thermal.camera.cv2.VideoCapture")
    def test_wrong_negotiated_format_is_camera_error(self, factory, _realpath):
        capture = factory.return_value
        capture.read.return_value = (True, np.zeros((3, 4), np.uint16))
        capture.get.side_effect = (4, 3, cv2.VideoWriter_fourcc(*"YUYV"))
        with self.assertRaisesRegex(CameraError, "negotiated"):
            V4L2Camera("/dev/video2", "y16", 4, 3).capture_median(warmup_seconds=0)
        capture.release.assert_called_once()

    @patch("tiny1c_thermal.camera.os.path.realpath", return_value="/dev/video2")
    @patch("tiny1c_thermal.camera.cv2.VideoCapture")
    def test_startup_placeholders_do_not_count_towards_batch(self, factory, _realpath):
        capture = factory.return_value
        capture.get.side_effect = cycle((4, 6, cv2.VideoWriter_fourcc(*"YUYV")))
        blank = np.zeros((6, 4, 2), np.uint8)
        blank[:, :, 1] = 128
        valid = blank.copy()
        valid[:3, :, 0] = 50
        count = round((28 + 273.15) * 64)
        valid[3:, :, 0], valid[3:, :, 1] = count & 255, count >> 8
        hot = count + 64
        valid[5, 3, 0], valid[5, 3, 1] = hot & 255, hot >> 8
        def live(n):
            frame = valid.copy()
            frame[0, 0, 0] = n                # 真实画面帧间总有噪声
            return frame
        capture.read.side_effect = [(True, blank)] * 4 + [(True, live(n)) for n in range(5)]

        values, unit = V4L2Camera("/dev/video2", "split", 4, 3).capture_median(3, warmup_seconds=0)

        self.assertEqual(unit, "C")
        np.testing.assert_allclose(np.median(values), 28, atol=0.02)
        self.assertEqual(capture.read.call_count, 8)        # 4 启动帧 + 1 确认在变 + 3 采用
        capture.release.assert_called_once()

    @patch("tiny1c_thermal.camera.os.path.realpath", return_value="/dev/video2")
    @patch("tiny1c_thermal.camera.cv2.VideoCapture")
    def test_only_startup_placeholders_raise_camera_error(self, factory, _realpath):
        capture = factory.return_value
        capture.get.side_effect = (4, 6, cv2.VideoWriter_fourcc(*"YUYV"))
        blank = np.zeros((6, 4, 2), np.uint8)
        blank[:, :, 1] = 128
        capture.read.return_value = (True, blank)
        with patch("tiny1c_thermal.camera.elapsed_time", side_effect=(0.0, 0.0, 0.0, 2.0)):
            with self.assertRaisesRegex(CameraError, "ignored 1 startup placeholder"):
                V4L2Camera("/dev/video2", "split", 4, 3).capture_median(1, warmup_seconds=0, collect_seconds=1)
        capture.release.assert_called_once()


class FloorTests(unittest.TestCase):
    def test_each_floor_and_multiple_hotspots(self):
        values = np.full((120, 160), 25.0, dtype=np.float32)
        for floor, center in enumerate(CONFIG["floor_rows"], 1):
            with self.subTest(floor=floor):
                frame = values.copy()
                row = int(center * frame.shape[0])
                frame[row - 3:row + 4, 76:83] += 20
                result = inspect(frame, "C", CONFIG)
                self.assertEqual((result["floor"], result["floors"]), (floor, [floor]))
        values[102:109, 76:83] += 24
        values[42:49, 76:83] += 31
        result = inspect(values, "C", CONFIG)
        self.assertEqual((result["floor"], result["floors"]), (3, [1, 3]))

    def test_bad_pixel_and_heat_outside_roi_are_ignored(self):
        values = np.full((120, 160), 25.0, dtype=np.float32)
        values[50, 70] = 100
        values[80:87, :7] = 60
        result = inspect(values, "C", CONFIG)
        self.assertEqual((result["status"], result["floor"], result["floors"]), ("ok", 0, []))

    def test_rotation_and_invalid_inputs(self):
        np.testing.assert_array_equal(rotate(np.array([[1, 2, 3], [4, 5, 6]]), 90), [[4, 1], [5, 2], [6, 3]])
        with self.assertRaises(ValueError):
            validate_config(dict(CONFIG, floor_rows=[0.15, 0.45]))
        with self.assertRaises(ValueError):
            inspect(np.full((6, 8), np.nan), "C", CONFIG)





class StaleFrameTests(unittest.TestCase):
    @patch("tiny1c_thermal.camera.os.path.realpath", return_value="/dev/video2")
    @patch("tiny1c_thermal.camera.cv2.VideoCapture")
    def test_replayed_old_frame_is_not_used(self, factory, _realpath):
        # 11-26 实测：开流先重放旧画面（4楼55℃+1～3楼余温），之后才是实时画面（全室温）
        capture = factory.return_value
        capture.get.side_effect = cycle((4, 3, cv2.VideoWriter_fourcc(*"Y16 ")))
        old = np.full((3, 4), round((50 + 273.15) * 16), np.uint16)
        old[0, 0] += 100
        live = [np.full((3, 4), round((15 + 273.15) * 16) + n, np.uint16) for n in range(6)]
        for frame in live:
            frame[1, 1] += 3
        capture.read.side_effect = [(True, old)] * 6 + [(True, frame) for frame in live]
        values, unit = V4L2Camera("/dev/video2", "y16", 4, 3, 16).capture_median(3, warmup_seconds=0)
        self.assertLess(float(values.max()), 20)


class BuildingFloorTests(unittest.TestCase):
    def test_no_hotspot_near_axis_does_not_crash(self):
        # 11-25 mission：画面里只有远离中心轴的热点（不是楼内热源），曾抛 max() 空序列
        from tiny1c_thermal import building_floors as bf
        values = np.full((192, 256), 15.0, np.float32)
        values[20:26, 10:16] = 60.0
        values[150:156, 240:246] = 60.0
        model = {"horizon": 89.4, "k": 0.589, "c": 0.656, "floors": 4, "tolerance": 0.35}
        result = bf.classify(values, model)
        self.assertEqual(result["floors"], [])


if __name__ == "__main__":
    unittest.main()
