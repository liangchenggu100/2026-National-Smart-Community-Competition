# -*- coding: utf-8 -*-
"""Read-only startup checks: use fake sysfs/proc, never open cameras or ROS."""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src/competition/scripts'))
import camera_preflight as check


def node(path, name, group, index='0', usb=('', '')):
    return dict(path=path, name=name, group=group, index=index, usb=usb)


class ThermalSwitchTest(unittest.TestCase):
    def test_thermal_disabled_checks_only_rgb(self):
        with mock.patch.object(check, 'thermal_enabled', return_value=False):
            cameras = check.select_cameras([node('/dev/video0', 'Orbbec DaBai DCW2 RGB Camera', 'rgb')])
        self.assertEqual([c['kind'] for c in cameras], ['RGB相机'])


class CameraPreflightTest(unittest.TestCase):
    def setUp(self):
        # 这些测试检查 RGB+红外两台；红外开关（config/thermal.yaml）在测试里固定为开
        self._thermal_patch = mock.patch.object(check, 'thermal_enabled', return_value=True)
        self._thermal_patch.start()
        self.addCleanup(self._thermal_patch.stop)
        self.temporary = tempfile.TemporaryDirectory(prefix='camera_preflight_')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_sysfs_finds_usb_identity_and_metadata_sibling(self):
        usb = self.root / 'devices/usb'
        usb.mkdir(parents=True)
        (usb / 'idVendor').write_text('0BDA\n')
        (usb / 'idProduct').write_text('3901\n')
        sysfs = self.root / 'class/video4linux'
        sysfs.mkdir(parents=True)
        for index in (0, 1):
            actual = usb / 'interface/video4linux' / ('video%d' % (index + 2))
            actual.mkdir(parents=True)
            (actual / 'name').write_text('USB Camera\n')
            (actual / 'index').write_text(str(index))
            (sysfs / actual.name).symlink_to(actual)
        nodes = check.video_nodes(sysfs)
        self.assertEqual([n['usb'] for n in nodes], [('0bda', '3901')] * 2)
        cameras = check.select_cameras(nodes)
        self.assertEqual(cameras[1]['path'], '/dev/video2')
        self.assertEqual(nodes[0]['group'], nodes[1]['group'])

    def test_rgb_number_change_follows_mission_camera_rule(self):
        nodes = [node('/dev/video0', 'USB Camera', 'thermal', usb=check.THERMAL_USB),
                 node('/dev/video1', 'Orbbec DaBai RGB Camera', 'rgb'),
                 node('/dev/video2', 'Orbbec DaBai RGB Camera', 'rgb', '1')]
        cameras = check.select_cameras(nodes, '/dev/video0')
        self.assertEqual([c['path'] for c in cameras], ['/dev/video1', '/dev/video0'])
        self.assertFalse(cameras[0]['wrong_device'])

    def test_thermal_is_not_accepted_as_rgb_when_rgb_is_missing(self):
        cameras = check.select_cameras([node('/dev/video0', 'USB Camera', 'thermal', usb=check.THERMAL_USB)])
        self.assertTrue(cameras[0]['wrong_device'])

    def test_process_owners_follow_aliases_and_do_not_expose_arguments(self):
        proc = self.root / 'proc/1234'
        (proc / 'fd').mkdir(parents=True)
        (proc / 'comm').write_text('python3\n')
        (proc / 'cmdline').write_bytes(b'python3\0/work/tiny_thermal/scripts/thermal_live\0--secret\0hidden\0')
        (proc / 'fd/5').symlink_to('/dev/null')
        (proc / 'fd/6').symlink_to('/dev/null')
        (proc / 'fd/7').symlink_to(self.root / 'already_closed')
        alias = self.root / 'camera_alias'
        alias.symlink_to('/dev/null')
        owners = check.device_owners([str(alias)], self.root / 'proc')
        self.assertEqual(owners[str(alias)], [{'pid': 1234, 'name': 'python3 thermal_live'}])

    def cameras_with_metadata_owner(self):
        nodes = [node('/dev/null', 'Orbbec RGB', 'rgb'),
                 node('/dev/random', 'Orbbec RGB', 'rgb', '1'),
                 node('/dev/zero', 'USB Camera', 'thermal', usb=check.THERMAL_USB)]
        with mock.patch.object(check, 'video_nodes', return_value=nodes), \
                mock.patch.object(check, 'device_owners', return_value={
                    '/dev/null': [], '/dev/random': [{'pid': 123, 'name': 'camera_driver'}],
                    '/dev/zero': []}) as owners:
            result = check.inspect_cameras()
        self.assertIn('/dev/random', owners.call_args[0][0])
        return result

    def test_other_node_of_same_camera_is_also_checked(self):
        cameras = self.cameras_with_metadata_owner()
        self.assertEqual([c['status'] for c in cameras], ['busy', 'available'])
        self.assertEqual(cameras[0]['owners'][0]['interfaces'], ['/dev/random'])

    def test_busy_camera_blocks_mission_with_pid_and_name(self):
        output = io.StringIO()
        with mock.patch.object(check, 'inspect_cameras', return_value=self.cameras_with_metadata_owner()), \
                contextlib.redirect_stdout(output):
            status = check.main(['--mission-args', '--camera', '/dev/video1'])
        self.assertEqual(status, 1)
        self.assertIn('PID 123', output.getvalue())
        self.assertIn('camera_driver', output.getvalue())

    def test_base_reports_problem_without_blocking_navigation_setup(self):
        with mock.patch.object(check, 'inspect_cameras', return_value=self.cameras_with_metadata_owner()), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(check.main(['--advisory']), 0)

    def test_missing_camera_and_permissions_are_reported(self):
        nodes = [node('/dev/null', 'Orbbec RGB', 'rgb'),
                 node('/dev/zero', 'USB Camera', 'thermal', usb=check.THERMAL_USB)]
        with mock.patch.object(check, 'video_nodes', return_value=nodes), \
                mock.patch.object(check, 'device_owners', return_value={}), \
                mock.patch.object(check.os, 'access', return_value=False):
            self.assertEqual([c['status'] for c in check.inspect_cameras()], ['permission', 'permission'])
        with mock.patch.object(check, 'video_nodes', return_value=[]):
            self.assertEqual([c['status'] for c in check.inspect_cameras('/missing/video')], ['missing', 'missing'])

    def test_non_camera_file_is_rejected(self):
        image = self.root / 'photo.png'
        image.write_bytes(b'not a camera')
        with mock.patch.object(check, 'video_nodes', return_value=[]):
            self.assertEqual(check.inspect_cameras(str(image))[0]['status'], 'not_capture')

    def test_dry_run_show_and_help_do_not_access_devices(self):
        for option in ('--dry-run', '--show', '--help', '-h'):
            with mock.patch.object(check, 'inspect_cameras', side_effect=AssertionError('must remain offline')):
                self.assertEqual(check.main(['--mission-args', 'route.yaml', option]), 0)

    def test_selected_camera_argument_is_forwarded(self):
        with mock.patch.object(check, 'inspect_cameras', return_value=[]) as inspect, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(check.main(['--mission-args', '--speed', '.42', '--camera=/dev/video7']), 0)
        inspect.assert_called_once_with('/dev/video7')

    def test_read_failure_blocks_mission_but_keeps_base_advisory(self):
        with mock.patch.object(check, 'inspect_cameras', side_effect=OSError('proc unavailable')), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(check.main([]), 1)
            self.assertEqual(check.main(['--advisory']), 0)

    def test_run_sh_checks_before_ros_or_motion(self):
        workspace = self.root / 'ws'
        package = workspace / 'src/competition'
        package.mkdir(parents=True)
        script = (ROOT / 'src/competition/run.sh').read_text()
        (package / 'run.sh').write_text(script.replace('source /opt/ros/melodic/setup.bash --extend',
                                                      'exit 43 # stop before ROS in this test'))
        binaries = self.root / 'bin'
        binaries.mkdir()
        python = binaries / 'python3'
        python.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$CAMERA_TEST_CALLS"\nexit 42\n')
        python.chmod(0o755)
        calls = self.root / 'calls.txt'
        env = dict(os.environ, PATH=str(binaries) + ':' + os.environ['PATH'], CAMERA_TEST_CALLS=str(calls))
        for args, expected in ((['mission', '--camera', '/dev/video7'], '--mission-args'),
                               (['base'], '--advisory'), (['mapping'], '--advisory'),
                               (['cruise', '--recognize'], '--mission-args'),
                               (['run', 'route.yaml', '--recognize'], '--mission-args'),
                               (['camera-check'], 'camera_preflight.py')):
            result = subprocess.run(['bash', str(package / 'run.sh')] + args, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.assertEqual(result.returncode, 42, result.stderr)
            self.assertIn(expected, calls.read_text())
            self.assertNotIn('setup.bash', result.stderr.decode('utf-8'))
        for args in (['cruise'], ['cruise', '--dry-run'], ['run', 'route.yaml', '--dry-run'],
                     ['show', 'route.yaml'], ['keyboard']):
            if calls.exists():
                calls.unlink()
            result = subprocess.run(['bash', str(package / 'run.sh')] + args, env=env,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.assertEqual(result.returncode, 43, result.stderr)
            self.assertFalse(calls.exists(), 'pure navigation should not require cameras')


if __name__ == '__main__':
    unittest.main(verbosity=2)
