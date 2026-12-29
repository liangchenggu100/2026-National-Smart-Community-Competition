"""Find the Tiny-1B video node and load the probed camera settings (read-only, host side)."""

import glob
import io
import os
import subprocess

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.normpath(os.path.join(HERE, '..', '..', 'config'))
CAMERA_YAML = os.path.join(CONFIG_DIR, 'camera.yaml')
FLOORS_YAML = os.path.join(CONFIG_DIR, 'building_d.yaml')
VENDOR, MODEL = '0bda', '3901'


def find_device():
    """Return /dev/videoN of the Tiny-1B capture node, or None. Only reads udev properties."""
    for path in sorted(glob.glob('/dev/video*'), key=lambda p: int(p[len('/dev/video'):] or 0)):
        try:
            props = subprocess.check_output(['udevadm', 'info', '-q', 'property', '-n', path],
                                            universal_newlines=True)
        except (OSError, subprocess.CalledProcessError):
            continue
        values = dict(line.split('=', 1) for line in props.splitlines() if '=' in line)
        if (values.get('ID_VENDOR_ID', '').lower() == VENDOR and values.get('ID_MODEL_ID', '').lower() == MODEL
                and ':capture:' in values.get('ID_V4L_CAPABILITIES', ':capture:')):
            return path
    return None


def camera_settings():
    """Probed format/scale written by probe.sh; None until the probe succeeded."""
    if not os.path.isfile(CAMERA_YAML):
        return None
    with io.open(CAMERA_YAML, encoding='utf-8') as stream:
        settings = yaml.safe_load(stream) or {}
    if settings.get('probed') is not True:
        return None
    return {key: settings[key] for key in ('format', 'width', 'height', 'counts_per_kelvin')}
