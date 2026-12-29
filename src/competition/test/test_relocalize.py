# -*- coding: utf-8 -*-
"""停稳时请求 AMCL 原地重新匹配：服务存在/不存在、hold 周期调用、drive 成功后调用；不启动ROS。"""
from __future__ import division, print_function

import os
import sys
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))


def stub(name, **attrs):
    module = sys.modules.get(name) or types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


class Anything(object):
    def __init__(self, *args, **kwargs):
        pass

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)

    def __call__(self, *args, **kwargs):
        return Anything()

    def __getattr__(self, name):
        return Anything()


CALLS = []
SERVICE_OK = [True]


def wait_for_service(name, timeout=None):
    if not SERVICE_OK[0]:
        raise RuntimeError('timeout')


def service_proxy(name, kind):
    return lambda: CALLS.append(name)


stub('rospy', Publisher=Anything, Subscriber=Anything, on_shutdown=lambda f: None,
     is_shutdown=lambda: False, wait_for_service=wait_for_service, ServiceProxy=service_proxy,
     logwarn=lambda *a: None, Time=Anything(), Duration=Anything)
stub('tf', TransformListener=Anything, transformations=Anything())
for pkg in ('geometry_msgs', 'nav_msgs', 'sensor_msgs', 'std_msgs', 'visualization_msgs', 'std_srvs'):
    stub(pkg)
class Msg(object):
    """简化的 PoseWithCovarianceStamped：只要字段可赋值。"""
    def __init__(self):
        self.header = types.ModuleType('header')
        pose = types.ModuleType('pose')
        pose.pose = types.ModuleType('inner')
        pose.pose.position = types.ModuleType('position')
        pose.pose.orientation = types.ModuleType('orientation')
        pose.covariance = [0.0] * 36
        self.pose = pose


stub('geometry_msgs.msg', PoseStamped=Anything, PoseWithCovarianceStamped=Msg, Twist=Anything)
stub('nav_msgs.msg', Odometry=Anything, Path=Anything)
stub('sensor_msgs.msg', LaserScan=Anything)
stub('std_msgs.msg', String=Anything)
stub('visualization_msgs.msg', Marker=Anything, MarkerArray=Anything)
stub('std_srvs.srv', Empty=Anything)
import omni_ros  # noqa: E402


class Driver(omni_ros.OmniDriver):
    def __init__(self):
        omni_ros.OmniDriver.__init__(self, control=True)

    def publish(self, vx, vy, wz):
        pass

    def health(self):
        return None

    def pose(self):
        return (0.0, 0.0, 0.0)


class RelocalizeTests(unittest.TestCase):
    def setUp(self):
        del CALLS[:]
        SERVICE_OK[0] = True

    def test_hold_requests_relocalize_periodically(self):
        driver = Driver()
        result = driver.hold(0.6, record=[])
        self.assertTrue(result['ok'])
        self.assertGreaterEqual(len(CALLS), 2)
        self.assertEqual(driver.relocalize_calls, len(CALLS))

    def test_hold_reseeds_once_and_reports_shift(self):
        published = []
        driver = Driver()
        driver._initialpose_pub = types.SimpleNamespace(publish=published.append) if hasattr(types, 'SimpleNamespace') else None
        if driver._initialpose_pub is None:
            class Pub(object):
                def publish(self, msg):
                    published.append(msg)
            driver._initialpose_pub = Pub()
        result = driver.hold(1.0, record=[])
        self.assertTrue(result['ok'])
        self.assertEqual(len(published), 1)
        self.assertEqual(result['reseed_shift'], [0.0, 0.0])
        self.assertGreaterEqual(len(CALLS), 5)

    def test_short_hold_does_not_reseed(self):
        driver = Driver()
        result = driver.hold(0.3, record=[])
        self.assertNotIn('reseed_shift', result)

    def test_disabled_does_not_call(self):
        driver = Driver()
        driver.relocalize_on_stop = False
        driver.hold(0.4, record=[])
        self.assertEqual(CALLS, [])

    def test_missing_service_is_skipped_once(self):
        SERVICE_OK[0] = False
        driver = Driver()
        self.assertFalse(driver.relocalize())
        self.assertFalse(driver.relocalize())
        self.assertIs(driver._relocalize_service, False)
        self.assertTrue(driver.hold(0.3, record=[])['ok'])

    def test_read_only_driver_never_relocalizes(self):
        driver = omni_ros.OmniDriver(control=False)
        self.assertFalse(driver.relocalize())
        self.assertEqual(CALLS, [])


if __name__ == '__main__':
    unittest.main()
