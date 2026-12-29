#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""教点：用键盘把车开到位置，在本窗口输入命令记录当前定位。
（不要抬起车：抬起时雷达扫到的东西变了，定位会跳。）

    bash src/competition/run.sh teach src/competition/routes/route_1.yaml --new
命令（输入后回车）：
    回车            记录"通过点"（拐点放在路口中心、车道中心线上；转角 ≥20° 时车会自动停稳原地转）
    s 名字          记录"停车点"，同时记录车头朝向（到点后原地转到这个朝向），
                    名字如 traffic_light_1、plate_1、street_A、park
    b               记录"通过点"，倒车开到这里
    sb 名字         记录"停车点"，倒车开到这里（泊车、车尾靠墙的位置用）
    d               删除最后一个点
    l               列出已记录的点
    w               保存
    q               保存并退出
默认读入已有文件并追加；--new 从0点重新记录，第一次保存前备份旧文件。
每次记录/删除都会自动保存。未记录任何新点就退出时，旧路线保持原样。

每次记录前，程序先在当前定位附近重新撒粒子（同 run.sh relocalize），再让定位按当前雷达重新匹配约 2 秒，
打印修正量；定位不可信时会提示、不记录。修正超过 3cm/2° 时会提示看一眼 RViz 再记。
本工具只读定位，可以和键盘遥控（run.sh keyboard）同时开，先开哪个都行。
"""
from __future__ import division, print_function

import argparse
import math
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import omni_core as core  # noqa: E402


class RouteRecording(object):
    """教点存盘：先备份旧路线，再原子替换；取消空的新建会话不覆盖旧点。"""

    def __init__(self, path, new=False):
        self.path = os.path.abspath(path)
        self.name = os.path.splitext(os.path.basename(path))[0]
        self.points = (core.load_route(self.path, force_last_stop=False, min_points=0)
                       if os.path.exists(self.path) and not new else [])
        self.changed = False
        self.backup_path = None
        self.saved_once = False

    def append(self, point):
        self.points.append(point)
        self.changed = True

    def undo(self):
        if not self.points:
            return None
        self.changed = True
        return self.points.pop()

    def save(self):
        if not self.changed:
            return self.saved_once or bool(self.points)
        parent = os.path.dirname(self.path)
        if not os.path.isdir(parent):
            os.makedirs(parent)
        if self.backup_path is None and os.path.exists(self.path):
            backup_dir = os.path.join(parent, 'backup')
            if not os.path.isdir(backup_dir):
                os.makedirs(backup_dir)
            fd, backup = tempfile.mkstemp(
                prefix=self.name + '_before_teach_' + time.strftime('%Y%m%d_%H%M%S_'),
                suffix='.yaml', dir=backup_dir)
            os.close(fd)
            shutil.copy2(self.path, backup)
            self.backup_path = backup
            print('旧路线已备份：' + backup)
        fd, temporary = tempfile.mkstemp(prefix='.' + self.name + '_', suffix='.yaml', dir=parent)
        os.close(fd)
        try:
            core.save_route(temporary, self.points, self.name)
            with open(temporary, 'rb') as stream:
                os.fsync(stream.fileno())
            os.rename(temporary, self.path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        self.changed = False
        self.saved_once = True
        return True


def average_pose(driver, seconds=0.6):
    samples, end = [], time.time() + seconds
    while time.time() < end:
        pose = driver.pose()
        if pose is not None:
            samples.append(pose)
        time.sleep(0.05)
    if len(samples) < 3:
        return None
    x = sum(p[0] for p in samples) / len(samples)
    y = sum(p[1] for p in samples) / len(samples)
    yaw = math.atan2(sum(math.sin(p[2]) for p in samples), sum(math.cos(p[2]) for p in samples))
    spread = max(math.hypot(p[0] - x, p[1] - y) for p in samples)
    return (x, y, yaw), spread


class Localizer(object):
    """车没动时 AMCL 不更新；这里主动请求按当前雷达重新匹配，并读出定位的不确定度。"""

    def __init__(self):
        import rospy
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from std_srvs.srv import Empty
        self.cov = None
        rospy.Subscriber('/amcl_pose', PoseWithCovarianceStamped, self._on_pose, queue_size=1)
        self.rospy, self.Empty = rospy, Empty
        self.service = None

    def _on_pose(self, msg):
        c = msg.pose.covariance
        self.cov = (math.sqrt(max(c[0], 0)), math.sqrt(max(c[7], 0)), math.sqrt(max(c[35], 0)))

    def refine(self, rounds=12):
        """返回 (x 标准差 m, y 标准差 m, 朝向标准差 rad)，没有数据返回 None。"""
        if self.service is None:
            try:
                self.rospy.wait_for_service('/request_nomotion_update', 2.0)
                self.service = self.rospy.ServiceProxy('/request_nomotion_update', self.Empty)
            except Exception:
                print('  （没有找到 AMCL 的 request_nomotion_update 服务，跳过重新匹配）')
                self.service = False
        if self.service:
            for _ in range(rounds):
                try:
                    self.service()
                except Exception:
                    break
                time.sleep(0.15)
        time.sleep(0.3)
        return self.cov


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('route', help='路线 YAML 文件')
    parser.add_argument('--new', action='store_true', help='从0点重新记录；首次保存前自动备份旧路线')
    args = parser.parse_args()
    recording = RouteRecording(args.route, new=args.new)
    path, points = recording.path, recording.points
    if args.new:
        print('从0点重新记录；先在比赛起点输入 s start。首次保存前自动备份旧路线。')
    if points:
        print('已读入 %d 个点，继续追加。' % len(points))

    import rospy
    from omni_ros import OmniDriver
    rospy.init_node('omni_teach', disable_signals=True)
    driver = OmniDriver(control=False)   # 只读，和键盘遥控同时开不冲突
    driver.relocalize_on_stop = True     # 只用于记录前重撒粒子（/initialpose），不发运动指令
    localizer = Localizer()
    print('等待定位 ...')
    while driver.pose() is None and not rospy.is_shutdown():
        time.sleep(0.2)
    print(__doc__.split('命令（输入后回车）：')[1])

    def save():
        driver.show_route(points)
        return recording.save()

    reader = raw_input if sys.version_info[0] == 2 else input  # noqa: F821
    while True:
        try:
            line = reader('[%d 点] > ' % len(points)).strip()
        except (EOFError, KeyboardInterrupt):
            line = 'q'
        cmd, _, arg = line.partition(' ')
        if cmd in ('', 's', 'b', 'sb'):
            stop, reverse = cmd in ('s', 'sb'), cmd in ('b', 'sb')
            if stop and not arg:
                print('  停车点需要名字，例如：s traffic_light_1')
                continue
            print('  定位重新匹配中 ...')
            before = driver.reseed()
            cov = localizer.refine()
            if cov is not None:
                print('  定位不确定度：x ±%.1fcm  y ±%.1fcm  朝向 ±%.1f°' % (
                    cov[0] * 100, cov[1] * 100, math.degrees(cov[2])))
                if max(cov[0], cov[1]) > 0.05 or cov[2] > math.radians(5):
                    print('  定位不可信，未记录。请在 RViz 用 2D Pose Estimate 重新点一下车的位置，'
                          '确认激光贴合墙面后再记录。')
                    continue
            got = average_pose(driver)
            if got is None:
                print('  没有定位数据，未记录')
                continue
            (x, y, yaw), spread = got
            if before is not None:
                shift_cm = math.hypot(x - before[0], y - before[1]) * 100
                shift_deg = math.degrees(core.wrap(yaw - before[2]))
                print('  重定位修正 %.1fcm / %.2f°' % (shift_cm, shift_deg))
                if shift_cm > 3 or abs(shift_deg) > 2:
                    print('  （修正较大：看一眼 RViz 激光是否贴墙；不贴就 d 删除此点，2D Pose Estimate 后重记）')
            if spread > 0.01:
                print('  采样期间位置变化 %.1fcm，未记录。先在键盘窗口按空格，等车停稳后重试。' % (spread * 100))
                continue
            point = core.Waypoint(x, y, yaw if stop else None, stop, arg.strip(),
                                  {'action': 'stop' if stop else 'pass'}, reverse)
            if points:
                last = points[-1]
                print('  距上一点 %.2fm' % math.hypot(x - last.x, y - last.y))
            recording.append(point)
            print('  记录 %d: %r' % (len(points) - 1, point))
            save()
        elif cmd == 'd' and points:
            print('  删除 %r' % (recording.undo(),))
            save()
        elif cmd == 'l':
            for i, p in enumerate(points):
                print('  %2d %r' % (i, p))
        elif cmd == 'w':
            print('  已保存 %d 个点到 %s' % (len(points), os.path.abspath(path)) if save()
                  else '  还没有点，未保存')
        elif cmd == 'q':
            print('已保存 %d 个点到 %s' % (len(points), os.path.abspath(path)) if save()
                  else '没有记录任何点，未写文件（原有文件不受影响）')
            break
        else:
            print('  未知命令')


if __name__ == '__main__':
    main()
