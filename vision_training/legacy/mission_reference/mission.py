#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""按停车点 tag 执行整轮任务。Python2 负责 ROS，识别在独立 Python3 进程。"""
from __future__ import division, print_function, unicode_literals

import argparse
import math
import os
import signal
import subprocess
import sys
import threading
import time

import omni_core as core
from mission_io import RunStore, atomic_json, display, error_text, file_tag, people_summary, read_json

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = os.path.dirname(HERE)


def action(tag):
    if tag.startswith('traffic_light_'):
        return 'light'
    if tag == 'sign':
        return 'sign'
    if tag == 'park':
        return 'park'
    return 'photo' if tag else 'stop'


def validate_route(points, allow_sign=False):
    if len(points) < 2:
        raise ValueError('整轮路线至少需要起点和终点')
    if points[0].tag not in ('', 'start'):
        raise ValueError('路线首点只能标 start（首点不执行任务）')
    if points[-1].tag != 'park':
        raise ValueError('整轮路线最后一点必须为 tag: park')
    for index, point in enumerate(points):
        if any(math.isnan(v) or math.isinf(v) for v in (point.x, point.y)):
            raise ValueError('路线坐标必须是有限数')
        if point.yaw is not None and (math.isnan(point.yaw) or math.isinf(point.yaw)):
            raise ValueError('路线朝向必须是有限数')
        if index == 0:
            continue
        if point.tag and not point.stop:
            raise ValueError('%s 是任务点，需要 action: stop' % point.tag)
        if point.tag == 'park' and index != len(points) - 1:
            raise ValueError('park 必须是最后一点')
        if point.tag == 'sign' and not allow_sign:
            raise ValueError('sign 选路需要同时提供 --route-2，且两条路线在 sign 前完全一致')


def next_leg(points, current, skip_photos):
    remaining = [points[current]]
    skipped = []
    for index in range(current + 1, len(points)):
        point = points[index]
        if skip_photos and point.stop and action(point.tag) == 'photo':
            # 只取消任务停车/朝向；保留全部坐标、拐角和倒车方向，不走直线捷径。
            info = dict(point.info, action='pass')
            info.pop('yaw', None)
            info.pop('yaw_deg', None)
            remaining.append(core.Waypoint(point.x, point.y, stop=False, tag=point.tag,
                                           info=info, reverse=point.reverse))
            skipped.append(index)
        else:
            remaining.append(point)
        if remaining[-1].stop:
            return core.split_legs(remaining)[0], index, skipped
    raise ValueError('剩余路线缺少终点')


class BackgroundRecognition(object):
    """worker 结果由一个线程转入统一播报队列，行驶线程不等网络。"""

    def __init__(self, store, speech, config, capture_only=False):
        self.store, self.speech = store, speech
        self.seen = set()
        self.closed = threading.Event()
        self.process = self.output = None
        self.capture_only = capture_only
        if not capture_only:
            env = dict(os.environ)
            # ROS Melodic 的 Python2 包目录不能进入 Python3 worker 的搜索路径。
            env['PYTHONPATH'] = os.pathsep.join(
                p for p in env.get('PYTHONPATH', '').split(os.pathsep) if p and 'python2.7' not in p)
            self.output = open(store.path('worker.log'), 'ab')
            try:
                self.process = subprocess.Popen(
                    ['python3', '-B', os.path.join(HERE, 'vlm_worker.py'),
                     '--run-dir', store.directory, '--config', os.path.abspath(config)],
                    stdout=self.output, stderr=subprocess.STDOUT, env=env)
                store.event('worker_started', pid=self.process.pid)
            except OSError as exc:
                store.event('worker_failed', reason=error_text(exc))
        else:
            store.event('recognition_disabled', reason='capture-only；仅存图/排队')
        self.thread = threading.Thread(target=self._watch, name='recognition_results')
        self.thread.daemon = True
        self.thread.start()

    def collect(self):
        jobs = read_json(self.store.results_path)['jobs']
        for job_id, result in sorted(jobs.items()):
            if job_id not in self.seen and result['status'] in ('ok', 'failed'):
                self.seen.add(job_id)
                self.speech.say(result.get('speech', result['tag'] + '未识别'))

    def _watch(self):
        while not self.closed.wait(0.1):
            self.collect()

    def finish(self, deadline, abort=False):
        atomic_json(self.store.path('.navigation_done'), {'timestamp': time.time()})
        if self.process is not None:
            while self.process.poll() is None and time.time() < deadline and not abort:
                time.sleep(0.05)
            if self.process.poll() is None:
                self.process.terminate()
                end = time.time() + 1.0
                while self.process.poll() is None and time.time() < end:
                    time.sleep(0.05)
                if self.process.poll() is None:
                    self.process.kill()
                self.process.wait()
            if self.process.returncode:
                self.store.event('worker_stopped', returncode=self.process.returncode)
        if not self.capture_only:
            # 被中断的任务保留原图/输入，写清失败原因，不能一直显示 pending。
            jobs = read_json(self.store.results_path)['jobs']
            for job_id, result in jobs.items():
                if result['status'] == 'pending':
                    self.store.job_result(job_id, dict(result, status='failed',
                                                      reason='识别进程提前退出或本轮时间用尽',
                                                      speech=result['tag'] + '未识别'))
        self.closed.set()
        self.thread.join(0.5)
        self.collect()
        if self.output is not None:
            self.output.close()


class Mission(object):
    def __init__(self, points, driver, camera, store, speech, lights=None,
                 shutdown=lambda: False, photo_deadline=280.0, branches=None, sign_selector=None):
        self.points, self.driver, self.camera = points, driver, camera
        self.store, self.speech, self.lights = store, speech, lights or {}
        self.shutdown, self.photo_deadline = shutdown, photo_deadline
        self.started = read_json(store.results_path)['started_at']
        self.navigation = []
        self.photo_number = 0
        self.branches, self.sign_selector = branches, sign_selector
        if branches is not None:
            from mission_sign import common_sign_index
            if set(branches) != set((1, 2)):
                raise ValueError('必须同时提供路线1和路线2')
            for route in branches.values():
                validate_route(route, allow_sign=True)
            common_sign_index(branches[1], branches[2])
            common_sign_index(points, branches[1])
            if sign_selector is None:
                raise ValueError('指示牌路线缺少本地选路器')
            self.points = branches[1]

    def check(self):
        if self.shutdown():
            raise KeyboardInterrupt()
        problem = self.driver.health()
        if problem:
            raise RuntimeError(problem)

    def capture(self, point, stopped_at):
        self.photo_number += 1
        job_id = '%03d_%s' % (self.photo_number, file_tag(point.tag))
        try:
            frame, meta = self.camera.after(stopped_at)
            image = self.store.save_frame(job_id, frame)
            self.store.submit(job_id, point.tag, image, meta['received_at'], self.driver.pose())
            self.store.event('photo_captured', tag=point.tag, job_id=job_id, image=image,
                             stopped_at=stopped_at, frame=meta,
                             elapsed_s=round(time.time() - stopped_at, 3))
        except (RuntimeError, IOError) as exc:
            self.store.job_result(job_id, {'id': job_id, 'tag': point.tag, 'status': 'failed',
                                           'reason': error_text(exc), 'speech': point.tag + '未识别'})
            self.store.event('photo_failed', tag=point.tag, reason=error_text(exc))

    def run(self):
        current = 0
        self.store.event('mission_started', route_points=len(self.points), started_at=self.started)
        atomic_json(self.store.path('route.json'), [p.to_dict() for p in self.points])
        if self.branches:
            atomic_json(self.store.path('route_choices.json'), {
                str(key): [p.to_dict() for p in route] for key, route in self.branches.items()})
        try:
            while current < len(self.points) - 1:
                self.check()
                self.driver.check_exclusive()
                leg, end, skipped = next_leg(self.points, current,
                                             time.time() - self.started >= self.photo_deadline)
                for index in skipped:
                    self.store.event('photo_skipped', point=index, tag=self.points[index].tag,
                                     reason='超过 %.0fs 拍照截止时间' % self.photo_deadline)
                point = self.points[end]
                number = len(self.navigation) + 1
                self.driver.show_route(self.points, end)
                self.store.event('leg_started', leg=number, from_point=current, to_point=end, tag=point.tag)
                display('第%d段 → %s' % (number, point.tag or '停车点'))
                samples = []
                leg_started = time.time()
                interrupted = False
                try:
                    outcome = self.driver.drive(leg[1:], record=samples)
                except (Exception, KeyboardInterrupt) as exc:
                    interrupted = isinstance(exc, KeyboardInterrupt)
                    outcome = {'ok': False, 'reason': '用户中断' if interrupted else error_text(exc),
                               'elapsed': round(time.time() - leg_started, 3)}
                outcome.update(leg=number, from_point=current, to_point=end, tag=point.tag)
                self.navigation.append(dict(outcome, samples=samples))
                atomic_json(self.store.path('navigation.json'), self.navigation)
                self.store.update(legs=[dict((k, v) for k, v in item.items() if k != 'samples')
                                        for item in self.navigation])
                self.store.event('leg_finished', **outcome)
                if interrupted:
                    raise KeyboardInterrupt()
                if not outcome.get('ok'):
                    raise RuntimeError(outcome.get('reason') or 'drive 返回失败')
                self.check()
                stopped_at = time.time()
                kind = action(point.tag)
                if kind == 'park':
                    self.store.event('parked', elapsed_s=round(time.time() - self.started, 3))
                elif kind == 'light':
                    from mission_lights import wait_green
                    wait_green(point.tag, self.lights[point.tag], self.camera,
                               self.store, self.speech, self.check)
                elif kind == 'sign':
                    if not self.branches or self.sign_selector is None:
                        raise RuntimeError('指示牌点缺少两条路线/本地识别配置')
                    self.driver.stop()
                    stopped_at = time.time()
                    present = self.sign_selector(self.camera, self.store, stopped_at, self.check)
                    if type(present) is not bool:
                        raise RuntimeError('指示牌识别没有给出有效有牌/无牌判断')
                    selected = 1 if present else 2
                    self.points = self.branches[selected]
                    atomic_json(self.store.path('route.json'), [p.to_dict() for p in self.points])
                    self.store.update(selected_route=selected, sign_present=present)
                    self.store.event('route_selected', route=selected, sign_present=present,
                                     point=end, elapsed_s=round(time.time() - stopped_at, 3))
                    self.speech.say('识别到禁止直行指示牌，执行路线一' if present else
                                    '当前观察位置未见指示牌，执行路线二', urgent=True)
                elif kind == 'photo':
                    if time.time() - self.started >= self.photo_deadline:
                        self.store.event('photo_skipped', point=end, tag=point.tag, reason='超过拍照截止时间')
                    else:
                        self.capture(point, stopped_at)
                current = end
            self.store.update(ok=True, status='parked', navigation_s=round(time.time() - self.started, 3))
            return True
        except (Exception, KeyboardInterrupt) as exc:
            interrupted = isinstance(exc, KeyboardInterrupt)
            reason = '用户中断/ROS 关闭' if interrupted else error_text(exc)
            self.driver.stop()
            self.store.update(ok=False, status='interrupted' if interrupted else 'failed', reason=reason,
                              navigation_s=round(time.time() - self.started, 3))
            self.store.event('mission_interrupted' if interrupted else 'navigation_failed', reason=reason)
            self.speech.say('任务中断' if interrupted else '导航失败', urgent=True)
            return False
        finally:
            self.driver.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('route')
    parser.add_argument('--route-2', help='有牌走route、无牌走此路线；起点至sign必须完全一致')
    parser.add_argument('--sign-config', default=os.path.join(PACKAGE, 'config', 'sign.yaml'))
    parser.add_argument('--camera', default='/dev/video0')
    parser.add_argument('--runs-dir', default=os.environ.get('COMPETITION_RUN_DIR') or os.path.join(PACKAGE, 'runs'))
    parser.add_argument('--lights-config', default=os.path.join(PACKAGE, 'config', 'lights.yaml'))
    parser.add_argument('--vlm-config', default=os.path.join(PACKAGE, 'config', 'vlm.yaml'))
    parser.add_argument('--capture-only', action='store_true', help='只拍照/排队，不启动识别进程')
    parser.add_argument('--mute', action='store_true', help='不播放声音，时间线注明静音')
    parser.add_argument('--yes', action='store_true', help='不等回车直接开始')
    parser.add_argument('--dry-run', action='store_true', help='只列出分段和动作，不连 ROS/相机')
    args = parser.parse_args()
    points = core.load_route(args.route)
    from omni_run import describe
    describe(points, core.split_legs(points))
    for point in points[1:]:
        if point.stop:
            display('  %s: %s' % (point.tag or '(无 tag)', action(point.tag)))
    branches = None
    if args.route_2:
        from mission_sign import common_sign_index
        second = core.load_route(args.route_2)
        validate_route(points, allow_sign=True)
        validate_route(second, allow_sign=True)
        index = common_sign_index(points, second)
        branches = {1: points, 2: second}
        display('共同前段至第%d点 sign；有牌=路线1，无牌=路线2，分岔后不重走共同段。' % index)
        describe(second, core.split_legs(second))
    else:
        validate_route(points)
    if args.dry_run:
        display('只检查路线结构；现场运行还需要相机、红绿灯标定，识别任务按 config/vlm.yaml 配置。')
        return 0
    from mission_lights import load_lights
    choices = list(branches.values()) if branches else [points]
    lights = load_lights(args.lights_config, sorted(set(
        p.tag for route in choices for p in route[1:] if action(p.tag) == 'light')))
    from mission_sign import SignSelector
    selector = SignSelector(args.sign_config) if branches else None
    if not args.capture_only:
        import yaml
        with open(args.vlm_config) as stream:
            config = yaml.safe_load(stream) or {}
        if not isinstance(config.get('tasks', {}), dict):
            raise ValueError('vlm.yaml 的 tasks 必须为映射')
        display('识别任务配置 %d 项；未配置的任务记为未识别。' % len(config.get('tasks', {})))

    import rospy
    from omni_ros import OmniDriver
    from mission_camera import LatestCamera
    from mission_speech import SpeechQueue
    rospy.init_node('competition_mission', disable_signals=True)
    def interrupt(*_):
        raise KeyboardInterrupt()
    previous_term = signal.signal(signal.SIGTERM, interrupt)
    driver = OmniDriver()  # 完全沿用实车验收的默认参数
    camera = worker = speech = store = None
    completed = False
    finished = False
    try:
        driver.wait_ready()
        time.sleep(0.5)
        driver.check_exclusive()
        pose = driver.pose()
        first = points[0]
        if pose is None:
            raise RuntimeError('没有定位')
        distance = math.hypot(first.x - pose[0], first.y - pose[1])
        yaw = 0 if first.yaw is None else abs(math.degrees(core.wrap(first.yaw - pose[2])))
        display('离路线起点 %.1fcm，朝向差 %.1f°' % (distance * 100, yaw))
        if distance > 0.3 or yaw > 30:
            raise RuntimeError('离起点超过 30cm/30°；在地面开回起点并用 RViz 对齐定位')
        camera = LatestCamera(args.camera)
        first_frame, _ = camera.after(time.time(), timeout=3.0)
        if first_frame.shape[:2] != (480, 640):
            raise RuntimeError('相机未输出 640×480，先核对设备和分辨率再标定')
        driver.show_route(points)
        if not args.yes:
            reader = raw_input if sys.version_info[0] == 2 else input  # noqa: F821
            display('确认激光贴合地图、路线和设备就绪后，按回车开始（Ctrl+C 取消）')
            reader()
        # 所有准备时间不计入本轮；回车后立刻计时，包括结果目录/worker 的启动时间。
        started = time.time()
        store = RunStore.create(args.runs_dir, args.route, started)
        display('本轮结果：' + store.directory)
        speech = SpeechQueue(store, args.mute)
        worker = BackgroundRecognition(store, speech, args.vlm_config, args.capture_only)
        mission = Mission(points, driver, camera, store, speech, lights, rospy.is_shutdown,
                          branches=branches, sign_selector=selector)
        completed = mission.run()
        camera.close()
        camera = None
        # 行驶中从不等云端；泊车后在本轮 300s 内处理剩余结果和播报。
        worker.finish(started + 300, abort=not completed)
        worker = None
        jobs = read_json(store.results_path)['jobs']
        summary = people_summary(jobs) if completed else None
        recognition = dict((state, sum(j['status'] == state for j in jobs.values()))
                           for state in ('ok', 'failed', 'pending'))
        if completed:
            if summary:
                speech.say('A街区%d人，B街区%d人，社区总人数%d人。巡检完成' % (
                    summary['street_A'], summary['street_B'], summary['total']))
            else:
                speech.say('巡检结束，车辆已泊车；人数汇总未完成')
        flushed = speech.flush(min(started + 300, time.time() + (300 if completed else 3)))
        store.update(status='completed' if completed else read_json(store.results_path)['status'],
                     total_s=round(time.time() - started, 3), people_summary=summary,
                     speech_complete=flushed, recognition_enabled=not args.capture_only,
                     recognition=recognition, muted=args.mute)
        store.event('mission_finished', ok=completed, elapsed_s=round(time.time() - started, 3),
                    speech_complete=flushed)
        finished = True
        display('%s，行驶和任务用时 %.1fs；结果 %s' % (
            '泊车完成' if completed else '任务失败',
            read_json(store.results_path)['navigation_s'], store.directory))
        return 0 if completed else 1
    finally:
        driver.stop()
        if camera is not None:
            camera.close()
        if worker is not None:
            worker.finish(time.time(), abort=True)
        if speech is not None:
            speech.close()
        if store is not None and not finished and read_json(store.results_path)['status'] in ('running', 'parked'):
            store.update(ok=False, status='interrupted', reason='本轮异常退出',
                         total_s=round(time.time() - read_json(store.results_path)['started_at'], 3))
            store.event('mission_interrupted', reason='本轮异常退出')
        signal.signal(signal.SIGTERM, previous_term)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (KeyboardInterrupt, EOFError):
        display('已取消，车辆已发送停车指令', sys.stderr)
        sys.exit(1)
    except (RuntimeError, ValueError, IOError) as exc:
        display('错误：' + error_text(exc), sys.stderr)
        sys.exit(1)
