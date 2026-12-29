# -*- coding: utf-8 -*-
"""巡航中的真实识别（python2，巡航进程内）：到识别点停稳后连拍3张新帧，写任务交给后台 python3
task_worker.py，车不等结果继续走；红绿灯在原地等绿灯；building_D 在原地等热像结果。

接口与 task_worker 的约定见 codex_prompt_20261123.txt 任务1：
  run_dir/jobs/<id>.json = {id, tag, images[3], captured_at, pose, blocking}
  worker 写 run_dir/worker_ready；巡航结束写 run_dir/jobs/END；worker 写 summary.txt 后退出。
"""
from __future__ import division, print_function, unicode_literals

from mission_io import display, error_text

import io
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE = os.path.dirname(HERE)
RUN_ROOT = os.environ.get('COMPETITION_RUN_DIR') or os.path.join(PACKAGE, 'runs')
WORKER = os.path.join(HERE, 'task_worker.py')
LIGHTS = os.path.join(PACKAGE, 'config', 'lights.yaml')
FRAMES_PER_TASK = 3
FRAMES_FOR_SIGN = 5                     # 选路依据，多拍两帧
FRAMES_FOR_STREET = 5                   # 街区人偶+违停：低置信车辆逐帧跳变，5帧表决（11-23 现场B3）
FRAMES_FOR_TRASH = 5                    # 垃圾桶：贴纸逐帧读数不稳，5帧合并判（11-26）
FRAMES_FOR_PLATE = 5                    # 车牌：完整读数优先；低置信度/部分候选也参与频次选择
FRAMES_FOR_METER = 5                    # 温湿度表盘要≥2帧一致才输出；11-24 采样3帧时有3组只有1帧配准成功
POPUP_SECONDS = 4.0                     # 每张结果图弹窗显示秒数（用户11-23要求4s）；0 = 不弹窗
VIEWER = os.path.join(HERE, 'result_view.py')
def _thermal_enabled():
    try:
        with io.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config', 'thermal.yaml'),
                     encoding='utf-8') as stream:
            for line in stream:
                line = line.split('#', 1)[0].strip()
                if line.startswith('enabled:'):
                    return line.split(':', 1)[1].strip().lower() not in ('false', 'no', 'off', '0')
    except (IOError, OSError):
        pass
    return True


# 红外暂不接入（config/thermal.yaml enabled:false）时 D 楼不原地等热像
# Tiny-1B 开流约5.6s才出有效温度帧（11-25实测），加识别/子进程余量；原地等结果的最长秒数
BLOCKING_TAGS = {'building_D': 11.0} if _thermal_enabled() else {}
ROUND_LIMIT = 300.0
SKIP_PHOTOS_AFTER = 280.0               # 超过后跳过剩余拍照点，直接开往终点
LIGHT_TIMEOUT = 13.0   # 11-29 用户：最多等13s（规则时序红10s/绿15s/黄3s：最坏黄+红13s后转绿），超时放行
# 国赛有两处红绿灯。11-23 训练场只有一套灯（放在第1处），先停用第2处的等灯：
# 第2处只停1秒、不判灯。场地两处都摆灯后，改回 ('traffic_light_1', 'traffic_light_2')。
# 11-27：两处灯箱均已重新标定（灯箱亮格离线回放各红/黄/绿3/3），两处都判灯
ENABLED_LIGHTS = ('traffic_light_1', 'traffic_light_2')
STREET_RESULT_TAGS = frozenset('street_%s_%d' % (street, point)
                              for street in 'AB' for point in range(1, 4))


class Speech(object):
    """红绿灯提示用；识别结果的播报由 worker 负责。"""

    def __init__(self, mute=False):
        self.mute = mute
        self.process = None

    def say(self, text, urgent=False):
        display('    播报：' + text)
        if self.mute:
            return
        if self.process is not None and self.process.poll() is None:
            if not urgent:
                return
            self.process.terminate()
        try:
            self.process = subprocess.Popen(['espeak', '-v', 'zh', text.encode('utf-8') if sys.version_info[0] == 2 else text],
                                            stdout=open(os.devnull, 'w'), stderr=subprocess.STDOUT)
        except OSError:
            self.process = None


class Recognizer(object):
    def __init__(self, route, camera='/dev/video0', mute=False, started_at=None,
                 camera_factory=None, worker=WORKER, light_tags=None):
        import mission_io
        self.io = mission_io
        self.started_at = time.time() if started_at is None else started_at
        self.store = mission_io.RunStore.create(RUN_ROOT, route, self.started_at)
        self.speech = Speech(mute)
        self.mute = mute
        self.sequence = 0
        self.frame_sequence = 0
        self.skipped = []
        self.lights = self._load_lights(ENABLED_LIGHTS if light_tags is None else light_tags)
        try:
            import sign_check
            self.sign = sign_check.SignChecker()
        except Exception as error:
            self.sign = None
            display('    注意：指示牌识别不可用（%s）' % error_text(error))
        if camera_factory is None:
            from mission_camera import LatestCamera
            camera_factory = LatestCamera
        self.camera = camera_factory(camera)
        self.sign_found = None          # 逻辑点4的禁行牌判断：True 有牌 / False 无牌 / None 未判
        self.route = 1                  # 当前路线（omni_run 选路/强制路线2时改写），用于选该路线的灯框
        self.viewer = None
        if POPUP_SECONDS > 0 and os.environ.get('DISPLAY') and os.path.isfile(VIEWER):
            try:
                self.viewer = subprocess.Popen(['python3', '-B', VIEWER, self.store.directory, '--popup', str(POPUP_SECONDS)],
                                               stdout=open(os.devnull, 'w'), stderr=subprocess.STDOUT)
            except OSError:
                self.viewer = None
        self.worker = None
        self.worker_log = None
        if worker and os.path.isfile(worker):
            self.worker_log = open(self.store.path('worker.log'), 'ab')
            command = ['python3', '-B', worker, self.store.directory] + (['--mute'] if mute else [])
            self.worker = subprocess.Popen(command, stdout=self.worker_log, stderr=subprocess.STDOUT)
        else:
            display('    注意：没有 %s，本轮只拍照存任务、不识别（结果目录 %s）' % (worker, self.store.directory))
        self.store.event('recognizer_started', worker=bool(self.worker), lights=sorted(self.lights))

    # ---------- 准备 ----------
    def _load_lights(self, tags):
        try:
            from mission_lights import load_lights
            lights = load_lights(LIGHTS, list(tags))
            # load_lights 返回配置里全部灯；只保留启用的（11-23 实车：停用的第2处仍等了35s）
            lights = dict((tag, lights[tag]) for tag in tags if tag in lights)
            display('    红绿灯已标定：%s' % ', '.join(sorted(lights)))
            return lights
        except Exception as error:  # 未标定时不判灯，只占位等待
            display('    注意：红绿灯未标定（%s），灯前只停 1 秒不判灯' % error_text(error))
            return {}

    def wait_ready(self, timeout=180.0):
        if self.worker is None:
            return True
        display('    等待识别进程加载模型（最多 %.0fs）...' % timeout)
        deadline = time.time() + timeout
        ready = self.store.path('worker_ready')
        while time.time() < deadline:
            if os.path.exists(ready):
                display('    识别进程已就绪')
                return True
            if self.worker.poll() is not None:
                raise RuntimeError('识别进程启动失败，见 %s' % self.store.path('worker.log'))
            time.sleep(0.5)
        raise RuntimeError('识别进程 %.0fs 内未就绪，见 %s' % (timeout, self.store.path('worker.log')))

    def elapsed(self):
        return time.time() - self.started_at

    def over_time(self):
        return self.elapsed() > SKIP_PHOTOS_AFTER

    # ---------- 停点动作 ----------
    def report_new(self):
        """打印逐项结果；街区六点人数/违停合计留到整轮汇总后再输出。"""
        if self.worker is None:
            return
        try:
            jobs = self.io.read_json(self.store.results_path).get('jobs', {})
        except Exception:
            return
        reported = getattr(self, '_reported', set())
        self._reported = reported
        for job_id in sorted(jobs):
            job = jobs[job_id]
            if job_id in reported or job.get('status') in (None, 'pending'):
                continue
            reported.add(job_id)
            tag = job.get('tag')
            if tag == 'sign' or (tag or '').startswith('traffic_light'):
                continue            # 禁行牌、红绿灯由巡航当场输出
            # 11-26 只输出国赛播报句式（worker 算好的 broadcast）：街区在该街区三个点都完成时输出，
            # 停车区在第2部分完成时输出合计；没识别出的只给一行括号提示，不当作播报
            lines = job.get('broadcast')
            if lines is None:          # 旧版 worker 没有 broadcast 字段
                lines = [] if tag in STREET_RESULT_TAGS else [job.get('sentence')] if job.get('sentence') not in (None, '未识别') else []
            for line in lines:
                display('    >>> 播报 %s' % line)
            if not lines and tag not in STREET_RESULT_TAGS and tag != 'bike_area_1':
                display('    （%s：未识别）' % (tag or job_id))

    def act(self, driver, task, record):
        """返回与 driver.hold 相同格式的结果字典。"""
        self.report_new()
        started = time.time()
        if task.startswith('traffic_light'):
            return self._light(driver, task, record, started)
        if self.over_time():
            self.skipped.append(task)
            self.store.event('task_skipped', tag=task, elapsed_s=round(self.elapsed(), 1))
            return {'ok': True, 'skipped': True, 'elapsed': 0.0}
        images = self._capture(task, started)
        if task == 'sign':
            self._sign_now(images)
        self.sequence += 1
        job_id = '%03d_%s' % (self.sequence, task)
        blocking = task in BLOCKING_TAGS
        job = {'id': job_id, 'tag': task, 'images': images, 'captured_at': started,
               'pose': [round(v, 4) for v in driver.pose() or ()], 'blocking': blocking}
        if task == 'sign' and getattr(self, 'sign_record', None):
            job['local_decision'] = self.sign_record   # 巡航已判定并播报；worker 直接采用，不要重复播报
        self.store.job_result(job_id, dict(job, status='pending'))
        self.io.atomic_json(self.store.path('jobs', job_id + '.json'), job)
        self.store.event('job_queued', job_id=job_id, tag=task, images=images, blocking=blocking)
        # 停稳重定位需要 ≥0.8s；拍照已占用的时间计入
        hold = max(0.8, (BLOCKING_TAGS.get(task, 0.0) if blocking else 0.0) - (time.time() - started))
        result = driver.hold(hold, record=record) if not blocking else self._wait_result(driver, job_id, record, task)
        result.update(job_id=job_id, images=images, elapsed=round(time.time() - started, 2))
        return result

    def _capture(self, task, started):
        images = []
        count = (FRAMES_FOR_SIGN if task == 'sign' else FRAMES_FOR_METER if task == 'meter' else
                 FRAMES_FOR_PLATE if task.startswith('plate_') else
                 FRAMES_FOR_TRASH if task == 'trash' else
                 FRAMES_FOR_STREET if task.startswith('street_') else FRAMES_PER_TASK)
        for index in range(count):
            frame, meta = self.camera.after(started, timeout=1.5, sequence=self.frame_sequence)
            self.frame_sequence = meta['sequence']
            images.append(self.store.save_frame('%03d_%s_%d' % (self.sequence + 1, task, index), frame))
        return images

    def _sign_now(self, images):
        """禁行牌在巡航进程内当场识别（约0.2s）：终端立即输出，结果图存 annotated/。"""
        if self.sign is None:
            return
        import cv2
        import sign_check
        frames = [cv2.imread(self.store.path(path)) for path in images]
        found, results, best = self.sign.decide(frames)
        self.sign_found = found
        hits = sum(r['state'] == 'present' for r in results)
        votes = '%d/%d帧' % (hits, len(results))
        marked = sign_check.annotate(frames[best], results[best], found, votes)
        name = '%03d_sign_result' % (self.sequence + 1)
        if found:
            # 识别到：终端输出 + 播报 + 结果图弹窗
            image = self.store.save_frame(name, marked, annotated=True)
            display('    >>> 禁行指示牌：%s（%s）' % (sign_check.SENTENCE, votes))
            self.speech.say(sign_check.SENTENCE, urgent=True)
        else:
            # 未识别到（用户11-23要求）：不播报、终端不输出、不弹窗；结果图只留档
            folder = self.store.path('annotated_frames')
            if not os.path.isdir(folder):
                os.makedirs(folder)
            image = os.path.join('annotated_frames', name + '.jpg')
            cv2.imwrite(self.store.path(image), marked)
        self.sign_record = dict(found=found, votes=votes, image=image,
                                sentence=sign_check.SENTENCE if found else None)
        self.store.event('sign_local', found=found, votes=votes, image=image,
                         frames=[dict(state=r['state'], method=r.get('method'), bbox=r.get('bbox')) for r in results])

    def _wait_result(self, driver, job_id, record, task):
        limit = BLOCKING_TAGS[task]
        started = time.time()
        result = driver.hold(0.8, record=record)
        while result['ok'] and time.time() - started < limit:
            state = self.io.read_json(self.store.results_path)['jobs'].get(job_id, {})
            if state.get('status') not in (None, 'pending'):
                display('    %s：%s' % (task, state.get('sentence') or state.get('status')))
                break
            more = driver.hold(0.3, record=record)
            if not more['ok']:
                return more
        else:
            if result['ok']:
                display('    %s：%.0fs 内无结果，继续行驶' % (task, limit))
        return result

    def _light(self, driver, task, record, started):
        if task not in self.lights:
            if task not in ENABLED_LIGHTS:
                display('    %s：已停用等灯，只停1秒' % task)
            return driver.hold(1.0, record=record)
        from mission_lights import wait_green
        driver.stop()

        def check():
            problem = driver.health()
            if problem:
                raise RuntimeError('等灯时' + problem)
        display('    >>> %s：开始判灯（路线%d；单帧绿灯立即放行，最多%.0fs）' % (task, self.route, LIGHT_TIMEOUT))
        from mission_lights import light_config
        config = light_config(self.lights[task], self.route)
        released = wait_green(task, config, self.camera, self.store, self.speech, check,
                              timeout=LIGHT_TIMEOUT, say=display)
        display('    >>> %s：%s，等待 %.1fs  结果图 annotated/%s_decision.jpg' % (
            task, '单帧绿灯放行' if released else '等灯超时放行', time.time() - started, task))
        result = driver.hold(0.8, record=record)   # 起步前再重定位一次
        result.update(light_released=released)
        return result

    # ---------- 结束 ----------
    def finish(self):
        self.io.atomic_json(self.store.path('jobs', 'END'), {'at': time.time(), 'skipped': self.skipped})
        try:
            self.camera.close()
        except Exception:
            pass
        summary = self.store.path('summary.txt')
        if self.worker is not None:
            remaining = max(5.0, ROUND_LIMIT - self.elapsed() - 3.0)
            display('等待识别结果汇总（最多 %.0fs，本轮已用 %.1fs）...' % (remaining, self.elapsed()))
            deadline = time.time() + remaining
            while time.time() < deadline and self.worker.poll() is None and not os.path.exists(summary):
                self.report_new()
                time.sleep(0.5)
            self.report_new()
            if not os.path.exists(summary):
                display('识别汇总未在时限内完成；已完成部分见 %s' % self.store.results_path)
        if os.path.exists(summary):
            with io.open(summary, encoding='utf-8') as stream:
                text = stream.read().strip()
            display('=' * 18 + ' 国赛结果输出 ' + '=' * 18)
            display(text)
            display('=' * 50)
        if self.skipped:
            display('超过 %.0fs 跳过的拍照点：%s' % (SKIP_PHOTOS_AFTER, ', '.join(self.skipped)))
        display('本轮识别结果目录：%s' % self.store.directory)
        self.store.update(status='finished', finished_at=time.time(), skipped=self.skipped)
        return self.store.directory

    def abort(self):
        try:
            self.io.atomic_json(self.store.path('jobs', 'END'), {'at': time.time(), 'aborted': True})
            self.camera.close()
        except Exception:
            pass
