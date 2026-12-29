#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""裁判系统上报（Python3，task_worker 调用；也可单独做连通测试）。

接口（官方"识别上传范例"，参考 桌面/321 referee.py 核对）：
  POST http://<裁判机IP>:8080/api/hello   json {"team": 队名}           赛前自检，不计时
  POST http://<裁判机IP>:8080/api/report  multipart/form-data            结果上报
       team、task、result 必填；sub_id、extra 选填；图片字段名 images（多图重复同一字段名）
  task 8 选 1：crowd sign trash fire plate temperature meter ebike（红绿灯、泊车入位不上传）
  返回码：400 = task 错，403 = 队名不对。

配置：src/competition/config/referee.yaml（host、team）。没配置时只打印不发。
上报在后台线程里发，最多 6 秒超时、连不上重发 1 次；出错只记日志，绝不影响巡航。
每次上报写一行到 <轮次目录>/referee_log.jsonl。

    python3 referee_client.py hello                 现场连通测试（只发自检，不计时）
    python3 referee_client.py test [图片]            连通测试 + 发一条示例车牌结果（会显示到大屏，赛前问裁判能否发）
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parent / 'config' / 'referee.yaml'
TASKS = ('crowd', 'sign', 'trash', 'fire', 'plate', 'temperature', 'meter', 'ebike')


def load_config(path=CONFIG):
    host = team = ''
    try:
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            line = line.split('#', 1)[0].strip()
            if ':' not in line:
                continue
            key, value = line.split(':', 1)
            value = value.strip().strip('"').strip("'")
            if key.strip() == 'host':
                host = value
            elif key.strip() == 'team':
                team = value
    except OSError:
        pass
    return normalize_host(host), team.strip()


def normalize_host(host):
    host = (host or '').strip().rstrip('/')
    if host and not host.startswith('http'):
        host = 'http://' + host
    if host and host.count(':') == 1:
        host += ':8080'
    return host


class Referee(object):
    def __init__(self, host=None, team=None, log_path=None, printer=print):
        if host is None and team is None:
            host, team = load_config()
        self.host, self.team = normalize_host(host), (team or '').strip()
        self.log_path = Path(log_path) if log_path else None
        self.printer = printer
        self.threads = []
        self.lock = threading.Lock()

    @property
    def enabled(self):
        return bool(self.host and self.team)

    def _session(self):
        import requests
        session = requests.Session()
        session.trust_env = False          # 裁判机在局域网，不走系统代理
        return session

    def _log(self, record):
        if not self.log_path:
            return
        record = dict(record, time=time.strftime('%H:%M:%S'))
        with self.lock:
            with open(str(self.log_path), 'a', encoding='utf-8') as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')

    def hello(self, timeout=3):
        if not self.enabled:
            self.printer('[裁判] 未配置裁判机地址或队名（config/referee.yaml），不上报')
            return False
        try:
            with self._session() as session:
                response = session.post(self.host + '/api/hello', json={'team': self.team}, timeout=timeout)
            text = response.text[:200]
            self.printer('[裁判] 自检 %s 队名「%s」-> %s %s' % (self.host, self.team, response.status_code, text))
            self._log({'kind': 'hello', 'status': response.status_code, 'response': text})
            return response.ok
        except Exception as error:  # noqa: BLE001
            self.printer('[裁判] 连不上裁判机 %s：%s' % (self.host, error))
            self._log({'kind': 'hello', 'error': str(error)})
            return False

    def report(self, task, result, images=(), sub_id='', extra=''):
        """后台发一条，立刻返回。images：图片文件路径列表。"""
        if task not in TASKS:
            self.printer('[裁判] task 名字不对：%s' % task)
            return None
        if not self.enabled:
            self.printer('[裁判]（未配置裁判机，不上报）%s %s %s' % (task, sub_id, result))
            return None
        thread = threading.Thread(target=self._send, args=(task, result, list(images or ()), sub_id, extra))
        thread.daemon = True
        thread.start()
        self.threads.append(thread)
        return thread

    def _send(self, task, result, images, sub_id, extra):
        import requests
        data = {'team': self.team, 'task': task, 'result': result, 'sub_id': sub_id, 'extra': extra}
        files = []
        for path in images:
            try:
                files.append(('images', (os.path.basename(str(path)), Path(path).read_bytes(), 'image/jpeg')))
            except OSError as error:
                self.printer('[裁判] 图片读不了 %s：%s' % (path, error))
        started = time.time()
        record = {'kind': 'report', 'task': task, 'sub_id': sub_id, 'result': result, 'images': len(files)}
        try:
            for attempt in range(2):
                try:
                    with self._session() as session:
                        response = session.post(self.host + '/api/report', data=data, files=files or None, timeout=6)
                    break
                except requests.exceptions.ConnectionError as error:
                    if attempt:
                        raise
                    self.printer('[裁判] 连接失败，1 秒后重发 %s：%s' % (task, error))
                    time.sleep(1.0)
            hint = {400: '（task 或字段不对）', 403: '（队名不对）'}.get(response.status_code, '')
            self.printer('[裁判] 已上报 %s %s「%s」%d张图 %.1fs -> %s%s' % (
                task, sub_id, result, len(files), time.time() - started, response.status_code, hint))
            record.update(status=response.status_code, response=response.text[:200])
        except Exception as error:  # noqa: BLE001
            self.printer('[裁判] 上报失败 %s %s：%s' % (task, sub_id, error))
            record.update(error=str(error))
        self._log(record)

    def wait_all(self, timeout=15.0):
        stop = time.time() + timeout
        for thread in list(self.threads):
            thread.join(max(0.0, stop - time.time()))
        left = sum(thread.is_alive() for thread in self.threads)
        if left:
            self.printer('[裁判] 还有 %d 条没发完（超时不等了）' % left)
        return left == 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    referee = Referee()
    if not argv or argv[0] not in ('hello', 'test'):
        print(__doc__)
        return 2
    print('裁判机：%s  队名：%s' % (referee.host or '（未填）', referee.team or '（未填）'))
    ok = referee.hello()
    if ok and argv[0] == 'test':
        referee.report('plate', '1号停车场车牌号为苏A12345', images=argv[1:], sub_id='1号停车位', extra='连通测试')
        referee.wait_all()
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
