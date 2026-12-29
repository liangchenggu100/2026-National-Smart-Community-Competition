# -*- coding: utf-8 -*-
"""全轮共用一条播报队列；子进程有时限，文字不经过 shell。Python 2/3。"""
from __future__ import division, unicode_literals

import itertools
import os
import subprocess
import threading
import time

from mission_io import error_text

try:
    import Queue as queue
except ImportError:
    import queue


class SpeechQueue(object):
    def __init__(self, store, mute=False):
        self.store, self.mute = store, mute
        self.queue = queue.PriorityQueue()
        self.counter = itertools.count()
        self.closed = threading.Event()
        self.processes = []
        self.process_lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, name='mission_speech')
        self.thread.daemon = True
        self.thread.start()

    def say(self, text, urgent=False):
        if text:
            self.queue.put((0 if urgent else 1, next(self.counter), text))

    def _run(self):
        while not self.closed.is_set():
            try:
                _, _, text = self.queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._speak(text)
            except Exception as exc:
                self.store.event('speech_failed', text=text, reason=error_text(exc))
            finally:
                self.queue.task_done()

    def _speak(self, text):
        if self.mute:
            self.store.event('speech_muted', text=text)
            return
        self.store.event('speech_started', text=text)
        source = player = None
        try:
            with open(os.devnull, 'wb') as silent:
                with self.process_lock:
                    source = subprocess.Popen(
                        ['timeout', '15s', 'espeak', '-v', 'zh', '-s', '170', '--stdout', '--stdin'],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=silent)
                    player = subprocess.Popen(['timeout', '15s', 'aplay', '-q'],
                                              stdin=source.stdout, stdout=silent, stderr=silent)
                    self.processes = [source, player]
                    if self.closed.is_set():
                        source.terminate()
                        player.terminate()
                source.stdout.close()
                source.stdin.write(text.encode('utf-8'))
                source.stdin.close()
                player.wait()
                source.wait()
                if source.returncode or player.returncode:
                    raise RuntimeError('espeak/aplay 返回 %s/%s' % (source.returncode, player.returncode))
            self.store.event('speech_finished', text=text)
        finally:
            for process in (source, player):
                if process is not None and process.poll() is None:
                    process.terminate()
                    process.wait()
            with self.process_lock:
                self.processes = []

    def flush(self, deadline):
        while self.queue.unfinished_tasks and time.time() < deadline:
            time.sleep(0.05)
        return not self.queue.unfinished_tasks

    def close(self):
        self.closed.set()
        with self.process_lock:
            for process in self.processes:
                if process.poll() is None:
                    process.terminate()
        self.thread.join(1.0)
