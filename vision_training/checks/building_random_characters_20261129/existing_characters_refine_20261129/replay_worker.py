"""Deprecated diagnostic; full capture folders mix several physical nameplates.

Those folders do not represent one multi-frame recognition task. Use
compare_three_frame_worker.py, which replays each saved mission job's actual
three frames and stops under the same two-agreeing-frames rule as task_worker.
"""
raise SystemExit('已废弃：采集文件夹跨越多个楼名，不能作为一个多帧任务；请运行 compare_three_frame_worker.py')
import json
from pathlib import Path
import sys
import time

import cv2

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'vision_training'))
sys.path.insert(0, str(ROOT / 'src/competition/scripts'))
import predict
from task_worker import TaskWorker

OUT = Path(__file__).resolve().parent
worker = TaskWorker.__new__(TaskWorker)
worker.run_dir = OUT / 'worker_replay'
for folder in ('annotated', 'annotated_frames'):
    (worker.run_dir / folder).mkdir(parents=True, exist_ok=True)
worker.models = {'building_fire': predict.load_model('building_fire', OUT / 'candidate_bundle.json')}
worker.model_errors = {}
worker.staged_images = {}
worker._warm_models_with_frame()
cases = [
    ('building_A', '嘉禾大厦', ROOT / 'src/competition/datasets/04_楼宇火灾/A楼/20261120_122916_0wm29_z9/images'),
    ('building_B', '星河大厦', ROOT / 'src/competition/datasets/04_楼宇火灾/A楼/20261120_133529_ryr9ccce/images'),
]
rows = []
for tag, truth, directory in cases:
    paths = sorted(directory.glob('*.png'))
    frames = [(str(path), cv2.imread(str(path))) for path in paths]
    started = time.monotonic()
    result = worker._building(tag, frames, tag + '_glyph_refine')
    worker._publish_result_image(tag + '_glyph_refine', tag, result, frames)
    rows.append(dict(tag=tag, truth=truth, source_frames=[p.name for p in paths],
                     sentence=result['sentence'], correct=result['data']['building_name'] == truth,
                     elapsed_s=time.monotonic() - started, result=result))
    print(tag, result['sentence'], 'correct=', rows[-1]['correct'],
          'elapsed=', round(rows[-1]['elapsed_s'], 3), flush=True)
OUT.joinpath('worker_replay_results.json').write_text(json.dumps(dict(
    scope='Saved same-session multi-frame development replay; not new field accuracy',
    model_errors=worker.model_errors, rows=rows), ensure_ascii=False, indent=2) + '\n')
