"""Exercise building recognition/output only; never start the worker protocol."""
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
worker.run_dir = OUT / 'refined_worker_replay'
for directory in ('annotated', 'annotated_frames'):
    (worker.run_dir / directory).mkdir(parents=True, exist_ok=True)
worker.models = {'building_fire': predict.load_model('building_fire', OUT / 'refined_candidate_bundle.json')}
worker.model_errors = {}
worker.staged_images = {}
worker._warm_models_with_frame()
rows = []
for tag, pattern, truth, fires in [
    ('building_A', 'src/competition/runs/20261127_182500/raw/006_building_A_*.jpg', '诗雨大厦', 2),
    ('building_C', 'src/competition/runs/20261127_182500/raw/008_building_C_*.jpg', '望舒大厦', 2),
    ('building_B', 'vision_training/checks/building_fire/20261128_201431_19zqol4l/source_dalou.png', '青禾大厦', 2),
]:
    images = sorted(ROOT.glob(pattern))
    frames = [(str(path), cv2.imread(str(path))) for path in images]
    if len(frames) == 1:
        frames *= 2  # same image twice only verifies plumbing, not temporal accuracy
    started = time.monotonic()
    result = worker._building(tag, frames, tag + '_ocr_refined')
    worker._publish_result_image(tag + '_ocr_refined', tag, result, frames)
    elapsed = time.monotonic() - started
    record = dict(tag=tag, truth=truth, expected_fire_count=fires,
                  repeated_frame_for_interface_check=len(images) == 1,
                  elapsed_s=elapsed, result=result)
    rows.append(record)
    print(tag, result['sentence'], round(elapsed, 3), 'seconds', flush=True)
(OUT / 'refined_worker_replay_results.json').write_text(json.dumps(dict(
    scope='Offline recognition and one final Chinese result image per task; no speech/upload/camera/movement',
    model_errors=worker.model_errors, rows=rows), ensure_ascii=False, indent=2) + '\n')
