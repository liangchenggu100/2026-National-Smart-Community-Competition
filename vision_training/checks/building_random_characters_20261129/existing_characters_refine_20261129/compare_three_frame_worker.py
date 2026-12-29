#!/usr/bin/env python3
"""Compare default v4 and candidate v5 on saved three-frame mission jobs."""
import json
from pathlib import Path
import statistics
import sys
import time

import cv2

ROOT = Path(__file__).resolve().parents[4]
CHECK = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'vision_training'))
sys.path.insert(0, str(ROOT / 'src/competition/scripts'))
import predict
from task_worker import TaskWorker

RUN = ROOT / 'src/competition/runs/20261127_182500'
TRUTH = {'building_A': '诗雨大厦', 'building_B': '长风大厦', 'building_C': '望舒大厦'}
MODELS = {
    'previous_default_v4': (ROOT / 'vision_training/previous_latest_building_fire_reader_20261129_before_prefix_v5.json', None),
    'candidate_v5_ocr_timeout_060': (CHECK / 'candidate_bundle.json', .60),
    'candidate_v5_ocr_timeout_030': (CHECK / 'candidate_bundle.json', .30),
}


def load_frames(tag):
    job_path = next((RUN / 'jobs').glob('*_' + tag + '.json'))
    job = json.loads(job_path.read_text())
    paths = job['images']
    if len(paths) != 3:
        raise ValueError('%s expected 3 mission frames, got %d' % (tag, len(paths)))
    frames = []
    for relative in paths:
        frame = cv2.imread(str(RUN / relative), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError('Could not read ' + relative)
        frames.append((relative, frame))
    return frames


def make_worker(bundle, label, ocr_timeout=None):
    worker = TaskWorker.__new__(TaskWorker)
    worker.run_dir = Path('/tmp/building_3frame_' + label)
    worker.models = {'building_fire': predict.load_model('building_fire', bundle)}
    if ocr_timeout is not None:
        reader_metadata = worker.models['building_fire'][1]['name_reader'][1]
        reader_metadata['ocr_refinement']['timeout_s'] = ocr_timeout
    worker.model_errors = {}
    worker.staged_images = {}
    worker._warm_models_with_frame()
    if worker.model_errors:
        raise RuntimeError(str(worker.model_errors))
    return worker


rows = []
for model_name, (bundle, ocr_timeout) in MODELS.items():
    worker = make_worker(bundle, model_name, ocr_timeout)
    for tag, truth in TRUTH.items():
        frames = load_frames(tag)
        samples = []
        final = None
        for repetition in range(4):
            started = time.monotonic()
            final = worker._building(tag, frames, tag + '_' + model_name)
            samples.append(time.monotonic() - started)
        data = final['data']
        frame_rows = data['frame_results']
        rows.append({
            'model': model_name,
            'model_path': data['name_model'],
            'tag': tag,
            'truth': truth,
            'output': data.get('building_name'),
            'correct': data.get('building_name') == truth,
            'fire_count': data.get('fire_count'),
            'frame_count_processed': len(frame_rows),
            'frame_names': [r.get('building_name') for r in frame_rows],
            'frame_fire_counts': [r.get('fire_count') for r in frame_rows],
            'frame_elapsed_s': [round(r.get('elapsed_s', 0.), 4) for r in frame_rows],
            'frame_name_elapsed_s': [round((r.get('name_reading') or {}).get('elapsed_s', 0.), 4)
                                     for r in frame_rows],
            'frame_ocr_elapsed_s': [round(((r.get('name_reading') or {}).get('ocr_refinement') or {}).get('elapsed_s', 0.), 4)
                                    for r in frame_rows],
            'frame_fire_counts_consistent': len({r.get('fire_count') for r in frame_rows}) <= 1,
            'vote_rule': data.get('vote_rule'),
            'elapsed_samples_s': [round(x, 4) for x in samples],
            'elapsed_median_s': round(statistics.median(samples), 4),
            'elapsed_max_s': round(max(samples), 4),
        })
        print(model_name, tag, data.get('building_name'),
              'truth=', truth, 'processed=', len(frame_rows),
              'times=', ','.join('%.3f' % x for x in samples), flush=True)

summary = {}
for model_name in MODELS:
    group = [row for row in rows if row['model'] == model_name]
    summary[model_name] = {
        'correct': sum(row['correct'] for row in group),
        'total': len(group),
        'tasks_with_consistent_fire_counts': sum(row['frame_fire_counts_consistent'] for row in group),
        'median_task_s': round(statistics.median(row['elapsed_median_s'] for row in group), 4),
        'max_task_s': round(max(row['elapsed_max_s'] for row in group), 4),
    }

output = {
    'scope': 'Offline replay of the three saved mission frames per building from 20261127_182500; no new field accuracy',
    'repetitions_per_task': 4,
    'truth_source': 'previously confirmed saved-image review; truth not passed into inference',
    'summary': summary,
    'rows': rows,
}
(CHECK / 'three_frame_worker_comparison.json').write_text(
    json.dumps(output, ensure_ascii=False, indent=2) + '\n')
print('SUMMARY', json.dumps(summary, ensure_ascii=False), flush=True)
