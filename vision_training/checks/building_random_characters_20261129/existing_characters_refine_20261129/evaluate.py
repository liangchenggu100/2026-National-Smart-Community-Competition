"""Evaluate crop consensus on prior saved development images."""
import json
from pathlib import Path
import sys
import time

import cv2

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'vision_training'))
import predict

OUT = Path(__file__).resolve().parent
baseline_path = ROOT / 'vision_training/checks/building_random_characters_20261128/existing_characters_refine_20261128/field_evaluation.json'
previous = json.loads(baseline_path.read_text())['rows']
cases = [dict(image=r['image'], truth=r['truth'], old_name=r['result']['building_name'],
              old_fire=r['result']['fire_count'], group=r['group']) for r in previous]
for folder in ('20261128_204924_fxda6ama', '20261128_210706_l23mutih'):
    directory = ROOT / 'vision_training/checks/building_fire' / folder
    old = json.loads((directory / '0001.json').read_text())
    review = json.loads((directory / 'review.json').read_text())
    source = next(directory.glob('source_dalou*.png'))
    cases.append(dict(image=str(source), truth=review['expected_name'],
                      old_name=old['building_name'], old_fire=old['fire_count'], group='recent_single_image'))
model, meta, path = predict.load_model('building_fire', OUT / 'candidate_bundle.json')
for _ in range(2):
    predict.infer(model, meta, cv2.imread(cases[0]['image']))
rows = []
for i, case in enumerate(cases, 1):
    frame = cv2.imread(case['image'])
    started = time.monotonic()
    result = predict.infer(model, meta, frame)
    rows.append(dict(case, result=result, elapsed_s=time.monotonic() - started))
    if result['building_name'] != case['old_name']:
        print(case['truth'], case['old_name'], '->', result['building_name'], flush=True)
        cv2.imwrite(str(OUT / (Path(case['image']).stem + '_result.png')), predict.annotate(frame, result))
    if i % 20 == 0:
        print('Compared', i, '/', len(cases), flush=True)
summary = dict(total=len(rows), old_correct=sum(r['old_name'] == r['truth'] for r in rows),
               new_correct=sum(r['result']['building_name'] == r['truth'] for r in rows),
               regressions=sum(r['old_name'] == r['truth'] and r['result']['building_name'] != r['truth'] for r in rows),
               fire_counts_unchanged=sum(r['old_fire'] == r['result']['fire_count'] for r in rows),
               character_model=meta['name_reader'][1]['character_model'],
               character_count=len(meta['name_reader'][0]['glyph_reader'][0]['characters']))
(OUT / 'field_evaluation.json').write_text(json.dumps(dict(
    scope='Saved development images; includes samples used in prior diagnosis, not independent field accuracy',
    summary=summary, rows=rows), ensure_ascii=False, indent=2) + '\n')
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
