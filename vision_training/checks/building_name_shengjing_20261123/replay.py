#!/usr/bin/env python3
"""Cache unchanged detectors, compare only the replacement building-name reader."""
import json
from pathlib import Path
import sys
import time

WS = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WS/'vision_training'))
import building_name as B
import detector as D
import predict as P
import cv2

HERE = Path(__file__).resolve().parent


def summary(rows, key):
    result = {}
    for group in sorted({r['group'] for r in rows}):
        part = [r for r in rows if r['group'] == group]
        known_fires = [r for r in part if r['expected_fire'] is not None]
        result[group] = dict(images=len(part),
            names_correct=sum(r[key]['building_name'] == r['expected_name'] for r in part),
            wrong_accepted_names=sum(r[key]['building_name'] is not None and r[key]['building_name'] != r['expected_name'] for r in part),
            fire_correct=sum(r[key]['fire_count'] == r['expected_fire'] for r in known_fires),
            fire_known=len(known_fires),
            both_correct=sum(r[key]['building_name'] == r['expected_name'] and r[key]['fire_count'] == r['expected_fire'] for r in known_fires))
    return result


def baseline():
    combined = json.loads((WS/'vision_training/annotations/building_fire_live_20261122/annotations.json').read_text())['images']
    historical = json.loads((WS/'vision_training/annotations/building_name_live_20261120/annotations.json').read_text())['images']
    new = json.loads((WS/'vision_training/annotations/building_name_live_20261123/new_review.json').read_text())['images']
    datasets = [('old76', combined[:76]), ('field24', combined[76:]),
                ('historical12', historical), ('new2', new)]
    negative = []
    root = WS/'src/competition/datasets'
    for prefix in ('01_', '03_', '07_', '08_'):
        files = sorted(p for directory in root.glob(prefix+'*')
                       for p in directory.glob('**/images/*.png'))[:40]
        negative.extend(dict(image=str(p), building_name=None) for p in files)
    datasets.append(('negative150', negative[:150]))
    model, meta, directory = P.load_model('building_fire', HERE/'before_bundle.json')
    rows = []
    start = time.monotonic()
    for group, items in datasets:
        for index, item in enumerate(items):
            frame = cv2.imread(item['image'])
            if frame is None:
                raise ValueError(item['image'])
            result = P.infer(model, meta, frame)
            rows.append(dict(group=group, image=item['image'], sha256=D.sha(item['image']),
                             expected_name=item['building_name'], expected_fire=item.get('fire_count'), before=result))
            if (index+1) % 30 == 0:
                print(group, index+1, len(items), round(time.monotonic()-start, 1), flush=True)
        print(group, summary([r for r in rows if r['group'] == group], 'before'), flush=True)
        D.write_json(HERE/'baseline.json', dict(bundle=str(HERE/'before_bundle.json'),
                                               groups=summary(rows, 'before'), rows=rows))


def candidate(directory):
    report = json.loads((HERE/'baseline.json').read_text())
    bundle = json.loads((HERE/'before_bundle.json').read_text())
    reader, metadata = B.load_reader(directory)
    metadata.update(minimum_score=bundle['minimum_name_score'], crop_agreement_minimum=bundle['crop_agreement_minimum'])
    rows = report['rows']
    for row in rows:
        previous = row['before']
        current = dict(previous)
        box = previous['nameplate_bbox']
        if box is not None:
            reading = B.read_name(reader, metadata, cv2.imread(row['image']), box)
            current.update(name_reading=reading, building_name=reading['name'],
                           status='recognized' if reading['name'] else 'name_unavailable',
                           name_model_directory=str(directory))
        row['after'] = current
    before, after = summary(rows, 'before'), summary(rows, 'after')
    changed_wrong = [r['image'] for r in rows if r['expected_name'] is not None and
                     r['after']['building_name'] not in (None, r['expected_name']) and
                     r['before']['building_name'] in (None, r['expected_name'])]
    result = dict(candidate=str(directory), before=before, after=after,
                  scope='only name reader changed; same cached detection boxes, counts and thresholds; old and new correction images are development data',
                  newly_wrong_accepted=changed_wrong, rows=rows)
    D.write_json(HERE/'comparison.json', result)
    print('before', json.dumps(before, ensure_ascii=False), flush=True)
    print('after', json.dumps(after, ensure_ascii=False), flush=True)
    print('new wrong accepted', changed_wrong, flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'baseline':
        baseline()
    else:
        candidate(Path(sys.argv[1]).resolve())
