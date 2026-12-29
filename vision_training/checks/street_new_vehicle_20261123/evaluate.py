#!/usr/bin/env python3
"""Development replay of the new street candidate; does not publish an index."""
from collections import Counter
import json
from pathlib import Path
import sys
import time

WORKSPACE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(WORKSPACE / 'vision_training'))
import detector as D
import predict as P
import cv2
import numpy as np


def matches(expected, predicted):
    used, matched = set(), 0
    for obj in expected:
        candidates = [(D.iou(obj['bbox'], p['bbox']), i)
                      for i, p in enumerate(predicted)
                      if i not in used and p['label'] == obj['label']]
        if candidates:
            overlap, index = max(candidates)
            if overlap >= .5:
                used.add(index)
                matched += 1
    return matched


def summarize(rows):
    return dict(images=len(rows), count_correct=sum(r['expected'] == r['predicted'] for r in rows),
                all_boxes_correct=sum(r['expected'] == r['matched'] == r['predicted'] for r in rows),
                expected_boxes=sum(r['expected'] for r in rows), matched_boxes=sum(r['matched'] for r in rows),
                missed_boxes=sum(r['expected']-r['matched'] for r in rows),
                extra_boxes=sum(r['predicted']-r['matched'] for r in rows),
                empty_images=sum(r['expected'] == 0 for r in rows),
                empty_false_alarms=sum(r['expected'] == 0 and r['predicted'] > 0 for r in rows))


def main():
    root = Path(__file__).resolve().parent
    directory = Path(sys.argv[1])
    model, meta, _ = P.load_model('bike_presence', directory)
    data = D.load_data(WORKSPACE / 'vision_training/annotations/street_new_vehicle_20261123/combined.json')
    new_data = json.loads((WORKSPACE / 'vision_training/annotations/street_new_vehicle_20261123/new_60.json').read_text())
    new_hashes = {item['sha256'] for item in new_data['images']}
    raw, times = [], []
    for index, item in enumerate(data['images']):
        frame = cv2.imread(item['image'])
        start = time.monotonic()
        detections = D.detect(model, frame, data['labels'], meta['image_size'], .05)
        times.append(time.monotonic()-start)
        group = 'new_60' if item['sha256'] in new_hashes else (
            'old_36' if item['source_group'].startswith('20261121') else 'old_42')
        raw.append(dict(image=item['image'], group=group, point=item.get('point'),
                        expected_objects=item['objects'], detections=detections))
        if (index+1) % 30 == 0:
            print('candidate replay %d/%d' % (index+1, len(data['images'])), flush=True)
    reports = {}
    for threshold in (.15, .25, .35, .40, .50, .60):
        rows = []
        for item in raw:
            predictions = [obj for obj in item['detections'] if obj['confidence'] >= threshold]
            predictions = P.street_counting_objects(predictions, np.zeros((480, 640, 3), np.uint8),
                                                    meta.get('street_counting'))
            rows.append(dict(image=item['image'], group=item['group'], point=item['point'],
                             expected=len(item['expected_objects']), predicted=len(predictions),
                             matched=matches(item['expected_objects'], predictions), detections=predictions))
        groups = {group: summarize([row for row in rows if row['group'] == group])
                  for group in ('old_36', 'old_42', 'new_60')}
        groups['old_78'] = summarize([row for row in rows if row['group'] != 'new_60'])
        groups['all_138'] = summarize(rows)
        reports[str(threshold)] = dict(groups=groups, rows=rows)
        print(threshold, json.dumps(groups, ensure_ascii=False), flush=True)
    selected = reports[str(meta['confidence'])]
    for point in ('A1', 'A2', 'A3', 'B1', 'B2', 'B3'):
        rows = [row for row in selected['rows'] if row['group'] == 'new_60' and row['point'] == point]
        tiles = []
        for index, row in enumerate(rows):
            frame = cv2.imread(row['image'])
            result = dict(task='bike_presence', detections=row['detections'],
                          vehicle_count=row['predicted'], counts={'non_motor_vehicle': row['predicted']})
            view = P.annotate(frame, result)
            cv2.putText(view, '%s %02d expected=%d' % (point, index+1, row['expected']),
                        (8, 52), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 255), 2)
            tiles.append(cv2.resize(view, (360, 270)))
        sheet = np.vstack([np.hstack(tiles[k:k+2]) for k in range(0, len(tiles), 2)])
        cv2.imwrite(str(root / (point+'_candidate_review.jpg')), sheet)
    D.write_json(root/'candidate_evaluation.json',
                 dict(model=str(directory), independent_test=False,
                      scope='development training replay, all images used for fitting',
                      confidence=meta['confidence'], street_counting=meta.get('street_counting'), reports=reports,
                      inference_s=dict(median=float(np.median(times[1:])), maximum=max(times[1:]))))


if __name__ == '__main__':
    main()
