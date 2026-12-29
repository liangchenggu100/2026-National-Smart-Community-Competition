#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Replay the previously visually reviewed camera frames with a candidate model.

This checks specific saved examples, not independent scene accuracy. Production
model pointers are not changed by this script.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--latest-name', default='candidate_people.json')
    args = parser.parse_args()
    if Path(args.latest_name).name != args.latest_name:
        parser.error('latest-name must be a filename')
    root = Path(__file__).resolve().parent
    state = json.loads((root / args.latest_name).read_text(encoding='utf8'))
    directory = Path(state['model'])
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/competition/scripts'))
    import people_local as pl
    from verify_latest_a import matches
    import cv2
    import torch
    torch.set_num_threads(2)
    model, meta = pl.load_model(directory)
    annotations = pl.load_annotations(directory / 'annotations.json')
    training_hashes = {entry['sha256'] for entry in annotations['images']}
    records = {}
    accepted = {'single_frame_visual_check_passed', 'three_saved_frames_visual_check_passed'}
    for review_path in sorted((root / 'field_reviews').glob('*.json')):
        review = json.loads(review_path.read_text(encoding='utf8'))
        if review.get('status') not in accepted:
            continue
        for row in review.get('results', [review]):
            record = Path(row['saved_result'])
            key = str(record)
            if key in records:
                raise ValueError('Duplicate evidence in review files: ' + key)
            records[key] = {'record': record, 'district': review['district'],
                            'part': review['part'], 'review': str(review_path),
                            'expected_result_sha256': row['saved_result_sha256'],
                            'expected_raw_sha256': row['raw_sha256']}
    if not records:
        raise ValueError('No previously reviewed camera frames found')
    output = directory / 'saved_camera_regression'
    output.mkdir(exist_ok=True)
    rows = []
    for index, evidence in enumerate(records.values(), 1):
        record = evidence['record']
        raw = record.with_name(record.stem + '_raw.png')
        if hashlib.sha256(record.read_bytes()).hexdigest() != evidence['expected_result_sha256']:
            raise ValueError('Saved evidence JSON changed: ' + str(record))
        digest = hashlib.sha256(raw.read_bytes()).hexdigest()
        if digest != evidence['expected_raw_sha256'] or digest in training_hashes:
            raise ValueError('Saved camera image changed or overlaps training: ' + str(raw))
        reference = json.loads(record.read_text(encoding='utf8'))
        frame = cv2.imread(str(raw))
        if frame is None:
            raise ValueError('Saved image cannot be decoded: ' + str(raw))
        found, elapsed = pl.detections(model, frame, meta['image_size'], .25)
        count = Counter(det['label'] for det in found)
        actual = {label: count[label] for label in pl.LABELS}
        expected_front = [det for det in reference['detections'] if det['label'] != 'back']
        found_front = [det for det in found if det['label'] != 'back']
        pairs = matches(expected_front, found_front)
        correct = (all(actual[label] == reference['counts'][label] for label in pl.LABELS[:2])
                   and len(pairs) == len(expected_front) == len(found_front))
        row = {'district': evidence['district'], 'part': evidence['part'],
               'source_visual_review': evidence['review'], 'saved_result': str(record),
               'raw': str(raw), 'raw_sha256': digest,
               'expected_counts_from_previous_visual_review': reference['counts'],
               'new_counts': actual, 'front_count_and_box_check_passed': correct,
               'front_matched_boxes_iou_05': len(pairs), 'inference_ms': elapsed,
               'detections': found}
        rows.append(row)
        name = '%02d_%s_part%d.png' % (index, evidence['district'], evidence['part'])
        if not cv2.imwrite(str(output / name), pl.draw(frame, found)):
            raise IOError('Could not save regression image')
        print('SAVED_CAMERA %s/%d %s %s passed=%s' % (
            evidence['district'], evidence['part'], record.stem, actual, correct), flush=True)
    report = {'scope': 'replay_of_previously_reviewed_saved_camera_frames_same_layout_not_new_live_test',
              'model': str(directory), 'images': len(rows),
              'front_count_and_box_checks_passed': sum(row['front_count_and_box_check_passed'] for row in rows),
              'exact_training_overlap': False, 'independent_accuracy_established': False,
              'results': rows}
    pl.atomic_json(str(output / 'results.json'), report)
    if report['front_count_and_box_checks_passed'] != len(rows):
        raise ValueError('Previously reviewed camera regression failed; do not promote candidate')
    print('CAMERA_REGRESSION_PASSED %d/%d' % (len(rows), len(rows)), flush=True)


if __name__ == '__main__':
    main()
