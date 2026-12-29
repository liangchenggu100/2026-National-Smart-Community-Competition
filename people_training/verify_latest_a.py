#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Check exported model boxes/classes against reviewed TRAINING images."""
from collections import Counter, defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys


def iou(a, b):
    area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area
    return area / union if union else 0.


def matches(expected, found, same_class=True):
    """Maximum-cardinality one-to-one matching; highest IoU edges tried first."""
    edges = []
    for obj in expected:
        choices = [(j, iou(obj['bbox'], det['bbox'])) for j, det in enumerate(found)
                   if not same_class or obj['label'] == det['label']]
        edges.append([j for j, score in sorted(choices, key=lambda pair: pair[1], reverse=True) if score >= .5])
    owners = {}

    def augment(i, seen):
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owners or augment(owners[j], seen):
                owners[j] = i
                return True
        return False

    for i in range(len(expected)):
        augment(i, set())
    return [(i, j, iou(expected[i]['bbox'], found[j]['bbox'])) for j, i in owners.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--latest-name', default='latest_A.json')
    args = parser.parse_args()
    if Path(args.latest_name).name != args.latest_name or not args.latest_name.endswith('.json'):
        parser.error('latest-name must be a JSON filename')
    root = Path(__file__).resolve().parent
    latest_path = root / args.latest_name
    latest = json.loads(latest_path.read_text(encoding='utf8'))
    directory = Path(latest['model'])
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/competition/scripts'))
    import people_local as pl
    import cv2
    import torch
    torch.set_num_threads(2)
    model, meta = pl.load_model(directory)
    data = pl.load_annotations(directory / 'annotations.json',
                               require_classes=not meta.get('allow_missing_training_classes', False))
    source_groups = [(entry.get('source_district', data['district']), entry['source_part'])
                     for entry in data['images']]
    districts = sorted({district for district, part in source_groups})
    parts_by_district = {district: sorted({part for d, part in source_groups if d == district})
                        for district in districts}
    expected_parts = parts_by_district[districts[0]] if len(districts) == 1 else parts_by_district
    if meta.get('part') != expected_parts or latest.get('parts') != expected_parts:
        raise ValueError('Model or latest metadata omits a training part')
    def group_key(index):
        district, part = source_groups[index]
        return '%s_part_%d' % (district, part) if len(districts) > 1 else part
    prior = json.loads((directory / 'training_replay/results.json').read_text(encoding='utf8'))
    provenance = json.loads((directory / 'training_provenance.json').read_text(encoding='utf8'))
    for source in provenance['sources']:
        if hashlib.sha256(Path(source['annotations']).read_bytes()).hexdigest() != source['sha256']:
            raise ValueError('Source annotations changed')
    output = directory / 'export_verification'
    output.mkdir(exist_ok=True)
    parts = defaultdict(lambda: {'images': 0, 'front_counts_match_images': 0, 'all_counts_match_images': 0,
                                'annotated_boxes': 0, 'detected_boxes': 0, 'correct_class_box_matches': 0,
                                'front_annotated_boxes': 0, 'front_detected_boxes': 0, 'front_correct_box_matches': 0})
    rows, times, overlaps = [], [], []
    group_keys = {group_key(i) for i in range(len(data['images']))}
    first_per_part = {part: next(i+1 for i in range(len(data['images'])) if group_key(i) == part)
                      for part in group_keys}
    last_per_part = {part: max(i+1 for i in range(len(data['images'])) if group_key(i) == part)
                     for part in group_keys}
    preview_indices = {1,7,12,20,21,24,33,41} | set(first_per_part.values()) | set(last_per_part.values())
    max_box_difference = max_confidence_difference = 0.
    for index, (entry, reference) in enumerate(zip(data['images'], prior['results']), 1):
        frame = cv2.imread(entry['image'])
        found, elapsed = pl.detections(model, frame, meta['image_size'], prior['confidence'])
        expected = entry['objects']
        before = reference['detections']
        if len(found) != len(before) or [d['label'] for d in found] != [d['label'] for d in before]:
            raise ValueError('Export predictions differ from training replay: ' + entry['image'])
        for det, previous in zip(found, before):
            max_box_difference = max(max_box_difference, max(abs(x-y) for x,y in zip(det['bbox'], previous['bbox'])))
            max_confidence_difference = max(max_confidence_difference, abs(det['confidence'] - previous['confidence']))
        if max_box_difference > .02 or max_confidence_difference > .0001:
            raise ValueError('Export numerical difference is too large')
        pairs = matches(expected, found)
        geometric = matches(expected, found, same_class=False)
        overlaps.extend(score for _, _, score in pairs)
        exp_count = Counter(d['label'] for d in expected)
        pred_count = Counter(d['label'] for d in found)
        part = parts[group_key(index - 1)]
        part['images'] += 1
        part['front_counts_match_images'] += int(all(exp_count[l] == pred_count[l] for l in pl.LABELS[:2]))
        part['all_counts_match_images'] += int(all(exp_count[l] == pred_count[l] for l in pl.LABELS))
        part['annotated_boxes'] += len(expected)
        part['detected_boxes'] += len(found)
        part['correct_class_box_matches'] += len(pairs)
        part['front_annotated_boxes'] += sum(exp_count[l] for l in pl.LABELS[:2])
        part['front_detected_boxes'] += sum(pred_count[l] for l in pl.LABELS[:2])
        part['front_correct_box_matches'] += sum(expected[i]['label'] != 'back' for i,j,s in pairs)
        rows.append({'image':entry['image'], 'district':source_groups[index-1][0],
                     'part':entry['source_part'],
                     'expected':dict(exp_count), 'predicted':dict(pred_count), 'detections':found,
                     'same_class_box_matches_iou_05':len(pairs), 'geometric_matches_iou_05':len(geometric),
                     'unmatched_annotations':len(expected)-len(pairs), 'unmatched_detections':len(found)-len(pairs),
                     'inference_ms':elapsed})
        times.append(elapsed)
        if index in preview_indices:
            if not cv2.imwrite(str(output / ('%03d.png' % index)), pl.draw(frame, found)):
                raise IOError('Could not save preview image')
    if len(rows) != len(data['images']) or len(prior['results']) != len(data['images']):
        raise ValueError('Replay image count changed')
    summary = {'scope':'training_images_replayed_not_independent_test', 'independent_test':False,
               'images':len(rows), 'model':str(directory), 'parts':dict(parts),
               'annotation_adjustments':data.get('annotation_adjustments', []),
               'median_inference_ms':statistics.median(times),
               'min_matched_iou':min(overlaps) if overlaps else None,
               'mean_matched_iou':statistics.mean(overlaps) if overlaps else None,
               'export_max_box_difference_pixels':max_box_difference,
               'export_max_confidence_difference':max_confidence_difference,
               'original_annotations_unchanged':True, 'results':rows}
    pl.atomic_json(str(output / 'results.json'), summary)
    latest.update(status='export_verified_training_replay_only', verification=str(output / 'results.json'))
    pl.atomic_json(str(latest_path), latest)
    print(json.dumps({k:v for k,v in summary.items() if k!='results'},ensure_ascii=False),flush=True)
    print('REPORT=' + str(output / 'results.json'), flush=True)


if __name__ == '__main__':
    main()
