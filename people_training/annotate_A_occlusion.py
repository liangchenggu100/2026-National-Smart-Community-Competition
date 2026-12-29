#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Jointly annotate A-district mannequins and bikes from the same capture sessions."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path[:] = [p for p in sys.path if 'python2.7' not in p]
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / 'src/competition/datasets'
DEFAULT_SESSIONS = [
    (1, (DATASETS / '01_人偶数量/A街区/第1部分/20261121_113308_8a_eg6ch')),
    (2, (DATASETS / '01_人偶数量/A街区/第2部分/20261121_113749_jg5pavsx')),
    (3, (DATASETS / '01_人偶数量/A街区/第3部分/20261121_113917_jv03b_w6')),
]
PEOPLE_LABELS = ['community', 'non_community', 'back']
BIKE_LABELS = ['non_motor_vehicle']
LABELS = PEOPLE_LABELS + BIKE_LABELS
COLORS = [(40, 210, 40), (30, 40, 230), (210, 150, 20), (0, 80, 240)]
HEADER = 92
PEOPLE_ROOT = ROOT / 'people_training' / 'annotations' / 'A_occlusion_20261121'
BIKE_OUTPUT = ROOT / 'vision_training' / 'annotations' / 'bike_presence_A_occlusion_20261121' / 'annotations.json'
MODEL_INDEX = ROOT / 'people_training' / 'latest_people.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=str(path.parent), suffix='.json')
    try:
        with os.fdopen(fd, 'w', encoding='utf8') as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
        os.replace(temp, str(path))
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def image_entries(session):
    session = Path(session).resolve()
    files = sorted(p for p in (session / 'images').glob('*')
                   if p.suffix.lower() in ('.png', '.jpg', '.jpeg'))
    if not files:
        raise ValueError('No images found: %s' % session)
    entries = []
    for path in files:
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError('Cannot read image: %s' % path)
        entries.append({'image': str(path), 'sha256': digest(path),
                        'width': int(frame.shape[1]), 'height': int(frame.shape[0])})
    return session, entries


def load_or_create(path, expected, template):
    path = Path(path)
    if path.exists():
        data = json.loads(path.read_text(encoding='utf8'))
        if data.get('format') != template['format'] or data.get('labels') != template['labels']:
            raise ValueError('Existing annotation format mismatch: %s' % path)
        actual = [(item.get('image'), item.get('sha256')) for item in data.get('images', [])]
        wanted = [(item['image'], item['sha256']) for item in expected]
        if actual != wanted:
            raise ValueError('Image list/content changed; existing labels preserved: %s' % path)
        if any(not isinstance(item.get('objects'), list) or
               not isinstance(item.get('reviewed'), bool) for item in data['images']):
            raise ValueError('Invalid annotations in: %s' % path)
        return data
    data = dict(template)
    data['images'] = [dict(item, objects=[], reviewed=False) for item in expected]
    return data


def load_prelabeler(index_path):
    state = json.loads(Path(index_path).read_text(encoding='utf8'))
    if state.get('status') != 'export_verified_training_replay_only':
        raise ValueError('The current mannequin model has not passed its export check.')
    model_dir = Path(state['model']).resolve()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/competition/scripts'))
    import torch
    import people_local as people_model
    torch.set_num_threads(2)
    model, meta = people_model.load_model(model_dir)
    if meta.get('labels') != PEOPLE_LABELS:
        raise ValueError('Current mannequin model labels do not match this annotation tool.')
    return people_model, model, meta, model_dir


def add_model_suggestions(people, model_index):
    pending = [group for group in people if not group['data'].get('model_prelabels')]
    if not pending:
        return
    if any(item['objects'] or item['reviewed']
           for group in pending for item in group['data']['images']):
        raise ValueError('Existing hand labels lack model-prelabel provenance; use a separate --people-root.')
    people_model, model, meta, model_dir = load_prelabeler(model_index)
    for group in pending:
        for item in group['data']['images']:
            frame = cv2.imread(item['image'])
            found, _ = people_model.detections(model, frame, meta['image_size'], .25, .45)
            for det in found:
                box = [max(0, min(item['width'] if i % 2 == 0 else item['height'],
                                  int(round(value))))
                       for i, value in enumerate(det['bbox'])]
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                item['objects'].append({'label': det['label'], 'bbox': box,
                                        'confidence': round(float(det['confidence']), 5),
                                        'source': 'previous_model_suggestion'})
        group['data']['model_prelabels'] = {
            'model': str(model_dir), 'confidence_threshold': .25,
            'status': 'unreviewed_suggestions',
            'note': 'Every suggestion must be checked; add missed mannequins and remove false boxes before review.'}


def prepare(sessions, people_root, bike_output, model_index=None):
    people = []
    bike_sources = []
    for part, source in sessions:
        session, entries = image_entries(source)
        people_path = Path(people_root) / ('part_%d' % part) / session.name / 'annotations.json'
        people_data = load_or_create(people_path, entries, {
            'format': 'people_boxes_v1', 'session': str(session), 'district': 'A',
            'part': part, 'labels': PEOPLE_LABELS, 'split_group': session.name,
            'note': 'back does not count toward front mannequin totals; reviewed means every visible mannequin was checked.'})
        people.append({'part': part, 'path': people_path, 'data': people_data})
        for item in entries:
            bike_sources.append(dict(item, source_group=session.name))

    bike_data = load_or_create(bike_output, bike_sources, {
        'format': 'independent_detection_boxes_v1', 'task': 'bike_presence',
        'labels': BIKE_LABELS, 'dataset_revision': 'A_district_people_occlusion_20261121',
        'source_groups': [Path(source).name for _, source in sessions],
        'label_basis': 'Label each visible non-motor vehicle once; do not distinguish upright/fallen state.',
        'limitations': ['This is a development annotation set from three A-district mannequin capture sessions.',
                        'Do not infer vehicle count from the scene, position, or expected layout. Do not split one vehicle into parts.',
                        'Partially clipped vehicles are marked truncated.']})
    bike_data['images'] = [dict(item, source_group=item['source_group'],
                                objects=bike_data['images'][i]['objects'],
                                reviewed=bike_data['images'][i]['reviewed'])
                           for i, item in enumerate(bike_sources)]
    refs = []
    for group in people:
        refs.extend((group, idx) for idx in range(len(group['data']['images'])))
    if len(refs) != len(bike_data['images']):
        raise ValueError('People and bike image lists do not align')
    for (group, idx), bike_item in zip(refs, bike_data['images']):
        person_item = group['data']['images'][idx]
        if (person_item['image'], person_item['sha256']) != (bike_item['image'], bike_item['sha256']):
            raise ValueError('People/bike image alignment mismatch')
    if model_index is not None:
        add_model_suggestions(people, model_index)
    return people, bike_data, refs


def save_all(people, bike_data, bike_output):
    for group in people:
        atomic_json(group['path'], group['data'])
    atomic_json(bike_output, bike_data)


def reviewed(group, idx, bike_data, global_idx):
    return (group['data']['images'][idx]['reviewed'] and
            bike_data['images'][global_idx]['reviewed'])


def draw(frame, people_item, bike_item, selected):
    canvas = np.full((frame.shape[0] + HEADER, frame.shape[1], 3), 242, np.uint8)
    canvas[HEADER:] = frame
    counts = '%d mannequin boxes | %d bike boxes | %s' % (
        len(people_item['objects']), len(bike_item['objects']), LABELS[selected])
    cv2.putText(canvas, counts, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 0, 0), 1)
    cv2.putText(canvas, '1 Community  2 Non-community  3 Back  4 Non-motor vehicle',
                (8, 49), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 1)
    cv2.putText(canvas, 'Drag box | right-click removes box | N/Enter review both + next | K previous | U undo | Q save',
                (8, 75), cv2.FONT_HERSHEY_SIMPLEX, .39, (0, 0, 0), 1)
    for item in people_item['objects']:
        label = item['label']
        color = COLORS[LABELS.index(label)]
        x1, y1, x2, y2 = item['bbox']
        cv2.rectangle(canvas, (x1, y1 + HEADER), (x2, y2 + HEADER), color, 2)
        text = '%s ?%.2f' % (label, item['confidence']) if item.get('source') == 'previous_model_suggestion' else label
        cv2.putText(canvas, text, (x1, max(HEADER + 12, y1 + HEADER - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, .38, color, 1)
    for item in bike_item['objects']:
        label = item['label']
        color = COLORS[LABELS.index(label)]
        x1, y1, x2, y2 = item['bbox']
        cv2.rectangle(canvas, (x1, y1 + HEADER), (x2, y2 + HEADER), color, 2)
        cv2.putText(canvas, label, (x1, max(HEADER + 12, y1 + HEADER - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, .38, color, 1)
    return canvas


def run_gui(people, bike_data, refs, bike_output, check_only=False):
    total = len(refs)
    complete = sum(reviewed(group, idx, bike_data, global_idx)
                   for global_idx, (group, idx) in enumerate(refs))
    print('Images: %d; jointly reviewed: %d/%d' % (total, complete, total))
    for group in people:
        count = len(group['data']['images'])
        done = sum(item['reviewed'] for item in group['data']['images'])
        print('Part %d: %d images, mannequin review %d/%d' % (group['part'], count, done, count))
    for label in PEOPLE_LABELS:
        print('Mannequin boxes %s: %d' % (label, sum(
            o['label'] == label for group in people for im in group['data']['images'] for o in im['objects'])))
    for label in BIKE_LABELS:
        print('Bike boxes %s: %d' % (label, sum(o['label'] == label for im in bike_data['images'] for o in im['objects'])))
    if check_only:
        return
    if not os.environ.get('DISPLAY'):
        raise ValueError('Run this command in the small-car graphical desktop terminal (DISPLAY required).')

    start = next((i for i, (group, idx) in enumerate(refs)
                  if not reviewed(group, idx, bike_data, i)), 0)
    state = {'index': start, 'selected': 0, 'start': None, 'end': None}
    window = 'A district mannequin + bike labels'
    save_all(people, bike_data, bike_output)

    def current():
        global_idx = state['index']
        group, idx = refs[global_idx]
        return global_idx, group, idx, group['data']['images'][idx], bike_data['images'][global_idx]

    def mouse(event, x, y, flags, param):
        _, _, _, person_item, bike_item = current()
        target = person_item if state['selected'] < 3 else bike_item
        if event == cv2.EVENT_LBUTTONDOWN and HEADER <= y < HEADER + frame.shape[0]:
            state['start'] = state['end'] = (min(max(x, 0), frame.shape[1]),
                                              min(max(y - HEADER, 0), frame.shape[0]))
        elif event == cv2.EVENT_MOUSEMOVE and state['start'] is not None:
            state['end'] = (min(max(x, 0), frame.shape[1]),
                            min(max(y - HEADER, 0), frame.shape[0]))
        elif event == cv2.EVENT_RBUTTONDOWN:
            px, py = x, y - HEADER
            hits = []
            for i, obj in enumerate(target['objects']):
                x1, y1, x2, y2 = obj['bbox']
                if x1 <= px <= x2 and y1 <= py <= y2:
                    hits.append(((x2 - x1) * (y2 - y1), i))
            if hits:
                target['objects'].pop(min(hits)[1])
                target['reviewed'] = False
                save_all(people, bike_data, bike_output)
        elif event == cv2.EVENT_LBUTTONUP and state['start'] is not None:
            a = state['start']
            b = (min(max(x, 0), frame.shape[1]), min(max(y - HEADER, 0), frame.shape[0]))
            box = [min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])]
            if box[2] - box[0] >= 5 and box[3] - box[1] >= 5:
                label = LABELS[state['selected']]
                obj = {'label': label, 'bbox': box}
                if state['selected'] >= 3:
                    obj['truncated'] = box[0] == 0 or box[1] == 0 or box[2] == frame.shape[1] or box[3] == frame.shape[0]
                target['objects'].append(obj)
                target['reviewed'] = False
                save_all(people, bike_data, bike_output)
            state['start'] = state['end'] = None

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, mouse)
    try:
        while True:
            global_idx, group, idx, person_item, bike_item = current()
            frame = cv2.imread(person_item['image'])
            if frame is None:
                raise ValueError('Cannot read image: %s' % person_item['image'])
            canvas = draw(frame, person_item, bike_item, state['selected'])
            cv2.putText(canvas, '%d/%d | part %d | reviewed %s' % (
                state['index'] + 1, total, group['part'], reviewed(group, idx, bike_data, global_idx)),
                (frame.shape[1] - 245, 22), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 0), 1)
            if state['start'] is not None:
                a, b = state['start'], state['end']
                cv2.rectangle(canvas, (a[0], a[1] + HEADER), (b[0], b[1] + HEADER),
                              COLORS[state['selected']], 1)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(30) & 0xff
            if key in (27, ord('q'), ord('Q')):
                break
            if ord('1') <= key <= ord('4'):
                state['selected'] = key - ord('1')
            elif key in (ord('u'), ord('U')):
                target = person_item if state['selected'] < 3 else bike_item
                if target['objects']:
                    target['objects'].pop()
                    target['reviewed'] = False
                    save_all(people, bike_data, bike_output)
            elif key in (ord('k'), ord('K')):
                state['index'] = max(0, state['index'] - 1)
                state['start'] = state['end'] = None
            elif key in (ord('n'), ord('N'), 10, 13):
                person_item['reviewed'] = True
                bike_item['reviewed'] = True
                save_all(people, bike_data, bike_output)
                if state['index'] + 1 < total:
                    state['index'] += 1
                else:
                    print('Reached last image. Use K to review or Q to finish.')
                state['start'] = state['end'] = None
    finally:
        save_all(people, bike_data, bike_output)
        cv2.destroyAllWindows()
        complete = sum(reviewed(group, idx, bike_data, i)
                       for i, (group, idx) in enumerate(refs))
        print('Saved. Jointly reviewed %d/%d images.' % (complete, total))
        for group in people:
            done = sum(item['reviewed'] for item in group['data']['images'])
            print('Part %d: %d/%d mannequin images reviewed: %s' % (
                group['part'], done, len(group['data']['images']), group['path']))
        print('Bike annotations: %s' % bike_output)


def parse_session(value):
    try:
        part_text, directory = value.split('=', 1)
        part = int(part_text)
        if part < 1:
            raise ValueError()
        return part, Path(directory)
    except (ValueError, TypeError):
        raise argparse.ArgumentTypeError('Use PART=/path/to/session, for example 1=/data/session')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', action='append', type=parse_session,
                        help='override defaults; repeat PART=/session/path for each part')
    parser.add_argument('--people-root', default=str(PEOPLE_ROOT))
    parser.add_argument('--bike-output', default=str(BIKE_OUTPUT))
    parser.add_argument('--model-index', default=str(MODEL_INDEX),
                        help='verified previous mannequin model used only for unreviewed box suggestions')
    parser.add_argument('--check', action='store_true', help='run unreviewed model suggestions and report counts without saving/opening a window')
    args = parser.parse_args(argv)
    sessions = args.session if args.session else DEFAULT_SESSIONS
    people, bike_data, refs = prepare(sessions, args.people_root, args.bike_output, args.model_index)
    run_gui(people, bike_data, refs, Path(args.bike_output), check_only=args.check)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print('Annotation failed: %s' % exc, file=sys.stderr)
        sys.exit(1)
