#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Create a reviewed 125+36 A/B mannequin training copy without changing source labels."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
DEFAULT_PEOPLE_ROOT = ROOT / 'annotations' / 'A_occlusion_20261121'
DEFAULT_OUTPUT = ROOT / 'annotations' / 'AB_occlusion_A_20261121' / 'annotations.json'
DEFAULT_INDEX = ROOT / 'latest_people.json'
EXPECTED_SESSIONS = {
    1: '20261121_113308_8a_eg6ch',
    2: '20261121_113749_jg5pavsx',
    3: '20261121_113917_jv03b_w6',
}
LABELS = ['community', 'non_community', 'back']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=str(path.parent), suffix='.json')
    try:
        with os.fdopen(fd, 'w', encoding='utf8') as stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
        os.replace(temp, str(path))
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def load_people_api():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/competition/scripts'))
    import people_local
    return people_local


def create_copy(index_path, people_root):
    import torch
    people_local = load_people_api()
    latest = json.loads(Path(index_path).read_text(encoding='utf8'))
    if latest.get('status') != 'export_verified_training_replay_only':
        raise ValueError('Current mannequin baseline is not export-verified.')
    warm = Path(latest['model']).resolve()
    warm_meta = json.loads((warm / 'model.json').read_text(encoding='utf8'))
    if (warm_meta.get('status') != 'complete' or warm_meta.get('labels') != LABELS or
            warm_meta.get('train_images') != 125 or latest.get('model') != str(warm)):
        raise ValueError('Expected the current verified 125-image mannequin baseline.')
    baseline_path = (warm / 'annotations.json').resolve()
    baseline = people_local.load_annotations(baseline_path)
    if len(baseline['images']) != 125:
        raise ValueError('Baseline annotation count is not 125.')

    appended = []
    new_sources = []
    new_hashes = set()
    for part, session_name in EXPECTED_SESSIONS.items():
        matches = sorted((Path(people_root) / ('part_%d' % part)).glob('*/annotations.json'))
        if len(matches) != 1:
            raise ValueError('Expected exactly one part %d annotation file, found %d.' % (part, len(matches)))
        annotation_path = matches[0].resolve()
        data = people_local.load_annotations(annotation_path, require_classes=False)
        if (data.get('district') != 'A' or data.get('part') != part or
                Path(data.get('session', '')).name != session_name or len(data['images']) != 12):
            raise ValueError('Unexpected part/session metadata in %s' % annotation_path)
        for entry in data['images']:
            if entry.get('reviewed') is not True:
                raise ValueError('Every new image must be manually reviewed before training.')
            if entry['sha256'] in new_hashes:
                raise ValueError('Duplicate new source image: ' + entry['image'])
            new_hashes.add(entry['sha256'])
            entry = dict(entry)
            entry.update(source_district='A', source_part=part,
                         source_split_group=session_name, original_image_path=entry['image'])
            appended.append(entry)
        new_sources.append({'annotations': str(annotation_path), 'sha256': sha(annotation_path),
                            'session': data['session'], 'district': 'A', 'part': part,
                            'split_group': session_name, 'images': len(data['images']),
                            'annotation_method': 'previous_model_suggestions_manually_reviewed'})

    seen = set()
    for entry in baseline['images'] + appended:
        if entry['sha256'] in seen:
            raise ValueError('Baseline/new source hash overlap: ' + entry['image'])
        seen.add(entry['sha256'])
    if len(appended) != 36 or len(seen) != 161:
        raise ValueError('Expected 36 new and 161 unique images, got %d and %d.' % (len(appended), len(seen)))

    merged = dict(baseline)
    old_groups = list(merged.get('source_split_groups', []))
    new_groups = [source['split_group'] for source in new_sources]
    merged.update(
        session=str(Path(people_root).resolve()),
        district='A+B', districts=['A', 'B'],
        parts={'A': [1, 2, 3], 'B': [1, 2, 3]},
        parts_by_district={'A': [1, 2, 3], 'B': [1, 2, 3]},
        split_group='AB_occlusion_A_20261121',
        source_split_groups=old_groups + new_groups,
        source_annotations=[str(baseline_path)] + [source['annotations'] for source in new_sources],
        sources=list(merged.get('sources', [])) + new_sources,
        images=list(baseline['images']) + appended,
        note=('Warm-started from the verified 125-image A/B mannequin model; adds 36 manually reviewed '
              'A-district mannequin images captured with non-motor vehicles. All 161 images are training '
              'data; this merged set is not an independent test set.'))
    merged['part'] = merged['parts']
    counts = Counter(obj['label'] for image in merged['images'] for obj in image['objects'])
    return merged, warm, counts, new_sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-index', default=str(DEFAULT_INDEX))
    parser.add_argument('--people-root', default=str(DEFAULT_PEOPLE_ROOT))
    parser.add_argument('--output', default=str(DEFAULT_OUTPUT))
    parser.add_argument('--dry-run', action='store_true', help='validate and report without writing')
    args = parser.parse_args()
    merged, warm, counts, sources = create_copy(args.model_index, args.people_root)
    output = Path(args.output)
    print('Warm start: %s' % warm)
    print('Images: 125 baseline + 36 reviewed = %d' % len(merged['images']))
    print('Boxes: %s' % dict(counts))
    print('New groups: %s' % ', '.join(source['split_group'] for source in sources))
    if args.dry_run:
        print('Dry run; no output written.')
        return
    if output.exists():
        raise ValueError('Refusing to overwrite existing merged labels: %s' % output)
    atomic_write(output, merged)
    print('Merged annotations: %s' % output)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print('Merge failed: %s' % exc, file=sys.stderr)
        sys.exit(1)
