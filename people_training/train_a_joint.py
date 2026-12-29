#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Adapt the existing YOLOv5s neck and head using reviewed A/B-street images.

Original project assets are read-only. Outputs go to this writable directory.
Every replay and model-selection result uses training images, not a holdout.
"""
import argparse
from collections import Counter
import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('annotations')
    parser.add_argument('warm_start')
    parser.add_argument('--project', default=str(Path(__file__).resolve().parents[1] / 'src/competition'))
    parser.add_argument('--output', default=str(Path(__file__).resolve().parent))
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--latest-name', default='latest_A.json')
    parser.add_argument('--allow-missing-classes', action='store_true',
                        help='Allow a partial-class supplement; keep this model in a separate candidate index')
    parser.add_argument('--confidence', type=float, default=.25,
                        help='Confidence used to select and replay the exported checkpoint')
    args = parser.parse_args()
    if not 1 <= args.epochs <= 100:
        parser.error('epochs must be between 1 and 100')
    if Path(args.latest_name).name != args.latest_name or not args.latest_name.endswith('.json'):
        parser.error('latest-name must be a JSON filename in the output directory')
    if args.allow_missing_classes and not args.latest_name.startswith('candidate_'):
        parser.error('Partial-class supplements must use a separate candidate index')
    if not 0 < args.confidence <= 1:
        parser.error('confidence must be in (0, 1]')
    project = Path(args.project).resolve()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(project / 'scripts'))
    import people_local as pl
    from verify_latest_a import matches
    import cv2
    import numpy as np
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(42)
    np.random.seed(42)
    rng = random.Random(42)
    data = pl.load_annotations(args.annotations, require_classes=not args.allow_missing_classes)
    groups = {}
    for entry in data['images']:
        district = entry.get('source_district', data.get('district'))
        part = entry.get('source_part')
        if district not in ('A', 'B') or type(part) is not int or part < 1:
            raise ValueError('Expected explicit A/B districts and positive integer source part IDs')
        groups.setdefault(district, set()).add(part)
    parts_by_district = {district: sorted(groups[district]) for district in sorted(groups)}
    districts = sorted(groups)
    parts = parts_by_district[districts[0]] if len(districts) == 1 else parts_by_district
    if data.get('parts') != parts:
        raise ValueError('Merged annotation metadata disagrees with source districts/parts')
    warm = Path(args.warm_start).resolve()
    warm_meta = json.loads((warm / 'model.json').read_text(encoding='utf8'))
    if (warm_meta.get('status') != 'complete' or warm_meta.get('labels') != pl.LABELS
            or warm_meta.get('image_size') != 416):
        raise ValueError('Warm-start model is incomplete or incompatible')
    source_weights = project / 'models/base/best5.pt'
    model = pl.build_model(source_weights)
    model.load_state_dict(torch.load(str(warm / 'weights.pt'), map_location='cpu'), strict=True)
    # Prefix layers 0..16 stay fixed. Layers 17..24 can learn new visual features.
    for layer in list(model.model)[17:]:
        for parameter in layer.parameters():
            parameter.requires_grad_(True)
    model.eval()  # Preserve batch-normalization running statistics on this small dataset.
    layers = list(model.model)
    head = layers[-1]
    trained = [p for p in model.parameters() if p.requires_grad]
    frozen_before = hashlib.sha256(b''.join(
        p.detach().numpy().tobytes() for layer in layers[:17] for p in layer.parameters())).hexdigest()

    parent = Path(args.output).resolve() / 'models/people'
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_'), dir=str(parent)))
    pl.atomic_json(str(directory / 'annotations.json'), data)
    meta = dict(warm_meta)
    meta.update(status='training', method='YOLOv5s frozen prefix 0..16; neck 17..23 and three-class head 24 fine-tuning',
                source_annotations=str(Path(args.annotations).resolve()), warm_start_model=str(warm),
                warm_start_weights_sha256=hashlib.sha256((warm / 'weights.pt').read_bytes()).hexdigest(),
                district=data['district'], districts=districts, part=parts, parts=parts,
                parts_by_district=parts_by_district, split_group=data['split_group'],
                source_split_groups=data.get('source_split_groups', []),
                boxes=dict(Counter(o['label'] for entry in data['images'] for o in entry['objects'])),
                annotation_adjustments=data.get('annotation_adjustments', []),
                train_images=len(data['images']), trainable_parameters=sum(p.numel() for p in trained),
                training_selection_scope='training_images_only_not_independent_validation',
                independent_test=False, epochs=args.epochs, augmentation_variants=3,
                batch=4, threads=2, neck_lr=.0002, head_lr=.0005,
                replay_interval=5, early_stop='all front counts and class-specific boxes match; backs excluded from front counts',
                batch_norm_running_statistics='frozen', confidence=args.confidence, nms_iou=.45,
                allow_missing_training_classes=args.allow_missing_classes)
    for key in ['elapsed_s', 'replay_front_counts_match_images', 'total_optimization_epochs_including_warm_start',
                'additional_epochs', 'learning_rate', 'selection_scope', 'epochs_completed',
                'selected_epoch', 'frozen_prefix_unchanged']:
        meta.pop(key, None)
    pl.atomic_json(str(directory / 'model.json'), meta)
    print('模型目录：%s' % directory, flush=True)
    print('训练 %d 张；可训练参数 %d；原始标注不变。' % (len(data['images']), meta['trainable_parameters']), flush=True)
    started = time.monotonic()

    def prefix(tensor):
        saved, x = {}, tensor
        for layer in layers[:17]:
            if layer.f != -1:
                x = saved[layer.f] if isinstance(layer.f, int) else [x if j == -1 else saved[j] for j in layer.f]
            x = layer(x)
            if layer.i in model.save:
                saved[layer.i] = x
        return saved[10].detach(), saved[14].detach(), x.detach()

    def tail(tensors):
        saved, x = {10: tensors[0], 14: tensors[1]}, tensors[2]
        for layer in layers[17:]:
            if layer.f != -1:
                x = saved[layer.f] if isinstance(layer.f, int) else [x if j == -1 else saved[j] for j in layer.f]
            x = layer(x)
            if layer.i in model.save:
                saved[layer.i] = x
        return x

    cache = []
    try:
        with torch.no_grad():
            for index, entry in enumerate(data['images'], 1):
                frame = cv2.imread(entry['image'])
                for variant in range(3):
                    tensor, targets, _ = pl.prepare(frame, entry['objects'], 416, rng if variant else None)
                    cache.append((prefix(tensor), targets))
                if index % 10 == 0:
                    print('冻结特征 %d/%d，%.1fs' % (index, len(data['images']), time.monotonic() - started), flush=True)
            first = cv2.imread(data['images'][0]['image'])
            sample, _, _ = pl.prepare(first, [], 416)
            if not torch.allclose(model(sample)[0], tail(cache[0][0])[0], atol=1e-5, rtol=1e-5):
                raise ValueError('Cached-prefix forward differs from full-model forward')
            print('缓存与完整网络推理一致性检查通过。', flush=True)
        criterion = pl.ComputeLoss(model)
        optimizer = torch.optim.AdamW([
            {'params': [p for layer in layers[17:-1] for p in layer.parameters()], 'lr': .0002},
            {'params': list(head.parameters()), 'lr': .0005},
        ], weight_decay=.0005)
        best = None
        best_epoch = 0
        completed = 0
        with (directory / 'training.jsonl').open('w', encoding='utf8') as history:
            for epoch in range(args.epochs):
                model.eval()
                head.train()  # Detect returns raw training tensors; other BN layers stay in eval mode.
                order = list(range(len(cache)))
                rng.shuffle(order)
                factor = .1 + .9 * (1 + math.cos(math.pi * epoch / max(1, args.epochs - 1))) / 2
                for group, initial in zip(optimizer.param_groups, [.0002, .0005]):
                    group['lr'] = initial * factor
                losses = []
                for offset in range(0, len(order), 4):
                    chosen = [cache[i] for i in order[offset:offset + 4]]
                    tensors = [torch.cat([item[0][j] for item in chosen], 0) for j in range(3)]
                    targets = []
                    for index, (_, target) in enumerate(chosen):
                        target = target.clone()
                        target[:, 0] = index
                        targets.append(target)
                    loss, components = criterion(tail(tensors), torch.cat(targets, 0))
                    if not torch.isfinite(loss):
                        raise ValueError('Non-finite training loss')
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trained, 10)
                    optimizer.step()
                    losses.append(components.detach().tolist())
                completed = epoch + 1
                means = np.asarray(losses).mean(0).tolist()
                row = {'epoch': completed, 'losses': means, 'elapsed_s': time.monotonic() - started}
                history.write(json.dumps(row) + '\n')
                history.flush()
                if completed == 1 or completed % 5 == 0:
                    print('epoch %d/%d | box %.4f obj %.4f cls %.4f | %.1fs' % (
                        completed, args.epochs, *means, row['elapsed_s']), flush=True)
                if completed % 5 == 0 or completed == args.epochs:
                    report = pl.replay(model.eval(), data, 416, directory / ('replay_epoch_%03d' % completed),
                                       confidence=args.confidence)
                    all_match = sum(r['expected'] == r['predicted'] for r in report['results'])
                    front_box_match = 0
                    for entry, result in zip(data['images'], report['results']):
                        expected_front = [o for o in entry['objects'] if o['label'] != 'back']
                        found_front = [o for o in result['detections'] if o['label'] != 'back']
                        front_box_match += int(len(matches(expected_front, found_front)) == len(expected_front) == len(found_front))
                    differences = sum(abs(r['expected'][label] - r['predicted'][label])
                                      for r in report['results'] for label in pl.LABELS)
                    score = (front_box_match, report['front_counts_match_images'], all_match, -differences)
                    print('训练原图回放：正面 %d/%d，三类数量 %d/%d（非独立测试）。' % (
                        score[1], len(data['images']), score[2], len(data['images'])), flush=True)
                    print('正面类别和框位置同时吻合：%d/%d张。' % (front_box_match, len(data['images'])), flush=True)
                    if best is None or score > best:
                        best, best_epoch = score, completed
                        torch.save(model.state_dict(), str(directory / 'weights.pt'))
                    if score[:2] == (len(data['images']), len(data['images'])):
                        break
        model.load_state_dict(torch.load(str(directory / 'weights.pt'), map_location='cpu'), strict=True)
        frozen_after = hashlib.sha256(b''.join(
            p.detach().numpy().tobytes() for layer in layers[:17] for p in layer.parameters())).hexdigest()
        if frozen_after != frozen_before:
            raise ValueError('Frozen prefix weights changed')
        report = pl.replay(model.eval(), data, 416, directory / 'training_replay', confidence=args.confidence)
        head.export = True
        with torch.no_grad():
            sample = torch.zeros((1, 3, 416, 416))
            model(sample)
            torch.jit.trace(model, sample, strict=False).save(str(directory / 'model.torchscript.pt'))
        meta.update(status='complete', epochs_completed=completed, selected_epoch=best_epoch,
                    frozen_prefix_unchanged=True, elapsed_s=time.monotonic() - started,
                    replay_front_counts_match_images=report['front_counts_match_images'])
        pl.atomic_json(str(directory / 'model.json'), meta)
        provenance = {
            'sources': data['sources'],
            'merged_annotations': str(Path(args.annotations).resolve()),
            'annotation_adjustments': data.get('annotation_adjustments', []),
            'previous_training_provenance': str(warm / 'training_provenance.json'),
            'previous_training_provenance_sha256': hashlib.sha256((warm / 'training_provenance.json').read_bytes()).hexdigest(),
            'original_images_used_read_only': True,
            'source_annotations_unchanged': True,
            'independent_test': False,
        }
        for source in provenance['sources']:
            if hashlib.sha256(Path(source['annotations']).read_bytes()).hexdigest() != source['sha256']:
                raise ValueError('Original source annotations changed')
        provenance.update(trainer=str(Path(__file__).resolve()),
                          trainer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                          warm_start_model=str(warm), warm_start_weights_sha256=meta['warm_start_weights_sha256'],
                          training_selection_scope=meta['training_selection_scope'])
        pl.atomic_json(str(directory / 'training_provenance.json'), provenance)
        latest_path = Path(args.output).resolve() / args.latest_name
        if latest_path.exists():
            pl.atomic_json(str(directory / ('previous_' + args.latest_name)), json.loads(latest_path.read_text(encoding='utf8')))
        pl.atomic_json(str(latest_path), {
            'model': str(directory), 'annotations': str(Path(args.annotations).resolve()),
            'district': data['district'], 'districts': districts, 'parts': parts,
            'parts_by_district': parts_by_district, 'status': 'trained_pending_verification'})
        print('TRAINED_MODEL_DIRECTORY=' + str(directory), flush=True)
    except BaseException as exc:
        meta.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', reason=str(exc))
        pl.atomic_json(str(directory / 'model.json'), meta)
        raise


if __name__ == '__main__':
    main()
