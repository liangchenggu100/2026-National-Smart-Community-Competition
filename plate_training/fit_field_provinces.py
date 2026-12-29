#!/usr/bin/env python3
"""Train and compare an isolated province candidate; never update the live model."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, TensorDataset

from character_synth import ALNUM, PROVINCES, CharacterCNN, evaluate, validate_fonts
from plate_detector import box_iou, detect_plate
from province_plate import TRAIN_FONTS, TEST_FONTS, dataset, first_character_canvas
from test_plate import (PROVINCE_MODEL, combine_highest_province_with_ocr,
                        first_character_candidate, ocr_latin_suffix, read_image)

ROOT = Path(__file__).resolve().parent.parent
CAPTURES = ROOT / 'src/competition/datasets/07_车辆车牌'


def load_frames(path):
    annotations = json.loads(path.read_text(encoding='utf8'))
    holdout = set(annotations['holdout_plates'])
    splits = {'train': [], 'holdout': [], 'reject': []}
    seen = set()
    for session, rows in annotations['sessions'].items():
        for index, number, box in rows:
            photos = list((CAPTURES / session / 'images').glob('%05d_*.png' % index))
            if len(photos) != 1 or photos[0] in seen:
                raise ValueError('找不到唯一原图：%s / %s' % (session, index))
            image = read_image(photos[0])
            left, top, right, bottom = box
            if not (0 <= left < right <= image.shape[1] and
                    0 <= top < bottom <= image.shape[0]):
                raise ValueError('整牌框超出原图：%s' % photos[0])
            if number == '学':
                split = 'reject'
            elif len(number) == 7 and number[0] in PROVINCES and number[1] in ALNUM[:24] and all(
                    character in ALNUM for character in number[2:]):
                split = 'holdout' if number in holdout else 'train'
            else:
                raise ValueError('不支持的车牌标注：%s' % number)
            seen.add(photos[0])
            splits[split].append((photos[0], image, number, box))
    if not splits['train'] or set(row[2] for row in splits['holdout']) != holdout or not holdout:
        raise ValueError('训练或留测号码不完整')
    return splits


def field_glyphs(rows):
    rng = np.random.RandomState(241124)
    point_counts = Counter(number for _, _, number, _ in rows)
    images, labels = [], []
    for _, image, number, box in rows:
        for repeat in range(80 // point_counts[number]):
            if repeat == 0:
                left, top, right, bottom = box
            else:
                offsets = rng.randint(-3, 4, 4)
                left = max(0, box[0] + offsets[0])
                top = max(0, box[1] + offsets[1])
                right = min(image.shape[1], box[2] + offsets[2])
                bottom = min(image.shape[0], box[3] + offsets[3])
            plate = image[top:bottom, left:right]
            canvas = first_character_canvas(plate)
            if canvas is None:
                raise ValueError('整牌框无法提取首字：%s' % number)
            images.append(canvas[None])
            labels.append(PROVINCES.index(number[0]))
    return TensorDataset(torch.from_numpy(np.stack(images)), torch.tensor(labels))


def compare(rows, models):
    result = []
    for path, image, number, box in rows:
        detection = detect_plate(image)
        auto_box = detection['bbox_xyxy'] if detection else None
        record = {'image': str(path.relative_to(ROOT)), 'truth': number, 'box': box,
                  'auto_box': auto_box, 'iou': box_iou(box, auto_box) if auto_box else 0.0}
        for key, crop_box in (('auto_crop', auto_box), ('manual_crop', box)):
            if crop_box is None:
                record[key] = None
                continue
            left, top, right, bottom = crop_box
            plate = image[top:bottom, left:right]
            latin, elapsed = ocr_latin_suffix(plate)
            record[key] = {'ocr_raw': latin, 'models': {}}
            for model_name, model in models.items():
                top_three = first_character_candidate(plate, model=model)
                final, hybrid = combine_highest_province_with_ocr(top_three, latin, elapsed)
                record[key]['models'][model_name] = {'top3': top_three, 'final': final,
                                                      'suffix': hybrid['latin_ocr_last_six']}
        result.append(record)
    return result


def counts(results, model_name, crop_key):
    model_results = [(row['truth'], row[crop_key]['models'][model_name] if row[crop_key] else {})
                     for row in results]
    return {'frames': len(model_results), 'plates': len(set(truth for truth, _ in model_results)),
            'province_top1': sum(bool(result.get('top3')) and
                                 result['top3'][0]['character'] == truth[0]
                                 for truth, result in model_results),
            'suffix_correct': sum(result.get('suffix') == truth[1:] for truth, result in model_results),
            'complete_correct': sum(result.get('final') == truth for truth, result in model_results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    torch.manual_seed(241124)
    splits = load_frames(args.annotations)
    validate_fonts(TRAIN_FONTS + TEST_FONTS, PROVINCES)
    synthetic = dataset(TRAIN_FONTS, 64, 241124)
    field = field_glyphs(splits['train'])
    synthetic_test = DataLoader(dataset(TEST_FONTS, 20, 241125), batch_size=128)
    training = DataLoader(ConcatDataset([synthetic, field]), batch_size=64, shuffle=True)
    model = CharacterCNN(len(PROVINCES))
    model.load_state_dict(torch.load(str(PROVINCE_MODEL.with_name('province_weights.pt')),
                                     map_location='cpu'))
    baseline = torch.jit.load(str(PROVINCE_MODEL), map_location='cpu').eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=.00020)
    criterion = nn.CrossEntropyLoss()
    print('训练原图 %d、留测原图 %d、拒识原图 %d；合成训练 %d、实拍增强 %d' %
          (len(splits['train']), len(splits['holdout']), len(splits['reject']),
           len(synthetic), len(field)), flush=True)
    for epoch in range(4):
        model.train()
        for images, labels in training:
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
        print('完成训练轮次 %d/4' % (epoch + 1), flush=True)
    model.eval()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), str(args.output / 'province_weights.pt'))
    export = args.output / 'province.torchscript.pt'
    torch.jit.trace(model, torch.zeros(1, 1, 48, 48)).save(str(export))
    candidate = torch.jit.load(str(export), map_location='cpu').eval()
    with torch.no_grad():
        sample = next(iter(synthetic_test))[0]
        reload_difference = (model(sample) - candidate(sample)).abs().max().item()
    models = {'baseline': baseline, 'candidate': candidate}
    holdout = compare(splits['holdout'], models)
    report = {'status': 'offline_candidate_not_enabled', 'character_set': PROVINCES,
              'annotations': str(args.annotations.resolve().relative_to(ROOT)),
              'train_plates': sorted(set(row[2] for row in splits['train'])),
              'train_frames': len(splits['train']), 'synthetic_train': len(synthetic),
              'augmented_train': len(field), 'epochs': 4, 'reload_max_abs_diff': reload_difference,
              'synthetic_holdout': {name: evaluate(reader, synthetic_test, PROVINCES)
                                    for name, reader in models.items()},
              'real_holdout': {crop: {name: counts(holdout, name, crop) for name in models}
                               for crop in ('auto_crop', 'manual_crop')},
              'field_rows': holdout, 'reject_rows': compare(splits['reject'], models),
              'seconds': round(time.monotonic() - start, 2)}
    (args.output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n',
                                             encoding='utf8')
    print(json.dumps(report['real_holdout'], ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
