#!/usr/bin/env python3
"""Train the standalone seven-glyph candidate without updating competition defaults."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from character_synth import ALNUM_TRAIN_FONTS, ALNUM_TEST_FONTS, validate_fonts
from fit_field_provinces import ROOT, load_frames
from plate_candidate import (ALNUM, CHARACTERS, HERE, MIN_GLYPH_SCORE, MODEL, PROVINCES,
                             analyze, normalize_glyph, panel_candidates)
from plate_detector import box_iou
from province_plate import TRAIN_FONTS, TEST_FONTS

ANNOTATIONS = HERE / 'field_checks/20261124_province_retrain/annotations.json'
OTHER_HAN = '国民福文明中南州北西安市海山江田东'
REJECT = len(CHARACTERS)
REVIEWED_SLOTS = {
    ('1号车位', 4): tuple(range(6)),
    ('2号车位', 94): tuple(range(1, 7)),
    ('2号车位', 149): tuple(range(1, 7)),
    ('3号车位', 4): (),
    ('3号车位', 6): tuple(range(1, 6)),
    ('3号车位', 7): (),
    ('3号车位', 8): (),
    ('3号车位', 10): (),
}


class GlyphReader(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.AvgPool2d(2),
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(24, 40, 3, padding=1), nn.BatchNorm2d(40), nn.ReLU(),
            nn.Flatten(), nn.Linear(40 * 36, REJECT + 1),
        )


@lru_cache(maxsize=16)
def font_at_size(path):
    return ImageFont.truetype(str(path), 52)


@lru_cache(maxsize=768)
def template(character, path):
    font = font_at_size(path)
    image = Image.new('L', (80, 80))
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = draw.textbbox((0, 0), character, font=font)
    draw.text((40 - (left + right) / 2, 40 - (top + bottom) / 2), character, font=font, fill=255)
    return np.asarray(image)


def rendered(character, fonts, rng):
    glyph = template(character, rng.choice(fonts))
    affine = cv2.getRotationMatrix2D((40, 40), rng.uniform(-8, 8), 1.)
    affine[0, 1] += rng.uniform(-.17, .17)
    glyph = cv2.warpAffine(glyph, affine, (80, 80))
    if rng.random() < .7:
        glyph = cv2.GaussianBlur(glyph, (5, 5), rng.uniform(.5, 1.7))
    glyph = cv2.resize(glyph, (rng.randint(20, 50), rng.randint(30, 65)), interpolation=cv2.INTER_AREA)
    return normalize_glyph((glyph > rng.randint(77, 161)).astype(np.uint8) * 255)


def synthetic_examples(per_class, seed, heldout_fonts=False):
    rng = random.Random(seed)
    han_fonts = TEST_FONTS if heldout_fonts else TRAIN_FONTS[:4]
    latin_fonts = ALNUM_TEST_FONTS if heldout_fonts else ALNUM_TRAIN_FONTS
    validate_fonts(han_fonts, PROVINCES + OTHER_HAN)
    validate_fonts(latin_fonts, ALNUM)
    images, labels = [], []
    for index, character in enumerate(CHARACTERS):
        fonts = han_fonts if index < len(PROVINCES) else latin_fonts
        for _ in range(per_class):
            images.append(rendered(character, fonts, rng))
            labels.append(index)
    for _ in range(4 * per_class):
        if rng.random() < .6:
            image = rendered(rng.choice(OTHER_HAN), han_fonts, rng)
        else:
            mask = np.zeros((40, 40), np.uint8)
            for _ in range(rng.randint(1, 4)):
                coordinates = [rng.randint(0, 39) for _ in range(4)]
                cv2.line(mask, tuple(coordinates[:2]), tuple(coordinates[2:]), 255, rng.randint(1, 13))
            image = normalize_glyph(mask)
        images.append(image)
        labels.append(REJECT)
    return images, labels


def field_examples(rows):
    sources = defaultdict(list)
    records = []
    for path, image, number, box in rows:
        slot = path.parents[2].name
        positions = REVIEWED_SLOTS.get((slot, int(path.name.split('_')[0])), tuple(range(7)))
        if not positions:
            continue
        matches = [candidate for candidate in panel_candidates(image, include_dark=False)
                   if box_iou(box, candidate['box']) >= .70]
        if not matches:
            raise ValueError('审核通过的帧找不到对应牌面：%s' % path)
        best = max(matches, key=lambda candidate: candidate['geometry_score'])
        records.append({'image': str(path.relative_to(ROOT)), 'plate': number, 'slots': positions})
        for position in positions:
            index = CHARACTERS.index(number[position])
            sources[index].append(best['glyphs'][position])

    rng = np.random.RandomState(241124)
    images, labels = [], []
    for index, glyphs in sources.items():
        for glyph in glyphs:
            images.append(glyph)
            labels.append(index)
            for _ in range(min(30, 120 // len(glyphs))):
                mask = (glyph[0] > .5).astype(np.uint8) * 255
                affine = cv2.getRotationMatrix2D((24, 24), rng.uniform(-7, 7), rng.uniform(.89, 1.09))
                affine[0, 1] += rng.uniform(-.14, .14)
                mask = cv2.warpAffine(mask, affine, (48, 48))
                if rng.rand() < .6:
                    mask = cv2.GaussianBlur(mask, (3, 3), rng.uniform(.3, 1.0))
                mask = (mask > rng.randint(89, 176)).astype(np.uint8) * 255
                images.append(normalize_glyph(mask))
                labels.append(index)
    return images, labels, records


def blue_examples(labels_path, exclude=()):
    """11-25 蓝底白字实拍（plate_candidate 预览 S 保存的 source.png），按号码给真值；exclude 的号码留出不训练。"""
    rng = np.random.RandomState(241125)
    images, labels, records = [], [], []
    for item in json.loads(Path(labels_path).read_text(encoding='utf8')):
        if item['plate'] in exclude:
            continue
        image = cv2.imread(str(HERE / item['image']))
        options = [o for o in panel_candidates(image) if len(o['glyphs']) == 7]
        if item.get('bbox'):
            options = [o for o in options if box_iou(item['bbox'], o['box']) >= .5]
        if not options:
            continue
        best = max(options, key=lambda o: o['geometry_score'])
        records.append({'image': item['image'], 'plate': item['plate'], 'slots': list(range(7))})
        for position, character in enumerate(item['plate']):
            glyph = best['glyphs'][position]
            for k in range(25):
                if k == 0:
                    images.append(glyph)
                else:
                    mask = (glyph[0] > .5).astype(np.uint8) * 255
                    affine = cv2.getRotationMatrix2D((24, 24), rng.uniform(-6, 6), rng.uniform(.9, 1.08))
                    affine[0, 1] += rng.uniform(-.12, .12)
                    mask = cv2.warpAffine(mask, affine, (48, 48))
                    if rng.rand() < .6:
                        mask = cv2.GaussianBlur(mask, (3, 3), rng.uniform(.3, 1.0))
                    mask = (mask > rng.randint(89, 176)).astype(np.uint8) * 255
                    images.append(normalize_glyph(mask))
                labels.append(CHARACTERS.index(character))
    return images, labels, records


def tensors(images, labels):
    return TensorDataset(torch.from_numpy(np.stack(images)), torch.tensor(labels))


def replay(rows, model):
    records = []
    for path, image, number, box in rows:
        started = time.monotonic()
        result = analyze(image, model)
        records.append({'image': str(path.relative_to(ROOT)), 'truth': number, **result,
                        'box_iou': round(box_iou(box, result['bbox']), 4) if result['bbox'] else 0.,
                        'elapsed_s': round(time.monotonic() - started, 4)})
    return records


def summarize(rows):
    localized = [record for record in rows if record['box_iou'] >= .70]
    return {'frames': len(rows), 'numbers': len({record['truth'] for record in rows}),
            'localized_iou_ge_0_70': len(localized),
            'province_candidate': sum(record['candidate'][0] == record['truth'][0] for record in localized),
            'suffix_candidate': sum(record['candidate'][1:] == record['truth'][1:] for record in localized),
            'exact': sum(record['plate'] == record['truth'] for record in rows),
            'rejected': sum(record['plate'] is None for record in rows),
            'wrong_emitted': sum(record['plate'] not in (None, record['truth']) for record in rows)}


def train(output, epochs, per_class, blue_labels=None, exclude_blue=(), narrow=False):
    import plate_candidate
    plate_candidate.NARROW_GLYPHS = narrow
    globals()['normalize_glyph'] = plate_candidate.normalize_glyph
    if output.exists():
        raise FileExistsError(str(output))
    started = time.monotonic()
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    torch.manual_seed(241124)
    splits = load_frames(ANNOTATIONS)
    field_images, field_labels, records = field_examples(splits['train'])
    print('实拍字形：%d个原字形，%d个含增强样本' % (sum(len(row['slots']) for row in records), len(field_images)), flush=True)
    if blue_labels:
        blue_images, blue_labels_, blue_records = blue_examples(blue_labels, exclude_blue)
        field_images, field_labels = field_images + blue_images, field_labels + blue_labels_
        records = records + blue_records
        print('蓝底实拍：%d帧，%d个含增强样本（留出 %s）' % (len(blue_records), len(blue_images), ','.join(exclude_blue) or '无'), flush=True)
    synthetic_images, synthetic_labels = synthetic_examples(per_class, 241124)
    tests = tensors(*synthetic_examples(16, 241125, heldout_fonts=True))
    data = tensors(synthetic_images + field_images, synthetic_labels + field_labels)
    loader = DataLoader(data, batch_size=96, shuffle=True)
    model = GlyphReader()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=.0002)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(epochs):
        model.train()
        losses = []
        for images, labels in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        model.eval()
        with torch.no_grad():
            predicted = torch.cat([model(images).argmax(dim=1) for images, _ in DataLoader(tests, batch_size=96)])
        truth = tests.tensors[1]
        stats = {'epoch': epoch + 1, 'loss': round(float(np.mean(losses)), 4)}
        for group, low, high in (('province', 0, len(PROVINCES)), ('letter', len(PROVINCES), REJECT - 10),
                                 ('digit', REJECT - 10, REJECT), ('reject', REJECT, REJECT + 1)):
            group_mask = (truth >= low) & (truth < high)
            stats[group] = [int(((predicted == truth) & group_mask).sum()), int(group_mask.sum())]
        history.append(stats)
        print(stats, flush=True)

    output.mkdir(parents=True, exist_ok=False)
    scripted = torch.jit.script(model.eval())
    weights = output / MODEL.name
    scripted.save(str(weights))
    (output / 'glyph_norm.json').write_text(json.dumps({'narrow': narrow}) + '\n')
    loaded = torch.jit.load(str(weights), map_location='cpu').eval()
    with torch.no_grad():
        examples = tests.tensors[0][:96]
        reload_max_diff = float((model(examples) - loaded(examples)).abs().max())
    training = replay(splits['train'], loaded)
    holdout = replay(splits['holdout'], loaded)
    reject = replay(splits['reject'], loaded)
    report = {'characters': CHARACTERS, 'reject_index': REJECT, 'minimum_score': MIN_GLYPH_SCORE,
              'synthetic_training_examples': len(synthetic_labels), 'field_training_examples': len(field_labels),
              'field_sources': records, 'font_history': history, 'reload_max_diff': reload_max_diff,
              'training': summarize(training), 'holdout': summarize(holdout),
              'training_rows': training, 'holdout_rows': holdout, 'reject_rows': reject,
              'holdout_note': '按完整号码隔离字形训练；同批场地开发回放，不是独立实车或比赛准确率。',
              'elapsed_s': round(time.monotonic() - started, 2)}
    (output / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
    print('训练回放：%s；留测：%s' % (report['training'], report['holdout']))
    print('报告：%s' % (output / 'report.json'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=MODEL.parent)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--per-class', type=int, default=85)
    parser.add_argument('--blue-labels', type=Path, help='蓝底实拍真值 JSON')
    parser.add_argument('--exclude-blue', default='', help='留出不训练的蓝底号码，逗号分隔')
    parser.add_argument('--narrow', action='store_true', help='细长字保持宽度（需同时用于推理）')
    args = parser.parse_args()
    train(args.output, args.epochs, args.per_class, args.blue_labels,
          tuple(x for x in args.exclude_blue.split(',') if x), args.narrow)
