#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Plate-shaped province glyph normalization and 34-class synthetic training.

Real test plates are never used for training.  Training fonts and camera-like
blur, compression and contrast vary independently of the complete plate text.
"""
import argparse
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

from character_synth import (CharacterCNN, PROVINCES, FONT_ROOT,
                             validate_fonts, evaluate)


TRAIN_FONTS = [
    FONT_ROOT / 'opentype/noto/NotoSansCJK-Regular.ttc',
    FONT_ROOT / 'opentype/noto/NotoSansCJK-Medium.ttc',
    FONT_ROOT / 'opentype/noto/NotoSansCJK-Bold.ttc',
    FONT_ROOT / 'opentype/noto/NotoSansCJK-Black.ttc',
    FONT_ROOT / 'truetype/arphic/ukai.ttc',
    FONT_ROOT / 'truetype/arphic/uming.ttc',
]
VALIDATION_FONTS = [
    FONT_ROOT / 'opentype/noto/NotoSerifCJK-Regular.ttc',
    FONT_ROOT / 'opentype/noto/NotoSerifCJK-Bold.ttc',
]
TEST_FONTS = [FONT_ROOT / 'truetype/droid/DroidSansFallbackFull.ttf']


def first_character_canvas(plate):
    """Extract the first glyph without including the following Latin letter.

    Standard Chinese plate glyphs occupy roughly the first sixth of the plate.
    The fixed crop is then stretched to the square presentation used by the
    synthetic training data.  This handles the narrow real plate font.
    """
    if plate is None or plate.ndim != 3 or plate.shape[2] != 3:
        return None
    height, width = plate.shape[:2]
    if width < 60 or height < 22:
        return None
    left = max(2, int(width * .02))
    right = max(left + 8, int(width * .16))
    top = max(2, int(height * .16))
    bottom = min(height - 2, int(height * .86))
    if right > width or bottom <= top:
        return None
    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    region = gray[top:bottom, left:right]
    if region.size == 0:
        return None
    # Blue/black plates have bright text; yellow/white plates have dark text.
    middle = gray[int(height * .25):int(height * .75),
                  int(width * .3):int(width * .7)]
    if middle.size and float(np.median(middle)) > 145:
        region = 255 - region
    threshold, mask = cv2.threshold(region, 0, 255,
                                    cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    coverage = float((mask > 0).mean())
    if coverage < .04 or coverage > .82:
        return None
    canvas = np.full((48, 48), .12, dtype=np.float32)
    square = cv2.resize(mask, (34, 34), interpolation=cv2.INTER_CUBIC)
    canvas[7:41, 7:41] = np.clip(square.astype(np.float32) / 255, 0, 1)
    return canvas


def render_training_glyph(character, font_path, rng, noise_rng):
    """Render a complete character, then simulate plate compression/camera blur."""
    base = rng.randint(20, 105)
    ink = rng.randint(170, 255)
    image = Image.new('L', (72, 72), color=base)
    font = ImageFont.truetype(str(font_path), rng.randint(37, 51))
    draw = ImageDraw.Draw(image)
    bounds = draw.textbbox((0, 0), character, font=font)
    x = (72 - (bounds[2] - bounds[0])) / 2 - bounds[0]
    y = (72 - (bounds[3] - bounds[1])) / 2 - bounds[1]
    draw.text((x, y), character, font=font, fill=ink)
    pixels = np.asarray(image, dtype=np.uint8)
    squeeze = rng.uniform(.55, 1.10)
    target_width = max(35, int(72 * squeeze))
    pixels = cv2.resize(pixels, (target_width, 72), interpolation=cv2.INTER_LINEAR)
    matrix = cv2.getRotationMatrix2D((target_width / 2, 36), rng.uniform(-6, 6), 1)
    matrix[0, 2] += rng.uniform(-2, 2)
    matrix[1, 2] += rng.uniform(-2, 2)
    pixels = cv2.warpAffine(pixels, matrix, (target_width, 72),
                            flags=cv2.INTER_LINEAR, borderValue=base)
    if rng.random() < .65:
        pixels = cv2.GaussianBlur(pixels, (3, 3), rng.uniform(.2, 1.0))
    small = rng.randint(25, 52)
    pixels = cv2.resize(pixels, (max(16, int(small * squeeze)), small),
                        interpolation=cv2.INTER_AREA)
    pixels = pixels.astype(np.float32)
    pixels += noise_rng.normal(0, rng.uniform(1, 9), pixels.shape)
    pixels = np.clip(pixels, 0, 255).astype(np.uint8)
    _, binary = cv2.threshold(pixels, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ys, xs = np.where(binary > 0)
    if not len(xs):
        raise ValueError('Rendered glyph disappeared: %s' % character)
    margin_x = rng.randint(1, 4)
    margin_y = rng.randint(1, 4)
    x1, x2 = max(0, int(xs.min()) - margin_x), min(pixels.shape[1], int(xs.max()) + margin_x + 1)
    y1, y2 = max(0, int(ys.min()) - margin_y), min(pixels.shape[0], int(ys.max()) + margin_y + 1)
    crop = binary[y1:y2, x1:x2]
    square = cv2.resize(crop, (34, 34), interpolation=cv2.INTER_CUBIC)
    canvas = np.full((48, 48), .12, dtype=np.float32)
    canvas[7:41, 7:41] = np.clip(square.astype(np.float32) / 255, 0, 1)
    return canvas[None]


def dataset(fonts, per_class, seed):
    rng = random.Random(seed)
    noise_rng = np.random.RandomState(seed)
    inputs, labels = [], []
    for index, character in enumerate(PROVINCES):
        for _ in range(per_class):
            font = rng.choice(fonts)
            inputs.append(render_training_glyph(character, font, rng, noise_rng))
            labels.append(index)
    order = noise_rng.permutation(len(labels))
    return TensorDataset(torch.from_numpy(np.asarray(inputs, np.float32)[order]),
                         torch.from_numpy(np.asarray(labels, np.int64)[order]))


def train(output, epochs, per_class, warm_start=None):
    validate_fonts(TRAIN_FONTS + VALIDATION_FONTS + TEST_FONTS, PROVINCES)
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(20261119)
    torch.set_num_threads(4)
    training = dataset(TRAIN_FONTS, per_class, 1101)
    validation = dataset(VALIDATION_FONTS, 20, 2202)
    testing = dataset(TEST_FONTS, 20, 3303)
    train_loader = DataLoader(training, batch_size=64, shuffle=True)
    validation_loader = DataLoader(validation, batch_size=128)
    testing_loader = DataLoader(testing, batch_size=128)
    model = CharacterCNN(len(PROVINCES))
    if warm_start is not None:
        model.load_state_dict(torch.load(str(warm_start), map_location='cpu'))
    optimizer = torch.optim.Adam(model.parameters(), lr=.00035 if warm_start else .001)
    loss_function = nn.CrossEntropyLoss()
    best_correct, best_weights, history = -1, None, []
    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        model.train()
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = loss_function(model(images), labels)
            loss.backward()
            optimizer.step()
        result = evaluate(model, validation_loader, PROVINCES)
        row = {'epoch': epoch, 'validation_correct': result['correct'],
               'validation_total': result['total']}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if result['correct'] > best_correct:
            best_correct = result['correct']
            best_weights = {name: value.detach().clone()
                            for name, value in model.state_dict().items()}
    model.load_state_dict(best_weights)
    model.eval()
    test_result = evaluate(model, testing_loader, PROVINCES)
    torch.save(model.state_dict(), str(output / 'province_weights.pt'))
    scripted = torch.jit.trace(model, torch.zeros(1, 1, 48, 48))
    scripted.save(str(output / 'province.torchscript.pt'))
    reloaded = torch.jit.load(str(output / 'province.torchscript.pt')).eval()
    with torch.no_grad():
        sample = testing[0][0].unsqueeze(0)
        reload_difference = float((model(sample) - reloaded(sample)).abs().max())
    report = {
        'status': 'synthetic_plate_glyph_candidate',
        'competition_ready': False,
        'character_set': PROVINCES,
        'train_fonts': [str(path) for path in TRAIN_FONTS],
        'validation_fonts': [str(path) for path in VALIDATION_FONTS],
        'test_fonts': [str(path) for path in TEST_FONTS],
        'train_images': len(training),
        'validation_images': len(validation),
        'test_images': len(testing),
        'best_validation_correct': best_correct,
        'test': test_result,
        'export_reload_max_abs_diff': reload_difference,
        'train_seconds': round(time.monotonic() - start, 2),
        'history': history,
        'real_plate_images_used_for_training': 0,
        'warm_start_weights': str(warm_start) if warm_start else None,
        'real_province_accuracy': None,
    }
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n',
                                        encoding='utf8')
    print('saved', output, 'test', test_result['correct'], '/', test_result['total'],
          'reload_diff', reload_difference, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--per-class', type=int, default=160)
    parser.add_argument('--warm-start', type=Path,
                        help='Existing province weights for short fine-tuning')
    arguments = parser.parse_args()
    if arguments.epochs < 1 or arguments.per_class < 1:
        parser.error('epochs and per-class must be positive')
    train(arguments.output, arguments.epochs, arguments.per_class,
          arguments.warm_start)
