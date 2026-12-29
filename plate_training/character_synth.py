#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train isolated plate glyph prototypes from generated characters.

Synthetic results are a software check only. No competition photos or test plate
numbers are read by this script, and the resulting model is not enabled in ROS.
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


PROVINCES = '京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼港澳台'
assert len(PROVINCES) == len(set(PROVINCES)) == 34
ALNUM = 'ABCDEFGHJKLMNPQRSTUVWXYZ0123456789'
assert len(ALNUM) == len(set(ALNUM)) == 34
CHARSETS = {'province': PROVINCES, 'alnum': ALNUM}
FONT_ROOT = Path('/usr/share/fonts')
TRAIN_FONTS = [
    FONT_ROOT / 'opentype/noto/NotoSansCJK-Regular.ttc',
    FONT_ROOT / 'opentype/noto/NotoSansCJK-Medium.ttc',
    FONT_ROOT / 'opentype/noto/NotoSansCJK-Bold.ttc',
    FONT_ROOT / 'opentype/noto/NotoSansCJK-Black.ttc',
]
VALIDATION_FONTS = [
    FONT_ROOT / 'opentype/noto/NotoSerifCJK-Regular.ttc',
    FONT_ROOT / 'opentype/noto/NotoSerifCJK-Bold.ttc',
]
TEST_FONTS = [FONT_ROOT / 'truetype/droid/DroidSansFallbackFull.ttf']
ALNUM_TRAIN_FONTS = [
    FONT_ROOT / 'opentype/noto/NotoSansCJK-Regular.ttc',
    FONT_ROOT / 'opentype/noto/NotoSansCJK-Bold.ttc',
    FONT_ROOT / 'truetype/liberation/LiberationSans-Regular.ttf',
    FONT_ROOT / 'truetype/liberation/LiberationSans-Bold.ttf',
    FONT_ROOT / 'truetype/dejavu/DejaVuSans-Bold.ttf',
]
ALNUM_VALIDATION_FONTS = [
    FONT_ROOT / 'opentype/noto/NotoSerifCJK-Regular.ttc',
    FONT_ROOT / 'truetype/liberation/LiberationMono-Regular.ttf',
]
ALNUM_TEST_FONTS = [
    FONT_ROOT / 'truetype/dejavu/DejaVuSansMono-Bold.ttf',
    FONT_ROOT / 'truetype/ttf-bitstream-vera/VeraBd.ttf',
    FONT_ROOT / 'truetype/liberation/LiberationSansNarrow-Regular.ttf',
]
SIZE = 48


def validate_fonts(fonts, characters):
    """Reject fonts that render multiple requested characters as one missing glyph."""
    for font_path in fonts:
        if not font_path.is_file():
            raise FileNotFoundError(str(font_path))
        font = ImageFont.truetype(str(font_path), 42)
        seen = {}
        for character in characters:
            mask = font.getmask(character)
            digest = hashlib.sha256(bytes(mask) + str(mask.size).encode('ascii')).hexdigest()
            if digest in seen:
                raise ValueError('Font renders %s and %s identically: %s' %
                                 (seen[digest], character, font_path))
            seen[digest] = character


def render_glyph(character, font_path, rng, mild=False):
    """Return a normalized grayscale 48x48 crop of one rendered glyph."""
    if not font_path.is_file():
        raise FileNotFoundError(str(font_path))
    canvas_size = 72
    base_color = rng.randint(12, 55) if not mild else 35
    ink_color = rng.randint(205, 255) if not mild else 245
    canvas = Image.new('L', (canvas_size, canvas_size), color=base_color)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(str(font_path), rng.randint(33, 49) if not mild else 42)
    bounds = draw.textbbox((0, 0), character, font=font)
    width, height = bounds[2] - bounds[0], bounds[3] - bounds[1]
    jitter = 0 if mild else 4
    x = (canvas_size - width) / 2 - bounds[0] + rng.randint(-jitter, jitter)
    y = (canvas_size - height) / 2 - bounds[1] + rng.randint(-jitter, jitter)
    draw.text((x, y), character, font=font, fill=ink_color)
    angle = rng.uniform(-8, 8) if not mild else rng.uniform(-2, 2)
    canvas = canvas.rotate(angle, resample=Image.BICUBIC, fillcolor=base_color)
    image = canvas.crop((8, 8, 64, 64))
    lower_resolution = rng.randint(25, 47) if not mild else rng.randint(37, 46)
    image = image.resize((lower_resolution, lower_resolution), Image.BILINEAR)
    image = image.resize((SIZE, SIZE), Image.BICUBIC)
    if not mild and rng.random() < .4:
        image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(.15, .9)))
    pixels = np.asarray(image, dtype=np.float32).copy()
    noise = 2 if mild else rng.uniform(1, 8)
    pixels += np.random.RandomState(rng.randint(0, 2**31 - 1)).normal(0, noise, pixels.shape)
    pixels = np.clip(pixels, 0, 255) / 255.0
    return pixels[None, :, :]


def make_dataset(fonts, per_class, seed, mild=False, characters=PROVINCES):
    rng = random.Random(seed)
    inputs, targets = [], []
    for target, character in enumerate(characters):
        for _ in range(per_class):
            font = rng.choice(fonts)
            inputs.append(render_glyph(character, font, rng, mild=mild))
            targets.append(target)
    permutation = np.random.RandomState(seed).permutation(len(targets))
    x = torch.from_numpy(np.stack(inputs).astype(np.float32)[permutation])
    y = torch.from_numpy(np.asarray(targets, dtype=np.int64)[permutation])
    return TensorDataset(x, y)


class CharacterCNN(nn.Module):
    def __init__(self, class_count=len(PROVINCES)):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
        )
        self.classifier = nn.Linear(128, class_count)

    def forward(self, x):
        return self.classifier(self.features(x))


@torch.no_grad()
def evaluate(model, loader, characters=PROVINCES):
    model.eval()
    correct, total = 0, 0
    per_class_correct = [0] * len(characters)
    per_class_total = [0] * len(characters)
    for images, labels in loader:
        predicted = model(images).argmax(dim=1)
        correct += int((predicted == labels).sum())
        total += len(labels)
        for truth, prediction in zip(labels.tolist(), predicted.tolist()):
            per_class_total[truth] += 1
            per_class_correct[truth] += int(truth == prediction)
    return {'correct': correct, 'total': total, 'accuracy': correct / total,
            'per_class_correct': per_class_correct, 'per_class_total': per_class_total}


def train(output, epochs, per_class, charset):
    output.mkdir(parents=True, exist_ok=False)
    characters = CHARSETS[charset]
    model_stem = 'province' if charset == 'province' else 'alnum'
    if charset == 'province':
        train_fonts, validation_fonts, test_fonts = TRAIN_FONTS, VALIDATION_FONTS, TEST_FONTS
    else:
        train_fonts = ALNUM_TRAIN_FONTS
        validation_fonts = ALNUM_VALIDATION_FONTS
        test_fonts = ALNUM_TEST_FONTS
    validate_fonts(train_fonts + validation_fonts + test_fonts, characters)
    torch.manual_seed(20261118)
    torch.set_num_threads(4)
    train_data = make_dataset(train_fonts, per_class, 1101, characters=characters)
    validation_data = make_dataset(validation_fonts, 20, 2202, mild=True, characters=characters)
    test_data = make_dataset(test_fonts, 20, 3303, mild=True, characters=characters)
    train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
    validation_loader = DataLoader(validation_data, batch_size=128)
    test_loader = DataLoader(test_data, batch_size=128)
    model = CharacterCNN(len(characters))
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    loss_fn = nn.CrossEntropyLoss()
    best_validation = -1
    history = []
    start = time.monotonic()
    best_weights = None
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(labels)
        validation = evaluate(model, validation_loader, characters)
        row = {'epoch': epoch, 'train_loss': total_loss / len(train_data),
               'validation_correct': validation['correct'],
               'validation_total': validation['total']}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if validation['correct'] > best_validation:
            best_validation = validation['correct']
            best_weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_weights)
    test = evaluate(model, test_loader, characters)
    elapsed = round(time.monotonic() - start, 2)
    torch.save(model.state_dict(), str(output / (model_stem + '_weights.pt')))
    model.eval()
    scripted = torch.jit.trace(model, torch.zeros(1, 1, SIZE, SIZE))
    scripted.save(str(output / (model_stem + '.torchscript.pt')))
    reloaded = torch.jit.load(str(output / (model_stem + '.torchscript.pt')))
    with torch.no_grad():
        sample = test_data[0][0].unsqueeze(0)
        reload_diff = float((model(sample) - reloaded(sample)).abs().max())
    report = {
        'status': 'synthetic_prototype_only',
        'competition_ready': False,
        'charset': charset,
        'character_set': characters,
        'character_count': len(characters),
        'train_fonts': [str(path) for path in train_fonts],
        'validation_fonts': [str(path) for path in validation_fonts],
        'test_fonts': [str(path) for path in test_fonts],
        'train_images': len(train_data),
        'validation_images': len(validation_data),
        'test_images': len(test_data),
        'best_validation_correct': best_validation,
        'test': test,
        'export_reload_max_abs_diff': reload_diff,
        'train_seconds': elapsed,
        'history': history,
        'real_province_plate_images': 0,
        'independent_real_accuracy': None,
    }
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(output), 'test_correct': test['correct'],
                      'test_total': test['total'], 'train_seconds': elapsed,
                      'reload_max_abs_diff': reload_diff}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--per-class', type=int, default=100)
    parser.add_argument('--charset', choices=sorted(CHARSETS), default='province')
    args = parser.parse_args()
    if args.epochs < 1 or args.per_class < 1:
        parser.error('--epochs and --per-class must be positive')
    train(args.output, args.epochs, args.per_class, args.charset)


if __name__ == '__main__':
    main()
