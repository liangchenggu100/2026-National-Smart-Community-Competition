#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Legacy whole-name classifier, with an optional unrestricted Chinese OCR reader."""
import argparse
from collections import Counter
import datetime
import json
from pathlib import Path
import tempfile
import time

import detector as core
import cv2
import numpy as np
import torch
from torch import nn

NAMES = tuple(name + '大厦' for name in
              '天悦 明辉 星河 金茂 华盛 瑞丰 嘉禾 恒安 宏远 华府 云鼎 盛景 '
              '锦程 启明 鸿瑞 嘉和 华鑫 锦华 锦绣 华庭 瑞景 金辉 宏泰 云锦'.split())
WIDTH, HEIGHT = 112, 36
# Historical whole-name training: extra photographed names are listed one per line.
# Random two-character prefixes require character recognition, not this finite list.
EXTRA_FILE = Path(__file__).resolve().parent / 'building_names_extra.txt'


def extra_names():
    if not EXTRA_FILE.exists():
        return ()
    names = []
    for line in EXTRA_FILE.read_text(encoding='utf-8').splitlines():
        name = line.strip()
        if name and not name.startswith('#'):
            name = name if name.endswith('大厦') else name + '大厦'
            if name not in NAMES and name not in names:
                names.append(name)
    return tuple(names)


def all_names():
    return NAMES + extra_names()


def crop_nameplate(frame, box):
    x1, y1, x2, y2 = box
    extra_x, extra_y = .07 * (x2 - x1), .13 * (y2 - y1)
    left, top = np.floor([x1 - extra_x, y1 - extra_y]).astype(int)
    right, bottom = np.ceil([x2 + extra_x, y2 + extra_y]).astype(int)
    roi = frame[max(0, top):bottom, max(0, left):right]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)


def perturb(frame, box, rng):
    w, h = box[2] - box[0], box[3] - box[1]
    jitter = rng.uniform(-1, 1, 4) * [w * .08, h * .19, w * .08, h * .19]
    patch = crop_nameplate(frame, np.asarray(box) + jitter)
    corners = np.float32([[0, 0], [WIDTH-1, 0], [WIDTH-1, HEIGHT-1], [0, HEIGHT-1]])
    warped = np.float32(corners + rng.uniform(-1, 1, (4, 2)) * [WIDTH * .04, HEIGHT * .10])
    patch = cv2.warpPerspective(patch, cv2.getPerspectiveTransform(corners, warped),
                                (WIDTH, HEIGHT), borderMode=cv2.BORDER_REPLICATE)
    if rng.rand() < .35:
        patch = cv2.GaussianBlur(patch, (3, 3), rng.uniform(.3, 1.2))
    if STRONG_AUGMENT:
        patch = strong_augment(patch, rng)
    return np.uint8(np.clip(patch * rng.uniform(.68, 1.2) + rng.uniform(-25, 32), 0, 255))


STRONG_AUGMENT = False


def strong_augment(patch, rng):
    """11-24 夜：巡航视角名牌更小、更斜、更糊；模拟距离/角度/光线的细微变化以泛化。"""
    patch = patch.astype(np.float32)
    if rng.rand() < .5:                       # 远处名牌像素少：先缩小再放大
        f = rng.uniform(.35, .8)
        small = cv2.resize(patch, (max(8, int(WIDTH * f)), max(4, int(HEIGHT * f))), interpolation=cv2.INTER_AREA)
        patch = cv2.resize(small, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    if rng.rand() < .4:                       # 小角度旋转（名牌没贴正/车头偏几度）
        m = cv2.getRotationMatrix2D((WIDTH / 2, HEIGHT / 2), rng.uniform(-4, 4), 1.0)
        patch = cv2.warpAffine(patch, m, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REPLICATE)
    if rng.rand() < .25:                      # 行驶/停车抖动的横向运动模糊
        k = int(rng.choice([3, 5]))
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        patch = cv2.filter2D(patch, -1, kernel)
    if rng.rand() < .4:                       # 光照不均：一侧亮一侧暗
        ramp = np.linspace(rng.uniform(-30, 0), rng.uniform(0, 30), WIDTH, dtype=np.float32)
        patch = patch + (ramp if rng.rand() < .5 else ramp[::-1])[None, :]
    if rng.rand() < .4:                       # 曝光 gamma
        patch = 255.0 * np.power(np.clip(patch, 0, 255) / 255.0, rng.uniform(.6, 1.6))
    if rng.rand() < .4:                       # 传感器噪声
        patch = patch + rng.normal(0, rng.uniform(2, 8), patch.shape)
    if rng.rand() < .3:                       # JPEG 压缩
        ok, enc = cv2.imencode('.jpg', np.uint8(np.clip(patch, 0, 255)), [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(35, 80))])
        patch = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    return patch


def patches_tensor(patches):
    return torch.from_numpy(np.asarray(patches, dtype=np.float32)).unsqueeze(1).div_(255)


def read_name(model, metadata, frame, box):
    if metadata.get('format') == 'building_name_han_glyph_v1':
        from building_name_glyph import read_name as read_glyph_name
        return read_glyph_name(model, metadata, frame, box)
    if metadata.get('format') == 'building_name_chinese_ocr_v1':
        from building_name_ocr import read_name as read_chinese_name
        return read_chinese_name(frame, box, metadata)
    crops = [crop_nameplate(frame, box)]
    agreement_score = metadata.get('crop_agreement_minimum')
    if agreement_score is not None:
        # A smaller crop and a slightly recentered crop test sensitivity to the detector box.
        x, y, right, bottom = box
        span = np.array([right-x, bottom-y, right-x, bottom-y])
        for offsets in ([.025, .05, -.025, -.05], [-.025, .04, -.025, .04]):
            crops.append(crop_nameplate(frame, np.asarray(box) + span * offsets))
    with torch.no_grad():
        scores, classes = torch.topk(model(patches_tensor(crops)).softmax(1), 2, dim=1)
    top, second = scores[0].tolist()
    candidate = metadata['names'][int(classes[0, 0])]
    accepted = top >= metadata['minimum_score'] and top - second >= metadata['minimum_margin']
    result = dict(candidate=candidate, score=top, margin=top - second)
    if agreement_score is not None:
        alternatives = [dict(candidate=metadata['names'][index], score=score) for index, score
                        in zip(classes[1:, 0].tolist(), scores[1:, 0].tolist())]
        result['crop_checks'] = alternatives
        result['crop_agreement'] = all(check['candidate'] == candidate and check['score'] >= agreement_score
                                       for check in alternatives)
        accepted = accepted and result['crop_agreement']
    result['name'] = candidate if accepted else None
    return result


def load_reader(directory):
    metadata = json.loads((directory / 'model.json').read_text())
    if metadata.get('format') == 'building_name_han_glyph_v1':
        from building_name_glyph import load_reader as load_glyph_reader
        return load_glyph_reader(directory)
    if metadata.get('format') == 'building_name_chinese_ocr_v1':
        from building_name_ocr import validate_metadata
        validate_metadata(metadata)
        return None, metadata
    if tuple(metadata['names'][:len(NAMES)]) != NAMES or metadata['input_size'] != [WIDTH, HEIGHT]:
        raise ValueError('楼名模型类别或输入尺寸不匹配')
    model = torch.jit.load(str(directory / 'model.torchscript.pt'), map_location='cpu').eval()
    return model, metadata


def targets_names(targets, names):
    return [names[t] for t in set(targets)]


def train(annotations, epochs, field_review=None, previous=None):
    started = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    cv2.setNumThreads(1)
    rng = np.random.RandomState(42)
    data = core.load_data(annotations)
    counts = Counter(item['building_name'] for item in data['images'])
    if set(counts) != set(NAMES):
        raise ValueError('旧整名分类器续训清单必须保留原24个历史楼名')
    names = all_names()
    patches, targets, originals = [], [], []
    for item in data['images']:
        frame = cv2.imread(item['image'])
        box, = [o['bbox'] for o in item['objects'] if o['label'] == 'nameplate']
        target = names.index(item['building_name'])
        original = crop_nameplate(frame, box)
        originals.append(original)
        # Balance rare names without changing the source label or reusing whole scenes.
        copies = 72 // counts[item['building_name']]
        patches.append(original)
        patches.extend(perturb(frame, box, rng) for _ in range(copies - 1))
        targets.extend([target] * copies)
    corrections = []
    if field_review:
        review = json.loads(field_review.read_text())
        if review.get('format') != 'building_name_field_review_v1':
            raise ValueError('楼名现场复核格式无效')
        seen = {item['sha256'] for item in data['images']}
        for item in review['images']:
            if item['use'] != 'correction':
                continue
            frame = cv2.imread(item['image'])
            box = item['nameplate_bbox']
            x1, y1, x2, y2 = box
            digest = core.sha(item['image'])
            if (item['reviewed'] is not True or digest != item['sha256'] or digest in seen
                    or frame is None or not (0 <= x1 < x2 <= frame.shape[1]
                                             and 0 <= y1 < y2 <= frame.shape[0])):
                raise ValueError('楼名纠错图片或框未通过检查：' + item['image'])
            seen.add(digest)
            if item['building_name'] not in names:
                raise ValueError('复核清单里的楼名不在类别里（新楼名要写进 building_names_extra.txt）：' + item['building_name'])
            target = names.index(item['building_name'])
            patches.append(crop_nameplate(frame, box))
            patches.extend(perturb(frame, box, rng) for _ in range(31))
            targets.extend([target] * 32)
            corrections.append(dict(image=item['image'], sha256=digest, building_name=item['building_name']))
    inputs = patches_tensor(patches)
    truth = torch.tensor(targets)
    model = nn.Sequential(
        nn.Conv2d(1, 12, 3, padding=1), nn.BatchNorm2d(12), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(12, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(24, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * (HEIGHT // 8) * (WIDTH // 8), 96), nn.ReLU(),
        nn.Dropout(.2), nn.Linear(96, len(names)))
    missing = [name for name in names[len(NAMES):] if name not in set(targets_names(targets, names))]
    if missing:
        raise ValueError('新楼名没有任何样本：' + '、'.join(missing))
    lr = .0015
    if previous:
        trained, _ = load_reader(previous)
        state = trained.state_dict()
        mine = model.state_dict()
        for key, value in state.items():
            if mine[key].shape == value.shape:
                mine[key] = value
            else:                                   # 新增楼名：最后一层只拷贝已有类别的行，新类别从头学
                rows = min(value.shape[0], mine[key].shape[0])
                mine[key][:rows] = value[:rows]
        model.load_state_dict(mine, strict=True)
        lr = .0007
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=lr/10)
    for epoch in range(epochs):
        correct = 0
        for indices in torch.randperm(len(inputs)).split(64):
            prediction = model(inputs[indices])
            loss = nn.functional.cross_entropy(prediction, truth[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            correct += int((prediction.argmax(1) == truth[indices]).sum())
        schedule.step()
        if (epoch+1) % 5 == 0:
            print('楼名训练 %d/%d：%d/%d' % (epoch+1, epochs, correct, len(inputs)), flush=True)
    model.eval()
    real = patches_tensor(originals)
    with torch.no_grad():
        expected = model(real)
        artifact = torch.jit.trace(model, real[:1])
        root = core.HERE / 'models' / 'building_name'
        root.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_'),
                                          dir=str(root)))
        path = directory / 'model.torchscript.pt'
        artifact.save(str(path))
        reload_error = float((torch.jit.load(str(path))(real) - expected).abs().max())
        if reload_error > 1e-5:
            raise ValueError('楼名模型重载结果不一致')
    correct = sum(names[index] == item['building_name']
                  for index, item in zip(expected.argmax(1).tolist(), data['images']))
    core.write_json(directory / 'model.json', dict(
        names=list(names), input_size=[WIDTH, HEIGHT], minimum_score=.65, minimum_margin=.25,
        annotations=str(annotations.resolve()), annotations_sha256=core.sha(annotations),
        observations=dict(counts), images=len(originals), training_crops=len(inputs), epochs=epochs,
        corrections=corrections, field_review=str(field_review.resolve()) if field_review else None,
        resumed_from=str(previous.resolve()) if previous else None, strong_augment=STRONG_AUGMENT,
        manual_box_replay_correct=correct, max_reload_logit_error=reload_error,
        elapsed_s=time.monotonic()-started, independent_test=False))
    print('楼名人工框回放 %d/%d；模型 %s' % (correct, len(real), directory), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('annotations', type=Path)
    parser.add_argument('--epochs', type=int, default=35)
    parser.add_argument('--field-review', type=Path, help='只纳入逐张复核并标为 correction 的名牌裁图')
    parser.add_argument('--resume-model', type=Path)
    parser.add_argument('--strong-augment', action='store_true', help='更强的距离/角度/光线扰动（11-24 巡航视角泛化）')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs 必须大于 0')
    STRONG_AUGMENT = args.strong_augment
    train(args.annotations, args.epochs, args.field_review, args.resume_model)
