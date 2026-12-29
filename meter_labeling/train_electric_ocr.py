#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train an isolated digit OCR candidate from annotated digital meter screens."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import re
import tempfile
import uuid

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_ANNOTATIONS = (HERE / 'electric_labels' /
                       '20261119_162714_r3hjjt13_c57fead4d3' / 'annotations.json')
WINDOW_SIZE = (32, 40)
DIGITS = '0123456789'
DIGIT_X_RANGES = ((0.02, 0.25), (0.25, 0.48), (0.48, 0.70), (0.72, 0.99))
VALUE_PATTERN = re.compile(r'^\d{3}\.\d$')
SVM_C = 3.0
SVM_GAMMA_MULTIPLIER = 20.0
SEGMENTS = {
    '0': 'ab cdef'.replace(' ', ''), '1': 'bc', '2': 'abged',
    '3': 'abgcd', '4': 'fgbc', '5': 'afgcd', '6': 'afgecd',
    '7': 'abc', '8': 'abcdefg', '9': 'abfgcd',
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp',
                                     dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_dataset(annotation_path):
    annotation_path = Path(annotation_path).resolve()
    data = json.loads(annotation_path.read_text(encoding='utf-8'))
    source = Path(data['source'])
    manifest = {item['file']: item for item in data.get('manifest', [])}
    records = []
    for name, item in sorted(data.get('images', {}).items()):
        if not item.get('reviewed') or item.get('status') != 'labeled':
            continue
        value = str(item.get('value') or '')
        if not VALUE_PATTERN.match(value):
            raise ValueError('读数必须符合当前电表的 ddd.d 格式：%s (%s)' % (name, value))
        if name not in manifest:
            raise ValueError('标注清单缺少原图：' + name)
        path = source / name
        if sha256(path) != manifest[name]['sha256']:
            raise ValueError('原图哈希变化，拒绝训练：' + str(path))
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError('无法读取原图：' + str(path))
        bbox = item.get('bbox_px')
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError('缺少有效屏幕框：' + name)
        x1, y1, x2, y2 = [int(v) for v in bbox]
        if not (0 <= x1 < x2 <= frame.shape[1] and 0 <= y1 < y2 <= frame.shape[0]):
            raise ValueError('屏幕框超出图像：' + name)
        records.append(dict(file=name, path=str(path), value=value, bbox=bbox,
                            frame=frame, sha256=manifest[name]['sha256']))
    return data, records


def load_datasets(annotation_paths):
    datasets, records = [], []
    hashes = {}
    for annotation_path in annotation_paths:
        data, current = load_dataset(annotation_path)
        datasets.append(dict(path=str(Path(annotation_path).resolve()), data=data))
        for record in current:
            previous = hashes.get(record['sha256'])
            if previous:
                raise ValueError('重复原图跨标注集出现：%s 和 %s' %
                                 (previous, record['path']))
            hashes[record['sha256']] = record['path']
            records.append(record)
    if len(records) < 8:
        raise ValueError('合并后的有效读数少于8张，停止训练')
    return datasets, records


def extract_digit_patch(frame, bbox, position):
    """Read one of four fixed digit cells; the decimal point is between cells 3 and 4."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    roi = frame[y1:y2, x1:x2]
    height, width = roi.shape[:2]
    left = int(round(DIGIT_X_RANGES[position][0] * width))
    right = int(round(DIGIT_X_RANGES[position][1] * width))
    top = int(round(height * 0.03))
    bottom = int(round(height * 0.87))
    cell = roi[top:bottom, left:right]
    if cell.size == 0:
        raise ValueError('空字符区域')
    gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY) if cell.ndim == 3 else cell
    # Normalize contrast independently per digit without changing its geometry.
    low, high = np.percentile(gray, (3, 97))
    if high - low >= 8:
        gray = np.clip((gray.astype(np.float32) - low) * (255.0 / (high - low)),
                       0, 255).astype(np.uint8)
    return cv2.resize(gray, WINDOW_SIZE, interpolation=cv2.INTER_CUBIC)


def create_hog():
    return cv2.HOGDescriptor(WINDOW_SIZE, (16, 16), (8, 8), (8, 8), 9)


def feature(hog, image):
    return hog.compute(image).reshape(-1).astype(np.float32)


def augment_image(image, rng):
    height, width = image.shape
    angle = rng.uniform(-4.0, 4.0)
    scale = rng.uniform(0.88, 1.12)
    tx = rng.uniform(-2.0, 2.0)
    ty = rng.uniform(-2.0, 2.0)
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, scale)
    matrix[0, 2] += tx
    matrix[1, 2] += ty
    warped = cv2.warpAffine(image, matrix, (width, height),
                            flags=cv2.INTER_LINEAR, borderValue=255)
    alpha = rng.uniform(0.72, 1.28)
    beta = rng.uniform(-22.0, 22.0)
    warped = np.clip(warped.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        warped = cv2.GaussianBlur(warped, (3, 3), rng.uniform(0.2, 0.8))
    if rng.random() < 0.4:
        noise = rng.normal(0, rng.uniform(1.0, 6.0), warped.shape)
        warped = np.clip(warped.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return warped


def synthetic_digit(digit, rng):
    image = np.full((WINDOW_SIZE[1], WINDOW_SIZE[0]),
                    rng.randint(242, 255), dtype=np.uint8)
    left = rng.randint(7, 10)
    right = rng.randint(22, 25)
    top = rng.randint(5, 8)
    middle = rng.randint(18, 21)
    bottom = rng.randint(32, 35)
    points = {
        'a': ((left + 2, top), (right - 2, top)),
        'b': ((right, top + 2), (right, middle - 2)),
        'c': ((right, middle + 2), (right, bottom - 2)),
        'd': ((left + 2, bottom), (right - 2, bottom)),
        'e': ((left, middle + 2), (left, bottom - 2)),
        'f': ((left, top + 2), (left, middle - 2)),
        'g': ((left + 2, middle), (right - 2, middle)),
    }
    color = rng.randint(15, 90)
    thickness = rng.choice((1, 1, 2, 2, 3))
    for segment in SEGMENTS[digit]:
        start, end = points[segment]
        jitter = rng.randint(-1, 2)
        start = (start[0] + jitter, start[1])
        end = (end[0] + jitter, end[1])
        cv2.line(image, start, end, color, thickness, cv2.LINE_AA)
    return augment_image(image, rng)


def training_matrix(records, included_values, synthetic_per_digit, augment_per_real, seed):
    rng = np.random.RandomState(seed)
    hog = create_hog()
    features, labels = [], []
    for record in records:
        if record['value'] not in included_values:
            continue
        digits = record['value'].replace('.', '')
        for position, digit in enumerate(digits):
            crop = extract_digit_patch(record['frame'], record['bbox'], position)
            features.append(feature(hog, crop))
            labels.append(int(digit))
            for _ in range(augment_per_real):
                variant = augment_image(crop, rng)
                features.append(feature(hog, variant))
                labels.append(int(digit))
    for digit in DIGITS:
        for _ in range(synthetic_per_digit):
            crop = synthetic_digit(digit, rng)
            features.append(feature(hog, crop))
            labels.append(int(digit))
    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int32).reshape(-1, 1)
    return x, y, hog


def fit_svm(features, labels, seed):
    cv2.setRNGSeed(int(seed))
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_RBF)
    svm.setC(SVM_C)
    svm.setGamma(SVM_GAMMA_MULTIPLIER / max(1, features.shape[1]))
    if not svm.train(features, cv2.ml.ROW_SAMPLE, labels):
        raise RuntimeError('OpenCV SVM 训练失败')
    return svm


def read_value(svm, hog, record):
    predicted = []
    for position in range(4):
        crop = extract_digit_patch(record['frame'], record['bbox'], position)
        _, output = svm.predict(feature(hog, crop).reshape(1, -1))
        digit = str(int(round(float(output[0, 0]))))
        if digit not in DIGITS:
            return None
        predicted.append(digit)
    return ''.join(predicted[:3]) + '.' + predicted[3]


def evaluate_grouped(records, synthetic_per_digit, augment_per_real, seed):
    values = sorted(set(record['value'] for record in records))
    rows = []
    for fold, held_out in enumerate(values):
        train_x, train_y, hog = training_matrix(
            records, set(values) - {held_out}, synthetic_per_digit,
            augment_per_real, seed + fold + 1)
        svm = fit_svm(train_x, train_y, seed + fold + 1)
        test_records = [record for record in records if record['value'] == held_out]
        exact = 0
        digit_correct = 0
        digit_total = 0
        predictions = []
        for record in test_records:
            prediction = read_value(svm, hog, record)
            exact += prediction == record['value']
            if prediction:
                expected = record['value'].replace('.', '')
                actual = prediction.replace('.', '')
                digit_correct += sum(a == b for a, b in zip(expected, actual))
                digit_total += len(expected)
            else:
                digit_total += 4
            predictions.append(dict(file=record['file'], truth=record['value'],
                                    prediction=prediction, exact=prediction == record['value']))
        rows.append(dict(held_out_value=held_out, total=len(test_records), exact=exact,
                         digit_correct=digit_correct, digit_total=digit_total,
                         predictions=predictions))
    total = sum(row['total'] for row in rows)
    exact = sum(row['exact'] for row in rows)
    digit_total = sum(row['digit_total'] for row in rows)
    digit_correct = sum(row['digit_correct'] for row in rows)
    return dict(method='leave_one_reading_value_out', groups=rows, exact=exact,
                total=total, exact_accuracy=(exact / float(total) if total else 0.0),
                digit_correct=digit_correct, digit_total=digit_total,
                digit_accuracy=(digit_correct / float(digit_total) if digit_total else 0.0))


def train(args):
    annotation_paths = args.annotations or [DEFAULT_ANNOTATIONS]
    annotation_data, records = load_datasets(annotation_paths)
    values = sorted(set(record['value'] for record in records))
    grouped = evaluate_grouped(records, args.synthetic_per_digit,
                               args.augment_per_real, args.seed)
    x, y, hog = training_matrix(records, set(values), args.synthetic_per_digit,
                                 args.augment_per_real, args.seed)
    svm = fit_svm(x, y, args.seed)

    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    directory = Path(args.output_root).resolve() / (timestamp + '_' + uuid.uuid4().hex[:8])
    directory.mkdir(parents=True, exist_ok=False)
    model_path = directory / 'digits_svm.xml'
    svm.save(str(model_path))
    reloaded = cv2.ml.SVM_load(str(model_path))
    reload_matches = sum(read_value(svm, hog, item) == read_value(reloaded, hog, item)
                         for item in records)

    metrics = dict(
        scope='digital_meter_character_ocr_development_only',
        candidate_status='development_candidate',
        promotion_eligible=False,
        annotation_sets=[dict(path=item['path'], sha256=sha256(item['path']),
                              source=item['data']['source'])
                         for item in annotation_data],
        sources=sorted(set(str(Path(record['path']).parent) for record in records)),
        source_images=len(records),
        unique_readings=len(values),
        readings=values,
        character_classes=list(DIGITS),
        reading_format='ddd.d',
        training=dict(synthetic_per_digit=args.synthetic_per_digit,
                      augmented_real_per_character=args.augment_per_real,
                      total_character_samples=int(len(y)),
                      hog_window=list(WINDOW_SIZE), svm_kernel='RBF',
                      svm_c=SVM_C,
                      svm_gamma_multiplier_over_feature_count=SVM_GAMMA_MULTIPLIER,
                      random_seed=args.seed),
        grouped_validation=grouped,
        reload_matches=reload_matches,
        reload_total=len(records),
        notes=[
            'This 20-image source session is development data, not an independent field test.',
            'Validation holds out each complete annotated reading value to reduce answer memorization.',
            'The model reads four digit cells and inserts the meter decimal point at the known position.',
            'Only the current ddd.d display format is supported; no live screen detector is included.',
        ],
    )
    atomic_json(directory / 'metrics.json', metrics)
    atomic_json(directory / 'model.json', dict(
        model=str(model_path), metrics=str(directory / 'metrics.json'),
        input='manual_or_external_screen_bbox', input_size=list(WINDOW_SIZE),
        digit_classes=list(DIGITS), reading_format='ddd.d',
        svm=dict(kernel='RBF', c=SVM_C,
                 gamma_multiplier_over_feature_count=SVM_GAMMA_MULTIPLIER),
        preprocessing=('split screen bbox into ddd.d digit regions x=%s; crop y=3%-87%; '
                       'grayscale percentile stretch; resize 32x40; HOG' %
                       (DIGIT_X_RANGES,)),
    ))
    index_path = HERE / 'latest_electric_ocr.json'
    atomic_json(index_path, dict(model=str(directory), metrics=str(directory / 'metrics.json'),
                                 status='development_candidate'))
    print('训练完成：' + str(directory))
    print('留一读数整组验证：%d/%d 条读数完全正确（%.1f%%），字符 %d/%d（%.1f%%）' % (
        grouped['exact'], grouped['total'], grouped['exact_accuracy'] * 100.0,
        grouped['digit_correct'], grouped['digit_total'], grouped['digit_accuracy'] * 100.0))
    print('模型重载一致：%d/%d 张' % (reload_matches, len(records)))
    print('开发候选索引：' + str(index_path))
    print('该同场数据不作为独立现场准确率，未接入数显表默认入口。')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, action='append', default=None,
                        help='annotation JSON; repeat the option to combine sessions')
    parser.add_argument('--output-root', type=Path, default=HERE / 'models' / 'electric_ocr')
    parser.add_argument('--synthetic-per-digit', type=int, default=60)
    parser.add_argument('--augment-per-real', type=int, default=4)
    parser.add_argument('--seed', type=int, default=20261121)
    args = parser.parse_args(argv)
    if args.synthetic_per_digit < 10 or args.augment_per_real < 0:
        parser.error('合成样本每类至少10张，实拍增强数不能小于0')
    train(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
