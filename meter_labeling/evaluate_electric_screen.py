#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate the electric-screen detector on a hash-disjoint annotated scene."""
import argparse
import datetime
import json
from pathlib import Path
import sys
import uuid

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'vision_training'))
import detector as detection


def intersection_over_union(first, second):
    intersection = max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0, min(first[3], second[3]) - max(first[1], second[1]))
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    return intersection / float(max(1e-8, first_area + second_area - intersection))


def evaluate(model_directory, annotations_path, output_root, confidence=None, minimum_iou=.5):
    model_directory = Path(model_directory).resolve()
    metadata = json.loads((model_directory / 'model.json').read_text(encoding='utf-8'))
    if metadata.get('status') != 'complete' or metadata.get('task') != 'electric_screen':
        raise ValueError('模型不是已完成的electric_screen候选：' + str(model_directory))
    training = detection.load_data(model_directory / 'annotations.json')
    evaluation_data = detection.load_data(annotations_path)
    train_hashes = {item['sha256']: item['image'] for item in training['images']}
    duplicates = [(train_hashes[item['sha256']], item['image'])
                  for item in evaluation_data['images'] if item['sha256'] in train_hashes]
    if duplicates:
        raise ValueError('训练/测试场次含重复原图，拒绝评估：' + repr(duplicates[:3]))
    threshold = float(metadata.get('confidence', .25) if confidence is None else confidence)
    model = torch.jit.load(str(model_directory / 'model.torchscript.pt'),
                           map_location='cpu').eval()
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    report_dir = Path(output_root).resolve() / (timestamp + '_' + uuid.uuid4().hex[:8])
    output_dir = report_dir / 'annotated'
    output_dir.mkdir(parents=True, exist_ok=False)
    rows, total_iou = [], 0.0
    for item in evaluation_data['images']:
        frame = cv2.imread(item['image'])
        if frame is None:
            raise ValueError('无法读取验证原图：' + item['image'])
        predicted = detection.detect(model, frame, metadata['labels'],
                                     metadata['image_size'], confidence=threshold)
        truth_boxes = [obj['bbox'] for obj in item['objects']]
        matches, available = [], set(range(len(predicted)))
        for truth in truth_boxes:
            options = [(intersection_over_union(truth, predicted[index]['bbox']), index)
                       for index in available]
            if options:
                overlap, index = max(options)
                if overlap >= minimum_iou:
                    matches.append((truth, index, overlap))
                    available.remove(index)
        matched_iou = sum(row[2] for row in matches)
        total_iou += matched_iou
        annotated = detection.draw(frame, predicted)
        rows.append(dict(image=item['image'], expected_boxes=len(truth_boxes),
                         predicted_boxes=len(predicted), matched_boxes=len(matches),
                         matched_iou=[row[2] for row in matches],
                         boxes_match=(len(matches) == len(truth_boxes) == len(predicted)),
                         detections=predicted,
                         annotated_image_name=Path(item['image']).name))
        if not cv2.imwrite(str(output_dir / Path(item['image']).name), annotated):
            raise RuntimeError('保存验证框图失败：' + item['image'])
    count = len(rows)
    report = dict(scope='disjoint_scene_screen_localization_development_test',
                  model=str(model_directory), annotations=str(Path(annotations_path).resolve()),
                  confidence=threshold, minimum_iou=minimum_iou, images=count,
                  images_all_boxes_match=sum(row['boxes_match'] for row in rows),
                  matched_boxes=sum(row['matched_boxes'] for row in rows),
                  expected_boxes=sum(row['expected_boxes'] for row in rows),
                  predicted_boxes=sum(row['predicted_boxes'] for row in rows),
                  mean_matched_iou=(total_iou / max(1, sum(row['matched_boxes'] for row in rows))),
                  results=rows,
                  limitations=['只对已知这一种电表外观做跨场次验证。',
                                '当前数据没有无屏幕负样本，不能估计误检率。'])
    report_path = report_dir / 'evaluation.json'
    report['annotated_dir'] = str(output_dir.resolve())
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n',
                           encoding='utf-8')
    print('屏幕自动定位：%d/%d张框完全匹配；框匹配%d/%d；平均IoU %.3f' % (
        report['images_all_boxes_match'], count, report['matched_boxes'],
        report['expected_boxes'], report['mean_matched_iou']))
    print('验证结果：' + str(report_path))
    print('框图目录：' + str(output_dir.resolve()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--annotations', type=Path, required=True)
    parser.add_argument('--confidence', type=float)
    parser.add_argument('--minimum-iou', type=float, default=.5)
    parser.add_argument('--output-root', type=Path,
                        default=Path(__file__).resolve().parent / 'checks' / 'electric_screen')
    args = parser.parse_args(argv)
    if not 0 < args.minimum_iou <= 1:
        parser.error('--minimum-iou must be in (0, 1]')
    evaluate(args.model, args.annotations, args.output_root,
             confidence=args.confidence, minimum_iou=args.minimum_iou)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
