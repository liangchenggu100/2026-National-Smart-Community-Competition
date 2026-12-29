#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate a frozen digital-meter OCR candidate on a disjoint annotated set."""
import argparse
import datetime
import json
from pathlib import Path
import uuid

import cv2

from train_electric_ocr import (create_hog, load_datasets, read_value, sha256)


def load_candidate(model_directory):
    model_directory = Path(model_directory).resolve()
    metadata_path = model_directory / 'model.json'
    metrics_path = model_directory / 'metrics.json'
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    metrics = json.loads(metrics_path.read_text(encoding='utf-8'))
    if metrics.get('scope') != 'digital_meter_character_ocr_development_only':
        raise ValueError('模型目录不是数显电表OCR候选：' + str(model_directory))
    model_path = Path(metadata['model']).resolve()
    if model_path.parent != model_directory or not model_path.is_file():
        raise ValueError('候选权重路径无效：' + str(model_path))
    annotation_sets = metrics.get('annotation_sets')
    if not annotation_sets:
        raise ValueError('候选指标缺少训练标注来源，不能验证测试集独立性')
    training_annotations = []
    for item in annotation_sets:
        annotation_path = Path(item['path']).resolve()
        if not annotation_path.is_file() or sha256(annotation_path) != item['sha256']:
            raise ValueError('训练标注缺失或已变化：' + str(annotation_path))
        training_annotations.append(annotation_path)
    training_sets, training_records = load_datasets(training_annotations)
    svm = cv2.ml.SVM_load(str(model_path))
    if svm is None or not svm.isTrained():
        raise ValueError('无法加载候选SVM：' + str(model_path))
    return dict(directory=model_directory, metadata=metadata, metrics=metrics,
                training_sets=training_sets, training_records=training_records,
                svm=svm, hog=create_hog())


def ensure_disjoint(training_records, evaluation_records):
    training_hashes = {record['sha256']: record['path'] for record in training_records}
    duplicates = []
    for record in evaluation_records:
        previous = training_hashes.get(record['sha256'])
        if previous:
            duplicates.append((previous, record['path']))
    if duplicates:
        preview = '; '.join('%s == %s' % pair for pair in duplicates[:3])
        raise ValueError('测试集与训练集包含重复原图，拒绝评估：' + preview)


def score(svm, hog, records):
    predictions = []
    exact = 0
    digit_correct = 0
    digit_total = 0
    for record in records:
        prediction = read_value(svm, hog, record)
        matched = prediction == record['value']
        exact += int(matched)
        if prediction:
            expected = record['value'].replace('.', '')
            actual = prediction.replace('.', '')
            digit_correct += sum(a == b for a, b in zip(expected, actual))
        digit_total += 4
        predictions.append(dict(file=record['file'], path=record['path'],
                                truth=record['value'],
                                prediction=prediction, exact=matched))
    values = sorted(set(record['value'] for record in records))
    predictions_by_path = {row['path']: row for row in predictions}
    groups = []
    for value in values:
        group_records = [record for record in records if record['value'] == value]
        group_predictions = [predictions_by_path[record['path']] for record in group_records]
        groups.append(dict(value=value, total=len(group_records),
                           exact=sum(int(row['exact']) for row in group_predictions),
                           predictions=group_predictions))
    return dict(exact=exact, total=len(records),
                exact_accuracy=exact / float(len(records)) if records else 0.0,
                digit_correct=digit_correct, digit_total=digit_total,
                digit_accuracy=digit_correct / float(digit_total) if digit_total else 0.0,
                unique_readings=values, reading_groups=groups,
                predictions=predictions)


def evaluate(args):
    candidate = load_candidate(args.model)
    evaluation_sets, evaluation_records = load_datasets(args.annotations)
    ensure_disjoint(candidate['training_records'], evaluation_records)
    trained_values = set(candidate['metrics'].get('readings', []))
    evaluation_values = set(record['value'] for record in evaluation_records)
    novel_values = sorted(evaluation_values - trained_values)
    novel_value_set = set(novel_values)
    novel_records = [record for record in evaluation_records
                     if record['value'] in novel_value_set]
    seen_records = [record for record in evaluation_records
                    if record['value'] in trained_values]
    result = dict(
        scope='independent_frozen_candidate_evaluation',
        candidate_model=str(candidate['directory']),
        candidate_training_annotations=[dict(
            path=item['path'], sha256=item['sha256'])
            for item in candidate['metrics']['annotation_sets']],
        evaluation_annotations=[dict(path=item['path'], sha256=sha256(item['path']),
                                      source=item['data']['source'])
                                for item in evaluation_sets],
        source_images=len(evaluation_records),
        candidate_seen_readings=sorted(trained_values),
        novel_readings=novel_values,
        novel_reading_count=len(novel_values),
        metrics=score(candidate['svm'], candidate['hog'], evaluation_records),
        reading_generalization=dict(
            unseen_values=score(candidate['svm'], candidate['hog'], novel_records),
            values_seen_during_training=score(candidate['svm'], candidate['hog'], seen_records)),
        notes=[
            'The frozen candidate was not retrained or modified during this evaluation.',
            'Evaluation image hashes were checked against all candidate training images.',
            'Novel readings were not present in the candidate training set; report them separately.',
            'This tests character recognition inside manually annotated screen boxes, not screen detection.',
        ],
    )
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = Path(args.output_root).resolve() / (timestamp + '_' + uuid.uuid4().hex[:8])
    output_dir.mkdir(parents=True, exist_ok=False)
    output_path = output_dir / 'evaluation.json'
    with output_path.open('w', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')
    metrics = result['metrics']
    print('独立评估：%d/%d 条读数完全正确（%.1f%%），字符 %d/%d（%.1f%%）' % (
        metrics['exact'], metrics['total'], metrics['exact_accuracy'] * 100.0,
        metrics['digit_correct'], metrics['digit_total'],
        metrics['digit_accuracy'] * 100.0))
    print('全新读数：%d 种；结果：%s' % (len(novel_values), output_path))
    novel_metrics = result['reading_generalization']['unseen_values']
    if novel_metrics['total']:
        print('全新读数子集：%d/%d 条整串正确，字符 %d/%d 正确' % (
            novel_metrics['exact'], novel_metrics['total'],
            novel_metrics['digit_correct'], novel_metrics['digit_total']))
    print('此评估不会训练、覆盖或启用候选模型。')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True,
                        help='frozen candidate directory containing model.json and metrics.json')
    parser.add_argument('--annotations', type=Path, action='append', required=True,
                        help='independent annotation JSON; repeat to evaluate multiple sessions')
    parser.add_argument('--output-root', type=Path,
                        default=Path(__file__).resolve().parent / 'checks' / 'electric_ocr')
    args = parser.parse_args(argv)
    evaluate(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
