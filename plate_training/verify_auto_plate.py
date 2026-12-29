#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Replay saved plate and no-plate frames without using truth in prediction."""
import argparse
import glob
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from character_synth import PROVINCES, evaluate
from plate_detector import box_iou, detect_plate
from province_plate import dataset, VALIDATION_FONTS, TEST_FONTS
from test_plate import HERE, PROVINCE_MODEL, analyze, read_image


DATASETS = HERE.parent / 'src/competition/datasets'
BASELINE = HERE / 'field_checks/20261118_190117_vrzsozfd/baseline.json'
BLUE_FRAME = HERE / 'checks/20261119_150654_mz8mpnfs/camera_original.png'
OLD_MODEL = HERE / 'models/province_synth/20261118_hk_mac_tw/province.torchscript.pt'


def main(output):
    torch.set_num_threads(4)
    model_comparison = {}
    for name, fonts, seed in (('heldout_serif_plate_style', VALIDATION_FONTS, 2202),
                              ('heldout_droid_plate_style', TEST_FONTS, 3303)):
        loader = DataLoader(dataset(fonts, 20, seed), batch_size=128)
        model_comparison[name] = {}
        for label, path in (('previous', OLD_MODEL), ('candidate', PROVINCE_MODEL)):
            model = torch.jit.load(str(path), map_location='cpu').eval()
            result = evaluate(model, loader, PROVINCES)
            model_comparison[name][label] = {
                'correct': result['correct'], 'total': result['total']}
    baseline = json.loads(BASELINE.read_text(encoding='utf8'))
    known_prop = []
    for item in baseline['items']:
        image_path = Path(item['image'])
        image = read_image(image_path)
        found = detect_plate(image)
        assert found is not None
        result, _ = analyze(image, found['bbox_xyxy'], str(image_path),
                            detection=found)
        known_prop.append({
            'image': str(image_path),
            'source_sha256': hashlib.sha256(image_path.read_bytes()).hexdigest(),
            'manual_box_for_evaluation': item['plate_bbox_xyxy'],
            'automatic_box': found['bbox_xyxy'],
            'box_iou': round(box_iou(found['bbox_xyxy'], item['plate_bbox_xyxy']), 4),
            'ocr_suffix_matches_user_test_prop': (
                result['hybrid']['latin_ocr_last_six'] == item['ground_truth'][1:]),
            'first_character_outside_competition_charset': item['ground_truth'][0] not in PROVINCES,
            'final_plate': result['final_plate'],
        })
    blue_image = read_image(BLUE_FRAME)
    blue_detection = detect_plate(blue_image)
    assert blue_detection is not None
    blue_result, _ = analyze(blue_image, blue_detection['bbox_xyxy'],
                             str(BLUE_FRAME), detection=blue_detection)
    negatives = []
    for category in ('01_人偶数量', '03_垃圾桶', '06_站房仪表',
                     '08_非机动车', 'street_A', 'trash'):
        paths = sorted(glob.glob(str(DATASETS / category / '**/*.png'),
                                 recursive=True))[:20]
        for path in paths:
            image = read_image(Path(path))
            found = detect_plate(image)
            final = None
            if found:
                result, _ = analyze(image, found['bbox_xyxy'], path,
                                    detection=found)
                final = result['final_plate']
            negatives.append({'image': path, 'candidate_box': bool(found),
                              'final_plate': final})
    summary = {
        'scope': 'offline_saved_images_not_independent_random_plate_test',
        'province_model': str(PROVINCE_MODEL),
        'old_province_model': str(OLD_MODEL),
        'real_province_plate_images_used_for_training': 0,
        'model_comparison': model_comparison,
        'known_prop_scope': 'ten adjacent frames of one user test plate; prefix outside 34 classes',
        'known_prop_images': len(known_prop),
        'known_prop_auto_box_iou_at_least_0_5': sum(x['box_iou'] >= .5 for x in known_prop),
        'known_prop_min_box_iou': min(x['box_iou'] for x in known_prop),
        'known_prop_ocr_suffix_correct': sum(x['ocr_suffix_matches_user_test_prop'] for x in known_prop),
        'known_prop_rejected_without_fallback': sum(x['final_plate'] is None for x in known_prop),
        'known_prop_results': known_prop,
        'new_blue_plate': {
            'source': str(BLUE_FRAME),
            'source_sha256': hashlib.sha256(BLUE_FRAME.read_bytes()).hexdigest(),
            'automatic_box': blue_detection['bbox_xyxy'],
            'detector_score': blue_detection['score'],
            'output': blue_result['final_plate'],
            'province_top3': blue_result['province_synthetic_top3'],
            'ocr_suffix': blue_result['hybrid']['latin_ocr_last_six'],
            'user_confirmed_truth': None,
        },
        'no_plate_frames': len(negatives),
        'no_plate_candidate_boxes': sum(x['candidate_box'] for x in negatives),
        'no_plate_final_outputs': sum(x['final_plate'] is not None for x in negatives),
        'no_plate_results': negatives,
        'independent_real_plate_accuracy': None,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n',
                      encoding='utf8')
    print(json.dumps({key: summary[key] for key in (
        'known_prop_auto_box_iou_at_least_0_5', 'known_prop_ocr_suffix_correct',
        'known_prop_rejected_without_fallback', 'no_plate_frames',
        'no_plate_candidate_boxes', 'no_plate_final_outputs')},
        ensure_ascii=False))
    print('report', output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=HERE / 'field_checks/20261119_auto_plate/verification.json')
    arguments = parser.parse_args()
    main(arguments.output)
