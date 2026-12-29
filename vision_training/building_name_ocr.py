#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read arbitrary two-Han-character building prefixes with pretrained Chinese OCR."""
import argparse
from collections import Counter
import csv
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import cv2

FORMAT = 'building_name_chinese_ocr_v1'
NAME_PATTERN = re.compile(r'^[\u3400-\u4dbf\u4e00-\u9fff]{2}大厦$')


def normalized_name(text):
    """Require the observed four characters; never append or guess the suffix."""
    text = ''.join(text.split())
    return text if NAME_PATTERN.match(text) else None


def parse_tsv(text):
    tokens = []
    for row in csv.DictReader(io.StringIO(text), delimiter='\t'):
        word = (row.get('text') or '').strip()
        try:
            score = float(row.get('conf', -1)) / 100.
        except (TypeError, ValueError):
            continue
        if word and score >= 0:
            tokens.append((word, score))
    words = ''.join(word for word, _ in tokens)
    weight = sum(len(word) for word, _ in tokens)
    score = sum(len(word) * value for word, value in tokens) / weight if weight else 0.
    return {'text': words, 'candidate': normalized_name(words), 'score': score}


def located_prefix(text, suffix_observed=False):
    """Use the fixed suffix only when its shapes were located independently."""
    words = ''.join(text.split())
    if not re.fullmatch(r'[\u3400-\u4dbf\u4e00-\u9fff]{4}', words):
        return None
    if not suffix_observed and normalized_name(words) is None:
        return None
    return words[:2]


def read_prepared_line(patch, timeout_s, traineddata=None):
    """OCR one rectified crop; failures leave the glyph reader usable."""
    if timeout_s <= 0:
        return {'text': '', 'score': 0., 'error': 'ocr_timeout'}
    patch = cv2.resize(patch, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    patch = cv2.copyMakeBorder(patch, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255)
    ok, encoded = cv2.imencode('.png', patch)
    if not ok:
        return {'text': '', 'score': 0., 'error': 'ocr_encoding_failed'}
    command = ['tesseract', 'stdin', 'stdout', '-l', 'chi_sim', '--psm', '13',
               '-c', 'load_system_dawg=0', '-c', 'load_freq_dawg=0']
    if traineddata:
        command.extend(['--tessdata-dir', str(Path(traineddata).parent)])
    command.append('tsv')
    try:
        result = subprocess.run(command, input=encoded.tobytes(), stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, timeout=timeout_s,
                                env=dict(os.environ, OMP_THREAD_LIMIT='1'))
    except subprocess.TimeoutExpired:
        return {'text': '', 'score': 0., 'error': 'ocr_timeout'}
    except OSError as error:
        return {'text': '', 'score': 0., 'error': 'ocr_unavailable', 'detail': str(error)}
    if result.returncode:
        return {'text': '', 'score': 0., 'error': 'ocr_failed',
                'detail': result.stderr.decode('utf-8', 'replace')[-240:]}
    return parse_tsv(result.stdout.decode('utf-8', 'replace'))


def consensus(variants, minimum_score=.80):
    usable = [v for v in variants if v.get('candidate') and v.get('score', 0) >= .50]
    counts = Counter(v['candidate'] for v in usable)
    ordered = counts.most_common()
    candidate, votes = ordered[0] if ordered else (None, 0)
    supporters = [v for v in usable if v['candidate'] == candidate]
    score = sum(v['score'] for v in supporters) / len(supporters) if supporters else 0.
    runner_votes = ordered[1][1] if len(ordered) > 1 else 0
    margin = (votes - runner_votes) / float(max(1, len(variants)))
    accepted = votes >= 2 and votes > runner_votes and score >= minimum_score
    return {'candidate': candidate, 'name': candidate if accepted else None,
            'score': score, 'margin': margin, 'ocr_votes': votes,
            'margin_kind': 'ocr_variant_vote_margin', 'variants': variants,
            'method': 'pretrained_chi_sim_unrestricted_prefix',
            'format': 'two_Han_characters_plus_observed_大厦',
            'dictionary_name_matching': False}


def prepare_patch(frame, box):
    x1, y1, x2, y2 = [float(v) for v in box]
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0:
        raise ValueError('楼名框宽高必须为正')
    left, top = max(0, int(x1 - width * .07)), max(0, int(y1 - height * .13))
    right = min(frame.shape[1], int(x2 + width * .07 + 1))
    bottom = min(frame.shape[0], int(y2 + height * .13 + 1))
    patch = frame[top:bottom, left:right]
    if not patch.size:
        raise ValueError('楼名框在画面外')
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    target_height = 80
    target_width = max(1, int(round(gray.shape[1] * target_height / float(gray.shape[0]))))
    gray = cv2.resize(gray, (target_width, target_height), interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(gray, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)


def read_name(frame, box, metadata):
    started = time.monotonic()
    deadline = started + float(metadata.get('ocr_timeout_s', 1.2))
    patch = prepare_patch(frame, box)
    ok, encoded = cv2.imencode('.png', patch)
    if not ok:
        raise RuntimeError('无法编码楼名裁图')
    variants = []
    for psm in (7, 13, 8):
        remaining = deadline - time.monotonic()
        if remaining <= .05:
            break
        command = ['tesseract', 'stdin', 'stdout', '--tessdata-dir',
                   str(Path(metadata['traineddata']).parent), '-l', 'chi_sim', '--psm', str(psm),
                   '-c', 'load_system_dawg=0', '-c', 'load_freq_dawg=0', 'tsv']
        try:
            process = subprocess.run(command, input=encoded.tobytes(), stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, timeout=remaining,
                                     env=dict(os.environ, OMP_THREAD_LIMIT='1'))
            if process.returncode:
                variant = {'candidate': None, 'text': '', 'score': 0.,
                           'error': process.stderr.decode('utf-8', 'replace')[-240:]}
            else:
                variant = parse_tsv(process.stdout.decode('utf-8', 'replace'))
        except subprocess.TimeoutExpired:
            variant = {'candidate': None, 'text': '', 'score': 0., 'error': 'ocr_timeout'}
        variant['psm'] = psm
        variants.append(variant)
        result = consensus(variants, metadata.get('minimum_score', .80))
        if result['name']:
            break
    result = consensus(variants, metadata.get('minimum_score', .80))
    result['elapsed_s'] = round(time.monotonic() - started, 4)
    result['pretrained_general_ocr'] = True
    return result


def validate_metadata(metadata):
    if metadata.get('format') != FORMAT or not shutil.which('tesseract'):
        raise ValueError('中文OCR模型格式不符或未安装tesseract')
    traineddata = Path(metadata['traineddata'])
    if traineddata.name != 'chi_sim.traineddata' or not traineddata.is_file():
        raise ValueError('缺少本机简体中文OCR权重')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True)
    parser.add_argument('--box', type=float, nargs=4, metavar=('X1', 'Y1', 'X2', 'Y2'))
    parser.add_argument('--reader', default=str(Path(__file__).resolve().parent /
                        'models/building_name_ocr/20261128_pretrained_chi_sim'))
    parser.add_argument('--output')
    args = parser.parse_args()
    metadata = json.loads((Path(args.reader) / 'model.json').read_text())
    validate_metadata(metadata)
    frame = cv2.imread(args.image)
    if frame is None:
        parser.error('无法读取图片：' + args.image)
    box = args.box or [0, 0, frame.shape[1], frame.shape[0]]
    result = read_name(frame, box, metadata)
    output = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(output + '\n')
    print(output)


if __name__ == '__main__':
    main()
