#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Learn independent Han glyph templates; font holdouts are not field accuracy."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONTS = Path('/usr/share/fonts/opentype/noto')
TRAIN_FONTS = ('NotoSansCJK-Regular.ttc', 'NotoSansCJK-Bold.ttc',
               'NotoSerifCJK-Regular.ttc', 'NotoSerifCJK-Bold.ttc')
TEST_FONTS = ('NotoSansCJK-Light.ttc', 'NotoSerifCJK-Medium.ttc')
# Noto's TTC defaults to Japanese; index 2 contains Simplified Chinese glyphs.
FONT_INDEX = 2
DEFAULT_MODEL = Path(__file__).resolve().parent / 'models/building_characters/20261128_common_han_sc_v2'
HOG = cv2.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)


def normalize(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if gray.size == 0:
        raise ValueError('Empty character crop')
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    points = cv2.findNonZero(ink)
    if points is None:
        return np.zeros((48, 48), np.uint8)
    x, y, width, height = cv2.boundingRect(points)
    ratio = 40. / max(width, height)
    width2, height2 = max(1, int(round(width * ratio))), max(1, int(round(height * ratio)))
    glyph = cv2.resize(ink[y:y + height, x:x + width], (width2, height2), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((48, 48), np.uint8)
    left, top = (48 - width2) // 2, (48 - height2) // 2
    canvas[top:top + height2, left:left + width2] = glyph
    return canvas


def feature(image):
    glyph = normalize(image)
    gradient = HOG.compute(glyph).ravel()
    gradient /= max(1.e-8, np.linalg.norm(gradient))
    pixels = cv2.resize(glyph, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    pixels /= max(1.e-8, np.linalg.norm(pixels))
    result = np.concatenate((gradient, .6 * pixels))
    return result / max(1.e-8, np.linalg.norm(result))


def render(character, font, rng=None):
    image = Image.new('L', (96, 96), 255)
    ImageDraw.Draw(image).text((8, 0), character, fill=0, font=font)
    image = np.array(image)
    if rng is not None:
        transform = cv2.getRotationMatrix2D((48, 48), float(rng.uniform(-3, 3)), float(rng.uniform(.95, 1.05)))
        image = cv2.warpAffine(image, transform, (96, 96), borderValue=255)
        image = np.uint8(np.clip(image.astype(np.float32) + rng.normal(0, .8, image.shape), 0, 255))
    return image


def predict(features, templates, characters, font_count):
    # BLAS performs all template comparisons as one batch; keep fonts separate
    # until their maximum similarity is taken for each character.
    similarity = features.dot(templates.T).reshape(len(features), font_count, len(characters)).max(axis=1)
    ranking = np.argsort(-similarity, axis=1)[:, :3]
    return ranking, similarity


def load_reader(directory):
    directory = Path(directory)
    metadata = json.loads((directory / 'model.json').read_text())
    if metadata.get('format') != 'building_han_glyph_templates_v1':
        raise ValueError('Unsupported character model format')
    with np.load(str(directory / 'templates.npz'), allow_pickle=False) as data:
        templates = data['templates']
    expected = (len(metadata['characters']) * len(metadata['training_fonts']),
                metadata['feature_dimension'])
    if templates.shape != expected or not np.isfinite(templates).all():
        raise ValueError('Character templates do not match model metadata')
    return metadata, templates


def recognize_character(image, reader):
    """Rank a single cropped glyph; similarity is not a calibrated confidence."""
    metadata, templates = reader
    if image is None or image.size == 0:
        raise ValueError('Empty character crop')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if int(gray.max()) - int(gray.min()) < 20:
        return {'candidate': None, 'alternatives': [], 'reason': 'no_character_contrast',
                'score_is_probability': False}
    ranking, similarity = predict(feature(image)[None, :], templates,
                                  metadata['characters'], len(metadata['training_fonts']))
    alternatives = [{'character': metadata['characters'][int(i)],
                     'similarity': float(similarity[0, i])} for i in ranking[0]]
    return {'candidate': alternatives[0]['character'], 'alternatives': alternatives,
            'margin': alternatives[0]['similarity'] - alternatives[1]['similarity'],
            'score_is_probability': False, 'status': 'isolated_character_candidate_only'}


def train(coverage, output, probe_per_font=256):
    cv2.setNumThreads(2)
    started = time.monotonic()
    output = Path(output)
    if (output / 'model.json').exists():
        raise ValueError('Output already contains a model; choose a new directory')
    output.mkdir(parents=True, exist_ok=True)
    source = json.loads(Path(coverage).read_text())
    characters = list(source['characters'])
    if len(set(characters)) != len(characters) or len(characters) < 3 or probe_per_font < 1:
        raise ValueError('Need at least three unique characters and positive holdout size')
    vectors = []
    for name in TRAIN_FONTS:
        font = ImageFont.truetype(str(FONTS / name), 64, index=FONT_INDEX)
        vectors.extend(feature(render(c, font)) for c in characters)
        print('Learned', len(characters), 'characters from', name, flush=True)
    templates = np.asarray(vectors, np.float32)
    np.savez_compressed(str(output / 'templates.npz'), templates=templates)
    rng = np.random.RandomState(42)
    indices = rng.choice(len(characters), min(probe_per_font, len(characters)), replace=False)
    probes = []
    for name in TEST_FONTS:
        font = ImageFont.truetype(str(FONTS / name), 64, index=FONT_INDEX)
        for index in indices:
            probes.append((name, int(index), feature(render(characters[int(index)], font, rng))))
    rows = []
    for start in range(0, len(probes), 32):
        block = probes[start:start + 32]
        ranking, scores = predict(np.asarray([r[2] for r in block]), templates, characters, len(TRAIN_FONTS))
        for row, best, similarity in zip(block, ranking, scores):
            rows.append({'font': row[0], 'truth': characters[row[1]],
                         'candidate': characters[int(best[0])],
                         'similarity': float(similarity[int(best[0])]),
                         'margin': float(similarity[int(best[0])] - similarity[int(best[1])]),
                         'correct': int(best[0]) == row[1]})
    metadata = {'format': 'building_han_glyph_templates_v1', 'characters': ''.join(characters),
                'character_count': len(characters), 'template_count': len(templates),
                'training_fonts': list(TRAIN_FONTS), 'holdout_fonts': list(TEST_FONTS),
                'font_collection_index': FONT_INDEX, 'font_language': 'Simplified Chinese (SC)',
                'training_samples': 'font-rendered isolated glyphs; no field images',
                'feature': '48x48 HOG plus 24x24 ink pixels, cosine similarity',
                'score_is_probability': False, 'feature_dimension': int(templates.shape[1]),
                'official_primary_school_list_verified': False, 'source_coverage': str(coverage),
                'status': 'basic_character_template_candidate_not_deployed',
                'elapsed_s': round(time.monotonic() - started, 2)}
    (output / 'model.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
    report = {'scope': 'held-out font faces with slight geometric/noise changes; not independent font families or field accuracy',
              'correct': sum(r['correct'] for r in rows), 'total': len(rows), 'rows': rows,
              'templates_sha256': hashlib.sha256((output / 'templates.npz').read_bytes()).hexdigest()}
    (output / 'font_holdout.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print('Held-out glyphs:', report['correct'], '/', len(rows), flush=True)
    print('Saved:', output, flush=True)


def augment_templates(previous, output, variants):
    """Add the same rendered font/resolution variants for every character."""
    started = time.monotonic()
    metadata, original = load_reader(previous)
    output = Path(output)
    if (output / 'model.json').exists():
        raise ValueError('Output already contains a model; choose a new directory')
    if not variants:
        raise ValueError('At least one --variant FONT@CANVAS_SIZE is required')
    output.mkdir(parents=True, exist_ok=True)
    blocks, labels = [original], list(metadata['training_fonts'])
    for variant in variants:
        filename, size_text = variant.rsplit('@', 1)
        size = int(size_text)
        if not 16 <= size <= 96 or variant in labels:
            raise ValueError('Invalid or duplicate font variant: ' + variant)
        font = ImageFont.truetype(str(FONTS / filename), 64, index=FONT_INDEX)
        vectors = []
        for character in metadata['characters']:
            image = render(character, font)
            if size != 96:
                image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
            vectors.append(feature(image))
        blocks.append(np.asarray(vectors, np.float32))
        labels.append(variant)
        print('Learned', len(vectors), 'characters:', variant, flush=True)
    templates = np.concatenate(blocks)
    np.savez_compressed(str(output / 'templates.npz'), templates=templates)
    metadata.update(training_fonts=labels, template_count=len(templates),
                    previous_model=str(Path(previous).resolve()),
                    added_font_resolution_variants=list(variants),
                    status='multiscale_character_candidate',
                    elapsed_s=round(time.monotonic() - started, 3),
                    actual_field_images_in_training=0)
    metadata.pop('used_by', None)
    (output / 'model.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
    print('Saved:', output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--coverage', help='Character coverage JSON for building templates')
    mode.add_argument('--image', help='Single character image; not a whole nameplate')
    mode.add_argument('--augment-from', help='Previous template model; add variants for every character')
    parser.add_argument('--output', help='New model directory when training, JSON file when reading')
    parser.add_argument('--model', default=str(DEFAULT_MODEL))
    parser.add_argument('--probe-per-font', type=int, default=256)
    parser.add_argument('--variant', action='append', help='Additional rendered FONT_FILENAME@CANVAS_SIZE')
    args = parser.parse_args()
    if args.augment_from:
        if not args.output:
            parser.error('--output is required for template augmentation')
        augment_templates(args.augment_from, args.output, args.variant)
    elif args.coverage:
        if not args.output:
            parser.error('--output is required for template training')
        train(args.coverage, args.output, args.probe_per_font)
    else:
        image = cv2.imread(args.image)
        if image is None:
            parser.error('Cannot read character image: ' + args.image)
        result = recognize_character(image, load_reader(args.model))
        payload = json.dumps(result, ensure_ascii=False, indent=2)
        if args.output:
            Path(args.output).write_text(payload + '\n')
        print(payload)


if __name__ == '__main__':
    main()
