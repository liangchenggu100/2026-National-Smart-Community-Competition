"""Test generic narrow first-character crops against the saved development set."""
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'vision_training'))
import building_characters as chars
import building_name_glyph as glyph

OUT = Path(__file__).resolve().parent
field = json.loads((OUT / 'field_evaluation.json').read_text())['rows']
reader, _ = glyph.load_reader(ROOT / 'vision_training/models/building_name_glyph/20261128_random_prefix_v4')
character_meta, templates = reader['glyph_reader']
vocabulary = character_meta['characters']
font_count = len(character_meta['training_fonts'])


def rectify(frame, quad):
    quad = np.float32(quad)
    advance = (quad[1] - quad[0]) / 4.
    expanded = np.float32([quad[0] - .5 * advance, quad[1] + .5 * advance,
                           quad[2] + .5 * advance, quad[3] - .5 * advance])
    transform = cv2.getPerspectiveTransform(expanded,
        np.float32([[0, 0], [319, 0], [319, 63], [0, 63]]))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    patch = cv2.warpPerspective(gray, transform, (320, 64), borderValue=255)
    threshold, ink = cv2.threshold(patch, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink[patch > min(160., max(100., threshold))] = 0
    border = (ink[:, 32:288] > 0).mean(axis=1) > .85
    clean = patch.copy()
    clean[border] = 255
    ink[border] = 0
    projection = (ink > 0).sum(axis=0)
    boundaries = []
    for target in (32, 96, 160, 224, 288):
        positions = np.arange(max(0, target - 20), min(320, target + 21))
        boundaries.append(int(positions[np.argmin(projection[positions] + .035 * abs(positions - target))]))
    return clean, boundaries


def rank_crop(crop):
    result = chars.feature(crop)[None, :].dot(templates.T)
    score = result.reshape(font_count, len(vocabulary)).max(axis=0)
    ranking = np.argsort(-score)[:3]
    return dict(candidate=vocabulary[int(ranking[0])], score=float(score[ranking[0]]),
                margin=float(score[ranking[0]] - score[ranking[1]]),
                alternatives=[dict(character=vocabulary[int(i)], score=float(score[int(i)]))
                              for i in ranking])


rows = []
start = time.monotonic()
for item in field:
    reading = item['result']['name_reading']
    first = reading['characters'][0]['alternatives']
    if first[0]['similarity'] - first[1]['similarity'] >= .04:
        continue
    frame = cv2.imread(item['image'])
    patch, boundaries = rectify(frame, reading['quad'])
    left_base, right_base = boundaries[:2]
    crops = []
    for left_delta in (4, 8, 12, 16):
        for right_delta in (8, 12, 16, 20):
            left, right = left_base + left_delta, right_base - right_delta
            if right - left < 40:
                continue
            crops.append(dict(left=left, right=right, **rank_crop(patch[:, left:right])))
    counts = {}
    for crop in crops:
        counts[crop['candidate']] = counts.get(crop['candidate'], 0) + 1
    ordered = sorted(counts, key=lambda name: (counts[name],
                     np.mean([c['score'] for c in crops if c['candidate'] == name])), reverse=True)
    selected = ordered[0] if ordered else reading['candidate'][0]
    selected_crops = [c for c in crops if c['candidate'] == selected]
    row = dict(image=item['image'], truth=item['truth'], old=reading['candidate'],
               baseline_crop_boundaries=boundaries, votes=counts, selected=selected,
               selected_support=max(counts.values(), default=0), total_crops=len(crops),
               selected_mean_score=float(np.mean([c['score'] for c in selected_crops])) if selected_crops else 0.,
               selected_margin_mean=float(np.mean([c['margin'] for c in selected_crops])) if selected_crops else 0.,
               crops=crops)
    rows.append(row)
    if selected != reading['candidate'][0] or item['truth'] != item['result']['building_name']:
        print(Path(item['image']).name, item['truth'], reading['candidate'],
              '->', selected, counts, flush=True)
report = dict(scope='Generic narrow crops over existing glyph inventory; exploratory development replay',
              margin_gate=.04, crop_count=len(rows), elapsed_s=time.monotonic()-start, rows=rows)
(OUT / 'crop_ensemble_probe.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
print('ambiguous', len(rows), 'current top correct',
      sum(r['old'][0] == r['truth'][0] for r in rows), 'ensemble top correct',
      sum(r['selected'] == r['truth'][0] for r in rows), flush=True)
