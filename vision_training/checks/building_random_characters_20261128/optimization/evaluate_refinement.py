"""Replay saved development images without camera, speech or referee upload."""
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'vision_training'))
import building_characters as chars
import building_name_glyph as glyph
import predict

OUT = Path(__file__).resolve().parent
cases = json.loads((OUT / 'augmented_field_evaluation.json').read_text())['rows']
previous_fire = {r['image']: r['new']['fire_count'] for r in json.loads(
    (OUT.parent / 'repair/paired_evaluation.json').read_text())['rows']}
for folder in ('20261128_195306_tjvhyh2n', '20261128_201431_19zqol4l'):
    old = json.loads((ROOT / 'vision_training/checks/building_fire' / folder / '0001.json').read_text())
    key = old['source_image']
    if '201431' in folder:
        key = 'vision_training/checks/building_fire/' + folder + '/source_dalou.png'
    previous_fire[key] = old['fire_count']
model, metadata, directory = predict.load_model('building_fire', OUT / 'refined_candidate_bundle.json')
# TorchScript's second invocation also performs compilation; exclude startup.
warm = cv2.imread(cases[0]['image'])
predict.infer(model, metadata, warm)
predict.infer(model, metadata, warm)
rows = []
for index, case in enumerate(cases, 1):
    frame = cv2.imread(case['image'])
    started = time.monotonic()
    result = predict.infer(model, metadata, frame)
    row = {k: case[k] for k in ('image', 'truth', 'group', 'old_name')}
    row.update(result=result, correct=result['building_name'] == case['truth'],
               old_fire_count=previous_fire[case['image']], elapsed_s=time.monotonic() - started)
    rows.append(row)
    if result['building_name'] != case['old_name']:
        print(case['truth'], case['old_name'], '->', result['building_name'], flush=True)
        cv2.imwrite(str(OUT / (Path(case['image']).stem + '_refined.jpg')), predict.annotate(frame, result))
    if index % 20 == 0:
        print('Full pipeline', index, '/', len(cases), flush=True)
summary = {}
for group in sorted({r['group'] for r in rows}):
    rr = [r for r in rows if r['group'] == group]
    summary[group] = dict(total=len(rr), old_correct=sum(r['old_name'] == r['truth'] for r in rr),
                          new_correct=sum(r['correct'] for r in rr),
                          regressions=sum(r['old_name'] == r['truth'] and not r['correct'] for r in rr),
                          fire_unchanged=sum(r['old_fire_count'] == r['result']['fire_count'] for r in rr))
report = dict(scope='Development replay, including images used for diagnosis; not independent field accuracy',
              summary=summary, rows=rows)
(OUT / 'refined_full_pipeline_evaluation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)

old_reader, old_meta = glyph.load_reader(ROOT / 'vision_training/models/building_name_glyph/20261128_random_prefix_v1')
new_reader, new_meta = metadata['name_reader']
rng = np.random.RandomState(2811)
vocabulary = old_reader['glyph_reader'][0]['characters']
synthetic = []
for fontname in chars.TEST_FONTS:
    font = ImageFont.truetype(str(chars.FONTS / fontname), 30, index=chars.FONT_INDEX)
    for _ in range(16):
        name = ''.join(rng.choice(list(vocabulary), 2)) + '大厦'
        canvas = Image.new('RGB', (400, 240), (190, 190, 190))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((110, 52, 252, 103), fill='white')
        draw.text((118, 54), name, fill='black', font=font)
        frame = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)
        old = glyph.read_scene(frame, old_reader, old_meta)
        new = glyph.read_scene(frame, new_reader, new_meta)
        synthetic.append(dict(truth=name, font=fontname, old=old.get('name'), new=new.get('name')))
synthetic_report = dict(scope='Synthetic random names, held-out faces of same font families; not field accuracy',
                        total=len(synthetic), old_correct=sum(r['old'] == r['truth'] for r in synthetic),
                        new_correct=sum(r['new'] == r['truth'] for r in synthetic),
                        regressions=sum(r['old'] == r['truth'] and r['new'] != r['truth'] for r in synthetic), rows=synthetic)
(OUT / 'random_name_synthetic_regression.json').write_text(json.dumps(synthetic_report, ensure_ascii=False, indent=2) + '\n')
print('Random synthetic names', {k: v for k, v in synthetic_report.items() if k != 'rows'}, flush=True)
