#!/usr/bin/env python3
"""11-22 火灾大楼现场纠错：两批共25帧，19号手挡名牌排除，24帧人工复核（Claude目视逐张核对楼名、火苗框；
背景玩具车/重复框不标）。生成：检测标注 = 原76张 + 24张；楼名纠错 = 原12张现场复核 + 24张。"""
import glob, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from gt import GT
WS = Path('/home/mowen/newznzc_ws')
OLD = WS/'vision_training/annotations/building_fire_ABC_20261120/annotations.json'
OLD_REVIEW = WS/'vision_training/annotations/building_name_live_20261120/annotations.json'
BASE = WS/'src/competition/datasets/04_楼宇火灾/现场纠错'
files = sorted(glob.glob(str(BASE/'20261122_174529_64ilxhg6/images/*'))) + sorted(glob.glob(str(BASE/'20261122_175236_ov7n35e1/images/*')))
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
here = Path(__file__).parent
old = json.loads(OLD.read_text())
new = []
for i, (name, plate, fires) in GT.items():
    f = files[i]
    new.append(dict(image=f, sha256=sha(f), width=640, height=480, reviewed=True, reviewed_by='Claude_visual_review_20261122',
                    collection_point='live', session=Path(f).parent.parent.name, review_id='L%02d' % i,
                    building_name=name, fire_count=len(fires),
                    objects=[dict(label='nameplate', bbox=plate)] + [dict(label='fire_icon', bbox=b) for b in fires]))
det = dict(old, images=old['images'] + new, dataset_revision='ABC_plus_live_20261122',
           limitations=old.get('limitations', []) + ['24 live correction frames 20261122 included; not an independent test.'])
(here/'annotations.json').write_text(json.dumps(det, ensure_ascii=False, indent=1))
review = json.loads(OLD_REVIEW.read_text())
review['images'] = review['images'] + [dict(image=e['image'], sha256=e['sha256'], nameplate_bbox=e['objects'][0]['bbox'],
    building_name=e['building_name'], fire_count=e['fire_count'], reviewed=True, use='correction', review_id=e['review_id'])
    for e in new]
(here/'name_review.json').write_text(json.dumps(review, ensure_ascii=False, indent=1))
print('detector images', len(det['images']), 'name review', len(review['images']))
