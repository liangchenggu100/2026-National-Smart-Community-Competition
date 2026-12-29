#!/usr/bin/env python3
"""街区非机动车（6个点位、人偶面前0或1辆）标注：旧36张 + 11-22 新42张。
新图框：先与同点位无车帧做差分自动定位，再逐张目视核对，10张手工改框（Claude 11-22）。只标人偶面前的车，远处背景车不标（与旧36张一致）。"""
import hashlib, json, glob, sys
from pathlib import Path
sys.path.insert(0, '/tmp')
WS = Path('/home/mowen/newznzc_ws')
OLD = WS/'vision_training/models/bike_presence/20261121_164554_p13q1jjs/annotations.json'
BASE = WS/'src/competition/datasets/08_非机动车'
GT = {'20261122_123535_v3svs30g':[1,1,1,1,1,1], '20261122_130821_e5p48jzs':[0,0,1,1,1,1],
      '20261122_131112_h4idw3h_':[0,0,1,1,1,1], '20261122_131214_33613t7b':[0,0,1,1,1,1],
      '20261122_131349_ue6e630s':[0,0,1,1,1,1], '20261122_131611_tjjv8vrl':[0,0,1,1,1,1],
      '20261122_131817_u7qba1_t':[0,0,1,1,1,1]}
POINT = {'20261122_123535_v3svs30g':'A1','20261122_130821_e5p48jzs':'A1','20261122_131112_h4idw3h_':'A2',
         '20261122_131214_33613t7b':'A3','20261122_131349_ue6e630s':'B1','20261122_131611_tjjv8vrl':'B2','20261122_131817_u7qba1_t':'B3'}
def build(exclude=()):
    old = json.loads(OLD.read_text())
    boxes = json.load(open('/tmp/nv_boxes2.json'))
    desk = {Path(k).name: v for k, v in boxes.items()}
    images = [dict(e, point='A_old') for e in old['images']]
    for ses, gt in GT.items():
        if ses in exclude: continue
        for f, g in zip(sorted(glob.glob(str(BASE/'*'/ses/'images/*'))), gt):
            b = desk[Path(f).name]
            images.append(dict(image=f, sha256=hashlib.sha256(open(f,'rb').read()).hexdigest(), width=640, height=480,
                               source_group=ses, point=POINT[ses], reviewed=True,
                               objects=[dict(label='non_motor_vehicle', bbox=[int(v) for v in b])] if g else []))
    return dict(format='independent_detection_boxes_v1', task='bike_presence', labels=['non_motor_vehicle'],
                dataset_revision='street_6_points_20261122', label_basis=old['label_basis'] + ' Only vehicles in front of the mannequins.',
                excluded_groups=list(exclude), images=images)
if __name__ == '__main__':
    here = Path(__file__).parent
    json.dump(build(), open(here/'annotations.json','w'), ensure_ascii=False, indent=1)
    json.dump(build(('20261122_131817_u7qba1_t',)), open(here/'annotations_holdout_B3.json','w'), ensure_ascii=False, indent=1)
    print('ok')
