import sys,json,cv2
sys.path.insert(0,'/home/mowen/newznzc_ws/vision_training')
import predict as P
from pathlib import Path
model,meta,_=P.load_model('building_fire',Path(sys.argv[1]))
d=json.load(open('annotations/building_fire_live_20261122/annotations.json'))['images']
for e in d:
    if not any(k in e['image'] for k in sys.argv[2:]): continue
    raw=P.infer(model,dict(meta,building_thresholds={'nameplate':0.0,'fire_icon':0.0}),cv2.imread(e['image']))
    r=P.infer(model,meta,cv2.imread(e['image']))
    print(e['image'].split('/')[-1], e['building_name'], e['fire_count'], '->', r.get('building_name'), r.get('fire_count'), r.get('status'), r.get('name_score'), r.get('name_margin'))
    print('   gt', [ (o['label'][0],o['bbox']) for o in e['objects']])
    print('   det', [(o['label'][0],round(o['confidence'],2),[int(v) for v in o['bbox']]) for o in r['detections']])
    print('   keys', {k:v for k,v in r.items() if k not in ('detections',)} )
