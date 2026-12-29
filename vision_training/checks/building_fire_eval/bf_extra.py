import sys,json,cv2,glob
from pathlib import Path
sys.path.insert(0,'/home/mowen/newznzc_ws/vision_training')
import predict as P
model,meta,_=P.load_model('building_fire',Path(sys.argv[1]))
rev=json.load(open('annotations/building_name_live_20261120/annotations.json'))['images']
ok=sum(P.infer(model,meta,cv2.imread(e['image'])).get('building_name')==e['building_name'] for e in rev)
print('历史现场12帧楼名',ok,'/',len(rev))
neg=[f for f in glob.glob('/home/mowen/newznzc_ws/src/competition/datasets/0[1378]_*/**/images/*.png',recursive=True)][:150]
fp=0
for f in neg:
    r=P.infer(model,meta,cv2.imread(f))
    if r.get('building_name'): fp+=1
print('非楼宇照片读出楼名',fp,'/',len(neg))
