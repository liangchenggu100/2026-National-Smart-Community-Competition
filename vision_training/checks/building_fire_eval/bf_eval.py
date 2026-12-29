import sys,json,cv2
from pathlib import Path
sys.path.insert(0,'/home/mowen/newznzc_ws/vision_training')
import predict as P
bundle=Path(sys.argv[1]); d=json.load(open('/home/mowen/newznzc_ws/vision_training/annotations/building_fire_live_20261122/annotations.json'))['images']
sets={'old76':d[:76],'live24':d[76:]}
model,meta,_=P.load_model('building_fire',bundle)
for k,anns in sets.items():
    no=fo=bo=0; rows=[]
    for e in anns:
        r=P.infer(model,meta,cv2.imread(e['image'])); n=r.get('building_name'); c=r.get('fire_count')
        a=n==e['building_name']; b=c==e['fire_count']; no+=a; fo+=b; bo+=a and b
        if not(a and b): rows.append((Path(e['image']).parent.parent.name[-8:],Path(e['image']).name[:5],e['building_name'],e['fire_count'],n,c))
    print('%s %s: 楼名 %d/%d 火苗 %d/%d 都对 %d/%d'%(bundle.name,k,no,len(anns),fo,len(anns),bo,len(anns)),flush=True)
    if '-v' in sys.argv:
        for r in rows: print('   ',r)
