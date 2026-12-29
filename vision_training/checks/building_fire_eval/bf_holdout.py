"""留出帧评估（未参与楼名训练）：单帧楼名/火苗，以及 task_worker 3 帧投票（同一楼名的留出帧+同组其他照片中未参与训练的…此处按单帧×3复制估算）。"""
import sys,json,cv2
from pathlib import Path
sys.path.insert(0,'/home/mowen/newznzc_ws/vision_training')
import predict as P
hold=json.load(open('annotations/building_names_20261123/holdout_frames.json'))
for B in sys.argv[1:]:
    model,meta,_=P.load_model('building_fire',Path(B))
    n=f=b=0; bad=[]
    for e in hold:
        r=P.infer(model,meta,cv2.imread(e['image']))
        a=r.get('building_name')==e['building_name']; c=r.get('fire_count')==e['fire_count']; n+=a; f+=c; b+=a and c
        if not (a and c): bad.append((e['building_name'],e['fire_count'],r.get('building_name'),r.get('fire_count')))
    print('%s 留出%d帧：楼名 %d 火苗 %d 都对 %d'%(Path(B).name,len(hold),n,f,b)); [print('   ',x) for x in bad]
