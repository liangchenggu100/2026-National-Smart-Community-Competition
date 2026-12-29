"""用 task_worker 的 3 帧投票规则，对同一栋楼连续的现场帧（按标注楼名分组，每组取最多3帧）评估。"""
import sys,json,cv2,itertools
from pathlib import Path
sys.path.insert(0,'/home/mowen/newznzc_ws/vision_training'); sys.path.insert(0,'/home/mowen/newznzc_ws/src/competition/scripts')
import predict as P
import task_worker as W
model,meta,d=P.load_model('building_fire',Path(sys.argv[1]))
anns=json.load(open('/home/mowen/newznzc_ws/vision_training/annotations/building_fire_live_20261122/annotations.json'))['images'][76:]
w=W.TaskWorker.__new__(W.TaskWorker); w.models={'building_fire':(model,meta,d)}; w.staged_images={}
w._save_annotated=lambda *a,**k: None; w._representative=lambda a,i: []
groups=[list(g) for k,g in itertools.groupby(anns,key=lambda e:(e['building_name'],e['fire_count']))]
ok=0
for g in groups:
    frames=[(e['image'],cv2.imread(e['image'])) for e in (g*3)[:3]]
    r=w._building('building_A',frames,'x')
    good=r['sentence']=='%s发现火灾隐患%d个'%(g[0]['building_name'],g[0]['fire_count']); ok+=good
    print('OK ' if good else 'BAD', g[0]['building_name'],g[0]['fire_count'],'帧数',len(g),'->',r['sentence'])
print('%s：%d/%d 组正确'%(Path(sys.argv[1]).name,ok,len(groups)))
