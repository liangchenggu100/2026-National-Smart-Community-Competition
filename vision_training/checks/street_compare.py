import sys,glob,cv2,re
from pathlib import Path
sys.path.insert(0,'/home/mowen/newznzc_ws/vision_training')
import predict as P, street_vehicles as S
src=open('annotations/street_vehicle_20261122/build.py').read()
GT=eval(re.search(r'GT = (\{.*?\})\n',src,re.S).group(1))
base='/home/mowen/newznzc_ws/src/competition/datasets/08_非机动车'
oldm,oldmeta,_=P.load_model('bike_state'); oldmeta=dict(oldmeta,confidence=S.CONFIDENCE)
newm,newmeta,_=P.load_model('bike_presence',Path('models/bike_presence/20261123_172556_ovk19b_b'))
o=n=t=0
for ses,gt in GT.items():
    for f,g in zip(sorted(glob.glob(base+'/*/'+ses+'/images/*')),gt):
        fr=cv2.imread(f)
        a=len(S.foreground(P.infer(oldm,oldmeta,fr),fr)); b=len(S.counted_objects(P.infer(newm,newmeta,fr),fr))
        o+=a==g; n+=b==g; t+=1
        if a!=g or b!=g: print(ses[-8:],Path(f).name[:5],'真值',g,'现导航',a,'新模型',b)
print('11-22 六点42张：现导航方法 %d/%d，GPT新街区模型 %d/%d（新模型训练用过这些图）'%(o,t,n,t))
