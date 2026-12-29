import sys,json,cv2,numpy as np
from pathlib import Path
sys.path.insert(0,'/home/mowen/newznzc_ws/vision_training')
import predict as P, detector as core
model,meta,_=P.load_model('building_fire',Path('/home/mowen/newznzc_ws/vision_training/latest_building_fire_reader.json'))
fm,fmeta=meta['fire_detector']
prop=json.load(open('/tmp/bn_prop.json'))
# 每帧火苗数（目视核对）：按组默认，个别帧覆盖
group_fire=[1,1,2,2,2,2,2,0,1,1,1,1,1,1,1,1,None,1,1,1,1,1,1,1]
override={64:0,65:0,66:1,67:1}
name_fix={i:'华庭大厦' for i in range(36,40)}   # “华府”场次实际贴的是华庭名牌
exclude={76}
manual_plate={25:[196,152,356,240],26:[306,166,448,245],27:[237,157,390,227],68:[306,133,462,198],4:[328,170,479,240],70:[202,52,455,140],74:[190,142,325,208],75:[193,120,350,188]}                                    # 名牌被画面左边缘截断
def refine_plate(frame,box):
    """把名牌框扩到整张白纸：亮且不饱和的连通区，与检测框重叠的那块。"""
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV); m=((hsv[:,:,1]<60)&(hsv[:,:,2]>120)).astype(np.uint8)
    x1,y1,x2,y2=box; w,h=x2-x1,y2-y1
    X1,Y1,X2,Y2=max(0,x1-w//2),max(0,y1-h),min(640,x2+w//2),min(480,y2+h)
    sub=m[Y1:Y2,X1:X2]; sub=cv2.morphologyEx(sub,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,lab,st,_=cv2.connectedComponentsWithStats(sub,8); best=None
    for i in range(1,n):
        a,b,c,d,area=st[i]
        ox=max(0,min(a+c+X1,x2)-max(a+X1,x1)); oy=max(0,min(b+d+Y1,y2)-max(b+Y1,y1))
        if ox*oy<0.3*w*h or c>3*w or d>3*h: continue
        if best is None or ox*oy>best[0]: best=(ox*oy,[int(a+X1),int(b+Y1),int(a+c+X1),int(b+d+Y1)])
    return best[1] if best else box
out=[]
for i,o in enumerate(prop):
    if i in exclude: continue
    frame=cv2.imread(o['image'])
    plates=sorted(o['plates'],key=lambda p:p[1])
    if not plates:
        low=[d for d in core.detect(model,frame,meta['labels'],meta['image_size'],0.03) if d['label']=='nameplate']
        plates=sorted([[int(v) for v in d['bbox']]+[d['confidence']] for d in low],key=lambda p:-p[4])
    if not plates and i not in manual_plate: print('no plate',i); continue
    if not plates: plates=[manual_plate[i]+[1.0]]
    top=plates[0]
    # 与最上面那个重叠的候选合并（重复/半框）
    group=[p for p in plates if max(0,min(p[2],top[2])-max(p[0],top[0]))*max(0,min(p[3],top[3])-max(p[1],top[1]))>0]
    plate=[min(p[0] for p in group),min(p[1] for p in group),max(p[2] for p in group),max(p[3] for p in group)]
    plate=manual_plate.get(i,plate)
    want=override.get(i,group_fire[i//4])
    fires=[d for d in core.detect(fm,frame,fmeta['labels'],fmeta['image_size'],0.03) if d['label']=='fire_icon']
    fires=P.filter_building_objects(fires,{'nameplate':1.0,'fire_icon':0.03})
    fires=[f for f in fires if (f['bbox'][1]+f['bbox'][3])/2>plate[3] and 8<f['bbox'][0] and f['bbox'][2]<632
           and plate[0]-1.5*(plate[2]-plate[0])<(f['bbox'][0]+f['bbox'][2])/2<plate[2]+1.5*(plate[2]-plate[0])]
    fires=sorted(fires,key=lambda f:-f['confidence'])[:want]
    out.append(dict(index=i,image=o['image'],name=name_fix.get(i,o['name']),plate=plate,
                    fires=[[int(v) for v in f['bbox']] for f in fires],fire_conf=[round(f['confidence'],2) for f in fires],want=want))
json.dump(out,open('/tmp/bn_labels.json','w'),ensure_ascii=False)
short=[(o['index'],len(o['fires']),o['want'],o['fire_conf']) for o in out if len(o['fires'])<o['want'] or (o['fire_conf'] and min(o['fire_conf'])<0.3)]
print('labeled',len(out),'short/low-conf fires',short)
t=[]
for o in out:
    f=cv2.imread(o['image']); cv2.rectangle(f,tuple(o['plate'][:2]),tuple(o['plate'][2:]),(0,255,0),2)
    for b in o['fires']: cv2.rectangle(f,tuple(b[:2]),tuple(b[2:]),(0,0,255),2)
    f=cv2.resize(f,(320,240)); cv2.putText(f,'%d f%d'%(o['index'],len(o['fires'])),(4,232),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,0,255),2); t.append(f)
while len(t)%16: t.append(t[0]*0)
for s in range(0,len(t),16): cv2.imwrite('/tmp/bnl_%d.jpg'%(s//16),cv2.vconcat([cv2.hconcat(t[s+r*4:s+r*4+4]) for r in range(4)]))
