#!/usr/bin/env python3
import copy,hashlib,json,sys
from collections import Counter
from pathlib import Path
import cv2,numpy as np
WS=Path('/home/mowen/newznzc_ws')
OUT=WS/'vision_training/checks/parking_new_vehicle_20261123'
ANN=WS/'vision_training/annotations/parking_new_vehicle_20261123'
# Manually reviewed actual visible vehicle bodies; x1,y1,x2,y2 in original 640x480.
N=lambda b:dict(label='normal',bbox=b)
F=lambda b:dict(label='fallen',bbox=b)
boxes={
 '20261123_202154_6znehwlk':[[]],
 '20261123_204823_r72tr83n':[[] for _ in range(6)],
 '20261123_205026_q2l086kp':[[N(b)] for b in [[239,294,319,474],[33,304,119,462],[209,307,290,461],[507,301,602,462],[365,304,445,453],[206,302,291,478]]],
 '20261123_205111_84nchf48':[[F(b)] for b in [[147,363,308,466],[41,365,199,463],[394,354,566,458],[324,364,485,454],[434,354,605,457],[282,363,432,451]]],
 '20261123_205157_zr32bztg':[[F(b)] for b in [[369,356,537,454],[115,372,306,480],[69,377,276,480],[358,376,565,480],[487,370,640,480],[360,383,573,480]]],
 '20261123_205256_mp981jn9':[
  [N([17,308,122,453]),N([250,286,323,442]),F([426,357,594,453])],
  [F([0,373,75,435]),N([160,297,242,447]),N([351,282,445,429]),F([497,344,640,420])],
  [F([0,372,199,454]),N([263,299,359,429]),N([408,280,522,405]),F([537,333,640,393])],
  [F([0,352,156,410]),N([141,309,231,421]),N([290,294,368,430]),F([430,374,625,473])],
  [F([0,365,169,455]),N([154,311,256,458]),N([270,305,363,474]),N([375,281,455,475]),F([605,380,640,480])],
  [F([0,388,169,480]),N([206,311,293,464]),N([323,307,417,463]),N([400,285,519,449]),F([542,365,640,415])]
 ],
 '20261123_205427_jas7qf16':[
  [F([0,383,143,480]),N([203,309,285,465]),N([324,304,421,465]),F([435,359,625,442]),F([550,353,640,410])],
  [N([57,309,151,465]),N([205,306,301,473]),F([329,362,547,445]),F([459,344,625,400])],
  [F([0,380,69,413]),N([66,310,154,441]),N([174,307,243,440]),F([278,356,423,441]),F([447,355,614,430])],
  [F([62,365,239,452]),F([220,373,331,445]),N([354,305,427,453]),F([458,357,640,461])],
  [F([0,394,138,470]),N([175,313,250,461]),F([272,362,440,441]),F([443,353,592,411])],
  [F([0,369,152,444]),F([137,380,247,445]),N([239,311,323,454]),F([359,364,540,471]),F([592,384,640,447])]
 ]
}
images=[]
for entry in json.loads((OUT/'inventory.json').read_text()):
 s=entry['session']
 if not entry['images']:continue
 assert len(entry['images'])==len(boxes[s])
 tiles=[]
 for i,(path,objects) in enumerate(zip(entry['images'],boxes[s]),1):
  frame=cv2.imread(path);assert frame.shape[:2]==(480,640)
  for j,obj in enumerate(objects,1):
   x1,y1,x2,y2=obj['bbox'];assert 0<=x1<x2<=640 and 0<=y1<y2<=480
   obj['truncated']=x1==0 or x2==640 or y2==480
   if obj['truncated']:obj['review_note']='Visible vehicle body at image boundary; stance checked visually including neighboring views of the same placement.'
   color=(0,220,0) if obj['label']=='normal' else (0,140,255)
   cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
   cv2.putText(frame,'%d %s'%(j,obj['label']),(max(0,x1),max(16,y1-3)),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
  images.append(dict(image=path,sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),width=640,height=480,source_group=s,objects=objects,reviewed=True,reviewed_by='Codex visual inspection, not user-confirmed boxes',review_basis='Actual visible stance and full visible vehicle body; boundary fragments checked against neighboring views, not scene labels or fixed counts.'))
  cv2.putText(frame,'#%d normal=%d fallen=%d'%(i,sum(x['label']=='normal' for x in objects),sum(x['label']=='fallen' for x in objects)),(5,25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255),2)
  tiles.append(frame)
 canvas=np.full((480*((len(tiles)+2)//3),1920,3),235,np.uint8)
 for i,t in enumerate(tiles):y,x=divmod(i,3);canvas[y*480:(y+1)*480,x*640:(x+1)*640]=t
 cv2.imwrite(str(OUT/(s+'_manual_boxes.jpg')),canvas)
new=dict(format='independent_detection_boxes_v1',task='bike_state',labels=['normal','fallen'],dataset_revision='20261123_parking_new_yellow_vehicle',label_basis='Codex visual review of all 37 images; one vehicle one visible body box, separate normal/fallen; partial vehicles retained.',limitations=['Development training images only, no independent test.', 'Several severely truncated boundary vehicles, stance reviewed using neighboring views of the same arrangement.'],images=images)
oldpath=WS/'vision_training/models/bike_state/20261116_195945_creo7djb/annotations.json'
old=json.loads(oldpath.read_text());combined=copy.deepcopy(old);combined['images']+=images
combined['dataset_revision']='20261123_old46_plus_new37_parking_only'
combined['source_annotations']=[str(oldpath),str(ANN/'new_37.json')]
combined['limitations']+=new['limitations']
for name,data in [('new_37.json',new),('combined.json',combined)]:
 p=ANN/name;assert not p.exists(),p;p.write_text(json.dumps(data,ensure_ascii=False,indent=2))
 print(name,len(data['images']),dict(Counter(o['label'] for im in data['images'] for o in im['objects'])))
assert combined['images'][:46]==old['images']
sys.path.insert(0,str(WS/'vision_training'));import detector
loaded=detector.load_data(ANN/'combined.json');print('validated',len(loaded['images']))
