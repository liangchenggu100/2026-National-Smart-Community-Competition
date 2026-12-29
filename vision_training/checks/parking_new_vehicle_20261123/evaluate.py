#!/usr/bin/env python3
import argparse,json,sys,time
from collections import Counter
from pathlib import Path
import cv2
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'vision_training'))
import detector as D
import predict as P
p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
data=D.load_data(ROOT/'vision_training/annotations/parking_new_vehicle_20261123/combined.json')
model,meta,directory=P.load_model('bike_state',args.model)
args.output.mkdir(parents=True,exist_ok=True)
rows=[];started=time.monotonic()
for i,item in enumerate(data['images']):
 frame=cv2.imread(item['image']);before=time.monotonic();result=P.infer(model,meta,frame);elapsed=time.monotonic()-before
 pred=result['detections'];truth=item['objects']
 expected=dict(Counter(o['label'] for o in truth));actual=dict(Counter(o['label'] for o in pred))
 used=set();matched=0
 for obj in truth:
  candidates=[(D.iou(obj['bbox'],x['bbox']),j) for j,x in enumerate(pred) if j not in used and x['label']==obj['label']]
  if candidates:
   overlap,j=max(candidates)
   if overlap>=.5:matched+=1;used.add(j)
 row=dict(image=item['image'],group='old46' if i<46 else 'new37',source_group=item['source_group'],expected=expected,predicted=actual,count_correct=expected==actual,all_boxes_correct=matched==len(truth)==len(pred),matched_boxes=matched,expected_boxes=len(truth),predicted_boxes=len(pred),missed_boxes=len(truth)-matched,extra_boxes=len(pred)-matched,detections=pred,elapsed_s=elapsed)
 rows.append(row)
 if i>=46 or not row['all_boxes_correct']:cv2.imwrite(str(args.output/('%03d.png'%(i+1))),P.annotate(frame,result))
def summarize(group):
 r=[x for x in rows if group=='all83' or x['group']==group];empty=[x for x in r if not x['expected']]
 return dict(images=len(r),state_counts_correct=sum(x['count_correct'] for x in r),all_boxes_correct=sum(x['all_boxes_correct'] for x in r),matched_boxes=sum(x['matched_boxes'] for x in r),expected_boxes=sum(x['expected_boxes'] for x in r),missed_boxes=sum(x['missed_boxes'] for x in r),extra_boxes=sum(x['extra_boxes'] for x in r),empty_images=len(empty),empty_false_positive_images=sum(bool(x['predicted']) for x in empty))
report=dict(scope='development_training_replay_only_not_independent_accuracy',model=str(directory),confidence=meta['confidence'],nms_iou=meta['nms_iou'],matching_iou=.5,summary={k:summarize(k) for k in ['old46','new37','all83']},elapsed_s=time.monotonic()-started,results=rows)
D.write_json(args.output/'results.json',report)
print(json.dumps({k:v for k,v in report.items() if k!='results'},ensure_ascii=False,indent=2),flush=True)
