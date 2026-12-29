#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立CPU检测试训/图片回放；只读照片和旧YOLO兼容层，不接ROS或巡航。"""
import argparse
from collections import Counter
import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import tempfile
import time

sys.path[:] = [p for p in sys.path if 'python2.7' not in p]
import cv2
import numpy as np
import torch
from torchvision.ops import nms

HERE = Path(__file__).resolve().parent
COMPAT = HERE.parent / 'src/competition/scripts'
sys.path.insert(0, str(COMPAT))
from people_yolov5_compat import load_legacy, ComputeLoss

BASE = COMPAT.parent / 'models/base/yolov5s.pt'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=str(path.parent), suffix='.json')
    import os
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
        os.replace(temp, str(path))
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def load_data(path):
    data = json.loads(Path(path).read_text())
    if data.get('format') != 'independent_detection_boxes_v1' or not data.get('labels'):
        raise ValueError('标注格式不符')
    labels = data['labels']
    if not re.fullmatch(r'[a-z][a-z0-9_]{0,63}', data.get('task', '')):
        raise ValueError('非法任务名')
    if not isinstance(labels, list) or any(not isinstance(x, str) or not x for x in labels) or len(set(labels)) != len(labels) or not data.get('images'):
        raise ValueError('类别或图片清单为空/重复')
    seen = set()
    for item in data['images']:
        if item.get('reviewed') is not True:
            raise ValueError('图片标注尚未复核：'+item['image'])
        if sha(item['image']) != item['sha256'] or item['sha256'] in seen:
            raise ValueError('原图变动或内容重复：'+item['image'])
        seen.add(item['sha256'])
        frame = cv2.imread(item['image'])
        if frame is None or list(frame.shape[:2]) != [item['height'], item['width']]:
            raise ValueError('图片尺寸不符')
        for obj in item['objects']:
            box = obj['bbox']
            if obj['label'] not in labels or len(box) != 4 or any(type(v) is not int for v in box) or not (0 <= box[0] < box[2] <= item['width'] and 0 <= box[1] < box[3] <= item['height']):
                raise ValueError('非法框或类别')
    counts = Counter(o['label'] for im in data['images'] for o in im['objects'])
    if any(counts[label] < 2 for label in labels):
        raise ValueError('每类至少要有2个实际目标框')
    return data


def prepare(frame, objects, labels, size, variant=0, rng=None):
    h, w = frame.shape[:2]
    ratio = min(size/w, size/h)
    rw, rh = int(round(w*ratio)), int(round(h*ratio))
    left, top = (size-rw)//2, (size-rh)//2
    image = np.full((size, size, 3), 114, np.uint8)
    image[top:top+rh, left:left+rw] = cv2.resize(frame, (rw, rh))
    boxes = np.asarray([o['bbox'] for o in objects], np.float32).reshape(-1, 4)
    boxes[:, [0, 2]] = boxes[:, [0, 2]]*(rw/w)+left
    boxes[:, [1, 3]] = boxes[:, [1, 3]]*(rh/h)+top
    if variant == 1:
        image = image[:, ::-1].copy()
        boxes[:, [0, 2]] = size-boxes[:, [2, 0]]
    elif variant > 1:
        rng = rng or random.Random(42)
        scale = rng.uniform(.92, 1.08)
        tx, ty = size*(1-scale)/2+rng.uniform(-.02, .02)*size, size*(1-scale)/2+rng.uniform(-.02, .02)*size
        image = cv2.warpAffine(image, np.float32([[scale, 0, tx], [0, scale, ty]]), (size, size), borderValue=(114, 114, 114))
        boxes[:, [0, 2]] = boxes[:, [0, 2]]*scale+tx
        boxes[:, [1, 3]] = boxes[:, [1, 3]]*scale+ty
        boxes = np.clip(boxes, 0, size)
        image = np.clip(image.astype(float)*rng.uniform(.8, 1.2), 0, 255).astype(np.uint8)
    rows = []
    for obj, box in zip(objects, boxes):
        x1, y1, x2, y2 = box
        if x2-x1 >= 2 and y2-y1 >= 2:
            rows.append([0, labels.index(obj['label']), (x1+x2)/(2*size), (y1+y2)/(2*size), (x2-x1)/size, (y2-y1)/size])
    tensor = torch.from_numpy(image[:, :, ::-1].transpose(2, 0, 1).copy()).float().div_(255).unsqueeze(0)
    return tensor, torch.tensor(rows, dtype=torch.float32).reshape(-1, 6), (rw/w, rh/h, left, top)


def build(labels):
    saved = load_legacy(BASE)
    model = (saved.get('ema') or saved['model']).float().eval()
    head = model.model[-1]
    old_nc, old_no = head.nc, head.no
    previous = list(head.m)
    head.nc, head.no = len(labels), 5+len(labels)
    head.m = torch.nn.ModuleList(torch.nn.Conv2d(m.in_channels, head.na*head.no, 1) for m in previous)
    with torch.no_grad():
        for before, after in zip(previous, head.m):
            w, b = before.weight.view(head.na, old_no, -1), before.bias.view(head.na, old_no)
            nw, nb = after.weight.view(head.na, head.no, -1), after.bias.view(head.na, head.no)
            nw[:, :5], nb[:, :5] = w[:, :5], b[:, :5]
            for k, label in enumerate(labels):
                if label in ('normal', 'fallen') and old_nc == 80:
                    nw[:, k+5], nb[:, k+5] = w[:, 8], b[:, 8]  # COCO motorcycle visual starting point
                elif label == 'non_motor_vehicle' and old_nc == 80:
                    # Competition vehicles include bicycles and electric motorcycles.
                    nw[:, k+5], nb[:, k+5] = w[:, [6, 8]].mean(1), b[:, [6, 8]].mean(1)
                else:
                    nw[:, k+5], nb[:, k+5] = w[:, 5:].mean(1), -2.
    head.grid = [torch.empty(0) for _ in range(head.nl)]
    head.anchor_grid = [torch.empty(0) for _ in range(head.nl)]
    head.export = False
    configure_single_class(head)
    model.names = dict(enumerate(labels))
    for p in model.parameters():
        p.requires_grad_(False)
    for p in head.parameters():
        p.requires_grad_(True)
    model.hyp = dict(box=.05, obj=1., cls=.5, cls_pw=1., obj_pw=1., fl_gamma=0., anchor_t=4., label_smoothing=.02)
    return model


def configure_single_class(head):
    """YOLO nc=1 skips class loss: use objectness without an untrained COCO class gate."""
    if head.nc != 1:
        return
    with torch.no_grad():
        for layer in head.m:
            layer.weight.view(head.na, head.no, -1)[:, 5:] = 0
            layer.bias.view(head.na, head.no)[:, 5:] = 10


def features(model, tensor):
    saved, x = [], tensor
    for layer in list(model.model)[:-1]:
        if layer.f != -1:
            x = saved[layer.f] if isinstance(layer.f, int) else [x if j == -1 else saved[j] for j in layer.f]
        x = layer(x)
        saved.append(x if layer.i in model.save else None)
    return [saved[i].detach() for i in model.model[-1].f]


def detect(model, frame, labels, size, confidence=.25):
    tensor, _, mapping = prepare(frame, [], labels, size)
    with torch.no_grad():
        predictions = model(tensor)[0][0]
    scores, classes = (predictions[:, 5:]*predictions[:, 4:5]).max(1)
    selected = scores >= confidence
    values, scores, classes = predictions[selected], scores[selected], classes[selected]
    boxes = torch.cat((values[:, :2]-values[:, 2:4]/2, values[:, :2]+values[:, 2:4]/2), 1)
    # 同一实体的冲突类别一起抑制；桶身与小贴纸的嵌套框IoU很小，可保留。
    keep = nms(boxes, scores, .45)[:100]
    sx, sy, left, top = mapping
    result = []
    for i in keep.tolist():
        box = boxes[i].tolist()
        box = [(box[0]-left)/sx, (box[1]-top)/sy, (box[2]-left)/sx, (box[3]-top)/sy]
        box = [max(0, min(frame.shape[1] if k % 2 == 0 else frame.shape[0], x)) for k, x in enumerate(box)]
        if box[2] > box[0] and box[3] > box[1]:
            result.append(dict(label=labels[int(classes[i])], confidence=float(scores[i]), bbox=[round(v, 2) for v in box]))
    return result


def iou(a, b):
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0]))*max(0, min(a[3], b[3])-max(a[1], b[1]))
    return intersection/max(1e-8, (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)


def draw(frame, objects):
    output = frame.copy()
    for obj in objects:
        a, b, c, d = [int(v) for v in obj['bbox']]
        cv2.rectangle(output, (a, b), (c, d), (30, 210, 50), 2)
        cv2.putText(output, obj['label'], (max(0, a), max(14, b-3)), cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 0, 255), 1)
    return output


def same_detections(first, second):
    if len(first) != len(second):
        return False
    return all(a['label'] == b['label'] and abs(a['confidence']-b['confidence']) < 1e-4 and
               np.allclose(a['bbox'], b['bbox'], atol=.05, rtol=0) for a, b in zip(first, second))


def replay(model, data, size, directory, confidence=.25):
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, item in enumerate(data['images'], 1):
        frame = cv2.imread(item['image'])
        predictions = detect(model, frame, data['labels'], size, confidence=confidence)
        used, matched = set(), 0
        for obj in item['objects']:
            candidates = [(iou(obj['bbox'], p['bbox']), i) for i, p in enumerate(predictions) if i not in used and p['label'] == obj['label']]
            if candidates:
                score, index = max(candidates)
                if score >= .5:
                    matched += 1
                    used.add(index)
        correct = matched == len(item['objects']) == len(predictions)
        rows.append(dict(image=item['image'], matched_boxes=matched, expected_boxes=len(item['objects']),
                         predicted_boxes=len(predictions), all_labels_and_boxes_match=correct,
                         expected=dict(Counter(o['label'] for o in item['objects'])),
                         predicted=dict(Counter(o['label'] for o in predictions)), detections=predictions))
        cv2.imwrite(str(directory/('%03d.png'%k)), draw(frame, predictions))
    report = dict(scope='training_replay_only_not_independent_accuracy', count=len(rows),
                  all_labels_and_boxes_match=sum(r['all_labels_and_boxes_match'] for r in rows),
                  matched_boxes=sum(r['matched_boxes'] for r in rows), expected_boxes=sum(r['expected_boxes'] for r in rows),
                  confidence=confidence, matching_iou=.5, results=rows)
    write_json(directory/'results.json', report)
    return report


def restore_training_head(model, directory, data, size):
    directory = Path(directory)
    previous = json.loads((directory/'model.json').read_text())
    if (previous.get('status') != 'complete' or previous.get('task') != data['task'] or
            previous.get('labels') != data['labels'] or previous.get('image_size') != size or
            previous.get('source_weights_sha256') != sha(BASE)):
        raise ValueError('续训模型的任务/类别顺序/输入尺寸/基础权重不一致')
    model.load_state_dict(torch.load(str(directory/'weights.pt'), map_location='cpu'), strict=True)
    return dict(model=str(directory.resolve()), weights_sha256=sha(directory/'weights.pt'),
                previous_epochs=previous.get('cumulative_epochs', previous['epochs']))


def train(args):
    data = load_data(args.annotations)
    torch.set_num_threads(2)
    torch.manual_seed(42)
    rng = random.Random(42)
    np.random.seed(42)
    root = HERE/'models'/data['task']
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_'), dir=str(root)))
    write_json(directory/'annotations.json', data)
    model = build(data['labels'])
    resumed = restore_training_head(model, args.resume_model, data, args.size) if args.resume_model else None
    head = model.model[-1]
    configure_single_class(head)
    meta = dict(format='independent_yolov5s_frozen_head_v1', task=data['task'], labels=data['labels'],
                source_weights=str(BASE), source_weights_sha256=sha(BASE), image_size=args.size, epochs=args.epochs,
                status='training', independent_test=False, images=len(data['images']),
                boxes=dict(Counter(o['label'] for im in data['images'] for o in im['objects'])),
                variants=['original', 'horizontal_flip', 'small_scale_translation_brightness'],
                method='frozen COCO YOLOv5s features; new task-specific detection head',
                limitations=data.get('limitations', []), torch_version=torch.__version__)
    meta.update(learning_rate=args.learning_rate, resumed_from=resumed,
                cumulative_epochs=args.epochs+(resumed['previous_epochs'] if resumed else 0))
    meta.update(confidence=args.confidence, nms_iou=.45, nms_method='class_agnostic',
                preprocessing='square letterbox 114; uint8 BGR to RGB float32 CHW/255',
                confidence_selection_scope='development_training_replay_only')
    if head.nc == 1:
        meta['single_class_scoring'] = 'constant sigmoid(10) class gate; YOLO nc=1 has no class loss'
    meta['publish_default_requested'] = not getattr(args, 'no_publish', False)
    write_json(directory/'model.json', meta)
    print('模型目录：'+str(directory), flush=True)
    print('图片%d张；标注%s；训练原图回放不算独立准确率。'%(len(data['images']),meta['boxes']), flush=True)
    cache, started = [], time.monotonic()
    with torch.no_grad():
        for i, item in enumerate(data['images'], 1):
            frame = cv2.imread(item['image'])
            for variant in range(3):
                tensor, targets, _ = prepare(frame, item['objects'], data['labels'], args.size, variant, rng)
                cache.append((features(model, tensor), targets))
            if i % 5 == 0:
                print('缓存特征 %d/%d；%.1fs'%(i,len(data['images']),time.monotonic()-started), flush=True)
    criterion = ComputeLoss(model)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate, weight_decay=.0005)
    try:
        with (directory/'training.jsonl').open('w') as history:
            for epoch in range(args.epochs):
                model.eval()
                head.train()
                order = list(range(len(cache)))
                rng.shuffle(order)
                for group in optimizer.param_groups:
                    group['lr'] = args.learning_rate*(.1+.9*(1+math.cos(math.pi*epoch/max(1,args.epochs-1)))/2)
                components = []
                for offset in range(0, len(order), 4):
                    chosen = [cache[i] for i in order[offset:offset+4]]
                    tensors = [torch.cat([x[0][j] for x in chosen], 0) for j in range(head.nl)]
                    targets = []
                    for i, (_, target) in enumerate(chosen):
                        target = target.clone()
                        target[:, 0] = i
                        targets.append(target)
                    loss, parts = criterion(head(tensors), torch.cat(targets, 0))
                    if not torch.isfinite(loss):
                        raise ValueError('损失非有限数')
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(head.parameters(), 10)
                    optimizer.step()
                    components.append(parts.detach().tolist())
                means = np.asarray(components).mean(0).tolist()
                history.write(json.dumps(dict(epoch=epoch+1, losses=means, elapsed_s=time.monotonic()-started))+'\n')
                history.flush()
                if epoch == 0 or (epoch+1) % 10 == 0:
                    print('epoch %d/%d | box %.4f obj %.4f cls %.4f | %.1fs'%(epoch+1,args.epochs,*means,time.monotonic()-started), flush=True)
        model.eval()
        torch.save(model.state_dict(), str(directory/'weights.pt'))
        result = replay(model, data, args.size, directory/'training_replay', args.confidence)
        head.export = True
        with torch.no_grad():
            sample = torch.zeros((1,3,args.size,args.size))
            model(sample)
            exported = torch.jit.trace(model, sample, strict=False)
            exported.save(str(directory/'model.torchscript.pt'))
            restored = torch.jit.load(str(directory/'model.torchscript.pt')).eval()
            if not torch.allclose(model(sample)[0],restored(sample)[0],atol=1e-5,rtol=1e-4):
                raise ValueError('导出重载不一致')
        verify = replay(restored, data, args.size, directory/'export_verification', args.confidence)
        if not all(same_detections(a['detections'], b['detections']) for a, b in zip(result['results'], verify['results'])):
            raise ValueError('导出后真实图片结果不一致')
        meta.update(status='complete', elapsed_s=time.monotonic()-started,
                    replay_images_all_match=result['all_labels_and_boxes_match'], replay_matched_boxes=result['matched_boxes'])
        write_json(directory/'model.json', meta)
        index = directory/'candidate.json' if getattr(args, 'no_publish', False) else HERE/('latest_'+data['task']+'.json')
        write_json(index,dict(model=str(directory),status='complete_training_replay_only',independent_test=False))
        print('训练完成：原图类别和框全吻合%d/%d；匹配框%d/%d（非独立测试）。'%(result['all_labels_and_boxes_match'],result['count'],result['matched_boxes'],result['expected_boxes']),flush=True)
        print('已保存并重载核对TorchScript：'+str(directory),flush=True)
    except BaseException as error:
        meta.update(status='failed', reason=str(error))
        write_json(directory/'model.json', meta)
        raise
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('annotations', type=Path)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--size', type=int, default=416)
    parser.add_argument('--confidence', type=float, default=.25)
    parser.add_argument('--resume-model', type=Path, help='从同任务已完成模型继续训练检测头，另存新目录')
    parser.add_argument('--learning-rate', type=float, default=.002)
    parser.add_argument('--no-publish', action='store_true', help='仅保存候选索引，不更改任务默认模型')
    args = parser.parse_args()
    if not 1 <= args.epochs <= 200 or args.size not in (320,416,640):
        parser.error('epochs为1～200，size为320/416/640')
    if not .01 <= args.confidence <= .99:
        parser.error('confidence为0.01～0.99')
    if not 0 < args.learning_rate <= .01:
        parser.error('learning-rate须大于0且不超过0.01')
    train(args)


if __name__ == '__main__':
    main()
