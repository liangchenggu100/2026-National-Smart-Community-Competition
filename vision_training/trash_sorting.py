#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train and read the bucket type, lid state and printed waste image from separate crops."""
import argparse
from collections import Counter
import datetime
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

import detector as core


HOG = cv2.HOGDescriptor((48, 48), (16, 16), (8, 8), (8, 8), 9)
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
ATTRIBUTES = ('bin_type', 'lid_state_observed', 'waste_name')


def unit(vector):
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    return vector / max(1e-6, float(np.linalg.norm(vector)))


def white_card(frame, bbox):
    """11-28：现场贴纸框常带进桶身色带/文字（鱼骨框带进红桶"有害垃圾"字样，果核框带蓝条）。
    在框内找白色卡片（低饱和、较亮）的外接框，收紧到卡片；找不到或太小就用原框。"""
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    if x2 - x1 < 10 or y2 - y1 < 10:
        return bbox
    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    value = hsv[:, :, 2]
    white = ((hsv[:, :, 1] < 60) & (value > max(60, np.percentile(value, 40)))).astype(np.uint8)
    rows, cols = white.mean(1), white.mean(0)
    keep_r, keep_c = np.where(rows > .5)[0], np.where(cols > .5)[0]
    if len(keep_r) < .5 * len(rows) or len(keep_c) < .5 * len(cols):
        return bbox
    return (x1 + keep_c[0], y1 + keep_r[0], x1 + keep_c[-1] + 1, y1 + keep_r[-1] + 1)


def feature(frame, bbox, attribute):
    if attribute == 'waste_name':
        bbox = white_card(frame, bbox)
    x1, y1, x2, y2 = map(float, bbox)
    width, height = x2-x1, y2-y1
    if min(width, height) < 10:
        return None
    if attribute == 'bin_type':
        # Sample the colored bucket wall between its rim and the printed icon.
        region = (x1+width*.26, y1+height*.19, x2-width*.26, y1+height*.47)
    elif attribute == 'lid_state_observed':
        region = (x1+width*.06, y1-height*.07, x2-width*.06, y1+height*.29)
    else:
        # Remove the border, where background, bucket paint and text can leak in.
        region = (x1+width*.11, y1+height*.11, x2-width*.11, y2-height*.11)
    a, b, c, d = map(round, region)
    crop = frame[max(0,b):min(frame.shape[0],d), max(0,a):min(frame.shape[1],c)]
    if min(crop.shape[:2]) < 8:
        return None
    if attribute == 'bin_type':
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hue, sat, _ = np.moveaxis(hsv,-1,0)
        neutral = np.mean(sat < 53)
        hist = np.histogram(hue[sat >= 53], bins=18, range=(0,180))[0] / float(hue.size)
        return unit(np.r_[hist, neutral])
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (48,48), interpolation=cv2.INTER_AREA)
    normalized = CLAHE.apply(gray)
    edges = unit(HOG.compute(normalized))
    pixels = cv2.resize(normalized, (12,12)).astype(np.float32)
    centered = unit(pixels - np.mean(pixels))
    if attribute == 'waste_name':
        return unit(np.r_[edges, centered])
    # A closed black lid lifts the top outline and dims it relative to the rim.
    # The normalized profile preserves this distinction across lighting changes.
    rows = cv2.resize(gray, (12,16)).astype(np.float32)
    row_profile = unit(rows.mean(1) - rows.mean())
    return unit(np.r_[edges, centered, row_profile])


def make_svm(features, targets):
    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_RBF)
    svm.setC(6.)
    svm.setGamma(2.)
    svm.train(np.asarray(features,np.float32), cv2.ml.ROW_SAMPLE, np.asarray(targets,np.int32))
    return svm


def fit(samples, attributes):
    models, classes, exemplars, ids = {}, {}, None, None
    for attribute in attributes:
        selected = [(value, descriptor) for entry in samples for a, value, descriptor in entry[1] if a == attribute]
        classes[attribute] = sorted({value for value,_ in selected})
        descriptors = np.asarray([descriptor for _,descriptor in selected],np.float32)
        encoding = {value: i for i,value in enumerate(classes[attribute])}
        targets = np.asarray([encoding[value] for value,_ in selected],np.int32)
        models[attribute] = make_svm(descriptors, targets)
        if attribute == 'waste_name':
            exemplars, ids = descriptors, targets
    return models, classes, exemplars, ids


def reading(reader, frame, box, attribute):
    models, metadata, examples, labels = reader
    svm = models[attribute]
    classes = metadata['classes'][attribute]
    if attribute != 'waste_name':
        descriptor = feature(frame, box, attribute)
        if descriptor is None:
            return None, None
        index = int(svm.predict(descriptor.reshape(1,-1))[1].item())
        return classes[index], None
    box = np.asarray(box, dtype=float)
    scale = np.tile(box[2:] - box[:2], 2)
    # Small changes to the crop should still identify the same printed item.
    shifts = ((0,0,0,0), (.06,.06,-.06,-.06), (.02,.06,-.02,.06),
              (.05,0,.05,0), (-.05,0,-.05,0), (0,-.04,0,-.04), (-.05,-.05,.05,.05))
    descriptors = [feature(frame, box + scale*shift, attribute) for shift in shifts]
    if any(descriptor is None for descriptor in descriptors):
        return None, None
    descriptors = np.asarray(descriptors, dtype=np.float32)
    votes = svm.predict(descriptors)[1].astype(int).ravel()
    similarities = np.einsum('ij,kj->ik', descriptors, examples)
    strengths = np.asarray([similarities[:,labels==i].max(axis=1).mean()
                            for i in range(len(classes))])
    index, count = max(Counter(votes).items(), key=lambda pair: (pair[1], strengths[pair[0]]))
    score = float(strengths[index])
    margin = score - float(np.max(np.delete(strengths,index)))
    accepted = (count >= metadata['minimum_votes'] and score >= metadata['minimum_similarity']
                and margin >= metadata['minimum_margin'])
    return classes[index] if accepted else None, round(score,4)


def load_reader(directory):
    directory = Path(directory)
    metadata = json.loads((directory/'model.json').read_text(encoding='utf-8'))
    if metadata.get('format') != 'trash_sorting_crops_v1':
        raise ValueError('垃圾分类裁图模型格式不符')
    models = {attribute: cv2.ml.SVM_load(str(directory/(attribute+'.xml'))) for attribute in ATTRIBUTES}
    with np.load(str(directory/'sticker_examples.npz'), allow_pickle=False) as arrays:
        return models, metadata, arrays['features'], arrays['labels']


def field_degrade(frame, rng):
    """11-28：采集日贴纸 → 模拟比赛相机画面（实测现场贴纸更暗：亮度中位81对116、对比度28.8对33.3、
    宽39对45px）。随机变暗/降对比/偏色、缩小再放大、轻模糊、噪点、JPEG压缩。"""
    image = frame.astype(np.float32)
    gain = rng.uniform(.55, 1.0)
    contrast = rng.uniform(.7, 1.0)
    mean = image.mean()
    image = (image - mean) * contrast + mean * gain
    image *= rng.uniform(.9, 1.1, 3)          # 白平衡偏差
    image = np.clip(image, 0, 255).astype(np.uint8)
    scale = rng.uniform(.65, 1.0)
    h, w = image.shape[:2]
    small = cv2.resize(image, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA)
    image = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.rand() < .6:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(.4, 1.2))
    image = np.clip(image + rng.normal(0, rng.uniform(1, 6), image.shape), 0, 255).astype(np.uint8)
    ok, data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, int(rng.uniform(55, 90))])
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if ok else image


def rotated_patch(frame, box, quarter, extra_deg=0.0):
    """贴纸转90°×quarter（再加小角度）后的局部图和新框。11-28：现场筷子横贴，训练图全是竖贴，
    HOG 特征不抗旋转，转90°就认成别的。裁判贴纸方向不固定，训练时四个方向都学。"""
    x1, y1, x2, y2 = map(float, box)
    w, h = x2 - x1, y2 - y1
    pad = int(round(max(w, h) * .6))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    a, b = int(round(cx - pad - max(w, h) / 2)), int(round(cy - pad - max(w, h) / 2))
    size = int(round(max(w, h) + 2 * pad))
    patch = cv2.copyMakeBorder(frame, size, size, size, size, cv2.BORDER_REPLICATE)[b + size:b + 2 * size, a + size:a + 2 * size]
    center = (patch.shape[1] / 2.0, patch.shape[0] / 2.0)
    matrix = cv2.getRotationMatrix2D(center, 90 * quarter + extra_deg, 1.0)
    patch = cv2.warpAffine(patch, matrix, (patch.shape[1], patch.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    nw, nh = (h, w) if quarter % 2 else (w, h)
    return patch, np.array([center[0] - nw / 2, center[1] - nh / 2, center[0] + nw / 2, center[1] + nh / 2])


def sample_vectors(data, proposal_rows=(), degrade=0, rotate=False):
    samples, mapping = [], {}
    rng = np.random.RandomState(42)
    scene_positions = Counter()
    proposals = {row['image']: row['detections'] for row in proposal_rows}
    for item in data['images']:
        frame = cv2.imread(item['image'])
        scene = Path(item['image']).parent.parent.name
        scene_positions[scene] += 1
        original, augmented = [], []
        field = '/runs/' in item['image']
        degraded = [field_degrade(frame, rng) for _ in range(degrade)] if degrade and not field else []
        for obj in item['objects']:
            for attribute in ATTRIBUTES:
                if attribute not in obj:
                    continue
                label = obj[attribute]
                if attribute == 'bin_type' and not label.endswith('_bin'):
                    label += '_bin'
                box = np.array(obj['bbox'], dtype=float)
                if attribute == 'waste_name':
                    bucket_type = obj['waste_category']
                    if mapping.setdefault(label,bucket_type) != bucket_type:
                        raise ValueError('规则中同一垃圾名称出现多个类别')
                descriptor = feature(frame, box, attribute)
                if descriptor is None:
                    raise ValueError('无法提取标注框特征：'+item['image'])
                original.append((attribute,label,descriptor))
                crop_boxes = [box]
                if attribute == 'waste_name':
                    matched = [(core.iou(box, det['bbox']), det) for det in proposals.get(item['image'], ())
                               if det['label'] == 'waste_sticker' and det['confidence'] >= .45]
                    if matched:
                        overlap, match = max(matched, key=lambda pair: pair[0])
                        if overlap >= .50:
                            crop_boxes.append(np.asarray(match['bbox'], dtype=float))
                for crop_box in crop_boxes:
                    scale = np.tile(crop_box[2:] - crop_box[:2], 2)
                    count = 8 if attribute == 'waste_name' else 3
                    for offset in range(count):
                        jitter = crop_box if offset == 0 else crop_box + scale * rng.uniform(-.10,.10,4)
                        vector = feature(frame,jitter,attribute)
                        if vector is not None:
                            augmented.append((attribute,label,vector))
                if attribute == 'waste_name' and rotate and not field:
                    # rotate=2：90/180/270°各2角×3抖动；rotate=1（轻量）：只90/270°各1份。
                    # 11-28：全量旋转让"横放塑料瓶"盖过鱼骨/果核，轻量版兼顾横贴筷子。
                    quarters = (1, 2, 3) if rotate >= 2 else (1, 3)
                    extras = lambda: (0.0, rng.uniform(-8, 8)) if rotate >= 2 else (0.0,)
                    for quarter in quarters:
                        for extra in extras():
                            patch, rbox = rotated_patch(frame, box, quarter, extra)
                            rscale = np.tile(rbox[2:] - rbox[:2], 2)
                            for offset in range(3 if rotate >= 2 else 1):
                                jitter = rbox if offset == 0 else rbox + rscale * rng.uniform(-.08, .08, 4)
                                vector = feature(patch, jitter, attribute)
                                if vector is not None:
                                    augmented.append((attribute, label, vector))
                if attribute == 'waste_name':
                    scale = np.tile(box[2:] - box[:2], 2)
                    for image in degraded:
                        for offset in range(2):
                            jitter = box if offset == 0 else box + scale * rng.uniform(-.08, .08, 4)
                            vector = feature(image, jitter, attribute)
                            if vector is not None:
                                augmented.append((attribute, label, vector))
        holdback = any(a=='waste_name' for a,_,_ in original) and scene_positions[scene] in (4,8)
        samples.append((item['image'], original+augmented, original, holdback))
    return samples, mapping


def train(annotations, proposal_report=None, degrade=0, rotate=False):
    cv2.setNumThreads(1)
    data = core.load_data(annotations)
    proposals = json.loads(Path(proposal_report).read_text())['results'] if proposal_report else []
    if proposals and {row['image'] for row in proposals} != {row['image'] for row in data['images']}:
        raise ValueError('贴纸定位回放与标注清单不一致')
    samples, mapping = sample_vectors(data, proposals, degrade, rotate)
    if len(mapping) != 24:
        raise ValueError('当前规则需要24种垃圾图案')
    train_rows = [sample for sample in samples if not sample[3]]
    models, classes, examples, labels = fit(train_rows, ATTRIBUTES)
    # Reserve a weak match or a close competing name as unknown. This gate is
    # checked on the same-placement holdback and later on independent physical scenes.
    settings = dict(format='trash_sorting_crops_v1', minimum_similarity=.66, minimum_margin=.013,
                    minimum_votes=4)
    candidate = models, dict(settings, classes=classes), examples, labels
    entries = []
    for item, (path, _, _, holdback) in zip(data['images'], samples):
        if not holdback:
            continue
        frame = cv2.imread(path)
        for obj in item['objects']:
            for attribute in ATTRIBUTES:
                if attribute in obj:
                    predicted, _ = reading(candidate, frame, obj['bbox'], attribute)
                    entries.append(dict(image=path, attribute=attribute, expected=obj[attribute], predicted=predicted))
    summary = {a: dict(correct=sum(e['attribute']==a and e['expected']==e['predicted'] for e in entries),
                       expected=sum(e['attribute']==a for e in entries),
                       rejected=sum(e['attribute']==a and e['predicted'] is None for e in entries))
               for a in ATTRIBUTES}
    del models, examples, labels
    models, classes, examples, labels = fit(samples, ATTRIBUTES)
    root = core.HERE/'models'/'trash_sorting_reader'
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_'),dir=str(root)))
    for attribute, model in models.items():
        model.save(str(directory/(attribute+'.xml')))
    np.savez_compressed(str(directory/'sticker_examples.npz'), features=examples, labels=labels)
    core.write_json(directory/'model.json', dict(settings, classes=classes, waste_categories=mapping,
                                                annotations=str(Path(annotations).resolve()), annotations_sha256=core.sha(annotations),
                                                proposal_report=str(Path(proposal_report).resolve()) if proposal_report else None,
                                                proposal_report_sha256=core.sha(proposal_report) if proposal_report else None,
                                                field_degrade_per_capture_image=degrade,
                                                rotate_stickers=int(rotate)))
    restored = load_reader(directory)
    for attribute, model in models.items():
        batch = np.asarray([v for _,_,original,_ in samples for a,_,v in original if a==attribute],np.float32)
        if not np.array_equal(model.predict(batch)[1], restored[0][attribute].predict(batch)[1]):
            raise ValueError('裁图分类模型重载后输出不同')
    core.write_json(directory/'same_capture_holdback.json',
                    dict(scope='2 views per group held out from crop training; same physical stickers and capture sessions',
                         counts=summary, results=entries))
    print('裁图验证 %s' % json.dumps(summary, ensure_ascii=False))
    print('裁图模型 '+str(directory), flush=True)
    return directory


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('annotations', type=Path)
    parser.add_argument('--proposal-report', type=Path, help='同数据集的定位回放；仅用匹配人工框的贴纸裁图增强')
    parser.add_argument('--field-degrade', type=int, default=0,
                        help='每张采集日图另生成N份模拟比赛相机的退化图，只用于贴纸名称（11-28）')
    parser.add_argument('--rotate', nargs='?', type=int, const=2, default=0,
                        help='贴纸另学旋转方向：不写=不转；--rotate 或 --rotate 2=90/180/270°全量；--rotate 1=只90/270°各1份')
    args = parser.parse_args()
    train(args.annotations, args.proposal_report, args.field_degrade, args.rotate)


SHIFTS = ((0,0,0,0), (.06,.06,-.06,-.06), (.02,.06,-.02,.06),
          (.05,0,.05,0), (-.05,0,-.05,0), (0,-.04,0,-.04), (-.05,-.05,.05,.05))


def pooled_reading(reader, crops):
    """11-26：同一个桶在多帧里的贴纸合在一起判（巡航停稳后连拍几帧，贴纸不变）。
    crops：[(frame, sticker_box), ...]。每帧 7 个小平移都投票，相似度按帧平均。
    门槛：至少 2 帧；票数占多数、平均相似度和领先幅度用单帧同样的门槛。返回 (名称或None, 分数, 详情)。"""
    models, metadata, examples, labels = reader
    classes = metadata['classes']['waste_name']
    votes, strengths, used = Counter(), np.zeros(len(classes)), 0
    for frame, box in crops:
        box = np.asarray(box, dtype=float)
        scale = np.tile(box[2:] - box[:2], 2)
        descriptors = [feature(frame, box + scale*shift, 'waste_name') for shift in SHIFTS]
        if any(descriptor is None for descriptor in descriptors):
            continue
        descriptors = np.asarray(descriptors, dtype=np.float32)
        votes.update(models['waste_name'].predict(descriptors)[1].astype(int).ravel().tolist())
        similarities = np.einsum('ij,kj->ik', descriptors, examples)
        strengths += np.asarray([similarities[:, labels == i].max(axis=1).mean() for i in range(len(classes))])
        used += 1
    if used < 1:
        return None, None, {'frames': used}
    strengths /= used
    index, count = max(votes.items(), key=lambda pair: (pair[1], strengths[pair[0]]))
    score = float(strengths[index])
    margin = score - float(np.max(np.delete(strengths, index)))
    share = count / float(sum(votes.values()))
    confident = (used >= 2 and share >= .5 and score >= metadata['minimum_similarity']
                 and margin >= metadata['minimum_margin'])
    detail = {'frames': used, 'candidate': classes[index], 'vote_share': round(share, 3),
              'score': round(score, 4), 'margin': round(margin, 4), 'confident': confident}
    # 11-28 用户：比赛里识别错误与未识别同样不得分，一律输出第一候选，不再拒识；
    # 是否达到原门槛只记在 detail['confident'] 里留档。
    return classes[index], round(score, 4), detail
