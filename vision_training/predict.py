#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立图片/相机识别，默认读取本工作区最新试训模型，不连接ROS或车辆。"""
import argparse
from collections import Counter, deque
import datetime
import json
import os
from pathlib import Path
import tempfile
import sys
import time

# Keep glyph matrix comparisons from using all CPU cores alongside navigation.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
import detector as core
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
NAMES = dict(normal='正常', fallen='倒伏', recyclable_bin='可回收物桶', hazardous_bin='有害垃圾桶',
             kitchen_bin='厨余垃圾桶', other_bin='其他垃圾桶', pattern_01='图案01', pattern_02='图案02',
             pattern_03='图案03', pattern_04='图案04', uncertain='状态待确认',
             nameplate='楼名牌', fire_icon='火苗', non_motor_vehicle='非机动车',
             waste_sticker='垃圾贴纸', bin='垃圾桶')


def same_vehicle_extent(first, second):
    """仅用于判断相反状态候选是否高度共位，不按车辆数、左右或宽高定状态。"""
    a, b = first['bbox'], second['bbox']
    aw, ah, bw, bh = a[2]-a[0], a[3]-a[1], b[2]-b[0], b[3]-b[1]
    area_a, area_b = aw*ah, bw*bh
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0]))*max(0, min(a[3], b[3])-max(a[1], b[1]))
    if min(area_a, area_b) <= 0:
        return False
    return bool(intersection/min(area_a, area_b) >= .90 and
                min(area_a, area_b)/max(area_a, area_b) >= .25 and
                abs((a[0]+a[2]-b[0]-b[2])/2) <= .20*max(aw, bw) and
                abs((a[1]+a[3]-b[1]-b[3])/2) <= .20*max(ah, bh))


def consolidate_bike_states(objects):
    # 通用NMS已处理重复候选；这里仅将一对共位但状态冲突的框改为待确认。
    # 同状态框不再额外包含合并，防止相邻/遮挡的两辆倒伏车被合成一辆。
    ordered = sorted(objects, key=lambda o:(o['bbox'][2]-o['bbox'][0])*(o['bbox'][3]-o['bbox'][1]), reverse=True)
    groups = []
    for obj in ordered:
        for group in groups:
            if len(group) == 1 and obj['label'] != group[0]['label'] and same_vehicle_extent(obj, group[0]):
                group.append(obj)
                break
        else:
            groups.append([obj])
    result = []
    for group in groups:
        if len(group) == 1:
            result.append(dict(group[0]))
            continue
        merged = dict(group[0])
        merged['bbox'] = [min(o['bbox'][0] for o in group), min(o['bbox'][1] for o in group),
                          max(o['bbox'][2] for o in group), max(o['bbox'][3] for o in group)]
        merged['source_candidates'] = [dict(o) for o in group]
        merged['state_conflict'] = len(set(o['label'] for o in group)) > 1
        merged['confidence'] = max(o['confidence'] for o in group)
        if merged['state_conflict']:
            merged['label'] = 'uncertain'
        result.append(merged)
    return sorted(result, key=lambda o:o['confidence'], reverse=True)


def font():
    for path in ['/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']:
        if Path(path).exists():
            return ImageFont.truetype(path, 17)
    return ImageFont.load_default()


def load_model(task, directory=None):
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    bundle = None
    if task == 'building_fire':
        bundle_path = Path(directory) if directory else HERE/'latest_building_fire_reader.json'
        bundle = json.loads(bundle_path.read_text())
        directory = Path(bundle['detector'])
    else:
        directory = Path(directory) if directory else Path(json.loads((HERE/('latest_'+task+'.json')).read_text())['model'])
    metadata = json.loads((directory/'model.json').read_text())
    if metadata.get('status') != 'complete' or metadata.get('task') != task:
        raise ValueError('模型未完成或任务不符：'+str(directory))
    if task == 'trash_sorting':
        from trash_sorting import load_reader
        settings = json.loads((directory/'sorting_reader.json').read_text())
        metadata['sorting_reader'] = load_reader(Path(settings['reader']))
        metadata['sorting_thresholds'] = settings['thresholds']
        metadata['confidence'] = min(settings['thresholds'].values())
    if bundle is not None:
        from building_name import load_reader
        metadata['name_reader'] = load_reader(Path(bundle['name_reader']))
        metadata['name_model_directory'] = bundle['name_reader']
        metadata['confidence'] = bundle.get('detection_confidence', metadata['confidence'])
        metadata['building_thresholds'] = bundle['thresholds']
        metadata['name_reader'][1]['minimum_score'] = bundle['minimum_name_score']
        if 'crop_agreement_minimum' in bundle:
            metadata['name_reader'][1]['crop_agreement_minimum'] = bundle['crop_agreement_minimum']
        metadata['nameplate_minimum_paper_fraction'] = bundle.get('nameplate_minimum_paper_fraction')
        metadata['temporal_consensus'] = bundle.get('temporal_consensus', {})
        metadata['output_first_name_candidate'] = bool(bundle.get('output_first_name_candidate', False))
        if bundle.get('fire_detector'):
            # 11-23：楼名牌用原检测器（框准），火苗用现场纠错续训的检测器（能认半透明胶带下的火苗、不认背景玩具车）
            fire_dir = Path(bundle['fire_detector'])
            fire_meta = json.loads((fire_dir/'model.json').read_text())
            if fire_meta.get('status') != 'complete' or fire_meta.get('task') != 'building_fire':
                raise ValueError('火苗检测模型未完成或任务不符：'+str(fire_dir))
            fire_model = torch.jit.load(str(fire_dir/'model.torchscript.pt'), map_location='cpu').eval()
            metadata['fire_detector'] = (fire_model, fire_meta)
            metadata['fire_detector_directory'] = str(fire_dir)
    return torch.jit.load(str(directory/'model.torchscript.pt'), map_location='cpu').eval(), metadata, directory


def trash_lid_objects(objects):
    """状态直接来自每个桶的联合类别，文件名/桶序/预期桶数均不参与。"""
    result = []
    for source in objects:
        obj = dict(source)
        for state in ('closed', 'open'):
            suffix = '_bin_'+state
            if obj['label'].endswith(suffix):
                obj.update(detector_label=obj['label'], label=obj['label'][:-(len(state)+1)], lid_state=state)
                break
        result.append(obj)
    return result


def associate_trash(objects, sticker_label=None):
    bins = [dict(o, bin_type=o['label'], patterns=[], waste_name=None, disposal_correctness=None)
            for o in objects if o['label'].endswith('_bin')]
    for obj in objects:
        is_sticker = obj['label'] == sticker_label if sticker_label else obj['label'].startswith('pattern_')
        if not is_sticker:
            continue
        x1, y1, x2, y2 = obj['bbox']
        candidates = []
        for index, target in enumerate(bins):
            a, b, c, d = target['bbox']
            overlap = max(0, min(c, x2)-max(a, x1))*max(0, min(d, y2)-max(b, y1))/max(1e-8, (x2-x1)*(y2-y1))
            if overlap >= .8 and a <= (x1+x2)/2 <= c and b <= (y1+y2)/2 <= d:
                candidates.append((overlap, index))
        if candidates:
            if sticker_label and len(candidates) > 1:
                # Leave ambiguous matches unassigned rather than infer the name from bucket type.
                candidates.sort(reverse=True)
                if candidates[0][0] - candidates[1][0] < .12:
                    continue
            _, index = max(candidates)
            bins[index]['patterns'].append(dict(obj))
    if sticker_label:
        for target in bins:
            target['patterns'] = drop_nested_stickers(target['patterns'])
    return bins


def drop_nested_stickers(patterns):
    """11-28：其他桶（灰）上贴纸常被框两次——一个贴着白卡、一个连上方图标一起框（嵌套）。
    原来一个桶有两个贴纸框就整桶不读图案（11-27 两轮其他桶都因此未读）。
    两框嵌套（交叠/小框面积≥0.8）时只留小框；不嵌套的两个框仍保留，交给上层按歧义处理。"""
    def area(box):
        return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    kept = sorted(patterns, key=lambda item: area(item['bbox']))
    result = []
    for item in kept:
        x1, y1, x2, y2 = item['bbox']
        nested = False
        for small in result:
            a, b, c, d = small['bbox']
            inter = max(0, min(c, x2) - max(a, x1)) * max(0, min(d, y2) - max(b, y1))
            if inter >= .8 * max(1e-8, area(small['bbox'])):
                nested = True
                break
        if not nested:
            result.append(item)
    return sorted(result, key=lambda item: item['bbox'][0])


def read_trash_sorting(objects, metadata, frame):
    from trash_sorting import reading
    reader = metadata['sorting_reader']
    thresholds = metadata['sorting_thresholds']
    edge_candidates = edge_trash_bin_candidates(
        objects, frame.shape, float(thresholds['bin']), TRASH_EDGE_BIN_RECOVERY_MIN_CONFIDENCE)
    detections = []
    for index, source in enumerate(objects):
        if source['confidence'] < thresholds[source['label']]:
            if source['label'] != 'bin' or index not in edge_candidates:
                continue
        obj = dict(source)
        if obj['label'] == 'bin':
            bucket_type, _ = reading(reader, frame, obj['bbox'], 'bin_type')
            lid_state, _ = reading(reader, frame, obj['bbox'], 'lid_state_observed')
            if not bucket_type or not lid_state:
                continue
            obj.update(label=bucket_type, lid_state=lid_state)
        else:
            name, similarity = reading(reader, frame, obj['bbox'], 'waste_name')
            obj.update(waste_name=name, waste_similarity=similarity)
        detections.append(obj)
    bins = associate_trash(detections, sticker_label='waste_sticker')
    for bucket in bins:
        if len(bucket['patterns']) != 1:
            continue
        name = bucket['patterns'][0]['waste_name']
        if name is None:
            continue
        category = reader[1]['waste_categories'][name]
        bucket.update(waste_name=name, waste_category=category,
                      disposal_correctness='correct' if category == bucket['bin_type'] else 'incorrect')
    return detections, bins


TRASH_EDGE_BIN_RECOVERY_MIN_CONFIDENCE = .30


def edge_trash_bin_candidates(objects, frame_shape, normal_threshold=.45,
                              recovery_threshold=TRASH_EDGE_BIN_RECOVERY_MIN_CONFIDENCE):
    """Recover a weak bin only when it is cropped at a side edge and aligned with the bin row.

    This is deliberately narrower than lowering the global detector threshold: at least two
    normal-confidence bins must establish the row, and the candidate must touch the left/right
    frame edge, sit in the lower image, and match that row's bottom and typical height.
    """
    height, width = frame_shape[:2]
    trusted = []
    for obj in objects:
        if obj.get('label') != 'bin' or obj.get('confidence', 0.0) < normal_threshold:
            continue
        box = obj['bbox']
        if box[3] >= height * .65:
            trusted.append(box)
    if len(trusted) < 2:
        return set()

    median_bottom = float(np.median([box[3] for box in trusted]))
    median_height = float(np.median([box[3] - box[1] for box in trusted]))
    if median_height <= 0:
        return set()

    accepted = set()
    for index, obj in enumerate(objects):
        if (obj.get('label') != 'bin' or
                not recovery_threshold <= obj.get('confidence', 0.0) < normal_threshold):
            continue
        x1, y1, x2, y2 = obj['bbox']
        box_height = y2 - y1
        touches_side = x1 <= 4 or width - x2 <= 4
        aligned_bottom = abs(y2 - median_bottom) <= max(24.0, height * .05)
        similar_height = .50 <= box_height / median_height <= 1.50
        if touches_side and y2 >= height * .65 and aligned_bottom and similar_height:
            accepted.add(index)
    return accepted


TRASH_BIN_TYPES = frozenset(('recyclable_bin', 'hazardous_bin',
                             'kitchen_bin', 'other_bin'))


def restrict_trash_bins(detections, bins):
    """Keep at most one real task bucket for each of the four bin types.

    The detector can produce a low-confidence extra box on a background object
    (for example a wall fixture) and the crop reader can then assign it a valid
    bucket type.  The competition scene has one bucket of each type, so choose
    the strongest candidate per type and retain only stickers associated with
    those selected buckets.  Missing buckets are left missing; this filter does
    not invent a result or force the count to four.
    """
    grouped = {label: [] for label in TRASH_BIN_TYPES}
    for bucket in bins:
        if bucket.get('bin_type') in grouped:
            grouped[bucket['bin_type']].append(bucket)

    selected = []
    for label, candidates in grouped.items():
        if not candidates:
            continue
        # Confidence is the primary signal.  Area breaks ties in favor of the
        # full bucket when a small background false positive has a close score.
        chosen = max(
            candidates,
            key=lambda item: (
                bool(item.get('patterns')),
                float(item.get('confidence', 0.0)),
                (item['bbox'][2] - item['bbox'][0]) *
                (item['bbox'][3] - item['bbox'][1]),
            ),
        )
        selected.append(chosen)

    selected_keys = {
        (item['bin_type'], tuple(item['bbox']), float(item.get('confidence', 0.0)))
        for item in selected
    }
    kept_bins = [
        item for item in bins
        if (item.get('bin_type'), tuple(item['bbox']),
                float(item.get('confidence', 0.0))) in selected_keys
    ]
    kept_bins.sort(key=lambda item: item['bbox'][0])

    def belongs_to_bucket(sticker, bucket):
        x1, y1, x2, y2 = sticker['bbox']
        a, b, c, d = bucket['bbox']
        sticker_area = max(1e-8, (x2 - x1) * (y2 - y1))
        overlap = max(0, min(c, x2) - max(a, x1)) * max(0, min(d, y2) - max(b, y1))
        return (overlap / sticker_area >= .8 and
                a <= (x1 + x2) / 2 <= c and b <= (y1 + y2) / 2 <= d)

    kept_detections = []
    for item in detections:
        if item.get('label') in TRASH_BIN_TYPES:
            key = (item['label'], tuple(item['bbox']), float(item.get('confidence', 0.0)))
            if key in selected_keys:
                kept_detections.append(item)
            continue
        if item.get('label') == 'waste_sticker' and any(
                belongs_to_bucket(item, bucket) for bucket in kept_bins):
            kept_detections.append(item)
    return kept_detections, kept_bins


def filter_building_objects(objects, thresholds):
    """Suppress overlapping detections of the same sticker, keeping the best box."""
    kept = []
    for obj in sorted(objects, key=lambda item: item['confidence'], reverse=True):
        label = obj['label']
        if obj['confidence'] < thresholds[label]:
            continue
        x, y, r, b = obj['bbox']
        w, h = r-x, b-y
        if label == 'nameplate' and w < 1.15*h:
            continue
        for prev in kept:
            if prev['label'] != label:
                continue
            a, c, d, e = prev['bbox']
            overlap = max(0, min(r, d)-max(x, a)) * max(0, min(b, e)-max(y, c))
            contained = overlap / min(w*h, (d-a)*(e-c))
            # 火苗：标注的139个火苗两两完全不重叠，重叠≥40%即同一张贴纸的重复框（11-22现场：0.60/0.65漏去重）
            if contained >= (.50 if label == 'nameplate' else .40):
                break
        else:
            kept.append(obj)
    plates = [o for o in kept if o['label'] == 'nameplate']
    if plates:
        # 火苗贴在楼身上：标注的139个火苗中心全部低于名牌下沿（最小7.5px）；名牌旁的窗户/横梁不算
        bottom = max(plates, key=lambda o: o['confidence'])['bbox'][3]
        kept = [o for o in kept if o['label'] != 'fire_icon' or (o['bbox'][1] + o['bbox'][3]) / 2 > bottom]
    return kept


def nameplate_paper_fraction(frame, bbox):
    """Fraction of light, low-saturation pixels on the printed white nameplate."""
    x1, y1, x2, y2 = (int(value) for value in bbox)
    region = frame[max(0, y1):y2, max(0, x1):x2]
    if not region.size:
        return 0.
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    return float(np.mean((hsv[:, :, 1] <= 60) & (hsv[:, :, 2] >= 80)))


def street_counting_objects(objects, frame, settings):
    """Optional region/NMS calibration for a street-only candidate; never cap counts."""
    if not settings:
        return objects
    minimum_bottom = float(settings['minimum_bottom_fraction']) * frame.shape[0]
    objects = [obj for obj in objects if obj['bbox'][3] >= minimum_bottom]
    if not objects:
        return []
    # Recheck overlap after clipping to the actual frame: a large box beyond
    # the bottom edge and its visible part can survive letterbox-space NMS.
    keep = core.nms(torch.tensor([obj['bbox'] for obj in objects], dtype=torch.float32),
                    torch.tensor([obj['confidence'] for obj in objects], dtype=torch.float32),
                    float(settings['nms_iou'])).tolist()
    return [objects[index] for index in keep]


def infer(model, metadata, frame):
    started = time.monotonic()
    confidence = metadata.get('confidence', .25)
    if metadata['task'] == 'trash_sorting':
        confidence = min(float(confidence), TRASH_EDGE_BIN_RECOVERY_MIN_CONFIDENCE)
    objects = core.detect(model, frame, metadata['labels'], metadata['image_size'], confidence)
    bins = None
    if metadata['task'] == 'trash_sorting':
        objects, bins = read_trash_sorting(objects, metadata, frame)
        objects, bins = restrict_trash_bins(objects, bins)
    elif metadata['task'] == 'bike_state':
        objects = consolidate_bike_states(objects)
    elif metadata['task'] == 'bike_presence':
        objects = street_counting_objects(objects, frame, metadata.get('street_counting'))
    elif metadata['task'] == 'trash_lids':
        objects = trash_lid_objects(objects)
    elif metadata['task'] == 'building_fire':
        if metadata.get('fire_detector'):
            fire_model, fire_meta = metadata['fire_detector']
            fires = core.detect(fire_model, frame, fire_meta['labels'], fire_meta['image_size'], metadata.get('confidence', .25))
            objects = [o for o in objects if o['label'] != 'fire_icon'] + [o for o in fires if o['label'] == 'fire_icon']
        objects = filter_building_objects(objects, metadata['building_thresholds'])
        # 火苗贴在楼身中间，不会贴到画面边缘（11-23：画面右边缘露出的红灯被当成火苗；标注火苗 x 在 190～522）
        margin = 0.0125 * frame.shape[1]
        objects = [o for o in objects if o['label'] != 'fire_icon' or
                   (o['bbox'][0] > margin and o['bbox'][2] < frame.shape[1] - margin)]
    counts = dict(Counter(o['label'] for o in objects))
    result = dict(task=metadata['task'], detections=objects, counts=counts, elapsed_s=time.monotonic()-started,
                  independent_accuracy_established=False)
    if metadata['task'] == 'bike_state':
        result['status_counts'] = dict(normal=counts.get('normal', 0), fallen=counts.get('fallen', 0), uncertain=counts.get('uncertain', 0))
        result['state_conflict_handling'] = 'only_opposite_state_near_concentric_pair_returns_uncertain_no_extra_same_state_merge'
    elif metadata['task'] == 'bike_presence':
        result.update(vehicle_count=counts.get('non_motor_vehicle', 0),
                      vehicle_semantics='presence_only_no_upright_or_fallen_state')
    elif metadata['task'] in ('trash_lids', 'trash_sorting'):
        if bins is None:
            bins = associate_trash(objects)
        result.update(bins=bins, lid_state_counts=dict(open=sum(o.get('lid_state') == 'open' for o in bins),
                                                     closed=sum(o.get('lid_state') == 'closed' for o in bins)),
                      waste_semantic_mapping='unconfirmed', disposal_correctness=None,
                      mixed_lid_combinations_independently_verified=False)
        if metadata['task'] == 'trash_sorting':
            result.update(waste_semantic_mapping='competition_24_items',
                          elapsed_s=time.monotonic()-started)
    elif metadata['task'] == 'building_fire':
        if (metadata['name_reader'][1] or {}).get('format') == 'building_name_han_glyph_v1':
            from building_name_glyph import read_scene
            reader, name_metadata = metadata['name_reader']
            reading = read_scene(frame, reader, name_metadata,
                                 [o['bbox'] for o in objects if o['label'] == 'nameplate'])
            bbox = reading.get('nameplate_bbox')
            result['detections'] = [o for o in objects if o['label'] != 'nameplate']
            if bbox:
                result['detections'].append(dict(label='nameplate', confidence=reading['score'], bbox=bbox))
            result['counts']['nameplate'] = int(bbox is not None)
            result.update(status='recognized' if reading.get('name') else 'name_unavailable',
                          name_reading=reading, building_name=reading.get('name'), nameplate_bbox=bbox,
                          fire_count=counts.get('fire_icon', 0),
                          name_model_directory=metadata['name_model_directory'],
                          elapsed_s=time.monotonic() - started)
            return result
        from building_name import read_name
        plates = [o for o in objects if o['label'] == 'nameplate']
        # 名牌贴在楼顶，不会贴到画面边缘：100张标注名牌 y1≥56、x1≥97、x2≤524（11-23 垃圾桶图里衣袖被读成楼名）
        height, width = frame.shape[:2]
        plates = [o for o in plates if o['bbox'][1] >= 20 and o['bbox'][0] >= 20 and o['bbox'][2] <= width - 20]
        minimum_paper = metadata.get('nameplate_minimum_paper_fraction')
        if minimum_paper is not None:
            for plate in plates:
                plate['paper_fraction'] = nameplate_paper_fraction(frame, plate['bbox'])
            plates = [plate for plate in plates if plate['paper_fraction'] >= minimum_paper]
            result['detections'] = [o for o in objects if o['label'] != 'nameplate'] + plates
            if len(plates) != counts.get('nameplate', 0):
                counts['nameplate'] = len(plates)
        status, reading = 'nameplate_missing', None
        if len(plates) > 1:
            # 11-24 夜：场景里另有白纸/告示也被当成名牌时，逐个读；只有恰好一个读出确定楼名才采用
            reader, name_metadata = metadata['name_reader']
            readings = [(plate, read_name(reader, name_metadata, frame, plate['bbox'])) for plate in plates]
            accepted = [(plate, item) for plate, item in readings if item['name']]
            if len(accepted) == 1:
                plates = [accepted[0][0]]
                result['detections'] = [o for o in result.get('detections', objects) if o['label'] != 'nameplate'] + plates
                reading = accepted[0][1]
                status = 'recognized'
            else:
                status = 'multiple_nameplates'
        elif len(plates) == 1:
            reader, name_metadata = metadata['name_reader']
            reading = read_name(reader, name_metadata, frame, plates[0]['bbox'])
            status = 'recognized' if reading['name'] else 'name_uncertain'
        result.update(
            status='recognized' if status == 'recognized' else 'name_unavailable', name_reading=reading,
            building_name=reading['name'] if status == 'recognized' else None,
            nameplate_bbox=plates[0]['bbox'] if len(plates) == 1 else None,
            fire_count=counts.get('fire_icon', 0),
            name_model_directory=metadata['name_model_directory'],
            elapsed_s=time.monotonic()-started)
    else:
        result.update(lid_state='not_evaluated_closed_only_training', waste_semantic_mapping='unconfirmed',
                      disposal_correctness=None)
    return result


class BuildingNameConsensus:
    """Confirm a name and count together, with a short hold through bad frames."""
    def __init__(self, window=5, votes=3, mean_score=.80, mean_margin=.35,
                 output_first_candidate=False):
        if not window >= votes > window // 2:
            raise ValueError('楼宇多帧票数必须超过窗口的一半')
        self.reads = deque(maxlen=window)
        self.votes = votes
        self.mean_score = mean_score
        self.mean_margin = mean_margin
        self.output_first_candidate = output_first_candidate
        self.reset()

    def reset(self):
        self.reads.clear()
        self.stable = None
        self.last_plate = None
        self.missing_plate_frames = 0

    @staticmethod
    def plate_moved(first, second):
        for axis in (0, 1):
            a, b = first[axis], first[axis + 2]
            c, d = second[axis], second[axis + 2]
            if abs((a + b) - (c + d)) / 2 > .75 * max(b - a, d - c):
                return True
        return False

    def update(self, result):
        current = dict(result)
        plate = result.get('nameplate_bbox')
        if plate is None:
            self.missing_plate_frames += 1
            if self.missing_plate_frames >= self.reads.maxlen:
                self.reset()
        else:
            if self.last_plate is not None and self.plate_moved(self.last_plate, plate):
                self.reset()
            self.last_plate = plate
            self.missing_plate_frames = 0

        reading = result.get('name_reading')
        pair = None
        if (plate is not None and result['status'] == 'recognized' and reading and
                result['building_name'] and reading.get('name') == result['building_name']):
            pair = (result['building_name'], result['fire_count'])
        self.reads.append((pair, reading) if pair else None)
        if pair:
            supporters = [row[1] for row in self.reads if row is not None and row[0] == pair]
            if (len(supporters) >= self.votes
                    and sum(r['score'] for r in supporters) / len(supporters) >= self.mean_score
                    and sum(r['margin'] for r in supporters) / len(supporters) >= self.mean_margin):
                self.stable = pair

        if self.stable:
            current.update(status='recognized', building_name=self.stable[0],
                           stable_fire_count=self.stable[1], temporal_holding=pair != self.stable,
                           temporal_name_votes=sum(row is not None and row[0] == self.stable for row in self.reads))
        elif self.output_first_candidate and pair:
            current.update(status='recognized', building_name=pair[0],
                           stable_fire_count=pair[1], temporal_holding=False,
                           temporal_first_candidate=True,
                           temporal_name_votes=sum(row is not None and row[0] == pair for row in self.reads))
        else:
            current.update(status='name_unavailable', building_name=None,
                           stable_fire_count=None, temporal_holding=False, temporal_name_votes=0)
        current['temporal_window'] = len(self.reads)
        return current


def annotate(frame, result):
    canvas = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas)
    f = font()
    sticker_assignments = {}
    if result['task'] == 'trash_sorting':
        for bucket in result['bins']:
            if len(bucket['patterns']) == 1 and bucket['waste_name']:
                sticker_assignments[tuple(bucket['patterns'][0]['bbox'])] = bucket
    for obj in result['detections']:
        a, b, c, d = [int(v) for v in obj['bbox']]
        colour = (255, 60, 45) if obj['label'] in ('fallen', 'fire_icon') else (255, 190, 45) if obj['label'].startswith('pattern_') or obj['label'] == 'uncertain' else (35, 230, 65)
        draw.rectangle((a, b, c, d), outline=colour, width=2)
        caption = NAMES.get(obj['label'], obj['label'])+('' if obj['label'] == 'uncertain' else ' %.2f'%obj['confidence'])
        if obj.get('lid_state'):
            caption += ' '+dict(open='打开', closed='关闭')[obj['lid_state']]
        if obj['label'] == 'waste_sticker':
            bucket = sticker_assignments.get(tuple(obj['bbox']))
            caption = obj['waste_name'] or '垃圾未识别'
            if bucket:
                caption += ' '+dict(correct='正确', incorrect='错误')[bucket['disposal_correctness']]
            colour = (255, 60, 45) if bucket and bucket['disposal_correctness'] == 'incorrect' else (255, 190, 45)
        caption_x = a
        if obj['label'] == 'waste_sticker':
            width = draw.textlength(caption, font=f) if hasattr(draw, 'textlength') else f.getsize(caption)[0]
            caption_x = min(a, max(0, frame.shape[1] - int(width + 1)))
        draw.text((caption_x, max(34, b-20)), caption, font=f, fill=colour)
    if result['task'] == 'bike_state':
        caption = '正常 %d 辆  倒伏 %d 辆  待确认 %d 辆'%(result['status_counts']['normal'], result['status_counts']['fallen'], result['status_counts'].get('uncertain', 0))
    elif result['task'] == 'bike_presence':
        caption = '非机动车 %d 辆' % result['vehicle_count']
    elif result['task'] in ('trash_lids', 'trash_sorting'):
        caption = '打开 %d 个  关闭 %d 个'%(result['lid_state_counts']['open'],result['lid_state_counts']['closed'])
    elif result['task'] == 'building_fire':
        caption = summary(result)
    else:
        caption = '仅全关样本试训 / 开闭与投放对错尚未验收'
    draw.rectangle((0, 0, frame.shape[1], 31), fill=(20, 20, 20))
    draw.text((6, 3), caption, font=f, fill='white')
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def new_output(task):
    root = HERE/'checks'/task
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_'), dir=str(root)))


def save(output, name, frame, result, source=None):
    result = dict(result)
    result['model_directory'] = result.get('model_directory')
    if source:
        result.update(source_image=str(Path(source).resolve()), source_sha256=core.sha(source))
    else:
        if not cv2.imwrite(str(output/(name+'_raw.png')), frame):
            raise IOError('保存原图失败')
    if not cv2.imwrite(str(output/(name+'_annotated.png')), annotate(frame, result)):
        raise IOError('保存框图失败')
    core.write_json(output/(name+'.json'), result)


def summary(result):
    if result['task'] == 'bike_state':
        return '正常 %d 辆；倒伏 %d 辆；待确认 %d 辆'%(result['status_counts']['normal'], result['status_counts']['fallen'], result['status_counts'].get('uncertain', 0))
    if result['task'] == 'bike_presence':
        return '检测到非机动车%d辆' % result['vehicle_count']
    if result['task'] == 'trash_lids':
        return '打开 %d 个；关闭 %d 个；%s'%(result['lid_state_counts']['open'], result['lid_state_counts']['closed'],
                  '，'.join(NAMES[o['bin_type']]+'：'+dict(open='开',closed='关')[o['lid_state']] for o in result['bins']))
    if result['task'] == 'trash_sorting':
        if not result['bins']:
            return '未识别到垃圾桶'
        return ' '.join('%s状态为%s，垃圾为%s，%s。'%(
            NAMES[bucket['bin_type']], dict(open='打开', closed='关闭')[bucket['lid_state']],
            bucket['waste_name'] or '未识别',
            {None:'投放待确认', 'correct':'投放正确', 'incorrect':'投放错误'}[bucket['disposal_correctness']])
            for bucket in sorted(result['bins'], key=lambda b: b['bbox'][0]))
    if result['task'] == 'building_fire':
        if result['status'] == 'recognized':
            return '%s发现火灾隐患%d个' % (result['building_name'],
                                          result.get('stable_fire_count', result['fire_count']))
        return '火灾隐患%d个' % result.get('fire_count', 0)
    return '检测到%d个桶、%d个图案；开闭与投放对错尚待验证'%(
        sum(o['label'].endswith('_bin') for o in result['detections']),
        sum(o['label'].startswith('pattern_') for o in result['detections']))


def image_mode(model, metadata, directory, path):
    paths = sorted(p for p in path.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp')) if path.is_dir() else [path]
    if not paths:
        raise ValueError('没有图片')
    output = new_output(metadata['task'])
    for index, source in enumerate(paths, 1):
        frame = cv2.imread(str(source))
        if frame is None:
            raise ValueError('无法读取图片：'+str(source))
        result = infer(model, metadata, frame)
        result['model_directory'] = str(directory)
        save(output, '%04d'%index, frame, result, source)
        print(source.name+'：'+summary(result), flush=True)
    print('原图只读；结果：'+str(output), flush=True)
    return output


def camera_mode(model, metadata, directory, device):
    """实时预览：相机由后台线程持续取最新帧，画面按相机帧率刷新、原尺寸显示（不缩放，不模糊）；
    识别在另一个线程里对最新帧运行，结果框叠加到当前画面上（楼宇约1.2s/帧，画面不再跟着卡）。"""
    import threading
    sys.path.insert(0, str(HERE.parent / 'src/competition/scripts'))
    from mission_camera import LatestCamera
    try:
        camera = LatestCamera(int(device) if device.isdigit() else device)
    except RuntimeError as error:
        raise ValueError(str(error) + '；先退出占用相机的采图/预览窗口。')
    output = new_output(metadata['task'])
    name_consensus = BuildingNameConsensus(**metadata['temporal_consensus']) if metadata['task'] == 'building_fire' else None
    state = dict(result=None, frame=None, stable=None, reset=False, stop=False, error=None)
    lock = threading.Lock()

    def recognize():
        sequence = 0
        last_frame_at = time.monotonic()
        while not state['stop']:
            try:
                frame, meta = camera.after(float('-inf'), timeout=0.5, sequence=sequence)
            except RuntimeError:
                if name_consensus and time.monotonic() - last_frame_at >= 2.:
                    name_consensus.reset()
                    with lock:
                        state['stable'] = None
                continue
            sequence = meta['sequence']
            last_frame_at = time.monotonic()
            try:
                result = infer(model, metadata, frame)
                with lock:
                    reset, state['reset'] = state['reset'], False
                if name_consensus:
                    if reset:
                        name_consensus.reset()
                    result = name_consensus.update(result)
                result['model_directory'] = str(directory)
            except Exception as error:      # 识别出错不让窗口卡死
                with lock:
                    state['error'] = '%s: %s' % (type(error).__name__, error)
                continue
            with lock:
                state['result'], state['frame'] = result, frame
                if name_consensus:
                    if result['building_name'] is None:
                        state['stable'] = None
                    elif not result['temporal_holding']:
                        state['stable'] = (frame.copy(), result)

    worker = threading.Thread(target=recognize, name='recognize')
    worker.daemon = True
    worker.start()
    last_print, number, sequence = 0., 0, 0
    window = 'Local recognition - S save / Q exit'
    if name_consensus:
        window = 'Building recognition - S save / R reset / Q exit'
    try:
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        while True:
            try:
                frame, meta = camera.after(float('-inf'), timeout=0.1, sequence=sequence)
                sequence = meta['sequence']
            except RuntimeError:
                frame = None
            with lock:
                result, stable, error = state['result'], state['stable'], state['error']
            if frame is None:
                view = np.zeros((480, 640, 3), np.uint8)
                cv2.putText(view, 'Waiting for fresh camera frame; Q exits', (12, 70), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 180, 255), 1)
            elif result is None:
                view = frame.copy()
                cv2.putText(view, 'Recognizing...' if not error else error[:70], (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 200, 255), 2)
            else:
                view = annotate(frame, result)
            cv2.imshow(window, view)
            key = cv2.waitKey(15) & 255
            if key in (ord('q'), ord('Q'), 27):
                break
            if name_consensus and key in (ord('r'), ord('R')):
                with lock:
                    state['reset'], state['stable'] = True, None
                print('已清空，开始识别新楼宇', flush=True)
            if result is not None and metadata['task'] != 'building_fire' and time.monotonic()-last_print > 1:
                print(summary(result), flush=True)
                last_print = time.monotonic()
            if key in (ord('s'), ord('S')):
                with lock:
                    paired = (state['frame'], state['result']) if state['frame'] is not None else None
                if stable is None and paired is None:
                    print('还没有识别结果，未保存', flush=True)
                    continue
                number += 1
                name = '%04d_%s'%(number, datetime.datetime.now().strftime('%H%M%S_%f'))
                evidence_frame, evidence_result = stable if stable else paired
                save(output, name, evidence_frame, evidence_result)
                if name_consensus:
                    print(summary(evidence_result), flush=True)
                label = ('已保存首选结果：' if evidence_result.get('temporal_first_candidate') else
                         '已保存稳定结果：' if stable else '已保存新帧：')
                print(label + name, flush=True)
    finally:
        state['stop'] = True
        worker.join(3)
        camera.close()
        cv2.destroyAllWindows()
    print('已保存%d组原图/框图/JSON：%s'%(number, output), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['trash_closed', 'trash_lids', 'trash_sorting', 'bike_state', 'bike_presence', 'building_fire'])
    parser.add_argument('--model', type=Path, help='模型目录，building_fire 使用组合模型的 JSON 索引')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--image', type=Path, help='一张照片或图片目录；不开窗口、不接相机')
    source.add_argument('--camera', type=str, help='小车桌面实时测试，例如 /dev/video0')
    args = parser.parse_args()
    model, metadata, directory = load_model(args.task, args.model)
    print('模型：'+str(directory)+'；训练原图回放通过不代表新场景准确率。', flush=True)
    if args.image:
        image_mode(model, metadata, directory, args.image)
    else:
        camera_mode(model, metadata, directory, args.camera)


if __name__ == '__main__':
    main()
