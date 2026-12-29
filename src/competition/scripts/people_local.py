#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本机CPU人偶试训与识别：冻结YOLOv5s特征层，微调三类检测头。"""
import argparse
from collections import Counter
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time

sys.path[:] = [p for p in sys.path if 'python2.7' not in p]
import cv2
import numpy as np
import torch
from torchvision.ops import nms

from mission_io import atomic_json
from people_yolov5_compat import ComputeLoss, load_legacy

PACKAGE = Path(__file__).resolve().parent.parent
LABELS = ['community', 'non_community', 'back']
COLORS = [(0, 190, 0), (0, 0, 230), (200, 140, 0)]
FORMAT = 'people_yolov5s_head_v1'


def load_annotations(path, require_classes=True):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding='utf8'))
    if data.get('format') != 'people_boxes_v1' or data.get('labels') != LABELS:
        raise ValueError('人偶标注格式/类别顺序不符')
    entries = data.get('images', [])
    if not entries or any(e.get('reviewed') is not True for e in entries):
        raise ValueError('先在标注工具逐张按N确认全部图片')
    seen = set()
    for entry in entries:
        source = Path(entry['image'])
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != entry['sha256'] or digest in seen:
            raise ValueError('原图变化或内容重复：%s' % source)
        seen.add(digest)
        frame = cv2.imread(str(source))
        if frame is None or list(frame.shape[:2]) != [entry['height'], entry['width']]:
            raise ValueError('原图尺寸/内容不可用：%s' % source)
        for obj in entry['objects']:
            box = obj['bbox']
            if (obj['label'] not in LABELS or len(box) != 4 or
                    any(type(v) is not int for v in box) or
                    not (0 <= box[0] < box[2] <= frame.shape[1] and
                         0 <= box[1] < box[3] <= frame.shape[0])):
                raise ValueError('非法类别或标注框：%s' % source)
    counts = Counter(o['label'] for e in entries for o in e['objects'])
    if require_classes and any(counts[label] == 0 for label in LABELS):
        raise ValueError('试训数据需覆盖社区/非社区/背面三类')
    return data


def load_model(directory):
    directory = Path(directory).resolve()
    meta = json.loads((directory / 'model.json').read_text(encoding='utf8'))
    if meta.get('format') != FORMAT or meta.get('status') != 'complete' or meta.get('labels') != LABELS:
        raise ValueError('模型格式/类别不匹配或训练未完成')
    model = torch.jit.load(str(directory / 'model.torchscript.pt'), map_location='cpu').eval()
    return model, meta


def prepare(frame, objects, size, rng=None):
    height, width = frame.shape[:2]
    ratio = min(size / float(width), size / float(height))
    rw, rh = int(round(width * ratio)), int(round(height * ratio))
    left, top = (size - rw) // 2, (size - rh) // 2
    result = np.full((size, size, 3), 114, np.uint8)
    result[top:top + rh, left:left + rw] = cv2.resize(frame, (rw, rh))
    boxes = np.asarray([o['bbox'] for o in objects], np.float32).reshape(-1, 4)
    if len(boxes):
        boxes[:, [0, 2]] = boxes[:, [0, 2]] * (rw / float(width)) + left
        boxes[:, [1, 3]] = boxes[:, [1, 3]] * (rh / float(height)) + top
    if rng is not None:
        scale = rng.uniform(.9, 1.1)
        tx = size * (1 - scale) / 2 + rng.uniform(-.025, .025) * size
        ty = size * (1 - scale) / 2 + rng.uniform(-.025, .025) * size
        matrix = np.asarray([[scale, 0, tx], [0, scale, ty]], np.float32)
        result = cv2.warpAffine(result, matrix, (size, size), borderValue=(114, 114, 114))
        result = np.clip(result.astype(np.float32) * rng.uniform(.8, 1.2), 0, 255).astype(np.uint8)
        boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale + tx
        boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale + ty
        boxes = np.clip(boxes, 0, size)
    targets = []
    for obj, box in zip(objects, boxes):
        x1, y1, x2, y2 = box
        if x2 - x1 >= 2 and y2 - y1 >= 2:
            targets.append([0, LABELS.index(obj['label']), (x1 + x2) / (2 * size),
                            (y1 + y2) / (2 * size), (x2 - x1) / size, (y2 - y1) / size])
    tensor = torch.from_numpy(result[:, :, ::-1].transpose(2, 0, 1).copy()).float().div_(255).unsqueeze(0)
    return tensor, torch.tensor(targets, dtype=torch.float32).reshape(-1, 6), (rw / float(width), rh / float(height), left, top)


def build_model(source):
    checkpoint = load_legacy(source)
    model = (checkpoint.get('ema') or checkpoint['model']).float().eval()
    head = model.model[-1]
    if head.nc != 2 or list(model.names.values()) != ['CM', 'NCM']:
        raise ValueError('预训练权重不是已核对的CM/NCM双类YOLOv5s')
    old = list(head.m)
    head.nc, head.no = len(LABELS), len(LABELS) + 5
    head.m = torch.nn.ModuleList(torch.nn.Conv2d(m.in_channels, head.na * head.no, 1) for m in old)
    with torch.no_grad():
        for previous, current in zip(old, head.m):
            weights = current.weight.view(head.na, head.no, -1)
            biases = current.bias.view(head.na, head.no)
            weights[:, :7] = previous.weight.view(head.na, 7, -1)
            biases[:, :7] = previous.bias.view(head.na, 7)
            weights[:, 7] = previous.weight.view(head.na, 7, -1)[:, 5:7].mean(1)
            biases[:, 7] = -2.0
    head.grid = [torch.empty(0) for _ in range(head.nl)]
    head.anchor_grid = [torch.empty(0) for _ in range(head.nl)]
    model.names = dict(enumerate(LABELS))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in head.parameters():
        parameter.requires_grad_(True)
    model.hyp = dict(getattr(model, 'hyp', {}), box=.05, obj=1.0, cls=.5,
                     cls_pw=1.0, obj_pw=1.0, fl_gamma=0.0, anchor_t=4.0, label_smoothing=.02)
    return model


def features(model, tensor):
    saved, x = [], tensor
    for layer in list(model.model)[:-1]:
        if layer.f != -1:
            x = saved[layer.f] if isinstance(layer.f, int) else [x if j == -1 else saved[j] for j in layer.f]
        x = layer(x)
        saved.append(x if layer.i in model.save else None)
    return [saved[i].detach() for i in model.model[-1].f]


def one_per_image_column(objects):
    """Keep the strongest detection at each horizontal position, regardless of height or class."""
    def same_person_column(first, second):
        x1, y1, x2, y2 = first['bbox']
        a, b, c, d = second['bbox']
        width, other_width = x2 - x1, c - a
        if abs((x1 + x2 - a - c) / 2) <= max(2., .20 * min(width, other_width)):
            return True
        # 头肩局部框的中心可能偏出原来的窄同列范围。只有横向、纵向都明显
        # 重叠，且其中一个框明显较矮时才合并，避免误并紧邻的完整人偶。
        height, other_height = y2 - y1, d - b
        narrow, short = min(width, other_width), min(height, other_height)
        if narrow <= 0 or short <= 0:
            return False
        overlap_x = max(0., min(x2, c) - max(x1, a))
        overlap_y = max(0., min(y2, d) - max(y1, b))
        return (short <= .60 * max(height, other_height) and
                overlap_x >= .70 * narrow and overlap_y >= .65 * short)

    kept = []
    for obj in sorted(objects, key=lambda item: item['confidence'], reverse=True):
        if any(same_person_column(obj, previous) for previous in kept):
            continue
        kept.append(obj)
    return kept


TOP_LIMIT_FRACTION = 0.25


def detections(model, frame, size, confidence=.25, iou=.45, unique_x=False):
    tensor, _, mapping = prepare(frame, [], size)
    started = time.perf_counter()
    with torch.no_grad():
        predictions = model(tensor)[0][0]
    scores, classes = (predictions[:, 5:] * predictions[:, 4:5]).max(1)
    chosen = scores >= confidence
    values, scores, classes = predictions[chosen], scores[chosen], classes[chosen]
    boxes = torch.cat((values[:, :2] - values[:, 2:4] / 2,
                       values[:, :2] + values[:, 2:4] / 2), 1)
    # 跨类别NMS：同一个人偶不能被不同类别的重复框同时计数。
    keep = nms(boxes, scores, iou)[:100]
    sx, sy, left, top = mapping
    output = []
    for index in keep.tolist():
        box = boxes[index].tolist()
        box = [(box[0] - left) / sx, (box[1] - top) / sy,
               (box[2] - left) / sx, (box[3] - top) / sy]
        box = [max(0, min(frame.shape[1] if j % 2 == 0 else frame.shape[0], v)) for j, v in enumerate(box)]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        output.append({'label': LABELS[int(classes[index])], 'confidence': float(scores[index]),
                       'bbox': [round(v, 2) for v in box]})
    # 场外真人：相机很低，近处站立的人头顶必然超出画面上沿；282张标注的1247个人偶框上沿全部≥167px（画面高480）。
    # 上沿高于画面25%（640×480时120px）的框不算人偶（11-23 现场：右侧近处真人被框成社区人员）。
    top_limit = TOP_LIMIT_FRACTION * frame.shape[0]
    output = [o for o in output if o['bbox'][1] >= top_limit]
    if unique_x:
        output = one_per_image_column(output)
    return output, (time.perf_counter() - started) * 1000


def draw(frame, output):
    result = frame.copy()
    for obj in output:
        x1, y1, x2, y2 = [int(v) for v in obj['bbox']]
        color = COLORS[LABELS.index(obj['label'])]
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        cv2.putText(result, '%s %.2f' % (obj['label'], obj['confidence']),
                    (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
    counts = Counter(o['label'] for o in output)
    cv2.putText(result, 'CM %d | NCM %d | back %d (excluded)' % tuple(counts[l] for l in LABELS),
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 255), 2)
    return result


def replay(model, data, size, directory, confidence=.25, unique_x=False):
    directory.mkdir(parents=True, exist_ok=True)
    rows, correct = [], 0
    for index, entry in enumerate(data['images']):
        frame = cv2.imread(entry['image'])
        found, ms = detections(model, frame, size, confidence, unique_x=unique_x)
        expected, actual = Counter(o['label'] for o in entry['objects']), Counter(o['label'] for o in found)
        same = all(expected[label] == actual[label] for label in LABELS[:2])
        correct += int(same)
        rows.append({'image': entry['image'], 'expected': {l: expected[l] for l in LABELS},
                     'predicted': {l: actual[l] for l in LABELS}, 'front_counts_match': same,
                     'detections': found, 'inference_ms': ms})
        if not cv2.imwrite(str(directory / ('%03d.png' % (index + 1))), draw(frame, found)):
            raise IOError('框图保存失败')
    report = {'scope': 'training_replay_only_no_independent_test', 'images': len(rows),
              'front_counts_match_images': correct, 'confidence': confidence,
              'note': '训练原图回放，不是独立测试准确率；不同照片的人数不能累加', 'results': rows}
    if unique_x:
        report['deduplication'] = 'one_detection_per_horizontal_column'
    atomic_json(str(directory / 'results.json'), report)
    return report


def train(args):
    data = load_annotations(args.annotations)
    base = Path(args.weights).resolve()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    directory = PACKAGE / 'models' / 'people'
    directory.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_'), dir=str(directory)))
    atomic_json(str(directory / 'annotations.json'), data)
    meta = {'format': FORMAT, 'labels': LABELS, 'image_size': args.size, 'epochs': args.epochs,
            'source_weights': str(base), 'source_weights_sha256': hashlib.sha256(base.read_bytes()).hexdigest(),
            'source_annotations': str(Path(args.annotations).resolve()), 'district': data['district'],
            'part': data['part'], 'split_group': data['split_group'], 'independent_test': False,
            'train_images': len(data['images']), 'boxes': dict(Counter(o['label'] for e in data['images'] for o in e['objects'])),
            'method': 'YOLOv5s frozen features, three-class detect head fine-tuning',
            'torch_version': torch.__version__, 'seed': args.seed, 'status': 'training',
            'augmentation_variants': args.variants, 'batch': args.batch, 'threads': args.threads,
            'learning_rate': args.lr, 'confidence': .25, 'nms_iou': .45,
            'preprocessing': 'BGR->RGB, aspect-preserving centered letterbox 114, divide by 255',
            'counting': 'back excluded; no cross-frame summation or cross-part deduplication'}
    atomic_json(str(directory / 'model.json'), meta)
    print('模型目录：%s' % directory, flush=True)
    print('原图%d张，标注%s；本次全部用于试训，另采新摆法作独立测试。' % (len(data['images']), meta['boxes']), flush=True)
    model = build_model(base)
    model.eval()
    print('已加载YOLOv5s；提取冻结特征，训练三类检测头。', flush=True)
    cached, rng = [], random.Random(args.seed)
    started = time.monotonic()
    with torch.no_grad():
        for index, entry in enumerate(data['images']):
            frame = cv2.imread(entry['image'])
            for variant in range(args.variants):
                tensor, targets, _ = prepare(frame, entry['objects'], args.size, rng if variant else None)
                cached.append((features(model, tensor), targets))
            if (index + 1) % 5 == 0:
                print('特征 %d/%d，%.1fs' % (index + 1, len(data['images']), time.monotonic() - started), flush=True)
    head = model.model[-1]
    criterion = ComputeLoss(model)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=.0005)
    baseline = replay(model.eval(), data, args.size, directory / 'before_training')
    print('训练前原图回放：正面两类数量吻合%d/%d张（非独立测试）。' % (
        baseline['front_counts_match_images'], baseline['images']), flush=True)
    history = open(str(directory / 'training.jsonl'), 'w')
    try:
        for epoch in range(args.epochs):
            head.train()
            order = list(range(len(cached)))
            rng.shuffle(order)
            means = []
            rate = args.lr * (.1 + .9 * (1 + math.cos(math.pi * epoch / max(1, args.epochs - 1))) / 2)
            for group in optimizer.param_groups:
                group['lr'] = rate
            for offset in range(0, len(order), args.batch):
                selected = [cached[i] for i in order[offset:offset + args.batch]]
                batch_features = [torch.cat([item[0][j] for item in selected], 0) for j in range(head.nl)]
                batch_targets = []
                for i, (_, targets) in enumerate(selected):
                    target = targets.clone()
                    target[:, 0] = i
                    batch_targets.append(target)
                loss, components = criterion(head(batch_features), torch.cat(batch_targets, 0))
                if not torch.isfinite(loss):
                    raise ValueError('训练损失非有限数，已停止')
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 10)
                optimizer.step()
                means.append(components.tolist())
            values = np.asarray(means).mean(0).tolist()
            row = {'epoch': epoch + 1, 'box_loss': values[0], 'object_loss': values[1],
                   'class_loss': values[2], 'lr': rate, 'elapsed_s': time.monotonic() - started}
            history.write(json.dumps(row) + '\n')
            history.flush()
            if (epoch + 1) % 5 == 0 or epoch == 0:
                print('epoch %d/%d | box %.4f obj %.4f cls %.4f | %.1fs' % (
                    epoch + 1, args.epochs, *values, row['elapsed_s']), flush=True)
        model.eval()
        torch.save(model.state_dict(), str(directory / 'weights.pt'))
        result = replay(model, data, args.size, directory / 'training_replay')
        # 固定尺寸TorchScript在当前系统直接部署；不依赖ultralytics或相机。
        model.model[-1].export = True
        with torch.no_grad():
            sample = torch.zeros((1, 3, args.size, args.size))
            model(sample)  # 初始化固定网格，后续跟踪不改变执行路径。
            traced = torch.jit.trace(model, sample, strict=False)
            traced.save(str(directory / 'model.torchscript.pt'))
        meta.update(status='complete', elapsed_s=time.monotonic() - started,
                    trainable_parameters=sum(p.numel() for p in head.parameters()),
                    replay_front_counts_match_images=result['front_counts_match_images'])
        atomic_json(str(directory / 'model.json'), meta)
        print('训练完成；训练原图回放数量吻合%d/%d张（不是独立测试准确率）。' % (
            result['front_counts_match_images'], result['images']), flush=True)
        print('模型和框图：%s' % directory, flush=True)
    except BaseException as exc:
        torch.save(model.state_dict(), str(directory / 'interrupted_weights.pt'))
        meta.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', reason=str(exc))
        atomic_json(str(directory / 'model.json'), meta)
        raise
    finally:
        history.close()
    return directory


def preview(args):
    from mission_camera import LatestCamera
    if not os.environ.get('DISPLAY'):
        raise ValueError('请在小车图形桌面运行预览')
    torch.set_num_threads(2)
    model, meta = load_model(args.model)
    camera, frame, output, sequence = None, None, None, 0
    directory = None
    window = 'People | green CM | red NCM | blue back excluded | S save Q quit'
    print('绿框=社区，红框=非社区，蓝框=背面（不计人数）。仅当前画面，不累计。', flush=True)
    print('同一横向位置只保留置信度最高的人偶框。', flush=True)
    print('Q退出，S保存当前原图/框图/结果；先关闭其他占用相机的窗口。', flush=True)
    try:
        camera = LatestCamera(int(args.camera) if args.camera.isdigit() else args.camera)
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        while True:
            fresh = False
            try:
                frame, info = camera.after(float('-inf'), timeout=.1, sequence=sequence)
                sequence = info['sequence']
                output, elapsed = detections(model, frame, meta['image_size'], args.confidence, unique_x=True)
                rendered = draw(frame, output)
                fresh = time.time() - info['received_at'] < .5
            except RuntimeError:
                rendered = np.full((480, 640, 3), 80, np.uint8)
                cv2.putText(rendered, 'Waiting for fresh camera frame; Q to quit', (12, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
            cv2.imshow(window, rendered)
            key = cv2.waitKey(20) & 0xff
            if key in (27, ord('q'), ord('Q')):
                break
            if key in (ord('s'), ord('S'), ord(' ')):
                if not fresh:
                    print('本次未保存：没有新鲜相机画面。', flush=True)
                    continue
                if directory is None:
                    parent = Path(args.model) / 'live_checks'
                    parent.mkdir(parents=True, exist_ok=True)
                    directory = Path(tempfile.mkdtemp(prefix=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_'), dir=str(parent)))
                stem = '%08d' % sequence
                if not cv2.imwrite(str(directory / (stem + '_raw.png')), frame):
                    raise IOError('原图保存失败')
                if not cv2.imwrite(str(directory / (stem + '_boxes.png')), rendered):
                    raise IOError('框图保存失败')
                counts = Counter(o['label'] for o in output)
                atomic_json(str(directory / (stem + '.json')), {
                    'detections': output, 'counts': {label: counts[label] for label in LABELS},
                    'scope': 'single_frame', 'deduplication': 'one_detection_per_horizontal_column',
                    'sequence': sequence,
                    'inference_ms': elapsed, 'confidence': args.confidence})
                print('已保存：%s/%s' % (directory, stem), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if camera is not None:
            camera.close()
        cv2.destroyAllWindows()


def test_model(args):
    torch.set_num_threads(2)
    model, meta = load_model(args.model)
    data = load_annotations(args.annotations, require_classes=False)
    training = json.loads((Path(args.model) / 'annotations.json').read_text(encoding='utf8'))
    hashes = {entry['sha256'] for entry in training['images']}
    if data['split_group'] == training['split_group'] or any(e['sha256'] in hashes for e in data['images']):
        raise ValueError('测试数据与训练场次/原图重合，请另采新摆法后标注')
    parent = Path(args.model) / 'evaluations'
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_'), dir=str(parent)))
    report = replay(model, data, meta['image_size'], directory, args.confidence, unique_x=True)
    report.update(scope='separate_session_annotated_test',
                  note='独立场次的正面两类数量吻合统计；仍需人工核对框位置与跨部分去重',
                  source_annotations=str(Path(args.annotations).resolve()))
    atomic_json(str(directory / 'results.json'), report)
    print('新场次两类数量吻合：%d/%d张；框图和结果：%s' % (
        report['front_counts_match_images'], report['images'], directory), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action')
    training = sub.add_parser('train')
    training.add_argument('annotations')
    training.add_argument('--weights', default=str(PACKAGE / 'models/base/best5.pt'))
    training.add_argument('--epochs', type=int, default=60)
    training.add_argument('--size', type=int, default=416)
    training.add_argument('--batch', type=int, default=4)
    training.add_argument('--variants', type=int, default=3)
    training.add_argument('--threads', type=int, default=2)
    training.add_argument('--seed', type=int, default=42)
    training.add_argument('--lr', type=float, default=.002)
    for action in ['preview', 'test']:
        command = sub.add_parser(action)
        command.add_argument('model')
        command.add_argument('--confidence', type=float, default=.25)
        if action == 'preview':
            command.add_argument('--camera', default='/dev/video0')
        else:
            command.add_argument('annotations')
    args = parser.parse_args(argv)
    if args.action in ('preview', 'test'):
        if not 0 < args.confidence <= 1:
            parser.error('confidence必须在0到1之间')
        return preview(args) if args.action == 'preview' else test_model(args)
    if args.action != 'train':
        parser.error('请选择train/preview/test')
    if (args.epochs < 1 or args.batch < 1 or args.variants < 1 or not 1 <= args.threads <= 4
            or args.size < 320 or args.size % 32 or not 0 < args.lr <= .01):
        parser.error('训练参数范围不正确')
    train(args)


if __name__ == '__main__':
    main()
