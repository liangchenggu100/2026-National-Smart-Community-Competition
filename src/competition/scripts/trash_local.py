#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""四种已采垃圾贴纸的小样本分类：本机训练、分组留出测试和固定 ROI 预览。"""
import argparse
from collections import Counter
import datetime
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

sys.path[:] = [p for p in sys.path if 'python2.7' not in p]
import cv2
import numpy as np

from mission_camera import LatestCamera
from mission_io import atomic_json

PACKAGE = Path(__file__).resolve().parent.parent
FORMAT = 'opencv_hog_svm_stickers_v1'


def load_annotations(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding='utf-8'))
    root = (path.parent / data.get('image_root', '.')).resolve()
    classes = sorted(data['labels'])
    if len(classes) < 2:
        raise ValueError('至少需要两种贴纸标签')
    seen, samples, images = {}, [], []
    for entry in data['images']:
        split = entry['split']
        if split not in ('train', 'val', 'test'):
            raise ValueError('split 必须为 train/val/test')
        source = (root / entry['image']).resolve()
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        if digest != entry['sha256']:
            raise ValueError('原图校验不一致：%s' % source)
        if digest in seen:
            raise ValueError('重复原图会导致数据泄漏：%s' % source)
        seen[digest] = split
        frame = cv2.imread(str(source))
        if frame is None:
            raise ValueError('无法读取图片：%s' % source)
        record = dict(entry, source=str(source), frame=frame)
        images.append(record)
        for obj in entry['objects']:
            box = obj['bbox']
            if (len(box) != 4 or any(type(v) is not int for v in box) or
                    not (0 <= box[0] < box[2] <= frame.shape[1] and
                         0 <= box[1] < box[3] <= frame.shape[0])):
                raise ValueError('贴纸框超出原图：%s' % source)
            if min(box[2] - box[0], box[3] - box[1]) < 12:
                raise ValueError('贴纸过小，不能可靠训练：%s' % source)
            if obj['label'] not in classes:
                raise ValueError('未知训练标签：%s' % obj['label'])
            x1, y1, x2, y2 = box
            samples.append({'image': record, 'label': obj['label'], 'bbox': box,
                            'split': split, 'crop': frame[y1:y2, x1:x2].copy()})
    for split in ('train', 'val', 'test'):
        counts = Counter(s['label'] for s in samples if s['split'] == split)
        if any(counts[c] < (2 if split == 'train' else 1) for c in classes):
            raise ValueError('%s 必须覆盖所有类别，训练每类至少2张原始裁图' % split)
    return data, classes, images, samples


class StickerClassifier:
    def __init__(self, classes, svm=None):
        self.classes = list(classes)
        self.svm = svm
        self.hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))

    def feature(self, crop):
        if crop is None or min(crop.shape[:2]) < 8:
            raise ValueError('需要清晰的贴纸裁图')
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        # 灰度图只学纸上的图案；裁掉框边，降低桶身颜色/位置的影响。
        border = max(1, int(min(gray.shape) * .04))
        gray = gray[border:-border, border:-border]
        gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_CUBIC)
        descriptor = self.hog.compute(self.clahe.apply(gray)).reshape(-1)
        return descriptor / max(float(np.linalg.norm(descriptor)), 1e-8)

    def fit(self, features, targets, c=1.0):
        self.svm = cv2.ml.SVM_create()
        self.svm.setType(cv2.ml.SVM_C_SVC)
        self.svm.setKernel(cv2.ml.SVM_LINEAR)
        self.svm.setC(c)
        self.svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER | cv2.TERM_CRITERIA_EPS, 2000, 1e-6))
        self.svm.train(np.asarray(features, np.float32), cv2.ml.ROW_SAMPLE,
                       np.asarray(targets, np.int32))

    def predict(self, crop):
        _, output = self.svm.predict(self.feature(crop).reshape(1, -1))
        return self.classes[int(output[0, 0])]

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        meta = json.loads((directory / 'model.json').read_text(encoding='utf-8'))
        if meta['format'] != FORMAT:
            raise ValueError('模型格式不匹配')
        result = cls(meta['classes'], cv2.ml.SVM_load(str(directory / 'svm.xml')))
        if result.svm.getVarCount() != result.hog.getDescriptorSize():
            raise ValueError('模型特征长度不匹配')
        return result, meta


def variants(crop):
    yield crop
    height, width = crop.shape[:2]
    for angle in (-6, -3, 3, 6):
        matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
        yield cv2.warpAffine(crop, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)


def evaluate(model, samples, split):
    chosen = [s for s in samples if s['split'] == split]
    confusion = np.zeros((len(model.classes), len(model.classes)), np.int32)
    predictions, durations = [], []
    for sample in chosen:
        started = time.perf_counter()
        predicted = model.predict(sample['crop'])
        durations.append((time.perf_counter() - started) * 1000)
        confusion[model.classes.index(sample['label']), model.classes.index(predicted)] += 1
        predictions.append({'image': sample['image']['source'], 'bbox': sample['bbox'],
                            'expected': sample['label'], 'predicted': predicted,
                            'correct': predicted == sample['label']})
    correct = int(np.trace(confusion))
    image_results = {}
    for item in predictions:
        image_results[item['image']] = image_results.get(item['image'], True) and item['correct']
    return {'split': split, 'source_images': len(set(p['image'] for p in predictions)),
            'images_all_annotated_crops_correct': sum(image_results.values()),
            'crop_count': len(chosen), 'correct': correct,
            'accuracy': correct / float(len(chosen)), 'classes': model.classes,
            'confusion_rows_true_columns_predicted': confusion.tolist(),
            'median_crop_ms': float(np.median(durations)),
            'predictions': predictions,
            'scope': 'manual sticker crops; four known patterns; same capture session; '
                     'not detection, lid-state, garbage-name, disposal-correctness or unseen-class accuracy'}


def save_evidence(directory, images, result):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    atomic_json(str(directory / 'metrics.json'), result)
    crops, seen = [], set()
    for item in result['predictions']:
        source = item['image']
        frame = next(entry['frame'] for entry in images if entry['source'] == source)
        x1, y1, x2, y2 = item['bbox']
        tile = cv2.resize(frame[y1:y2, x1:x2], (100, 100), interpolation=cv2.INTER_NEAREST)
        tile = cv2.copyMakeBorder(tile, 20, 25, 8, 8, cv2.BORDER_CONSTANT, value=(235, 235, 235))
        color = (0, 100, 0) if item['correct'] else (0, 0, 210)
        cv2.putText(tile, Path(source).name[:5], (4, 15), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 0, 0), 1)
        cv2.putText(tile, item['predicted'], (3, 138), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
        crops.append(tile)
        if source not in seen:
            marked = frame.copy()
            for prediction in result['predictions']:
                if prediction['image'] != source:
                    continue
                a, b, c, d = prediction['bbox']
                ink = (0, 220, 0) if prediction['correct'] else (0, 0, 255)
                cv2.rectangle(marked, (a, b), (c, d), ink, 2)
                cv2.putText(marked, prediction['predicted'], (max(0, a - 5), max(18, b - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, .4, ink, 1)
            ok, encoded = cv2.imencode('.png', marked)
            if not ok:
                raise RuntimeError('结果图编码失败')
            (directory / Path(source).name).write_bytes(encoded.tobytes())
            seen.add(source)
    columns = 4
    rows = (len(crops) + columns - 1) // columns
    sheet = np.full((rows * 145, columns * 116, 3), 235, np.uint8)
    for index, tile in enumerate(crops):
        y, x = (index // columns) * 145, (index % columns) * 116
        sheet[y:y + 145, x:x + 116] = tile
    cv2.imwrite(str(directory / 'predictions.jpg'), sheet)


def new_directory(root, prefix=''):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix + datetime.datetime.now().strftime('%Y%m%d_%H%M%S_'),
                                 dir=str(root)))


def train(annotation_path, output_root):
    data, classes, images, samples = load_annotations(annotation_path)
    directory = new_directory(output_root)
    features, targets = [], []
    model = StickerClassifier(classes)
    for sample in samples:
        if sample['split'] != 'train':
            continue
        for crop in variants(sample['crop']):
            features.append(model.feature(crop))
            targets.append(classes.index(sample['label']))
    candidates = []
    best = None
    for c in (.1, 1.0, 10.0):
        trial = StickerClassifier(classes)
        trial.fit(features, targets, c)
        score = evaluate(trial, samples, 'val')['accuracy']
        candidates.append({'C': c, 'validation_accuracy': score})
        if best is None or score > best[0]:
            best = score, c, trial
    model = best[2]
    model.svm.save(str(directory / 'svm.xml'))
    meta = {'format': FORMAT, 'classes': classes, 'semantic_labels': data['labels'],
            'opencv_version': cv2.__version__, 'input': 'BGR sticker ROI -> gray/CLAHE/HOG64',
            'training_features': len(features), 'augmentation': 'train-only rotations -6,-3,0,3,6 degrees',
            'selected_C': best[1], 'selection': candidates,
            'source_annotation': str(Path(annotation_path).resolve()),
            'limitations': data.get('limitations', []),
            'unknown_rejection_validated': False, 'lid_state_trained': False}
    atomic_json(str(directory / 'model.json'), meta)
    # 自包含的标注快照，原图只读；重测始终用同一分组与内容校验。
    snapshot = dict(data, image_root=str((Path(annotation_path).resolve().parent /
                                         data.get('image_root', '.')).resolve()))
    atomic_json(str(directory / 'annotations.json'), snapshot)
    restored, _ = StickerClassifier.load(directory)
    for split in ('train', 'val', 'test'):
        result = evaluate(restored, samples, split)
        save_evidence(directory / split, images, result)
        print('%s: %d/%d (%.1f%%), %d images, %.2f ms/crop' % (
            split, result['correct'], result['crop_count'], result['accuracy'] * 100,
            result['source_images'], result['median_crop_ms']), flush=True)
    print('模型目录：%s' % directory, flush=True)
    print('仅验证四种已见贴纸裁图；垃圾名称、开闭、自动定位和新场景仍未验收。', flush=True)
    return directory


def preview(directory, camera_device):
    model, _ = StickerClassifier.load(directory)
    camera = None
    window = 'Trash stickers | Q quit | R select ROIs'
    try:
        camera = LatestCamera(int(camera_device) if camera_device.isdigit() else camera_device)
        frame, info = camera.after(time.time(), timeout=3)
        boxes, waiting = [], False
        print('依次框选画面中每张垃圾贴纸，Enter 确认，Esc 结束选择。模型仅认识已采的四种图案。', flush=True)
        while True:
            if not boxes:
                selected = cv2.selectROIs(window, frame, showCrosshair=True, fromCenter=False)
                boxes = [[int(x), int(y), int(x + w), int(y + h)] for x, y, w, h in selected if w >= 12 and h >= 12]
                if not boxes:
                    return
            marked = frame.copy()
            if waiting:
                cv2.putText(marked, 'Waiting for camera - no new prediction', (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 255), 2)
            else:
                for x1, y1, x2, y2 in boxes:
                    label = model.predict(frame[y1:y2, x1:x2])
                    cv2.rectangle(marked, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(marked, label, (max(0, x1 - 5), max(20, y1 - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
            cv2.imshow(window, marked)
            key = cv2.waitKey(20) & 0xff
            if key in (27, ord('q'), ord('Q')):
                return
            if key in (ord('r'), ord('R')):
                boxes = []
            try:
                frame, info = camera.after(float('-inf'), sequence=info['sequence'], timeout=.1)
            except RuntimeError:
                waiting = True
            else:
                waiting = False
    finally:
        if camera is not None:
            camera.close()
        cv2.destroyAllWindows()


def main(argv=None):
    cv2.setNumThreads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command')
    training = commands.add_parser('train', help='标注裁图训练；不会安装依赖或修改原图')
    training.add_argument('annotations')
    training.add_argument('--output', default=str(PACKAGE / 'models' / 'trash'))
    testing = commands.add_parser('test', help='用原模型和原留出分组重新测试')
    testing.add_argument('model')
    testing.add_argument('--split', choices=('val', 'test'), default='test')
    viewing = commands.add_parser('preview', help='摄像头框选贴纸 ROI 后实时分类；不控制车辆')
    viewing.add_argument('model')
    viewing.add_argument('--camera', default='/dev/video0')
    args = parser.parse_args(argv)
    if not args.command:
        parser.error('请选择 train/test/preview')
    try:
        if args.command == 'train':
            train(args.annotations, args.output)
        elif args.command == 'test':
            model, _ = StickerClassifier.load(args.model)
            _, _, images, samples = load_annotations(Path(args.model) / 'annotations.json')
            result = evaluate(model, samples, args.split)
            evidence = new_directory(Path(args.model) / 'evaluations', args.split + '_')
            save_evidence(evidence, images, result)
            print('%d/%d (%.1f%%), %.2f ms/crop; %s' % (
                result['correct'], result['crop_count'], result['accuracy'] * 100,
                result['median_crop_ms'], evidence))
        else:
            preview(args.model, args.camera)
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        print('垃圾贴纸训练/测试失败：%s' % exc, file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
