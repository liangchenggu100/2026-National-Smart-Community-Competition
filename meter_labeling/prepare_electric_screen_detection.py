#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert reviewed digital-meter screen boxes to the local detector format."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def convert(annotation_paths):
    images = []
    seen = {}
    for annotation_path in annotation_paths:
        annotation_path = Path(annotation_path).resolve()
        annotations = json.loads(annotation_path.read_text(encoding='utf-8'))
        source = Path(annotations['source']).resolve()
        manifest = {item['file']: item for item in annotations.get('manifest', [])}
        for name, item in sorted(annotations.get('images', {}).items()):
            if not item.get('reviewed') or item.get('status') != 'labeled':
                continue
            metadata = manifest.get(name)
            if metadata is None:
                raise ValueError('标注清单缺少图片：' + name)
            image = (source / name).resolve()
            if not image.is_file() or digest(image) != metadata['sha256']:
                raise ValueError('原图缺失或哈希变化：' + str(image))
            previous = seen.get(metadata['sha256'])
            if previous:
                raise ValueError('重复原图：%s 和 %s' % (previous, image))
            box = item.get('bbox_px')
            width, height = int(metadata['width']), int(metadata['height'])
            if (not isinstance(box, list) or len(box) != 4 or
                    any(type(value) is not int for value in box) or
                    not (0 <= box[0] < box[2] <= width and
                         0 <= box[1] < box[3] <= height)):
                raise ValueError('非法屏幕框：' + name)
            seen[metadata['sha256']] = str(image)
            images.append(dict(image=str(image), reviewed=True,
                               sha256=metadata['sha256'], width=width, height=height,
                               objects=[dict(label='screen', bbox=box)]))
    if len(images) < 8:
        raise ValueError('有效屏幕框少于8张，拒绝生成检测集')
    return dict(format='independent_detection_boxes_v1', task='electric_screen',
                labels=['screen'], images=images,
                limitations=['仅包含一种电表外观和两个采集场次。',
                              '标注框对应OCR使用的数字显示区域，不是整台电表。',
                              '当前无无电表/无屏幕负样本；检测结果仅作开发候选。'])


def atomic_json(path, payload):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name + '.', suffix='.tmp',
                                     dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotations', type=Path, action='append', required=True,
                        help='reviewed OCR annotations; repeat to combine sessions')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    data = convert(args.annotations)
    atomic_json(args.output, data)
    print('已转换%d张屏幕框：%s' % (len(data['images']), args.output.resolve()))
    print('类别 screen；原图只读；该数据没有负样本。')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
