#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""指示牌图片离线复测：沿用车上 ORB 算法，不连接相机或车辆。"""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tempfile

import cv2
import numpy as np

from sign_core import SignDetector, annotate

HERE = Path(__file__).resolve().parent
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp'}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def read_image(path):
    # imdecode 支持 Windows 中文/空格路径；不缩放、不改变原始 BGR 像素。
    try:
        return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None


def save_image(path, frame):
    ok, encoded = cv2.imencode('.png', frame)
    if not ok:
        raise IOError('框选图编码失败：' + str(path))
    path.write_bytes(encoded.tobytes())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', nargs='?', default=str(HERE / 'images'),
                        help='一张原图或图片目录；默认是包内昨天的20张原图（按文件名排序）')
    parser.add_argument('--show', action='store_true', help='同时显示带框图片，Q/Esc结束')
    parser.add_argument('--sequence', action='store_true',
                        help='模拟连续3张检出门槛；默认逐张独立判断')
    parser.add_argument('--delay-ms', type=int, default=600,
                        help='预览每张图停留毫秒数，0为按键翻页，默认600')
    parser.add_argument('--output', type=Path, default=HERE / 'results',
                        help='结果目录的父目录；每次运行都新建子目录')
    args = parser.parse_args(argv)
    if args.delay_ms < 0:
        parser.error('--delay-ms不能小于0')
    source = Path(args.images).expanduser().resolve()
    if source.is_dir():
        paths = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    elif source.is_file() and source.suffix.lower() in EXTENSIONS:
        paths = [source]
    else:
        parser.error('图片/目录不存在，或图片扩展名不支持：' + str(source))
    if not paths:
        parser.error('目录内没有图片：' + str(source))
    if args.show and sys.platform.startswith('linux') and not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        parser.error('当前Linux终端无图形桌面，请去掉--show，查看保存的框选图')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    cv2.setNumThreads(2)
    config = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))
    config['template'] = str(HERE / config['template'])
    detector = SignDetector(config)
    parent = args.output.expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_'),
                                      dir=str(parent)))
    marked_dir = directory / 'annotated'
    marked_dir.mkdir()
    summary = {
        'mode': 'sequence' if args.sequence else 'individual_images',
        'sequence_note': '只回放连续3张检出门槛；图片回放不验证真实相机时效或实车选路',
        'environment': {'python': platform.python_version(), 'opencv': cv2.__version__,
                        'numpy': np.__version__, 'system': platform.platform()},
        'template_sha256': config['template_sha256'], 'requested': len(paths),
        'status': 'running', 'results': [],
    }
    title = 'Sign replay | Q/Esc quit | ROUTE 1 / NOT DETECTED'
    consecutive = 0
    window_open = False
    print('顺序回放：前两张即使检出也显示未识别，连续第三张起显示路线1。'
          if args.sequence else '单图模式：每张独立判断，检出显示路线1，否则未识别。', flush=True)
    try:
        if args.show:
            cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
            window_open = True
        for number, path in enumerate(paths, 1):
            frame = read_image(path)
            result = detector.classify(frame)
            consecutive = consecutive + 1 if result['state'] == 'present' else 0
            single_text = '路线1' if result['state'] == 'present' else '未识别'
            sequence_text = '路线1' if consecutive >= config['present_frames'] else '未识别'
            text = sequence_text if args.sequence else single_text
            result.update(image=path.name,
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          single_text=single_text, sequence_text=sequence_text,
                          consecutive_present=consecutive, text=text)
            rendered = None
            if frame is not None:
                rendered = annotate(frame, result)
                cv2.putText(rendered, 'ROUTE 1' if text == '路线1' else 'NOT DETECTED',
                            (12, 53), cv2.FONT_HERSHEY_SIMPLEX, .7,
                            (0, 220, 0) if text == '路线1' else (0, 180, 255), 2)
                marked_path = marked_dir / (path.name + '.png')
                save_image(marked_path, rendered)
                result['annotated'] = 'annotated/' + marked_path.name
            summary['results'].append(result)
            print('[%02d/%02d] %s  %s  (state=%s, inliers=%d)' %
                  (number, len(paths), path.name, text, result['state'], result['inliers']), flush=True)
            if args.show:
                if rendered is None:
                    rendered = np.full((480, 640, 3), 45, np.uint8)
                    cv2.putText(rendered, 'Unreadable image - NOT DETECTED', (12, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 180, 255), 2)
                cv2.imshow(title, rendered)
                if (cv2.waitKey(args.delay_ms) & 0xff) in (27, ord('q'), ord('Q')):
                    summary['status'] = 'stopped'
                    break
        else:
            summary['status'] = 'completed'
        if args.show and summary['status'] == 'completed':
            print('回放结束，图片窗口按任意键关闭。', flush=True)
            cv2.waitKey(0)
    except KeyboardInterrupt:
        summary['status'] = 'interrupted'
    except Exception as exc:
        summary.update(status='failed', error=str(exc))
        raise
    finally:
        records = summary['results']
        summary['raw_counts'] = {state: sum(r['state'] == state for r in records)
                                 for state in ('present', 'absent', 'unknown')}
        summary['text_counts'] = {text: sum(r['text'] == text for r in records)
                                  for text in ('路线1', '未识别')}
        write_json(directory / 'results.json', summary)
        if window_open:
            cv2.destroyAllWindows()
        print('检测统计：' + json.dumps(summary['raw_counts'], ensure_ascii=False), flush=True)
        print('结果目录：' + str(directory), flush=True)
    return 0 if summary['status'] in ('completed', 'stopped') else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print('未识别；离线复测失败：' + str(exc), file=sys.stderr)
        sys.exit(1)
