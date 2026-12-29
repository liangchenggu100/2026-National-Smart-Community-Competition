#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Annotate digital meter screen boxes and per-image readings without changing source images."""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

sys.path[:] = [p for p in sys.path if 'python2.7' not in p]
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from label_paths import existing_annotations

HERE = Path(__file__).resolve().parent
DEFAULT_IMAGES = HERE.parent / ('src/competition/datasets/'
                      '06_站房仪表/电表/20261119_162714_r3hjjt13/images')
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
HEADER_HEIGHT = 128
_FONT_CACHE = {}
READING_CHARS = '0123456789.'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, data):
    fd, temporary = tempfile.mkstemp(prefix='.electric_labels_', suffix='.json', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def image_files(source):
    source = Path(source).resolve()
    if (source / 'images').is_dir():
        source = source / 'images'
    return source, sorted(p for p in source.iterdir() if p.is_file() and
                          p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp'))


class ElectricLabels:
    def __init__(self, source, output_root):
        source, files = image_files(source)
        if not files:
            raise ValueError('目录中没有图片：' + str(source))
        output_root = Path(output_root).resolve()
        if os.path.commonpath([str(source), str(output_root)]) == str(source):
            raise ValueError('标注输出必须另存，不能放进原图目录')
        self.source = source
        self.files = files
        suffix = hashlib.sha256(str(source).encode('utf-8')).hexdigest()[:10]
        name = source.parent.name if source.name == 'images' else source.name
        self.path = existing_annotations(output_root / (name + '_' + suffix) / 'annotations.json', source, name)
        self.directory = self.path.parent
        manifest = []
        for path in files:
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError('图片无法读取：' + str(path))
            manifest.append(dict(file=path.name, sha256=digest(path),
                                 width=frame.shape[1], height=frame.shape[0]))
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding='utf-8'))
            if self.data.get('source') != str(source) or self.data.get('manifest') != manifest:
                raise ValueError('原图目录、图片清单或内容已变化，拒绝覆盖已有标注')
        else:
            self.data = dict(schema_version=1, source=str(source), manifest=manifest,
                             value_source='human_per_image', images={})
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / 'annotated').mkdir(exist_ok=True)

    def entry(self, index):
        return self.data['images'].setdefault(self.files[index].name,
                    dict(reviewed=False, status='unlabeled', bbox_px=None,
                         value=None, pending_input=''))

    def frame(self, index):
        path = self.files[index]
        if digest(path) != self.data['manifest'][index]['sha256']:
            raise ValueError('原图已变动，停止标注：' + str(path))
        return cv2.imread(str(path))

    def set_bbox(self, index, x1, y1, x2, y2):
        meta = self.data['manifest'][index]
        coords = (x1, y1, x2, y2)
        if not all(math.isfinite(float(value)) for value in coords):
            raise ValueError('框坐标必须是有限数值')
        x1, x2 = sorted((int(round(x1)), int(round(x2))))
        y1, y2 = sorted((int(round(y1)), int(round(y2))))
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(meta['width'], x2), min(meta['height'], y2)
        if x2 - x1 < 8 or y2 - y1 < 8:
            raise ValueError('屏幕框太小，请框住完整的数字显示区域')
        item = self.entry(index)
        item.update(reviewed=False, status='boxed', bbox_px=[x1, y1, x2, y2],
                    value=None, pending_input='')

    def confirm(self, index, value):
        item = self.entry(index)
        if item['bbox_px'] is None:
            raise ValueError('先拖框圈住完整数字屏幕')
        value = str(value).strip()
        if not value or any(char not in READING_CHARS for char in value):
            raise ValueError('读数只接受数字和小数点；看不清请按X标不可读')
        if value.count('.') > 1 or value.startswith('.') or value.endswith('.'):
            raise ValueError('读数格式不正确')
        item.update(reviewed=True, status='labeled', value=value, pending_input='')

    def unreadable(self, index):
        item = self.entry(index)
        item.update(reviewed=True, status='unreadable', value=None, pending_input='')

    def reset(self, index):
        self.data['images'][self.files[index].name] = dict(
            reviewed=False, status='unlabeled', bbox_px=None, value=None, pending_input='')

    def save(self):
        self.data['updated_at'] = datetime.datetime.now().isoformat()
        atomic_json(self.path, self.data)

    def stats(self):
        items = [self.data['images'].get(path.name, {}) for path in self.files]
        return dict(total=len(items), reviewed=sum(bool(item.get('reviewed')) for item in items),
                    labeled=sum(item.get('status') == 'labeled' for item in items),
                    unreadable=sum(item.get('status') == 'unreadable' for item in items))


def text_font(size):
    if size not in _FONT_CACHE:
        _FONT_CACHE[size] = (ImageFont.truetype(FONT, size) if Path(FONT).exists()
                             else ImageFont.load_default())
    return _FONT_CACHE[size]


def view_layout(width, height, zoom, screen):
    available_width = max(1, screen[0] - 40)
    available_height = max(HEADER_HEIGHT + 1, screen[1] - 100)
    scale = min(zoom, available_width / width,
                (available_height - HEADER_HEIGHT) / height)
    image_width = max(1, int(round(width * scale)))
    image_height = max(1, int(round(height * scale)))
    canvas_width = min(available_width, max(image_width, min(840, available_width)))
    return dict(canvas_size=(canvas_width, HEADER_HEIGHT + image_height),
                image_rect=((canvas_width-image_width)//2, HEADER_HEIGHT, image_width, image_height),
                source_size=(width, height))


def original_point(layout, x, y):
    left, top, width, height = layout['image_rect']
    if not (left <= x < left + width and top <= y < top + height):
        return None
    source_width, source_height = layout['source_size']
    return (x-left) * source_width / width, (y-top) * source_height / height


def render_view(frame, item, index, total, message, zoom, screen, drag=None):
    layout = view_layout(frame.shape[1], frame.shape[0], zoom, screen)
    width, height = layout['canvas_size']
    left, top, image_width, image_height = layout['image_rect']
    view = frame.copy()
    bbox = item['bbox_px']
    if bbox:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(view, (x1, y1), (max(x1, x2-1), max(y1, y2-1)), (0, 220, 255), 2)
    if drag:
        cv2.rectangle(view, tuple(drag[0]), tuple(drag[1]), (40, 255, 40), 2)
    view = cv2.resize(view, (image_width, image_height))
    canvas = Image.new('RGB', (width, height), (24, 24, 24))
    canvas.paste(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)), (left, top))
    draw = ImageDraw.Draw(canvas)
    value = item['pending_input'] or (item['value'] or '')
    status = '已标读数' if item['status'] == 'labeled' else (
        '不可读' if item['status'] == 'unreadable' else '待标注')
    lines = ['第%d/%d张  状态：%s  人工真值：[%s]' %
             (index+1, total, status, value or '待输入'),
             message,
             '左键拖框圈住完整数字屏幕，输入当张可见读数后按回车',
             'N下一张  P上一张  U重框  X不可读  Q保存退出']
    draw.rectangle((0, 0, width, HEADER_HEIGHT), fill=(38, 38, 38))
    for row, line in enumerate(lines):
        size = 22 if row == 0 else 18
        while size > 10 and text_font(size).getsize(line)[0] > width-16:
            size -= 1
        draw.text((8, 4 + row*30), line, font=text_font(size),
                  fill=(255, 235, 120) if row == 0 else 'white')
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR), layout


def screen_dimensions():
    try:
        import ctypes
        x11 = ctypes.CDLL('libX11.so.6')
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XOpenDisplay.restype = ctypes.c_void_p
        display = x11.XOpenDisplay(None)
        if display:
            try:
                x11.XDefaultScreen.argtypes = [ctypes.c_void_p]
                x11.XDefaultScreen.restype = ctypes.c_int
                screen = x11.XDefaultScreen(display)
                for name in ('XDisplayWidth', 'XDisplayHeight'):
                    fn = getattr(x11, name)
                    fn.argtypes = [ctypes.c_void_p, ctypes.c_int]
                    fn.restype = ctypes.c_int
                return x11.XDisplayWidth(display, screen), x11.XDisplayHeight(display, screen)
            finally:
                x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
                x11.XCloseDisplay(display)
    except (OSError, AttributeError):
        pass
    return 1024, 768


def run_ui(labels, zoom):
    if not os.environ.get('DISPLAY'):
        raise ValueError('请在小车图形桌面的终端运行标注工具')
    index = next((i for i in range(len(labels.files)) if not labels.entry(i)['reviewed']), 0)
    state = {'index': index, 'message': '拖框圈完整屏幕，再输入此图当时显示的读数。',
             'drag_start': None, 'drag_end': None, 'layout': None}
    screen = screen_dimensions()
    window = 'Digital meter labels - drag ROI, type reading, ENTER'

    def save_view():
        i = state['index']
        labels.save()
        frame = labels.frame(i)
        item = labels.entry(i)
        if item['bbox_px']:
            x1, y1, x2, y2 = item['bbox_px']
            cv2.rectangle(frame, (x1, y1), (max(x1, x2-1), max(y1, y2-1)), (0, 220, 255), 2)
        if item['value']:
            cv2.putText(frame, 'Human: ' + item['value'], (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 220, 255), 2)
        output = labels.directory / 'annotated' / (labels.files[i].name + '.png')
        ok, encoded = cv2.imencode('.png', frame)
        if not ok:
            raise RuntimeError('标注图编码失败')
        with output.open('wb') as stream:
            stream.write(encoded.tobytes())

    def mouse(event, x, y, flags, userdata):
        point = original_point(state['layout'], x, y) if state['layout'] else None
        if event == cv2.EVENT_LBUTTONDOWN and point:
            state['drag_start'] = (int(round(point[0])), int(round(point[1])))
            state['drag_end'] = state['drag_start']
        elif event == cv2.EVENT_MOUSEMOVE and state['drag_start'] and point:
            state['drag_end'] = (int(round(point[0])), int(round(point[1])))
        elif event == cv2.EVENT_LBUTTONUP and state['drag_start']:
            if point:
                state['drag_end'] = (int(round(point[0])), int(round(point[1])))
            try:
                if state['drag_end']:
                    labels.set_bbox(state['index'], *(state['drag_start'] + state['drag_end']))
                    save_view()
                    state['message'] = '已框选。输入本张照片当时显示的完整读数，再按回车。'
            except (ValueError, RuntimeError) as exc:
                state['message'] = str(exc)
            state['drag_start'] = state['drag_end'] = None

    print('拖框圈住完整数字屏幕，输入该照片当时可见的真实读数，回车确认。')
    print('X标该图不可读；U重框；N/P切图；Q保存退出。不要按当前电表值回填旧照片。')
    print('标注目录：' + str(labels.directory))
    frame = labels.frame(index)
    layout = view_layout(frame.shape[1], frame.shape[0], zoom, screen)
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window, *layout['canvas_size'])
    cv2.moveWindow(window, 10, 10)
    cv2.setMouseCallback(window, mouse)
    labels.save()
    try:
        while True:
            i = state['index']
            frame = labels.frame(i)
            drag = (state['drag_start'], state['drag_end']) if state['drag_start'] and state['drag_end'] else None
            canvas, state['layout'] = render_view(frame, labels.entry(i), i, len(labels.files),
                                                  state['message'], zoom, screen, drag)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(30) & 0xff
            if key == 255:
                continue
            item = labels.entry(i)
            try:
                if key in (ord('q'), ord('Q'), 27):
                    break
                elif key in (ord('u'), ord('U')):
                    labels.reset(i)
                    save_view()
                    state['message'] = '已清除此图标注，请重新框选。'
                elif key in (ord('x'), ord('X')):
                    labels.unreadable(i)
                    save_view()
                    state['message'] = '已标记不可读，不会作为已知读数参与OCR统计。'
                elif key in (ord('n'), ord('N'), ord('p'), ord('P')):
                    forward = key in (ord('n'), ord('N'))
                    if forward and not item['reviewed']:
                        raise ValueError('先框屏幕并确认读数；无法读清时按X。')
                    state['index'] = min(len(labels.files)-1, i+1) if forward else max(0, i-1)
                    state['message'] = '请核对该图屏幕框和当时读数。'
                elif key in (10, 13):
                    labels.confirm(i, item['pending_input'])
                    save_view()
                    state['message'] = '已保存人工真值；按N下一张。'
                elif key in (8, 127):
                    item['pending_input'] = item['pending_input'][:-1]
                    labels.save()
                elif chr(key) in READING_CHARS:
                    item['pending_input'] += chr(key)
                    item['status'] = 'boxed' if item['bbox_px'] else 'unlabeled'
                    item['reviewed'] = False
                    item['value'] = None
                    labels.save()
            except (ValueError, RuntimeError) as exc:
                state['message'] = str(exc)
    finally:
        labels.save()
        cv2.destroyAllWindows()
    stats = labels.stats()
    print('已检查 %d/%d 张；已标读数 %d 张；不可读 %d 张。' %
          (stats['reviewed'], stats['total'], stats['labeled'], stats['unreadable']))
    print('标注：' + str(labels.path))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, default=DEFAULT_IMAGES,
                        help='原图目录或含images的场次目录')
    parser.add_argument('--output-root', type=Path, default=HERE/'electric_labels',
                        help='标注输出父目录，禁止写入原图目录')
    parser.add_argument('--zoom', type=float, default=1.1, help='显示放大倍数')
    parser.add_argument('--check', action='store_true', help='只检查标注进度，不开窗口')
    args = parser.parse_args(argv)
    if not math.isfinite(args.zoom) or not .5 <= args.zoom <= 3:
        parser.error('zoom必须在0.5～3之间')
    labels = ElectricLabels(args.images, args.output_root)
    if args.check:
        labels.save()
        stats = labels.stats()
        print('已检查 %d/%d 张；已标读数 %d 张；不可读 %d 张。' %
              (stats['reviewed'], stats['total'], stats['labeled'], stats['unreadable']))
        print('标注：' + str(labels.path))
    else:
        run_ui(labels, args.zoom)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, OSError) as error:
        sys.exit('标注未完成：' + str(error))
