#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""独立仪表指针标注：只读照片，另存圆心/针尖/人工读数，不连接相机或ROS。"""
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
from label_paths import existing_annotations
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
DEFAULT_IMAGES = HERE.parent / ('src/competition/datasets/'
                      '06_站房仪表/湿度表/20261116_131312_nr1r23xe/images')
GAUGES = {'temperature': ('温度', -30., 50., '℃', (255, 110, 30)),
          'humidity': ('湿度', 0., 100., '%RH', (30, 160, 255))}
RESOLVED = ('labeled', 'pointer_only', 'unreadable')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, data):
    fd, temporary = tempfile.mkstemp(prefix='.labels_', suffix='.json', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, str(path))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def empty_gauge():
    return dict(status='unlabeled', center_px=None, tip_px=None,
                angle_deg_image_clockwise=None, value=None, pending_input='')


class Labels:
    def __init__(self, source, output_root):
        source = Path(source).resolve()
        if (source / 'images').is_dir():
            source = source / 'images'
        self.source = source
        self.files = sorted(p for p in source.iterdir()
                            if p.is_file() and p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.bmp'))
        if not self.files:
            raise ValueError('目录中没有图片：' + str(source))
        output_root = Path(output_root).resolve()
        if os.path.commonpath([str(source), str(output_root)]) == str(source):
            raise ValueError('标注输出必须另存，不能放进原图目录')
        suffix = hashlib.sha256(str(source).encode('utf-8')).hexdigest()[:10]
        name = source.parent.name if source.name == 'images' else source.name
        self.path = existing_annotations(output_root / (name + '_' + suffix) / 'annotations.json', source, name)
        self.directory = self.path.parent
        manifest = []
        for path in self.files:
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError('图片无法读取：' + str(path))
            manifest.append(dict(file=path.name, sha256=digest(path),
                                 width=frame.shape[1], height=frame.shape[0]))
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
            if self.data.get('source') != str(source) or self.data.get('manifest') != manifest:
                raise ValueError('原图目录、图片清单或内容已变化，拒绝覆盖已有标注')
        else:
            self.data = dict(schema_version=1, source=str(source), manifest=manifest,
                             value_source='human_per_image', images={})
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / 'annotated').mkdir(exist_ok=True)

    def entry(self, index):
        return self.data['images'].setdefault(self.files[index].name,
                    dict(reviewed=False, gauges={key: empty_gauge() for key in GAUGES}))

    def gauge(self, index, key):
        return self.entry(index)['gauges'][key]

    def refresh(self, index):
        item = self.entry(index)
        item['reviewed'] = all(g['status'] in RESOLVED for g in item['gauges'].values())

    def frame(self, index):
        path = self.files[index]
        if digest(path) != self.data['manifest'][index]['sha256']:
            raise ValueError('原图已变动，停止标注：' + str(path))
        return cv2.imread(str(path))

    def point(self, index, key, x, y):
        meta = self.data['manifest'][index]
        if not (math.isfinite(x) and math.isfinite(y) and
                0 <= x < meta['width'] and 0 <= y < meta['height']):
            raise ValueError('点击位置不在原图内')
        g = self.gauge(index, key)
        if g['center_px'] is None:
            g['center_px'] = [float(x), float(y)]
        elif g['tip_px'] is None:
            cx, cy = g['center_px']
            if math.hypot(x - cx, y - cy) < 4:
                raise ValueError('针尖离圆心太近，请点击长指针的尖端')
            g['tip_px'] = [float(x), float(y)]
            g['angle_deg_image_clockwise'] = math.degrees(math.atan2(y - cy, x - cx)) % 360
        else:
            raise ValueError('该表已点完；U撤销针尖，R清除此表后重画')
        g.update(status='partial', value=None, pending_input='')
        self.refresh(index)

    def confirm_value(self, index, key, value):
        g = self.gauge(index, key)
        if g['center_px'] is None or g['tip_px'] is None:
            raise ValueError('先依次点击圆心、针尖')
        value = float(value)
        name, low, high, unit, _ = GAUGES[key]
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError('%s必须在%g～%g%s之间' % (name, low, high, unit))
        g.update(status='labeled', value=value, unit=unit, pending_input='')
        self.refresh(index)

    def unknown(self, index, key):
        g = self.gauge(index, key)
        if g['center_px'] is None or g['tip_px'] is None:
            raise ValueError('先画指针；指针也看不清时按X')
        g.update(status='pointer_only', value=None, pending_input='')
        self.refresh(index)

    def unreadable(self, index, key):
        self.entry(index)['gauges'][key] = dict(empty_gauge(), status='unreadable')
        self.refresh(index)

    def undo(self, index, key, reset=False):
        g = self.gauge(index, key)
        if reset or g['tip_px'] is None:
            self.entry(index)['gauges'][key] = empty_gauge()
        else:
            g.update(tip_px=None, angle_deg_image_clockwise=None, status='partial',
                     value=None, pending_input='')
        self.refresh(index)

    def save(self):
        self.data['updated_at'] = datetime.datetime.now().isoformat()
        atomic_json(self.path, self.data)

    def stats(self):
        items = [self.data['images'].get(p.name, {}) for p in self.files]
        return dict(total=len(items), reviewed=sum(bool(p.get('reviewed')) for p in items),
                    numeric={key: sum(p.get('gauges', {}).get(key, {}).get('status') == 'labeled'
                                      for p in items) for key in GAUGES},
                    both_numeric=sum(all(p.get('gauges', {}).get(key, {}).get('status') == 'labeled'
                                         for key in GAUGES) for p in items))


FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
HEADER_HEIGHT = 156
_FONT_CACHE = {}


def text_font(size):
    if size not in _FONT_CACHE:
        _FONT_CACHE[size] = (ImageFont.truetype(FONT, size) if Path(FONT).exists()
                             else ImageFont.load_default())
    return _FONT_CACHE[size]


def screen_dimensions():
    """读取当前X11屏幕尺寸；连接不可用时用保守尺寸，不改桌面设置。"""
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


def input_hint(gauge):
    if gauge['center_px'] is None:
        return '先点击圆心，再点击长指针尖端。'
    if gauge['tip_px'] is None:
        return '现在点击长指针尖端。'
    if gauge['status'] in RESOLVED:
        return '此表已处理，切换另一表；两表完成后按N。'
    return '针线已保存：输入此图准确读数，按回车；不知道数值按?。'


def render_view(frame, item, index, total, active, message, zoom, screen):
    layout = view_layout(frame.shape[1], frame.shape[0], zoom, screen)
    width, height = layout['canvas_size']
    left, top, image_width, image_height = layout['image_rect']
    view = cv2.resize(overlay(frame, item), (image_width, image_height))
    canvas = Image.new('RGB', (width, height), (24, 24, 24))
    canvas.paste(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)), (left, top))
    draw = ImageDraw.Draw(canvas)
    g = item['gauges'][active]
    shown = g['pending_input']
    if not shown and g['value'] is not None:
        shown = '%g（已确认）' % g['value']
    lines = ['第%d/%d张  当前：%s  输入：[%s]' %
             (index+1, total, GAUGES[active][0], shown or '待输入'),
             message,
             'T温度 / H湿度：圆心→针尖→输入→回车',
             'N下一张  P上一张  U撤销  R清除此表',
             '?数值未知  X指针看不清  Q保存退出']
    draw.rectangle((0, 0, width, 35), fill=(57, 48, 15))
    for row, line in enumerate(lines):
        size = 23 if row == 0 else 19
        while size > 10 and text_font(size).getsize(line)[0] > width-16:
            size -= 1
        draw.text((8, 3 if row == 0 else 36+(row-1)*28), line,
                  font=text_font(size), fill=(255, 235, 120) if row == 0 else 'white')
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR), layout


def overlay(frame, item):
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    for row, (key, spec) in enumerate(GAUGES.items()):
        g = item['gauges'][key]
        name, _, _, unit, color = spec
        center, tip = g['center_px'], g['tip_px']
        if center is not None:
            x, y = center
            draw.ellipse((x-3, y-3, x+3, y+3), fill=color)
        if center is not None and tip is not None:
            draw.line([tuple(center), tuple(tip)], fill=color, width=2)
            draw.ellipse((tip[0]-3, tip[1]-3, tip[0]+3, tip[1]+3), outline=color, width=2)
        value = ('%g%s' % (g['value'], unit)) if g['value'] is not None else '未填写'
        label = '%s：%s（人工标注）' % (name, value)
        draw.rectangle((4, 3+row*27, 330, 29+row*27), fill=(20, 20, 20))
        draw.text((9, 3+row*27), label, font=text_font(19), fill=color)
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def print_stats(labels):
    s = labels.stats()
    print('已检查 %d/%d 张；两个表都有数值 %d/%d 张；温度数值 %d、湿度数值 %d。' %
          (s['reviewed'], s['total'], s['both_numeric'], s['total'],
           s['numeric']['temperature'], s['numeric']['humidity']))
    print('标注：' + str(labels.path))


def run_ui(labels, zoom):
    if not os.environ.get('DISPLAY'):
        raise ValueError('请在小车图形桌面的终端运行标注工具')
    index = next((i for i in range(len(labels.files)) if not labels.entry(i)['reviewed']), 0)
    active = 'temperature'
    message = input_hint(labels.gauge(index, active))
    window = 'Meter pointer labels - T/H select, N next, Q save and quit'
    state = {'index': index, 'active': active, 'message': message}
    frame = labels.frame(index)
    screen = screen_dimensions()
    layout = view_layout(frame.shape[1], frame.shape[0], zoom, screen)

    def save_view():
        i = state['index']
        labels.save()
        rendered = overlay(labels.frame(i), labels.entry(i))
        output = labels.directory / 'annotated' / (labels.files[i].name + '.png')
        ok, encoded = cv2.imencode('.png', rendered)
        if not ok:
            raise RuntimeError('标注图编码失败')
        with output.open('wb') as stream:
            stream.write(encoded.tobytes())

    def clicked(event, x, y, flags, userdata):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        point = original_point(layout, x, y)
        if point is None:
            return
        try:
            labels.point(state['index'], state['active'], point[0], point[1])
            save_view()
            g = labels.gauge(state['index'], state['active'])
            state['message'] = ('输入此张照片的准确读数，再按回车；不知道读数按 ?。'
                                if g['tip_px'] is not None else '现在点击长指针的尖端。')
        except (ValueError, RuntimeError) as exc:
            state['message'] = str(exc)

    print('T选温度，H选湿度；依次点击圆心、长指针尖端，键盘输入读数后回车。')
    print('?=仅标指针/数值未知，X=该表无法辨认；N下一张，P上一张，U撤销，R清除此表，Q保存退出。')
    print('每次点选/确认自动保存。旧照片读不准时不要填统一值，使用?或X。')
    print('标注目录：' + str(labels.directory))
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window, *layout['canvas_size'])
    cv2.moveWindow(window, 10, 10)
    cv2.setMouseCallback(window, clicked)
    labels.save()
    try:
        while True:
            i, key_name = state['index'], state['active']
            original = labels.frame(i)
            g = labels.gauge(i, key_name)
            canvas, layout = render_view(original, labels.entry(i), i, len(labels.files),
                                         key_name, state['message'], zoom, screen)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(30) & 0xff
            if key == 255:
                continue
            try:
                if key in (ord('q'), ord('Q'), 27):
                    break
                elif key in (ord('t'), ord('T'), ord('h'), ord('H')):
                    state['active'] = 'temperature' if key in (ord('t'), ord('T')) else 'humidity'
                    state['message'] = input_hint(labels.gauge(i, state['active']))
                elif key in (ord('u'), ord('U'), ord('r'), ord('R')):
                    labels.undo(i, key_name, reset=key in (ord('r'), ord('R')))
                    save_view()
                    state['message'] = '已撤销，重新点击。'
                elif key in (ord('x'), ord('X'), ord('?')):
                    if key == ord('?'):
                        labels.unknown(i, key_name)
                    else:
                        labels.unreadable(i, key_name)
                    save_view()
                    state['message'] = '已记录未知，不会作为已知数值训练或验收。'
                elif key in (ord('n'), ord('N'), ord('p'), ord('P')):
                    following = key in (ord('n'), ord('N'))
                    if following and not labels.entry(i)['reviewed']:
                        raise ValueError('两个表均需确认；看不准的表用?或X，不能猜读数。')
                    target = min(len(labels.files)-1, i+1) if following else max(0, i-1)
                    state.update(index=target, active='temperature', message='请标注这一张的两个表。')
                    if following and target == i:
                        state['message'] = '已到最后一张；Q保存退出。'
                elif key in (10, 13):
                    labels.confirm_value(i, key_name, g['pending_input'])
                    save_view()
                    state['active'] = 'humidity' if key_name == 'temperature' else 'temperature'
                    state['message'] = '该表已确认；完成另一表后按N。'
                elif key in (8, 127):
                    g['pending_input'] = g['pending_input'][:-1]
                    save_view()
                elif chr(key) in '0123456789.-':
                    if g['tip_px'] is None:
                        raise ValueError('先点击圆心与针尖，再输入读数')
                    if g['status'] in RESOLVED:
                        g.update(status='partial', value=None, pending_input='')
                        labels.refresh(i)
                    g['pending_input'] += chr(key)
                    save_view()
            except (ValueError, RuntimeError) as exc:
                state['message'] = str(exc)
    finally:
        save_view()
        cv2.destroyAllWindows()
    print_stats(labels)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', type=Path, default=DEFAULT_IMAGES, help='原图目录或含images的场次目录')
    parser.add_argument('--output-root', type=Path, default=HERE/'labels', help='标注输出父目录，禁止写入原图目录')
    parser.add_argument('--zoom', type=float, default=1.1, help='显示放大倍数，坐标仍保存为原图像素')
    parser.add_argument('--check', action='store_true', help='只检查标注进度，不开窗口')
    args = parser.parse_args(argv)
    if not math.isfinite(args.zoom) or not .5 <= args.zoom <= 3:
        parser.error('zoom必须在0.5～3之间')
    labels = Labels(args.images, args.output_root)
    if args.check:
        print_stats(labels)
    else:
        run_ui(labels, args.zoom)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, RuntimeError, OSError) as error:
        sys.exit('标注未完成：' + str(error))
