import sys
import torch
from models.experimental import attempt_load
from utils.datasets import LoadStreams, LoadImages
from utils.general import check_img_size, non_max_suppression, scale_coords
from utils.torch_utils import select_device, time_synchronized

# 设置参数
weights = './runs/train/exp22/weights/best.pt'  # 权重文件路径
source = 'datasets/lights/test'  # 数据源，这里假设是名为'test'的文件夹
imgsz = 640  # 图片大小

# 选择设备并加载模型
device = select_device('')
model = attempt_load(weights, map_location=device)  # 加载模型
imgsz = check_img_size(imgsz, s=model.stride.max())  # 检查图片大小

# 加载数据集
dataset = LoadImages(source, img_size=imgsz)

# 获取模型信息
names = model.module.names if hasattr(model, 'module') else model.names

# 检测
for path, img, im0s, vid_cap in dataset:
    img = torch.from_numpy(img).to(device)
    img = img.float()  # uint8 to fp16/32
    img /= 255.0  # 归一化
    if img.ndimension() == 3:
        img = img.unsqueeze(0)

    # 推理
    pred = model(img, augment=False)[0]

    # 应用NMS
    pred = non_max_suppression(pred, 0.4, 0.5, classes=None, agnostic=False)

    # 处理检测结果
    for i, det in enumerate(pred):  # 检测到的每个图像
        p, s, im0 = path, '', im0s

        s += '%gx%g ' % img.shape[2:]  # 打印图片尺寸
        if len(det):
            # 打印检测结果
            for c in det[:, -1].unique():
                n = (det[:, -1] == c).sum()  # detections per class
                s += f'{n} {names[int(c)]}s, '  # 添加到字符串

            # 打印图片文件名
            print(f'Image: {path}')

            # 遍历检测到的每个对象
            for *xyxy, conf, cls in reversed(det):
                label = f'{names[int(cls)]} {conf:.2f}'
                print(f'Detection: {label}')

        # 打印汇总信息
        print(f'Done. ({s})')

# 打印结束信息
print('All images processed.')