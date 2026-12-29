# 昨日指示牌图片复测包

包含 2026-11-12 同一场次的 20 张 640×480 PNG 原图、牌面模板和车上相同的 ORB 识别算法。可在 Windows/Linux 的普通 CPU 电脑运行，无需 ROS、GPU 或重新训练。

## 运行

完整解压 ZIP。推荐 Python 3.10 或 3.11（64 位）；Windows 安装 Python 时勾选添加到 PATH。打开解压后的文件夹，在文件夹空白处右键打开终端（或地址栏输入 `cmd`），运行：

```bat
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe recognize.py --show
```

如果安装的是 Python 3.10，首条换成 `py -3.10 -m venv .venv`。使用独立环境安装依赖，避免已有机器学习环境的 NumPy/OpenCV 版本冲突。

Linux（已安装 Python 3.10/3.11 及对应 venv 支持）：

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python recognize.py --show
```

`--show` 显示带识别框的图片，每张停留 600ms，Q/Esc 提前退出，最后一张保留到按任意键。终端逐张输出“路线1”或“未识别”。不需要图形窗口时去掉 `--show`，仍保存全部结果。

默认每张照片独立判断。要复现实时测试的“连续 3 张检出才显示路线1”门槛，加 `--sequence`：

```bat
.venv\Scripts\python.exe recognize.py --show --sequence
```

昨天这 20 张图均可检出牌，顺序回放时第 1、2 张显示“未识别”，第 3–20 张显示“路线1”。此模式只模拟按文件名顺序的连续计数，不验证相机采集时效、实际帧率或实车选路。

其他图片也可指定，必须是原始 640×480 BGR 可读照片；不会自动缩放以免改变算法条件。例：

```bat
.venv\Scripts\python.exe recognize.py "D:\my_photos" --show
.venv\Scripts\python.exe recognize.py "D:\my_photos\001.png"
```

## 结果

每次在 `results/` 新建一个场次文件夹，含 `annotated/` 框选图和 `results.json`。JSON 记录 Python/OpenCV/NumPy 版本、逐图状态、匹配数、内点数、识别框、单图输出及连续计数输出。测试完把该次结果文件夹压缩发回，便于两台电脑对照。

`present` 表示牌面与几何匹配通过；`absent` 表示有效画面中匹配不足；`unknown` 表示曝光/尺寸/特征或匹配不确定。后两者均显示“未识别”。图片回放不输出路线2，不连接相机，也不发送车辆指令。

`reference_expected.json` 是机器人当前 OpenCV 4.10.0 下的单图基准（20/20 检出），可比对图片哈希、状态、框和内点数。`manifest.json` 记录包内原图/模板哈希与源码来源；Windows 中文目录使用 OpenCV 内存解码，输入像素不变。

这 20 张均参与过模板开发检查，第一张还是模板源图，不能当作独立准确率；同停车位置的无牌照片和新光线/新摆法仍须另外验证。正式选路配置保持关闭。

## 常见问题

- 提示没有 `cv2`/`numpy`：确认使用上面的 `.venv` 内 Python 安装和运行。使用 `opencv-python`，不要换成 `opencv-python-headless` 后运行 `--show`。
- 图形窗口打不开（远程无桌面或显示库缺失）：去掉 `--show`，先用终端和框选图检查。
- 安装依赖失败：确认 Python 为 64 位 3.10/3.11，再查看 pip 报错；本包不自带 Python 或离线依赖安装包，首次安装需要可用的软件下载网络。
- 识别不同：把新生成的 `results.json` 和对应原图一起发回；先核对图像尺寸、哈希、OpenCV 版本，别先改阈值。
