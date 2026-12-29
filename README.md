# 2026 年智慧社区完赛代码

这是 **2026 年智慧社区机器人国赛的完赛代码工作区**。比赛已经结束。本目录保留比赛程序、当前模型、地图和路线，以及采集、标注、训练、调试和实车记录，供赛后复盘、维护与复跑使用。“完赛代码”不等于所有项目均已通过裁判验收；本机日志中的识别结果和上传应答也不等于正式得分。

原车环境为 N100 工控机、Ubuntu 18.04、ROS Melodic。需要 ROS 和 TF 的巡航、定位、教点使用 Python 2；视觉、训练、后台任务和裁判接口使用 Python 3。看代码和部分离线检查不需要启动 ROS 或连接机器人。

## 1. 从哪里开始

| 想了解什么 | 看哪里 |
| --- | --- |
| 项目进度、调试依据、建图和教点流程 | [唯一实施方案](other/00_可行方案_20261111.md)，先看第 1 节和第 6 节，再按需查第 4 节。赛前待办保留作历史，不代表比赛结束后还要执行。 |
| 比赛规则和评分口径 | [规则对照](other/01_competition_requirements.md)。文中的 PDF 路径指向原赛题资料，当前工作区未保留该 PDF。 |
| 实车轮次、赛后结果和清理记录 | [团队进度](other/TEAM_PROGRESS.md)。正式得分、名次以裁判记录为准。 |
| 比赛程序从哪里启动 | [`src/competition/run.sh`](src/competition/run.sh)，整轮入口是 `mission`。 |
| 修改代码前的约束 | [AGENTS.md](AGENTS.md)。本文只解释目录和代码，不替代唯一实施方案。 |

**第一次接手建议这样读：** 先用第 2 节找目录，再用第 3 节看一轮比赛如何从导航走到识别和汇总；对照一轮保存的记录把链路走一遍，最后才用第 4 节的命令检查自己这台机器。只想改一个识别任务，可以直接跳到第 3.3 节，不必先搭好制图或巡航环境。

## 2. 文件夹说明

目录按用途展开。日期、随机后缀和版本号组成的场次或模型目录较多，下面按共用结构说明，不把每一轮或每一版重复列一遍。`__pycache__/` 属于 Python 缓存，不是阅读源码的入口。

### 2.1 根目录

| 路径 | 内容和用途 |
| --- | --- |
| `src/competition/` | ROS 比赛包。包含底层启动、导航、任务编排、识别调度、裁判接口、路线、测试及比赛记录。修改正式程序从这里入手。 |
| `other/` | 方案、规则对照、进度、地图、相机检查和复用的底层配置。`maps/latest.json` 指向当前图；`debug_robot.launch` 等不是可随意清除的历史文件。 |
| `people_training/` | A/B 街区人偶标注、训练、导出和预览。`annotations/` 保存标签，`field_reviews/` 保存现场核查，`latest_people.json` 选择整轮默认模型。`latest_A.json` 是 A 区专项入口，不是整轮索引。 |
| `vision_training/` | 垃圾桶、楼名与火苗、街区车辆和停车区车辆的训练与独立预览。`models/`、`latest_*.json` 是模型和索引；`checks/` 包含评估结果，也含测试使用的真图；`legacy/` 是旧样例和 SDK。 |
| `plate_training/` | 车牌定位、校正、字形识别、多帧候选，以及单图和相机预览。`field_checks/` 保留实拍核查和回归资料。 |
| `meter_labeling/` | 电表屏幕标注、数字 OCR、温湿度指针表标注和读取。`electric_labels/`、`labels/` 是标注，`models/` 为模型，`checks/` 为测读结果。 |
| `tiny_thermal/` | D 楼热像仪接口、设备探测、楼层标定及离线测试。当前 worker 用的是 `tiny_thermal/src/` 内的 Python 包，包名为 `tiny1c_thermal`。 |
| `backups/` | 地图切换、路线与参数历史备份。`cruise_history_20261114.git` 是早期导航仓库快照，不是当前全部比赛代码的历史。 |
| `devel`、`src/CMakeLists.txt`、`src/car_bringup`、`src/leishen`、`src/wit` | 指向旧桌面工作区的软链接，不是本目录内复制的编译环境或驱动源码。换机或复制工作区后，需检查目标、ROS 依赖和设备权限；本次检查中这些链接的目标未解析，不能从离线通过推断原车启动正常。 |
| `src/robot_voice/`、`capture_keyboard.sh`、`codex_prompt_*.txt`、`codex_followup_*.txt` | 旧语音代码、辅助脚本和历史交接记录。当前整轮以 `run.sh mission` 为入口，不依赖交接文本执行。 |

### 2.2 比赛包 `src/competition/`

| 子目录 | 内容和用途 |
| --- | --- |
| `scripts/` | 导航、路线、相机、识别调度、裁判上传、结果查看与建图工具。 |
| `launch/` | `base.launch` 启动底盘、传感器和定位；`mapping.launch` 用于建图；`ekf.launch` 与 `localization.launch` 分别组织融合里程计和地图定位。比赛路径不使用旧 sample 导航或 `move_base`。 |
| `config/` | 灯箱和禁行牌配置、IMU 倍率、AMCL 雷达时间修正、热像与裁判接口设置。模板和参数随实车场地、相机安装及标定而定。 |
| `routes/` | 路线 YAML：起终点、途经点、停车点、观察方向和任务标签。`backup/` 保留改点前版本。`route_paths.py` 优先读 `current_routes.json`；没有该文件时用 `route_1_reteach_20261120_tasks.yaml` 和 `route_2_fused_20261123_tasks.yaml`。 |
| `datasets/` | 用于训练和核验的原始采集场次，按 `01_人偶数量` 至 `09_红绿灯` 分类；另有 `_联调/` 和早期兼容目录。先分清训练原图、人工标注和生成框图，不能按目录整删。 |
| `models/` | 早期模型、基础权重和参考模板。正式 worker 还会从各独立视觉目录读取模型，因此不能单凭目录名判断某份权重是否在用。 |
| `runs/` | 整轮识别记录：原图、识别框图、队列、时间线、后台日志、裁判通信和最终汇总。一次沿线运行不一定完整。 |
| `logs/` | `*_run.json` 实车导航记录：分段状态、选线、参数、时间、误差、停车原因及对应识别目录。定位或巡航故障先看这里。 |
| `test/`、`rviz/` | 离线回归用例、固定场景素材引用及 RViz 配置。部分用例还会读取 `datasets/`、`runs/` 或独立视觉目录中的照片。 |
| `exports/`、`sign_checks/` | 指示牌算法的旧导出包和验证记录，不是日常整轮启动入口。 |

比赛包里还有几组容易混淆的子目录：

| 路径（相对于 `src/competition/`） | 里面是什么，谁会使用 |
| --- | --- |
| `config/light_templates/` | 两处灯箱的参考 PNG，第二处按路线区分。灯色和灯箱识别会从这里加载外观模板，不是拍摄输出。 |
| `routes/backup/` | 重教、切换地图、同步观察点之前的 YAML 副本。用于回退或比对，默认入口不会从这个目录挑路线。 |
| `models/base/` | 通用基础权重，用于视觉训练或初始化，不等于某项比赛任务的默认模型。 |
| `models/sign/` | 禁行牌检测参考图及模型资料；实际使用的模板看 `config/sign.yaml`。 |
| `models/people/`、`models/trash/` | 早期独立人偶和垃圾检测权重。整轮的现用索引另见第 3.3 节，不要拿历史权重覆盖。 |
| `test/fixtures/` | 测试固定输入，如五点路线、任务停车路线、禁行牌照片和两处灯的原图。删去后可能导致开发测试失败。 |
| `exports/sign_replay_20261113/` | 早期禁行牌离线回放包，带脚本、参考图和预期输出；旁边的压缩包是旧交付件。 |
| `sign_checks/<场次>/` | 禁行牌单图或相机检查输出，与整轮的 `runs/<轮次>/` 不同。 |

### 2.3 按任务找采集和标注

本节路径均相对于 `src/competition/datasets/`。常规采集场次内的 `images/` 是保存的原图，`session.json` 记录任务、场景和采集信息；同一目录下有历史兼容格式时，以对应脚本的读取逻辑为准。这个目录是训练和核验的输入，不是正式轮次汇总。

| 子目录 | 里面有哪些分组，能做什么 |
| --- | --- |
| `01_人偶数量/` | `A街区/`、`B街区/` 各含 `第1部分/` 至 `第3部分/`；`现场纠错/` 留存误检、遮挡、漏检或需重标的帧。补标签后在 `people_training/annotations/` 组织成训练集。 |
| `02_指示牌/` | 采集场次和 `positive_…/` 正例组，用于验证禁行牌定位，尤其是不同距离和观察角度。 |
| `03_垃圾桶/` | `四桶全景/` 用于同时验证四桶定位、开盖与贴纸；`可回收物/`、`有害垃圾/`、`厨余垃圾/`、`其他垃圾/` 是按桶类别分组的采集。 |
| `04_楼宇火灾/` | `A楼/`、`B楼/`、`C楼/` 保存楼名和火苗照片；`现场纠错/` 保存难例，供核对名牌和火苗漏误检。 |
| `05_异常温度/` | `D楼可见光/` 用于对齐可见外观和楼层位置；`D楼热像/` 保存按任务归档的红外资料。新热像标定采样也见 `tiny_thermal/checks/`。 |
| `06_站房仪表/` | `仪表全景/` 用于检查整站房取景；`电表/`、`温度表/`、`湿度表/` 用于独立读数和标注。标签和训练工具在 `meter_labeling/`。 |
| `07_车辆车牌/` | `1号车位/`、`2号车位/`、`3号车位/` 分开存放，便于核对每个车位的入画、自动牌框和号码。 |
| `08_非机动车/` | `A街区/`、`B街区/` 用来检查街区违停；`停车区/` 用来检查正常、倒伏姿态和双视角去重。两类任务的训练目标不同。 |
| `09_红绿灯/` | `第1处/`、`第2处/` 分开归档灯色和取景，第二处还要核对不同路线的观察位置。 |
| `_联调/路线1视角/` | 按路线取景的联调照片，用于对照停车位置、车头方向和画面覆盖。 |
| `people_labels/`、`people_reviews/`、`trash_labels/` | 早期独立标注和人工复核产物，保留给旧工具、报告和训练历史查阅。 |
| `sign/`、`street_A/`、`trash/`、`route_1_view/` | 早期索引的兼容入口，部分子项是指向编号目录的链接，不应当作另一套独立原图。 |

### 2.4 一轮比赛记录怎么看

`src/competition/runs/<轮次>/` 中的子目录由任务流程生成，并非每轮都有全套文件：

| 子目录 | 里面是什么，什么时候看 |
| --- | --- |
| `raw/` | 相机原始画面和决策时取到的帧。要排查目标是否入画、相机是否对准时先看这里。 |
| `annotated/` | 主要判定图和任务结果图，可直观看到识别依据，也可能作为提交用图。 |
| `annotated_frames/` | 多帧推理的逐帧可视化。若单帧框图看起来正确但最终结果不同，用它对照投票和代表帧选择。 |
| `jobs/` | 巡航端提交的任务 JSON 及结束标记 `END`。任务里有标签、原帧路径和拍摄时机，用于排查漏排队或任务字段异常。 |

1. 在 `logs/*_run.json` 看 `ok`、`total_s`、`legs` 和 `recognition_dir`。导航跑完、停在中途和后台生成汇总是不同状态。
2. 用 `recognition_dir` 找到对应轮次，先把 `raw/` 和任务标签对应起来，再看框图和结果。
3. `events.jsonl` 看等待、拍摄、排队和识别时间线；`worker.log` 查后台报错；`results.json` 查单任务详情；`summary.txt` 和 `summary.json` 查最终汇总、缺项与用时。
4. `referee_log.jsonl` 只证明客户端请求和应答。收到 HTTP 200 不代表识别正确或得到评分。复盘时分别记录导航用时、后台汇总用时和裁判计时。

可以拿 `src/competition/runs/20261129_115400/` 当阅读例子：从 `summary.txt` 看到哪些任务出了结果，再回到 `events.jsonl`、`jobs/`、`raw/` 追单项。它是本机保存的整轮样本，不在这里认定为正式上场轮次。

### 2.5 人偶工程 `people_training/`

| 子目录 | 内容和用途 |
| --- | --- |
| `annotations/` | 按街区、观察点或合并批次保存标注。`A_part_…`、`B_part_…` 是分段数据；`AB_all_…` 等是联合训练清单。标签与原图路径应一起保留。 |
| `models/people/<训练版本>/` | `model.torchscript.pt` 是推理导出，`weights.pt` 用于续训，`model.json` 记录类别和阈值；部分版本留有 `training_replay/`、`replay_epoch_*`、`export_verification/` 的 JSON 报告。这些报告是离线验证记录，不是训练输入。 |
| `field_reviews/` | 现场样本、人工核查、计数清单，含车辆误当人偶和同人重复框等错例。用于回归，不应默认并入训练。 |
| `checkpoints/` | 整批工作状态的历史压缩备份和文件清单，不是 worker 读模型的路径。 |
| `trainer_history/` | 早期训练脚本快照，用于追溯旧模型怎么产生；改现有训练流程先看本目录顶层的 `train_a_joint.py` 等脚本。 |

### 2.6 通用视觉工程 `vision_training/`

| 子目录 | 内容和用途 |
| --- | --- |
| `annotations/` | 垃圾桶、楼宇、街区车辆和停车区车辆的标签与准备脚本。`street_vehicle_…`、`parking_new_vehicle_…`、`building_fire_…`、`trash_sorting_…` 等名称区分任务和采样批次。 |
| `models/` | 下表列的是模型族；同族下不同日期目录可能是现用版本、回退版本或未采用候选。看 `latest_*.json` 及其引用关系，而不是取日期最大的目录。 |
| `checks/` | 独立推理结果与离线测试素材。`building_fire*`、`building_random_characters_*` 核对楼名/火苗；`trash_*` 核对开盖/投放；`bike_*`、`street_*`、`parking_*` 核对车辆。另有 `task_worker/`、`traffic_lights/` 和仪表/红外检查记录。部分照片被测试直接引用。 |
| `name_candidates/` | 编号 JSON 是楼名读图方案候选，不是模型权重。`use_name_candidate.sh` 会改默认楼宇索引，阅读时不要随手执行。 |
| `legacy/` | 历史外部工程与设备资料：`sample_vision/`、`Oscar/`、`cv_kings_pkg/`、`cv_new_pkg/`、`vision_opencv/` 是旧视觉实现与样例；`camera_capture/`、`OrbbecSDK_ROS/`、`Tiny1c/` 和 `Tiny1c.rar` 是旧采集或设备资料；`EasyOCR/` 存旧 OCR 资源；`mission_reference/` 是旧任务参考。不是当前入口，仍可能有移植和回退价值。 |

| `models/` 下的模型族 | 对应功能 |
| --- | --- |
| `bike_presence/`、`bike_state/` | 前者识别街区非机动车是否违停；后者识别停车区车辆状态。当前是两套索引和任务，不能互换。 |
| `building_fire/` | 名牌和火苗检测模型。组合索引可为名牌和火苗指定不同版本。 |
| `building_name/`、`building_name_glyph/`、`building_name_ocr/` | 不同阶段的楼名读图方案。其中字形读图器还能引用 `building_characters/` 的字表和模板，后者不一定是闲置目录。 |
| `building_characters/` | 汉字识别字表、归一化后模板等；现用楼名 `v5` 引用此处的 `20261128_common_han_sc_v2`。 |
| `trash_closed/`、`trash_lids/` | 早期全关或开闭检测模型，用于独立对照，不等同于当前投放判断。 |
| `trash_sorting/`、`trash_sorting_reader/` | 前者定位桶和贴纸，后者读取桶类、开闭和贴纸类别。现用检测模型通过 `sorting_reader.json` 引用读图器。 |
| `electric_screen/` | 数显电表的屏幕定位模型，供仪表 OCR 使用，不因目录在 `vision_training/` 就与电表无关。 |

### 2.7 车牌工程 `plate_training/`

| 子目录 | 内容和用途 |
| --- | --- |
| `models/plate_reader/` | 整牌字形模型，含黑底和蓝底两套。正式 `plate_candidate.py` 直接指定加载路径。 |
| `models/province_plate/` | 对整牌首位省份字形训练的模型，用于旧混合链路和专项诊断。 |
| `models/province_synth/`、`models/alnum_synth/` | 合成数据训练的省份字、英数字单字形模型，便于比较分字识别，不是正式整牌入口。 |
| `checks/` | 独立相机和单图回放产物，通常包括照片、牌框或字符框图、置信度和 JSON 候选。 |
| `field_checks/` | 人工真值核查、自动找牌、蓝牌、几何修正等专项回归资料；其中也有测试引用的基线文件。 |

### 2.8 站房仪表 `meter_labeling/`

| 子目录 | 内容和用途 |
| --- | --- |
| `detection_labels/` | 数字电表屏幕框的训练、评估和合并清单，用于先找到读数区域。 |
| `electric_labels/<场次>/` | 电表屏幕、数字读数等标注，用于 OCR 训练或对照。 |
| `labels/<场次>/` | 温湿度指针表的人工标针和读数标注，保留当时原图对应关系。 |
| `models/electric_ocr/` | 数字分类模型和评估信息，由 `latest_electric_ocr.json` 指向选定版本。 |
| `models/<旧指针版本>/` | 早期配准和针线读取器的模型/报告，和当前 worker 的指针几何配置不是同一个入口。 |
| `stop_dial_samples/large/`、`stop_dial_samples/small/` | 分别存大温度盘和小湿度盘变动的参考读数图，旁边有对齐参考帧。用于检查针角到刻度的映射。 |
| `synthetic/` | 合成指针姿态和相应标签，主要做配准、角度拟合或回归，不能当作独立实拍样本。 |
| `checks/` | `electric_screen/` 查找屏幕框；`electric_ocr/` 查数字结果；其它场次保存指针/整站房回放。与采集原图和人工标注区分。 |

### 2.9 D 楼热像 `tiny_thermal/`

| 子目录 | 内容和用途 |
| --- | --- |
| `src/tiny1c_thermal/` | `device.py` 核对设备，`camera.py` 获取并解码热像帧，`detector.py` 做检测和配置读取，`building_floors.py` 把高温位置对应到楼层。 |
| `config/` | `camera.yaml` 是探测出的设备格式参数，`building_d.yaml` 是 D 楼相关配置，`floor_rows.json`/`floor_model.json` 保存两种楼层定位方式；`*_before_*` 是历史标定。 |
| `scripts/` | `fit_rows`、`fit_floors` 从标注采样拟合楼层；`label_building`、`thermal_live`、`thermal_check` 用于标定、预览或检查；`thermal_node` 是独立 ROS 入口。 |
| `launch/` | 热像节点的独立启动描述。整轮 worker 通过 Python 子进程读热像，不需要额外启动一份抢占同一相机的预览节点。 |
| `checks/<场次>/` | 热像矩阵 `.npy`、可视化 `.png` 和有标注时的 `truth.json`，用于离线校验温度分布与楼层。 |
| `tests/` | 相机解码、配置和楼层识别的离线单元测试。 |

### 2.10 方案、地图、备份与驱动链接

| 路径 | 内容和用途 |
| --- | --- |
| `other/maps/community_…/` | 每套地图通常包含 `map.pgm` 栅格图、`map.yaml` 的分辨率与原点、保存记录等。`other/maps/latest.json` 是当前选择，不因为某张图历史更早就能直接与新路点互换。 |
| `other/camera_checks/<场次>/`、`other/camera_checks/legacy_logs/` | 相机画面检查数据、设备日志及旧测试过程，用于追查相机编号、取景或采集问题。 |
| `other/routes/` | 早期 CSV 路线、分段 JSON 和 `recovery_…/` 恢复备份。当前比赛使用 `src/competition/routes/` 的 YAML。 |
| `other/shibieguize/` | 比赛识别物料参考图，如垃圾分类示例；不是模型索引。 |
| `backups/cruise_history_20261114.git/` | 早期导航 Git 备份，内部的 `objects/`、`refs/` 等是仓库数据，不是运行时加载的源码。旁边的 `before_map_switch_*.tar.gz`、`before_remap_*.tar.gz` 和元数据用于地图片段、路线和历史状态恢复。 |
| `src/robot_voice/src/` | 早期 C++ 语音订阅代码；现用比赛播报流程入口在 `task_worker.py` 和巡航的灯光提示逻辑。 |
| `src/car_bringup`、`src/leishen`、`src/wit` | 链接到旧工作区的底盘、激光雷达、IMU 包。原车才能确认这些驱动及设备权限，离线阅读不跟进链接去改旧工程。 |

## 3. 代码说明

### 3.1 整轮调用链

```text
run.sh base
  └─ launch/base.launch → 底盘 / 雷达 / IMU → EKF / AMCL / RViz

run.sh mission
  └─ route_paths.py 选路线 → omni_run.py（Python 2）
       ├─ cruise_tasks.py 编排分段、停点和观察动作
       ├─ omni_core.py 控制直行、停车、转向 → omni_ros.py 连接 ROS
       └─ task_recognition.py 取帧、停点任务、等灯和禁行牌判断
            └─ mission_io.py 写原图和任务 JSON → task_worker.py（Python 3）
                 ├─ 独立视觉、仪表、红外模块推理
                 └─ 结果图、播报、裁判上传和最终汇总
```

两个进程通过轮次目录交换任务，不在导航控制循环里直接加载视觉模型。`task_recognition.py` 发出任务，普通识别可由后台处理；等灯和选线需要巡航端及时得到结果。轮次结束后巡航端写 `jobs/END`，后台收尾生成汇总。

### 3.2 导航和任务调度

| 源码 | 职责 |
| --- | --- |
| `omni_core.py` | 导航算法本体：读取路线、分段、前进/倒车跟踪、限速、横向误差纠偏、停止和原地转向复核。正常走法不用横移；`DriveParams` 不凭猜测调整。 |
| `omni_ros.py` | ROS 适配，获取定位、里程计与激光，发布 `/cmd_vel`。启动控制时检查是否有键盘或旧导航同时发布速度。 |
| `omni_run.py`、`cruise_tasks.py` | 前者组织整轮、完成分段和选线、保存导航日志；后者把路点变成停靠、转向观察、等待、复位等动作。`--dry-run` 只解析、检查和打印，不连接 ROS。 |
| `mission_camera.py`、`task_recognition.py`、`mission_io.py` | 相机帧读取、停点取帧与任务调度、原子写入任务和轮次文件。只改拍摄时机或入队字段时，应先读巡航端与 worker 的接口。 |
| `mission_lights.py`、`mission_sign.py`、`sign_detector.py` | 本地灯色判断、等绿、禁行牌检测和路线分支。当前等灯逻辑是首个新鲜绿灯放行，约 13 秒未判绿也会按超时策略放行；超时不能记作识别到了绿灯。 |
| `task_worker.py`、`referee_client.py`、`result_view.py` | worker 加载当前模型、识别并汇总；裁判客户端负责发送文字和证据图并记应答；查看器读取轮次产物。别把上传成功或后台状态 `complete` 当作全项正确。 |
| `save_cruise_map.py`、`align_map.py`、`omni_teach.py`、`fix_point.py`、`view_teach.py` | 保存和对齐地图、整条路教点、单点修正及观察方向标定。调坐标前要先确认地图和两条路线的对应关系。 |

底层接口：`imu_scale.py` 按配置把 `/wit/imu` 转成 EKF 使用的 `/wit/imu_scaled`；`scan_delay.py` 仅为 AMCL 发布时间修正后的 `/scan_amcl`。导航避障仍读原 `/scan`，原始雷达话题没有被改写。

### 3.3 识别任务、模块和现用索引

| 任务 | 从哪里看代码 | 当前依赖怎么查 |
| --- | --- | --- |
| A/B 街区人偶 | `src/competition/scripts/people_local.py`、worker 的 `_people` | `people_training/latest_people.json`。街区人数和违停在末尾按识别点汇总；缺点时的小计不等于整街真值。 |
| 垃圾桶、开闭与分类 | `vision_training/predict.py`、`trash_sorting.py` | `latest_trash_sorting.json` 指向桶和贴纸的检测模型；该目录的 `sorting_reader.json` 再指向贴纸/分类读图器。检查依赖要沿这两层索引看。 |
| A/B/C 楼楼名和火苗 | `vision_training/predict.py`、`building_name.py`、`building_name_glyph.py`、`building_characters.py` | `latest_building_fire_reader.json` 组合名牌检测、楼名和火苗。楼名模型还会引用字形模板；不能把 `building_characters/` 当作无依赖的旧目录。 |
| D 楼温度异常 | worker 的 `_thermal`、`tiny_thermal/src/tiny1c_thermal/` | `src/competition/config/thermal.yaml` 与 `tiny_thermal/config/` 下的设备、楼层标定。没有对应设备和标定时，不把离线数据当作新现场温度。 |
| 电表、温度表、湿度表 | `meter_labeling/read_electric_ocr.py`、`dial_reader.py`、worker 的 `_meter` 和 `_dial_value` | 电表从 `latest_electric_ocr.json` 等索引读模型；指针表从 `dial_model.json` 等读取几何参考。保留用户指定保护的两个 worker 函数，未经授权不改、不回退。 |
| 三个车位车牌 | `plate_training/plate_candidate.py`、`plate_geometry.py`、worker 的 `_plate` | `plate_candidate.py` 指定黑底、蓝底模型，和独立测试共用候选规则。完整号优先，部分或低置信结果可作为候选；候选不是车牌真值。 |
| 街区违停、停车区非机动车 | `vision_training/predict.py`、`street_vehicles.py`、`parking_scene.py` | 街区使用 `latest_bike_presence.json`；停车区姿态使用 `latest_bike_state.json`，双观察点合并需要确认两视角重叠关系。无法确认时保留待确认，不直接把两个视角相加。 |

### 3.4 接手排查：先确定是哪一层的问题

| 现象或需求 | 先看哪里 | 不要先做什么 |
| --- | --- | --- |
| 车走错、前进中停住、不能进泊车位 | 导航 `*_run.json` 的异常段和原因，再核对 `map → 路线 YAML → cruise_tasks → omni_core`。只要改教点，先确认地图，别把旧点直接填进新图。 | 不先提高速度或放宽避障；不要通过改识别阈值修复导航。 |
| 某任务根本没拍到或画面没对准 | 先看 `events.jsonl` 有无该事件、`jobs/` 有无任务及 `raw/` 是否入画。再查观察偏角、停车点、相机编号和 `task_recognition.py`。 | 不先重训；原图没目标时，模型无法补回画外内容。 |
| 原图清楚却识别错或只出候选 | 先看逐帧框图、`results.json` 与对应任务的真实读图索引。把原帧拿给独立入口复现，再分辨是检测框、类别/读数阈值还是多帧汇总有误。 | 不拿训练集回放当作新场次的准确率，不把测试真值写成识别回填。 |
| 单任务结果有了，汇总、语音或裁判侧没看到 | 查 `worker.log`、`summary.json`、`referee_log.jsonl`；按问题分别看 `task_worker.py`、`referee_client.py` 或 `result_view.py`。 | 不重改导航去补上报；不要用真实裁判地址做随意测试。 |
| 要替换模型或重开训练 | 找第 3.3 节的现用索引，连同它引用的二级模型、模板和标定一起核对；保留原权重和独立测试照片，再选择是否切默认。 | 不覆盖当前目录，不用候选编号或模型文件日期猜实际部署。 |

## 4. 怎样验证和复跑

以下命令从工作区根目录执行。离线命令先跑，确认地图、路线、定位和设备后再考虑接车。

如果刚从别人机器复制工作区，先检查三个地方：`devel/setup.bash` 和驱动链接是不是可用，`other/maps/latest.json` 与 `src/competition/routes/current_routes.json`（若存在）是不是本机对应的图和路径，模型 JSON 中的绝对路径能不能找到实际文件。**读代码和跑纯离线测试**不需要你先重建原车环境；**复跑比赛**则必须把这些依赖连同设备权限、相机和热像标定一起核对。

### 4.1 不开相机、不动车

```bash
# 打印两条当前任务路线的点位、分段和分支；不连接 ROS 或裁判系统。
python2 -B src/competition/scripts/omni_run.py \
  "$(python3 -B src/competition/scripts/route_paths.py 1)" \
  --route-2 "$(python3 -B src/competition/scripts/route_paths.py 2)" \
  --task-stops --dry-run

# 列采集任务（不打开相机）和跑视觉专项测试。
bash src/competition/run.sh capture --list-tasks
python3 -B vision_training/test_predict.py

# 运行项目的导航离线检查入口。
bash src/competition/run.sh test
```

`run.sh test` 不用于实车验收，其中裁判通信测试需要能绑定本机端口。受限环境里可能在该项中止，应如实记录，不要写成全套通过。纯结构检查用上面的直调 `omni_run.py`；`run.sh mission` 外层还会加载 ROS 环境并做裁判通信自检，不用它当作无网络的路线检查。

用已有照片跑视觉模块可用 `bash vision_training/run.sh bike_state --image <图片路径>`；单图查车牌用 `bash plate_training/test_plate.sh --image <图片路径> --output <临时目录>`。这些是独立入口，不启动车辆，也不替代整轮回归。

### 4.2 需要原车环境的操作

- `base` 启动底层和定位；若地图索引没有可信自动起点，使用 `bash src/competition/run.sh base init_start:=false`，在 RViz 按真实起点和车头方向初始化，不能照抄旧坐标。本工作区的 `other/maps/latest.json` 目前 `start_pose_yaml` 为空。
- 车在地面，用 `keyboard` 手动回位。确认定位、路线和周围安全后，退出键盘、保证只有一个速度指令发布节点，再用 `mission` 运行整轮。纯巡航用 `cruise`，不要把它的日志当作完成识别。
- 相机节点先用 `bash src/competition/run.sh camera-check` 核对，不假定 RGB 始终是 `/dev/video0`；采集和识别预览不需要启动巡航。车上显示和相机被别的进程占用时先关闭旧预览。
- 实车运行方式、需要重建地图时的步骤和参数边界以[唯一实施方案](other/00_可行方案_20261111.md)第 4 节为准。不要抬车或架空跑导航。

## 5. 维护和清理边界

- **导航或定位问题先看日志。** 没有新的地面实车数据，不改 `DriveParams` 默认值、底层参数或标定。动路线前备份到 `src/competition/routes/backup/`，新图和旧路线不能不核对就混用。
- **保护原始记录。** 不删除、覆盖实车 `logs/` 和需归档的 `runs/`。有落盘的测试用 `COMPETITION_LOG_DIR`、`COMPETITION_RUN_DIR` 指向临时目录；复测产物和实车原件分开。
- **保留开发依赖。** 不按目录清空 `models/`、`checks/`、`datasets/`；当前模型可能依赖第二层模型、模板或标定，测试也可能把现场照片当固定样本。检查索引和代码引用后，再考虑未采用模型和生成物。
- **历史资料单独处理。** 已清理的训练框图和试验权重不影响当前入口，但不代表所有历史版本还可原样复现。旧 SDK、已有仓库快照和找不回原件的备份不要当作普通缓存处理。
- **文档各司其职。** 如何实施看唯一方案；实车数字、改动和赛后清理看[团队进度](other/TEAM_PROGRESS.md)。此 README 只做工作区入口和源码导航。
