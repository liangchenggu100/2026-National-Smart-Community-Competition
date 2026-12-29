# 智慧社区国赛

1. [00 方案](00_可行方案_20261111.md)：唯一有效的实施方案——当前进度、操作命令、下一步任务、分工。
2. [01 规则对照](01_competition_requirements.md)：规则原文整理，只记录规则本身。
3. [TEAM_PROGRESS](TEAM_PROGRESS.md)：每天的进度记录和整轮计分。
4. [工作区与代码说明](../README.md)：目录结构、比赛程序调用关系、模块职责和离线验证命令。
5. 建图、对齐与补点操作见 [00 方案](00_可行方案_20261111.md)第 4 节。

比赛程序在 `src/competition/`，入口是 `bash src/competition/run.sh`。给 AI 助手的规则见工作空间根目录 `AGENTS.md`。

本目录下的其他文件是早期阶段留下的工具和数据：
- `debug_robot.launch`、`debug_ekf.launch`、`debug_localization.launch`、`ekf_debug.yaml`、`maps/`、`test_base_keyboard.py`：被比赛程序沿用，**不要删除或修改**。
- `sample_*`、`robot_debug.sh` 的 sample-* 命令等 sample 导航相关文件：已废弃（见方案第 11 节）。
