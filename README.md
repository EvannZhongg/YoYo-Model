# YoYo Model

从视频中检测悠悠球、提取绳线并识别方向。工作台支持图像与连续帧标注、计分事件标注、模型训练和逐帧追踪审核。

## 快速开始

在仓库根目录使用 PowerShell。已有项目环境可直接启动工作台。

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

打开 <http://127.0.0.1:7866>。运行追踪前，按 [配置文件](config.yaml) 中的 `detection`、`string_tracking`、`orientation` 准备权重，路径和校验值见 [生产模型报告](reports/training.md)。

## 按任务查阅

| 任务 | 文档 |
| --- | --- |
| 标注与审核 | [工作台、计分事件与源帧时间轴](workbench/README.md) · [Agent CLI](docs/workbench-control.md) |
| 准备训练数据 | [标注格式、来源隔离与数据集构建](cli/dataset/README.md) |
| 训练单个模型 | [悠悠球检测](yoyo_detection/README.md) · [绳线分割](string_segmentation/README.md) · [方向识别](yoyo_orientation/README.md) |
| 评估模型 | [训练记录、静态评估与连续集验证](training_v3/README.md) |
| 处理视频 | [完整追踪、独立推理与姿态审核](video_tracking/README.md) |

首次训练从 `datasets/1Ayoyo_training/` 开始。已有数据集可直接按任务选择训练视图。各模块的命令均从仓库根目录运行，给 CLI 命令追加 `--help` 可查看参数。

## 开发与验证

[架构与流程](reports/architecture_pipeline.md) · [训练经验](reports/training_insights.md) · [开发约定](AGENTS.md)

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```
