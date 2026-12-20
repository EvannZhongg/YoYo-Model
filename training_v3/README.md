# 训练与评估

[项目首页](../README.md) · [准备数据](../cli/dataset/README.md) · [生产模型报告](../reports/training.md)

## 选择训练入口

在工作台的 `Unified Training` 中选择数据集根目录 `datasets/1Ayoyo_training`。命令行按下表传入对应路径，点击任务名查看完整命令。

| 工作台任务 | CLI 输入 | 默认运行目录 |
| --- | --- | --- |
| [detection](../yoyo_detection/README.md) | `--dataset-dir` 指向数据集根目录 | `runs/detection/` |
| [string_tracking](../string_segmentation/README.md) | `--dataset-dir` 指向 `string_segmentation/` | `runs/v2v3/` |
| [orientation_three](../yoyo_orientation/README.md) | `--view-manifest` 指向 `orientation_roi_three/manifest.json` | `runs/v2v3/` |
| [orientation_four](../yoyo_orientation/README.md) | `--view-manifest` 指向 `orientation_roi_four/manifest.json` | `runs/v2v3/` |

## 训练记录与来源校验

每次训练在运行目录生成 `run_manifest.json` 和权重。复评时保留该文件、对应数据 manifest 和 `weights/best.pt`。运行记录包含数据来源、初始化权重、随机种子、主要参数、指标和产物路径。

显式传入初始化权重时，检查父运行记录中的 SHA-256、训练来源和晋升资格。混合权重需要同时核对两个父运行。来源不明、哈希无法验证或训练来源与验证集、测试集重叠的运行仅供分析。

## 静态评估

在仓库根目录执行，将 `<run-dir>` 替换为含 `run_manifest.json` 的实际运行目录。默认使用 `test`，调参时选择 `val`。

```powershell
.\.venv\Scripts\python.exe -m cli.training.evaluate "<run-dir>" --device 0 --split val
.\.venv\Scripts\python.exe -m cli.training.evaluate "<run-dir>" --device 0 --split test
```

工作台与命令行共用[评估器](evaluate.py)。它根据运行记录选择任务，核对数据 manifest 和最佳权重的 SHA-256。终端显示有效样本数、关键指标、警告和文件路径。检测与方向结果写入运行目录的 `<split>_metrics.json`，绳线结果写入 `<split>_semantic_metrics_v2.json`。

## 连续集验证

用相同的输入尺寸、后处理、来源组和评估协议回放基线与候选。一起看汇总指标、最弱来源组、最长缺失段、恢复延迟和端到端 FPS。绳线以连续集 pooled Centerline F1@8 为主要指标，几何误差与掩码指标用于诊断。

- [完整追踪评估](../cli/tracking/evaluate_sequence.py)使用 v3 协议。球体与方向只统计有框审核依据且可判定的帧，绳线只统计已审核几何或明确负例。
- [独立方向评估](../cli/tracking/evaluate_orientation.py)使用 v2 协议。回放保留完整时间顺序，切换和恢复延迟只在连续有效帧内统计。跨协议比较前需在相同协议下复评。
