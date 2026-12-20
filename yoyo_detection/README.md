# 悠悠球检测

[项目首页](../README.md) · [数据集构建](../cli/dataset/README.md) · [训练与评估](../training_v3/README.md)

## 训练

在仓库根目录运行。`--dataset-dir` 接收统一数据集根目录，训练器从 `manifest.json` 的 `tasks.detection.data` 定位检测配置。默认以 `models/yolo11n.pt` 初始化，缺少该文件时自动下载。

```powershell
.\.venv\Scripts\python.exe -m cli.training.train_detection --dataset-dir datasets/1Ayoyo_training
```

- 训练样本使用审核通过的可见或部分可见球框。已确认的 `not_visible` 可作为负例，`uncertain` 排除在检测监督之外。
- 如需加入备用球，在构建数据集时传入 `--include-backup-yoyos`。每个训练来源组选一张代表帧，加入已审核的备用球框。
- 默认运行目录为 `runs/detection/`。用 `--project-dir runs/experiments` 指定实验目录，用 `--run-tag` 区分同一数据集上的训练。显式初始化使用 `--initial-weights`。

## 查看结果

[静态评估](../training_v3/README.md)关注 Precision、Recall 和 mAP。连续回放还要检查掉检、中心偏差和恢复延迟。部署权重与推理参数见 [生产模型报告](../reports/training.md)，单独运行检测见 [视频追踪](../video_tracking/README.md)。
