# 视频追踪

[项目首页](../README.md) · [工作台审核](../workbench/README.md) · [生产权重与指标](../reports/training.md)

## 运行完整追踪

在仓库根目录运行，将 `videos/input.mp4` 换成实际视频路径。先核对 [config.yaml](../config.yaml) 中三个模型的 `weights_path`。

```powershell
.\.venv\Scripts\python.exe -m cli.tracking.track_video videos/input.mp4
```

| 配置区块 | 作用 | 命令行覆盖 |
| --- | --- | --- |
| `detection` | 悠悠球检测权重、置信度和输入尺寸 | `--weights`、`--conf`、`--imgsz` |
| `string_tracking` | 语义绳线权重和置信度下限 | `--string-weights`、`--string-conf` |
| `orientation` | 方向权重和分类输入尺寸 | `--orientation-weights`、`--orientation-imgsz` |
| `tracking` | 完整追踪的统一设备、输出目录和时序参数 | `--device`、`--output-dir` |

默认在 `tracked_videos/` 下生成运行目录。先查看标记视频和审核图，再用 `tracking_review_index.json` 定位问题帧。`frames.jsonl` 保存球体、绳线、方向、可选姿态和审核标记。`run.json` 记录输入、权重、参数与产物路径。

## 独立运行单个模型

各命令可单独指定 `--device` 和 `--output`。默认在输入视频旁写出 `.detection.jsonl`、`.string.jsonl` 或 `.orientation.jsonl`。同一视频的结果可按 `frame_index` 对齐，`timestamp_s` 用于定位时间。

```powershell
.\.venv\Scripts\python.exe -m cli.tracking.track_detection videos/input.mp4
.\.venv\Scripts\python.exe -m cli.tracking.track_string videos/input.mp4
.\.venv\Scripts\python.exe -m cli.tracking.track_orientation videos/input.mp4
```

## 绳线追踪参数

- 输入尺寸来自 checkpoint 的 `model_config`，推理缩放由 `tracking.string_inference_scale` 决定。语义阈值取 checkpoint 验证阈值和 `string_tracking.confidence` 的较大值，当前生产配置为 `0.92`。
- `tracking.string_max_components` 默认每帧保留最多 32 个组件，可用 `--string-max-components` 覆盖。颜色增强在 Hough 未检出直线时，尝试用骨架曲线补充弯曲绳段。
- 当前帧缺少绳线观测或线段数减少时，前后向一致光流可补回次级绳段。`tracking.string_max_propagation_frames` 限制纯光流延续帧数。

## 可选的人体与手部审核

`tracking.enable_pose` 默认关闭。需要姿态信息时，在项目虚拟环境安装依赖并下载 RTMPose-m WholeBody 和 YOLOX 人体检测器。ONNX 文件存放在 `models/rtmpose/`。

```powershell
.\.venv\Scripts\python.exe -m pip install -r training_v3/requirements-rtmpose.txt
.\.venv\Scripts\python.exe -m pip install rtmlib==0.0.16 --no-deps
.\.venv\Scripts\python.exe -m cli.models.download_rtmpose
.\.venv\Scripts\python.exe -m cli.tracking.track_video videos/input.mp4 --pose
```

也可以在工作台的 `Video Tracking` 页签勾选 RTMPose。
