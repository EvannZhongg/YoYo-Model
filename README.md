# YoYo Model

悠悠球检测、绳线分割、三分类方向识别和完整视频追踪项目。训练数据统一由一个 canonical 数据集管理。

## 命令行入口

所有命令行入口集中在 `cli/`，从项目根目录使用 `python -m` 调用，查看任一命令的参数说明：

```powershell
.\.venv\Scripts\python.exe -m cli.training.train --help
```

## 当前数据集

统一数据集目录：

```text
datasets/1Ayoyo_dataset/
  manifest.json
  canonical/
  detection/
  string_segmentation/
  orientation/
  orientation_roi/
```

`manifest.json` 是训练数据身份和来源隔离策略的唯一依据。训练和评估都会校验 manifest；不要在模型训练完成后重建或修改对应 manifest。

数据集由 `annotations/` 下所有包含 `labels/` 的直接子目录统一构建，自动排除 `score_annotations/`。构建过程只纳入质量审核通过的标注，按图像 SHA-256 全局去重，并按来源视频组隔离、按标签分布优化 `train/val/test` 拆分：

```powershell
.\.venv\Scripts\python.exe -m cli.dataset.prepare_training --clear
.\.venv\Scripts\python.exe -m cli.dataset.prepare_orientation_view --clear
```

对已有输出执行 `--clear` 时会默认冻结当前 manifest 的来源组拆分：旧来源保留原 `train/val/test`，新增来源只进入 `train`。只有在有意创建全新评估协议时才使用 `--resplit`；也可用 `--freeze-splits-from <manifest.json>` 明确指定拆分血缘。

当前标签包含：

- `active_yoyo`（当前使用悠悠球）的可见性、bbox、方向和审核字段
- `backup_yoyos`（备用悠悠球数组），每项与 `active_yoyo` 使用相同结构
- 绳线可见性和几何标注
- `trick_orientation` 三分类：`horizontal`、`normal`、`not_applicable`
- `presentation_orientation` 画面朝向：`frontal`、`edge_horizontal`、`edge_vertical`、`unknown`
- 人工审核状态和来源信息

RTMPose-m WholeBody 仅在视频追踪运行时使用，其 ONNX 模型只存放在项目内的 `models/rtmpose/`，不会写入 C 盘用户缓存。方向模型只读取悠悠球 ROI。

## 主训练流程

三类模型使用彼此独立的训练入口；数据集物化仍由 `training_v3` 负责：

```powershell
.\.venv\Scripts\python.exe -m cli.training.train `
  --dataset-dir datasets/1Ayoyo_dataset `
  --project-dir runs/detection `
  --epochs 100 `
  --device 0 `
  --auto-download
```

检测、绳线识别和方向模型分别使用：

```powershell
.\.venv\Scripts\python.exe -m cli.training.train_detection --dataset-dir datasets/1Ayoyo_dataset
.\.venv\Scripts\python.exe -m cli.training.train_string --dataset-dir datasets/1Ayoyo_dataset/string_segmentation
.\.venv\Scripts\python.exe -m cli.training.train_orientation --view-manifest datasets/1Ayoyo_dataset/orientation_roi/manifest.json
```

每条路径独立产生自己的 `run_manifest.json` 和 checkpoint，不再通过单一多任务命令生成 suite。

语义绳模型使用统一数据集的 `string_segmentation` view。当前生产权重由原
MobileNetV3-FPN 继续训练 4 轮，训练尺寸为 960×544，验证和推理尺寸为 1088×608。

```powershell
.\.venv\Scripts\python.exe -m cli.training.train_string `
  --dataset-dir datasets/1Ayoyo_dataset/string_segmentation `
  --initial-weights runs/experiments/semantic_retrain_manifest2689_e12_s20260830/weights/best.pt `
  --project runs/experiments --name semantic_resolution_960x544_s20261114 `
  --epochs 4 --batch 2 --workers 0 --lr 0.00001 `
  --freeze-backbone-epochs 0 --backbone-lr-multiplier 0.20 `
  --seed 20261114 --device cuda --validation-inference-scale 1.125 `
  --validation-every 2 --threshold-values 0.40,0.55,0.70,0.80,0.87,0.92,0.9453,0.97,0.985,0.995
```

发布权重可下载到默认位置。文件 SHA-256 见 [训练报告](reports/training.md)。

```powershell
gh release download string-20261114 --repo EvannZhongg/YoYo-Model --pattern best.pt --dir runs/experiments/semantic_resolution_960x544_s20261114/weights
gh release download string-20261114 --repo EvannZhongg/YoYo-Model --pattern run_manifest.json --dir runs/experiments/semantic_resolution_960x544_s20261114
```

ROI 方向模型使用（默认四分类画面朝向视图）：

```powershell
.\.venv\Scripts\python.exe -m cli.training.train_orientation `
  --view-manifest datasets/1Ayoyo_dataset/orientation_roi/manifest.json `
  --project-dir runs/v2v3 `
  --device 0
```

`prepare_orientation_view` 默认以 `presentation_orientation` 生成四分类训练视图；
追踪时将 `frontal/edge_vertical` 映射为 `normal`、`edge_horizontal` 映射为
`horizontal`、`unknown` 映射为 `not_applicable`，对外输出仍是
`trick_orientation` 三分类。三分类训练视图可直接调用
`training_v3.orientation_three.build_orientation_view`，四分类训练视图可调用
`training_v3.orientation_four.build_orientation_view`；两者共用 ROI 裁剪和
manifest 生成流程。当前默认部署权重本身是三分类模型。

Gradio 的训练页签按所选路径调用对应入口，评估器根据 run manifest 的 task 选择同一路径的 evaluator。

## 模型评估

只评估带 `run_manifest.json` 的独立训练运行：

```powershell
.\.venv\Scripts\python.exe -m cli.training.evaluate runs/v2v3/<run-name> --device 0
```

评估器会校验数据 manifest 和 best weights 的 SHA-256，然后在来源隔离的 test split 上运行。

绳线静态评估和训练选优从统一数据集的 `canonical/labels` 读取原图人工折线。预测掩码解码为折线后，两侧沿线每隔
2 个原图像素采样，汇总 8 像素容差下的命中点数计算 Centerline F1@8。漏检计入召回，
审核通过的无绳帧中检出的线段计入精度。只有掩码的正例纳入 Presence 和像素指标。
Presence 按标注可见性和解码后是否存在线段统计，Pixel Dice 用于掩码诊断。
静态结果写入 `<split>_semantic_metrics_v2.json`。连续集晋升仍使用独立的追踪回放。

当前已固化的训练版本、独立测试指标和权重哈希见 [`reports/training.md`](reports/training.md)。

## 完整视频追踪

```powershell
.\.venv\Scripts\python.exe -m cli.tracking.track_video path\to\input.mp4
```

也可以分别运行三条推理路径，输出按 `frame_index`/`timestamp_s` 对齐的 JSONL：

```powershell
.\.venv\Scripts\python.exe -m cli.tracking.track_detection path\to\input.mp4
.\.venv\Scripts\python.exe -m cli.tracking.track_string path\to\input.mp4
.\.venv\Scripts\python.exe -m cli.tracking.track_orientation path\to\input.mp4
```

默认追踪配置在 `config.yaml` 的 `tracking` 区块。RTMPose 不参与当前悠悠球检测、
绳线追踪或方向识别，因此 `tracking.enable_pose=false`，Workbench 中需要人体/手部
审核信息时可勾选 RTMPose，CLI 可传入 `--pose`。姿态推理只使用 RTMPose WholeBody
及其 YOLOX 人体检测器。每次运行输出：

完整追踪的统一设备取 `tracking.device`；独立的 `detection`、`string_tracking` 和
`orientation` CLI 仍可使用各自设备覆盖。语义绳线模型的输入尺寸从 checkpoint 的
`model_config` 读取，不在运行配置中重复声明。

`string_tracking.confidence` 是语义阈值下限。实际阈值取 checkpoint 验证阈值和该值
的较大者。当前默认实际阈值为 `0.92`。

- 完整追踪视频
- 逐帧 JSONL
- 视觉审核图和审核索引
- 输入路径、权重路径和参数的 `run.json`

逐帧结果保留球体、绳线、姿态、bad case 和 `trick_orientation`。
当前帧缺少绳线观测或观测线段数少于上一帧轨迹时，运行前后向一致光流。光流可补回次级绳段，
纯光流延续受 `tracking.string_max_propagation_frames` 限制。
每帧最多保留 `tracking.string_max_components` 个语义绳线组件（默认 `32`），可通过
CLI 的 `--string-max-components` 覆盖。
颜色增强在 Hough 无直线结果时额外尝试骨架曲线 ridge 路径，用于弯曲绳线候选。

追踪审核和模型索引只保留运行所需的路径及参数元数据；训练/评估阶段用于数据集隔离的
manifest 校验仍然启用。需要生成发布归档哈希时，可运行模型索引的
`--include-hashes` 选项显式开启，避免日常刷新重复读取大型 checkpoint。

## 操作台

```powershell
.\.venv\Scripts\python.exe app.py
```

默认地址：<http://127.0.0.1:7866>

Agent 可通过 JSON CLI 读取和修改工作台数据，操作清单与控制边界见 [工作台控制说明](docs/workbench-control.md)：

```powershell
.\.venv\Scripts\python.exe -m cli.workbench actions
.\.venv\Scripts\python.exe -m cli.workbench call dataset.list
```

操作台包含：

- 统一数据集训练与评估
- 悠悠球计分事件标注（五轨剪辑式时间轴，含三条计分轨、场景轨、不可标记轨，以及 Anchor、Evidence interval、自动续标与 JSON 元数据）
- 完整视频追踪和逐帧审核

数据集人工确认状态独立保存在 `workbench_state/dataset_review_status.json`。
人工确认只表示核验者看过并认可当前标注；`uncertain` 也可以核验完成，但仍不进入
悠悠球检测和方向训练监督。
当前 `yoyo_dataset_review_v3` 使用标签文件大小和纳秒修改时间使编辑后的确认失效。

计分标注每次修订都会原子写入 `annotations/score_annotations/`。每个 JSON 的 `video.source_path` 指向 `videos/` 下对应的受控源视频；`Score Annotation` 页签中的会话管理抽屉可直接加载视频并继续标注，也可修改组别/裁判、导出或删除会话。该目录属于独立的计分模型 pipeline，目前仅用于数据标注，不接入当前训练。

## 测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```
