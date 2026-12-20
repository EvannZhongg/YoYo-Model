# 方向识别

[项目首页](../README.md) · [数据集构建](../cli/dataset/README.md) · [训练与评估](../training_v3/README.md)

方向模型只读取悠悠球周围的图像裁剪区域（ROI）。三分类和四分类共享来源拆分与裁剪规则，分别生成独立的图片目录和 manifest。当前追踪默认使用三分类。

## 方向标签表

| 画面朝向 `presentation_orientation` | 动作方向 `trick_orientation` |
| --- | --- |
| `frontal` | `normal` |
| `edge_vertical` | `normal` |
| `edge_horizontal` | `horizontal` |
| `unknown` | `not_applicable` |

构建时核对两种标签的一致性。使用四分类权重追踪时，按[映射规则](../common/orientation.py)将同一动作方向的概率相加。

## 生成视图并训练

以下命令在仓库根目录运行。已有对应视图可直接执行训练命令。生成新视图时，默认从 `datasets/1Ayoyo_training` 读取主 manifest。

### 三分类 · `orientation_three`

```powershell
.\.venv\Scripts\python.exe -m cli.dataset.prepare_orientation_view --classes 3
.\.venv\Scripts\python.exe -m cli.training.train_orientation --view-manifest datasets/1Ayoyo_training/orientation_roi_three/manifest.json
```

### 四分类 · `orientation_four`

```powershell
.\.venv\Scripts\python.exe -m cli.dataset.prepare_orientation_view --classes 4
.\.venv\Scripts\python.exe -m cli.training.train_orientation --view-manifest datasets/1Ayoyo_training/orientation_roi_four/manifest.json
```

视图 manifest 记录裁剪范围、来源组和父 manifest 的 SHA-256，`input_dependencies.string_geometry` 为 `false`。训练前会再次核对父 manifest。构建视图时可用 `--include-backup-yoyos-train` 加入已审核的备用球，`--clear` 只重建所选类别的视图。

默认初始化权重为 `yolo11n-cls.pt`，运行目录为 `runs/v2v3/`。在[视频追踪](../video_tracking/README.md)中使用 `orientation.weights_path` 选择部署权重。
