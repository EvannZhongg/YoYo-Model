# 训练数据集

[项目首页](../../README.md) · [标注与审核](../../workbench/README.md) · [训练与评估](../../training_v3/README.md)

统一数据集位于 `datasets/1Ayoyo_training/`。已有 `manifest.json` 时，先检查需要的视图是否存在。检测和绳线视图随主数据集生成，方向视图可单独补建。

## 从审核标注构建

在仓库根目录运行。构建器默认扫描 `annotations/` 下含 `labels/` 的直接子目录，排除 `score_annotations/`。可重复传入 `--source` 指定标注目录，替代自动扫描。

```powershell
.\.venv\Scripts\python.exe -m cli.dataset.prepare_training
```

构建器筛选审核通过的标注，按图像 SHA-256 全局去重，再按来源视频组划分 `train`、`val`、`test`，同时平衡标签分布。默认验证集和测试集的目标比例各为 15%。

| 相对路径 | 用途 |
| --- | --- |
| `manifest.json` | 数据集身份、`records` 样本索引、来源组拆分及各任务计数 |
| `canonical/` | 统一原图和像素标注，供各任务构建视图与评估 |
| `detection/` | [悠悠球检测](../../yoyo_detection/README.md)的图片、标签与 `data.yaml` |
| `string_segmentation/` | [绳线分割](../../string_segmentation/README.md)的训练样本和独立 manifest |
| `orientation_roi_three/`、`orientation_roi_four/` | [方向识别](../../yoyo_orientation/README.md)的裁剪图和独立 manifest |

## 标注约定

`agent_yoyo_string_annotation_v6` 使用原图像素坐标。`source_image` 相对于含 `images/` 与 `labels/` 的标注根目录，审核和训练按相同的相对文件名定位图片，并用 `image_sha256` 确认身份。

- `active_yoyo` 记录当前球的可见性、`bbox_pixel`、方向和审核状态。`backup_yoyos` 中每个备用球沿用相同结构。空框写 `null`，空集合写 `[]`。
- `trick_orientation` 和 `presentation_orientation` 分别记录动作方向和画面朝向。两者的映射见[方向标签表](../../yoyo_orientation/README.md)。
- `string_visibility` 和 `string_review_status` 决定绳线监督。可见正例需要有效的 `string_polylines_pixel` 或掩码。
- `string_path.paths[].line_index` 从 0 开始引用折线。独立重建几何用 `points_pixel`，推断边只参与路径重建。

## 更新数据与保留拆分

修改标签后，在工作台重新核验并导出。已绑定模型权重的数据快照应保留原路径和哈希。可以在新目录构建下一版，沿用现有来源组拆分。

```powershell
.\.venv\Scripts\python.exe -m cli.dataset.prepare_training `
  --output-dir datasets/experiments/next `
  --freeze-splits-from datasets/1Ayoyo_training/manifest.json
```

**`--clear` 会删除目标目录并重建。** 目标已有 manifest 时，默认沿用原来源组拆分，新增来源仅进入 `train`。重建主目录后需要重新生成方向视图。只有在创建新评估协议时才使用 `--resplit`，并用新协议重新评估基线和候选。
