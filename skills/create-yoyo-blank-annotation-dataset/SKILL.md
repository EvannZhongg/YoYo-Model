---
name: create-yoyo-blank-annotation-dataset
description: 从悠悠球视频抽取去重的单帧，创建或追加 Workbench 人工标注队列。适用于按视频或按总量抽取分散的 v6 空白样本。
---

# 悠悠球单帧抽样

从仓库根目录运行。将示例中的视频路径和批次名换成任务指定的值。Workbench 在 `datasets/` 的直接子目录中发现数据集。

```powershell
$py = ".\.venv\Scripts\python.exe"
$tool = "skills/create-yoyo-blank-annotation-dataset/scripts/create_blank_dataset.py"
& $py $tool --videos videos/batch_a --dataset-name yoyo_frames --frames-per-video 12
```

- `--videos` 接受单个文件或递归目录。指定视频清单时改用 `--videos-list videos.txt`，每行一个路径，UTF-8 编码。
- 指定总量时用 `--total-frames 120` 替换 `--frames-per-video 12`。默认排除 `datasets/1Ayoyo_training` 和已有同类队列。可重复传 `--exclude-dataset` 增加参考集，用 `--exclude-frame-window` 排除邻帧。
- 追加前停止 Workbench 写入，确认目标由本技能创建。只对已有批次执行以下命令。

```powershell
& $py $tool --videos videos/batch_b --dataset-name yoyo_frames --frames-per-video 12 --append
```

检查 `ok=true`、新增量、总量和拒绝原因。追加时检查 `review_map_unchanged=true` 和保留的审核数。按[数据约定](references/data-contract.md)核对样本对和来源，再在 Workbench 单帧页打开批次。
