---
name: extract-yoyo-temporal-dataset
description: 按总组数或每视频组数抽取多个不重叠的短连续片段，创建 Workbench Temporal 空白标注批次，供逐帧核验和整组确认。
---

# 悠悠球 Temporal 抽帧

从仓库根目录执行，替换视频路径和输出批次名。输出必须是 `datasets/` 下的新目录。

```powershell
$py = ".\.venv\Scripts\python.exe"
$tool = "skills/extract-yoyo-temporal-dataset/scripts/extract_temporal_groups.py"
& $py $tool --videos videos/batch_a --output datasets/yoyo_temporal_a --groups 40 --frames-per-group 5
```

- `--videos` 支持文件或递归目录。`--groups 40` 表示共 40 组，按视频顺序轮流分配。要求每个视频固定组数时，改用 `--groups-per-video 5`。
- 每组默认 5 帧，至少 3 帧。按时间均匀选取互不重叠的窗口，遇到参考帧冲突时搜索可用窗口。
- 默认排除 `datasets/1Ayoyo_training` 和 `datasets/1Ayoyo_consecutive` 的来源帧。显式传入 `--reference-dataset` 会替换整个默认列表。需要附加参考集时，重复传入两个默认路径和附加路径。

检查 `ok=true`、`group_count`、`sample_count` 及每组帧号。按[数据约定](references/data-contract.md)在 Workbench Temporal 页逐帧核验后确认整组。将已确认组汇总时使用 `merge-yoyo-temporal-dataset`。
