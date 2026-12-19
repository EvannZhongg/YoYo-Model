---
name: merge-yoyo-temporal-dataset
description: 将 Workbench Temporal 批次中已确认的帧组汇入 datasets/1Ayoyo_temporal，校验逐帧审核版本、来源和图像哈希，保留原始帧序。
---

# 悠悠球 Temporal 合并

先暂停 Workbench 写入，确认源批次和目标目录相互独立。从仓库根目录运行，替换示例批次名。

```powershell
.\.venv\Scripts\python.exe skills/merge-yoyo-temporal-dataset/scripts/merge_temporal_dataset.py `
  --source datasets/yoyo_temporal_a `
  --target datasets/1Ayoyo_temporal `
  --review-map workbench_state/dataset_review_status.json
```

1. 按[数据约定](references/data-contract.md)核对组确认和逐帧审核。省略 `--review-map` 时读取源批次所在 `datasets/` 同级的 `workbench_state/dataset_review_status.json`。审核表必须存在。
2. 目标可以是新目录、空目录或已有合并集。发现过期审核、来源帧、图像哈希、组 ID 或路径冲突时，查清原因再操作。
3. 脚本在同级临时目录组装数据，替换目标并更新审核表。审核表发布失败时回滚目标。检查 `ok=true`、新增组数、帧数及合并后的总数，抽查目标帧的审核状态。
