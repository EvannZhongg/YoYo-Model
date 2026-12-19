---
name: rebuild-leakage-safe-dataset
description: 为 YoYo_model 增量重建或核查 v7 训练集。适用于引入已批准的 v6 标注、保护 Workbench 编辑及人工审核、冻结评估集、检查来源隔离和三分类与四分类的分布。
---

# 防泄漏训练集重建

从仓库根目录使用 `.venv`。先确定基线 `datasets/1Ayoyo_training/manifest.json`、已批准的新增标注以及评估协议。暂停 Workbench 写入，确认备份和审核快照路径都未被占用。备份须与训练集在同一卷，快照和报告放在训练集及备份目录之外。

## 保持评估集固定

显式用 `strict-eval` 冻结已有来源组和图像的拆分。新增来源及新增图像只能进入 `train`。以下命令在当前训练集上预检。需要扩充时，在构建命令的 `--source '{protected_canonical}'` 后追加 `--source annotations/batch_a`，换成实际的已批准导出目录。每个来源都应包含 `images/` 和 `labels/`。

```powershell
$py = ".\.venv\Scripts\python.exe"
$tool = "skills/rebuild-leakage-safe-dataset/scripts/rebuild_leakage_safe.py"
& $py $tool protected-run --mode strict-eval --dry-run `
  --manifest datasets/1Ayoyo_training/manifest.json `
  --backup-dir runs/experiments/rebuild/baseline `
  --review-map workbench_state/dataset_review_status.json `
  --review-snapshot-out runs/experiments/rebuild/reviews.json `
  --review-dataset-key 1Ayoyo_training `
  --report runs/experiments/rebuild/verify.json `
  -- $py -m cli.dataset.prepare_training --source '{protected_canonical}' `
  --freeze-splits-from '{baseline_manifest}' --output-dir datasets/1Ayoyo_training
```

预检检查标签路径、审核版本和构建命令。核对 `protected_label_count`、`review_entry_count` 及展开后的输入路径。实际重建时移除 `--dry-run`，保持其余参数一致。脚本将原集移至备份路径，从备份的 canonical 标签构建，逐图检查已有标注内容，并按图像 SHA-256 重新绑定人工审核。保留备份和审核快照，构建或校验失败时检查回滚结果。

## 允许扩充评估集

仅在明确更新评估协议时使用 `append-isolated`（脚本默认模式）。在独立目录用现有 canonical 和新增标注构建候选清单，再生成拆分计划。

```powershell
& $py $tool plan --baseline datasets/1Ayoyo_training/manifest.json `
  --candidate tmp/candidate/manifest.json --output runs/experiments/rebuild/plan.json
```

检查 `new_groups_by_split` 和 `label_balance.coverage_gaps`。计划保留已有组的拆分，按完整来源组分配新增样本。对工作台数据仍用 `protected-run`，指定 `--mode append-isolated --allow-command-without-baseline`，将构建器的 `--freeze-splits-from` 指向已验证的计划文件，保留 `{protected_canonical}`。若评估集扩充，按新协议重新评估基线和候选。

## 核验和物化

- 对已完成的重建，使用 `verify --baseline runs/experiments/rebuild/baseline/manifest.json --rebuilt datasets/1Ayoyo_training/manifest.json --mode strict-eval`，模式与实际重建保持一致。
- 确认退出码为 0、`ok=true`、来源组与图像无泄漏、旧图像和拆分完整，人工审核重绑数等于预检数。对照新增清单和构建器的排除记录，确认新增数据已进入预期拆分。
- v7 清单按 `yoyo_positive`、`yoyo_negative`、`yoyo_ignored` 区分检测状态。忽略样本仍计入绳线统计。核对 `trick_orientation` 三分类和 `presentation_orientation` 四分类分布。
- 重建通过后，分别物化 `orientation_roi_three` 和 `orientation_roi_four`。

```powershell
& $py -m cli.dataset.prepare_orientation_view --classes 3 --clear
& $py -m cli.dataset.prepare_orientation_view --classes 4 --clear
```
