# Temporal 合并数据约定

源批次由 `extract-yoyo-temporal-dataset` 生成。`manifest.json`、`consecutive_groups.json` 和 `temporal_review.json` 的 `dataset_id` 必须与目录名一致。

- 仅处理 `status=confirmed` 的组。`selected_sample_keys` 和 `selected_frame_indices` 必须按来源顺序一一对应，至少 3 帧，允许跳帧。
- 每个键精确对应 `canonical/labels/<sample_key>`。核对组、清单、v6 标签和图像的对应关系。`yoyo_dataset_review_v3` 中的 `confirmed`、`label_size_bytes` 和 `label_mtime_ns` 必须匹配当前帧。
- 目标 `manifest.json` 使用 `yoyo_temporal_dataset_v1`。每个选中帧保留图像、标签和来源。`consecutive_groups.json` 只列选中帧，`sampling_manifest.json` 记录合并批次和来源清单哈希。
- 单帧审核绑定复制到目标数据集键。组确认记录 `temporal_review.json` 留在源批次。划分训练、验证和测试集时，同一 `source_group` 的所有组保持在同一拆分。
