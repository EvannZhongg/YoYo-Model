# Temporal 抽帧数据约定

- `manifest.json` 使用 `yoyo_consecutive_annotation_dataset_v1`，每帧记录 `group_id`、`source_group`、视频 SHA-256、原始帧号、图像 SHA-256 及图像和标签相对路径。
- `sampling_manifest.json` 使用 `agent_video_sampling_v1`，记录采样参数、来源和组内偏移。去重键是视频 SHA-256 和原始帧号。训练集 v7 从 `canonical_label` 读取这两项，连续集直接读取清单记录。缺少来源信息时停止。
- `canonical/images` 与 `canonical/labels` 一一对应。标签使用 `agent_yoyo_string_annotation_v6`，主球可见性为 `uncertain`，球框为 `null`，备用球、像素折线、掩码和路径列表为空，绳线待审核。
- `consecutive_groups.json` 使用 `yoyo_consecutive_groups_v1`，每组的 `frames` 按帧号排列。`sample_key` 相对 `canonical/labels`。同一视频的多个组共享 `source_group`。
- `temporal_review.json` 使用 `yoyo_temporal_review_v1`。新组为 `unresolved`，初始列表包含整组。核验人员通过 `temporal.review` 确认单帧，再用 `temporal.group-review` 确认整组。工作台按顺序写入所有当前有效的已核验帧，至少 3 帧，允许跳帧。修改后重新核验并确认。
