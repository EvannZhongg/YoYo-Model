# 独立项目命令

使用 `agent_yoyo_string_annotation_v6`。在仓库根目录设置路径，按任务选用命令。新项目抽帧时用 `--separate-context` 将邻帧留作参考，`init` 从采样清单读取来源与图像哈希。

```powershell
$py = ".\.venv\Scripts\python.exe"
$scripts = "skills/yoyo-string-annotation/scripts"
$tool = "$scripts/annotation_pipeline.py"
& $py "$scripts/sample_video_frames.py" --videos INPUT --output PROJECT --frames-per-video 12 --neighbor-offsets=-2,-1,1,2 --separate-context
& $py $tool init --images PROJECT/images --output PROJECT
```

## 标注与复核

`apply` 提交完整可见几何。像素折线自动生成路径，路径用 `line_index` 引用对应折线。已知连接关系时可显式提供 `string_path`，端点只用 `yoyo` 或 `unknown`。遮挡间隙保留在可见折线之外。

```json
{
  "active_yoyo": {
    "visibility": "visible",
    "bbox_pixel": [300, 245, 340, 285],
    "trick_orientation": "normal",
    "presentation_orientation": "frontal",
    "bbox_review_status": "reviewed"
  },
  "backup_yoyos": [],
  "string_visibility": "partial",
  "string_polylines_pixel": [[[140, 60], [210, 105]], [[260, 180], [320, 245]]],
  "scene_label": "trick"
}
```

默认使用原图像素。若在放大裁剪图上取点，给候选附加 `"coordinate_frame": {"type":"crop_resized","origin":[500,180],"crop_size":[300,220],"render_size":[600,440]}`。局部修改可用 `apply-patch --label LABEL.json --patch PATCH.json --actor codex`，例如 `{"stroke_ops":[{"op":"move_point","stroke":0,"point":1,"value":[212,106]}]}`。

```powershell
& $py $tool apply --label LABEL.json --candidate CANDIDATE.json --actor codex
& $py $tool render --label LABEL.json --output tmp/review
```

对照原图检查整条折线、遮挡、球框和朝向。新项目默认一次完整复核，决定绑定当前标注摘要。证据不足时用 `unresolved`，仅在实际核验通过后使用 `approve`。

```powershell
& $py $tool review --label LABEL.json --decision approve --reviewer codex
```

若已有标签的 `quality.min_model_approvals` 大于 1，按记录的数量要求复核，并由实际审核者分别用 `--role geometry-critic` 和 `--role semantic-critic` 记录几何与语义审核。

## 导出

需要交付独立数据时，检查审计结果和导出清单中的排除原因。导出到空目录，保留相对路径的图像、标签和叠图。

```powershell
& $py $tool audit --labels PROJECT/labels --output PROJECT/audit.json --strict
& $py $tool export --labels PROJECT/labels --output EXPORT
```
