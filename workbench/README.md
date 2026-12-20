# 工作台

[项目首页与启动方式](../README.md) · [Agent CLI 与控制边界](../docs/workbench-control.md)

启动后打开 <http://127.0.0.1:7866>。可通过环境变量 `APP_HOST` 和 `APP_PORT` 修改监听地址。

| 页签 | 用途 |
| --- | --- |
| 数据标注 | 编辑单张图片的球框、绳线和方向，完成人工核验 |
| 连续帧标注 | 按视频片段核验连续帧，选择范围并向后传播标注 |
| Temporal 组标注 | 逐帧复核并确认时序组 |
| Unified Training | 选择[训练任务和数据集](../training_v3/README.md)，训练或评估模型 |
| Score Annotation | 记录计分、发球和收球事件，标记场景和排除区间 |
| Video Tracking | [完整视频追踪与审核](../video_tracking/README.md) |

## 图像标注与核验

确认状态保存在 `workbench_state/dataset_review_status.json`。`yoyo_dataset_review_v3` 记录标签文件大小和纳秒修改时间，编辑后需要重新核验。人工确认表示核验者看过该标注，`uncertain` 也可确认，但检测和方向训练会排除这类样本。导出后按[数据集说明](../cli/dataset/README.md)构建训练数据。

## 计分标注

1. 在 `Score Annotation` 导入 `videos/` 下的源视频，选择组别并填写裁判。首次导入使用 PyAV 逐帧读取显示时间戳（PTS）。继续标注时可从会话管理直接恢复视频和时间轴。
2. 按空格播放或暂停，左右方向键按显示顺序逐帧移动。取当前帧使用画面所在帧，手填秒值和拖动边界吸附到最近的源帧。
3. 在正向、负向、重点扣分三条计分轨记录证据区间和锚点。锚点默认落在区间末帧，也可手动选择。另有发球/收球、场景和不可标记三条轨道。

每次修订原子写入 `annotations/score_annotations/`，`video.source_path` 指向源视频。会话管理支持修改组别和裁判、导出 JSON 或删除会话。计分数据独立存储，统一训练数据集会排除该目录。

### 源帧时间轴

[计分标注模块](score_annotation.py)使用 `yoyo_score_annotation_v3`。`video.timeline` 保存 `frame_count` 和时间基 `time_base = [分子, 分母]`。帧号从 0 开始，首帧对应 0 秒。

- 等间隔视频按 `PTS[i] = first_pts + i × step_pts` 还原时间戳。变间隔视频读取 `pts[i]`，数组末项为末帧结束边界。
- 第 i 帧的相对秒值为 `(PTS[i] − PTS[0]) × 分子 / 分母`。索引 `frame_count` 对应视频轨结束时间。
- 计分与发球/收球事件的 `timing` 记录 `evidence_start_frame_index`、`anchor_frame_index`、`evidence_end_frame_index` 和 `anchor_source`。起止帧均为有效帧，锚点可落在任一端。
- 场景和排除区间使用左闭右开范围 `[start_frame_index, end_frame_index)`，结束边界可取 `frame_count`。排除范围内的帧不参与训练。

## 从命令行查看工作台数据

在仓库根目录列出操作及参数，或查看可用数据集。

```powershell
.\.venv\Scripts\python.exe -m cli.workbench actions
.\.venv\Scripts\python.exe -m cli.workbench call dataset.list
```

日常模型索引只读取路径和参数等元数据。需要发布归档校验值时，运行 `.\.venv\Scripts\python.exe -m cli.models.model_registry --include-hashes`。
