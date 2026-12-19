---
name: yoyo-string-annotation
description: 在 YoYo_model 中按原图标注、逐帧复核或修正悠悠球绳线中心线、球框和朝向。适用于 Workbench 的单帧及连续帧数据集，也可从视频建立并导出独立的 v6 标注项目。
---

# 悠悠球绳线标注

从仓库根目录使用 `.venv`。先确认用户要查看、修正还是导出，以及目标帧范围。已有数据集优先沿用同来源已核验帧的判定口径。

## 读图与判定

- 对照原图和叠图逐帧检查。可批量拼图，难例再放大局部并看相邻帧。邻帧可帮助判断运动方向和分支归属，落点以当前帧可见像素为准。
- 沿绳芯画折线，弯折处加点。检查回环两侧、折返点、指间短段和球旁分支。遮挡处断开，重合处只画可分辨的中心线，拖影取一条有依据的中心线。
- 绳线完整可见用 `visible`，只看清部分用 `partial`，确认不可见用 `not_visible` 并清空折线。无法判断用 `uncertain`，保留待复核状态。
- 分别检查使用球和备用球。可见或部分可见时用原图像素框 `[x1,y1,x2,y2]` 包住球体。不可见时清空框并记录 `occluded`、`out_of_frame` 或 `absent`。不确定时避免猜框。
- 结合出球动作判断玩法。常规玩法 `normal` 对应正面 `frontal` 或纵向侧面 `edge_vertical`，水平玩法 `horizontal` 对应 `edge_horizontal`，`not_applicable` 对应 `unknown`。单帧中绳线水平或球体拖影拉长都不足以改变玩法。

## 工作台数据集

1. 从 `manifest.json` 和工作台索引核对 `sample_key`、图像和 `frame_index`。连续组按 `consecutive_groups.json` 的帧顺序定位，区分用户给出的序号和原视频帧号。保留范围外标签、来源信息和数据清单。
2. 按数据集类型用 `dataset`、`consecutive` 或 `temporal` 的 `.load` 和 `.save`。批量处理可在同一 Python 进程调用 `workbench.control.call_operation`，参数见 [工作台控制说明](../../docs/workbench-control.md)。按帧保存实际改动，连续组保持 `propagate_remaining=false`。
3. 从当前标签构造完整 `edit_json`，保留未修改的 `active_yoyo`、`backup_yoyos`、`string_visibility`、`string_polylines_pixel` 和 `string_review_status`。裁剪或缩放视图的点先还原到原图。用 `reviewer="codex"` 记录编辑。核对通过的绳线用 `reviewed`，存疑用 `unresolved`。保存会使该帧的人工确认失效。折线改变、绳线设为 `not_visible` 或原标签处于 `needs_review` 时，工作台会重建像素路径并清空多边形掩码。路径中的 `line_index` 是 `string_polylines_pixel` 的零基索引。需要保留掩码时先核对这三个条件。
4. 回读改动，核对图像哈希、球框、折线和路径一致性，复查叠图。报告修改范围、存疑帧和人工确认状态。人工确认由核验人员单独操作。

需要坐标网格和局部细节时可运行以下命令，输出放在标签目录之外。

```powershell
.\.venv\Scripts\python.exe skills/yoyo-string-annotation/scripts/annotation_pipeline.py render --label LABEL.json --output tmp/review
```

## 独立标注项目

从视频抽帧、处理独立项目的 `images/` 和 `labels/` 或导出训练标注时，读取[独立项目命令](references/standalone.md)。
