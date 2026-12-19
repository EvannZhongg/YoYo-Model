# 工作台控制与性能

工作台基于 Gradio HTML 组件，数据集编辑、连续帧编辑和 Temporal 编辑共享同一套 Canvas 交互。计分标注在浏览器维护当前编辑状态，保存时写入受管 JSON 文件。

## 性能路径

HTML 的同步服务回调通过 `workbench.server.threaded_server_functions` 在工作线程运行，使扫描、文件读写和预标注期间 ASGI 事件循环仍能处理请求。原有业务校验和原子存储函数由页面与 CLI 共同使用。

Temporal 打开数据集时复用已校验的分组元数据；分组文件检查仅解析一次标签根目录，随后逐帧执行原有路径和文件校验。

样本列表按 82px 固定行高渲染可见区域及缓冲行，通过事件委托处理点击。切换样本只更新可见行的选中样式。Canvas 使用 CSS 背景展示原图，几何层按动画帧合并绘制，仅在尺寸变化时调整画布像素尺寸；线段列表只在选中项或节点数量变化时更新。

Temporal 的图片与标注预取缓存各保留最多 5 项，重新安装组索引及预标注后清空。计分标注仅在会话管理器打开时随保存刷新会话列表。

以 1,186 项合成列表、模拟服务和 Chromium 无头浏览器对照修改前模板：

| 操作 | 修改前 | 当前 |
| --- | --- | --- |
| 初始样本行 DOM | 1,186 项 | 当前测试视口约 18 项，另有两个占位节点 |
| 连续切换 10 个样本 | 替换列表 10 次 | 保留列表节点 |
| 同一帧内请求重绘 100 次 | 绘制 100 次 | 绘制 1 次 |
| Temporal 缓存 | 随浏览增长 | 图片及标注各最多 5 项 |

这是浏览器渲染隔离验证，磁盘扫描、图片传输、模型运行时间需分别计入实际交互延迟。服务测试另外验证：长回调尚未结束时，`/config` 请求能完成。

## Agent CLI

在仓库根目录运行，使用当前工作台相同的虚拟环境：

```powershell
.\.venv\Scripts\python.exe -m cli.workbench actions
.\.venv\Scripts\python.exe -m cli.workbench call dataset.list
.\.venv\Scripts\python.exe -m cli.workbench call dataset.open --input tmp/open.json
```

`tmp/open.json`：

```json
{"dataset_path":"datasets/1Ayoyo_training"}
```

`actions` 返回每个操作的参数签名。`call` 将输入 JSON 对象作为关键字参数传给业务函数；`--input -` 从标准输入读取。成功时标准输出为 `{"ok":true,"result":...}`，退出码为 0；失败时标准错误输出为 `{"ok":false,"error":"..."}`，退出码为 1。

| 操作 | 用途 |
| --- | --- |
| `dataset.list/open/load/save/review` | 发现数据集、读取索引、读取/保存单张标注、记录复核状态 |
| `consecutive.list/open/load/save/review/range` | 连续组标注、向后传播和组范围选择 |
| `temporal.list/open/load/save/review/group-review` | Temporal 帧编辑、复核与组确认 |
| `score.list/load/save/delete` | 计分会话查询、恢复、保存与删除 |

保存样本的参数为 `dataset_path`、`sample_key`、`edit_json`。`edit_json` 是页面使用的编辑对象，含 `active_yoyo`、`backup_yoyos`、`string_visibility`、`string_polylines_pixel`、`string_review_status` 和 `reviewer`。`edit_json` 必须显式提供主球、备用球数组、绳线可见性、像素折线数组和绳线审核状态。没有备用球或折线时传 `[]`。保存会执行相同的几何和标签校验、记录编辑来源，并使该样本原有复核状态失效。复核参数为 `dataset_path`、`sample_key`、`reviewer`、`confirmed`。

CLI 读写持久化业务状态，页面重新打开数据集或恢复会话后读取更新。编辑同一对象时先保存页面中的修改，再调用 CLI。训练、评估与视频追踪可直接使用 README 中已有的 `cli.training`、`cli.tracking` 命令。

本地 Agent 可以直接使用 CLI；进程内调用可复用 `workbench.control.call_operation`。需要远程接入或 MCP 时，同一组命名操作可作为工具适配边界。浏览器专属的播放位置、缩放和未保存草稿属于当前页面状态，需要通过页面交互控制。
