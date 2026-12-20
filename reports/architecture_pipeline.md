# 悠悠球识别与追踪 Pipeline

当前生产架构

```mermaid
flowchart TD
    A[视频帧] --> B[YOLO11s 悠悠球检测<br/>imgsz 1024]
    B --> C[ByteTrack ID 跟踪]

    C --> D{存在当前/最近悠悠球<br/>或已有绳线轨迹?}
    D -->|否| E[跳过语义前向]
    D -->|是| F[单 MobileNetV3-FPN<br/>960x544 checkpoint -> 1088x608 推理（1.125x） / threshold 0.92]
    F --> G[按骨架连通块大小提取中心线]
    G --> R{有球框和语义观测<br/>且折线数低于上限?}
    R -->|是| H[语义支持邻域内<br/>饱和色/亮脊 Hough]
    H --> I[沿线局部概率核验与组件并集]
    R -->|否| J

    I --> J{观测线段数少于上一帧轨迹?}
    J -->|否| K[保留当前几何]
    J -->|是| L[Lucas-Kanade 前后向光流<br/>补回次级绳段或短时延续]

    C --> M[仅悠悠球方形 ROI]
    M --> N[三分类方向模型<br/>5/25 FPS 自适应采样<br/>EMA 与切换滞回]
    A -. 显式开启 .-> O[RTMPose-m WholeBody<br/>仅审核元数据]

    C --> P[逐帧结果]
    K --> P
    L --> P
    N --> P
    O -.-> P
    P --> Q[tracked.mp4 / frames.jsonl / run.json]
```

FPN 融合 MobileNetV3 编码器的五个空间尺度，Workbench 与 CLI 统一读取 `config.yaml` 中的候选权重。

每个掩码组件内，解码器用最大优先队列选取像素最多的骨架连通块。等大时按最上方、最左侧的首像素排序。
两次广度优先遍历得到一条路径，移除整条路径后，只需在该连通块内重新寻找分支。
输出先为各组件保留一条主线，再轮流补充分支。默认每帧最多 32 条折线，每条最多 64 点。
