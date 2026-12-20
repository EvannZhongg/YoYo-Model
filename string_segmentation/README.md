# 绳线分割

[项目首页](../README.md) · [数据集构建](../cli/dataset/README.md) · [训练与评估](../training_v3/README.md)

## 训练

在仓库根目录运行。训练器读取 `datasets/1Ayoyo_training/string_segmentation/manifest.json`，模型和训练默认值位于 [config.yaml](../config.yaml) 的 `semantic_string` 区块。

```powershell
.\.venv\Scripts\python.exe -m cli.training.train_string --dataset-dir datasets/1Ayoyo_training/string_segmentation
```

下例在当前数据上使用 MobileNetV3-FPN 的四轮微调参数。需要本地已有初始化权重及其父运行记录。训练输入为 960×544，验证放大 1.125 倍至 1088×608。再次运行时用新的 `--name` 保存结果。

```powershell
.\.venv\Scripts\python.exe -m cli.training.train_string `
  --dataset-dir datasets/1Ayoyo_training/string_segmentation `
  --initial-weights runs/experiments/semantic_retrain_manifest2689_e12_s20260830/weights/best.pt `
  --project runs/experiments --name string_1Ayoyo_training_960x544 `
  --epochs 4 --batch 2 --workers 0 --lr 0.00001 `
  --freeze-backbone-epochs 0 --backbone-lr-multiplier 0.20 `
  --seed 20261114 --device cuda --validation-inference-scale 1.125 `
  --validation-every 2 --threshold-values 0.40,0.55,0.70,0.80,0.87,0.92,0.9453,0.97,0.985,0.995
```

## 评估指标

训练选优与静态评估从 `canonical/labels` 读取原图人工折线。结果写入运行目录的 `<split>_semantic_metrics_v2.json`。

| 指标 | 计算方式 |
| --- | --- |
| Centerline F1@8 | 将预测掩码解码为折线，在预测与标注上每隔 2 个原图像素采样，汇总 8 像素容差内的命中点。漏检影响召回率，已审核无绳帧的误检影响精确率。 |
| Presence | 比较标注可见性和解码后是否存在线段。只有掩码的正例也参与此项统计。 |
| Pixel Dice | 衡量掩码重合度，辅助诊断线宽与缓冲规则的影响。 |

连续集验证使用[追踪回放](../training_v3/README.md)，覆盖颜色补线、光流传播和短时缺失恢复。

## 下载生产权重

使用 GitHub CLI 将发布文件下载到默认位置。权重 SHA-256、发布时绑定的数据 manifest 和评估结果见 [生产模型报告](../reports/training.md)。

```powershell
gh release download string-20261114 --repo EvannZhongg/YoYo-Model --pattern best.pt --dir runs/experiments/semantic_resolution_960x544_s20261114/weights
gh release download string-20261114 --repo EvannZhongg/YoYo-Model --pattern run_manifest.json --dir runs/experiments/semantic_resolution_960x544_s20261114
```
