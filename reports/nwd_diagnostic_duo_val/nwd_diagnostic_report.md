# DUO NWD 定量诊断

本报告只使用现有 best.pt 在 DUO validation 上做前向和反向分析，不训练、不更新权重。
所有统计固定 seed=42、imgsz=640、batch=16、rect validation、FP32、workers=0。
尺寸分组采用当前缩放/填充图像上的 COCO 边界：small < 32²，medium = 32²–96²，large ≥ 96²。
梯度余弦是每个 validation batch 的 CIoU 与 NWD 原始梯度方向比较；effective norm ratio 已乘 lambda=0.1，box gain 对两者会同时相乘，故不影响该比值。

- data: `D:\yolo-ce\duo.yaml`
- output: `D:\yolo-ce\nwd_diagnostic_duo_val`

## 训练/评估结果回顾

| checkpoint | mode | val best epoch | val mAP50-95 | test mAP50-95 |
|---|---:|---:|---:|---:|
| exp109_baseline | plain | 243 | 0.65734 | 0.6866 |
| exp178_snwd | scale | 229 | 0.65492 | 0.6780 |
| exp179_nwd | plain | 236 | 0.65174 | 0.6808 |

## 尺度分桶

| checkpoint | mode | size | positives | mean area | mean NWD | mean CIoU error | effective NWD/CIoU | scale weight |
|---|---|---|---:|---:|---:|---:|---:|---:|
| exp109_baseline | plain | small | 25603 | 575.7 | 0.1964 | 0.2054 | 0.0962 | 1.0000 |
| exp109_baseline | plain | medium | 38168 | 2874.8 | 0.1979 | 0.1012 | 0.1998 | 1.0000 |
| exp109_baseline | plain | large | 1967 | 14745.9 | 0.3766 | 0.1055 | 0.3885 | 1.0000 |
| exp178_snwd | scale | small | 25613 | 575.4 | 0.1876 | 0.1984 | 0.0510 | 0.5471 |
| exp178_snwd | scale | medium | 38159 | 2874.2 | 0.1974 | 0.1005 | 0.0209 | 0.1252 |
| exp178_snwd | scale | large | 1964 | 14761.3 | 0.3854 | 0.1086 | 0.0001 | 0.0003 |
| exp179_nwd | plain | small | 25613 | 575.6 | 0.1630 | 0.1765 | 0.0958 | 1.0000 |
| exp179_nwd | plain | medium | 38145 | 2873.8 | 0.1965 | 0.1000 | 0.2007 | 1.0000 |
| exp179_nwd | plain | large | 1960 | 14753.3 | 0.3762 | 0.1063 | 0.3821 | 1.0000 |

## 梯度方向与强度

| checkpoint | mode | parameter group | cosine mean | cosine P10/P50/P90 | effective NWD norm / CIoU norm | total norm / CIoU norm |
|---|---|---|---:|---:|---:|---:|
| exp109_baseline | plain | all | 0.8848 | 0.8447/0.8817/0.9348 | 0.1756 | 1.1584 |
| exp109_baseline | plain | shared_backbone_neck | 0.8915 | 0.8510/0.8911/0.9368 | 0.1765 | 1.1602 |
| exp109_baseline | plain | P3_regression_head | 0.8644 | 0.8257/0.8716/0.9030 | 0.1293 | 1.1139 |
| exp109_baseline | plain | P4_regression_head | 0.8493 | 0.7786/0.8651/0.9117 | 0.2331 | 1.2045 |
| exp109_baseline | plain | P5_regression_head | 0.0000 | 0.0000/0.0000/0.0000 | 0.0000 | 0.0000 |
| exp178_snwd | scale | all | 0.7731 | 0.6757/0.7772/0.8589 | 0.0319 | 1.0251 |
| exp178_snwd | scale | shared_backbone_neck | 0.7788 | 0.6811/0.7805/0.8602 | 0.0320 | 1.0253 |
| exp178_snwd | scale | P3_regression_head | 0.8271 | 0.7620/0.8189/0.8931 | 0.0363 | 1.0303 |
| exp178_snwd | scale | P4_regression_head | 0.4841 | 0.3446/0.4801/0.6599 | 0.0060 | 1.0028 |
| exp178_snwd | scale | P5_regression_head | 0.0000 | 0.0000/0.0000/0.0000 | 0.0000 | 0.0000 |
| exp179_nwd | plain | all | 0.8729 | 0.8247/0.8762/0.9268 | 0.1756 | 1.1565 |
| exp179_nwd | plain | shared_backbone_neck | 0.8791 | 0.8283/0.8801/0.9304 | 0.1775 | 1.1591 |
| exp179_nwd | plain | P3_regression_head | 0.8584 | 0.8104/0.8614/0.8913 | 0.1288 | 1.1127 |
| exp179_nwd | plain | P4_regression_head | 0.8105 | 0.7333/0.8185/0.8748 | 0.2080 | 1.1752 |
| exp179_nwd | plain | P5_regression_head | 0.0000 | 0.0000/0.0000/0.0000 | 0.0000 | 0.0000 |

## 判断

1. 如果 cosine 明显为负且 effective norm ratio 不接近 0，说明 NWD 在共享回归路径上与 CIoU 存在实际梯度冲突；它不是无害的正则项。
2. 如果 small 的 effective NWD/CIoU 明显高于 medium/large，说明当前 C 和 lambda 对小目标施加了更强的绝对误差约束；若各尺度接近，则 plain NWD 并没有形成小目标专门监督。
3. scale 模式的 scale weight 只有在目标面积对应的 s 接近 0.05 以下时才明显保留；如果 small 组权重仍偏低，说明当前 SNWD 阈值与 DUO 尺度分布不匹配。
4. 本报告只诊断现有 checkpoint 的局部梯度和正样本分布，不能单独证明重新训练时某个 lambda 一定更优；不据此自动启动训练。
