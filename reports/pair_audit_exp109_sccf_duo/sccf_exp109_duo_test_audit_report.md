# exp109 vs SCCF：DUO test 配对错误审计

本报告仅做推理和错误诊断，没有修改模型、权重、标签或数据划分，也没有训练。
标准 AP 来自项目 `DetectionValidator`；逐图预测保存的是 NMS 后完整精度的输入空间和原图空间坐标。

## 1. 评估对象与严格配置

- 数据：`D:\yolo-ce\duo.yaml`，split=test；实际 test 图片 `778` 张，GT `7449` 个。
- test 路径：`D:\duo\DUO_811\images\test`；val 路径：`D:\duo\DUO_811\images\val`。
- 两个模型均使用 imgsz=640、batch=16、conf=0.001、NMS IoU=0.70、max_det=300、TTA 关闭、FP32、rect=True、workers=8、seed=42。
- 逐图配对使用相同 test 图片、同一批 GT、同一输入空间坐标；COCO small/medium/large 边界为 `<1024`、`[1024,9216)`、`>=9216` 像素面积。

| 模型 | 权重 | best epoch | 日志最佳 val mAP50-95 | 日志 val P | 日志 val R | 日志 val mAP50 | 日志 val box | 日志 val dfl |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| exp109 | `D:\yolo-ce\ultralytics\runs\detect\runs\train\baseline_exp_25-109\results.csv` | 243 | 0.65734 | 0.85126 | 0.77227 | 0.85852 | 0.69821 | 0.90366 |
| SCCF | `D:\yolo-ce\ultralytics\runs\detect\runs\train\baseline_exp_25-181\results.csv` | 288 | 0.65817 | 0.85019 | 0.78002 | 0.86066 | NA | 0.90389 |

SCCF 日志中的 `val/box_loss` 若为 NaN，报告保留 NaN，不用测试集结果反推训练日志。

## 2. 标准验证指标：test 与 best checkpoint 的 val

### test 整体

| 模型 | P | R | AP50 | AP75 | AP90 | AP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| exp109 | 0.861238695882421 | 0.777066460977229 | 0.866587510415566 | 0.768680175726647 | 0.438971539652104 | 0.686568026721157 |
| SCCF | 0.853808765436315 | 0.780242664083553 | 0.860486117068966 | 0.763645256825181 | 0.429343191168556 | 0.679832178392685 |

### 同一 best.pt 重新在 val 上用相同配置核算（用于定位验证集增益）

| 模型 | P | R | AP50 | AP75 | AP90 | AP50-95 |
|---|---:|---:|---:|---:|---:|---:|
| exp109 | 0.849757803020842 | 0.772971311747795 | 0.859082982317071 | 0.727675907579607 | 0.395799103177168 | 0.656897999578795 |
| SCCF | 0.856814792167306 | 0.777663396065316 | 0.860872230438767 | 0.741847340187968 | 0.387298507647379 | 0.659157971099052 |

AP 数值的完整浮点结果保存在 `predictions/{exp109,sccf}/{val,test}/metrics.json`、`metrics.csv` 和 `class_delta.csv`；Markdown 使用 15 位有效数字展示。

## 3. test 类别差值（SCCF − exp109）

百分点差值 = `(SCCF - exp109) * 100`；原始 AP 和差值同时保存于 `class_delta.csv`。

| 类别 | exp109 AP50 | SCCF AP50 | Δpp | exp109 AP75 | SCCF AP75 | Δpp | exp109 AP90 | SCCF AP90 | Δpp | exp109 AP50-95 | SCCF AP50-95 | Δpp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| holothurian | 0.86539573258592 | 0.861516449577843 | -0.387928300807716 | 0.749905575603089 | 0.749384552153929 | -0.0521023449159608 | 0.318317495360591 | 0.320555538657176 | 0.223804329658495 | 0.655648746853202 | 0.651464042535964 | -0.41847043172375 |
| echinus | 0.933175934645561 | 0.933240156596865 | 0.00642219513041775 | 0.811810088182541 | 0.814397747715406 | 0.258765953286533 | 0.629670381831061 | 0.626203980339772 | -0.346640149128896 | 0.765340380439595 | 0.762277676083613 | -0.306270435598188 |
| scallop | 0.721329892845409 | 0.698923700134356 | -2.24061927110522 | 0.625269734719362 | 0.600856526077563 | -2.4413208641799 | 0.316580153721418 | 0.275477328029333 | -4.11028256920843 | 0.551902585850174 | 0.533831721705762 | -1.80708641444125 |
| starfish | 0.946448481585376 | 0.948264161966801 | 0.181568038142443 | 0.887735304401595 | 0.889942201353825 | 0.220689695222931 | 0.491318127695345 | 0.495135917647942 | 0.381778995259613 | 0.773380393741657 | 0.771755273245402 | -0.162512049625518 |

### 验证集增益与 test 损失的类别定位

| split | 类别 | ΔAP50 pp | ΔAP75 pp | ΔAP90 pp | ΔAP50-95 pp |
|---|---|---:|---:|---:|---:|
| val | holothurian | 0.164974419076758 | 0.87289748236643 | -3.29830642399198 | 0.0311479186830166 |
| val | scallop | 1.19349879519447 | 5.2714531471579 | -0.112906639615215 | 1.51709301636056 |
| test | holothurian | -0.387928300807716 | -0.0521023449159608 | 0.223804329658495 | -0.41847043172375 |
| test | scallop | -2.24061927110522 | -2.4413208641799 | -4.11028256920843 | -1.80708641444125 |

验证集按类别 AP 差值也在 `class_delta.csv` 中；因此验证集增益和 test 损失可以分开查看，而不是用总体 mAP 推断。

## 4. 逐 GT 一对一配对

规则：预测按 NMS 输出顺序（置信度降序）参与匹配；对同类别、IoU 达到阈值的所有候选按 IoU 降序贪心匹配，每个预测和 GT 最多匹配一次。`correct` 只表示类别正确且达到该 IoU。

| IoU | 类别 | 两者正确 | exp109正确/SCCF失败 | SCCF正确/exp109失败 | 两者失败 | GT数 |
|---:|---|---:|---:|---:|---:|---:|
| 0.5 | all | 7143 | 59 | 64 | 183 | 7449 |
| 0.75 | all | 6240 | 158 | 178 | 873 | 7449 |

按类别的完整计数在 `pair_status.csv`；scallop 和 holothurian 的逐 GT 明细在 `pair_events_iou50.json`。

## 5. 未匹配预测错误类型

判定优先级：正确；若未匹配预测与已匹配 GT 的 IoU≥阈值则为 duplicate；否则同类 GT 的最高 IoU≥0.10 为 localization；否则任意类别 GT 的最高 IoU≥0.10 为 classification；其余才是 background。未匹配 GT 单独计为 missed。
这只是审计分类：未标注区域仍不能据此证明是真背景或漏标。

| 模型 | split | IoU | error type | count |
|---|---|---:|---|---:|
| exp109 | test | 0.5 | background | 28732 |
| exp109 | test | 0.5 | classification | 1172 |
| exp109 | test | 0.5 | correct | 7202 |
| exp109 | test | 0.5 | duplicate | 3477 |
| exp109 | test | 0.5 | localization | 3872 |
| exp109 | test | 0.75 | background | 28732 |
| exp109 | test | 0.75 | classification | 1669 |
| exp109 | test | 0.75 | correct | 6398 |
| exp109 | test | 0.75 | duplicate | 1229 |
| exp109 | test | 0.75 | localization | 6427 |
| SCCF | test | 0.5 | background | 22256 |
| SCCF | test | 0.5 | classification | 1036 |
| SCCF | test | 0.5 | correct | 7207 |
| SCCF | test | 0.5 | duplicate | 3592 |
| SCCF | test | 0.5 | localization | 4187 |
| SCCF | test | 0.75 | background | 22256 |
| SCCF | test | 0.75 | classification | 1488 |
| SCCF | test | 0.75 | correct | 6418 |
| SCCF | test | 0.75 | duplicate | 1162 |
| SCCF | test | 0.75 | localization | 6954 |

### scallop / holothurian 的错误类型明细

| 模型 | IoU | 类别 | background | classification | localization | duplicate | missed(s/m/l) |
|---|---:|---|---:|---:|---:|---:|---|
| exp109 | 0.5 | scallop | 2270 | 177 | 217 | 264 | 5/3/1 |
| exp109 | 0.5 | holothurian | 4823 | 442 | 808 | 831 | 15/17/0 |
| exp109 | 0.75 | scallop | 2270 | 220 | 334 | 123 | 11/15/2 |
| exp109 | 0.75 | holothurian | 4823 | 561 | 1293 | 310 | 28/85/2 |
| SCCF | 0.5 | scallop | 1823 | 204 | 208 | 254 | 8/2/2 |
| SCCF | 0.5 | holothurian | 3705 | 342 | 785 | 844 | 14/21/0 |
| SCCF | 0.75 | scallop | 1823 | 242 | 319 | 122 | 14/11/4 |
| SCCF | 0.75 | holothurian | 3705 | 454 | 1264 | 335 | 31/81/5 |

## 6. 尺寸与图片集中度

尺寸分组使用相同预处理后的 GT 面积，不使用两个模型各自的预测框面积。`size_stats.csv` 保存按类别和尺寸的配对结果。

变化事件按图片聚合后，下面列出前 10 张最集中图片；完整清单在 `image_concentration.csv`。

| 排名 | 图片 | exp109正确/SCCF失败 | SCCF正确/exp109失败 | 两类变化合计 |
|---:|---|---:|---:|---:|
| 1 | `d:/duo/duo_811/images/test/test__995.jpg` | 5 | 2 | 7 |
| 2 | `d:/duo/duo_811/images/test/test__793.jpg` | 4 | 0 | 4 |
| 3 | `d:/duo/duo_811/images/test/train__1630.jpg` | 1 | 3 | 4 |
| 4 | `d:/duo/duo_811/images/test/train__4522.jpg` | 1 | 3 | 4 |
| 5 | `d:/duo/duo_811/images/test/test__545.jpg` | 3 | 1 | 4 |
| 6 | `d:/duo/duo_811/images/test/train__6438.jpg` | 2 | 1 | 3 |
| 7 | `d:/duo/duo_811/images/test/train__2820.jpg` | 1 | 1 | 2 |
| 8 | `d:/duo/duo_811/images/test/train__1242.jpg` | 1 | 1 | 2 |
| 9 | `d:/duo/duo_811/images/test/train__4365.jpg` | 0 | 2 | 2 |
| 10 | `d:/duo/duo_811/images/test/train__5933.jpg` | 0 | 2 | 2 |

共 `88` 张 test 图像出现至少一个单侧配对变化；单侧变化 GT 共 `123` 个，其中前10张集中 `34` 个（27.6422764227642%）。这用于描述集中度，不等于图片级性能因果。

### scallop / holothurian 的尺寸配对结果

| IoU | 类别 | 尺寸 | GT | exp109正确/SCCF失败 | SCCF正确/exp109失败 | 两者失败 |
|---:|---|---|---:|---:|---:|---:|
| 0.5 | scallop | small | 37 | 3 | 0 | 5 |
| 0.5 | scallop | medium | 146 | 1 | 2 | 1 |
| 0.5 | scallop | large | 9 | 1 | 0 | 1 |
| 0.5 | holothurian | small | 39 | 1 | 2 | 13 |
| 0.5 | holothurian | medium | 709 | 9 | 5 | 12 |
| 0.5 | holothurian | large | 40 | 0 | 0 | 0 |
| 0.75 | scallop | small | 37 | 4 | 1 | 10 |
| 0.75 | scallop | medium | 146 | 3 | 7 | 8 |
| 0.75 | scallop | large | 9 | 3 | 1 | 1 |
| 0.75 | holothurian | small | 39 | 4 | 1 | 27 |
| 0.75 | holothurian | medium | 709 | 23 | 27 | 58 |
| 0.75 | holothurian | large | 40 | 3 | 0 | 2 |

## 7. 正确预测的置信度排序

只在两模型对同一 GT 都正确的集合上比较匹配预测的置信度和 NMS 排名，避免把不同默认工作点的 P/R 直接当作错误数量。`rank=1` 表示该图最高置信度预测。

| 类别 | 共享正确GT | exp109 conf中位数 | SCCF conf中位数 | SCCF-exp109 conf中位数 | exp109 rank中位数 | SCCF rank中位数 | SCCF排名变差比例 |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 7143 | 0.863773226737976 | 0.859707355499268 | -0.00494915246963501 | 6 | 6 | 0.363012739745205 |
| holothurian | 746 | 0.784179389476776 | 0.786580115556717 | -0.000327646732330322 | 7 | 7 | 0.351206434316354 |
| echinus | 4797 | 0.88296240568161 | 0.879982948303223 | -0.00497019290924072 | 6 | 6 | 0.364602876797999 |
| scallop | 178 | 0.684770286083221 | 0.648097276687622 | -0.00255281425779685 | 14 | 14 | 0.410112359550562 |
| starfish | 1422 | 0.851961344480515 | 0.843640685081482 | -0.00698837637901306 | 7 | 7 | 0.357946554149086 |

## 8. 代表性样本

使用 seed=42，从每种单侧配对变化按类别随机抽样；scallop 每个方向最多 2 张，holothurian 每个方向最多 1 张，其他类别各最多 1 张。不是按最极端 IoU 或最低分数挑选。绿色为 GT，蓝色为 exp109，橙色为 SCCF；图中仅绘制 conf≥0.05 或与任意 GT 的 IoU≥0.10 的框，最多20个，统计仍使用全部 NMS 后预测。

- `exp109_correct_sccf_failed` / `scallop`：[01_exp109_correct_sccf_failed_scallop_train__6624.jpg](D:/yolo-ce/pair_audit_exp109_sccf_duo/figures/01_exp109_correct_sccf_failed_scallop_train__6624.jpg)
- `exp109_correct_sccf_failed` / `scallop`：[02_exp109_correct_sccf_failed_scallop_train__5276.jpg](D:/yolo-ce/pair_audit_exp109_sccf_duo/figures/02_exp109_correct_sccf_failed_scallop_train__5276.jpg)
- `exp109_correct_sccf_failed` / `holothurian`：[03_exp109_correct_sccf_failed_holothurian_train__694.jpg](D:/yolo-ce/pair_audit_exp109_sccf_duo/figures/03_exp109_correct_sccf_failed_holothurian_train__694.jpg)
- `exp109_correct_sccf_failed` / `echinus`：[04_exp109_correct_sccf_failed_echinus_train__2590.jpg](D:/yolo-ce/pair_audit_exp109_sccf_duo/figures/04_exp109_correct_sccf_failed_echinus_train__2590.jpg)
- `exp109_correct_sccf_failed` / `starfish`：[05_exp109_correct_sccf_failed_starfish_train__1350.jpg](D:/yolo-ce/pair_audit_exp109_sccf_duo/figures/05_exp109_correct_sccf_failed_starfish_train__1350.jpg)
- `sccf_correct_exp109_failed` / `scallop`：[06_sccf_correct_exp109_failed_scallop_train__5933.jpg](D:/yolo-ce/pair_audit_exp109_sccf_duo/figures/06_sccf_correct_exp109_failed_scallop_train__5933.jpg)
- `sccf_correct_exp109_failed` / `scallop`：[07_sccf_correct_exp109_failed_scallop_train__2994.jpg](D:/yolo-ce/pair_audit_exp109_sccf_duo/figures/07_sccf_correct_exp109_failed_scallop_train__2994.jpg)
- `sccf_correct_exp109_failed` / `holothurian`：[08_sccf_correct_exp109_failed_holothurian_train__2994.jpg](D:/yolo-ce/pair_audit_exp109_sccf_duo/figures/08_sccf_correct_exp109_failed_holothurian_train__2994.jpg)
- `sccf_correct_exp109_failed` / `echinus`：[09_sccf_correct_exp109_failed_echinus_train__4522.jpg](D:/yolo-ce/pair_audit_exp109_sccf_duo/figures/09_sccf_correct_exp109_failed_echinus_train__4522.jpg)
- `sccf_correct_exp109_failed` / `starfish`：[10_sccf_correct_exp109_failed_starfish_train__1417.jpg](D:/yolo-ce/pair_audit_exp109_sccf_duo/figures/10_sccf_correct_exp109_failed_starfish_train__1417.jpg)

## 9. 结论：数据支持与机制假设分开

- val 整体 mAP50-95：SCCF 相对 exp109 为 +0.225997 pp；test 为 -0.673585 pp。验证集的轻微增益没有转化为 test 增益。
- scallop 的 test AP50-95 变化为 -1.80708641444125 pp，AP75 为 -2.4413208641799 pp，AP90 为 -4.11028256920843 pp；这是当前最明确的类别级 test 损失。
- holothurian 的 test AP50-95 变化为 -0.41847043172375 pp，val AP50-95 变化为 0.0311479186830166 pp；因此 holothurian 没有稳定的总体收益。
- 在 IoU=0.50 的固定低阈值配对中，SCCF 正确 GT 数略多；但 test AP 仍下降，说明不能把默认 P/R 工作点或低阈值匹配数直接当作 AP 变化。
- IoU=0.75 时 SCCF 的 localization 审计计数高于 exp109；这支持“高 IoU 下剩余定位不足更突出”的描述，但不单独证明是 SCCF 的特征错位。
- 两模型的匹配正确预测中，SCCF 整体置信度中位数低约0.00495，scallop 低约0.00255；NMS 中位排名相同，约41.0%的 scallop 共享正确 GT 排名变差。因此排序变化是证据之一，但不是单独的因果结论。
- 单侧变化集中度：前10张图占全部单侧变化的 27.6422764227642%，需要结合图片内容审查，不能直接归因于类别或模块。

### 尚不能由本审计证明的机制假设

- 不能仅凭这些输出证明 SCCF 的平滑/余弦融合本身造成了边界错位；还需要特征或边界位置的独立干预实验。
- background 数量最多不等于主要 AP 瓶颈；IoU 从0.50提高到0.75/0.90后定位失败增加，也不能单独证明特征错位。
- 两模型共同预测到的未标注区域只列为审计候选，不修改标签，也不将其直接判定为漏标。

## 10. 依据文件

- `config.json`：完整评估参数、路径和随机种子。
- `predictions/exp109/{val,test}/predictions.json`、`predictions/sccf/{val,test}/predictions.json`：逐图 GT 与完整精度预测。
- `predictions/{exp109,sccf}/{val,test}/metrics.json`、`metrics.csv`、`class_delta.csv`：标准 AP 与类别差值。
- `pair_status.csv`、`pair_events_iou50.json`、`pair_events_iou75.json`：逐 GT 配对。
- `error_taxonomy.csv`、`size_stats.csv`、`ranking.csv`、`ranking_summary.csv`、`image_concentration.csv`：错误、尺寸、排序和集中度统计。
