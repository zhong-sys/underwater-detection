# UnitModule + YOLO11n-UDDCA-SRCF：第三项工作候选

新增 C：`unit_pred_scale=0.25` 的低分辨率参数预测版本见 [LOW_RESOLUTION.md](LOW_RESOLUTION.md)。原 B 配置与默认 `unit_pred_scale=1.0` 的行为保留。

本轮完成官方组件移植、联合训练接入、配置和最小验证；没有启动正式训练，没有 B 的检测精度结论。UnitModule 保留原名，完整方法的收益须由后续消融区分前端、辅助监督和 UCRT 的贡献。

## 参考版本与实现依据

- 论文：Liu et al., *UnitModule: A Lightweight Joint Image Enhancement Module for Underwater Object Detection*, Pattern Recognition 151 (2024), 110435，[DOI](https://doi.org/10.1016/j.patcog.2024.110435)。出版商页面的 DOI 跳转无法读取，实际阅读的是作者的 [arXiv v2 正文](https://arxiv.org/html/2309.04708v2)，不能声称已逐字核对出版终稿。
- 官方仓库：[LEFTeyex/UnitModule](https://github.com/LEFTeyex/UnitModule/tree/039c015324930326b9ba19cf73b9ae884bea9193)。固定 commit **039c015324930326b9ba19cf73b9ae884bea9193**（2025-10-28）。所有结构、公式和权重以此代码为准；文件 blob SHA 见 `official_sources.json`。
- MMCV 2.0.0 `ConvModule` 和 MMEngine 0.7.4 `kaiming_init` 的默认初始化已核对：Conv 使用 Kaiming normal / fan_out / ReLU、bias=0；GN weight=1、bias=0。辅助分支裸 Conv/Linear 保留 PyTorch 默认初始化。没有安装 MMDetection/MMCV/MMEngine。
- MIT 版权声明见 `UnitModule-LICENSE.txt`。

| 官方文件/组件 | 本项目位置及处理 |
|---|---|
| `models/data_preprocessors/unit_module.py` | `ultralytics/nn/modules/unitmodule.py`：UnitBackbone、LKBlock、THead、AHead、UnitModule；移除 MM 注册和 BaseModule 依赖 |
| `models/losses/*.py` | 同一文件中保留五项损失；ACC 仍使用已有 torchvision RoIPool |
| `datasets/transforms/colorspace.py` | 同一文件的 UnderwaterColorRandomTransfer；移除 MM transform/cache 包装，保留随机数、int16 截断、HSV 规则 |
| `configs/unitmodule/unitmodule.py` | `build_unitmodule()` 固定官方配置，不额外搜索结构和损失权重 |
| `UnitYOLOv5DetDataPreprocessor` | `DetectionModel.enhance()`：模型内注册，RGB/BGR 适配、增强、送入原检测器 |
| `train_step_with_unit_module` | `DetectionModel.loss()`：原检测损失 + 官方辅助损失；现有 trainer 一次 backward/optimizer step |
| 官方 UCRT train pipeline | `DetectionTrainer.build_dataset()` + `YOLODataset.build_transforms()`：仅 B 的训练集启用 |

## 网络、颜色与图像生成

内部输入 I 为 **BGR、float、[0,1]**，与官方 UnitYOLOv5DetDataPreprocessor 在 `bgr_to_rgb` 之前运行 UnitModule 的顺序一致。

UnitBackbone 两个 3x3/stride2/reflect-padding 的 Conv-GN(8)-ReLU，通道 3→32→32；随后两个 LKBlock。每个块：1x1 Conv-GN-ReLU → 并联 DW9x9-GN 与 DW3x3-GN → 相加/ReLU → 1x1 Conv-GN → 与输入相加/GN。保留官方的分支、GN 和激活，不进行重参数化或删层。

THead：bilinear x2 → 3x3 32→32/GN/ReLU → bilinear x2 → 3x3 32→3/Sigmoid，`align_corners=False`（PyTorch 默认）。AHead 是输入各通道的空间均值，无可学习参数。网络按官方配置初始化，**不保证恒等映射**。

公式：`A = mean_hw(I)`，`t = max(sigmoid(THead(UnitBackbone(I))), 0.001)`，`J_raw = (I - (1-t)*A)/t`，检测器输入 `J = clamp(J_raw,0,1)`。t 是学习估计的通道透射图，A 是按原方法计算的背景光估计，均不是真实物理测量。

当前 YOLO 的训练、val、test、predict 已提供 RGB/[0,1]，因此入口只进行 RGB→BGR→增强→RGB，**没有再除 255，也没有加入 mean/std 标准化**。检测器首层和全部预训练层保留。原 LetterBox/Mosaic padding（114）仍是网络输入的一部分，参与 A 和图像损失；没有按像素值猜测 padding 或额外 mask。

当前 YOLO 输入尺寸按 stride32 对齐；验证已覆盖 640x640 的训练图与 384x672 的矩形验证图，THead 恢复相同空间大小。保留官方 reflect 卷积 padding；没有再给整个张量补一次边。原方法的单图推理预处理还可按 `pad_size_divisor` 外围反射补边、再裁回，当前 YOLO 路径已经对齐，未引入重复补边。

训练专用：构造 `I_fake = 0.9*I + 0.1*A`，共享 UnitBackbone/THead 预测 `t_fake`，计算其 A_fake 和反演图 J_fake_raw；另有 ACC 色偏预测头。**推理只运行一次 UnitBackbone/THead/AHead 和反演/clamp**，不运行 fake 分支、ACC 或辅助损失。辅助头仍随完整 checkpoint 保存，性能报告分别给出含训练辅助头参数量和推理参数量。

## 精确损失与论文差异

记 MSE 为所有元素（含 batch、通道、空间）的平方差均值，NMean 为官方 `nanmean`。所有辅助项在 J_raw 的 clamp **之前**计算，且没有 detach。

| 日志项 | 已包含权重的准确实现 |
|---|---|
| `loss_t` | `500 * MSE(0.9*t, t_fake)` |
| `loss_acc` | `0.1 * MSE(C(feature), A)` |
| `loss_cc` | `0.1 * MSE(mean_hw(J_raw), mean_hw(J_raw)[:,[1,2,0]])` |
| `loss_sp` | `0.01 * (NMean(max(J_raw,1)+max(J_fake_raw,1)-2) - NMean(min(J_raw,0)+min(J_fake_raw,0)))` |
| `loss_tv` | `0.01 * (MSE(J_raw[:,:,1:,:],J_raw[:,:,:-1,:]) + MSE(J_raw[:,:,:,1:],J_raw[:,:,:,:-1]))` |

ACC：RoIPool 7x7（spatial_scale=1）→裸 1x1 Conv(32→3)→每通道 Linear(49→32→16→1)。**官方代码没有 GN/ReLU/Sigmoid**，而论文 3.3 描述有 GN/ReLU 和末端 Sigmoid，本轮采用代码。保留代码的 ROI 坐标 `[0,0,h-1,w-1]`；常规 xyxy 应为 `[0,0,w-1,h-1]`，矩形输入存在坐标互换隐患。首轮训练方形输入不受该互换影响；没有擅自修正官方行为。

论文公式写作 sum，官方主要是 MSE/mean；SP 代码还减去常数 2。本轮严格采用代码的归一化和常数。真实图 t 有 `t_min`；fake 分支 t_fake **没有 clamp**，保留此差异。原论文的完整实验管线和训练计划没有被复制到 YOLO11；这里是官方组件在当前固定检测基线中的完整联合接入。

当前检测器仍用原 BCE、CIoU、DFL、TAL 和 `box=7.5, cls=0.5, dfl=1.5`；`fps.enabled=false`。原 `v8DetectionLoss` 返回三个已加权、已乘实际 batch 大小 N 的检测项，联合 objective 为：

`L_total = N*(L_box + L_cls + L_dfl) + loss_t + loss_acc + loss_cc + loss_sp + loss_tv`

不再对辅助损失乘 N，不为匹配其他框架重缩放原检测项。trainer 对 8 项 objective 求和、进行一次反传。`results.csv` 中三个检测项是原有未乘 N 的日志值，五项辅助损失是已加权均值，`train/total_objective` 是实际反传标量的批次平均；因此不能直接把前三列与后五列相加当作总标量。原梯度累积/SGD/全局梯度裁剪/EMA/调度器保持不变。

val/test/predict 不执行训练辅助分支；训练期间 val 日志对应的五个辅助项为 0，`val/total_objective` 为检测目标，**不能作为增强辅助监督的验证误差**。best.pt 仍按原验证 mAP50–95 fitness 选择，与测试集无关。`compile=False` 沿用基线，并阻止传入预先计算的训练 preds 导致辅助项被跳过。

## UCRT 与基线增强

保留官方常量色相区间 `[18,116]`（原作者由 DUO/URPC2020/URPC2021/UIEB 统计给出）；本地运行不读取 val/test 统计，也不重估区间。仅对当前训练图计算自身 H 均值以决定偏移方向。H/S/V 各自独立以 0.5 概率触发，幅度分别 ±5/±30/±30。H 均值在区间内时限制均值的偏移目标，在区间外朝区间方向偏移；像素 H 使用 `%180`，S/V 裁剪到 `[0,255]`。保留官方取整方式，不将“目标均值受约束”夸大为“变换后每幅图均值必在区间内”。

本项目顺序：读取 BGR/uint8 → 原 Mosaic/CopyPaste/RandomPerspective → 原 MixUp/CutMix/Albumentations → **新增 UCRT** → 原 RandomHSV → 原翻转 → Format/RGB → 原 `/255` → UnitModule → 原检测器。

两套保存的基线当前数值相同，但各自独立继承自己的 args.yaml：Mosaic=1.0、MixUp/CutMix/CopyPaste=0、HSV h/s/v=0.015/0.7/0.4、水平翻转=0.5、垂直翻转=0，最后 10 轮关闭 Mosaic；UCRT 保持到训练结束。官方 YOLOv8 UnitModule 示例使用 Resize→UCRT→Pad→Flip，未保留当前的 Mosaic/HSV；这是为满足当前基线控制而明确作出的管线适配，不能称为原论文实验协议的逐项复跑。

## 实验配置与初始化

`duo.yaml` 独立继承 exp109，`urpc2021.yaml` 独立继承 exp150。均保留原数据路径/类别/划分；epochs=300、batch=16、imgsz=640、seed=42、SGD、lr0=0.01、lrf=0.01、momentum=0.937、weight_decay=0.0005、patience=30、warmup_epochs=3。没有冻结新分支、分阶段启用、新学习率组或搜索。

两套 A 原来都是 `pretrained=false`。B 先初始化同一检测器，**再**构建官方前端，种子相同时检测器所有张量逐元素相同。B 不从已完成的 A/FPS 权重开始训练。初始化日志明确报告“零 checkpoint 状态项加载”；另用完全独立的探针加载 A，验证新增前端没有改变原检测器权重键与加载逻辑。该探针不用于 B 训练。

A 审计核对 checkpoint 内训练设置、模型图、FPS 关闭状态，并规范化 Windows 路径分隔符。DUO exp109 实际 273 轮，URPC2021 exp150 实际 226 轮，保留实际早停记录，未被计划 epochs=300 覆盖。原始训练没有保存图像内容清单，历史数据字节一致性不能追溯证明；当前使用相同数据 YAML、路径及模型图。A 的既有 test 记录直接用于汇总，不重复训练。

正式 B 输出：`runs/unitmodule_work3/duo_B_seed42`、`runs/unitmodule_work3/urpc2021_B_seed42`。`exist_ok=False`，再次运行会使用自动递增目录；如发生递增，测试/性能命令须用 `--checkpoint` 指向对应 best.pt。

## 可直接运行的命令（PowerShell，项目根目录）

```powershell
# 核对并复用 A：这两个命令不会启动重复训练
python tools/train_unitmodule.py train --config configs/unitmodule/duo.yaml --variant A --device 0
python tools/train_unitmodule.py train --config configs/unitmodule/urpc2021.yaml --variant A --device 0

# 正式 B：本轮仅提供命令，没有执行
python tools/train_unitmodule.py train --config configs/unitmodule/duo.yaml --variant B --device 0
python tools/train_unitmodule.py train --config configs/unitmodule/urpc2021.yaml --variant B --device 0

# 最小复核：各一个真实训练 batch、一次诊断更新、一个真实验证 batch 和保存加载
python tools/train_unitmodule.py verify --config configs/unitmodule/duo.yaml --device 0 --smoke-batch 2
python tools/train_unitmodule.py verify --config configs/unitmodule/urpc2021.yaml --device 0 --smoke-batch 2

# 训练结束后测试 B；默认只读取上述正式 B 的 best.pt
python tools/summarize_unitmodule.py test --config configs/unitmodule/duo.yaml --variant B --device 0
python tools/summarize_unitmodule.py test --config configs/unitmodule/urpc2021.yaml --variant B --device 0

# A 已有 test 数据可直接汇总；如明确需要重测，则将 test 命令的 variant 改为 A
# 同一 GPU、batch=1、640、FP32、unfused；30 次预热 + 100 次计时
foreach ($variant in @('A','B')) {
    python tools/summarize_unitmodule.py profile --config configs/unitmodule/duo.yaml --variant $variant --device 0
    python tools/summarize_unitmodule.py profile --config configs/unitmodule/urpc2021.yaml --variant $variant --device 0
}
python tools/summarize_unitmodule.py summary --config configs/unitmodule/duo.yaml
python tools/summarize_unitmodule.py summary --config configs/unitmodule/urpc2021.yaml
```

结果在 `reports/unitmodule_work3/<dataset>/`：`A_reuse.json`、`B_test.json`、`A/B_performance.json`、`summary.csv`、`per_class.csv`。test 报告 P/R/mAP50/mAP50–95 和每类 AP；CSV 缺少 B 结果时留空，不补造数字。性能脚本核对 A/B 的设备、软件、精度、输入与计时协议；给出实际 640 输入的 THOP 2×MACs，并计入 GroupNorm，部分 functional 像素算子不在该估计中。延迟分别记录“前端+检测器”和“前端+检测器+NMS”；包括同步，排除磁盘读取、LetterBox 和主机到设备传输。

固定验证图按路径字典序选前四张，清单和 SHA256 在 `fixed_val_images.json`，没有根据预测效果挑图。训练开始保存 `previews_initial`，结束后对 best.pt 保存 `previews_best`；左侧是共同 LetterBox 后的原输入、右侧是处理图。没有把预测的 t/A 当作实测真值，也没有输出以此为名的图片。

## 本轮验证与二次审视

详见 `reports/unitmodule_work3/VALIDATION.md` 以及各 smoke 目录的 `verification.json`。仅进行诊断更新，**smoke_roundtrip.pt 不可用于正式 B 初始化或作为论文结果**。未启动 300 轮训练。

1. 特征空间：输入/输出均 Bx3xHxW、RGB/[0,1]，无尺度/通道/语义错位；验证记录了处理前后 mean/std/min/max。处理后分布会变化，没有额外 adapter、图像门控或重复归一化。
2. 优化：前端/检测器/辅助头均有非零有限梯度且进入原 decay/norm/bias 参数组。记录了各组梯度范数、更新范数及相对更新量；本轮按要求保留共同基线学习率与 warmup、不加冻结策略。不同模块的更新量明显不同，不能由一次检查断言共同学习率长期最优。
3. 归一化：LK 两路 DW 各一个 GN 后求和接 ReLU；pw2 有 GN、残差相加后另有 GN，按官方保留。THead 末层无 GN，只有 Sigmoid；增强输出到原检测器之间没有新 BN/激活，只有公式和 clamp。原检测器首层 Conv-BN-SiLU 以及 UDDCA/SRCF 的归一化全部保留。
4. 门控/边界：未新增门控。真实图 t→0 时由 0.001 下限保护，仍可能发生 clamp 饱和、使检测梯度被屏蔽；SP 在 clamp 前提供梯度。t→1 时反演回到输入。fake 分支按官方未设下限，t_fake→0 存在大损失/梯度甚至非有限值风险，当前真实 batch 有明显大梯度；未擅自改公式。后续如训练出现非有限值，先定位 fake 分支、输入分布和分组更新，再讨论带明确标记的数值修订消融。
5. 恒等与解释：官方随机初始化不等价于恒等，LK 残差后 GN 也不保持严格恒等；没有为追求恒等而改初始化。物理公式是原方法的弱约束，t/A 是估计，不能据其值证明真实水下成像参数已恢复。
6. 梯度独立性：真实图检测路径和 fake 自监督路径共享同一前端参数，没有 detach；A 用空间均值避免可学习 AHead/THead 耦合。ACC 路径正常回传。检测、辅助目标可能竞争，已分别测量检测损失到前端的梯度，保留后续来源消融。
7. ROI 坐标、fake t 下限、论文 ACC 描述与代码差异均已明确。首轮不修正这些原实现行为；如需修订，应新增明确版本与对照，避免把改版称为完整原版复现。

若 B 有收益，再按用户安排执行：UnitModule+原始 YOLO11n；前端/辅助监督/UCRT 组成消融；A/B 相同新增种子的成对重复。本轮没有自动开展这些实验。
