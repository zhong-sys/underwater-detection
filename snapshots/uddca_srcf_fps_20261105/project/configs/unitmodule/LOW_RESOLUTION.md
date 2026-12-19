# C：UnitModule 低分辨率参数预测

已完成代码、A/B/C 同协议开销测量，以及 DUO、URPC2021 的真实 batch 短验证。**未启动完整训练，也没有 C 的检测精度结果。** C 是 UnitModule 的预测分辨率适配版本；B 继续作为完整原分辨率对照。

## 配置与修改范围

- A：原 YOLO11n-UDDCA-SRCF，无前端。
- B：`yolo11n-uddca-srcf-unitmodule.yaml`，`unit_pred_scale` 缺省为 **1.0**，完整版本行为保留。
- C：新增 `yolo11n-uddca-srcf-unitmodule-quarter.yaml`，`unitmodule.unit_pred_scale: 0.25`。
- `duo.yaml`、`urpc2021.yaml` 新增 `model_c/name_c`，原 A/B 配置项不变。C 正式输出分别为 `runs/unitmodule_work3/duo_C_seed42`、`runs/unitmodule_work3/urpc2021_C_seed42`。
- 修改现有 `ultralytics/nn/modules/unitmodule.py` 和 `nn/tasks.py` 传入缩放参数；没有新增模块类/网络文件。
- `tools/train_unitmodule.py` 增加 C 的训练/验证入口及卷积输入尺寸审计；`tools/summarize_unitmodule.py` 支持 C、无 checkpoint 的同种子开销对照、前端/检测器 GFLOPs 拆分。

## 前向与参数含义

```text
原输入 I：B×3×640×640，RGB/[0,1]
  → 原有 RGB→BGR 适配
  → bilinear(align_corners=False) 缩至 160×160
  → 原 UnitBackbone + THead：t_small，B×3×160×160
  → 原 AHead：A_small = mean_hw(I_small)，B×3×1×1
  → t_small 先执行原 t_min=0.001 约束，再 bilinear 上采样到 640×640
  → J_raw = (I_original - (1-t_full)*A_small) / t_full
  → J = clamp(J_raw,0,1) → RGB → 原检测器
```

空间参数是透射图 t；全局参数是按原 AHead 计算的背景光估计 A；J 是恢复图，三者不混用。A 保持 B×3×1×1，通过广播参与原图计算。没有把 160×160 的增强图放大，没有 detach 参数，没有高分辨率卷积、图像混合分支、新门控或新损失。

UnitBackbone、THead 和训练专用 ACC 的卷积全部在小图/小图特征上运行；ACC 的 RoIPool 仍为 7×7。训练的 fake 图由原分辨率输入按原公式 `I_fake=0.9*I+0.1*A_small` 生成，然后同样缩小进行共享参数预测，t_fake 上采样后才恢复原分辨率 fake 图。所有图像恢复、裁剪和图像辅助约束都在原分辨率完成。

bilinear 缩小不保证保留原图通道均值，所以 A_small 与 B 的原图 A 可能不同；这是“从小图得到参数”的必要差异。fake 输入仍符合原公式，线性缩放下 `mean(resize(I_fake))≈A_small`，不需要新的背景光网络。t/A 仍是原方法定义的估计量，不能称为实测物理真值。

检测输入由原 YOLO 路径按 stride32 对齐。当前支持的预测比例为 1.0/0.25；小图宽高需为 4 的倍数且不小于 20，以满足两次下采样、两次上采样和反射卷积边界。640×640→160×160，已验证的矩形输入 384×672→96×168；不符合要求时明确报错，不静默改变原图或网络。

## 辅助损失逐项核对

公式、权重和 batch 缩放继承已核对的官方版本，参见 [README.md](README.md)。本次只改变预测分辨率。

| 损失 | C 的作用对象与分辨率 | 保留的权重/约束 |
|---|---|---|
| Transmission | native `t_small` 与 `t_fake_small`，640 输入时为 160×160 | `500*MSE(0.9*t_small,t_fake_small)`；真实 t 的下限 0.001，fake t 不新增下限 |
| ACC | 小图 UnitBackbone 特征（640 输入时 40×40），RoIPool 到 7×7；标签为 A_small | `0.1*MSE(C(feature_small),A_small)`，保留原裸 Conv/Linear |
| CC | 原分辨率 J_raw 的通道均值 | 原 `0.1` 权重 |
| SP | 原分辨率 J_raw 与 J_fake_raw，均在 clamp 前 | 原 `0.01` 权重与 nanmean 公式 |
| TV | 原分辨率 J_raw 的相邻像素差 | 原 `0.01` 权重 |

参数 MSE 仍取均值，**不乘 16、不改权重**。图像损失保持在最终原分辨率恢复图、clamp 前计算，以保留官方 SP 的防饱和语义。检测器输入为 clamp 后的 J。原 BCE/CIoU/DFL/TAL、检测损失系数和 batch 缩放保持不变，FPS 关闭。val/test/predict 不运行训练辅助分支。

## 开销：已达到相同统计口径下约 7.80 GFLOPs 的目标

GPU 0：Quadro RTX 5000；PyTorch 1.13.1+cu117；FP32；unfused；batch=1；输入 640×640；同一固定 DUO 验证图；30 次预热、100 次采样，逐次 CUDA 同步，A/B/C 顺序执行。三者均从 seed=42 全新初始化，没有加载 A/B/FPS 或诊断权重，且检测器 state SHA256 完全一致。

| 方案 | 含训练辅助头参数量 | 推理参数量 | GFLOPs | 整模型前向 mean ms | 前向+NMS mean ms |
|---|---:|---:|---:|---:|---:|
| A：UDDCA+SRCF | 2,649,623 | 2,649,623 | 7.430149 | 26.162794 | 28.151368 |
| B：完整 UnitModule | 2,682,718 | 2,680,474 | 11.663774 | 32.647445 | 34.250345 |
| C：0.25 参数预测 | 2,682,718 | 2,680,474 | **7.694750** | **29.568249** | **31.287951** |

THOP 2×MACs，显式计入 GN。C 中检测器约 **7.430149 GFLOPs**，前端约 **0.264602 GFLOPs**；B 前端约 4.233626 GFLOPs。只缩小预测输入，没有减少参数量。推理参数量排除 ACC 的 2,244 个训练专用参数。

**统计边界：** THOP 计入 THead 原有的 `nn.Upsample`；新增 `F.interpolate` 输入缩放、t 的函数式上采样，以及逐像素恢复/部分 functional 运算未计入 GFLOPs。因此 7.694750 是与原 7.43/11.66 相同工具口径下的结果，不是全部算子的完整浮点指令计数。

**计时边界：** 实测整模型前向包含输入缩放、低分辨率参数预测、t 上采样、A 计算/广播、原分辨率恢复/clamp、颜色通道适配、检测器和解码；另列 NMS 后完整检测延迟。排除磁盘读取、LetterBox、主机到设备传输；包含同步和前向调用开销。未使用 GFLOPs 比例推算延迟。

本轮为四类别、同一结构的开销验证；没有把该结果当作训练后精度或训练后 NMS 性能。参数/卷积计算量对当前 DUO/URPC2021 四类别结构相同，正式训练后应对各自 best.pt 重新测量延迟。已达到预算，本轮不继续添加其他优化。

原始记录：`reports/unitmodule_work3/lowres_comparison/A_performance.json`、`B_performance.json`、`C_performance.json`；汇总 `summary.csv`。其中已有 A 精度来自原测试记录，与本轮 fresh 开销探针分开理解，B/C 精度保持空值。

复测开销（无需任何训练 checkpoint）：

```powershell
foreach ($v in @('A','B','C')) {
    python tools/summarize_unitmodule.py profile --config configs/unitmodule/duo.yaml --variant $v --fresh --device 0 --output reports/unitmodule_work3/lowres_comparison
}
python tools/summarize_unitmodule.py summary --config configs/unitmodule/duo.yaml --output reports/unitmodule_work3/lowres_comparison
```

## 短验证：已完成

DUO、URPC2021 各一个真实训练 batch（batch=2、640 输入、检测器 AMP/前端 FP32）、一次诊断 SGD 更新、一个真实矩形验证 batch（384×672）、保存加载、标准 predict，全部通过。卷积 hook 已确认前端所有卷积输入不超过 160×160；验证时 native t=96×168、恢复 t=384×672，A 为 B×3×1×1。额外用原公式直接对原分辨率输入计算，结果与前端输出逐元素相同。

| 检查 | DUO | URPC2021 |
|---|---:|---:|
| 仅检测损失回传前端的梯度 L2 | 598.904510 | 40.816891 |
| 总梯度 L2：UnitBackbone | 2441.546387 | 114.177173 |
| 总梯度 L2：THead | 500.911925 | 30.499177 |
| 总梯度 L2：ACC | 0.155947 | 0.195103 |
| 保存加载增强图/检测输出 max abs diff | 0 / 0 | 0 / 0 |
| 相同种子检测器初始化与 A 逐元素相同 | 通过 | 通过 |
| 独立探针加载 A 主干/检测头 | 296/296、272/272 | 296/296、272/272 |

所有损失和上述梯度有限、非零；前端参数全部进入原优化器，记录了 decay/norm/bias 参数组的梯度范数和相对更新量。诊断更新只使用基线 lr0 和原梯度裁剪，不推进完整 scheduler/warmup；正式训练仍执行原 warmup、累积与 SGD。另完成 C checkpoint 在标准 FP16 DetectionValidator/AutoBackend 路径上的两图验证，记录在 `reports/unitmodule_work3/lowres_comparison/C_half_val/smoke_only.json`。

还单独验证：B/C 同种子前端初始参数逐元素相同；B 输出与原恢复公式、五项损失逐项完全一致；旧 checkpoint 缺失新属性时仍走比例 1.0；t=1 时恢复公式等于输入。日志 `reports/unitmodule_C_preservation.log`。

运行记录和固定预览：

- `runs/unitmodule_work3/duo_C_smoke/verification.json` 和 `previews/`
- `runs/unitmodule_work3/urpc2021_C_smoke/verification.json` 和 `previews/`
- `reports/unitmodule_C_duo_verify.log`、`reports/unitmodule_C_urpc_verify.log`

每套四张预览沿用 B 的固定字典序验证图清单和 SHA256，左原输入/右增强图，没有按模型效果选图。当前预览来自仅一次诊断更新，不能据此声称视觉增强或检测收益。

## DUO、URPC2021 训练与测试命令

两套数据分别继承 exp109/exp150 原配置，epochs=300、batch=16、imgsz=640、seed=42、SGD；学习率、UCRT、HSV/Mosaic、early stopping 等沿用各自现有设置。检测器按基线 `pretrained=false` 随机初始化，前端按官方初始化；不从 B/FPS/已训练 A 或 smoke checkpoint 续训。A checkpoint 只在审计/独立迁移探针中读取，不作为 C 训练权重。

```powershell
# 最小复核，不启动 epoch 循环
python tools/train_unitmodule.py verify --config configs/unitmodule/duo.yaml --variant C --device 0 --smoke-batch 2
python tools/train_unitmodule.py verify --config configs/unitmodule/urpc2021.yaml --variant C --device 0 --smoke-batch 2

# 正式训练：本轮没有执行
python tools/train_unitmodule.py train --config configs/unitmodule/duo.yaml --variant C --device 0
python tools/train_unitmodule.py train --config configs/unitmodule/urpc2021.yaml --variant C --device 0

# 训练完成后，仅测试各自 C 的 best.pt
python tools/summarize_unitmodule.py test --config configs/unitmodule/duo.yaml --variant C --device 0
python tools/summarize_unitmodule.py test --config configs/unitmodule/urpc2021.yaml --variant C --device 0

# 训练完成后重测 C，并更新精度/每类 AP/性能汇总
python tools/summarize_unitmodule.py profile --config configs/unitmodule/duo.yaml --variant C --device 0
python tools/summarize_unitmodule.py profile --config configs/unitmodule/urpc2021.yaml --variant C --device 0
python tools/summarize_unitmodule.py summary --config configs/unitmodule/duo.yaml
python tools/summarize_unitmodule.py summary --config configs/unitmodule/urpc2021.yaml
```

`exist_ok=False` 保留；如目录自动递增，测试/性能命令使用 `--checkpoint` 指定实际 C best.pt。best.pt 选择仍只使用原验证 fitness，测试集不参与选权重。保存实际训练轮数，不把提前停止后的轮数记成 300。

## 二次审视与边界

1. **特征兼容**：卷积输入分辨率改变，其输入/中间特征的分布和有效感受野会改变；通道/图像范围和检测器输入尺寸保持一致。透射图上采样只映射参数，不丢弃原输入像素，但会限制参数的空间细节；不据此保证小目标效果必然改善。未添加 adapter/新参数。
2. **优化兼容**：记录了前端、ACC、检测器和原优化器参数组的梯度及更新量；缩小后的 GN 统计、t 的像素均值损失、插值梯度会影响优化，不能把一次有限梯度检查当作长期稳定性证明。按本轮要求不加分组 LR、冻结或额外搜索，保留原 warmup 和空优化器状态初始化。
3. **归一化/激活**：没有新增 BN/GN/ReLU；保持官方每个 DW 分支的 GN、pw2 GN、残差后的 GN 和末层 Sigmoid。插值及恢复公式后接原 detector，未移动原 UDDCA/SRCF 的任何层。完整比例 1.0 和旧 checkpoint 路径已验证保留。
4. **恒等/梯度**：没有新增门控或混合分支。真实 t 先受 0.001 下限保护，上采样为凸组合仍在约束范围内；t→1 时反演回到原图。随机初始化仍不等价于恒等，保持官方初始化。t 小时恢复/clamp 仍可饱和；原 SP 在 clamp 前提供约束，检测损失能通过参数上采样回传到前端。
5. **保留的官方隐患**：fake t 不新增下限，极小值仍可能造成大损失/非有限值；ACC 的原矩形 ROI 坐标问题仍保留（当前训练图方形），不把这些修订混入 C。若出现异常，先定位参数范围、各损失和分组更新，再单独定义数值修订对照。
6. **必要差异**：A 来自小图均值；参数损失在小图、图像损失在原图；空间 t 经 bilinear 上采样后才做校正；GN 统计分辨率和 TV 的实际响应可能不同。没有为补偿这些差异擅自改损失权重或网络。

没有改变数据路径/划分、原检测损失、UDDCA/SRCF 结构位置参数、UCRT、训练超参数或既有结果。完成后停止；完整训练、收益归因和种子重复均留待后续实验。
