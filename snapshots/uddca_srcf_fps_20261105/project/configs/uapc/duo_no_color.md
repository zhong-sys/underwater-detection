# DUO UAPC 单项消融：关闭通道颜色校正

目的：检验颜色校正是否是完整UAPC相对UDDCA＋SRCF负收益的主要来源，不预设结论。

## 唯一实验变量

模型配置 `configs/uapc/yolo11n-uddca-srcf-uapc-no-color.yaml` 与实际完整实验的 `yolo11n-uddca-srcf-uapc.yaml` 解析后仅有 `uapc_color: true → false` 一项差异。

颜色关闭后：预测增益严格为1，原图直接进入Gamma，跳过颜色乘法及其专属clamp；Gamma的clamp_min(1e-6)与最终输出clamp仍保留。原5输出预测器、参数范围、零初始化末层、Gamma和对比度公式不变。RGB三行输出不参与图像校正，其梯度为0是此消融的预期行为。

UDDCA的P2/P3位置、SRCF的P5→P4位置及所有层索引不变。FPS、UnitModule关闭，分类BCE、CIoU、DFL、TAL不变，无Slide/QFL及新增辅助损失。

## 继承实际训练设置

实验配置 `configs/uapc/duo_no_color.yaml` 直接读取 exp225 的 args：
`ultralytics/runs/detect/runs/train/baseline_exp_25-225/args.yaml`。

- 原始入口：train.py，以模型YAML构造，pretrained=False，无model.load、无resume。
- 本次同样从头初始化，不载入exp225或其他已训练模型。固定seed42时，两份模型全部初始state_dict张量逐项相等。
- epochs300、batch16、imgsz640、SGD、lr0=0.01、lrf=0.01、momentum0.937、weight_decay0.0005。
- patience30、warmup_epochs3、AMP=True、deterministic=True、nbs64、close_mosaic10、workers8及其余参数全部继承。
- HSV=(0.015,0.7,0.4)、mosaic1.0、scale0.5、translate0.1、fliplr0.5，其余增强按原args，不加入UCRT或合成增强。
- 数据仍为D:/yolo-ce/duo.yaml及DUO_811原划分；不改变best.pt选择规则。

exp109双模块基线与exp225完整UAPC的args差异仅为：model、name、save_dir，以及exp225显式记录cls_loss_type=bce而exp109未记录此键。当前损失对缺失该键的默认行为为BCE；未发现其他已记录超参数差异。本实验继承exp225，不替换为另一份近似基线配方。

加载函数会剔除旧task/mode/model/save_dir并替换模型和输出目录；pretrained/resume仍为False。配置中的baseline_checkpoint仅供现有verify流程在独立临时模型上检查检测器权重迁移兼容性，正式训练分支不会读取它；没有从该权重续训。

## 命令

短验证（真实batch2，仅一次诊断SGD更新及后续反向，不运行epoch循环）：

```powershell
python tools/run_uapc.py verify --config configs/uapc/duo_no_color.yaml --device 0 --smoke-batch 2
```

正式训练（本次未执行）：

```powershell
python tools/run_uapc.py train --config configs/uapc/duo_no_color.yaml --device 0
```

独立输出：`runs/uapc_ablation/duo_uapc_no_color_seed42`。exist_ok=False，目录已存在时自动递增；以控制台实际save_dir为准。

训练完成后测试：

```powershell
python tools/run_uapc.py test --config configs/uapc/duo_no_color.yaml --device 0 --checkpoint runs/uapc_ablation/duo_uapc_no_color_seed42/weights/best.pt
```

若训练目录递增，替换checkpoint路径。测试协议：640、batch16、rect=True、FP32、conf0.001、iou0.7、max_det300、无TTA，与完整UAPC已审计test协议一致。结果写到独立的 `reports/uapc_ablation/duo_no_color`。

## 短验证与二次审视

现有tools/run_uapc.py完成了真实batch前向、反向、一次SGD更新、更新后再次反向、保存加载和val/test同张量入口检查，未建立新的测试框架。

- 通道增益精确为1；捕获Gamma前数值clamp_min的输入，与原图精确相等；前端只剩最终输出的1次clamp。
- 初始化黑白像素精确不变，随机及极小像素误差不超过1e-6；统一初始化不覆盖末层零值。
- 首次反向：颜色输出梯度0，Gamma梯度L2约2.6253，对比度约2.4211；末层整体梯度约3.5712。前面层首次梯度0符合零末层初始化。
- 一次更新后：第一层卷积梯度约1.04e-5，后续所有卷积/Linear均有非零梯度；Gamma约1.001181、alpha约0.001571，参数已可学习。
- val与test使用同一归一化张量，经DetectionValidator.preprocess及原生AutoBackend/完整模型路径，前端各执行一次、输出最大绝对差0。验证损失复用preds，不重复处理。
- 保存加载后的增强及检测输出逐元素一致；配置开关正确恢复，标准predict通过。
- 输入输出保持RGB、相同B×3×H×W、[0,1]。真实验证batch均值/标准差约0.42615/0.13760→0.42573/0.13766，未引入特征空间适配器。
- 无新增BN/归一化层、激活层、融合边界或门控，原检测器统计保留。颜色关闭不会使Gamma/对比度的梯度路径断开。
- 优化器初始state为空，所有UAPC参数按原weight/bias规则分组，lr保持0.01；诊断前端/检测器相对更新量约0.000354/0.001728。此短检查不能预测正式训练收益，不据此改分组学习率、冻结或warmup。
- 诊断的一次更新使用现有验证脚本的梯度裁剪，不推进scheduler/warmup；不是一次正式训练轮次。短验证batch2与workers0仅为诊断，正式配置仍batch16、workers8。

完整UAPC开启颜色时仍执行原公式，原完整实验配置未改。最终训练收益需要用同一测试协议比较，不因本次短验证通过而预判颜色是负面来源。
