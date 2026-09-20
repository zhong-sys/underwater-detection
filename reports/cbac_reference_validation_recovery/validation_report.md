# CBAC reference-only 验证

验证基于 DUO validation 的真实 batch，模型参数从 exp183 对应结构重新初始化；未启动完整训练。

## 损失路径

| 模式 | 检测 criterion 调用次数 | 配对前向 batch | 公式差值 | 结果 |
|---|---:|---:|---:|---|
| both, lambda=0.1 | 2 | 2B | 0 | 有限 |
| reference_only, lambda=0 | 1 | 2B | 0 | 有限 |
| reference_only, lambda=0.1 | 1 | 2B | 0 | 有限 |

`both` 与 exp183 原公式逐值一致。`reference_only` 使用完整参考检测损失加实例一致性项，没有调用扰动视图检测 criterion。

恒等检查确认参考特征 detach、增强特征保留梯度，候选点与分类特征顺序一致（5292 个候选点）。

## AMP 短程更新

使用实际 DetectionTrainer、autocast、GradScaler、梯度累积和 optimizer.step 路径：

| 模式 | 更新机会 | 成功更新 | 跳过更新 | 首次有限梯度 scale | 参数始终有限 |
|---|---:|---:|---:|---:|---|
| reference-pair | 9 | 2 | 7 | 512 | 是 |
| reference-consistency | 8 | 2 | 6 | 1024 | 是 |

两组均在 scaler 降低后恢复连续有效更新。非有限梯度来自初始 AMP scale 阶段，未使用 `nan_to_num` 或跳过损失的方式掩盖。

## 未覆盖

尚未进行完整训练、长期收敛、多卡 DDP 和 validation/test 指标比较。
