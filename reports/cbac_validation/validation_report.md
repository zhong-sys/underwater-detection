# CBAC 必要验证

- device: `cuda:1`
- weight: `D:\yolo-ce\ultralytics\runs\detect\runs\train\baseline_exp_25-109\weights\best.pt`
- enabled=false 前向最大差值: `0.000e+00`
- enabled=false 损失最大差值: `0.000e+00`
- 恒等扰动 CBAC: `1.348e-08`
- 特征/预测候选数一致: `True`
- appearance-pair lambda=0 双视图损失有限: `True`
- 参考特征最大梯度: `0.000e+00`
- 扰动特征最大梯度: `3.104e-05`
- AMP 单步损失有限: `True`
- AMP 单步梯度有限: `True`
- AMP 基线梯度有限: `False`（非有限参数: `['model.0.conv.weight']`）
- FP32 单步损失/梯度有限: `True` / `True`
- AMP 单步耗时: `0.708s`
- AMP 峰值显存: `2949.8 MiB`

完整数值见 `summary.json`。
