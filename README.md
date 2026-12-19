# 水下目标检测 · UDDCA + SRCF + FPS-v2

这里保存 DUO 和 URPC2021 的训练代码、实验结果及复现材料。请从 [实验归档](snapshots/uddca_srcf_fps_20261105/) 开始，在其中的 `project/` 目录运行脚本。

| 内容 | 入口 |
| --- | --- |
| 定制版 Ultralytics、模型配置、训练和评测脚本 | [项目代码](snapshots/uddca_srcf_fps_20261105/project/) |
| 消融、对比和补充实验 | [测试结果表](snapshots/uddca_srcf_fps_20261105/results/experiment_results.csv) |
| 50 个权重的路径与校验值 | [权重索引](snapshots/uddca_srcf_fps_20261105/results/all_50_weights.csv) |
| 权重、可视化图片、训练日志 | [下载 Release 附件](https://github.com/zhong-sys/underwater-detection/releases/tag/uddca-srcf-fps-autodl-20261105) |
| 数据划分和依赖版本 | [划分清单](snapshots/uddca_srcf_fps_20261105/data/) · [运行环境](snapshots/uddca_srcf_fps_20261105/environment/) |

完整数据集需另行准备。请按归档说明将权重解压到 `project/`，并核对校验值。
