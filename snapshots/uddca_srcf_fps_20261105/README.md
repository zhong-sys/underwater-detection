# UDDCA + SRCF + FPS-v2：AutoDL 实验归档

这里保存 DUO、URPC2021 工作在 AutoDL 上实际使用的代码快照、训练记录、测试结果和权重索引。实验快照截至 **2026-11-05**，于 2026-12-19 整理上传。复现实验时，请进入本目录的 [project/](project/)。旧版根目录文件保留在 [历史提交](https://github.com/zhong-sys/underwater-detection/tree/c2f3fba878ff723e85e6d88d884a11f920e13c4a) 中。

源码从已核验的服务器备份逐文件提取，保持原文件内容。没有重新训练、修改权重、重划数据集或补造实验结果。

## 文件入口

| 内容 | 位置 |
|---|---|
| 实际使用的本地定制 Ultralytics、模型配置、训练/评测脚本 | [project/](project/) |
| 5 个消融、8 个对比模型及 4 组模块比较的测试 mAP | [results/experiment_results.csv](results/experiment_results.csv) |
| 全部 50 个最佳权重的实验路径、参数和校验值 | [results/all_50_weights.csv](results/all_50_weights.csv) |
| 各实验原始训练参数和每轮验证曲线数值 | `project/runs/`，以及 `project/ultralytics/runs/` |
| 原始测试 JSON（含未四舍五入数值、测试口径及类别指标） | [project/reports/paper_test_results/raw/](project/reports/paper_test_results/raw/) |
| 精确环境版本和 Linux 依赖清单 | [environment/](environment/) |
| 原数据划分、图像/标注文件路径与 SHA256 | [data/](data/) |
| Grad-CAM 脚本、匹配目标和尺寸核验记录 | [visualization/](visualization/) |
| 源文件来源与校验值 | [provenance/source_files_sha256.csv](provenance/source_files_sha256.csv) |
| Release 附件和校验值 | [release_assets.json](release_assets.json)、[SHA256SUMS.release.txt](SHA256SUMS.release.txt) |

## 权重和图片下载

大文件放在 [对应 Release](https://github.com/zhong-sys/underwater-detection/releases/tag/uddca-srcf-fps-autodl-20261105)，不写入普通 Git 历史：

- `experiment-weights-50.zip`：50 个最佳权重，保留原实验相对路径，并附训练参数及结果记录。历史试跑和中止权重也如实保留，并非 50 个权重全部属于正式论文结果。
- `selected-figures-14-scenes.zip`：DUO 8 组、URPC2021 6 组，共 84 张最终选定单图；含原图、GT、YOLO11n/完整方法的检测图与 Grad-CAM。
- `training-console-logs.zip`：原训练与测试控制台日志，用于核对早停、实验中止和实际执行参数。
- `SHA256SUMS.txt`：以上附件的 SHA256。

权重包解压到 `project/` 后，模型恢复到原来的相对路径，例如：

```text
project/runs/strict_duo_torch201_remaining_20261031_004931/exp126_duo_fps/weights/best.pt
project/runs/strict_urpc_torch201_urpc_20261031_102345/exp151_urpc_fps/weights/best.pt
```

按用户选择，**本次不上传两个完整数据集**。`data/` 提供 train/val/test 清单及每个文件的大小、SHA256；复现需要自行提供对应原始图片和标注。独立的 FPS 推理测速材料也未纳入本次归档；本页 FPS 指训练策略。

## 三个模块与实际设置

| 模块 | 原始实现 |
|---|---|
| UDDCA | [uddca.py](project/ultralytics/nn/modules/uddca.py)，主要为 `UDDCAConv` 和 `CSP_UDDCAConv` |
| SRCF | [srcf.py](project/ultralytics/nn/modules/srcf.py)，`SRCF` |
| FPS-v2 | [loss.py](project/ultralytics/utils/loss.py)，`v8DetectionLoss` 内的 FPS 筛选、采样、预热与附加损失 |

完整方法配置：[yolo11n-uddca-srcf-p5p4-only-fps.yaml](project/yolo11n-uddca-srcf-p5p4-only-fps.yaml)。UDDCA 位于 P2+P3，SRCF 位于 P5→P4。FPS 的实际配置及完整方法权重内保存的配置为：

```yaml
fps:
  enabled: true
  variant: v2
  lambda: 0.1
  min_score: 0.25
  iou_thr: 0.1
  safe_region_scale: 1.5
  per_level_k: 32
  per_class_k: 8
  warmup_start: 10
  warmup_end: 30
```

`lambda=0.1` 为目标权重，预热阶段按因子缩放。FPS-only 使用同样的 FPS-v2 参数。原始 `loss.py` 还保留其他分支，不代表这些分支用于本页正式结果。

## 已核验的测试结果

下表单位均为百分比，保留两位小数；测试 JSON 保留完整精度。这里使用统一 PyTorch 2.0.1 环境后的实验，未混入原服务器旧结果。

| 方案 | DUO mAP50 | DUO mAP50–95 | URPC mAP50 | URPC mAP50–95 |
|---|---:|---:|---:|---:|
| YOLO11n 基线 | 85.21 | 65.90 | 82.22 | 48.51 |
| +UDDCA | 85.49 | 67.35 | 82.90 | 49.48 |
| +SRCF | 85.21 | 66.18 | 82.52 | 49.19 |
| +FPS | 85.29 | 66.42 | 82.35 | 48.49 |
| +UDDCA+SRCF | 86.51 | 67.96 | 82.90 | 49.73 |
| +UDDCA+SRCF+FPS | 86.98 | 68.09 | 83.31 | 49.56 |

8 个对比模型为 YOLO11n、YOLOv8n、YOLOv10n、RT-DETR-L、Faster R-CNN、DUCNet、FEB-YOLO、YOLO-CE，两个数据集的逐项结果见汇总 CSV。

用户指定的四个补充比较均属于 DUO：

| 模块方案 | mAP50 | mAP50–95 |
|---|---:|---:|
| DCAConv | 85.89 | 67.59 |
| UDDCA | 85.49 | 67.35 |
| DCAConv+SRCF | 86.39 | 67.64 |
| UDDCA+SRCF | 86.51 | 67.96 |

全骨干和位置实验另外保存在原始记录中，不将它们替代上述四个补充比较。

## 环境与复现

主实验环境：Python 3.9.25、PyTorch 2.0.1、torchvision 0.15.2、CUDA 11.7、NumPy 1.26.4。GPU 为 RTX 3090。实际包版本以 `environment/environment_2.json` 为准；MMDetection 使用独立环境 `environment_3.json`，其中 MMDetection 3.3.0、MMCV 2.1.0、MMEngine 0.10.7 需要匹配其二进制依赖。

Linux 依赖清单排除了 Windows 专用包、本地路径依赖和 torch/torchvision。请先按环境清单配置 PyTorch，再按所用框架安装其余依赖；不要把两个框架环境直接合并。原始冻结清单保留用于追溯。

先进入项目快照并确认加载的是这里的定制包：

```bash
cd snapshots/uddca_srcf_fps_20261105/project
PYTHONPATH="$PWD" python -c "import ultralytics; print(ultralytics.__file__)"
```

将数据放到实际存放位置，复制对应数据集 YAML 后仅调整其中 `path`，保持类别与划分不变。原始 YAML、`args.yaml` 和日志中的 Windows/AutoDL 路径作为历史记录保留，没有静默改写。

原评测入口可显式传入权重、数据 YAML 和包路径：

```bash
PYTHONPATH="$PWD" python tools/evaluate_paper_test.py \
  --model runs/strict_duo_torch201_remaining_20261031_004931/exp126_duo_fps/weights/best.pt \
  --data /your/path/duo.yaml \
  --source-root "$PWD" --device 0 --name reproduced_duo_full
```

这条命令会执行测试；本次归档过程未执行它。DUCNet、FEB-YOLO 使用其各自保留的源码目录，Faster R-CNN 使用保留的 MMDetection 配置与独立环境。

训练参数应按具体实验的 `args.yaml` 和原始入口核对。主完整方法记录为 SGD、batch=16、imgsz=640、最大 300 轮、seed=42、`pretrained=False`、`resume=False`、`close_mosaic=10`。原始历史对比模型的初始化记录同样保留，不能全部改写为随机初始化。后续新训练从独立 YAML 随机初始化并新建优化器，除非用户另行明确指定预训练或续训。

## 记录限制

- `results.csv` 为训练/验证记录，不能直接当作 test 指标。
- 原评测脚本的 `trained_epochs` 取自设定的最大轮数；实际训练长度请看 `results.csv`。较少轮数可能是早停，也可能是中止，需结合日志判断。
- 50 个权重中 45 个关联到独立测试 JSON；其余 5 个历史试跑没有匹配的测试 JSON，清单如实保留。
- Faster R-CNN 的数值来自 MMDetection COCO evaluator，指标汇总口径与 YOLO 有差异。
- 单次种子结果不支持“显著优于”“证明协同机制”或把差异直接归因为随机波动。
- 原文件与本次整理资料通过路径区分；旧报告文字作为历史材料保留，本页和测试 JSON 是本次归档的索引依据。

第三方源码保留各自来源和许可证；本归档不重新声明其许可。Ultralytics 派生代码按其原有 AGPL-3.0 许可处理。
