# AutoDL 迁移包

原项目、数据集与 Windows 环境均只读。没有训练、推理、评测或安装依赖。

## 内容与解压

- 01_project_code.zip：原样保留根目录 Python/YAML、完整本地 ultralytics（含自定义模块）、tools、configs。
- 02_dataset_DUO_811.zip、03_dataset_URPC2021.zip：各自只打包一次；保留现有 train/val/test 与附带划分记录，排除缓存。
- 04_weights_and_records.zip：DUO exp92（YOLO11n）/exp109（UDDCA+SRCF），URPC2021 exp152/exp150；FPS 完整方案为 DUO exp126、URPC2021 exp151，均 seed42；保留 best.pt、last.pt、args.yaml、results.csv；另含 yolo11n.pt 初始权重。
- 05_migration_support.zip：版本导出、Linux 清单、独立 Linux 数据配置、清单与验证报告。
- 排除数据与权重在代码包中的重复副本、runs 历史输出、reports、缓存、IDE/代理配置、论文 PDF、LUOD-YOLO 和 baselines 第三方仓库。后两者不是这六个模型的源码来源。
- Windows Conda 环境本体没有复制或打包；conda JSON 仅为版本参考，不可用于 Linux 直接恢复。

把五个 ZIP 和 SHA256SUMS.txt 上传到同一个目录；下列命令只解压和安装依赖，不启动训练：

```bash
mkdir -p /root/autodl-tmp
for z in 01_project_code.zip 02_dataset_DUO_811.zip 03_dataset_URPC2021.zip 04_weights_and_records.zip 05_migration_support.zip; do
    unzip -q "$z" -d /root/autodl-tmp
done
cd /root/autodl-tmp/yolo-ce
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export YOLO_AUTOINSTALL=false
python -m pip install --no-deps -r migration/requirements-linux.txt
```

Linux 清单以源环境 Python 3.9.25 为基础。AutoDL 应使用兼容的 Python 版本；更换 Python 时需重新确认 wheel 可用性。
torch/torchvision 使用 AutoDL 现有版本，不在安装清单中；源版本仅在参考文件记录（1.13.1+cu117 / 0.14.1+cu117）。
使用 --no-deps 避免 pip 间接安装/替换 torch；清单保留其余可移植的已安装依赖。
不从 PyPI 安装 ultralytics，确保实际导入随包的自定义源码。
mmcv-full（无本地源码导入，且与 CUDA ABI 绑定）、torchaudio（非检测依赖）、旧 thop（与 ultralytics-thop 同名模块冲突）与安装工具仅保留版本记录。
Windows 专用包及本地路径依赖均从 Linux 清单过滤；详细原因见 dependency_adjustments.json。
OpenCV 改为 4.11.0.86：源环境 4.13.0.92 声明要求 NumPy>=2，与现有 NumPy 1.26.4 冲突。
兼容版本元数据来源：https://pypi.org/pypi/opencv-python/4.11.0.86/json 。此次未实际执行 Linux 安装验证。

原始脚本、args.yaml 与根目录数据 YAML 中的 Windows 路径原样保留，作为历史记录。不要直接运行带硬编码路径的 train.py。
独立配置 migration/duo.autodl.yaml、migration/urpc2021.autodl.yaml 指向 /root/autodl-tmp/datasets；使用其他解压位置时，只调整这些迁移副本的 path。
模型参数、类别、imgsz、batch、epoch 与数据划分均未改动。
last.pt 原样保留；是否可 resume 取决于原 checkpoint 是否保留 optimizer 状态，不能把导出的 last.pt 视为可续训保证。

迁移后的最小导入核查（由用户在 AutoDL 执行，本次未运行）：

```bash
python -c "import torch, torchvision, ultralytics; print(torch.__version__, torchvision.__version__); print(ultralytics.__file__); from ultralytics.nn.modules import CSP_UDDCAConv, SRCF; print('custom modules OK')"
```

需要评测时使用已有入口 test.py，并明确传 --model、--data、--split、--device；本次不执行。
例如 DUO 改进模型的权重位于 ultralytics/runs/detect/runs/train/baseline_exp_25-109/weights/best.pt，对应 migration/duo.autodl.yaml。

## 完整性

文件级来源、原始大小和 SHA256 见各 ZIP 对应的 .manifest.csv（外置清单）。
verification.json 记录 ZIP CRC/文件名/内容 SHA256 校验、源文件大小/mtime 稳定性、划分数量与缺失标签。
SHA256SUMS.txt 用于上传后核对五个压缩包：在压缩包目录运行 `sha256sum -c SHA256SUMS.txt`。
未修改模块，因此没有模块设计或二次代码审视变更。

FPS 方案补充：包含 utils/loss.py 中 FPS-v2/v3 实现、所有 FPS YAML 与已有训练/分析脚本。主权重使用 exp126/exp151 的 FPS-v2 配置；其他 FPS 变体源码保留，不混入其消融权重。
