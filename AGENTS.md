# AGENTS.md

## Mandatory custom-module integration audit

Every module design or modification must pass the following three audits before implementation and again during the required second review:

1. Feature-space compatibility: compare source and destination feature shape, channels, scale, mean/std, activation range, and semantic level. Do not transplant a module into a new network without checking distribution mismatch. If needed, evaluate a lightweight adapter such as an MLP/1x1 projection, low-rank adapter, or cross-attention for cross-modal/cross-scale fusion, and verify that it preserves the intended identity or residual behavior.
2. Optimization compatibility: do not assume one learning rate fits the backbone, pretrained modules, adapters, and newly initialized modules. Inspect parameter-group gradient norms or update magnitudes, and explicitly consider grouped learning rates, freeze/warmup choices, and optimizer-state initialization before attributing failure to the module mechanism.
3. Normalization/activation stacking: count consecutive BN/normalization and activation layers around every fusion or concatenation point. Avoid redundant distribution compression; normally keep one justified normalization/activation at the fusion boundary. Preserve pretrained layers unless a controlled ablation justifies removing or relocating them, and recheck train/eval statistics and identity/residual behavior after changes.

## 项目说明

这是一个 YOLO / Python 项目。Codex 在修改代码前，需要先阅读项目结构，确认入口文件、配置文件、训练脚本、推理脚本和依赖文件。

## 工作规则

- 默认使用中文回答。
- 探索项目前，先简要说明准备查看哪些内容以及目的。
- 回答优先简洁、直接，先给结论，再补充必要细节。
- 提出新的研究想法、模块机制或实验方向时，除非用户明确要求不检索，优先使用当前可用的 GitHub 检索连接器查找相关仓库、代码实现、Issue、PR 或复现信息，再结合当前项目版本与可复现性判断。
- 修改文件前，先说明准备修改哪些文件和原因。
- 创建和删除新的模块文件前，必须先询问用户并获得确认；未经确认时优先修改已有模块或提出方案。
- 尽量最小化改动，优先做与当前任务直接相关的局部修改，避免无关重构。
- 执行任务严格遵循最小修改原则：能只改一行就只改一行，不浪费资源，不做额外或多余的工作，避免项目变得臃肿、混乱。
- 优先使用项目已有的代码风格、配置方式和命令入口。
- 方案设计优先轻量化，避免为了小问题引入复杂抽象、新框架或重依赖。
- 不要随意删除数据集、权重文件、训练结果，以及 `runs/`、`datasets/`、`weights/` 等目录。
- 不要随意更改数据集路径，除非用户明确要求。
- 涉及训练、推理、评估时，先确认使用哪个配置文件。
- 涉及模型权重、数据集 YAML、类别名称、图片尺寸、batch size、epoch 等训练参数时，修改前先说明影响范围。
- 修改 Python 代码后，优先运行最小验证命令，不要直接启动长时间训练。
- 如果需要安装新依赖，先说明原因，并等待用户确认。
- 如果发现报错，先定位原因，再给出修复方案。

## 模型使用策略

- 复杂方案分析、模块二次审视、论文创新点论证、实验取舍和问题定位等推理阶段，使用 `gpt-5.6-sol`，设置 `reasoning_effort = "high"`。
- 完成推理、方案已经确定并进入具体代码修改、脚本编写、测试和结果整理阶段后，切换到 `gpt-5.6-luna`，设置 `reasoning_effort = "max"`而且要fast模式，以节省额度。
- 同一任务同时包含推理和实施时，先用 `gpt-5.6-sol` 完成必要分析，再用 `gpt-5.6-luna` 执行实施；简单问答和低风险局部修改继续使用默认普通模型。
- 切换模型前简要说明切换原因和预期收益；如果当前任务不需要高推理模型，不要强行切换。

## 完成后输出

完成任务后，输出内容应包括：

1. 改了什么。
2. 没改什么；如有必要，说明原因。
3. 如何验证结果，包括命令、文件位置或需要手动检查的点。
4. 如果涉及模块代码，提交后必须二次审视，并列出发现的隐患及修复方案。

## 模块二次审视

写完一个模块代码后，需要重新通读并检查：

- 门控是否会退化或崩溃。
- 物理可解释性是否站得住。
- 各分支初始化时是否尽量等价于恒等映射。
- 梯度路径是否独立、清晰，避免互相冲突。
- 边界条件行为是否合理，尤其是 `s -> 0` 和 `s -> 1`。
- 如发现隐患，先给出定位和影响范围，再给出修复方案。
