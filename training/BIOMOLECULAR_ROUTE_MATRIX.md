# CellGemma、Protenix 与结构基线的路线矩阵

CellGemma 和 Protenix 是相邻的生物学基础模型，不是同一个后端。Protenix 继续负责三维结构。CellGemma 负责细胞受到扰动后的转录响应。本仓库的 `training/` 吸收它的数据治理和实验设计，不吸收 Gemma 的 decoder 堆叠。

事实来源见 [cellgemma/CELLGEMMA_INDEX.md](../cellgemma/CELLGEMMA_INDEX.md)。下面凡是 CellGemma 的数字，都来自 2026-12-01 的发布说明、model card 和技术报告。

## 三个层级

| 层级 | 对象 | 输入 | 输出 | 现在放在哪里 |
| --- | --- | --- | --- | --- |
| 结构 | 蛋白质和复合物 | 序列、MSA、模板、原子特征 | 坐标、置信度 | `training/backends/protenix/` |
| 细胞响应 | 单细胞转录状态 | top 1,000 基因的 cell sentence，加上药物 SMILES 或基因/细胞因子描述 | 相对群体平均响应的残差 DEG，再由数据集自己的 decoder 变成连续表达 | 本文件和 `cellgemma/`，没有训练后端 |
| 结构基线的放大 | 同一套结构模型 | 固定或放大的结构数据 | 同一套结构指标 | `training/configs/scaling/ladder.yaml`，S0 是 368.48M 的公开 v1 |

14B 仍然不是当前集群上的训练目标。S0 到 S2 先用 Protenix-v1 的宽度阶梯验证数据和计算，再谈更大的结构模型。OpenDDE-v2 是另一个 1B 的 all-atom 共折叠和设计候选，事实和许可见 [opendde/OPENDDE_INDEX.md](../opendde/OPENDDE_INDEX.md)。它不替换 `training/` 的训练引擎。

## 可复用、不可照搬

| CellGemma 的做法 | 归类 | 在本仓库里怎么用 |
| --- | --- | --- |
| 每个基因一个 token，序列最多压到约五分之一 | 表示方法可借鉴，架构不可搬 | 结构侧以后单独研究残基、原子、链的原生单位。Pairformer、三角形更新和 diffusion 仍然负责几何，token 不能代替坐标 |
| Cell sentence：归一化后按表达量排序的 top 1,000 基因 | 细胞模块自己的输入 | 不写入 Protenix 的 `input_feature_dict` |
| 预测相对 mean-shift 的残差，而不是整份表达 | 训练目标可借鉴，公式不可照搬 | 结构残差必须先处理旋转、平移、链置换和对称性，放在局部 frame、二面角或 pairwise geometry 里。不能对原始坐标做减法 |
| 组合扰动用单扰动线性加和当 baseline，模型学非加和项 | 训练方法可复用 | 可作为以后复杂体或配体任务的对照：先验结构或模板当 baseline，模型只学偏差 |
| Continued pre-training，再做扰动 SFT | 训练阶段的命名可复用，现在还不能跑起来 | 配置里已有 `continue_pretrain` 和 `finetune` 两个模式名。它们只决定初始化方式。`build_train_step_kwargs` 传给 Protenix 的 `mode` 始终是 `"train"`，默认 backend 也不构造全模型。按这两行配置不会跑完两阶段训练 |
| 共享表示，每个 assay 一个小 decoder | 训练方法可复用 | 对应 `finetuning/` 的任务头和评测适配。结构主干只有一个，不同任务不共用一个输出标定 |
| 按数据质量和任务重要性改变采样倍数，而不是均匀乱抽 | 训练方法可复用 | `sample_quality_weighted` 按置信度分组抽样。缺置信度的蒸馏样本权重为 0。倍数仍是实验变量 |
| 固定架构，数据抽 5%、10%、25%、100%，并分开记录扰动覆盖和 cell line 覆盖 | 实验设计可复用 | `nested_data_fraction` 用同一洗牌按 `structure_group_id` 取整组前缀。这是数据 scaling，不是参数 scaling |
| 8B / 4.5B 的 Gemma 4 堆叠、sliding window、PLE | 架构不复用 | 不把 decoder-only 语言模型换成 Protenix 的 Pairformer |
| 官方 CPT/SFT 训练代码 | 不能当作已公开的训练框架 | Code availability 只列出推理代码、权重、tokenizer 和 decoder。训练循环仍以本仓库的 `training/` 和 Protenix 上游为准 |

## 明确分开的边界

- Protenix 的损失仍是扩散、distogram、键长和置信度。CellGemma 的损失是残差基因序列的下一个 token。
- CellGemma 的输出不能当作结构蒸馏标签。两者预测的不是同一个量。
- ExpressionDecoder 按数据集分开，技术报告和 model card 都写明不同 assay 的归一化不能混用。结构任务头同样不能拿一个亲和力头去报三维坐标。
- 发布说明里的湿实验是甲状腺癌细胞系上的 GPNMB CAR T 增敏，用来说明预测可以进实验室。它不是已经证明的通用疗法，也不证明结构模型会更好。

## 结构侧接下来要单独做的实验

这些实验仍在 Protenix-v1 上做，模型、数据和计算一次只变一个因素。

1. 数据量：固定 368M，使用 5%、10%、25%、50%、100% 的同一份结构清单。
2. 数据质量：实验结构、高置信度预测结构、不同分辨率、不同家族覆盖分开比。
3. 任务：只训结构，对照结构加下游任务头的混合训练。
4. 模型：固定数据，沿阶梯 S0–S4 走。S0–S2 的声明策略是 DDP（S1 为 DDP 加 checkpointing），S3 的目标是 2B，声明策略是 FSDP，S4 才是 FSDP 加 pair sharding。当前能通过校验的 `TrainingConfig` 只接受 DDP，S3 的 FSDP 还不是可运行的 trainer。
5. 计算：记下累计 FLOPs、样本数、step time、峰值显存、验证损失，以及序列簇外、复合物和配体结合的结构指标。

CellGemma 已经做了第 1 类和第 2 类里的扰动覆盖实验，没有做第 4 类的参数阶梯。所以它证明的是数据 scaling 的做法，不是 8B 或 14B 结构模型一定更好。

## OpenDDE-v2 放在哪一层

OpenDDE-v2 和 Protenix 都是 all-atom 共折叠，不是 CellGemma 那种转录响应模型。官方 `docs/supported_models.md` 写明 v2 有 1,021,060,914 个参数，`c_s = c_z = 512`，diffusion pair 宽度 256，wwPDB cutoff 是 2025-06-30。v1 是 655,791,538 个参数，cutoff 是 2021-09-30，代码和 v1 权重是 Apache-2.0。v2 权重 `opendde_v2.pt` 和设计用的 `opendde_v2_co.pt` 适用 OpenDDE-v2 Community License。

| 用途 | 用谁 | 原因 |
| --- | --- | --- |
| 可扩展的结构训练、断点、数据清单 | Protenix 上游加本仓库 `training/` | OpenDDE 公开的 `runner/finetune.py` 只有单设备的 `diffusion` 和 `all` 两种范围，默认 distogram 权重 0.03，保存的是推理用权重，不是 optimizer、EMA 和 sampler 的完整恢复 |
| 距离约束共折叠和 binder 骨架设计的对照 | OpenDDE-v2，单独评测 | `distance_constraint` 只在 v2 的 `constraint_embedder` 里。设计位点用 `X` 掩码，序列还要外部 inverse folding。这不是把 Gemma 或 Protenix 换成它 |
| 细胞扰动、甲基化 | CellGemma 那条线 | OpenDDE 不预测基因表达或甲基化 |
| 对外 API、网站或代客建模 | 先不要用 v2 权重 | Community License 把这类用途算作 External Model Service，需要和 Aureka 的书面协议或临时授权 |

外部排行榜上的 DockQ 和设计通过率还没有在本仓库重跑。v2 的训练截止比 Protenix-v1 的 2021-09-30 晚，排名不能单独当成架构优势。抗体界面几何好，也不等于结合特异性或亲和力。

下一步是同一测试集上的结构预测对照，以及把 OpenDDE 的微调限制记在评测说明里。不在这里新建一套 1B 训练工程，也不把 v2 权重合进 Protenix 的初始化。
