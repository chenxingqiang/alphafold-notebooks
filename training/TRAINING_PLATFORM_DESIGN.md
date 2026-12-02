# 结构训练平台设计（WP0 / WP1a）

> 状态: 契约已落地（Design → Development → Testing）
> 对应实现: [`training/`](../training/)，测试: [`training/tests/`](../training/tests/)
> 上游版本基线: [bytedance/Protenix](https://github.com/bytedance/Protenix) `85767b811c40ed46e73a9b39519cf6bfca8701ba`（2026-09-21）
> 本文件是结构训练入口。下游任务头与 AF3 权重层仍在 [`finetuning/`](../finetuning/)。

---

## 1. 背景：现有微调框架接不上结构训练

仓库已有算法 Notebook、AF3 权重工具和面向下游标签的 `Trainer`。三条已核对的缺口决定了这次的边界：

1. [`finetuning/data/datasets.py`](../finetuning/data/datasets.py) 对 `.pdb` / `.cif` 只返回 `{"path": path}`，没有原子、残基、MSA、pair 或 diffusion 特征。
2. [`finetuning/trainers/trainer.py`](../finetuning/trainers/trainer.py) 假定 `model(**batch)` 返回带 `loss` 的字典。Protenix `Protenix.forward` 接收 `input_feature_dict`、`label_full_dict`、`label_dict`，并返回 `(pred_dict, label_dict, log_dict)`。损失由 `ProtenixLoss` 在模型外计算（`runner/train.py` 的 `get_loss`）。
3. [`finetuning/af3/finetuner.py`](../finetuning/af3/finetuner.py) 管理 405 项参数、二进制权重和 LoRA。[`AF3_WEIGHTS_FINETUNING_DESIGN.md`](../alphafold3/AF3_WEIGHTS_FINETUNING_DESIGN.md) 写明前向和训练 step 不是那一层的目标。

因此结构训练放在新的 `training/` 包里。`finetuning/` 的任务注册、任务头和 AF3 权重工具保持原语义。

上游 `configs/configs_base.py` 在该 commit 上的公开默认值：

| 字段 | 值 |
|------|----|
| `c_s` | 384 |
| `c_z` | 128 |
| MSA `c_m` | 64 |
| Pairformer `n_blocks` | 48（`GlobalConfigValue("n_blocks")`） |
| 训练 dtype | bf16 |

`configs/configs_model_type.py` 里两个不能混用的事实：

- `protenix_base_default_v1.0.0`：368.48M，wwPDB cutoff **2021-09-30**。模板模块 `n_blocks` 覆盖为 2，`N_cycle` 为 10。Scaling 对照用这一份。
- `protenix_base_20250630_v1.0.0`：参数量相同，cutoff 是 **2025-06-30**。它是数据刷新，不是更大的模型。
- `protenix-v2`：`c_z` 256、MSA `c_m` 128、`hidden_scale_up=True`，文档参数量 464.44M。只记录架构差。权重和教师标签都拒绝。

`protenix/utils/training.py` 的 `get_optimizer` 在 `use_adamw=True` 时调用 `get_adamw`，后者不读取 `finetune_params_with_substring`。本仓库先按策略设置 `requires_grad`，再把分组结果交给 AdamW。

---

## 2. 合规

沿用 AF3 权重设计里的硬约束，并加上 Protenix 权重的公开边界：

1. AlphaFold 3 的输出不能作为竞争性结构模型的蒸馏标签。教师名 `alphafold3`、`alphafold-3`、`af3` 在样本校验时失败。
2. Protenix-v2 权重按上游说明不可自由再分发。教师名或初始化来源 `protenix-v2` / `protenix_v2` 失败。
3. 第一阶段初始化只接受公开的 `protenix_base_default_v1.0.0` 这一档身份。代码许可按上游 Apache-2.0 记录在模型卡里。
4. 每条样本都要有 `license_id`。实验样本的教师字段必须为空。蒸馏样本必须同时有教师、版本、置信度和许可证。

校验入口是 `training.data.policy.validate_sample` 与 `validate_weight_source`。

---

## 3. 目标与非目标

### 目标

- G1 用 JSONL 表达统一样本清单，字段能往返，且通过来源与许可校验。
- G2 按序列簇的最早发布日期做时间划分，并在复合物会被拆进不同 split 时整组排除。
- G3 给实验样本和蒸馏样本分别计算损失权重。缺失教师置信度的蒸馏样本权重为 0，并单独计数。
- G4 区分 `pretrain`、`continue_pretrain`、`finetune`，并区分 `resume_training` 与 `initialize_from_pretrained`。
- G5 在调用优化器之前完成冻结和参数组。`confidence_only` 要求 diffusion 与 distogram 的损失权重为 0。
- G6 写出可检查的 checkpoint 文件集合与 provenance。
- G7 定义 `StructureBackend.training_step`。Protenix 未安装时给出带 commit 的错误。AF3 与 Boltz 明确未实现。
- G8 用公开 v1 的宽度作为 S0，声明后续宽度阶梯。S0 的锚定估计等于 368,480,000。

### 非目标

- 不下载 PDB、AFDB 或其他结构库，不在本仓库保存结构或 MSA 文件。
- 不把 10K 预处理或八卡 DDP 记成已经完成。那是 WP1b 和 WP2。
- 不实例化 Protenix 全模型，不在测试里跑真实前向。
- 不实现 FSDP、Triton kernel 或 14B 训练。`sfm-kernel/` 只保留延期说明。
- 不在结构训练里实现 LoRA。下游 LoRA 仍用 [`finetuning/modules/lora.py`](../finetuning/modules/lora.py)。
- 不修改 `finetuning/` 的训练语义，也不把 AF2 的 mmCIF 解析器当作 Protenix 特征提取器。

特征生成仍走上游 `scripts/prepare_training_data.py` 与 `protenix/data/pipeline/`。本仓库的清单是这套管线前面的索引和审计层。

---

## 4. 模块

```
training/
├── TRAINING_PLATFORM_DESIGN.md
├── configs/
│   ├── schema.py
│   ├── yaml_util.py
│   ├── models/protenix_base_default_v1.0.0.yaml
│   ├── pretraining/random_init.yaml
│   ├── finetuning/phase1_ddp.yaml
│   └── scaling/ladder.yaml
├── data/
│   ├── manifest.py
│   ├── policy.py
│   ├── splits.py
│   └── quality.py
├── backends/
│   ├── base.py
│   ├── registry.py
│   ├── alphafold3.py
│   ├── boltz.py
│   └── protenix/adapter.py
├── engine/
│   ├── optimizer.py
│   └── checkpoint.py
├── scaling/ladder.py
└── tests/
```

上游只读副本：`protenix/ref-src/protenix-official`，gitlink 固定到第 1 节的 commit。说明见 [`PROTENIX_INDEX.md`](../protenix/PROTENIX_INDEX.md) 与 [`PROTENIX_TRAINING.md`](../protenix/PROTENIX_TRAINING.md)。

---

## 5. 样本清单

`SampleRecord` 是一条训练样本的元数据。规范文本格式是 JSONL，一行一个对象。Parquet 不在本阶段实现。结构文件与 MSA 不进 Git。

嵌套对象与设计示例一致，`from_dict` 同时接受与 dataclass 字段同名的扁平对象。

```json
{
  "sample_id": "pdb_7xyz_chain_A",
  "source": {"type": "experimental", "database": "PDB", "release_date": "2020-01-15"},
  "structure": {"format": "mmcif", "path": "structures/7xyz.cif", "assembly_id": "1"},
  "sequence": {
    "hash": "sha256:abc",
    "cluster_id": "cluster_001",
    "structure_cluster_id": "struct_001"
  },
  "structure_group_id": "7xyz",
  "features": {
    "msa": "msa/7xyz.a3m",
    "template": "templates/7xyz",
    "msa_version": "msa_v1",
    "template_version": "template_v1"
  },
  "quality": {"resolution": 2.1, "confidence": null, "quality_weight": 1.0},
  "provenance": {
    "teacher": null,
    "teacher_version": null,
    "license_id": "PDB-CC0"
  },
  "split": null,
  "dataset_version": "D1"
}
```

`dataset_version` 使用 `D0`、`D1` 这种代号。本阶段只校验格式，不表示这些规模的数据已经备好。

读写函数：`write_jsonl(path, records)`、`read_jsonl(path)`。

---

## 6. 划分

`assign_splits(records, SplitPolicy)` 是纯函数，不改原记录。

序列簇先取成员里最早的 `release_date`：

| 最早发布日期 | split | reason |
|--------------|-------|--------|
| `<= train_cutoff` | `train` | `cluster_train` |
| `train_cutoff < date <= valid_cutoff` | `valid` | `cluster_valid` |
| `> valid_cutoff` | `test` | `cluster_test` |

最早日期落在训练 cutoff 上或之前时，整个序列簇进入 train。这样后发布的同源结构不会进入 valid 或 test。

然后按 `structure_group_id` 检查。一个复合物的成员若会落到多于一个 split，整组改为 `excluded_conflict`，reason 以 `excluded_conflict: structure group` 开头并带上被跨过的 split。同一组、同一初步 split 的成员保持原 split。

`assert_no_homology_leakage` 在同一 `sequence_cluster_id` 同时出现在两个真实 split（不含 `excluded_conflict`）时抛出 `LeakageError`。

`train_cutoff` 必须早于 `valid_cutoff`。公开 v1 基线的已知预训练截止是 2021-09-30；具体实验 cutoff 由调用方写入 `SplitPolicy`，不在划分函数里写死。

---

## 7. 质量权重

单样本损失权重：

- 实验样本：`quality_weight`，kind 为 `experimental`。
- 蒸馏样本：`lambda_d * clip(teacher_confidence, 0, 1) * quality_weight`，kind 为 `distillation`。
- 蒸馏样本的 `teacher_confidence is None`：权重 0，kind 为 `missing_confidence`。

这对应

\[
\mathcal L = \mathcal L_{\mathrm{experimental}} + \lambda_d q_{\mathrm{teacher}} \mathcal L_{\mathrm{distillation}}
\]

\(\lambda_d\) 与实验/蒸馏采样比例是以后的实验变量。`summarize_weights` 返回 `missing_confidence_count`。

进入训练集的蒸馏样本仍须通过第 2 节的校验，因此“缺失置信度”这条权重规则是防御性的：策略层会拒绝这样的样本，权重层把它计为 0。

---

## 8. 训练配置

`TrainingConfig` 由 `training.configs.schema` 校验。

三个模式：

| mode | 初始化 |
|------|--------|
| `pretrain` | 随机初始化。可以 `resume_training`，不能 `initialize_from_pretrained` |
| `continue_pretrain` | 已有权重，或一次 resume |
| `finetune` | 已有权重，或一次 resume |

`resume_training` 与 `initialize_from_pretrained` 不能同时设置。前者恢复优化器、scheduler、step、RNG 和 sampler。后者只读取权重。

本阶段接受的其它取值：

- `backend`: `protenix`
- `optimizer_name`: `adamw`
- `distributed_strategy`: `ddp`（FSDP 留到 WP5）
- `precision`: `bf16` 或 `fp32`
- `strategy`: `full`、`selective`、`confidence_only`

`lora` 直接失败，错误信息指向 `finetuning/modules/lora.py`。

`confidence_only` 要求 `alpha_diffusion == 0` 且 `alpha_distogram == 0`，与上游 `Protenix.__init__` 的断言一致。`selective` 至少有一个 `{pattern, learning_rate}` 组。

配置文件：

- [`configs/models/protenix_base_default_v1.0.0.yaml`](configs/models/protenix_base_default_v1.0.0.yaml)：公开 v1 身份、368.48M、2021-09-30 cutoff、Apache-2.0。
- [`configs/pretraining/random_init.yaml`](configs/pretraining/random_init.yaml)：`pretrain`，两条初始化路径都为空。
- [`configs/finetuning/phase1_ddp.yaml`](configs/finetuning/phase1_ddp.yaml)：8×A800 80GB、DDP、BF16、crop 384、AdamW、EMA 0.999。同一份共享设置下有 `finetune` 与 `continue_pretrain` 两个 profile。这是目标集群配置，不是本机实测。

YAML 读写使用仓库内的小子集解析器（`yaml_util.py`），避免为契约层增加 PyYAML 依赖。

---

## 9. 优化器

`TrainablePolicy` 描述策略。顺序固定：

1. `apply_trainable_policy` 设置 `requires_grad`。`full` 打开全部参数。`selective` 只打开名称包含某个 pattern 的参数。`confidence_only` 只打开名称包含 `confidence` 的参数（对应上游 `confidence_head` 这一命名）。
2. `build_adamw_param_groups` 只收集当前 `requires_grad` 为真的参数。`selective` 按第一个命中的 pattern 分组，并使用该组学习率。
3. 每个组再按 `param.dim() >= 2` 拆成有 weight decay 和无 weight decay 两组。
4. `build_adamw_optimizer` 把这些组交给 `torch.optim.AdamW`。torch 只在调用该函数时导入。

---

## 10. Checkpoint

`checkpoint_files(purpose)` 返回该操作必须出现的文件名。

`resume_training`：

- `model.safetensors`
- `optimizer.pt`
- `scheduler.pt`
- `ema.safetensors`
- `training_state.json`
- `rng_state.pt`
- `sampler_state.pt`
- `config.yaml`
- `data_manifest.json`
- `provenance.json`

`initialize_from_pretrained` 只有 `model.safetensors` 与 `ema.safetensors`。

`write_checkpoint` 按 purpose 写盘。把优化器等 blob 写进 pretrained 目录会失败，避免两条路径混用。权重文件使用 `safetensors.numpy`。优化器、scheduler、RNG、sampler 在本阶段是调用方提供的不透明字节，WP2 再写入真实状态。

`provenance.json` 至少包含：`git_commit`、`upstream_protenix_commit`、`dataset_version`、`model_name`、`parameter_count`、`seed`、`step`。

---

## 11. Backend

`StructureBatch` 携带三份字典和一个可选的 `symmetric_permutation`。

`build_train_step_kwargs(batch, step)` 生成与上游训练调用对齐的参数：

- `input_feature_dict`、`label_full_dict`、`label_dict`
- `mode="train"`（这是 Protenix 的前向模式，不是第 8 节的 `pretrain` / `finetune`）
- `current_step`
- `symmetric_permutation`
- `mc_dropout_apply_rate=0`（与 `runner/train.py` 在 train 模式下的传参一致）

`TrainStepResult` 包含 `loss`、`loss_components`、`label_dict`、`log_dict`。

`ProtenixBackend.training_step`：

1. 导入失败时抛出 `ProtenixNotInstalled`，信息包含上游 commit 和 submodule 路径。
2. 导入成功但尚未装入模型时抛出 `ProtenixModelNotLoaded`。这一步不构造全模型。
3. 模型与 `loss_fn` 都已注入时，调用 `model(**kwargs)`，再调用 `loss_fn(feat_dict=..., pred_dict=..., label_dict=..., mode="train")`。关键字与 `ProtenixLoss.forward` 一致。

`load_pretrained` 先做权重来源校验。v2 在导入之前就被拒绝。

`create_backend("alphafold3")` 与 `create_backend("boltz")` 抛出 `BackendNotImplemented`。

---

## 12. Scaling 阶梯

[`configs/scaling/ladder.yaml`](configs/scaling/ladder.yaml) 声明 S0–S4。S0 绑定公开 v1：官方参数量 368,480,000，`c_z` 128，`c_m` 64，Pairformer 48 层，分布式 DDP。

后续档位只声明目标参数量和宽度，供以后的对照实验使用。它们不是已经训练出的模型，也不是实测参数量。

`estimate_parameter_count(c_z, c_m, pairformer_blocks, c_s=384)` 把 S0 的公开参数量锚定在上述默认宽度上，并让 pair 项随 `c_z^2`、MSA 项随 `c_m * c_z` 变化。它只用来断言“加宽后估计值上升”，不能代替实例化模型后的 `numel()` 统计。

S4 的分布式字段标记为后续的 FSDP 与 pair sharding。本阶段的 `TrainingConfig` 仍只接受 DDP。

---

## 13. 测试

`pytest training/tests`。测试不依赖 GPU，不导入 Protenix 全模型。

覆盖：

- 蒸馏样本缺少许可证、教师、版本或置信度时失败；教师名为 AlphaFold 3 或 Protenix-v2 时失败。
- 实验样本带教师时失败。JSONL 往返保持字段。
- 同一序列簇不会被分进 train 和 test；手造的泄漏分配会被 `LeakageError` 抓住。
- 跨 cutoff 的复合物为 `excluded_conflict` 并在 reason 里说明。
- 低置信度蒸馏权重大于缺失置信度、小于高置信度。
- AdamW 分组只包含 `requires_grad` 参数，子串组使用各自的学习率，二维参数才有 weight decay。
- `confidence_only` 在损失权重非 0 时失败。
- resume 文件集包含 `optimizer.pt` 与 `rng_state.pt`；pretrained init 文件集不包含它们。
- 假后端收到的 step 参数含三份字典、`mode="train"` 和 `current_step`。
- 默认 `ProtenixBackend.training_step` 在当前环境抛出 `ProtenixNotInstalled`。
- S0 估计值等于 368,480,000，阶梯上的宽度估计严格递增。
- submodule checkout、`.gitmodules` 与 gitlink 都指向同一 commit。

---

## 14. 后续工作包

| 工作包 | 内容 |
|--------|------|
| WP1b-a | 已落地：固定脚本的预处理命令、indices 行到清单、训练 batch 的特征键校验。不执行预处理 |
| WP1b-b | 在仓库外设置 `PROTENIX_ROOT_DIR`，用 `--full --version 2024.05.22` 取得官方训练包，再把基线索引读成清单。新结构才重跑预处理 |
| WP2a | 已落地：step 循环、EMA 数值更新、`torchrun` 参数、以及固定 checkout 的导入探测。不构造全模型 |
| WP2b | 真正的 Protenix 前向、损失反传、单进程数值回归、八卡 DDP。step time 只在目标集群记录 |
| WP4 | 368M → 500M → 700M → 1B 的实测参数量、显存和验证指标 |
| WP5 | FSDP 与 SFM-Kernel。优化目标是完整模型 step time |
