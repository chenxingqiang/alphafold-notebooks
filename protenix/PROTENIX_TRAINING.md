# Protenix 训练对照

本文说明 `training/backends/protenix/` 要接住的上游调用，对应 commit `85767b811c40ed46e73a9b39519cf6bfca8701ba`。WP2 才把这些调用接到真实权重上。当前骨架在上游未安装时抛出 `ProtenixNotInstalled`。

## 基线选择

Scaling 和继续训练的默认身份是 `protenix_base_default_v1.0.0`：

- 文档参数量 368.48M。
- wwPDB cutoff 2021-09-30。
- 相对 `configs_base.py`，该模型把 template `n_blocks` 设为 2，`N_cycle` 设为 10。

`protenix_base_20250630_v1.0.0` 参数量相同，cutoff 是 2025-06-30。比较模型容量时不用它代替 v1.0.0，否则数据截止和模型大小会混在一起。

`protenix-v2` 把 `c_z` 从 128 提到 256，MSA `c_m` 提到 128，并打开 `hidden_scale_up`。架构差记录在 scaling ladder 的说明里。`validate_weight_source` 拒绝把它当作教师或初始化权重。

## 一次训练 step

`runner/train.py` 在 train 模式下的调用是：

```python
pred_dict, label_dict, log_dict = model(
    input_feature_dict=batch["input_feature_dict"],
    label_dict=batch["label_dict"],
    label_full_dict=batch["label_full_dict"],
    mode="train",
    current_step=step,
    symmetric_permutation=symmetric_permutation,
    mc_dropout_apply_rate=0,
)
loss, loss_dict = loss_fn(
    feat_dict=batch["input_feature_dict"],
    pred_dict=pred_dict,
    label_dict=label_dict,
    mode="train",
)
```

`training.backends.base.build_train_step_kwargs` 生成同一组模型参数。`mode="train"` 是 Protenix 前向模式。配置里的 `pretrain` / `continue_pretrain` / `finetune` 是另一层含义，不要写进 `forward` 的 `mode`。

## 微调参数组

上游 `finetune_params_with_substring` 只在非 AdamW 分支里改变学习率，而且不会把其它参数设为 `requires_grad=False`。`get_adamw` 只按张量维度拆 weight decay。

`training.engine.optimizer` 的顺序是：先按 `full` / `selective` / `confidence_only` 设置 `requires_grad`，再按子串学习率分组，最后按 `dim >= 2` 拆 weight decay，然后才构造 AdamW。

`confidence_only` 还要求 `alpha_diffusion` 和 `alpha_distogram` 为 0，与 `Protenix.__init__` 里的断言一致。

## 恢复训练和加载预训练权重

这两件事分开保存：

- `resume_training` 目录包含优化器、scheduler、RNG、sampler 和 `training_state.json`。
- `initialize_from_pretrained` 目录只有 `model.safetensors` 和 `ema.safetensors`。

上游单个 `.pt` 文件的读取留到 WP2。本阶段只固定文件集合和 provenance 字段。
