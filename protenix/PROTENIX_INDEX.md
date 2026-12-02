# Protenix 上游索引

只读副本：`protenix/ref-src/protenix-official`

固定 commit：`85767b811c40ed46e73a9b39519cf6bfca8701ba`

许可证：Apache-2.0。公开 v1 权重可以按上游说明使用。Protenix-v2 权重不在本仓库记录、下载或分发。

我们自己的训练契约在 [`training/TRAINING_PLATFORM_DESIGN.md`](../training/TRAINING_PLATFORM_DESIGN.md)。不要在 submodule 里改代码；适配放在 `training/backends/protenix/`。

## 训练入口

| 路径 | 作用 |
|------|------|
| `runner/train.py` | 原生训练循环。`get_loss` 先跑 `Protenix.forward`，再跑 `ProtenixLoss` |
| `protenix/model/protenix.py` | `Protenix.forward(input_feature_dict, label_full_dict, label_dict, mode, current_step, symmetric_permutation)` |
| `protenix/model/loss.py` | `ProtenixLoss.forward(feat_dict, pred_dict, label_dict, mode)` |
| `protenix/utils/training.py` | `get_optimizer` / `get_adamw` |
| `protenix/data/pipeline/dataset.py` | 结构数据集 |
| `protenix/data/pipeline/dataloader.py` | DataLoader |
| `scripts/prepare_training_data.py` | mmCIF 预处理 |
| `configs/configs_base.py` | 默认宽度：`c_s=384`，`c_z=128`，MSA `c_m=64`，`n_blocks=48` |
| `configs/configs_model_type.py` | v1 与 v2 的模型差、参数量和 wwPDB cutoff |
| `docs/training_inference_instructions.md` | 上游训练与显存说明 |
| `docs/prepare_training_data.md` | 上游数据准备 |
| `finetune_demo.sh` | 上游微调示例 |

单元测试不把这个目录加进 `sys.path`，也不在 CI 里实例化全模型。
