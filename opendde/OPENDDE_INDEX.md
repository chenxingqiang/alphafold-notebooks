# OpenDDE 索引

Aureka 于 2026-12-01 发布 OpenDDE 2.0.0。它是 all-atom 共折叠模型，覆盖结构预测、距离约束共折叠，以及用掩码残基生成骨架后再做序列设计。它和 Protenix 同一类，和 CellGemma 的转录响应不是一类。

路线边界写在 [training/BIOMOLECULAR_ROUTE_MATRIX.md](../training/BIOMOLECULAR_ROUTE_MATRIX.md)。本仓库不保存 v2 权重，也不把它们接进 `training/backends/protenix/`。

## 来源

- [GitHub README](https://github.com/aurekaresearch/OpenDDE/blob/main/README.md)
- [支持的模型](https://github.com/aurekaresearch/OpenDDE/blob/main/docs/supported_models.md)
- [微调入口 runner/finetune.py](https://github.com/aurekaresearch/OpenDDE/blob/main/runner/finetune.py)
- [OpenDDE-v2 Community License](https://github.com/aurekaresearch/OpenDDE/blob/main/LICENSE-OpenDDE-v2.md)
- [Kernel 说明](https://github.com/aurekaresearch/OpenDDE/blob/main/docs/kernels.md)

## 已核对的模型事实

| 项 | 值 |
| --- | --- |
| `opendde_v2` | 1,021,060,914 参数；`c_s = c_z = 512`；diffusion pair 宽度 256；wwPDB cutoff 2025-06-30 |
| `opendde_v1` | 655,791,538 参数；cutoff 2021-09-30；没有 constraint embedder |
| v2 权重 | `opendde_v2.pt` 做约束共折叠；`opendde_v2_co.pt` 做 de novo 骨架设计 |
| 约束 | v2 的 `distance_constraint` 进入 trunk。`contact`、`movable_chains`、`epitope` 是 TFG，v1 和 v2 都能用 |
| 微调 | `diffusion` 只训练 `diffusion_module`。`all` 冻结 `confidence_head` 和 `constraint_embedder`。distogram 默认权重 0.03。单设备 AdamW，checkpoint 是推理权重 |

## 许可

代码、文档和 v1 权重是 Apache-2.0。v2 权重、对 v2 权重的使用，以及由微调、量化、剪枝或合并得到的模型衍生品，适用 OpenDDE-v2 Community License。

内部科研、benchmark 和药物研发不收模型许可费，也不分成。把自己新写的代码、adapter 和训练数据留在自己手里。把 v2 能力做成外部 API、网站或代客计算，属于 External Model Service，要按协议通知并取得授权。本仓库不提供这种服务，也不再分发 v2 权重。

Protenix 初始化只按 checkpoint 文件名拒绝官方权重：`opendde_v2.pt`、`opendde_v2_co.pt`、`opendde.pt`、`opendde_abag.pt`。父目录里出现 opendde 不会误伤 Protenix 文件。改名后的 `model.pt` 不会被打开，这些文件是 pickle，不能靠反序列化猜架构。
