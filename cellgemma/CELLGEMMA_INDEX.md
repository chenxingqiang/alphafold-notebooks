# CellGemma 索引

Google DeepMind 于 2026-12-01 发布的单细胞扰动响应模型。它预测细胞在药物、基因扰动、细胞因子或临床治疗后的转录变化，不预测蛋白质三维结构。

许可证：Apache 2.0。官方公开的是推理代码、扩展 tokenizer、模型权重和数据集专用的 ExpressionDecoder。技术报告的 Code availability 没有列出完整的 continued pre-training / SFT 训练工程。

不要把这些权重接到 Protenix 的结构训练后端。路线边界写在 [training/BIOMOLECULAR_ROUTE_MATRIX.md](../training/BIOMOLECULAR_ROUTE_MATRIX.md)。

## 来源

- [Google 发布说明](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/cellgemma/)（2026-12-01）
- [技术报告 PDF](https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf)
- [Hugging Face：google/cellgemma-e4b](https://huggingface.co/google/cellgemma-e4b)
- [Gemma model card](https://gemma.ai/models/cellgemma/model-card/)

## 已核对的模型事实

这些数字来自 model card 和技术报告，不是本仓库的测量。

| 项 | 值 |
| --- | --- |
| Backbone | Gemma 4 E4B，decoder-only |
| 总参数 / 有效参数 | 8B（含 embedding）/ 4.5B |
| 层数 | 42 |
| 上下文 / sliding window | 16K / 512 |
| 词表 | 282K，其中基础词表 262,144，另加 19,881 个 HGNC 蛋白编码基因 token |
| 细胞句 | 表达大于 0 的基因按表达量从高到低取 top 1,000 |
| 输出 | 相对 mean-shift 的有符号残差 DEG：`+GENE` / `-GENE` |
| 第二阶段 | 各 assay 自己的 ExpressionDecoder；不同归一化或测序技术不能共用 |

训练语料约 564M profiles、500B tokens。Continued pre-training 的原始细胞约 445.7M，发出约 245.1M 条样本，配比是 CELLxGENE 与 HCA 45%、scBaseCount 45%、WikiCrow 10%。扰动 SFT 的原始 profile 约 119.4M，发出约 10.7M 条，覆盖 15,905 个扰动和 235 个细胞系。遗传扰动和 Dong PBMC 上采样约 10 倍，TISCH2 下采样约 2 倍，SFT 约 13,000 step。

评测是 10 个扰动数据集、32 个 held-out setting。Normalized Recovery 在随机抽到 5% 数据时为 0.453，全量数据为 0.489。报告写明这是可恢复生物信号的比例，不是分类准确率；全量设置下 CellGemma 为 49%，mean-shift 为 33%，覆盖面最广的对比模型 TxPert 为 31%。
