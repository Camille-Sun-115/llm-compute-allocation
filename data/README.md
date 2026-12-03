# 原始附件与来源

完整计算使用竞赛附件快照。可以从赛题发布页获取题目与附件入口，解压后找到包含下面三个目录的 `real_attachments` 文件夹。[2026 年竞赛赛题发布](https://www.cmathc.org.cn/cpmcm/tm/650.html)

```text
real_attachments/
├── A_data_value/
├── B_scaling_laws/
└── C_efficiency_evolution/
```

保留各级目录名及文件名。运行时通过 `--data-dir` 指向该文件夹，或把该文件夹放在项目根目录、与 `solution/` 并列。

| 附件目录 | 本项目使用的数据 | 上游资料 |
| --- | --- | --- |
| `A_data_value` | A1–A3 文本质量标签、A4–A15 域配比与验证损失、A16 域映射 | [SlimPajama-Meta-rater](https://huggingface.co/datasets/opendatalab/SlimPajama-Meta-rater) · [RegMix](https://github.com/sail-sg/regmix) |
| `B_scaling_laws` | 参数量、训练 token 数与验证损失；部分表为半合成、插值或估算 | [Pythia](https://github.com/EleutherAI/pythia) |
| `C_efficiency_evolution` | 排行榜、算力元数据、模型上下文长度、Loss–Benchmark 桥接和 BBH 明细 | [Open LLM Leaderboard 历史结果](https://huggingface.co/datasets/open-llm-leaderboard-old/results) · [Epoch AI 模型数据](https://epoch.ai/data/all_ai_models.csv) |

上游资料用于了解字段和来源。竞赛快照含筛选、抽样、增强和半合成表，完整复算需要对应版本的赛题附件。

## 可查的清单

- [附件来源记录](source_manifest.json)保留附件提供的文件名、字节数和来源 URL。
- [输入快照](../solution/results/reproducibility_manifest.json)记录 1,992 个文件的路径、字节数和 SHA-256，以及原分析环境。清单包含部分辅助表。[数据使用表](../solution/results/data_usage.csv)标明各阶段的实际输入和证据性质。
- 本地附件目录共约 526 MiB。仓库随附派生结果和输入清单，原始压缩语料、明细附件和原题文件请从赛题发布入口取得。

## 授权与转载

第三方材料沿用各自发布方的使用及署名条款。项目代码和报告的再利用许可由权利人确认。引用时请同时注明本项目和使用的原始来源。
