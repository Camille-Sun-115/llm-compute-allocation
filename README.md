# 有限算力下的大模型资源配置

[![Python 3.12](https://img.shields.io/badge/Python-3.12-2563eb?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![CPU reproducible](https://img.shields.io/badge/复算-CPU-0f766e)](docs/reproduce.md)
[![2026 Huawei Cup Problem F](https://img.shields.io/badge/2026_华为杯-F题-334155)](https://www.cmathc.org.cn/cpmcm/tm/650.html)

**算力预算固定时，应该把资源投入更多参数、更多 token，还是更好的数据？**

这是第二十三届中国研究生数学建模竞赛 F 题论文《算力约束下提升大语言模型能力的资源配置建模》的复算项目。输入从文本质量和领域配比开始，经标度律和预算优化得到资源配置，再用历史评测资料分析开放模型的能力演进。

[终稿章节与图表](paper/README.md) · [复算报告](solution/四问分析报告.md) · [结果表](solution/results/) · [数据来源](data/README.md) · [复算指南](docs/reproduce.md)

![三种成本函数下，最优数据质量随算力预算变化的曲线](assets/overview.png)

## 四问怎么连起来

| 问题 | 做了什么 | 看结果 |
| --- | --- | --- |
| Q1 数据质量与配比 | 对去重后的 261,086 条记录筛得 261,067 条有效文本，用 22 项指标构建质量指数，并估计 17 域配方对验证损失的影响 | [领域质量](solution/results/q1_domain_quality.csv) · [配方检验](solution/results/q1_mixture_validation.csv) |
| Q2 训练损失标度律 | 用参数量和 token 数拟合损失曲面，再加入质量项。B1 留规模检验 RMSE 为 0.00015，B2 直接迁移升至 1.243 | [标度律参数](solution/results/q2_model.json) · [跨数据检验](solution/results/q2_validation.csv) |
| Q3 固定算力预算优化 | 联合选择参数量、token 数和质量水平，比较五种上下文长度和三种质量成本函数，得到 45 组配置 | [最优配置](solution/results/q3_optimal_allocations.csv) · [精化预算阈值](paper/results/q3_refined_transition_checks.csv) |
| Q4 开放模型能力演进 | 用 1,262 个模型估计规模与时间项的统计贡献，比较算力增长放缓时的能力情景上沿 | [贡献分解](solution/results/q4_contribution_decomposition.csv) · [情景表](solution/results/q4_frontier_forecast.csv) |

Q1 的配比与质量基准进入 Q2，Q2 的损失模型用于 Q3。Q4 从排行榜独立估计历史趋势，并用分层数据检验训练损失与排行榜得分之间的联系。

## 两个值得看的结果

| 配方模型能迁移多远？ | 技术趋势对情景上沿有多大影响？ |
| --- | --- |
| ![1M 配方测试集的实测损失与预测损失散点图](solution/figures/02_mixture_validation.png) | ![预训练与后训练模型在三种算力增速假设下的情景上沿](solution/figures/06_frontier_scenarios.png) |
| 1M 留出集含 256 个配方，综合 Loss 的 RMSE 为 **0.1091**。向 60M 和 1B 迁移时排序仍有一定信息，绝对损失的偏差明显增大。 | 以 **2025-03-13** 为基准，假设算力对数增速减半，后训练模型的 24 个月情景上沿在历史时间趋势延续时约为 **88.73** 分，趋势停止时约为 **60.44** 分。 |

## 快速复算

在项目目录打开 PowerShell，使用 Python 3.12。以下命令用仓库中的结果表重建报告并执行 27 项数值检查，无需下载原始附件。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r solution/requirements.txt
.\.venv\Scripts\python.exe solution/run_all.py --stages report verify
```

如果原始 `real_attachments` 与项目目录并列，可直接运行完整流程，沿用现有附件，无需复制数据。完整流程在 CPU 上运行。

```powershell
.\.venv\Scripts\python.exe solution/run_all.py --data-dir "../real_attachments"
```

macOS/Linux 命令、附件校验和补充数值审查见 [复算指南](docs/reproduce.md)。

## 如何解读这些结果

- **质量指数依赖人为定义。** B6/B7 的质量效应来自半合成表，10B/70B 配方表用于估算和敏感性分析。
- **预算结论依赖成本假设。** 例如，30,000 token 是指定成本系数下注意力项与基础训练项相等的模型阈值。
- **能力演进是统计分解。** 情景上沿以附件观测截止日为基准，区间受算力与时间趋势假设约束。见 [重新核查记录](solution/audit/重新核查记录.md)。

本项目供研究交流。复算分享版在候选模型设计、推导、代码和报告整理中使用了 AI 辅助。终稿附录 A 另有工具使用说明，见 [终稿章节与图表](paper/README.md)。第三方数据来源和项目授权说明见 [数据来源](data/README.md)。
