# 终稿章节与图表

**《算力约束下提升大语言模型能力的资源配置建模》**  
2026 年“华为杯”第二十三届中国研究生数学建模竞赛 · F 题

页码沿用论文页脚。本文档提供章节、图表与结果的对应关系。含参赛承诺书和身份信息的提交版 PDF 保存在作者本地。

| 终稿 | 仓库入口 | 核对到的结果 |
| --- | --- | --- |
| 第 3 章 · 数据质量与领域配比 | [质量统计](../solution/results/q1_summary.json) · [配比检验](../solution/results/q1_mixture_validation.csv) | 261,086 条唯一记录中有 261,067 条有效文本。1M 测试集平均验证 Loss 的 RMSE 为 0.1091，R² 为 0.8455。 |
| 第 4 章 · 广义标度律 | [模型参数与替代示例](../solution/results/q2_model.json) | 参数量与 token 量的衰减指数约为 0.3400、0.2799。在参考配比、10 亿参数、1,000 亿 token 条件下，质量由 0.7 提至 0.8 的模型内 Loss 改善等效于参数量增加 25.23%。 |
| 第 5 章 · 预算优化 | [三档预算配置](../solution/results/q3_optimal_allocations.csv) · [表 5-3 精化结果](results/q3_refined_transition_checks.csv) | 在指数成本、2,048 token 上下文下，10¹⁹ FLOPs 对应 2.639 亿参数、53.625 亿 token、质量 0.7155。 |
| 第 6 章 · 能力演进 | [贡献分解](../solution/results/q4_contribution_decomposition.csv) · [情景上沿](../solution/results/q4_frontier_forecast.csv) | 主样本含 1,262 个模型。按提交日期留出，加入时间项后 RMSE 由 11.05 降至 8.38 分。第 6.5 节的 12／24 月后训练情景上沿为 75.58／88.73 分，基准日为 2025-03-13。 |

[图 1-1 前两问流程](figures/workflow-q1-q2.png) · [图 1-1 后两问流程](figures/workflow-q3-q4.png) · [图 6-4 全部 24 项 BBH 叶任务](figures/bbh-24-tasks.jpg)

## 终稿补充核对

**Q3，表 5-3（第 36 页）。** 在 2,048 token 上下文下，终稿对第 3 问原有的网格括区间进一步求解临界预算，并在阈值两侧各偏移 0.1% 验证质量状态变化。表中值均以 FLOPs 计。

| 质量成本 | 基线 → 内点 | 内点 → 饱和 |
| --- | ---: | ---: |
| 指数 | 7.652 × 10¹⁸ | 1.937 × 10²⁰ |
| 幂函数 | 2.808 × 10¹⁹ | 7.424 × 10¹⁹ |

[两侧状态和精化值](results/q3_refined_transition_checks.csv) · [九种典型配置的 401 点检查](results/q3_primary_401_check.csv)

**Q4，第 6.6 节（第 45 页）。** C6 的 75 条记录均可在 C1 的同名评测中匹配六项成绩，其中 6 个模型存在多个同名评测。C5 与 C6 的 43 个共同模型在有记录的共享数值字段上一致。匹配结果支持来源核对，Loss 来源和评测口径差异仍限制跨家族分数换算。

[来源核对摘要](results/q4_bridge_audit_summary.json) · [C1/C6 逐模型结果](results/q4_bridge_source_audit.csv) · [C5/C6 共享字段核对](results/q4_C5_C6_crosscheck.csv)

按照[复算指南](../docs/reproduce.md)安装依赖后，从仓库根目录运行以下命令。假设附件目录位于仓库的上一级。结果默认写入本页所在目录下的 `results/`，可用 `--out-dir` 写入其他目录。

```powershell
.\.venv\Scripts\python.exe paper/check_q3_transitions.py --data-dir "../real_attachments"
.\.venv\Scripts\python.exe paper/check_q4_bridge_sources.py --data-dir "../real_attachments"
```

终稿附录 A 记录了 ChatGPT 在赛题理解、代码分析、数值求解与验证、论文结构及文字表述方面的辅助。附录 B 展示四问的关键 Python 代码。
