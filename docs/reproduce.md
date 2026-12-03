# 复算指南

从项目根目录执行命令。以下流程推荐 Python 3.12，依赖版本见 [requirements.txt](../solution/requirements.txt)。

## 只验证仓库结果

Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r solution/requirements.txt
.\.venv\Scripts\python.exe solution/run_all.py --stages report verify
```

macOS / Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r solution/requirements.txt
.venv/bin/python solution/run_all.py --stages report verify
```

命令从已保存的 CSV/JSON 重建中文报告，并写出 [27 项检查结果](../solution/results/verification_checks.csv)。检查包括配方权重、预算平衡、最优解网格加密和第四问的贡献分解。

## 从附件完整复算

先按 [数据说明](../data/README.md)取得附件。下面用 Windows 示例，假设 `real_attachments` 与项目目录并列。换成 macOS/Linux 的虚拟环境 Python 路径即可在相应平台运行。

```powershell
.\.venv\Scripts\python.exe scripts/check_data.py "../real_attachments"
.\.venv\Scripts\python.exe solution/run_all.py --data-dir "../real_attachments"
```

如果附件在项目根目录的 `real_attachments/` 中，可直接运行 `solution/run_all.py`。如果在其他位置，可把相对路径换成带引号的完整路径。附件校验会核对输入快照所列文件的大小和 SHA-256，也允许目录中有其他辅助文件。

主流程依次运行 `quality → mixture → scaling → optimization → evolution → figures → report → verify`。CSV 和 JSON 写入 `solution/results/`，图表写入 `solution/figures/`，完整复算会覆盖相同名称的快照文件。复算生成的原文摘录保留在本地并由 Git 忽略。需要保留原样快照时，请在副本中运行。

可用 `--stages` 指定阶段。中间阶段会读取前序结果表，重跑某阶段前请确认这些输入来自同一轮分析。

## 补充独立实现核对

完成主流程后，可以再跑两份核对脚本。它们使用附件、保存的中间结果和独立写法检查数据连接、非线性拟合、预算优化和时间留出。

```powershell
.\.venv\Scripts\python.exe solution/audit/recheck_evidence.py --data-dir "../real_attachments"
.\.venv\Scripts\python.exe solution/audit/check_numerics.py --data-dir "../real_attachments"
```

对照 [重新核查记录](../solution/audit/重新核查记录.md)阅读。检查覆盖实现一致性和所列诊断，长期预测有效性仍取决于模型假设和外部证据。

论文终稿的预算阈值精化和桥接来源核对可单独运行，命令与表格见 [终稿章节与图表](../paper/README.md)。
