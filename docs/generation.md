# B：生成、审查修复与评估

沿用 A 的 `Pipeline.retrieve()`、Top-5、原始句子下标和
`corpus_version:chunk_id:sentence_id` 引用格式。未改动 A 的检索源码和原始数据。

## 已实现

- `generation/core.py`：SiliconFlow 客户端、结构校验、Draft、Critic、一次 Repair。
- `prompts/`：四类 Prompt，单独保存并记录 SHA-256。
- `evaluation/metrics.py`：答案 EM/F1、引用有效性、引用覆盖率、标准句子证据 P/R/F1；可选独立 Judge。
- `run_generation.py`：单题端到端运行。
- `experiments/run.py`：E0–E4、冻结子查询、E3/E4 配对、断点续跑、逐题记录和 CSV 汇总。
- `tests/test_generation.py`：隔离标准答案、错误引用、强制修复、复用初稿和评估测试。
- `evaluate_saved.py`：对单题结果做独立盲评，无需重新检索或生成。

生成与 Critic/Repair 只接收问题和检索到的证据。标准答案只进入评估。
原问题传入检索时也不附带答案或证据标签。

## 环境和运行

按仓库 README 创建环境后，在仓库根目录执行以下 PowerShell 命令。

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
& .\.venv\Scripts\python.exe run_generation.py --index 10
& .\.venv\Scripts\python.exe -m experiments.run --limit 2
& .\.venv\Scripts\python.exe -m experiments.run --limit 2 --resume
```

除测试外，上述命令会调用收费 API。`.env` 自动加载；密钥不写入结果。
单题脚本可从其他目录通过绝对路径启动。

## E0–E4

| 组 | 配置 |
|---|---|
| E0 | 原问题、Vector、Draft |
| E1 | Planner、多查询 Vector + RRF、Draft |
| E2 | E1 + BM25 |
| E3 | E2 + 两跳图检索 |
| E4 | 与 E3 相同证据和初稿 + Critic + 最多一次 Repair |

E3 已包含全部检索组件；E4 才包含生成审查修复。
批量入口在同一道题的各实验组和两个知识库版本间复用同一份子查询，
避免规划结果变化混入知识库扩充的影响。A 的原实验记录不作修改。

当前证据策略是完整传入 Top-5 文档的原始句子，不重新分句、不截断。
这是开发配置；尚未落实此前暂定的 4096-token 证据上限。
正式实验前需在开发集上检查长度并冻结证据预算策略，不能将字符数冒充模型 token 数。

## 指标和延迟

- `citation_validity` 只检查句子编号存在，不代表语义支持。
- `supporting_fact_*` 对照数据集标准句子；其他有效证据可能不在标准标注内。
- `groundedness` 和 `citation_correctness` 需语义 Judge，默认不会伪造这两项分数。
- `regression_pass` 采用严格门槛：Judge 认为答案正确、非拒答、全部声明有引用、
  全部声明有证据支撑且全部引用正确。空答案/空声明不能获得满分。
- `answer_em`、`answer_f1` 单独报告；EM/F1 不等于完整的回归通过率。
- 单题 `latency_ms` 是实际测量的端到端时间，排除加载、预热、评估和输出文件。
- 批量 `logical_latency_ms` 是检索和生成的组件耗时之和；缓存复用时把原规划、
  检索、初稿成本计回各组。它是重建的逻辑延迟，不能冒充独立运行的端到端实测延迟。
  `execution_including_evaluation_ms` 另记本次实际执行时间。
- 批量失败记录保留在分母中；已有失败不会在 `--resume` 时自动重复收费调用。
  设置、Prompt 或代码变化须选择新的输出目录，防止混合不同实验版本。

## 独立 Judge

给 `.env` 增加 `JUDGE_MODEL=实际模型ID`，然后传入 `--judge`。
本机已配置 `deepseek-ai/DeepSeek-V3.2`，并实际验证过模型调用；生成仍使用 Qwen3.5-27B。
默认沿用 SiliconFlow 的 Key 和地址；也支持 `JUDGE_API_KEY`、`JUDGE_BASE_URL`。
Judge 必须使用与生成模型不同的模型 ID。输入不含实验组名、Critic 报告或修复标志。
Judge 的调用耗时与 token 单独记录，不计入系统响应延迟。
人工审核暂未进行，因此自动 Judge 结果需要在报告中说明这一限制。

## 结果文件

单题示例保存在 `results/generation/samples/`，批量结果保存在 `results/generation/`。
`samples/smoke_v1*.json` 是少量接口验证，不能代表正式性能。
批量输出包含 `manifest.json`、`plans.jsonl`、`records.jsonl`、`summary.csv`。
Manifest 固定数据/代码/Prompt 哈希和模型设置，绝不保存密钥。

## 本轮验证记录（2026-12-15）

- 独立 Python 3.11 环境已安装；`pip check` 通过。
- 17 项离线测试通过，包含 A 的 5 项测试。
- 真实 API 比较题答案 `Fort Apache Napoli` 与标准答案匹配，标准句子证据全部命中。
  独立 DeepSeek Judge 对该题的初稿和最终答案均判为正确、全部声明有证据支撑。
- 2 道开发题 × 2 个知识库 × 5 组，20 条小规模实验记录已经生成。
  19 条运行成功，1 条早期 E4 修复格式校验失败；该失败保留在原始记录和分母内。
- 根据该失败，新增了格式重试提示和失败修复的保守拒答机制，保留失败输出与 token 成本。
- 补强后的同一多跳开发题复测已完整运行，最终拒答，所有保留声明均引用有效句子。
  该次端到端耗时约 175 秒，说明延迟仍需在开发集上分析；不能因接口跑通就宣称性能达标。
- 这只是开发验证，没有运行完整开发集或 160 道正式回归集，也没有进行人工审核。
  不应把两题验证的分数作为系统总体性能。
