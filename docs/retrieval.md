## 检索接口

> 后续修改：默认启用无歧义的标题简称和减少重复加分的图检索融合。
> 修改前接口可用 `Pipeline(title_aliases=False)` 和 `retrieve(..., fusion="rrf")` 复现。
> 仅向量或向量加关键词查找的融合方式保持原规则；变化作用于包含图检索的配置。
> 原因与验证见 `results/generation/retrieval_fix_v1/report.md`。

在项目根目录调用 `Pipeline.retrieve(question)`，传入英文问题，返回一个 Python 字典。下游生成模块主要使用原问题和 `result["evidence"]` 中按排名排列的证据。最终答案由下游模块生成。

### 调用示例

```python
from retrieval import Pipeline

pipeline = Pipeline(version="v1")  # 每个知识库版本初始化一次，多道题可复用
question = "Who is the director of Titanic?"
result = pipeline.retrieve(question, top_k=5)

# 将每句话和它的引用编号一起交给生成模块
lines = []
for doc in result["evidence"]:
    for sentence_id, sentence in enumerate(doc["sentences"]):
        ref = f"{result['corpus_version']}:{doc['chunk_id']}:{sentence_id}"
        lines.append(f"[{ref}] {doc['title']} — {sentence}")
context = "\n".join(lines)
```

### 常用参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `Pipeline(version=...)` | `"v1"` | 选择知识库，可切换为 `"v2"` |
| `question` | 必填 | 原始英文问题，类型为 `str` |
| `planner` | `"api"` | 默认调用收费 API 拆分问题。传入 `"off"` 可离线检索原问题 |
| `engines` | `("vector", "bm25", "graph")` | 启用的检索器，至少选择一个 |
| `candidate_k` | `10` | 每条查询在每个检索器中的候选数量上限 |
| `top_k` | `5` | 最终证据数量上限，需满足 `0 < top_k <= candidate_k` |
| `rrf` | `True` | 开启 RRF 排名融合，关闭时按排名轮流取文档并去重 |

### 返回值与引用

`result["evidence"]` 是字典列表。每条证据包含以下字段。

| 字段 | 类型 | 用途 |
|---|---|---|
| `doc_id` | `str` | 文档标识，用于匹配评测标签 |
| `chunk_id` | `str` | 引用使用的段落标识。当前每篇文档只有一个段落，因此与 `doc_id` 相同 |
| `title` | `str` | 文档标题 |
| `text` | `str` | 完整段落正文 |
| `sentences` | `list[str]` | 数据集原始分句，列表下标即从 0 开始的 `sentence_id` |
| `score` | `float` | 排序分数，不能作为答案置信度 |

引用格式为 `corpus_version:chunk_id:sentence_id`。例如 `v1:1ab8a710ad7f0ca80d85:2` 表示 V1 中该段落的第 3 句话。验证引用时，先核对知识库版本和段落 ID，再用原始下标读取 `sentences`，避免重新分句造成错位。

返回字典还包含原问题 `question`、知识库版本 `corpus_version`、实际查询 `queries`、各路排名 `rankings`、分阶段耗时 `timings` 和总检索耗时 `latency_ms`。运行 `python demo.py` 后可在 `results/retrieval/example.json` 查看完整返回值。

## 已实现的功能

使用2WikiMultiHopQA知识库。

1.通过硅基流动调用Qwen3.5-27B，保留原问题并生成1～3 条子查询。
2.使用向量检索（模板采用在线 BGE-M3，也支持本地 MiniLM）、BM25关键词检索和基于文档标题链接的两跳图检索。每条查询每路最多取 10 篇。
3.使用 RRF 合并排名，返回最多 5 篇证据，包含文档 ID、段落 ID、标题、正文、句子和排序分数。

## 配置环境

conda create -n nlpfinal python=3.11 pip -y
conda activate nlpfinal
python -m pip install -r requirements.txt

在.env中的SILICONFLOW_API_KEY= 放入apikey

## 运行实验

python demo.py
完整子查询、正文、排名和耗时见 `results/retrieval/example.json`。

先用 40 道开发题调试。确定配置后，再用 160 道回归题评测，最后对比 V1 和 V2。

python experiment.py --split dev
python experiment.py --split regression
python compare.py

每次批量实验默认运行两个版本。每个版本先预热一次本地检索，再对每道题随机排列以下 8 组配置，各运行一次。

| 配置 | 检索方式 |
|---|---|
| E0 | 仅用原问题做向量检索 |
| E1 | 在 E0 基础上加入 LLM 拆分和多查询 RRF 融合 |
| E2 | 在 E1 基础上加入 BM25 |
| E3 | 在 E2 基础上加入两跳图检索，开启全部组件 |
| no_plan | 从 E3 关闭查询拆分 |
| no_vector | 从 E3 移除向量检索 |
| no_bm25 | 从 E3 移除独立 BM25 通道，图检索没有起始节点时仍用 BM25 选两篇 |
| no_rrf | 将 E3 的 RRF 改为按排名轮流取文档并去重 |


### 3.3 查看结果

- `results/retrieval/dev.csv` 和 `results/retrieval/regression.csv` 按版本、配置和题型汇总。先看 `all` 行的整体表现。
- `recall` 是前 5 篇找回的标准文档比例，`mrr` 是首个命中排名倒数的平均值，`complete` 是找全标准文档的题目比例。
- `ms`、`p50_ms`、`p95_ms` 是检索平均耗时和分位数，单位为毫秒。包含启用的规划器耗时，排除建索引和答案生成。各配置未统一延迟预算。
- `results/retrieval/changes.csv` 只列出两个版本之间完整覆盖状态发生变化的题。按实验名和题目 ID 对照 `v1_regression.jsonl` 与 `v2_regression.jsonl`，可检查逐题子查询和排名。

## 4. 文件结构

```text
final/
├── .env                  本机 API 配置，不提交
├── .env.example          配置模板
├── .gitignore            Git 忽略规则
├── requirements.txt      Python 依赖
├── prepare.py            数据抽样、划分及知识库构建
├── vectors.py            MiniLM 编码和 NumPy 向量缓存
├── retrieval.py          查询规划、三路检索、融合及 Pipeline 接口
├── demo.py               单题演示
├── experiment.py         批量实验与指标统计
├── compare.py            比较 V1 和 V2 的回归结果
├── tests/               单元测试
├── data/
│   ├── raw/              原始数据
│   └── processed/wiki/
│       ├── dev.jsonl     开发题与评测标签
│       ├── regression.jsonl  回归题与评测标签
│       ├── manifest.json 抽样参数、文档数量和哈希
│       ├── v1/           初始文档与向量索引
│       └── v2/           扩充文档与向量索引
├── models/minilm/        本地 ONNX 模型和分词器
├── results/retrieval/    单题输出、逐题日志和评测表
├── docs/                组员接口与开发说明
└── README.md             项目使用说明
```

## 5. V1 和 V2 的区别

两个版本用于检查知识库扩充后，新增文档是否会把原本能找到的证据挤出前 5 名。下表数量来自本次构建的 `manifest.json`。

| 版本 | 构建方式 | 文档数 |
|---|---|---:|
| V1 | 合并首批 200 道题的候选段落并去重 | 1,521 |
| V2 | 保留 V1 全部文档及 ID，加入另外 200 道题的候选段落并去重 | 2,789 |

两个版本使用相同的开发题和回归题，新增问题只提供文档。该实验模拟文档扩充，不涉及旧事实更新或删除。

在 `changes.csv` 中，完整覆盖从 1 变为 0 表示检索退化，从 0 变为 1 表示改善。当前两个版本独立调用 LLM，子查询可能不同。要单独衡量知识库扩充的影响，需要固定检索配置并复用相同的子查询。
