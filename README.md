# 2WikiMultiHopQA 多跳问答与证据评估

这是一个基于 2WikiMultiHopQA 的多跳问答项目。系统从多篇文档中查找线索，生成带有原文引用的答案，并评估答案是否正确、引用能否支持结论。仓库提供了从数据准备到实验评估的代码，以及两版知识库下八种配置的实验结果。

## 实验结果

[开发集汇总（40 题）](results/generation/bge_dev_v1/table.csv) · [回归集汇总（160 题）](results/generation/bge_regression_v1_resumed/table.csv) · [检索结果](results/retrieval/)

在 V2 回归集上，E7 的 Answer F1 为 72.10（158 题），通过率为 72.26%（155 题）。各指标的有效样本数不同，详见表中括号。E7 使用向量和图检索，完整配置见 [experiments/study.py](experiments/study.py)。

## 首次运行

在仓库根目录打开 PowerShell。以下命令创建独立的 Python 3.11 环境。已有 nlpfinal 时跳过第一行。requirements.txt 中的依赖版本已在 Windows 和 Python 3.11 环境下通过测试。

~~~powershell
conda create -n nlpfinal python=3.11 pip -y
conda activate nlpfinal
python -m pip install -r requirements.txt
python -m pip check
python fetch_inputs.py
python prepare.py
python -m unittest discover -s tests -v
~~~

以上步骤不需要 API 密钥。下载脚本只获取 [2WikiMultiHopQA 开发集](https://huggingface.co/datasets/voidful/2WikiMultihopQA/resolve/main/dev.json) 和 [Qwen 分词器](https://huggingface.co/Qwen/Qwen3.5-27B/resolve/main/tokenizer.json)，并校验 SHA-256。也可手动下载到以下位置，再运行脚本校验。若上游文件变化，请核对版本，脚本不会覆盖已有文件。

复制.env.example到.env文件，放入api key

- data/raw/2wikimultihopqa/dev.json
- models/qwen35_tokenizer/tokenizer.json

prepare.py 使用种子 42 从同一份带标注的开发数据中划分 40 道开发题和 160 道回归题，并构建 V1、V2。回归题属于本项目自定义划分。数据来源见[原作者项目](https://github.com/Alab-NII/2wikimultihop)。

## 在线问答

仅首次执行 `Copy-Item .env.example .env`，在 .env 填写 SILICONFLOW_API_KEY。默认使用 BAAI/bge-m3、Qwen/Qwen3.5-27B 和 deepseek-ai/DeepSeek-V3.2。使用默认服务时 EMBEDDING_API_KEY 可留空。请勿提交密钥。

以下命令会向 SiliconFlow 发送文本并可能产生费用。首次必须运行 vectors.py 为两版知识库建立向量索引，涉及数千篇文档。已有匹配的索引会自动复用。更换模型或数据后重新运行该命令。

~~~powershell
python vectors.py
python demo.py
python run_generation.py --index 10 --judge
~~~

demo.py 只演示检索。第三条命令运行单题生成、审查和独立评分，结果保存在 results/generation/samples/smoke.json。

## 重跑八组实验

批量实验费用较高。每道题包含两个知识库版本和八组配置。先查看 status.json 中的成功数，再解读表格。相同配置和输出目录可续跑。模型更新、响应失败和运行时延会影响结果。

~~~powershell
python -m experiments.study --split dev --out results/generation/new_dev
python -m experiments.bge_table results/generation/new_dev
python -m experiments.study --split regression --out results/generation/new_regression
python -m experiments.bge_table results/generation/new_regression
~~~

每个输出目录中包含 table.csv、table.md 和逐题记录。仓库只附历史汇总。若要单独重跑检索对比，按顺序执行以下命令，会更新 results/retrieval 下的同名文件。

~~~powershell
python experiment.py --split dev
python experiment.py --split regression
python compare.py
~~~

[检索接口](docs/retrieval.md) · [生成与评估及早期五组实验](docs/generation.md)
