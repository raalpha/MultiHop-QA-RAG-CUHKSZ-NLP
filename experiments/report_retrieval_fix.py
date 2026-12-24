"""Summarize saved evidence tracing and small paired validation; no API calls."""
import json
from collections import Counter
from pathlib import Path
from generation.core import ROOT, evidence_payload, reference_map
from experiments.run import read_rows
from experiments.study import save_json


def run():
    out=ROOT/'results/generation/retrieval_fix_v1'
    diagnosis=json.loads((out/'diagnosis.json').read_text(encoding='utf-8'))
    retrievals=read_rows(out/'retrieval.jsonl')
    lookup={(r['version'],r['id'],r['variant']):r for r in retrievals}
    traces=read_rows(out/'trace.jsonl')
    questions={q['id']:q for q in read_rows(ROOT/'data/processed/wiki/dev.jsonl')}
    validation=json.loads((out/'live_validation/latest.json').read_text(encoding='utf-8'))
    paired={(r['version'],r['id'],r['variant']):r for r in validation}
    assert len(validation)==32 and all(r['status']=='ok' and r['evaluation_status']=='ok' for r in validation)
    comparisons=[]
    for version,qid,variant in paired:
        if variant!='baseline':continue
        a,b=paired[(version,qid,'baseline')],paired[(version,qid,'fixed')]
        comparisons.append({'version':version,'id':qid,'question':questions[qid]['question'],
                            'before_pass':a['metrics']['regression_pass'],'after_pass':b['metrics']['regression_pass'],
                            'before_answer':a['final']['answer'],'after_answer':b['final']['answer'],
                            'gold_answer':questions[qid]['answer']})
    save_json(out/'live_validation/paired_changes.json',comparisons)
    remaining=[]
    for old in traces:
        if not old['missing'] or not old['abstained']:continue
        r=lookup[(old['corpus_version'],old['id'],'fixed')]['retrieval']
        visible=set(reference_map(evidence_payload(r)))
        candidates={d for lists in r['rankings'].values() for row in lists for d in row}
        selected={d['doc_id'] for d in r['evidence']}
        missing=[]
        for doc,sentence in questions[old['id']]['refs']:
            if f"{old['corpus_version']}:{doc}:{sentence}" not in visible:
                missing.append({'doc_id':doc,'sentence_id':sentence,
                                'reason':'budget' if doc in selected else 'fusion' if doc in candidates else 'not_found'})
        if missing:remaining.append({'id':old['id'],'version':old['corpus_version'],'question':old['question'],'missing':missing})
    save_json(out/'remaining_cases.json',remaining)
    better=[r for r in comparisons if r['after_pass']>r['before_pass']]
    worse=[r for r in comparisons if r['after_pass']<r['before_pass']]
    lines=['# 证据遗漏追踪与修改验证','','## 原因追踪','',
           '目标是旧版完整流程中“标准证据不全且拒答”的 22 次运行，涉及 12 道不同开发题。', '',
           '| 原因组合 | 次数 |','|---|---:|',
           '| 只有合并排序后落出最后五篇 | 16 |',
           '| 既有排序落出，也有候选列表未找到的文档 | 2 |',
           '| 只有候选列表未找到的文档 | 4 |',
           '| 因资料长度限制遗漏标准句子 | 0 |','',
           '22 次中，18 次涉及排序问题，6 次涉及候选文档未找到；两者有 2 次重叠。'
           '按遗漏文档计，共 30 个文档位置：22 个被排序挤掉，8 个不在候选列表中。', '',
           '例如，Charles Burnett 的资料已在一条文字相似路线中排第 3、关键词路线中排第 2，'
           '但合并后仍未进入最终五篇。重复出现的已知电影资料得到了过多累计分数，导演资料被压下。', '',
           '## 实际修改','',
           '1. 每种查找方式只按某篇文档最好的排名计一次分，避免相似子问题重复加分。'
           '图检索给予两份权重，帮助只通过文档关系找到的下一步证据与文字相似、关键词两条路线竞争。',
           '2. 为文档标题建立无歧义的简称。例如正文中的 Charles Burnett 可以连接到'
           ' Charles Burnett (director)。如果同一个简称对应多个不同标题，就不自动连接。','',
           '代码没有读取标准答案或标准证据来决定排名。标准标注只用于运行后的检查。'
           '每次仍最多五篇文档、资料上限仍为 4096 个 Qwen token，模型和生成指令保持不变。','',
           '## 全部开发题的离线检查','',
           '| 修改范围 | V1 标准证据齐全 | V2 标准证据齐全 |','|---|---:|---:|',
           '| 原版 | 28/40 | 27/40 |','| 只改排序 | 34/40 | 34/40 |',
           '| 只增加标题简称 | 30/40 | 30/40 |','| 两项同时修改 | 37/40 | 37/40 |','',
           '原来证据齐全的题目，没有出现因本次修改而变得不齐全的情况。'
           '22 个目标案例中，17 个现在获得完整标准证据；仍有 5 个不完整，另存 remaining_cases.json。', '',
           '## 小规模完整问答对照','',
           '先固定随机种子，每种题型随机抽两道，共 8 道；再查看修改后的查找结果。'
           '在 V1、V2 上分别运行原版和新版，得到 32 次完整运行，每个版本各有 16 次。'
           '同样的生成、审查修复和独立评分流程同时用于两组。相同阶段输入复用同一输出，减少重复收费和模型波动。','',
           '| 指标 | 原版 | 修改后 |','|---|---:|---:|',
           '| 标准证据齐全 | 10/16（62.5%） | 14/16（87.5%） |',
           '| 独立评分认为答案含义正确 | 8/16（50.0%） | 10/16（62.5%） |',
           '| 答案、依据与引用整体通过 | 8/16（50.0%） | 10/16（62.5%） |',
           '| 与标准答案文字完全匹配 | 6/16 | 6/16 |',
           '| 拒答次数 | 8/16 | 6/16 |','',
           f'{len(better)} 个知识库条件下从未通过变为通过，{len(worse)} 个反向变差。'
           '这两次改善来自同一道题在两份知识库上的结果，不能说成修好了两道不同问题。', '',
           '具体例子：询问 Philip I 的父亲在哪里去世。原版缺少父亲的个人资料，选择拒答；'
           '新版提供了相应文档，回答“Brake（现属 Lemgo）”，并给出了父子关系与去世地点的句子引用。'
           '它与标准答案“Brake”含义一致，但多出解释，因此纯文字完全匹配分数没有增加。', '',
           '基线曾有一次审查输出过长而格式失败；仅补做该失败阶段后，两组全部运行和评分均完成。'
           '失败记录保留；没有因为答案得分低而重新生成挑选结果。','',
           '## 结论与边界','',
           '主要遗漏原因已经定位，两项修改改善了证据完整度；小规模完整问答也出现正向变化。'
           '样本仅 8 道开发题，且改善的两个条件来自同一问题，尚不能证明整体提升稳定。'
           '本轮没有运行正式测试题，也没有重新运行全部开发题的完整问答。','',
           '旧版 400 条结果与本次结果分别保存。后续正式实验需要固定新版设置，并在各组中明确使用的排序方式。']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'target_cases':22,'resolved_evidence_cases':17,'remaining':len(remaining),
                      'validation_runs':32,'pass_before':8,'pass_after':10,'report':str(out/'report.md')},ensure_ascii=False))


if __name__=='__main__':run()
