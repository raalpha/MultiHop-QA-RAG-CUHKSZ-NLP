"""Build the scoring-calibration report from saved results, without API calls."""
import json
from pathlib import Path
from generation.core import ROOT
from experiments.run import read_rows
from experiments.study import save_json
from experiments.analyze import write_csv


def run():
    out=ROOT/'results/generation/scoring_fix_v5'
    rows=json.loads((out/'latest.json').read_text(encoding='utf-8'))
    questions={q['id']:q for q in read_rows(ROOT/'data/processed/wiki/dev.jsonl')}
    assert len(rows)==32 and all(r['status']=='ok' for r in rows)
    clear=[r for r in rows if r['expected_answerability']!='uncertain']
    uncertain=[r for r in rows if r['expected_answerability']=='uncertain']
    old_matches=sum(('answerable' if r['old_standard_complete_proxy'] else 'insufficient')==r['expected_answerability'] for r in clear)
    new_matches=sum(r['report']['answerability']==r['expected_answerability'] for r in clear)
    mistaken_sufficiency=[r for r in clear if r['old_standard_complete_proxy'] and r['expected_answerability']=='insufficient']
    audit=[]
    for r in rows:
        audit.append({'id':r['id'],'version':r['version'],'variant':r['variant'],
                      'question':questions[r['id']]['question'],'source_review':r['expected_answerability'],
                      'new_answerability':r['report']['answerability'],
                      'decision':r['report']['decision'],'reference_answer_matches':r['metrics']['judge_answer_correct'],
                      'strict_benchmark_pass':r['metrics']['regression_pass'],
                      'appropriate_abstention':r['metrics']['appropriate_abstention'],
                      'reason':r['report']['reason']})
    write_csv(out/'case_audit.csv',audit)
    save_json(out/'review_queue.json',[{'id':r['id'],'version':r['version'],'variant':r['variant'],
                 'question':questions[r['id']]['question'],'answer':r['answer'],
                 'qualified_references':r['report']['source_uncertainty'],
                 'initial_evidence_assessment':r['report']['initial_evidence_assessment'],
                 'evidence_assessment':r['report']['evidence_assessment']} for r in uncertain])
    tables=[]
    for variant in ('baseline','fixed'):
        part=[r for r in rows if r['variant']==variant]
        decidable=[r for r in part if r['expected_answerability']!='uncertain']
        tables.append({'variant':variant,'all_conditions':len(part),'clear_conditions':len(decidable),
                       'review_conditions':len(part)-len(decidable),
                       'reference_answer_matches':sum(r['metrics']['judge_answer_correct'] for r in part),
                       'supported_answer_pass_in_clear':sum(r['metrics']['regression_pass']==1 for r in decidable),
                       'appropriate_abstentions_in_clear':sum(r['metrics']['appropriate_abstention']==1 for r in decidable),
                       'evidence_aware_pass_in_clear':sum(r['metrics']['evidence_aware_pass']==1 for r in decidable)})
    write_csv(out/'interpretable_summary.csv',tables)
    status=json.loads((out/'status.json').read_text(encoding='utf-8'))
    findings={'saved_evaluations':len(rows),'unique_questions':len({r['id'] for r in rows}),
              'clear_conditions':len(clear),'old_annotation_completeness_proxy_matches_review':old_matches,
              'new_evidence_decisions_match_review':new_matches,'old_false_sufficiency_conditions':len(mistaken_sufficiency),
              'all_false_sufficiency_corrected':all(r['report']['answerability']=='insufficient' for r in mistaken_sufficiency),
              'uncertain_conditions':len(uncertain),'uncertain_unique_questions':len({r['id'] for r in uncertain}),
              'all_uncertain_retained_for_review':all(r['report']['decision']=='needs_review' and r['metrics']['regression_pass'] is None for r in uncertain),
              'controls_match_review':status['controls_match_review'],'controls_total':status['controls_expected'],
              'review_limit':'Development source-text review by the assistant, not an externally independently annotated benchmark.'}
    save_json(out/'findings.json',findings)
    lines=['# 第二项修改：评分依据校准','','## 发现的问题','',
      '旧流程将候选答案、标准答案与资料放在同一次评分请求中，且默认题目可答。'
      '日志出现“共同编剧被当作制片人”“母亲来自某庄园被当作孩子出生于该庄园”等推断。'
      '另外，找到数据集标注的句子，并不保证句子已经表达了题目所需的全部事实。','',
      '## 处理方式','',
      '1. 先只看问题和资料，判断资料是否支持作答，不提供标准答案，也不提供候选答案。',
      '2. 单独检查候选回答及引用是否由资料支持，该请求仍不提供标准答案。',
      '3. 若两种判断冲突，只用原文和逐条引用的事实复核；既不提供标准答案，也不信任候选事实本身。'
      '仍不明确的情况标为待复核，不直接计成对或错。',
      '4. 最后单独比较候选短答案和标准答案，得出“答案匹配”指标。这个请求不负责判断资料充分性。',
      '5. 必要证据出现 presumably、possibly 等推测措辞时，保留不确定性，进入待复核列表。', '',
      '合理拒答与答对标准答案分开统计。空回答没有可评价的事实或引用时，对应分数记为不适用，'
      '不会自动给满分，也不会把合理拒答伪装成答对。','',
      '## 小规模校准验证','',
      '复用第一项修改验证中 8 道开发题、两份知识库、两个程序版本的 32 份回答。'
      '回答本身没有重新生成。校准过程中保存了所有中间版本和失败记录；最终对不确定性处理的验证为离线重算，没有新增 API 调用。','',
      '| 核查项目 | 结果 |','|---|---:|',
      f'| 可明确根据原文核查的条件 | {len(clear)} |',
      f'| 旧的“标注齐全即足够”判断与核查一致 | {old_matches}/{len(clear)} |',
      f'| 新的证据判断与核查一致 | {new_matches}/{len(clear)} |',
      f'| 已纠正的错误“资料充分”判断 | {len(mistaken_sufficiency)} |',
      f"| 简短角色、地点与错误提示对照 | {status['controls_match_review']}/{status['controls_expected']} |",
      f'| 带不确定措辞而保留待复核 | {len(uncertain)} |','',
      '四份待复核记录来自同一道 Shiban 祖母问题，在两份知识库、两个程序版本上的结果。'
      '其必要句子含 presumably，不能把推测强行当成确定事实。这些记录不混入上述 28 条明确条件的一致数。', '',
      '**这里比较的是新判断与原文核查的一致程度，不是声称问答准确率从 22/28 提升到 28/28。**'
      '旧对照项是文档标注覆盖的代理判断，也不是对旧 Judge 全部输出的准确率估计。'
      '核查标签由助手在开发过程中依据原文整理，未经过外部独立人工审核；这些结果仅用于开发校准。','',
      '## 与第一次修改的关系','',
      '| 指标 | 原查找程序 | 修正后的查找程序 |','|---|---:|---:|',
      '| 32 份样本中各自的条件数 | 16 | 16 |',
      '| 与标准答案含义匹配 | 8/16 | 10/16 |',
      '| 明确条件中，答案正确且有依据、引用正确 | 6/14 | 8/14 |',
      '| 明确条件中的合理拒答 | 8/14 | 6/14 |',
      '| 需要进一步核查 | 2 | 2 |','',
      '第一次修改改善资料查找；第二次修改改善测量和错误分类。'
      '我们保留“标准答案匹配”成绩，不用合理拒答的数量抬高答题成绩。'
      '32 份回答没有改变，所以本次不声称生成能力因重新评分而提升。','',
      '## 文件与边界','',
      '- `case_audit.csv`：逐题核查与新判断。',
      '- `review_queue.json`：尚需核查的不确定案例。',
      '- `interpretable_summary.csv`：区分答案匹配、证据支持和合理拒答的汇总。',
      '- `source_review.json`：本轮原文核查说明与六个短对照；不会输入评分模型。',
      '- `source_snapshot/`：本轮代码与模型指令快照，不包含密钥。',
      '- 旧版 400 份开发结果没有被覆盖，也没有在本轮全部重评；正式测试题尚未运行。']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(findings,ensure_ascii=False))


if __name__=='__main__':run()
