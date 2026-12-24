"""Create tables and readable error analyses from saved answers; no API calls."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from generation.core import ROOT, evidence_payload, reference_map
from experiments.run import read_rows


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def pass_value(row):
    if row['status'] != 'ok':
        return 0
    return row.get('metrics', {}).get('regression_pass')


def category(row, gold):
    if row['status'] != 'ok':
        return '程序运行失败'
    visible = reference_map(evidence_payload(row['retrieval']))
    required = {f"{row['corpus_version']}:{doc}:{sentence}" for doc, sentence in gold['refs']}
    complete = required <= set(visible)
    if 'evidence_aware_pass' in row.get('metrics',{}) and row['metrics']['evidence_aware_pass'] is None:
        return '证据含不确定性或评分有分歧，待复核'
    if row['final']['abstained']:
        if row.get('metrics',{}).get('appropriate_abstention')==1:
            return '按现有资料合理拒答'
        return '标准标注已齐全但拒答（待核查可答性）' if complete else '标准证据不全并选择拒答'
    if row.get('evaluation_status') != 'ok':
        return '答案已生成但独立评分未完成'
    m = row['metrics']
    if not m['judge_answer_correct']:
        return '标准证据齐全但答案错误' if complete else '标准证据不全且答案错误'
    if not m['answer_grounded']:
        return '答案正确但缺少充分资料支持'
    if not m['regression_pass']:
        return '答案正确但部分论述或引用有问题'
    return '答案和引用均通过检查'


def analyze(run_dir):
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))
    records = read_rows(run_dir / 'records.jsonl')
    raw_answers = read_rows(run_dir / 'answers.jsonl')
    raw_judgments = read_rows(run_dir / 'judgments.jsonl')
    failed_answer_attempts = sum(r['status'] != 'ok' for r in raw_answers)
    failed_judge_attempts = sum(r['status'] != 'ok' for r in raw_judgments)
    names = manifest.get('configs') or ['E0','E1','E2','E3','E4']
    draft_name, full_name = ('E4','E5') if 'E7' in names else ('E3','E4')
    source = ROOT / 'data/processed/wiki' / f"{manifest['split']}.jsonl"
    golds = {q['id']: q for q in read_rows(source)}
    output = run_dir / 'analysis'
    output.mkdir(exist_ok=True)
    groups = defaultdict(list)
    for r in records:
        groups[(r['corpus_version'], r['experiment'], 'all')].append(r)
        groups[(r['corpus_version'], r['experiment'], golds[r['id']]['type'])].append(r)
    table = []
    for (version, name, kind), rows in sorted(groups.items()):
        ok = [r for r in rows if r['status'] == 'ok']
        judged = [r for r in ok if r.get('evaluation_status') == 'ok']
        latencies = [r['logical_latency_ms'] / 1000 for r in ok]
        pass_labels = [pass_value(r) for r in rows]
        visible_complete = []
        for r in ok:
            wanted = {f"{version}:{doc}:{i}" for doc, i in golds[r['id']]['refs']}
            visible_complete.append(wanted <= set(reference_map(evidence_payload(r['retrieval']))))
        entry = {
            'version': version, 'experiment': name, 'type': kind, 'n': len(rows),
            'generation_failed': len(rows) - len(ok), 'judge_completed': len(judged),
            'answer_em': sum(r['metrics']['answer_em'] for r in ok) / len(rows),
            'answer_f1': sum(r['metrics']['answer_f1'] for r in ok) / len(rows),
            'semantic_answer_accuracy': mean(r['metrics']['judge_answer_correct'] for r in judged),
            'groundedness': mean(r['metrics']['groundedness'] for r in judged),
            'citation_correctness': mean(r['metrics']['citation_correctness'] for r in judged),
            'regression_pass': mean(pass_labels) if None not in pass_labels else None,
            'regression_pass_lower_bound': sum(x or 0 for x in pass_labels) / len(rows),
            'abstention_rate': mean(r['final']['abstained'] for r in ok),
            'standard_evidence_complete': mean(visible_complete),
            'logical_latency_mean_s': mean(latencies),
            'logical_latency_median_s': float(np.median(latencies)) if latencies else None,
            'logical_latency_p95_s': float(np.percentile(latencies, 95)) if latencies else None,
            'repair_rate': mean(r.get('repaired', False) for r in ok),
            'repair_format_failure_rate': mean(bool(r.get('repair_failure')) for r in ok),
        }
        table.append(entry)
    write_csv(output / 'summary.csv', table)
    by_key = {(r['corpus_version'], r['id'], r['experiment']): r for r in records}
    pairs = []
    for r in records:
        if r['experiment'] != full_name:
            continue
        before = by_key.get((r['corpus_version'], r['id'], draft_name))
        if not before:
            continue
        a, b = pass_value(before), pass_value(r)
        pairs.append({'version': r['corpus_version'], 'id': r['id'],
                      'question': golds[r['id']]['question'],
                      'before_pass': a, 'after_pass': b,
                      'before_answer': before.get('final', {}).get('answer'),
                      'after_answer': r.get('final', {}).get('answer'),
                      'before_f1': before.get('metrics', {}).get('answer_f1', 0),
                      'after_f1': r.get('metrics', {}).get('answer_f1', 0),
                      'repaired': r.get('repaired', False)})
    write_csv(output / 'before_after.csv', pairs)
    changes = []
    for r in records:
        if r['corpus_version'] != 'v1':
            continue
        later = by_key.get(('v2', r['id'], r['experiment']))
        if not later:
            continue
        a, b = pass_value(r), pass_value(later)
        if a is not None and b is not None:
            changes.append({'experiment': r['experiment'], 'id': r['id'], 'v1_pass': a, 'v2_pass': b,
                            'change': 'worse' if a > b else 'better' if b > a else 'same'})
    write_csv(output / 'version_changes.csv', changes)
    cases = []
    categories = Counter()
    for r in records:
        gold = golds[r['id']]
        label = category(r, gold)
        categories[(r['corpus_version'], r['experiment'], label)] += 1
        cases.append({'version': r['corpus_version'], 'experiment': r['experiment'],
                      'id': r['id'], 'type': gold['type'], 'question': gold['question'],
                      'gold_answer': gold['answer'], 'answer': r.get('final', {}).get('answer'),
                      'category': label, 'metrics': r.get('metrics'),
                      'judge_reason': r.get('judge_report', {}).get('reason'),
                      'critic_report': r.get('critic_report'),
                      'error_type': r.get('error_type')})
    (output / 'cases.json').write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding='utf-8')
    write_csv(output / 'error_categories.csv', [dict(version=v, experiment=e, category=c, n=n)
                                              for (v, e, c), n in sorted(categories.items())])
    stage_times = defaultdict(list)
    physical_tokens = Counter()
    for r in records:
        for name, stat in r.get('module_stats', {}).items():
            stage_times[name].append(stat['latency_ms'] / 1000)
            if name != 'draft' or not r.get('draft_reused'):
                physical_tokens['generation'] += stat.get('token_usage', {}).get('total_tokens', 0)
        if not r.get('judge_reused'):
            physical_tokens['judge'] += r.get('judge_stats', {}).get('token_usage', {}).get('total_tokens', 0)
        if r.get('failed_stage_stats'):
            physical_tokens['failed_generation_stage'] += r['failed_stage_stats'].get('token_usage', {}).get('total_tokens', 0)
    for p in read_rows(run_dir / 'plans.jsonl'):
        physical_tokens['planner'] += p.get('token_usage', {}).get('total_tokens', 0)
    timing = [{'stage': name, 'n': len(values), 'mean_s': mean(values),
               'median_s': float(np.median(values)), 'p95_s': float(np.percentile(values, 95))}
              for name, values in sorted(stage_times.items())]
    write_csv(output / 'stage_times.csv', timing)
    (output / 'token_usage.json').write_text(json.dumps(physical_tokens, indent=2), encoding='utf-8')
    def percent(value):
        return '未完成' if value is None else f'{value:.1%}'
    lines = [f"# {'开发题' if manifest['split'] == 'dev' else '正式测试'}结果分析", '',
             f"已保存 {len(records)}/{len(manifest['question_ids']) * len(names) * 2} 条结果；"
             f"问题数为 {len(manifest['question_ids'])}，模型为 {manifest['model']}，独立评分模型为 {manifest['judge_model']}。", '',
             '## 各组表现', '',
             '| 知识库 | 设置 | 题数 | 答案完全匹配 | 含义正确 | 资料支持程度 | 引用正确 | 整体通过 | 平均耗时/秒 |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in table:
        if r['type'] == 'all':
            elapsed = r['logical_latency_mean_s']
            values = [percent(r[k]) for k in ('answer_em', 'semantic_answer_accuracy', 'groundedness',
                                               'citation_correctness', 'regression_pass')]
            lines.append(f"| {r['version']} | {r['experiment']} | {r['n']} | " + ' | '.join(values)
                         + f" | {elapsed:.2f} |" if elapsed is not None else f"| {r['version']} | {r['experiment']} | 无成功运行 |")
    lines += ['', '答案完全匹配采用固定的文字比较；含义正确由独立模型判断。整体通过还要求答案有充分资料支持，所有论述均有引用且引用正确。',
              '表中耗时是各步骤实际耗时之和，包含问题拆分、资料查找、长度处理、生成和检查修改；不包含评分。'
              '共享的步骤也将原始耗时计入每组。这是重建的流程耗时，不能当作每组独立从头运行的实测总时间。', '',
              '## 检查修改带来的变化', '']
    for version in ('v1', 'v2'):
        part = [p for p in pairs if p['version'] == version and p['before_pass'] is not None and p['after_pass'] is not None]
        improved = sum(p['after_pass'] > p['before_pass'] for p in part)
        worse = sum(p['after_pass'] < p['before_pass'] for p in part)
        lines.append(f'- {version}：{len(part)} 道可比较题中，{improved} 道从不通过变为通过，{worse} 道反而变差。')
    lines += ['', '## 知识库扩充后的变化', '']
    for name in names:
        counts = Counter(r['change'] for r in changes if r['experiment'] == name)
        lines.append(f"- {name}：{counts['worse']} 道从通过变为不通过，{counts['better']} 道改善，{counts['same']} 道通过状态未变。")
    lines += ['', '## 主要问题', '']
    full_categories = Counter()
    for c in cases:
        if c['experiment'] == full_name:
            full_categories[c['category']] += 1
    for name, n in full_categories.most_common():
        lines.append(f'- 完整流程中，{name}：{n} 次。')
    lines += ['', '## 调用记录与限制', '',
              f'- 历史运行记录包含 {failed_answer_attempts} 次回答步骤失败、{failed_judge_attempts} 次评分失败尝试。'
              '这些原始记录全部保留。汇总表按每组每题最后保存的结果计算，不把同一道题的重试当成新题。',
              '- 本轮只补做服务超时等未完成请求，没有因为某个答案得分低而重新生成并挑选高分答案。'
              '评分补做时降低同时请求数量、延长网络等待；回答模型、评分模型和模型指令保持不变。',
              f'- 已记录模型用量：{dict(physical_tokens)}。这是模型返回的文字用量，不是人民币金额。',
              '- 超时等未返回用量的请求可能产生额外服务端费用；失败前尚未保存的步骤也可能未计入上述小计。',
              '- 资料长度使用 Qwen 官方分词器统一上限 4096；保留原始句子编号。',
              '- 独立模型评分尚未经过人工抽查，不应当作人工标准。',
              '- 即使温度设为 0，服务端输出仍可能存在差异，因此知识库之间的变化不能全部归因于新增文档。',
              '- 细分题型、逐题案例、检查前后变化、知识库变化和耗时分别保存在本目录的 CSV/JSON 文件中。']
    (output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return {'saved': len(records), 'generation_failed': sum(r['status'] != 'ok' for r in records),
            'judge_missing_or_failed': sum(r['status'] == 'ok' and r.get('evaluation_status') != 'ok' for r in records),
            'report': str(output / 'report.md')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.run), ensure_ascii=False))
