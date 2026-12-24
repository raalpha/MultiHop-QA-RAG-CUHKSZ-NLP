"""E0--E4 runner with fixed queries across snapshots and paired E3/E4 drafts.

Run from A's root: python -m experiments.run --limit 2
Defaults to a small development run. --limit 0 selects the entire chosen split.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from generation.core import ROOT, LLMClient, GenerationPipeline, prompt_hashes
from evaluation.metrics import evaluate, judge_answer

CONFIGS = {
    'E0': {'planner': 'off', 'engines': ['vector'], 'rrf': False},
    'E1': {'planner': 'api', 'engines': ['vector'], 'rrf': True},
    'E2': {'planner': 'api', 'engines': ['vector', 'bm25'], 'rrf': True},
    'E3': {'planner': 'api', 'engines': ['vector', 'bm25', 'graph'], 'rrf': True},
    'E4': {'planner': 'api', 'engines': ['vector', 'bm25', 'graph'], 'rrf': True},
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def append(path, row):
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
        f.flush()


def summarize(rows, output):
    """Keep failures in denominators; missing judge labels remain missing."""
    import numpy as np
    groups = defaultdict(list)
    for row in rows:
        groups[(row['corpus_version'], row['experiment'])].append(row)
    summary = []
    for (version, config), part in sorted(groups.items()):
        ok = [r for r in part if r['status'] == 'ok']
        item = {'version': version, 'experiment': config, 'attempted': len(part),
                'succeeded': len(ok), 'failed': len(part) - len(ok)}
        for name in ('answer_em', 'answer_f1', 'supporting_fact_f1', 'citation_validity',
                     'groundedness', 'citation_correctness', 'regression_pass'):
            measured = [r['metrics'][name] for r in ok if r['metrics'].get(name) is not None]
            denominator = len(measured) if name in ('groundedness','citation_correctness') else len(part)
            item[name] = sum(measured) / denominator if measured else ''
            if name=='regression_pass' and any(r['metrics'].get(name) is None for r in ok):
                item[name]=''
        item['judge_evaluated'] = sum('regression_pass' in r['metrics'] for r in ok)
        item['pending_evidence_review'] = sum(r['metrics'].get('evidence_aware_pass') is None
                                            for r in ok if 'evidence_aware_pass' in r['metrics'])
        values = [r['logical_latency_ms'] for r in ok]
        item['logical_latency_mean_ms'] = float(np.mean(values)) if values else ''
        item['logical_latency_p95_ms'] = float(np.percentile(values, 95)) if values else ''
        paired = [r for r in ok if r['experiment'] == 'E4']
        item['answer_f1_delta'] = (sum(r['metrics']['answer_f1'] - r['draft_metrics']['answer_f1']
                                      for r in paired) / len(paired)) if paired else ''
        summary.append(item)
    if summary:
        with output.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    return summary


def run(args):
    os.chdir(ROOT)
    import retrieval as a
    client = LLMClient()
    judge = LLMClient(judge=True) if args.judge else None
    if judge and judge.model == client.model:
        client.close()
        judge.close()
        raise ValueError('Set JUDGE_MODEL to a distinct model before enabling --judge')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    source = ROOT / 'data/processed/wiki' / f'{args.split}.jsonl'
    questions = read_rows(source)
    if args.limit:
        # Round robin across A's four question types, rather than only first type.
        groups = defaultdict(list)
        for q in questions:
            groups[q['type']].append(q)
        questions = [group[i] for i in range(max(map(len, groups.values())))
                     for group in groups.values() if i < len(group)][:args.limit]
    manifest = {
        "embedding_model": os.getenv("EMBEDDING_MODEL", "local-minilm"),
        "embedding_base_url": os.getenv("EMBEDDING_BASE_URL", "https://api.siliconflow.cn/v1"),
        'schema_version': 1, 'split': args.split, 'question_ids': [q['id'] for q in questions],
        'versions': args.versions, 'configs': CONFIGS, 'top_k': 5, 'candidate_k': 10,
        'evidence_policy': 'all original sentences in top-5 documents; no truncation',
        'model': client.model, 'base_url': client.base_url,
        'judge_model': judge.model if judge else None,
        'judge_base_url': judge.base_url if judge else None,
        'prompt_hashes': prompt_hashes(), 'questions_sha256': digest(source),
        'corpus_sha256': {v: digest(ROOT / 'data/processed/wiki' / v / 'docs.jsonl') for v in args.versions},
        'code_sha256': {str(p.relative_to(ROOT)): digest(p) for p in
                        [ROOT / 'retrieval.py', ROOT / 'vectors.py', ROOT / 'generation/core.py',
                         ROOT / 'evaluation/metrics.py', Path(__file__).resolve()]},
        'latency_policy': 'reconstructed retrieval+generation stage wall times; includes reused planner/draft costs; excludes judge/index/I-O',
    }
    manifest_path = out / 'manifest.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding='utf-8')) != manifest:
            raise ValueError('Run settings changed; select a new --out directory')
        if not args.resume:
            raise ValueError('Existing run: use --resume or a new --out directory')
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    target = out / 'records.jsonl'
    previous = read_rows(target)
    records = {(r['corpus_version'], r['id'], r['experiment']): r for r in previous}
    if len(records) != len(previous):
        raise ValueError('Duplicate experiment records')
    plans_path = out / 'plans.jsonl'
    plans = {r['id']: r for r in read_rows(plans_path)}
    generation = GenerationPipeline(client)
    try:
        for version in args.versions:
            pipeline = a.Pipeline(version=version)
            pipeline.retrieve('Warm up encoder', planner='off')
            for gold in questions:
                keys = [(version, gold['id'], config) for config in CONFIGS]
                if all(key in records for key in keys):
                    continue
                if gold['id'] not in plans:
                    start = perf_counter()
                    queries = a.plan(gold['question'])
                    cached = {'id': gold['id'], 'queries': queries,
                              'planner_latency_ms': (perf_counter() - start) * 1000}
                    append(plans_path, cached)
                    plans[gold['id']] = cached
                plan = plans[gold['id']]
                for config, settings in CONFIGS.items():
                    key = (version, gold['id'], config)
                    if key in records:
                        continue
                    start = perf_counter()
                    base = {'id': gold['id'], 'type': gold['type'], 'corpus_version': version,
                            'experiment': config, 'created_at': datetime.now(timezone.utc).isoformat()}
                    try:
                        e3 = records.get((version, gold['id'], 'E3'))
                        if config == 'E4' and (not e3 or e3['status'] != 'ok'):
                            raise RuntimeError('E3 draft unavailable for paired comparison')
                        if config == 'E4':
                            retrieved = e3['retrieval']
                            draft_bundle = (e3['draft'], e3['module_stats']['draft'])
                        else:
                            # A remains unchanged. Override only planning in this synchronous call.
                            with patch.object(a, 'plan', lambda q, mode: [q] if mode == 'off' else plan['queries']):
                                retrieved = pipeline.retrieve(gold['question'], **settings)
                            if settings['planner'] == 'api':
                                overhead = retrieved['timings']['planner']
                                retrieved['timings']['planner'] = plan['planner_latency_ms']
                                retrieved['latency_ms'] += plan['planner_latency_ms'] - overhead
                            draft_bundle = None
                        generated = generation.run(retrieved, review=config == 'E4', draft_bundle=draft_bundle)
                        metrics = evaluate(generated['final'], gold, retrieved)
                        draft_metrics = evaluate(generated['draft'], gold, retrieved)
                        result = {**base, 'status': 'ok', 'retrieval': retrieved, **generated,
                                  'logical_latency_ms': retrieved['latency_ms'] + generated['generation_latency_ms'],
                                  'metrics': metrics, 'draft_metrics': draft_metrics}
                        if judge:
                            judged, report, stats = judge_answer(judge, generated['final'], gold, retrieved)
                            metrics.update(judged)
                            result['judge_report'], result['judge_stats'] = report, stats
                            if config == 'E4':
                                draft_metrics.update(e3['metrics'])
                        result['execution_including_evaluation_ms'] = (perf_counter() - start) * 1000
                    except Exception as exc:
                        result = {**base, 'status': 'failed', 'error_type': type(exc).__name__,
                                  'execution_including_evaluation_ms': (perf_counter() - start) * 1000}
                        if hasattr(exc, 'details'):
                            result['error_details'] = exc.details
                            result['failed_stage_stats'] = exc.stats
                    append(target, result)
                    records[key] = result
                    print(f'{version} {gold["id"]} {config}: {result["status"]}', flush=True)
                    summarize(list(records.values()), out / 'summary.csv')
    finally:
        client.close()
        if judge:
            judge.close()
    return summarize(list(records.values()), out / 'summary.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['dev', 'regression'], default='dev')
    parser.add_argument('--versions', nargs='+', choices=['v1', 'v2'], default=['v1', 'v2'])
    parser.add_argument('--limit', type=int, default=2)
    parser.add_argument('--judge', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--out', default='results/generation/dev_pilot')
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('--limit must be nonnegative')
    try:
        run(args)
    except Exception as exc:
        print(f'Experiment stopped: {type(exc).__name__}. Check configuration and checkpoint files.', file=sys.stderr)
        sys.exit(1)
