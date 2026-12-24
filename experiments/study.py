"""Frozen full study. Generation and independent evaluation are saved separately.

python -m experiments.study --split dev --out results/generation/bge_dev_run02
"""
import argparse
import copy
import hashlib
import json
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from generation.core import ROOT, LLMClient, GenerationPipeline, prompt_hashes
from generation.budget import EvidenceBudget
from evaluation.metrics import evaluate, judge_answer
from experiments.run import CONFIGS as BASE, read_rows, digest

CONFIGS = {
    **{k: BASE[k] for k in ('E0','E1','E2')},
    'E3': dict(BASE['E3'], fusion='rrf'),
    'E4': dict(BASE['E3'], fusion='balanced'),
    'E5': dict(BASE['E4'], fusion='balanced'),
    'E6': dict(BASE['E3'], planner='off', fusion='balanced'),
    'E7': dict(BASE['E3'], engines=['vector','graph'], fusion='balanced'),
}
DRAFTS = [k for k in CONFIGS if k != 'E5']


def key(row):
    return (row['corpus_version'], row['id'], row['experiment'])


def save_json(path, data):
    partial = path.with_suffix(path.suffix + '.tmp')
    partial.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    partial.replace(path)


class Journal:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()

    def add(self, row):
        with self.lock, self.path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            f.flush()


def failure(exc):
    result = {'error_type': type(exc).__name__}
    if hasattr(exc, 'details'):
        result['error_details'] = exc.details
        result['failed_stage_stats'] = exc.stats
    return result


def combine(out):
    answers = {key(r): r for r in read_rows(out / 'answers.jsonl')}
    judgments = {key(r): r for r in read_rows(out / 'judgments.jsonl')}
    rows = []
    for k, answer in sorted(answers.items()):
        row = copy.deepcopy(answer)
        judged = judgments.get(k)
        row['evaluation_status'] = judged['status'] if judged else 'missing'
        if judged and judged['status'] == 'ok':
            row['metrics'].update(judged['metrics'])
            row['judge_report'] = judged['report']
            row['judge_stats'] = judged['stats']
            row['judge_reused'] = judged.get('reused_from')
        elif judged:
            row['evaluation_error'] = judged
        rows.append(row)
    path = out / 'records.jsonl'
    partial = path.with_suffix('.jsonl.tmp')
    partial.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    partial.replace(path)
    return rows


def run(args):
    os.chdir(ROOT)
    import retrieval as a
    source = ROOT / 'data/processed/wiki' / f'{args.split}.jsonl'
    questions = read_rows(source)
    if args.limit:
        by_type = {}
        for q in questions:
            by_type.setdefault(q['type'], []).append(q)
        questions = [g[i] for i in range(max(map(len, by_type.values())))
                     for g in by_type.values() if i < len(g)][:args.limit]
    budget = EvidenceBudget(args.evidence_tokens)
    client, judge = LLMClient(), LLMClient(judge=True)
    if judge.model == client.model:
        client.close()
        judge.close()
        raise ValueError('Generation and judge models must differ')
    versions = ['v1', 'v2']
    code = ['retrieval.py', 'vectors.py', 'generation/core.py', 'generation/budget.py',
            'evaluation/calibrated.py', 'evaluation/metrics.py', 'experiments/run.py', 'experiments/study.py']
    settings = {
        'embedding_model': os.getenv('EMBEDDING_MODEL'),
        'index_sha256': {v: {f.name:digest(f) for f in (ROOT/'data/processed/wiki'/v).glob('*.npy')} for v in versions},
        'schema_version': 3, 'split': args.split,
        'question_ids': [q['id'] for q in questions], 'versions': versions, 'configs': CONFIGS,
        'top_k': 5, 'candidate_k': 10, 'evidence_tokens': args.evidence_tokens,
        'tokenizer_sha256': budget.fingerprint, 'model': client.model, 'base_url': client.base_url,
        'judge_model': judge.model, 'judge_base_url': judge.base_url,
        'temperature': 0, 'draft_max_tokens': 1024, 'review_max_tokens': 2048,
        'critic_rounds': 1, 'repair_rounds': 1, 'format_attempts': 2,
        'workers': args.workers, 'prompt_hashes': prompt_hashes(),
        'questions_sha256': digest(source),
        'corpus_sha256': {v: digest(ROOT / 'data/processed/wiki' / v / 'docs.jsonl') for v in versions},
        'code_sha256': {name: digest(ROOT / name) for name in code},
        'latency_policy': 'sum of measured planner, search, budget, generation stages; reused work counted in each logical response; judge excluded',
        'judge_reuse_policy': 'identical answer+evidence reuses the same blinded judgment',
    }
    client.close()
    judge.close()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / 'manifest.json'
    if manifest.exists():
        saved = json.loads(manifest.read_text(encoding='utf-8'))
        saved.pop('original_code_sha256', None)
        if saved != settings:
            raise ValueError('Frozen settings differ. Use a fresh output directory.')
    else:
        save_json(manifest, settings)
    print(f'Study: {len(questions)} questions x 2 snapshots x {len(CONFIGS)} configurations; {args.workers} workers', flush=True)
    plans = {r['id']: r for r in read_rows(out / 'plans.jsonl')}
    plan_log = Journal(out / 'plans.jsonl')

    def make_plan(q):
        trace = {}
        start = perf_counter()
        try:
            queries = a.plan(q['question'], trace=trace)
            result = {'id': q['id'], 'queries': queries, 'status': 'ok'}
        except Exception as exc:
            if type(exc).__name__ in ('AuthenticationError', 'PermissionDeniedError'):
                raise
            result = {'id': q['id'], 'queries': [q['question']], 'status': 'fallback', **failure(exc)}
        result.update(trace)
        result['planner_latency_ms'] = (perf_counter() - start) * 1000
        plan_log.add(result)
        return result

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(make_plan, q) for q in questions if q['id'] not in plans]
        for task in as_completed(jobs):
            item = task.result()
            plans[item['id']] = item
            print(f'Plans saved: {len(plans)}/{len(questions)}', flush=True)
    prepared = {key(r): r for r in read_rows(out / 'prepared.jsonl')}
    prepared_log = Journal(out / 'prepared.jsonl')
    # Local searches remain serial: A's temporary planner override is never shared
    # across concurrent tasks. API generation below uses no mutable search state.
    for version in versions:
        missing = [(q, name) for q in questions for name in DRAFTS
                   if (version, q['id'], name) not in prepared]
        if not missing:
            continue
        pipeline = a.Pipeline(version=version)
        pipeline.retrieve('Warm up encoder', planner='off')
        for q, name in missing:
            cached = plans[q['id']]
            with patch.object(a, 'plan', lambda question, mode: [question] if mode == 'off' else cached['queries']):
                retrieved = pipeline.retrieve(q['question'], **CONFIGS[name])
            local_search_ms = retrieved['latency_ms'] - retrieved['timings']['planner']
            plan_ms = cached['planner_latency_ms'] if CONFIGS[name]['planner'] != 'off' else 0.0
            retrieved['timings']['planner'] = plan_ms
            retrieved['latency_ms'] = local_search_ms + plan_ms
            start = perf_counter()
            retrieved = budget.apply(retrieved)
            budget_ms = (perf_counter() - start) * 1000
            retrieved['timings']['budget'] = budget_ms
            retrieved['latency_ms'] += budget_ms
            row = {'id': q['id'], 'corpus_version': version, 'experiment': name, 'retrieval': retrieved}
            prepared_log.add(row)
            prepared[key(row)] = row
        print(f'{version}: evidence prepared', flush=True)
    answers = {key(r): r for r in read_rows(out / 'answers.jsonl')}
    judgments = {key(r): r for r in read_rows(out / 'judgments.jsonl')}
    answer_log, judge_log = Journal(out / 'answers.jsonl'), Journal(out / 'judgments.jsonl')
    progress_lock = threading.Lock()
    done = [len(answers)]
    total = len(questions) * len(versions) * len(CONFIGS)

    def work_question(index, q):
        local_answers = {}
        generator, evaluator = LLMClient(), LLMClient(judge=True)
        pipeline = GenerationPipeline(generator)
        ordering = versions if index % 2 == 0 else list(reversed(versions))
        try:
            for version in ordering:
                order = DRAFTS.copy()
                random.Random(42 + index).shuffle(order)
                order.insert(order.index('E4') + 1, 'E5')
                for name in order:
                    k = (version, q['id'], name)
                    base = {'id': q['id'], 'type': q['type'], 'experiment': name,
                            'corpus_version': version, 'created_at': datetime.now(timezone.utc).isoformat()}
                    existing = answers.get(k)
                    if existing:
                        result = existing
                    else:
                        try:
                            retrieved = prepared[(version, q['id'], 'E4' if name == 'E5' else name)]['retrieval']
                            draft = local_answers.get((version, 'E4'))
                            if name == 'E5' and (not draft or draft['status'] != 'ok'):
                                raise RuntimeError('Paired draft unavailable')
                            bundle = (draft['draft'], draft['module_stats']['draft']) if name == 'E5' else None
                            generated = pipeline.run(retrieved, review=name == 'E5', draft_bundle=bundle)
                            result = {**base, 'status': 'ok', 'retrieval': retrieved, **generated,
                                      'logical_latency_ms': retrieved['latency_ms'] + generated['generation_latency_ms'],
                                      'metrics': evaluate(generated['final'], q, retrieved),
                                      'draft_metrics': evaluate(generated['draft'], q, retrieved)}
                        except Exception as exc:
                            result = {**base, 'status': 'failed', **failure(exc)}
                        answer_log.add(result)
                        with progress_lock:
                            done[0] += 1
                            print(f'Answers saved {done[0]}/{total}: {version} {q["id"]} {name} {result["status"]}', flush=True)
                    local_answers[(version, name)] = result
                    if result['status'] != 'ok':
                        continue
                    judged = judgments.get(k)
                    if not judged or (args.retry_judge and judged['status'] != 'ok'):
                        try:
                            previous = judgments.get((version, q['id'], 'E4'))
                            e4 = local_answers.get((version, 'E4'))
                            if name == 'E5' and e4 and result['final'] == e4['final'] and previous and previous['status'] == 'ok':
                                judged = {**base, 'status': 'ok', 'metrics': previous['metrics'],
                                          'report': previous['report'], 'stats': previous['stats'], 'reused_from': 'E4'}
                            else:
                                metrics, report, stats = judge_answer(evaluator, result['final'], q, result['retrieval'])
                                judged = {**base, 'status': 'ok', 'metrics': metrics, 'report': report, 'stats': stats}
                        except Exception as exc:
                            judged = {**base, 'status': 'failed', **failure(exc)}
                        judge_log.add(judged)
                        # Each question belongs to one worker: its E4/E5 cache is private.
                        judgments[k] = judged
                    if judged['status'] != 'ok':
                        print(f'Evaluation failed: {version} {q["id"]} {name} {judged["error_type"]}', flush=True)
        finally:
            generator.close()
            evaluator.close()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work_question, i, q) for i, q in enumerate(questions)]
        for task in as_completed(futures):
            task.result()
            with answer_log.lock, judge_log.lock:
                combine(out)
    rows = combine(out)
    status = {'expected': total, 'answers_saved': len(rows),
              'generation_succeeded': sum(r['status'] == 'ok' for r in rows),
              'evaluation_succeeded': sum(r['evaluation_status'] == 'ok' for r in rows),
              'finished_at': datetime.now(timezone.utc).isoformat()}
    save_json(out / 'status.json', status)
    print(json.dumps(status), flush=True)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['dev', 'regression'], default='dev')
    parser.add_argument('--out', required=True)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--evidence-tokens', type=int, default=4096)
    parser.add_argument('--retry-judge', action='store_true')
    args = parser.parse_args()
    if args.limit < 0 or not 1 <= args.workers <= 8:
        parser.error('Use a nonnegative limit and 1--8 workers')
    try:
        run(args)
    except Exception as exc:
        print(f'Study stopped: {type(exc).__name__}. Keys and raw SDK errors are hidden.', file=sys.stderr)
        sys.exit(1)
