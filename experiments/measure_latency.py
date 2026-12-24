"""Measure complete fresh responses on a fixed stratified sample; no judge calls."""
import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
from generation.core import ROOT, LLMClient, GenerationPipeline, prompt_hashes
from generation.budget import EvidenceBudget
from experiments.study import CONFIGS
from experiments.run import read_rows, digest
from experiments.study import Journal, save_json, failure


def run(args):
    os.chdir(ROOT)
    from retrieval import Pipeline
    by_type = {}
    for q in read_rows(ROOT / 'data/processed/wiki' / f'{args.split}.jsonl'):
        by_type.setdefault(q['type'], []).append(q)
    rng = random.Random(42)
    questions = [rng.choice(group) for group in by_type.values()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    client = LLMClient()
    settings = {'split': args.split, 'question_ids': [q['id'] for q in questions],
                'configs': ['E0', 'E4', 'E5'], 'versions': ['v1', 'v2'],
                'model': client.model, 'workers': args.workers, 'evidence_tokens': 4096,
                'prompt_hashes': prompt_hashes(), 'code_sha256': {
                    f: digest(ROOT / f) for f in ['retrieval.py', 'vectors.py', 'generation/core.py',
                                                   'generation/budget.py', 'experiments/measure_latency.py']}}
    client.close()
    manifest = out / 'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != settings:
        raise ValueError('Settings changed: select a new output directory')
    save_json(manifest, settings)
    rows = read_rows(out / 'records.jsonl')
    completed = {(r['id'], r['corpus_version'], r['experiment']) for r in rows}
    journal = Journal(out / 'records.jsonl')

    def work(q, version, name):
        pipeline = Pipeline(version=version)
        pipeline.retrieve('Warm up encoder', planner='off')
        budget = EvidenceBudget()
        local = LLMClient()
        base = {'id': q['id'], 'type': q['type'], 'corpus_version': version, 'experiment': name}
        start = perf_counter()
        try:
            retrieved = pipeline.retrieve(q['question'], **CONFIGS[name])
            retrieved = budget.apply(retrieved)
            result = GenerationPipeline(local).run(retrieved, review=name == 'E5')
            row = {**base, 'status': 'ok', 'measured_latency_ms': (perf_counter() - start) * 1000,
                   'final': result['final'], 'module_stats': result['module_stats'],
                   'retrieval_latency_ms': retrieved['latency_ms'],
                   'evidence_budget': retrieved['evidence_budget'], 'repair_failure': result['repair_failure']}
        except Exception as exc:
            row = {**base, 'status': 'failed', **failure(exc),
                   'measured_latency_ms': (perf_counter() - start) * 1000}
        finally:
            local.close()
        journal.add(row)
        print(f"Measured: {version} {q['id']} {name} {row['status']}", flush=True)
        return row

    jobs = [(q, v, name) for q in questions for v in ('v1', 'v2') for name in ('E0', 'E4', 'E5')
            if (q['id'], v, name) not in completed]
    rng.shuffle(jobs)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(work, *job) for job in jobs]):
            rows.append(future.result())
    import numpy as np
    from experiments.analyze import write_csv
    summary = []
    for name in ('E0', 'E4', 'E5'):
        part = [r for r in rows if r['experiment'] == name and r['status'] == 'ok']
        values = [r['measured_latency_ms'] / 1000 for r in part]
        summary.append({'experiment': name, 'n': len(part),
                        'mean_s': float(np.mean(values)) if values else None,
                        'median_s': float(np.median(values)) if values else None,
                        'p95_s': float(np.percentile(values, 95)) if values else None})
    write_csv(out / 'summary.csv', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['dev', 'regression'], default='dev')
    parser.add_argument('--out', required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.workers <= 8:
        parser.error('Use 1--8 workers')
    try:
        print(json.dumps(run(args)))
    except Exception as exc:
        print(f'Latency measurement stopped: {type(exc).__name__}')
        raise SystemExit(1)
