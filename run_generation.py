"""Single-question integration entry point; never passes labels to generation."""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from generation.core import ROOT, LLMClient, GenerationPipeline, prompt_hashes
from evaluation.metrics import evaluate, judge_answer


def run(args):
    # A's paths are relative to its root; pin them here, including for VS Code runs.
    os.chdir(ROOT)
    from retrieval import Pipeline
    questions = [json.loads(line) for line in (ROOT / 'data/processed/wiki' / f'{args.split}.jsonl').read_text(encoding='utf-8').splitlines()]
    if not 0 <= args.index < len(questions):
        raise ValueError('Question index out of range')
    gold = questions[args.index]
    pipeline = Pipeline(version=args.version)
    pipeline.retrieve('Warm up encoder', planner='off')
    client = LLMClient()
    judge = LLMClient(judge=True) if args.judge else None
    try:
        if judge and judge.model == client.model:
            raise ValueError('Set JUDGE_MODEL to a distinct model before enabling --judge')
        # Exclude loading, warmup, evaluation, and result I/O from response latency.
        start = perf_counter()
        retrieval = pipeline.retrieve(gold['question'], planner='off' if args.no_planner else 'api')
        generated = GenerationPipeline(client).run(retrieval, review=not args.no_review)
        latency = (perf_counter() - start) * 1000
        result = {'id': gold['id'], 'split': args.split, 'retrieval': retrieval,
                  **generated, 'latency_ms': latency,
                  'metrics': evaluate(generated['final'], gold, retrieval),
                  'draft_metrics': evaluate(generated['draft'], gold, retrieval),
                  'run': {'created_at': datetime.now(timezone.utc).isoformat(),
                          'model': client.model, 'base_url': client.base_url,
                          'prompt_hashes': prompt_hashes(), 'review': not args.no_review}}
        if judge:
            metrics, report, stats = judge_answer(judge, generated['final'], gold, retrieval)
            result['metrics'].update(metrics)
            result['judge_report'], result['judge_stats'] = report, stats
            result['run']['judge_model'] = judge.model
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps({'id': gold['id'], 'answer': generated['final']['answer'],
                          'repaired': generated['repaired'], 'metrics': result['metrics'],
                          'latency_ms': round(latency, 1), 'output': str(path)}, ensure_ascii=False))
    finally:
        client.close()
        if judge:
            judge.close()


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', choices=['dev', 'regression'], default='dev')
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--version', choices=['v1', 'v2'], default='v1')
    parser.add_argument('--no-planner', action='store_true')
    parser.add_argument('--no-review', action='store_true')
    parser.add_argument('--judge', action='store_true', help='Additional paid blinded judge call')
    parser.add_argument('--out', default='results/generation/samples/smoke.json')
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        # SDK exceptions may echo request bodies; do not print them with local keys.
        print(f'Run failed: {type(exc).__name__}. No credentials were printed.', file=sys.stderr)
        sys.exit(1)
