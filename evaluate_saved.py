"""Evaluate a saved single-question result without repeating generation/retrieval."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from generation.core import ROOT, LLMClient, prompt_hashes
from evaluation.metrics import evaluate, judge_answer


def run(args):
    source = Path(args.input)
    saved = json.loads(source.read_text(encoding='utf-8'))
    split = saved['split']
    golds = [json.loads(line) for line in (ROOT / 'data/processed/wiki' / f'{split}.jsonl').read_text(encoding='utf-8').splitlines()]
    gold = next(q for q in golds if q['id'] == saved['id'])
    if gold['question'] != saved['retrieval']['question']:
        raise ValueError('Saved question does not match evaluation labels')
    client = LLMClient(judge=True)
    if client.model == saved['run']['model']:
        client.close()
        raise ValueError('Set JUDGE_MODEL to a different model than generation')
    result = {'id': gold['id'], 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'judge_model': client.model, 'judge_prompt_sha256': prompt_hashes()['judge']}
    try:
        for stage in ['draft', 'final']:
            answer = saved[stage]
            metrics, report, stats = judge_answer(client, answer, gold, saved['retrieval'])
            result[stage] = {'metrics': {**evaluate(answer, gold, saved['retrieval']), **metrics},
                             'report': report, 'stats': stats}
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps({'id': gold['id'], 'judge_model': client.model,
                          'draft': result['draft']['metrics'], 'final': result['final']['metrics'],
                          'output': str(out)}, ensure_ascii=False))
    finally:
        client.close()


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--out', required=True)
    try:
        run(parser.parse_args())
    except Exception as exc:
        print(f'Evaluation failed: {type(exc).__name__}. No credentials were printed.', file=sys.stderr)
        sys.exit(1)
