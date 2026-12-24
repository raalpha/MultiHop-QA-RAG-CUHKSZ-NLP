"""Trace missing evidence and replay retrieval only. No paid API calls."""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch
import retrieval
from generation.core import ROOT, evidence_payload, reference_map
from generation.budget import EvidenceBudget
from experiments.run import read_rows, digest
from experiments.study import save_json


def visible_refs(result):
    return set(reference_map(evidence_payload(result)))


def gold_refs(question, version):
    return {f'{version}:{doc}:{i}' for doc, i in question['refs']}


def trace(old, question, documents):
    result = old['retrieval']
    chosen = {d['doc_id']: d for d in result['evidence']}
    candidates = {d for lists in result['rankings'].values() for row in lists for d in row}
    ranks = dict((doc, i) for i, (doc, _) in enumerate(retrieval.fuse(
        [row for lists in result['rankings'].values() for row in lists]), 1))
    visible = visible_refs(result)
    missing = []
    for doc, sentence in question['refs']:
        if f"{result['corpus_version']}:{doc}:{sentence}" in visible:
            continue
        reason = 'budget' if doc in chosen else 'fusion' if doc in candidates else 'not_found'
        missing.append({'doc_id': doc, 'title': documents[doc]['title'], 'sentence_id': sentence,
                        'reason': reason, 'fused_rank': ranks.get(doc),
                        'engine_ranks': {engine: [row.index(doc)+1 if doc in row else None for row in lists]
                                         for engine, lists in result['rankings'].items()}})
    return {'id': question['id'], 'question': question['question'], 'type': question['type'],
            'corpus_version': result['corpus_version'], 'abstained': old['final']['abstained'],
            'queries': result['queries'], 'missing': missing,
            'reasons': sorted({m['reason'] for m in missing})}


def run(args):
    old_dir = Path(args.source)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    questions = read_rows(ROOT / 'data/processed/wiki/dev.jsonl')
    qs = {q['id']: q for q in questions}
    previous = {(r['corpus_version'], r['id']): r for r in read_rows(old_dir / 'records.jsonl')
                if r['experiment'] == 'E4'}
    # Decide the API validation sample before inspecting the new retrieval results.
    rng = random.Random(20261216)
    by_type = defaultdict(list)
    for q in questions:
        by_type[q['type']].append(q)
    selected = [q['id'] for kind in sorted(by_type) for q in rng.sample(by_type[kind], 2)]
    save_json(out / 'sample.json', {'seed': 20261216, 'question_ids': selected,
                                   'policy': 'two questions per type, selected before new results; no formal test questions'})
    budget = EvidenceBudget()
    diagnostics, results = [], []
    for version in ('v1', 'v2'):
        baseline = retrieval.Pipeline(version=version, title_aliases=False)
        improved = retrieval.Pipeline(version=version, title_aliases=True)
        documents = {d['doc_id']: d for d in baseline.docs}
        for question in questions:
            old = previous[(version, question['id'])]
            diagnostics.append(trace(old, question, documents))
            saved = old['retrieval']
            expected = gold_refs(question, version)
            results.append({'id': question['id'], 'type': question['type'], 'version': version,
                            'variant': 'baseline', 'retrieval': saved,
                            'complete': int(expected <= visible_refs(saved))})
            with patch.object(retrieval, 'plan', lambda q, mode: saved['queries']):
                # Assert that the legacy flags reproduce saved candidates and selection.
                replay = baseline.retrieve(question['question'], fusion='rrf')
                assert replay['rankings'] == saved['rankings']
                assert [d['doc_id'] for d in replay['evidence']] == [d['doc_id'] for d in saved['evidence']]
                for name, pipeline, fusion in [('fusion_only', baseline, 'balanced'),
                                               ('aliases_only', improved, 'rrf'),
                                               ('fixed', improved, 'balanced')]:
                    result = budget.apply(pipeline.retrieve(question['question'], fusion=fusion))
                    results.append({'id': question['id'], 'type': question['type'], 'version': version,
                                    'variant': name, 'retrieval': result,
                                    'complete': int(expected <= visible_refs(result))})
    (out / 'trace.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in diagnostics), encoding='utf-8')
    (out / 'retrieval.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in results), encoding='utf-8')
    groups = defaultdict(list)
    for r in results:
        groups[(r['version'], r['variant'])].append(r)
    summary = [{'version': v, 'variant': name, 'n': len(part), 'complete': sum(r['complete'] for r in part)}
               for (v, name), part in sorted(groups.items())]
    with (out / 'summary.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    missed = [r for r in diagnostics if r['missing'] and r['abstained']]
    counts = Counter('+'.join(r['reasons']) for r in missed)
    comparisons = []
    lookup = {(r['version'], r['id'], r['variant']): r for r in results}
    for version in ('v1', 'v2'):
        for q in questions:
            a, b = [lookup[(version, q['id'], name)] for name in ('baseline', 'fixed')]
            comparisons.append({'id': q['id'], 'version': version, 'type': q['type'],
                                'before_complete': a['complete'], 'after_complete': b['complete']})
    save_json(out / 'diagnosis.json', {'target_cases': len(missed), 'reason_combinations': dict(counts),
        'comparisons': comparisons,
        'resolved_target_cases': sum(lookup[(r['corpus_version'],r['id'],'fixed')]['complete'] for r in missed),
        'new_incomplete_cases': sum(r['before_complete'] and not r['after_complete'] for r in comparisons),
        'code_sha256': {p: digest(ROOT / p) for p in ['retrieval.py','generation/budget.py','experiments/trace_retrieval.py']}})
    print(json.dumps({'reason_combinations': counts, 'summary': summary,
                       'resolved_target_cases': sum(lookup[(r['corpus_version'],r['id'],'fixed')]['complete'] for r in missed),
                       'new_incomplete_cases': sum(r['before_complete'] and not r['after_complete'] for r in comparisons)}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='results/generation/dev_full_v1')
    parser.add_argument('--out', default='results/generation/retrieval_fix_v1')
    run(parser.parse_args())
