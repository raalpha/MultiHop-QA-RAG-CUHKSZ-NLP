"""Small paired live check: 8 development questions x 2 snapshots x 2 arms."""
import argparse
import json
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import httpx
from generation.core import ROOT, LLMClient, GenerationPipeline, prompt_hashes
from generation.call_store import CallStore, StoredClient
from evaluation.metrics import evaluate, judge_answer
from experiments.run import read_rows, digest
from experiments.study import Journal, save_json, failure
from experiments.analyze import write_csv


def run(args):
    source, out = Path(args.source), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sample = json.loads((source / 'sample.json').read_text(encoding='utf-8'))
    selected = sample['question_ids']
    questions = {q['id']: q for q in read_rows(ROOT / 'data/processed/wiki/dev.jsonl')}
    retrievals = {(r['version'],r['id'],r['variant']):r for r in read_rows(source / 'retrieval.jsonl')}
    client, judge = LLMClient(), LLMClient(judge=True)
    manifest = {'sample': sample, 'versions': ['v1','v2'], 'variants': ['baseline','fixed'],
                'model': client.model, 'judge_model': judge.model, 'base_url': client.base_url,
                'judge_base_url': judge.base_url, 'prompt_hashes': prompt_hashes(),
                'generation_workers': args.workers, 'judge_concurrency': 2,
                'judge_timeout_s': 180, 'top_k': 5, 'evidence_tokens': 4096,
                'retrieval_sha256': digest(source / 'retrieval.jsonl'),
                'code_sha256': {p:digest(ROOT / p) for p in ['retrieval.py','generation/core.py',
                    'generation/budget.py','generation/call_store.py','evaluation/metrics.py',
                    'experiments/validate_retrieval_fix.py']},
                'policy': 'fresh paired full generation/review; identical stage inputs share exact outputs; no test questions; quality comparison only'}
    client.close()
    judge.close()
    path = out / 'manifest.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != manifest:
        raise ValueError('Validation settings changed; select a new output directory')
    save_json(path, manifest)
    def row_key(r): return r['version'],r['id'],r['variant']
    previous = {row_key(r):r for r in read_rows(out / 'records.jsonl')}
    journal = Journal(out / 'records.jsonl')
    store = CallStore(out / 'calls')
    judge_slots = threading.Semaphore(2)

    def work(index, qid, version):
        raw = LLMClient()
        raw_judge = LLMClient(judge=True)
        raw_judge.client.timeout = httpx.Timeout(180)
        raw_judge.client.max_retries = 0
        generator, evaluator = StoredClient(raw,store),StoredClient(raw_judge,store)
        pipeline = GenerationPipeline(generator)
        variants = ['baseline','fixed'] if index%2==0 else ['fixed','baseline']
        try:
            for variant in variants:
                k = version,qid,variant
                old = previous.get(k)
                if old and old['status']=='ok' and old.get('evaluation_status')=='ok':
                    continue
                result = {'id':qid,'version':version,'type':questions[qid]['type'],'variant':variant,
                          'created_at':datetime.now(timezone.utc).isoformat()}
                retrieved = retrievals[k]['retrieval']
                try:
                    if old and old['status']=='ok':
                        result.update(old)
                    else:
                        generated = pipeline.run(retrieved,review=True)
                        result.update(generated,status='ok',metrics=evaluate(generated['final'],questions[qid],retrieved),
                                      standard_evidence_complete=retrievals[k]['complete'])
                    result['evaluation_status']='missing'
                    # Save a completed answer before calling the external evaluator.
                    journal.add(result)
                    try:
                        with judge_slots:
                            metrics,report,stats=judge_answer(evaluator,result['final'],questions[qid],retrieved)
                        result['metrics'].update(metrics)
                        result.update(evaluation_status='ok',judge_report=report,judge_stats=stats)
                    except Exception as exc:
                        result.update(evaluation_status='failed',evaluation_error=failure(exc))
                except Exception as exc:
                    result.update(status='failed',**failure(exc))
                journal.add(result)
                print(f'{version} {qid} {variant}: {result["status"]}, judge {result.get("evaluation_status")}',flush=True)
        finally:
            generator.close()
            evaluator.close()

    jobs=[(q,v) for q in selected for v in ['v1','v2']]
    random.Random(42).shuffle(jobs)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(work,i,q,v) for i,(q,v) in enumerate(jobs)]):
            future.result()
    rows={row_key(r):r for r in read_rows(out/'records.jsonl')}
    save_json(out/'latest.json',list(rows.values()))
    summary=[]
    for variant in ['baseline','fixed']:
        part=[r for r in rows.values() if r['variant']==variant]
        completed=[r for r in part if r.get('evaluation_status')=='ok']
        summary.append({'variant':variant,'n':len(part),'generated':sum(r['status']=='ok' for r in part),
                        'judged':len(completed),
                        'standard_evidence_complete':sum(retrievals[(r['version'],r['id'],variant)]['complete'] for r in part),
                        'answer_em_correct':sum(r.get('metrics',{}).get('answer_em',0) for r in part),
                        'semantic_answer_correct':sum(r['metrics']['judge_answer_correct'] for r in completed),
                        'regression_pass':(sum(r['metrics']['regression_pass'] for r in completed)
                            if len(completed)==len(part) and all(r['metrics']['regression_pass'] is not None for r in completed) else None),
                        'needs_evidence_review':sum(r['metrics'].get('evidence_aware_pass') is None
                            for r in completed if 'evidence_aware_pass' in r['metrics']),
                        'abstentions':sum(r.get('final',{}).get('abstained',False) for r in part)})
    write_csv(out/'summary.csv',summary)
    save_json(out/'status.json',{'expected':32,'saved':len(rows),'generation_ok':sum(r['status']=='ok' for r in rows.values()),
                               'evaluation_ok':sum(r.get('evaluation_status')=='ok' for r in rows.values()),
                               'finished_at':datetime.now(timezone.utc).isoformat()})
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default='results/generation/retrieval_fix_v1')
    parser.add_argument('--out',default='results/generation/retrieval_fix_v1/live_validation')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if not 1<=args.workers<=4: parser.error('Use 1--4 workers')
    try: run(args)
    except Exception as exc:
        print('Validation stopped:',type(exc).__name__)
        raise SystemExit(1)
