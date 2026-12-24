"""Resume the 160-question BGE run. Default is an offline check."""
import argparse
import json
import shutil
import subprocess
import sys
import threading
from openai import APIConnectionError, APIStatusError
from experiments import study
from experiments.bge_table import report

src = study.ROOT / 'results/generation/bge_regression_v1'
dst = src.with_name(src.name + '_resumed')
lock = threading.Lock()
stop = threading.Event()
errors = 0


class GuardedClient(study.LLMClient):
    def complete(self, stage, payload, validator):
        global errors
        if stop.is_set():
            raise InterruptedError('API paused')
        try:
            result = super().complete(stage, payload, validator)
        except (APIConnectionError, APIStatusError) as exc:
            status = getattr(exc, 'status_code', None)
            with lock:
                errors += 1
                print(stage, type(exc).__name__, 'HTTP', status, flush=True)
                if status in (401, 402, 403, 429) or errors >= 4:
                    stop.set()
            raise
        with lock:
            errors = 0
        return result


class GuardedJournal(study.Journal):
    def add(self, row):
        if stop.is_set() and row.get('status') == 'failed':
            raise InterruptedError('API paused')
        super().add(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    base = dst if dst.exists() else src
    manifest = json.loads((base/'manifest.json').read_text(encoding='utf8'))
    if manifest['split'] != 'regression' or manifest['configs'] != study.CONFIGS:
        raise ValueError('Unexpected settings')
    ids = set(manifest['question_ids'])
    if len(ids) != 160:
        raise ValueError('Unexpected question count')
    def rows(name):
        return study.read_rows(base/(name+'.jsonl'))
    expected = {(v,i,e) for v in ('v1','v2') for i in ids for e in study.CONFIGS}
    if ({x['id'] for x in rows('plans') if x['status']=='ok'} != ids or
        {study.key(x) for x in rows('prepared')} != {k for k in expected if k[2]!='E5'}):
        raise ValueError('Incomplete retrieval cache')
    good = {}
    for name in ('answers','judgments'):
        latest = {study.key(x):x for x in rows(name)}
        if not latest.keys() <= expected:
            raise ValueError('Unexpected row keys')
        good[name] = {k:r for k,r in latest.items() if r['status']=='ok'}
    if not good['judgments'].keys() <= good['answers'].keys():
        raise ValueError('Unmatched judgments')
    print('Reuse:',len(good['answers']),'answers,',len(good['judgments']),'judgments')
    print('Generate:',len(expected)-len(good['answers']),' | Existing answers needing judge:',
          len(good['answers'])-len(good['judgments']),flush=True)
    if not args.run:
        return
    if (dst/'manifest.json').exists() and not (dst/'manifest.json').samefile(base/'manifest.json'):
        raise ValueError('Unexpected destination')
    if not dst.exists():
        staging = dst.with_name(dst.name+'.init')
        staging.mkdir()
        for f in ('manifest.json','plans.jsonl','prepared.jsonl'):
            shutil.copy2(src/f, staging/f)
        # Publish the directory only after seeding both journals.
    for name, items in good.items():
        path = (dst if base == dst else staging)/(name+'.jsonl')
        tmp = path.with_suffix('.tmp')
        with tmp.open('w',encoding='utf8') as stream:
            for row in items.values():
                stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        if path.exists():
            with path.open(encoding='utf8') as stream, (dst/'retry_failures.log').open('a',encoding='utf8') as hist:
                for line in stream:
                    if json.loads(line)['status']!='ok':
                        hist.write(name+' '+line)
        tmp.replace(path)
    if base == src:
        staging.rename(dst)
    study.LLMClient = GuardedClient
    study.Journal = GuardedJournal
    try:
        records = study.run(argparse.Namespace(split='regression',limit=0,out=str(dst),
                            workers=manifest['workers'],evidence_tokens=manifest['evidence_tokens'],retry_judge=True))
    except InterruptedError:
        sys.exit('API paused. Check provider status and balance, then repeat the same command.')
    if len(records)!=len(expected) or any(x['evaluation_status']!='ok' for x in records):
        sys.exit('Incomplete. See status.json. Repeat the same command to retry failed items.')
    report(dst)
    subprocess.run([sys.executable,'-m','experiments.bge_pairs',str(dst)],check=True)
    print('Completed:',dst)


if __name__=='__main__':
    main()

