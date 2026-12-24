import argparse,csv,json,random
from pathlib import Path
import numpy as np
from openai import APITimeoutError
from time import perf_counter
from retrieval import Pipeline,read,planner_key,PlannerFormatError

configs={
    'E0':dict(planner='off',engines=['vector'],rrf=False),
    'E1':dict(engines=['vector']),
    'E2':dict(engines=['vector','bm25']),
    'E3':{},
    'no_plan':dict(planner='off'),
    'no_rrf':dict(rrf=False),
    'no_vector':dict(engines=['bm25','graph']),
    'no_bm25':dict(engines=['vector','graph'])
}

def measure(gold,ids):
    hits=[i for i,x in enumerate(ids,1) if x in gold]
    return dict(recall=len(set(ids)&set(gold))/len(gold),mrr=1/hits[0] if hits else 0,
                complete=int(set(gold)<=set(ids)))

def run_config(pipeline, q, name):
    start = perf_counter()
    try:
        return pipeline.retrieve(q['question'], **configs[name])
    except (PlannerFormatError, APITimeoutError) as exc:
        reason = 'api_timeout' if isinstance(exc, APITimeoutError) else 'invalid_output'
        failed_ms = (perf_counter() - start) * 1000
        print(f"Warning: {pipeline.version} {q['id']} {name}: {reason}, using original question", flush=True)
        r = pipeline.retrieve(q['question'], **{**configs[name], 'planner': 'off'})
        r['planner_fallback'] = reason
        r['timings']['planner'] += failed_ms
        r['latency_ms'] = (perf_counter() - start) * 1000
        return r


def main(a):
    planner_key()
    out=Path(a.out)
    out.mkdir(exist_ok=True,parents=True)
    questions=read(Path(a.root)/(a.split+'.jsonl'))
    summary=[]
    for version in a.versions:
        pipeline=Pipeline(a.root,version)
        docs={d['doc_id']:d for d in pipeline.docs}
        assert len({q['id'] for q in questions})==len(questions)
        for q in questions:
            assert q['gold'] and all(d in docs and 0<=i<len(docs[d]['sentences']) for d,i in q['refs'])
        pipeline.retrieve('Warm up encoder', planner='off')
        rng=random.Random(42)
        rows=[]
        target = out/(version+'_'+a.split+'.jsonl')
        partial = target.with_suffix('.jsonl.partial')
        resume = getattr(a, 'resume', False)
        source = partial if partial.exists() else target
        previous = read(source) if resume and source.exists() else []
        jobs = [(q, name) for q in questions for name in rng.sample(list(configs),len(configs))]
        if len(previous) > len(jobs) or (previous and source == target and len(previous) != len(jobs)):
            raise ValueError(f'Unexpected record count in {source}')
        for r, (q, name) in zip(previous, jobs):
            cfg = configs[name]
            expected = 'off' if 'planner_fallback' in r else cfg.get('planner','api')
            if (r['id'], r['question'], r['experiment'], r['corpus_version'], r['planner']) != (
                    q['id'], q['question'], name, version, expected):
                raise ValueError(f'Incompatible checkpoint: {source}')
            rows.append(dict(name=name,kind=q['type'],ms=r['latency_ms'],
                             fallback='planner_fallback' in r,**measure(q['gold'],r['ids'])))
        print(f'{version}: {len(rows)}/{len(jobs)}', flush=True)
        if len(rows) < len(jobs):
            with partial.open('a' if previous else 'w',encoding='utf8',buffering=1) as f:
                for q, name in jobs[len(rows):]:
                    r=run_config(pipeline,q,name)
                    ids=[d['doc_id'] for d in r.pop('evidence')]
                    metrics=measure(q['gold'],ids)
                    rows.append(dict(name=name,kind=q['type'],ms=r['latency_ms'],fallback='planner_fallback' in r,**metrics))
                    f.write(json.dumps(dict(id=q['id'],experiment=name,ids=ids,metrics=metrics,**r))+'\n')
                    if len(rows) % len(configs) == 0:
                        print(f'{version}: {len(rows)}/{len(jobs)}', flush=True)
        if partial.exists():
            partial.replace(target)
        for kind in ['all']+sorted({q['type'] for q in questions}):
            for name in configs:
                part=[r for r in rows if r['name']==name and (kind=='all' or r['kind']==kind)]
                stats={k:round(float(np.mean([r[k] for r in part])),5) for k in ['recall','mrr','complete','ms']}
                stats.update({f'p{n}_ms':round(float(np.percentile([r['ms'] for r in part],n)),3) for n in [50,95]})
                summary.append(dict(version=version,kind=kind,experiment=name,n=len(part),planner_fallbacks=sum(r["fallback"] for r in part),**stats))
        print(version,'done',flush=True)
    with (out/(a.split+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',default='data/processed/wiki')
    p.add_argument('--split',choices=['dev','regression'],default='regression')
    p.add_argument('--versions',nargs='+',default=['v1','v2'])
    p.add_argument('--out',default='results/retrieval')
    p.add_argument('--resume',action='store_true',help='Reuse matching results with unchanged model, corpus and settings')
    main(p.parse_args())
