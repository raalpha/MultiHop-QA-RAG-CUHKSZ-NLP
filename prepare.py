"""Prepare shared snapshots from labeled 2Wiki or Hotpot distractor JSON."""
import json, hashlib, random, argparse
from collections import Counter, defaultdict
from pathlib import Path

def save(path, rows):
    path.write_text(''.join(json.dumps(x, ensure_ascii=False)+'\n' for x in rows), encoding='utf8')

def adapt(row):
    context = row['context']
    facts = row['supporting_facts']
    if isinstance(context, dict):
        context = zip(context['title'], context['sentences'])
    if isinstance(facts, dict):
        facts = zip(facts['title'], facts['sent_id'])
    docs = {}
    for title, sentences in context:
        key = hashlib.sha256(json.dumps([title,sentences]).encode()).hexdigest()[:20]
        docs[title] = dict(doc_id=key,title=title,sentences=sentences,text=' '.join(sentences))
    refs = []
    for title, i in facts:
        assert 0 <= i < len(docs[title]['sentences'])
        refs.append([docs[title]['doc_id'], i])
    return list(docs.values()),dict(id=row.get('_id',row.get('id')),question=row['question'],
        type=row['type'],answer=row['answer'],refs=refs,gold=sorted({x[0] for x in refs}))

def prepare(source, out, size=200, seed=42):
    rows=json.loads(source.read_bytes())
    groups=defaultdict(list)
    for row in rows:
        groups[row['type']].append(row)
    rng=random.Random(seed)
    if size%len(groups) or size<2*len(groups):
        raise ValueError('Use a multiple of the number of types with >=2 per type')
    n=size//len(groups)
    selection=[rng.sample(groups[t],2*n) for t in sorted(groups)]
    docs={}
    out.mkdir(parents=True,exist_ok=True)
    stats=dict(source=source.name,sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
               seed=seed,types=Counter(x['type'] for x in rows),snapshots={})
    for j,v in enumerate(['v1','v2']):
        for group in selection:
            for row in group[j*n:(j+1)*n]:
                records,_=adapt(row)
                docs.update({d['doc_id']:d for d in records})
        p=out/v
        p.mkdir(exist_ok=True)
        save(p/'docs.jsonl',docs.values())
        stats['snapshots'][v]=dict(documents=len(docs),sha256=hashlib.sha256((p/'docs.jsonl').read_bytes()).hexdigest())
    split=max(1,n//5)
    for name,a,b in [('dev',0,split),('regression',split,n)]:
        items=[adapt(row)[1] for group in selection for row in group[a:b]]
        save(out/(name+'.jsonl'),items)
        stats[name]=dict(types=Counter(x['type'] for x in items),evidence_docs=Counter(len(x['gold']) for x in items))
    (out/'manifest.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
    print(stats)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=Path('data/raw/2wikimultihopqa/dev.json'))
    p.add_argument('--out',type=Path,default=Path('data/processed/wiki'))
    p.add_argument('--size',type=int,default=200)
    p.add_argument('--seed',type=int,default=42)
    prepare(**vars(p.parse_args()))
