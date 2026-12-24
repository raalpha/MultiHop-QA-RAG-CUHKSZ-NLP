"""Continue the four-question pilot without repeating completed calls."""
import time,json,threading
from argparse import Namespace
from pathlib import Path
from experiments import study
from experiments.bge_table import report
from experiments.run import read_rows,digest

root=Path('results/generation')
pilot=root/'bge_pilot8'
rest=root/'bge_dev36'
out=root/'bge_dev_v1'
def refresh():
    report(pilot)
    if not (rest/'manifest.json').exists(): return
    first,second=[json.loads((d/'manifest.json').read_text('utf8')) for d in (pilot,rest)]
    for k in first:
        if k not in ('question_ids','questions_sha256','split','workers') and first[k]!=second[k]:
            raise ValueError(k)
    ids=first['question_ids']+second['question_ids']
    assert len(set(ids))==len(ids)==40
    out.mkdir(exist_ok=True)
    study.save_json(out/'manifest.json',dict(first,question_ids=ids,split='dev',shards=[pilot.name,rest.name]))
    for name in ('answers.jsonl','judgments.jsonl'):
        items={}
        for d in (pilot,rest):
            for r in read_rows(d/name): items[study.key(r)]=r
        tmp=out/(name+'.tmp')
        tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in items.values()),encoding='utf8')
        tmp.replace(out/name)
    report(out)
    study.save_json(out/'progress.json',{d.name:{n:len(read_rows(d/(n+'.jsonl'))) for n in ('answers','judgments')} for d in (pilot,rest)})

def main():
    data=Path('data/processed/wiki')
    config=json.loads((pilot/'manifest.json').read_text('utf8'))
    assert digest(data/'dev.jsonl')==config['questions_sha256']
    assert all(digest(Path(k))==v for k,v in config['code_sha256'].items())
    rows=[q for q in read_rows(data/'dev.jsonl') if q['id'] not in config['question_ids']]
    assert len(rows)==36
    (data/'dev36.jsonl').write_text(''.join(json.dumps(q,ensure_ascii=False)+'\n' for q in rows),encoding='utf8')
    stop=threading.Event()
    def monitor():
        while not stop.wait(30):
            try: refresh()
            except (OSError,json.JSONDecodeError): continue
    t=threading.Thread(target=monitor,daemon=True)
    t.start()
    try:
        study.run(Namespace(split='dev36',out=str(rest),workers=4,limit=0,evidence_tokens=4096,retry_judge=True))
    finally:
        stop.set()
        t.join()
        refresh()
    if (pilot/'status.json').exists():
        study.combine(out)
        print('Summary:',out/'table.md')
if __name__=='__main__':
    main()
