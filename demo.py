import json,sys
from pathlib import Path
from retrieval import Pipeline,read

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    question=' '.join(sys.argv[1:]) or read(Path('data/processed/wiki/dev.jsonl'))[0]['question']
    result=Pipeline().retrieve(question)
    Path('results/retrieval').mkdir(exist_ok=True,parents=True)
    Path('results/retrieval/example.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(question)
    for d in result['evidence']:
        print(d['doc_id'],d['title'])
