from pathlib import Path
from vectors import read
import csv

def compare(root=Path('results/retrieval')):
    def load(v):
        rows=read(root/(v+'_regression.jsonl'))
        by_id={(r['experiment'],r['id']):r for r in rows}
        assert len(by_id)==len(rows)
        return by_id
    a,b=load('v1'),load('v2')
    assert a.keys()==b.keys()
    with (root/'changes.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['experiment','id','v1_complete','v2_complete','question'])
        for key,r in a.items():
            before=r['metrics']['complete']
            after=b[key]['metrics']['complete']
            if before!=after:
                writer.writerow([*key,before,after,r['question']])

if __name__=='__main__':
    compare()
