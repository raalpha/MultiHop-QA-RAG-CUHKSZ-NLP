import sys,json
from pathlib import Path
import numpy as np
from experiments.run import read_rows
from experiments.study import CONFIGS
o=Path(sys.argv[1])
rows=read_rows(o/'records.jsonl')
index={(r['corpus_version'],r['experiment'],r['id']):r for r in rows}
qs={r['id']:r['type'] for r in rows}
assert len(index)==len(rows)==len(qs)*16
rng=np.random.default_rng(42)
lines=['# 同题配对比较','','严格通过率差按后者减前者计算，单位为百分点。仅比较两组均有明确判断的题目。按题型分层配对重采样 10000 次，种子 42。区间未校正多重比较。','','| 比较 | 配对数 | 救回 | 退化 | 差值 | 95% 区间 |','|---|---:|---:|---:|---:|---:|']
def pair(v,a,w,b):
    groups={}
    for q,t in qs.items():
        x,y=[index[i,j,q].get('metrics',{}).get('regression_pass') for i,j in [(v,a),(w,b)]]
        if x!=None and y!=None:groups.setdefault(t,[]).append(y-x)
    d=np.array(sum(groups.values(),[]))
    boot=sum(rng.choice(g,(10000,len(g))).sum(1) for g in groups.values())*100/len(d)
    lo,hi=np.percentile(boot,[2.5,97.5])
    lines.append(f'| {v} {a} → {w} {b} | {len(d)} | {sum(d==1)} | {sum(d==-1)} | {100*d.mean():+.2f} | [{lo:.2f}, {hi:.2f}] |')
for v in ['v1','v2']:
    for q in qs:
        x,y=index[v,'E4',q],index[v,'E5',q]
        if x['status']==y['status']=='ok':
            assert x['draft']==y['draft'] and x['retrieval']==y['retrieval']
    for a,b in [('E0','E1'),('E1','E2'),('E2','E3'),('E3','E4'),('E6','E4'),('E7','E4'),('E4','E5'),('E0','E5')]:pair(v,a,v,b)
for k in CONFIGS:pair('v1',k,'v2',k)
(o/'paired.md').write_text('\n'.join(lines),encoding='utf8')
