"""Run with python -m experiments.bge_table results/generation/bge_pilot8."""
import json,sys,csv
from statistics import mean,median
from pathlib import Path
from experiments.run import read_rows

def report(out):
    manifest=json.loads((out/'manifest.json').read_text(encoding='utf8'))
    def load(name):
        return {(r['corpus_version'],r['experiment'],r['id']):r for r in read_rows(out/(name+'.jsonl'))}
    a,j=load('answers'),load('judgments')
    cols=['Method','Answer F1 ↑','Groundedness ↑','Citation Correctness ↑','Pass Rate ↑','Latency ↓']
    lines=['# BGE-M3 | '+out.name,'',f"每组每版本计划 {len(manifest['question_ids'])} 题。已保存 {len(a)} 条回答记录，{len(j)} 条评分记录。",'',
           '前四项为逐题宏平均（%），括号内为有效题数。待复核、缺失及不适用值按指标排除。延迟为成功回答的逻辑耗时中位数（秒），含复用阶段原耗时，不含评分。','']
    table=[]
    for v in manifest['versions']:
        lines.extend(['## '+v.upper(),'','| '+' | '.join(cols)+' |','|---|---:|---:|---:|---:|---:|'])
        for name in manifest['configs']:
            keys=[k for k in a if k[:2]==(v,name) and a[k]['status']=='ok']
            metrics=[{**a[k]['metrics'],**j.get(k,{}).get('metrics',{})} for k in keys]
            row=[name]
            for m in ['answer_f1','groundedness','citation_correctness','regression_pass']:
                vals=[r[m] for r in metrics if r.get(m) is not None]
                row.append(f'{100*mean(vals):.2f} ({len(vals)})' if vals else '—')
            row.append(f"{median(a[k]['logical_latency_ms'] for k in keys)/1000:.2f}" if keys else '—')
            table.append([v]+row)
            lines.append('| '+' | '.join(row)+' |')
        lines.append('')
    lines.append(f"生成失败 {sum(x['status']!='ok' for x in a.values())}，评分失败 {sum(x['status']!='ok' for x in j.values())}，待复核 {sum(x.get('report',{}).get('decision')=='needs_review' for x in j.values())}。")
    (out/'table.md').write_text('\n'.join(lines),encoding='utf8')
    with (out/'table.csv').open('w',newline='',encoding='utf-8-sig') as f:
        csv.writer(f).writerows([['Version']+cols]+table)
if __name__=='__main__':
    report(Path(sys.argv[1]))
