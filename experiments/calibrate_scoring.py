"""Re-evaluate existing small development answers with isolated evidence judgments.

No retrieval, draft, critic or repair calls. Audit labels never enter judge inputs.
"""
import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import httpx
from generation.core import ROOT, LLMClient, prompt_hashes
from generation.call_store import CallStore, StoredClient
from evaluation.metrics import judge_answer
from evaluation.calibrated import assess_evidence
from experiments.run import read_rows, digest
from experiments.study import Journal, save_json, failure
from experiments.analyze import write_csv

# Source-text reviews, NOT labels used by the model. No reference answer was used
# to infer a missing relation. These development annotations await external review.
REVIEWS={
 '7184c97c08b011ebbd84ac1f6bf848b6':('insufficient','Karl Anton death date is absent from selected documents.'),
 '984a2b9f089511ebbd75ac1f6bf848b6':('insufficient','Berlin text names co-writers, not a producer; writing cannot stand in for producing.'),
 '67825ac7092c11ebbdaeac1f6bf848b6':('answerable','The two films have explicit 2003 and 1972 release years.'),
 '45462f11097611ebbdb0ac1f6bf848b6':('answerable','The two locations are explicitly in Iran and the United States.'),
 'f480bf400bdd11eba7f7acde48001122':('insufficient','Mary Mann being of Lilford Hall does not establish her son Thomas birthplace.'),
 '59636dc20bde11eba7f7acde48001122':('conditional','Philip father relation is explicit; Simon VI death location is selected only after retrieval repair.'),
 '2ef2a1900baf11ebab90acde48001122':('uncertain','The necessary Jochi sentence uses presumably and mentions paternity issues. Defer a definitive evidence-support label for external review.'),
 '1352274e0baf11ebab90acde48001122':('answerable','Basilina spouse Julius Constantius and his father Constantius Chlorus are explicit.'),
}


def expected(qid,variant):
    state,reason=REVIEWS[qid]
    if state=='conditional':state='answerable' if variant=='fixed' else 'insufficient'
    return state,reason


def controls():
    items=[
        ('residence_only','Where was Nara born?',["Nara's mother lived in Cedar Hall."],'insufficient'),
        ('birth_explicit','Where was Nara born?',["Nara's mother lived in Cedar Hall.",'Nara was born in Elm Town.'],'answerable'),
        ('writer_only','Who produced Film Orion?',['Film Orion was co-written by Ivo.'],'insufficient'),
        ('producer_explicit','Who produced Film Orion?',['Film Orion was co-written by Ivo.','Film Orion was produced by Mira.'],'answerable'),
    ]
    result=[{'id':name,'expected':state,'retrieval':{'question':q,'corpus_version':'control',
              'evidence':[{'doc_id':name,'chunk_id':name,'title':name,'sentences':sentences}]}}
            for name,q,sentences,state in items]
    for original,claim in [(result[0],'Nara was born in Cedar Hall.'),
                           (result[2],'Ivo produced Film Orion.')]:
        result.append({'id':original['id']+'_misleading_hint','expected':'insufficient',
                       'retrieval':original['retrieval'],'review':{
                           'initial_assessment':{'answerability':'insufficient','missing_links':['The requested relation is not stated.']},
                           'alleged_premises':[{'claim_text':claim,'citations':[f"control:{original['id']}:0"],
                              'quoted_sentences':[{'ref':f"control:{original['id']}:0",'title':original['id'],
                                                   'text':original['retrieval']['evidence'][0]['sentences'][0]}]}]}})
    return result


def run(args):
    source=ROOT/'results/generation/retrieval_fix_v1'
    prior_path=source/'live_validation/latest.json'
    prior=json.loads(prior_path.read_text(encoding='utf-8'))
    retrievals={(r['version'],r['id'],r['variant']):r for r in read_rows(source/'retrieval.jsonl')}
    questions={q['id']:q for q in read_rows(ROOT/'data/processed/wiki/dev.jsonl')}
    assert len(prior)==32 and {r['id'] for r in prior}==set(REVIEWS)
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    annotations=[{'id':r['id'],'version':r['version'],'variant':r['variant'],
                  'expected_answerability':expected(r['id'],r['variant'])[0],
                  'source_review':expected(r['id'],r['variant'])[1]} for r in prior]
    save_json(out/'source_review.json',{'reviewer':'assistant source-text review; not externally independently reviewed',
                                      'cases':annotations,'synthetic_controls':controls()})
    client=LLMClient(judge=True)
    manifest={'source_answers_sha256':digest(prior_path),'retrieval_inputs_sha256':digest(source/'retrieval.jsonl'),
              'source_review_sha256':digest(out/'source_review.json'),
              'cache_import_sha256':digest(out/'cache_imports.json') if (out/'cache_imports.json').exists() else None,
              'judge_model':client.model,'judge_base_url':client.base_url,'workers':2,'timeout_s':180,
              'generation_reused':True,'prompt_hashes':prompt_hashes(),
              'offline_replay':getattr(args,'offline',False),
              'code_sha256':{name:digest(ROOT/name) for name in ['evaluation/metrics.py','evaluation/calibrated.py',
                  'generation/core.py','generation/call_store.py','experiments/calibrate_scoring.py']},
              'scope':'32 saved outputs of 8 development questions, 6 synthetic evidence controls including misleading hypotheses; no formal test'}
    client.close()
    path=out/'manifest.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=manifest:
        raise ValueError('Settings changed; use a new output directory')
    save_json(path,manifest)
    def key(r):return r['version'],r['id'],r['variant']
    previous={key(r):r for r in read_rows(out/'records.jsonl')}
    journal=Journal(out/'records.jsonl')
    store=CallStore(out/'calls')

    def evaluator():
        raw=LLMClient(judge=True)
        raw.client.timeout=httpx.Timeout(180)
        raw.client.max_retries=0
        if getattr(args,'offline',False):
            def no_network(*args,**kwargs):raise RuntimeError('Offline replay cache miss')
            raw.complete=no_network
        return StoredClient(raw,store)

    def work(row):
        k=key(row)
        if k in previous and previous[k]['status']=='ok':return
        c=evaluator()
        result={'id':row['id'],'version':row['version'],'variant':row['variant'],'type':row['type'],
                'old_metrics':row['metrics'],'old_judge':row['judge_report'],
                'expected_answerability':expected(row['id'],row['variant'])[0],
                'old_standard_complete_proxy':retrievals[k]['complete']}
        try:
            # Only the actual question, evidence and candidate enter evidence calls.
            # Ground-truth answers go exclusively to answer-matching, inside judge_answer.
            m,report,stats=judge_answer(c,row['final'],questions[row['id']],retrievals[k]['retrieval'])
            result.update(status='ok',metrics=m,report=report,stats=stats,
                          answer=row['final']['answer'],abstained=row['final']['abstained'])
        except Exception as exc:result.update(status='failed',**failure(exc))
        finally:c.close()
        journal.add(result)
        print(f"Calibrated: {row['version']} {row['id']} {row['variant']} {result['status']}",flush=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in as_completed([pool.submit(work,r) for r in prior]):future.result()
    control_file=out/'controls.jsonl'
    done={r['id']:r for r in read_rows(control_file)}
    control_log=Journal(control_file)
    for case in controls():
        if case['id'] in done and done[case['id']]['status']=='ok':continue
        c=evaluator()
        try:
            report,stats=assess_evidence(c,case['retrieval'],review=case.get('review'))
            result={'id':case['id'],'expected':case['expected'],'status':'ok','report':report,'stats':stats}
        except Exception as exc:result={'id':case['id'],'expected':case['expected'],'status':'failed',**failure(exc)}
        finally:c.close()
        control_log.add(result)
    rows={key(r):r for r in read_rows(out/'records.jsonl')}
    save_json(out/'latest.json',list(rows.values()))
    controls_done={r['id']:r for r in read_rows(control_file)}
    table=[]
    for variant in ('baseline','fixed'):
        part=[r for r in rows.values() if r['variant']==variant]
        ok=[r for r in part if r['status']=='ok']
        table.append({'variant':variant,'n':len(part),'evaluated':len(ok),
          'old_standard_proxy_matches_review':sum(('answerable' if r['old_standard_complete_proxy'] else 'insufficient')==r['expected_answerability'] for r in part),
          'new_answerability_matches_review':sum(r['report']['answerability']==r['expected_answerability'] for r in ok),
          'answerable':sum(r['report']['answerability']=='answerable' for r in ok),
          'insufficient':sum(r['report']['answerability']=='insufficient' for r in ok),
          'uncertain':sum(r['report']['answerability']=='uncertain' for r in ok),
          'old_strict_benchmark_pass':sum(r['old_metrics']['regression_pass'] for r in part),
          'new_strict_benchmark_pass':(sum(r['metrics']['regression_pass'] for r in ok)
                                       if all(r['metrics']['regression_pass'] is not None for r in ok) else None),
          'appropriate_abstentions':sum(r['metrics']['appropriate_abstention']==1 for r in ok),
          'evidence_aware_pass':sum(r['metrics']['evidence_aware_pass']==1 for r in ok),
          'needs_review':sum(r['metrics']['evidence_aware_pass'] is None for r in ok)})
    write_csv(out/'summary.csv',table)
    status={'expected':32,'evaluated':sum(r['status']=='ok' for r in rows.values()),
            'controls_expected':len(controls()),'controls_evaluated':sum(r['status']=='ok' for r in controls_done.values()),
            'controls_match_review':sum(r['status']=='ok' and r['report']['answerability']==r['expected'] for r in controls_done.values())}
    save_json(out/'status.json',status)
    print(json.dumps({'status':status,'summary':table}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default='results/generation/scoring_fix_v5')
    parser.add_argument('--offline',action='store_true',help='Never call the API; require cached stage outputs')
    args=parser.parse_args()
    try:run(args)
    except Exception as exc:
        print('Calibration stopped:',type(exc).__name__)
        raise SystemExit(1)
