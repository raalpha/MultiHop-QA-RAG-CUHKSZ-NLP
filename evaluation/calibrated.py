"""Separate evidence-only assessment, candidate grounding, and answer matching."""
import re
from generation.core import evidence_payload, reference_map
from evaluation.metrics import normalize


def assess_evidence(client, retrieval, review=None):
    payload = evidence_payload(retrieval)
    available = reference_map(payload)
    if review is not None:payload['review']=review

    def validate(data):
        if not isinstance(data,dict) or set(data)!={'answerability','witness','missing_links','reason'}:
            raise ValueError('Invalid evidence assessment fields')
        if (data['answerability'] not in ('answerable','insufficient','uncertain')
                or not isinstance(data['reason'],str) or not isinstance(data['witness'],list)
                or not isinstance(data['missing_links'],list)
                or any(not isinstance(x,str) for x in data['missing_links'])):
            raise ValueError('Invalid evidence assessment values')
        for fact in data['witness']:
            if (not isinstance(fact,dict) or set(fact)!={'fact','citations'}
                    or not isinstance(fact['fact'],str) or not fact['fact'].strip()
                    or not isinstance(fact['citations'],list) or not fact['citations']
                    or any(ref not in available for ref in fact['citations'])):
                raise ValueError('Witness must cite available evidence')
        if data['answerability']=='answerable' and (not data['witness'] or data['missing_links']):
            raise ValueError('Answerable requires a complete witness and no missing links')
        if data['answerability']=='insufficient' and not data['missing_links']:
            raise ValueError('Insufficient requires specific missing links')
        return data
    return client.complete('judge_adjudicate' if review is not None else 'judge_evidence',payload,validate)


def audit_grounding(client, answer, retrieval):
    # No reference answer, reference evidence labels, group name, or critic report.
    payload={**evidence_payload(retrieval),'candidate':answer,
             'citation_counts':[len(c['citations']) for c in answer['claims']]}
    def validate(data):
        if not isinstance(data,dict) or set(data)!={'responds_to_question','answer_supported','claim_supported','citation_supported','reason'}:
            raise ValueError('Invalid grounding fields')
        if (type(data['responds_to_question']) is not bool or not isinstance(data['reason'],str)
                or (answer['abstained'] and data['answer_supported'] is not None)
                or (not answer['abstained'] and type(data['answer_supported']) is not bool)
                or not isinstance(data['claim_supported'],list)
                or len(data['claim_supported'])!=len(answer['claims'])
                or any(type(x) is not bool for x in data['claim_supported'])
                or not isinstance(data['citation_supported'],list)
                or len(data['citation_supported'])!=len(answer['claims'])):
            raise ValueError('Invalid grounding labels')
        for index,(labels,claim) in enumerate(zip(data['citation_supported'],answer['claims'])):
            if not isinstance(labels,list) or len(labels)!=len(claim['citations']) or any(type(x) is not bool for x in labels):
                raise ValueError(f'Claim {index} needs {len(claim["citations"])} boolean citation labels')
        return data
    return client.complete('judge_grounding',payload,validate)


def match_reference(client, answer, gold, question):
    if answer['abstained']:
        return {'answer_correct':False,'reason':'Abstention does not match the reference answer'},None
    if normalize(answer['answer']) and normalize(answer['answer'])==normalize(gold['answer']):
        return {'answer_correct':True,'reason':'Exact normalized answer match'},None
    payload={'question':question,'candidate_answer':answer['answer'],'reference_answer':gold['answer']}
    def validate(data):
        if (not isinstance(data,dict) or set(data)!={'answer_correct','reason'}
                or type(data['answer_correct']) is not bool or not isinstance(data['reason'],str)):
            raise ValueError('Invalid answer comparison')
        return data
    return client.complete('judge_correctness',payload,validate)


def calibrated_judge(client, answer, gold, retrieval):
    evidence,evidence_stats=assess_evidence(client,retrieval)
    grounding,grounding_stats=audit_grounding(client,answer,retrieval)
    available=reference_map(evidence_payload(retrieval))
    citation_labels=[supported and ref in available
                     for claim,labels in zip(answer['claims'],grounding['citation_supported'])
                     for ref,supported in zip(claim['citations'],labels)]
    citation_correctness=sum(citation_labels)/len(citation_labels) if citation_labels else None
    claims_ok=all(grounding['claim_supported'])
    citations_ok=(all(c['citations'] for c in answer['claims']) and all(citation_labels))
    supported_response=(not answer['abstained'] and grounding['responds_to_question']
                        and grounding['answer_supported'] and bool(answer['claims']) and claims_ok and citations_ok)
    state=evidence['answerability']
    initial_evidence=evidence
    initial_grounding=grounding
    initial_disagreement=(state in ('insufficient','uncertain') and bool(supported_response))
    adjudication_stats=None
    if initial_disagreement:
        premises=[{'claim_text':claim['text'],'citations':claim['citations'],
                   'quoted_sentences':[{'ref':ref,**available[ref]} for ref in claim['citations'] if ref in available]}
                  for claim,label in zip(answer['claims'],grounding['claim_supported']) if label]
        evidence,adjudication_stats=assess_evidence(client,retrieval,review={
            'initial_assessment':initial_evidence,'alleged_premises':premises})
        state=evidence['answerability']
        if state=='insufficient':
            grounding={**grounding,'answer_supported':False,
                       'reason':grounding['reason']+' Evidence review found a missing required premise.'}
            supported_response=False
    # Do not turn qualified premises into definite benchmark truth. This is a
    # conservative review flag, not a verdict that the claimed fact is false.
    uncertain_refs=[]
    for fact in evidence['witness']:
        for ref in fact['citations']:
            terms=re.findall(r'\b(?:presumably|possibly|perhaps|allegedly|might have|may have)\b',
                             available[ref]['text'],flags=re.I)
            if terms:uncertain_refs.append({'ref':ref,'terms':terms})
    if uncertain_refs:
        state='uncertain'
        evidence={**evidence,'answerability':'uncertain',
                  'reason':evidence['reason']+' A necessary cited sentence contains qualified wording; retain for review.'}
    disagreement=initial_disagreement and state=='uncertain'
    # Reference answers are consulted only after all evidence decisions finish.
    correctness,correctness_stats=match_reference(client,answer,gold,retrieval['question'])
    factual_labels=list(grounding['claim_supported'])
    if not answer['abstained']:factual_labels.append(grounding['answer_supported'])
    groundedness=sum(factual_labels)/len(factual_labels) if factual_labels else None
    if state=='uncertain':groundedness=None
    if state=='uncertain' or disagreement:
        decision=None
        decision_label='needs_review'
    elif answer['abstained']:
        decision=int(state=='insufficient' and claims_ok and citations_ok)
        decision_label='appropriate_abstention' if decision else 'unnecessary_abstention' if state=='answerable' else 'unsupported_abstention_explanation'
    else:
        decision=int(state=='answerable' and supported_response)
        decision_label='supported_answer' if decision else 'unsupported_answer'
    strict_pass=(None if state=='uncertain' or disagreement else
                 int(correctness['answer_correct'] and state=='answerable' and bool(supported_response)))
    metrics={'groundedness':groundedness,'citation_correctness':citation_correctness,
             'answer_grounded':None if answer['abstained'] or state=='uncertain' else int(grounding['answer_supported']),
             'regression_pass':strict_pass,'judge_answer_correct':int(correctness['answer_correct']),
             'evidence_answerable':1 if state=='answerable' else 0 if state=='insufficient' else None,
             'evidence_aware_pass':decision,
             'appropriate_abstention':int(decision_label=='appropriate_abstention') if answer['abstained'] else None,
             'assessment_disagreement':int(disagreement),'adjudication_used':int(adjudication_stats is not None),
             'source_uncertainty':int(bool(uncertain_refs))}
    stages={'evidence':evidence_stats,'grounding':grounding_stats}
    if adjudication_stats:stages['adjudication']=adjudication_stats
    if correctness_stats:stages['correctness']=correctness_stats
    stats={'model':client.model,'latency_ms':sum(s['latency_ms'] for s in stages.values()),
           'token_usage':{name:sum(s['token_usage'].get(name,0) for s in stages.values())
                          for name in ('prompt_tokens','completion_tokens','total_tokens')},
           'stages':stages,'cache_hit':all(s.get('cache_hit',False) for s in stages.values())}
    report={'evaluation_version':'evidence_isolated_v5','answerability':state,'decision':decision_label,
            'answer_correct':correctness['answer_correct'],'answer_supported':grounding['answer_supported'],
            'claim_supported':grounding['claim_supported'],'citation_supported':grounding['citation_supported'],
            'evidence_assessment':evidence,'grounding_assessment':grounding,'correctness_assessment':correctness,
            'initial_evidence_assessment':initial_evidence,'initial_grounding_assessment':initial_grounding,
            'source_uncertainty':uncertain_refs,
            'reason':f"Evidence: {evidence['reason']} Grounding: {grounding['reason']}"}
    return metrics,report,stats
