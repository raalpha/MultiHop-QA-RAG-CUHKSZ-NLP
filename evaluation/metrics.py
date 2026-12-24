import re
import string
from collections import Counter
from generation.core import evidence_payload, reference_map


def normalize(text):
    text = ''.join(c for c in text.lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def answer_metrics(predicted, gold):
    a, b = normalize(predicted), normalize(gold)
    x, y = a.split(), b.split()
    common = sum((Counter(x) & Counter(y)).values())
    f1 = (2 * common / (len(x) + len(y))) if x and y else float(x == y)
    return {'answer_em': int(a == b), 'answer_f1': f1}


def evaluate(answer, gold, retrieval):
    """Mechanical metrics only: valid references do NOT prove semantic support."""
    refs = reference_map(evidence_payload(retrieval))
    citations = [r for c in answer['claims'] for r in c['citations']]
    predicted_refs = {r for r in citations if r in refs}
    gold_refs = {f"{retrieval['corpus_version']}:{doc}:{sentence}" for doc, sentence in gold['refs']}
    correct = len(predicted_refs & gold_refs)
    precision = correct / len(set(citations)) if citations else 0.0
    recall = correct / len(gold_refs) if gold_refs else 0.0
    valid = sum(r in refs for r in citations)
    return {**answer_metrics(answer['answer'], gold['answer']),
            'abstained': int(answer['abstained']),
            'citation_validity': valid / len(citations) if citations else 0.0,
            'citation_count': len(citations),
            'claim_count': len(answer['claims']),
            'citation_coverage': (sum(bool(c['citations']) for c in answer['claims']) / len(answer['claims'])
                                  if answer['claims'] else 0.0),
            'supporting_fact_precision': precision, 'supporting_fact_recall': recall,
            'supporting_fact_f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def judge_answer_legacy(client, answer, gold, retrieval):
    payload = {**evidence_payload(retrieval), 'candidate': answer, 'reference_answer': gold['answer']}

    def validate(data):
        if not isinstance(data, dict) or set(data) != {'answer_correct', 'answer_supported', 'claim_supported', 'citation_supported', 'reason'}:
            raise ValueError('Invalid judge fields')
        claims = data['claim_supported']
        citations = data['citation_supported']
        if (type(data['answer_correct']) is not bool or type(data['answer_supported']) is not bool
                or not isinstance(data['reason'], str)
                or not isinstance(claims, list) or len(claims) != len(answer['claims'])
                or any(type(x) is not bool for x in claims)
                or not isinstance(citations, list) or len(citations) != len(claims)):
            raise ValueError('Invalid judge labels')
        for labels, claim in zip(citations, answer['claims']):
            if (not isinstance(labels, list) or len(labels) != len(claim['citations'])
                    or any(type(x) is not bool for x in labels)):
                raise ValueError('Invalid citation labels')
        return data

    report, stats = client.complete('judge', payload, validate)
    available = reference_map(evidence_payload(retrieval))
    labels = [label and ref in available
              for claim, row in zip(answer['claims'], report['citation_supported'])
              for ref, label in zip(claim['citations'], row)]
    groundedness = ((sum(report['claim_supported']) + int(report['answer_supported']))
                    / (len(answer['claims']) + 1)) if answer['claims'] else 0.0
    citation_correctness = sum(labels) / len(labels) if labels else 0.0
    fully_cited = bool(answer['claims']) and all(c['citations'] for c in answer['claims'])
    passed = (report['answer_correct'] and not answer['abstained'] and fully_cited
              and groundedness == 1 and citation_correctness == 1)
    return {'groundedness': groundedness, 'citation_correctness': citation_correctness,
            'answer_grounded': int(report['answer_supported']),
            'regression_pass': int(passed), 'judge_answer_correct': int(report['answer_correct'])}, report, stats


def judge_answer(client, answer, gold, retrieval):
    """Default evaluation isolates evidence from reference answers in separate calls."""
    from evaluation.calibrated import calibrated_judge
    return calibrated_judge(client, answer, gold, retrieval)
