import copy
import unittest
from evaluation.calibrated import calibrated_judge, assess_evidence
from tests.test_generation import RETRIEVAL, ANSWER, GOLD, FakeClient


class Judge(FakeClient):
    model='mock-independent-judge'


def responses(answerable=False, abstained=False):
    return {'judge_evidence':{'answerability':'answerable' if answerable else 'insufficient',
                'witness':[{'fact':'Jane directed Film.','citations':['v1:a:0']}] if answerable else [],
                'missing_links':[] if answerable else ['The director is not stated.'],'reason':'mock'},
            'judge_grounding':{'responds_to_question':not abstained,
                'answer_supported':None if abstained else answerable,
                'claim_supported':[] if abstained else [answerable],
                'citation_supported':[] if abstained else [[answerable]],'reason':'mock'},
            'judge_correctness':{'answer_correct':False,'reason':'Different answer'}}


class CalibratedChecks(unittest.TestCase):
    def test_reference_matching_cannot_supply_missing_evidence(self):
        client=Judge(responses())
        m,r,_=calibrated_judge(client,ANSWER,GOLD,RETRIEVAL)
        self.assertEqual(m['judge_answer_correct'],1)
        self.assertEqual(m['regression_pass'],0)
        self.assertEqual(m['evidence_aware_pass'],0)
        self.assertEqual([name for name,_ in client.calls],['judge_evidence','judge_grounding'])
        self.assertEqual(set(client.calls[0][1]),{'question','evidence'})
        self.assertEqual(set(client.calls[1][1]),{'question','evidence','candidate','citation_counts'})

    def test_appropriate_abstention_is_separate_from_benchmark_success(self):
        answer={'answer':'Insufficient evidence','abstained':True,'claims':[]}
        client=Judge(responses(abstained=True))
        m,r,_=calibrated_judge(client,answer,GOLD,RETRIEVAL)
        self.assertEqual(m['regression_pass'],0)
        self.assertEqual(m['appropriate_abstention'],1)
        self.assertEqual(m['evidence_aware_pass'],1)
        self.assertIsNone(m['groundedness'])
        self.assertIsNone(m['citation_correctness'])
        self.assertEqual(r['decision'],'appropriate_abstention')

    def test_changing_gold_does_not_change_evidence_inputs(self):
        a,b=Judge(responses(True)),Judge(responses(True))
        calibrated_judge(a,ANSWER,GOLD,RETRIEVAL)
        calibrated_judge(b,ANSWER,{'answer':'Different person'},RETRIEVAL)
        self.assertEqual(a.calls[0],b.calls[0])
        self.assertEqual(a.calls[1],b.calls[1])
        self.assertEqual(b.calls[2][0],'judge_correctness')
        self.assertNotIn('evidence',b.calls[2][1])

    def test_empty_claims_do_not_hide_question_answerability(self):
        answer={'answer':'Insufficient evidence','abstained':True,'claims':[]}
        client=Judge(responses(True,abstained=True))
        m,r,_=calibrated_judge(client,answer,GOLD,RETRIEVAL)
        self.assertEqual(m['evidence_aware_pass'],0)
        self.assertEqual(r['decision'],'unnecessary_abstention')

    def test_witness_cannot_invent_reference(self):
        data=responses(True)
        data['judge_evidence']['witness'][0]['citations']=['v1:a:999']
        with self.assertRaises(ValueError):assess_evidence(Judge(data),RETRIEVAL)

    def test_disagreement_requires_review(self):
        data=responses()
        data['judge_grounding'].update(answer_supported=True,claim_supported=[True],citation_supported=[[True]])
        data['judge_adjudicate']={'answerability':'uncertain','witness':[],'missing_links':[],
                                  'reason':'The source wording is ambiguous'}
        m,r,_=calibrated_judge(Judge(data),ANSWER,GOLD,RETRIEVAL)
        self.assertEqual(m['assessment_disagreement'],1)
        self.assertIsNone(m['evidence_aware_pass'])
        self.assertIsNone(m['regression_pass'])
        self.assertEqual(r['decision'],'needs_review')

    def test_disagreement_can_be_settled_by_cited_premises_without_gold(self):
        data=responses()
        data['judge_grounding'].update(answer_supported=True,claim_supported=[True],citation_supported=[[True]])
        data['judge_adjudicate']=responses(True)['judge_evidence']
        client=Judge(data)
        m,r,_=calibrated_judge(client,ANSWER,GOLD,RETRIEVAL)
        self.assertEqual(m['regression_pass'],1)
        self.assertEqual(m['adjudication_used'],1)
        self.assertEqual(client.calls[2][0],'judge_adjudicate')
        self.assertNotIn('reference_answer',client.calls[2][1])
        self.assertNotIn('candidate',client.calls[2][1])
        self.assertEqual(set(client.calls[2][1]),{'question','evidence','review'})

    def test_adjudication_can_reject_a_confident_unsupported_answer(self):
        data=responses()
        data['judge_grounding'].update(answer_supported=True,claim_supported=[True],citation_supported=[[True]])
        data['judge_adjudicate']=responses()['judge_evidence']
        m,r,_=calibrated_judge(Judge(data),ANSWER,GOLD,RETRIEVAL)
        self.assertEqual(m['judge_answer_correct'],1)
        self.assertEqual(m['regression_pass'],0)
        self.assertEqual(m['evidence_aware_pass'],0)
        self.assertEqual(r['decision'],'unsupported_answer')

    def test_qualified_premises_are_retained_for_review(self):
        retrieved=copy.deepcopy(RETRIEVAL)
        retrieved['evidence'][0]['sentences']=['Jane presumably directed Film.']
        m,r,_=calibrated_judge(Judge(responses(True)),ANSWER,GOLD,retrieved)
        self.assertEqual(m['source_uncertainty'],1)
        self.assertIsNone(m['regression_pass'])
        self.assertIsNone(m['evidence_aware_pass'])
        self.assertEqual(r['decision'],'needs_review')

    def test_public_judge_entry_uses_isolated_evidence_protocol(self):
        from evaluation.metrics import judge_answer
        client=Judge(responses(True))
        metrics,report,_=judge_answer(client,ANSWER,GOLD,RETRIEVAL)
        self.assertEqual(metrics['regression_pass'],1)
        self.assertEqual(client.calls[0][0],'judge_evidence')
        self.assertEqual(client.calls[1][0],'judge_grounding')
        self.assertTrue(report['evaluation_version'].startswith('evidence_isolated'))

    def test_pending_review_is_not_averaged_as_a_failed_answer(self):
        from experiments.run import summarize
        from tempfile import TemporaryDirectory
        from pathlib import Path
        rows=[{'corpus_version':'v1','experiment':'E0','status':'ok','logical_latency_ms':1,
               'metrics':{'answer_em':1,'answer_f1':1,'regression_pass':value,'evidence_aware_pass':value}}
              for value in [1,None]]
        with TemporaryDirectory() as directory:
            row=summarize(rows,Path(directory)/'summary.csv')[0]
        self.assertEqual(row['regression_pass'],'')
        self.assertEqual(row['pending_evidence_review'],1)


if __name__=='__main__':unittest.main()
