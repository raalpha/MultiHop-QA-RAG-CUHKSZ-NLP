import copy
import unittest
from generation.core import (GenerationPipeline, evidence_payload, citation_issues,
                             validate_answer, OutputFormatError)
from evaluation.metrics import evaluate, judge_answer_legacy as judge_answer
from generation.core import LLMClient, validate_repair
from unittest.mock import Mock
from types import SimpleNamespace

RETRIEVAL = {'question': 'Who directed Film?', 'corpus_version': 'v1',
             'evidence': [{'title': 'Film', 'chunk_id': 'a',
                           'sentences': ['Film was directed by Jane.']}],
             'answer': 'SECRET GOLD', 'refs': [['hidden', 1]]}
ANSWER = {'answer': 'Jane', 'abstained': False,
          'claims': [{'text': 'Jane directed Film.', 'citations': ['v1:a:0']}]}
GOLD = {'answer': 'Jane', 'refs': [['a', 0]]}


class FakeClient:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def complete(self, stage, payload, validator):
        self.calls.append((stage, payload))
        return validator(copy.deepcopy(self.responses[stage])), {
            'latency_ms': 10, 'token_usage': {'total_tokens': 5}, 'model': 'mock', 'attempts': 1}


class GenerationChecks(unittest.TestCase):
    def test_gold_not_in_payload_and_original_sentence_positions(self):
        p = evidence_payload(RETRIEVAL)
        self.assertNotIn('answer', p)
        self.assertNotIn('refs', p)
        self.assertEqual(p['evidence'][0]['sentences'][0]['ref'], 'v1:a:0')

    def test_invalid_reference_forces_repair_even_when_critic_passes(self):
        draft = copy.deepcopy(ANSWER)
        draft['claims'][0]['citations'] = ['v2:a:0']
        client = FakeClient({'draft': draft, 'critic': {'passed': True, 'issues': []}, 'repair': ANSWER})
        result = GenerationPipeline(client).run(RETRIEVAL)
        self.assertTrue(result['repaired'])
        self.assertFalse(result['critic_report']['passed'])
        self.assertEqual([s for s, _ in client.calls], ['draft', 'critic', 'repair'])
        self.assertFalse(result['final_citation_issues'])

    def test_no_review_and_paired_draft(self):
        client = FakeClient({'draft': ANSWER, 'critic': {'passed': True, 'issues': []}})
        p = GenerationPipeline(client)
        first = p.run(RETRIEVAL, review=False)
        second = p.run(RETRIEVAL, draft_bundle=(first['draft'], first['module_stats']['draft']))
        self.assertEqual([s for s, _ in client.calls], ['draft', 'critic'])
        self.assertEqual(second['draft'], first['draft'])
        self.assertFalse(second['repaired'])

    def test_mechanical_metrics_are_not_semantic_judgments(self):
        metrics = evaluate(ANSWER, GOLD, RETRIEVAL)
        self.assertEqual(metrics['answer_em'], 1)
        self.assertEqual(metrics['supporting_fact_f1'], 1)
        self.assertNotIn('groundedness', metrics)
        wrong = copy.deepcopy(ANSWER)
        wrong['claims'][0]['citations'] = ['v1:a:9']
        self.assertEqual(evaluate(wrong, GOLD, RETRIEVAL)['citation_validity'], 0)
        self.assertTrue(citation_issues(wrong, evidence_payload(RETRIEVAL)))

    def test_judge_cannot_validate_nonexistent_reference(self):
        wrong = copy.deepcopy(ANSWER)
        wrong['claims'][0]['citations'] = ['v1:a:9']
        client = FakeClient({'judge': {'answer_correct': True, 'answer_supported': True, 'claim_supported': [True],
                                    'citation_supported': [[True]], 'reason': 'mock'}})
        metrics, _, _ = judge_answer(client, wrong, GOLD, RETRIEVAL)
        self.assertEqual(metrics['citation_correctness'], 0)
        self.assertEqual(metrics['regression_pass'], 0)
        self.assertEqual(set(client.calls[0][1]), {'question', 'evidence', 'candidate', 'reference_answer'})

    def test_correct_but_unsupported_short_answer_does_not_pass(self):
        client = FakeClient({'judge': {'answer_correct': True, 'answer_supported': False,
                       'claim_supported': [True], 'citation_supported': [[True]], 'reason': 'missing link'}})
        metrics, _, _ = judge_answer(client, ANSWER, GOLD, RETRIEVAL)
        self.assertEqual(metrics['groundedness'], .5)
        self.assertEqual(metrics['regression_pass'], 0)

    def test_reject_malformed_answer(self):
        with self.assertRaises(OutputFormatError):
            validate_answer({'answer': 'Jane', 'abstained': False, 'claims': []})

    def test_abstention_and_repair_invariants(self):
        with self.assertRaises(OutputFormatError):
            validate_answer({**ANSWER, 'abstained': True})
        wrong = copy.deepcopy(ANSWER)
        wrong['claims'][0]['citations'] = []
        with self.assertRaises(OutputFormatError):
            validate_repair(wrong, evidence_payload(RETRIEVAL))

    def test_bad_repair_abstains_and_preserves_cost(self):
        error = OutputFormatError('bad repair')
        error.stats = {'latency_ms': 8, 'token_usage': {'total_tokens': 7}}
        error.details = {'stage': 'repair', 'raw_response': 'bad', 'validation_error': 'bad reference'}
        client = FakeClient({'draft': ANSWER,
            'critic': {'passed': False, 'issues': [{'kind': 'unsupported_claim', 'claim_index': 0,
                       'detail': 'mock', 'suggested_citations': []}]}})
        complete = client.complete
        def fail_repair(stage, payload, validator):
            if stage == 'repair':
                raise error
            return complete(stage, payload, validator)
        client.complete = fail_repair
        result = GenerationPipeline(client).run(RETRIEVAL)
        self.assertTrue(result['final']['abstained'])
        self.assertFalse(result['repaired'])
        self.assertIsNotNone(result['repair_failure'])
        self.assertEqual(result['generation_latency_ms'], 28)

    def test_format_retry_accounts_for_both_calls(self):
        client = object.__new__(LLMClient)
        client.model = 'mock'
        client.client = Mock()
        def response(content):
            return SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop',
                        message=SimpleNamespace(content=content))],
                        usage=SimpleNamespace(prompt_tokens=2, completion_tokens=3, total_tokens=5))
        import json
        client.client.chat.completions.create.side_effect = [response('broken'), response(json.dumps(ANSWER))]
        result, stats = client.complete('draft', evidence_payload(RETRIEVAL), validate_answer)
        self.assertEqual(result, ANSWER)
        self.assertEqual(stats['attempts'], 2)
        self.assertEqual(stats['token_usage']['total_tokens'], 10)

    def test_summary_includes_failures_in_denominator(self):
        from experiments.run import summarize
        from tempfile import TemporaryDirectory
        from pathlib import Path
        base = {'corpus_version': 'v1', 'experiment': 'E0'}
        rows = [{**base, 'status': 'ok', 'metrics': {'answer_em': 1, 'answer_f1': 1},
                 'logical_latency_ms': 10}, {**base, 'status': 'failed'}]
        with TemporaryDirectory() as directory:
            summary = summarize(rows, Path(directory) / 'summary.csv')[0]
        self.assertEqual(summary['answer_em'], .5)
        self.assertEqual(summary['groundedness'], '')
        self.assertEqual(summary['failed'], 1)

    def test_runner_freezes_queries_pairs_drafts_and_resumes(self):
        import argparse
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import retrieval
        from experiments.run import run, read_rows

        observed = []
        class LocalRetrieval:
            def __init__(self, version):
                self.version = version

            def retrieve(self, question, planner='api', **kwargs):
                queries = [question] if planner == 'off' else retrieval.plan(question, planner)
                observed.append((self.version, planner, queries))
                return {**copy.deepcopy(RETRIEVAL), 'question': question,
                        'corpus_version': self.version, 'queries': queries,
                        'timings': {'planner': 0}, 'latency_ms': 1}

        class LocalClient:
            model = 'mock'
            base_url = 'https://example.test/v1'
            def __init__(self, *args, **kwargs):
                self.calls = []
            def close(self):
                pass
            def complete(self, stage, payload, validator):
                self.calls.append(stage)
                if stage == 'draft':
                    data = copy.deepcopy(ANSWER)
                    data['claims'][0]['citations'] = [payload['evidence'][0]['sentences'][0]['ref']]
                else:
                    data = {'passed': True, 'issues': []}
                return validator(data), {'latency_ms': 2, 'token_usage': {}, 'attempts': 1, 'model': 'mock'}

        client = LocalClient()
        with TemporaryDirectory() as directory, patch('retrieval.Pipeline', LocalRetrieval), \
                patch('retrieval.plan', return_value=['fixed query']) as plan, \
                patch('experiments.run.LLMClient', return_value=client):
            args = argparse.Namespace(out=directory, split='dev', versions=['v1', 'v2'],
                                      limit=1, judge=False, resume=False)
            run(args)
            plan.assert_called_once()
            rows = read_rows(Path(directory) / 'records.jsonl')
            self.assertEqual(len(rows), 10)
            self.assertTrue(all(r['status'] == 'ok' for r in rows))
            for version in args.versions:
                by_group = {r['experiment']: r for r in rows if r['corpus_version'] == version}
                self.assertEqual(by_group['E3']['draft'], by_group['E4']['draft'])
                self.assertTrue(by_group['E4']['draft_reused'])
                self.assertTrue(all(by_group[c]['retrieval']['queries'] == ['fixed query']
                                    for c in ('E1', 'E2', 'E3', 'E4')))
            calls = len(client.calls)
            args.resume = True
            run(args)
            self.assertEqual(len(client.calls), calls)
            self.assertEqual(len(read_rows(Path(directory) / 'records.jsonl')), 10)


if __name__ == '__main__':
    unittest.main()
