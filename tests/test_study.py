import copy
import unittest
from types import SimpleNamespace
from generation.budget import EvidenceBudget
from generation.core import evidence_payload, reference_map
from tests.test_generation import RETRIEVAL
from tests.test_generation import ANSWER


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=list(text))


class EvidenceChecks(unittest.TestCase):
    def test_budget_preserves_original_sentence_numbers(self):
        retrieved = copy.deepcopy(RETRIEVAL)
        retrieved['evidence'][0]['sentences'] = ['x' * 400, 'Jane directed Film.']
        budget = EvidenceBudget(150, CharacterTokenizer())
        visible = budget.apply(retrieved)
        self.assertEqual(visible['evidence'][0]['visible_sentence_ids'], [1])
        self.assertLessEqual(visible['evidence_budget']['used'], 150)
        self.assertEqual(set(reference_map(evidence_payload(visible))), {'v1:a:1'})
        self.assertNotIn('visible_sentence_ids', retrieved['evidence'][0])

    def test_budget_keeps_small_evidence_unchanged(self):
        budget = EvidenceBudget(4096, CharacterTokenizer())
        visible = budget.apply(RETRIEVAL)
        self.assertEqual(visible['evidence_budget']['dropped_sentences'], 0)
        self.assertEqual(evidence_payload(visible), evidence_payload(RETRIEVAL))

    def test_actual_tokenizer_is_available(self):
        budget = EvidenceBudget()
        visible = budget.apply(RETRIEVAL)
        self.assertGreater(visible['evidence_budget']['used'], 0)
        self.assertLessEqual(visible['evidence_budget']['used'], 4096)

    def test_saved_analysis_keeps_missing_judgments_unknown(self):
        import json
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from generation.core import ROOT
        from experiments.analyze import analyze
        from experiments.run import read_rows
        question = read_rows(ROOT / 'data/processed/wiki/dev.jsonl')[0]
        row = {'id': question['id'], 'type': question['type'], 'corpus_version': 'v1',
               'experiment': 'E0', 'status': 'ok', 'evaluation_status': 'missing',
               'retrieval': RETRIEVAL, 'final': ANSWER, 'logical_latency_ms': 1000,
               'metrics': {'answer_em': 1, 'answer_f1': 1}, 'module_stats': {}}
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            (directory / 'manifest.json').write_text(json.dumps({'split': 'dev',
                'question_ids': [question['id']], 'model': 'mock', 'judge_model': 'mock-judge'}))
            (directory / 'records.jsonl').write_text(json.dumps(row) + '\n')
            result = analyze(directory)
            report = (directory / 'analysis/report.md').read_text(encoding='utf-8')
            self.assertEqual(result['judge_missing_or_failed'], 1)
            self.assertIn('未完成', report)

    def test_completed_paid_stage_is_reused_across_instances(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import Mock
        from generation.call_store import CallStore, StoredClient
        from generation.core import validate_answer
        raw = Mock(model='mock', base_url='https://example.test/v1')
        raw.complete.return_value = (ANSWER, {'latency_ms': 10, 'token_usage': {'total_tokens': 5}})
        with TemporaryDirectory() as directory:
            a = StoredClient(raw, CallStore(Path(directory)))
            first, stats = a.complete('draft', RETRIEVAL, validate_answer)
            b = StoredClient(raw, CallStore(Path(directory)))
            second, reused = b.complete('draft', RETRIEVAL, validate_answer)
        self.assertEqual(first, second)
        self.assertFalse(stats['cache_hit'])
        self.assertTrue(reused['cache_hit'])
        raw.complete.assert_called_once()


if __name__ == '__main__':
    unittest.main()
