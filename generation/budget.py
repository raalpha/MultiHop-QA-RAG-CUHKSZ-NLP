"""Bound evidence using the official Qwen tokenizer, preserving sentence IDs."""
import copy
import hashlib
import json
from generation.core import ROOT, evidence_payload


class EvidenceBudget:
    def __init__(self, limit=4096, tokenizer=None):
        if limit < 1:
            raise ValueError('Evidence token limit must be positive')
        self.limit = limit
        if tokenizer is None:
            from tokenizers import Tokenizer
            path = ROOT / 'models/qwen35_tokenizer/tokenizer.json'
            tokenizer = Tokenizer.from_file(str(path))
            self.fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
        else:
            self.fingerprint = 'test-tokenizer'
        self.tokenizer = tokenizer

    def count(self, retrieval):
        text = json.dumps(evidence_payload(retrieval)['evidence'], ensure_ascii=False)
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def apply(self, retrieval):
        result = copy.deepcopy(retrieval)
        original_count = self.count(result)
        for doc in result['evidence']:
            doc['visible_sentence_ids'] = []
        # Keep complete sentences in retrieval rank order; never split or renumber them.
        for doc in result['evidence']:
            for index in range(len(doc['sentences'])):
                doc['visible_sentence_ids'].append(index)
                if original_count > self.limit and self.count(result) > self.limit:
                    doc['visible_sentence_ids'].pop()
        result['evidence_budget'] = {
            'limit': self.limit, 'used': self.count(result), 'original': original_count,
            'tokenizer': 'Qwen/Qwen3.5-27B', 'tokenizer_sha256': self.fingerprint,
            'policy': 'complete sentences in document rank order, original IDs retained',
            'dropped_sentences': sum(len(d['sentences']) - len(d['visible_sentence_ids'])
                                     for d in result['evidence'])}
        return result
