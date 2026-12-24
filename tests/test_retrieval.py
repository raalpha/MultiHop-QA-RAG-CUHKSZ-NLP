import unittest
from unittest.mock import patch
from retrieval import plan
from pathlib import Path
from experiment import measure, run_config
from retrieval import Pipeline,read,fuse
from prepare import adapt

class Checks(unittest.TestCase):
    def test_versions(self):
        root=Path('data/processed/wiki')
        a,b=[{d['doc_id']:d for d in read(root/v/'docs.jsonl')} for v in ('v1','v2')]
        self.assertLess(a.keys(),b.keys())
        self.assertTrue(all(b[k]==d for k,d in a.items()))
        dev,reg=[read(root/(s+'.jsonl')) for s in ('dev','regression')]
        self.assertFalse({q['id'] for q in dev}&{q['id'] for q in reg})
        for q in dev+reg:
            for k,i in q['refs']:
                self.assertTrue(a[k]['sentences'][i].strip())

    def test_hotpot(self):
        docs,q=adapt(dict(id='1',type='bridge',question='Q',answer='A',
            context=dict(title=['Name'],sentences=[['A']]),
            supporting_facts=dict(title=['Name'],sent_id=[0])))
        self.assertEqual(q['refs'],[[docs[0]['doc_id'],0]])
        self.assertNotIn('answer',docs[0])

    def test_metrics(self):
        self.assertEqual(measure(['a','b'],['x','a']),dict(recall=.5,mrr=.5,complete=0))
        self.assertEqual(fuse([['x','y'],['z','y']])[0][0],'y')

    @patch.dict("os.environ", {"SILICONFLOW_API_KEY": ""})
    def test_no_key(self):
        self.assertEqual(plan("Q", "off"), ["Q"])
        with self.assertRaisesRegex(RuntimeError, "SILICONFLOW_API_KEY"):
            plan("Q")

    @patch.dict("os.environ", {"SILICONFLOW_API_KEY":"dummy", "PLANNER_MODEL":"", "PLANNER_BASE_URL":"https://example.test/v1"})
    @patch("openai.OpenAI")
    def test_interface(self, client):
        create = client.return_value.__enter__.return_value.chat.completions.create
        msg = create.return_value.choices[0].message
        msg.content = '{"queries":["film director","film director"]}' 
        # Test the API path without requiring a paid index or local weights.
        import numpy as np
        with patch.dict("os.environ", {"EMBEDDING_MODEL": "BAAI/bge-m3",
                "EMBEDDING_API_KEY": "dummy"}), patch("vectors.Encoder.index",
                side_effect=lambda path, docs: np.ones((len(docs), 4), dtype=np.float32)):
            p=Pipeline()
        q=read(Path('data/processed/wiki/dev.jsonl'))[0]
        from types import SimpleNamespace
        def embeddings(**kwargs):
            self.assertEqual(kwargs["model"], "BAAI/bge-m3")
            return SimpleNamespace(data=[
                SimpleNamespace(index=i, embedding=p.mat[i].tolist())
                for i in reversed(range(len(kwargs["input"])))
            ])
        client.return_value.embeddings.create.side_effect = embeddings
        out=p.retrieve(q['question'])
        self.assertEqual(client.call_args.kwargs["base_url"], "https://example.test/v1")
        self.assertEqual(out["queries"], [q["question"], "film director"])
        self.assertEqual(create.call_args.kwargs["model"], "Qwen/Qwen3.5-27B")
        msg.content = '{"queries":[]}'
        with self.assertRaises(ValueError):
            plan("Q")
        self.assertEqual(create.call_count, 3)
        msg.content = '{"queries":[null," ","a","b","c","d"]}'
        self.assertEqual(plan("Q"), ["Q","a","b","c"])
        msg.content = 'bad json'
        fallback = run_config(p, q, "E3")
        self.assertEqual(fallback["planner_fallback"], "invalid_output")
        self.assertEqual(fallback["queries"], [q["question"]])
        self.assertEqual(len(fallback["evidence"]), 5)
        self.assertEqual(len({d['doc_id'] for d in out['evidence']}),5)
        for doc in out['evidence']:
            self.assertEqual(doc['chunk_id'], doc['doc_id'])
        self.assertFalse({'answer','gold','refs'}&out.keys())

if __name__=='__main__':
    unittest.main()
