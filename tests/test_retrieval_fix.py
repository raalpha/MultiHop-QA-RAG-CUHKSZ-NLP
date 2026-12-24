import unittest
from retrieval import balanced_fuse, LexicalGraph


class RetrievalFixChecks(unittest.TestCase):
    def test_repeated_queries_cannot_multiply_engine_vote(self):
        ranks = {'vector': [['seed', 'noise']], 'bm25': [['seed']], 'graph': [['seed', 'bridge']]}
        first = dict(balanced_fuse(ranks))
        ranks['vector'] *= 4
        self.assertEqual(first, dict(balanced_fuse(ranks)))
        self.assertGreater(first['bridge'], first['noise'])

    def test_unique_short_title_links_to_disambiguated_person(self):
        docs = [{'title': 'Film', 'text': 'Film was directed by Charles Burnett.'},
                {'title': 'Charles Burnett (director)', 'text': 'Charles Burnett was born in 1944.'}]
        old = LexicalGraph(docs, title_aliases=False)
        fixed = LexicalGraph(docs)
        self.assertNotIn(1, old.links[0])
        self.assertIn(1, fixed.links[0])

    def test_ambiguous_short_name_is_not_automatically_linked(self):
        docs = [{'title': 'Film', 'text': 'Li Yu directed Film.'},
                {'title': 'Li Yu (director)', 'text': 'A film director.'},
                {'title': 'Li Yu (poet)', 'text': 'A poet.'}]
        graph = LexicalGraph(docs)
        self.assertFalse(graph.links[0])


if __name__ == '__main__':
    unittest.main()
