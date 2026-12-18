import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import rsi


def sample(rate, digest="same", power=13500000):
    return dict(rates=[rate, rate], digest=digest, power=power, end_power=power, start=66000)


class TestOptimizer(unittest.TestCase):
    def setUp(self):
        self.data = dict(active=0, history=[], previous=[], version='test')

    def trial(self, samples):
        with patch.object(rsi, 'cool'), patch.object(rsi, 'check', return_value=.999), \
                patch.object(rsi, 'replay', side_effect=samples):
            return rsi.trial(self.data, 50)

    def test_both_pairs_required(self):
        row = self.trial([sample(30), sample(45), sample(31), sample(30)])
        self.assertEqual(row['result'], 'speed')
        rsi.record(self.data, row)
        self.assertEqual(self.data['active'], 0)

    def test_quality_and_power(self):
        for b, status in [(sample(60, 'different'), 'quality'), (sample(60, power=19000000), 'conditions')]:
            row = self.trial([sample(30), b])
            self.assertEqual(row['result'], status)
            rsi.record(self.data, row)
            self.assertEqual(self.data['active'], 0)

    def test_feedback(self):
        start = rsi.suggest_local(self.data)
        with patch.object(rsi, 'cool'), patch.object(rsi, 'check', side_effect=rsi.QualityError('bad')):
            row = rsi.trial(self.data, start)
        rsi.record(self.data, row)
        self.assertLess(rsi.suggest_local(self.data), start)
        self.assertEqual(self.data['active'], 0)

    def test_promotion_persistence_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(rsi, 'STATE', Path(tmp)), \
                patch.object(rsi, 'fingerprint', return_value='test'):
            rsi.record(self.data, self.trial([sample(30), sample(40), sample(41), sample(30)]))
            rsi.save(self.data)
            self.assertEqual(rsi.load()['active'], 50)
            with patch.object(rsi.sys, 'argv', ['rsi', 'rollback']):
                rsi.main()
            self.assertEqual(rsi.load()['active'], 0)
            with patch.object(rsi, 'fingerprint', return_value='new'):
                self.assertEqual(rsi.load()['history'], [])
                with self.assertRaises(RuntimeError):
                    rsi.save(self.data)

    def test_remote(self):
        for name in rsi.PROVIDERS:
            with patch('rsi.http.client.HTTPSConnection') as connect:
                conn = connect.return_value
                response = conn.getresponse.return_value
                response.status = 200
                for choice in [dict(threshold=37), dict(threshold=True), dict(threshold=-3),
                               dict(threshold=501), dict(threshold=0), dict(threshold=5, code='never')]:
                    response.read.return_value = json.dumps({'choices':[{'message':{'content':json.dumps(choice)}}]})
                    if choice == dict(threshold=37):
                        self.assertEqual(rsi.suggest_remote(self.data, name, 'test-model', 'fake-key'), 37)
                    else:
                        with self.assertRaises(ValueError):
                            rsi.suggest_remote(self.data, name, 'test-model', 'fake-key')
                self.assertNotIn('fake-key', conn.request.call_args.kwargs['body'])
                self.assertNotIn(rsi.CASES[0][1][0], conn.request.call_args.kwargs['body'])
                response.status = 429
                with self.assertRaises(RuntimeError):
                    rsi.suggest_remote(self.data, name, 'test-model', 'fake-key')

    def test_child_environment(self):
        with patch.dict(os.environ, DEEPSEEK_API_KEY='private', OPENCODE_GO_API_KEY='private',
                        TF_XE_PRUNE_PERMILLE='500', TF_XE_VOCAB_PREFIX='128'):
            env = rsi.environment(0)
            for k in ['DEEPSEEK_API_KEY','OPENCODE_GO_API_KEY','TF_XE_VOCAB_PREFIX',rsi.KEY]:
                self.assertNotIn(k, env)
            self.assertEqual(rsi.environment(25)[rsi.KEY], '25')


if __name__ == '__main__':
    unittest.main()
