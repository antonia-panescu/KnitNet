import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from src.design import BudgetReached, BudgetScorer, load_reward


@dataclass(frozen=True)
class Fold:
    predicted_structure: str = '(....)'
    min_constraint_margin: float = 0.5


class FakeOracle:
    def __init__(self):
        self.physical_calls = 0
        self.cache = set()

    def score(self, sequences):
        flags = []
        for sequence in sequences:
            flags.append(int(sequence not in self.cache))
            self.cache.add(sequence)
        self.physical_calls += sum(flags)
        return [Fold() for _ in sequences], flags


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def scorer(self, **kwargs):
        result = BudgetScorer(FakeOracle(), '(....)', Path(self.directory.name)/'events.jsonl', **kwargs)
        self.addCleanup(result.history.close)
        return result

    def test_partial_batch_never_exceeds_call_limit(self):
        scorer = self.scorer(max_calls=3)
        with self.assertRaisesRegex(BudgetReached, 'oracle_calls'):
            scorer.score(['AAAAAU'] * 5)
        self.assertEqual(scorer.logical_calls, 3)
        self.assertEqual(scorer.physical_calls, 1)
        records = [json.loads(line) for line in Path(scorer.history.name).read_text().splitlines()]
        self.assertEqual([row['oracle_calls'] for row in records], [1, 2, 3])

    def test_cached_requests_still_consume_logical_calls(self):
        scorer = self.scorer(max_calls=3)
        _, flags = scorer.score(['AAAAAU', 'AAAAAU', 'CAAAAG'])
        self.assertEqual(flags, [1, 0, 1])
        self.assertEqual(scorer.logical_calls, 3)
        self.assertEqual(scorer.physical_calls, 2)

    def test_expired_time_budget_does_not_dispatch(self):
        scorer = self.scorer(deadline=10)
        with patch('src.design.time.monotonic', return_value=10):
            with self.assertRaisesRegex(BudgetReached, 'time'):
                scorer.score(['AAAAAU'])
        self.assertEqual(scorer.physical_calls, 0)

    def test_in_flight_evaluation_finishes_but_next_does_not_start(self):
        scorer = self.scorer(deadline=10)
        with patch('src.design.time.monotonic', side_effect=[9, 11, 11]):
            with self.assertRaisesRegex(BudgetReached, 'time'):
                scorer.score(['AAAAAU', 'CAAAAG'])
        self.assertEqual(scorer.logical_calls, 1)
        self.assertIsNotNone(scorer.best)

    def test_calls_and_time_stop_at_first_limit(self):
        scorer = self.scorer(max_calls=1, deadline=float('inf'))
        scorer.score(['AAAAAU'])
        with self.assertRaisesRegex(BudgetReached, 'oracle_calls'):
            scorer.score(['CAAAAG'])

    def test_custom_merit_selects_highest_score(self):
        scorer = self.scorer(reward=lambda seq, target: seq.count('G'))
        folds, _ = scorer.score(['AAAAAU', 'CAAAAG'])
        self.assertEqual(scorer.best[1]['sequence'], 'CAAAAG')
        self.assertEqual(folds[1].min_constraint_margin, 1)

    def test_nonfinite_custom_merit_fails(self):
        scorer = self.scorer(reward=lambda *_: float('nan'))
        with self.assertRaisesRegex(ValueError, 'finite'):
            scorer.score(['AAAAAU'])

    def test_custom_reward_import(self):
        self.assertIsNone(load_reward(None))
        self.assertTrue(callable(load_reward('math:isfinite')))
        with self.assertRaisesRegex(ValueError, 'module:function'):
            load_reward('not_a_function_path')
        with self.assertRaisesRegex(ValueError, 'not callable'):
            load_reward('math:pi')
