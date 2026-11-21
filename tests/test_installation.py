"""Real checkpoint + Vienna checks. Run explicitly; see docs/TESTING.md."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class InstallationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        checkpoint = ROOT/'external/knitnet/knitnet_generator_36M.pt'
        if not checkpoint.is_file():
            raise RuntimeError('Install the checkpoint first: python scripts/install_checkpoint.py')
        device = os.environ.get('KNITNET_TEST_DEVICE', 'cpu')
        if device not in ('cpu', 'cuda'):
            raise ValueError('KNITNET_TEST_DEVICE must be cpu or cuda')
        cls.temporary = tempfile.TemporaryDirectory(prefix='knitnet-installation-')
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.output = Path(cls.temporary.name)
        try:
            result = subprocess.run(
                [sys.executable, '-m', 'tests.installation_worker', str(cls.output), device],
                cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                timeout=int(os.environ.get('KNITNET_TEST_TIMEOUT', '300')),
            )
        except subprocess.TimeoutExpired as error:
            output = error.stdout or ''
            if isinstance(output, bytes):
                output = output.decode(errors='replace')
            raise RuntimeError(
                'Installation check timed out; on a slow machine increase KNITNET_TEST_TIMEOUT '
                '(seconds). Last worker output:\n' + output[-4000:]
            ) from error
        if result.returncode:
            raise RuntimeError(
                'Installation execution failed. Use the environment from README.md, including '
                'requirements-vienna.txt. Worker output:\n' + result.stdout
            )

    def test_requested_number_of_valid_sequences(self):
        with (self.output/'generated/sequences.csv').open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(len(row['sequence']), 16)
            self.assertFalse(set(row['sequence']) - set('ACGU'))

    def test_real_search_honors_total_oracle_budget(self):
        result = json.loads((self.output/'search/summary.json').read_text())[0]
        self.assertEqual(result['oracle_calls'], 5)
        self.assertEqual(result['initial_candidates'], 2)
        self.assertEqual(result['stop_reason'], 'oracle_calls')
        self.assertLessEqual(result['physical_calls'], 5)
        self.assertEqual(len(result['best']['sequence']), 16)

    def test_initialization_can_use_entire_budget(self):
        result = json.loads((self.output/'roots_only/summary.json').read_text())[0]
        self.assertEqual(result['oracle_calls'], 2)
        self.assertEqual(result['stop_reason'], 'oracle_calls')

    def test_per_evaluation_log_matches_budget(self):
        rows = [json.loads(line) for line in
                (self.output/'search/target_0000/evaluations.jsonl').read_text().splitlines()]
        self.assertEqual([r['oracle_calls'] for r in rows], [1, 2, 3, 4, 5])
        self.assertTrue(all(len(row['predicted_structure']) == 16 for row in rows))
