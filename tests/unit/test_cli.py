import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.public_cli import ROOT, main
from src.search.structures import canonical_pair_set


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.output = self.root/'output'

    def invoke(self, *args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch('sys.argv', ['knitnet', *args]), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                main()
                code = 0
            except SystemExit as error:
                code = error.code
        return code, stdout.getvalue(), stderr.getvalue()

    def design(self, *args):
        return self.invoke('design', '--objective', 'vienna', '--structure', '((((....))))',
                           '--output', str(self.output), '--dry-run', *args)

    def test_help(self):
        code, out, _ = self.invoke('--help')
        self.assertEqual(code, 0)
        self.assertIn('generate', out)
        self.assertIn('design', out)

    def test_cpu_and_budget_defaults_without_runtime_writes(self):
        code, out, _ = self.design()
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data['arguments']['device'], 'cpu')
        self.assertEqual(data['arguments']['max_calls'], 1000)
        self.assertFalse(self.output.exists())

    def test_time_only_has_no_hidden_call_cap(self):
        code, out, _ = self.design('--time-limit', '60')
        self.assertEqual(code, 0)
        self.assertIsNone(json.loads(out)['arguments']['max_calls'])

    def test_budgets_can_be_combined(self):
        code, out, _ = self.design('--time-limit', '60', '--max-calls', '500')
        self.assertEqual(code, 0)
        args = json.loads(out)['arguments']
        self.assertEqual((args['time_limit'], args['max_calls']), (60, 500))

    def test_initial_candidates_must_fit_call_budget(self):
        code, _, err = self.design('--samples', '8', '--max-calls', '7')
        self.assertEqual(code, 2)
        self.assertIn('initial evaluations', err)

    def test_negative_budget_rejected(self):
        code, _, err = self.design('--max-calls', '-1')
        self.assertEqual(code, 2)
        self.assertIn('positive', err)

    def test_existing_output_not_overwritten(self):
        self.output.mkdir()
        code, _, err = self.design()
        self.assertEqual(code, 2)
        self.assertIn('new output directory', err)

    def test_vienna_rejects_pseudoknots(self):
        code, _, err = self.invoke('design', '--objective', 'vienna', '--structure', '([..)]',
                                   '--output', str(self.output), '--dry-run')
        self.assertEqual(code, 2)
        self.assertIn('planar', err)

    def test_duplicate_target_names_rejected(self):
        manifest = self.root/'targets.csv'
        manifest.write_text('name,structure\nx,(....)\nx,......\n')
        code, _, err = self.invoke('design', '--objective', 'vienna', '--targets', str(manifest),
                                   '--output', str(self.output), '--dry-run')
        self.assertEqual(code, 2)
        self.assertIn('unique', err)

    def test_generate_sample_count(self):
        code, out, _ = self.invoke('generate', '--structure', '(....)', '--samples', '3',
                                   '--output', str(self.output), '--dry-run')
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)['arguments']['samples'], 3)

    def test_3d_options_propagate_without_loading_predictors(self):
        code, out, _ = self.invoke('design', '--objective', '3d', '--targets',
            str(ROOT/'examples/design3d/targets.csv'), '--samples', '16', '--search-calls', '20',
            '--time-limit', '10', '--output', str(self.output), '--dry-run')
        self.assertEqual(code, 0)
        cfg = json.loads(out)
        self.assertEqual(cfg['n_samples'], 16)
        self.assertEqual(cfg['search']['budget'], 20)
        self.assertEqual(cfg['search']['time_limit'], 10)
        self.assertEqual(cfg['knitnet']['device'], 'cpu')
        self.assertFalse(self.output.exists())

    def test_3d_rejects_2d_call_semantics(self):
        code, _, err = self.invoke('design', '--objective', '3d', '--targets',
            str(ROOT/'examples/design3d/targets.csv'), '--max-calls', '100',
            '--output', str(self.output), '--dry-run')
        self.assertEqual(code, 2)
        self.assertIn('2D options', err)


class StructureTests(unittest.TestCase):
    def test_pseudoknot_pair_identity(self):
        self.assertEqual(canonical_pair_set('([..)]'), {(0,4), (1,5)})

    def test_bracket_layer_does_not_change_pairs(self):
        self.assertEqual(canonical_pair_set('(....)'), canonical_pair_set('[....]'))

    def test_unmatched_brackets_rejected(self):
        for value in ['((..)', '..)', '(..@..)']:
            with self.subTest(value=value), self.assertRaises(ValueError):
                canonical_pair_set(value)
