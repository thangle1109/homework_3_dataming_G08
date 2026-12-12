"""Exercise the revised experiment on synthetic data, never research metrics."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'experiments/MIND_Reviewer_Followups/run_followups.py'


class ExperimentIntegrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.train = self.root / 'MINDsmall_train'
        self.train.mkdir()
        news = [
            ['N1', 'sports', 'football', 'Football team wins final'],
            ['N2', 'finance', 'stocks', 'Stocks rally after earnings'],
            ['N3', 'sports', 'basketball', 'Basketball club scores victory'],
            ['N4', 'health', 'fitness', 'Fitness exercise improves health'],
            ['N5', 'finance', 'markets', 'Market report and trading'],
            ['N6', 'travel', 'flights', 'Fresh destination flight report'],
        ]
        self.write(self.train / 'news.tsv', [row + ['abstract', '', '[]', '[]'] for row in news[:5]])
        self.news = self.root / 'evaluation_news.tsv'
        self.write(self.news, [row + ['abstract', '', '[]', '[]'] for row in news])
        self.write(self.train / 'behaviors.tsv', [
            ['1', 'U1', '11/01/2019 01:00:00 AM', 'N1 N3', 'N1-1 N2-0 N4-0'],
            ['2', 'U2', '11/01/2019 02:00:00 AM', 'N2 N5', 'N2-1 N1-0 N4-0'],
            # Still a valid train record for histories and negative exposures.
            ['3', 'U3', '11/01/2019 03:00:00 AM', 'N4', 'N1-0 N2-0 N5-0'],
        ])
        self.validation = self.root / 'validation.tsv'
        self.holdout = self.root / 'holdout.tsv'
        for day, path in [(2, self.validation), (3, self.holdout)]:
            self.write(path, [
                ['1', 'U1', f'11/0{day}/2019 01:00:00 AM', '', 'N4-0 N1-1 N2-0 N6-0 N3-0 N5-0'],
                ['2', 'U1', f'11/0{day}/2019 02:00:00 AM', ' '.join(['N1'] * 22), 'N2-0 N3-1 N6-0 N4-0 N5-0 N1-0'],
                ['3', 'U2', f'11/0{day}/2019 03:00:00 AM', ' '.join(['N3'] * 22), 'N1-1 N2-0 N3-0 N4-0 N5-0 N6-0'],
                ['4', 'U9', f'11/0{day}/2019 04:00:00 AM', 'N2 N4', 'N6-1 N1-0 N2-0 N3-0 N4-0 N5-0'],
            ])

    def write(self, path, rows):
        with path.open('w', encoding='utf-8', newline='') as stream:
            csv.writer(stream, delimiter='\t').writerows(rows)

    def command(self):
        return [sys.executable, str(RUNNER), '--data-root', str(self.root),
                '--validation-behaviors', str(self.validation), '--test-behaviors', str(self.holdout),
                '--evaluation-news', str(self.news), '--out-dir', str(self.root / 'out'),
                '--bootstrap', '12', '--max-features', '100', '--debug-limit', '16', '--synthetic']

    def test_complete_run_exports_same_run_evidence(self):
        command = self.command() + ['--feature-budgets', '20', '--bootstrap-stability', '24',
                                   '--zero-history-fallback', '--metadata-sensitivity',
                                   '--category-min-impressions', '2', '--bpr', '--bpr-factors', '4',
                                   '--bpr-epochs', '1', '--bpr-samples-per-epoch', '32']
        completed = subprocess.run(command, capture_output=True, text=True, timeout=90)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        output = self.root / 'out'
        result = json.loads((output / 'followups_results.json').read_text())
        self.assertTrue(result['protocol']['debug_not_for_paper'])
        self.assertTrue(result['protocol']['synthetic_not_for_paper'])
        self.assertEqual(result['counts']['train_impressions'], 3)
        self.assertEqual(result['counts']['test_impressions'], 4)
        self.assertEqual(len(result['comparisons']), 28)  # 6 views + MostPop + BPR
        self.assertIn('nDCG@5', result['comparisons']['full_minus_MostPop']['metrics'])
        self.assertEqual(set(result['metric_cis']), set(result['metrics']))
        self.assertEqual(result['bootstrap_stability']['status'], 'completed')
        self.assertEqual(len(result['metadata_sensitivity']['variants']), 3)
        self.assertIn('full_cap20', result['metrics'])
        cold = result['slices']['history_0']['metrics']
        self.assertEqual(cold['full']['AUC'], .5)
        self.assertEqual(cold['full_mostpop_fallback'], cold['MostPop'])
        self.assertTrue(result['diagnostics'])
        self.assertIn('BPR', result['model_definitions'])
        for filename in ['pairwise_ci.csv', 'metric_ci.csv', 'costs.csv', 'case_evidence.json', 'NOT_FOR_PAPER.txt']:
            self.assertTrue((output / filename).is_file(), filename)

    def test_empty_history_fallback_matches_popularity_only_on_empty_histories(self):
        command = self.command() + ['--feature-budgets', '20', '--zero-history-fallback']
        completed = subprocess.run(command, capture_output=True, text=True, timeout=90)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        result = json.loads((self.root / 'out/followups_results.json').read_text())
        cold = result['slices']['history_0']['metrics']
        self.assertEqual(result['slices']['history_0']['n_impressions'], 1)
        self.assertEqual(cold['full']['AUC'], .5)
        for name in result['metrics']:
            if name.endswith('_mostpop_fallback'):
                base = name[:-len('_mostpop_fallback')]
                self.assertEqual(cold[name], cold['MostPop'])
                for group in ['history_1_5', 'history_6_20', 'history_21plus']:
                    entry = result['slices'][group]
                    if entry['n_impressions']:
                        self.assertEqual(entry['metrics'][name], entry['metrics'][base])
        self.assertIn('full_cap20_mostpop_fallback', result['metric_cis'])
        self.assertEqual(result['diagnostics']['zero_history_fallback']['status'], 'completed')

    def test_explicit_overlapping_time_boundary_is_rejected(self):
        self.holdout.write_text(self.validation.read_text(), encoding='utf-8')
        completed = subprocess.run(self.command(), capture_output=True, text=True, timeout=30)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn('strictly after validation', completed.stderr)
        self.assertFalse((self.root / 'out/followups_results.json').exists())


if __name__ == '__main__':
    unittest.main()
