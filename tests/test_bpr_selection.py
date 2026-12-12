"""Selection checks use synthetic rows; they are not research measurements."""
import contextlib
import csv
from datetime import datetime
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'select_bpr.py'
SPEC = importlib.util.spec_from_file_location('select_bpr', SCRIPT)
selection = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(selection)


class SpyModel:
    scored_users = []
    fitted_rows = []

    def __init__(self, **config):
        self.config = config

    def fit(self, rows):
        self.__class__.fitted_rows.append(rows)
        return self

    def scores(self, row):
        if row['user'].startswith('LATER'):
            raise AssertionError('Later-half impression reached BPR scoring')
        self.__class__.scored_users.append(row['user'])
        return [float(news == 'A') for news, _ in row['candidates']]

    def metadata(self):
        return {'synthetic_test_model': True,
                'training_samples': self.config['epochs'] * self.config['samples_per_epoch']}


class BPRSelectionTests(unittest.TestCase):
    def setUp(self):
        SpyModel.scored_users = []
        SpyModel.fitted_rows = []
        self.train = [{'id': 'T', 'user': 'TRAIN', 'time': datetime(2019, 11, 1),
                       'history': ['A'], 'candidates': [('A', 1), ('B', 0)]}]
        self.validation = [{'id': 'V', 'user': 'VALIDATION', 'time': datetime(2019, 11, 2),
                            'history': ['B'], 'candidates': [('B', 0), ('A', 1)]}]

    def run_selection(self, budgets, **kwargs):
        return selection.select_budget(self.train, self.validation, budgets,
                                       samples_per_epoch=4, model_factory=SpyModel,
                                       progress=lambda _: None, **kwargs)

    def test_tied_validation_selects_smaller_budget_and_fits_train_only(self):
        result = self.run_selection([12, 4, 8])
        self.assertEqual(result['selected']['requested_training_samples'], 4)
        self.assertEqual(result['selected']['config']['epochs'], 1)
        self.assertEqual(result['selected']['validation']['nDCG@5'], 1)
        self.assertTrue(all(rows is self.train for rows in SpyModel.fitted_rows))
        self.assertEqual(SpyModel.scored_users, ['VALIDATION'] * 3)

    def test_nondivisible_budget_is_rejected_before_fit(self):
        with self.assertRaisesRegex(ValueError, 'divisible'):
            self.run_selection([5])
        self.assertFalse(SpyModel.fitted_rows)

    def test_auc_breaks_primary_metric_tie(self):
        class AucModel(SpyModel):
            def scores(self, row):
                # Positive A ranks 7th or 6th, so both nDCG@5 values are zero.
                return [7, 6, 5, 4, 3, 2, 1] if self.config['epochs'] == 1 else [7, 6, 5, 4, 3, 1, 2]
        rows = [{**self.validation[0], 'candidates': [(str(i), 0) for i in range(6)] + [('A', 1)]}]
        result = selection.select_budget(self.train, rows, [4, 8], samples_per_epoch=4,
                                         model_factory=AucModel, progress=lambda _: None)
        self.assertEqual(result['selected']['requested_training_samples'], 8)
        self.assertEqual(result['selected']['validation']['nDCG@5'], 0)

    def test_ndcg_is_primary_over_auc(self):
        class RankedModel(SpyModel):
            def scores(self, row):
                # Click ranks 1/8 give more top-five utility but lower AUC than 3/4.
                return [8, 1, 7, 6, 5, 4, 3, 2] if self.config['epochs'] == 1 else [6, 5, 8, 7, 4, 3, 2, 1]
        rows = [{**self.validation[0], 'candidates': [('A', 1), ('B', 1)] +
                 [(str(i), 0) for i in range(6)]}]
        result = selection.select_budget(self.train, rows, [4, 8], samples_per_epoch=4,
                                         model_factory=RankedModel, progress=lambda _: None)
        self.assertEqual(result['selected']['requested_training_samples'], 4)
        self.assertGreater(result['candidates'][0]['validation']['nDCG@5'],
                           result['candidates'][1]['validation']['nDCG@5'])
        self.assertLess(result['candidates'][0]['validation']['AUC'],
                        result['candidates'][1]['validation']['AUC'])

    def test_cli_never_scores_later_half_and_ignores_its_label_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for split in ('MINDsmall_train', 'MINDsmall_dev'):
                (root / split).mkdir()
            with (root / 'MINDsmall_train/behaviors.tsv').open('w', newline='') as stream:
                csv.writer(stream, delimiter='\t').writerow(
                    ['1', 'TRAIN', '11/01/2019 01:00:00 AM', 'A', 'A-1 B-0'])
            path = root / 'MINDsmall_dev/behaviors.tsv'
            def write_dev(later_labels):
                with path.open('w', newline='') as stream:
                    writer = csv.writer(stream, delimiter='\t')
                    for index in range(4):
                        user = 'VALIDATION' if index < 2 else 'LATER_SECRET'
                        labels = 'A-1 B-0' if index < 2 else later_labels
                        writer.writerow([str(index), user, f'11/02/2019 0{index + 1}:00:00 AM', 'A', labels])
            outputs = []
            for index, labels in enumerate(('A-1 B-0', 'A-0 B-1')):
                write_dev(labels)
                with mock.patch.object(selection, 'BPRBaseline', SpyModel), contextlib.redirect_stdout(io.StringIO()):
                    report = selection.main(['--data-root', str(root), '--out', str(root / f'result{index}.json'),
                                             '--sample-budgets', '4', '8', '--samples-per-epoch', '4'])
                outputs.append(report)
            self.assertEqual(outputs[0]['selected'], outputs[1]['selected'])
            self.assertEqual(outputs[0]['counts']['validation_impressions'], 2)
            self.assertEqual(outputs[0]['counts']['later_dev_impressions_not_scored'], 2)
            self.assertNotIn('test', outputs[0]['candidates'][0])
            self.assertTrue(all(user == 'VALIDATION' for user in SpyModel.scored_users))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                selection.main(['--data-root', str(root), '--out', str(root / 'result0.json')])


if __name__ == '__main__':
    unittest.main()
