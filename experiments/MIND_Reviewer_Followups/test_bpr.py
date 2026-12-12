import unittest

import numpy as np

from bpr_baseline import BPRBaseline


class BPRTests(unittest.TestCase):
    def rows(self):
        return [{'user': 'U1', 'history': ['A'], 'candidates': [('A', 1), ('B', 0), ('C', 0)]},
                {'user': 'U2', 'history': ['B'], 'candidates': [('A', 0), ('B', 1), ('C', 0)]}]

    def model(self):
        return BPRBaseline(factors=4, epochs=8, samples_per_epoch=256, seed=3).fit(self.rows())

    def test_learns_train_preferences_and_repeats(self):
        a, b = self.model(), self.model()
        query = {'user': 'U1', 'candidates': [('A', 0), ('B', 1), ('C', 0)]}
        scores = a.scores(query)
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[0], scores[2])
        np.testing.assert_array_equal(scores, b.scores(query))

    def test_scores_ignore_evaluation_labels(self):
        model = self.model()
        left = {'user': 'U1', 'candidates': [('A', 1), ('D', 0)]}
        right = {'user': 'U1', 'candidates': [('A', 0), ('D', 1)]}
        np.testing.assert_array_equal(model.scores(left), model.scores(right))
        self.assertEqual(model.scores(left)[1], 0)
        self.assertNotIn('D', model.items)

    def test_unknown_user_uses_training_popularity(self):
        model = self.model()
        np.testing.assert_array_equal(model.scores({'user': 'new', 'candidates': [('A', 0), ('new', 1)]}), [2, 0])

    def test_fully_observed_users_do_not_hang_sampling(self):
        model = BPRBaseline(epochs=1, samples_per_epoch=10).fit(
            [{'user': 'U', 'history': ['A', 'B'], 'candidates': [('A', 1), ('B', 0)]}])
        self.assertEqual(model.training_samples, 0)

    def test_configuration_is_validated(self):
        with self.assertRaises(ValueError):
            BPRBaseline(epochs=0)


if __name__ == '__main__':
    unittest.main()
