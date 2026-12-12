"""Train-only Bayesian Personalized Ranking matrix-factorization baseline.

Implements the pairwise logistic objective of Rendle et al. (2009), with
uniform users/positive items and unobserved training-catalogue negatives.
This is a small CPU reference implementation, not a tuned SOTA claim.
"""
from collections import Counter, defaultdict

import numpy as np


class BPRBaseline:
    def __init__(self, factors=32, epochs=5, learning_rate=.05,
                 regularization=.01, samples_per_epoch=100000, seed=42):
        if factors < 1 or epochs < 1 or samples_per_epoch < 1:
            raise ValueError('factors, epochs and samples_per_epoch must be positive')
        if learning_rate <= 0 or regularization < 0:
            raise ValueError('learning_rate must be positive; regularization nonnegative')
        self.factors = factors
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.samples_per_epoch = samples_per_epoch
        self.seed = seed

    def fit(self, train_rows):
        positives = defaultdict(set)
        catalogue = set()
        self.popularity = Counter()
        for row in train_rows:
            clicked = list(row['history']) + [n for n, y in row['candidates'] if y]
            positives[row['user']].update(clicked)
            catalogue.update(clicked)
            catalogue.update(n for n, _ in row['candidates'])
            self.popularity.update(clicked)
        if not catalogue:
            raise ValueError('BPR requires a nonempty training catalogue')
        self.items = {n: i for i, n in enumerate(sorted(catalogue))}
        self.users = {u: i for i, u in enumerate(sorted(u for u, p in positives.items() if p))}
        self.positive_indices = {
            self.users[u]: np.array(sorted(self.items[n] for n in positives[u]), dtype=int)
            for u in self.users
        }
        positive_sets = {u: set(p.tolist()) for u, p in self.positive_indices.items()}
        eligible = np.array([u for u, p in positive_sets.items() if len(p) < len(self.items)], dtype=int)
        rng = np.random.default_rng(self.seed)
        self.user_factors = rng.normal(0, .05, (len(self.users), self.factors))
        self.item_factors = rng.normal(0, .05, (len(self.items), self.factors))
        self.training_samples = 0
        # Sparse mini-batch SGD: gradients use a copy of the pre-update factors.
        # Accumulation handles repeated user/item indices within each batch.
        if len(eligible):
            for _ in range(self.epochs):
                remaining = self.samples_per_epoch
                while remaining:
                    size = min(256, remaining)
                    uu = rng.choice(eligible, size=size)
                    pp = np.array([rng.choice(self.positive_indices[u]) for u in uu])
                    nn = rng.integers(len(self.items), size=size)
                    for k, u in enumerate(uu):
                        attempts = 0
                        while nn[k] in positive_sets[u]:
                            attempts += 1
                            if attempts >= 32:
                                unseen = np.setdiff1d(np.arange(len(self.items)), self.positive_indices[u])
                                nn[k] = rng.choice(unseen)
                                break
                            nn[k] = rng.integers(len(self.items))
                    uf = self.user_factors[uu].copy()
                    pf = self.item_factors[pp].copy()
                    nf = self.item_factors[nn].copy()
                    margin = np.einsum('ij,ij->i', uf, pf - nf)
                    gradient = (1 / (1 + np.exp(np.clip(margin, -50, 50))))[:, None]
                    rate, reg = self.learning_rate, self.regularization
                    np.add.at(self.user_factors, uu, rate * (gradient * (pf - nf) - reg * uf))
                    np.add.at(self.item_factors, pp, rate * (gradient * uf - reg * pf))
                    np.add.at(self.item_factors, nn, rate * (-gradient * uf - reg * nf))
                    self.training_samples += size
                    remaining -= size
        self.eligible_users = len(eligible)
        return self

    def scores(self, row):
        """Score original candidates; neither candidate labels nor dev clicks fit CF."""
        if row['user'] not in self.users:
            return np.array([self.popularity[n] for n, _ in row['candidates']], dtype=float)
        user = self.user_factors[self.users[row['user']]]
        # An unseen article has no fitted embedding: neutral zero, explicitly
        # reported as a limitation rather than a metadata-based CF prediction.
        return np.array([float(self.item_factors[self.items[n]] @ user)
                         if n in self.items else 0.0 for n, _ in row['candidates']])

    def metadata(self):
        return {
            'objective': '-log sigmoid(user dot (positive - negative)) + L2',
            'fit_data': 'official train histories and clicked candidates only; unique user-item positives',
            'negative_sampling': 'uniform training-catalogue items outside each user positive set',
            'optimizer': 'sparse mini-batch SGD, batch size at most 256',
            'factors': self.factors, 'epochs': self.epochs,
            'learning_rate': self.learning_rate, 'regularization': self.regularization,
            'samples_per_epoch': self.samples_per_epoch, 'seed': self.seed,
            'training_users': len(self.users), 'training_items': len(self.items),
            'eligible_training_users': self.eligible_users,
            'training_samples': self.training_samples,
            'unknown_user': 'train-only MostPop for the whole impression',
            'unknown_item_for_known_user': 'zero latent score; no embedding available',
            'selection': 'settings must be frozen on validation; defaults are not tuned',
            'reference': 'Rendle et al. 2009, BPR: Bayesian Personalized Ranking from Implicit Feedback',
        }
