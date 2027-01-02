"""Regression tests for the balanced history-by-width experiment."""
from collections import Counter
from itertools import combinations
import unittest

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts import learning_grid as grid


def reference(x, y, alpha):
    return make_pipeline(SimpleImputer(strategy="mean", keep_empty_features=True),
                         StandardScaler(), Ridge(alpha=len(y)*alpha, solver="cholesky")).fit(x, y)


class LearningGridTests(unittest.TestCase):
    def test_all_industry_subsets_have_equal_weight(self):
        masks, sizes = grid.assignments()
        self.assertEqual(masks.shape, (241, 30))
        self.assertTrue(np.array_equal(masks, grid.assignments()[0]))
        for k in grid.WIDTH:
            draws = masks[sizes == k].reshape(-1, 5, 6)
            for i in range(5):
                counts = Counter(tuple(np.flatnonzero(row)) for row in draws[:, i])
                self.assertEqual(set(counts), set(combinations(range(6), k)))
                self.assertEqual(len(set(counts.values())), 1)
            np.testing.assert_equal(draws.sum(0), np.full((5, 6), len(draws)*k//6))

    def test_batched_penalty_and_refit_match_sklearn(self):
        rng = np.random.default_rng(137)
        stocks = np.tile(np.arange(30), 14)
        x = rng.normal(size=(len(stocks), 7))
        y = x[:, 0] - .2*x[:, 1] + rng.normal(size=len(stocks))
        x[rng.random(x.shape) < .3] = np.nan
        x[:, -1] = 2.
        x[:300, -2] = np.nan
        masks = grid.assignments()[0][[0, 70, 0, -1]]
        tr = np.arange(len(stocks)) < 300
        va = (~tr) & (np.arange(len(stocks)) < 390)
        te = ~(tr | va)
        choices = (.001, .03, .3, 3.)
        def run(labels):
            beta, a = grid.fit(grid.moments(x[tr], labels[tr], stocks[tr]),
                               grid.moments(x[va], labels[va], stocks[va]), masks, choices)
            return grid.predict(x[te], beta), a
        preds, alphas = run(y)
        for mask, pred, alpha in zip(masks, preds, alphas):
            train, valid = tr & mask[stocks], va & mask[stocks]
            score = [np.mean((reference(x[train], y[train], a).predict(x[valid])-y[valid])**2)
                     for a in choices]
            self.assertEqual(alpha, choices[np.argmin(score)])
            both = train | valid
            expected = reference(x[both], y[both], alpha).predict(x[te])
            np.testing.assert_allclose(pred, expected, rtol=0, atol=1e-10)
        perturbed = y.copy()
        perturbed[te | ~masks[0, stocks]] += 100
        other, penalties = run(perturbed)
        np.testing.assert_array_equal(preds[0], other[0])
        self.assertEqual(penalties[0], alphas[0])

    def test_average_losses_over_assignments(self):
        included = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], bool)
        errors = np.array([[2, 1], [-2, 1], [3, 4], [-3, -4]])
        result = grid.aggregate(errors**2, included)
        np.testing.assert_array_equal(result["in"], [4, 16])
        np.testing.assert_array_equal(result["out"], [9, 1])
        np.testing.assert_array_equal(result["overall"], [6.5, 8.5])
        self.assertNotIn("out", grid.aggregate(errors**2, np.ones_like(included)))
        with self.assertRaisesRegex(ValueError, "imbalance"):
            grid.aggregate(errors[:3]**2, included[:3])
