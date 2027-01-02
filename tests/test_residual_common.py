"""Verify pairwise accounting and session lags for descriptive error summaries."""
import unittest

import numpy as np

from scripts import residual_common as study


class TestResidualCommon(unittest.TestCase):
    def test_cross_products_exclude_self_and_other_sectors(self):
        rng = np.random.default_rng(75)
        e = rng.normal(size=(10, 5, 6))
        loss, parts, projected = study.components(e)
        sectors = np.repeat(np.arange(5), 6)
        flat = e.reshape(len(e), -1)
        products = flat[:, :, None]*flat[:, None, :]
        same = sectors[:, None] == sectors[None, :]
        diff = ~np.eye(30, dtype=bool)
        np.testing.assert_allclose(parts[:, 0], products[:, ~same].mean(axis=1))
        np.testing.assert_allclose(parts[:, :2].sum(axis=1), products[:, same & diff].mean(axis=1))
        np.testing.assert_allclose(parts.sum(axis=1), loss)
        np.testing.assert_allclose(projected["stock_minus_sector"].mean(axis=1), 0., atol=1e-14)
        with self.assertRaises(ValueError):
            study.components(e[:, :1])

    def test_one_stock_outlier_is_not_a_sector_shock(self):
        e = np.zeros((2, 5, 6))
        e[0, 0, 0] = 3.
        e[1] = -2.
        _, parts, _ = study.components(e)
        np.testing.assert_allclose(parts, [[0., 0., 9/30], [4., 0., 0.]], atol=1e-15)

    def test_bias_changes_sign_between_halves(self):
        errors = np.ones((4, 2, 3))
        errors[2:] *= -1
        self.assertEqual(study.cross_half_bias(errors, np.array([0, 0, 1, 1])), (0., -1.))

    def test_lags_preserve_exchange_gaps_and_fit_boundaries(self):
        pos = np.array([0, 1, 2, 4, 5, 6, 7])
        folds = np.array([0, 0, 0, 0, 1, 1, 1])
        i, j = study.lag_pairs(pos, folds, 1)
        np.testing.assert_array_equal(i, [1, 2, 5, 6])
        np.testing.assert_array_equal(j, [0, 1, 4, 5])
        with self.assertRaises(ValueError):
            study.lag_pairs(pos[::-1], folds, 1)

    def test_pooled_correlation(self):
        a = np.array([2., 7., -1., 3.])
        b = np.array([-3., 1., .25, 3.])
        moments = np.stack((a, b, a*a, b*b, a*b)).mean(axis=1)
        self.assertAlmostEqual(study.correlation(moments), np.corrcoef(a,b)[0,1])
