import unittest

import numpy as np
import pandas as pd

from scripts import sector_sizing_experiment as sizing


SETTINGS = {"max_share": .5, "metrics": {"inverse_vol": "pair_vol",
                                         "inverse_downside": "downside"}}


class SectorSizingTests(unittest.TestCase):
    def setUp(self):
        self.pairs = pd.DataFrame({
            "model": "A", "fold": "f",
            "forecast_date": pd.bdate_range("2024-01-02", periods=4).repeat([5, 2, 4, 1]),
            "available": [5] * 5 + [2] * 2 + [4] * 4 + [1],
            "rank_net": [4, 2, 5, 3, 1, 2, 1, 1, 4, 3, 2, 1],
            "gross_factor": [2, 2.5, 2, 3, 2, 2, 4, 2.5, 3, 2, 4, 3],
            "pair_vol": [np.nan, 1, 0, 10, 20, 2, 1, 2, 0, 3, 4, 1],
            "downside": [0, 2, 4, np.nan, 1, 3, 1, 1, 2, 1, 1, 0],
        })
        self.pairs["entry_weight"] = .02 / self.pairs.gross_factor

    def test_cap_redistributes_in_proportion_to_uncapped_inverse_risks(self):
        risk = np.array([[2., 3., 4.], [10., 1., 20.], [1., 1., 1.]])
        shares = sizing.inverse_shares(risk, .5)
        np.testing.assert_allclose(shares[0], np.array([6, 4, 3]) / 13)
        np.testing.assert_allclose(shares[1], [1/3, .5, 1/6])
        np.testing.assert_allclose(shares[2], 1/3)
        np.testing.assert_allclose(sizing.inverse_shares(risk * .01, .5), shares)
        with self.assertRaises(ValueError):
            sizing.inverse_shares(risk, .49)

    def test_bad_metric_deactivates_only_that_dates_adjustment(self):
        bad = np.array([[1., 2., x] for x in (0., -1., np.nan, np.inf)])
        np.testing.assert_allclose(sizing.inverse_shares(bad, .5), 1/3)
        weights, indices = sizing.size(self.pairs, .02, SETTINGS)
        np.testing.assert_array_equal(indices, [[1, 3, 4], [7, 9, 10]])
        gross = self.pairs.gross_factor.to_numpy()
        vol = weights["inverse_vol"] * gross
        np.testing.assert_allclose(vol[indices[0]], [.05, .1/3, .1/6])
        np.testing.assert_allclose(vol[indices[1]], .08 * np.array([6, 4, 3]) / 13)
        downside = weights["inverse_downside"] * gross
        np.testing.assert_allclose(downside[indices[0]], .1/3)
        np.testing.assert_allclose(downside[indices[1]], .08/3)

    def test_selected_pairs_and_gross_budget_unchanged_on_unbalanced_dates(self):
        weights, _ = sizing.size(self.pairs, .02, SETTINGS)
        for name, amounts in weights.items():
            expected = self.pairs.rank_net <= (5 if name == "all" else 3)
            np.testing.assert_array_equal(amounts > 0., expected)
            gross = amounts * self.pairs.gross_factor
            np.testing.assert_allclose(gross.groupby(self.pairs.forecast_date).sum(),
                                       [.10, .04, .08, .02])
            np.testing.assert_allclose(gross[self.pairs.available.lt(3)], .02)

    def test_permutations_preserve_gross_amounts_at_every_entry_and_membership(self):
        weights, indices = sizing.size(self.pairs, .02, SETTINGS)
        target = weights["inverse_vol"]
        settings = {"seed": 123, "paths": 40}
        paths = sizing.permute(self.pairs, target, indices, settings)
        np.testing.assert_array_equal(paths, sizing.permute(self.pairs, target, indices, settings))
        self.assertTrue(np.any(np.abs(paths - target) > 1e-10))
        np.testing.assert_array_equal(paths > 0, np.broadcast_to(target > 0, paths.shape))
        factors = self.pairs.gross_factor.to_numpy()
        for rows in self.pairs.groupby("forecast_date").indices.values():
            actual = np.sort((paths * factors)[:, rows], axis=1)
            expected = np.sort((target * factors)[rows])
            np.testing.assert_allclose(actual, np.broadcast_to(expected, actual.shape))

    def test_all_dates_short_and_invalid_input_order(self):
        short = self.pairs[self.pairs.available.lt(3)]
        weights, indices = sizing.size(short, .02, SETTINGS)
        self.assertEqual(indices.shape, (0, 3))
        np.testing.assert_allclose(weights["inverse_vol"], weights["net"])
        for frame in [self.pairs.iloc[::-1], self.pairs.assign(model=["A", "B"] * 6)]:
            with self.assertRaisesRegex(ValueError, "one model"):
                sizing.size(frame, .02, SETTINGS)


if __name__ == "__main__":
    unittest.main()
