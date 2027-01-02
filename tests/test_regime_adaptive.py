"""Validation of the recency and volatility reweighting rules."""
import unittest

import numpy as np
import pandas as pd

from scripts import regime_adaptive as adapt


def states(pos):
    return pd.DataFrame(dict(position=pos, realized=.02, vix=15., vix_stale=20., realized_stale=.01))


class TestAdaptive(unittest.TestCase):
    def test_half_lives_and_order(self):
        train, test = states([0, 63, 126]), states([252])
        w = adapt.date_weights(train, test)
        np.testing.assert_allclose(w["recent63"], [[.0625, .125, .25]])
        np.testing.assert_allclose(w["recent126"][0, [0, 2]], [.25, .5])
        np.testing.assert_allclose(w["recent252"][0, 0], .5)
        np.testing.assert_allclose(w["both_recent"], w["recent126"])
        with self.assertRaisesRegex(ValueError, "earlier"):
            adapt.date_weights(train, states([126]))

    def test_test_date_depends_only_on_own_lagged_state(self):
        train, test = states([1, 2, 3]), states([4, 5])
        before = adapt.date_weights(train, test)
        test.loc[1, "vix"] = 2000.
        after = adapt.date_weights(train, test)
        for name in before:
            np.testing.assert_array_equal(before[name][0], after[name][0])
        np.testing.assert_allclose(after["vix"][1], adapt.FLOOR, atol=1e-10)
        np.testing.assert_array_equal(before["both_stale"], after["both_stale"])

    def test_daily_statistics_match_individual_weighted_lstsq(self):
        rng = np.random.default_rng(119)
        x = rng.standard_normal((12, 30, 4))
        y = rng.standard_normal((12, 30, 1))
        xt = x.transpose(0, 2, 1)
        weights = rng.uniform(.1, 1., size=(6, 12))
        actual = adapt.weighted_coefficients(xt @ x, (xt @ y)[:, :, 0], weights)
        for i, w in enumerate(weights):
            scale = np.sqrt(w)[:, None, None]
            beta, *_ = np.linalg.lstsq((scale * x).reshape(-1, 4),
                                       (scale * y).ravel(), rcond=None)
            np.testing.assert_allclose(actual[i], beta, atol=1e-13)
        with self.assertRaises(ValueError):
            adapt.weighted_coefficients(xt @ x, (xt @ y)[:, :, 0], -weights)

    def test_current_and_future_labels_never_enter_the_fit(self):
        days = pd.bdate_range("2024-01-02", periods=21)
        df = pd.DataFrame(dict(forecast_date=days[[0, 7, 14]].repeat(30),
                               end_date=days[[4, 11, 18]].repeat(30),
                               fold=np.repeat(["A", "B", "C"], 30), actual_fisher_z=.5))
        x = np.ones((len(df), 1))
        anchor = pd.Series(.3, index=df.index)
        _, _, _, before = adapt.grouped_design(df, x, anchor, "B")
        df.loc[30:, "actual_fisher_z"] = 100.
        _, _, _, after = adapt.grouped_design(df, x, anchor, "B")
        np.testing.assert_array_equal(before, after)
        np.testing.assert_allclose(before, [[6.]])
        df.loc[0, "end_date"] = days[7]
        with self.assertRaisesRegex(ValueError, "Immature"):
            adapt.grouped_design(df, x, anchor, "B")


if __name__ == "__main__":
    unittest.main()
