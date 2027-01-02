"""Synthetic checks of the market jump target and its lagged reference."""
import unittest

import numpy as np
import pandas as pd

from scripts import jump_targets as targets


class JumpTargetTests(unittest.TestCase):
    def test_equal_pair_weights_and_sector_exclusion(self):
        corr = np.array([[1., .4, .2, -.1], [.4, 1., .1, 0.],
                         [.2, .1, 1., .3], [-.1, 0., .3, 1.]])
        scales = np.array([1., 2., 4., 3.])
        gram = corr*np.outer(scales, scales)
        market, cross = targets.pair_means(np.stack([gram, np.eye(4)]), ["A", "A", "B", "C"])
        np.testing.assert_allclose(market, [.9/6, 0.])
        np.testing.assert_allclose(cross, [.5/5, 0.])

    def test_pooled_window_normalizes_only_after_summing(self):
        products = np.stack([np.eye(2), np.array([[9., 3.], [3., 1.]]), np.eye(2)*100])
        pair = targets.window(products, np.array([0]), 2)
        market, cross = targets.pair_means(pair, ["A", "B"])
        np.testing.assert_allclose(market, [3/np.sqrt(10*2)])
        np.testing.assert_allclose(cross, market)
        for start in (-1, 2):
            with self.assertRaisesRegex(ValueError, "Insufficient sessions"):
                targets.window(products, np.array([start]), 2)

    def test_both_horizons_start_today_and_use_five_completed_days(self):
        dates = pd.bdate_range("2024-02-01", periods=27)
        products = np.repeat(np.eye(3)[None, :, :], len(dates), axis=0)
        products[16:20] = .875*np.eye(3) + .125
        products[20] = .5*np.eye(3) + .5
        products[21, 0, 1] = products[21, 1, 0] = .6
        products[22:26] = .2*np.eye(3) + .8
        for length, actual, cross in [(1, .2, 0.), (5, .68, .64)]:
            row = targets.outcomes(dates, products, ["A", "A", "B"], length).iloc[0]
            self.assertEqual(row.forecast_date, dates[21])
            self.assertEqual(row.end_date, dates[20+length])
            self.assertAlmostEqual(row.prior1, .5)
            self.assertAlmostEqual(row.prior5, .2)
            self.assertAlmostEqual(row.prior21, 1/21)
            self.assertAlmostEqual(row.cross_prior, .2)
            self.assertAlmostEqual(row.actual, actual)
            self.assertAlmostEqual(row.cross_actual, cross)
            self.assertAlmostEqual(row.change, actual-.2)
            self.assertAlmostEqual(row.cross_change, cross-.2)

    def test_five_day_targets_do_not_cross_half_year_or_sample_end(self):
        for end in ["2024-06-28", "2024-12-31"]:
            prior = pd.bdate_range(end=end, periods=27)
            after = pd.bdate_range(start=prior[-1]+pd.Timedelta(days=1), periods=6)
            dates = prior.append(after)
            products = np.repeat(np.eye(2)[None, :, :], len(dates), axis=0)
            daily = targets.outcomes(dates, products, ["A", "B"], 1)
            five = targets.outcomes(dates, products, ["A", "B"], 5)
            np.testing.assert_array_equal(daily.forecast_date, dates[21:])
            np.testing.assert_array_equal(five.forecast_date, dates[[21, 22, 27, 28]])
            np.testing.assert_array_equal(five.end_date, dates[[25, 26, 31, 32]])

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing cross-sector"):
            targets.pair_means(np.eye(2)[None], ["A", "A"])
        for bad in [np.diag([-1., 1.]), np.diag([0., 1.]), np.diag([np.nan, 1.]),
                    np.array([[1., 2.], [2., 1.]])]:
            with self.assertRaises(ValueError):
                targets.pair_means(bad[None], ["A", "B"])
        dates = pd.bdate_range("2024-02-01", periods=28)
        products = np.repeat(np.eye(2)[None], len(dates), axis=0)
        for length, first in [(1, 20), (4, 21)]:
            with self.assertRaisesRegex(ValueError, "Invalid grid"):
                targets.outcomes(dates, products, ["A", "B"], length, first)


if __name__ == "__main__":
    unittest.main()
