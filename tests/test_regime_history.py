"""Checks for the common sample, matrix summaries and historical clock."""
import unittest

import numpy as np
import pandas as pd

from scripts import regime_history as regime


class RegimeTests(unittest.TestCase):
    def test_open_resets_even_on_half_day_and_dst_change(self):
        records = [("2024-11-01", "09:30", "16:00"), ("2024-11-04", "09:30", "16:00"),
                   ("2024-11-29", "09:30", "13:00")]
        _, stamps, counts = regime.schedule(records)
        np.testing.assert_array_equal(counts, [26, 26, 14])
        self.assertEqual([stamps[i].hour for i in (0, 26)], [13, 14])
        close = np.repeat([10., 20., 1.], counts)
        bars = pd.DataFrame({"timestamp_utc": stamps, "open": close, "close": close})
        bars.loc[52, "open"] = .5
        values = regime.intraday(bars, stamps, counts)
        self.assertEqual(np.count_nonzero(values), 1)
        self.assertAlmostEqual(values[52], np.log(2.))
        with self.assertRaisesRegex(ValueError, "Missing regular bar"):
            regime.intraday(bars.drop(index=25), stamps, counts)

    def test_off_diagonal_and_eigenvalue_share(self):
        matrices = np.stack([np.eye(3), np.ones((3, 3)),
                             np.array([[1., 0., .6], [0., 1., 0.], [.6, 0., 1.]])])
        summaries = regime.measures(matrices)
        np.testing.assert_allclose(summaries, [[1/3, 0., 0.], [1., 1., 0.],
                                               [1.6/3, .2, np.std([0., .6, 0.])]], atol=1e-14)
        matrices[0, 0, 0] = 0
        with self.assertRaisesRegex(ValueError, "Invalid variance"):
            regime.measures(matrices)

    def test_dense_clock_sector_slicing_and_no_future_influence(self):
        symbols = list("ABCD")
        groups = [regime.price.Sector(name="X", benchmark="XX", stocks=("A", "B")),
                  regime.price.Sector(name="Y", benchmark="YY", stocks=("C", "D"))]
        days = pd.bdate_range("2024-05-01", periods=30)
        rng = np.random.default_rng(7834)
        returns = rng.normal(size=(29*4, 4))
        products = regime.moments(returns, np.full(29, 4))
        def build():
            return regime.build(products, days, days[21:], groups, symbols)
        before = build()
        sample = returns[16*4:21*4, :2]
        corr = sample[:, 0].dot(sample[:, 1]) / np.prod(np.linalg.norm(sample, axis=0))
        self.assertAlmostEqual(before.s_mean5.iloc[0], corr)
        self.assertTrue(before.groupby("forecast_date").m_pc21.nunique().eq(1).all())
        self.assertTrue(before.groupby(["forecast_date", "sector"]).s_mean21.nunique().eq(1).all())
        products[23:] = np.eye(4)
        after = build()
        known = before.forecast_date <= days[23]
        pd.testing.assert_frame_equal(before[known], after[known])
        self.assertFalse(before[~known].equals(after[~known]))
        with self.assertRaisesRegex(ValueError, "Incomplete prior sessions"):
            regime.build(products, days, days[20:], groups, symbols)


if __name__ == "__main__":
    unittest.main()
